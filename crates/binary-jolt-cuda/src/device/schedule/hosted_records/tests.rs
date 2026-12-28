#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::cell::{Cell, RefCell};
use std::ptr;

use super::lower::{check_span, JOB_WORDS, TERM_WORDS};
use super::*;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_kernels::link::{
    ColumnTable, PendingFolds, ProductTerm, RecordKernel, SharedColumnTable, SharedRecordTable,
};
use binary_jolt_kernels::round::{DenseProducts, ProductTerm as DenseTerm};
use binary_jolt_prover::stages::hosted::device::{
    BigintRecordSpec, HostedDeviceSpec, KeccakLinkSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
#[cfg(feature = "cuda")]
use binary_jolt_prover::stages::hosted::{prove_standalone, HostedOutcome};
use binary_jolt_transcript::schedule::{BatchClaim, RoundEncoding, RoundMessage};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::schedule::{EndState, Values};
use binary_jolt_transcript::LaneKeccak;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::link::record::{RecordCheck, RecordGeometry};
use jolt_field::One;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::{protocol_tag, ProverState, TAG_BYTES};

const TAG: [u8; TAG_BYTES] = protocol_tag(b"hosted record rounds");
const ZERO: F128 = F128::from_raw(0);
const SLOTS: usize = 5;
const CALLS: usize = 3;

fn tape() -> ProverState<LaneKeccak> {
    ProverState::new_with_seed(&TAG.into(), &11u64, [0; 32])
}

fn field(seed: u64) -> F128 {
    let mix = |x: u64| x.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ x;
    F128::from_raw(u128::from(mix(seed)) << 64 | u128::from(mix(!seed)))
}

fn fields(seed: u64, len: usize) -> Vec<F128> {
    (0..len as u64).map(|k| field(seed << 20 | k)).collect()
}

/// A Keccak link member: the `link_table` reads at two flags over `CALLS`
/// calls of `SLOTS` lanes, `live` of them live, whose dead records repeat the
/// padding lanes of `pad`; a lane function; and a read narrowed to slots 2..4
/// and the calls. `sent` lists the glue's output columns.
struct Link {
    kernel: RecordKernel,
    degrees: Vec<usize>,
    sent: Vec<usize>,
}

impl Link {
    fn new(pad: u8, live: usize, sent: Vec<usize>) -> Self {
        let geometry = RecordGeometry::new(CALLS, SLOTS).unwrap();
        let alpha = [field(1), field(2), field(3), field(4)];
        let check = RecordCheck::link_table(geometry, 2, alpha).unwrap();
        let rounds = geometry.rounds();
        let calls = SharedRecordTable::new(CALLS, fields(5, 1 << CALLS), vec![ZERO]).unwrap();
        let lanes = SharedRecordTable::new(SLOTS, fields(6, 1 << SLOTS), vec![ZERO]).unwrap();
        let flags =
            (0..1u8 << CALLS).map(|call| u8::from(usize::from(call) < live && call % 3 != 1));
        let mut tables = vec![
            SharedRecordTable::tensor(lanes, calls).unwrap(),
            SharedRecordTable::indexed(CALLS, flags.collect(), vec![ZERO, F128::one()], vec![ZERO])
                .unwrap(),
            SharedRecordTable::new(CALLS, fields(7, live), vec![ZERO]).unwrap(),
        ];
        for form in 0..6 {
            let mut padding = vec![ZERO; 1 << SLOTS];
            padding[0] = F128::from_raw(u128::from(pad) << form);
            padding[16] = F128::from_raw(0x80 + form as u128);
            let prefix = fields(8 + form as u64, live << SLOTS);
            tables.push(SharedRecordTable::new(rounds, prefix, padding).unwrap());
        }
        let mut variables: Vec<_> = (check.columns().iter())
            .map(|scope| {
                (0..rounds)
                    .map(|round| scope.contains(geometry, round))
                    .collect()
            })
            .collect();
        tables.push(SharedRecordTable::new(rounds, Vec::new(), fields(20, 1 << SLOTS)).unwrap());
        variables.push(vec![true; rounds]);
        tables.push(SharedRecordTable::new(5, fields(21, 19), fields(22, 2)).unwrap());
        variables.push(
            (0..rounds)
                .map(|round| (2..4).contains(&round) || round >= SLOTS)
                .collect(),
        );
        let mut terms: Vec<_> = (check.terms().iter())
            .map(|term| ProductTerm {
                coefficient: term.coefficient,
                factors: term.factors.clone(),
            })
            .collect();
        terms.push(ProductTerm {
            coefficient: field(30),
            factors: vec![0, 3, 4, 9, 10],
        });
        terms.push(ProductTerm {
            coefficient: field(31),
            factors: vec![10, 10, 2],
        });
        Self::from_tables(rounds, tables, variables, terms, sent)
    }

    /// A link member over `tables` scoped by `variables`, at the least degree
    /// of each round.
    fn from_tables(
        rounds: usize,
        tables: Vec<SharedRecordTable>,
        variables: Vec<Vec<bool>>,
        terms: Vec<ProductTerm>,
        sent: Vec<usize>,
    ) -> Self {
        let degrees = (0..rounds)
            .map(|round| {
                let varies = |term: &ProductTerm| {
                    term.factors
                        .iter()
                        .filter(|&&c| variables[c][round])
                        .count()
                };
                terms.iter().map(varies).max().unwrap_or(0).max(1)
            })
            .collect();
        let columns = (tables.into_iter().zip(variables))
            .map(|(table, variables)| SharedColumnTable {
                table,
                variables,
                common_weight: false,
            })
            .collect();
        let kernel = RecordKernel::from_shared(rounds, columns, terms).unwrap();
        Self {
            kernel,
            degrees,
            sent,
        }
    }
}

impl ProveRounds<F128> for Link {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.kernel.prove_round(bind, round, claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for Link {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::KeccakLink(KeccakLinkSpec {
            partition: None,
            kernel: &self.kernel,
            outputs: &self.sent,
            check: None,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.kernel.initial_sum()
    }

    fn pending_folds(&self) -> PendingFolds<'_> {
        self.kernel.pending_folds()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let endpoint = self.kernel.endpoint().map_err(SumcheckError::backend)?;
        Ok(self.sent.iter().map(|&column| endpoint[column]).collect())
    }
}

/// A bigint record member: products up to degree 14 over six tables and an
/// indicator bank of `count` indicators, as `bitz::bridge::bigint_record`.
pub(in crate::device::schedule) struct Bigint {
    products: DenseProducts<15>,
    degrees: Vec<usize>,
    input: F128,
    derived_input: bool,
    bank: Vec<u64>,
    count: usize,
    point: Vec<F128>,
}

impl Bigint {
    pub(in crate::device::schedule) fn new(rounds: usize, count: usize) -> Self {
        let records = 1usize << rounds;
        let tables = (0..6).map(|table| fields(40 + table, records)).collect();
        let term = |seed, factors: &[usize]| DenseTerm {
            coefficient: field(seed),
            factors: factors.to_vec(),
        };
        let terms = vec![
            term(41, &[0, 1, 2]),
            term(42, &[0, 3]),
            term(43, &[0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2, 3]),
            term(44, &[0, 1, 5]),
            term(45, &[]),
        ];
        let products = DenseProducts::new(tables, terms, rounds).unwrap();
        let words = count.div_ceil(64);
        let bank = (0..(records * words) as u64)
            .map(|k| field(k).to_raw() as u64)
            .collect();
        Self {
            input: products.sum(),
            derived_input: false,
            products,
            degrees: vec![14; rounds],
            bank,
            count,
            point: Vec::new(),
        }
    }

    #[cfg(feature = "cuda")]
    pub(in crate::device::schedule) fn with_derived_input(mut self) -> Self {
        self.derived_input = true;
        self
    }
}

impl ProveRounds<F128> for Bigint {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        _: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if let Some(bind) = bind {
            self.products.bind(bind).map_err(SumcheckError::backend)?;
            self.point.push(bind);
        }
        Ok(UnivariatePoly::new(self.products.message()))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.point.push(bind);
        self.products.bind(bind).map_err(SumcheckError::backend)
    }
}

impl HostedProver for Bigint {
    fn absorbs_input(&self) -> bool {
        !self.derived_input
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        let (tables, products) = self.products.device_view();
        Some(HostedDeviceSpec::BigintRecord(BigintRecordSpec {
            tables,
            products,
            indicators: &self.bank,
            indicator_count: self.count,
            words_per_record: self.count.div_ceil(64),
            reduction: None,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let weights = equality_table(&self.point).unwrap();
        let words = self.count.div_ceil(64);
        let mut sums = vec![ZERO; self.count];
        for (record, weight) in self.bank.chunks(words).zip(weights) {
            for (c, sum) in sums.iter_mut().enumerate() {
                if record[c / 64] >> (c % 64) & 1 != 0 {
                    *sum += weight;
                }
            }
        }
        Ok(sums)
    }
}

type Make = fn() -> Box<dyn HostedProver>;

#[cfg(feature = "cuda")]
const SINGLETONS: [(&str, Make); 2] = [
    ("singleton keccak", || {
        Box::new(Link::from_tables(
            0,
            vec![SharedRecordTable::new(0, vec![field(1)], vec![ZERO]).unwrap()],
            vec![vec![]],
            vec![ProductTerm {
                coefficient: field(2),
                factors: vec![0, 0],
            }],
            vec![0],
        ))
    }),
    ("singleton bigint", || Box::new(Bigint::new(0, 70))),
];

const MEMBERS: [(&str, Make); 4] = [
    ("keccak256", || {
        Box::new(Link::new(0x01, 5, vec![0, 1, 3, 4, 9, 10]))
    }),
    ("sha3_256", || {
        Box::new(Link::new(0x06, 7, (0..11).collect()))
    }),
    ("link without outputs", || {
        Box::new(Link::new(0x01, 8, Vec::new()))
    }),
    ("bigint", || Box::new(Bigint::new(5, 70))),
];

#[cfg(feature = "cuda")]
fn carryless<const ROUNDS: u8, const CLASS: u8>() -> Box<dyn HostedProver> {
    use binary_jolt_arith::family::binary::CarrylessRecord;
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use binary_jolt_prover::stages::link::binary::{gf, BinaryRecordTable};
    use binary_jolt_verifier::bitz::bridge::weights::Omega;
    use binary_jolt_verifier::key::FamilyEntry;
    use binary_jolt_verifier::stages::link::binary::{gf::RecordReduction, shapes};
    use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
    use binary_jolt_verifier::statement::FamilyDescriptor;

    let config = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let layout = Layout::new_with_configuration(8, 8, 0, config).unwrap();
    let desc =
        FamilyDescriptor::new(&layout, 10, &FamilyEntry::of(config), &[0, ROUNDS + 1]).unwrap();
    let shape = shapes(&desc).unwrap().remove(0);
    let capacity = 1_usize << shape.records();
    let live = match capacity {
        1 | 2 => capacity,
        4 => 3,
        _ => capacity - 1,
    };
    let records = (0..live as u64)
        .map(|i| CarrylessRecord::new(2 * i + 1, CLASS, !i, i ^ (1_u64 << 63)).unwrap())
        .collect::<Vec<_>>();
    let table = BinaryRecordTable::carryless(&records, &shape).unwrap();
    let fields = |seed: u128, n| {
        (0..n)
            .map(|i| F128::from_raw((seed << 64) + i as u128))
            .collect::<Vec<_>>()
    };
    let reduction = RecordReduction::new(
        shape.clone(),
        desc.binary()[0].rects.clone(),
        live,
        (
            &fields(1, 6),
            &fields(2, desc.log_T()),
            &fields(3, desc.log_T()),
        ),
        (Omega::default(), F128::from_raw(47), F128::from_raw(31)),
        F128::default(),
        fields(5, shape.records()),
        &fields(6, MirrorCoefficients::draws(shape.pointer())),
    )
    .unwrap();
    gf::member(&reduction, &table).unwrap()
}

#[cfg(feature = "cuda")]
const ZBC_CASES: [(&str, Make); 8] = [
    ("singleton CLMUL", carryless::<0, 0>),
    ("singleton CLMULH", carryless::<0, 1>),
    ("singleton CLMULR", carryless::<0, 2>),
    ("two CLMUL", carryless::<1, 0>),
    ("two CLMULH", carryless::<1, 1>),
    ("padded CLMUL", carryless::<2, 0>),
    ("padded CLMULH", carryless::<2, 1>),
    ("padded CLMULR", carryless::<2, 2>),
];

const BASE: usize = 1 << 20;

/// Disjoint fake device regions and launch-name recorder for refusal/dispatch tests.
#[derive(Default)]
struct FakeDriver {
    next: Cell<usize>,
    log: RefCell<Vec<&'static str>>,
}

fn start(region: Region) -> *const c_void {
    ptr::without_provenance(region.address)
}

impl FakeDriver {
    fn region(&self, fields: usize) -> Region {
        let index = self.next.get();
        let region = Region {
            address: BASE + index * size_of::<F128>(),
            fields,
            read_only: false,
        };
        self.next.set(index + fields.max(1));
        region
    }

    fn regions(&self, image: &RecordImage) -> RecordRegions {
        let [inputs, meta, levels, scratch] = image.fields();
        RecordRegions {
            inputs: self.region(inputs),
            meta: self.region(meta),
            levels: self.region(levels),
            scratch: self.region(scratch),
        }
    }
}

impl Kernels for FakeDriver {
    unsafe fn launch(&self, launch: Launch<'_>, _: Handle) -> Status {
        let name = match launch {
            Launch::Fold(_) => "fold",
            Launch::Round(_) => "round",
            Launch::Reply(_) => "reply",
            Launch::Endpoint(_) => "endpoint",
            Launch::Indicators(_) => "indicators",
            Launch::Collect(_) => "collect",
        };
        self.log.borrow_mut().push(name);
        SUCCESS
    }
}

/// A schedule step with draw `k` at field `k` of `draws`, the first `drawn`
/// set, leasing every region but `omitted`.
#[derive(Clone, Copy)]
struct Fake {
    index: usize,
    op: Op,
    draws: Region,
    drawn: usize,
    out: Region,
    omitted: Option<Region>,
}

impl Slots<Region> for Fake {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        (draw < self.drawn)
            .then(|| start(self.draws).wrapping_byte_add(draw * size_of::<F128>()))
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: Region) -> Result<*const c_void, Failure> {
        (self.omitted != Some(table))
            .then(|| start(table))
            .ok_or(Failure::Sink)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (start(self.out).cast_mut(), ptr::null_mut())
    }
}

/// One member's program and (under `cuda`) CPU reference proof.
struct Case {
    #[cfg(feature = "cuda")]
    make: Make,
    program: RecordProgram,
    schedule: Schedule,
    #[cfg(feature = "cuda")]
    values: Values,
    #[cfg(feature = "cuda")]
    wire: Vec<Vec<F128>>,
    #[cfg(feature = "cuda")]
    outcome: HostedOutcome,
    #[cfg(feature = "cuda")]
    end_state: EndState,
}

fn host_shape() -> Shape {
    Shape::new(16, 1, Vec::new())
}

impl Case {
    fn new(make: Make, shape: &mut Shape) -> Self {
        let member = make();
        let degrees = member.degrees().to_vec();
        let image = RecordImage::lower(&member.device_spec().unwrap(), &degrees).unwrap();
        let schedule = standalone_schedule(&degrees, image.outputs().len()).unwrap();
        let program = RecordProgram::new(shape, image, schedule.clone(), 0..=0).unwrap();
        #[cfg(feature = "cuda")]
        let (values, wire, outcome, end_state) = {
            let mut transcript = tape();
            let rounds = degree_schedule(&degrees).unwrap();
            let (recorded, mut outcomes) =
                prove_standalone(vec![make()], rounds, &mut transcript).unwrap();
            let wire = (recorded.proof.round_polynomials.iter())
                .map(|poly| poly.coeffs_except_linear_term().to_vec())
                .collect();
            let end_state = EndState::capture(&transcript).unwrap();
            (
                program.values(member.input_claim()),
                wire,
                outcomes.pop().unwrap(),
                end_state,
            )
        };
        Self {
            #[cfg(feature = "cuda")]
            make,
            program,
            schedule,
            #[cfg(feature = "cuda")]
            values,
            #[cfg(feature = "cuda")]
            wire,
            #[cfg(feature = "cuda")]
            outcome,
            #[cfg(feature = "cuda")]
            end_state,
        }
    }

    fn host(make: Make) -> Self {
        Self::new(make, &mut host_shape())
    }

    fn image(&self) -> &RecordImage {
        self.program.image()
    }

    fn plan(&self) -> &RecordPlan {
        self.program.plan()
    }

    /// Checks a device run against the CPU proof: every round message, the
    /// outputs, the transcript end state and the completed outcome.
    #[cfg(feature = "cuda")]
    fn check(&self, run: &Run, name: &str) {
        let compressed: Vec<_> = run
            .records
            .rounds
            .iter()
            .map(|m| m.compressed.clone())
            .collect();
        assert_eq!(compressed, self.wire, "{name}: wire");
        assert_eq!(
            run.records.computed, self.outcome.output_claims,
            "{name}: outputs"
        );
        assert_eq!(run.end_state, self.end_state, "{name}: end state");
        let terminal = self.program.terminal(run).unwrap();
        let point = self.program.batch_point(run).unwrap();
        let done = terminal.complete((self.make)(), point, None).unwrap();
        let fields = |o: &HostedOutcome| {
            (
                o.point.clone(),
                o.coefficient,
                o.scale,
                o.final_claim,
                o.output_claims.clone(),
            )
        };
        assert_eq!(fields(&done), fields(&self.outcome), "{name}: outcome");
    }

    fn regions(&self, driver: &FakeDriver) -> RecordRegions {
        driver.regions(self.image())
    }
}

mod checks;
