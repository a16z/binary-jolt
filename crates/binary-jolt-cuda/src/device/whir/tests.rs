//! Folded WHIR arena admission, workspace claim, and device parity tests.
#![expect(
    clippy::unwrap_used,
    reason = "fixtures use admitted shapes and checked proofs"
)]

use std::sync::{Arc, Mutex};

use binary_jolt_pcs::backend::{CheckedCommitShape, PcsExecutionError};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};

use super::grind::grind_reply;
use super::{
    commit_claimed_on, commit_claimed_on_with, commit_on, ArenaLaunch, ClaimedRows,
    FoldedWhirError, Span, WhirArena, WhirStream, WhirWorkspace, LANES, LEAF_BYTES,
};
use crate::device::budget::fits_regenerating;
use crate::device::{fits, ArenaPlan, GpuError, OpError, Refusal, Shape};

mod auxiliary;
mod join;
mod levels;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Upload,
    Download,
    Zero,
    Launch(&'static str),
}

/// No-op stream that logs transfer and launch kinds without emulating kernels.
#[derive(Default)]
pub(super) struct NoopStream {
    log: Mutex<Vec<Kind>>,
}

impl NoopStream {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn is_empty(&self) -> bool {
        self.log.lock().unwrap().is_empty()
    }
}

impl WhirStream for NoopStream {
    fn upload(&self, _: u64, _: &[u64]) -> Result<(), GpuError> {
        self.log.lock().unwrap().push(Kind::Upload);
        Ok(())
    }

    fn download(&self, _: u64, words: &mut [u64]) -> Result<(), GpuError> {
        self.log.lock().unwrap().push(Kind::Download);
        words.fill(0);
        Ok(())
    }

    fn zero(&self, _: u64, _: u64) -> Result<(), GpuError> {
        self.log.lock().unwrap().push(Kind::Zero);
        Ok(())
    }

    fn launch(&self, launch: &ArenaLaunch) -> Result<(), GpuError> {
        self.log.lock().unwrap().push(Kind::Launch(launch.name()));
        Ok(())
    }
}

fn commit_shape(log_rows: usize, suite: HashSuite) -> CheckedCommitShape {
    let geometry = BitsGeometry { log_rows };
    CheckedCommitShape::trace(geometry, ParameterSet::default(), TraceOpening::Public)
        .unwrap()
        .with_hash_suite(suite)
}

fn admitted(log_t: u32, sheets: u32, log_rows: usize) -> (ArenaPlan, CheckedCommitShape) {
    let commit = commit_shape(log_rows, HashSuite::Sha3_256);
    let mut shape = Shape::new(log_t, sheets, Vec::new());
    shape.commit(&commit).unwrap();
    (fits(&shape).unwrap(), commit)
}

// keep: (e) a grind reply that skips a nonce below its hit, overruns its claims or misses without checking the range is refused
#[test]
fn inconsistent_grind_replies_are_refused() {
    let (end, blocks) = (1 << 11, 8);
    assert_eq!(grind_reply(end, blocks, [41, 40, 41]), Ok(Some(40)));
    assert_eq!(grind_reply(end, blocks, [end, end, end]), Ok(None));
    let exhausted_cursor = end + 8 * 8 * 256;
    assert_eq!(
        grind_reply(end, blocks, [exhausted_cursor, end, end]),
        Ok(None)
    );
    for reply in [
        [41, 40, 40],
        [39, 40, 41],
        [end, end, end - 1],
        [end, end + 1, end],
        [exhausted_cursor + 1, 40, 41],
        [41, 40, end + 1],
    ] {
        assert_eq!(
            grind_reply(end, blocks, reply),
            Err(FoldedWhirError::GrindReply),
            "{reply:?}"
        );
    }
}

#[cfg(feature = "cuda")]
pub(super) mod device {
    use std::sync::Arc;

    use binary_jolt_pcs::commit::commit_with_plan;
    use binary_jolt_pcs::open::open;
    use binary_jolt_pcs::opening_search::GrindSite;
    use binary_jolt_verifier::commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening};
    use binary_jolt_verifier::grinding::GrindBits;
    use binary_jolt_verifier::hash_suite::HashSuite;
    use binary_jolt_verifier::transcript::{recorded_fixture, PreparedTranscript};
    use binary_jolt_verifier::whir::error::WhirPhase;
    use binary_jolt_verifier::whir::params::{ParameterSet, Schedule, TraceOpening};
    use binary_jolt_verifier::whir::wire::{WhirCommitment, WhirOpeningProof};
    use binary_jolt_verifier::whir::WhirBits;
    use jolt_field::F128;

    use super::super::{commit, grind_on, ArenaStream, FoldedWhirOracle};
    use super::{
        admitted, commit_shape, fits, fits_regenerating, ArenaLaunch, Shape, Span, WhirArena,
        WhirStream, LANES, LEAF_BYTES,
    };
    use crate::device::Device;
    use crate::native_suite::extent;

    /// Rows from a fixed splitmix sequence.
    pub(super) fn rows(log_rows: usize) -> Arc<[[u64; 4]]> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ log_rows as u64;
        let mut next = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb) ^ (z >> 31)
        };
        (0..1 << log_rows)
            .map(|_| [next(), next(), next(), next()])
            .collect()
    }

    /// Column `k` at `point`: the eq-weighted sum of bit `k` of every row.
    pub(super) fn columns(rows: &[[u64; 4]], point: &[F128]) -> Vec<F128> {
        let mut columns = vec![F128::from_raw(0); 256];
        for (r, row) in rows.iter().enumerate() {
            let eq = point
                .iter()
                .enumerate()
                .fold(F128::from_raw(1), |eq, (i, &p)| {
                    eq * if r >> i & 1 == 1 {
                        p
                    } else {
                        p + F128::from_raw(1)
                    }
                });
            for (bit, column) in columns.iter_mut().enumerate() {
                if row[bit / 64] >> (bit % 64) & 1 == 1 {
                    *column += eq;
                }
            }
        }
        columns
    }

    fn proof_bytes(geometry: BitsGeometry, proof: &WhirOpeningProof) -> Vec<u8> {
        let schedule = Schedule::public_trace(geometry, ParameterSet::default()).unwrap();
        let mut bytes = Vec::new();
        proof.write_for_schedule(&mut bytes, &schedule).unwrap();
        bytes
    }

    /// One opening of fixed rows, with the CPU prover's commitment and proof bytes.
    pub(super) struct Case {
        suite: HashSuite,
        geometry: BitsGeometry,
        pub(super) rows: Arc<[[u64; 4]]>,
        row_point: Vec<F128>,
        column_point: [F128; 8],
        columns: Vec<F128>,
        commitment: WhirCommitment,
        proof: Vec<u8>,
    }

    impl Case {
        pub(super) fn with_suite(log_rows: usize, suite: HashSuite) -> Self {
            let rows = rows(log_rows);
            let row_point: Vec<F128> = (0..log_rows as u128)
                .map(|i| F128::from_raw(0x1234 + i))
                .collect();
            let columns = columns(&rows, &row_point);
            let (geometry, column_point) = (BitsGeometry { log_rows }, [F128::from_raw(0x5678); 8]);
            let mut cpu = recorded_fixture(b"folded-whir");
            let plan = commit_shape(log_rows, suite).plan().clone();
            let (commitment, state) = commit_with_plan(plan, &rows, &mut cpu).unwrap();
            let opening = BitsOpening {
                geometry,
                row_point: &row_point,
                column_point: &column_point,
                columns: &columns,
            };
            let proof = proof_bytes(geometry, &open(state, &opening, &mut cpu).unwrap());
            Self {
                suite,
                geometry,
                rows,
                row_point,
                column_point,
                columns,
                commitment,
                proof,
            }
        }

        fn opening(&self) -> BitsOpening<'_> {
            BitsOpening {
                geometry: self.geometry,
                row_point: &self.row_point,
                column_point: &self.column_point,
                columns: &self.columns,
            }
        }

        /// Opens a folded commit, compares the CPU bytes and verifies the proof.
        pub(super) fn check<T: PreparedTranscript>(
            &self,
            commitment: &WhirCommitment,
            oracle: FoldedWhirOracle,
            transcript: &mut T,
        ) {
            assert_eq!(*commitment, self.commitment);
            let proof = oracle.open(&self.opening(), transcript).unwrap();
            assert_eq!(
                proof_bytes(self.geometry, &proof),
                self.proof,
                "{:?}",
                self.geometry
            );
            let mut verifier = recorded_fixture(b"folded-whir");
            let public = TraceOpening::Public;
            let verified = WhirBits::verify_commit(
                &(),
                self.suite,
                self.geometry,
                public,
                commitment,
                &mut verifier,
            )
            .unwrap();
            WhirBits::verify_opening(&(), verified, &self.opening(), &proof, &mut verifier)
                .unwrap();
        }
    }

    // keep: (d) the device must return the CPU's first hit even when warps race across claims
    #[test]
    #[ignore = "device suite: requires CUDA"]
    fn device_opening_grind_returns_least_nonce() {
        let (plan, shape) = admitted(7, 1, 7);
        let device = Device::with_plan(0, plan).unwrap();
        let arena = WhirArena::new(device.plan(), &shape).unwrap();
        let stream = ArenaStream(device.begin().unwrap());
        let snapshot = recorded_fixture(b"opening-grind").prepare_pow().unwrap();
        for bits in [8, 9, 11, 12, 13, 14, 15, 20] {
            let site = GrindSite {
                phase: WhirPhase::Positions,
                level: 0,
                round: 0,
                bits: GrindBits::new(bits).unwrap(),
            };
            let expected = snapshot.search(bits).unwrap();
            let actual = grind_on(&stream, &arena, site, &snapshot).unwrap();
            assert_eq!(actual.map(u64::from), expected, "{bits} bits");
        }
    }

    // keep: (c) a partial query group spanning both cosets and repeated upper rows equals the direct sum
    #[test]
    #[ignore = "device suite: requires CUDA"]
    fn device_regeneration_matches_direct_sum() {
        let commit = commit_shape(16, HashSuite::Sha3_256);
        let mut shape = Shape::new(14, 4, Vec::new());
        shape.commit(&commit).unwrap();
        let device = Device::with_plan(0, fits_regenerating(&shape).unwrap()).unwrap();
        let arena = WhirArena::new(device.plan(), &commit).unwrap();
        let stream = ArenaStream(device.begin().unwrap());
        let c = arena.layout.logs().0;
        let half = 1_u64 << c;
        let positions: Vec<_> = (0..16)
            .chain(half - 1..half + 15)
            .chain([2 * half - 1])
            .collect();
        stream
            .upload(arena.rows.offset, rows(16).as_flattened())
            .unwrap();
        stream
            .upload(arena.open_steps.offset, &arena.steps)
            .unwrap();
        stream
            .upload(arena.open_indices.offset, &positions)
            .unwrap();
        let regenerate = |tables| {
            let leaves = arena.groups.offset;
            let launch = ArenaLaunch::Regenerate {
                message: arena.rows.offset,
                tables,
                steps: arena.open_steps.offset,
                positions: arena.open_indices.offset,
                leaves,
                domain: 2 * half,
                log_positions: c,
                queries: positions.len() as u32,
                slabs: 1,
            };
            arena.admit(&[launch]).unwrap();
            stream
                .zero(leaves, LEAF_BYTES * positions.len() as u64)
                .unwrap();
            stream.launch(&launch).unwrap();
            let mut words = vec![0; positions.len() * 2 * LANES];
            stream.download(leaves, &mut words).unwrap();
            words
        };
        let tables = arena.banks.tables;
        assert_eq!(regenerate(tables), regenerate(Span { bytes: 0, ..tables }));
    }

    // keep: (a) on a device, the folded commit and the opening with its device level-0 fold match the CPU prover byte for byte under both hash suites
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_folded_commit_opens_like_cpu() {
        for &(log_t, sheets, log_rows) in &[(10, 4, 12), (11, 4, 13), (14, 4, 16)][extent(0, 2)..] {
            device_trace_open_matches_cpu(log_t, sheets, log_rows, false);
        }
    }

    // keep: (d) compact bridge samples and retained codeword gathers preserve the trace proof bytes under both hash suites
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn device_retained_trace_codeword_opens_like_cpu() {
        device_trace_open_matches_cpu(14, 4, 16, true);
    }

    fn device_trace_open_matches_cpu(log_t: u32, sheets: u32, log_rows: usize, retained: bool) {
        for &suite in &[HashSuite::Sha3_256, HashSuite::Keccak256][..extent(2, 1)] {
            let commit_shape = commit_shape(log_rows, suite);
            let mut shape = Shape::new(log_t, sheets, Vec::new());
            shape.commit(&commit_shape).unwrap();
            let plan = if retained {
                fits(&shape)
            } else {
                fits_regenerating(&shape)
            }
            .unwrap();
            let device = Device::with_plan(0, plan).unwrap();
            let ctx = device.begin().unwrap();
            let arena = WhirArena::new(device.plan(), &commit_shape).unwrap();
            assert_eq!(arena.retain_codeword, retained);
            let case = Case::with_suite(log_rows, suite);
            let rows = ArenaStream(ctx.clone());
            rows.upload(arena.rows.offset, case.rows.as_flattened())
                .unwrap();
            let mut transcript = recorded_fixture(b"folded-whir");
            let resident = ctx.resident_rows(case.rows.len());
            let (commitment, oracle) =
                commit(&ctx, resident, commit_shape, &mut transcript).unwrap();
            case.check(&commitment, oracle, &mut transcript);
        }
    }
}

// keep: (e) a plan whose WHIR regions or rows differ from the commit, or a launch argument outside its assigned region, is refused before any transfer or launch
#[test]
fn mismatched_shape_rows_or_bounds_are_refused_before_launch() {
    let (plan, shape) = admitted(7, 1, 7);
    let (other_plan, other_shape) = admitted(10, 4, 12);
    let bare = fits(&Shape::new(7, 1, Vec::new())).unwrap();
    let cases = [
        (&bare, shape.clone(), 128, "WHIR commit codeword"),
        (&plan, other_shape.clone(), 4096, "committed rows"),
        (&other_plan, shape.clone(), 128, "committed rows"),
    ];
    for (plan, shape, rows, name) in cases {
        let stream = NoopStream::new();
        let mut transcript = recorded_fixture(b"folded-whir");
        let workspace = Arc::<WhirWorkspace>::default();
        let resident = workspace.resident_rows(rows);
        let refused = commit_on(
            stream.clone(),
            plan,
            &workspace,
            resident,
            shape,
            &mut transcript,
        );
        assert!(
            matches!(refused, Err(PcsExecutionError::Backend(FoldedWhirError::Region { name: found, .. })) if found == name),
            "{name}"
        );
        assert!(stream.is_empty());
    }
    let stream = NoopStream::new();
    let mut transcript = recorded_fixture(b"folded-whir");
    let workspace = Arc::<WhirWorkspace>::default();
    let resident = workspace.resident_rows(64);
    let refused = commit_on(
        stream.clone(),
        &plan,
        &workspace,
        resident,
        shape.clone(),
        &mut transcript,
    );
    assert!(matches!(
        refused,
        Err(PcsExecutionError::Backend(FoldedWhirError::Rows {
            rows: 64,
            expected: 128
        }))
    ));
    assert!(stream.is_empty());

    let mut regenerating = Shape::new(10, 4, Vec::new());
    regenerating.commit(&other_shape).unwrap();
    let regenerating = fits_regenerating(&regenerating).unwrap();
    let mut arena = WhirArena::new(&regenerating, &other_shape).unwrap();
    let digests = |output| ArenaLaunch::Digests {
        nodes: arena.tree.offset,
        nodes_len: 31,
        indices: arena.open_indices.offset,
        indices_len: 1,
        output,
        first: 0,
        count: 2,
        blocks: 1,
    };
    // Use the last leaf of the original allocation to back the spill.
    let spill = arena.groups.end() - 2 * LEAF_BYTES;
    arena.groups.bytes -= LEAF_BYTES;
    assert!(arena.groups.holds(spill, LEAF_BYTES));
    let regenerate = ArenaLaunch::Regenerate {
        message: arena.rows.offset,
        tables: arena.banks.tables,
        steps: arena.open_steps.offset,
        positions: arena.open_indices.offset,
        leaves: spill,
        domain: 16,
        log_positions: 3,
        queries: 2,
        slabs: 1,
    };
    for (launch, outside) in [
        (
            digests(arena.open_digests.end() - 32),
            arena.open_digests.end() - 32,
        ),
        (digests(arena.rows.offset), arena.rows.offset),
        (regenerate, spill),
    ] {
        assert!(matches!(
            arena.admit(&[launch]),
            Err(FoldedWhirError::Outside { offset, .. }) if offset == outside
        ));
    }

    // A set-4 codeword at the target chunk exceeds the device budget.
    let set4 = CheckedCommitShape::trace(
        BitsGeometry { log_rows: 26 },
        ParameterSet::trace(4).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let mut shape = Shape::new(26, 1, Vec::new());
    shape.commit(&set4).unwrap();
    assert!(matches!(fits(&shape), Err(Refusal::Exceeds { .. })));
}

/// A stream whose every command faults.
struct Faulted;

impl WhirStream for Faulted {
    fn upload(&self, _: u64, _: &[u64]) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn download(&self, _: u64, _: &mut [u64]) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn zero(&self, _: u64, _: u64) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }

    fn launch(&self, _: &ArenaLaunch) -> Result<(), GpuError> {
        Err(OpError::Address.into())
    }
}

// keep: (e) another context's row handle, or a second commit while an oracle is outstanding, is refused before any transfer or launch; drop and a failed commit release the claim
#[test]
fn foreign_rows_and_a_second_commit_are_refused_before_launch() {
    let (plan, shape) = admitted(7, 1, 7);
    let row_count = 1 << 7;
    // One workspace per proof context; a context's clones share it.
    let workspace = Arc::<WhirWorkspace>::default();
    let foreign = Arc::<WhirWorkspace>::default().resident_rows(row_count);
    let commit = |stream: Arc<dyn WhirStream>, rows| {
        let mut transcript = recorded_fixture(b"folded-whir");
        let shape = shape.clone();
        commit_on(stream, &plan, &workspace, rows, shape, &mut transcript)
            .map(|(commitment, oracle)| (commitment, oracle, transcript))
    };
    let resident = || workspace.resident_rows(row_count);

    let refused = NoopStream::new();
    assert!(matches!(
        commit(refused.clone(), foreign),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert!(refused.is_empty());

    assert!(matches!(
        commit(Arc::new(Faulted), resident()),
        Err(PcsExecutionError::Backend(FoldedWhirError::Gpu(_)))
    ));
    let first = commit(NoopStream::new(), resident()).unwrap();
    assert!(matches!(
        commit(refused.clone(), resident()),
        Err(PcsExecutionError::Backend(FoldedWhirError::Claimed))
    ));
    assert!(refused.is_empty());

    drop(first);
    assert!(commit(NoopStream::new(), resident()).is_ok());
}

// keep: (e) staged rows hold their workspace's claim into the oracle, which only that workspace accepts; another workspace's rows are refused before launch, and a refusal or drop releases the claim
#[test]
fn claimed_rows_carry_their_claim_into_the_oracle() {
    let (plan, shape) = admitted(7, 1, 7);
    let row_count = 1 << 7;
    let (workspace, other) = (Arc::<WhirWorkspace>::default(), Arc::default());
    let staged = |workspace: &Arc<WhirWorkspace>, rows| ClaimedRows {
        rows,
        claim: Arc::new(workspace.claim().unwrap()),
    };
    let commit = |stream: Arc<dyn WhirStream>, rows| {
        let mut transcript = recorded_fixture(b"folded-whir");
        let shape = shape.clone();
        commit_claimed_on(stream, &plan, &workspace, rows, shape, &mut transcript)
            .map(|(commitment, oracle)| (commitment, oracle, transcript))
    };
    let claimed =
        |workspace: &Arc<WhirWorkspace>| matches!(workspace.claim(), Err(FoldedWhirError::Claimed));

    let rows = staged(&workspace, row_count);
    assert!(rows.belongs_to(&workspace) && !rows.belongs_to(&other));
    assert!(claimed(&workspace));
    drop(rows);
    assert!(!claimed(&workspace));

    let refused = NoopStream::new();
    assert!(matches!(
        commit(refused.clone(), staged(&other, row_count)),
        Err(PcsExecutionError::Backend(FoldedWhirError::Binding))
    ));
    assert!(matches!(
        commit(refused.clone(), staged(&workspace, 64)),
        Err(PcsExecutionError::Backend(FoldedWhirError::Rows {
            rows: 64,
            expected: 128
        }))
    ));
    assert!(refused.is_empty());
    assert!(!claimed(&other) && !claimed(&workspace));

    let (_, oracle, _) = commit(NoopStream::new(), staged(&workspace, row_count)).unwrap();
    assert!(oracle.belongs_to(&workspace) && !oracle.belongs_to(&other));
    assert!(claimed(&workspace));
    drop(oracle);
    assert!(!claimed(&workspace));
}

// keep: (c) commit_claimed_on_with runs after_encode once between encode launch and root download, never on refusal
#[test]
fn commit_after_encode_runs_between_launch_and_download() {
    let (plan, shape) = admitted(7, 1, 7);
    let row_count = 1 << 7;
    let workspace = Arc::<WhirWorkspace>::default();
    let stream = NoopStream::new();

    let mut refused_calls = 0;
    let mut refused_hook = || refused_calls += 1;
    let mut transcript = recorded_fixture(b"folded-whir");
    let bad = ClaimedRows::claim(&workspace, 64).unwrap();
    let refused = commit_claimed_on_with(
        stream.clone(),
        &plan,
        &workspace,
        bad,
        shape.clone(),
        &mut transcript,
        Some(&mut refused_hook),
    );
    assert!(refused.is_err());
    assert_eq!(refused_calls, 0);

    let mut calls = 0;
    let mut saw_launch_before_download = false;
    let mut hook = || {
        calls += 1;
        let log = stream.log.lock().unwrap();
        let has_launch = log.iter().any(|&k| matches!(k, Kind::Launch(_)));
        let has_download = log.contains(&Kind::Download);
        saw_launch_before_download = has_launch && !has_download;
    };
    let rows = ClaimedRows::claim(&workspace, row_count).unwrap();
    let _ = commit_claimed_on_with(
        stream.clone(),
        &plan,
        &workspace,
        rows,
        shape,
        &mut transcript,
        Some(&mut hook),
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert!(saw_launch_before_download);
    assert!(stream.log.lock().unwrap().contains(&Kind::Download));
}
