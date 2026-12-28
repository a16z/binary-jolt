#![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

use std::ptr;

use binary_jolt_arith::{Addon, BitsRow, Configuration};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::{Bytecode, CycleFacts};
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::continuation::{PrecomputedConstantSuffix, PrecomputedExpandInput};
use binary_jolt_prover::plane::{BinaryJoltWitness, TraceRef, WitnessTraceRef};
use binary_jolt_prover::state::BinaryProofState;
#[cfg(feature = "cuda")]
use binary_jolt_prover::test_programs::PROGRAMS;
use binary_jolt_prover::test_programs::{asm, program_words_fixture_with_facts, Program};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;

use super::pack::{decode, Declined, MAX_CHUNKS};
use super::*;
#[cfg(not(feature = "cuda"))]
use crate::device::OpError;
use crate::device::{fits, whir, ArenaPlan, ExpandRefusal, Shape, DEVICE_BYTES};

fn fixture(program: Program, configuration: Configuration, log_t: u8) -> BinaryJoltWitness {
    let mode = ProgramMode::Committed;
    let words = program.words();
    let (_, _, witness, _) =
        program_words_fixture_with_facts::<WhirBits>(program, log_t, words, 3, mode, configuration);
    witness
}

fn narrow(witness: &BinaryJoltWitness) -> TraceRef<'_, u64> {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace,
        WitnessTraceRef::Wide(_) => unreachable!("every fixture layout fits 64-bit digits"),
    }
}

/// The CPU's words and bytecode index of every cycle, in expansion order.
struct Truth {
    words: Vec<[u64; MAX_WORDS]>,
    index: Vec<u32>,
}

impl Truth {
    fn of(witness: &BinaryJoltWitness) -> Self {
        let trace = narrow(witness);
        let state = BinaryProofState::for_witness(trace).unwrap();
        let reader = state.cycle_reader(trace.plane_view()).unwrap();
        let rows = witness.bytecode().rows();
        let (words, index) = (0..witness.cycle_count())
            .map(|cycle| {
                let parts = reader.parts(cycle).unwrap();
                let base = parts.base;
                let index = rows
                    .iter()
                    .position(|row| ptr::eq(row, parts.fetched))
                    .unwrap();
                let words = [
                    base.rs1_value,
                    base.rs2_value,
                    base.rd_pre_value,
                    base.ram_read_value,
                    base.next_pc,
                    parts.sources.inc,
                    base.prev_address,
                    base.prev_ft2,
                ];
                (words, index as u32)
            })
            .unzip();
        Self { words, index }
    }

    fn get(&self, cycle: usize) -> Option<[u64; MAX_WORDS]> {
        self.words.get(cycle).copied()
    }
}

fn shape_with(witness: &BinaryJoltWitness, rows: usize, capacity: ExpandCapacity) -> Shape {
    let cycles = witness.cycle_count();
    let mut shape = Shape::new(cycles.ilog2(), (rows / cycles) as u32, Vec::new());
    shape.expand(capacity).unwrap();
    shape
}

fn shape_for(witness: &BinaryJoltWitness, capacity: ExpandCapacity) -> Shape {
    shape_with(witness, witness.bits().len(), capacity)
}

fn ample(witness: &BinaryJoltWitness) -> ExpandCapacity {
    ExpandCapacity {
        zicclsm: witness.layout().configuration().zicclsm(),
        bytecode_rows: witness.bytecode().rows().len(),
        tape: witness.cycle_count(),
        patches: witness.cycle_count() * MAX_WORDS,
    }
}

fn pack_for_shape(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &impl CpuWords,
    shape: &Shape,
    suffix: Option<ConstantSuffix>,
) -> Option<(ExpandInput, ExpandLaunch)> {
    let mut geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).ok()?;
    geometry.suffix = suffix;
    let bytecode = witness.bytecode().rows();
    let plan = fits(shape).ok()?;
    let layout = shape.expand_layout()?;
    let offset = whir::rows_offset(&plan, rows.len())?;
    let limits = layout.limits(&geometry, bytecode.len(), plan.upload_bytes())?;
    let statics = static_table(bytecode).ok()?;
    let host = HostRows(rows, geometry.cycles);
    let input = ExpandInput::build(&geometry, host, statics, truth, limits).ok()?;
    let launch = layout.launch(&plan, offset, geometry, &input)?;
    Some((input, launch))
}

fn mask_63() -> Configuration {
    Configuration::from_mask(63).unwrap()
}

// keep: (c) only the matching proof reader may consume the producer's compact inputs, once
#[test]
fn prepared_expansion_binds_the_original_witness() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let inputs = StreamInputs::new(Arc::from(code), &origin);
    inputs.prebuild(layout, layout.upload_bytes(), &witness);

    let trace = narrow(&witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = ConstantSuffix::of_reader(&reader, witness.cycle_count());
    let (expected_input, launch) =
        pack_for_shape(&witness, witness.bits(), &reader, &shape, suffix).unwrap();
    let geometry = &launch.geometry;
    let limits = layout
        .limits(geometry, code.len(), fits(&shape).unwrap().upload_bytes())
        .unwrap();
    let other = fixture(Program::ByteCopy, mask_63(), 11);
    let other_reader = narrow(&other).reader();
    assert!(inputs
        .take_prebuilt(other.bits(), &other_reader, &origin, geometry, limits)
        .is_none());
    let take = || inputs.take_prebuilt(witness.bits(), &reader, &origin, geometry, limits);
    assert_eq!(take().unwrap().input, expected_input);
    assert!(take().is_none());
}

// keep: (a) installing precomputed expansion inputs binds zero-copy and matches the single-cut packer
#[test]
fn install_precomputed_binds_matching_witness_and_matches_pack() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let inputs = StreamInputs::new(Arc::from(code), &origin);

    let trace = narrow(&witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = ConstantSuffix::of_reader(&reader, witness.cycle_count());
    let (expected_input, launch) =
        pack_for_shape(&witness, witness.bits(), &reader, &shape, suffix).unwrap();
    let geometry = &launch.geometry;
    let pre = Arc::new(PrecomputedExpandInput {
        checkpoints: expected_input.checkpoints().to_vec(),
        explicit: expected_input.explicit().to_vec(),
        tape: expected_input.tape().to_vec(),
        patches: expected_input.patches().to_vec(),
        last_next_pc: expected_input.last_next_pc(),
        suffix: suffix.map(|s| PrecomputedConstantSuffix {
            start: s.start,
            index: s.index,
            words: s.words,
        }),
        cycles: geometry.cycles,
        prefix: geometry.prefix(),
        word_count: geometry.words,
    });
    assert!(inputs.install_precomputed(layout, layout.upload_bytes(), &witness, Arc::clone(&pre)));
    let limits = layout
        .limits(geometry, code.len(), fits(&shape).unwrap().upload_bytes())
        .unwrap();
    let built = inputs
        .take_prebuilt(witness.bits(), &reader, &origin, geometry, limits)
        .unwrap();
    assert_eq!(built.input, expected_input);
    assert!(ptr::eq(built.input.tape().as_ptr(), pre.tape.as_ptr()));
}

// keep: (b) equal row contents from another allocation cannot identify the reader
#[test]
fn prebuild_rejects_unpaired_rows() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let inputs = StreamInputs::new(Arc::from(code), &TraceOrigin::new(witness.layout(), code));
    let reader = narrow(&witness).reader();
    let build = |rows| inputs.build_input(layout, layout.upload_bytes(), rows, &reader);
    let copy = Arc::from(witness.bits().as_ref());
    assert!(build(witness.bits()).is_some());
    assert!(build(&copy).is_none());
}

// keep: (b) both commit failure and oracle abandonment release input with live rows
#[test]
fn abandoned_commit_releases_prebuild() {
    let witness = fixture(Program::ByteCopy, mask_63(), 11);
    let shape = shape_for(&witness, ample(&witness));
    let layout = shape.expand_layout().unwrap();
    let code = witness.bytecode().rows();
    let inputs = StreamInputs::new(Arc::from(code), &TraceOrigin::new(witness.layout(), code));
    let rows = witness.bits();
    let before = Arc::weak_count(rows);
    for committed in [false, true] {
        inputs.prebuild(layout, layout.upload_bytes(), &witness);
        let built = inputs.take_prepared(rows).unwrap();
        let owner = committed.then(|| inputs.bind_prebuilt(built));
        assert_eq!(Arc::weak_count(rows), before + usize::from(committed));
        drop(owner);
        assert_eq!(Arc::weak_count(rows), before);
        assert!(inputs.take_prepared(rows).is_none());
    }
}

// keep: (c) the bulk row decode equals the layout's parity decode, for one-hot digits and for rows that store several indicators
#[test]
fn indices_decode_as_the_layout_does() {
    for (configuration, scramble) in [Configuration::RV64I, mask_63()]
        .into_iter()
        .flat_map(|configuration| [(configuration, 0), (configuration, 0x9e37_79b9_7f4a_7c15)])
    {
        let witness = fixture(Program::ByteCopy, configuration, 7);
        let layout = witness.layout();
        assert_eq!(layout.log_sheets(), 0);
        let cycles = witness.cycle_count();
        let mut rows = witness.bits().to_vec();
        for (at, word) in (1_u64..).zip(rows.as_flattened_mut()) {
            *word ^= at.wrapping_mul(scramble);
        }
        let geometry = Geometry::new(layout, cycles, rows.len()).unwrap();
        let decoded = |chunks: &[u32]| {
            let mut out = Vec::new();
            decode(chunks, HostRows(&rows, cycles), &(3..cycles), &mut out);
            out
        };
        let rows = &rows[3..];
        let defined = |index: &dyn Fn(&BitsRow) -> u64| rows.iter().map(index).collect::<Vec<_>>();
        assert_eq!(
            decoded(&geometry.bytecode),
            defined(&|row| layout.bytecode_index(row))
        );
        assert_eq!(
            decoded(&geometry.ram),
            defined(&|row| layout.ram_index(row))
        );
        assert_eq!(
            decoded(&geometry.pos),
            defined(&|row| layout.pos(row).into())
        );
    }
}

// keep: (c) over several parallel blocks, the tape holds exactly the RAM reads that differ from the latest index-0 read, segments without one included, and registers carry over without patches
#[test]
fn ram_carries_cross_segments_and_blocks() {
    let witness = fixture(Program::LongCountingLoop, Configuration::RV64I, 14);
    let mut truth = Truth::of(&witness);
    let mut rows = witness.bits().to_vec();
    let (mut tape, mut carry) = (Vec::new(), 0);
    for (cycle, words) in truth.words.iter_mut().enumerate() {
        let elsewhere = [0, 3, 8].contains(&(cycle / SEGMENT));
        let value = if cycle < 5000 { 7 } else { 22 };
        if elsewhere {
            witness
                .layout()
                .write_ram_index(&mut rows[cycle], 5)
                .unwrap();
        }
        let read = if elsewhere && cycle % 2 == 0 {
            cycle as u64
        } else {
            value
        };
        words[3] = read;
        carry = if cycle == SEGMENT { read } else { carry };
        if read != carry {
            tape.push(read);
        }
        carry = if elsewhere { carry } else { read };
    }
    let shape = shape_for(&witness, ample(&witness));
    for start in [None, Some(9 * SEGMENT + 64)] {
        let suffix = start.map(|start| ConstantSuffix {
            start,
            words: truth.words[start],
            index: truth.index[start],
        });
        let (input, _) =
            pack_for_shape(&witness, &rows, &|cycle| truth.get(cycle), &shape, suffix).unwrap();
        assert_eq!((input.tape(), input.patch_count()), (tape.as_slice(), 0));
        let checkpoints = input.checkpoints().as_chunks::<CHECKPOINT_WORDS>().0;
        let carries: Vec<_> = checkpoints[..10].iter().map(|words| words[32]).collect();
        assert_eq!(carries, [0, 7, 7, 7, 7, 22, 22, 22, 22, 22]);
    }
    rows[16000][0] ^= 1;
    let build = |tape, patches| {
        let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
        let statics = static_table(witness.bytecode().rows()).unwrap();
        let host = HostRows(&rows, geometry.cycles);
        let truth = |cycle| truth.get(cycle);
        ExpandInput::build(&geometry, host, statics, &truth, Limits { tape, patches }).err()
    };
    let limit = tape.len() - 1;
    assert_eq!(build(limit, usize::MAX), Some(Declined::Tape { limit }));
    assert_eq!(build(tape.len(), 0), Some(Declined::Patches { limit: 0 }));
}

// keep: (b) store-heavy continuation cuts fit expansion even above the ordinary tape limit.
#[test]
fn continuation_expands_store_heavy_cut() {
    let log_t = 8;
    let words = vec![
        asm::auipc(5, 0),
        asm::addi(5, 5, 64),
        asm::addi(3, 0, 80),
        asm::addi(4, 4, 1),
        asm::sd(5, 4, 0),
        asm::bne(4, 3, -8),
        asm::jolt_success(),
    ];
    let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
        Program::ShiftXor,
        log_t,
        words,
        0,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    let bytecode_rows = witness.bytecode().rows().len();
    let expand = ExpandCapacity::for_trace(log_t.into(), false, bytecode_rows);
    let truth = Truth::of(&witness);
    let rows = witness.bits();
    let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
    assert!(matches!(
        ExpandInput::build(
            &geometry,
            HostRows(rows, geometry.cycles),
            static_table(witness.bytecode().rows()).unwrap(),
            &|cycle| truth.get(cycle),
            Limits {
                tape: expand.tape,
                patches: expand.patches,
            },
        ),
        Err(Declined::Tape { limit }) if limit == expand.tape
    ));
    let capacity = ExpandCapacity::for_continuation_fixture(log_t.into(), false, bytecode_rows);
    let shape = shape_for(&witness, capacity);
    let (input, _) =
        pack_for_shape(&witness, rows, &|cycle| truth.get(cycle), &shape, None).unwrap();
    assert!(input.tape().len() > expand.tape);
    assert_eq!(input.patch_count(), 0);
}

// keep: (e) the tape and patch capacities bound the item counts exactly, zero included: the builder stops before passing them and the launch ignores the padded allocations
#[test]
fn capacities_bound_the_tape_and_patches_exactly() {
    let witness = fixture(Program::ByteCopy, Configuration::RV64I, 9);
    let truth = Truth::of(&witness);
    let mut rows = witness.bits().to_vec();
    rows[5][0] ^= 1 << 7;
    let with = |tape, patches| ExpandCapacity {
        tape,
        patches,
        ..ample(&witness)
    };
    let run = |capacity| {
        pack_for_shape(
            &witness,
            &rows,
            &|cycle| truth.get(cycle),
            &shape_for(&witness, capacity),
            None,
        )
    };
    let (full, _) = run(ample(&witness)).unwrap();
    let (tape, patches) = (full.tape().len(), full.patch_count());
    assert!(tape > 0 && patches > 0);
    assert!(run(with(tape, patches)).is_some());
    assert!(run(with(tape - 1, patches)).is_none());
    assert!(run(with(tape, patches - 1)).is_none());

    let geometry = Geometry::new(witness.layout(), witness.cycle_count(), rows.len()).unwrap();
    let build = |tape, patches| {
        let statics = static_table(witness.bytecode().rows()).unwrap();
        let truth = |cycle| truth.get(cycle);
        let host = HostRows(&rows, geometry.cycles);
        ExpandInput::build(&geometry, host, statics, &truth, Limits { tape, patches })
    };
    assert_eq!(build(tape, patches).as_ref(), Ok(&full));
    let limit = tape - 1;
    assert_eq!(build(limit, patches), Err(Declined::Tape { limit }));
    let limit = patches - 1;
    assert_eq!(build(tape, limit), Err(Declined::Patches { limit }));

    let launches = |capacity, input: &ExpandInput| {
        let shape = shape_for(&witness, capacity);
        let plan = fits(&shape).unwrap();
        let at = whir::rows_offset(&plan, rows.len()).unwrap();
        let layout = shape.expand_layout().unwrap();
        layout.launch(&plan, at, geometry.clone(), input).is_some()
    };
    let one_word = full.with_tape_and_patches(full.tape()[..1].to_vec(), Vec::new());
    assert!(!launches(with(0, 0), &one_word) && launches(with(1, 0), &one_word));
    let one_patch = full.with_tape_and_patches(Vec::new(), full.patches()[..2].to_vec());
    assert!(!launches(with(0, 0), &one_patch) && launches(with(0, 1), &one_patch));
}

// keep: (e) the expanded trace is not Clone, so no handle to its tables outlives the session's lock into the opening, which may reuse their memory
#[test]
fn expanded_trace_handles_cannot_be_cloned() {
    trait Unique<Marker> {
        const UNIQUE: () = ();
    }
    impl<T> Unique<()> for T {}
    impl<T: Clone> Unique<u8> for T {}
    let () = <ExpandedTrace as Unique<_>>::UNIQUE;
}

// keep: (a) the kernel arguments carry the placed addresses, chunk tables and grid sizes
#[test]
fn arguments_carry_the_launch() {
    let witness = fixture(Program::CountingLoop, Configuration::RV64I, 11);
    let truth = Truth::of(&witness);
    let shape = shape_for(&witness, ample(&witness));
    let (_, launch) = pack_for_shape(
        &witness,
        witness.bits(),
        &|cycle| truth.get(cycle),
        &shape,
        None,
    )
    .unwrap();
    let base = 1 << 40;
    let args = launch.args(base).unwrap();
    let offsets = &launch.offsets;
    assert_eq!(args.rows, base + offsets.rows);
    assert_eq!(args.tape, base + offsets.tape);
    assert_eq!(args.index, base + offsets.index);
    let placed: Vec<u64> = offsets.words[..6]
        .iter()
        .map(|offset| base + offset)
        .collect();
    assert_eq!(args.words[..6], placed[..]);
    assert_eq!(args.words[6..], [0, 0]);
    assert_eq!(
        (args.cycles, args.segment, args.word_count),
        (2048, 1024, 6)
    );
    assert_eq!((args.blocks, args.patch_blocks), (1, 0));
    let geometry = &launch.geometry;
    assert_eq!(args.bytecode_chunks as usize, geometry.bytecode.len());
    assert_eq!(
        &args.bytecode[..geometry.bytecode.len()],
        &geometry.bytecode[..]
    );
    assert_eq!(&args.ram[..geometry.ram.len()], &geometry.ram[..]);
    assert!(geometry.bytecode.len() <= MAX_CHUNKS);
    assert_eq!(args.statics_rows as usize, witness.bytecode().rows().len());
    let patched = ExpandLaunch {
        patch_count: 257,
        ..launch
    };
    assert_eq!(patched.args(base).unwrap().patch_blocks, 2);
}

fn committed(log_t: u32, records: Option<u32>) -> Shape {
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_t as usize,
        },
        ParameterSet::trace(1).unwrap(),
        TraceOpening::Public,
    )
    .unwrap();
    let domains = records.map_or(Vec::new(), |shift| vec![log_t - shift]);
    let mut shape = Shape::new(log_t, 1, domains);
    shape.commit(&commit).unwrap();
    shape.outer(1 << (log_t - 12)).unwrap();
    shape
}

fn region(plan: &ArenaPlan, name: &str) -> u64 {
    plan.regions()
        .iter()
        .find(|(region, _)| region.name == name)
        .unwrap()
        .0
        .bytes
}

// keep: (a) at log T 26 the declared expansion replaces its estimate and the RV64I and mask-63 plans fit the device
#[test]
fn declared_expansion_fits_at_log_t_26() {
    let log_t = 26;
    for (name, records, zicclsm, words) in [("rv64i", None, false, 6), ("mask63", Some(2), true, 8)]
    {
        let mut shape = committed(log_t, records);
        let estimated = fits(&shape).unwrap();
        assert_eq!(region(&estimated, "trace.expand"), 68 << log_t, "{name}");
        shape
            .expand(ExpandCapacity::for_trace(log_t, zicclsm, 1 << 16))
            .unwrap();
        let plan = fits(&shape).unwrap();
        let layout = shape.expand_layout().unwrap();
        assert_eq!(region(&plan, "trace.expand"), 0, "{name}");
        assert_eq!(
            layout.resident_bytes(),
            (words * 8 + 4) << log_t,
            "{name}: resident words and index"
        );
        assert!(plan.bytes() <= DEVICE_BYTES, "{name}: {}", plan.bytes());
        let inputs = layout.bytes() - layout.resident_bytes();
        assert!(inputs < 160 << 20, "{name}: {inputs}");
        assert!(plan.bytes() <= estimated.bytes() + inputs, "{name}");
        let lens = layout.capacity().input_lens(1 << log_t).unwrap();
        assert!(
            lens.iter().all(|&len| len * 8 <= plan.upload_bytes()),
            "{name}"
        );
    }
}

// keep: (b) widening an expansion input also widens the pinned upload slot
#[test]
fn larger_tape_fits_the_planned_upload_slot() {
    let log_t = 18;
    let capacity = ExpandCapacity {
        tape: 1 << (log_t - 1),
        ..ExpandCapacity::for_trace(log_t, false, 64)
    };
    let mut shape = bare(log_t);
    shape.expand(capacity).unwrap();
    let plan = fits(&shape).unwrap();
    assert_eq!(plan.upload_bytes(), capacity.tape * size_of::<u64>());
}

fn bare(log_t: u32) -> Shape {
    Shape::new(log_t, 1, Vec::new())
}

// keep: (e) a shape declares expansion once, and a failed declaration withdraws its tables
#[test]
fn expansion_declares_once_and_failures_withdraw() {
    let capacity = ExpandCapacity::for_trace(12, false, 64);
    let mut shape = bare(12);
    shape.expand(capacity).unwrap();
    let declared = fits(&shape).unwrap();
    assert_eq!(shape.expand(capacity), Err(ExpandRefusal::Declared));
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);

    let mut shape = bare(12);
    let huge = ExpandCapacity {
        patches: usize::MAX / 4,
        ..capacity
    };
    assert!(matches!(shape.expand(huge), Err(ExpandRefusal::Plan(_))));
    assert!(shape.expand_layout().is_none());
    assert_eq!(
        fits(&shape).unwrap().tables,
        fits(&bare(12)).unwrap().tables
    );
    shape.expand(capacity).unwrap();
    assert_eq!(fits(&shape).unwrap().tables, declared.tables);
    assert_eq!(
        shape.expand_bytes(),
        Some(shape.expand_layout().unwrap().bytes())
    );
}

#[cfg(feature = "cuda")]
fn device_expansion(
    witness: &BinaryJoltWitness,
    rows: &[BitsRow],
    truth: &Truth,
    use_suffix: bool,
) -> (Vec<Vec<u64>>, Vec<u32>) {
    use crate::CudaBackend;
    let mut shape = shape_for(witness, ample(witness));
    let ram_trace = shape.declare_memory_trace().unwrap();
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session = backend.session(&shape).unwrap();
    let ctx = session.context();
    let offset = whir::rows_offset(&ctx.device().plan, rows.len()).unwrap();
    let claimed = whir::stage_rows(ctx, offset, rows.len(), rows.as_flattened()).unwrap();
    let trace = narrow(witness);
    let state = BinaryProofState::for_witness(trace).unwrap();
    let reader = state.cycle_reader(trace.plane_view()).unwrap();
    let suffix = use_suffix.then(|| {
        let start = (reader.constant_tail().unwrap() + 2).next_power_of_two();
        assert!(start < witness.cycle_count());
        let poison = vec![F128::from_raw(u128::MAX); witness.cycle_count() / 2];
        drop(DeviceTable::from_host(ctx, ram_trace, &poison).unwrap());
        ConstantSuffix {
            start,
            words: truth.get(start).unwrap(),
            index: truth.index[start],
        }
    });
    let source = ExpandSource {
        layout: witness.layout(),
        bytecode: witness.bytecode().rows(),
        rows,
        claim: claimed.share(),
        cycles: witness.cycle_count(),
        ram_trace: Some(ram_trace),
        truth: &reader,
        suffix,
    };
    let expanded = expand(ctx, shape.expand_layout().unwrap(), source, None)
        .unwrap()
        .unwrap();
    let packed = expanded.ram_trace().unwrap().table().to_host().unwrap();
    let packed = packed.iter().flat_map(|field| {
        let bits = field.to_raw();
        [bits as u64, (bits >> 64) as u64]
    });
    for (cycle, word) in packed.enumerate() {
        let parts = reader.parts(cycle).unwrap();
        assert_eq!(word & !(1 << 63), parts.sources.ram_index, "cycle {cycle}");
        assert_eq!(word >> 63 != 0, parts.variant.is_store(), "cycle {cycle}");
    }
    let words = expanded
        .words
        .iter()
        .map(|table| table.to_host().unwrap())
        .collect();
    (words, expanded.index.to_host().unwrap())
}

// keep: (a) device expansion matches CPU words, bytecode indices and RAM inputs under RV64I and mask 63, including patched traces and constant tails
#[cfg(feature = "cuda")]
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn device_expansion_matches_the_cpu_words() {
    for configuration in [Configuration::RV64I, mask_63()] {
        for (program, corrupt, use_suffix) in PROGRAMS.iter().map(|&p| (p, false, false)).chain([
            (Program::ByteCopy, true, false),
            (Program::ByteCopy, false, true),
        ]) {
            let witness = fixture(program, configuration, 12);
            let truth = Truth::of(&witness);
            let modified = corrupt.then(|| {
                let mut rows = witness.bits().to_vec();
                rows[5][0] ^= 1 << 7;
                rows
            });
            let rows = modified.as_deref().unwrap_or(witness.bits());
            let (words, index) = device_expansion(&witness, rows, &truth, use_suffix);
            let case = format!("{} {configuration:?} corrupt {corrupt}", program.name());
            for (word, values) in words.iter().enumerate() {
                for (cycle, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value, truth.words[cycle][word],
                        "{case}: word {word} cycle {cycle}"
                    );
                }
            }
            assert_eq!(index, truth.index, "{case}");
        }
    }
}

#[cfg(feature = "test-utils")]
struct ZicclsmLoopFixture {
    layout: Layout,
    bytecode: Bytecode,
    facts: Vec<CycleFacts>,
    bits: Vec<u64>,
    replay: Vec<u64>,
}

#[cfg(feature = "test-utils")]
fn zicclsm_looping(iterations: u64) -> ZicclsmLoopFixture {
    use binary_jolt_arith::BitsBuilder;
    use binary_jolt_isa::{decode_instruction, SecondWord, SourceTraceRow};
    use binary_jolt_prover::test_programs::{asm, interp::Machine};
    use binary_jolt_trace::adapt_with_second_words;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use jolt_riscv::{
        RamAccess, RamRead, RamWrite, RegisterRead, RegisterState, RegisterWrite, JOLT_SUCCESS_WORD,
    };

    const BASE: u64 = 0x1000;
    let config = Configuration::RV64I.with(Addon::Zicclsm);
    let raw = vec![
        asm::ld(10, 5, 0),
        asm::sw(5, 6, 2),
        asm::lhu(11, 5, 5),
        asm::sd(5, 7, 9),
        asm::lw(6, 5, 11),
        asm::addi(5, 5, 3),
        asm::addi(9, 9, -1),
        asm::bne(9, 0, -28),
        JOLT_SUCCESS_WORD,
    ];
    let mut registers = [0u64; 32];
    for &(reg, val) in &[
        (5usize, 1u64),
        (6, 0xf0e1_d2c3_b4a5_9687),
        (7, 0x7869_5a4b_3c2d_1e0f),
        (9, iterations),
        (10, 0x0123_4567_89ab_cdef),
        (11, 0x1111_2222_3333_4444),
    ] {
        registers[reg] = val;
    }
    let layout = Layout::new_with_configuration(11, 8, 0, config).unwrap();
    let program: Vec<_> = raw
        .iter()
        .enumerate()
        .map(|(i, &word)| (BASE + 4 * i as u64, word))
        .collect();
    let sources: Vec<_> = program
        .iter()
        .map(|&(pc, w)| decode_instruction(w, pc, false, &config.source_profile()).unwrap())
        .collect();
    let bytecode = Bytecode::preprocess(&sources, &layout).unwrap();
    let initial_ram: Vec<_> = (0..8u64)
        .map(|i| {
            let word = u64::from_le_bytes(std::array::from_fn(|b| {
                (0x11 + 8 * (i % 28) + b as u64) as u8
            }));
            (i, word)
        })
        .collect();
    let mut machine = Machine::new(&program, BASE, 0, 8, 256)
        .unwrap()
        .with_misaligned_accesses();
    for (i, &v) in registers.iter().enumerate().skip(1) {
        machine.set_register(i as u8, v).unwrap();
    }
    for &(index, word) in &initial_ram {
        machine.set_ram_word(index, word).unwrap();
    }
    let mut rows = Vec::new();
    let mut second_words = Vec::new();
    loop {
        let pc = machine.pc();
        let index = ((pc - BASE) / 4) as usize;
        if raw[index] == JOLT_SUCCESS_WORD {
            break;
        }
        let before = *machine.registers();
        let row = &bytecode.decoded_rows()[index];
        let store = row.variant.unwrap().is_store();
        let (record, straddle) = machine.step_with_straddle().unwrap();
        let after = *machine.registers();
        let access = record.access.map_or(RamAccess::NoOp, |access| {
            if let Some(second) = straddle {
                second_words.push(SecondWord {
                    row: rows.len() as u64,
                    pre_value: second.before,
                    post_value: second.after,
                });
            }
            let address = 8 * access.word_index;
            if access.is_store {
                RamAccess::Write(RamWrite {
                    address,
                    pre_value: access.word_before,
                    post_value: access.word_after,
                })
            } else {
                RamAccess::Read(RamRead {
                    address,
                    value: access.word_before,
                })
            }
        });
        let read = |register: u8| RegisterRead {
            register,
            value: before[usize::from(register)],
        };
        let rd = usize::from(row.rd);
        rows.push(SourceTraceRow::new(
            index as u32,
            pc,
            record.next_pc,
            RegisterState {
                rs1: Some(read(row.rs1)),
                rs2: Some(read(row.rs2)),
                rd: Some(RegisterWrite {
                    register: row.rd,
                    pre_value: before[rd],
                    post_value: if store { before[rd] } else { after[rd] },
                }),
            },
            access,
        ));
    }
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..MemoryConfig::default()
    })
    .unwrap();
    let execution =
        adapt_with_second_words(&bytecode, &initial_ram, &memory, BASE, &rows, &second_words)
            .unwrap();
    let t = execution.facts.len();
    let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
    let mut x = registers;
    x[0] = 0;
    let mut ram = vec![0_u64; 1 << layout.log_K_ram()];
    for &(index, word) in &initial_ram {
        ram[index as usize] = word;
    }
    let mut replay = vec![0_u64; 6 * t];
    let mut bits = Vec::new();
    let mut straddles = execution.straddles.iter().peekable();
    for (i, fact) in execution.facts.iter().enumerate() {
        let row = &bytecode.rows()[fact.bytecode_index as usize];
        let variant = row.variant.unwrap();
        let (sheet, _) = builder.bits_row_with_parts(fact, 0).unwrap();
        let (rs1, rs2, rd) = (
            usize::from(row.rs1),
            usize::from(row.rs2),
            usize::from(row.rd),
        );
        let index = if variant.access().is_some() {
            fact.ram_word_index as usize
        } else {
            0
        };
        let inc = fact.increment(variant);
        for (k, &value) in [x[rs1], x[rs2], x[rd], ram[index], fact.next_pc, inc]
            .iter()
            .enumerate()
        {
            replay[k * t + i] = value;
        }
        if let Some(event) = straddles.next_if(|event| event.cycle == i) {
            if let Some(deltas) = &event.words.xor_deltas {
                for (word, delta) in ram[index..index + 2].iter_mut().zip(deltas) {
                    *word ^= delta;
                }
            } else if rd != 0 {
                x[rd] ^= inc;
            }
        } else if variant.is_store() {
            ram[index] ^= inc;
        } else if rd != 0 {
            x[rd] ^= inc;
        }
        bits.extend(sheet);
    }
    ZicclsmLoopFixture {
        layout,
        bytecode,
        facts: execution.facts,
        bits,
        replay,
    }
}

// keep: (b) zero patch capacity exposes faulty warp and segment lookback on the raw device path.
#[cfg(feature = "test-utils")]
#[test]
#[cfg_attr(
    feature = "cuda",
    ignore = "requires native CUDA; selected by the native inventory"
)]
fn zicclsm_raw_delays_need_no_patches() {
    let case = zicclsm_looping(400);
    let t = case.facts.len();
    let rows = case.bits.as_chunks::<4>().0;
    let mut shape = Shape::new(t.ilog2(), 1, Vec::new());
    shape
        .expand(ExpandCapacity {
            zicclsm: true,
            bytecode_rows: case.bytecode.rows().len(),
            tape: t,
            patches: 0,
        })
        .unwrap();
    let truth = |i: usize| {
        let address = i.checked_sub(1).map_or(0, |j| {
            (case.layout.ram_index(&rows[j]) << 3) ^ u64::from(case.layout.pos(&rows[j]) & 7)
        });
        let ft2 = i.checked_sub(2).map_or(0, |j| {
            case.bytecode.rows()[case.facts[j].bytecode_index as usize].fall_through_pc
        });
        Some(std::array::from_fn::<_, 8, _>(|k| match k {
            6 => address,
            7 => ft2,
            _ => case.replay[k * t + i],
        }))
    };
    #[cfg(not(feature = "cuda"))]
    {
        let geometry = Geometry::new(&case.layout, t, rows.len()).unwrap();
        let input = ExpandInput::build(
            &geometry,
            HostRows(rows, t),
            static_table(case.bytecode.rows()).unwrap(),
            &truth,
            Limits {
                tape: t,
                patches: 0,
            },
        )
        .unwrap();
        assert_eq!(input.patch_count(), 0);
    }
    #[cfg(feature = "cuda")]
    {
        use crate::CudaBackend;
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let offset = whir::rows_offset(&ctx.device().plan, t).unwrap();
        let claimed = whir::stage_rows(ctx, offset, t, &case.bits).unwrap();
        let trace = expand(
            ctx,
            shape.expand_layout().unwrap(),
            ExpandSource {
                layout: &case.layout,
                bytecode: case.bytecode.rows(),
                rows,
                claim: claimed.share(),
                cycles: t,
                ram_trace: None,
                truth: &truth,
                suffix: None,
            },
            None,
        )
        .unwrap()
        .unwrap();
        let columns: Vec<_> = trace
            .words
            .iter()
            .map(|table| table.to_host().unwrap())
            .collect();
        assert_eq!(columns.len(), 8);
        for (k, values) in columns.iter().enumerate() {
            assert_eq!(values.len(), t);
            for (i, &value) in values.iter().enumerate() {
                assert_eq!(value, truth(i).unwrap()[k], "cycle {i} word {k}");
            }
        }
    }
}

// keep: (a) descriptor-only stream expansion bounds cover full-cycle tapes, padding seams, and GfMultiply pair writes
#[test]
fn stream_descriptor_bound_covers_canonical_and_gf_cuts() {
    use binary_jolt_verifier::key::FamilyEntry;

    let configuration = mask_63();
    let layout = Layout::new_with_configuration(16, 20, 0, configuration).unwrap();
    let empty = FamilyDescriptor::new(&layout, 26, &[], &[]).unwrap();
    let stream = ExpandCapacity::for_stream_descriptors(26, true, 1 << 16, &[&empty]);
    assert_eq!(stream.tape, 1 << 26);
    assert_eq!(stream.patches, 1);
    for tape in [21_547_322, 24_560_759] {
        assert!(stream.holds(ExpandCapacity {
            zicclsm: true,
            bytecode_rows: 1 << 16,
            tape,
            patches: 0,
        }));
    }

    let entries = FamilyEntry::of(configuration);
    let exponents: Vec<u8> = FamilyEntry::exponent_slots(&entries)
        .map(|(entry, _)| {
            if entry.kind == FamilyKind::GfMultiply.code() {
                2
            } else {
                0
            }
        })
        .collect();
    let gf_cut = FamilyDescriptor::new(&layout, 12, &entries, &exponents).unwrap();
    let with_gf = ExpandCapacity::for_stream_descriptors(12, true, 64, &[&gf_cut]);
    assert_eq!(with_gf.tape, 1 << 12);
    assert_eq!(with_gf.patches, 1 + 2 * 3 * (SEGMENT - 1));
    assert_eq!(
        ExpandCapacity::for_trace(12, true, 64).covering(with_gf),
        with_gf
    );
}

// keep: (c) commit-staged expansion inputs stay disjoint from WHIR commit regions and release leases on drop
#[cfg(not(feature = "cuda"))]
#[test]
fn commit_staged_expansion_inputs_stay_disjoint_and_release_leases() {
    use binary_jolt_arith::{integer::MOpcode, TraceExponent};
    use binary_jolt_isa::DecodeMode;
    use binary_jolt_prover::prover::{
        admit_resident_statement, ProverPreprocessing, ResidentAdmissionSpec,
    };
    use binary_jolt_trace::trace_adapt;
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::statement::{CheckedInputs, Statement};
    use binary_jolt_verifier::HashSuite;
    use common::jolt_device::MemoryConfig;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use crate::capability::RELEASE_CONFIGURATION;
    use crate::device::budget::fits_regenerating;
    use crate::device::{Device, StrictReleaseCapacities};

    let row = rows::scoped_eth_block_for(RELEASE_CONFIGURATION, HashSuite::Sha3_256).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    let words = [asm::addi(10, 0, 7), asm::jolt_success()];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 8,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: Some(4096),
    };
    let (pre, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::Strict,
        (),
        true,
        RELEASE_CONFIGURATION,
        &admission,
    )
    .unwrap();
    let entry_pc = admitted.image().entry_address;
    let mut out = trace_adapt(
        &elf,
        &[],
        &admitted.memory_config(),
        DecodeMode::Strict,
        pre.bytecode(),
        &pre.image(),
        entry_pc,
    )
    .unwrap();
    let stall = *out.trace.facts.last().unwrap();
    out.trace
        .facts
        .resize(out.trace.facts.len().max(256), stall);
    let statement = Statement {
        continuation: None,
        device: out.device,
    };
    let log_t = out.trace.log_T();
    let final_pc = out.trace.final_pc();
    let base_checked = CheckedInputs::of_statement(
        &pre,
        &statement,
        TraceExponent::try_from(u64::from(log_t)).unwrap(),
        out.trace.log_K_ram,
        final_pc,
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_captured_facts(
        base_checked.layout().clone(),
        pre.statics().bytecode.clone(),
        &out.trace.facts,
        pre.initial_ram(&base_checked),
        &statement.device.memory_layout,
        &out.trace.ports,
        &out.trace.straddles,
        out.trace.precompile_records,
        None,
    )
    .unwrap();
    let checked = admit_resident_statement(
        &pre,
        ResidentAdmissionSpec {
            statement: &statement,
            log_T: TraceExponent::try_from(u64::from(log_t)).unwrap(),
            log_K_ram: out.trace.log_K_ram,
            exponents: &[0; 8],
            final_pc,
            integer_counts: None,
            bigint_header: Some(BigintHeader {
                integer_counts: [0; MOpcode::ALL.len()],
                counts: [0; 10],
            }),
            require_release_policy: true,
        },
    )
    .unwrap();
    let geometry = BitsGeometry {
        log_rows: checked.families().placement().log_rows(),
    };
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), checked.trace_opening())
            .unwrap()
            .with_hash_suite(pre.hash_suite());
    let capacities = StrictReleaseCapacities::from_checked(&checked).unwrap();
    let shape = Shape::strict_release(
        &pre,
        &checked,
        &commit,
        ample(&witness),
        64,
        capacities,
        true,
    )
    .unwrap();
    let layout = shape.expand_layout().unwrap();
    assert!(layout.can_stage_at_commit());

    for plan in [fits(&shape).unwrap(), fits_regenerating(&shape).unwrap()] {
        let commit_regions: Vec<_> = plan
            .regions()
            .iter()
            .filter(|(region, _)| {
                region.bytes != 0 && region.first <= COMMIT && COMMIT <= region.last
            })
            .map(|&(region, offset)| (offset, offset + region.bytes))
            .collect();
        for id in layout.inputs.into_iter().skip(1) {
            let table = &plan.tables[id.index];
            let start = table.offset;
            let end = start + table.len as u64 * 8;
            for &(r_start, r_end) in &commit_regions {
                assert!(end <= r_start || r_end <= start);
            }
        }
    }

    let ctx = Device::emulated(&shape).unwrap().begin().unwrap();
    let code = witness.bytecode().rows();
    let origin = TraceOrigin::new(witness.layout(), code);
    let stream = Arc::new(StreamInputs::new(Arc::from(code), &origin));
    let reader = narrow(&witness).reader();
    let upload = ctx.device().plan.upload_bytes();
    let built = stream.build_input(layout, upload, witness.bits(), &reader);
    let mut prebuilt = built.unwrap();
    prebuilt.stage_on(&ctx, layout, &stream);
    assert!(prebuilt.staged.is_some());
    assert!(matches!(
        ctx.reserve(layout.inputs[3], 1),
        Err(GpuError::Op(OpError::Taken { .. }))
    ));
    let owner = stream.bind_prebuilt(prebuilt);
    stream.release_staged(&ctx);
    assert!(ctx.reserve(layout.inputs[3], 1).is_ok());
    drop(owner);
}
