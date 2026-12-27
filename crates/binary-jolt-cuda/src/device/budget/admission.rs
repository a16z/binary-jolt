use super::{
    Refusal, Shape, Storage, BITZ_FRONT, COMMIT, EXPAND, MEMORY_BYTECODE, MEMORY_READ,
    MEMORY_VALUE, OPEN, OUTER, REDUCE_CYCLES, ROUTER_CYCLES, ROUTER_SLOTS,
};
use crate::device::expand::ExpandLayout;
use crate::device::plan::{align_up, ArenaPlan, Region, ALIGN};
use crate::device::whir::{
    OpeningPlan, AUX_CODEWORD, AUX_GROUPS, AUX_OPEN, AUX_TREE, COMMIT_SAMPLES, STATIC_CODEWORD,
    STATIC_GROUPS, STATIC_OPEN, STATIC_ROWS, STATIC_TREE,
};

/// RTX 5090 capacity after a margin for the CUDA context and kernel images.
pub const DEVICE_BYTES: u64 = 31 << 30;

/// Headroom the device fit check reserves outside the packed arena and paired external overhead.
pub const ARENA_RESERVE_BYTES: u64 = 256 << 20;

fn arena_budget(overhead: u64) -> Result<u64, Refusal> {
    let ceiling = DEVICE_BYTES - ARENA_RESERVE_BYTES;
    ceiling.checked_sub(overhead).ok_or(Refusal::Exceeds {
        peak: overhead,
        capacity: ceiling,
    })
}

/// Estimated compact checkpoint and tape bytes per eight cycles (168 MiB at
/// log T 26). The first-read census will replace this coefficient.
const CHECKPOINT_TAPE_BYTES_PER_EIGHT_CYCLES: u64 = 21;

/// Family record width estimate in bytes.
pub(super) const RECORD_BYTES: u64 = 128;

/// Estimated expanded trace bytes per cycle when a shape has not declared
/// expansion: eight words and the bytecode index.
const EXPANDED_BYTES_PER_CYCLE: u64 = 8 * 8 + 4;

/// Places the shape's live regions and admits the exact size that the device
/// will allocate. The census and batch lanes refine each estimated region.
pub fn fits(shape: &Shape) -> Result<ArenaPlan, Refusal> {
    let preferred_trace = if shape.whir.is_some() { OPEN } else { COMMIT };
    let mut result = place(shape, preferred_trace, OPEN);
    if result.is_err() && aux_can_regenerate(shape) {
        result = place(shape, preferred_trace, BITZ_FRONT);
    }
    if result.is_err() && shape.whir.is_some() {
        result = place(shape, COMMIT, OPEN);
        if result.is_err() && aux_can_regenerate(shape) {
            result = place(shape, COMMIT, BITZ_FRONT);
        }
    }
    result
}

pub(crate) fn fits_regenerating(shape: &Shape) -> Result<ArenaPlan, Refusal> {
    let plan = place(shape, COMMIT, OPEN);
    if plan.is_err() && aux_can_regenerate(shape) {
        return place(shape, COMMIT, BITZ_FRONT);
    }
    plan
}

fn aux_can_regenerate(shape: &Shape) -> bool {
    shape
        .auxiliary_extents()
        .is_some_and(|aux| aux.codeword != 0)
        && !shape.whir_openings.is_empty()
        && shape
            .whir_openings
            .iter()
            .all(|opening| OpeningPlan::supports_level_zero_regeneration(opening))
}

fn place(shape: &Shape, codeword_last: u32, aux_codeword_last: u32) -> Result<ArenaPlan, Refusal> {
    if matches!(shape.storage, Storage::Oracles) {
        let plan = shape
            .tables
            .finish(Vec::new(), 16 * 1024 * 1024, [0; 3])
            .map_err(|_| Refusal::Overflow)?;
        return check_size(plan, shape);
    }
    if shape.committed_sheets == 0 {
        return Err(Refusal::NoSheets);
    }
    let sheets = u64::from(shape.committed_sheets);
    let trace = 1_u64.checked_shl(shape.log_t).ok_or(Refusal::Overflow)?;
    let scaled = |bytes: u64| trace.checked_mul(bytes).ok_or(Refusal::Overflow);
    let estimate = |declared, bytes| if declared { Ok(0) } else { scaled(bytes) };
    let all_sheets = |bytes: u64| scaled(bytes)?.checked_mul(sheets).ok_or(Refusal::Overflow);
    let rows = all_sheets(32)?;
    let whir = shape.whir.map_or(Ok([0; 4]), |whir| {
        let committed = u32::try_from(whir.log_rows)
            .ok()
            .and_then(|log_rows| 1_u64.checked_shl(log_rows));
        if committed != Some(trace.checked_mul(sheets).ok_or(Refusal::Overflow)?) {
            return Err(Refusal::CommitRows);
        }
        Ok([whir.codeword, whir.tree, whir.open, whir.open_region])
    })?;
    let [codeword, tree, open_leaves, open_region] = whir;
    let open_region = if shape.whir.is_some() {
        open_region
    } else {
        scaled(79)?
    };
    let commit_samples = shape.whir.map_or(0, |whir| whir.commit_samples);
    let records = shape
        .family_domain_exponents
        .iter()
        .copied()
        .chain(
            shape
                .integer_record_estimate
                .filter(|_| !shape.holds_record_rows()),
        )
        .try_fold(0_u64, |sum, exponent| {
            1_u64
                .checked_shl(exponent)
                .and_then(|domain| domain.checked_mul(RECORD_BYTES))
                .and_then(|bytes| sum.checked_add(bytes))
        })
        .ok_or(Refusal::Overflow)?;
    let compact = align_up(
        scaled(CHECKPOINT_TAPE_BYTES_PER_EIGHT_CYCLES)?
            .div_ceil(8)
            .max(ALIGN),
    )
    .ok_or(Refusal::Overflow)?;
    let upload_bytes = usize::try_from(compact)
        .map_err(|_| Refusal::Overflow)?
        .max(shape.expand.as_ref().map_or(0, ExpandLayout::upload_bytes));
    let expanded = shape.expand.is_some();
    let memory_trace = shape.memory_trace.is_some();
    let ram_addresses = estimate(memory_trace, 16)?;
    let compact_estimate = if expanded { 0 } else { compact };
    let continuation = !shape.continuation_cuts.is_empty();
    let memory_read = shape.memory.declared_read() || continuation;
    let memory_value = shape.memory.declared_value() || continuation;
    let memory_bytecode = shape.memory.declared_bytecode() || continuation;
    let ram_image_estimate = estimate(memory_read, 4)?;

    let trace_samples = if codeword_last == OPEN {
        commit_samples
    } else {
        0
    };
    let aux_samples = shape
        .auxiliary_extents()
        .filter(|_| aux_codeword_last >= OPEN)
        .map_or(0, |aux| aux.commit_samples);
    let samples_bytes = trace_samples.max(aux_samples);
    let (samples_first, samples_last) = match (trace_samples != 0, aux_samples != 0) {
        (true, true) => (COMMIT, BITZ_FRONT),
        (false, true) => (BITZ_FRONT, BITZ_FRONT),
        _ => (COMMIT, COMMIT),
    };

    // The RAM estimates assume K_ram = T/2, the reference block's shape.
    // Batch rows exclude the cross-batch tables listed separately.
    let statics = shape.whir.and_then(|trace| trace.statics);
    let reservations = [
        ("committed rows", rows, EXPAND, OPEN, false),
        ("family records", records, EXPAND, OPEN, true),
        (
            "checkpoint and value tape A",
            compact_estimate,
            EXPAND,
            OPEN,
            true,
        ),
        (
            "checkpoint and value tape B",
            compact_estimate,
            EXPAND,
            OPEN,
            true,
        ),
        ("initial RAM image", ram_image_estimate, EXPAND, OPEN, true),
        ("final RAM image", ram_image_estimate, EXPAND, OPEN, true),
        (
            "memory trace",
            estimate(expanded && memory_trace, 10)?,
            EXPAND,
            REDUCE_CYCLES,
            true,
        ),
        (
            "bytecode groups",
            estimate(expanded && memory_bytecode, 4)?,
            EXPAND,
            REDUCE_CYCLES,
            true,
        ),
        ("level-0 Merkle tree", tree, COMMIT, OPEN, false),
        (
            "WHIR commit codeword",
            codeword,
            COMMIT,
            codeword_last,
            false,
        ),
        (
            COMMIT_SAMPLES,
            samples_bytes,
            samples_first,
            samples_last,
            false,
        ),
        ("WHIR opening lane groups", open_leaves, OPEN, OPEN, false),
        (
            "cross-batch Inc",
            estimate(memory_read && memory_value, 16)?,
            ROUTER_CYCLES,
            MEMORY_VALUE,
            false,
        ),
        (
            "cross-batch RAM addresses",
            ram_addresses,
            MEMORY_READ,
            MEMORY_VALUE,
            false,
        ),
        (
            "spartan.outer",
            estimate(shape.outer.is_some(), 73)?,
            OUTER,
            OUTER,
            true,
        ),
        (
            "trace.expand",
            estimate(expanded, EXPANDED_BYTES_PER_CYCLE)?,
            OUTER,
            REDUCE_CYCLES,
            true,
        ),
        (
            "router.slots",
            estimate(shape.routers.slots.is_some() || continuation, 21)?,
            ROUTER_SLOTS,
            ROUTER_SLOTS,
            true,
        ),
        // The bigint banks and the record-proportional members are unsized.
        (
            "router.cycles native and links",
            estimate(shape.routers.cycles.is_some() || continuation, 63)?,
            ROUTER_CYCLES,
            ROUTER_CYCLES,
            true,
        ),
        (
            "memory.read",
            estimate(memory_read, 100)?,
            MEMORY_READ,
            MEMORY_READ,
            true,
        ),
        (
            "memory.value",
            estimate(memory_value, 24)?,
            MEMORY_VALUE,
            MEMORY_VALUE,
            true,
        ),
        (
            "memory.bytecode",
            estimate(memory_bytecode, 21)?,
            MEMORY_BYTECODE,
            MEMORY_BYTECODE,
            true,
        ),
        (
            "reduce.cycles native",
            estimate(shape.reduce.cycles.is_some() || continuation, 103)?,
            REDUCE_CYCLES,
            REDUCE_CYCLES,
            true,
        ),
        ("WHIR open", open_region, OPEN, OPEN, shape.whir.is_none()),
    ]
    .into_iter()
    .chain(statics.into_iter().flat_map(|s| {
        [
            (STATIC_ROWS, s.rows, EXPAND, u32::MAX, false),
            (STATIC_TREE, s.tree, EXPAND, u32::MAX, false),
            (STATIC_CODEWORD, s.codeword, EXPAND, u32::MAX, false),
            (STATIC_OPEN, s.open, OPEN, OPEN, false),
            (STATIC_GROUPS, s.groups, OPEN, OPEN, false),
        ]
    }))
    .chain(shape.auxiliary_extents().into_iter().flat_map(|aux| {
        [
            (
                AUX_CODEWORD,
                aux.codeword,
                BITZ_FRONT,
                aux_codeword_last,
                false,
            ),
            (AUX_TREE, aux.tree, BITZ_FRONT, OPEN, false),
            (AUX_GROUPS, aux.open, OPEN, OPEN, false),
            (AUX_OPEN, aux.open_region, OPEN, OPEN, false),
        ]
    }))
    .map(|(name, bytes, first, last, estimated)| Region {
        name,
        bytes,
        first,
        last,
        estimated,
    })
    .collect();

    let whir_readback_bytes = [
        shape.whir.as_ref().map_or(0, |trace| trace.readback_bytes),
        shape
            .auxiliary_extents()
            .map_or(0, |aux| aux.readback_bytes),
        statics.map_or(0, |s| s.replies),
    ];
    let mut plan = shape
        .tables
        .finish(reservations, upload_bytes, whir_readback_bytes)
        .map_err(|_| Refusal::Overflow)?;
    plan.whir_openings.clone_from(&shape.whir_openings);
    plan.trace_log_rows.clone_from(&shape.trace_log_rows);
    plan.variable_trace_rows = shape.variable_trace_rows;
    if shape.holds_record_rows() {
        plan.expose_committed_rows("committed rows")
            .map_err(|_| Refusal::Overflow)?;
    }
    check_size(plan, shape)
}

fn check_size(plan: ArenaPlan, shape: &Shape) -> Result<ArenaPlan, Refusal> {
    let peak = plan.bytes();
    let capacity = match shape.storage {
        Storage::Integrated => DEVICE_BYTES,
        Storage::Oracles => arena_budget(0)?,
        Storage::Working { oracle_bytes } => arena_budget(oracle_bytes)?,
    };
    if peak > capacity || peak == DEVICE_BYTES {
        return Err(Refusal::Exceeds { peak, capacity });
    }
    Ok(plan)
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "fixtures use admitted T26 shapes and known reservations"
    )]

    use super::*;
    use crate::device::whir::{trace_retains_codeword, CODEWORD};
    use binary_jolt_arith::{Addon, Configuration, FamilyKind, Layout};
    use binary_jolt_pcs::backend::CheckedCommitShape;
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::bitz::prepared::PreparedInteger;
    use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
    use binary_jolt_verifier::continuation::Role;
    use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::statement::FamilyDescriptor;
    use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
    use binary_jolt_verifier::whir::WhirBits;
    use binary_jolt_verifier::HashSuite;

    // keep: (a) T26 mask-63 drops dead reservations, bounds AUX lifetimes, and retains the codeword under 30.75 GiB
    #[test]
    fn t26_mask63_retains_codeword_and_bounds_auxiliary_under_budget() {
        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
        ));
        let key =
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
                .unwrap();
        let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
        let meta = preprocessing.program().metadata();
        let layout = Layout::new_with_configuration(
            meta.geometry.log_K_bytecode(),
            25,
            meta.lowest_address,
            meta.profile.configuration(),
        )
        .unwrap();
        let exponents: Vec<u8> = FamilyEntry::exponent_slots(&meta.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => 16,
                Some(FamilyKind::StraddleStore) => 17,
                Some(FamilyKind::Keccak) if slot == 1 => 15,
                _ => 0,
            })
            .collect();
        let families = FamilyDescriptor::new(&layout, 26, &meta.families, &exponents)
            .unwrap()
            .with_bigint_counts(
                &preprocessing,
                &BigintHeader {
                    counts: [68_026, 28, 224, 28, 4260, 2, 2, 1, 124_177, 11],
                    integer_counts: [220_450, 0, 0, 122_523, 0, 9648, 0, 3, 0, 0, 0, 0, 0],
                },
                Some(Role::Middle),
            )
            .unwrap();
        let prepared = PreparedInteger::for_record_census(&families)
            .unwrap()
            .unwrap();
        let source = prepared.auxiliary().unwrap();
        let statics = StaticGeometry::new(20, 20).unwrap();
        let trace = CheckedCommitShape::trace(
            BitsGeometry { log_rows: 26 },
            ParameterSet::default(),
            TraceOpening::Committed { statics },
        )
        .unwrap();

        let mut shape = Shape::new(26, 1, vec![22]);
        shape.commit(&trace).unwrap();
        let _ = shape.auxiliary_whir(source).unwrap();
        let plan = fits(&shape).unwrap();

        assert!(!plan
            .regions()
            .iter()
            .any(|(r, _)| r.name == "static program" || r.name == "scatter plan"));
        assert!(trace_retains_codeword(&plan));
        let find = |name: &str| {
            plan.regions()
                .iter()
                .find(|(r, _)| r.name == name)
                .unwrap()
                .0
        };
        assert_eq!((find(CODEWORD).first, find(CODEWORD).last), (COMMIT, OPEN));
        assert_eq!(
            (find(AUX_CODEWORD).first, find(AUX_CODEWORD).last),
            (BITZ_FRONT, OPEN)
        );
        assert_eq!(
            (find(AUX_TREE).first, find(AUX_TREE).last),
            (BITZ_FRONT, OPEN)
        );
        assert_eq!(
            (find(AUX_GROUPS).first, find(AUX_GROUPS).last),
            (OPEN, OPEN)
        );
        assert_eq!((find(AUX_OPEN).first, find(AUX_OPEN).last), (OPEN, OPEN));
        assert_eq!(
            (find(COMMIT_SAMPLES).first, find(COMMIT_SAMPLES).last),
            (COMMIT, BITZ_FRONT)
        );

        let tight_plan = place(&shape, OPEN, BITZ_FRONT).unwrap();
        let tight_aux = tight_plan
            .regions()
            .iter()
            .find(|(r, _)| r.name == AUX_CODEWORD)
            .unwrap()
            .0;
        assert_eq!((tight_aux.first, tight_aux.last), (BITZ_FRONT, BITZ_FRONT));
        assert!(tight_plan.bytes() <= plan.bytes());
        assert!(trace_retains_codeword(&tight_plan));
        if tight_plan.bytes() < plan.bytes() {
            let ceiling = DEVICE_BYTES - ARENA_RESERVE_BYTES;
            shape.external_oracles(ceiling - tight_plan.bytes());
            let tiered = fits(&shape).unwrap();
            assert!(trace_retains_codeword(&tiered));
            let tiered_aux = tiered
                .regions()
                .iter()
                .find(|(r, _)| r.name == AUX_CODEWORD)
                .unwrap()
                .0;
            assert_eq!(tiered_aux.last, BITZ_FRONT);
            assert!(tiered.bytes() + (ceiling - tight_plan.bytes()) <= ceiling);
        }

        // Streaming cuts (`variant = Some(0)`) pin immutable STATIC_* regions at identical
        // arena offsets across chunks even when per-chunk auxiliary and dynamic tables vary.
        let static_offsets = |aux_source: Option<&_>, extra_bytes: usize| {
            let mut cut = Shape::new(26, 1, vec![22]);
            cut.commit(&trace).unwrap();
            if let Some(src) = aux_source {
                let _ = cut.auxiliary_whir(src).unwrap();
            }
            cut.tables.set_variant(Some(0));
            let _ = cut.table::<u8>(extra_bytes, EXPAND..=OPEN).unwrap();
            cut.tables.set_variant(None);
            let placed = fits(&cut).unwrap();
            assert!(trace_retains_codeword(&placed));
            let at = |name: &str| {
                placed
                    .regions()
                    .iter()
                    .find(|(r, _)| r.name == name)
                    .unwrap()
                    .1
            };
            [at(STATIC_CODEWORD), at(STATIC_ROWS), at(STATIC_TREE)]
        };
        assert_eq!(
            static_offsets(Some(source), 64 << 20),
            static_offsets(None, 256 << 20)
        );
    }
}
