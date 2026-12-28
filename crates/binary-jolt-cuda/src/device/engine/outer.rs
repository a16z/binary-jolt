//! `spartan.outer` declaration, arena tables, checked row patches, and engine
//! execution over `cuda/engine/outer.cu` and `cuda/engine/round.cu`.

#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(any(test, feature = "test-utils"))]
use std::mem::size_of;
use std::ops::RangeInclusive;
#[cfg(feature = "cuda")]
use std::ptr;

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
use binary_jolt_kernels::outer::lane_rows::{IrregularRows, IRREGULAR};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::schedule::{EndState, Run, Values};
#[cfg(feature = "cuda")]
use jolt_field::Zero;
use jolt_field::F128;

#[cfg(feature = "cuda")]
use super::decl::MAX_DEGREE;
use super::decl::{BatchDecl, EvalDecl, Expr, MemberDecl, PhaseDecl, PhaseKind, SummandKind};
use super::error::EngineError;
use super::ffi::ROW_VARS;
#[cfg(feature = "cuda")]
use super::ffi::{
    ops, OuterDecodeArgs, OuterOmittedSinkArgs, OuterRowsArgs, OuterSparseSinkArgs,
    OuterTerminalArgs, ABSENT,
};
#[cfg(any(test, feature = "test-utils"))]
use super::ffi::{BatchState, EngineCommand, MemberState, TailMember};
#[cfg(any(test, feature = "test-utils"))]
use super::plan::ENGINE_PARTIALS_FIELDS;
#[cfg(feature = "cuda")]
use super::plan::{compute_tail_start, grid_blocks, suffix_windows, EqWindow, MAX_BLOCKS};
use super::plan::{split_point_layout, suffix_fields, CoreStorage, LoweredSchedule};
#[cfg(feature = "cuda")]
use super::runner::{
    BatchSession, EqMode, EqSource, ExternalLaunch, ExternalSinkMode, ExternalSinkSpec,
    FusedGruenSpec, FusedRoundSpec, TableAccess, TailGruenSpec, TailMemberSpec, TailTerminalSpec,
};
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
use crate::device::encoding::from_limbs;
#[cfg(feature = "cuda")]
use crate::device::ProofContext;
use crate::device::{DeviceTable, Shape, TableId};

/// Row variables bound first by `spartan.outer`.
pub const OUTER_ROW_VARS: usize = ROW_VARS;
/// Rows per cycle in the `spartan.outer` lane (`2^6 = 64`).
pub const LANE_ROWS: usize = 1 << ROW_VARS;
/// Fields per irregular cycle patch: `[cycle_index, A[64], B[64], C[64]]`.
pub const ROW_PATCH_FIELDS: usize = 1 + 3 * LANE_ROWS;
/// Terminal claims emitted by `spartan.outer` (`[az, bz, cz]`).
pub const OUTER_OUTPUTS: usize = 3;

#[cfg(feature = "cuda")]
const DECODED_CYCLES: usize = 2;
#[cfg(feature = "cuda")]
const MAX_PATCH_BLOCKS: u32 = 256;

/// Fields of the row inputs at `log_t` with `patches` irregular cycles:
/// `[cycles, words, flags, patches]`.
///
/// The words buffer holds three `u64` words per cycle (two to a field; the
/// third word holds resident prefix-scan metadata during packing), flags hold
/// one byte per cycle (sixteen to a field), and each patch takes
/// [`ROW_PATCH_FIELDS`] fields.
pub fn row_fields(log_t: usize, patches: usize) -> Option<[usize; 4]> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some([
        cycles,
        cycles.checked_mul(3)?.div_ceil(2),
        cycles.div_ceil(16),
        patches.checked_mul(ROW_PATCH_FIELDS)?,
    ])
}

/// Fields per column of ping-pong banks `a` and `b` at `log_t`.
///
/// The last decoded cycle round writes `a` at half the cycles (`>= 2`), and the
/// first fused round writes `b` at a quarter (`>= 2`).
pub fn bank_fields(log_t: usize) -> Option<[usize; 2]> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some([(cycles / 2).max(2), (cycles / 4).max(2)])
}

/// Builds the standalone row-first [`BatchDecl`] for `spartan.outer` at `log_t`.
pub fn spartan_outer_decl(log_t: usize) -> BatchDecl {
    BatchDecl {
        name: "spartan.outer",
        members: vec![spartan_outer_member(log_t, 0)],
    }
}

/// Builds the native `spartan.outer` [`MemberDecl`] at `offset` in a batch.
pub fn spartan_outer_member(log_t: usize, offset: usize) -> MemberDecl {
    let expr = Expr::mul(
        Expr::eq_point(0, "tau"),
        Expr::add(
            Expr::mul(Expr::table(0, "az"), Expr::table(1, "bz")),
            Expr::table(2, "cz"),
        ),
    );
    MemberDecl {
        name: "spartan.outer",
        offset,
        phases: vec![
            PhaseDecl {
                name: "rows",
                rounds: ROW_VARS,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                },
                expr: Some(expr.clone()),
            },
            PhaseDecl {
                name: "cycles",
                rounds: log_t,
                degree: 3,
                kind: PhaseKind::Gruen {
                    summand: SummandKind::SpartanOuter,
                },
                expr: Some(expr),
            },
        ],
        eval: EvalDecl {
            name: "az_bz_cz",
            count: OUTER_OUTPUTS,
        },
        initial_claim_known: true,
    }
}

/// Arena regions reserved for `spartan.outer` on the batch engine.
#[derive(Clone, Copy, Debug)]
pub struct OuterShape {
    pub core: CoreStorage,
    pub tau: TableId<F128>,
    pub cycle_point_eq: TableId<F128>,
    pub cycle_suffix_eq: TableId<F128>,
    pub bank_a: [TableId<F128>; 3],
    pub bank_b: [TableId<F128>; 3],
    pub words: TableId<F128>,
    pub flags: TableId<F128>,
    pub patches: TableId<F128>,
    pub log_t: usize,
    pub patch_capacity: usize,
    #[cfg(any(test, feature = "test-utils"))]
    bytes: u64,
}

impl OuterShape {
    /// Declares all working tables and standalone core storage for `spartan.outer`.
    pub fn declare(
        shape: &mut Shape,
        lowered: &LoweredSchedule,
        log_t: usize,
        patch_capacity: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, EngineError> {
        if log_t == 0 || log_t > 28 {
            return Err(EngineError::Shape("spartan.outer log_t out of range"));
        }
        let core = CoreStorage::declare(shape, lowered, live.clone())?;
        let tau_len = ROW_VARS + log_t;
        let (_, _, point_eq_len) = split_point_layout(log_t, false);
        let suffix_eq_len = suffix_fields(log_t).max(2);
        let [a_len, b_len] =
            bank_fields(log_t).ok_or(EngineError::Shape("spartan.outer bank overflow"))?;
        let [_, word_fields, flag_fields, patch_fields] = row_fields(log_t, patch_capacity)
            .ok_or(EngineError::Shape("spartan.outer row table overflow"))?;
        let tau = shape.table(tau_len, live.clone())?;
        let cycle_point_eq = shape.table(point_eq_len, live.clone())?;
        let cycle_suffix_eq = shape.table(suffix_eq_len, live.clone())?;
        let bank_a = [
            shape.table(a_len, live.clone())?,
            shape.table(a_len, live.clone())?,
            shape.table(a_len, live.clone())?,
        ];
        let bank_b = [
            shape.table(b_len, live.clone())?,
            shape.table(b_len, live.clone())?,
            shape.table(b_len, live.clone())?,
        ];
        let words = shape.table(word_fields, live.clone())?;
        let flags = shape.table(flag_fields, live.clone())?;
        let patches = shape.table(patch_fields, live)?;

        #[cfg(any(test, feature = "test-utils"))]
        let bytes = {
            let field_tables = tau_len
                .saturating_add(point_eq_len)
                .saturating_add(suffix_eq_len)
                .saturating_add(3 * a_len)
                .saturating_add(3 * b_len)
                .saturating_add(word_fields)
                .saturating_add(flag_fields)
                .saturating_add(patch_fields)
                .saturating_add(lowered.data_len)
                .saturating_add(ENGINE_PARTIALS_FIELDS);
            let members = (lowered.member_count as u64)
                .saturating_mul((size_of::<MemberState>() + size_of::<TailMember>()) as u64);
            (field_tables as u64)
                .saturating_mul(size_of::<F128>() as u64)
                .saturating_add(
                    (lowered.commands.len() as u64)
                        .saturating_mul(size_of::<EngineCommand>() as u64),
                )
                .saturating_add(size_of::<BatchState>() as u64)
                .saturating_add(members)
        };

        Ok(Self {
            core,
            tau,
            cycle_point_eq,
            cycle_suffix_eq,
            bank_a,
            bank_b,
            words,
            flags,
            patches,
            log_t,
            patch_capacity,
            #[cfg(any(test, feature = "test-utils"))]
            bytes,
        })
    }

    /// Total bytes declared by this outer shape.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Checked read-only flags and sorted irregular patches for `spartan.outer`.
#[derive(Debug)]
pub struct RowPatches {
    flags: DeviceTable<F128>,
    patches: DeviceTable<F128>,
    cycles: usize,
    count: usize,
    resident_words: bool,
}

impl RowPatches {
    /// Seals flags and field-row patches produced together by `bjg_outer_resident`.
    ///
    /// # Safety
    /// The device producer must have initialized the first `cycles` flag bytes
    /// and written `count` patches in strictly increasing cycle order, one for
    /// each cycle flagged `IRREGULAR` and no others. For every regular cycle it
    /// must enforce `A & B == C` and ensure constant-operand flags hold on the
    /// full lane including any right-key correction.
    #[expect(unsafe_code, reason = "admits device-produced flags and patches")]
    pub(crate) unsafe fn on_device(
        flags: DeviceTable<F128>,
        patches: DeviceTable<F128>,
        cycles: usize,
        count: usize,
    ) -> Result<Self, EngineError> {
        if flags.len() < cycles.div_ceil(16)
            || count > cycles
            || count > patches.len() / ROW_PATCH_FIELDS
            || !flags.ctx.same_context(&patches.ctx)
        {
            return Err(EngineError::Shape("invalid resident row patches"));
        }
        Ok(Self {
            flags: flags.into_read_only(),
            patches: patches.into_read_only(),
            cycles,
            count,
            resident_words: true,
        })
    }

    /// Uploads host-built flags and irregular patches for 3-word non-resident tests.
    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    pub(crate) fn upload(
        ctx: &ProofContext,
        [flag_id, patch_id]: [TableId<F128>; 2],
        flags_bytes: &[u8],
        irregular: &[IrregularRows],
    ) -> Result<Self, EngineError> {
        let cycles = flags_bytes.len();
        let mut packed_flags = vec![F128::zero(); cycles.div_ceil(16)];
        for (dst, chunk) in packed_flags.iter_mut().zip(flags_bytes.chunks(16)) {
            let mut bytes = [0u8; 16];
            bytes[..chunk.len()].copy_from_slice(chunk);
            *dst = from_limbs([
                u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0; 8])),
                u64::from_le_bytes(bytes[8..].try_into().unwrap_or([0; 8])),
            ]);
        }
        let mut prev = None;
        let mut patch_fields = Vec::with_capacity(irregular.len() * ROW_PATCH_FIELDS);
        for (cycle, rows) in irregular {
            let cycle = *cycle;
            if cycle >= cycles
                || prev.is_some_and(|p| cycle <= p)
                || flags_bytes.get(cycle).copied().unwrap_or(0) & IRREGULAR == 0
                || rows.iter().any(|lane| lane.len() != LANE_ROWS)
            {
                return Err(EngineError::Shape("invalid host irregular patch table"));
            }
            prev = Some(cycle);
            patch_fields.push(F128::from_raw(cycle as u128));
            patch_fields.extend(rows.iter().flatten().copied());
        }
        let flags = DeviceTable::from_host(ctx, flag_id, &packed_flags)?.into_read_only();
        let patches = if patch_fields.is_empty() {
            ctx.reserve(patch_id, 0)?.into_read_only()
        } else {
            DeviceTable::from_host(ctx, patch_id, &patch_fields)?.into_read_only()
        };
        Ok(Self {
            flags,
            patches,
            cycles,
            count: irregular.len(),
            resident_words: false,
        })
    }

    pub fn flags(&self) -> &DeviceTable<F128> {
        &self.flags
    }

    pub fn patches(&self) -> &DeviceTable<F128> {
        &self.patches
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn resident_words(&self) -> bool {
        self.resident_words
    }
}

/// Device-resident inputs for one `spartan.outer` execution.
#[cfg(feature = "cuda")]
pub struct OuterInputs<'a> {
    pub words: &'a DeviceTable<F128>,
    pub patches: &'a RowPatches,
    pub active_cycles: usize,
    pub tau: &'a [F128],
}

/// Reserved per-run device tables for `spartan.outer`, shared by standalone and joint drivers.
#[cfg(feature = "cuda")]
pub struct OuterTables {
    pub tau: DeviceTable<F128>,
    pub cycle_point_eq: DeviceTable<F128>,
    pub cycle_suffix_eq: DeviceTable<F128>,
    pub bank_a: [DeviceTable<F128>; 3],
    pub bank_b: [DeviceTable<F128>; 3],
    pub active_cycles: usize,
    pub log_t: usize,
    pub tau_host: Vec<F128>,
}

#[cfg(feature = "cuda")]
impl OuterTables {
    /// Uploads `tau` and reserves equality tables and ping-pong banks sized for `active_cycles`.
    pub fn prepare(
        ctx: &ProofContext,
        shape: &OuterShape,
        tau: &[F128],
        active_cycles: usize,
    ) -> Result<Self, EngineError> {
        let log_t = shape.log_t;
        let logical = 1usize << log_t;
        if tau.len() != ROW_VARS + log_t {
            return Err(EngineError::Shape("spartan.outer tau length mismatch"));
        }
        if !active_cycles.is_power_of_two()
            || active_cycles < logical.min(4)
            || active_cycles > logical
        {
            return Err(EngineError::Shape("invalid spartan.outer active_cycles"));
        }
        let tau_dev = DeviceTable::from_host(ctx, shape.tau, tau)?;
        let (_, _, point_eq_len) = split_point_layout(log_t, false);
        let cycle_point_eq = ctx.reserve(shape.cycle_point_eq, point_eq_len)?;
        let cycle_suffix_eq = ctx.reserve(shape.cycle_suffix_eq, suffix_fields(log_t).max(2))?;
        let active_log_t = active_cycles.ilog2() as usize;
        let [a_len, b_len] = bank_fields(active_log_t)
            .ok_or(EngineError::Shape("spartan.outer active bank overflow"))?;
        let bank_a = [
            ctx.reserve(shape.bank_a[0], a_len)?,
            ctx.reserve(shape.bank_a[1], a_len)?,
            ctx.reserve(shape.bank_a[2], a_len)?,
        ];
        let bank_b = [
            ctx.reserve(shape.bank_b[0], b_len)?,
            ctx.reserve(shape.bank_b[1], b_len)?,
            ctx.reserve(shape.bank_b[2], b_len)?,
        ];
        Ok(Self {
            tau: tau_dev,
            cycle_point_eq,
            cycle_suffix_eq,
            bank_a,
            bank_b,
            active_cycles,
            log_t,
            tau_host: tau.to_vec(),
        })
    }
}

/// Stateful native `spartan.outer` round stepper shared by standalone and joint runs.
#[cfg(feature = "cuda")]
pub(crate) struct OuterStepper<'a> {
    tables: &'a OuterTables,
    words: &'a DeviceTable<F128>,
    patches: &'a RowPatches,
    offset: usize,
    pt_lo_bits: u32,
    regular_blocks: u32,
    patch_blocks: u32,
    cycle_windows: Vec<EqWindow>,
    bound_row_slots: [u32; ROW_VARS],
    active_in_a: bool,
}

#[cfg(feature = "cuda")]
impl<'a> OuterStepper<'a> {
    pub(crate) fn new(
        tables: &'a OuterTables,
        words: &'a DeviceTable<F128>,
        patches: &'a RowPatches,
        offset: usize,
    ) -> Result<Self, EngineError> {
        let active = tables.active_cycles;
        let min_word_fields = if patches.resident_words() {
            active
        } else {
            active.saturating_mul(3).div_ceil(2)
        };
        if patches.cycles() < active || words.len() < min_word_fields {
            return Err(EngineError::Shape(
                "spartan.outer words or patches shorter than active_cycles",
            ));
        }
        let (pt_lo_bits, _, _) = split_point_layout(tables.log_t, false);
        let patch_blocks = if patches.count() == 0 {
            0
        } else {
            grid_blocks(patches.count() as u64).min(MAX_PATCH_BLOCKS)
        };
        let regular_blocks = tiled_blocks(active as u64, pt_lo_bits).min(MAX_BLOCKS - patch_blocks);
        Ok(Self {
            tables,
            words,
            patches,
            offset,
            pt_lo_bits,
            regular_blocks,
            patch_blocks,
            cycle_windows: suffix_windows(tables.log_t),
            bound_row_slots: [ABSENT; ROW_VARS],
            active_in_a: true,
        })
    }

    pub(crate) fn bank_ready_round(&self) -> usize {
        self.offset + ROW_VARS + self.tables.log_t.min(DECODED_CYCLES)
    }

    pub(crate) fn active_gruen_rounds(&self) -> usize {
        ROW_VARS + self.tables.active_cycles.ilog2() as usize
    }

    /// Builds `cycle_point_eq` and `cycle_suffix_eq` on device from `tau[6..6+log_t]`.
    pub(crate) fn prepare_eq(&self, session: &mut BatchSession<'_>) -> Result<(), EngineError> {
        let src = EqSource::Table {
            table: &self.tables.tau,
            offset: ROW_VARS,
        };
        let bits = self.tables.log_t as u32;
        session.build_eq(
            src,
            &self.tables.cycle_point_eq,
            bits,
            EqMode::SplitPoint {
                lo_bits: self.pt_lo_bits,
            },
            None,
        )?;
        session.build_eq(
            src,
            &self.tables.cycle_suffix_eq,
            bits,
            EqMode::SuffixWindows,
            None,
        )
    }

    /// Runs member 0's single round at `batch_round` (in `offset..offset+6+log_t`).
    pub(crate) fn run_round(
        &mut self,
        session: &mut BatchSession<'_>,
        batch_round: usize,
        reset_wire: bool,
        finish_round: bool,
    ) -> Result<(), EngineError> {
        let local = batch_round
            .checked_sub(self.offset)
            .ok_or(EngineError::Shape("outer round before member offset"))?;
        let log_t = self.tables.log_t;
        let decoded = log_t.min(DECODED_CYCLES);

        if local < ROW_VARS {
            let mut bound5 = [ABSENT; ROW_VARS - 1];
            bound5[..local].copy_from_slice(&self.bound_row_slots[..local]);
            let resident_zero =
                local == 0 && self.patches.resident_words() && self.patches.count() == 0;
            let need_at_one = !resident_zero && self.tables.tau_host[local] == F128::zero();
            let total_blocks = self.regular_blocks + self.patch_blocks;
            let sink_spec = ExternalSinkSpec {
                member_idx: 0,
                batch_round,
                member_degree: 3,
                mode: ExternalSinkMode::GruenCubic {
                    tau: &self.tables.tau,
                    at_one: need_at_one,
                },
                reset_wire,
                finish_round,
                blocks: total_blocks,
            };
            let accesses = [
                TableAccess::read(self.words),
                TableAccess::read(self.patches.flags()),
                TableAccess::read(self.patches.patches()),
                TableAccess::read(&self.tables.cycle_point_eq),
            ];
            let resident_words = if resident_zero {
                2
            } else {
                u32::from(self.patches.resident_words())
            };
            // SAFETY: every pointer in `OuterRowsArgs` comes from `ext` over verified tables.
            unsafe {
                session.launch_external("bje_outer_rows", Some(sink_spec), &accesses, |ext| {
                    let sink = ext
                        .sink()
                        .ok_or(EngineError::Shape("missing outer rows sink"))?;
                    let patches = if self.patches.count() == 0 {
                        ptr::null()
                    } else {
                        ext.input(self.patches.patches())?
                    };
                    let args = OuterRowsArgs {
                        words: ext.input(self.words)?,
                        flags: ext.input(self.patches.flags())?,
                        patches,
                        cycle_eq: ext.input(&self.tables.cycle_point_eq)?,
                        eq_lo_offset: 0,
                        eq_hi_offset: 1u64 << self.pt_lo_bits,
                        cycles: self.tables.active_cycles as u64,
                        patch_count: self.patches.count() as u64,
                        eq_lo_bits: self.pt_lo_bits,
                        round: local as u32,
                        regular_blocks: self.regular_blocks,
                        patch_blocks: self.patch_blocks,
                        resident_words,
                        bound_slots: bound5,
                        sink,
                    };
                    Ok(ops::bje_outer_rows(&raw const args, ext.stream()))
                })?;
            }
            self.bound_row_slots[local] = session
                .lowered()
                .round_challenge_slot(batch_round)
                .ok_or(EngineError::Shape("missing outer row challenge slot"))?;
            return Ok(());
        }

        let c = local - ROW_VARS;
        let win = *self
            .cycle_windows
            .get(c)
            .ok_or(EngineError::Shape("outer cycle round out of bounds"))?;
        let at_one = self.tables.tau_host[local] == F128::zero();

        if c < decoded {
            let pairs = (self.tables.active_cycles as u64) >> (c + 1);
            let write_bank = c + 1 == decoded;
            let blocks = tiled_blocks(pairs, win.lo_bits);
            let challenge_slot = if c == 0 {
                ABSENT
            } else {
                session
                    .lowered()
                    .round_challenge_slot(self.offset + ROW_VARS)
                    .ok_or(EngineError::Shape("missing cycle 0 challenge slot"))?
            };
            let sink_spec = ExternalSinkSpec {
                member_idx: 0,
                batch_round,
                member_degree: 3,
                mode: ExternalSinkMode::GruenCubic {
                    tau: &self.tables.tau,
                    at_one,
                },
                reset_wire,
                finish_round,
                blocks,
            };
            let mut accesses = Vec::with_capacity(if write_bank { 7 } else { 4 });
            accesses.extend([
                TableAccess::read(self.words),
                TableAccess::read(self.patches.flags()),
                TableAccess::read(self.patches.patches()),
                TableAccess::read(&self.tables.cycle_suffix_eq),
            ]);
            if write_bank {
                accesses.extend([
                    TableAccess::write(&self.tables.bank_a[0]),
                    TableAccess::write(&self.tables.bank_a[1]),
                    TableAccess::write(&self.tables.bank_a[2]),
                ]);
            }
            // SAFETY: every pointer in `OuterDecodeArgs` comes from `ext` over verified tables.
            unsafe {
                session.launch_external("bje_outer_decode", Some(sink_spec), &accesses, |ext| {
                    let sink = ext
                        .sink()
                        .ok_or(EngineError::Shape("missing outer decode sink"))?;
                    let patches = if self.patches.count() == 0 {
                        ptr::null()
                    } else {
                        ext.input(self.patches.patches())?
                    };
                    let out = if write_bank {
                        [
                            ext.output(&self.tables.bank_a[0])?,
                            ext.output(&self.tables.bank_a[1])?,
                            ext.output(&self.tables.bank_a[2])?,
                        ]
                    } else {
                        [ptr::null_mut(); 3]
                    };
                    let args = OuterDecodeArgs {
                        words: ext.input(self.words)?,
                        flags: ext.input(self.patches.flags())?,
                        patches,
                        eq: ext.input(&self.tables.cycle_suffix_eq)?,
                        out,
                        eq_lo_offset: win.lo_offset,
                        eq_hi_offset: win.hi_offset,
                        cycles: self.tables.active_cycles as u64,
                        patch_count: self.patches.count() as u64,
                        pairs,
                        eq_lo_bits: win.lo_bits,
                        cycle_round: c as u32,
                        challenge_slot,
                        resident_words: u32::from(self.patches.resident_words()),
                        bound_slots: self.bound_row_slots,
                        sink,
                    };
                    Ok(ops::bje_outer_decode(&raw const args, ext.stream()))
                })?;
            }
            return Ok(());
        }

        let active_log_t = self.tables.active_cycles.ilog2() as usize;
        let zero_high = c >= active_log_t;
        let pairs = if zero_high {
            1
        } else {
            1u64 << (active_log_t - 1 - c)
        };
        let blocks = if zero_high { 1 } else { grid_blocks(pairs) };
        let (from_bank, to_bank) = if self.active_in_a {
            (&self.tables.bank_a, &self.tables.bank_b)
        } else {
            (&self.tables.bank_b, &self.tables.bank_a)
        };
        let from_refs = [&from_bank[0], &from_bank[1], &from_bank[2]];
        let to_refs = [&to_bank[0], &to_bank[1], &to_bank[2]];
        session.run_fused_round(&FusedRoundSpec {
            member_idx: 0,
            batch_round,
            summand: SummandKind::SpartanOuter,
            from: &from_refs,
            to: Some(&to_refs),
            pairs,
            bind_prev: true,
            gruen: Some(FusedGruenSpec {
                tau: &self.tables.tau,
                eq: &self.tables.cycle_suffix_eq,
                window: win,
                at_one,
                zero_high,
            }),
            reset_wire,
            finish_round,
            blocks: Some(blocks),
        })?;
        self.active_in_a = !self.active_in_a;
        Ok(())
    }

    /// Runs member 0 through `bje_tail_run` across `tail_start..total_rounds`
    /// and emits `[az, bz, cz]` into computed outputs `0..3`.
    pub(crate) fn run_tail(
        &self,
        session: &mut BatchSession<'_>,
        tail_start: usize,
        inline_post: bool,
    ) -> Result<(), EngineError> {
        let local_start = tail_start
            .checked_sub(self.offset)
            .ok_or(EngineError::Shape("tail start before outer member offset"))?;
        let c0 = local_start
            .checked_sub(ROW_VARS)
            .ok_or(EngineError::Shape("tail start inside row rounds"))?;
        let active_log_t = self.tables.active_cycles.ilog2() as usize;
        let pairs = if c0 >= active_log_t {
            1
        } else {
            1u32 << (active_log_t - 1 - c0)
        };
        let bank_a = [
            &self.tables.bank_a[0],
            &self.tables.bank_a[1],
            &self.tables.bank_a[2],
        ];
        let bank_b = [
            &self.tables.bank_b[0],
            &self.tables.bank_b[1],
            &self.tables.bank_b[2],
        ];
        let spec = TailMemberSpec {
            member_idx: 0,
            summand: SummandKind::SpartanOuter,
            bank_a: &bank_a,
            bank_b: &bank_b,
            active_in_a: self.active_in_a,
            pairs,
            needs_entry_bind: true,
            gruen: Some(TailGruenSpec {
                tau: &self.tables.tau,
                eq: &self.tables.cycle_suffix_eq,
                windows: self
                    .cycle_windows
                    .get(c0..)
                    .ok_or(EngineError::Shape("tail cycle window out of bounds"))?,
                active_log_t: (ROW_VARS + active_log_t) as u32,
            }),
            terminal: Some(TailTerminalSpec {
                first_output: 0,
                first_col: 0,
                lanes: OUTER_OUTPUTS as u32,
                extra: None,
            }),
        };
        session.run_tail(tail_start, &[spec], inline_post)
    }

    /// Emits terminal `[az, bz, cz]` into computed outputs `first_output..first_output+3`
    /// when all rounds ran outside `bje_tail_run`.
    pub(crate) fn run_terminal(
        &self,
        session: &mut BatchSession<'_>,
        first_output: usize,
    ) -> Result<(), EngineError> {
        let bank = if self.active_in_a {
            &self.tables.bank_a
        } else {
            &self.tables.bank_b
        };
        let last_round = self.offset + ROW_VARS + self.tables.log_t - 1;
        let accesses = [
            TableAccess::read(&bank[0]),
            TableAccess::read(&bank[1]),
            TableAccess::read(&bank[2]),
        ];
        // SAFETY: `bank` tables, `challenge`, and output slots are validated by `ext`.
        unsafe {
            session.launch_external("bje_outer_terminal", None, &accesses, |ext| {
                let args = OuterTerminalArgs {
                    bank: [
                        ext.input(&bank[0])?,
                        ext.input(&bank[1])?,
                        ext.input(&bank[2])?,
                    ],
                    challenge: ext.challenge_ptr(last_round)?,
                    out: ext.output_slot_ptr(first_output, OUTER_OUTPUTS)?,
                };
                Ok(ops::bje_outer_terminal(&raw const args, ext.stream()))
            })
        }
    }
}

/// Interpolates `degree + 1` BitZ sparse evaluation samples at `src` into natural
/// monomials and submits them directly to `ext.sink()`.
///
/// # Safety
/// `src` must point to at least `sink.member_degree + 1` device `F128` elements
/// leased through `ext` on `ext.stream()`.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn outer_sparse_sink(
    ext: &ExternalLaunch<'_>,
    src: *const c_void,
    matrix: &[[[u64; 2]; MAX_DEGREE + 1]; MAX_DEGREE + 1],
) -> Result<i32, EngineError> {
    let sink = ext
        .sink()
        .ok_or(EngineError::Shape("missing direct sink for sparse member"))?;
    let args = OuterSparseSinkArgs {
        matrix: *matrix,
        src,
        sink,
    };
    // SAFETY: forwarded from caller contract; `sink` is checked by `BatchSession`.
    Ok(unsafe { ops::bje_outer_sparse_sink(&raw const args, ext.stream()) })
}

/// Converts an omitted-linear unscaled polynomial `[c_0, c_2, ..., c_d, c_1]` at `src`
/// into natural monomials and submits it directly to `ext.sink()`.
///
/// # Safety
/// `src` must point to at least `sink.member_degree + 1` device `F128` elements
/// leased through `ext` on `ext.stream()`.
#[cfg(feature = "cuda")]
pub(crate) unsafe fn outer_omitted_to_sink(
    ext: &ExternalLaunch<'_>,
    src: *const c_void,
) -> Result<i32, EngineError> {
    let sink = ext
        .sink()
        .ok_or(EngineError::Shape("missing direct sink for omitted poly"))?;
    let args = OuterOmittedSinkArgs { src, sink };
    // SAFETY: forwarded from caller contract; `sink` is checked by `BatchSession`.
    Ok(unsafe { ops::bje_outer_omitted_to_sink(&raw const args, ext.stream()) })
}

/// Runs standalone `spartan.outer` on the batch engine and returns the transcript [`Run`].
#[cfg(feature = "cuda")]
pub fn run_spartan_outer(
    ctx: &ProofContext,
    shape: &OuterShape,
    lowered: &LoweredSchedule,
    start: &EndState,
    values: &Values,
    inputs: &OuterInputs<'_>,
) -> Result<Run, EngineError> {
    let log_t = shape.log_t;
    let decl = spartan_outer_decl(log_t);
    let tables = OuterTables::prepare(ctx, shape, inputs.tau, inputs.active_cycles)?;
    let mut stepper = OuterStepper::new(&tables, inputs.words, inputs.patches, 0)?;

    let mut session = BatchSession::start(ctx, shape.core, &decl, lowered, start, values)?;
    session.run_prefix()?;
    stepper.prepare_eq(&mut session)?;

    let total = ROW_VARS + log_t;
    let tail_start = compute_tail_start(
        &decl,
        lowered,
        &[stepper.bank_ready_round()],
        &[stepper.active_gruen_rounds()],
    );

    for batch_round in 0..tail_start {
        stepper.run_round(&mut session, batch_round, true, true)?;
        session.run_round_grinds(batch_round)?;
    }

    if tail_start < total {
        let inline_post = lowered.can_inline_post();
        stepper.run_tail(&mut session, tail_start, inline_post)?;
        if !inline_post {
            session.run_post()?;
        }
    } else {
        stepper.run_terminal(&mut session, 0)?;
        session.run_post()?;
    }
    session.finish()
}

#[cfg(feature = "cuda")]
fn tiled_blocks(work: u64, lo_bits: u32) -> u32 {
    let base = grid_blocks(work);
    let lo_size = 1u64 << lo_bits;
    if lo_bits >= 8 && (work & (lo_size - 1)) == 0 {
        let tiles = (work >> lo_bits).max(1) as u32;
        base.min(tiles).max(1)
    } else {
        base
    }
}
