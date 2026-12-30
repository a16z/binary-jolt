//! Engine-driven `spartan.outer` tables, checked row patches, and round stepper
//! over `cuda/engine/outer.cu` and `cuda/engine/round.cu`.

use std::ops::RangeInclusive;

#[cfg(all(test, feature = "cuda"))]
use binary_jolt_kernels::outer::lane_rows::{IrregularRows, IRREGULAR};
use jolt_field::F128;

use super::decl::{shape_error, MemberSpec, SummandKind};
use super::define_tables;
use super::ffi::ROW_VARS;
use super::plan::{split_point_layout, suffix_fields};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, Shape};
#[cfg(all(test, feature = "cuda"))]
use crate::device::{ProofContext, TableId};

/// Row variables bound first by `spartan.outer`.
pub const OUTER_ROW_VARS: usize = ROW_VARS;
/// Rows per cycle in the `spartan.outer` lane (`2^6 = 64`).
pub const LANE_ROWS: usize = 1 << ROW_VARS;
/// Fields per irregular cycle patch: `[cycle_index, A[64], B[64], C[64]]`.
pub const ROW_PATCH_FIELDS: usize = 1 + 3 * LANE_ROWS;
/// Terminal claims emitted by `spartan.outer` (`[az, bz, cz]`).
pub const OUTER_OUTPUTS: usize = 3;

define_tables! {
    pub struct OuterTables / OuterLive / OuterLens {
        tau: F128,
        cycle_point_eq: F128,
        cycle_suffix_eq: F128,
        bank_a: [F128; 3],
        bank_b: [F128; 3],
        id_only words: F128,
        id_only flags: F128,
        id_only patches: F128,
    }
}

/// Fields of the row inputs at `log_t` with `patches` irregular cycles:
/// `[cycles, words, flags, patches]`.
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
pub fn bank_fields(log_t: usize) -> Option<[usize; 2]> {
    let cycles = 1usize.checked_shl(u32::try_from(log_t).ok()?)?;
    Some([(cycles / 2).max(2), (cycles / 4).max(2)])
}

/// Builds the [`MemberSpec`] for native `spartan.outer` at `offset` in a batch.
pub fn outer_member_spec(offset: usize, log_t: usize) -> MemberSpec {
    MemberSpec::gruen(
        offset,
        OUTER_ROW_VARS + log_t,
        SummandKind::SpartanOuter,
        true,
    )
}

impl OuterTables {
    /// Declares all `spartan.outer` working tables at `log_t` with `patch_capacity`.
    pub fn declare_for_log_t(
        shape: &mut Shape,
        log_t: usize,
        patch_capacity: usize,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        if log_t == 0 || log_t > 28 {
            return Err(shape_error("spartan.outer log_t out of range"));
        }
        let tau = OUTER_ROW_VARS + log_t;
        let (_, _, cycle_point_eq) = split_point_layout(log_t, false);
        let cycle_suffix_eq = suffix_fields(log_t).max(2);
        let [bank_a, bank_b] =
            bank_fields(log_t).ok_or_else(|| shape_error("spartan.outer bank overflow"))?;
        let [_, words, flags, patches] = row_fields(log_t, patch_capacity)
            .ok_or_else(|| shape_error("spartan.outer row table overflow"))?;
        Self::declare(
            shape,
            live,
            OuterLens {
                tau,
                cycle_point_eq,
                cycle_suffix_eq,
                bank_a,
                bank_b,
                words,
                flags,
                patches,
            },
        )
    }
}

/// Checked read-only flags, sorted irregular patches, and optional deferred device
/// status word for `spartan.outer`.
#[derive(Debug)]
pub struct RowPatches {
    flags: DeviceTable<F128>,
    patches: DeviceTable<F128>,
    status: Option<DeviceTable<F128>>,
    cycles: usize,
    count: usize,
}

impl RowPatches {
    /// Seals device-produced flags, patches, and deferred status word from `bjg_outer_resident`.
    ///
    /// # Safety
    /// The device producer must initialize the first `cycles` flag bytes on the same stream,
    /// write the exact emitted patch count (or nonzero high-word fault) into `status[0]`, and
    /// emit at most `limit` sorted patches. The caller must verify `status[0] <= limit` before
    /// publishing the proof.
    #[expect(
        unsafe_code,
        reason = "admits device-produced flags, patches, and deferred status"
    )]
    pub(crate) unsafe fn on_device_deferred(
        flags: DeviceTable<F128>,
        patches: DeviceTable<F128>,
        status: DeviceTable<F128>,
        cycles: usize,
        limit: usize,
    ) -> Result<Self, ScheduleError> {
        if flags.len() < cycles.div_ceil(16)
            || status.is_empty()
            || limit > cycles
            || limit > patches.len() / ROW_PATCH_FIELDS
            || !flags.ctx.same_context(&patches.ctx)
            || !flags.ctx.same_context(&status.ctx)
        {
            return Err(shape_error("invalid deferred resident row patches"));
        }
        Ok(Self {
            flags: flags.into_read_only(),
            patches: patches.into_read_only(),
            status: Some(status.into_read_only()),
            cycles,
            count: limit,
        })
    }

    /// Seals flags and patches whose count has already been verified on host.
    ///
    /// # Safety
    /// `flags` must cover `cycles` bytes and `patches` must contain `count` sorted patches
    /// matching every `IRREGULAR` flag byte and no others.
    #[cfg(all(test, feature = "cuda"))]
    #[expect(unsafe_code, reason = "admits device-produced flags and patches")]
    pub(crate) unsafe fn on_device(
        flags: DeviceTable<F128>,
        patches: DeviceTable<F128>,
        cycles: usize,
        count: usize,
    ) -> Result<Self, ScheduleError> {
        if flags.len() < cycles.div_ceil(16)
            || count > cycles
            || count > patches.len() / ROW_PATCH_FIELDS
            || !flags.ctx.same_context(&patches.ctx)
        {
            return Err(shape_error("invalid resident row patches"));
        }
        Ok(Self {
            flags: flags.into_read_only(),
            patches: patches.into_read_only(),
            status: None,
            cycles,
            count,
        })
    }

    /// Uploads host flag bytes and irregular patches into planned device tables.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn upload(
        ctx: &ProofContext,
        [flag_id, patch_id]: [TableId<F128>; 2],
        flags: &[u8],
        irregular: &[IrregularRows],
    ) -> Result<Self, ScheduleError> {
        let flagged = flags.iter().filter(|&&f| f & IRREGULAR != 0).count();
        let valid = flagged == irregular.len()
            && irregular.is_sorted_by(|(a, _), (b, _)| a < b)
            && irregular.iter().all(|(cycle, rows)| {
                *cycle < flags.len()
                    && flags.get(*cycle) == Some(&IRREGULAR)
                    && rows.iter().all(|row| row.len() == LANE_ROWS)
            });
        if !valid {
            return Err(shape_error("invalid host row patches"));
        }
        let mut packed = Vec::with_capacity(irregular.len() * ROW_PATCH_FIELDS);
        for (cycle, rows) in irregular {
            packed.push(F128::from_raw(*cycle as u128));
            for lane in rows {
                packed.extend_from_slice(lane);
            }
        }
        let flag_table = ctx.reserve(flag_id, flags.len().div_ceil(16))?;
        ctx.stage_table(&flag_table, flags)?;
        let patch_table = DeviceTable::from_host(ctx, patch_id, &packed)?;
        Ok(Self {
            flags: flag_table.into_read_only(),
            patches: patch_table.into_read_only(),
            status: None,
            cycles: flags.len(),
            count: irregular.len(),
        })
    }

    pub fn flags(&self) -> &DeviceTable<F128> {
        &self.flags
    }

    pub fn patches(&self) -> &DeviceTable<F128> {
        &self.patches
    }

    pub fn status(&self) -> Option<&DeviceTable<F128>> {
        self.status.as_ref()
    }

    pub fn cycles(&self) -> usize {
        self.cycles
    }

    pub fn patch_limit(&self) -> usize {
        self.count
    }
}

#[cfg(feature = "cuda")]
mod runtime {
    use std::ptr;

    use jolt_field::{Zero, F128};

    use super::{bank_fields, OuterLive, OuterTables, RowPatches, OUTER_OUTPUTS, OUTER_ROW_VARS};
    use crate::device::engine::decl::{shape_error, SummandKind};
    use crate::device::engine::ffi::{
        ops, OuterDecodeArgs, OuterRowsArgs, OuterTerminalArgs, ABSENT,
    };
    use crate::device::engine::plan::{
        compute_tail_start, grid_blocks, split_point_layout, suffix_windows, EqWindow,
        BLOCK_THREADS, MAX_BLOCKS,
    };
    use crate::device::engine::runner::{
        BatchSession, EqMode, EqSource, ExternalSinkMode, ExternalSinkSpec, FusedGruenSpec,
        FusedRoundSpec, MemberHooks, RoundStep, TableAccess, TailGruenSpec, TailMemberSpec,
        TailTerminalSpec,
    };
    use crate::device::schedule::ScheduleError;
    use crate::device::{DeviceTable, ProofContext};

    const DECODED_CYCLES: usize = 2;
    const MAX_PATCH_BLOCKS: u32 = 256;

    /// Reserved per-run tables for `spartan.outer`, shared by standalone and joint batches.
    pub struct OuterRunTables {
        pub live: OuterLive,
        pub active_cycles: usize,
        pub log_t: usize,
        pub tau_host: Vec<F128>,
    }

    impl OuterRunTables {
        /// Uploads `tau` and reserves equality tables and ping-pong banks sized for `active_cycles`.
        pub fn prepare(
            ctx: &ProofContext,
            tables: &OuterTables,
            log_t: usize,
            tau: &[F128],
            active_cycles: usize,
        ) -> Result<Self, ScheduleError> {
            let logical = 1usize
                .checked_shl(u32::try_from(log_t).map_err(|_| shape_error("invalid log_t"))?)
                .ok_or_else(|| shape_error("spartan.outer log_t overflow"))?;
            if tau.len() != OUTER_ROW_VARS + log_t {
                return Err(shape_error("spartan.outer tau length mismatch"));
            }
            if !active_cycles.is_power_of_two()
                || active_cycles < logical.min(4)
                || active_cycles > logical
            {
                return Err(shape_error("invalid spartan.outer active_cycles"));
            }
            let active_log_t = active_cycles.ilog2() as usize;
            let [a_len, b_len] = bank_fields(active_log_t)
                .ok_or_else(|| shape_error("spartan.outer active bank overflow"))?;
            let live = tables.reserve(ctx, |lens| {
                lens.bank_a = a_len;
                lens.bank_b = b_len;
            })?;
            ctx.write_host(&live.tau, tau)?;
            Ok(Self {
                live,
                active_cycles,
                log_t,
                tau_host: tau.to_vec(),
            })
        }
    }

    /// Stateful native `spartan.outer` round stepper shared by standalone and joint runs.
    pub struct OuterStepper<'a> {
        tables: &'a OuterRunTables,
        words: &'a DeviceTable<F128>,
        patches: &'a RowPatches,
        offset: usize,
        pt_lo_bits: u32,
        regular_blocks: u32,
        patch_blocks: u32,
        cycle_windows: Vec<EqWindow>,
        bound_row_slots: [u32; OUTER_ROW_VARS],
        active_in_a: bool,
    }

    impl<'a> OuterStepper<'a> {
        pub fn new(
            tables: &'a OuterRunTables,
            words: &'a DeviceTable<F128>,
            patches: &'a RowPatches,
            offset: usize,
        ) -> Result<Self, ScheduleError> {
            let active = tables.active_cycles;
            if patches.cycles() < active || words.len() < active {
                return Err(shape_error(
                    "spartan.outer words or patches shorter than active_cycles",
                ));
            }
            let (pt_lo_bits, _, _) = split_point_layout(tables.log_t, false);
            let patch_blocks = if patches.patch_limit() == 0 {
                0
            } else {
                grid_blocks(patches.patch_limit() as u64).min(MAX_PATCH_BLOCKS)
            };
            let regular_blocks =
                tiled_blocks(active as u64, pt_lo_bits).min(MAX_BLOCKS - patch_blocks);
            Ok(Self {
                tables,
                words,
                patches,
                offset,
                pt_lo_bits,
                regular_blocks,
                patch_blocks,
                cycle_windows: suffix_windows(tables.log_t),
                bound_row_slots: [ABSENT; OUTER_ROW_VARS],
                active_in_a: true,
            })
        }

        pub fn bank_ready_round(&self) -> usize {
            self.offset + OUTER_ROW_VARS + self.tables.log_t.min(DECODED_CYCLES)
        }

        pub fn active_gruen_rounds(&self) -> usize {
            OUTER_ROW_VARS + self.tables.active_cycles.ilog2() as usize
        }

        /// Builds `cycle_point_eq` and `cycle_suffix_eq` on device from `tau[6..6+log_t]`.
        pub fn prepare_eq(&self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
            let src = EqSource::Table {
                table: &self.tables.live.tau,
                offset: OUTER_ROW_VARS,
            };
            let bits = self.tables.log_t as u32;
            session.build_eq(
                src,
                &self.tables.live.cycle_point_eq,
                bits,
                EqMode::SplitPoint {
                    lo_bits: self.pt_lo_bits,
                },
                None,
            )?;
            session.build_eq(
                src,
                &self.tables.live.cycle_suffix_eq,
                bits,
                EqMode::SuffixWindows,
                None,
            )
        }

        /// Runs member 0's single round at `batch_round` (in `offset..offset+6+log_t`).
        pub fn run_round(
            &mut self,
            session: &mut BatchSession<'_>,
            batch_round: usize,
            reset_wire: bool,
            finish_round: bool,
        ) -> Result<(), ScheduleError> {
            let local = batch_round
                .checked_sub(self.offset)
                .ok_or_else(|| shape_error("outer round before member offset"))?;
            let log_t = self.tables.log_t;
            let decoded = log_t.min(DECODED_CYCLES);

            if local < OUTER_ROW_VARS {
                let mut bound5 = [ABSENT; OUTER_ROW_VARS - 1];
                bound5[..local].copy_from_slice(&self.bound_row_slots[..local]);
                let need_at_one = self.tables.tau_host[local] == F128::zero();
                let total_blocks = self.regular_blocks + self.patch_blocks;
                let sink_spec = ExternalSinkSpec {
                    member_idx: 0,
                    batch_round,
                    member_degree: 3,
                    mode: ExternalSinkMode::GruenCubic {
                        tau: &self.tables.live.tau,
                        at_one: need_at_one,
                    },
                    preweighted: false,
                    reset_wire,
                    finish_round,
                    blocks: total_blocks,
                };
                let mut accesses = Vec::with_capacity(5);
                accesses.extend([
                    TableAccess::read(self.words),
                    TableAccess::read(self.patches.flags()),
                    TableAccess::read(self.patches.patches()),
                    TableAccess::read(&self.tables.live.cycle_point_eq),
                ]);
                if let Some(status) = self.patches.status() {
                    accesses.push(TableAccess::read(status));
                }
                // SAFETY: every pointer in `OuterRowsArgs` comes from `ext` over verified tables.
                unsafe {
                    session.launch_external(
                        "bje_outer_rows",
                        Some(sink_spec),
                        &accesses,
                        |ext| {
                            let sink = ext
                                .sink()
                                .ok_or_else(|| shape_error("missing outer rows sink"))?;
                            let patches = if self.patches.patch_limit() == 0 {
                                ptr::null()
                            } else {
                                ext.input(self.patches.patches())?
                            };
                            let status = match self.patches.status() {
                                Some(tbl) => ext.input(tbl)?,
                                None => ptr::null(),
                            };
                            let args = OuterRowsArgs {
                                words: ext.input(self.words)?,
                                flags: ext.input(self.patches.flags())?,
                                patches,
                                status,
                                cycle_eq: ext.input(&self.tables.live.cycle_point_eq)?,
                                eq_lo_offset: 0,
                                eq_hi_offset: 1u64 << self.pt_lo_bits,
                                cycles: self.tables.active_cycles as u64,
                                patch_count: self.patches.patch_limit() as u64,
                                eq_lo_bits: self.pt_lo_bits,
                                round: local as u32,
                                regular_blocks: self.regular_blocks,
                                patch_blocks: self.patch_blocks,
                                bound_slots: bound5,
                                pad: 0,
                                sink,
                            };
                            Ok(ops::bje_outer_rows(&raw const args, ext.stream()))
                        },
                    )?;
                }
                self.bound_row_slots[local] =
                    session
                        .lowered()
                        .round_challenge_slot(batch_round)
                        .ok_or_else(|| shape_error("missing outer row challenge slot"))?;
                return Ok(());
            }

            let c = local - OUTER_ROW_VARS;
            let win = *self
                .cycle_windows
                .get(c)
                .ok_or_else(|| shape_error("outer cycle round out of bounds"))?;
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
                        .round_challenge_slot(self.offset + OUTER_ROW_VARS)
                        .ok_or_else(|| shape_error("missing cycle 0 challenge slot"))?
                };
                let sink_spec = ExternalSinkSpec {
                    member_idx: 0,
                    batch_round,
                    member_degree: 3,
                    mode: ExternalSinkMode::GruenCubic {
                        tau: &self.tables.live.tau,
                        at_one,
                    },
                    preweighted: false,
                    reset_wire,
                    finish_round,
                    blocks,
                };
                let mut accesses = Vec::with_capacity(if write_bank { 8 } else { 5 });
                accesses.extend([
                    TableAccess::read(self.words),
                    TableAccess::read(self.patches.flags()),
                    TableAccess::read(self.patches.patches()),
                    TableAccess::read(&self.tables.live.cycle_suffix_eq),
                ]);
                if let Some(status) = self.patches.status() {
                    accesses.push(TableAccess::read(status));
                }
                if write_bank {
                    accesses.extend([
                        TableAccess::write(&self.tables.live.bank_a[0]),
                        TableAccess::write(&self.tables.live.bank_a[1]),
                        TableAccess::write(&self.tables.live.bank_a[2]),
                    ]);
                }
                // SAFETY: every pointer in `OuterDecodeArgs` comes from `ext` over verified tables.
                unsafe {
                    session.launch_external(
                        "bje_outer_decode",
                        Some(sink_spec),
                        &accesses,
                        |ext| {
                            let sink = ext
                                .sink()
                                .ok_or_else(|| shape_error("missing outer decode sink"))?;
                            let patches = if self.patches.patch_limit() == 0 {
                                ptr::null()
                            } else {
                                ext.input(self.patches.patches())?
                            };
                            let status = match self.patches.status() {
                                Some(tbl) => ext.input(tbl)?,
                                None => ptr::null(),
                            };
                            let out = if write_bank {
                                [
                                    ext.output(&self.tables.live.bank_a[0])?,
                                    ext.output(&self.tables.live.bank_a[1])?,
                                    ext.output(&self.tables.live.bank_a[2])?,
                                ]
                            } else {
                                [ptr::null_mut(); 3]
                            };
                            let args = OuterDecodeArgs {
                                words: ext.input(self.words)?,
                                flags: ext.input(self.patches.flags())?,
                                patches,
                                status,
                                eq: ext.input(&self.tables.live.cycle_suffix_eq)?,
                                out,
                                eq_lo_offset: win.lo_offset,
                                eq_hi_offset: win.hi_offset,
                                cycles: self.tables.active_cycles as u64,
                                patch_count: self.patches.patch_limit() as u64,
                                pairs,
                                eq_lo_bits: win.lo_bits,
                                cycle_round: c as u32,
                                challenge_slot,
                                bound_slots: self.bound_row_slots,
                                pad: 0,
                                sink,
                            };
                            Ok(ops::bje_outer_decode(&raw const args, ext.stream()))
                        },
                    )?;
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
                (&self.tables.live.bank_a, &self.tables.live.bank_b)
            } else {
                (&self.tables.live.bank_b, &self.tables.live.bank_a)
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
                    tau: &self.tables.live.tau,
                    eq: &self.tables.live.cycle_suffix_eq,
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
        pub fn run_tail(
            &self,
            session: &mut BatchSession<'_>,
            tail_start: usize,
            inline_post: bool,
        ) -> Result<(), ScheduleError> {
            let local_start = tail_start
                .checked_sub(self.offset)
                .ok_or_else(|| shape_error("tail start before outer member offset"))?;
            let c0 = local_start
                .checked_sub(OUTER_ROW_VARS)
                .ok_or_else(|| shape_error("tail start inside row rounds"))?;
            let active_log_t = self.tables.active_cycles.ilog2() as usize;
            let pairs = if c0 >= active_log_t {
                1
            } else {
                1u32 << (active_log_t - 1 - c0)
            };
            let bank_a = [
                &self.tables.live.bank_a[0],
                &self.tables.live.bank_a[1],
                &self.tables.live.bank_a[2],
            ];
            let bank_b = [
                &self.tables.live.bank_b[0],
                &self.tables.live.bank_b[1],
                &self.tables.live.bank_b[2],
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
                    tau: &self.tables.live.tau,
                    eq: &self.tables.live.cycle_suffix_eq,
                    windows: self
                        .cycle_windows
                        .get(c0..)
                        .ok_or_else(|| shape_error("tail cycle window out of bounds"))?,
                    active_log_t: (OUTER_ROW_VARS + active_log_t) as u32,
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
        pub fn run_terminal(
            &self,
            session: &mut BatchSession<'_>,
            first_output: usize,
        ) -> Result<(), ScheduleError> {
            let bank = if self.active_in_a {
                &self.tables.live.bank_a
            } else {
                &self.tables.live.bank_b
            };
            let last_round = self.offset + OUTER_ROW_VARS + self.tables.log_t - 1;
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

    /// [`MemberHooks`] implementation for standalone `spartan.outer`.
    pub struct StandaloneOuterHooks<'a> {
        pub stepper: OuterStepper<'a>,
    }

    impl MemberHooks for StandaloneOuterHooks<'_> {
        type Error = ScheduleError;

        fn prepare(&mut self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
            self.stepper.prepare_eq(session)
        }

        fn tail_start(&self, session: &BatchSession<'_>) -> usize {
            let ready = [self.stepper.bank_ready_round()];
            let active = [self.stepper.active_gruen_rounds()];
            compute_tail_start(session.lowered(), &ready, &active)
        }

        fn run_round(
            &mut self,
            session: &mut BatchSession<'_>,
            step: RoundStep,
        ) -> Result<(), ScheduleError> {
            self.stepper.run_round(
                session,
                step.batch_round,
                step.reset_wire,
                step.finish_round,
            )
        }

        fn run_tail(
            &mut self,
            session: &mut BatchSession<'_>,
            tail_start: usize,
            inline_post: bool,
        ) -> Result<(), ScheduleError> {
            self.stepper.run_tail(session, tail_start, inline_post)
        }

        fn on_terminal(&mut self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
            if !session.tail_ran() {
                self.stepper.run_terminal(session, 0)?;
            }
            Ok(())
        }
    }

    fn tiled_blocks(work: u64, lo_bits: u32) -> u32 {
        let lo_size = 1u64 << lo_bits;
        if lo_bits >= 8 && (work & (lo_size - 1)) == 0 {
            let tiles = work >> lo_bits;
            tiles.clamp(1, u64::from(MAX_BLOCKS)) as u32
        } else {
            work.div_ceil(BLOCK_THREADS).clamp(1, u64::from(MAX_BLOCKS)) as u32
        }
    }
}

#[cfg(feature = "cuda")]
pub use runtime::{OuterRunTables, OuterStepper, StandaloneOuterHooks};
