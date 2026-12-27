//! Single unified C FFI table and ABI structs for `cuda/engine/*.cu`.
//!
//! Every `#[repr(C)]` struct carries a compile-time `size_of` assertion matching
//! its `static_assert` in `cuda/engine/{common.cuh,eq.cu,round.cu,outer.cu,memory_read.cu}`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};

use crate::device::{DeviceCopy, Handle, Status};

pub(crate) const MAX_POINT_BITS: usize = 32;
pub(crate) const MAX_TAIL_ROUNDS: usize = 12;
pub(crate) const MAX_REG_BITS: usize = 6;
pub(crate) const ROW_VARS: usize = 6;
pub(crate) const MAX_ENGINE_MEMBERS: usize = 3;
pub(crate) const ABSENT: u32 = u32::MAX;

pub(crate) const SINK_GRUEN_CUBIC: u32 = 0;
pub(crate) const SINK_DEG2_DIRECT: u32 = 2;
pub(crate) const SINK_DEG2_PACKED: u32 = 3;
pub(crate) const SINK_DEG2_CACHED: u32 = 4;
pub(crate) const SINK_GRUEN_RESIDENT_ZERO: u32 = 5;

pub(crate) const SINK_RESET_WIRE: u32 = 1 << 0;
pub(crate) const SINK_FINISH_ROUND: u32 = 1 << 1;
pub(crate) const SINK_AT_ONE: u32 = 1 << 2;
pub(crate) const SINK_GRUEN_FIRST: u32 = 1 << 3;
pub(crate) const SINK_CLAIM_KNOWN: u32 = 1 << 4;

pub(crate) const FUSED_WRITE_OUT: u32 = 1 << 0;
pub(crate) const FUSED_ZERO_HIGH: u32 = 1 << 1;

pub(crate) const TAIL_PRESENT: u32 = 1 << 0;

/// Schedule command matching `bje::Command` and `cuda/device/schedule.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct EngineCommand {
    pub(crate) tag: u32,
    pub(crate) a: u32,
    pub(crate) b: u32,
    pub(crate) out: u32,
    pub(crate) limit: u64,
    pub(crate) words: [u64; 4],
}

const _: () = assert!(size_of::<EngineCommand>() == 56);
const _: () = assert!(align_of::<EngineCommand>() == 8);
const _: () =
    assert!(offset_of!(EngineCommand, limit) == 16 && offset_of!(EngineCommand, words) == 24);
// SAFETY: four u32 fields followed by five u64 fields; zero implicit padding.
unsafe impl DeviceCopy for EngineCommand {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RawF128 {
    pub(crate) lo: u64,
    pub(crate) hi: u64,
}
const _: () = assert!(size_of::<RawF128>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MemberState {
    pub(crate) scalar: RawF128,
    pub(crate) claim: RawF128,
    pub(crate) prev_poly: [RawF128; 5],
    pub(crate) weight: RawF128,
    pub(crate) initial_claim: RawF128,
    pub(crate) cached9: [RawF128; 9],
    pub(crate) pw: RawF128,
    pub(crate) base_val: RawF128,
    pub(crate) coeff_slot: u32,
    pub(crate) offset: u32,
    pub(crate) end: u32,
    pub(crate) prev_degree: u32,
    pub(crate) gruen_start: u32,
    pub(crate) flags: u32,
    pub(crate) reserved0: u32,
    pub(crate) reserved1: u32,
}
const _: () = assert!(size_of::<MemberState>() == 352);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SpongeState {
    pub(crate) lanes: [u64; 25],
    pub(crate) absorb_pos: u32,
    pub(crate) squeeze_pos: u32,
}
const _: () = assert!(size_of::<SpongeState>() == 208);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BatchState {
    pub(crate) members: [MemberState; MAX_ENGINE_MEMBERS],
    pub(crate) sponge: SpongeState,
    pub(crate) wire: [RawF128; 8],
    pub(crate) member_count: u32,
    pub(crate) batch_round: u32,
    pub(crate) sponge_initialized: u32,
    pub(crate) arrival_counter: u32,
}
const _: () = assert!(size_of::<BatchState>() == 1408);
// SAFETY: every member is a fixed-size array of u64/u32 with zero implicit padding.
unsafe impl DeviceCopy for BatchState {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoundSink {
    pub(crate) ops: *const c_void,
    pub(crate) data: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) partials: *mut c_void,
    pub(crate) tau: *const c_void,
    pub(crate) member_idx: u32,
    pub(crate) local_round: u32,
    pub(crate) batch_round: u32,
    pub(crate) joint_degree: u32,
    pub(crate) member_degree: u32,
    pub(crate) prev_challenge_slot: u32,
    pub(crate) op_begin: u32,
    pub(crate) op_end: u32,
    pub(crate) mode: u32,
    pub(crate) flags: u32,
    pub(crate) blocks: u32,
    pub(crate) reserved: u32,
}
const _: () = assert!(size_of::<RoundSink>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EqJob {
    pub(crate) coords: *const c_void,
    pub(crate) out: *mut c_void,
    pub(crate) ranges: *const c_void,
    pub(crate) gamma: *const c_void,
    pub(crate) pw_out: *mut c_void,
    pub(crate) bits: u32,
    pub(crate) lo_bits: u32,
    pub(crate) mode: u32,
    pub(crate) indirect: u32,
    pub(crate) range_count: u32,
    pub(crate) reserved: u32,
    pub(crate) draw_slots: [u32; MAX_POINT_BITS],
}
const _: () = assert!(size_of::<EqJob>() == 192);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FusedRoundArgs {
    pub(crate) from: [*const c_void; 4],
    pub(crate) to: [*mut c_void; 4],
    pub(crate) eq: *const c_void,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) pairs: u64,
    pub(crate) lo_bits: u32,
    pub(crate) summand: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) flags: u32,
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<FusedRoundArgs>() == 200);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TailMember {
    pub(crate) bank_a: [*mut c_void; 4],
    pub(crate) bank_b: [*mut c_void; 4],
    pub(crate) tau: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) terminal_extra: *const c_void,
    pub(crate) lo_offsets: [u64; MAX_TAIL_ROUNDS],
    pub(crate) hi_offsets: [u64; MAX_TAIL_ROUNDS],
    pub(crate) lo_bits: [u32; MAX_TAIL_ROUNDS],
    pub(crate) pairs: u32,
    pub(crate) cols: u32,
    pub(crate) summand: u32,
    pub(crate) active_in_a: u32,
    pub(crate) first_local_round: u32,
    pub(crate) active_log_t: u32,
    pub(crate) terminal_out_slot: u32,
    pub(crate) terminal_lanes: u32,
    pub(crate) terminal_first_col: u32,
    pub(crate) needs_entry_bind: u32,
    pub(crate) flags: u32,
    pub(crate) terminal_challenge_slot: u32,
}
const _: () = assert!(size_of::<TailMember>() == 376);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct TailArgs {
    pub(crate) ops: *const c_void,
    pub(crate) data: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) members: [TailMember; MAX_ENGINE_MEMBERS],
    pub(crate) round_op_begin: [u32; MAX_TAIL_ROUNDS],
    pub(crate) round_op_end: [u32; MAX_TAIL_ROUNDS],
    pub(crate) round_joint_degree: [u32; MAX_TAIL_ROUNDS],
    pub(crate) round_prev_challenge: [u32; MAX_TAIL_ROUNDS],
    pub(crate) start_batch_round: u32,
    pub(crate) num_tail_rounds: u32,
    pub(crate) final_challenge_slot: u32,
    pub(crate) post_op_begin: u32,
    pub(crate) post_op_end: u32,
    pub(crate) reserved: u32,
}
const _: () = assert!(size_of::<TailArgs>() == 1368);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScheduleOpsArgs {
    pub(crate) ops: *const c_void,
    pub(crate) data: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) cached_sink: RoundSink,
    pub(crate) op_begin: u32,
    pub(crate) op_end: u32,
    pub(crate) native_width: u32,
    pub(crate) has_cached_sink: u32,
}
const _: () = assert!(size_of::<ScheduleOpsArgs>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OuterRowArgs {
    pub(crate) words: *const c_void,
    pub(crate) flags: *const c_void,
    pub(crate) patches: *const c_void,
    pub(crate) cycle_eq: *const c_void,
    pub(crate) eq_lo_offset: u64,
    pub(crate) eq_hi_offset: u64,
    pub(crate) cycles: u64,
    pub(crate) patch_count: u64,
    pub(crate) eq_lo_bits: u32,
    pub(crate) round: u32,
    pub(crate) regular_blocks: u32,
    pub(crate) patch_blocks: u32,
    pub(crate) resident_words: u32,
    pub(crate) bound_slots: [u32; ROW_VARS - 1],
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<OuterRowArgs>() == 192);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OuterDecodeArgs {
    pub(crate) words: *const c_void,
    pub(crate) flags: *const c_void,
    pub(crate) patches: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) out: [*mut c_void; 3],
    pub(crate) eq_lo_offset: u64,
    pub(crate) eq_hi_offset: u64,
    pub(crate) cycles: u64,
    pub(crate) patch_count: u64,
    pub(crate) pairs: u64,
    pub(crate) eq_lo_bits: u32,
    pub(crate) cycle_round: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) resident_words: u32,
    pub(crate) bound_slots: [u32; ROW_VARS],
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<OuterDecodeArgs>() == 224);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct OuterBitsLateArgs {
    pub(crate) words: *const c_void,
    pub(crate) flags: *const c_void,
    pub(crate) patches: *const c_void,
    pub(crate) from: [*const c_void; 3],
    pub(crate) to: [*mut c_void; 3],
    pub(crate) eq: *const c_void,
    pub(crate) tau_rows: *const c_void,
    pub(crate) eq_lo_offset: u64,
    pub(crate) eq_hi_offset: u64,
    pub(crate) cycles: u64,
    pub(crate) patch_count: u64,
    pub(crate) pairs: u64,
    pub(crate) eq_lo_bits: u32,
    pub(crate) mode: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) resident_words: u32,
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<OuterBitsLateArgs>() == 232);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegCheckpointsArgs {
    pub(crate) operands: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) initial: *const c_void,
    pub(crate) checkpoints: *mut c_void,
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) bits: u32,
    pub(crate) reserved: u32,
}
const _: () = assert!(size_of::<RegCheckpointsArgs>() == 56);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegScanArgs {
    pub(crate) operands: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) checkpoints: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) coeffs: *const c_void,
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bit: u32,
    pub(crate) bits: u32,
    pub(crate) packed_mode: u32,
    pub(crate) bound_slots: [u32; MAX_REG_BITS],
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<RegScanArgs>() == 192);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegDecodeArgs {
    pub(crate) operands: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) checkpoints: *const c_void,
    pub(crate) coeffs: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) out: [*mut c_void; 2],
    pub(crate) chunks: u64,
    pub(crate) chunk_len: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) cycle_round: u32,
    pub(crate) bits: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) address_slots: [u32; MAX_REG_BITS],
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<RegDecodeArgs>() == 216);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegClaimsArgs {
    pub(crate) operands: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) val_pair: *const c_void,
    pub(crate) ops: *const c_void,
    pub(crate) data: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) partials: *mut c_void,
    pub(crate) cycles: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bits: u32,
    pub(crate) out_slot: u32,
    pub(crate) out_len: u32,
    pub(crate) final_challenge_slot: u32,
    pub(crate) op_begin: u32,
    pub(crate) op_end: u32,
    pub(crate) blocks: u32,
    pub(crate) address_slots: [u32; MAX_REG_BITS],
}
const _: () = assert!(size_of::<RegClaimsArgs>() == 128);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamOutputDecodeArgs {
    pub(crate) words: *const c_void,
    pub(crate) io: *const c_void,
    pub(crate) lift: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) out: [*mut c_void; 2],
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) pairs: u64,
    pub(crate) lo_bits: u32,
    pub(crate) bind_round: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) write_out: u32,
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<RamOutputDecodeArgs>() == 192);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamOutputIoArgs {
    pub(crate) io: *const c_void,
    pub(crate) lift: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) partials: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) count: u64,
    pub(crate) start: u64,
    pub(crate) lo_bits: u32,
    pub(crate) point_bits: u32,
    pub(crate) member_idx: u32,
    pub(crate) blocks: u32,
}
const _: () = assert!(size_of::<RamOutputIoArgs>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamAddrInitArgs {
    pub(crate) initial: *const c_void,
    pub(crate) trace_words: *const c_void,
    pub(crate) records: *mut c_void,
    pub(crate) initial_count: u64,
    pub(crate) cycles: u64,
    pub(crate) address_bits: u32,
    pub(crate) blocks: u32,
}
const _: () = assert!(size_of::<RamAddrInitArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamAddrRadixArgs {
    pub(crate) src: *const c_void,
    pub(crate) dst: *mut c_void,
    pub(crate) counts: *mut c_void,
    pub(crate) count: u64,
    pub(crate) block_chunk: u64,
    pub(crate) shift: u32,
    pub(crate) blocks: u32,
}
const _: () = assert!(size_of::<RamAddrRadixArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamAddrCheckpointsArgs {
    pub(crate) records: *const c_void,
    pub(crate) initial: *const c_void,
    pub(crate) lift: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) addr_eq: *const c_void,
    pub(crate) checkpoints: *mut c_void,
    pub(crate) slice_meta: *mut c_void,
    pub(crate) count: u64,
    pub(crate) slice_len: u64,
    pub(crate) slices: u64,
    pub(crate) phase_start: u32,
    pub(crate) phase_end: u32,
    pub(crate) addr_eq_lo: u32,
    pub(crate) phase_stride: u32,
}
const _: () = assert!(size_of::<RamAddrCheckpointsArgs>() == 96);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamAddrFoldArgs {
    pub(crate) checkpoints: *mut c_void,
    pub(crate) data: *const c_void,
    pub(crate) slices: u64,
    pub(crate) cur_width: u32,
    pub(crate) phase_stride: u32,
    pub(crate) r0_slot: u32,
    pub(crate) r1_slot: u32,
    pub(crate) steps: u32,
}
const _: () = assert!(size_of::<RamAddrFoldArgs>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamAddrScanArgs {
    pub(crate) records: *const c_void,
    pub(crate) initial: *const c_void,
    pub(crate) lift: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) cycle_eq: *const c_void,
    pub(crate) addr_eq: *const c_void,
    pub(crate) checkpoints: *const c_void,
    pub(crate) ranges: *const c_void,
    pub(crate) gamma: *const c_void,
    pub(crate) count: u64,
    pub(crate) slice_len: u64,
    pub(crate) slices: u64,
    pub(crate) cycle_eq_hi: u64,
    pub(crate) cycle_eq_lo: u32,
    pub(crate) addr_eq_lo: u32,
    pub(crate) bit: u32,
    pub(crate) phase_end: u32,
    pub(crate) phase_stride: u32,
    pub(crate) packed_mode: u32,
    pub(crate) range_count: u32,
    pub(crate) reserved: u32,
    pub(crate) bound_slots: [u32; MAX_POINT_BITS],
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<RamAddrScanArgs>() == 352);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamCyclePrepareArgs {
    pub(crate) initial: *const c_void,
    pub(crate) lift: *const c_void,
    pub(crate) trace_words: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) addr_eq: *const c_void,
    pub(crate) chunks: *mut c_void,
    pub(crate) partials: *mut c_void,
    pub(crate) state: *mut c_void,
    pub(crate) initial_count: u64,
    pub(crate) cycles: u64,
    pub(crate) num_chunks: u64,
    pub(crate) addr_eq_lo: u32,
    pub(crate) address_bits: u32,
    pub(crate) member_idx: u32,
    pub(crate) init_blocks: u32,
    pub(crate) chunk_blocks: u32,
    pub(crate) reserved: u32,
}
const _: () = assert!(size_of::<RamCyclePrepareArgs>() == 112);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RamCycleDecodeArgs {
    pub(crate) trace_words: *const c_void,
    pub(crate) inc: *const c_void,
    pub(crate) addr_eq: *const c_void,
    pub(crate) chunks: *const c_void,
    pub(crate) eq: *const c_void,
    pub(crate) out: [*mut c_void; 2],
    pub(crate) cycles: u64,
    pub(crate) lo_offset: u64,
    pub(crate) hi_offset: u64,
    pub(crate) lo_bits: u32,
    pub(crate) addr_eq_lo: u32,
    pub(crate) address_bits: u32,
    pub(crate) bind_round: u32,
    pub(crate) challenge_slot: u32,
    pub(crate) write_out: u32,
    pub(crate) sink: RoundSink,
}
const _: () = assert!(size_of::<RamCycleDecodeArgs>() == 192);

#[cfg(feature = "cuda")]
pub(crate) mod ops {
    use super::*;

    extern "C" {
        pub(crate) fn bje_eq_build(job: *const EqJob, stream: Handle) -> Status;
        pub(crate) fn bje_round_fused(args: *const FusedRoundArgs, stream: Handle) -> Status;
        pub(crate) fn bje_tail_run(args: *const TailArgs, stream: Handle) -> Status;
        pub(crate) fn bje_schedule_ops(args: *const ScheduleOpsArgs, stream: Handle) -> Status;
        pub(crate) fn bje_schedule_grind(
            ops: *const EngineCommand,
            begin: u32,
            index: u32,
            data: *mut c_void,
            state: *mut c_void,
            native_width: u32,
            scratch: *mut c_void,
            sms: u32,
            bits: u32,
            stream: Handle,
        ) -> Status;
        pub(crate) fn bje_outer_rows(args: *const OuterRowArgs, stream: Handle) -> Status;
        pub(crate) fn bje_outer_decode(args: *const OuterDecodeArgs, stream: Handle) -> Status;
        pub(crate) fn bje_outer_bits_late(args: *const OuterBitsLateArgs, stream: Handle)
            -> Status;
        pub(crate) fn bje_reg_checkpoints(
            args: *const RegCheckpointsArgs,
            stream: Handle,
        ) -> Status;
        pub(crate) fn bje_reg_scan(args: *const RegScanArgs, stream: Handle) -> Status;
        pub(crate) fn bje_reg_decode(args: *const RegDecodeArgs, stream: Handle) -> Status;
        pub(crate) fn bje_reg_claims(args: *const RegClaimsArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_output_decode(
            args: *const RamOutputDecodeArgs,
            stream: Handle,
        ) -> Status;
        pub(crate) fn bje_ram_output_io(args: *const RamOutputIoArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_addr_init(args: *const RamAddrInitArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_addr_radix(args: *const RamAddrRadixArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_addr_checkpoints(
            args: *const RamAddrCheckpointsArgs,
            stream: Handle,
        ) -> Status;
        pub(crate) fn bje_ram_addr_fold(args: *const RamAddrFoldArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_addr_scan(args: *const RamAddrScanArgs, stream: Handle) -> Status;
        pub(crate) fn bje_ram_cycle_prepare(
            args: *const RamCyclePrepareArgs,
            stream: Handle,
        ) -> Status;
        pub(crate) fn bje_ram_cycle_decode(
            args: *const RamCycleDecodeArgs,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(not(feature = "cuda"))]
pub(crate) mod ops {
    use super::*;
    use crate::device::ffi::ERROR_NO_DEVICE;

    pub(crate) unsafe fn bje_eq_build(_: *const EqJob, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_round_fused(_: *const FusedRoundArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_tail_run(_: *const TailArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_schedule_ops(_: *const ScheduleOpsArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    #[expect(clippy::too_many_arguments, reason = "matches C ABI")]
    pub(crate) unsafe fn bje_schedule_grind(
        _: *const EngineCommand,
        _: u32,
        _: u32,
        _: *mut c_void,
        _: *mut c_void,
        _: u32,
        _: *mut c_void,
        _: u32,
        _: u32,
        _: Handle,
    ) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_outer_rows(_: *const OuterRowArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_outer_decode(_: *const OuterDecodeArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_outer_bits_late(_: *const OuterBitsLateArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_reg_checkpoints(_: *const RegCheckpointsArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_reg_scan(_: *const RegScanArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_reg_decode(_: *const RegDecodeArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_reg_claims(_: *const RegClaimsArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_output_decode(_: *const RamOutputDecodeArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_output_io(_: *const RamOutputIoArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_addr_init(_: *const RamAddrInitArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_addr_radix(_: *const RamAddrRadixArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_addr_checkpoints(
        _: *const RamAddrCheckpointsArgs,
        _: Handle,
    ) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_addr_fold(_: *const RamAddrFoldArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_addr_scan(_: *const RamAddrScanArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_cycle_prepare(_: *const RamCyclePrepareArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
    pub(crate) unsafe fn bje_ram_cycle_decode(_: *const RamCycleDecodeArgs, _: Handle) -> Status {
        ERROR_NO_DEVICE
    }
}
