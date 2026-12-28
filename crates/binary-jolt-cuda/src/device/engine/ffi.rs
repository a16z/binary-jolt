//! Core C FFI table and ABI structs for `cuda/engine/{common.cuh,eq.cu,round.cu}`.
//!
//! Every C-layout struct carries a compile-time `size_of` assertion matching
//! its `static_assert` in `cuda/engine/{common.cuh,eq.cu,round.cu}`.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::ptr;

use super::decl::MAX_MEMBERS;
use crate::device::DeviceCopy;

pub const MAX_POINT_BITS: usize = 32;
pub const MAX_TAIL_ROUNDS: usize = 12;
pub const ABSENT: u32 = u32::MAX;

pub const SINK_GRUEN_CUBIC: u32 = 0;
pub const SINK_GRUEN_QUARTIC: u32 = 1;
pub const SINK_DEG2_DIRECT: u32 = 2;
pub const SINK_DEG2_PACKED: u32 = 3;
pub const SINK_DEG2_CACHED: u32 = 4;
pub const SINK_GRUEN_RESIDENT_ZERO: u32 = 5;

pub const SINK_RESET_WIRE: u32 = 1 << 0;
pub const SINK_FINISH_ROUND: u32 = 1 << 1;
pub const SINK_AT_ONE: u32 = 1 << 2;
pub const SINK_GRUEN_FIRST: u32 = 1 << 3;
pub const SINK_CLAIM_KNOWN: u32 = 1 << 4;

pub const FUSED_WRITE_OUT: u32 = 1 << 0;
pub const FUSED_ZERO_HIGH: u32 = 1 << 1;

pub const TAIL_PRESENT: u32 = 1 << 0;
pub const TAIL_STARTS_GRUEN: u32 = 1 << 1;

/// Schedule command matching `bje::Command` in `cuda/engine/common.cuh`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineCommand {
    pub tag: u32,
    pub a: u32,
    pub b: u32,
    pub out: u32,
    pub limit: u64,
    pub words: [u64; 4],
}

const _: () = assert!(size_of::<EngineCommand>() == 56);
const _: () = assert!(align_of::<EngineCommand>() == 8);
const _: () =
    assert!(offset_of!(EngineCommand, limit) == 16 && offset_of!(EngineCommand, words) == 24);
// SAFETY: four u32 fields followed by five u64 fields; zero implicit padding.
unsafe impl DeviceCopy for EngineCommand {}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct RawF128 {
    pub lo: u64,
    pub hi: u64,
}
const _: () = assert!(size_of::<RawF128>() == 16);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MemberState {
    pub scalar: RawF128,
    pub claim: RawF128,
    pub prev_poly: [RawF128; 5],
    pub weight: RawF128,
    pub initial_claim: RawF128,
    pub cached9: [RawF128; 9],
    pub pw: RawF128,
    pub base_val: RawF128,
    pub coeff_slot: u32,
    pub offset: u32,
    pub end: u32,
    pub prev_degree: u32,
    pub gruen_start: u32,
    pub flags: u32,
    pub reserved0: u32,
    pub reserved1: u32,
}
const _: () = assert!(size_of::<MemberState>() == 352);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SpongeState {
    pub lanes: [u64; 25],
    pub absorb_pos: u32,
    pub squeeze_pos: u32,
}
const _: () = assert!(size_of::<SpongeState>() == 208);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchState {
    pub members: [MemberState; MAX_MEMBERS],
    pub sponge: SpongeState,
    pub wire: [RawF128; 8],
    pub member_count: u32,
    pub batch_round: u32,
    pub sponge_initialized: u32,
    pub arrival_counter: u32,
}
const _: () = assert!(size_of::<BatchState>() == 1408);
// SAFETY: every member is a fixed-size array of u64/u32 with zero implicit padding.
unsafe impl DeviceCopy for BatchState {}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RoundSink {
    pub ops: *const c_void,
    pub data: *mut c_void,
    pub state: *mut c_void,
    pub partials: *mut c_void,
    pub tau: *const c_void,
    pub member_idx: u32,
    pub local_round: u32,
    pub batch_round: u32,
    pub joint_degree: u32,
    pub member_degree: u32,
    pub prev_challenge_slot: u32,
    pub op_begin: u32,
    pub op_end: u32,
    pub mode: u32,
    pub flags: u32,
    pub blocks: u32,
    pub reserved: u32,
}
const _: () = assert!(size_of::<RoundSink>() == 88);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EqJob {
    pub coords: *const c_void,
    pub out: *mut c_void,
    pub ranges: *const c_void,
    pub gamma: *const c_void,
    pub pw_out: *mut c_void,
    pub bits: u32,
    pub lo_bits: u32,
    pub mode: u32,
    pub indirect: u32,
    pub range_count: u32,
    pub reserved: u32,
    pub draw_slots: [u32; MAX_POINT_BITS],
}
const _: () = assert!(size_of::<EqJob>() == 192);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FusedRoundArgs {
    pub from: [*const c_void; 4],
    pub to: [*mut c_void; 4],
    pub eq: *const c_void,
    pub lo_offset: u64,
    pub hi_offset: u64,
    pub pairs: u64,
    pub lo_bits: u32,
    pub summand: u32,
    pub challenge_slot: u32,
    pub flags: u32,
    pub sink: RoundSink,
}
const _: () = assert!(size_of::<FusedRoundArgs>() == 200);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TailMember {
    pub bank_a: [*mut c_void; 4],
    pub bank_b: [*mut c_void; 4],
    pub tau: *const c_void,
    pub eq: *const c_void,
    pub terminal_extra: *const c_void,
    pub lo_offsets: [u64; MAX_TAIL_ROUNDS],
    pub hi_offsets: [u64; MAX_TAIL_ROUNDS],
    pub lo_bits: [u32; MAX_TAIL_ROUNDS],
    pub pairs: u32,
    pub cols: u32,
    pub summand: u32,
    pub active_in_a: u32,
    pub first_local_round: u32,
    pub active_log_t: u32,
    pub terminal_out_slot: u32,
    pub terminal_lanes: u32,
    pub terminal_first_col: u32,
    pub needs_entry_bind: u32,
    pub flags: u32,
    pub terminal_challenge_slot: u32,
}
const _: () = assert!(size_of::<TailMember>() == 376);

impl TailMember {
    /// Returns an inactive member slot with null pointers and [`ABSENT`] slots.
    pub fn empty() -> Self {
        Self {
            bank_a: [ptr::null_mut(); 4],
            bank_b: [ptr::null_mut(); 4],
            tau: ptr::null(),
            eq: ptr::null(),
            terminal_extra: ptr::null(),
            lo_offsets: [0; MAX_TAIL_ROUNDS],
            hi_offsets: [0; MAX_TAIL_ROUNDS],
            lo_bits: [0; MAX_TAIL_ROUNDS],
            pairs: 0,
            cols: 0,
            summand: 0,
            active_in_a: 0,
            first_local_round: 0,
            active_log_t: 0,
            terminal_out_slot: ABSENT,
            terminal_lanes: 0,
            terminal_first_col: 0,
            needs_entry_bind: 0,
            flags: 0,
            terminal_challenge_slot: ABSENT,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TailArgs {
    pub ops: *const c_void,
    pub data: *mut c_void,
    pub state: *mut c_void,
    pub members: [TailMember; MAX_MEMBERS],
    pub round_op_begin: [u32; MAX_TAIL_ROUNDS],
    pub round_op_end: [u32; MAX_TAIL_ROUNDS],
    pub round_joint_degree: [u32; MAX_TAIL_ROUNDS],
    pub round_prev_challenge: [u32; MAX_TAIL_ROUNDS],
    pub start_batch_round: u32,
    pub num_tail_rounds: u32,
    pub final_challenge_slot: u32,
    pub post_op_begin: u32,
    pub post_op_end: u32,
    pub reserved: u32,
}
const _: () = assert!(size_of::<TailArgs>() == 1368);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ScheduleOpsArgs {
    pub ops: *const c_void,
    pub data: *mut c_void,
    pub state: *mut c_void,
    pub cached_sink: RoundSink,
    pub op_begin: u32,
    pub op_end: u32,
    pub native_width: u32,
    pub has_cached_sink: u32,
}
const _: () = assert!(size_of::<ScheduleOpsArgs>() == 128);

pub(crate) mod ops {
    use std::ffi::c_void;

    use super::{EngineCommand, EqJob, FusedRoundArgs, ScheduleOpsArgs, TailArgs};
    use crate::device::{Handle, Status};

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
    }
}
