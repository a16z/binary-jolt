use std::mem::size_of;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_isa::PortCall;
use binary_jolt_prover::prover::bigint::ports::class_flavour;
use binary_jolt_verifier::bitz::bigint::BigintClassPlacement;

use super::{ExecError, ExecHistory};
use crate::device::execute::history::History;
use crate::device::ffi::{bjg_exec_bigint_view, Handle};
use crate::device::schedule::bigint::StagedBigintViewSlots;
use crate::device::schedule::ram::ports::FamilyHistory;
use crate::device::DeviceTable;

#[derive(Debug)]
pub(crate) struct ExecSidecarArena {
    pub(crate) crossing_calls: [Option<DeviceTable<u32>>; 2],
    pub(crate) crossing_words: [Option<DeviceTable<u64>>; 2],
    pub(crate) crossing_cycles: [Option<DeviceTable<u32>>; 2],
    pub(crate) integer_cycles: Option<DeviceTable<u32>>,
    pub(crate) history: Option<ExecHistory>,
    pub(super) scratch: DeviceTable<u64>,
    pub(super) mul: usize,
    pub(super) straddles: usize,
    pub(super) m_count: u32,
    pub(super) straddle_count: u32,
    pub(super) crossing_counts: [u32; RecordType::STRADDLE_CLASSES],
    pub(super) end: usize,
    pub(super) ports: usize,
    pub(super) decoded: usize,
    pub(super) post: usize,
    pub(super) count: u32,
    pub(crate) bigint_calls: u32,
    pub(crate) bigint_words: usize,
    pub(super) tape_words: u64,
    pub(super) post_words: u64,
    pub(super) cycles: u32,
    pub(super) lowest: u64,
    pub(super) ram_words: u64,
}

#[repr(C)]
struct BigintViewArgs {
    history: History,
    ports: Handle,
    tape: Handle,
    post: Handle,
    offsets: Handle,
    headers: Handle,
    old: Handle,
    deltas: Handle,
    fault: Handle,
    tape_words: u64,
    post_words: u64,
    lowest: u64,
    count: u32,
    live: u32,
    cycles: u32,
    ram_words: u32,
    code: u32,
    flavour: u32,
    accessors: u32,
    writer: u32,
}
const _: () = assert!(size_of::<BigintViewArgs>() == 160);

impl ExecSidecarArena {
    pub(crate) fn into_scratch(self) -> DeviceTable<u64> {
        self.scratch
    }

    pub(crate) fn bigint_history(
        &self,
        class: &BigintClassPlacement,
        slots: &StagedBigintViewSlots,
    ) -> Result<(FamilyHistory, DeviceTable<u32>), ExecError> {
        let shape = || ExecError::Geometry("bigint port view");
        let tiles = class.ports().ok_or_else(shape)?;
        let flavour = class_flavour(class).map_err(|_| shape())?;
        let live = u32::try_from(class.live()).map_err(|_| shape())?;
        let accessors = tiles.bases().len();
        if slots.ordinal != class.ordinal()
            || tiles.words() != 4
            || !(2..=3).contains(&accessors)
            || tiles.writer() >= accessors
            || live > self.count
        {
            return Err(shape());
        }
        let ctx = &self.scratch.ctx;
        let words = live as usize * 4;
        let headers = ctx.reserve(slots.headers, words)?;
        let old = ctx.reserve(slots.old, words * accessors)?;
        let deltas = ctx.reserve(slots.deltas, words)?;
        let fault = ctx.reserve(slots.fault, 2)?;
        ctx.zero_table(&fault)?;
        if self.count != 0 {
            // The checkpoint and input port tables are dead after replay. Their
            // prefix holds one scan offset per 256 calls, before all live inputs.
            let bytes = self.count.div_ceil(256) as usize * size_of::<u32>();
            if bytes > self.post.min(self.ports).min(self.decoded) {
                return Err(shape());
            }
            let base = self.scratch.device_mut();
            let args = BigintViewArgs {
                history: self.history()?,
                ports: base.wrapping_byte_add(self.ports),
                tape: base.wrapping_byte_add(self.decoded),
                post: base.wrapping_byte_add(self.post),
                offsets: base,
                headers: headers.device_mut(),
                old: old.device_mut(),
                deltas: deltas.device_mut(),
                fault: fault.device_mut(),
                tape_words: self.tape_words,
                post_words: self.post_words,
                lowest: self.lowest,
                count: self.count,
                live,
                cycles: self.cycles,
                ram_words: u32::try_from(self.ram_words).map_err(|_| shape())?,
                code: PortCall::Bigint(flavour).advice_code(),
                flavour: u32::from(flavour.index()),
                accessors: accessors as u32,
                writer: tiles.writer() as u32,
            };
            let leases = [
                &self.scratch.lease,
                &headers.lease,
                &old.lease,
                &deltas.lease,
                &fault.lease,
            ];
            ctx.launch_leases(
                "bjg_exec_bigint_view",
                leases.into_iter().chain(self.history_leases()),
                |stream| {
                    // SAFETY: the arena retains all three input ranges. The kernel
                    // bounds each output rank by live and checks both tape spans.
                    unsafe { bjg_exec_bigint_view((&raw const args).cast(), stream) }
                },
            )?;
        }
        Ok((
            FamilyHistory::Bigint {
                headers,
                old,
                deltas,
            },
            fault,
        ))
    }
}
