//! Pipelined copy-and-compute staging for family-rectangle overlays on
//! device-resident committed rows.

use super::*;
use crate::device::upload::UploadGuard;

/// Double-buffered copy-and-compute pipeline that stages family-rectangle
/// strips through a disjoint writable scratch table.
pub(crate) struct OverlayIngressPipe<'a> {
    ctx: &'a ProofContext,
    slot: UploadGuard<'a>,
    base_addr: u64,
    dev_slots: [Handle; 2],
    slot_bytes: usize,
    slot_compute: [u64; 2],
    scratch_index: usize,
}

impl ProofContext {
    /// Opens a pipelined overlay ingress into `[offset .. offset + total_bytes)`
    /// using two `slot_bytes` scratch slots inside a disjoint writable `scratch`
    /// table (`scratch.len() * 8 >= 2 * slot_bytes`).
    pub(crate) fn begin_overlay_ingress(
        &self,
        offset: u64,
        total_bytes: usize,
        scratch: &DeviceTable<u64>,
        slot_bytes: usize,
    ) -> Result<OverlayIngressPipe<'_>, GpuError> {
        if !self.same_context(&scratch.ctx) {
            return Err(OpError::ForeignTable.into());
        }
        let index = writable_index(scratch)?;
        let device = self.device();
        let table_bytes = byte_len::<u64>(scratch.len())?;
        let scratch_bytes = slot_bytes
            .checked_mul(2)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        let end = offset
            .checked_add(total_bytes as u64)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        let scratch_start = scratch
            .device()
            .addr()
            .checked_sub(device.arena.addr())
            .ok_or(OpError::Address)?;
        let scratch_offset = scratch_start as u64;
        let scratch_end = scratch_offset
            .checked_add(scratch_bytes as u64)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        let disjoint = scratch_end <= offset || end <= scratch_offset;
        if slot_bytes == 0
            || slot_bytes > device.upload_slot_bytes()
            || scratch_bytes > table_bytes
            || end > device.plan.bytes()
            || scratch_end > device.plan.bytes()
            || !disjoint
        {
            return Err(OpError::Address.into());
        }
        let slot = device.upload_next.lock()?;
        self.selected(|device, state| state.order_copy_after_compute(device, state.compute_tail))?;
        let base_start = usize::try_from(offset).map_err(|_| OpError::Address)?;
        let dev_slot_0 = device.arena.wrapping_byte_add(scratch_start);
        let dev_slot_1 = device.arena.wrapping_byte_add(scratch_start + slot_bytes);
        let base_addr = device.arena.wrapping_byte_add(base_start).addr() as u64;
        Ok(OverlayIngressPipe {
            ctx: self,
            slot,
            base_addr,
            dev_slots: [dev_slot_0, dev_slot_1],
            slot_bytes,
            slot_compute: [0, 0],
            scratch_index: index,
        })
    }
}

impl OverlayIngressPipe<'_> {
    /// Device address of row `row` relative to the committed-rows base.
    pub(crate) fn row_addr(&self, row: usize) -> Result<u64, GpuError> {
        let byte = (row as u64).checked_mul(32).ok_or(OpError::Address)?;
        self.base_addr
            .checked_add(byte)
            .ok_or_else(|| OpError::Address.into())
    }

    /// Launches a compute-stream kernel ordered after prior compute launches.
    pub(crate) fn launch_compute(
        &mut self,
        op: &'static str,
        launch: impl FnOnce(Handle) -> Status,
    ) -> Result<(), GpuError> {
        self.ctx.selected(|device, state| {
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            Ok(())
        })
    }

    /// Fills the next pinned upload slot with `bytes`, and if `fill` returns
    /// `Ok(true)`, DMAs it into the corresponding device scratch slot on
    /// `device.copy` and runs `launch(dev_slot_addr, compute_stream)` after
    /// the DMA completes. Returning `Ok(false)` skips both DMA and kernel.
    pub(crate) fn send_and_compute(
        &mut self,
        bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<bool, GpuError>,
        op: &'static str,
        launch: impl FnOnce(u64, Handle) -> Status,
    ) -> Result<(), GpuError> {
        if bytes == 0 || bytes > self.slot_bytes {
            return Err(OpError::Address.into());
        }
        let s = *self.slot;
        self.ctx.wait_for_slot(s)?;
        let device = self.ctx.device();
        let buffer = &device.uploads[s];
        // SAFETY: `self.slot` excludes concurrent slot writers, `wait_for_slot`
        // confirmed the previous DMA finished, and `bytes <= slot_bytes <= upload_slot_bytes`.
        let host = unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), bytes) };
        let proceed = match fill(host) {
            Ok(proceed) => proceed,
            Err(error) => {
                let _ = self.ctx.sync();
                return Err(error);
            }
        };
        if !proceed {
            return Ok(());
        }
        let dev_slot = self.dev_slots[s];
        let dev_addr = dev_slot.addr() as u64;
        let prior_compute = self.slot_compute[s];
        let new_serial = self.ctx.selected(|device, state| {
            state.order_copy_after_compute(device, prior_compute)?;
            // SAFETY: `dev_slot` spans `slot_bytes >= bytes` inside the arena,
            // `self.slot` is held, and `order_copy_after_compute` ensures the
            // prior compute kernel reading `dev_slot` finishes before overwrite.
            let transfer = unsafe { state.enqueue_copy_slot(device, s, dev_slot, bytes)? };
            // SAFETY: `self.slot` is held so `done` names `transfer` on `device.copy`.
            let status = unsafe {
                cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
            };
            state.check("cudaStreamWaitEvent", status)?;
            state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(dev_addr, device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            state.uses[self.scratch_index].copy = Some(transfer);
            state.uses[self.scratch_index].compute = serial;
            Ok(serial)
        })?;
        self.slot_compute[s] = new_serial;
        *self.slot ^= 1;
        Ok(())
    }

    /// Fills the next pinned upload slot up to `slot_bytes` via `fill`, and if
    /// `fill` returns `Ok(Some((bytes, meta)))` with `bytes > 0`, DMAs `bytes`
    /// into the corresponding device scratch slot on `device.copy` and runs
    /// `launch(dev_slot_addr, meta, compute_stream)` after the DMA completes.
    pub(crate) fn send_packed_and_compute<M>(
        &mut self,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, GpuError>,
        op: &'static str,
        launch: impl FnOnce(u64, M, Handle) -> Status,
    ) -> Result<(), GpuError> {
        let s = *self.slot;
        self.ctx.wait_for_slot(s)?;
        let device = self.ctx.device();
        let buffer = &device.uploads[s];
        // SAFETY: `self.slot` excludes concurrent slot writers, `wait_for_slot`
        // confirmed the previous DMA finished, and `slot_bytes <= upload_slot_bytes`.
        let host =
            unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), self.slot_bytes) };
        let Some((bytes, meta)) = (match fill(host) {
            Ok(res) => res,
            Err(error) => {
                let _ = self.ctx.sync();
                return Err(error);
            }
        }) else {
            return Ok(());
        };
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.slot_bytes {
            return Err(OpError::Address.into());
        }
        let dev_slot = self.dev_slots[s];
        let dev_addr = dev_slot.addr() as u64;
        let prior_compute = self.slot_compute[s];
        let new_serial = self.ctx.selected(|device, state| {
            state.order_copy_after_compute(device, prior_compute)?;
            // SAFETY: `dev_slot` spans `slot_bytes >= bytes` inside the arena,
            // `self.slot` is held, and `order_copy_after_compute` ensures the
            // prior compute kernel reading `dev_slot` finishes before overwrite.
            let transfer = unsafe { state.enqueue_copy_slot(device, s, dev_slot, bytes)? };
            // SAFETY: `self.slot` is held so `done` names `transfer` on `device.copy`.
            let status = unsafe {
                cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
            };
            state.check("cudaStreamWaitEvent", status)?;
            state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(dev_addr, meta, device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            state.uses[self.scratch_index].copy = Some(transfer);
            state.uses[self.scratch_index].compute = serial;
            Ok(serial)
        })?;
        self.slot_compute[s] = new_serial;
        *self.slot ^= 1;
        Ok(())
    }
}
