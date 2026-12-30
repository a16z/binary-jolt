//! A streamed proof keeps one address range across cuts. Only its mapped
//! prefix consumes device memory, and growth never moves an in-flight upload.

#[cfg(all(test, feature = "cuda"))]
use super::Device;
use super::{
    context::lock, ffi, setup, DeviceInner, GpuError, Handle, OpError, DEVICE_BYTES,
    ERROR_MEMORY_ALLOCATION,
};
use std::sync::Mutex;

const RESERVATION: usize = DEVICE_BYTES as usize;

#[derive(Debug)]
pub(super) enum ArenaStorage {
    Standalone(usize),
    Stream(Mutex<Mapping>),
}

#[derive(Debug)]
pub(super) struct Mapping {
    page: usize,
    ends: Vec<usize>,
    capacity: usize,
}

impl Mapping {
    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }

    fn extend(&mut self, device: &DeviceInner, bytes: usize) -> Result<(), GpuError> {
        if bytes <= self.capacity {
            return Ok(());
        }
        let end = bytes
            .checked_next_multiple_of(self.page)
            .ok_or(OpError::Address)?;
        if end > RESERVATION {
            return Err(OpError::Address.into());
        }
        let start = self.ends.last().copied().unwrap_or(0);
        if end > start {
            let _span = tracing::info_span!(
                "continuation.block.pre.arena_alloc",
                bytes = end - start,
                offset = start,
                capacity = bytes,
            )
            .entered();
            // SAFETY: the caller selected this device. The mapping lock protects
            // an unused, page-aligned suffix of its live address reservation.
            setup("cuMemMap", unsafe {
                ffi::arena_map(
                    device.ordinal,
                    device.arena.wrapping_byte_add(start),
                    end - start,
                )
            })?;
            self.ends.push(end);
        }
        self.capacity = bytes;
        Ok(())
    }

    /// # Safety
    /// All users and streams of this reservation must have drained on the selected device.
    pub(super) unsafe fn release(&mut self, base: Handle) -> Result<(), GpuError> {
        let mut result = Ok(());
        while let Some(end) = self.ends.pop() {
            let start = self.ends.last().copied().unwrap_or(0);
            // SAFETY: unmap exactly one whole mapping per successful map.
            result = result.and(setup("cuMemUnmap", unsafe {
                ffi::arena_unmap(base.wrapping_byte_add(start), end - start)
            }));
        }
        // SAFETY: the reservation belongs to this device and all mappings drained.
        result.and(setup("cuMemAddressFree", unsafe {
            ffi::arena_free(base, RESERVATION)
        }))
    }
}

impl DeviceInner {
    pub(super) fn reserve_stream(&mut self, bytes: usize, envelope: u64) -> Result<(), GpuError> {
        let mut page = 0;
        // SAFETY: both outputs are writable. Device teardown owns the address
        // immediately after reservation, including on failed initial mapping.
        setup("cuMemAddressReserve", unsafe {
            ffi::arena_reserve(
                self.ordinal,
                RESERVATION,
                &raw mut self.arena,
                &raw mut page,
            )
        })?;
        self.storage = ArenaStorage::Stream(Mutex::new(Mapping {
            page,
            ends: Vec::new(),
            capacity: 0,
        }));
        let requested = usize::try_from(envelope)
            .map_err(|_| OpError::Address)?
            .max(bytes);
        match self.extend_stream(requested) {
            Err(GpuError::Device(fault))
                if fault.code == ERROR_MEMORY_ALLOCATION && requested > bytes =>
            {
                self.extend_stream(bytes)
            }
            result => result,
        }
    }

    pub(crate) fn extend_stream(&self, bytes: usize) -> Result<(), GpuError> {
        let ArenaStorage::Stream(mapping) = &self.storage else {
            return Err(OpError::ForeignPlan.into());
        };
        // SAFETY: the next plan can arrive on a different host thread.
        setup("cudaSetDevice", unsafe {
            ffi::cuda_set_device(self.ordinal)
        })?;
        lock(mapping).extend(self, bytes)
    }
}

// keep: (b) the strict device suite must read the old tail intact after a larger cut is installed
#[cfg(all(test, feature = "cuda"))]
impl Device {
    pub(crate) fn check_stream_growth() -> Result<(), GpuError> {
        use super::{fits, DeviceHandles, Shape};
        use ffi::{cuda_memcpy, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};

        let small = Shape::new(10, 1, Vec::new());
        let large = Shape::new(17, 1, Vec::new());
        let mut device = Self::from_handles_with_plan(
            DeviceHandles::for_log_t(0, 17)?,
            &small,
            fits(&small)?,
            0,
        )?;
        let base = device.inner.arena;
        let old_end = device.inner.arena_capacity();
        let generation = device.inner.arena_generation();
        let marker = 0xa5_u8;
        let tail = base.wrapping_byte_add(old_end - 1);
        // SAFETY: the idle arena owns the last byte and marker lives through the synchronous copy.
        setup("cudaMemcpy", unsafe {
            cuda_memcpy(tail, (&raw const marker).cast(), 1, MEMCPY_HOST_TO_DEVICE)
        })?;
        let plan = fits(&large)?;
        let required = plan.bytes();
        assert!(required > old_end as u64);
        device.inner.extend_stream(required as usize)?;
        device.replan_in_place(&large, plan, required)?;
        assert_eq!(device.inner.arena, base);
        assert_eq!(device.inner.arena_generation(), generation);
        assert_eq!(device.arena_capacity(), required);
        let suffix = base.wrapping_byte_add(required as usize - 1);
        let other = !marker;
        // SAFETY: the idle device now owns the new last byte as well.
        setup("cudaMemcpy", unsafe {
            cuda_memcpy(suffix, (&raw const other).cast(), 1, MEMCPY_HOST_TO_DEVICE)
        })?;
        for (address, expected) in [(tail, marker), (suffix, other)] {
            let mut read = 0_u8;
            // SAFETY: both pages remain mapped and the host output is writable.
            setup("cudaMemcpy", unsafe {
                cuda_memcpy((&raw mut read).cast(), address, 1, MEMCPY_DEVICE_TO_HOST)
            })?;
            assert_eq!(read, expected);
        }
        device.finish_idle()
    }
}
