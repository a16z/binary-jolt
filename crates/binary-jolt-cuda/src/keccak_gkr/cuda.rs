//! The CUDA driver on the session's compute stream, calling kernels from
//! `cuda/keccak_gkr/device.cu` over a leased arena table.

use std::ffi::c_void;

use super::launch::{
    Address, BuildLaunch, EqLaunch, FoldLaunch, InputsLaunch, Launch, MiddleLaunch, ProductsLaunch,
    SharedTickPlan, SkipLaunch, WalkLaunch, WitnessLaunch,
};
use super::KeccakGkrError;
use crate::device::DeviceTable;

// SAFETY: device.cu uses these C signatures, opaque stream handles and repr(C) launch records.
unsafe extern "C" {
    fn bjk_cuda_bind(device: i32) -> i32;
    fn bjk_cuda_upload(stream: u64, dst: u64, src: *const c_void, bytes: u64) -> i32;
    fn bjk_cuda_download(stream: u64, dst: *mut c_void, src: u64, bytes: u64) -> i32;
    fn bjk_cuda_zero(stream: u64, dst: u64, bytes: u64) -> i32;
    fn bjk_cuda_synchronize(stream: u64) -> i32;
    fn bjk_cuda_witness(stream: u64, launch: *const WitnessLaunch) -> i32;
    fn bjk_cuda_walk(stream: u64, launch: *const WalkLaunch) -> i32;
    fn bjk_cuda_eq(stream: u64, launch: *const EqLaunch) -> i32;
    fn bjk_cuda_middle(stream: u64, launch: *const MiddleLaunch) -> i32;
    fn bjk_cuda_products(stream: u64, launch: *const ProductsLaunch) -> i32;
    fn bjk_cuda_skip(stream: u64, launch: *const SkipLaunch) -> i32;
    fn bjk_cuda_build(stream: u64, launch: *const BuildLaunch) -> i32;
    fn bjk_cuda_fold(stream: u64, launch: *const FoldLaunch) -> i32;
    fn bjk_cuda_inputs(stream: u64, launch: *const InputsLaunch) -> i32;
    fn bjk_cuda_shared_tick_init(stream: u64, state: u64, plan: *const SharedTickPlan) -> i32;
    fn bjk_cuda_shared_tick_nibbles(stream: u64, state: u64) -> i32;
    fn bjk_cuda_shared_tick_fold(stream: u64, launch: *const FoldLaunch, rho_dev: u64) -> i32;
    fn bjk_cuda_shared_tick_step(stream: u64, state: u64, round: u32) -> i32;
    fn bjk_cuda_shared_tick_finish(stream: u64, state: u64) -> i32;
}

fn check(operation: &'static str, status: i32) -> Result<(), KeccakGkrError> {
    if status == 0 {
        Ok(())
    } else {
        Err(KeccakGkrError::Driver { operation, status })
    }
}

/// Launches Keccak GKR kernels on the compute stream of a leased arena table.
pub(super) struct CudaDriver {
    device: i32,
    stream: u64,
    arena: DeviceTable<u8>,
    /// Copies of upload sources that queued copies may still read. Released
    /// once the stream synchronizes.
    staging: Vec<Box<[u8]>>,
}

impl CudaDriver {
    pub(super) fn in_arena(table: DeviceTable<u8>) -> Self {
        let device = table.ctx.device();
        Self {
            device: device.ordinal,
            stream: device.compute.addr() as u64,
            arena: table,
            staging: Vec::new(),
        }
    }

    pub(super) fn arena(&self) -> &DeviceTable<u8> {
        &self.arena
    }

    fn bind(&mut self) -> Result<(), KeccakGkrError> {
        // SAFETY: selects a device; no memory is touched.
        check("cudaSetDevice", unsafe { bjk_cuda_bind(self.device) })
    }

    pub(super) fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // Retain a copy until the stream synchronizes so the caller's slice may drop.
        let source: Box<[u8]> = bytes.into();
        let (src, len) = (source.as_ptr(), source.len() as u64);
        self.staging.push(source);
        // SAFETY: `src` stays in `staging` until the stream synchronizes; the engine sizes `dst`.
        check("cudaMemcpyAsync", unsafe {
            bjk_cuda_upload(self.stream, dst, src.cast(), len)
        })
    }

    pub(super) fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        crate::device::telemetry::called("cudaStreamSynchronize");
        // SAFETY: `bjk_cuda_download` synchronizes the stream before returning, so `out` outlives the copy.
        check("cudaMemcpyAsync", unsafe {
            bjk_cuda_download(self.stream, out.as_mut_ptr().cast(), src, out.len() as u64)
        })?;
        self.staging.clear();
        Ok(())
    }

    pub(super) fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine sizes `dst` for `bytes`.
        check("cudaMemsetAsync", unsafe {
            bjk_cuda_zero(self.stream, dst, bytes as u64)
        })
    }

    pub(super) fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: every launch address lies in `self.arena`; launch structs copy into kernel args before return.
        let status = unsafe {
            match launch {
                Launch::Witness(l) => bjk_cuda_witness(self.stream, l),
                Launch::Walk(l) => {
                    crate::device::telemetry::called("cudaStreamSynchronize");
                    bjk_cuda_walk(self.stream, l)
                }
                Launch::Eq(l) => bjk_cuda_eq(self.stream, l),
                Launch::Middle(l) => bjk_cuda_middle(self.stream, l),
                Launch::Products(l) => bjk_cuda_products(self.stream, l),
                Launch::Skip(l) => bjk_cuda_skip(self.stream, l),
                Launch::Build(l) => bjk_cuda_build(self.stream, l),
                Launch::Fold(l) => bjk_cuda_fold(self.stream, l),
                Launch::Inputs(l) => bjk_cuda_inputs(self.stream, l),
            }
        };
        check("kernel launch", status)
    }

    pub(super) fn synchronize(&mut self) -> Result<(), KeccakGkrError> {
        self.bind()?;
        crate::device::telemetry::called("cudaStreamSynchronize");
        // SAFETY: waits on the session's live compute stream.
        check("cudaStreamSynchronize", unsafe {
            bjk_cuda_synchronize(self.stream)
        })?;
        self.staging.clear();
        Ok(())
    }

    pub(super) fn shared_tick_init(
        &mut self,
        state: Address,
        plan: &SharedTickPlan,
    ) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` and `plan` reference live arena buffers on `self.stream`.
        check("bjk_cuda_shared_tick_init", unsafe {
            bjk_cuda_shared_tick_init(self.stream, state, plan)
        })
    }

    pub(super) fn shared_tick_nibbles(&mut self, state: Address) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_nibbles", unsafe {
            bjk_cuda_shared_tick_nibbles(self.stream, state)
        })
    }

    pub(super) fn shared_tick_fold(
        &mut self,
        launch: &FoldLaunch,
        rho_dev: Address,
    ) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `launch` and `rho_dev` lie in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_fold", unsafe {
            bjk_cuda_shared_tick_fold(self.stream, launch, rho_dev)
        })
    }

    pub(super) fn shared_tick_step(
        &mut self,
        state: Address,
        round: u32,
    ) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_step", unsafe {
            bjk_cuda_shared_tick_step(self.stream, state, round)
        })
    }

    pub(super) fn shared_tick_finish(&mut self, state: Address) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_finish", unsafe {
            bjk_cuda_shared_tick_finish(self.stream, state)
        })
    }
}

impl Drop for CudaDriver {
    fn drop(&mut self) {
        // The context owns the stream. Drain it before releasing the arena lease.
        if self.arena.ctx.sync().is_err() {
            std::mem::forget(std::mem::take(&mut self.staging));
        }
    }
}
