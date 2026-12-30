//! The CUDA driver: one non-blocking stream on one device, kernels from
//! `cuda/keccak_gkr/device.cu`. The runtime calls sit behind [`Runtime`], so host tests can
//! fail chosen calls and check what the driver still owns.

use std::collections::BTreeSet;
use std::ffi::c_void;

use super::launch::{
    Address, BuildLaunch, Driver, EqLaunch, FoldLaunch, InputsLaunch, Launch, MiddleLaunch,
    ProductsLaunch, SharedTickPlan, SkipLaunch, WalkLaunch, WitnessLaunch,
};
use super::KeccakGkrError;
use crate::device::DeviceTable;

// SAFETY: device.cu uses these C signatures, opaque stream handles and repr(C) launch records.
unsafe extern "C" {
    fn bjk_cuda_bind(device: i32) -> i32;
    fn bjk_cuda_stream_create(stream: *mut u64) -> i32;
    fn bjk_cuda_stream_destroy(stream: u64) -> i32;
    fn bjk_cuda_malloc(address: *mut u64, bytes: u64) -> i32;
    fn bjk_cuda_free(address: u64) -> i32;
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

/// The CUDA runtime calls the driver makes. Each returns a CUDA status, zero on success.
pub(super) trait Runtime: Send {
    fn bind(&mut self, device: i32) -> i32;
    fn stream_create(&mut self, stream: &mut u64) -> i32;
    fn stream_destroy(&mut self, stream: u64) -> i32;
    fn malloc(&mut self, address: &mut Address, bytes: usize) -> i32;
    /// Waits until the stream has no queued work, whatever status it then reports.
    fn synchronize(&mut self, stream: u64) -> i32;
    /// # Safety
    /// `address` came from `malloc`, is not yet freed, and no queued work uses it.
    unsafe fn free(&mut self, address: Address) -> i32;
    /// Queues a copy of `bytes` bytes from `src` to `dst`.
    ///
    /// # Safety
    /// `src` stays readable until the stream synchronizes, and `dst` holds `bytes` bytes.
    unsafe fn upload(&mut self, stream: u64, dst: Address, src: *const u8, bytes: usize) -> i32;
    /// Copies `bytes` bytes from `src` to `dst`, then synchronizes the stream.
    ///
    /// # Safety
    /// `dst` is writable for `bytes` bytes, and `src` holds them.
    unsafe fn download(&mut self, stream: u64, dst: *mut u8, src: Address, bytes: usize) -> i32;
    /// # Safety
    /// `dst` holds `bytes` bytes.
    unsafe fn zero(&mut self, stream: u64, dst: Address, bytes: usize) -> i32;
    /// # Safety
    /// Every address in `launch` lies in a live allocation sized for the kernel.
    unsafe fn launch(&mut self, stream: u64, launch: &Launch) -> i32;
    /// # Safety
    /// `state` points to the live shared-tick buffer and every address in `plan` is valid.
    unsafe fn shared_tick_init(
        &mut self,
        _stream: u64,
        _state: Address,
        _plan: &SharedTickPlan,
    ) -> i32 {
        1
    }
    /// # Safety
    /// `state` points to an initialized shared-tick buffer on `stream`.
    unsafe fn shared_tick_nibbles(&mut self, _stream: u64, _state: Address) -> i32 {
        1
    }
    /// # Safety
    /// `launch` addresses and `rho_dev` point to live device buffers on `stream`.
    unsafe fn shared_tick_fold(
        &mut self,
        _stream: u64,
        _launch: &FoldLaunch,
        _rho_dev: Address,
    ) -> i32 {
        1
    }
    /// # Safety
    /// `state` points to an initialized shared-tick buffer on `stream`.
    unsafe fn shared_tick_step(&mut self, _stream: u64, _state: Address, _round: u32) -> i32 {
        1
    }
    /// # Safety
    /// `state` points to a shared-tick buffer whose rounds completed on `stream`.
    unsafe fn shared_tick_finish(&mut self, _stream: u64, _state: Address) -> i32 {
        1
    }
}

/// The CUDA runtime, through the entry points of `cuda/keccak_gkr/device.cu`.
pub(super) struct CudaRuntime;

impl Runtime for CudaRuntime {
    fn bind(&mut self, device: i32) -> i32 {
        // SAFETY: selects a device; no memory is touched.
        unsafe { bjk_cuda_bind(device) }
    }

    fn stream_create(&mut self, stream: &mut u64) -> i32 {
        // SAFETY: writes one stream handle.
        unsafe { bjk_cuda_stream_create(stream) }
    }

    fn stream_destroy(&mut self, stream: u64) -> i32 {
        // SAFETY: the driver destroys its own stream once, after its last use.
        unsafe { bjk_cuda_stream_destroy(stream) }
    }

    fn malloc(&mut self, address: &mut Address, bytes: usize) -> i32 {
        // SAFETY: writes one device address.
        unsafe { bjk_cuda_malloc(address, bytes as u64) }
    }

    fn synchronize(&mut self, stream: u64) -> i32 {
        crate::device::telemetry::called("cudaStreamSynchronize");
        // SAFETY: waits on a stream; no memory is touched.
        unsafe { bjk_cuda_synchronize(stream) }
    }

    unsafe fn free(&mut self, address: Address) -> i32 {
        // SAFETY: the caller guarantees `address` is a live, idle allocation.
        unsafe { bjk_cuda_free(address) }
    }

    unsafe fn upload(&mut self, stream: u64, dst: Address, src: *const u8, bytes: usize) -> i32 {
        // SAFETY: the caller keeps `src` readable until the copy completes and sizes `dst`.
        unsafe { bjk_cuda_upload(stream, dst, src.cast(), bytes as u64) }
    }

    unsafe fn download(&mut self, stream: u64, dst: *mut u8, src: Address, bytes: usize) -> i32 {
        crate::device::telemetry::called("cudaStreamSynchronize");
        // SAFETY: the call synchronizes the stream before returning, so `dst` outlives the copy.
        unsafe { bjk_cuda_download(stream, dst.cast(), src, bytes as u64) }
    }

    unsafe fn zero(&mut self, stream: u64, dst: Address, bytes: usize) -> i32 {
        // SAFETY: the caller sizes `dst` for `bytes`.
        unsafe { bjk_cuda_zero(stream, dst, bytes as u64) }
    }

    unsafe fn launch(&mut self, stream: u64, launch: &Launch) -> i32 {
        // SAFETY: the caller builds every launch from live allocations; the launch record is
        // copied into the kernel parameters before the call returns.
        unsafe {
            match launch {
                Launch::Witness(l) => bjk_cuda_witness(stream, l),
                Launch::Walk(l) => {
                    crate::device::telemetry::called("cudaStreamSynchronize");
                    bjk_cuda_walk(stream, l)
                }
                Launch::Eq(l) => bjk_cuda_eq(stream, l),
                Launch::Middle(l) => bjk_cuda_middle(stream, l),
                Launch::Products(l) => bjk_cuda_products(stream, l),
                Launch::Skip(l) => bjk_cuda_skip(stream, l),
                Launch::Build(l) => bjk_cuda_build(stream, l),
                Launch::Fold(l) => bjk_cuda_fold(stream, l),
                Launch::Inputs(l) => bjk_cuda_inputs(stream, l),
            }
        }
    }

    unsafe fn shared_tick_init(
        &mut self,
        stream: u64,
        state: Address,
        plan: &SharedTickPlan,
    ) -> i32 {
        // SAFETY: `state` and `plan` addresses are validated by the caller; `plan` is copied into kernel parameters before returning.
        unsafe { bjk_cuda_shared_tick_init(stream, state, plan) }
    }

    unsafe fn shared_tick_nibbles(&mut self, stream: u64, state: Address) -> i32 {
        // SAFETY: `state` points to the live shared-tick buffer on this stream.
        unsafe { bjk_cuda_shared_tick_nibbles(stream, state) }
    }

    unsafe fn shared_tick_fold(
        &mut self,
        stream: u64,
        launch: &FoldLaunch,
        rho_dev: Address,
    ) -> i32 {
        // SAFETY: `launch` and `rho_dev` reference live allocations on this stream.
        unsafe { bjk_cuda_shared_tick_fold(stream, launch, rho_dev) }
    }

    unsafe fn shared_tick_step(&mut self, stream: u64, state: Address, round: u32) -> i32 {
        // SAFETY: `state` points to the live shared-tick buffer on this stream.
        unsafe { bjk_cuda_shared_tick_step(stream, state, round) }
    }

    unsafe fn shared_tick_finish(&mut self, stream: u64, state: Address) -> i32 {
        // SAFETY: `state` points to the live shared-tick buffer on this stream.
        unsafe { bjk_cuda_shared_tick_finish(stream, state) }
    }
}

/// A stream on one CUDA device. The driver owns each allocation until a free of it succeeds,
/// and frees the rest when it drops.
pub(super) struct CudaDriver<R: Runtime> {
    runtime: R,
    device: i32,
    stream: u64,
    arena: Option<DeviceTable<u8>>,
    allocations: BTreeSet<Address>,
    /// Copies of upload sources that queued copies may still read. The driver releases them
    /// once the stream synchronizes.
    staging: Vec<Box<[u8]>>,
}

impl CudaDriver<CudaRuntime> {
    pub(super) fn in_arena(table: DeviceTable<u8>) -> Self {
        let device = table.ctx.device();
        Self {
            runtime: CudaRuntime,
            device: device.ordinal,
            stream: device.compute.addr() as u64,
            arena: Some(table),
            allocations: BTreeSet::new(),
            staging: Vec::new(),
        }
    }

    pub(super) fn open(device: i32) -> Result<Self, KeccakGkrError> {
        Self::with_runtime(CudaRuntime, device)
    }
}

impl<R: Runtime> CudaDriver<R> {
    fn with_runtime(mut runtime: R, device: i32) -> Result<Self, KeccakGkrError> {
        let mut stream = 0;
        check("cudaSetDevice", runtime.bind(device))?;
        check("cudaStreamCreate", runtime.stream_create(&mut stream))?;
        Ok(Self {
            runtime,
            device,
            stream,
            arena: None,
            allocations: BTreeSet::new(),
            staging: Vec::new(),
        })
    }

    /// Makes this driver's device current on the calling thread.
    fn bind(&mut self) -> Result<(), KeccakGkrError> {
        check("cudaSetDevice", self.runtime.bind(self.device))
    }
}

impl<R: Runtime> Driver for CudaDriver<R> {
    fn arena(&self) -> Option<&DeviceTable<u8>> {
        self.arena.as_ref()
    }

    fn alloc(&mut self, bytes: usize) -> Result<Address, KeccakGkrError> {
        self.bind()?;
        let mut address = 0;
        check("cudaMalloc", self.runtime.malloc(&mut address, bytes))?;
        let _inserted = self.allocations.insert(address);
        Ok(address)
    }

    fn upload(&mut self, dst: Address, bytes: &[u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // The copy may read its source after this call returns, so it reads a copy that the
        // driver keeps until the stream synchronizes, not the caller's slice.
        let source: Box<[u8]> = bytes.into();
        let (src, len) = (source.as_ptr(), source.len());
        self.staging.push(source);
        // SAFETY: `src` stays in `staging` until the stream synchronizes; the engine sizes `dst`.
        check("cudaMemcpyAsync", unsafe {
            self.runtime.upload(self.stream, dst, src, len)
        })
    }

    fn download(&mut self, src: Address, out: &mut [u8]) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the call synchronizes the stream before returning, so `out` outlives the copy.
        check("cudaMemcpyAsync", unsafe {
            self.runtime
                .download(self.stream, out.as_mut_ptr(), src, out.len())
        })?;
        self.staging.clear();
        Ok(())
    }

    fn zero(&mut self, dst: Address, bytes: usize) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine sizes `dst` for `bytes`.
        check("cudaMemsetAsync", unsafe {
            self.runtime.zero(self.stream, dst, bytes)
        })
    }

    fn launch(&mut self, launch: &Launch) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine builds every launch from live allocations of this driver.
        check("kernel launch", unsafe {
            self.runtime.launch(self.stream, launch)
        })
    }

    fn synchronize(&mut self) -> Result<(), KeccakGkrError> {
        self.bind()?;
        check(
            "cudaStreamSynchronize",
            self.runtime.synchronize(self.stream),
        )?;
        self.staging.clear();
        Ok(())
    }

    fn shared_tick_init(
        &mut self,
        state: Address,
        plan: &SharedTickPlan,
    ) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: the engine builds `state` and `plan` from live allocations on this stream.
        check("bjk_cuda_shared_tick_init", unsafe {
            self.runtime.shared_tick_init(self.stream, state, plan)
        })
    }

    fn shared_tick_nibbles(&mut self, state: Address) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_nibbles", unsafe {
            self.runtime.shared_tick_nibbles(self.stream, state)
        })
    }

    fn shared_tick_fold(
        &mut self,
        launch: &FoldLaunch,
        rho_dev: Address,
    ) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `launch` and `rho_dev` lie in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_fold", unsafe {
            self.runtime.shared_tick_fold(self.stream, launch, rho_dev)
        })
    }

    fn shared_tick_step(&mut self, state: Address, round: u32) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_step", unsafe {
            self.runtime.shared_tick_step(self.stream, state, round)
        })
    }

    fn shared_tick_finish(&mut self, state: Address) -> Result<(), KeccakGkrError> {
        self.bind()?;
        // SAFETY: `state` lies in this driver's live arena allocation.
        check("bjk_cuda_shared_tick_finish", unsafe {
            self.runtime.shared_tick_finish(self.stream, state)
        })
    }
}

impl<R: Runtime> Drop for CudaDriver<R> {
    fn drop(&mut self) {
        if let Some(table) = &self.arena {
            // The context owns the stream. Drain it before releasing the lease.
            if table.ctx.sync().is_err() {
                std::mem::forget(std::mem::take(&mut self.staging));
            }
            return;
        }
        if self.bind().is_err() {
            // Queued copies may still read the staging, so it leaks with the device memory.
            std::mem::forget(std::mem::take(&mut self.staging));
            return;
        }
        let _ = self.runtime.synchronize(self.stream);
        self.staging.clear();
        for address in std::mem::take(&mut self.allocations) {
            // SAFETY: every tracked address came from `malloc` and is freed once, after the
            // stream went idle.
            let _ = unsafe { self.runtime.free(address) };
        }
        let _ = self.runtime.stream_destroy(self.stream);
    }
}
