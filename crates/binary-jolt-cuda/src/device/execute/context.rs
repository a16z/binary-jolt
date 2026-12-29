//! Arena-resident execution entry for single-pass device segment execution.
//!
//! Kernel lanes that change the host packing, upload layout, resident program
//! format, scratch sizing, device pass pipeline, or port sidecar unpacking
//! replace the internals of [`ExecProgram::resident_bytes`],
//! [`ExecProgram::upload_resident`], [`ExecPreparedChunk::pack`],
//! [`upload_exec_chunk`], [`execute_segments_on_context`], and
//! [`ExecPreparedChunk::unpack_port_sidecar_entry`] while keeping the public
//! signatures stable so the shared judge runs unchanged.

use std::mem::{size_of, MaybeUninit};
use std::ptr;

use binary_jolt_arith::BitsRow;
use binary_jolt_isa::PortCycle;

use super::{
    bjg_execute_segments, build_exec_args, finalize_selector_counts, port_call_to_port_cycle,
    record_scratch_stride, slice_u64, unpack_port_sidecars, validate_port_header, DeviceBinaryOp,
    DeviceMOp, DevicePortCall, DeviceSelectorCounts, DeviceStraddle, ExecBoundary, ExecCheckpoint,
    ExecChunkInput, ExecChunkSpec, ExecError, ExecFault, ExecH2dBreakdown, ExecInst,
    ExecLaunchPointers, ExecPortRecord, ExecProgram, ExecRecordExpect, ExecSegment,
    ExecSidecarCounts, ExecSidecarPortRaw, ExecStats, EXEC_WORDS, SELECTOR_ROWS,
};
use crate::device::budget::Shape;
use crate::device::context::{LeaseToken, ProofContext, RegionLease};
use crate::device::ffi::{cuda_memset_async, SUCCESS};
use crate::device::table::DeviceTable;
use crate::device::Device;

const SCRATCH_ALIGN: usize = 256;

const _: () = assert!(size_of::<ExecInst>() == 16);
const _: () = assert!(size_of::<ExecCheckpoint>() == 288);
const _: () = assert!(size_of::<ExecSegment>() == 56);
const _: () = assert!(size_of::<ExecPortRecord>() == 24);
const _: () = assert!(size_of::<ExecRecordExpect>() == 4);
const _: () = assert!(size_of::<ExecFault>() == 24);
const _: () = assert!(size_of::<ExecStats>() == 16);
const _: () = assert!(size_of::<DeviceMOp>() == 24);
const _: () = assert!(size_of::<ExecSidecarPortRaw>() == 48);
const _: () = assert!(size_of::<DeviceStraddle>() == 64);
const _: () = assert!(size_of::<DeviceBinaryOp>() == 72);

fn align_up(offset: usize) -> Result<usize, ExecError> {
    offset
        .checked_add(SCRATCH_ALIGN - 1)
        .map(|n| n & !(SCRATCH_ALIGN - 1))
        .ok_or(ExecError::Overflow("scratch alignment"))
}

/// Views a contiguous slice of a `#[repr(C)]` no-padding device type as raw bytes.
///
/// # Safety
/// `T` must be `#[repr(C)]` with no uninitialized padding bytes.
unsafe fn pod_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    let bytes = size_of_val(slice);
    // SAFETY: caller guarantees `T` has no padding bytes and `slice` is valid for `bytes`.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), bytes) }
}

/// Reads a slice of `#[repr(C)]` no-padding values from an aligned offset in `scratch`.
///
/// # Safety
/// `T` must be `#[repr(C)]`, valid for every bit pattern, and have no implicit padding bytes.
unsafe fn read_pod_vec<T: Copy>(
    ctx: &ProofContext,
    scratch: &DeviceTable<u8>,
    region: ScratchRegion,
    count: usize,
) -> Result<Vec<T>, ExecError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let expected = count
        .checked_mul(size_of::<T>())
        .ok_or(ExecError::Overflow("pod readback bytes"))?;
    if expected != region.bytes {
        return Err(ExecError::Geometry("scratch readback size mismatch"));
    }
    let mut out = Vec::<T>::with_capacity(count);
    // SAFETY: `out` has capacity for `expected` bytes and `MaybeUninit<u8>` allows uninit backing.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), expected)
    };
    ctx.read_bytes_at(scratch, region.offset, dst)?;
    // SAFETY: `T` admits every bit pattern and `read_bytes_at` initialized all `expected` bytes.
    unsafe { out.set_len(count) };
    Ok(out)
}

/// Reads a single `#[repr(C)]` no-padding value from `scratch`.
///
/// # Safety
/// `T` must be `#[repr(C)]`, valid for every bit pattern, and have no implicit padding bytes.
unsafe fn read_pod_one<T: Copy>(
    ctx: &ProofContext,
    scratch: &DeviceTable<u8>,
    region: ScratchRegion,
) -> Result<T, ExecError> {
    if region.bytes != size_of::<T>() {
        return Err(ExecError::Geometry("scratch pod size mismatch"));
    }
    let mut value = MaybeUninit::<T>::uninit();
    // SAFETY: `value` holds `size_of::<T>()` writable bytes as `MaybeUninit<u8>`.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(value.as_mut_ptr().cast::<MaybeUninit<u8>>(), size_of::<T>())
    };
    ctx.read_bytes_at(scratch, region.offset, dst)?;
    // SAFETY: `T` admits every bit pattern and `read_bytes_at` initialized every byte.
    Ok(unsafe { value.assume_init() })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ScratchRegion {
    offset: usize,
    bytes: usize,
}

impl ScratchRegion {
    fn alloc(
        cursor: &mut usize,
        count: usize,
        elem_size: usize,
        label: &'static str,
    ) -> Result<Self, ExecError> {
        let bytes = count
            .checked_mul(elem_size)
            .ok_or(ExecError::Overflow(label))?;
        let offset = align_up(*cursor)?;
        *cursor = offset
            .checked_add(bytes)
            .ok_or(ExecError::Overflow(label))?;
        Ok(Self { offset, bytes })
    }

    fn ptr_const<T>(self, base: *const u8) -> *const T {
        if self.bytes == 0 {
            ptr::null()
        } else {
            base.wrapping_byte_add(self.offset).cast::<T>()
        }
    }

    fn ptr_mut<T>(self, base: *mut u8) -> *mut T {
        if self.bytes == 0 {
            ptr::null_mut()
        } else {
            base.wrapping_byte_add(self.offset).cast::<T>()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScratchLayout {
    checkpoints: ScratchRegion,
    segments: ScratchRegion,
    tape: ScratchRegion,
    ports: ScratchRegion,
    post_words: ScratchRegion,
    expected_records: ScratchRegion,
    input_end: usize,
    record_scratch: ScratchRegion,
    fault: ScratchRegion,
    stats: ScratchRegion,
    selector_counts: ScratchRegion,
    zero_end: usize,
    boundaries: ScratchRegion,
    sidecar_m: ScratchRegion,
    sidecar_port: ScratchRegion,
    sidecar_straddle: ScratchRegion,
    sidecar_binary: ScratchRegion,
    total_bytes: usize,
}

impl ScratchLayout {
    fn compute(program: &ExecProgram, chunk: &ExecChunkInput) -> Result<Self, ExecError> {
        let mut cursor = 0_usize;
        let checkpoints = ScratchRegion::alloc(
            &mut cursor,
            chunk.checkpoints.len(),
            size_of::<ExecCheckpoint>(),
            "checkpoints scratch",
        )?;
        let segments = ScratchRegion::alloc(
            &mut cursor,
            chunk.segments.len(),
            size_of::<ExecSegment>(),
            "segments scratch",
        )?;
        let tape = ScratchRegion::alloc(
            &mut cursor,
            chunk.tape.len(),
            size_of::<u64>(),
            "tape scratch",
        )?;
        let ports = ScratchRegion::alloc(
            &mut cursor,
            chunk.ports.len(),
            size_of::<ExecPortRecord>(),
            "ports scratch",
        )?;
        let post_words = ScratchRegion::alloc(
            &mut cursor,
            chunk.post_words.len(),
            size_of::<u64>(),
            "post_words scratch",
        )?;
        let expected_records = ScratchRegion::alloc(
            &mut cursor,
            chunk.expected_records.len(),
            size_of::<ExecRecordExpect>(),
            "expected_records scratch",
        )?;
        let input_end = align_up(cursor)?;
        cursor = input_end;

        let stride = record_scratch_stride(program.domain_count) as usize;
        let record_scratch_elems = chunk
            .segments
            .len()
            .checked_mul(stride)
            .ok_or(ExecError::Overflow("record_scratch elements"))?;
        // Place all zero-initialized accumulators contiguously so launch clears them in one memset,
        // keeping `boundaries` and all four sidecar arrays untouched (still poisoned before write).
        let record_scratch = ScratchRegion::alloc(
            &mut cursor,
            record_scratch_elems,
            size_of::<u16>(),
            "record_scratch bytes",
        )?;
        let fault = ScratchRegion::alloc(&mut cursor, 1, size_of::<ExecFault>(), "fault scratch")?;
        let stats = ScratchRegion::alloc(&mut cursor, 1, size_of::<ExecStats>(), "stats scratch")?;
        let selector_counts = ScratchRegion::alloc(
            &mut cursor,
            SELECTOR_ROWS,
            size_of::<u64>(),
            "selector_counts scratch",
        )?;
        let zero_end = align_up(cursor)?;
        cursor = zero_end;

        let boundaries = ScratchRegion::alloc(
            &mut cursor,
            if program.zicclsm {
                chunk.segments.len()
            } else {
                0
            },
            size_of::<ExecBoundary>(),
            "boundaries scratch",
        )?;
        let sc = chunk.sidecar_counts;
        let sidecar_m = ScratchRegion::alloc(
            &mut cursor,
            sc.m as usize,
            size_of::<DeviceMOp>(),
            "sidecar_m scratch",
        )?;
        let sidecar_port = ScratchRegion::alloc(
            &mut cursor,
            sc.port as usize,
            size_of::<ExecSidecarPortRaw>(),
            "sidecar_port scratch",
        )?;
        let sidecar_straddle = ScratchRegion::alloc(
            &mut cursor,
            sc.straddle as usize,
            size_of::<DeviceStraddle>(),
            "sidecar_straddle scratch",
        )?;
        let sidecar_binary = ScratchRegion::alloc(
            &mut cursor,
            sc.binary as usize,
            size_of::<DeviceBinaryOp>(),
            "sidecar_binary scratch",
        )?;
        let total_bytes = align_up(cursor)?;

        Ok(Self {
            checkpoints,
            segments,
            tape,
            ports,
            post_words,
            expected_records,
            input_end,
            record_scratch,
            fault,
            stats,
            selector_counts,
            zero_end,
            boundaries,
            sidecar_m,
            sidecar_port,
            sidecar_straddle,
            sidecar_binary,
            total_bytes,
        })
    }
}

impl ExecProgram {
    /// Device byte capacity required to hold the resident lowered program table.
    pub fn resident_bytes(&self) -> usize {
        self.program_bytes()
    }

    /// Uploads the immutable lowered program table into a preallocated arena region.
    pub fn upload_resident(
        &self,
        ctx: &ProofContext,
        table: &DeviceTable<u8>,
    ) -> Result<(), ExecError> {
        let bytes = self.resident_bytes();
        if table.len() < bytes {
            return Err(ExecError::Geometry(
                "resident program table smaller than program_bytes",
            ));
        }
        if bytes != 0 {
            // SAFETY: `ExecInst` is `#[repr(C, align(16))]` with 16 bytes and no padding.
            let raw = unsafe { pod_bytes(&self.instructions) };
            ctx.write_host_at(table, 0, raw)?;
        }
        Ok(())
    }
}

/// Host-packed chunk ready for arena H2D upload and [`execute_segments_on_context`].
///
/// This is the lane-owned host packer hook: kernel lanes may reorder segments,
/// compress the tape, compact upload descriptors, or request extra scratch
/// inside [`ExecPreparedChunk::pack`] without modifying callers.
#[derive(Clone, Debug)]
pub struct ExecPreparedChunk {
    chunk: ExecChunkInput,
    layout: ScratchLayout,
}

impl ExecPreparedChunk {
    /// Validates and host-packs `spec` for `program`.
    pub fn pack(program: &ExecProgram, spec: ExecChunkSpec) -> Result<Self, ExecError> {
        let chunk = ExecChunkInput::new(program, spec)?;
        let layout = ScratchLayout::compute(program, &chunk)?;
        Ok(Self { chunk, layout })
    }

    /// Exact per-chunk H2D payload bytes transferred by [`upload_exec_chunk`].
    pub fn upload_bytes(&self) -> usize {
        self.chunk.h2d_breakdown(0).per_chunk_bytes()
    }

    /// Minimum 256-byte-aligned byte length required for the arena `scratch` table.
    pub const fn scratch_bytes(&self) -> usize {
        self.layout.total_bytes
    }

    pub const fn admitted_rows(&self) -> u32 {
        self.chunk.admitted_rows
    }

    pub const fn cycles(&self) -> u32 {
        self.chunk.cycles
    }

    pub const fn segment_count(&self) -> usize {
        self.chunk.segments.len()
    }

    pub const fn sidecar_counts(&self) -> ExecSidecarCounts {
        self.chunk.sidecar_counts
    }

    pub const fn padding_selector(&self) -> u8 {
        self.chunk.padding_selector
    }

    pub fn h2d_breakdown(&self, program_bytes: usize) -> ExecH2dBreakdown {
        self.chunk.h2d_breakdown(program_bytes)
    }

    /// Recovers one host [`PortCycle`] from a raw device sidecar entry and this
    /// chunk's host tape and post-words.
    pub fn unpack_port_sidecar_entry(
        &self,
        raw: &ExecSidecarPortRaw,
    ) -> Result<PortCycle, ExecError> {
        if raw._pad != 0 {
            return Err(ExecError::Geometry("nonzero port sidecar padding"));
        }
        let call = DevicePortCall {
            first_addr: raw.first_addr,
            cycle: raw.cycle,
            pre_off: 0,
            post_start: raw.post_start,
            advice_code: raw.advice_code,
            pre_len: raw.pre_len,
            post_len: raw.post_len,
            port_count: raw.port_count,
            _pad: [0; 5],
        };
        let _ = validate_port_header(&call)?;
        let pre_words = slice_u64(&self.chunk.tape, raw.tape_off, raw.pre_len)?;
        port_call_to_port_cycle(&call, pre_words, &self.chunk.post_words)
    }

    /// Unpacks all raw port sidecar entries into compact device-sidecar format.
    pub fn unpack_port_sidecars(
        &self,
        raw: &[ExecSidecarPortRaw],
    ) -> Result<(Vec<DevicePortCall>, Vec<u64>), ExecError> {
        unpack_port_sidecars(raw, &self.chunk.tape, &self.chunk.post_words)
    }

    /// Validates pre-padding selector counts and adds the padding tail count.
    pub fn finalize_selector_counts(
        &self,
        counts: [u64; SELECTOR_ROWS],
    ) -> Result<DeviceSelectorCounts, ExecError> {
        finalize_selector_counts(
            counts,
            self.chunk.admitted_rows,
            self.chunk.cycles,
            self.chunk.padding_selector,
        )
    }
}

/// Arena-resident per-row outputs and shared scratch table for one chunk launch.
#[derive(Clone, Copy)]
pub struct ExecContextOutputs<'a> {
    pub words: [Option<&'a DeviceTable<u64>>; EXEC_WORDS],
    pub index: &'a DeviceTable<u32>,
    pub ram_trace: &'a DeviceTable<u64>,
    pub committed_rows: &'a DeviceTable<[u64; 4]>,
    pub scratch: &'a DeviceTable<u8>,
}

/// Opaque handle binding uploaded chunk inputs and output sub-slices inside `scratch`.
#[derive(Clone, Debug)]
pub struct ExecUploadedChunk {
    layout: ScratchLayout,
    scratch_lease: LeaseToken,
    sidecar_counts: ExecSidecarCounts,
}

impl ExecUploadedChunk {
    fn check_scratch(&self, scratch: &DeviceTable<u8>) -> Result<(), ExecError> {
        if !self.scratch_lease.matches(&scratch.lease) {
            return Err(ExecError::Geometry(
                "uploaded chunk does not match scratch table",
            ));
        }
        if scratch.len() < self.layout.total_bytes {
            return Err(ExecError::Geometry(
                "scratch table smaller than uploaded layout",
            ));
        }
        Ok(())
    }
}

/// Raw sidecar buffers downloaded directly from `scratch`, before unpacking or
/// padding-selector adjustment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecRawSidecars {
    pub m_ops: Vec<DeviceMOp>,
    pub raw_ports: Vec<ExecSidecarPortRaw>,
    pub straddles: Vec<DeviceStraddle>,
    pub binary_ops: Vec<DeviceBinaryOp>,
    pub raw_selectors: [u64; SELECTOR_ROWS],
}

/// Uploads the host-packed per-chunk inputs into the input prefix of `scratch`.
/// The input prefix stays intact across repeated [`poison_exec_outputs`] and
/// [`execute_segments_on_context`] calls.
pub fn upload_exec_chunk(
    ctx: &ProofContext,
    prepared: &ExecPreparedChunk,
    scratch: &DeviceTable<u8>,
) -> Result<ExecUploadedChunk, ExecError> {
    if scratch.len() < prepared.layout.total_bytes {
        return Err(ExecError::Geometry(
            "scratch table too small for prepared chunk",
        ));
    }
    let layout = prepared.layout;
    let chunk = &prepared.chunk;
    if layout.checkpoints.bytes != 0 {
        // SAFETY: `ExecCheckpoint` is `#[repr(C)]` with 288 bytes and no padding.
        let raw = unsafe { pod_bytes(&chunk.checkpoints) };
        ctx.write_host_at(scratch, layout.checkpoints.offset, raw)?;
    }
    if layout.segments.bytes != 0 {
        // SAFETY: `ExecSegment` is `#[repr(C)]` with 56 bytes and no padding.
        let raw = unsafe { pod_bytes(&chunk.segments) };
        ctx.write_host_at(scratch, layout.segments.offset, raw)?;
    }
    if layout.tape.bytes != 0 {
        // SAFETY: `u64` has no padding.
        let raw = unsafe { pod_bytes(&chunk.tape) };
        ctx.write_host_at(scratch, layout.tape.offset, raw)?;
    }
    if layout.ports.bytes != 0 {
        // SAFETY: `ExecPortRecord` is `#[repr(C)]` with 24 bytes and no padding.
        let raw = unsafe { pod_bytes(&chunk.ports) };
        ctx.write_host_at(scratch, layout.ports.offset, raw)?;
    }
    if layout.post_words.bytes != 0 {
        // SAFETY: `u64` has no padding.
        let raw = unsafe { pod_bytes(&chunk.post_words) };
        ctx.write_host_at(scratch, layout.post_words.offset, raw)?;
    }
    if layout.expected_records.bytes != 0 {
        // SAFETY: `ExecRecordExpect` is `#[repr(C)]` with 4 bytes and no padding.
        let raw = unsafe { pod_bytes(&chunk.expected_records) };
        ctx.write_host_at(scratch, layout.expected_records.offset, raw)?;
    }
    Ok(ExecUploadedChunk {
        layout,
        scratch_lease: scratch.lease.token(),
        sidecar_counts: chunk.sidecar_counts,
    })
}

/// Fills every per-row output table and the output/transient suffix of `scratch`
/// with byte `fill` on `device.compute`, leaving uploaded inputs intact.
pub fn poison_exec_outputs(
    ctx: &ProofContext,
    program: &ExecProgram,
    uploaded: &ExecUploadedChunk,
    outputs: &ExecContextOutputs<'_>,
    fill: u8,
) -> Result<(), ExecError> {
    uploaded.check_scratch(outputs.scratch)?;
    let word_count = if program.zicclsm { EXEC_WORDS } else { 6 };
    for slot in outputs.words.iter().take(word_count) {
        let table = slot.ok_or(ExecError::Geometry("missing word output table"))?;
        ctx.fill_table_byte(table, fill)?;
    }
    ctx.fill_table_byte(outputs.index, fill)?;
    ctx.fill_table_byte(outputs.ram_trace, fill)?;
    ctx.fill_table_byte(outputs.committed_rows, fill)?;
    let output_len = uploaded
        .layout
        .total_bytes
        .checked_sub(uploaded.layout.input_end)
        .ok_or(ExecError::Overflow("poison scratch tail"))?;
    ctx.fill_byte_at(outputs.scratch, uploaded.layout.input_end, output_len, fill)?;
    Ok(())
}

/// Single production arena entry: zeroes device accumulators and launches
/// `bjg_execute_segments` asynchronously on `ctx`'s compute stream with
/// `digits_lo = null`, `digits_hi = null`, and all five sidecars enabled.
pub fn execute_segments_on_context(
    ctx: &ProofContext,
    program: &ExecProgram,
    program_table: &DeviceTable<u8>,
    prepared: &ExecPreparedChunk,
    uploaded: &ExecUploadedChunk,
    outputs: &ExecContextOutputs<'_>,
) -> Result<(), ExecError> {
    uploaded.check_scratch(outputs.scratch)?;
    if uploaded.layout != prepared.layout {
        return Err(ExecError::Geometry(
            "uploaded chunk layout does not match prepared chunk",
        ));
    }
    if program_table.len() < program.resident_bytes() {
        return Err(ExecError::Geometry(
            "program table smaller than resident_bytes",
        ));
    }
    let cycles = prepared.chunk.cycles as usize;
    let sheets = if program.two_sheets { 2 } else { 1 };
    let needed_bits = cycles
        .checked_mul(sheets)
        .ok_or(ExecError::Overflow("committed_rows len"))?;
    if outputs.index.len() < cycles
        || outputs.ram_trace.len() < cycles
        || outputs.committed_rows.len() < needed_bits
    {
        return Err(ExecError::Geometry(
            "arena output table smaller than chunk cycles",
        ));
    }

    let word_count = if program.zicclsm { EXEC_WORDS } else { 6 };
    let mut word_ptrs = [ptr::null_mut(); EXEC_WORDS];
    let mut leases: Vec<&RegionLease> = Vec::with_capacity(EXEC_WORDS + 5);
    leases.push(&program_table.lease);
    leases.push(&outputs.index.lease);
    leases.push(&outputs.ram_trace.lease);
    leases.push(&outputs.committed_rows.lease);
    leases.push(&outputs.scratch.lease);
    for (idx, dst) in word_ptrs.iter_mut().enumerate().take(word_count) {
        let table = outputs
            .words
            .get(idx)
            .and_then(|slot| *slot)
            .ok_or(ExecError::Geometry("missing word output table"))?;
        if table.len() < cycles {
            return Err(ExecError::Geometry(
                "word output table smaller than chunk cycles",
            ));
        }
        *dst = table.device_mut().cast::<u64>();
        leases.push(&table.lease);
    }

    let bits0 = outputs.committed_rows.device_mut().cast::<u64>();
    let bits1 = if program.two_sheets {
        bits0.wrapping_add(
            cycles
                .checked_mul(4)
                .ok_or(ExecError::Overflow("bits1 u64 offset"))?,
        )
    } else {
        ptr::null_mut()
    };

    let scratch_const = outputs.scratch.device().cast::<u8>();
    let scratch_mut = outputs.scratch.device_mut().cast::<u8>();
    let sl = uploaded.layout;
    let ptrs = ExecLaunchPointers {
        program: program_table.device().cast::<ExecInst>(),
        checkpoints: sl.checkpoints.ptr_const(scratch_const),
        segments: sl.segments.ptr_const(scratch_const),
        tape: sl.tape.ptr_const(scratch_const),
        ports: sl.ports.ptr_const(scratch_const),
        post_words: sl.post_words.ptr_const(scratch_const),
        expected_records: sl.expected_records.ptr_const(scratch_const),
        record_scratch: sl.record_scratch.ptr_mut(scratch_mut),
        boundaries: sl.boundaries.ptr_mut(scratch_mut),
        fault: sl.fault.ptr_mut(scratch_mut),
        stats: sl.stats.ptr_mut(scratch_mut),
        words: word_ptrs,
        digits_lo: ptr::null_mut(),
        digits_hi: ptr::null_mut(),
        index: outputs.index.device_mut().cast::<u32>(),
        ram_trace: outputs.ram_trace.device_mut().cast::<u64>(),
        bits0,
        bits1,
        sidecar_m: sl.sidecar_m.ptr_mut(scratch_mut),
        sidecar_port: sl.sidecar_port.ptr_mut(scratch_mut),
        sidecar_straddle: sl.sidecar_straddle.ptr_mut(scratch_mut),
        sidecar_binary: sl.sidecar_binary.ptr_mut(scratch_mut),
        selector_counts: sl.selector_counts.ptr_mut(scratch_mut),
    };
    let args = build_exec_args(program, &prepared.chunk, &ptrs)?;

    let zero_bytes = sl
        .zero_end
        .checked_sub(sl.input_end)
        .ok_or(ExecError::Overflow("zero scratch range"))?;
    let zero_dst = scratch_mut.wrapping_byte_add(sl.input_end).cast();
    ctx.launch_leases("bjg_execute_segments", leases.into_iter(), |stream| {
        if zero_bytes != 0 {
            // SAFETY: `[sl.input_end..sl.zero_end)` lies inside the leased `scratch` arena region
            // and covers only `record_scratch`, `fault`, `stats`, and `selector_counts`.
            let status = unsafe { cuda_memset_async(zero_dst, 0, zero_bytes, stream) };
            if status != SUCCESS {
                return status;
            }
        }
        // SAFETY: every pointer in `args` points into a live arena table leased by `ctx`
        // for the full execution of `stream`, and `build_exec_args` validated all bounds.
        unsafe { bjg_execute_segments(&raw const args, stream) }
    })?;
    Ok(())
}

/// Downloads the device sticky fault word and completion stats without aborting on nonzero faults.
pub fn read_exec_status(
    ctx: &ProofContext,
    uploaded: &ExecUploadedChunk,
    scratch: &DeviceTable<u8>,
) -> Result<(ExecFault, ExecStats), ExecError> {
    uploaded.check_scratch(scratch)?;
    // SAFETY: `ExecFault` and `ExecStats` are `#[repr(C)]` with no padding and admit all bit patterns.
    let fault: ExecFault = unsafe { read_pod_one(ctx, scratch, uploaded.layout.fault)? };
    // SAFETY: `ExecStats` is `#[repr(C)]` with no padding and admits all bit patterns.
    let stats: ExecStats = unsafe { read_pod_one(ctx, scratch, uploaded.layout.stats)? };
    Ok((fault, stats))
}

/// Downloads all five raw sidecars from `scratch` without aborting on malformed entries.
pub fn read_exec_raw_sidecars(
    ctx: &ProofContext,
    uploaded: &ExecUploadedChunk,
    scratch: &DeviceTable<u8>,
) -> Result<ExecRawSidecars, ExecError> {
    uploaded.check_scratch(scratch)?;
    let sc = uploaded.sidecar_counts;
    let sl = uploaded.layout;
    // SAFETY: every sidecar struct is `#[repr(C)]` with explicit `_pad` fields and no implicit padding.
    let m_ops = unsafe { read_pod_vec(ctx, scratch, sl.sidecar_m, sc.m as usize)? };
    // SAFETY: `ExecSidecarPortRaw` is `#[repr(C)]` with explicit `_pad` and no implicit padding.
    let raw_ports = unsafe { read_pod_vec(ctx, scratch, sl.sidecar_port, sc.port as usize)? };
    // SAFETY: `DeviceStraddle` is `#[repr(C)]` with explicit `_pad` and no implicit padding.
    let straddles =
        unsafe { read_pod_vec(ctx, scratch, sl.sidecar_straddle, sc.straddle as usize)? };
    // SAFETY: `DeviceBinaryOp` is `#[repr(C)]` with explicit `_pad` and no implicit padding.
    let binary_ops = unsafe { read_pod_vec(ctx, scratch, sl.sidecar_binary, sc.binary as usize)? };
    // SAFETY: `[u64; SELECTOR_ROWS]` has no padding and admits every bit pattern.
    let raw_selectors: [u64; SELECTOR_ROWS] =
        unsafe { read_pod_one(ctx, scratch, sl.selector_counts)? };
    Ok(ExecRawSidecars {
        m_ops,
        raw_ports,
        straddles,
        binary_ops,
        raw_selectors,
    })
}

/// Downloads one committed bit sheet (`sheet = 0` for `bits0`, `sheet = 1` for `bits1`).
pub fn read_committed_sheet(
    ctx: &ProofContext,
    committed_rows: &DeviceTable<[u64; 4]>,
    sheet: usize,
    cycles: usize,
) -> Result<Vec<BitsRow>, ExecError> {
    let offset = sheet
        .checked_mul(cycles)
        .ok_or(ExecError::Overflow("committed sheet offset"))?;
    Ok(ctx.read_slice_at(committed_rows, offset, cycles)?)
}

/// Preallocated single-arena fixture owning the CUDA [`Device`], [`ProofContext`],
/// and arena-resident tables required by [`execute_segments_on_context`].
///
/// Field drop order is significant: every [`DeviceTable`] drops before `ctx`,
/// which drains the streams and clears `device.active` before `device` frees the arena.
pub struct ExecArena {
    program: DeviceTable<u8>,
    words: [Option<DeviceTable<u64>>; EXEC_WORDS],
    index: DeviceTable<u32>,
    ram_trace: DeviceTable<u64>,
    committed_rows: DeviceTable<[u64; 4]>,
    scratch: DeviceTable<u8>,
    ctx: ProofContext,
    device: Device,
    cycles: usize,
    zicclsm: bool,
    two_sheets: bool,
}

impl ExecArena {
    /// Allocates one arena sized for `cycles`, `zicclsm`, `two_sheets`,
    /// `program_bytes`, and `scratch_bytes`.
    pub fn new(
        ordinal: usize,
        cycles: usize,
        zicclsm: bool,
        two_sheets: bool,
        program_bytes: usize,
        scratch_bytes: usize,
    ) -> Result<Self, ExecError> {
        if cycles == 0 || !cycles.is_power_of_two() {
            return Err(ExecError::Geometry(
                "arena cycles must be a nonzero power of two",
            ));
        }
        let log_t = cycles.trailing_zeros();
        let mut shape = Shape::tables_only(log_t);
        let declare = |err| -> ExecError {
            let _ = err;
            ExecError::Geometry("arena table declaration failed")
        };

        let prog_cap = align_up(program_bytes.max(SCRATCH_ALIGN))?;
        let scratch_cap = align_up(scratch_bytes.max(SCRATCH_ALIGN))?;
        let sheets = if two_sheets { 2 } else { 1 };
        let bits_len = cycles
            .checked_mul(sheets)
            .ok_or(ExecError::Overflow("arena committed_rows"))?;

        let prog_id = shape.table::<u8>(prog_cap, 0..=0).map_err(declare)?;
        let word_count = if zicclsm { EXEC_WORDS } else { 6 };
        let mut word_ids = [None; EXEC_WORDS];
        for slot in word_ids.iter_mut().take(word_count) {
            *slot = Some(shape.table::<u64>(cycles, 0..=0).map_err(declare)?);
        }
        let index_id = shape.table::<u32>(cycles, 0..=0).map_err(declare)?;
        let ram_trace_id = shape.table::<u64>(cycles, 0..=0).map_err(declare)?;
        let committed_id = shape.table::<[u64; 4]>(bits_len, 0..=0).map_err(declare)?;
        let scratch_id = shape.table::<u8>(scratch_cap, 0..=0).map_err(declare)?;

        let device = Device::new(ordinal, &shape)?;
        let ctx = device.begin()?;

        let program = ctx.reserve(prog_id, prog_cap)?;
        let mut words: [Option<DeviceTable<u64>>; EXEC_WORDS] = Default::default();
        for (dst, id) in words.iter_mut().zip(word_ids) {
            if let Some(id) = id {
                *dst = Some(ctx.reserve(id, cycles)?);
            }
        }
        let index = ctx.reserve(index_id, cycles)?;
        let ram_trace = ctx.reserve(ram_trace_id, cycles)?;
        let committed_rows = ctx.reserve(committed_id, bits_len)?;
        let scratch = ctx.reserve(scratch_id, scratch_cap)?;

        Ok(Self {
            program,
            words,
            index,
            ram_trace,
            committed_rows,
            scratch,
            ctx,
            device,
            cycles,
            zicclsm,
            two_sheets,
        })
    }

    pub fn covers(
        &self,
        cycles: usize,
        zicclsm: bool,
        two_sheets: bool,
        program_bytes: usize,
        scratch_bytes: usize,
    ) -> bool {
        self.cycles == cycles
            && self.zicclsm == zicclsm
            && self.two_sheets == two_sheets
            && self.program.len() >= program_bytes
            && self.scratch.len() >= scratch_bytes
    }

    pub fn ctx(&self) -> &ProofContext {
        &self.ctx
    }

    pub fn arena_bytes(&self) -> u64 {
        self.device.plan().bytes()
    }

    pub fn program_table(&self) -> &DeviceTable<u8> {
        &self.program
    }

    pub fn scratch_table(&self) -> &DeviceTable<u8> {
        &self.scratch
    }

    pub fn word_table(&self, idx: usize) -> Option<&DeviceTable<u64>> {
        self.words.get(idx).and_then(Option::as_ref)
    }

    pub fn index_table(&self) -> &DeviceTable<u32> {
        &self.index
    }

    pub fn ram_trace_table(&self) -> &DeviceTable<u64> {
        &self.ram_trace
    }

    pub fn committed_rows_table(&self) -> &DeviceTable<[u64; 4]> {
        &self.committed_rows
    }

    pub fn outputs(&self) -> ExecContextOutputs<'_> {
        ExecContextOutputs {
            words: self.words.each_ref().map(Option::as_ref),
            index: &self.index,
            ram_trace: &self.ram_trace,
            committed_rows: &self.committed_rows,
            scratch: &self.scratch,
        }
    }
}
