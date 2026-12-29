//! Temporary Box 2 diagnostic, sidecar-verified kernel comparison, and 2-bit tape
//! H2D/unpack benchmark suite for device segment execution.
//! Deleted before the final single-path commit.

use std::ffi::{c_int, c_void};
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

use binary_jolt_arith::BitsRow;
use rayon::prelude::*;

use super::{
    bjg_execute_segments, build_exec_args, check_cuda, finalize_selector_counts,
    record_scratch_stride, unpack_port_sidecars, DeviceBinaryOp, DeviceBuf, DeviceExecutor,
    DeviceMOp, DeviceStraddle, ExecArgs, ExecBoundary, ExecChunkInput, ExecError, ExecFault,
    ExecLaunchPointers, ExecProgram, ExecRunOutput, ExecSidecarD2hBreakdown, ExecSidecarPortRaw,
    ExecSidecars, ExecStats, StreamAndEvents, EXEC_WORDS, SELECTOR_ROWS,
};
use crate::device::ffi::{
    cuda_event_elapsed_time, cuda_event_record, cuda_event_synchronize, cuda_free_host,
    cuda_host_alloc, cuda_memcpy_async, cuda_memset_async, cuda_set_device,
    cuda_stream_synchronize, Handle, Status, HOST_ALLOC_DEFAULT, MEMCPY_HOST_TO_DEVICE,
};

extern "C" {
    fn bjg_exec_device_props(
        sm_count: *mut c_int,
        max_smem_per_sm: *mut c_int,
        max_smem_per_block: *mut c_int,
        l2_bytes: *mut c_int,
    ) -> Status;

    fn bjg_exec_unpack_tape_2bit(
        tags: *const u64,
        super_offsets: *const u32,
        payload_u16: *const u16,
        out_tape: *mut u64,
        tape_len: u64,
        stream: Handle,
    ) -> Status;

    fn bjg_execute_diag(
        args: *const ExecArgs,
        mode: u32,
        extra_param: u32,
        seg_order: *const u32,
        aux_meta16: *mut u16,
        out_active_blocks_per_sm: *mut c_int,
        out_pass1_ms: *mut f32,
        out_pass2_ms: *mut f32,
        stream: Handle,
    ) -> Status;
}

#[derive(Clone, Copy, Debug)]
pub struct DiagDeviceProps {
    pub sm_count: i32,
    pub max_smem_per_sm: i32,
    pub max_smem_per_block: i32,
    pub l2_bytes: i32,
}

#[derive(Clone, Copy, Debug)]
pub struct DiagChunkStats {
    pub segment_count: usize,
    pub admitted_rows: u32,
    pub cycles: u32,
    pub sort_ms: f64,
    pub sidecar_m: u32,
    pub sidecar_port: u32,
    pub sidecar_straddle: u32,
    pub sidecar_binary: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DiagTapeBench {
    pub raw_tape_bytes: usize,
    pub packed_tape_bytes: usize,
    pub total_h2d_raw_bytes: usize,
    pub total_h2d_packed_bytes: usize,
    pub host_pack_cold_ms: f64,
    pub host_pack_reuse_ms: f64,
    pub h2d_raw_page_ms: f64,
    pub h2d_packed_page_ms: f64,
    pub h2d_raw_pin_ms: f64,
    pub h2d_packed_pin_ms: f64,
    pub gpu_unpack_ms: f32,
    pub unpack_mismatches: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiagMismatchBreakdown {
    pub rows: u64,
    pub m: u64,
    pub port: u64,
    pub straddle: u64,
    pub binary: u64,
    pub selector: u64,
}

impl DiagMismatchBreakdown {
    pub const fn total(self) -> u64 {
        self.rows + self.m + self.port + self.straddle + self.binary + self.selector
    }
}

#[derive(Clone, Debug)]
pub struct DiagExpResult {
    pub name: &'static str,
    pub active_blocks_per_sm: i32,
    pub skip_digits: bool,
    pub skip_sidecars: bool,
    pub median_ms: f32,
    pub min_ms: f32,
    pub wall_median_ms: f64,
    pub pass1_ms: f32,
    pub pass2_ms: f32,
    pub sample_ms: Vec<f32>,
    pub fault_code: u32,
    pub covered_segments: u64,
    pub covered_rows: u64,
    pub mismatches: Option<DiagMismatchBreakdown>,
}

#[derive(Clone, Debug)]
pub struct DiagSuiteReport {
    pub props: DiagDeviceProps,
    pub chunk_stats: DiagChunkStats,
    pub tape_bench: DiagTapeBench,
    pub results: Vec<DiagExpResult>,
}

struct PinnedHostBuf {
    ptr: Handle,
    bytes: usize,
}

impl PinnedHostBuf {
    fn alloc(bytes: usize) -> Result<Self, ExecError> {
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
                bytes: 0,
            });
        }
        let mut ptr = ptr::null_mut();
        // SAFETY: `ptr` is a valid writable out pointer for `cudaHostAlloc`.
        check_cuda("cudaHostAlloc", unsafe {
            cuda_host_alloc(&raw mut ptr, bytes, HOST_ALLOC_DEFAULT)
        })?;
        Ok(Self { ptr, bytes })
    }

    fn copy_from_bytes(&mut self, offset: usize, src: &[u8]) -> Result<(), ExecError> {
        let end = offset
            .checked_add(src.len())
            .ok_or(ExecError::Overflow("pinned copy end"))?;
        if end > self.bytes {
            return Err(ExecError::Geometry("pinned copy out of bounds"));
        }
        if !src.is_empty() {
            // SAFETY: `self.ptr + offset` has `src.len()` writable pinned host bytes, non-overlapping with `src`.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.ptr.cast::<u8>().add(offset),
                    src.len(),
                );
            }
        }
        Ok(())
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `cuda_host_alloc` and is freed once.
            let _ = unsafe { cuda_free_host(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

fn fill_byte_async(buf: &DeviceBuf, byte: c_int, stream: Handle) -> Result<(), ExecError> {
    if buf.bytes == 0 {
        return Ok(());
    }
    // SAFETY: `buf.ptr` owns `buf.bytes` device bytes on the active device and stream.
    check_cuda("cudaMemsetAsync(poison)", unsafe {
        cuda_memset_async(buf.ptr, byte, buf.bytes, stream)
    })
}

fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied().unwrap_or(0.0)
}

fn analyze_chunk_and_sort(chunk: &ExecChunkInput) -> (DiagChunkStats, Vec<u32>) {
    let t_sort = Instant::now();
    let mut keys: Vec<(u8, u8, u64, u32)> = chunk
        .segments
        .iter()
        .enumerate()
        .map(|(idx, seg)| {
            let has_port = u8::from(seg.port_end > seg.port_start);
            let has_rec = u8::from(seg.rec_end > seg.rec_start);
            let pc_bucket = chunk
                .checkpoints
                .get(seg.entry_ckpt as usize)
                .map_or(0, |c| c.pc >> 4);
            (has_port, has_rec, pc_bucket, idx as u32)
        })
        .collect();
    keys.par_sort_unstable();
    let seg_order: Vec<u32> = keys.into_iter().map(|(_, _, _, idx)| idx).collect();
    let sort_ms = t_sort.elapsed().as_secs_f64() * 1e3;

    let sc = chunk.sidecar_counts;
    let stats = DiagChunkStats {
        segment_count: chunk.segments.len(),
        admitted_rows: chunk.admitted_rows,
        cycles: chunk.cycles,
        sort_ms,
        sidecar_m: sc.m,
        sidecar_port: sc.port,
        sidecar_straddle: sc.straddle,
        sidecar_binary: sc.binary,
    };
    (stats, seg_order)
}

struct PackedTape2Bit {
    tags: Vec<u64>,
    super_offsets: Vec<u32>,
    payload_u16: Vec<u16>,
}

impl PackedTape2Bit {
    fn total_bytes(&self) -> usize {
        self.tags.len() * size_of::<u64>()
            + self.super_offsets.len() * size_of::<u32>()
            + self.payload_u16.len() * size_of::<u16>()
    }
}

/// Zero-reallocation 2-pass Rayon 2-bit tape packer matching `bjg_unpack_tape_2bit_kernel`.
/// Superblock = 256 words (8 x 32-word blocks sharing one `u32` payload offset in `u16`s).
/// Tags: 00 = 0 (0 u16), 01 = u16 (1 u16), 10 = u32 (2 u16), 11 = u64 (4 u16).
fn pack_tape_2bit_into(
    tape: &[u64],
    tags: &mut Vec<u64>,
    super_counts: &mut Vec<u32>,
    super_offsets: &mut Vec<u32>,
    payload_u16: &mut Vec<u16>,
) -> Result<(), ExecError> {
    let n = tape.len();
    let n_super = n.div_ceil(256);
    tags.resize(n_super * 8, 0);
    super_counts.resize(n_super, 0);
    super_offsets.resize(n_super, 0);
    if n == 0 {
        payload_u16.clear();
        return Ok(());
    }

    // Pass 1: build 2-bit tag words and per-superblock u16 payload sizes in parallel.
    tags.par_chunks_mut(8)
        .zip(super_counts.par_iter_mut())
        .enumerate()
        .for_each(|(sb, (sb_tags, sb_cnt))| {
            let base = sb * 256;
            let mut cnt = 0_u32;
            for (b, tag_slot) in sb_tags.iter_mut().enumerate() {
                let blk_start = base + b * 32;
                let mut t64 = 0_u64;
                if blk_start < n {
                    let blk_end = (blk_start + 32).min(n);
                    let slice = &tape[blk_start..blk_end];
                    for (lane, &w) in slice.iter().enumerate() {
                        if w != 0 {
                            let (tag, sz): (u64, u32) = if w <= 0xffff {
                                (1, 1)
                            } else if w <= 0xffff_ffff {
                                (2, 2)
                            } else {
                                (3, 4)
                            };
                            t64 |= tag << (lane * 2);
                            cnt += sz;
                        }
                    }
                }
                *tag_slot = t64;
            }
            *sb_cnt = cnt;
        });

    // Sequential prefix sum over superblocks (<= 131K entries, ~0.04 ms).
    let mut total_u16 = 0_usize;
    for (off, &cnt) in super_offsets.iter_mut().zip(super_counts.iter()) {
        *off =
            u32::try_from(total_u16).map_err(|_| ExecError::Overflow("packed tape u16 offset"))?;
        total_u16 = total_u16
            .checked_add(cnt as usize)
            .ok_or(ExecError::Overflow("packed tape u16 total"))?;
    }
    payload_u16.resize(total_u16, 0);
    if total_u16 == 0 {
        return Ok(());
    }

    // Pass 2: split `payload_u16` into disjoint macro-chunks and emit payloads in parallel.
    let n_tasks = (rayon::current_num_threads().max(1) * 4).min(n_super);
    let sb_per_task = n_super.div_ceil(n_tasks);
    let mut slices: Vec<(usize, usize, &mut [u16])> = Vec::with_capacity(n_tasks);
    let mut rest = payload_u16.as_mut_slice();
    let mut prev_u16 = 0_usize;
    let mut sb_start = 0_usize;
    while sb_start < n_super {
        let sb_end = (sb_start + sb_per_task).min(n_super);
        let end_u16 = if sb_end < n_super {
            super_offsets[sb_end] as usize
        } else {
            total_u16
        };
        let len_u16 = end_u16 - prev_u16;
        let (head, tail) = rest.split_at_mut(len_u16);
        slices.push((sb_start, sb_end, head));
        rest = tail;
        prev_u16 = end_u16;
        sb_start = sb_end;
    }

    slices.into_par_iter().for_each(|(sb_s, sb_e, out_buf)| {
        let mut cur = 0_usize;
        let word_start = sb_s * 256;
        let word_end = (sb_e * 256).min(n);
        for &w in &tape[word_start..word_end] {
            if w == 0 {
                continue;
            }
            if w <= 0xffff {
                out_buf[cur] = w as u16;
                cur += 1;
            } else if w <= 0xffff_ffff {
                out_buf[cur] = w as u16;
                out_buf[cur + 1] = (w >> 16) as u16;
                cur += 2;
            } else {
                out_buf[cur] = w as u16;
                out_buf[cur + 1] = (w >> 16) as u16;
                out_buf[cur + 2] = (w >> 32) as u16;
                out_buf[cur + 3] = (w >> 48) as u16;
                cur += 4;
            }
        }
    });

    Ok(())
}

fn benchmark_tape_pack_and_h2d(
    program: &ExecProgram,
    chunk: &ExecChunkInput,
    d_tape: &DeviceBuf,
    cuda: &StreamAndEvents,
    timed_iters: usize,
) -> Result<DiagTapeBench, ExecError> {
    let tape = &chunk.tape;
    let raw_tape_bytes = tape.len() * size_of::<u64>();
    let h2d = chunk.h2d_breakdown(program.program_bytes());
    let total_h2d_raw_bytes = h2d.per_chunk_bytes();

    // 1. Cold host pack (includes Vec allocations + page faults).
    let mut tags = Vec::new();
    let mut super_counts = Vec::new();
    let mut super_offsets = Vec::new();
    let mut payload_u16 = Vec::new();
    let t_cold = Instant::now();
    pack_tape_2bit_into(
        tape,
        &mut tags,
        &mut super_counts,
        &mut super_offsets,
        &mut payload_u16,
    )?;
    let host_pack_cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

    // 2. Steady-state host pack (reusing pre-allocated scratch buffers, median of timed_iters).
    let mut reuse_samples = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        let t0 = Instant::now();
        pack_tape_2bit_into(
            tape,
            &mut tags,
            &mut super_counts,
            &mut super_offsets,
            &mut payload_u16,
        )?;
        reuse_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let host_pack_reuse_ms = median_f64(&reuse_samples);

    let packed = PackedTape2Bit {
        tags,
        super_offsets,
        payload_u16,
    };
    let packed_tape_bytes = packed.total_bytes();
    let total_h2d_packed_bytes = total_h2d_raw_bytes
        .saturating_sub(raw_tape_bytes)
        .saturating_add(packed_tape_bytes);

    if raw_tape_bytes == 0 {
        return Ok(DiagTapeBench {
            raw_tape_bytes,
            packed_tape_bytes,
            total_h2d_raw_bytes,
            total_h2d_packed_bytes,
            host_pack_cold_ms,
            host_pack_reuse_ms,
            ..DiagTapeBench::default()
        });
    }

    // Allocate device buffers for packed tape and unpacked verification output.
    let d_tags = DeviceBuf::alloc_typed::<u64>(packed.tags.len(), "packed tags")?;
    let d_super =
        DeviceBuf::alloc_typed::<u32>(packed.super_offsets.len(), "packed super_offsets")?;
    let d_payload = DeviceBuf::alloc_typed::<u16>(packed.payload_u16.len(), "packed payload_u16")?;
    let d_unpacked = DeviceBuf::alloc(raw_tape_bytes)?;

    // Helper: time pageable H2D of raw tape.
    let time_h2d_raw_page = || -> Result<f64, ExecError> {
        let t0 = Instant::now();
        // SAFETY: `d_tape` and `tape` both hold `raw_tape_bytes` valid bytes.
        unsafe {
            check_cuda(
                "cudaMemcpyAsync(raw_page)",
                cuda_memcpy_async(
                    d_tape.ptr,
                    tape.as_ptr().cast::<c_void>(),
                    raw_tape_bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    cuda.stream,
                ),
            )?;
            check_cuda(
                "cudaStreamSynchronize",
                cuda_stream_synchronize(cuda.stream),
            )?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let _ = time_h2d_raw_page()?;
    let mut raw_page_s = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        raw_page_s.push(time_h2d_raw_page()?);
    }
    let h2d_raw_page_ms = median_f64(&raw_page_s);

    // Helper: time pageable H2D of packed tape (tags + super_offsets + payload_u16).
    let time_h2d_packed_page = || -> Result<f64, ExecError> {
        let t0 = Instant::now();
        // SAFETY: each packed slice matches its device buffer byte length.
        unsafe {
            if d_tags.bytes != 0 {
                check_cuda(
                    "cudaMemcpyAsync(tags_page)",
                    cuda_memcpy_async(
                        d_tags.ptr,
                        packed.tags.as_ptr().cast::<c_void>(),
                        d_tags.bytes,
                        MEMCPY_HOST_TO_DEVICE,
                        cuda.stream,
                    ),
                )?;
            }
            if d_super.bytes != 0 {
                check_cuda(
                    "cudaMemcpyAsync(super_page)",
                    cuda_memcpy_async(
                        d_super.ptr,
                        packed.super_offsets.as_ptr().cast::<c_void>(),
                        d_super.bytes,
                        MEMCPY_HOST_TO_DEVICE,
                        cuda.stream,
                    ),
                )?;
            }
            if d_payload.bytes != 0 {
                check_cuda(
                    "cudaMemcpyAsync(payload_page)",
                    cuda_memcpy_async(
                        d_payload.ptr,
                        packed.payload_u16.as_ptr().cast::<c_void>(),
                        d_payload.bytes,
                        MEMCPY_HOST_TO_DEVICE,
                        cuda.stream,
                    ),
                )?;
            }
            check_cuda(
                "cudaStreamSynchronize",
                cuda_stream_synchronize(cuda.stream),
            )?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let _ = time_h2d_packed_page()?;
    let mut packed_page_s = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        packed_page_s.push(time_h2d_packed_page()?);
    }
    let h2d_packed_page_ms = median_f64(&packed_page_s);

    // Pinned host buffers for true PCIe DMA ceiling comparison (raw vs packed).
    let mut pin_raw = PinnedHostBuf::alloc(raw_tape_bytes)?;
    // SAFETY: `tape` is initialized `u64` slice of `raw_tape_bytes` bytes.
    let raw_bytes_slice =
        unsafe { std::slice::from_raw_parts(tape.as_ptr().cast::<u8>(), raw_tape_bytes) };
    pin_raw.copy_from_bytes(0, raw_bytes_slice)?;

    let time_h2d_raw_pin = || -> Result<f64, ExecError> {
        let t0 = Instant::now();
        // SAFETY: `d_tape` and `pin_raw` both hold `raw_tape_bytes` bytes.
        unsafe {
            check_cuda(
                "cudaMemcpyAsync(raw_pin)",
                cuda_memcpy_async(
                    d_tape.ptr,
                    pin_raw.ptr.cast_const(),
                    raw_tape_bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    cuda.stream,
                ),
            )?;
            check_cuda(
                "cudaStreamSynchronize",
                cuda_stream_synchronize(cuda.stream),
            )?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let _ = time_h2d_raw_pin()?;
    let mut raw_pin_s = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        raw_pin_s.push(time_h2d_raw_pin()?);
    }
    let h2d_raw_pin_ms = median_f64(&raw_pin_s);
    drop(pin_raw);

    let mut pin_packed = PinnedHostBuf::alloc(packed_tape_bytes)?;
    // SAFETY: `tags`, `super_offsets`, and `payload_u16` are initialized POD slices.
    let (tags_b, super_b, payload_b) = unsafe {
        (
            std::slice::from_raw_parts(packed.tags.as_ptr().cast::<u8>(), d_tags.bytes),
            std::slice::from_raw_parts(packed.super_offsets.as_ptr().cast::<u8>(), d_super.bytes),
            std::slice::from_raw_parts(packed.payload_u16.as_ptr().cast::<u8>(), d_payload.bytes),
        )
    };
    pin_packed.copy_from_bytes(0, tags_b)?;
    pin_packed.copy_from_bytes(d_tags.bytes, super_b)?;
    pin_packed.copy_from_bytes(d_tags.bytes + d_super.bytes, payload_b)?;
    let d_packed_contig = DeviceBuf::alloc(packed_tape_bytes)?;

    let time_h2d_packed_pin = || -> Result<f64, ExecError> {
        let t0 = Instant::now();
        // SAFETY: `d_packed_contig` and `pin_packed` both hold `packed_tape_bytes` bytes.
        unsafe {
            check_cuda(
                "cudaMemcpyAsync(packed_pin)",
                cuda_memcpy_async(
                    d_packed_contig.ptr,
                    pin_packed.ptr.cast_const(),
                    packed_tape_bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    cuda.stream,
                ),
            )?;
            check_cuda(
                "cudaStreamSynchronize",
                cuda_stream_synchronize(cuda.stream),
            )?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1e3)
    };
    let _ = time_h2d_packed_pin()?;
    let mut packed_pin_s = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        packed_pin_s.push(time_h2d_packed_pin()?);
    }
    let h2d_packed_pin_ms = median_f64(&packed_pin_s);
    drop(pin_packed);
    drop(d_packed_contig);

    // Time GPU 2-bit unpack kernel and verify bit-exact equality against `chunk.tape`.
    fill_byte_async(&d_unpacked, 0xa5, cuda.stream)?;
    // SAFETY: `d_tags`, `d_super`, `d_payload`, and `d_unpacked` are sized for `tape.len()`.
    check_cuda("bjg_exec_unpack_tape_2bit(warmup)", unsafe {
        bjg_exec_unpack_tape_2bit(
            d_tags.as_ptr(),
            d_super.as_ptr(),
            d_payload.as_ptr(),
            d_unpacked.as_mut_ptr(),
            tape.len() as u64,
            cuda.stream,
        )
    })?;
    // SAFETY: `cuda.stream` is live on the active device.
    check_cuda("cudaStreamSynchronize", unsafe {
        cuda_stream_synchronize(cuda.stream)
    })?;

    let mut unpack_samples = Vec::with_capacity(timed_iters);
    for _ in 0..timed_iters {
        // SAFETY: `cuda.start`, `cuda.stop`, `cuda.stream`, and all device buffers are live.
        unsafe {
            check_cuda(
                "cudaEventRecord(start)",
                cuda_event_record(cuda.start, cuda.stream),
            )?;
            check_cuda(
                "bjg_exec_unpack_tape_2bit",
                bjg_exec_unpack_tape_2bit(
                    d_tags.as_ptr(),
                    d_super.as_ptr(),
                    d_payload.as_ptr(),
                    d_unpacked.as_mut_ptr(),
                    tape.len() as u64,
                    cuda.stream,
                ),
            )?;
            check_cuda(
                "cudaEventRecord(stop)",
                cuda_event_record(cuda.stop, cuda.stream),
            )?;
            check_cuda("cudaEventSynchronize", cuda_event_synchronize(cuda.stop))?;
            let mut ms = 0.0_f32;
            check_cuda(
                "cudaEventElapsedTime",
                cuda_event_elapsed_time(&raw mut ms, cuda.start, cuda.stop),
            )?;
            unpack_samples.push(ms);
        }
    }
    let gpu_unpack_ms = median_f32(&unpack_samples);

    let unpacked_host: Vec<u64> = d_unpacked.download_vec(tape.len())?;
    let unpack_mismatches = unpacked_host
        .par_iter()
        .zip(tape.par_iter())
        .filter(|(&a, &b)| a != b)
        .count() as u64;

    Ok(DiagTapeBench {
        raw_tape_bytes,
        packed_tape_bytes,
        total_h2d_raw_bytes,
        total_h2d_packed_bytes,
        host_pack_cold_ms,
        host_pack_reuse_ms,
        h2d_raw_page_ms,
        h2d_packed_page_ms,
        h2d_raw_pin_ms,
        h2d_packed_pin_ms,
        gpu_unpack_ms,
        unpack_mismatches,
    })
}

#[derive(Clone, Copy)]
struct ExpSpec {
    name: &'static str,
    mode: u32, // 0 = baseline bjg_execute_segments, else bjg_execute_diag
    extra_param: u32,
    skip_digits: bool,
    skip_sidecars: bool,
    use_sorted: bool,
    verify: bool,
    measure_split: bool,
}

const EXPERIMENTS: &[ExpSpec] = &[
    ExpSpec {
        name: "01_baseline_sidecars",
        mode: 0,
        extra_param: 0,
        skip_digits: false,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "02_baseline_sidecars_nodigits",
        mode: 0,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "20_k8_4w_vec_full",
        mode: 20,
        extra_param: 0,
        skip_digits: false,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "21_k8_4w_vec_nodigits",
        mode: 20,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "22_k8_4w_vec_nosidecars",
        mode: 20,
        extra_param: 1,
        skip_digits: true,
        skip_sidecars: true,
        use_sorted: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "23_k4idx8_6w_vec_full",
        mode: 23,
        extra_param: 0,
        skip_digits: false,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "24_k4idx8_6w_vec_nodigits",
        mode: 23,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "25_k4idx8_8w_reg_full",
        mode: 25,
        extra_param: 0,
        skip_digits: false,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "26_k4idx8_8w_reg_nodigits",
        mode: 25,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "27_k8_6w_hyb_nodigits",
        mode: 27,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "28_twopass_k8_4w_nodigits",
        mode: 28,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: true,
    },
    ExpSpec {
        name: "29_k4idx8_8w_reg_stnormal",
        mode: 25,
        extra_param: 1,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "30_k4idx8_8w_reg_stnoalloc",
        mode: 25,
        extra_param: 2,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "31_k4idx8_8w_reg_sorted",
        mode: 25,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: true,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "32_k8_4w_vec_sorted",
        mode: 20,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        use_sorted: true,
        verify: true,
        measure_split: false,
    },
];

impl DeviceExecutor {
    pub fn run_diag_suite<F>(
        &self,
        program: &ExecProgram,
        chunk: &ExecChunkInput,
        benchmark_iters: usize,
        mut verify_fn: F,
    ) -> Result<DiagSuiteReport, ExecError>
    where
        F: FnMut(&str, &ExecRunOutput) -> Result<DiagMismatchBreakdown, String>,
    {
        if !chunk.matches_program(program) {
            return Err(ExecError::Geometry("chunk does not match program"));
        }
        // SAFETY: binds the owning CUDA device on the calling thread.
        check_cuda("cudaSetDevice", unsafe { cuda_set_device(self.ordinal) })?;
        let cuda = StreamAndEvents::new()?;

        let mut sm_count: c_int = 0;
        let mut max_smem_per_sm: c_int = 0;
        let mut max_smem_per_block: c_int = 0;
        let mut l2_bytes: c_int = 0;
        // SAFETY: all out pointers are valid writable `c_int` pointers.
        check_cuda("bjg_exec_device_props", unsafe {
            bjg_exec_device_props(
                &raw mut sm_count,
                &raw mut max_smem_per_sm,
                &raw mut max_smem_per_block,
                &raw mut l2_bytes,
            )
        })?;
        let props = DiagDeviceProps {
            sm_count,
            max_smem_per_sm,
            max_smem_per_block,
            l2_bytes,
        };

        let (chunk_stats, seg_order) = analyze_chunk_and_sort(chunk);
        let timed_iters = benchmark_iters.max(1);

        let d_program = DeviceBuf::from_slice(&program.instructions)?;
        let d_checkpoints = DeviceBuf::from_slice(&chunk.checkpoints)?;
        let d_segments = DeviceBuf::from_slice(&chunk.segments)?;
        let d_tape = DeviceBuf::from_slice(&chunk.tape)?;
        let d_ports = DeviceBuf::from_slice(&chunk.ports)?;
        let d_post_words = DeviceBuf::from_slice(&chunk.post_words)?;
        let d_expected = DeviceBuf::from_slice(&chunk.expected_records)?;
        let d_seg_order = DeviceBuf::from_slice(&seg_order)?;

        let tape_bench = benchmark_tape_pack_and_h2d(program, chunk, &d_tape, &cuda, timed_iters)?;

        let scratch_stride = record_scratch_stride(program.domain_count);
        let scratch_elems = chunk
            .segments
            .len()
            .checked_mul(scratch_stride as usize)
            .ok_or(ExecError::Overflow("record_scratch elements"))?;
        let d_record_scratch = DeviceBuf::alloc(
            scratch_elems
                .checked_mul(size_of::<u16>())
                .ok_or(ExecError::Overflow("record_scratch bytes"))?,
        )?;
        let d_boundaries = if program.zicclsm {
            DeviceBuf::alloc(
                chunk
                    .segments
                    .len()
                    .checked_mul(size_of::<ExecBoundary>())
                    .ok_or(ExecError::Overflow("boundaries bytes"))?,
            )?
        } else {
            DeviceBuf::alloc(0)?
        };
        let d_fault = DeviceBuf::alloc(size_of::<ExecFault>())?;
        let d_stats = DeviceBuf::alloc(size_of::<ExecStats>())?;

        let cycles = chunk.cycles as usize;
        let u64_bytes = cycles
            .checked_mul(size_of::<u64>())
            .ok_or(ExecError::Overflow("cycle u64 bytes"))?;
        let mut d_words = Vec::with_capacity(EXEC_WORDS);
        for w in 0..EXEC_WORDS {
            let need = w < 6 || program.zicclsm;
            d_words.push(DeviceBuf::alloc(if need { u64_bytes } else { 0 })?);
        }
        let d_digits_lo = DeviceBuf::alloc(u64_bytes)?;
        let d_digits_hi = DeviceBuf::alloc(if program.wide_digits { u64_bytes } else { 0 })?;
        let d_index = DeviceBuf::alloc(
            cycles
                .checked_mul(size_of::<u32>())
                .ok_or(ExecError::Overflow("index bytes"))?,
        )?;
        let d_ram_trace = DeviceBuf::alloc(u64_bytes)?;
        let bits_bytes = cycles
            .checked_mul(size_of::<BitsRow>())
            .ok_or(ExecError::Overflow("bits bytes"))?;
        let d_bits0 = DeviceBuf::alloc(bits_bytes)?;
        let d_bits1 = DeviceBuf::alloc(if program.two_sheets { bits_bytes } else { 0 })?;
        let d_aux_meta16 = DeviceBuf::alloc(
            cycles
                .checked_mul(size_of::<u16>())
                .ok_or(ExecError::Overflow("aux_meta16 bytes"))?,
        )?;

        let sc = chunk.sidecar_counts;
        let d_sidecar_m = DeviceBuf::alloc_typed::<DeviceMOp>(sc.m as usize, "sidecar_m bytes")?;
        let d_sidecar_port =
            DeviceBuf::alloc_typed::<ExecSidecarPortRaw>(sc.port as usize, "sidecar_port bytes")?;
        let d_sidecar_straddle = DeviceBuf::alloc_typed::<DeviceStraddle>(
            sc.straddle as usize,
            "sidecar_straddle bytes",
        )?;
        let d_sidecar_binary =
            DeviceBuf::alloc_typed::<DeviceBinaryOp>(sc.binary as usize, "sidecar_binary bytes")?;
        let d_selector_counts = DeviceBuf::alloc(size_of::<[u64; SELECTOR_ROWS]>())?;

        let mut word_ptrs = [ptr::null_mut(); EXEC_WORDS];
        for (dst, buf) in word_ptrs.iter_mut().zip(&d_words) {
            *dst = buf.as_mut_ptr::<u64>();
        }
        let ptrs = ExecLaunchPointers {
            program: d_program.as_ptr(),
            checkpoints: d_checkpoints.as_ptr(),
            segments: d_segments.as_ptr(),
            tape: d_tape.as_ptr(),
            ports: d_ports.as_ptr(),
            post_words: d_post_words.as_ptr(),
            expected_records: d_expected.as_ptr(),
            record_scratch: d_record_scratch.as_mut_ptr(),
            boundaries: d_boundaries.as_mut_ptr(),
            fault: d_fault.as_mut_ptr(),
            stats: d_stats.as_mut_ptr(),
            words: word_ptrs,
            digits_lo: d_digits_lo.as_mut_ptr(),
            digits_hi: d_digits_hi.as_mut_ptr(),
            index: d_index.as_mut_ptr(),
            ram_trace: d_ram_trace.as_mut_ptr(),
            bits0: d_bits0.as_mut_ptr(),
            bits1: d_bits1.as_mut_ptr(),
            sidecar_m: d_sidecar_m.as_mut_ptr(),
            sidecar_port: d_sidecar_port.as_mut_ptr(),
            sidecar_straddle: d_sidecar_straddle.as_mut_ptr(),
            sidecar_binary: d_sidecar_binary.as_mut_ptr(),
            selector_counts: d_selector_counts.as_mut_ptr(),
        };
        let base_args = build_exec_args(program, chunk, &ptrs)?;
        let sidecar_d2h = ExecSidecarD2hBreakdown {
            m_bytes: d_sidecar_m.bytes,
            port_bytes: d_sidecar_port.bytes,
            straddle_bytes: d_sidecar_straddle.bytes,
            binary_bytes: d_sidecar_binary.bytes,
            selector_bytes: d_selector_counts.bytes,
        };
        let mut results = Vec::with_capacity(EXPERIMENTS.len());

        for &exp in EXPERIMENTS {
            let mut args = base_args;
            if exp.skip_digits {
                args.digits_lo = ptr::null_mut();
                args.digits_hi = ptr::null_mut();
            }
            if exp.skip_sidecars {
                args.selector_counts = ptr::null_mut();
            }
            let seg_order_ptr = if exp.use_sorted {
                d_seg_order.as_ptr::<u32>()
            } else {
                ptr::null()
            };

            let poison_outputs = || -> Result<(), ExecError> {
                if !exp.verify {
                    return Ok(());
                }
                for buf in &d_words {
                    fill_byte_async(buf, 0xa5, cuda.stream)?;
                }
                if !exp.skip_digits {
                    fill_byte_async(&d_digits_lo, 0xa5, cuda.stream)?;
                    fill_byte_async(&d_digits_hi, 0xa5, cuda.stream)?;
                }
                fill_byte_async(&d_index, 0xa5, cuda.stream)?;
                fill_byte_async(&d_ram_trace, 0xa5, cuda.stream)?;
                fill_byte_async(&d_bits0, 0xa5, cuda.stream)?;
                fill_byte_async(&d_bits1, 0xa5, cuda.stream)?;
                fill_byte_async(&d_boundaries, 0xa5, cuda.stream)?;
                fill_byte_async(&d_aux_meta16, 0xa5, cuda.stream)?;
                fill_byte_async(&d_sidecar_m, 0xa5, cuda.stream)?;
                fill_byte_async(&d_sidecar_port, 0xa5, cuda.stream)?;
                fill_byte_async(&d_sidecar_straddle, 0xa5, cuda.stream)?;
                fill_byte_async(&d_sidecar_binary, 0xa5, cuda.stream)?;
                Ok(())
            };

            // Poison outputs and sidecars before warmup so stale data cannot mask bugs.
            poison_outputs()?;
            d_fault.zero_async(cuda.stream)?;

            let mut active_blocks: c_int = 0;
            let launch = |active_out: *mut c_int,
                          p1_out: *mut f32,
                          p2_out: *mut f32|
             -> Result<(), ExecError> {
                d_record_scratch.zero_async(cuda.stream)?;
                d_stats.zero_async(cuda.stream)?;
                if !exp.skip_sidecars {
                    d_selector_counts.zero_async(cuda.stream)?;
                }
                if exp.mode == 0 {
                    // SAFETY: all pointers inside `args` refer to live device allocations.
                    check_cuda("bjg_execute_segments", unsafe {
                        bjg_execute_segments(&raw const args, cuda.stream)
                    })
                } else {
                    // SAFETY: all pointers inside `args` and auxiliary buffers are live allocations.
                    check_cuda("bjg_execute_diag", unsafe {
                        bjg_execute_diag(
                            &raw const args,
                            exp.mode,
                            exp.extra_param,
                            seg_order_ptr,
                            d_aux_meta16.as_mut_ptr(),
                            active_out,
                            p1_out,
                            p2_out,
                            cuda.stream,
                        )
                    })
                }
            };

            // Warmup launch.
            launch(&raw mut active_blocks, ptr::null_mut(), ptr::null_mut())?;
            // SAFETY: `cuda.stream` is a live stream on the active device.
            check_cuda("cudaStreamSynchronize(warmup)", unsafe {
                cuda_stream_synchronize(cuda.stream)
            })?;

            let mut sample_ms = Vec::with_capacity(timed_iters);
            let mut wall_samples = Vec::with_capacity(timed_iters);
            let mut min_ms = f32::INFINITY;
            for _ in 0..timed_iters {
                // Poison before every timed run (outside the timed bracket), matching the joint judge.
                poison_outputs()?;
                // SAFETY: `cuda.stream`, `cuda.start`, and `cuda.stop` are live on the active device.
                unsafe {
                    check_cuda(
                        "cudaStreamSynchronize(pre)",
                        cuda_stream_synchronize(cuda.stream),
                    )?;
                    let t0 = Instant::now();
                    check_cuda(
                        "cudaEventRecord(start)",
                        cuda_event_record(cuda.start, cuda.stream),
                    )?;
                    launch(ptr::null_mut(), ptr::null_mut(), ptr::null_mut())?;
                    check_cuda(
                        "cudaEventRecord(stop)",
                        cuda_event_record(cuda.stop, cuda.stream),
                    )?;
                    check_cuda(
                        "cudaStreamSynchronize(post)",
                        cuda_stream_synchronize(cuda.stream),
                    )?;
                    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                    check_cuda("cudaEventSynchronize", cuda_event_synchronize(cuda.stop))?;
                    let mut ms = 0.0_f32;
                    check_cuda(
                        "cudaEventElapsedTime",
                        cuda_event_elapsed_time(&raw mut ms, cuda.start, cuda.stop),
                    )?;
                    sample_ms.push(ms);
                    wall_samples.push(wall_ms);
                    if ms < min_ms {
                        min_ms = ms;
                    }
                }
            }

            let mut pass1_ms = 0.0_f32;
            let mut pass2_ms = 0.0_f32;
            if exp.measure_split {
                launch(ptr::null_mut(), &raw mut pass1_ms, &raw mut pass2_ms)?;
                // SAFETY: `cuda.stream` is a live stream on the active device.
                check_cuda("cudaStreamSynchronize(split)", unsafe {
                    cuda_stream_synchronize(cuda.stream)
                })?;
            }

            let fault: ExecFault = d_fault.download_pod()?;
            let stats: ExecStats = d_stats.download_pod()?;
            let median_ms = median_f32(&sample_ms);
            let wall_median_ms = median_f64(&wall_samples);

            let mismatches = if exp.verify && fault.code == 0 {
                let mut words: [Vec<u64>; EXEC_WORDS] = Default::default();
                for (w, (dst, buf)) in words.iter_mut().zip(&d_words).enumerate() {
                    if w < 6 || program.zicclsm {
                        *dst = buf.download_vec(cycles)?;
                    }
                }
                let digits_lo = if exp.skip_digits {
                    Vec::new()
                } else {
                    d_digits_lo.download_vec(cycles)?
                };
                let digits_hi = if !exp.skip_digits && program.wide_digits {
                    d_digits_hi.download_vec(cycles)?
                } else {
                    Vec::new()
                };
                let index = d_index.download_vec(cycles)?;
                let ram_trace = d_ram_trace.download_vec(cycles)?;
                let bits0 = d_bits0.download_vec(cycles)?;
                let bits1 = if program.two_sheets {
                    d_bits1.download_vec(cycles)?
                } else {
                    Vec::new()
                };

                let m_ops = d_sidecar_m.download_vec(sc.m as usize)?;
                let raw_ports: Vec<ExecSidecarPortRaw> =
                    d_sidecar_port.download_vec(sc.port as usize)?;
                let straddles = d_sidecar_straddle.download_vec(sc.straddle as usize)?;
                let binary_ops = d_sidecar_binary.download_vec(sc.binary as usize)?;
                let raw_selectors: [u64; SELECTOR_ROWS] = d_selector_counts.download_pod()?;
                let (port_calls, port_pre_words) =
                    unpack_port_sidecars(&raw_ports, &chunk.tape, &chunk.post_words)?;
                let selectors = finalize_selector_counts(
                    raw_selectors,
                    chunk.admitted_rows,
                    chunk.cycles,
                    chunk.padding_selector,
                )?;

                let out = ExecRunOutput {
                    words,
                    digits_lo,
                    digits_hi,
                    index,
                    ram_trace,
                    bits0,
                    bits1,
                    sidecars: ExecSidecars {
                        m_ops,
                        port_calls,
                        port_pre_words,
                        straddles,
                        binary_ops,
                        selectors,
                    },
                    sidecar_d2h,
                    stats,
                    h2d: chunk.h2d_breakdown(program.program_bytes()),
                    best_kernel_ms: min_ms,
                    sample_ms: sample_ms.clone(),
                };
                Some(verify_fn(exp.name, &out).map_err(|_| ExecError::Geometry("verify failed"))?)
            } else {
                None
            };

            results.push(DiagExpResult {
                name: exp.name,
                active_blocks_per_sm: active_blocks,
                skip_digits: exp.skip_digits,
                skip_sidecars: exp.skip_sidecars,
                median_ms,
                min_ms,
                wall_median_ms,
                pass1_ms,
                pass2_ms,
                sample_ms,
                fault_code: fault.code,
                covered_segments: stats.covered_segments,
                covered_rows: stats.covered_rows,
                mismatches,
            });
        }

        Ok(DiagSuiteReport {
            props,
            chunk_stats,
            tape_bench,
            results,
        })
    }
}
