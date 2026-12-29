//! Temporary Box 1 diagnostic and prototype suite for device segment execution.
//! Deleted before the final single-path commit.

use std::ffi::c_int;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

use binary_jolt_arith::BitsRow;
use rayon::prelude::*;

use super::{
    bjg_execute_segments, build_exec_args, check_cuda, record_scratch_stride, DeviceBuf,
    DeviceExecutor, ExecArgs, ExecBoundary, ExecChunkInput, ExecError, ExecFault,
    ExecLaunchPointers, ExecProgram, ExecRunOutput, ExecStats, StreamAndEvents, EXEC_WORDS,
};
use crate::device::ffi::{
    cuda_event_elapsed_time, cuda_event_record, cuda_event_synchronize, cuda_memset_async,
    cuda_set_device, cuda_stream_synchronize, Handle, Status,
};

extern "C" {
    fn bjg_exec_device_props(
        sm_count: *mut c_int,
        max_smem_per_sm: *mut c_int,
        max_smem_per_block: *mut c_int,
        l2_bytes: *mut c_int,
    ) -> Status;

    fn bjg_execute_diag(
        args: *const ExecArgs,
        mode: u32,
        extra_param: u32,
        seg_order: *const u32,
        sink_u64: *mut u64,
        aux_meta: *mut u32,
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
    pub max_rec_per_seg: u32,
    pub segs_gt_8_rec: usize,
    pub segs_gt_16_rec: usize,
    pub segs_with_ports: usize,
    pub segs_non_1024_rows: usize,
    pub segs_unaligned_16: usize,
    pub segs_unaligned_8: usize,
    pub tape_words: usize,
    pub tape_zero: usize,
    pub tape_u16: usize,
    pub tape_u32: usize,
    pub tape_i32: usize,
    pub tape_eq_prev: usize,
    pub tape_pack_2bit_bytes: usize,
    pub tape_pack_2bit_ms: f64,
    pub sort_ms: f64,
}

#[derive(Clone, Debug)]
pub struct DiagExpResult {
    pub name: &'static str,
    pub active_blocks_per_sm: i32,
    pub median_ms: f32,
    pub min_ms: f32,
    pub wall_median_ms: f64,
    pub pass1_ms: f32,
    pub pass2_ms: f32,
    pub sample_ms: Vec<f32>,
    pub fault_code: u32,
    pub covered_segments: u64,
    pub covered_rows: u64,
    pub mismatches: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct DiagSuiteReport {
    pub props: DiagDeviceProps,
    pub chunk_stats: DiagChunkStats,
    pub results: Vec<DiagExpResult>,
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
    let mut max_rec_per_seg = 0_u32;
    let mut segs_gt_8_rec = 0_usize;
    let mut segs_gt_16_rec = 0_usize;
    let mut segs_with_ports = 0_usize;
    let mut segs_non_1024_rows = 0_usize;
    let mut segs_unaligned_16 = 0_usize;
    let mut segs_unaligned_8 = 0_usize;

    for seg in &chunk.segments {
        let rec_n = seg.rec_end.saturating_sub(seg.rec_start);
        max_rec_per_seg = max_rec_per_seg.max(rec_n);
        if rec_n > 8 {
            segs_gt_8_rec += 1;
        }
        if rec_n > 16 {
            segs_gt_16_rec += 1;
        }
        if seg.port_end > seg.port_start {
            segs_with_ports += 1;
        }
        if let (Some(en), Some(ex)) = (
            chunk.checkpoints.get(seg.entry_ckpt as usize),
            chunk.checkpoints.get(seg.exit_ckpt as usize),
        ) {
            if ex.row.saturating_sub(en.row) != 1024 {
                segs_non_1024_rows += 1;
            }
        }
        if (seg.output_offset & 15) != 0 {
            segs_unaligned_16 += 1;
        }
        if (seg.output_offset & 7) != 0 {
            segs_unaligned_8 += 1;
        }
    }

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

    let tape = &chunk.tape;
    let (tape_zero, tape_u16, tape_u32, tape_i32, tape_eq_prev) = tape
        .par_chunks(65_536)
        .map(|slice| {
            let mut z = 0_usize;
            let mut u16c = 0_usize;
            let mut u32c = 0_usize;
            let mut i32c = 0_usize;
            let mut eqp = 0_usize;
            let mut prev = 0_u64;
            for (i, &w) in slice.iter().enumerate() {
                if w == 0 {
                    z += 1;
                }
                if w <= u64::from(u16::MAX) {
                    u16c += 1;
                }
                if w <= u64::from(u32::MAX) {
                    u32c += 1;
                }
                if i32::try_from(w as i64).is_ok() {
                    i32c += 1;
                }
                if i > 0 && w == prev {
                    eqp += 1;
                }
                prev = w;
            }
            (z, u16c, u32c, i32c, eqp)
        })
        .reduce(
            || (0, 0, 0, 0, 0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3, a.4 + b.4),
        );

    // Measure parallel 2-bit-tag (0: zero/0B, 1: u16/2B, 2: u32/4B, 3: u64/8B) host packing.
    let t_pack = Instant::now();
    let packed_chunks: Vec<Vec<u8>> = tape
        .par_chunks(4096)
        .map(|slice| {
            let tag_bytes = slice.len().div_ceil(4);
            let mut out = vec![0_u8; tag_bytes];
            out.reserve(slice.len() * 4);
            for (i, &w) in slice.iter().enumerate() {
                let tag: u8 = if w == 0 {
                    0
                } else if w <= u64::from(u16::MAX) {
                    out.extend_from_slice(&(w as u16).to_le_bytes());
                    1
                } else if w <= u64::from(u32::MAX) {
                    out.extend_from_slice(&(w as u32).to_le_bytes());
                    2
                } else {
                    out.extend_from_slice(&w.to_le_bytes());
                    3
                };
                out[i >> 2] |= tag << ((i & 3) * 2);
            }
            out
        })
        .collect();
    let tape_pack_2bit_bytes: usize = packed_chunks.iter().map(Vec::len).sum();
    let tape_pack_2bit_ms = t_pack.elapsed().as_secs_f64() * 1e3;

    let stats = DiagChunkStats {
        segment_count: chunk.segments.len(),
        admitted_rows: chunk.admitted_rows,
        cycles: chunk.cycles,
        max_rec_per_seg,
        segs_gt_8_rec,
        segs_gt_16_rec,
        segs_with_ports,
        segs_non_1024_rows,
        segs_unaligned_16,
        segs_unaligned_8,
        tape_words: tape.len(),
        tape_zero,
        tape_u16,
        tape_u32,
        tape_i32,
        tape_eq_prev,
        tape_pack_2bit_bytes,
        tape_pack_2bit_ms,
        sort_ms,
    };
    (stats, seg_order)
}

#[derive(Clone, Copy)]
struct ExpSpec {
    name: &'static str,
    mode: u32, // 0 = baseline bjg_execute_segments, 7 = baseline no-digits, else bjg_execute_diag
    extra_param: u32,
    use_sorted: bool,
    uses_smem_rec: bool,
    verify: bool,
    measure_split: bool,
}

const EXPERIMENTS: &[ExpSpec] = &[
    ExpSpec {
        name: "01_baseline",
        mode: 0,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "02_no_stores_full_compute",
        mode: 1,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "03_no_stores_replay_only",
        mode: 2,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "04_no_stores_smem_rec",
        mode: 3,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "05_no_stores_smem_rec_sorted",
        mode: 3,
        extra_param: 0,
        use_sorted: true,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "06_scratch_stores_l2",
        mode: 5,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "07_no_bits",
        mode: 6,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "08_no_digits",
        mode: 7,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "09_occ_cap3",
        mode: 8,
        extra_param: 3,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "10_occ_cap2",
        mode: 8,
        extra_param: 2,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "11_occ_cap1",
        mode: 8,
        extra_param: 1,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "11b_blk32_strided",
        mode: 11,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "12_store_cs_vec",
        mode: 12,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "12b_store_cs_vec_cap3",
        mode: 12,
        extra_param: 3,
        use_sorted: false,
        uses_smem_rec: false,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "13_synth_alu_strided",
        mode: 13,
        extra_param: 1,
        use_sorted: false,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "13b_synth_alu_no_stores",
        mode: 13,
        extra_param: 0,
        use_sorted: false,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "14_proto_smem_k16",
        mode: 14,
        extra_param: 16,
        use_sorted: false,
        uses_smem_rec: true,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "14b_proto_smem_k16_sorted",
        mode: 14,
        extra_param: 16,
        use_sorted: true,
        uses_smem_rec: true,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "14c_proto_smem_k8",
        mode: 14,
        extra_param: 8,
        use_sorted: false,
        uses_smem_rec: true,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "14d_proto_smem_k8_sorted",
        mode: 14,
        extra_param: 8,
        use_sorted: true,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "14e_proto_smem_k4",
        mode: 14,
        extra_param: 4,
        use_sorted: false,
        uses_smem_rec: true,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "14f_proto_smem_k4_sorted",
        mode: 14,
        extra_param: 4,
        use_sorted: true,
        uses_smem_rec: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "15_proto_twopass_k16",
        mode: 15,
        extra_param: 16,
        use_sorted: false,
        uses_smem_rec: true,
        verify: true,
        measure_split: true,
    },
    ExpSpec {
        name: "15b_proto_twopass_k16_sorted",
        mode: 15,
        extra_param: 16,
        use_sorted: true,
        uses_smem_rec: true,
        verify: false,
        measure_split: true,
    },
    ExpSpec {
        name: "15c_proto_twopass_k8",
        mode: 15,
        extra_param: 8,
        use_sorted: false,
        uses_smem_rec: true,
        verify: true,
        measure_split: true,
    },
    ExpSpec {
        name: "15d_proto_twopass_k8_sorted",
        mode: 15,
        extra_param: 8,
        use_sorted: true,
        uses_smem_rec: true,
        verify: true,
        measure_split: true,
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
        F: FnMut(&str, &ExecRunOutput) -> Result<u64, String>,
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

        let d_program = DeviceBuf::from_slice(&program.instructions)?;
        let d_checkpoints = DeviceBuf::from_slice(&chunk.checkpoints)?;
        let d_segments = DeviceBuf::from_slice(&chunk.segments)?;
        let d_tape = DeviceBuf::from_slice(&chunk.tape)?;
        let d_ports = DeviceBuf::from_slice(&chunk.ports)?;
        let d_post_words = DeviceBuf::from_slice(&chunk.post_words)?;
        let d_expected = DeviceBuf::from_slice(&chunk.expected_records)?;
        let d_seg_order = DeviceBuf::from_slice(&seg_order)?;
        let d_sink_u64 = DeviceBuf::alloc(size_of::<u64>())?;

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
        let d_aux_meta = DeviceBuf::alloc(
            cycles
                .checked_mul(size_of::<u32>())
                .ok_or(ExecError::Overflow("aux_meta bytes"))?,
        )?;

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
        };
        let base_args = build_exec_args(program, chunk, &ptrs)?;
        let timed_iters = benchmark_iters.max(1);
        let need_rec_zero_for_smem = chunk_stats.max_rec_per_seg > 8;
        let mut results = Vec::with_capacity(EXPERIMENTS.len());

        for &exp in EXPERIMENTS {
            let mut args = base_args;
            if exp.mode == 7 {
                args.digits_lo = ptr::null_mut();
                args.digits_hi = ptr::null_mut();
            }
            let seg_order_ptr = if exp.use_sorted {
                d_seg_order.as_ptr::<u32>()
            } else {
                ptr::null()
            };
            let need_rec_zero = !exp.uses_smem_rec || need_rec_zero_for_smem;

            // Poison outputs before verified experiments so stale data cannot mask bugs.
            if exp.verify {
                for buf in &d_words {
                    fill_byte_async(buf, 0xa5, cuda.stream)?;
                }
                fill_byte_async(&d_digits_lo, 0xa5, cuda.stream)?;
                fill_byte_async(&d_digits_hi, 0xa5, cuda.stream)?;
                fill_byte_async(&d_index, 0xa5, cuda.stream)?;
                fill_byte_async(&d_ram_trace, 0xa5, cuda.stream)?;
                fill_byte_async(&d_bits0, 0xa5, cuda.stream)?;
                fill_byte_async(&d_bits1, 0xa5, cuda.stream)?;
                fill_byte_async(&d_aux_meta, 0xa5, cuda.stream)?;
            }
            d_fault.zero_async(cuda.stream)?;

            let mut active_blocks: c_int = 0;
            let launch = |active_out: *mut c_int,
                          p1_out: *mut f32,
                          p2_out: *mut f32|
             -> Result<(), ExecError> {
                if need_rec_zero {
                    d_record_scratch.zero_async(cuda.stream)?;
                }
                d_stats.zero_async(cuda.stream)?;
                if exp.mode == 0 || exp.mode == 7 {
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
                            d_sink_u64.as_mut_ptr(),
                            d_aux_meta.as_mut_ptr(),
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
                let digits_lo = d_digits_lo.download_vec(cycles)?;
                let digits_hi = if program.wide_digits {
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
                let out = ExecRunOutput {
                    words,
                    digits_lo,
                    digits_hi,
                    index,
                    ram_trace,
                    bits0,
                    bits1,
                    stats,
                    h2d: chunk.h2d_breakdown(program.program_bytes()),
                    best_kernel_ms: min_ms,
                    sample_ms: sample_ms.clone(),
                };
                let count = verify_fn(exp.name, &out)
                    .map_err(|_| ExecError::Geometry("diag verify callback failed"))?;
                Some(count)
            } else {
                None
            };

            results.push(DiagExpResult {
                name: exp.name,
                active_blocks_per_sm: active_blocks,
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
            results,
        })
    }
}
