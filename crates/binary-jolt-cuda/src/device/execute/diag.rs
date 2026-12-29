//! Temporary Box 3 high-speed single-pass & full-line (K=16) diagnostic suite
//! for device segment execution. Deleted before the final single-path commit.

use std::ffi::c_int;
use std::mem::size_of;
use std::ptr;
use std::time::Instant;

use binary_jolt_arith::BitsRow;

use super::{
    bjg_execute_segments, build_exec_args, check_cuda, finalize_selector_counts,
    record_scratch_stride, unpack_port_sidecars, DeviceBinaryOp, DeviceBuf, DeviceExecutor,
    DeviceMOp, DeviceStraddle, ExecArgs, ExecBoundary, ExecChunkInput, ExecError, ExecFault,
    ExecLaunchPointers, ExecProgram, ExecRunOutput, ExecSidecarD2hBreakdown, ExecSidecarPortRaw,
    ExecSidecars, ExecStats, StreamAndEvents, EXEC_WORDS, SELECTOR_ROWS,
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

#[derive(Clone, Copy)]
struct ExpSpec {
    name: &'static str,
    mode: u32, // 0 = baseline bjg_execute_segments, else bjg_execute_diag
    extra_param: u32,
    skip_digits: bool,
    skip_sidecars: bool,
    verify: bool,
    measure_split: bool,
}

const EXPERIMENTS: &[ExpSpec] = &[
    ExpSpec {
        name: "40_k8_4w_nostores_probe",
        mode: 40,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: true,
        verify: false,
        measure_split: false,
    },
    ExpSpec {
        name: "41_k8_4w_stcs_fixsel_widesc",
        mode: 41,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "42_k8_4w_stnormal",
        mode: 41,
        extra_param: 1,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "43_k8_4w_stmixed",
        mode: 41,
        extra_param: 2,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "44_k8_4w_smem_atomic_sel",
        mode: 41,
        extra_param: 3,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "45_k16_16seg_5w_stcs",
        mode: 45,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "46_k16_16seg_5w_stnormal",
        mode: 45,
        extra_param: 1,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "47_k16_16seg_3w_64kl1",
        mode: 45,
        extra_param: 2,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "48_k16_32seg_3w_hyb_stcs",
        mode: 48,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "49_k16_32seg_2w_allsmem",
        mode: 49,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "50_k8_4w_stmixed_prefetch2",
        mode: 41,
        extra_param: 4,
        skip_digits: true,
        skip_sidecars: false,
        verify: true,
        measure_split: false,
    },
    ExpSpec {
        name: "51_twopass_k8_4w_wb_widesc",
        mode: 51,
        extra_param: 0,
        skip_digits: true,
        skip_sidecars: false,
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

        let sc = chunk.sidecar_counts;
        let chunk_stats = DiagChunkStats {
            segment_count: chunk.segments.len(),
            admitted_rows: chunk.admitted_rows,
            cycles: chunk.cycles,
            sort_ms: 0.0,
            sidecar_m: sc.m,
            sidecar_port: sc.port,
            sidecar_straddle: sc.straddle,
            sidecar_binary: sc.binary,
        };
        let timed_iters = benchmark_iters.max(1);

        let d_program = DeviceBuf::from_slice(&program.instructions)?;
        let d_checkpoints = DeviceBuf::from_slice(&chunk.checkpoints)?;
        let d_segments = DeviceBuf::from_slice(&chunk.segments)?;
        let d_tape = DeviceBuf::from_slice(&chunk.tape)?;
        let d_ports = DeviceBuf::from_slice(&chunk.ports)?;
        let d_post_words = DeviceBuf::from_slice(&chunk.post_words)?;
        let d_expected = DeviceBuf::from_slice(&chunk.expected_records)?;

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
                fill_byte_async(&d_selector_counts, 0xa5, cuda.stream)?;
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
                            ptr::null(),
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
            tape_bench: DiagTapeBench::default(),
            results,
        })
    }
}
