use std::time::Instant;

use binary_jolt_isa::{KeccakCall, PortCall};
use binary_jolt_prover::family::{DeviceCrossings, DeviceMRecords};
use rayon::prelude::*;

use super::{
    finalize_selector_counts, unpack_port_sidecars, DeviceBinaryOp, DeviceSidecars, ExecArgs,
    ExecChunkInput, ExecError, ExecFault, ExecFaultCode, ExecSidecarPortRaw, ExecStats,
    ProofContext, TapePool, SELECTOR_ROWS,
};
use crate::device::ffi::{bjg_exec_admission, MEMCPY_DEVICE_TO_HOST};
use crate::device::{telemetry, DeviceTable};

fn status(
    ctx: &ProofContext,
    args: &ExecArgs,
    expected_segments: u64,
    expected_rows: u64,
) -> Result<[u64; SELECTOR_ROWS], ExecError> {
    let mut selectors = [0_u64; SELECTOR_ROWS];
    {
        let _status = tracing::info_span!("cuda.exec.segments.status").entered();
        let offset = |addr: usize| {
            addr.checked_sub(ctx.device().arena.addr())
                .map(|n| n as u64)
                .ok_or(ExecError::Geometry("executor arena address"))
        };
        let mut fault_words = [0u64; 3];
        let mut stats_words = [0u64; 2];
        ctx.whir_download(&mut [
            (offset(args.fault.addr())?, &mut fault_words[..]),
            (offset(args.stats.addr())?, &mut stats_words[..]),
            (offset(args.selector_counts.addr())?, &mut selectors[..]),
        ])?;
        let fault = ExecFault {
            code: fault_words[0] as u32,
            segment: (fault_words[0] >> 32) as u32,
            row: fault_words[1],
            pc: fault_words[2],
        };
        if fault.code != 0 {
            return Err(ExecError::Fault {
                code: ExecFaultCode::from_raw(fault.code),
                raw_code: fault.code,
                segment: fault.segment,
                row: fault.row,
                pc: fault.pc,
            });
        }
        let stats = ExecStats {
            covered_segments: stats_words[0],
            covered_rows: stats_words[1],
        };
        if stats.covered_segments != expected_segments || stats.covered_rows != expected_rows {
            return Err(ExecError::IncompleteCoverage {
                covered_segments: stats.covered_segments,
                expected_segments,
                covered_rows: stats.covered_rows,
                expected_rows,
            });
        }
    }
    Ok(selectors)
}

const PORT_WORDS: usize = 4;

pub(super) fn records(
    scratch: &DeviceTable<u64>,
    binary_offset: usize,
    args: &ExecArgs,
    chunk: ExecChunkInput,
    raw_tape_pool: &TapePool,
) -> Result<(DeviceSidecars, Vec<u64>), ExecError> {
    let expected_segments = chunk.segments.len() as u64;
    // Uploads have copied these inputs into owned staging. Reclaim them during
    // replay, retaining the uncompressed words until the port ranges are checked.
    tracing::info_span!("cuda.exec.reclaim.inputs").in_scope(|| {
        drop((
            chunk.checkpoints,
            chunk.segments,
            chunk.ports,
            chunk.expected_records,
            chunk.packed_tape,
        ));
    });
    let ctx = &scratch.ctx;
    let device = ctx.device();
    let sc = chunk.sidecar_counts;
    let keccak = sc
        .port
        .checked_sub(chunk.bigint_counts.iter().sum())
        .ok_or(ExecError::Geometry("port census"))?;
    let codes = KeccakCall::ALL.map(|k| PortCall::Keccak(k).advice_code());
    let mut raw = Vec::with_capacity(keccak as usize);
    let counts = chunk.crossing_counts.map(u64::from);
    if counts.iter().sum::<u64>() != u64::from(sc.straddle) {
        return Err(ExecError::Geometry("ambiguous crossing class"));
    }
    let straddles = DeviceCrossings(Box::new(counts));
    let lowest = args.lowest_address;
    let mut at = 0;
    let capacity = device.upload_slot_bytes() / 8;
    if capacity < PORT_WORDS {
        return Err(ExecError::Geometry("missing admission window"));
    }
    let window_ports = u32::try_from(capacity / PORT_WORDS)
        .map_err(|_| ExecError::Overflow("admission window"))?;
    let slots = tracing::info_span!("cuda.exec.admission.slots").entered();
    let guard = if keccak == 0 {
        None
    } else {
        let guard = device.upload_next.lock()?;
        for slot in 0..device.uploads.len() {
            ctx.wait_for_slot(slot)?;
        }
        Some(guard)
    };
    drop(slots);
    let selectors = loop {
        let mut windows = [0; 2];
        for (window, slot) in windows.iter_mut().zip(&device.uploads) {
            if at == keccak {
                break;
            }
            let count = (keccak - at).min(window_ports);
            *window = count as usize;
            ctx.launch_leases(
                "bjg_exec_admission",
                std::iter::once(&scratch.lease),
                |stream| {
                    // SAFETY: the upload guard excludes writers until the stream fence and
                    // decoding. Each mapped cudaHostAlloc slot holds at most capacity words.
                    unsafe {
                        bjg_exec_admission(
                            (&raw const *args).cast(),
                            slot.host,
                            capacity,
                            at,
                            count,
                            codes.as_ptr(),
                            keccak,
                            stream,
                        )
                    }
                },
            )?;
            at += count;
        }
        // The status transfer fences both mapped windows and rejects incomplete
        // replay before any projected record is read.
        let mapped_bytes = windows.iter().sum::<usize>() * PORT_WORDS * 8;
        let start = Instant::now();
        let wait = tracing::info_span!(
            "cuda.exec.admission.wait",
            mapped_bytes,
            status_bytes = (SELECTOR_ROWS + 5) * 8,
        )
        .entered();
        let selectors = status(ctx, args, expected_segments, u64::from(chunk.admitted_rows))?;
        tracing::info!(
            elapsed_us = start.elapsed().as_micros() as u64,
            mapped_bytes,
            "executor admission fence"
        );
        drop(wait);
        for (count, slot) in windows.into_iter().zip(&device.uploads) {
            if count == 0 {
                break;
            }
            telemetry::copied(MEMCPY_DEVICE_TO_HOST, count * PORT_WORDS * 8);
            // SAFETY: the completed projection initialized these aligned rows.
            let rows =
                unsafe { std::slice::from_raw_parts(slot.host.cast::<[u64; PORT_WORDS]>(), count) };
            raw.par_extend(rows.par_iter().map(|&[xy, z, tape_off, key]| {
                let port_count = (z >> 56) as u8 & 3;
                let mut first_addr = [xy as u32, (xy >> 32) as u32, z as u32]
                    .map(|word| lowest.wrapping_add(u64::from(word) * 8));
                if port_count < 3 {
                    first_addr[port_count as usize..].fill(0);
                }
                ExecSidecarPortRaw {
                    first_addr,
                    tape_off,
                    cycle: key as u32,
                    post_start: (key >> 32) as u32,
                    advice_code: (z >> 32) as u16,
                    pre_len: u16::from((z >> 48) as u8),
                    post_len: (z >> 58) as u16,
                    port_count,
                    _pad: 0,
                }
            }));
        }
        if at == keccak {
            break selectors;
        }
    };
    drop(guard);
    // Replay writes contiguous binary records in rank order. Read them only
    // after the status fence validates every segment, including binary_end.
    let unpack = || {
        let result = unpack_port_sidecars(&raw, &chunk.tape, &chunk.post_words);
        tracing::info_span!(
            "cuda.exec.reclaim.tape",
            words = chunk.tape.len(),
            capacity = chunk.tape.capacity()
        )
        .in_scope(|| raw_tape_pool.recycle(chunk.tape));
        result
    };
    let (binary_ops, ports) = if sc.binary == 0 {
        (Vec::new(), unpack())
    } else {
        tracing::info_span!(
            "cuda.exec.admission.binary",
            bytes = sc.binary as usize * size_of::<DeviceBinaryOp>()
        )
        .in_scope(|| {
            ctx.read_host_vec_at(scratch, binary_offset, sc.binary as usize, || {
                tracing::info_span!("cuda.exec.admission.unpack").in_scope(unpack)
            })
        })?
    };
    let (port_calls, port_pre_words) = ports?;
    let selector_counts = finalize_selector_counts(
        selectors,
        chunk.admitted_rows,
        chunk.cycles,
        chunk.padding_selector,
    )?;
    Ok((
        DeviceSidecars {
            resident_bigint_counts: chunk.bigint_counts,
            resident_keccak_counts: chunk.keccak_counts,
            m_ops: DeviceMRecords(chunk.m_counts),
            port_calls,
            port_pre_words: port_pre_words.into(),
            straddles,
            binary_ops,
            selector_counts,
        },
        chunk.post_words,
    ))
}
