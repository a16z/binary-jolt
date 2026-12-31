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

const WIDTHS: [usize; 2] = [4, 9];

fn append<const N: usize, T: Send>(
    out: &mut Vec<T>,
    words: &mut &[u64],
    count: u32,
    decode: impl Fn([u64; N]) -> T + Sync,
) {
    let (rows, rest) = words.split_at(count as usize * N);
    *words = rest;
    out.par_extend(rows.as_chunks::<N>().0.par_iter().map(|&row| decode(row)));
}

pub(super) fn records<T>(
    scratch: &DeviceTable<T>,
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
    let totals = [keccak, sc.binary];
    let mut raw = Vec::with_capacity(keccak as usize);
    let counts = chunk.crossing_counts.map(u64::from);
    if counts.iter().sum::<u64>() != u64::from(sc.straddle) {
        return Err(ExecError::Geometry("ambiguous crossing class"));
    }
    let straddles = DeviceCrossings::Resident(Box::new(counts));
    let mut binary_ops = Vec::with_capacity(sc.binary as usize);
    let lowest = args.lowest_address;
    let mut at = [0_u32; 2];
    let capacity = device.upload_slot_bytes() / 8;
    if capacity < 9 {
        return Err(ExecError::Geometry("missing admission window"));
    }
    let slots = tracing::info_span!("cuda.exec.admission.slots").entered();
    let guard = if at == totals {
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
        let mut windows = [([0_u32; 2], 0); 2];
        for (window, slot) in windows.iter_mut().zip(&device.uploads) {
            if at == totals {
                break;
            }
            let mut space = capacity;
            let counts: [u32; 2] = std::array::from_fn(|i| {
                let take = (totals[i] - at[i]).min((space / WIDTHS[i]) as u32);
                space -= take as usize * WIDTHS[i];
                take
            });
            *window = (counts, capacity - space);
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
                            at.as_ptr(),
                            counts.as_ptr(),
                            codes.as_ptr(),
                            keccak,
                            stream,
                        )
                    }
                },
            )?;
            for (index, n) in at.iter_mut().zip(counts) {
                *index += n;
            }
        }
        // The status transfer fences both mapped windows and rejects incomplete
        // replay before any projected record is read.
        let start = Instant::now();
        let wait = tracing::info_span!(
            "cuda.exec.admission.wait",
            mapped_bytes = windows.iter().map(|(_, n)| n * 8).sum::<usize>(),
            status_bytes = (SELECTOR_ROWS + 5) * 8,
        )
        .entered();
        let selectors = status(ctx, args, expected_segments, u64::from(chunk.admitted_rows))?;
        tracing::info!(
            elapsed_us = start.elapsed().as_micros() as u64,
            mapped_bytes = windows.iter().map(|(_, n)| n * 8).sum::<usize>(),
            "executor admission fence"
        );
        drop(wait);
        for (([p, b], len), slot) in windows.into_iter().zip(&device.uploads) {
            if len == 0 {
                break;
            }
            telemetry::copied(MEMCPY_DEVICE_TO_HOST, len * 8);
            // SAFETY: the completed projection initialized these aligned words.
            let mut words = unsafe { std::slice::from_raw_parts(slot.host.cast::<u64>(), len) };
            append(&mut raw, &mut words, p, |[xy, z, tape_off, key]| {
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
            });
            append(
                &mut binary_ops,
                &mut words,
                b,
                |[rs1, rs2, rd_pre, inc, rs1_hi, rs2_hi, rd_hi_pre, rd_hi_post, key]| {
                    DeviceBinaryOp {
                        rs1,
                        rs2,
                        rd_pre,
                        inc,
                        rs1_hi,
                        rs2_hi,
                        rd_hi_pre,
                        rd_hi_post,
                        cycle: key as u32,
                        kind: (key >> 32) as u8,
                        flavour: (key >> 40) as u8,
                        _pad: [0; 2],
                    }
                },
            );
        }
        if at == totals {
            break selectors;
        }
    };
    drop(guard);
    let (port_calls, port_pre_words) = unpack_port_sidecars(&raw, &chunk.tape, &chunk.post_words)?;
    tracing::info_span!("cuda.exec.reclaim.tape").in_scope(|| raw_tape_pool.recycle(chunk.tape));
    let selector_counts = finalize_selector_counts(
        selectors,
        chunk.admitted_rows,
        chunk.cycles,
        chunk.padding_selector,
    )?;
    Ok((
        DeviceSidecars {
            resident_bigint_counts: chunk.bigint_counts,
            resident_keccak_counts: Some(chunk.keccak_counts),
            m_ops: if sc.m == 0 {
                DeviceMRecords::default()
            } else {
                DeviceMRecords::Resident(chunk.m_counts)
            },
            port_calls,
            port_pre_words: port_pre_words.into(),
            straddles,
            binary_ops,
            selector_counts,
        },
        chunk.post_words,
    ))
}
