//! Family records and their committed placement (`docs/book/src/05-layout.md`).

mod counts;
mod device;
pub(crate) use device::DeviceRecords;
mod keccak_port;
pub(crate) mod records;
pub(crate) mod scatter;
use crate::plane::BinaryJoltWitness;
pub use counts::exponents;
#[cfg(feature = "test-utils")]
pub use counts::{exponents_from_counts, FamilyCallCounts};
#[cfg(not(feature = "test-utils"))]
pub(crate) use counts::{exponents_from_counts, FamilyCallCounts};

use crate::error::{BinaryJoltProverError, PrecompileReplayError, PrecompileStream};
use crate::integer::{IntegerRecords, IntegerWitnessError};
use crate::plane::{
    clear_spare_columns, CycleReader, DeviceExecId, DigitWord, PrecompileCycles, TraceRef,
    WitnessTrace,
};
use crate::stages::link::binary::BinaryRecordTable;
use binary_jolt_arith::bytecode::Mode;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::family::Call;
use binary_jolt_arith::family::{capacity::RecordType, FamilyError};
use binary_jolt_arith::integer::{placement::RecordPlacement, MOpcode, Record};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::{ExecutionRecords, KeccakRecord};
use binary_jolt_arith::{BitsRow, BytecodeRow, Layout, MemoryFamily, Variant};
use binary_jolt_isa::{BigintFlavour, GfPairWords, KeccakCall, PortCall, PortCycle};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::key::FamilyEntry;

use crate::bitz::piop::BigintRows;
use crate::prover::bigint::ResidentBigintBridge;
use crate::stages::link::ports::straddle::{
    device_straddle_records, resident_straddle_records, straddle_counts, CrossingIndex,
    StraddleEvents,
};
use crate::stages::link::ports::{write_straddle_records, StraddleRows};
use binary_jolt_pcs::advise_large_buffer;
use binary_jolt_tracer::segment::copy_zeroed_bits;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::stages::link::binary::{self as binary_records, BinaryRecordShape};
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
use binary_jolt_verifier::statement::FamilyDescriptor;
use jolt_verifier::VerifierError;
use rayon::prelude::*;
use scatter::execute_band_jobs;
pub use scatter::BandJob;
use std::fmt::Display;
use std::mem::{align_of, size_of};
use std::sync::Arc;

/// Compact M-extension sidecar emitted by the device executor (24 B, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::pub_underscore_fields,
    reason = "explicit CUDA ABI padding checked by the arena judge"
)]
pub struct DeviceMOp {
    pub advice: u64,
    pub cycle: u32,
    pub bc_idx: u32,
    pub opcode: u8,
    pub _pad: [u8; 7],
}

/// Compact port-call sidecar emitted by the device executor (48 B, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DevicePortCall {
    pub first_addr: [u64; 3],
    pub cycle: u32,
    pub pre_off: u32,
    pub post_start: u32,
    pub advice_code: u16,
    pub pre_len: u16,
    pub post_len: u16,
    pub port_count: u8,
    pub pad: [u8; 5],
}

/// Compact straddle sidecar emitted by the device executor (64 B, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::pub_underscore_fields,
    reason = "explicit CUDA ABI padding checked by the arena judge"
)]
pub struct DeviceStraddle {
    pub ram_index: u64,
    pub rd_pre: u64,
    pub inc: u64,
    pub pre: [u64; 2],
    pub delta: [u64; 2],
    pub cycle: u32,
    pub kind_code: u8,
    pub offset: u8,
    pub _pad: [u8; 2],
}

/// Compact Zbc / Xgf128 sidecar emitted by the device executor (72 B, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[expect(
    clippy::pub_underscore_fields,
    reason = "explicit CUDA ABI padding checked by the arena judge"
)]
pub struct DeviceBinaryOp {
    pub rs1: u64,
    pub rs2: u64,
    pub rd_pre: u64,
    pub inc: u64,
    pub rs1_hi: u64,
    pub rs2_hi: u64,
    pub rd_hi_pre: u64,
    pub rd_hi_post: u64,
    pub cycle: u32,
    pub kind: u8,
    pub flavour: u8,
    pub _pad: [u8; 2],
}

/// Per-selector cycle histogram emitted by the device executor (512 B, align 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSelectorCounts {
    pub counts: [u64; Variant::SELECTOR_ROWS],
}

impl Default for DeviceSelectorCounts {
    fn default() -> Self {
        Self {
            counts: [0; Variant::SELECTOR_ROWS],
        }
    }
}

const _: () = {
    assert!(size_of::<DeviceMOp>() == 24 && align_of::<DeviceMOp>() == 8);
    assert!(size_of::<DevicePortCall>() == 48 && align_of::<DevicePortCall>() == 8);
    assert!(size_of::<DeviceStraddle>() == 64 && align_of::<DeviceStraddle>() == 8);
    assert!(size_of::<DeviceBinaryOp>() == 72 && align_of::<DeviceBinaryOp>() == 8);
    assert!(size_of::<DeviceSelectorCounts>() == 512 && align_of::<DeviceSelectorCounts>() == 8);
};

/// Integer opcodes are counted by scout domain. The device keeps the actual
/// records and validates the counts again while scattering the placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceMRecords {
    Retained(Vec<DeviceMOp>),
    Resident([u64; MOpcode::ALL.len()]),
}

impl Default for DeviceMRecords {
    fn default() -> Self {
        Self::Retained(Vec::new())
    }
}

impl DeviceMRecords {
    pub fn retained(&self) -> Option<&[DeviceMOp]> {
        match self {
            Self::Retained(ops) => Some(ops),
            Self::Resident(_) => None,
        }
    }

    pub(crate) fn resident_counts(&self) -> Option<&[u64; MOpcode::ALL.len()]> {
        match self {
            Self::Retained(_) => None,
            Self::Resident(counts) => Some(counts),
        }
    }

    fn validate(&self, descriptor: &FamilyDescriptor) -> Result<(), BinaryJoltProverError> {
        if let Some(counts) = self.resident_counts() {
            if descriptor.integer_placement().map(RecordPlacement::counts) != Some(counts) {
                return Err(failure("resident integer placement count mismatch"));
            }
        }
        Ok(())
    }
}

/// Crossings either have host rows or live in the executor arena bound to this cut.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceCrossings {
    Retained(Vec<DeviceStraddle>),
    Resident(Box<[u64; RecordType::STRADDLE_CLASSES]>),
}

impl Default for DeviceCrossings {
    fn default() -> Self {
        Self::Retained(Vec::new())
    }
}

impl DeviceCrossings {
    /// Only host-owned records participate in the host RAM event stream.
    pub fn host_rows(&self) -> &[DeviceStraddle] {
        match self {
            Self::Retained(rows) => rows,
            Self::Resident(_) => &[],
        }
    }

    pub(crate) fn resident(&self) -> bool {
        matches!(self, Self::Resident(_))
    }
}

/// Compact executor sidecars for one chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeviceSidecars {
    pub m_ops: DeviceMRecords,
    /// Counts of Xbigint calls held exclusively by the bound replay arena.
    pub resident_bigint_counts: [u32; BigintFlavour::COUNT],
    /// Live prefixes whose checkpoints and output checks belong to replay.
    pub resident_keccak_counts: Option<[u32; 2]>,
    pub port_calls: Vec<DevicePortCall>,
    pub port_pre_words: Arc<Vec<u64>>,
    pub straddles: DeviceCrossings,
    pub binary_ops: Vec<DeviceBinaryOp>,
    pub selector_counts: DeviceSelectorCounts,
}

pub(crate) struct DecodedDeviceSidecars {
    pub(crate) calls: TraceCalls,
    pub(crate) integer: Option<Arc<IntegerRecords>>,
    pub(crate) straddles: Option<StraddleEvents<CrossingIndex>>,
    pub(crate) straddle_counts: [u64; RecordType::STRADDLE_CLASSES],
}

pub(crate) fn decode_device_sidecars(
    cycles: usize,
    has_m: bool,
    inputs: &DeviceRecords,
) -> Result<DecodedDeviceSidecars, BinaryJoltProverError> {
    let sidecars = &inputs.sidecars;
    let port_calls = &inputs.calls;
    if !has_m && sidecars.m_ops.retained().is_none_or(|ops| !ops.is_empty()) {
        return Err(failure("device M op on non-M configuration"));
    }
    let ((integer_res, straddles_res), calls_res) = rayon::join(
        || {
            rayon::join(
                || {
                    sidecars
                        .m_ops
                        .retained()
                        .filter(|_| has_m)
                        .map(|ops| IntegerRecords::from_device_m_ops(ops, cycles).map(Arc::new))
                        .transpose()
                },
                || match &sidecars.straddles {
                    DeviceCrossings::Retained(rows) => {
                        let events = StraddleEvents::from_device_sidecars(rows, cycles)?;
                        let counts = straddle_counts(&events);
                        Ok::<_, BinaryJoltProverError>((Some(events), counts))
                    }
                    DeviceCrossings::Resident(counts) => Ok((None, **counts)),
                },
            )
        },
        || -> Result<TraceCalls, BinaryJoltProverError> {
            let mut records = ExecutionRecords::default();
            let mut calls = TraceCalls::empty();
            calls.bigint_counts = sidecars.resident_bigint_counts.map(u64::from);
            calls.bigint_calls = inputs.resident_bigint;
            let mut prev_bin = None;
            for op in &sidecars.binary_ops {
                let cycle = op.cycle as usize;
                if cycle >= cycles || prev_bin.is_some_and(|last| last >= cycle) {
                    return Err(failure("device binary op cycle out of order or range"));
                }
                prev_bin = Some(cycle);
                let flavour = usize::from(op.flavour);
                match op.kind {
                    0 => {
                        records.carryless.push(CarrylessRecord::new(
                            u64::from(op.cycle),
                            op.flavour,
                            op.rs1,
                            op.rs2,
                        )?);
                        *calls
                            .carryless
                            .get_mut(flavour)
                            .ok_or_else(|| failure("carryless flavour out of range"))? += 1;
                    }
                    1 => {
                        let pair = GfPairWords {
                            cycle: u64::from(op.cycle),
                            rs1_hi: op.rs1_hi,
                            rs2_hi: op.rs2_hi,
                            rd_hi_pre: op.rd_hi_pre,
                            rd_hi_post: op.rd_hi_post,
                        };
                        records.gf.push(GfRecord::from_pair(op.flavour, &pair)?);
                        *calls
                            .gf
                            .get_mut(flavour)
                            .ok_or_else(|| failure("GF flavour out of range"))? += 1;
                    }
                    _ => return Err(failure("unknown device binary op kind")),
                }
            }
            if let Some(expected) = sidecars.resident_keccak_counts {
                let mut counts = [0_u32; 2];
                calls.keccak_calls.reserve_exact(port_calls.len());
                for port in port_calls {
                    let PortCall::Keccak(flavour) = port.call else {
                        return Err(failure("host Xbigint call in replay projection"));
                    };
                    counts[KeccakPartition::of(flavour).index()] += 1;
                    calls.keccak_calls.push((port.cycle, flavour));
                }
                if counts != expected {
                    return Err(failure("Keccak replay differs from the scout census"));
                }
            } else if !port_calls.is_empty() {
                let port_chunks = port_calls
                    .par_chunks(SCAN_CHUNK)
                    .map(|chunk| -> Result<_, BinaryJoltProverError> {
                        let mut keccak_records = Vec::new();
                        let mut keccak_calls = Vec::new();
                        // The CPU checker borrows one call at a time. Keep its
                        // word buffers local to this partition and ABI.
                        let mut buffers = KeccakCall::ALL.map(|_| Vec::new());
                        let mut bigint_calls = 0_usize;
                        let mut bigint_counts = [0_u64; BIGINT_CLASSES];
                        for port in chunk {
                            match port.call {
                                PortCall::Keccak(flavour) => {
                                    let slot = &mut buffers[flavour.index()];
                                    let facts = inputs.decode(port, std::mem::take(slot));
                                    keccak_records
                                        .push(KeccakRecord::from_cycle(&facts).map_err(failure)?);
                                    *slot = facts.ports;
                                    keccak_calls.push((port.cycle, flavour));
                                }
                                PortCall::Bigint(flavour) => {
                                    bigint_calls += 1;
                                    bigint_counts[usize::from(flavour.index())] += 1;
                                }
                            }
                        }
                        Ok((keccak_records, keccak_calls, bigint_calls, bigint_counts))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let total_keccak: usize = port_chunks.iter().map(|(k, _, _, _)| k.len()).sum();
                records.keccak.reserve_exact(total_keccak);
                calls.keccak_calls.reserve_exact(total_keccak);
                for (keccak_records, keccak_calls, bigint_calls, bigint_counts) in port_chunks {
                    records.keccak.extend(keccak_records);
                    calls.keccak_calls.extend(keccak_calls);
                    calls.bigint_calls += bigint_calls;
                    for (dst, src) in calls.bigint_counts.iter_mut().zip(bigint_counts) {
                        *dst += src;
                    }
                }
            }
            calls.records = Arc::new(records);
            Ok(calls)
        },
    );
    let integer = integer_res?;
    let (straddles, counts) = straddles_res?;
    let calls = calls_res?;
    Ok(DecodedDeviceSidecars {
        calls,
        integer,
        straddles,
        straddle_counts: counts,
    })
}

/// Allocates a demand-zeroed `Arc<[BitsRow]>` advised for 2 MiB transparent
/// huge pages before copying `bits` into its prefix in 2 MiB-aligned chunks,
/// leaving trailing growth sheets untouched.
pub(crate) fn copy_zeroed_bits_advised(bits: &[BitsRow], rows_needed: usize) -> Arc<[BitsRow]> {
    const COPY_CHUNK: usize = 65_536;
    let mut rows = copy_zeroed_bits(&[], rows_needed);
    let dst = Arc::make_mut(&mut rows);
    advise_large_buffer(dst);
    let copy_len = bits.len().min(rows_needed);
    dst[..copy_len]
        .par_chunks_mut(COPY_CHUNK)
        .zip(bits[..copy_len].par_chunks(COPY_CHUNK))
        .for_each(|(out, src)| out.copy_from_slice(src));
    rows
}

fn committed_row_count(descriptor: &FamilyDescriptor) -> usize {
    (1_usize << descriptor.log_T()) << descriptor.placement().log_committed_sheets()
}

fn row_count_err(expected: usize, bits: usize, words: usize) -> BinaryJoltProverError {
    BinaryJoltProverError::RowCount {
        expected,
        bits,
        words,
    }
}

fn allocate_same_layout_rows(
    bits: &[BitsRow],
    layout: &Layout,
    cycles: usize,
    has_family_columns: bool,
    rows_needed: usize,
) -> Arc<[BitsRow]> {
    let _allocation =
        tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
    let mut rows = copy_zeroed_bits_advised(bits, rows_needed);
    if has_family_columns {
        clear_spare_columns(Arc::make_mut(&mut rows), layout, cycles);
    }
    rows
}

/// Preallocated committed-table base rows and whether every family rectangle cell is known zero.
pub(crate) struct PreparedBaseRows {
    pub(crate) rows: Arc<[BitsRow]>,
    pub(crate) rectangles_clear: bool,
}

/// Allocates and populates the native prefix of a fresh committed `BitsRow`
/// table without requiring any `FamilyWitness` records yet, so owned admission
/// can overlap base-row allocation and recoding with family record construction.
pub(crate) fn prepare_base_rows<D: DigitWord>(
    trace: TraceRef<'_, D>,
    descriptor: &FamilyDescriptor,
) -> Result<PreparedBaseRows, BinaryJoltProverError> {
    let rows_needed = committed_row_count(descriptor);
    let view = trace.plane_view();
    let native_rows = view.cycle_count() << view.layout().log_sheets();
    if view.layout() == descriptor.layout() {
        let bits = view.host_bits()?;
        if bits.len() < native_rows {
            return Err(row_count_err(native_rows, bits.len(), view.cycle_count()));
        }
        if native_rows > rows_needed {
            return Err(row_count_err(rows_needed, native_rows, view.cycle_count()));
        }
        let rows = allocate_same_layout_rows(
            &bits[..native_rows],
            view.layout(),
            view.cycle_count(),
            view.has_family_columns,
            rows_needed,
        );
        return Ok(PreparedBaseRows {
            rows,
            rectangles_clear: view.canonical_rows,
        });
    }
    let _allocation =
        tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed).entered();
    Ok(PreparedBaseRows {
        rows: trace.native_rows(descriptor.layout(), rows_needed)?,
        rectangles_clear: true,
    })
}

pub(crate) fn failure(reason: impl Display) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: "family".to_owned(),
        reason: reason.to_string(),
    })
    .into()
}

impl From<FamilyError> for BinaryJoltProverError {
    fn from(error: FamilyError) -> Self {
        failure(error)
    }
}

/// The RV64M calls of a replayed trace in cycle order: every cycle whose
/// fetched row carries a direct or general multiply mode, with its source
/// words. This diagnostic is separate from BitZ admission.
#[cfg(feature = "test-utils")]
pub fn calls<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<Vec<Call>, BinaryJoltProverError> {
    let mut calls = Vec::new();
    if reader.common().layout().configuration().m() {
        for cycle in 0..reader.cycles() {
            let Some(mode @ Mode::Mul(_)) = family_row(reader, cycle).and_then(|row| row.mode)
            else {
                continue;
            };
            let base = reader.parts(cycle)?.base;
            calls.push(Call {
                cycle: cycle as u64,
                mode,
                rs1_value: base.rs1_value,
                rs2_value: base.rs2_value,
            });
        }
    }
    Ok(calls)
}

#[derive(Default)]
pub struct TraceCalls {
    records: Arc<ExecutionRecords>,
    carryless: [usize; RecordType::BINARY_CLASSES],
    gf: [usize; RecordType::BINARY_CLASSES],
    bigint_calls: usize,
    pub(crate) bigint_counts: BigintCounts,
    keccak_calls: Vec<(usize, KeccakCall)>,
}

impl TraceCalls {
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn with_records<D: DigitWord>(
        mut self,
        reader: &CycleReader<'_, D>,
        records: &Arc<ExecutionRecords>,
    ) -> Result<Self, BinaryJoltProverError> {
        if let Some(positions) = reader.common().precompile_cycles() {
            let (gf, cl) = check_binary_records(positions.gf(), positions.carryless(), records);
            gf?;
            cl?;
        }
        self.records = Arc::clone(records);
        Ok(self)
    }

    /// Counts Xbigint classes while matching the key's Keccak calls to their trace rows.
    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn with_ports<D: DigitWord>(
        mut self,
        reader: &CycleReader<'_, D>,
        ports: &[PortCycle],
    ) -> Result<Self, BinaryJoltProverError> {
        let (calls, bigint_counts) = extract_ports(reader, ports)?;
        for (dst, src) in self.bigint_counts.iter_mut().zip(bigint_counts) {
            *dst += src;
        }
        self.keccak_calls = calls;
        Ok(self)
    }
}

/// Read the precompile cycle records for test and benchmark diagnostics.
#[cfg(feature = "test-utils")]
pub fn scan<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<TraceCalls, BinaryJoltProverError> {
    scan_family(reader, None, reader.common().precompile_records, false)
}

fn family_row<'a, D: DigitWord>(
    reader: &CycleReader<'a, D>,
    cycle: usize,
) -> Option<&'a BytecodeRow> {
    reader
        .bytecode_index(cycle)
        .and_then(|index| usize::try_from(index).ok())
        .and_then(|index| reader.common().bytecode().rows().get(index))
}

const SCAN_CHUNK: usize = 4_096;

enum CheckSlice<'a> {
    Cycles(&'a [usize], Option<MemoryFamily>),
    Binary(&'a [(usize, u8)], fn(u8) -> Mode),
    Lanes(&'a [(usize, u16)], MemoryFamily),
}

fn check_slice_positions<P: Sync, R: Sync>(
    stream: PrecompileStream,
    positions: &[P],
    records: &[R],
    matches: impl Fn(&P, &R) -> bool + Sync,
    cycle: impl Fn(&P) -> usize + Sync,
) -> Result<(), PrecompileReplayError> {
    if positions.len() != records.len() {
        return Err(PrecompileReplayError::Coverage {
            stream,
            expected: positions.len(),
            found: records.len(),
        });
    }
    positions
        .par_chunks(SCAN_CHUNK)
        .zip(records.par_chunks(SCAN_CHUNK))
        .map(|(ps, rs)| {
            ps.iter()
                .zip(rs)
                .find(|(p, r)| !matches(p, r))
                .map(|(p, _)| PrecompileReplayError::Row {
                    stream,
                    cycle: cycle(p),
                })
        })
        .reduce(|| None, Option::or)
        .map_or(Ok(()), Err)
}

fn check_binary_records(
    gf_pos: &[(usize, u8)],
    cl_pos: &[(usize, u8)],
    records: &ExecutionRecords,
) -> (
    Result<(), PrecompileReplayError>,
    Result<(), PrecompileReplayError>,
) {
    rayon::join(
        || {
            check_slice_positions(
                PrecompileStream::Gf,
                gf_pos,
                &records.gf,
                |&(c, f), r| r.cycle == c as u64 && r.class() == Some(usize::from(f)),
                |&(c, _)| c,
            )
        },
        || {
            check_slice_positions(
                PrecompileStream::Carryless,
                cl_pos,
                &records.carryless,
                |&(c, f), r| r.cycle == c as u64 && r.class() == Some(usize::from(f)),
                |&(c, _)| c,
            )
        },
    )
}

fn extract_ports<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    ports: &[PortCycle],
) -> Result<(Vec<(usize, KeccakCall)>, BigintCounts), PrecompileReplayError> {
    let parts: Vec<_> = ports
        .par_chunks(SCAN_CHUNK)
        .map(|chunk| {
            let mut keccak = Vec::new();
            let mut bigint = [0; BIGINT_CLASSES];
            for port in chunk {
                match port.call {
                    PortCall::Keccak(flavour) => keccak.push((port.cycle, flavour)),
                    PortCall::Bigint(flavour) => bigint[usize::from(flavour.index())] += 1,
                }
            }
            (keccak, bigint)
        })
        .collect();
    let mut calls = Vec::with_capacity(parts.iter().map(|(k, _)| k.len()).sum());
    let mut bigint_counts = [0; BIGINT_CLASSES];
    for (keccak, counts) in parts {
        calls.extend(keccak);
        bigint_counts
            .iter_mut()
            .zip(counts)
            .for_each(|(d, s)| *d += s);
    }
    let rows = reader
        .common()
        .precompile_cycles()
        .map_or(&[][..], |rows| rows.keccak_calls());
    let common_len = calls.len().min(rows.len());
    if let Some(at) = (0..common_len)
        .into_par_iter()
        .find_first(|&i| calls[i].0 != rows[i])
        .or_else(|| (calls.len() != rows.len()).then_some(common_len))
    {
        return Err(PrecompileReplayError::Row {
            stream: PrecompileStream::KeccakCall,
            cycle: rows
                .get(at)
                .copied()
                .or_else(|| calls.get(at).map(|&(c, _)| c))
                .unwrap_or_default(),
        });
    }
    Ok((calls, bigint_counts))
}

fn check_stream_with<T: Sync>(
    stream: PrecompileStream,
    items: &[T],
    cycle: impl Fn(&T) -> usize + Sync,
    row_ok: impl Fn(&T) -> bool + Sync,
    bucket: impl Fn(&T) -> Option<usize> + Sync,
) -> (
    Option<PrecompileReplayError>,
    Option<PrecompileReplayError>,
    [usize; RecordType::BINARY_CLASSES],
) {
    items
        .par_chunks(SCAN_CHUNK)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let (mut order, mut row, mut counts) = (None, None, [0; RecordType::BINARY_CLASSES]);
            let mut prev = (chunk_idx * SCAN_CHUNK)
                .checked_sub(1)
                .and_then(|i| items.get(i))
                .map(&cycle);
            for item in chunk {
                let c = cycle(item);
                order = order.or_else(|| {
                    prev.filter(|&p| c <= p)
                        .map(|previous| PrecompileReplayError::Order {
                            stream,
                            previous,
                            cycle: c,
                        })
                });
                prev = Some(c);
                if row.is_none() && !row_ok(item) {
                    row = Some(PrecompileReplayError::Row { stream, cycle: c });
                }
                if let Some(slot) = bucket(item).and_then(|i| counts.get_mut(i)) {
                    *slot += 1;
                }
            }
            (order, row, counts)
        })
        .reduce(
            || (None, None, [0; RecordType::BINARY_CLASSES]),
            |(lo, lr, mut lc), (ro, rr, rc)| {
                for (dst, src) in lc.iter_mut().zip(rc) {
                    *dst += src;
                }
                (lo.or(ro), lr.or(rr), lc)
            },
        )
}

/// Checks retained precompile positions, port calls, and emitted records
/// concurrently while preserving deterministic first-failure error order.
pub(crate) fn scan_family<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    ports: Option<&[PortCycle]>,
    records: Option<&Arc<ExecutionRecords>>,
    require_records: bool,
) -> Result<TraceCalls, BinaryJoltProverError> {
    let common = reader.common();
    let config = common.layout().configuration();
    let check_cycles = config.zbc() || config.xgf128();
    let positions = common.precompile_cycles();
    if check_cycles && positions.is_none() {
        return Err(PrecompileReplayError::Missing.into());
    }
    let mut stream_res = Vec::new();
    let mut ports_res = Ok((Vec::new(), [0; BIGINT_CLASSES]));
    let mut keccak_rec_res = Ok(());
    let mut binary_rec_res = (Ok(()), Ok(()));
    rayon::in_place_scope(|scope| {
        if let Some(pos) = positions.filter(|_| check_cycles) {
            scope.spawn(|_| {
                use CheckSlice as Cs;
                use MemoryFamily as Mf;
                use PrecompileStream as Ps;
                let jobs = [
                    (Ps::Advice, Cs::Cycles(pos.advice(), None)),
                    (Ps::Gf, Cs::Binary(pos.gf(), Mode::Gf)),
                    (Ps::Carryless, Cs::Binary(pos.carryless(), Mode::Cl)),
                    (
                        Ps::KeccakCall,
                        Cs::Cycles(pos.keccak_calls(), Some(Mf::Keccak)),
                    ),
                    (Ps::KeccakLane, Cs::Lanes(pos.keccak_lanes(), Mf::Keccak)),
                    (
                        Ps::BigintCall,
                        Cs::Cycles(pos.bigint_calls(), Some(Mf::Bigint)),
                    ),
                    (Ps::BigintLane, Cs::Lanes(pos.bigint_lanes(), Mf::Bigint)),
                ];
                stream_res = jobs
                    .into_par_iter()
                    .map(|(s, slice)| match slice {
                        Cs::Cycles(xs, fam) => check_stream_with(
                            s,
                            xs,
                            |&c| c,
                            |&c| {
                                fam.is_none_or(|f| {
                                    family_row(reader, c)
                                        .and_then(|r| r.call)
                                        .is_some_and(|x| x.kind() == f)
                                })
                            },
                            |_| None,
                        ),
                        Cs::Binary(xs, mode) => check_stream_with(
                            s,
                            xs,
                            |&(c, _)| c,
                            |&(c, f)| family_row(reader, c).and_then(|r| r.mode) == Some(mode(f)),
                            |&(_, f)| Some(usize::from(f)),
                        ),
                        Cs::Lanes(xs, fam) => check_stream_with(
                            s,
                            xs,
                            |&(c, _)| c,
                            |&(c, tag)| {
                                family_row(reader, c)
                                    .and_then(|r| r.tag)
                                    .is_some_and(|e| e.family == fam.kind() && e.tag == tag)
                            },
                            |_| None,
                        ),
                    })
                    .collect();
            });
        }
        if let (Some(pos), Some(exec)) = (positions, records) {
            scope.spawn(|_| binary_rec_res = check_binary_records(pos.gf(), pos.carryless(), exec));
        }
        if let Some(ports) = ports.filter(|_| config.port_calls()) {
            ports_res = extract_ports(reader, ports);
        }
        if let (Ok((calls, _)), Some(exec)) = (&ports_res, records.filter(|_| require_records)) {
            keccak_rec_res = check_slice_positions(
                PrecompileStream::KeccakCall,
                calls,
                &exec.keccak,
                |&(c, call), r: &KeccakRecord| {
                    r.cycle == c && r.flags == std::array::from_fn(|i| i == usize::from(call as u8))
                },
                |&(c, _)| c,
            );
        }
    });
    let mut calls = TraceCalls::empty();
    if let Some(pos) = positions.filter(|_| check_cycles) {
        if let Some(err) = stream_res.iter_mut().find_map(|(order, _, _)| order.take()) {
            return Err(err.into());
        }
        if let Some(err) = stream_res[1].1.take() {
            return Err(err.into());
        }
        pos.check_coverage()?;
        if let Some(err) = stream_res.iter_mut().find_map(|(_, row, _)| row.take()) {
            return Err(err.into());
        }
        calls.gf = stream_res[1].2;
        calls.carryless = stream_res[2].2;
        calls.bigint_calls = pos.bigint_calls().len();
    }
    (calls.keccak_calls, calls.bigint_counts) = ports_res?;
    if let Some(exec) = records {
        if require_records {
            keccak_rec_res?;
        }
        binary_rec_res.0?;
        binary_rec_res.1?;
        calls.records = Arc::clone(exec);
    } else if require_records {
        return Err(PrecompileReplayError::Missing.into());
    }
    Ok(calls)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeccakHeader {
    pub bases: [usize; 3],
    pub cycle: usize,
    pub flags: [bool; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KeccakTable {
    Host(Arc<[KeccakPortRecord]>),
    Resident(Arc<[KeccakHeader]>),
}

#[derive(Clone, Copy)]
pub enum KeccakRows<'a> {
    Host(&'a [KeccakPortRecord]),
    Resident(&'a [KeccakHeader]),
}

impl<'a> From<&'a [KeccakPortRecord]> for KeccakRows<'a> {
    fn from(rows: &'a [KeccakPortRecord]) -> Self {
        Self::Host(rows)
    }
}

impl<'a> KeccakRows<'a> {
    pub(crate) fn host(self) -> Result<&'a [KeccakPortRecord], BinaryJoltProverError> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::Resident(_) => Err(failure("Keccak checkpoints belong to the device")),
        }
    }

    pub(crate) fn len(self) -> usize {
        match self {
            Self::Host(rows) => rows.len(),
            Self::Resident(rows) => rows.len(),
        }
    }

    pub(crate) fn live(self) -> usize {
        match self {
            Self::Host(rows) => rows
                .iter()
                .rposition(|r| r.flags != [false; 2])
                .map_or(0, |i| i + 1),
            Self::Resident(rows) => rows.len(),
        }
    }

    pub(crate) fn header(self, i: usize) -> KeccakHeader {
        match self {
            Self::Host(rows) => KeccakHeader {
                bases: rows[i].bases,
                cycle: rows[i].cycle,
                flags: rows[i].flags,
            },
            Self::Resident(rows) => rows[i],
        }
    }
}

/// Binary and Keccak records plus the retained integer advice used by placement.
#[derive(Clone, Debug, Default)]
pub struct FamilyWitness {
    binary: Vec<BinaryRecordTable>,
    keccak_port: [Option<KeccakTable>; 2],
    pub(crate) straddles: [StraddleRows; 2],
    pub(crate) straddle_witness: Option<Arc<BinaryJoltWitness>>,
    integer: Option<Arc<IntegerRecords>>,
    bigint: Option<BigintRecordSource>,
    device_only: bool,
    device_exec_id: Option<DeviceExecId>,

    device_precompile_cycles: Option<Arc<PrecompileCycles>>,
    device_records: Option<Arc<DeviceRecords>>,
}

impl PartialEq for FamilyWitness {
    fn eq(&self, other: &Self) -> bool {
        self.binary == other.binary
            && self.keccak_port == other.keccak_port
            && self.straddles == other.straddles
            && self.integer == other.integer
            && self.bigint == other.bigint
            && self.device_only == other.device_only
            && self.device_exec_id == other.device_exec_id
            && self.device_precompile_cycles == other.device_precompile_cycles
            && self.device_records == other.device_records
            && match (&self.straddle_witness, &other.straddle_witness) {
                (Some(a), Some(b)) => a.id.same(&b.id),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for FamilyWitness {}

/// Claim-bound evidence that a device backend scattered Xbigint advice,
/// pointer, and delta bands for one execution directly into `committed_rows`
/// and checked the device fault latch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBigintClaim {
    exec_id: DeviceExecId,
    counts: BigintCounts,
}

impl DeviceBigintClaim {
    pub fn new(exec_id: DeviceExecId, counts: BigintCounts) -> Self {
        Self { exec_id, counts }
    }

    pub fn exec_id(&self) -> DeviceExecId {
        self.exec_id
    }

    pub fn counts(&self) -> &BigintCounts {
        &self.counts
    }
}

#[derive(Clone, Debug)]
pub struct ResidentBigintSource {
    counts: BigintCounts,
    bridge: Arc<dyn ResidentBigintBridge>,
}

impl ResidentBigintSource {
    pub fn new(counts: BigintCounts, bridge: Arc<dyn ResidentBigintBridge>) -> Self {
        Self { counts, bridge }
    }

    pub fn counts(&self) -> BigintCounts {
        self.counts
    }

    pub fn bridge(&self) -> &Arc<dyn ResidentBigintBridge> {
        &self.bridge
    }
}

impl PartialEq for ResidentBigintSource {
    fn eq(&self, other: &Self) -> bool {
        self.counts == other.counts && Arc::ptr_eq(&self.bridge, &other.bridge)
    }
}

impl Eq for ResidentBigintSource {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BigintRecordSource {
    Host(Box<BigintRecords>),
    Resident(ResidentBigintSource),
}

#[derive(Clone, Debug)]
pub(crate) struct BigintRecords {
    pub rows: [BigintRows; BIGINT_CLASSES],
    pub pointers: [Vec<usize>; BIGINT_CLASSES],
    pub witness: Arc<BinaryJoltWitness>,
}

impl BigintRecords {
    pub fn counts(&self) -> BigintCounts {
        self.rows.each_ref().map(|rows| rows.len() as u64)
    }
}

impl PartialEq for BigintRecords {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.pointers == other.pointers
            && Arc::ptr_eq(&self.witness, &other.witness)
    }
}

impl Eq for BigintRecords {}

/// Borrowed host-staged Xbigint class rows, cycle pointers, and trace witness.
pub struct HostBigintView<'a> {
    pub rows: &'a [BigintRows; BIGINT_CLASSES],
    pub pointers: &'a [Vec<usize>; BIGINT_CLASSES],
    pub witness: &'a BinaryJoltWitness,
}

/// Heavy family buffers detached from `BinaryJoltWitness` back-references so
/// retired witness slabs can be released in parallel without blocking on drops.
pub(crate) struct DetachedFamilyDrop {
    pub(crate) binary: Vec<BinaryRecordTable>,
    pub(crate) keccak_port: [Option<KeccakTable>; 2],
    pub(crate) straddles: [StraddleRows; 2],
    pub(crate) integer: Option<Arc<IntegerRecords>>,
    pub(crate) bigint_rows: Option<[BigintRows; BIGINT_CLASSES]>,
    pub(crate) bigint_pointers: Option<[Vec<usize>; BIGINT_CLASSES]>,
}

impl FamilyWitness {
    pub fn is_device_only(&self) -> bool {
        self.device_only
    }

    pub(crate) fn has_placed_crossings(&self) -> bool {
        self.straddles.iter().any(StraddleRows::placed)
    }

    pub(crate) fn device_binary_ops(&self) -> Option<&[DeviceBinaryOp]> {
        self.device_records
            .as_ref()
            .map(|r| r.sidecars.binary_ops.as_slice())
    }

    pub(crate) fn device_precompile_cycles(&self) -> Option<&Arc<PrecompileCycles>> {
        self.device_precompile_cycles.as_ref()
    }

    /// Live prefix of the checked, tail-padded partition for this port stream.
    pub fn device_keccak_live(&self, partition: KeccakPartition, calls: usize) -> Option<usize> {
        let records = self.device_records.as_ref()?;
        if records.calls.len() + records.resident_bigint != calls {
            return None;
        }
        Some(self.keccak_rows(partition)?.live())
    }

    /// Owned port data for callers that require the ISA representation.
    pub fn port_calls(&self) -> Option<&[PortCycle]> {
        self.device_records
            .as_deref()
            .map(DeviceRecords::decoded)
            .or_else(|| {
                self.bigint_records()
                    .map(|records| records.witness.port_calls())
            })
    }

    /// Builds a device-only family witness directly from compact executor sidecars.
    pub fn from_device_sidecars(
        descriptor: &FamilyDescriptor,
        sidecars: &DeviceSidecars,
        post_words: &[u64],
        resident_bigint: Option<ResidentBigintSource>,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        let cycles = 1_usize << descriptor.log_T();
        let inputs = Arc::new(DeviceRecords::new(
            sidecars.clone(),
            post_words.to_vec(),
            cycles,
        )?);
        let decoded =
            decode_device_sidecars(cycles, descriptor.layout().configuration().m(), &inputs)?;
        let precompile_cycles = Arc::new(PrecompileCycles::from_device_sidecars(
            cycles,
            &inputs.sidecars,
        )?);
        Self::from_decoded_device_sidecars(
            descriptor,
            decoded,
            resident_bigint,
            precompile_cycles,
            inputs,
            None,
        )
    }

    pub(crate) fn from_decoded_device_sidecars(
        descriptor: &FamilyDescriptor,
        decoded: DecodedDeviceSidecars,
        resident_bigint: Option<ResidentBigintSource>,
        precompile_cycles: Arc<PrecompileCycles>,
        inputs: Arc<DeviceRecords>,
        device_exec_id: Option<DeviceExecId>,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        inputs.sidecars.m_ops.validate(descriptor)?;
        if inputs.sidecars.resident_keccak_counts.is_some() && device_exec_id.is_none() {
            return Err(failure("unbound Keccak checkpoints"));
        }
        if inputs.resident_bigint != 0
            && (device_exec_id.is_none()
                || descriptor.bigint_placement().map(|p| p.counts())
                    != Some(&decoded.calls.bigint_counts))
        {
            return Err(failure("unbound resident Xbigint calls"));
        }
        if decoded.straddles.is_none()
            && (device_exec_id.is_none()
                || (!descriptor.has_live_records()
                    && decoded.straddle_counts.iter().any(|&n| n != 0)))
        {
            return Err(failure("unbound resident crossings"));
        }
        let bigint = descriptor.layout().configuration().xbigint();
        if !bigint && !descriptor.has_live_records() {
            return Ok(None);
        }
        let has_straddles = descriptor.straddle_records().iter().any(Option::is_some);
        let (family_res, straddle_res) = rayon::join(
            || {
                Self::place(
                    &decoded.calls,
                    descriptor,
                    inputs
                        .sidecars
                        .resident_keccak_counts
                        .map(|counts| (counts, inputs.sidecars.port_calls.as_slice())),
                )
            },
            || match decoded.straddles {
                Some(events) => has_straddles
                    .then(|| device_straddle_records(descriptor, events, &inputs))
                    .transpose(),
                None => resident_straddle_records(descriptor, &decoded.straddle_counts)
                    .map(|rows| has_straddles.then_some(rows)),
            },
        );
        let family = family_res?;
        let live = descriptor.has_bigint_records() || descriptor.has_integer_records();
        let bigint_source = match resident_bigint {
            Some(resident) if bigint && live => Some(BigintRecordSource::Resident(resident)),
            _ => None,
        };
        let placed_straddles = straddle_res?;
        let mut family = match (bigint, decoded.integer) {
            (true, integer) => Self::with_bigint_source(family, bigint_source, integer),
            (false, Some(integer)) => family
                .or_else(|| has_straddles.then(Self::default))
                .map(|f| f.with_integer_records(integer)),
            (false, None) => family,
        };
        if family.is_none() && (live || has_straddles) {
            family = Some(Self::default());
        }
        if let Some(straddle_rows) = placed_straddles {
            let family = family
                .as_mut()
                .ok_or_else(|| failure("missing straddle family"))?;
            family.straddles = straddle_rows;
        }
        if let Some(family) = family.as_mut() {
            family.device_only = true;
            family.device_exec_id = device_exec_id;
            family.device_precompile_cycles = Some(precompile_cycles);
            family.device_records = Some(inputs);
        }
        Ok(family)
    }

    /// Collects cleared-rectangle scatter jobs so a device backend can render family
    /// rectangles into small staging strips without allocating a full host `BitsRow` table.
    ///
    /// When `descriptor.has_bigint_records()` is set on a device-only or resident
    /// family witness, the caller must supply a [`DeviceBigintClaim`] bound to this
    /// execution's identity and `BigintCounts` proving the device already scattered
    /// Xbigint bands directly into `committed_rows`.
    pub fn band_jobs<'a>(
        &'a self,
        descriptor: &'a FamilyDescriptor,
        bigint_claim: Option<&DeviceBigintClaim>,
    ) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
        let total_rows = committed_row_count(descriptor);
        let shapes = binary_records::shapes(descriptor).map_err(BinaryJoltVerifierError::from)?;
        let (jobs, fallback) =
            self.collect_all_band_jobs(total_rows, descriptor, &shapes, true, bigint_claim)?;
        if !fallback.is_empty() {
            return Err(failure("binary family table fell back out of band jobs"));
        }
        Ok(jobs)
    }

    /// Checks the retained sparse witnesses against the execution that filled
    /// the commitment. No device placement can be reused across arena claims.
    pub fn validate_device_placement(
        &self,
        descriptor: &FamilyDescriptor,
        execution: DeviceExecId,
        bigint_claim: Option<&DeviceBigintClaim>,
    ) -> Result<(), BinaryJoltProverError> {
        if self.device_exec_id != Some(execution) || !self.device_only {
            return Err(failure("sparse placement belongs to a different execution"));
        }
        self.validate_bigint_claim(descriptor, bigint_claim)?;
        if let Some(resident) = self.resident_integer() {
            resident.validate(descriptor)?;
        } else if let Some((placement, records)) = self.integer_placement_and_records(descriptor)? {
            crate::bitz::placement::validate_retained(
                committed_row_count(descriptor),
                placement,
                records,
            )
            .map_err(failure)?;
        }
        for family in descriptor.keccak_ports() {
            let rows = self
                .keccak_rows(family.shape.partition())
                .ok_or_else(|| failure("missing Keccak partition records"))?;
            match rows {
                KeccakRows::Host(records) => {
                    if records.len() as u64 != family.shape.capacity() {
                        return Err(failure("Keccak placement count mismatch"));
                    }
                    keccak_port::validate_records(&family.shape, records).map_err(failure)?;
                }
                KeccakRows::Resident(headers) => {
                    if headers.len() as u64 > family.shape.capacity() {
                        return Err(failure("Keccak replay exceeds placement"));
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_bigint_claim(
        &self,
        descriptor: &FamilyDescriptor,
        bigint_claim: Option<&DeviceBigintClaim>,
    ) -> Result<(), BinaryJoltProverError> {
        if !descriptor.has_bigint_records() {
            return Ok(());
        }
        let placement = descriptor
            .bigint_placement()
            .ok_or_else(|| failure("missing bigint placement"))?;
        let claim = bigint_claim
            .ok_or_else(|| failure("missing device bigint scatter claim for Xbigint placement"))?;
        if claim.counts() != placement.counts()
            || self
                .device_exec_id
                .is_some_and(|expected| claim.exec_id() != expected)
        {
            return Err(failure("device bigint scatter claim mismatch"));
        }
        Ok(())
    }

    pub(crate) fn detach_for_drop(&mut self) -> DetachedFamilyDrop {
        let _ = self.straddle_witness.take();
        let (bigint_rows, bigint_pointers) = match self.bigint.take() {
            Some(BigintRecordSource::Host(records)) => {
                let BigintRecords {
                    rows,
                    pointers,
                    witness,
                } = *records;
                drop(witness);
                (Some(rows), Some(pointers))
            }
            Some(BigintRecordSource::Resident(resident)) => {
                drop(resident);
                (None, None)
            }
            None => (None, None),
        };
        DetachedFamilyDrop {
            binary: std::mem::take(&mut self.binary),
            keccak_port: std::mem::take(&mut self.keccak_port),
            straddles: std::mem::take(&mut self.straddles),
            integer: self.integer.take(),
            bigint_rows,
            bigint_pointers,
        }
    }

    pub(crate) fn with_bigint_source(
        family: Option<Self>,
        bigint: Option<BigintRecordSource>,
        integer: Option<Arc<IntegerRecords>>,
    ) -> Option<Self> {
        if family.is_none() && bigint.is_none() && integer.is_none() {
            return None;
        }
        let mut family = family.unwrap_or_default();
        family.bigint = bigint;
        family.integer = integer;
        Some(family)
    }

    pub fn with_resident_bigint(
        family: Option<Self>,
        resident: ResidentBigintSource,
        integer: Option<Arc<IntegerRecords>>,
    ) -> Self {
        let mut family = family.unwrap_or_default();
        family.bigint = Some(BigintRecordSource::Resident(resident));
        family.integer = integer.or(family.integer);
        family
    }

    pub(crate) fn bigint_records(&self) -> Option<&BigintRecords> {
        match self.bigint_source()? {
            BigintRecordSource::Host(records) => Some(records),
            BigintRecordSource::Resident(_) => None,
        }
    }

    /// Host Xbigint class rows and cycle pointers when the family carries a
    /// host-staged Xbigint record source.
    pub fn host_bigint_rows_and_pointers(&self) -> Option<HostBigintView<'_>> {
        let records = self.bigint_records()?;
        Some(HostBigintView {
            rows: &records.rows,
            pointers: &records.pointers,
            witness: records.witness.as_ref(),
        })
    }

    /// Host integer (`M`) record buckets carried by this family witness, if any.
    pub fn host_integer_records(&self) -> Option<&IntegerRecords> {
        self.integer.as_deref()
    }

    /// Gathers canonical `M` catalog records for `op` directly from the witness
    /// paired with host-staged Xbigint records.
    pub fn gather_host_integer_records(
        &self,
        op: MOpcode,
        out: &mut [Record],
    ) -> Result<(), IntegerWitnessError> {
        let m_records = self
            .integer
            .as_deref()
            .ok_or(IntegerWitnessError::MissingRecords)?;
        let witness = self
            .bigint_records()
            .map(|r| r.witness.as_ref())
            .ok_or(IntegerWitnessError::MissingRecords)?;
        match &witness.trace {
            WitnessTrace::Narrow(narrow) => m_records.gather_records(
                op,
                0,
                &CycleReader::new(witness.view(), &narrow.trace),
                out,
            ),
            WitnessTrace::Wide(wide) => {
                m_records.gather_records(op, 0, &CycleReader::new(witness.view(), &wide.trace), out)
            }
        }
    }

    /// A port key's padded Keccak port records.
    pub(crate) fn keccak_port_records(
        &self,
        partition: KeccakPartition,
    ) -> Option<&[KeccakPortRecord]> {
        self.keccak_rows(partition)?.host().ok()
    }

    pub(crate) fn keccak_rows(&self, partition: KeccakPartition) -> Option<KeccakRows<'_>> {
        Some(match self.keccak_port[partition.index()].as_ref()? {
            KeccakTable::Host(rows) => KeccakRows::Host(rows),
            KeccakTable::Resident(headers) => KeccakRows::Resident(headers),
        })
    }

    pub(crate) fn bigint_source(&self) -> Option<&BigintRecordSource> {
        self.bigint.as_ref()
    }

    /// Drops any device-resident bigint lease synchronously before offloading
    /// pure host witness buffers to a background retirement thread.
    pub(crate) fn detach_resident_bigint(&mut self) {
        if matches!(self.bigint, Some(BigintRecordSource::Resident(_))) {
            self.bigint = None;
        }
    }

    fn retained_witnesses_mut(&mut self) -> impl Iterator<Item = &mut BinaryJoltWitness> {
        let bigint = match &mut self.bigint {
            Some(BigintRecordSource::Host(records)) => Some(Arc::make_mut(&mut records.witness)),
            _ => None,
        };
        let straddle = self.straddle_witness.as_mut().map(Arc::make_mut);
        bigint.into_iter().chain(straddle)
    }

    pub(crate) fn detach_bigint_bits(&mut self) {
        for retained in self.retained_witnesses_mut() {
            let _ = retained.bits.take_backing();
        }
    }

    pub(crate) fn bind_bigint_witness(&mut self, witness: &BinaryJoltWitness) {
        for retained in self.retained_witnesses_mut() {
            retained.layout = witness.layout.clone();
            retained.bits = witness.bits.clone();
            retained.trace = witness.trace.clone();
            retained.id = witness.id.clone();
        }
    }

    pub(crate) fn resident_integer(&self) -> Option<&DeviceMRecords> {
        let ops = &self.device_records.as_ref()?.sidecars.m_ops;
        ops.resident_counts().map(|_| ops)
    }

    pub(crate) fn integer_records(&self) -> Option<&Arc<IntegerRecords>> {
        self.integer.as_ref()
    }

    pub(crate) fn with_integer_records(mut self, records: Arc<IntegerRecords>) -> Self {
        self.integer = Some(records);
        self
    }

    pub fn binary_tables(&self) -> &[BinaryRecordTable] {
        &self.binary
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn binary_tables_mut(&mut self) -> &mut [BinaryRecordTable] {
        &mut self.binary
    }

    pub(crate) fn is_noop_for(&self, descriptor: &FamilyDescriptor) -> bool {
        let no_integer = descriptor.integer_placement().is_none_or(|placement| {
            placement.pointer().is_none()
                && self
                    .integer
                    .as_ref()
                    .is_some_and(|records| records.is_empty())
        });
        no_integer
            && self.bigint_records().is_none()
            && !descriptor.has_bigint_records()
            && descriptor.binary().is_empty()
            && descriptor.keccak_ports().is_empty()
            && self.straddles.iter().all(|records| records.is_empty())
    }

    /// The committed table: the trace sheet `bits`, grown with zero rows to
    /// the placement's `P_C` sheets, with both families' records written by
    /// the owner at the placement's rectangles.
    pub fn committed_rows(
        &self,
        bits: &[BitsRow],
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let placement = descriptor.placement();
        let rows_needed = (1usize << descriptor.log_T()) << placement.log_committed_sheets();
        if bits.len() > rows_needed {
            return Err(failure(
                "the trace sheet is taller than the committed table",
            ));
        }
        let rows = tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed)
            .in_scope(|| copy_zeroed_bits_advised(bits, rows_needed));
        self.write_committed_rows(rows, descriptor, false)
    }

    /// Builds native trace rows (plus any retained M advice) for a resident
    /// bigint admission without scattering host bigint records.
    pub(crate) fn resident_native_trace<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let rows_needed = committed_row_count(descriptor);
        let view = trace.plane_view();
        let rectangles_clear = view.layout() != descriptor.layout() || view.canonical_rows;
        let mut rows = trace.native_rows(descriptor.layout(), rows_needed)?;
        self.write_integer_records(Arc::make_mut(&mut rows), descriptor, rectangles_clear)?;
        Ok(rows)
    }

    pub(crate) fn committed_trace<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let rows_needed = committed_row_count(descriptor);
        let view = trace.plane_view();
        if view.layout() == descriptor.layout() {
            if !view.has_family_columns && self.is_noop_for(descriptor) {
                if let Ok(backing) = view.bits.host() {
                    if backing.len() == rows_needed {
                        return Ok(Arc::clone(backing));
                    }
                }
            }
            let bits = view.host_bits()?;
            if bits.len() > rows_needed {
                return Err(row_count_err(rows_needed, bits.len(), view.cycle_count()));
            }
            let rows = allocate_same_layout_rows(
                bits,
                view.layout(),
                view.cycle_count(),
                view.has_family_columns,
                rows_needed,
            );
            return self.write_committed_rows(rows, descriptor, view.canonical_rows);
        }
        let rows = tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed)
            .in_scope(|| trace.native_rows(descriptor.layout(), rows_needed))?;
        self.write_committed_rows(rows, descriptor, true)
    }

    /// Reuses a uniquely owned witness `BitsRow` slab in place when its row
    /// count already matches the committed table, falling back to allocating
    /// only on sheet growth or shared `Arc` backing.
    pub(crate) fn committed_trace_owned<D: DigitWord>(
        &self,
        trace: TraceRef<'_, D>,
        mut owned: Arc<[BitsRow]>,
        canonical_rows: bool,
        has_family_columns: bool,
        descriptor: &FamilyDescriptor,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        let rows_needed = committed_row_count(descriptor);
        let view = trace.plane_view();
        let native_rows = view.cycle_count() << view.layout().log_sheets();
        if owned.len() < native_rows {
            return Err(row_count_err(native_rows, owned.len(), view.cycle_count()));
        }
        let same_layout = view.layout() == descriptor.layout();
        let rectangles_clear = !same_layout || canonical_rows;
        if same_layout {
            if native_rows > rows_needed {
                return Err(row_count_err(rows_needed, native_rows, view.cycle_count()));
            }
            if !has_family_columns && self.is_noop_for(descriptor) && owned.len() == rows_needed {
                return Ok(owned);
            }
        }
        if owned.len() == rows_needed {
            if let Some(slice) = Arc::get_mut(&mut owned) {
                if same_layout {
                    if has_family_columns {
                        clear_spare_columns(slice, view.layout(), view.cycle_count());
                    }
                } else {
                    trace.recode_in_place(descriptor.layout(), slice, canonical_rows)?;
                }
                return self.write_committed_rows(owned, descriptor, rectangles_clear);
            }
        }
        let rows = if same_layout {
            allocate_same_layout_rows(
                &owned[..native_rows],
                view.layout(),
                view.cycle_count(),
                has_family_columns,
                rows_needed,
            )
        } else {
            let borrowed = trace.with_borrowed_bits(
                &owned,
                native_rows,
                canonical_rows,
                has_family_columns,
            )?;
            tracing::info_span!("mext.witness.committed_rows.allocate", rows_needed)
                .in_scope(|| borrowed.native_rows(descriptor.layout(), rows_needed))?
        };
        drop(owned);
        self.write_committed_rows(rows, descriptor, rectangles_clear)
    }

    fn integer_placement_and_records<'a>(
        &'a self,
        descriptor: &'a FamilyDescriptor,
    ) -> Result<Option<(&'a RecordPlacement, &'a IntegerRecords)>, BinaryJoltProverError> {
        let Some(placement) = descriptor.integer_placement() else {
            return Ok(None);
        };
        let records = self
            .integer
            .as_deref()
            .ok_or_else(|| failure("missing BitZ records"))?;
        if placement.pointer().is_some() {
            Ok(Some((placement, records)))
        } else if !records.is_empty() {
            Err(failure("undeclared BitZ records"))
        } else {
            Ok(None)
        }
    }

    fn write_integer_records(
        &self,
        values: &mut [BitsRow],
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<(), BinaryJoltProverError> {
        let Some((placement, records)) = self.integer_placement_and_records(descriptor)? else {
            return Ok(());
        };
        if rectangles_clear {
            crate::bitz::placement::write_retained_cleared(values, placement, records)
        } else {
            crate::bitz::placement::write_retained(values, placement, records)
        }
        .map_err(failure)
    }

    fn prepare_binary_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
        shapes: &[BinaryRecordShape],
        rectangles_clear: bool,
    ) -> Result<(Vec<BandJob<'a>>, Vec<usize>), BinaryJoltProverError> {
        let mut jobs = Vec::new();
        let mut fallback = Vec::new();
        for (idx, ((family, table), shape)) in descriptor
            .binary()
            .iter()
            .zip(&self.binary)
            .zip(shapes)
            .enumerate()
        {
            if !table
                .collect_jobs(
                    total_rows,
                    shape,
                    &family.rects,
                    rectangles_clear,
                    &mut jobs,
                )
                .map_err(failure)?
            {
                fallback.push(idx);
            }
        }
        Ok((jobs, fallback))
    }

    /// Scatters family records into a preallocated base `BitsRow` table produced by
    /// [`prepare_base_rows`].
    pub(crate) fn write_committed_rows_traced(
        &self,
        rows: Arc<[BitsRow]>,
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let _span = tracing::info_span!("mext.witness.committed_rows").entered();
        self.write_committed_rows(rows, descriptor, rectangles_clear)
    }

    fn collect_all_band_jobs<'a>(
        &'a self,
        total_rows: usize,
        descriptor: &'a FamilyDescriptor,
        shapes: &[BinaryRecordShape],
        rectangles_clear: bool,
        bigint_claim: Option<&DeviceBigintClaim>,
    ) -> Result<(Vec<BandJob<'a>>, Vec<usize>), BinaryJoltProverError> {
        let (mut bitz_res, mut bigint_res, mut keccak_res, mut straddle_res) = (
            Ok(Vec::new()),
            Ok(Vec::new()),
            Ok(Vec::new()),
            Ok(Vec::new()),
        );
        // Keep binary job prep on the calling thread so mext.binary.write keeps its parent span.
        let binary_res = rayon::in_place_scope(|scope| {
            if rectangles_clear {
                scope.spawn(|_| {
                    bitz_res = collect_band_jobs(|jobs| {
                        if let Some((placement, records)) =
                            self.integer_placement_and_records(descriptor)?
                        {
                            crate::bitz::placement::collect_retained_cleared_jobs(
                                total_rows, placement, records, jobs,
                            )
                            .map_err(failure)?;
                        }
                        Ok(())
                    });
                });
            }
            scope.spawn(|_| {
                bigint_res = collect_band_jobs(|jobs| match self.bigint_source() {
                    Some(BigintRecordSource::Host(records)) => {
                        let placement = descriptor
                            .bigint_placement()
                            .ok_or_else(|| failure("missing bigint placement"))?;
                        crate::prover::bigint::collect_jobs(total_rows, placement, records, jobs)
                    }
                    Some(BigintRecordSource::Resident(_)) | None => {
                        self.validate_bigint_claim(descriptor, bigint_claim)
                    }
                });
            });
            scope.spawn(|_| {
                keccak_res = collect_band_jobs(|jobs| {
                    for family in descriptor.keccak_ports() {
                        let records = self
                            .keccak_port_records(family.shape.partition())
                            .ok_or_else(|| failure("missing Keccak partition records"))?;
                        keccak_port::collect_jobs(
                            total_rows,
                            &family.shape,
                            &family.rects,
                            records,
                            jobs,
                        )
                        .map_err(failure)?;
                    }
                    Ok(())
                });
            });
            scope.spawn(|_| {
                if self.straddles.iter().any(|records| !records.is_empty()) {
                    straddle_res = collect_band_jobs(|jobs| {
                        write_straddle_records(total_rows, descriptor, &self.straddles, jobs)
                    });
                }
            });
            self.prepare_binary_jobs(total_rows, descriptor, shapes, rectangles_clear)
        });
        let mut jobs = bitz_res?;
        jobs.extend(bigint_res?);
        let (binary_jobs, binary_fallback) = binary_res?;
        jobs.extend(binary_jobs);
        jobs.extend(keccak_res?);
        jobs.extend(straddle_res?);
        Ok((jobs, binary_fallback))
    }

    fn write_committed_rows(
        &self,
        mut rows: Arc<[BitsRow]>,
        descriptor: &FamilyDescriptor,
        rectangles_clear: bool,
    ) -> Result<Arc<[BitsRow]>, BinaryJoltProverError> {
        let values = Arc::make_mut(&mut rows);
        let total_rows = values.len();
        if !rectangles_clear {
            self.write_integer_records(values, descriptor, false)?;
        }
        let prepare = tracing::info_span!("mext.witness.committed_rows.prepare").entered();
        let shapes = binary_records::shapes(descriptor).map_err(BinaryJoltVerifierError::from)?;
        let (jobs, binary_fallback) =
            self.collect_all_band_jobs(total_rows, descriptor, &shapes, rectangles_clear, None)?;
        drop(prepare);

        execute_band_jobs(values, &jobs)?;
        for idx in binary_fallback {
            if let (Some(family), Some(table), Some(shape)) = (
                descriptor.binary().get(idx),
                self.binary.get(idx),
                shapes.get(idx),
            ) {
                table.write(values, shape, &family.rects).map_err(failure)?;
            }
        }
        let _share = tracing::info_span!("mext.witness.committed_rows.share").entered();
        Ok(rows)
    }
}

fn collect_band_jobs<'a>(
    fill: impl FnOnce(&mut Vec<BandJob<'a>>) -> Result<(), BinaryJoltProverError>,
) -> Result<Vec<BandJob<'a>>, BinaryJoltProverError> {
    let mut jobs = Vec::new();
    fill(&mut jobs)?;
    Ok(jobs)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "fixture construction must succeed")]
mod tests {
    use super::*;
    use crate::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_arith::{Addon, Configuration};
    use binary_jolt_verifier::{program::ProgramMode, whir::WhirBits};

    // keep: (b) detaching family bits releases straddle_witness so owned admission reuses the BitsRow slab in place
    #[test]
    fn detach_and_rebind_releases_straddle_witness_bits() {
        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        let words = vec![0x0010_0093, 0x0000_006f];
        let (_, _, mut witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::CountingLoop,
            8,
            words,
            1,
            ProgramMode::Public,
            configuration,
        );
        let fresh: Arc<[BitsRow]> = witness.bits().to_vec().into();
        witness.bits.restore(fresh, true, false);
        assert_eq!(Arc::strong_count(witness.bits()), 1);

        let mut family = FamilyWitness {
            binary: Vec::new(),
            keccak_port: [None, None],
            straddles: Default::default(),
            straddle_witness: Some(Arc::new(witness.clone())),
            integer: None,
            bigint: None,
            ..FamilyWitness::default()
        };
        assert_eq!(Arc::strong_count(witness.bits()), 2);

        family.detach_bigint_bits();
        assert_eq!(Arc::strong_count(witness.bits()), 1);

        let replacement: Arc<[BitsRow]> = witness.bits().to_vec().into();
        witness.bits.restore(Arc::clone(&replacement), true, true);
        witness.id = witness.id.renewed();
        family.bind_bigint_witness(&witness);
        let rebound = family.straddle_witness.as_deref().unwrap();
        assert!(Arc::ptr_eq(rebound.bits(), &replacement));
        assert!(rebound.id.same(&witness.id));
    }
}
