use std::ffi::c_void;

use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{Bytecode, Codec, Variant};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::claims::bytecode_read::BytecodeConsumer;
use binary_jolt_verifier::public::bytecode::HaltSuccessor;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadAddress, BytecodeReadAddressChallenges,
};
use jolt_field::F128;

use super::super::ScheduleError;
use super::{Geometry, SCRATCH_FIELDS};
#[cfg(not(feature = "cuda"))]
use crate::device::ffi::ERROR_NO_DEVICE;
use crate::device::ffi::{Handle, Status};

const VARIANTS: usize = 64;
const REGISTERS: usize = 32;
const LUT_FIELDS: usize = 4 * 64 + 2 * VARIANTS + 4 * REGISTERS + 3;
const _: () = assert!(LUT_FIELDS + 3 * 40 <= SCRATCH_FIELDS);

#[derive(Debug)]
pub(super) struct CompactPublic {
    pub(super) lut: Vec<F128>,
    decode: Decode,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Decode {
    base: u64,
    odd_start: u64,
    access: u64,
    halt: [u64; 3],
    upper: [u32; 2],
    pc_high: u32,
    stride: u32,
    registers: [u32; 3],
    imm: u32,
    pc_imm: u32,
    exit: u32,
    pair: u32,
    reserved: u32,
}

impl CompactPublic {
    pub(super) fn build(
        bytecode: &Bytecode,
        relation: &BytecodeReadAddress<F128>,
        challenges: &BytecodeReadAddressChallenges<F128>,
    ) -> Result<Self, ScheduleError> {
        let shape = || ScheduleError::at(0, Failure::TableShape);
        let weights = relation.public_weights(challenges).map_err(|_| shape())?;
        let config = bytecode.configuration();
        let parts = weights.numerical_parts();
        let lanes = LaneLayout::new(config);
        if weights.configuration() != config
            || lanes.variant.end >= VARIANTS
            || parts.registers.iter().any(|table| table.len() < REGISTERS)
        {
            return Err(shape());
        }
        let grid = bytecode.grid();
        let codec = Codec::for_configuration(config, bytecode.lowest_address(), grid.pc_base());
        let (lo, hi) = codec.upper_words();
        let consumers = challenges.consumers();
        let coefficient = |claim| {
            consumers
                .iter()
                .find_map(|&(c, weight)| (c == claim).then_some(weight))
                .unwrap_or(F128::from_raw(0))
        };
        let mut halt = relation.halt().map_or([0; 3], HaltSuccessor::recipe);
        if let Some(panic) = relation.halt() {
            let lane = config
                .selector(HaltSuccessor::variant(panic))
                .ok_or_else(shape)?;
            halt[0] = 1 << lane;
        }
        let mut access = 0;
        let mut kinds = [[F128::from_raw(0); VARIANTS]; 2];
        for (lane, variant) in config.variants().enumerate() {
            let [router, store] = *parts.variants.get(variant.index()).ok_or_else(shape)?;
            kinds[0][lane] = if variant == Variant::ADVICE {
                router + coefficient(BytecodeConsumer::Advice)
            } else {
                router
            };
            kinds[1][lane] = store;
            if variant.line_for(config).access.is_some() {
                access |= 1u64 << lane;
            }
        }
        let points = relation.public_points();
        let mut lut = Vec::with_capacity(LUT_FIELDS + 3 * points.r_3.len());
        for weights in parts.word_weights {
            lut.extend_from_slice(weights);
        }
        lut.extend_from_slice(kinds.as_flattened());
        for table in parts.registers {
            lut.extend_from_slice(&table[..REGISTERS]);
        }
        lut.extend([
            parts.scalars[0],
            coefficient(BytecodeConsumer::Exit),
            coefficient(BytecodeConsumer::Pair),
        ]);
        for point in [&points.r_3, &points.r_4, &points.r_5] {
            lut.extend_from_slice(point);
        }
        Ok(Self {
            lut,
            decode: Decode {
                base: grid.pc_base(),
                odd_start: if grid.in_odd_tail(grid.extent()) {
                    grid.extent()
                } else {
                    bytecode.rows().len() as u64
                },
                access,
                halt,
                upper: [lo, hi],
                pc_high: codec.pc_plus_imm_high_words()[0],
                stride: grid.log_stride(),
                registers: [lanes.rs1.start, lanes.rs2.start, lanes.rd.start].map(|i| i as u32),
                imm: lanes.imm_low.start as u32,
                pc_imm: lanes.pc_plus_imm_low.start as u32,
                exit: lanes.exit.start as u32,
                pair: lanes.pair.start as u32,
                reserved: 0,
            },
        })
    }

    pub(super) fn args(
        &self,
        packed: *const c_void,
        lut: *const c_void,
        output: *const c_void,
        eq: *const c_void,
        weights: *const c_void,
        geometry: Geometry,
    ) -> PublicArgs {
        PublicArgs {
            packed,
            lut,
            output,
            eq,
            weights,
            rows: geometry.rows() as u64,
            lo_bits: geometry.lo_bits() as u32,
            log_t: geometry.log_t() as u32,
            decode: self.decode,
        }
    }
}

#[repr(C)]
pub(crate) struct PublicArgs {
    packed: *const c_void,
    lut: *const c_void,
    output: *const c_void,
    eq: *const c_void,
    weights: *const c_void,
    rows: u64,
    lo_bits: u32,
    log_t: u32,
    decode: Decode,
}

const _: () = assert!(size_of::<PublicArgs>() == 152);

#[cfg(feature = "cuda")]
pub(super) unsafe fn launch_public(args: &PublicArgs, stream: Handle) -> Status {
    extern "C" {
        fn bjg_bytecode_public(args: *const PublicArgs, stream: Handle) -> Status;
    }
    crate::device::telemetry::called("bjg_bytecode_public");
    // SAFETY: the caller leases the input bank and public destination through the graph.
    unsafe { bjg_bytecode_public(args, stream) }
}

#[cfg(not(feature = "cuda"))]
pub(super) unsafe fn launch_public(_: &PublicArgs, _: Handle) -> Status {
    ERROR_NO_DEVICE
}
