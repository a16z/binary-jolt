//! Harness wrapper invoking the existing production `memory.read` device schedule
//! (`Batch` + `AddressLayout` + `RegistersRead` + `FoldedCycle` + `FoldedOutput`)
//! on identical inputs for RTX 5090 parity and side-by-side timing against the
//! Phase P2 batch engine.

use std::ops::RangeInclusive;

use binary_jolt_transcript::schedule::{EndState, Run, Schedule, Values};
use jolt_field::F128;

use super::memory_read::RamOutputInputs;
use crate::device::schedule::ram::address::{AddressLayout, AddressTables};
use crate::device::schedule::ram::batch::{Batch, BoundMember, LocalStep, Member as BatchMember};
use crate::device::schedule::ram::cycle::{chunk_fields, cycle_member, CycleTables};
use crate::device::schedule::ram::output::{output_member, OutputTables};
use crate::device::schedule::ram::{
    self, FoldedCycle, FoldedOutput, RamInitial, RamPlan, RamRanges, RamStep, RamTrace,
    SCRATCH_FIELDS,
};
use crate::device::schedule::registers::{
    read_constants, read_equality, Member as RegisterMember, MemberPlan, ReadSizes, ReadTables,
    RegistersRead,
};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};
use crate::GpuError;
use binary_jolt_transcript::schedule::Failure;

/// Reserves an uninitialized device scratch table in `ctx` for spike harness benchmarks.
pub fn reserve_bank(
    ctx: &ProofContext,
    id: TableId<F128>,
    len: usize,
) -> Result<DeviceTable<F128>, GpuError> {
    ctx.reserve(id, len)
}

/// Uploads a byte slice into a 16-byte aligned `DeviceTable<F128>` in `ctx`.
pub fn upload_bytes(
    ctx: &ProofContext,
    id: TableId<F128>,
    bytes: &[u8],
) -> Result<DeviceTable<F128>, GpuError> {
    let table = ctx.reserve(id, bytes.len().div_ceil(16).max(1))?;
    if !bytes.is_empty() {
        ctx.stage_table(&table, bytes)?;
    }
    Ok(table)
}

fn shape_err() -> ScheduleError {
    ScheduleError::Op {
        op_index: 0,
        kind: Failure::TableShape,
    }
}

/// Arena layout for the existing production `memory.read` device schedule.
#[derive(Debug)]
pub struct ExistingMemoryReadShape {
    batch: Batch,
    registers: MemberPlan,
    reg_a: [TableId<F128>; 2],
    reg_b: [TableId<F128>; 2],
    reg_sizes: ReadSizes,
    reg_constants: TableId<F128>,
    reg_eq: TableId<F128>,
    reg_checkpoints: TableId<F128>,
    reg_scratch: TableId<F128>,
    address: AddressLayout,
    cycle: RamPlan,
    cycle_a: [TableId<F128>; 2],
    cycle_b: [TableId<F128>; 2],
    cycle_banks: [usize; 2],
    cycle_point: TableId<F128>,
    cycle_eq: TableId<F128>,
    cycle_scratch: TableId<F128>,
    cycle_weights: TableId<F128>,
    cycle_chunks: TableId<F128>,
    output: Option<ExistingOutputShape>,
    gamma: TableId<F128>,
    log_t: usize,
    ram_bits: usize,
}

#[derive(Debug)]
struct ExistingOutputShape {
    plan: RamPlan,
    a: [TableId<F128>; 2],
    b: [TableId<F128>; 2],
    banks: [usize; 2],
    point: TableId<F128>,
    eq: TableId<F128>,
    scratch: TableId<F128>,
    weights: TableId<F128>,
}

/// Device-resident inputs for [`run_existing_memory_read`].
pub struct ExistingMemoryReadInputs<'a> {
    pub reg_operands: &'a DeviceTable<F128>,
    pub reg_inc: &'a DeviceTable<F128>,
    pub reg_coeffs: [F128; 3],
    pub reg_initial: &'a [F128],
    pub ram_trace: &'a RamTrace,
    pub ram_inc: &'a DeviceTable<F128>,
    pub ram_initial: &'a RamInitial,
    pub ram_lift: &'a DeviceTable<F128>,
    pub ram_ranges: &'a RamRanges,
    pub ram_gamma: F128,
    pub r_cycle: &'a [F128],
    pub output: Option<RamOutputInputs<'a>>,
}

impl ExistingMemoryReadShape {
    /// Declares all arena regions needed by the existing `memory.read` device schedule.
    pub fn declare(
        shape: &mut Shape,
        schedule: Schedule,
        log_t: usize,
        reg_bits: usize,
        ram_bits: usize,
        has_output: bool,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        let mut members = vec![
            BatchMember {
                offset: ram_bits - reg_bits,
                degrees: [vec![2u8; reg_bits], vec![3u8; log_t]].concat(),
                outputs: 4,
            },
            BatchMember {
                offset: 0,
                degrees: [vec![2u8; ram_bits], vec![3u8; log_t]].concat(),
                outputs: 2,
            },
        ];
        if has_output {
            members.push(BatchMember {
                offset: 0,
                degrees: vec![3u8; ram_bits],
                outputs: 1,
            });
        }
        let batch = Batch::declare(shape, schedule, members, live.clone())?;
        let registers = MemberPlan::for_batch(RegisterMember::Read, log_t, reg_bits)?;
        let reg_sizes = ReadSizes::new(log_t, reg_bits);
        let reg_a = [
            shape.table(reg_sizes.a, live.clone())?,
            shape.table(reg_sizes.a, live.clone())?,
        ];
        let reg_b = [
            shape.table(reg_sizes.b, live.clone())?,
            shape.table(reg_sizes.b, live.clone())?,
        ];
        let reg_constants = shape.table(reg_sizes.constants, live.clone())?;
        let reg_eq = shape.table(reg_sizes.eq, live.clone())?;
        let reg_checkpoints = shape.table(reg_sizes.checkpoints, live.clone())?;
        let reg_scratch = shape.table(reg_sizes.scratch, live.clone())?;

        let address = AddressLayout::declare(shape, log_t, ram_bits, live.clone())?;
        let cycle = RamPlan::for_batch(cycle_member(ram_bits, log_t))?;
        let cycle_banks = ram::bank_fields(log_t).ok_or_else(shape_err)?;
        let cycle_a = [
            shape.table(cycle_banks[0], live.clone())?,
            shape.table(cycle_banks[0], live.clone())?,
        ];
        let cycle_b = [
            shape.table(cycle_banks[1], live.clone())?,
            shape.table(cycle_banks[1], live.clone())?,
        ];
        let cycle_point = shape.table(log_t, live.clone())?;
        let cycle_eq = shape.table(ram::suffix_fields(log_t)?, live.clone())?;
        let cycle_scratch = shape.table(SCRATCH_FIELDS, live.clone())?;
        let cycle_weights = shape.table(ram::point_fields(ram_bits), live.clone())?;
        let cycle_chunks = shape.table(chunk_fields(log_t).ok_or_else(shape_err)?, live.clone())?;

        let output = if has_output {
            let plan = RamPlan::for_batch(output_member(ram_bits))?;
            let banks = ram::bank_fields(ram_bits).ok_or_else(shape_err)?;
            Some(ExistingOutputShape {
                plan,
                a: [
                    shape.table(banks[0], live.clone())?,
                    shape.table(banks[0], live.clone())?,
                ],
                b: [
                    shape.table(banks[1], live.clone())?,
                    shape.table(banks[1], live.clone())?,
                ],
                banks,
                point: shape.table(ram_bits, live.clone())?,
                eq: shape.table(ram::suffix_fields(ram_bits)?, live.clone())?,
                scratch: shape.table(SCRATCH_FIELDS, live.clone())?,
                weights: shape.table(ram::point_fields(ram_bits), live.clone())?,
            })
        } else {
            None
        };
        let gamma = shape.table(1, live)?;
        Ok(Self {
            batch,
            registers,
            reg_a,
            reg_b,
            reg_sizes,
            reg_constants,
            reg_eq,
            reg_checkpoints,
            reg_scratch,
            address,
            cycle,
            cycle_a,
            cycle_b,
            cycle_banks,
            cycle_point,
            cycle_eq,
            cycle_scratch,
            cycle_weights,
            cycle_chunks,
            output,
            gamma,
            log_t,
            ram_bits,
        })
    }
}

/// Runs the existing production `memory.read` device schedule on `inputs`.
pub fn run_existing_memory_read(
    ctx: &ProofContext,
    shape: &ExistingMemoryReadShape,
    start: &EndState,
    values: &Values,
    inputs: &ExistingMemoryReadInputs<'_>,
) -> Result<Run, ScheduleError> {
    let claim = shape.batch.schedule().batch_claim().ok_or_else(shape_err)?;
    let ram_claim = *values
        .read(claim.inputs)
        .map_err(|kind| ScheduleError::Op { op_index: 0, kind })?
        .get(1)
        .ok_or_else(shape_err)?;

    let reg_a = [
        ctx.reserve(shape.reg_a[0], shape.reg_sizes.a)?,
        ctx.reserve(shape.reg_a[1], shape.reg_sizes.a)?,
    ];
    let reg_b = [
        ctx.reserve(shape.reg_b[0], shape.reg_sizes.b)?,
        ctx.reserve(shape.reg_b[1], shape.reg_sizes.b)?,
    ];
    let reg_constants = DeviceTable::from_host(
        ctx,
        shape.reg_constants,
        &read_constants(inputs.reg_coeffs, inputs.reg_initial, inputs.r_cycle),
    )?;
    let reg_eq = DeviceTable::from_host(ctx, shape.reg_eq, &read_equality(inputs.r_cycle))?;
    let reg_checkpoints = ctx.reserve(shape.reg_checkpoints, shape.reg_sizes.checkpoints)?;
    let reg_scratch = ctx.reserve(shape.reg_scratch, shape.reg_sizes.scratch)?;
    let reg_member: BoundMember<'_> = RegistersRead::new(
        &shape.registers,
        ReadTables {
            operands: inputs.reg_operands,
            inc: inputs.reg_inc,
            constants: &reg_constants,
            eq: &reg_eq,
            checkpoints: &reg_checkpoints,
            scratch: &reg_scratch,
            a: reg_a.each_ref(),
            b: reg_b.each_ref(),
        },
    )?
    .into();

    let gamma = DeviceTable::from_host(ctx, shape.gamma, &[inputs.ram_gamma])?;
    let address = shape.address.prepare(
        ctx,
        inputs.r_cycle,
        AddressTables {
            expanded: None,
            trace: inputs.ram_trace,
            initial: inputs.ram_initial,
            ranges: inputs.ram_ranges,
            gamma: &gamma,
            lift: inputs.ram_lift,
            inc: inputs.ram_inc,
            ports: None,
            compact_weights: None,
        },
    )?;

    let (cycle_eq_host, cycle_windows) = ram::suffix_equality(inputs.r_cycle);
    let cycle_a = [
        ctx.reserve(shape.cycle_a[0], shape.cycle_banks[0])?,
        ctx.reserve(shape.cycle_a[1], shape.cycle_banks[0])?,
    ];
    let cycle_b = [
        ctx.reserve(shape.cycle_b[0], shape.cycle_banks[1])?,
        ctx.reserve(shape.cycle_b[1], shape.cycle_banks[1])?,
    ];
    let cycle_point = DeviceTable::from_host(ctx, shape.cycle_point, inputs.r_cycle)?;
    let cycle_eq = DeviceTable::from_host(ctx, shape.cycle_eq, &cycle_eq_host)?;
    let cycle_scratch = ctx.reserve(shape.cycle_scratch, SCRATCH_FIELDS)?;
    let cycle_weights = ctx.reserve(shape.cycle_weights, ram::point_fields(shape.ram_bits))?;
    let cycle_chunks = ctx.reserve(
        shape.cycle_chunks,
        chunk_fields(shape.log_t).ok_or_else(shape_err)?,
    )?;
    let ram_cycle = FoldedCycle::new(
        &shape.cycle,
        CycleTables {
            a: cycle_a.each_ref(),
            b: cycle_b.each_ref(),
            r_cycle: &cycle_point,
            eq: &cycle_eq,
            scratch: &cycle_scratch,
            trace: inputs.ram_trace,
            inc: inputs.ram_inc,
            initial: inputs.ram_initial,
            lift: inputs.ram_lift,
            ranges: inputs.ram_ranges,
            gamma: &gamma,
            table: &cycle_weights,
            chunks: &cycle_chunks,
        },
        cycle_windows,
    )?;

    let ram_bits = shape.ram_bits;
    let log_t = shape.log_t;
    let draws: Vec<usize> = (1..=ram_bits).collect();
    let ram_member = BoundMember {
        inputs: address
            .inputs()
            .chain(ram_cycle.batch_inputs().iter().copied())
            .collect(),
        emit: Box::new(|projection, step| {
            let local = match step {
                LocalStep::Round(round) if round < ram_bits => {
                    return address.enqueue(projection, round, &draws, ram_claim);
                }
                LocalStep::Round(round) => RamStep::Round {
                    round: round - ram_bits,
                    bind: (round > ram_bits).then_some(round),
                },
                LocalStep::Outputs { first, len } => RamStep::Terminal {
                    first,
                    len,
                    slot: 0,
                    bind: ram_bits + log_t,
                },
            };
            ram_cycle.emit_batch(projection, local)
        }),
    };

    let out_storage = match (&shape.output, &inputs.output) {
        (Some(out_shape), Some(out_in)) => {
            let (out_eq_host, out_windows) = ram::suffix_equality(out_in.tau);
            let out_a = [
                ctx.reserve(out_shape.a[0], out_shape.banks[0])?,
                ctx.reserve(out_shape.a[1], out_shape.banks[0])?,
            ];
            let out_b = [
                ctx.reserve(out_shape.b[0], out_shape.banks[1])?,
                ctx.reserve(out_shape.b[1], out_shape.banks[1])?,
            ];
            let out_point = DeviceTable::from_host(ctx, out_shape.point, out_in.tau)?;
            let out_eq = DeviceTable::from_host(ctx, out_shape.eq, &out_eq_host)?;
            let out_scratch = ctx.reserve(out_shape.scratch, SCRATCH_FIELDS)?;
            let out_weights = ctx.reserve(out_shape.weights, ram::point_fields(ram_bits))?;
            Some((
                out_shape,
                out_in,
                out_a,
                out_b,
                out_point,
                out_eq,
                out_scratch,
                out_weights,
                out_windows,
            ))
        }
        (None, None) => None,
        _ => return Err(shape_err()),
    };

    let folded_output = out_storage
        .as_ref()
        .map(
            |(out_shape, out_in, a, b, point, eq, scratch, weights, windows)| {
                FoldedOutput::new(
                    &out_shape.plan,
                    OutputTables {
                        a: a.each_ref(),
                        b: b.each_ref(),
                        tau: point,
                        eq,
                        scratch,
                        words: out_in.final_words,
                        io: out_in.io,
                        lift: inputs.ram_lift,
                        table: weights,
                        window: out_in.window.clone(),
                    },
                    windows.clone(),
                )
            },
        )
        .transpose()?;

    let mut members = vec![reg_member, ram_member];
    if let Some(output) = folded_output.as_ref() {
        members.push(BoundMember {
            inputs: output.batch_inputs().to_vec(),
            emit: Box::new(move |projection, step| {
                output.emit_batch(
                    projection,
                    match step {
                        LocalStep::Round(round) => RamStep::Round {
                            round,
                            bind: (round != 0).then_some(round),
                        },
                        LocalStep::Outputs { first, len } => RamStep::Terminal {
                            first,
                            len,
                            slot: 0,
                            bind: ram_bits,
                        },
                    },
                )
            }),
        });
    }

    shape.batch.run(ctx, start, values, &members)
}
