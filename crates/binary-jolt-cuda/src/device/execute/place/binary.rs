use std::mem::size_of_val;

use binary_jolt_arith::family::capacity::ranges;
use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_prover::family::FamilyWitness;
use binary_jolt_verifier::stages::link::binary::{shapes, BinaryRecordShape};
use binary_jolt_verifier::statement::{BinaryFamily, FamilyDescriptor};
use rayon::prelude::*;

use super::{narrow, pod_bytes, ExecError, ExecSidecarArena, Field, Handle, Rule, Tile, INVALID};
use crate::device::ffi::bjg_exec_binary;

#[repr(C)]
struct Binary {
    records: Handle,
    rules: Handle,
    rows: Handle,
    fault: Handle,
    height: u32,
    rule_count: u32,
    first: u32,
    count: u32,
}

const _: () = assert!(size_of::<Binary>() == 48);

fn tile_rules(
    shape: &BinaryRecordShape,
    tile: usize,
    span: &RecordSpan,
    dest: &mut Tile<'_>,
) -> Result<(), ExecError> {
    let width = 1usize << span.log_width;
    let mut local = 0;
    while local < width {
        let Some((group, column)) = shape.physical_source(tile, local) else {
            local += 1;
            continue;
        };
        let Some(mut r) = dest.intersect(span, Field::Advice, 0)? else {
            return Err(INVALID);
        };
        r.local = narrow(local as u64)?;
        let room = match group {
            0 if column < 64 => {
                r.shift = column as u32;
                64 - column
            }
            1 => {
                let pointer = shape.pointer();
                // The natural group's stride rounds up to a power of two.
                // Only the packed digit prefix has a logical pointer source.
                if column >= pointer.chunks().last().ok_or(INVALID)?.columns.end
                    && column < pointer.aux_columns()
                {
                    local += 1;
                    continue;
                }
                let digit = pointer
                    .chunks()
                    .iter()
                    .find(|c| c.columns.contains(&column))
                    .ok_or(INVALID)?;
                r.field = Field::Cycle;
                r.shift = digit.bits.start as u32;
                r.mask = 1u32.checked_shl(digit.bits.len() as u32).ok_or(INVALID)? - 1;
                r.lo = narrow((column - digit.columns.start + pointer.first_digit()) as u64)?;
                digit.columns.end - column
            }
            _ => return Err(INVALID),
        };
        let count = 1
            + (1..room.min(width - local))
                .take_while(|&n| {
                    shape.physical_source(tile, local + n) == Some((group, column + n))
                })
                .count();
        r.hi = r.lo + narrow(count as u64)?;
        dest.rules.push(r);
        local += count;
    }
    Ok(())
}

pub(super) fn rules(
    family: &BinaryFamily,
    shape: &BinaryRecordShape,
    rows: usize,
) -> Result<(u64, Vec<Rule>), ExecError> {
    let capacity = shape
        .physical_capacity(&family.rects)
        .map_err(|_| INVALID)?;
    if capacity == 0 {
        return Err(INVALID);
    }
    let mut rules = Vec::<Rule>::new();
    let mut dest = Tile {
        rules: &mut rules,
        local: 0,
        ranks: 0..capacity,
        rows: rows as u64,
    };
    let groups = family.rects.chunks_exact(capacity.count_ones() as usize);
    for (tile, (rects, width)) in groups.zip(shape.physical_group_widths()).enumerate() {
        if !width.is_power_of_two() {
            return Err(INVALID);
        }
        for (&rect, (first, log_records)) in rects.iter().zip(ranges(capacity)) {
            let span = RecordSpan {
                rect,
                first,
                log_records,
                offset: 0,
                log_width: width.ilog2(),
            };
            tile_rules(shape, tile, &span, &mut dest)?;
        }
    }
    Ok((capacity, rules))
}

impl ExecSidecarArena {
    pub(super) fn place_binary(
        &self,
        descriptor: &FamilyDescriptor,
        witness: &FamilyWitness,
        offset: u64,
        rows: usize,
    ) -> Result<(), ExecError> {
        let shapes = shapes(descriptor).map_err(|_| INVALID)?;
        let tables = witness.binary_tables();
        if shapes.len() != tables.len() || shapes.len() != descriptor.binary().len() {
            return Err(INVALID);
        }
        for ((family, shape), table) in descriptor.binary().iter().zip(&shapes).zip(tables) {
            table.check(shape).map_err(|_| INVALID)?;
            let (capacity, rules) = rules(family, shape, rows)?;
            // The proof's class-ordered table already supplies the missing
            // product word and cycle. Never expand its indicator columns on CPU.
            let ctx = &self.scratch.ctx;
            let record_offset = (8 + size_of_val(rules.as_slice())).next_multiple_of(8);
            let batch = (self.scratch.len() * 8).saturating_sub(record_offset) / 16;
            if batch == 0 {
                return Err(INVALID);
            }
            ctx.zero_bytes_at(&self.scratch, 0, 8)?;
            ctx.write_host_bytes_at(&self.scratch, 8, pod_bytes(&rules))?;
            let ptr = self.scratch.device_mut();
            for first in (0..capacity as usize).step_by(batch) {
                let end = (first + batch).min(capacity as usize);
                let records = (first..end)
                    .into_par_iter()
                    .map(|rank| {
                        let word = table.word(rank).map_err(|_| INVALID)?;
                        let cycle = table.cycle(rank, shape).map_err(|_| INVALID)?;
                        Ok::<_, ExecError>([word, cycle as u64])
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ctx.write_host_bytes_at(&self.scratch, record_offset, pod_bytes(&records))?;
                let args = Binary {
                    records: ptr.wrapping_byte_add(record_offset),
                    rules: ptr.wrapping_byte_add(8),
                    rows: ctx.device().arena.wrapping_byte_add(offset as usize),
                    fault: ptr,
                    height: narrow(rows as u64)?,
                    rule_count: narrow(rules.len() as u64)?,
                    first: narrow(first as u64)?,
                    count: narrow(records.len() as u64)?,
                };
                ctx.launch_leases(
                    "bjg_exec_binary",
                    std::iter::once(&self.scratch.lease),
                    |stream| {
                        // SAFETY: a checked rule covers only cells of the claimed rows.
                        // The two inputs are disjoint and held by the scratch lease.
                        unsafe { bjg_exec_binary((&raw const args).cast(), stream) }
                    },
                )?;
                self.check_placement(ptr)?;
            }
        }
        Ok(())
    }
}
