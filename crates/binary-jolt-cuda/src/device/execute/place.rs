mod binary;
mod keccak;

use std::mem::{size_of, size_of_val};
use std::ops::Range;
use std::ptr;

use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::family::pointer::packed::RecordSpan;
use binary_jolt_arith::integer::{MOpcode, UpperCells};
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_prover::family::FamilyWitness;
use binary_jolt_verifier::statement::FamilyDescriptor;

use super::{pod_bytes, whir, ExecError, ExecSidecarArena, Upload};
use crate::device::execute::history::History;
use crate::device::ffi::{bjg_exec_place, Handle};
use crate::device::DeviceTable;

const M: usize = MOpcode::ALL.len();
const CLASSES: usize = M + RecordType::STRADDLE_CLASSES;
const INVALID: ExecError = ExecError::Geometry("executor family placement");

#[repr(u32)]
#[derive(Clone, Copy)]
enum Field {
    Cycle,
    Base,
    Delta,
    Advice,
    Interleaved,
    Checkpoint,
    Increment,
    Flags,
    Second,
    Third,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rule {
    first: u32,
    end: u32,
    offset: u32,
    row: u32,
    column: u32,
    log_columns: u32,
    log_width: u32,
    field: Field,
    shift: u32,
    mask: u32,
    lo: u32,
    hi: u32,
    local: u32,
}

// SAFETY: Rule consists of thirteen 32-bit fields, including the repr(u32) tag.
// Only host-to-device byte reads are permitted.
unsafe impl Upload for Rule {}

#[repr(C)]
#[derive(Clone, Copy)]
struct RankTile {
    first: u32,
    end: u32,
    ordinal: u32,
    begin_rule: u32,
    end_rule: u32,
}

// SAFETY: five initialized u32 fields without padding.
unsafe impl Upload for RankTile {}

#[repr(C)]
struct Placement {
    tiles: Handle,
    integer_cycles: Handle,
    history: History,
    mul: Handle,
    crossings: Handle,
    rules: Handle,
    prefix: Handle,
    fault: Handle,
    rows: Handle,
    masks: [Handle; 2],
    cycles: u32,
    store_class: u32,
    m: u32,
    s: u32,
    height: u32,
    rule_count: u32,
    start: [u32; CLASSES + 1],
    limit: [u32; CLASSES],
    kind: [u32; 96],
    m_mask: [u64; M],
    crossing_cycles: [Handle; 2],
    rank_count: [u32; 2],
    crossing_words: [Handle; 2],
    crossing_calls: [Handle; 2],
    expected: [u32; RecordType::STRADDLE_CLASSES],
}

const _: () = assert!(size_of::<Placement>() == 1248 && size_of::<Rule>() == 52);

fn narrow(value: u64) -> Result<u32, ExecError> {
    u32::try_from(value).map_err(|_| INVALID)
}

struct Tile<'a> {
    rules: &'a mut Vec<Rule>,
    local: u64,
    ranks: Range<u64>,
    rows: u64,
}

impl Tile<'_> {
    fn intersect(
        &self,
        span: &RecordSpan,
        field: Field,
        shift: u32,
    ) -> Result<Option<Rule>, ExecError> {
        let rect = span.rect;
        let first = self.ranks.start.max(span.first);
        let end = self.ranks.end.min(span.first + (1u64 << span.log_records));
        if first >= end {
            return Ok(None);
        }
        if rect.log_columns > 8
            || rect.column + (1 << rect.log_columns) > 256
            || rect.row + (1u64 << rect.log_rows) > self.rows
            || span.log_width + span.log_records != rect.log_columns + rect.log_rows
            || shift >= 64
        {
            return Err(INVALID);
        }
        Ok(Some(Rule {
            first: narrow(self.local + first - self.ranks.start)?,
            end: narrow(self.local + end - self.ranks.start)?,
            offset: narrow(first - span.first)?,
            row: narrow(rect.row)?,
            column: rect.column as u32,
            log_columns: rect.log_columns,
            log_width: span.log_width,
            field,
            shift,
            mask: 0,
            lo: 0,
            hi: 0,
            local: 0,
        }))
    }

    fn word(&mut self, span: &RecordSpan, field: Field, shift: u32) -> Result<(), ExecError> {
        if span.log_width > 6 && !matches!(field, Field::Delta) {
            return Err(INVALID);
        }
        if let Some(rule) = self.intersect(span, field, shift)? {
            self.rules.push(rule);
        }
        Ok(())
    }

    fn digit(
        &mut self,
        span: &RecordSpan,
        field: Field,
        bits: Range<usize>,
        columns: Range<usize>,
        first_digit: usize,
    ) -> Result<(), ExecError> {
        let start = span.offset as usize;
        let lo = start.max(columns.start);
        let hi = (start + (1usize << span.log_width)).min(columns.end);
        if lo >= hi {
            return Ok(());
        }
        let Some(mut rule) = self.intersect(span, field, bits.start as u32)? else {
            return Ok(());
        };
        rule.mask = 1u32.checked_shl(bits.len() as u32).ok_or(INVALID)? - 1;
        rule.lo = (lo - columns.start + first_digit) as u32;
        rule.hi = (hi - columns.start + first_digit) as u32;
        rule.local = (lo - start) as u32;
        // Both pointer layouts are affine, so zero has no stored indicator.
        rule.lo = rule.lo.max(1);
        self.rules.push(rule);
        Ok(())
    }
}

struct Plan {
    tiles: [Vec<RankTile>; CLASSES],
    classes: [Vec<Rule>; CLASSES],
    limit: [u32; CLASSES],
    kind: [u32; 96],
    rows: u64,
    rank_count: [u32; 2],
}

impl Plan {
    fn new(descriptor: &FamilyDescriptor, rows: usize, crossings: bool) -> Result<Self, ExecError> {
        let mut plan = Plan {
            tiles: std::array::from_fn(|_| Vec::new()),
            classes: std::array::from_fn(|_| Vec::new()),
            limit: [0; CLASSES],
            kind: [CLASSES as u32; 96],
            rows: rows as u64,
            rank_count: [0; 2],
        };
        plan.integer(descriptor)
            .map_err(|_| ExecError::Geometry("integer placement"))?;
        if crossings {
            plan.crossings(descriptor)
                .map_err(|_| ExecError::Geometry("straddle placement"))?;
        }
        for (class, tiles) in plan.tiles.iter_mut().enumerate() {
            tiles.sort_unstable_by_key(|t| t.first);
            let mut next = 0;
            for t in tiles {
                if t.first != next
                    || t.first >= t.end
                    || t.begin_rule == t.end_rule
                    || plan.classes[class][t.begin_rule as usize..t.end_rule as usize]
                        .iter()
                        .any(|r| r.first < t.first || r.end > t.end)
                {
                    return Err(INVALID);
                }
                next = t.end;
            }
            if next != plan.limit[class] {
                return Err(INVALID);
            }
        }
        Ok(plan)
    }

    fn integer(&mut self, descriptor: &FamilyDescriptor) -> Result<(), ExecError> {
        let Some(placement) = descriptor.integer_placement() else {
            return Ok(());
        };
        if placement.live() == 0 {
            return Ok(());
        }
        let layout = placement.advice().ok_or(INVALID)?;
        let (advice, packed) = placement.record_rects().ok_or(INVALID)?;
        let pointer = placement.pointer().ok_or(INVALID)?;
        let upper = placement.upper_rects();
        let field = if layout.upper_cells() == Some(UpperCells::InWord) {
            Field::Interleaved
        } else {
            Field::Advice
        };
        for (limit, &count) in self.limit.iter_mut().zip(placement.counts()) {
            *limit = narrow(count)?;
        }
        let mut ordinal = 0;
        for tile in placement.tiles() {
            let class = tile.class_id as usize;
            let begin_rule = narrow(self.classes[class].len() as u64)?;
            let length = 1u64 << tile.log_size;
            let mut dest = Tile {
                rules: &mut self.classes[tile.class_id as usize],
                local: tile.local_start,
                ranks: tile.global_start..tile.global_start + length,
                rows: self.rows,
            };
            for span in advice.spans() {
                dest.word(span, field, 0)?;
            }
            for span in packed.spans() {
                let mut shift = 0;
                for (offset, width) in pointer.packed_chunks() {
                    let end = shift + width as usize;
                    dest.digit(
                        span,
                        Field::Cycle,
                        shift..end,
                        offset..offset + (1usize << width) - 1,
                        1,
                    )?;
                    shift = end;
                }
            }
            if let (Some(upper), Some(rank)) = (&upper, layout.upper_rank(tile.global_start)) {
                dest.ranks = rank..rank + length;
                for span in upper.spans() {
                    dest.word(span, Field::Advice, 1 << layout.shared_log_stride())?;
                }
            }
            self.tiles[class].push(RankTile {
                first: narrow(tile.local_start)?,
                end: narrow(tile.local_start + length)?,
                ordinal: narrow(ordinal)?,
                begin_rule,
                end_rule: narrow(self.classes[class].len() as u64)?,
            });
            ordinal += length;
        }
        if ordinal != placement.live() {
            return Err(INVALID);
        }
        Ok(())
    }

    fn crossings(&mut self, descriptor: &FamilyDescriptor) -> Result<(), ExecError> {
        let tables = descriptor.straddle_tables();
        for geom in descriptor
            .straddle_geometries(descriptor.layout())
            .map_err(|_| INVALID)?
        {
            let family = &geom.family;
            let kind = family.lowering.straddle_family().ok_or(INVALID)?;
            let table = tables[kind as usize].ok_or(INVALID)?;
            let segments = &family.segments;
            let [base] = family.bases.as_slice() else {
                return Err(INVALID);
            };
            let [base_segments] = segments.bases.as_slice() else {
                return Err(INVALID);
            };
            for &pair in kind.pairs() {
                let key = usize::from(kind_code(pair.kind).ok_or(INVALID)?) * 8
                    + usize::from(pair.offset);
                self.kind[key] = (M + RecordType::straddle_ordinal(pair).ok_or(INVALID)?) as u32;
            }
            let tiles = descriptor.straddle_tiles(kind).map_err(|_| INVALID)?;
            let mut next = 0;
            for tile in tiles.scalar_tiles(kind).map_err(|_| INVALID)? {
                if tile.global_start != next {
                    return Err(INVALID);
                }
                next = next
                    .checked_add(1u64.checked_shl(tile.log_size).ok_or(INVALID)?)
                    .ok_or(INVALID)?;
                let class = M + tile.class_id.straddle_index().ok_or(INVALID)?;
                let length = 1u64 << tile.log_size;
                let begin_rule = narrow(self.classes[class].len() as u64)?;
                let local = u64::from(self.limit[class]);
                self.limit[class] = narrow(local + length)?;
                let mut dest = Tile {
                    rules: &mut self.classes[class],
                    local,
                    ranks: tile.global_start..tile.global_start + length,
                    rows: self.rows,
                };
                for (index, (first, log_records)) in table.rank_spans().enumerate() {
                    let span =
                        |segment: usize, offset: u64, log_width: u32| -> Result<_, ExecError> {
                            let rect = *geom
                                .rects
                                .get(segment * table.piece_count(1) + index)
                                .ok_or(INVALID)?;
                            Ok(RecordSpan {
                                rect,
                                first,
                                log_records,
                                offset,
                                log_width,
                            })
                        };
                    for (_, word) in &segments.words {
                        if kind != Family::StraddleStore || word.lane_bits != 1 {
                            return Err(INVALID);
                        }
                        dest.word(&span(word.segment, 0, 7)?, Field::Delta, 0)?;
                    }
                    for (layout, blocks, field) in [
                        (&family.cycle, &segments.cycle, Field::Cycle),
                        (base, base_segments, Field::Base),
                    ] {
                        if !layout.is_affine() {
                            return Err(INVALID);
                        }
                        for block in &blocks.blocks {
                            let column = blocks
                                .layout_column(layout, block.columns.start)
                                .ok_or(INVALID)?;
                            let width = block.columns.len();
                            if !width.is_power_of_two() {
                                return Err(INVALID);
                            }
                            let span = span(block.segment, column as u64, width.ilog2())?;
                            for digit in layout.chunks() {
                                dest.digit(
                                    &span,
                                    field,
                                    digit.bits.clone(),
                                    digit.columns.clone(),
                                    layout.first_digit(),
                                )?;
                            }
                        }
                    }
                }
                self.tiles[class].push(RankTile {
                    first: narrow(local)?,
                    end: self.limit[class],
                    ordinal: narrow(tile.global_start)?,
                    begin_rule,
                    end_rule: narrow(self.classes[class].len() as u64)?,
                });
            }
            self.rank_count[kind as usize] = narrow(next)?;
        }
        Ok(())
    }
}

impl ExecSidecarArena {
    pub(crate) fn place_records(
        &self,
        descriptor: &FamilyDescriptor,
        witness: Option<&FamilyWitness>,
        offset: u64,
        rows: usize,
        masks: &[Option<DeviceTable<u64>>; 2],
    ) -> Result<[usize; 2], ExecError> {
        let _span = tracing::info_span!(
            "cuda.ingress.place",
            m = self.m_count,
            crossings = self.straddle_count
        )
        .entered();
        let count = self
            .m_count
            .checked_add(self.straddle_count)
            .ok_or(INVALID)?;
        let scratch = &self.scratch;
        let ctx = &scratch.ctx;
        if whir::rows_offset(&ctx.device().plan, rows) != Some(offset) {
            return Err(INVALID);
        }
        let bigint = descriptor
            .bigint_placement()
            .map_or(0, |p| p.ported().map(|class| class.live()).sum::<u64>());
        let (keccak, writes) = if descriptor.keccak_ports().is_empty() {
            (0, 0)
        } else {
            self.place_keccak(descriptor, witness.ok_or(INVALID)?, offset, rows)?
        };
        if bigint + keccak != u64::from(self.count) || 4 * bigint + writes != self.post_words {
            return Err(INVALID);
        }
        let counts = if count != 0 {
            self.place_arithmetic(descriptor, offset, rows, count, masks)?
        } else {
            [0; 2]
        };
        if !descriptor.binary().is_empty() {
            self.place_binary(descriptor, witness.ok_or(INVALID)?, offset, rows)?;
        }
        Ok(counts)
    }

    fn place_arithmetic(
        &self,
        descriptor: &FamilyDescriptor,
        offset: u64,
        rows: usize,
        count: u32,
        masks: &[Option<DeviceTable<u64>>; 2],
    ) -> Result<[usize; 2], ExecError> {
        let scratch = &self.scratch;
        let ctx = &scratch.ctx;
        let plan = Plan::new(
            descriptor,
            rows,
            self.straddle_count > 0 || self.crossing_cycles.iter().any(Option::is_some),
        )?;
        let mut rules = Vec::new();
        let mut start = [0; CLASSES + 1];
        let mut tiles = Vec::new();
        for (i, (class, group)) in plan.classes.into_iter().zip(plan.tiles).enumerate() {
            let shift = narrow(rules.len() as u64)?;
            rules.extend(class);
            for mut tile in group {
                tile.begin_rule = tile.begin_rule.checked_add(shift).ok_or(INVALID)?;
                tile.end_rule = tile.end_rule.checked_add(shift).ok_or(INVALID)?;
                tiles.push(tile);
            }
            start[i + 1] = narrow(tiles.len() as u64)?;
        }
        if self.integer_cycles.as_ref().map_or(0, DeviceTable::len) != self.m_count as usize {
            return Err(INVALID);
        }
        let tile_offset = 8 + size_of_val(rules.as_slice());
        let prefix = tile_offset + size_of_val(tiles.as_slice());
        let bytes = prefix + count.div_ceil(256) as usize * CLASSES * 4;
        // Tape and checkpoints die after X history. Do not overwrite the two
        // resident source tables until scatter and its fault read have drained.
        let end = self.end;
        let base = if bytes <= self.mul { 0 } else { end };
        if base + bytes > scratch.len() * 8 {
            return Err(INVALID);
        }
        ctx.zero_bytes_at(scratch, base, 8)?;
        ctx.write_host_bytes_at(scratch, base + 8, pod_bytes(&rules))?;
        ctx.write_host_bytes_at(scratch, base + tile_offset, pod_bytes(&tiles))?;
        let ptr = scratch.device_mut();
        let words = (self.cycles as usize).div_ceil(64);
        if masks
            .iter()
            .flatten()
            .any(|m| m.len() != words || m.is_read_only())
        {
            return Err(INVALID);
        }
        for (slot, (ranks, words)) in self
            .crossing_cycles
            .iter()
            .zip(&self.crossing_words)
            .enumerate()
        {
            if ranks.as_ref().map_or(0, DeviceTable::len) != plan.rank_count[slot] as usize
                || ranks.as_ref().map(|t| t.len() * (3 + 2 * slot))
                    != words.as_ref().map(DeviceTable::len)
                || words.as_ref().is_some_and(DeviceTable::is_read_only)
                || ranks.as_ref().map(|t| 2 * t.len().next_multiple_of(4))
                    != self.crossing_calls[slot].as_ref().map(DeviceTable::len)
                || self.crossing_calls[slot]
                    .as_ref()
                    .is_some_and(DeviceTable::is_read_only)
            {
                return Err(INVALID);
            }
        }
        let args = Placement {
            tiles: ptr.wrapping_byte_add(base + tile_offset),
            integer_cycles: self
                .integer_cycles
                .as_ref()
                .map_or(ptr::null_mut(), DeviceTable::device_mut),
            history: self.history()?,
            masks: masks
                .each_ref()
                .map(|m| m.as_ref().map_or(ptr::null_mut(), DeviceTable::device_mut)),
            cycles: self.cycles,
            store_class: (M + RecordType::LOAD_CLASSES) as u32,
            mul: ptr.wrapping_byte_add(self.mul),
            crossings: ptr.wrapping_byte_add(self.straddles),
            rules: ptr.wrapping_byte_add(base + 8),
            prefix: ptr.wrapping_byte_add(base + prefix),
            fault: ptr.wrapping_byte_add(base),
            rows: ctx.device().arena.wrapping_byte_add(offset as usize),
            m: self.m_count,
            s: self.straddle_count,
            height: narrow(rows as u64)?,
            rule_count: narrow(rules.len() as u64)?,
            start,
            limit: plan.limit,
            expected: self.crossing_counts,
            kind: plan.kind,
            m_mask: MOpcode::ALL.map(|op| op.width().mask()),
            crossing_calls: self
                .crossing_calls
                .each_ref()
                .map(|t| t.as_ref().map_or(ptr::null_mut(), DeviceTable::device_mut)),
            crossing_words: self
                .crossing_words
                .each_ref()
                .map(|t| t.as_ref().map_or(ptr::null_mut(), DeviceTable::device_mut)),
            crossing_cycles: self
                .crossing_cycles
                .each_ref()
                .map(|t| t.as_ref().map_or(ptr::null_mut(), DeviceTable::device_mut)),
            rank_count: plan.rank_count,
        };
        ctx.launch_leases(
            "bjg_exec_place",
            std::iter::once(&scratch.lease)
                .chain(self.history_leases())
                .chain(self.integer_cycles.iter().map(|t| &t.lease))
                .chain(self.crossing_calls.iter().flatten().map(|t| &t.lease))
                .chain(self.crossing_words.iter().flatten().map(|t| &t.lease))
                .chain(self.crossing_cycles.iter().flatten().map(|t| &t.lease))
                .chain(masks.iter().flatten().map(|m| &m.lease)),
            |stream| {
                // SAFETY: validated rectangles lie inside the claimed rows and the
                // scratch lease covers disjoint rules, prefixes and source records.
                unsafe { bjg_exec_place((&raw const args).cast(), stream) }
            },
        )?;
        let status = self.placement_status(args.fault)?;
        let loads = (status >> 32) as u32;
        if status as u32 != 0 || loads > self.straddle_count {
            return Err(INVALID);
        }
        Ok([loads as usize, (self.straddle_count - loads) as usize])
    }

    fn check_placement(&self, address: Handle) -> Result<(), ExecError> {
        if self.placement_status(address)? != 0 {
            return Err(INVALID);
        }
        Ok(())
    }

    fn placement_status(&self, address: Handle) -> Result<u64, ExecError> {
        let ctx = &self.scratch.ctx;
        let mut fault = [0u64];
        let addr = address
            .addr()
            .checked_sub(ctx.device().arena.addr())
            .ok_or(INVALID)?;
        ctx.whir_download(&mut [(addr as u64, &mut fault)])?;
        Ok(fault[0])
    }
}

#[cfg(test)]
pub(crate) fn check_placement_rules(descriptor: &FamilyDescriptor) -> Result<(), ExecError> {
    use binary_jolt_verifier::stages::link::binary::shapes;
    let rows = 1usize << descriptor.placement().log_rows();
    let p = Plan::new(descriptor, rows, true)?;
    for (class, &limit) in p.classes.iter().zip(&p.limit) {
        if limit != 0 {
            assert!(class.iter().any(|r| r.first == 0));
            assert!(class.iter().any(|r| r.end == limit));
            assert!(class.iter().all(|r| r.first < r.end && r.end <= limit));
        }
    }
    for family in descriptor.keccak_ports() {
        let _ = keccak::rules(family, rows).map_err(|_| ExecError::Geometry("Keccak placement"))?;
    }
    let shapes = shapes(descriptor).map_err(|_| INVALID)?;
    for (family, shape) in descriptor.binary().iter().zip(&shapes) {
        let _ = binary::rules(family, shape, rows)
            .map_err(|_| ExecError::Geometry("binary placement"))?;
    }
    Ok(())
}
