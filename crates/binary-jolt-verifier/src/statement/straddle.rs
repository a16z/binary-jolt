use super::{Declarations, FamilyDescriptor};
use crate::error::ProofDecodeError;
use crate::stages::link::pointer::PointerLayout;
use crate::stages::reduce::ports::{straddle_family, PortGeometry, TileTable};
use binary_jolt_arith::family::capacity::{RecordTable, RecordType, Reservation};
use binary_jolt_arith::family::dyadic_tiles::DyadicTile;
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::straddle::{Family, Segment};
use binary_jolt_arith::{balanced_widths, FamilyKind, Layout};

pub(super) struct StraddlePlacement<'a> {
    pub family: Family,
    pub table: RecordTable,
    pub rects: &'a [Rect],
}

pub(crate) fn segments(
    bits: (usize, usize),
    family: Family,
) -> Result<Vec<Segment>, ProofDecodeError> {
    let (cycle, base) = digit_widths(bits)?;
    Ok(family.segments(&cycle, &base).collect())
}

fn digit_widths(bits: (usize, usize)) -> Result<(Vec<u8>, Vec<u8>), ProofDecodeError> {
    let widths =
        |bits: usize| balanced_widths(bits, bits.div_ceil(4)).ok_or(ProofDecodeError::ProofShape);
    Ok((widths(bits.0)?, widths(bits.1)?))
}

impl FamilyDescriptor {
    pub fn has_straddle_load(&self) -> bool {
        let [load, _] = self.straddle_records();
        load.is_some()
    }

    pub(super) fn straddle_table(&self, family: Family) -> Option<RecordTable> {
        let kind = family.kind();
        let capacity = if let Some(flags) = &self.partial_flags {
            flags.capacity(kind, 0)
        } else if let Some(declarations) = &self.declarations {
            declarations
                .entries()
                .family_capacity(FamilyKind::from_code(kind)?)
        } else {
            self.flags().ok()?.capacity(kind, 0)
        };
        RecordTable::new(u32::try_from(capacity).ok()?).ok()
    }

    pub fn straddle_tables(&self) -> [Option<RecordTable>; 2] {
        Family::ALL.map(|family| self.straddle_table(family))
    }

    /// The occupied Zicclsm domains in key order, as record exponents.
    pub fn straddle_records(&self) -> [Option<usize>; 2] {
        self.straddle_tables()
            .map(|table| table.map(|t| t.log_records() as usize))
    }

    /// The class tiles of `family`: live counts under clear declarations,
    /// capacities under reservations.
    fn straddle_tiles(&self, family: Family) -> Result<TileTable, ProofDecodeError> {
        let tiles = match &self.declarations {
            #[cfg(any(test, feature = "shape-replay"))]
            Some(Declarations::Reserved(records)) => TileTable::straddle(records.as_ref(), family),
            Some(Declarations::Clear(_)) | None => {
                TileTable::straddle(self.records()?.as_ref(), family)
            }
        };
        tiles.map_err(|_| ProofDecodeError::ProofShape)
    }

    /// The trace cells of the cycle-pointer indicators of the crossing `classes` in order, with
    /// class `c`'s local rank `i` at global rank `S_c + i` for `S_c` the capacities before it.
    pub fn pointer_cells(&self, classes: &[Reservation]) -> Result<PointerCells, ProofDecodeError> {
        let shape = || ProofDecodeError::ProofShape;
        let (cycle, base) = digit_widths((self.log_T(), self.layout.log_K_ram()))?;
        let placed = self.straddle_rectangles()?;
        let mut cells = PointerCells::default();
        for placed in &placed {
            let spans = placed.table.piece_count(1);
            let mut rects = placed.rects.chunks_exact(spans);
            let mut blocks = Vec::new();
            let mut next = vec![1_u64; cycle.len()];
            for segment in placed.family.segments(&cycle, &base) {
                let rects = rects.next().ok_or_else(shape)?;
                let Segment::Pointer { digit, log_block } = segment else {
                    continue;
                };
                let low: usize = cycle.iter().take(digit).map(|&w| usize::from(w)).sum();
                let first = next.get_mut(digit).ok_or_else(shape)?;
                blocks.push(PointerBlock {
                    low,
                    first: *first,
                    log_block,
                    rects: rects.to_vec(),
                });
                *first += 1 << log_block;
            }
            let spans = placed.table.rank_spans().collect();
            cells.families.push(FamilyCells { spans, blocks });
        }
        let mut first = 0_u64;
        for class in classes {
            let ty = class.ty();
            let kind = ty.family().code();
            let index = placed
                .iter()
                .position(|placed| placed.family.kind() == kind);
            let index = index
                .filter(|_| ty.straddle_index().is_some())
                .ok_or_else(shape)?;
            let family = placed.get(index).ok_or_else(shape)?.family;
            let tiles = self.straddle_tiles(family)?;
            let tiles = tiles.scalar_tiles(family).map_err(|_| shape())?;
            for tile in tiles.iter().filter(|tile| tile.class_id == ty) {
                let local_start = tile.local_start.checked_add(first).ok_or_else(shape)?;
                cells.tiles.push((
                    DyadicTile {
                        local_start,
                        ..*tile
                    },
                    index,
                ));
            }
            first = first
                .checked_add(class.capacity().into())
                .ok_or_else(shape)?;
        }
        Ok(cells)
    }

    pub(super) fn straddle_rectangles(
        &self,
    ) -> Result<Vec<StraddlePlacement<'_>>, ProofDecodeError> {
        let keccak = self
            .keccak
            .iter()
            .map(|family| family.rects.len())
            .sum::<usize>();
        let offset = keccak
            + self
                .binary
                .iter()
                .map(|family| family.rects.len())
                .sum::<usize>();
        placed_straddles(
            (self.log_T(), self.layout.log_K_ram()),
            self.straddle_tables(),
            self.placement
                .rects()
                .get(offset..)
                .ok_or(ProofDecodeError::ProofShape)?,
        )
    }

    pub fn straddle_geometries(
        &self,
        layout: &Layout,
    ) -> Result<Vec<PortGeometry>, ProofDecodeError> {
        self.straddle_rectangles()?
            .into_iter()
            .map(
                |StraddlePlacement {
                     family,
                     table,
                     rects,
                 }| {
                    straddle_geometry(
                        family,
                        table.log_records() as usize,
                        self.log_T(),
                        layout,
                        rects.to_vec(),
                        self.straddle_tiles(family)?,
                    )
                },
            )
            .collect()
    }
}

/// Where the records of crossing classes store their cycle-pointer indicators: each tile at
/// its global rank with the index of its family, and each family's rank spans and pointer
/// blocks, whose indicator `j` holds digit value `first + j` and has one rectangle per span.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PointerCells {
    tiles: Vec<(DyadicTile<RecordType>, usize)>,
    families: Vec<FamilyCells>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FamilyCells {
    spans: Vec<(u64, u32)>,
    blocks: Vec<PointerBlock>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PointerBlock {
    low: usize,
    first: u64,
    log_block: u8,
    rects: Vec<Rect>,
}

impl PointerCells {
    /// Calls `f` with the pointer bits that each indicator of global rank
    /// `rank` sets, as a mask, and its trace cell `(column, row)`: pointer
    /// bit `h` is the sum of the cells whose mask has bit `h`
    /// (`specs/zk-hidden-shape.md`, "Shape columns and check order",
    /// Records). `None` when no tile holds the rank.
    pub fn indicators(&self, rank: u64, mut f: impl FnMut(u64, (usize, u64))) -> Option<()> {
        let (family, span, offset) = self.locate(rank)?;
        for block in &family.blocks {
            let rect = block.rects.get(span)?;
            for j in 0..1_u64 << block.log_block {
                let mask = (block.first + j).checked_shl(u32::try_from(block.low).ok()?)?;
                f(mask, rect.cell((offset << block.log_block) + j));
            }
        }
        Some(())
    }

    /// The family of rank `rank`, its span and the offset in that span.
    fn locate(&self, rank: u64) -> Option<(&FamilyCells, usize, u64)> {
        let local = |tile: &DyadicTile<RecordType>| {
            (rank.checked_sub(tile.local_start)).filter(|&j| j >> tile.log_size == 0)
        };
        let (tile, family) = self.tiles.iter().find(|(tile, _)| local(tile).is_some())?;
        let family = self.families.get(*family)?;
        let shared = tile.global_start + local(tile)?;
        let within =
            |&(first, log): &(u64, u32)| shared.checked_sub(first).filter(|&j| j >> log == 0);
        let span = family
            .spans
            .iter()
            .position(|span| within(span).is_some())?;
        Some((family, span, within(family.spans.get(span)?)?))
    }

    /// Whether every rank below `len` has its indicators, all inside a trace
    /// of `columns` columns and `rows` rows: the tiles cover the ranks below
    /// `len`, and each tile's shared ranks lie in its family's spans. It reads
    /// intervals, so its cost does not grow with `len`.
    pub fn covers(&self, len: u64, (columns, rows): (usize, u64)) -> bool {
        let inside = |rect: &Rect| {
            let width = 1_usize.checked_shl(rect.log_columns);
            let height = 1_u64.checked_shl(rect.log_rows);
            let right = width.and_then(|width| rect.column.checked_add(width));
            let bottom = height.and_then(|height| rect.row.checked_add(height));
            right.is_some_and(|right| right <= columns) && bottom.is_some_and(|end| end <= rows)
        };
        let blocks = self.families.iter().flat_map(|family| &family.blocks);
        let mut rects = blocks.flat_map(|block| &block.rects);
        let end = |start: u64, log: u32| 1_u64.checked_shl(log).and_then(|n| start.checked_add(n));
        let spanned = |(tile, family): &(DyadicTile<RecordType>, usize)| {
            let spans = self
                .families
                .get(*family)
                .map_or(&[][..], |f| f.spans.as_slice());
            let (mut at, last) = (tile.global_start, end(tile.global_start, tile.log_size));
            while last.is_some_and(|last| at < last) {
                let span = spans.iter().find(|&&(first, log)| {
                    first <= at && end(first, log).is_some_and(|end| at < end)
                });
                match span.and_then(|&(first, log)| end(first, log)) {
                    Some(next) => at = next,
                    None => return false,
                }
            }
            last.is_some()
        };
        let mut tiles: Vec<_> = (self.tiles.iter())
            .map(|(tile, _)| (tile.local_start, end(tile.local_start, tile.log_size)))
            .collect();
        tiles.sort_unstable();
        let mut covered = 0;
        for (start, end) in tiles {
            if let Some(end) = end.filter(|_| start <= covered) {
                covered = covered.max(end);
            }
        }
        rects.all(inside) && self.tiles.iter().all(spanned) && covered >= len
    }
}

fn placed_straddles(
    bits: (usize, usize),
    tables: [Option<RecordTable>; 2],
    mut rects: &[Rect],
) -> Result<Vec<StraddlePlacement<'_>>, ProofDecodeError> {
    let mut placed = Vec::new();
    if tables == [None, None] {
        return Ok(placed);
    }
    let (cycle, base) = digit_widths(bits)?;
    for (family, table) in Family::ALL.into_iter().zip(tables) {
        let Some(table) = table else { continue };
        let count = family.segments(&cycle, &base).count() * table.piece_count(1);
        let (pieces, rest) = rects
            .split_at_checked(count)
            .ok_or(ProofDecodeError::ProofShape)?;
        placed.push(StraddlePlacement {
            family,
            table,
            rects: pieces,
        });
        rects = rest;
    }
    Ok(placed)
}

pub(crate) fn straddle_geometry(
    family: Family,
    records: usize,
    log_trace: usize,
    layout: &Layout,
    rects: Vec<Rect>,
    tiles: TileTable,
) -> Result<PortGeometry, ProofDecodeError> {
    let affine = |bits: usize| {
        PointerLayout::affine(bits, bits.div_ceil(4)).map_err(|_| ProofDecodeError::ProofShape)
    };
    Ok(PortGeometry {
        id: family.ram_port_id(),
        family: straddle_family(
            family,
            records,
            affine(log_trace)?,
            affine(layout.log_K_ram())?,
            layout,
            tiles,
        )
        .map_err(|_| ProofDecodeError::ProofShape)?,
        rects,
    })
}

// keep: (c) load and store retain every rank span at the boundary between families
#[cfg(test)]
#[test]
#[expect(clippy::unwrap_used, reason = "fixed valid layout and record tables")]
fn straddle_rectangles_follow_rank_spans() {
    use binary_jolt_arith::family::segments::Placement;

    let layout = Layout::new(8, 12, 0).unwrap();
    let bits = (12, layout.log_K_ram());
    let tables = [13, 511].map(|b| RecordTable::new(b).unwrap());
    let mut exponents = Vec::new();
    for (family, table) in Family::ALL.into_iter().zip(tables) {
        for segment in segments(bits, family).unwrap() {
            exponents.extend(segment.pieces(table).map(|(_, exponent)| exponent));
        }
    }
    let placement = Placement::new(&layout, bits.0, &exponents).unwrap();
    let placed = placed_straddles(bits, tables.map(Some), placement.rects()).unwrap();
    assert_eq!(placed.len(), 2);
    for (placed, table) in placed.into_iter().zip(tables) {
        let geometry = straddle_geometry(
            placed.family,
            placed.table.log_records() as usize,
            bits.0,
            &layout,
            placed.rects.to_vec(),
            TileTable::scalar_fixture(placed.family, table.ranks(), table.ranks()),
        )
        .unwrap();
        assert_eq!(geometry.capacity().unwrap(), u64::from(table.ranks()));
    }
    let (_, short) = placement.rects().split_last().unwrap();
    assert!(placed_straddles(bits, tables.map(Some), short).is_err());
}
