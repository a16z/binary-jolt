//! Scoped cache for the non-M prefix and one packed M family.

use super::{
    append_prefix, area, balanced_widths, chunk_count_candidates, packed_cells,
    pareto_pointer_frontier, preferred, Budget, Choice, Families, FamilySegments, FreeRects,
    Placement, PlacementInput, Point, PrefixCost, PrefixEntry, Rect, Segment, Site, UnifiedPlan,
    Upgrade, FIXED_COLUMNS, SHEET_COLUMNS,
};
use crate::integer::placement::RecordPlacement;
use crate::{Layout, TraceExponent, MAX_CHUNKS};
use std::{cell::RefCell, ops::ControlFlow};

const MAX_CACHES: usize = 8;

thread_local! {
    static ACTIVE: RefCell<Option<Session>> = const { RefCell::new(None) };
}

#[derive(Default)]
struct Session {
    caches: Vec<Box<Cache>>,
}

impl Session {
    fn select(&mut self, base: &Layout, log_t: TraceExponent) -> Option<&mut Cache> {
        if let Some(pos) = self.caches.iter().position(|c| c.matches(base, log_t)) {
            if pos != 0 {
                let cache = self.caches.remove(pos);
                self.caches.insert(0, cache);
            }
            return self.caches.first_mut().map(Box::as_mut);
        }
        let cache = Box::new(Cache::new(base, log_t)?);
        if self.caches.len() >= MAX_CACHES {
            let _ = self.caches.pop();
        }
        self.caches.insert(0, cache);
        self.caches.first_mut().map(Box::as_mut)
    }

    fn drop_front(&mut self) {
        if !self.caches.is_empty() {
            let _ = self.caches.remove(0);
        }
    }
}

struct Restore(Option<Session>);

impl Drop for Restore {
    fn drop(&mut self) {
        ACTIVE.set(self.0.take());
    }
}

impl RecordPlacement {
    /// Reuse native geometry during this thread's sequence of related placements.
    /// A nested disabled scope runs the independent full selector.
    pub fn with_selection_cache<R>(enabled: bool, run: impl FnOnce() -> R) -> R {
        let _restore = Restore(ACTIVE.replace(enabled.then(Session::default)));
        run()
    }
}

pub(super) fn select(
    base: &Layout,
    log_t: TraceExponent,
    families: Families,
) -> Option<UnifiedPlan> {
    let [family] = families.rest else { return None };
    let pointer = family.pointer?;
    if !pointer.packed_read || pointer.ranks == 0 || pointer.ranks > (1u64 << log_t.get()) {
        return None;
    }
    let prefix = families.prefix?;
    ACTIVE
        .try_with(|slot| {
            let mut session = slot.try_borrow_mut().ok()?;
            let session = session.as_mut()?;
            let cache = session.select(base, log_t)?;
            let plan = cache.evaluate(prefix, family, pointer.ranks);
            if plan.is_none() {
                session.drop_front();
            }
            plan
        })
        .ok()
        .flatten()
}

// A padded M retry can reuse the exact site and prefix, but its ranks
// and word rectangles must be placed again.
pub(super) fn replacement(
    plan: &UnifiedPlan,
    log_t: TraceExponent,
    families: Families,
) -> Option<UnifiedPlan> {
    let [family] = families.rest else { return None };
    let [None, Some(chunks)] = plan.pointer_chunks.as_slice() else {
        return None;
    };
    let _ = family.pointer?;
    let prefix = families.prefix?;
    ACTIVE
        .try_with(|slot| {
            let mut session = slot.try_borrow_mut().ok()?;
            let cache = session
                .as_mut()?
                .caches
                .iter_mut()
                .find(|cache| {
                    cache.matches(&plan.layout, log_t) && prefix == cache.prefix.as_slice()
                })?
                .as_mut();
            let candidate = cache.candidates.iter().find(|c| c.layout == plan.layout)?;
            let group = cache.groups.get_mut(candidate.group)?;
            group.sync_prefix(&cache.prefix, cache.prefix_gen)?;
            let point = *cache.frontier.iter().find(|p| p.0 == *chunks)?;
            let leading = Group::leading(&group.prefix);
            let choices = [&leading, family].map(|family| Choice {
                family,
                point,
                wider: &[],
            });
            plan.replace_on_with(
                log_t,
                &candidate.site,
                &choices,
                &mut cache.replacement,
                &mut cache.free,
                &mut cache.scratch_rects,
                &mut cache.alt_rects,
            )
        })
        .ok()
        .flatten()
}

struct Cache {
    base: Layout,
    log_t: TraceExponent,
    min_used: usize,
    frontier: Vec<Point>,
    candidates: Vec<Candidate>,
    groups: Vec<Group>,
    prefix: Vec<PrefixEntry>,
    prefix_gen: u64,
    fixed: Vec<Segment>,
    fixed_area: u64,
    ranks: Option<u64>,
    variable: Vec<u64>,
    replacement: PlacementInput,
    free: FreeRects,
    scratch_rects: Vec<Rect>,
    alt_rects: Vec<Rect>,
    best_rects: Vec<Rect>,
}

struct Winner {
    cost: (u64, usize, bool),
    candidate_idx: usize,
    log_committed_sheets: usize,
    log_rows: usize,
    chunks: u8,
}

struct Candidate {
    layout: Layout,
    site: Site,
    group: usize,
    mixed: Option<Mixed>,
}

// The allocator visits descending exponent runs in stable input order. Only
// the runs through the first mixed tile affect that rejection, including all
// ties. A smaller suffix cannot change the free bins at any earlier step.
struct Mixed {
    through: u32,
    head: Vec<Segment>,
}

impl Mixed {
    fn matches(&self, input: &PlacementInput) -> bool {
        input
            .segments
            .iter()
            .filter(|s| s.exponent >= self.through)
            .eq(&self.head)
    }
}

struct Group {
    ram: Vec<u8>,
    packed_len: usize,
    blocks: Option<Vec<u32>>,
    min_used: usize,
    prefix: Vec<Segment>,
    prefix_gen: u64,
    synced_prefix_len: usize,
    area: u64,
    baseline: usize,
    orders: Vec<(Option<Point>, PlacementInput)>,
}

impl Group {
    fn leading(prefix: &[Segment]) -> FamilySegments<'_> {
        FamilySegments {
            fixed: prefix,
            pointer: None,
            word_log: None,
        }
    }

    fn sync_prefix(&mut self, prefix: &[PrefixEntry], gen: u64) -> Option<()> {
        if self.prefix_gen == gen {
            return Some(());
        }
        let (shared, suffix) = prefix.split_at_checked(self.synced_prefix_len)?;
        let kept = shared
            .iter()
            .map(|entry| match entry {
                PrefixEntry::PackedRam { .. } => self.packed_len,
                PrefixEntry::PackedRamTable(table) => {
                    self.packed_len * table.ranks().count_ones() as usize
                }
                PrefixEntry::RamBlock { .. } | PrefixEntry::Segment(_) => 1,
            })
            .sum();
        self.prefix.truncate(kept);
        append_prefix(&mut self.prefix, suffix, &self.ram, &mut self.blocks)?;
        self.synced_prefix_len = prefix.len();
        self.prefix_gen = gen;
        Some(())
    }
}

fn sheets(used: usize, log_t: TraceExponent, area: u64) -> Option<usize> {
    Budget::Single { used, log_t }
        .fit(area, std::iter::empty())
        .map(|fit| fit.log_sheets())
}

impl Cache {
    fn matches(&self, base: &Layout, log_t: TraceExponent) -> bool {
        self.log_t == log_t
            && self.base.log_K_bytecode() == base.log_K_bytecode()
            && self.base.log_K_ram() == base.log_K_ram()
            && self.base.configuration() == base.configuration()
            && self.base.lowest_address() == base.lowest_address()
    }

    fn new(base: &Layout, log_t: TraceExponent) -> Option<Self> {
        let mut pairs: Vec<_> =
            chunk_count_candidates(base.log_K_bytecode(), base.log_K_ram()).collect();
        pairs.sort_unstable();
        let mut candidates = Vec::with_capacity(pairs.len());
        let mut groups: Vec<Group> = Vec::new();
        for (key, (bc, ram)) in pairs {
            let used = FIXED_COLUMNS + key.2;
            let group = if let Some(i) = groups.iter().position(|g| g.ram.len() == ram) {
                let g = groups.get_mut(i)?;
                g.min_used = g.min_used.min(used);
                i
            } else {
                let widths = balanced_widths(base.log_K_ram(), ram)?;
                groups.push(Group {
                    packed_len: packed_cells(&widths)?.count_ones() as usize,
                    ram: widths,
                    blocks: None,
                    min_used: used,
                    prefix: Vec::new(),
                    prefix_gen: 0,
                    synced_prefix_len: 0,
                    area: 0,
                    baseline: 0,
                    orders: Vec::new(),
                });
                groups.len() - 1
            };
            let layout = base.with_read_address_counts(bc, ram).ok()?;
            if layout.used_columns() != used || layout.log_sheets() != 0 {
                return None;
            }
            candidates.push(Candidate {
                group,
                site: Site::new(&layout, usize::from(log_t.get())).ok()?,
                layout,
                mixed: None,
            });
        }
        Some(Self {
            base: base.clone(),
            log_t,
            candidates,
            min_used: groups.iter().map(|g| g.min_used).min()?,
            groups,
            frontier: pareto_pointer_frontier(log_t).ok()?,
            prefix: Vec::new(),
            prefix_gen: 0,
            fixed: Vec::new(),
            fixed_area: 0,
            ranks: None,
            variable: Vec::new(),
            replacement: PlacementInput::default(),
            free: FreeRects::empty(),
            scratch_rects: Vec::new(),
            alt_rects: Vec::new(),
            best_rects: Vec::new(),
        })
    }

    fn update(&mut self, prefix: &[PrefixEntry], fixed: &[Segment], ranks: u64) -> Option<usize> {
        if prefix != self.prefix {
            let cost = PrefixCost::checked_from(prefix, self.base.log_K_ram())?;
            let common = prefix
                .iter()
                .zip(&self.prefix)
                .take_while(|(a, b)| a == b)
                .count();
            let mut next_areas = [0u64; MAX_CHUNKS + 1];
            for (slot, group) in next_areas.iter_mut().zip(&self.groups) {
                *slot = cost.checked_area(&group.ram)?;
            }
            self.prefix_gen = self.prefix_gen.wrapping_add(1);
            for (group, &next_area) in self.groups.iter_mut().zip(&next_areas) {
                group.synced_prefix_len = group.synced_prefix_len.min(common);
                group.area = next_area;
            }
            self.prefix.clear();
            self.prefix.extend_from_slice(prefix);
        }
        if fixed != self.fixed {
            self.fixed_area = area(fixed.iter().copied());
            self.fixed.clear();
            self.fixed.extend_from_slice(fixed);
        }
        if self.ranks != Some(ranks) {
            self.variable.clear();
            for &(_, cells) in &self.frontier {
                self.variable.push(ranks.checked_mul(u64::from(cells))?);
            }
            self.ranks = Some(ranks);
        }
        let preferred = preferred(&self.frontier);
        let mut least = None;
        for group in &mut self.groups {
            for (point, _) in &mut group.orders {
                *point = None;
            }
            let fixed = self.fixed_area.checked_add(group.area)?;
            let baseline = |index: usize| {
                let total = fixed.checked_add(*self.variable.get(index)?)?;
                Some((index, total, sheets(self.min_used, self.log_t, total)?))
            };
            // Choose at the global minimum, retaining the preferred point on
            // ties. Its area A is then constant within this RAM group. The
            // sheet law rounds (ceil(A/T) + used) up monotonically, and the
            // row cap only removes an upper tail. Thus the group's minimum
            // used width attains its minimum over all bytecode counts.
            let (index, total, _) = [preferred, 0]
                .into_iter()
                .filter_map(baseline)
                .min_by_key(|b| b.2)?;
            group.baseline = index;
            if let Some(n) = sheets(group.min_used, self.log_t, total) {
                least = Some(least.map_or(n, |prior: usize| prior.min(n)));
            }
        }
        least
    }

    fn evaluate(
        &mut self,
        prefix: &[PrefixEntry],
        family: &FamilySegments,
        ranks: u64,
    ) -> Option<UnifiedPlan> {
        let least = self.update(prefix, family.fixed, ranks)?;
        let mut best: Option<Winner> = None;
        let log_t = self.log_t;
        let records = family.pointer?.log_records();
        for (candidate_idx, candidate) in self.candidates.iter_mut().enumerate() {
            let used = candidate.layout.used_columns();
            let aligned = best.as_ref().is_some_and(|prior| !prior.cost.2);
            // A packed pointer in a single sheet must mix if the final
            // native word covers every spare column. The incumbent wins ties.
            if best.is_some() && least == 0 && used > SHEET_COLUMNS - u64::BITS as usize {
                let narrow = !family.fixed.is_empty()
                    && family.word_log.is_some_and(|w| {
                        (SHEET_COLUMNS - used)
                            .checked_ilog2()
                            .is_none_or(|width| width < w)
                    });
                if aligned || narrow {
                    continue;
                }
            }
            let group = self.groups.get_mut(candidate.group)?;
            let fixed = self.fixed_area.checked_add(group.area)?;
            let fits = |i| sheets(used, log_t, fixed.checked_add(*self.variable.get(i)?)?);
            let mut i = group.baseline;
            if fits(i) != Some(least) {
                continue;
            }
            let mut point = *self.frontier.get(i)?;
            while let Some(&next) = self.frontier.get(i + 1) {
                if !Upgrade::worth(
                    u32::from(next.1 - point.1),
                    u32::from(point.0 - next.0),
                    records,
                ) || fits(i + 1) != Some(least)
                {
                    break;
                }
                i += 1;
                point = next;
            }
            // Reuse the allocation, never the preceding probe's order.
            let index = group
                .orders
                .iter()
                .position(|(p, _)| p.is_none() || *p == Some(point))
                .unwrap_or(group.orders.len());
            if index == group.orders.len() {
                group.orders.push((None, PlacementInput::default()));
            }
            let needs_init = group.orders.get(index)?.0.is_none();
            if needs_init {
                group.sync_prefix(&self.prefix, self.prefix_gen)?;
                let leading = Group::leading(&group.prefix);
                let choices = [&leading, family].map(|family| Choice {
                    family,
                    point,
                    wider: &[],
                });
                let (key, input) = group.orders.get_mut(index)?;
                input.reset(choices.iter().copied());
                *key = Some(point);
            }
            let (_, input) = group.orders.get_mut(index)?;
            let (log_committed_sheets, log_rows) = if aligned && input.word_checks.is_empty() {
                if candidate.mixed.as_ref().is_some_and(|m| m.matches(input)) {
                    continue;
                }
                match input
                    .place_unmixed_into(
                        &candidate.site,
                        used,
                        log_t,
                        &mut self.free,
                        &mut self.scratch_rects,
                    )
                    .ok()?
                {
                    ControlFlow::Continue(dims) => dims,
                    ControlFlow::Break(through) => {
                        let mixed = candidate.mixed.get_or_insert_with(|| Mixed {
                            through,
                            head: Vec::new(),
                        });
                        mixed.through = through;
                        mixed.head.clear();
                        mixed.head.extend(
                            input
                                .segments
                                .iter()
                                .copied()
                                .filter(|s| s.exponent >= through),
                        );
                        continue;
                    }
                }
            } else {
                input.place_into(
                    &candidate.site,
                    &mut self.free,
                    &mut self.scratch_rects,
                    &mut self.alt_rects,
                )?
            };
            if log_committed_sheets != least {
                return None;
            }
            let cost = (
                1u64 << log_committed_sheets,
                input.mixed_words_rects(&candidate.layout, &self.scratch_rects, log_t),
                !input.aligned_rects(&self.scratch_rects),
            );
            // Candidates are sorted by the complete native key.
            if best.as_ref().is_none_or(|prior| cost < prior.cost) {
                std::mem::swap(&mut self.scratch_rects, &mut self.best_rects);
                best = Some(Winner {
                    cost,
                    candidate_idx,
                    log_committed_sheets,
                    log_rows,
                    chunks: point.0,
                });
                if cost.1 == 0 && !cost.2 {
                    break;
                }
            }
        }
        let Winner {
            cost: (_, mixed_words, misaligned),
            candidate_idx,
            log_committed_sheets,
            log_rows,
            chunks,
        } = best?;
        let layout = self.candidates.get(candidate_idx)?.layout.clone();
        let placement = Placement::from_parts(
            log_committed_sheets,
            log_rows,
            self.best_rects.clone(),
        );
        Some(UnifiedPlan {
            layout,
            placement,
            pointer_chunks: vec![None, Some(chunks)],
            mixed_words,
            misaligned,
        })
    }
}
