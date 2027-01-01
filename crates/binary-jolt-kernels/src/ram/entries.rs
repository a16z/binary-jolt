//! RAM entries in address-phase order: one per native access, occupied port
//! read and port write, with each run of native zero-address cycles between
//! writes merged into one entry. A phase sorts the entries by group, the
//! address bits above the phase, and keeps cycle order inside a group.

mod build;
mod plan;

use super::{retire_address_data, RamError, ZERO};
use crate::par::CycleChunks;
use crate::round::eq::eq_table;
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_utils::unsafe_allocate_zero_vec;
use plan::{Plan, Sink};
use rayon::prelude::*;
use std::ops::Range;

#[derive(Clone)]
pub(super) struct Group {
    pub(super) number: usize,
    pub(super) entries: Range<usize>,
    pub(super) stores: Range<usize>,
}

/// Entries bound through the earlier phases and ordered for the current one.
/// Each later phase has a plan, and each entry and store a route per later
/// phase: its slot inside its `(range, group)` interval there. Construction
/// assigns routes in cycle order. Consecutive entries with the same final
/// address may share a route when there are just two phases.
pub(super) struct Entries {
    pub(super) weights: Vec<F128>,
    pub(super) addresses: Vec<u32>,
    /// One for a store or a port write, the entries with an increment.
    pub(super) stores: Vec<u8>,
    /// One per store, in entry order.
    pub(super) increments: Vec<F128>,
    /// Per entry, the routes of the later phases, nearest first.
    routes: Vec<u32>,
    /// Per store, the same.
    store_routes: Vec<u32>,
    /// The current phase's plan, then each later phase's.
    plans: Vec<Plan>,
    pub(super) protection: Vec<(u32, F128)>,
    /// Within-run products by projected address, only in the final phase.
    diagonal: Vec<F128>,
    /// The previous phase's columns, which the next repartition overwrites.
    spare: Option<Columns>,
}

struct Columns {
    weights: Vec<F128>,
    addresses: Vec<u32>,
    stores: Vec<u8>,
    increments: Vec<F128>,
    routes: Vec<u32>,
    store_routes: Vec<u32>,
}
impl Columns {
    // Every slot is written once before it is read.
    fn new(entries: usize, stores: usize, later: usize) -> Self {
        Self {
            weights: unsafe_allocate_zero_vec(entries),
            addresses: unsafe_allocate_zero_vec(entries),
            stores: unsafe_allocate_zero_vec(entries),
            increments: unsafe_allocate_zero_vec(stores),
            routes: unsafe_allocate_zero_vec(entries * later),
            store_routes: unsafe_allocate_zero_vec(stores * later),
        }
    }

    /// One sink per `(range, group)` interval of `plan`, range-major.
    fn sinks<'a>(&'a mut self, plan: &Plan, later: usize) -> Vec<Sink<'a>> {
        let mut rest = Sink {
            weights: &mut self.weights,
            addresses: &mut self.addresses,
            stores: &mut self.stores,
            routes: &mut self.routes,
            increments: &mut self.increments,
            store_routes: &mut self.store_routes,
            cursor: 0,
            store_cursor: 0,
        };
        let (groups, ranges) = (plan.groups.len(), plan.ranges());
        let mut sinks = Vec::with_capacity(groups * ranges);
        for (entries, stores) in plan.intervals() {
            let (sink, tail) = rest.split(entries.len(), stores.len(), later);
            rest = tail;
            sinks.push(Some(sink));
        }
        let mut result = Vec::with_capacity(sinks.len());
        for range in 0..ranges {
            for group in 0..groups {
                result.extend(sinks[group * ranges + range].take());
            }
        }
        result
    }
}

/// `eq(r_cycle, j)` as one lookup in each of the low and high factor tables of
/// the cycle chunk geometry.
pub(super) struct CycleEq {
    geometry: CycleChunks,
    low: Vec<F128>,
    high: Vec<F128>,
}

impl CycleEq {
    pub(super) fn new(point: &[F128]) -> Result<Self, RamError> {
        let geometry = CycleChunks::new(point.len(), 0)?;
        let (low, high) = geometry.split_point(point)?;
        Ok(Self {
            geometry,
            low: eq_table(low, None),
            high: eq_table(high, None),
        })
    }

    #[inline]
    pub(super) fn at(&self, cycle: usize) -> F128 {
        self.low[cycle & (self.low.len() - 1)] * self.high[cycle >> self.geometry.low_bits()]
    }

    #[inline]
    pub(super) fn low_bits(&self) -> usize {
        self.geometry.low_bits()
    }

    #[inline]
    pub(super) fn low(&self) -> &[F128] {
        &self.low
    }

    #[inline]
    pub(super) fn high(&self) -> &[F128] {
        &self.high
    }
}

impl Entries {
    /// The route visits a single projected address. Keep all ordered pairs
    /// inside the run as the coefficient of its squared selector. Other
    /// runs see only the two totals, in the same chronological order.
    #[inline(never)]
    fn project_final(
        &self,
        sink: &mut Sink<'_>,
        entries: Range<usize>,
        stores: Range<usize>,
        bound: &[F128],
    ) -> F128 {
        let mut i = entries.start;
        let mut j = stores.start;
        let mut diagonal = F128Accumulator::default();
        while i < entries.end {
            let key = self.addresses[i];
            let route = self.routes[i];
            let slot = route as usize;
            let prev = j;
            let mut value = ZERO;
            let mut delta = ZERO;
            loop {
                let a = self.addresses[i] as usize;
                let w = bound[a & (bound.len() - 1)];
                let read = self.weights[i] * w;
                value += read;
                if prev != j {
                    diagonal.fmadd(delta, read);
                }
                if self.stores[i] != 0 {
                    delta += self.increments[j] * w;
                    j += 1;
                }
                i += 1;
                if i == entries.end || self.routes[i] != route {
                    break;
                }
            }
            sink.weights[slot] = value;
            sink.addresses[slot] = key;
            sink.stores[slot] = u8::from(j != prev);
            if j != prev {
                sink.increments[self.store_routes[prev] as usize] = delta;
            }
        }
        debug_assert_eq!(j, stores.end);
        diagonal.reduce()
    }

    pub(super) fn run_terms(&mut self, bind: Option<F128>) -> [F128; 2] {
        let c = &mut self.diagonal;
        if c.is_empty() {
            return [ZERO; 2];
        }
        if let Some(r) = bind {
            // For a square, the high and low factors are r^2 and 1+r^2.
            crate::simd::fold(c, r * r);
            c.truncate(c.len() / 2);
        }
        let (mut left, mut right) = (ZERO, ZERO);
        for &[x, y] in c.as_chunks::<2>().0 {
            left += x;
            right += y;
        }
        [left, left + right]
    }

    /// The current phase's groups in address order.
    pub(super) fn groups(&self) -> &[Group] {
        &self.plans[0].groups
    }

    /// The width in bits of the current phase and whether it is the last.
    pub(super) fn phase(&self, start: usize) -> (usize, bool) {
        (self.plans[0].shift - start, self.plans.len() == 1)
    }

    /// Binds the current phase and returns whether consecutive entries
    /// were combined while moving into the last phase.
    #[inline(never)]
    pub(super) fn repartition(&mut self, bound: &[F128], log_t: usize) -> bool {
        let previous = self.plans.remove(0);
        let start = previous.shift - bound.len().ilog2() as usize;
        let bound_mask = bound.len() - 1;
        let later = self.plans.len();
        let carried = later - 1;
        let plan = &self.plans[0];
        let [entries, stores] = plan.totals();
        let combined = entries < self.weights.len();
        debug_assert!(!combined || (start == 0 && self.spare.is_none() && later == 1));
        let mut columns = match self.spare.take() {
            Some(mut spare) => {
                spare.routes.truncate(self.weights.len() * carried);
                spare.store_routes.truncate(self.increments.len() * carried);
                spare
            }
            None => Columns::new(entries, stores, carried),
        };
        let shift = plan.shift - previous.shift;
        let mut sinks = columns.sinks(plan, carried);
        let parts: Vec<_> = sinks
            .par_chunks_mut(plan.groups.len())
            .enumerate()
            .map(|(range, sinks)| {
                let mut corrections = Vec::new();
                let single_target = plan.groups.len() == 1;
                for (source, group) in previous.groups.iter().enumerate() {
                    let (entries, stores) = previous.interval(source, range);
                    if entries.is_empty() {
                        continue;
                    }
                    let sink = if single_target {
                        &mut sinks[0]
                    } else {
                        &mut sinks[plan.slot(group.number >> shift)]
                    };
                    if combined {
                        corrections.push((
                            group.number,
                            self.project_final(sink, entries, stores, bound),
                        ));
                        continue;
                    }
                    let mut store = stores.start;
                    match (later, carried) {
                        (1, 0) => {
                            let addresses = &self.addresses[entries.clone()];
                            let routes = &self.routes[entries.clone()];
                            let weights = &self.weights[entries.clone()];
                            let flags = &self.stores[entries];
                            for i in 0..addresses.len() {
                                let address = addresses[i];
                                let factor = bound[(address as usize >> start) & bound_mask];
                                let slot = routes[i] as usize;
                                sink.weights[slot] = weights[i] * factor;
                                sink.addresses[slot] = address;
                                let is_store = flags[i];
                                sink.stores[slot] = is_store;
                                if is_store != 0 {
                                    let slot = self.store_routes[store] as usize;
                                    sink.increments[slot] = self.increments[store] * factor;
                                    store += 1;
                                }
                            }
                        }
                        (2, 1) => {
                            for index in entries {
                                let address = self.addresses[index];
                                let factor = bound[(address as usize >> start) & bound_mask];
                                let base = 2 * index;
                                let slot = self.routes[base] as usize;
                                sink.weights[slot] = self.weights[index] * factor;
                                sink.addresses[slot] = address;
                                let is_store = self.stores[index];
                                sink.stores[slot] = is_store;
                                sink.routes[slot] = self.routes[base + 1];
                                if is_store != 0 {
                                    let sbase = 2 * store;
                                    let slot = self.store_routes[sbase] as usize;
                                    sink.increments[slot] = self.increments[store] * factor;
                                    sink.store_routes[slot] = self.store_routes[sbase + 1];
                                    store += 1;
                                }
                            }
                        }
                        _ => {
                            for index in entries {
                                let address = self.addresses[index];
                                let factor = bound[(address as usize >> start) & bound_mask];
                                let route = &self.routes[index * later..(index + 1) * later];
                                let slot = route[0] as usize;
                                sink.weights[slot] = self.weights[index] * factor;
                                sink.addresses[slot] = address;
                                let is_store = self.stores[index];
                                sink.stores[slot] = is_store;
                                if carried > 0 {
                                    sink.routes[slot * carried..(slot + 1) * carried]
                                        .copy_from_slice(&route[1..]);
                                }
                                if is_store != 0 {
                                    let route =
                                        &self.store_routes[store * later..(store + 1) * later];
                                    let slot = route[0] as usize;
                                    sink.increments[slot] = self.increments[store] * factor;
                                    if carried > 0 {
                                        sink.store_routes[slot * carried..(slot + 1) * carried]
                                            .copy_from_slice(&route[1..]);
                                    }
                                    store += 1;
                                }
                            }
                        }
                    }
                }
                corrections
            })
            .collect();
        drop(sinks);
        if combined {
            self.diagonal = vec![ZERO; 1 << shift];
            for part in parts {
                for (i, x) in part {
                    self.diagonal[i] += x;
                }
            }
        }

        let old = Columns {
            weights: std::mem::replace(&mut self.weights, columns.weights),
            addresses: std::mem::replace(&mut self.addresses, columns.addresses),
            stores: std::mem::replace(&mut self.stores, columns.stores),
            increments: std::mem::replace(&mut self.increments, columns.increments),
            routes: std::mem::replace(&mut self.routes, columns.routes),
            store_routes: std::mem::replace(&mut self.store_routes, columns.store_routes),
        };
        if carried > 0 {
            self.spare = Some(old);
        } else {
            retire_address_data(log_t, old);
        }
        combined
    }
}
