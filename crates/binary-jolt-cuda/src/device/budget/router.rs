use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{Bytecode, Layout};
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bridge::slots::SlotsShape;
use binary_jolt_verifier::statement::FamilyDescriptor;

use super::{Shape, StreamArtifacts, EXPAND, OUTER, ROUTER_CYCLES, ROUTER_SLOTS};
use crate::backend::{CrossingPrefix, CyclesLayout, RouterLayouts, SlotsLayout};
use crate::device::schedule::router_cycles::HostedCyclesCapacity;
use crate::device::schedule::router_slots::CrossingUploadLayout;
use crate::device::schedule::ScheduleError;

/// The exit fields after `c_native` of the slot shape's exit (`c_mem`, then
/// one delta per ported Xbigint class and Keccak partition).
pub(crate) fn family_prefix_shares(families: &FamilyDescriptor) -> usize {
    SlotsShape::exit(families).width() - 1
}

impl Shape {
    /// Declares the slot batch for this program. An occupied prefix has
    /// `prefix_members` gathers with at most `prefix_pairs` factor pairs in total.
    pub fn router_slots(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        prefix_members: usize,
        prefix_pairs: usize,
    ) -> Result<(), ScheduleError> {
        self.router_slots_with_shares(layout, bytecode, prefix_members, prefix_pairs, 0)
    }

    /// Declares the slot batch with `prefix_shares` port-prefix exit fields
    /// (`c_mem` and per-provider deltas) absorbed after `c_native`.
    pub fn router_slots_with_shares(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        prefix_members: usize,
        prefix_pairs: usize,
        prefix_shares: usize,
    ) -> Result<(), ScheduleError> {
        self.declare_router_slots(
            layout,
            bytecode,
            prefix_members,
            prefix_pairs,
            prefix_shares,
            false,
            None,
        )
    }

    /// Declares the slot batch matching `families.has_straddle_load()` and
    /// `prefix_shares` port-prefix exit fields. When `families` carries occupied
    /// straddles, also declares crossing bitmap upload tables so resident Z3
    /// routers can stage crossing bitmaps when Z2 history has not already published them.
    pub fn router_slots_for_families(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        families: &FamilyDescriptor,
        prefix_members: usize,
        prefix_pairs: usize,
        prefix_shares: usize,
    ) -> Result<(), ScheduleError> {
        self.router_slots_for_families_with_artifacts(
            layout,
            bytecode,
            families,
            prefix_members,
            prefix_pairs,
            prefix_shares,
            None,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "explicit slot layout capacities")]
    pub(super) fn router_slots_for_families_with_artifacts(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        families: &FamilyDescriptor,
        prefix_members: usize,
        prefix_pairs: usize,
        prefix_shares: usize,
        artifacts: Option<&mut StreamArtifacts>,
    ) -> Result<(), ScheduleError> {
        self.declare_router_slots(
            layout,
            bytecode,
            prefix_members,
            prefix_pairs,
            prefix_shares,
            families.has_straddle_load(),
            artifacts,
        )?;
        if let Some(placement) = families.integer_placement().filter(|p| p.live() != 0) {
            self.routers.integer_cycles =
                Some(self.table(placement.live() as usize, EXPAND..=ROUTER_CYCLES)?);
        }
        for kind in Family::ALL {
            let slot = kind as usize;
            if families.straddle_records()[slot].is_none() {
                continue;
            }
            let invalid = |_| ScheduleError::at(0, Failure::TableShape);
            let tiles = families.straddle_tiles(kind).map_err(invalid)?;
            let entries = tiles
                .scalar_tiles(kind)
                .map_err(|_| ScheduleError::at(0, Failure::TableShape))?;
            let count = entries.iter().map(|t| 1usize << t.log_size).sum::<usize>();
            if count != 0 {
                let banks = 3 + 2 * slot;
                let factors = entries
                    .iter()
                    .map(|t| {
                        let split = t.log_size / 2;
                        (1usize << split) + (1usize << (t.log_size - split))
                    })
                    .sum();
                self.routers.crossing_prefix[slot] = Some(CrossingPrefix {
                    calls: self.table(2 * count.next_multiple_of(4), EXPAND..=ROUTER_CYCLES)?,
                    words: self.table(count * banks, EXPAND..=ROUTER_SLOTS)?,
                    factors: self.table(factors, OUTER..=ROUTER_SLOTS)?,
                    sums: self.table(entries.len() * banks * 64, OUTER..=ROUTER_SLOTS)?,
                });
                let id = self.table(count, EXPAND..=ROUTER_CYCLES)?;
                self.routers.crossing_cycles[slot] = Some((id, count));
            }
        }
        if (layout.configuration().zicclsm()
            || families.straddle_records().iter().any(Option::is_some))
            && self.routers.crossings.is_none()
        {
            self.router_crossings()?;
        }
        Ok(())
    }

    /// Declares crossing load/store bitmap and fault-latch upload tables for
    /// resident `router.slots` and `router.cycles` Zicclsm execution.
    pub fn router_crossings(&mut self) -> Result<(), ScheduleError> {
        if self.routers.crossings.is_some() {
            return Err(ScheduleError::Declared("router.crossings"));
        }
        self.routers.crossings = Some(self.declaring(CrossingUploadLayout::declare)?);
        Ok(())
    }

    #[expect(clippy::too_many_arguments, reason = "explicit slot layout capacities")]
    fn declare_router_slots(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        prefix_members: usize,
        prefix_pairs: usize,
        prefix_shares: usize,
        straddle_load: bool,
        artifacts: Option<&mut StreamArtifacts>,
    ) -> Result<(), ScheduleError> {
        if self.routers.slots.is_some() {
            return Err(ScheduleError::Declared("router.slots"));
        }
        self.routers.slots = Some(self.declaring(|shape| {
            SlotsLayout::declare_with_shares(
                shape,
                layout,
                bytecode,
                prefix_members,
                prefix_pairs,
                prefix_shares,
                straddle_load,
                artifacts,
            )
        })?);
        Ok(())
    }

    pub(crate) fn router_layouts(&self) -> &RouterLayouts {
        &self.routers
    }

    /// Declares the cycle batch for these native and hosted member geometries.
    /// Each hosted declaration supplies its exact wire width and table capacities.
    pub fn router_cycles(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        families: &FamilyDescriptor,
        hosted: &[HostedCyclesCapacity],
    ) -> Result<(), ScheduleError> {
        self.router_cycles_with_artifacts(layout, bytecode, families, hosted, None)
    }

    pub(super) fn router_cycles_with_artifacts(
        &mut self,
        layout: &Layout,
        bytecode: &Bytecode,
        families: &FamilyDescriptor,
        hosted: &[HostedCyclesCapacity],
        artifacts: Option<&mut StreamArtifacts>,
    ) -> Result<(), ScheduleError> {
        if self.routers.cycles.is_some() {
            return Err(ScheduleError::Declared("router.cycles"));
        }
        self.routers.cycles = Some(self.declaring(|shape| {
            CyclesLayout::declare(shape, layout, bytecode, families, hosted, artifacts)
        })?);
        Ok(())
    }
}
