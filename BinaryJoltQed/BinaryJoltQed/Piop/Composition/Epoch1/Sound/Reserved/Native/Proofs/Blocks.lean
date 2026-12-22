import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Native.Blocks
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Native.Proofs.Memory.Report
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Native.Proofs.Outer.Block
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Native.Proofs.Slots.Assembly
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.BatchPoly

/-!
# Assembling the native certificate of the reserved reader

The five blocks of `ReservedNative` give `ReservedExtraction.NativeBlock`. The proof follows
`Obligations.localIdentities_of_blocks`. If the integer clause fails, the initial test holds
and any tree serves. Otherwise take the first group that fails, in the order reduction,
outer, bytecode, slots and cycles, memory. Its block applies, because the clause and every
earlier group hold, and its tree rejects the sheets.

The reduction and bytecode blocks follow from `ReservedExtraction.BatchPoly.batch_facts_checked`.
The outer block follows from `OuterBlock.outer_checked`, the slot and cycle block from
`SlotAssembly.slot_cycle_checked` and the memory block from `MemoryReport.memory_checked`.

## Main results

* `integerClauseHolds_of_reserved`: on the reserved branch, the integer clause is the integer
  group of `Obligations`.
* `nativeBlock_of_blocks`: the five blocks give `ReservedExtraction.NativeBlock`.
* `outerBlock`, `reductionBlock`, `bytecodeBlock`, `slotCycleBlock` and `memoryBlock`: the five
  blocks at the zero record pointer and the zero crossing route.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedNative

open Spec.Epoch1 (Instance Shape)
open Commitment (Bundle)
open Router.Slots (Checked)
open UnreservedVerifier (Route)
open ReservedExtraction (ReservedClause reservation NativeBlock)
open Obligations (LaneResidualZero ChunksHold BytecodeHolds SlotCycleHolds LanesHold
  MemoryHolds IntegerClauseHolds lanesHold_of_residual identitiesRelation_of_groups)
open private Obligations.held from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Proofs.Obligations

variable {s : Shape} (on : s.placement.integer ≠ none)

/-- **The integer clause is the integer group.** On the reserved branch, `ReservedClause` at
the placement's reservation gives `Obligations.IntegerClauseHolds`.

The integer group matches on the reservation of the placement. The premise `on` selects its
`some` branch, whose text is that of `ReservedClause`. -/
theorem integerClauseHolds_of_reserved {i : Instance s} {sheets : s.Sheets}
    (clause : ReservedClause i sheets (reservation on)) : IntegerClauseHolds i sheets := by
  have reserved : i.frame.placement.integer = some (reservation on) :=
    (Option.some_get _).symm
  unfold IntegerClauseHolds
  dsimp only
  split
  · next m same =>
    obtain rfl : m = reservation on := Option.some.inj (same.symm.trans reserved)
    exact clause
  · next same => exact absurd (same.symm.trans reserved) (by simp)

variable {on} {π : ℕ → ℕ} {ρ : Route}

/-- **The five blocks give the native certificate.** Let every block hold at every instance and
sheet datum. Then `ReservedExtraction.NativeBlock` holds for the same pointer and route.

The initial test is an implication from the integer clause. If the clause fails, the test
holds, and a tree that keeps a true state serves. Otherwise the proof splits on the first group
that fails, as in `Obligations.localIdentities_of_blocks`. The reduction block comes first,
because it has no premise and the outer block assumes its conclusion. The lane rows come from
`Obligations.lanesHold_of_residual` before the memory block. If no group fails, the memory
block's tree serves, with a true state. The clause itself gives the integer group.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem nativeBlock_of_blocks
    (outer : ∀ i d, OuterBlock on π ρ i d) (reduction : ∀ i d, ReductionBlock on π ρ i d)
    (bytecode : ∀ i d, BytecodeBlock on π ρ i d) (slots : ∀ i d, SlotCycleBlock on π ρ i d)
    (memory : ∀ i d, MemoryBlock on π ρ i d) :
    NativeBlock on π ρ := by
  intro i d
  change ReservedChecked on π ρ i d
    (ReservedClause i d.2 (reservation on) → SheetExtraction.identitiesRelation i d.2)
  by_cases clause : ReservedClause i d.2 (reservation on)
  swap
  · exact Obligations.held.weaken (fun _ h => (clause h).elim) fun _ _ h => h
  have reject {A : Prop} (false : ¬A) (cert : ReservedChecked on π ρ i d A) :
      ReservedChecked on π ρ i d
        (ReservedClause i d.2 (reservation on) → SheetExtraction.identitiesRelation i d.2) :=
    cert.weaken (fun h => (false h).elim) fun _ _ h => h
  by_cases c : ChunksHold i d.2
  swap
  · exact reject c (reduction i d)
  by_cases r : LaneResidualZero i d
  swap
  · exact reject r (outer i d c)
  by_cases b : BytecodeHolds i d.2
  swap
  · exact reject b (bytecode i d)
  by_cases sl : SlotCycleHolds i d.2
  swap
  · exact reject sl (slots i d clause r c b)
  have l : LanesHold i d.2 := lanesHold_of_residual i d r c b sl
  exact (memory i d clause r c b sl l).weaken
    (fun m _ => identitiesRelation_of_groups i d.2 c b sl l m
      (integerClauseHolds_of_reserved on clause))
    fun _ _ h => h

variable (on)

/-! ### The five blocks at the public defaults -/

-- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
-- hosts the sparse members with the native zero claim in one batch after the sparse draw.
/-- **The joint outer batch tests the lane residuals.** Take a shape with an M reservation. Use
the zero record pointer and the zero crossing route. Given one-hot chunks, the reserved reader
rejects sheets with a nonzero lane residual.

Read the statement as `OuterBlock` at every instance and sheet datum. Its price is
`reservedRate on`. The premise of one-hot chunks comes from `reductionBlock`. The later batches
need it to reject a false sparse member output.

The proof should follow `Obligations.outerBlock_of_continuation`. The joint batch
`CoverageJoin.joint` is `Hosted.hostProtocol` on `routedPart` of `jointWitness`, with the
sparse members. `PackedInput.Input` and `FrontPacking.Selected` identify `jointWitness` on the
packed data with `IndexedOuter.witness`. `Hosted.host_round_by_round_sound` replaces the
zero-member host step of `OuterLaneRecovery.checked_run`.

The members have independent weights. A false member output can cancel a false native value.
For uniform weights this has probability at most one over the field size. Otherwise some
output of the batch is false. The continuation must then reject every false
output: the native slot input and the sparse reports. It must also recover the pending
auxiliary partials. That continuation is `ReboundCoverage.afterReport`. Its slot input uses the
placed routing `CoveredCycles.routing`. The evaluation equations are `SparseReport.run_eval`,
`PackedInput.mapped_eval` and `CommonSchedule.spec_eq`.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
theorem outerBlock : ∀ i d, OuterBlock on (fun _ => 0) UnreservedVerifier.zeroRoute i d :=
  fun i d chunks => OuterBlock.outer_checked on _ _ i d chunks

-- CHECK: crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream
-- opens the trace sheet, the record columns and any auxiliary column at the last point.
/-- **The reserved reduction and opening batches test the one-hot chunks.** Take a shape with an
M reservation. At the public defaults, the reserved reader rejects sheets whose chunk columns
are not one-hot.

Read the statement as `ReductionBlock` at every instance and sheet datum. It has no premise.
If the chunks are not one-hot, a fixed polynomial of the trace sheet is nonzero. The proof is
the first half of `ReservedExtraction.BatchPoly.batch_facts_checked`, which carries that
polynomial along the reserved wire.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem reductionBlock :
    ∀ i d, ReductionBlock on (fun _ => 0) UnreservedVerifier.zeroRoute i d := fun i d =>
  (ReservedExtraction.BatchPoly.batch_facts_checked on _ _ i d).weaken And.left
    fun _ _ h => h

-- CHECK: crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points
-- checks the entry PC; `check_public_halt` checks the terminal successor.
/-- **The reserved bytecode batch tests the entry PC and the final row.** Take a shape with an M
reservation at the public defaults. The reader rejects a wrong entry PC. If a final row exists,
it must match the panic flag.

Read the statement as `BytecodeBlock` at every instance and sheet datum. It has no premise.
A wrong entry PC is a fixed nonzero polynomial of the trace sheet. The halt check reads only
public data. If the program has a final row, that row must be a valid halt for the panic flag.
The proof is the second half of `ReservedExtraction.BatchPoly.batch_facts_checked`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem bytecodeBlock :
    ∀ i d, BytecodeBlock on (fun _ => 0) UnreservedVerifier.zeroRoute i d := fun i d =>
  (ReservedExtraction.BatchPoly.batch_facts_checked on _ _ i d).weaken And.right
    fun _ _ h => h

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
-- joins the M sources and reads with the crossing families in one cycle batch.
/-- **The reserved slot and cycle batches test the crossing records.** Take a shape with an M
reservation. At the public defaults, the reserved reader rejects sheets whose crossing records
break a key link, a value identity or the coverage identity. The integer clause and the earlier
groups are premises.

Read the statement as `SlotCycleBlock` at every instance and sheet datum.

The slot gathers of this wire are the M gathers, then the crossing gathers
(`CoverageJoin.registered_eval`). The cycle batch is `IntegerHost.joinedCore` with the M sources
and reads. The reserved reader evaluates the same way at every crossing route
(`CoverageJoin.Joined.agree`). The proof may therefore use the route read from the sheets, as
the blocks of `CrossingObligations` do. It should split on `CrossingObligations.crossing_cases`
and `CrossingObligations.noCrossingCapacity_of_not`. In each case it should reuse the trees of
those blocks for the crossing part. The M advice check of `IntegerHost.reserved_path` uses
`BridgeView.otherCountTable`, which is zero. That check therefore leaves the crossing coverage
identity unchanged. -/
theorem slotCycleBlock :
    ∀ i d, SlotCycleBlock on (fun _ => 0) UnreservedVerifier.zeroRoute i d :=
  fun i d _ lanes chunks _ => SlotAssembly.slot_cycle_checked i d on _ _ lanes chunks

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify
-- runs the memory read and value batches after record preparation.
/-- **The reserved memory batches test the outputs, protected words and base words.** Take a
shape with an M reservation. At the public defaults, the reserved reader rejects sheets with
wrong outputs, a changed protected word or a base word out of range. The integer clause, the
earlier groups and the lane rows are premises.

Read the statement as `MemoryBlock` at every instance and sheet datum.

The memory read of this wire uses the port plan of the unreserved wire
(`Epoch1.readPlan (portGeometry i.frame)`), after record preparation. The proof should reuse
the memory trees of `CrossingObligations.memoryBlock_of_idle`, `memoryBlock_of_liveLoads`,
`memoryBlock_of_liveStores` and `memoryBlock_of_liveBoth`, and of
`NativeObligations.nativeMemoryBlock` at zero capacity. With loads in use and no store table,
the separation fact `ProjectedRead.ZeroOverlap` is needed again. -/
theorem memoryBlock : ∀ i d, MemoryBlock on (fun _ => 0) UnreservedVerifier.zeroRoute i d :=
  fun i d _ _ chunks _ slots lanes =>
    MemoryReport.memory_checked on _ _ i d chunks lanes slots

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedNative
