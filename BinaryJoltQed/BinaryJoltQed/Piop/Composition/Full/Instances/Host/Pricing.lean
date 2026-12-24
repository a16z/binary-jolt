import BinaryJoltQed.Piop.Composition.Full.Instances.Host.EarlyPricing
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Layout
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Span.ReductionRows

/-!
# The host layout's segments are priced by their rows

Each segment of a stage whose wire is a library script draws exactly its rows
(`scriptedSegments_exactlyPricedBy`, `mFrontSegment_exactlyPricedBy`,
`bigintFrontSegment_exactlyPricedBy`). The front and the outer stage need inputs that agree
with the ledger's front (`FrontInputs.Agrees`, `OuterInputs.Agrees`), and the cycle batch a link
phase that draws the ledger's link coordinates (`LinkPhaseAgrees`). The front's wire runs at
`m.front` and `bigint.front`; it draws the front's rows at the one of the two that the stage
table runs, `m.front` without Xbigint and `bigint.front` with it.

After the member coefficients, the cycle reduction runs its host batch: the batching
coefficients and one challenge per Sum-check round. `ReductionHostRowsPriced` says that each of
these draws errs at most as its ledger row. This file states it at the view and batch shape of
`hostedLayout` and the ledger of the layout's parts.

One premise remains: the admitted round degree is at most the ledger's. It holds when the
admitted chunk widths are the ledger's (`admitted_degree_le_ledger`, under the placement's
native layout).

## Main results

* `scriptedSegments_exactlyPricedBy`: the segments from `bigint.registration` to
  `spartan.outer` and from `router.slots` to `product.preparation` draw exactly their rows.
* `mFrontSegment_exactlyPricedBy`, `bigintFrontSegment_exactlyPricedBy`: so does the front.
* `hostedLayout_reductionHostRowsPriced`: the host batch's draws cost at most their rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Ledger.Full (FullShape)
open Reduce.Cycles (TableView)
open Schedule (Stage)

section Segments

variable (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
  (view : TableView admitted O) {s : Shape} (w : StageWires s)

/-- **Each segment of a stage with a scripted wire draws exactly its rows**, at the stages
`bigint.registration`, `keccak.native`, `keccak.ram`, `spartan.outer`, `router.slots`,
`router.cycles`, `bytecode.challenges`, `keccak.records` and `product.preparation`.

* `outer` says that the outer inputs agree with the ledger's front and outer members.
* `link` says that the cycle batch's link phase draws the ledger's link coordinates. -/
theorem scriptedSegments_exactlyPricedBy (outer : w.outer.Agrees full)
    (link : LinkPhaseAgrees full w.phase) {st : Stage}
    (scripted : st ∈ [.bigintRegistration, .keccakNative, .keccakRam, .spartanOuter,
      .routerSlots, .routerCycles, .bytecodeChallenges, .keccakRecords, .productPreparation]) :
    ∀ seg ∈ stageSegments full view w st, ExactlyPricedBy seg.1 seg.2 := by
  intro seg mem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at scripted
  rcases scripted with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [stageSegments, List.mem_singleton] at mem <;> subst mem <;>
    simp only [FullShape.layoutRows, FullShape.streamAtRead, FullShape.portBatchRows,
      reduceCtorEq, ↓reduceIte, or_self]
  · exact registrationWire_exactlyPricedBy full
  · exact keccakNativeWire_exactlyPricedBy full
  · exact keccakRamWire_exactlyPricedBy full
  · exact outerWire_exactlyPricedBy full _ outer
  · exact routerSlotsWire_exactlyPricedBy full _ _
  · exact routerCyclesWire_exactlyPricedBy full _ link
  · exact bytecodeChallengesWire_exactlyPricedBy full
  · exact keccakRecordsWire_exactlyPricedBy full
  · exact productPreparationWire_exactlyPricedBy full

/-- **Without Xbigint, the segment of `m.front` draws exactly its rows**, the M front's, at front
inputs that agree with the ledger's front.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:123` (`read_body`) -/
theorem mFrontSegment_exactlyPricedBy (off : full.xbigint = false)
    (front : w.front.Agrees full) :
    ∀ seg ∈ stageSegments full view w .mFront, ExactlyPricedBy seg.1 seg.2 := by
  intro seg mem
  simp only [stageSegments, List.mem_singleton] at mem
  subst mem
  simp only [FullShape.layoutRows, FullShape.streamAtRead, FullShape.portBatchRows,
    FullShape.stageRows, reduceCtorEq, ↓reduceIte, or_self, off, Bool.false_eq_true]
  exact frontWire_exactlyPricedBy full _ front

/-- **With Xbigint, the segment of `bigint.front` draws exactly its rows**, the arithmetic
front's, at front inputs that agree with the ledger's front.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`) -/
theorem bigintFrontSegment_exactlyPricedBy (on : full.xbigint = true)
    (front : w.front.Agrees full) :
    ∀ seg ∈ stageSegments full view w .bigintFront, ExactlyPricedBy seg.1 seg.2 := by
  intro seg mem
  simp only [stageSegments, List.mem_singleton] at mem
  subst mem
  simp only [FullShape.layoutRows, FullShape.streamAtRead, FullShape.portBatchRows,
    FullShape.stageRows, reduceCtorEq, ↓reduceIte, or_self, on]
  exact frontWire_exactlyPricedBy full _ front

end Segments

/-- **The cycle reduction's host batch is priced by the ledger at the host layout**, when the
admitted round degree is at most the ledger's (`degree`). The batching coefficients cost the
error of their row. Each round costs the admitted degree over the field size, at most its row's.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`) -/
theorem hostedLayout_reductionHostRowsPriced (parts : Shape → LedgerInputParts)
    (red : ReductionInputs) (wires : ∀ s, StageWires s) (s : Shape)
    (degree : Verifier.Stages.Reduce.Cycles.degree (red.admitted s) ≤
      (s.ledgerShape (s.ledgerInputs (parts s))).base.reduceDegree) :
    ReductionHostRowsPriced ((hostedLayout parts red wires).view s)
      ((hostedLayout parts red wires).shape s) (s.ledgerShape (s.ledgerInputs (parts s))) :=
  reductionHostRowsPriced _ _ _ degree

end BinaryJoltQed.Piop.Composition.Full
