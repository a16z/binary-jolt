import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Span.ReductionRows
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.TableShapes
import BinaryJoltQed.Piop.Composition.Full.Embedding.AdmittedLayout

/-!
# The cycle reduction at the native widths of an admitted statement

The cycle reduction's round degree is fixed by the chunk widths it reads, and the ledger prices
its rounds at the degree of the shape's placement widths (`Shape.ledgerBase`). The full frame
records the native widths that `check_layout` builds from the two exponents
(`Instance.layoutOf_eq`). The two agree exactly when the placement keeps the native layout.

Rust keeps it when no record placement replaces it: `FamilyDescriptor::with_retained_layout`
clones the native layout when no retained, straddle or Keccak family is live
(`crates/binary-jolt-verifier/src/statement.rs:295`), and the M placement runs only under M
without Xbigint (`crates/binary-jolt-verifier/src/statement/integer.rs:57`). Otherwise the
retained search (`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:742`) or the
M placement (`crates/binary-jolt-verifier/src/statement/integer.rs:81`) may select other chunk
counts, and the native widths are not the ledger's. So the agreement is a premise here,
`PlacementKeepsNativeLayout`.

## Main definitions

* `PlacementKeepsNativeLayout`: the shape's placement widths are the native layout.

## Main results

* `admitted_widths_eq_ledger`, `admitted_degree_le_ledger`: an admitted context at the frame's
  widths has the ledger's widths and round degree.
* `reductionHostRowsPriced_of_nativeLayout`: the host batch's draws cost at most their rows.
* `Schedule.HostBatches.reduceCycles_spanCheckedAt_of_nativeLayout`: the host's stage
  `reduce.cycles` is certified at its joint draw.
-/

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction
open Spec.Full.Epoch1 (Shape LedgerInputs Instance CommittedOracle)
open BinaryJoltQed.Full (InstructionSet)
open Ledger.Full (FullShape)
open Reduce.Cycles (TableView BatchShape reduceCyclesProtocolSpec ConfiguredInput CyclesOutput
  inputLanguage outputLanguage)

/-- **The shape's placement keeps the native layout**: its chunk widths are those that
`check_layout` builds from the shape's two exponents.

Unproved. It is a fact about the placement selection, not about admission. It holds when no
record placement replaces the native layout: no retained, straddle or Keccak family and no M
reservation. There `Mirrors.placeEmpty` takes `NativeLayout.default`, and the missing step is
that `NativeLayout.default` gives the widths of `layoutOf`. It fails in general: the retained
search and the M placement may select other chunk counts.
`crates/binary-jolt-verifier/src/statement.rs:295` (`FamilyDescriptor::with_retained_layout`),
`crates/binary-jolt-verifier/src/statement/integer.rs:81`
(`FamilyDescriptor::with_integer_capacities`) -/
def PlacementKeepsNativeLayout (s : Shape) : Prop :=
  Verifier.layoutOf s.logKBytecode s.logKRam.toNat = some s.core.widths

variable {I : InstructionSet} {oracle : CommittedOracle I} {s : Shape}

/-- **An admitted context at the frame's widths has the ledger's widths**, when the placement
keeps the native layout. The frame's widths are the native layout of the shape's exponents
(`Instance.layoutOf_eq`), and so are the placement's (`keeps`).
`crates/binary-jolt-verifier/src/statement.rs:496` (`check_layout`) -/
theorem admitted_widths_eq_ledger (x : Instance I oracle s) {admitted : Verifier.Admitted}
    (frame : admitted.widths = x.frame.widths) (keeps : PlacementKeepsNativeLayout s)
    (inputs : LedgerInputs) : admitted.widths = (s.ledgerShape inputs).base.widths :=
  frame.trans (Option.some.inj (x.layoutOf_eq.symm.trans keeps))

/-- **The admitted round degree is the ledger's**, under the premises of
`admitted_widths_eq_ledger`. The degree is a function of the widths.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`) -/
theorem admitted_degree_le_ledger (x : Instance I oracle s) {admitted : Verifier.Admitted}
    (frame : admitted.widths = x.frame.widths) (keeps : PlacementKeepsNativeLayout s)
    (inputs : LedgerInputs) :
    Verifier.Stages.Reduce.Cycles.degree admitted ≤ (s.ledgerShape inputs).base.reduceDegree :=
  le_of_eq (congrArg Verifier.Stages.Reduce.Cycles.degreeFor
    (admitted_widths_eq_ledger x frame keeps inputs))

/-- **The host batch's draws cost at most their ledger rows** at an admitted context at the
frame's widths, when the placement keeps the native layout. This is `reductionHostRowsPriced`
with its degree premise discharged.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`) -/
theorem reductionHostRowsPriced_of_nativeLayout (x : Instance I oracle s)
    {admitted : Verifier.Admitted} {B : OracleBundle} (view : TableView admitted B)
    (shape : BatchShape admitted) (inputs : LedgerInputs)
    (frame : admitted.widths = x.frame.widths) (keeps : PlacementKeepsNativeLayout s) :
    ReductionHostRowsPriced view shape (s.ledgerShape inputs) :=
  reductionHostRowsPriced view shape _ (admitted_degree_le_ledger x frame keeps inputs)

namespace Schedule

variable {σ : Type} {B : OracleBundle}

/-- **The host's stage `reduce.cycles` is certified at its joint draw** when it runs the cycle
reduction (`runs`) on an admitted context at the shape's trace exponent (`logT`) and the frame's
widths (`frame`), and the placement keeps the native layout (`keeps`). This is
`HostBatches.reduceCycles_spanCheckedAt_of_widths` at the shape's ledger, with its widths premise
derived from the frame's layout check.
`crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`),
`crates/binary-jolt-verifier/src/statement.rs:496` (`check_layout`) -/
theorem HostBatches.reduceCycles_spanCheckedAt_of_nativeLayout {J : Type}
    (x : Instance I oracle s) {admitted : Verifier.Admitted} (view : TableView admitted B)
    (shape : BatchShape admitted) (inputs : LedgerInputs) (host : HostBatches J B σ)
    (inputOf : J → σ → ConfiguredInput view shape) (merge : σ → CyclesOutput view shape → σ)
    (i : J) (d : B.Data) {pre post : σ → Prop}
    (logT : admitted.logT = s.logT) (frame : admitted.widths = x.frame.widths)
    (keeps : PlacementKeepsNativeLayout s)
    (runs : ReductionBatchRuns host view shape inputOf merge)
    (start : ∀ y, (inputOf i y, d) ∈ inputLanguage view shape → pre y)
    (finish : ∀ y z, post (merge y z) → (z, d) ∈ outputLanguage view shape) :
    (host.step .reduceCycles).SpanCheckedAt (s.ledgerShape inputs).reductionEvents
      [⟨reduceCyclesProtocolSpec view shape,
        jointSpan (1 + (reductionFamilyCounts (s.ledgerShape inputs)).countP (· ≠ 0)) _ _⟩]
      i d pre post :=
  HostBatches.reduceCycles_spanCheckedAt_of_widths view shape _ host inputOf merge i d logT
    (admitted_widths_eq_ledger x frame keeps inputs) runs start finish

end Schedule

end BinaryJoltQed.Piop.Composition.Full
