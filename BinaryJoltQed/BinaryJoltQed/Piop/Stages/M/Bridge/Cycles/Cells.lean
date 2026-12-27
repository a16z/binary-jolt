import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Link
import BinaryJoltQed.Spec.Defs.Machine

/-!
# The bridge's cells without straddle records

The cell link of the RV64IM bridge (`M.bridgeCell_eq_router`) assumes that the bridge decodes
no straddle record (`M.NoStraddleRecords`): with a straddle record the bridge's `RamPre` adds the
record increments to the native read, and the RV64IM `RamRead` cell does not. RV64IM has no
straddle family: `router.cycles` hosts one member per occupied straddle family
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::members`, lines
138-147), and the header declares the slots of a straddle family only in the Zicclsm domain
(`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs:22-35`, `record_type`).

The bridge view at the stage layer does not say where its straddle records come from: they are a
field of the view. The configured plan builds the view with the records that the machine decodes
from the committed sheets, `Spec.Instance.decodeStraddle`, and records that fact as
`Matches.records`. That decoder reads, for each straddle family, the slots that the header
declares for it, so it decodes nothing when the header declares no slot
(`Spec.Instance.decodeStraddle_eq_nil`). This file proves that fact and states the cell links
under it: a view whose straddle records are decoded by such an instance decodes none
(`M.noStraddleRecords_of_decoded`).

## Main statements

* `Spec.Instance.decodeStraddle_eq_nil`: with no declared straddle slot the decoder is empty.
* `M.noStraddleRecords_of_decoded`: the view then decodes no straddle record.
* `M.bridgeCell_eq_router_of_decoded`, `M.bridgeGatherWords_eq_router_of_decoded`: the cell links
  under these two facts.
-/

noncomputable section

namespace BinaryJoltQed.Spec.Instance

/-- **With no declared straddle slot the machine decodes no straddle record**: the decoder reads
the slots `0, …, familySlots f − 1` of each family `f`, so it returns the empty list on every
committed witness when the header declares no slot for either family.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
theorem decodeStraddle_eq_nil {shape : Shape} (inst : Instance shape)
    (empty : ∀ family, inst.header.familySlots family = 0) (witness : Sheets shape) :
    inst.decodeStraddle witness = [] := by
  simp only [decodeStraddle, empty, List.range_zero, List.filterMap_nil, List.flatMap_eq_nil_iff,
    implies_true]

end BinaryJoltQed.Spec.Instance

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

open Integer.Bridge (BridgeView CoverageOutput)

variable {O : OracleBundle} (view : BridgeView O) {shape : Spec.Shape}
  (inst : Spec.Instance shape) (read : O.Data → Spec.Instance.Sheets shape)

/-- **A view decoded by an instance with no straddle slot decodes no straddle record**: when the
view's straddle records are those that `inst` decodes from the sheets `read d`, and the header of
`inst` declares no straddle slot, the view's list is empty on every committed data `d`. -/
theorem noStraddleRecords_of_decoded (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (empty : ∀ family, inst.header.familySlots family = 0) (d : O.Data) :
    NoStraddleRecords view d := by
  show view.straddles d = []
  rw [decoded]
  exact inst.decodeStraddle_eq_nil empty (read d)

/-- **The gather's native cells are the router cells at $r_3$**, for a view whose straddle records
are decoded by an instance whose header declares no straddle slot: `bridgeCell_eq_router` with its
no-straddle premise discharged by `noStraddleRecords_of_decoded`. -/
theorem bridgeCell_eq_router_of_decoded
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (empty : ∀ family, inst.header.familySlots family = 0)
    (y : RouterCyclesInput (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data) (x : Fin 17 → F128)
    (hx : y.pending.bitPoint = slice x 0 6) (r : Fin view.logT → F128) (e : BridgeGatherCell) :
    mleAt r (cycleTable view.logT ((bridgeCycleSources view).cell y d e)) =
      (bridgeCycleRouters view).honest d x r e.routerCell :=
  bridgeCell_eq_router view y d x hx (noStraddleRecords_of_decoded view inst read decoded empty d)
    r e

/-- **The cells of the gather's terminal are the router cells**, for a view whose straddle records
are decoded by an instance whose header declares no straddle slot. -/
theorem bridgeGatherWords_eq_router_of_decoded
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (empty : ∀ family, inst.header.familySlots family = 0)
    (y : SlotsPrefixOutput view.logT (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) Unit) (d : O.Data) (r : Fin view.logT → F128) :
    ((bridgeCycleSources view).gather.honestWords
        (y.rv64imCyclesInput (n := view.sourceCount)).2 r d).1 =
      fun e => (bridgeCycleRouters view).honest d y.x r e.routerCell :=
  bridgeGatherWords_eq_router view y d (noStraddleRecords_of_decoded view inst read decoded empty d)
    r

end M

end BinaryJoltQed.Piop.Stages
