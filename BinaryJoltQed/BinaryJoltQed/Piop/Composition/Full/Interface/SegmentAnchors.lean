import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Addons
import BinaryJoltQed.Piop.Composition.Full.Interface.Decomposition

/-!
# The schedule's add-on tables read off the decomposition

The schedule names the stage where each exchange position runs (`ExchangePosition.anchor`), the
position that runs at each stage (`Stage.anchorOf?`) and the stages that the add-ons cover
(`Stage.addonOwned`). Each is a separate table. This file shows that each table is a projection
of the one decomposition `hostSegments`. So the tables agree with each other and with the ledger
sections of the decomposition.

## Main results

* `ExchangePosition.anchor_eq_segmentStage`: the anchor of a position is its segment's stage.
* `hostSegments_anchorOf`: the position that runs at a stage is its segment's.
* `hostSegments_addonOwned`: the add-on stages are the segments that are not the host's.
-/

namespace BinaryJoltQed.Piop.Composition.Full

open Schedule (Stage)

/-- **The anchor of a position is the stage of its segment.** -/
theorem ExchangePosition.anchor_eq_segmentStage (p : ExchangePosition) :
    p.anchor = p.segmentStage := by
  cases p <;> rfl

/-- **The position that runs at a stage is the one its segment names.** -/
theorem hostSegments_anchorOf :
    ∀ e ∈ hostSegments, e.stage.anchorOf? = e.part.exchange? := by
  decide

/-- **The add-on stages are the segments that are not the host's.** -/
theorem hostSegments_addonOwned :
    ∀ e ∈ hostSegments, e.stage.addonOwned = e.part.isAddon := by
  decide

end BinaryJoltQed.Piop.Composition.Full
