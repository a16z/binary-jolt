import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Addons
import BinaryJoltQed.Piop.Composition.Full.Interface.Decomposition

/-!
# The schedule's add-on tables read off the decomposition

The schedule lists the exchanges that may run at each stage (`Stage.exchanges`) and the stages
that the add-ons cover (`Stage.addonOwned`). Each is a separate table. This file shows that both
agree with the one decomposition `hostSegments`.

## Main definitions

* `StagePart.position?`: the exchange position a stage belongs to, if it is an add-on stage.

## Main results

* `hostSegments_stageExchanges`: every exchange that may run at a stage belongs to that stage's
  position in the decomposition.
* `ExchangePosition.segmentStage_exchanges`: some exchange of each position may run at its anchor.
* `hostSegments_addonOwned`: the add-on stages are the segments that are not the host's.
-/

namespace BinaryJoltQed.Piop.Composition.Full

open Schedule (Stage)

/-- **The exchange position that a stage belongs to.** An anchor and a carried stage belong to
their position. A host stage belongs to none. -/
def StagePart.position? : StagePart → Option ExchangePosition
  | .host => none
  | .exchanges p | .carried p => some p

/-- **Each exchange that may run at a stage belongs to that stage's position.** So an exchange of
the position `p` runs only in the run of stages that the decomposition gives to `p`. -/
theorem hostSegments_stageExchanges :
    ∀ e ∈ hostSegments, ∀ ap ∈ e.stage.exchanges, e.part.position? = some ap.2 := by
  decide

/-- **Some exchange of each position may run at its anchor stage.** -/
theorem ExchangePosition.segmentStage_exchanges (p : ExchangePosition) :
    p ∈ p.segmentStage.exchanges.map Prod.snd := by
  cases p <;> decide

/-- **The add-on stages are the segments that are not the host's.** -/
theorem hostSegments_addonOwned :
    ∀ e ∈ hostSegments, e.stage.addonOwned = e.part.isAddon := by
  decide

end BinaryJoltQed.Piop.Composition.Full
