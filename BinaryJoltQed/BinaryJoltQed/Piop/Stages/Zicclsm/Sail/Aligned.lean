import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.CrossingRows

/-!
# Record capacity from the replay, with the admitted alignment

`zicclsm_fitsCapacity_of_replay` takes the alignment of the lowest RAM address as a premise.
Admission checks it (`ZicclsmAdmitted.ramAligned`), so an admitted instance needs only the replay
and the record facts.

## Main results

* `ZicclsmAdmitted.fitsCapacity_of_replay`: a mask-2 Sail run that replays the trace of an
  admitted instance fits every record capacity.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Rv64i (Program)
open ZicclsmAdmitted (CensusMatchesHeader SailStepsReplayRows)

/-- **A mask-2 Sail run that replays the trace of an admitted instance fits every record
capacity**: `zicclsm_fitsCapacity_of_replay` with the alignment that admission checks
(`crates/binary-jolt-arith/src/layout.rs:471-473`). -/
theorem ZicclsmAdmitted.fitsCapacity_of_replay (adm : ZicclsmAdmitted)
    (bits : adm.layout.BitTable) (rows : StraddleRows) {cfg : Bytecode.Configuration} {logT : ℕ}
    (header : Spec.Epoch1.Header cfg logT) (bitzPlan : Option Spec.BitzPlan) {source : Program}
    (admits : source.Admits false) {n : ℕ} (hn : n ≤ 2 ^ adm.layout.logT)
    {states : Fin (n + 1) → SailState} (link : StraddleKeyLinkHolds adm bits rows)
    (cover : StraddleCoverageHolds adm bits rows) (tiles : CensusMatchesHeader adm header)
    (replay : SailStepsReplayRows adm bits hn source states) :
    Spec.Epoch1.FitsCapacity header bitzPlan source states :=
  zicclsm_fitsCapacity_of_replay adm bits rows header bitzPlan admits hn link cover tiles
    adm.ramAligned replay

end BinaryJoltQed.Piop.Stages
