import BinaryJoltQed.Piop.Stages.Zicclsm.CycleSides
import BinaryJoltQed.Piop.Stages.Zicclsm.RoutedColumns

/-!
# The protection side claim of `router.cycles` under the Zicclsm input claims

`zicclsmProtectionSide_zero_of_split` (`Zicclsm/CycleSides.lean`) reduces the protection side
claim of `router.cycles` to the disjointness of the port write cycles from the protected stores
and the vanishing of the mask-2 native residual. This file derives that claim from the input
claims of the Zicclsm PIOP, with three different premises for the straddling cycles.

## Main statements

* `zicclsmProtectionSide_zero_of_pre`: the straddling cycles are quiet (`StraddleCyclesQuiet`).
* `zicclsmProtectionSide_zero_of_lanes`: the lane rows hold (`ZicclsmLaneRowsHold`).
* `zicclsmProtectionSide_zero_of_zicclsmPre`: no premise beyond `ZicclsmPre`.

In each, what remains is `PortWritesAtStores` and the port writes vanishing at the protected
words.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol

variable {O : OracleBundle} {adm : ZicclsmAdmitted} (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The protection side claim of `router.cycles` under the input claims of the Zicclsm PIOP**:
`zicclsmProtectionSide_zero_of_split` at the mask-2 native residual, with the disjointness of the
write cycles from `writeCyclesDisjoint_of_pre` and the native residual vanishing by
`ProtectedStoresKeep`, a conjunct of `ZicclsmNativePre`. What remains is the port writes vanishing
at the protected words. -/
theorem zicclsmProtectionSide_zero_of_pre
    (HC : CycleRoutersInput adm.layout.logT → PortMemoryHooks O adm.layout.logKRam adm.layout.logT)
    (c : CycleRoutersInput adm.layout.logT) (d : O.Data) (pre : ZicclsmPre adm view bitsOf d)
    (writes : PortWritesAtStores adm view (HC c) d) (quiet : StraddleCyclesQuiet adm (bitsOf d))
    (noPorts : ∀ k bit cycle,
      Tables.protectedMask adm.protectedWords k * (HC c).portWrites d k bit cycle = 0) :
    ∀ k, (zicclsmProtectionSide adm view bitsOf HC
      (fun _ d => zicclsmProtectedResidual adm (bitsOf d))
      (Tables.protectedMask adm.protectedWords)).poly c d k = 0 :=
  zicclsmProtectionSide_zero_of_split adm view bitsOf HC _ _ c d
    (writeCyclesDisjoint_of_pre view (HC c) bitsOf d pre writes quiet)
    (fun bit cycle => pre.1.2.2.2.1.1 bit cycle) noPorts

/-- **The protection side claim of `router.cycles` under the input claims of the Zicclsm
PIOP**: `zicclsmProtectionSide_zero_of_pre` with the straddling-cycle premise discharged. What
remains is `PortWritesAtStores`, `ZicclsmLaneRowsHold` and the port writes vanishing at the
protected words. -/
theorem zicclsmProtectionSide_zero_of_lanes
    (HC : CycleRoutersInput adm.layout.logT →
      PortMemoryHooks O adm.layout.logKRam adm.layout.logT)
    (c : CycleRoutersInput adm.layout.logT) (d : O.Data) (pre : ZicclsmPre adm view bitsOf d)
    (writes : PortWritesAtStores adm view (HC c) d) (lanes : ZicclsmLaneRowsHold adm (bitsOf d))
    (noPorts : ∀ k bit cycle,
      Tables.protectedMask adm.protectedWords k * (HC c).portWrites d k bit cycle = 0) :
    ∀ k, (zicclsmProtectionSide adm view bitsOf HC
      (fun _ d => zicclsmProtectedResidual adm (bitsOf d))
      (Tables.protectedMask adm.protectedWords)).poly c d k = 0 :=
  zicclsmProtectionSide_zero_of_pre view bitsOf HC c d pre writes
    (straddleCyclesQuiet_of_pre view bitsOf d pre lanes) noPorts

/-- **The protection side claim of `router.cycles` under the input claims of the Zicclsm
PIOP**: what remains is `PortWritesAtStores` and the port writes vanishing at the protected
words. -/
theorem zicclsmProtectionSide_zero_of_zicclsmPre
    (HC : CycleRoutersInput adm.layout.logT →
      PortMemoryHooks O adm.layout.logKRam adm.layout.logT)
    (c : CycleRoutersInput adm.layout.logT) (d : O.Data) (pre : ZicclsmPre adm view bitsOf d)
    (writes : PortWritesAtStores adm view (HC c) d)
    (noPorts : ∀ k bit cycle,
      Tables.protectedMask adm.protectedWords k * (HC c).portWrites d k bit cycle = 0) :
    ∀ k, (zicclsmProtectionSide adm view bitsOf HC
      (fun _ d => zicclsmProtectedResidual adm (bitsOf d))
      (Tables.protectedMask adm.protectedWords)).poly c d k = 0 :=
  zicclsmProtectionSide_zero_of_pre view bitsOf HC c d pre writes
    (straddleCyclesQuiet_of_zicclsmPre view bitsOf d pre) noPorts

end BinaryJoltQed.Piop.Stages
