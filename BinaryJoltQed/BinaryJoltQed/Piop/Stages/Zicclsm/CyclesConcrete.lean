import BinaryJoltQed.Piop.Stages.Zicclsm.CycleSides
import BinaryJoltQed.Piop.Stages.Zicclsm.CyclesCert

/-!
# `router.cycles` for `RV64I_Zicclsm` at its native batch and side families

`routerCyclesZicclsmStage` takes the native batch and its side families as parameters. Here they
are the mask-2 routers on the decoded rows (`zicclsmCycleBatch`) and the mirror and protection
families (`zicclsmCycleSides`). The routers satisfy their member facts and have `t`
rounds of degree five, so the stage is certified with no premise on them beyond the reading of
the gathered words from their cells (`StraddleCycleTables.ReadsNative`), at error
$(5t + M + 3)/|F|$ with a declared straddle family and $(5t + 1)/|F|$ without one.

## Main statements

* `routerCyclesZicclsmConcrete_cert`: the certificate.
* `routerCyclesZicclsmConcrete_errBound`: its error with a declared family.
* `zicclsmCyclesPlainConcrete_errBound`: the error of the native batch with its side families,
  the stage with no declared family.

## Implementation notes

The straddle tables `D`, the gathered word `word`, the port tables `H` and the native
protected-write residual stay parameters: their stages supply them. The one premise ties `word`
to `D`; at the tables of the admitted instance, read through the slots output,
`zicclsmLinkTables_readsNative` proves it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable) {a : ℕ}
  (H : CycleRoutersInput adm.layout.logT → PortMemoryHooks O a adm.layout.logT)
  (native : CycleRoutersInput adm.layout.logT → O.Data → Fin 64 → Fin (2 ^ adm.layout.logT) →
    F128)
  (mask : Fin (2 ^ a) → F128)
  (D : StraddleCycleTables O (CycleRoutersInput adm.layout.logT) adm.occupancy adm.layout.logT)
  (word : CycleRoutersInput adm.layout.logT → (zicclsmCycleBatch adm view bitsOf).SentOut →
    StraddlePort.OccupiedSlot adm.occupancy → F128)

/-- **`router.cycles` for `RV64I_Zicclsm` is certified** at the mask-2 routers and their side
families, for any straddle tables whose gathered words the routers' sent cells give. -/
theorem routerCyclesZicclsmConcrete_cert
    (hR : D.ReadsNative (zicclsmCycleBatch adm view bitsOf) word) :
    (routerCyclesZicclsmStage (zicclsmCycleBatch adm view bitsOf)
      (zicclsmCycleSides adm view bitsOf H native mask) D word).Cert :=
  routerCyclesZicclsmStage_cert (N := zicclsmCycleBatch adm view bitsOf)
    (S := zicclsmCycleSides adm view bitsOf H native mask) (D := D)
    (zicclsmCycleBatch_memberFacts adm view bitsOf) hR

/-- **The error of `router.cycles` for `RV64I_Zicclsm` with a declared family** is
$(5t + M + 3)/|F|$. -/
theorem routerCyclesZicclsmConcrete_errBound :
    (routerCyclesZicclsmStage (zicclsmCycleBatch adm view bitsOf)
      (zicclsmCycleSides adm view bitsOf H native mask) D word).errBound =
      ((5 * adm.layout.logT + adm.occupancy.M + 3 : ℕ) : ℝ≥0∞) / Fintype.card F128 :=
  routerCyclesZicclsmStage_errBound (N := zicclsmCycleBatch adm view bitsOf)
    (S := zicclsmCycleSides adm view bitsOf H native mask) (D := D) (word := word)
    (zicclsmCycleBatch_rounds adm view bitsOf) (zicclsmCycleBatch_degree adm view bitsOf)

/-- **The error of the mask-2 routers with their side families**, the stage with no declared
family, is $(5t + 1)/|F|$. -/
theorem zicclsmCyclesPlainConcrete_errBound :
    ((zicclsmCycleBatch adm view bitsOf).stageWithSide
      (zicclsmCycleSides adm view bitsOf H native mask)).errBound =
      ((5 * adm.layout.logT + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 :=
  zicclsmCyclesPlain_errBound (N := zicclsmCycleBatch adm view bitsOf)
    (S := zicclsmCycleSides adm view bitsOf H native mask)
    (zicclsmCycleBatch_rounds adm view bitsOf) (zicclsmCycleBatch_degree adm view bitsOf)

end BinaryJoltQed.Piop.Stages
