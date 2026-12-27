import BinaryJoltQed.Piop.Stages.Zicclsm.PortInput
import BinaryJoltQed.Piop.Stages.Zicclsm.TailCert

/-!
# The `RV64I_Zicclsm` tail certificate from the port tables on the cube

`zicclsmTail_cert` takes the port sums `ZicclsmPortSumsHold` as a premise. This file replaces it
by the cube agreement `ZicclsmPortHooksOnCube`, through `zicclsmPortSumsHoldAt_of`. The tail's
field tables and public data do not read the port points yet, so the port sums are constant in
the points, and multilinear for that reason (`zicclsmPortSumsMultilinear_const`).

At such data the cube agreement holds only for port tables that are constant in the address and
the cycle. A faithful tail lets the committed tables of the straddle port model read the port
points, as Rust's cycle reads at `r_4` and `r_5` do
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`); the port sums are
then multilinear because those reads are equality kernels, not because they are constant.

## Main statements

* `zicclsmPortSumsMultilinear_const`: port sums at data that do not read the points are
  multilinear.
* `zicclsmTail_cert'`: the tail certificate with the cube agreement in place of the port sums.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {admitted : Admitted} {O : OracleBundle}

section Const

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {PortIn : Type}
  (pubOf : PortIn → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry occ counts)
  (table : (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ occ.dim s.1) → F128)

/-- **Port sums at data that do not read the points are multilinear**: they are constant in the
points, and a constant table reads as the constant. -/
theorem zicclsmPortSumsMultilinear_const :
    ZicclsmPortSumsMultilinear (admitted := admitted) (fun r _ => pubOf r) G (fun _ => table) where
  access r q d s := by
    show zicclsmAccessSum (fun r _ => pubOf r) G (fun _ => table) r q d s =
      twoPartValue q.aRam q.r₄ fun _ _ => zicclsmAccessSum (fun r _ => pubOf r) G
        (fun _ => table) r q d s
    rw [← mleAt_mleAt, mleAt_const, mleAt_const]
  written r q d s := by
    show zicclsmWrittenSum (fun r _ => pubOf r) G (fun _ => table) r q d s =
      mleAt q.r₅ fun _ => mleAt q.aRam fun _ => mleAt q.p fun _ =>
        zicclsmWrittenSum (fun r _ => pubOf r) G (fun _ => table) r q d s
    rw [mleAt_const, mleAt_const, mleAt_const]
  guarded r q d s _ := by
    show zicclsmGuardedSum (fun r _ => pubOf r) G (fun _ => table) r q d s =
      threePartValue q.aRam q.p q.r₄ fun _ _ _ => zicclsmGuardedSum (fun r _ => pubOf r) G
        (fun _ => table) r q d s
    rw [← twoPartValue_mleAt, mleAt_const, ← mleAt_mleAt, mleAt_const, mleAt_const]

end Const

section Cert

variable (H : PortMemoryHooks O admitted.logKRam admitted.logT)
  (bitsOf : O.Data → BitTable admitted) (adm : ZicclsmAdmitted) {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (view : TableView admitted O) (hL : adm.layout = admitted.layout)
  (mirror : MirrorSet admitted.widths) {ports : ℕ}
  (cellsOf : (s : OccupiedSlot adm.occupancy) → G.Field s → Fin (2 ^ adm.occupancy.dim s.1) →
    Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (plan : ZicclsmPortPlan adm.occupancy H) (oracle : TraceOracle view)

/-- **The certificate of the `RV64I_Zicclsm` tail from the port tables on the cube**:
`zicclsmTail_cert` with the port sums proved from `ZicclsmPortHooksOnCube`. The remaining
hypotheses are those of `zicclsmTail_cert`: the trace view and the bit table read the same
committed data, the public rows of the mask-2 layout are those of the admitted statement, and a
store family is protected
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-54`). -/
theorem zicclsmTail_cert' (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (cube : ZicclsmPortHooksOnCube plan (fun r _ => pubOf r) G
      (fun _ => zicclsmPortTable view G cellsOf)) :
    (zicclsmTailStage view adm hL mirror G (zicclsmEndpointClaims view G cellsOf order) bitsOf H
      plan pubOf (zicclsmPortTable view G cellsOf) oracle).Cert :=
  zicclsmTail_cert H bitsOf adm G pubOf view hL mirror cellsOf order plan oracle agrees hpub
    protects ((zicclsmPortSumsHold_iff_at plan G pubOf _).mpr
      (zicclsmPortSumsHoldAt_of plan _ G _ cube (zicclsmPortSumsMultilinear_const pubOf G _)))

end Cert

end BinaryJoltQed.Piop.Stages
