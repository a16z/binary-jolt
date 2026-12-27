import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Input
import BinaryJoltQed.Piop.Stages.Zicclsm.TailCert

/-!
# The `RV64I_Zicclsm` tail certificate from the port tables on the cube

`zicclsmTail_cert_of_sums` takes the port sums `ZicclsmPortSumsHold` as a premise. This file
replaces it by the cube agreement `ZicclsmPortHooksOnCube` and the multilinearity of the port
sums in the port points `ZicclsmPortSumsMultilinear`, through `zicclsmPortSumsHold_of`. The
tail's public data and field tables read the port points: Rust's head read reads `a_ram`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:206-212`) and its cycle reads
read `r_4` and `r_5` (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`),
through equality kernels, while the pushed weights read the prefix (see
`ZicclsmPortHooksOnCube`).

## Scope

The certificate here keeps all three port premises: `ZicclsmPortHooksOnCube`,
`ZicclsmPortSumsMultilinear` and `ZicclsmRouterReadsNoPoints`, each unproved and each a
modelling assumption that Rust does not yet discharge (see their docstrings). No construction of
the port sums from Rust's equality kernels, with a proof of multilinearity, exists yet, and no
certificate specialized to it. `zicclsmPortSumsMultilinear_const` covers only data and tables
that do not read the port points, which is not Rust's case.

## Main statements

* `zicclsmPortSumsMultilinear_const`: port sums at data that do not read the points are
  multilinear (not Rust's case, whose tables read the points).
* `zicclsmTail_cert`: the tail certificate with the cube agreement and multilinearity in place
  of the port sums.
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
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (view : TableView admitted O) (hL : adm.layout = admitted.layout)
  (mirror : MirrorSet admitted.widths) {ports : ℕ}
  (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (plan : ZicclsmPortPlan adm.occupancy H) (oracle : TraceOracle view)

/-- **The certificate of the `RV64I_Zicclsm` tail**, with the error bound
`zicclsmTailStage_errBound`. The public data and field tables of the port members read the port
points. Its hypotheses: the trace view and the bit table read the same committed data, the public
rows of the mask-2 layout are those of the admitted statement, a store family is protected
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-54`), the port tables
of the memory stages are the port sums on the cube (`ZicclsmPortHooksOnCube`), the port sums are
multilinear in the port points (`ZicclsmPortSumsMultilinear`), and the members that read no port
value read no port point (`ZicclsmRouterReadsNoPoints`). The last three are unproved. -/
theorem zicclsmTail_cert (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (cube : ZicclsmPortHooksOnCube plan pubOf G (zicclsmPortTable view G cellsOf))
    (multi : ZicclsmPortSumsMultilinear pubOf G (zicclsmPortTable view G cellsOf))
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G (zicclsmPortTable view G cellsOf)) :
    (zicclsmTailStage view adm hL mirror G (zicclsmEndpointClaims view G cellsOf order) bitsOf H
      plan pubOf (zicclsmPortTable view G cellsOf) oracle).Cert :=
  zicclsmTail_cert_of_sums H bitsOf adm G pubOf view hL mirror cellsOf order plan oracle agrees
    hpub protects (zicclsmPortSumsHold_of plan pubOf G _ cube multi) routerFixed

end Cert

end BinaryJoltQed.Piop.Stages
