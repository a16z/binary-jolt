import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Hooks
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
* `zicclsmTail_cert_chunks`: the certificate for equality-kernel port tables.
* `zicclsmTail_cert_sumHooks`: the certificate for equality-kernel port tables, with the read and
  write tables of the memory stages read off the port sums.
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
  (table : (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)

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
    Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logT) →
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
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G (zicclsmPortConstTables view G cellsOf)) :
    (zicclsmTailStage view adm hL mirror G
      (zicclsmDrawnEndpointClaims view G (zicclsmConstWeights view G cellsOf) order) bitsOf H
      plan pubOf (zicclsmPortConstTables view G cellsOf) oracle).Cert := by
  have sums : ZicclsmPortSumsHold plan pubOf G (zicclsmPortConstTables view G cellsOf) := by
    rw [zicclsmPortDrawnTables_C]
    exact zicclsmPortSumsHold_of plan pubOf G _ cube multi
  exact zicclsmTail_cert_of_sums H bitsOf adm G pubOf view hL mirror _ _ _ _ order plan oracle
    agrees hpub protects sums routerFixed

/-- **The certificate of the `RV64I_Zicclsm` tail with equality-kernel port tables**: the pushed
weights read `a_ram` through the tables `pushW` (`zicclsmChunkPublics`) and each field reads the
coordinates of `r_4` or `r_5` that `C` assigns it through an equality kernel
(`zicclsmChunkCells`), as Rust's pushed weights and cycle chunks do
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). The multilinearity of
the port sums then holds (`zicclsmPortSumsMultilinear_chunks`). `ZicclsmRouterReadsNoPoints`
holds for these tables as well (`zicclsmRouterReadsNoPoints_chunks`), and
`zicclsmTail_cert_sumHooks` discharges `ZicclsmPortHooksOnCube` for memory tables read off the
port sums. -/
theorem zicclsmTail_cert_chunks (C : ZicclsmChunkReads G admitted.logT)
    (ω : (s : OccupiedSlot adm.occupancy) → (f : G.Field s) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (base : PortIn → (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (pushW : PortIn → (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logKRam) → F128)
    (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (cube : ZicclsmPortHooksOnCube plan (zicclsmChunkPublics base pushW) G
      (zicclsmPortTable view G (zicclsmChunkCells view G C ω)))
    (routerFixed : ZicclsmRouterReadsNoPoints (zicclsmChunkPublics base pushW) G
      (zicclsmPortConstTables view G (zicclsmChunkCells view G C ω))) :
    (zicclsmTailStage view adm hL mirror G
      (zicclsmDrawnEndpointClaims view G
        (zicclsmConstWeights view G (zicclsmChunkCells view G C ω)) order) bitsOf H plan
      (zicclsmChunkPublics base pushW)
      (zicclsmPortConstTables view G (zicclsmChunkCells view G C ω)) oracle).Cert :=
  zicclsmTail_cert H bitsOf adm G _ view hL mirror _ order plan oracle agrees hpub protects cube
    (zicclsmPortSumsMultilinear_chunks view G C ω base pushW) routerFixed

/-- **The certificate of the `RV64I_Zicclsm` tail with equality-kernel port tables and the
memory tables read off the port sums**: the read table `RA_P` and the write table `WA_P` of the
memory stages are the port sums on the cube (`zicclsmSumHooks`), as Rust's virtual `RA_P` and
`WA_P` are (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`); the tiles
and the pushed-weight tables are fixed (`zicclsmFixedPublics`); and each field reads the
coordinates of `r_4` or `r_5` that `C` assigns it through an equality kernel. Beside the data,
its hypotheses are the trace and bit tables reading the same committed data, the public rows of
the admitted statement, the protection of a store family
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-54`), and
`ZicclsmChunkTwins`: the cycle chunks at `r_4` and at `r_5` read one committed chunk. Without
it the cube agreement fails for these tables: a protected family with one head path, one
increment form and one cycle chunk whose weights at `r_4` and at `r_5` differ has different
`PortWrite` sums at `r_4 = j` and at `r_5 = j`, while `WA_P[k, b, j]` is one table. -/
theorem zicclsmTail_cert_sumHooks (C : ZicclsmChunkReads G admitted.logT)
    (ω : (s : OccupiedSlot adm.occupancy) → (f : G.Field s) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (base : PortIn → (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logKRam) → F128) (r₀ : PortIn)
    (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (twins : ZicclsmChunkTwins view G C ω) :
    (zicclsmTailStage view adm hL mirror G
      (zicclsmDrawnEndpointClaims view G
        (zicclsmConstWeights view G (zicclsmChunkCells view G C ω)) order) bitsOf
      (zicclsmSumHooks plan (zicclsmFixedPublics base tile pushW) G
        (zicclsmPortTable view G (zicclsmChunkCells view G C ω)) r₀ default)
      (plan.onSums (zicclsmFixedPublics base tile pushW) G
        (zicclsmPortTable view G (zicclsmChunkCells view G C ω)) r₀ default)
      (zicclsmFixedPublics base tile pushW)
      (zicclsmPortConstTables view G (zicclsmChunkCells view G C ω)) oracle).Cert := by
  have routerFixed : ZicclsmRouterReadsNoPoints (zicclsmFixedPublics base tile pushW) G
      (zicclsmPortConstTables view G (zicclsmChunkCells view G C ω)) := by
    rw [zicclsmPortDrawnTables_C]
    exact zicclsmRouterReadsNoPoints_chunks view G C ω _ _
  exact zicclsmTail_cert_chunks _ bitsOf adm G view hL mirror order _ oracle C ω _ _ agrees hpub
    protects (zicclsmPortHooksOnCube_chunks view G C ω base tile pushW plan r₀ twins)
    routerFixed

end Cert

end BinaryJoltQed.Piop.Stages
