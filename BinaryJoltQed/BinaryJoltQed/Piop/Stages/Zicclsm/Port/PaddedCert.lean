import BinaryJoltQed.Piop.Stages.Zicclsm.Port.InputCert

/-!
# The port sums of the `RV64I_Zicclsm` padded tables

Rust's endpoint tables of a straddle family are the padded tables `zicclsmPaddedTables`: affine
digit reads with the digit-zero constant $\mathrm{eq}(r, 0)$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines 54-76) and the
unused-pointer read with the padding coefficients of the port draw (`pointer.rs:124-159`). The
port members `PortAccess` and `PortWrite` read no drawn field, so on these tables they have the
gaps of the decoded tables `zicclsmDecodedTable` (`zicclsmPaddedChunk_gapDrawn`). The port sums
of the decoded tables are multilinear in the points (`zicclsmPortSumsMultilinear_decoded`) and,
for twin cycle chunks, agree with the memory tables read off them on the cube
(`zicclsmPortHooksOnCube_decoded`). This file combines the two into the port sums of the padded
tables, the premise `ZicclsmPortSumsHold` of the tail certificate `zicclsmTail_cert_of_sums`,
with no premise about the linear chunk tables.

## Main statements

* `zicclsmPortSumsHold_padded`: the port sums of the padded tables from those of the decoded
  tables on the cube.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {admitted : MemoryView} {O : OracleBundle}

section Sums

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {PortIn : Type}
  {H : PortMemoryHooks O admitted.logKRam admitted.logT} (plan : ZicclsmPortPlan occ H)
  (pubAt : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (view : TableView admitted O) (G : Geometry occ counts) (C : ZicclsmChunkReads G admitted.logT)
  (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  {U : ℕ} (padOf : (s : OccupiedSlot occ) → G.Field s → Fin U → DrawIndex occ counts)
  (colsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin U →
    Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The port sums of the padded tables**: Rust's padded tables, with the digit weights
`zicclsmAffineWeights`, the digit-zero constants `zicclsmZeroWeight` and any padding read, sum
`PortAccess` to `γ_mem RA_P(a_ram, r₄)` and `PortWrite` to `WA_P(a_ram, p, r₅) + μ WA_P(a_ram, p,
r₄)` when the decoded tables do on the cube: the two port members read no drawn field, so they
have the gaps of the decoded tables (`zicclsmPaddedChunk_gapDrawn`), whose port sums follow from
the cube agreement and multilinearity (`zicclsmPortSumsHold_of`). -/
theorem zicclsmPortSumsHold_padded
    (cube : ZicclsmPortHooksOnCube plan pubAt G (zicclsmDecodedTable view G C ω))
    (multi : ZicclsmPortSumsMultilinear pubAt G (zicclsmDecodedTable view G C ω)) :
    ZicclsmPortSumsHold plan pubAt G
      (zicclsmPaddedTables view G (zicclsmAffineWeights view G C ω) padOf colsOf
        (zicclsmZeroWeight G C)).affine := by
  intro r q d m hm
  have h1 : m.1.2 ≠ .oneHot := by rcases hm with hm | hm <;> rw [hm] <;> decide
  have h2 : m.1.2 ≠ .portOneHot := by rcases hm with hm | hm <;> rw [hm] <;> decide
  refine (zicclsmPaddedChunk_gapDrawn view G C ω padOf colsOf q m h1 h2 _ d).trans ?_
  refine (G.gapDrawn_ofTable (zicclsmDecodedTable view G C ω) q m _ d).symm.trans ?_
  exact zicclsmPortSumsHold_of plan pubAt G _ cube multi r q d m hm

end Sums

end BinaryJoltQed.Piop.Stages
