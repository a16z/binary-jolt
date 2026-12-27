import BinaryJoltQed.Piop.Stages.Ports.Products
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroup

/-!
# Lane-weighted and affine endpoint reads

Two facts about how Rust's port terminal reads an endpoint field, and what they ask of the
straddle port model.

*One lane-weighted value per lane-scoped read.* Rust scopes a word functional, and a head on a
chunk that carries lanes, to the lane and the records
(`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431`), and the prover sends
one value for each (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:297-299`):
the two-part reading of the field's table on lane and records, at the lane coordinate and the
record point. The model's `Column.readLane` reads one such field (`endpointRead`), and
`twoPartValue_sum_cells` writes its value as a single tensor claim on the committed cells.

The lane coordinate of family $P$ is round $M - m_P$ of the group, not round zero: every member
is tail-aligned, so a member on lane and records, of $m_P + 1$ rounds, binds its lane variable in
round $M + 1 - (m_P + 1)$ (`StraddlePort.Member.point_lane`). With a load family of $m_P = 4$ and
a store family of $m_P = 6$, the loads read their lane at round two, and round zero binds only
the stores' lane.

*Affine reads.* Rust's prover sends the linear part of each endpoint field, and the terminal adds
the field's public constant
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:96-98`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`). Adding a constant
to every entry of a table adds it to every reading (`mleAt_affine`), so the member's polynomial
may use the affine table while the endpoint claim is on the linear part. Sending the constant
with the linear part instead would make the endpoint claim false whenever the constant is not
zero (`mleAt_affine_eq_linear_iff`).

## Main statements

* `StraddlePort.Member.point_lane`: a lane member's lane variable is the family's lane coordinate.
* `twoPartValue_sum_cells`: the lane-weighted value of a linear read of the cells is one tensor
  claim.
* `mleAt_affine`, `twoPartValue_affine`, `mleAt_affine_eq_linear_iff`: affine reads.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {occ : ZicclsmOccupancy}

/-- **A member on lane and records reads its lane at the family's lane coordinate**: its first
variable is bound in round $M - m_P$, since the member is tail-aligned and has $m_P + 1$
rounds. -/
theorem Member.point_lane (m : Member occ) (h : m.1.2.lanes = true) (r : Fin (occ.M + 1) → F128)
    (k : Fin m.len) (hk : k.val = 0) : m.window.point r k = lanePoint r m.1.1 0 := by
  have hl : m.len = occ.dim m.1.1 + 1 := by rw [Member.len, h, Bool.toNat_true]
  have hM := occ.dim_le_M m.1.1
  simp only [MemberWindow.point, Member.window, MemberWindow.last, MemberWindow.range, lanePoint]
  congr 1
  ext
  simp only
  omega

end StraddlePort

/-- **A lane-weighted read of the cells is one tensor claim**: reading at a lane coordinate and a
record point a table on lane and records whose entries are linear reads of the cells gives the
cells read with the weights read at the same point. -/
theorem twoPartValue_sum_cells {m T Z : ℕ} (x : Fin 1 → F128) (y : Fin m → F128)
    (ω : Fin (2 ^ 1) → Fin (2 ^ m) → Fin T → Fin Z → F128) (c : Fin T → Fin Z → F128) :
    twoPartValue x y (fun i k => ∑ j, ∑ z, ω i k j z * c j z) =
      ∑ j, ∑ z, twoPartValue x y (fun i k => ω i k j z) * c j z := by
  simp only [← mleAt_mleAt, mleAt_sum, mleAt_mul_const]

/-- **An affine table reads as its linear part plus the constant.** -/
theorem mleAt_affine {m : ℕ} (y : Fin m → F128) (t : Fin (2 ^ m) → F128) (κ : F128) :
    mleAt y (fun k => t k + κ) = mleAt y t + κ :=
  (mleAt_add y t fun _ => κ).trans (congrArg (mleAt y t + ·) (mleAt_const y κ))

/-- **An affine table on lane and records reads as its linear part plus the constant.** -/
theorem twoPartValue_affine {m : ℕ} (x : Fin 1 → F128) (y : Fin m → F128)
    (t : Fin (2 ^ 1) → Fin (2 ^ m) → F128) (κ : F128) :
    twoPartValue x y (fun i k => t i k + κ) = twoPartValue x y t + κ := by
  simp only [← mleAt_mleAt, mleAt_affine]

/-- **Sending the constant with the linear part breaks the endpoint claim**: the reading of the
affine table equals the reading of the linear part, which the endpoint claim opens, only when the
constant is zero. -/
theorem mleAt_affine_eq_linear_iff {m : ℕ} (y : Fin m → F128) (t : Fin (2 ^ m) → F128)
    (κ : F128) : mleAt y (fun k => t k + κ) = mleAt y t ↔ κ = 0 := by
  rw [mleAt_affine]
  exact ⟨fun h => by simpa using h, fun h => by rw [h, add_zero]⟩

end BinaryJoltQed.Piop.Stages
