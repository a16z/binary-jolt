import BinaryJoltQed.Piop.Stages.Ports.SentFields

/-!
# Members that read no drawn field

Only the unused-pointer reads $G$ of the straddle pointers have tables that depend on the port
draw, and only the mirror certificates `OneHot` and `PortOneHot` read them
(`Geometry.drawn_mirror`). So the other members keep their sums when the tables of the drawn
fields change: a member's gap depends only on the tables of the fields it reads
(`MemberProducts.gapDrawn_congr`), and a member that reads no drawn field has the gap
`MemberProducts.gap` of any tables that agree with the drawn ones off the drawn fields
(`Geometry.gapDrawn_eq_gap`).

Off the drawn fields the drawn tables still differ from the full reads by the digit-zero constant:
Rust's digit read of an affine pointer layout stores the weight $w_d + w_0$ on each stored digit and
keeps $w_0$ as the public constant
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines 54-76), and the
straddle pointers are affine
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:25-27`). That read is
the full read $\\sum_d w_d c_d$ when the zero digit $c_0$ is one plus the stored digits, which a
one-hot digit meets in characteristic two (`affineDigit_read`).

## Main statements

* `MemberProducts.gapDrawn_congr`: the gap of a member that reads no field with `dt f ≠ 0` is the
  same for tables that agree on the fields with `dt f = 0`.
* `Geometry.gapDrawn_eq_gap`: a member other than the mirror certificates has the gap of tables
  that agree with the affine tables off the drawn fields.
* `affineDigit_read`, `affineValue_read`: the affine digit read is the full read of a digit whose
  zero digit is one plus the stored digits.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {P Draw Field : Type} {n : ℕ}

/-- A column that reads no field with `dt f ≠ 0` is the same for tables that agree on the fields
with `dt f = 0`. -/
theorem Column.drawPoly_congr (p : P)
    {tabP tabP' : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128} (dt : Field → ℕ)
    (h : ∀ f, dt f = 0 → tabP f = tabP' f) {ℓ : Bool} (x : Fin (n + ℓ.toNat) → F128)
    (col : Column P Field n ℓ) (hcol : col.drawDeg dt = 0) :
    col.drawPoly p tabP x = col.drawPoly p tabP' x := by
  cases col with
  | mask t => rfl
  | pub t => rfl
  | pubLane t => rfl
  | read f => simp only [Column.drawPoly, h f hcol]
  | readLane f => simp only [Column.drawPoly, h f hcol]

/-- **A member's gap depends only on the tables of the fields it reads**: for a member that reads
no field with `dt f ≠ 0`, tables that agree on the fields with `dt f = 0` give the same gap. -/
theorem MemberProducts.gapDrawn_congr {ℓ : Bool} (M : MemberProducts P Draw Field n ℓ) (p : P)
    {tabP tabP' : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial Draw F128} (τ : Fin n → Draw)
    (dt : Field → ℕ) (h : ∀ f, dt f = 0 → tabP f = tabP' f)
    (hM : ∀ t ∈ M.terms, ∀ col ∈ t.factors, col.drawDeg dt = 0) :
    M.gapDrawn p tabP τ = M.gapDrawn p tabP' τ := by
  unfold MemberProducts.gapDrawn ProductTerm.sumPolyDrawn
  refine congrArg (_ - ·) (congrArg List.sum (List.map_congr_left fun t ht =>
    congrArg (_ * ·) (Finset.sum_congr rfl fun y _ => congrArg₂ (· * ·) rfl ?_)))
  exact congrArg List.prod (List.map_congr_left fun col hcol =>
    Column.drawPoly_congr p dt h _ col (hM t ht col hcol))

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

namespace Geometry

variable {G : Geometry occ counts} {O : OracleBundle} {K : Type}

/-- **The members other than the mirror certificates keep their sums**: for drawn tables `T`
and tables `full` that do not depend on the draw and agree with the affine tables of `T` on every
field that `drawn` does not mark, the gap in the draw of a member other than `OneHot` and
`PortOneHot` is the gap `MemberProducts.gap` of `full`. -/
theorem gapDrawn_eq_gap (T : G.DrawnTables O K)
    (full : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
      Fin (2 ^ occ.dim s.1) → F128) (k : K) (m : Member occ)
    (h1 : m.1.2 ≠ .oneHot) (h2 : m.1.2 ≠ .portOneHot)
    (p : Publics (occ.dim m.1.1) (counts.cycle m.1.1) (counts.base m.1.1)) (d : O.Data)
    (hfull : ∀ f, G.drawn m.slot f = false → ∀ i j,
      T.affine k m.slot f d i j = C (full k m.slot f d i j)) :
    (G.products m).gapDrawn p (T.affine k m.slot · d) (tauIdx m.slot) =
      (G.products m).gap p (full k m.slot · d) (tauIdx m.slot) := by
  refine ((G.products m).gapDrawn_congr p (tabP' := fun f i j => C (full k m.slot f d i j)) _
    (fun f => (G.drawn m.slot f).toNat) (fun f hf => funext₂ (hfull f ?_))
    (G.drawn_mirror m.slot m.1.2 h1 h2)).trans ((G.products m).gapDrawn_C p _ _)
  cases hd : G.drawn m.slot f
  · rfl
  · rw [hd] at hf; exact absurd hf one_ne_zero

end Geometry

/-- **The affine digit read is the full read**: with digit weights `w` and digits `c`, the read
that stores `w (d + 1) + w 0` on each stored digit and adds the constant `w 0`, Rust's
`AuxRead::digit` on an affine layout
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:54-76`), is `Σ_d w d * c d` when the zero
digit is one plus the stored digits. -/
theorem affineDigit_read {r : ℕ} (w c : Fin (r + 1) → F128)
    (hc : c 0 = 1 + ∑ e : Fin r, c e.succ) :
    ∑ e : Fin r, (w e.succ + w 0) * c e.succ + w 0 = ∑ e, w e * c e := by
  rw [Fin.sum_univ_succ, hc]
  simp only [add_mul, mul_add, mul_one, Finset.sum_add_distrib, Finset.mul_sum]
  ring

/-- **The affine read of a chunk's values is the read of its decoded values**: with value weights
`w` and a value `v₀` whose cell is not stored, the read that stores `w v + w v₀` on each stored
value `v ≠ v₀` and adds the constant `w v₀`, Rust's `AuxRead::digit` on an affine layout
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:54-76`), is `Σ_v w v * c v` for the
decoded values `c`, whose value `v₀` is one plus the stored values. This is `affineDigit_read`
for values indexed by any finite type. -/
theorem affineValue_read {ι : Type} [Fintype ι] [DecidableEq ι] (v₀ : ι) (w c : ι → F128)
    (hc : c v₀ = 1 + ∑ v ∈ Finset.univ.erase v₀, c v) :
    ∑ v ∈ Finset.univ.erase v₀, (w v + w v₀) * c v + w v₀ = ∑ v, w v * c v := by
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ v₀), hc]
  simp only [add_mul, mul_add, mul_one, Finset.sum_add_distrib, Finset.mul_sum]
  ring

end StraddlePort

end BinaryJoltQed.Piop.Stages
