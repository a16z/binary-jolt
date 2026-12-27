import BinaryJoltQed.Piop.Binary.Proofs.MirrorDigit
import BinaryJoltQed.Piop.Stages.Ports.Padding
import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables

/-!
# The mirror check of an affine straddle digit

A straddle pointer digit of width $k$ commits $2^k - 1$ cells, one for each nonzero value; the
zero value has no cell. Indicator $h$ of block $\ell$ stands for the value
$2^k - 2^{\ell+1} + h + 1$ (`straddleDigit`). Rust reads such a digit with an affine read: for
coefficients $c_v$ it stores $c_v + c_0$ on the cell of value $v$ and adds the public constant
$c_0$ (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:54-76`, with the first stored
value $1$ at `crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:166-168`). The
mirror certificate of a digit multiplies the direct read, with $c_v = \mathrm{eq}(u, v)$, by the
mirrored read, with $c_v = \mathrm{eq}(u, v \oplus (2^k - 1))$, and compares the product with
$\prod_h u_h (1 + u_h)$ at the point $u$ of the digit's coordinates
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:490-529`).

The affine read is the plain read of the decoded table whose zero entry is one plus the sum of
the cells (`straddleAffineRead_eq`, from `StraddlePort.affineValue_read`). So the mirror check of
the affine digit is the mirror check of that table, and the plain counting bound
`Binary.card_mirrorHolds_le` applies: a digit that sets two or more cells passes the check on at
most $2k\,q^{n-1}$ of the $q^n$ points (`card_straddleMirrorHolds_le`). The digits of a pointer
sit at consecutive coordinates, the lowest digit first
(`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:112-144`), so the bound holds
at the uniform link point $r_3$ for the cycle digits (the `OneHot` member reads them at the link
point, `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:77-122`) and at
the uniform address point $a_{\mathrm{ram}}$ for the base digits
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:229-240`)
(`card_cycleDigitMirror_le`, `card_baseDigitMirror_le`).

A digit of width one is not checked: Rust skips the mirror of an affine one-bit digit, whose
decoded table $(1 + b, b)$ is one-hot for every bit $b$
(`crates/binary-jolt-arith/src/mirror.rs:30-36`). Its decoded table is one-hot exactly when its
cell is a bit (`straddleDigitStored_oneHot_width_one_iff`), and every committed cell is a bit
(`TableAgreesZicclsm.straddleWidthOne_oneHot`).

## Main definitions

* `straddleDigitCells`, `straddleCellValue`: the committed cells of a digit and their values.
* `straddleDigitStored`: the decoded table of a digit, with the zero entry one plus the cells.
* `straddleAffineRead`: Rust's affine read of a digit.
* `StraddleMirrorHolds`: the mirror check of a digit at a point.
* `straddleDigitCoordinate`: the coordinates of a digit among the pointer's coordinates.

## Main statements

* `straddleAffineRead_eq`: the affine read is the plain read of the decoded table.
* `straddleDigitStored_oneHot_iff`: with bit cells, the decoded table is one-hot exactly when the
  digit sets at most one cell.
* `card_straddleMirrorHolds_le`: a digit that sets two or more cells rarely passes the check.
* `card_cycleDigitMirror_le`, `card_baseDigitMirror_le`: the bound for a record's cycle digit at
  $r_3$ and its base digit at $a_{\mathrm{ram}}$.
* `straddleDigitStored_oneHot_width_one_iff`, `TableAgreesZicclsm.straddleWidthOne_oneHot`: a
  width-one digit is one-hot exactly when its cell is a bit, and every record's is.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Piop.Binary
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (cubeWeight)
open BinaryJoltQed.Piop.Straddle (Family)
open Interactive (OracleBundle)

/-! ## The cells of a digit -/

/-- **The value of a committed cell of a straddle digit**: indicator `h` of block `ℓ` of a digit
of width `k` stands for $2^k - 2^{\ell+1} + h + 1$, as in `straddleDigit`. -/
def straddleCellValue (k ℓ h : ℕ) : ℕ := 2 ^ k - 2 ^ (ℓ + 1) + h + 1

/-- **The committed cells of a straddle digit of width `k`**: the pairs of a block $\ell < k$ and
an indicator $h < 2^{\ell}$ of it, one cell for each nonzero value.
`crates/binary-jolt-arith/src/straddle/geometry.rs::blocks` (lines 41-48) -/
def straddleDigitCells (k : ℕ) : Finset (Σ _ : ℕ, ℕ) :=
  (Finset.range k).sigma fun ℓ => Finset.range (2 ^ ℓ)

/-- The value of a cell is nonzero and below $2^k$. -/
theorem straddleCellValue_bounds {k : ℕ} {x : Σ _ : ℕ, ℕ} (hx : x ∈ straddleDigitCells k) :
    0 < straddleCellValue k x.1 x.2 ∧ straddleCellValue k x.1 x.2 < 2 ^ k := by
  obtain ⟨hl, hh⟩ := Finset.mem_sigma.mp hx
  rw [Finset.mem_range] at hl hh
  have hp : 2 ^ (x.1 + 1) ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) hl
  have e : 2 ^ (x.1 + 1) = 2 ^ x.1 * 2 := pow_succ _ _
  unfold straddleCellValue
  omega

/-- A wider block holds smaller values. -/
theorem straddleCellValue_lt {k l l' h h' : ℕ} (hl : l < l') (hl' : l' < k)
    (hh' : h' < 2 ^ l') : straddleCellValue k l' h' < straddleCellValue k l h := by
  have h1 : 2 ^ (l + 1) ≤ 2 ^ l' := Nat.pow_le_pow_right (by norm_num) hl
  have h2 : 2 ^ (l' + 1) ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) hl'
  have e : 2 ^ (l' + 1) = 2 ^ l' * 2 := pow_succ _ _
  unfold straddleCellValue
  omega

/-- **Distinct cells of a digit stand for distinct values.** -/
theorem straddleCellValue_injOn (k : ℕ) :
    Set.InjOn (fun x : Σ _ : ℕ, ℕ => straddleCellValue k x.1 x.2) (straddleDigitCells k) := by
  rintro ⟨l, h⟩ hx ⟨l', h'⟩ hx' (he : straddleCellValue k l h = straddleCellValue k l' h')
  simp only [Finset.mem_coe, straddleDigitCells, Finset.mem_sigma, Finset.mem_range] at hx hx'
  rcases lt_trichotomy l l' with hl | rfl | hl
  · exact absurd he (straddleCellValue_lt hl hx'.1 hx'.2).ne'
  · unfold straddleCellValue at he
    have hh : h = h' := by omega
    rw [hh]
  · exact absurd he (straddleCellValue_lt hl hx.1 hx.2).ne

/-- The value of a cell as an entry of the digit's table of $2^k$ values. -/
def straddleCellIndex (k : ℕ) (x : Σ _ : ℕ, ℕ) : Fin (2 ^ k) :=
  ⟨straddleCellValue k x.1 x.2 % 2 ^ k, Nat.mod_lt _ (Nat.two_pow_pos k)⟩

theorem straddleCellIndex_val {k : ℕ} {x : Σ _ : ℕ, ℕ} (hx : x ∈ straddleDigitCells k) :
    (straddleCellIndex k x).val = straddleCellValue k x.1 x.2 :=
  Nat.mod_eq_of_lt (straddleCellValue_bounds hx).2

/-- The zero entry of a digit's table. -/
def straddleZeroEntry (k : ℕ) : Fin (2 ^ k) := ⟨0, Nat.two_pow_pos k⟩

/-! ## The decoded table and the affine read -/

/-- **The decoded table of a straddle digit** with cell values `cell ℓ h`: entry $v \ne 0$ is
the cell of value $v$, and entry $0$ is one plus the sum of the cells, the value that a one-hot
digit gives the implicit zero indicator in characteristic two. -/
def straddleDigitStored (k : ℕ) (cell : ℕ → ℕ → F128) (e : Fin (2 ^ k)) : F128 :=
  if e.val = 0 then 1 + ∑ x ∈ straddleDigitCells k, cell x.1 x.2
  else ∑ x ∈ (straddleDigitCells k).filter (fun x => straddleCellIndex k x = e), cell x.1 x.2

/-- Summing the entries of the nonzero values sums the cells. -/
theorem sum_erase_straddleFiber (k : ℕ) (f : (Σ _ : ℕ, ℕ) → F128) :
    ∑ e ∈ Finset.univ.erase (straddleZeroEntry k),
        ∑ x ∈ (straddleDigitCells k).filter (fun x => straddleCellIndex k x = e), f x =
      ∑ x ∈ straddleDigitCells k, f x :=
  Finset.sum_fiberwise_of_maps_to (fun _ hx => Finset.mem_erase.mpr
    ⟨fun h => (straddleCellValue_bounds hx).1.ne'
      ((straddleCellIndex_val hx).symm.trans (congrArg Fin.val h)), Finset.mem_univ _⟩) f

/-- The entry of a cell's value is the cell. -/
theorem straddleDigitStored_index {k : ℕ} {cell : ℕ → ℕ → F128} {z : Σ _ : ℕ, ℕ}
    (hz : z ∈ straddleDigitCells k) :
    straddleDigitStored k cell (straddleCellIndex k z) = cell z.1 z.2 := by
  rw [straddleDigitStored,
    ite_eq_right ((straddleCellIndex_val hz).trans_ne (straddleCellValue_bounds hz).1.ne')]
  refine Finset.sum_eq_single_of_mem z (Finset.mem_filter.mpr ⟨hz, rfl⟩)
    fun y hy hne => absurd ?_ hne
  obtain ⟨hy, he⟩ := Finset.mem_filter.mp hy
  exact straddleCellValue_injOn k hy hz
    ((straddleCellIndex_val hy).symm.trans ((congrArg Fin.val he).trans (straddleCellIndex_val hz)))

/-- **Rust's affine read of a straddle digit** with value coefficients `coefficient`: the
weight $c_v + c_0$ on the cell of value $v$, plus the public constant $c_0$.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` (lines 54-76) -/
def straddleAffineRead (k : ℕ) (coefficient : ℕ → F128) (cell : ℕ → ℕ → F128) :
    F128 :=
  ∑ x ∈ straddleDigitCells k,
      (coefficient (straddleCellValue k x.1 x.2) + coefficient 0) * cell x.1 x.2 +
    coefficient 0

/-- **The affine read is the plain read of the decoded table**: $c_0 + \sum_v (c_v + c_0) x_v =
\sum_v c_v e_v$ for the decoded table $e$, by `StraddlePort.affineValue_read`. -/
theorem straddleAffineRead_eq (k : ℕ) (coefficient : ℕ → F128) (cell : ℕ → ℕ → F128) :
    straddleAffineRead k coefficient cell =
      storedRead coefficient (straddleDigitStored k cell) := by
  have hz : ∀ e ∈ Finset.univ.erase (straddleZeroEntry k), straddleDigitStored k cell e =
      ∑ x ∈ (straddleDigitCells k).filter (fun x => straddleCellIndex k x = e), cell x.1 x.2 :=
    fun e he => ite_eq_right fun h0 => (Finset.mem_erase.mp he).1 (Fin.ext h0)
  have hc : straddleDigitStored k cell (straddleZeroEntry k) =
      1 + ∑ e ∈ Finset.univ.erase (straddleZeroEntry k), straddleDigitStored k cell e := by
    rw [Finset.sum_congr rfl hz, sum_erase_straddleFiber]
    exact ite_eq_left rfl
  have hsum : ∑ e ∈ Finset.univ.erase (straddleZeroEntry k),
      (coefficient e.val + coefficient 0) * straddleDigitStored k cell e =
      ∑ x ∈ straddleDigitCells k,
        (coefficient (straddleCellValue k x.1 x.2) + coefficient 0) * cell x.1 x.2 := by
    rw [← sum_erase_straddleFiber k]
    refine Finset.sum_congr rfl fun e he => ?_
    rw [hz e he, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x hx => ?_
    obtain ⟨hmem, rfl⟩ := Finset.mem_filter.mp hx
    rw [straddleCellIndex_val hmem]
  rw [storedRead, straddleAffineRead, ← hsum]
  exact StraddlePort.affineValue_read (straddleZeroEntry k) (fun e => coefficient e.val) _ hc

/-! ## One-hot digits -/

/-- **A digit whose decoded table is one-hot sets at most one cell**: the entry of each cell is
the cell, and distinct cells have distinct values. -/
theorem card_straddleCells_le_one {k : ℕ} {cell : ℕ → ℕ → F128}
    (h : ∃ value < 2 ^ k, ∀ e, straddleDigitStored k cell e = if e.val = value then 1 else 0) :
    ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).card ≤ 1 := by
  obtain ⟨value, -, hv⟩ := h
  have key : ∀ z ∈ straddleDigitCells k, cell z.1 z.2 = 1 →
      straddleCellValue k z.1 z.2 = value := fun z hz h1 => by
    have hz' := hv (straddleCellIndex k z)
    rw [straddleDigitStored_index hz, h1, straddleCellIndex_val hz] at hz'
    by_contra hne
    rw [ite_eq_right hne] at hz'
    exact one_ne_zero hz'
  refine Finset.card_le_one.mpr fun x hx y hy => ?_
  obtain ⟨hx, hx1⟩ := Finset.mem_filter.mp hx
  obtain ⟨hy, hy1⟩ := Finset.mem_filter.mp hy
  exact straddleCellValue_injOn k hx hy ((key x hx hx1).trans (key y hy hy1).symm)

/-- **An honest digit has a one-hot decoded table**: when every cell is a bit and at most one is
set, the decoded table is the indicator of the set cell's value, or of zero when no cell is set
($1 + 1 = 0$ in characteristic two). -/
theorem straddleDigitStored_oneHot {k : ℕ} {cell : ℕ → ℕ → F128}
    (hbits : ∀ x ∈ straddleDigitCells k, cell x.1 x.2 = 0 ∨ cell x.1 x.2 = 1)
    (hOne : ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).card ≤ 1) :
    ∃ value < 2 ^ k, ∀ e, straddleDigitStored k cell e = if e.val = value then 1 else 0 := by
  rcases ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).eq_empty_or_nonempty
    with h0 | ⟨z, hz⟩
  · have hcell : ∀ x ∈ straddleDigitCells k, cell x.1 x.2 = 0 := fun x hx =>
      (hbits x hx).resolve_right fun h => by
        have hm : x ∈ (straddleDigitCells k).filter (fun x => cell x.1 x.2 = 1) :=
          Finset.mem_filter.mpr ⟨hx, h⟩
        rw [h0] at hm
        simp at hm
    refine ⟨0, Nat.two_pow_pos k, fun e => ?_⟩
    unfold straddleDigitStored
    split_ifs with he
    · rw [Finset.sum_eq_zero hcell, add_zero]
    · exact Finset.sum_eq_zero fun x hx => hcell x (Finset.mem_filter.mp hx).1
  obtain ⟨hzc, hz1⟩ := Finset.mem_filter.mp hz
  have hcell : ∀ x ∈ straddleDigitCells k, cell x.1 x.2 = if x = z then 1 else 0 :=
    fun x hx => by
      split_ifs with hxz
      · rw [hxz, hz1]
      · exact (hbits x hx).resolve_right fun h =>
          hxz (Finset.card_le_one.mp hOne x (Finset.mem_filter.mpr ⟨hx, h⟩) z hz)
  refine ⟨straddleCellValue k z.1 z.2, (straddleCellValue_bounds hzc).2, fun e => ?_⟩
  unfold straddleDigitStored
  have hfib : ∑ x ∈ (straddleDigitCells k).filter (fun x => straddleCellIndex k x = e),
      cell x.1 x.2 = if e.val = straddleCellValue k z.1 z.2 then 1 else 0 := by
    rw [Finset.sum_congr rfl fun x hx => hcell x (Finset.mem_filter.mp hx).1,
      Finset.sum_ite_eq']
    refine if_congr ⟨fun h => ?_, fun h => Finset.mem_filter.mpr
      ⟨hzc, Fin.ext ((straddleCellIndex_val hzc).trans h.symm)⟩⟩ rfl rfl
    exact (congrArg Fin.val (Finset.mem_filter.mp h).2).symm.trans (straddleCellIndex_val hzc)
  split_ifs with he hv hv
  · exact absurd (hv.symm.trans he) (straddleCellValue_bounds hzc).1.ne'
  · rw [Finset.sum_congr rfl hcell, Finset.sum_ite_eq', ite_eq_left hzc]
    exact CharTwo.add_self_eq_zero 1
  · rw [hfib, ite_eq_left hv]
  · rw [hfib, ite_eq_right hv]

/-- **With bit cells, the decoded table is one-hot exactly when the digit sets at most one
cell.** -/
theorem straddleDigitStored_oneHot_iff {k : ℕ} {cell : ℕ → ℕ → F128}
    (hbits : ∀ x ∈ straddleDigitCells k, cell x.1 x.2 = 0 ∨ cell x.1 x.2 = 1) :
    (∃ value < 2 ^ k, ∀ e, straddleDigitStored k cell e = if e.val = value then 1 else 0) ↔
      ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).card ≤ 1 :=
  ⟨card_straddleCells_le_one, straddleDigitStored_oneHot hbits⟩

/-! ## Digits of width one -/

/-- Indicator 0 of block 0 is a cell of a width-one digit. -/
theorem straddleDigitCells_one_mem : (⟨0, 0⟩ : Σ _ : ℕ, ℕ) ∈ straddleDigitCells 1 := by
  simp [straddleDigitCells]

/-- The only cell of a width-one digit is indicator 0 of block 0. -/
theorem eq_of_mem_straddleDigitCells_one {x : Σ _ : ℕ, ℕ} (hx : x ∈ straddleDigitCells 1) :
    x = ⟨0, 0⟩ := by
  obtain ⟨l, h⟩ := x
  obtain ⟨hl, hh⟩ := Finset.mem_sigma.mp hx
  obtain rfl : l = 0 := by simpa using hl
  obtain rfl : h = 0 := by simpa using hh
  rfl

/-- **A width-one digit is one-hot exactly when its cell is a bit.** The decoded table of a digit
with the one cell $b$ is $(1 + b, b)$, the indicator of $b$ when $b$ is a bit. So the mirror
check would add nothing for a bit cell, and Rust skips it for affine one-bit digits
(`crates/binary-jolt-arith/src/mirror.rs:30-36`); a cell that is not a bit is excluded by the
commitment, whose cells are bits (`TableAgreesZicclsm.straddleWidthOne_oneHot`). -/
theorem straddleDigitStored_oneHot_width_one_iff (cell : ℕ → ℕ → F128) :
    (∃ value < 2 ^ 1, ∀ e, straddleDigitStored 1 cell e = if e.val = value then 1 else 0) ↔
      cell 0 0 = 0 ∨ cell 0 0 = 1 := by
  refine ⟨fun ⟨value, _, hv⟩ => ?_,
    fun hbit => straddleDigitStored_oneHot (fun x hx => ?_) ?_⟩
  · have h := hv (straddleCellIndex 1 ⟨0, 0⟩)
    rw [straddleDigitStored_index straddleDigitCells_one_mem] at h
    dsimp only at h
    rw [h]
    split_ifs <;> simp
  · rw [eq_of_mem_straddleDigitCells_one hx]
    exact hbit
  · refine (Finset.card_filter_le _ _).trans ?_
    simp [straddleDigitCells]

/-! ## The mirror check -/

/-- **The mirror check of a straddle digit at a point** $u$ of its $k$ coordinates: the affine
direct read times the affine mirrored read is $\prod_h u_h (1 + u_h)$. Rust reads the direct
read with the equality weights of $u$, the mirrored read with the weight of the reflected value,
and adds the target to the certificate
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:490-529`). -/
def StraddleMirrorHolds (k : ℕ) (cell : ℕ → ℕ → F128) (u : Fin k → F128) : Prop :=
  straddleAffineRead k (cubeWeight u) cell *
      straddleAffineRead k (fun value => cubeWeight u (value ^^^ (2 ^ k - 1))) cell =
    Protocol.mirrorTarget u

instance (k : ℕ) (cell : ℕ → ℕ → F128) (u : Fin k → F128) :
    Decidable (StraddleMirrorHolds k cell u) :=
  inferInstanceAs (Decidable (_ = _))

/-- **The mirror check is the vanishing of the decoded table's mirror residual** at the point. -/
theorem eval_straddleMirrorResidual_eq_zero_iff (k : ℕ) (cell : ℕ → ℕ → F128)
    (u : Fin k → F128) :
    eval u (OneHotMirror.mirrorResidual (digitTable (straddleDigitStored k cell))) = 0 ↔
      StraddleMirrorHolds k cell u := by
  rw [eval_mirrorResidual, StraddleMirrorHolds, straddleAffineRead_eq, straddleAffineRead_eq,
    sub_eq_zero]

/-- **A digit that sets two cells has a nonzero mirror residual**, by
`Binary.mirrorResidual_ne_zero`. -/
theorem straddleMirrorResidual_ne_zero {k : ℕ} {cell : ℕ → ℕ → F128}
    (hMany : 1 < ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).card) :
    OneHotMirror.mirrorResidual (digitTable (straddleDigitStored k cell)) ≠ 0 :=
  mirrorResidual_ne_zero _ fun h => not_le.mpr hMany (card_straddleCells_le_one h)

/-- **A straddle digit that sets two or more cells rarely passes its mirror check.** Place the
digit's $k$ coordinates at positions `coordinate` among $n$ coordinates. Then the check holds on
at most $2k\,q^{n-1}$ of the $q^n$ points, a fraction $2k/q$.

How to read it: the count is multiplied by $q$ to stay in the natural numbers. -/
theorem card_straddleMirrorHolds_le {n k : ℕ} (coordinate : Fin k → Fin n)
    (hInjective : Function.Injective coordinate) (cell : ℕ → ℕ → F128)
    (hMany : 1 < ((straddleDigitCells k).filter fun x => cell x.1 x.2 = 1).card) :
    (Finset.univ.filter fun point : Fin n → F128 =>
      StraddleMirrorHolds k cell (point ∘ coordinate)).card * Fintype.card F128 ≤
      2 * k * Fintype.card F128 ^ n := by
  refine le_trans (Nat.mul_le_mul_right _ (Finset.card_le_card fun point hPoint => ?_))
    (card_mirrorHolds_le coordinate hInjective (straddleDigitStored k cell)
      fun h => not_le.mpr hMany (card_straddleCells_le_one h))
  simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hPoint ⊢
  rwa [StraddleMirrorHolds, straddleAffineRead_eq, straddleAffineRead_eq] at hPoint

/-! ## The digits of a pointer -/

/-- The digit `i` of a list of widths ends within the sum of the widths. -/
theorem sum_take_add_lt_sum (widths : List ℕ) {i : ℕ} (hi : i < widths.length) {j : ℕ}
    (hj : j < widths.getD i 0) : (widths.take i).sum + j < widths.sum := by
  have e1 := List.sum_take_succ widths i hi
  have e2 := List.sum_take_add_sum_drop widths (i + 1)
  have e3 : widths.getD i 0 = widths[i] := by
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  omega

/-- **The coordinates of digit `i`** of a straddle pointer of `bits` bits: the coordinates after
those of the lower digits, as Rust's affine layout assigns them
(`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:112-144`). -/
def straddleDigitCoordinate (bits : ℕ) {i : ℕ} (hi : i < (straddleDigitWidths bits).length)
    (j : Fin ((straddleDigitWidths bits).getD i 0)) : Fin bits :=
  ⟨((straddleDigitWidths bits).take i).sum + j,
    (sum_take_add_lt_sum _ hi j.isLt).trans_eq (straddleDigitWidths_sum bits)⟩

theorem straddleDigitCoordinate_injective (bits : ℕ) {i : ℕ}
    (hi : i < (straddleDigitWidths bits).length) :
    Function.Injective (straddleDigitCoordinate bits hi) :=
  fun _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h))

section Record

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) (logKRam : ℕ) {logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The cell values of a record's digit**: cell `h` of block `ℓ` of digit `digit` of the pointer
`block` (`.cycle` or `.base`) of rank `g` of `family`, as a field element of the committed data.
`straddleRecordBit` reads the same cell as a bit. -/
def straddleDigitCellValue (family : Family) (g : ℕ) (block : ℕ → ℕ → StraddleSegment)
    (digit ℓ h : ℕ) : F128 :=
  view.cellValue d (recordCell (placement.rects family) (ranks family)
    ((segmentOrder family (straddleDigitWidths logT) (straddleDigitWidths logKRam)).idxOf
      (block digit ℓ)) ℓ g h)

/-- **With bit cells, a digit's count of set indicators counts its cells equal to one.** -/
theorem straddleDigitCount_eq_card
    (bits : ∀ j z, view.cells d j z = 0 ∨ view.cells d j z = 1) (family : Family)
    (g : ℕ) (block : ℕ → ℕ → StraddleSegment) (digit k : ℕ) :
    straddleDigitCount (straddleRecordBit placement ranks logKRam view d family g) block digit k =
      ((straddleDigitCells k).filter fun x =>
        straddleDigitCellValue placement ranks logKRam view d family g block digit x.1 x.2 =
          1).card := by
  rw [Finset.card_filter, straddleDigitCells, Finset.sum_sigma, straddleDigitCount]
  refine Finset.sum_congr rfl fun ℓ _ => Finset.sum_congr rfl fun h _ => ?_
  rw [straddleDigitCellValue, view.cellValue_eq_ite_cellSet bits, straddleRecordBit]
  split_ifs <;> simp_all

end Record

variable {adm : ZicclsmAdmitted} {O : OracleBundle} {view : TableView adm.layout O}
  {bitsOf : O.Data → adm.layout.BitTable}

/-- **A cycle digit that sets two indicators rarely passes its mirror check at $r_3$**: for a
record whose cycle digit `digit` sets two or more indicators, the check holds on at most a
$2w/q$ fraction of the link points $r_3 \in \mathbb{F}^{\log T}$, for the digit's width $w$. -/
theorem card_cycleDigitMirror_le (agrees : TableAgreesZicclsm view bitsOf) (d : O.Data)
    (family : Family) (g : ℕ) {digit : ℕ}
    (hi : digit < (straddleDigitWidths adm.layout.logT).length)
    (hMany : 1 < straddleDigitCount
      (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g) .cycle digit
      ((straddleDigitWidths adm.layout.logT).getD digit 0)) :
    (Finset.univ.filter fun r : Fin adm.layout.logT → F128 =>
      StraddleMirrorHolds _ (straddleDigitCellValue adm.placement adm.ranks adm.layout.logKRam view
        d family g .cycle digit) (r ∘ straddleDigitCoordinate _ hi)).card * Fintype.card F128 ≤
      2 * (straddleDigitWidths adm.layout.logT).getD digit 0 *
        Fintype.card F128 ^ adm.layout.logT := by
  rw [straddleDigitCount_eq_card _ _ _ _ _ (agrees.2.2 d).2] at hMany
  exact card_straddleMirrorHolds_le _ (straddleDigitCoordinate_injective _ hi) _ hMany

/-- **A base digit that sets two indicators rarely passes its mirror check at
$a_{\mathrm{ram}}$**: for a record whose base digit `digit` sets two or more indicators, the
check holds on at most a $2w/q$ fraction of the address points
$a_{\mathrm{ram}} \in \mathbb{F}^{\log K_{\mathrm{ram}}}$, for the digit's width $w$. -/
theorem card_baseDigitMirror_le (agrees : TableAgreesZicclsm view bitsOf) (d : O.Data)
    (family : Family) (g : ℕ) {digit : ℕ}
    (hi : digit < (straddleDigitWidths adm.layout.logKRam).length)
    (hMany : 1 < straddleDigitCount
      (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g) .base digit
      ((straddleDigitWidths adm.layout.logKRam).getD digit 0)) :
    (Finset.univ.filter fun a : Fin adm.layout.logKRam → F128 =>
      StraddleMirrorHolds _ (straddleDigitCellValue adm.placement adm.ranks adm.layout.logKRam view
        d family g .base digit) (a ∘ straddleDigitCoordinate _ hi)).card * Fintype.card F128 ≤
      2 * (straddleDigitWidths adm.layout.logKRam).getD digit 0 *
        Fintype.card F128 ^ adm.layout.logKRam := by
  rw [straddleDigitCount_eq_card _ _ _ _ _ (agrees.2.2 d).2] at hMany
  exact card_straddleMirrorHolds_le _ (straddleDigitCoordinate_injective _ hi) _ hMany

/-- **Every width-one digit of a record is one-hot**: its one cell is a committed cell, which is
a bit (`TableAgreesZicclsm.cellValue_eq`), so its decoded table $(1 + b, b)$ is the indicator of
$b$ (`straddleDigitStored_oneHot_width_one_iff`). This is why Rust certifies only the digits of
width two or more (`crates/binary-jolt-arith/src/mirror.rs:30-36`). -/
theorem TableAgreesZicclsm.straddleWidthOne_oneHot (agrees : TableAgreesZicclsm view bitsOf)
    (d : O.Data) (family : Family) (g : ℕ) (block : ℕ → ℕ → StraddleSegment) (digit : ℕ) :
    ∃ value < 2 ^ 1, ∀ e, straddleDigitStored 1
      (straddleDigitCellValue adm.placement adm.ranks adm.layout.logKRam view d family g block
        digit) e = if e.val = value then 1 else 0 :=
  (straddleDigitStored_oneHot_width_one_iff _).mpr (by
    rw [straddleDigitCellValue, agrees.cellValue_eq d]
    split <;> simp)

end BinaryJoltQed.Piop.Stages
