import BinaryJoltQed.Piop.Keccak.Concrete.Params

/-!
# The word basis of the GHASH field

Rust weighs bit $z$ of a 64-bit lane word by $X^z$ in the GHASH field. The Keccak GKR needs two
facts about this basis, and this module proves both.

* Distinct words have distinct packed values $\sum_z X^z b_z$. Such a sum is a polynomial in $X$
  of degree below 64, and the GHASH modulus has degree 128.
* The word tail is defined: no factor $1 + X^{2^k}$ with $k < 6$ vanishes. In characteristic two
  that factor vanishes only if $X^{2^k} = X^0$. These are the packed values of two distinct words,
  since $2^k < 64$.

## Main results

* `wordsInjective`: distinct words of `ghashParams` have distinct packed values.
* `polynomialX_pow_ne_one`: $X^n \neq 1$ for $0 < n < 64$.
* `wordTailDefined`: the word tail of `ghashParams` is defined.
-/

namespace BinaryJoltQed.Piop.Keccak.Concrete

open BF128Ghash Polynomial

/-- CompPoly's reading of a field element as a class of polynomials, as a ring map. -/
private noncomputable def quotientHom : ConcreteBF128Ghash →+* AdjoinRoot ghashPoly where
  toFun := toQuot
  map_one' := toQuot_one
  map_zero' := toQuot_zero
  map_add' := toQuot_add
  map_mul' := toQuot_mul

/-- The element `polynomialX` is the class of the variable `X`. -/
private theorem quotientHom_X : quotientHom polynomialX = AdjoinRoot.mk ghashPoly X := by
  change AdjoinRoot.mk _ (BinaryField.toPoly (1 <<< 1 : BitVec 128)) = _
  rw [BinaryField.toPoly_one_shiftLeft 1 (by decide), pow_one]

/-- A bit read in the field is the class of the constant polynomial. -/
private theorem quotientHom_bitValue (v : ZMod 2) :
    quotientHom (bitValue v) = AdjoinRoot.mk ghashPoly (C v) := by
  rcases (show v = 0 ∨ v = 1 by revert v; decide) with rfl | rfl <;> simp [bitValue]

/-- The polynomial $\sum_z b_z X^z$ of a 64-bit word. -/
private noncomputable def wordPoly (a : Fin 64 → ZMod 2) : (ZMod 2)[X] :=
  ∑ z : Fin 64, C (a z) * X ^ z.val

/-- A packed word is the class of its word polynomial. -/
private theorem quotientHom_word (a : Fin 64 → ZMod 2) :
    quotientHom (∑ z : Fin 64, polynomialX ^ z.val * bitValue (a z)) =
      AdjoinRoot.mk ghashPoly (wordPoly a) := by
  simp only [wordPoly, map_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [map_mul, map_pow, quotientHom_X, quotientHom_bitValue]
  exact _root_.mul_comm _ _

/-- The word polynomial is additive in the word. -/
private theorem sub_wordPoly (a b : Fin 64 → ZMod 2) :
    wordPoly a - wordPoly b = wordPoly (a - b) := by
  simp only [wordPoly, ← Finset.sum_sub_distrib, Pi.sub_apply, C_sub, sub_mul]

/-- Distinct 64-bit words have distinct packed values $\sum_z X^z b_z$ under Rust's word basis.
Every theorem of `Piop/Keccak/` that assumes `params.WordsInjective` applies to `ghashParams`
(`crates/binary-jolt-keccak-gkr/src/protocol.rs:80`, `first_claim`). -/
theorem wordsInjective : ghashParams.WordsInjective := by
  intro a b h
  have hq := congrArg quotientHom h
  change quotientHom (∑ z : Fin 64, polynomialX ^ z.val * bitValue (a z)) =
    quotientHom (∑ z : Fin 64, polynomialX ^ z.val * bitValue (b z)) at hq
  rw [quotientHom_word, quotientHom_word, AdjoinRoot.mk_eq_mk, sub_wordPoly] at hq
  have hzero : wordPoly (a - b) = 0 := by
    by_contra hne
    have hdeg := Polynomial.degree_le_of_dvd hq hne
    rw [ghashPoly_degree] at hdeg
    exact absurd (lt_of_le_of_lt hdeg (degree_sum_fin_lt _)) (by decide)
  funext z
  have hc := congrArg (fun p : (ZMod 2)[X] => p.coeff z.val) hzero
  simp only [wordPoly, finsetSum_coeff, coeff_C_mul_X_pow, coeff_zero, Fin.val_inj,
    Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte, Pi.sub_apply] at hc
  exact sub_eq_zero.mp hc

/-- The word with the single set bit `m` packs to $X^m$. -/
private theorem pack_single (m : Fin 64) :
    ∑ z : Fin 64, polynomialX ^ z.val * bitValue (if z = m then (1 : ZMod 2) else 0) =
      polynomialX ^ m.val := by
  have h01 : (0 : ZMod 2) ≠ 1 := by decide
  rw [Finset.sum_eq_single m (fun z _ hz => by simp [hz, bitValue, h01]) (by simp)]
  simp [bitValue]

/-- No power $X^n$ with $0 < n < 64$ equals one. The words with the single set bits `n` and `0`
are distinct, and they pack to $X^n$ and $X^0 = 1$. -/
theorem polynomialX_pow_ne_one {n : ℕ} (hpos : 0 < n) (hlt : n < 64) :
    polynomialX ^ n ≠ 1 := by
  intro h
  have hne : (⟨n, hlt⟩ : Fin 64) ≠ 0 := fun h0 => by
    simp only [Fin.ext_iff, Fin.val_zero] at h0
    omega
  have hwords := wordsInjective (fun z => if z = ⟨n, hlt⟩ then 1 else 0)
    (fun z => if z = 0 then 1 else 0) (by
      change ∑ z : Fin 64, polynomialX ^ z.val * bitValue _ =
        ∑ z : Fin 64, polynomialX ^ z.val * bitValue _
      rw [pack_single, pack_single]
      simpa using h)
  have hbit := congrFun hwords ⟨n, hlt⟩
  simp [hne] at hbit

/-- The word tail of Rust's parameters is defined: $1 + X^{2^k} \neq 0$ for every $k < 6$.
Every theorem of `Piop/Keccak/` that assumes `params.WordTailDefined` applies to `ghashParams`.
Rust inverts these factors when it builds the tail
(`crates/binary-jolt-keccak-gkr/src/claims.rs:49`, `WORD_TAIL`). -/
theorem wordTailDefined : ghashParams.WordTailDefined := by
  intro k h
  have hzero : 1 + polynomialX ^ 2 ^ k.val = 0 := h
  have hone : polynomialX ^ 2 ^ k.val = 1 := by
    calc polynomialX ^ 2 ^ k.val = (1 + polynomialX ^ 2 ^ k.val) + 1 := by
          rw [_root_.add_comm 1, _root_.add_assoc, CharTwo.add_self_eq_zero, _root_.add_zero]
      _ = 1 := by rw [hzero, _root_.zero_add]
  have hle : 2 ^ k.val ≤ 2 ^ 5 := Nat.pow_le_pow_right (by decide) (by omega)
  have hlt : 2 ^ k.val < 64 := lt_of_le_of_lt hle (by norm_num)
  exact polynomialX_pow_ne_one (pow_pos (by norm_num) _) hlt hone

end BinaryJoltQed.Piop.Keccak.Concrete
