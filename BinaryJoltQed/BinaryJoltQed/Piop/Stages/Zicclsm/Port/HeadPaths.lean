import BinaryJoltQed.Piop.Stages.Zicclsm.Port.PointersCube

/-!
# The carry paths of the head read of a straddle record

The two-word port of a straddle family reads $\mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$ at the
base pointer $A$ and the word $\ell < 2$. The verifier cannot add the word to the pointer, so it
sums over the carry paths of the addition: a path fixes the carry into and out of every digit,
and its product of head factors, one per base digit, weights the digit of $A + \ell$ that this
carry pattern gives. On a record whose base digits are one-hot, exactly the true carry path of
$A + \ell$ survives, and its product is the equality weight at $A + \ell$; when $A + \ell$
overflows the pointer, no path survives.

## Main statements

* `StraddlePointer.eqAt_digits`: the equality weight factors over the digit slices of the point.
* `StraddlePointer.matchingCarry_sum`: a carry pattern that matches the digit sums adds the shift
  to the pointer.
* `StraddlePointer.headPaths_sum`: the head products, summed over the carry paths, are the
  equality weight at $A + \ell$ when it stays below $2^n$, and zero otherwise.
* `StraddlePointer.headPaths_apply`: the same on a record with one-hot base digits.
* `StraddlePointer.headPaths_apply_carry`: the same with the overflow test read from the carry
  top cells of the digits.

## Implementation notes

The carry-path statements hold for any digits $D_k < 2^{w_k}$, and the record forms follow from
the decoding of one-hot digits. The overflow guard is needed: with one digit of one bit,
$A = 1$ and $\ell = 1$, the only path asks the digit to pass no carry and reads zero, while
$\mathrm{eq}(a, A + \ell)$ reads its index modulo $2$ and is $1 + a_0$. The pointer must also
have a digit, since the empty sum over paths is zero and the empty equality weight is one.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Protocol.EvalContext (eqAt slice coord)

namespace StraddlePointer

section Digits

/-- **The equality weight as a product over coordinates**: coordinate $j$ contributes
$1 + u_j + x_j$ for bit $x_j$ of $x$. -/
theorem eqAt_eq_prod_range {n : ℕ} (u : Fin n → F128) (x : ℕ) :
    eqAt u x = ∏ j ∈ Finset.range n, (1 + coord u j + if x.testBit j then 1 else 0) := by
  unfold eqAt Protocol.eq Protocol.bits
  rw [← Fin.prod_univ_eq_prod_range]
  refine Finset.prod_congr rfl fun j _ => ?_
  simp only [coord, j.isLt, dite_eq_left, Fin.eta, Nat.testBit_mod_two_pow, decide_true,
    Bool.true_and]

/-- The equality weight at a digit slice is the product over the slice's coordinates. -/
theorem eqAt_slice_eq_prod {n : ℕ} (u : Fin n → F128) (s w x : ℕ) :
    eqAt (slice u s w) x =
      ∏ j ∈ Finset.range w, (1 + coord u (s + j) + if x.testBit j then 1 else 0) := by
  rw [eqAt_eq_prod_range]
  refine Finset.prod_congr rfl fun j hj => ?_
  simp only [coord, slice, Finset.mem_range.mp hj, dite_eq_left]

/-- The equality weight of a point of $w$ coordinates reads its index modulo $2^w$. -/
theorem eqAt_mod {w : ℕ} (u : Fin w → F128) (x : ℕ) : eqAt u (x % 2 ^ w) = eqAt u x := by
  simp only [eqAt, Nat.mod_mod]

/-- Digit `k + 1` starts where digit `k` ends. -/
theorem digitStart_succ (widths : List ℕ) (k : ℕ) :
    digitStart widths (k + 1) = digitStart widths k + widths.getD k 0 := by
  simp only [digitStart]
  by_cases hk : k < widths.length
  · rw [List.sum_take_succ _ _ hk, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk,
      Option.getD_some]
  · rw [List.take_of_length_le (by omega), List.take_of_length_le (by omega),
      List.getD_eq_default _ _ (by omega), add_zero]

/-- **Digits at their slices**: for digit values $r_k < 2^{w_k}$, the number $R$ with these digits
is below $2^{s_m}$, and the equality weights of the low $m$ digits at their slices multiply to
the product over the coordinates below $s_m$ at the bits of $R$. -/
theorem prod_eqAt_digitPoint {n : ℕ} (u : Fin n → F128) (widths : List ℕ) (r : ℕ → ℕ)
    (hr : ∀ k, r k < 2 ^ widths.getD k 0) (m : ℕ) :
    (∑ k ∈ Finset.range m, 2 ^ digitStart widths k * r k) < 2 ^ digitStart widths m ∧
      ∏ k ∈ Finset.range m, eqAt (digitPoint u widths k) (r k) =
        ∏ j ∈ Finset.range (digitStart widths m), (1 + coord u j + if
          (∑ k ∈ Finset.range m, 2 ^ digitStart widths k * r k).testBit j then 1 else 0) := by
  induction m with
  | zero => simp only [Finset.range_zero, Finset.sum_empty, digitStart, List.take_zero,
      List.sum_nil, pow_zero, Nat.lt_one_iff, Finset.prod_empty, and_self]
  | succ m ih =>
    obtain ⟨hlt, hprod⟩ := ih
    have hrm := hr m
    rw [Finset.sum_range_succ, Finset.prod_range_succ, hprod, digitStart_succ,
      Finset.prod_range_add, digitPoint, eqAt_slice_eq_prod]
    generalize ∑ k ∈ Finset.range m, 2 ^ digitStart widths k * r k = S at hlt ⊢
    rw [add_comm S]
    refine ⟨?_, ?_⟩
    · rw [pow_add]
      calc 2 ^ digitStart widths m * r m + S
          < 2 ^ digitStart widths m * r m + 2 ^ digitStart widths m := Nat.add_lt_add_left hlt _
        _ = 2 ^ digitStart widths m * (r m + 1) := by ring
        _ ≤ 2 ^ digitStart widths m * 2 ^ widths.getD m 0 := Nat.mul_le_mul_left _ hrm
    · congr 1
      · refine Finset.prod_congr rfl fun j hj => ?_
        simp only [Nat.testBit_two_pow_mul_add _ hlt, Finset.mem_range.mp hj, ↓reduceIte]
      · refine Finset.prod_congr rfl fun j _ => ?_
        simp only [Nat.testBit_two_pow_mul_add _ hlt,
          show ¬ digitStart widths m + j < digitStart widths m by omega, ↓reduceIte,
          Nat.add_sub_cancel_left]

/-- **The equality weight factors over the digit slices**: for digit values $r_k < 2^{w_k}$ of
widths summing to the point's length, the equality weight at the number with these digits is the
product of the digits' equality weights at their slices. -/
theorem eqAt_digits {n : ℕ} (u : Fin n → F128) {widths : List ℕ} (hn : widths.sum = n)
    (r : ℕ → ℕ) (hr : ∀ k, r k < 2 ^ widths.getD k 0) :
    eqAt u (∑ k ∈ Finset.range widths.length, 2 ^ digitStart widths k * r k) =
      ∏ k ∈ Finset.range widths.length, eqAt (digitPoint u widths k) (r k) := by
  have hs : digitStart widths widths.length = n := by rw [digitStart, List.take_length, hn]
  rw [(prod_eqAt_digitPoint u widths r hr _).2, hs, eqAt_eq_prod_range]

end Digits

section Carry

variable {widths : List ℕ}

/-- **A matching carry pattern adds the shift to the pointer**: when every digit's carry out is
$\lfloor (D_k + s_k) / 2^{w_k} \rfloor$, the low $m$ digits plus the shift $s_0$ are the digits
$(D_k + s_k) \bmod 2^{w_k}$ plus the carry $s_m$ at bit $s_m$'s position. -/
theorem matchingCarry_sum (D s : ℕ → ℕ) (m : ℕ)
    (hs : ∀ k < m, (D k + s k) / 2 ^ widths.getD k 0 = s (k + 1)) :
    (∑ k ∈ Finset.range m, 2 ^ digitStart widths k * D k) + s 0 =
      (∑ k ∈ Finset.range m, 2 ^ digitStart widths k * ((D k + s k) % 2 ^ widths.getD k 0)) +
        2 ^ digitStart widths m * s m := by
  induction m with
  | zero => simp only [Finset.range_zero, Finset.sum_empty, digitStart, List.take_zero,
      List.sum_nil, pow_zero, one_mul]
  | succ m ih =>
    have key := Nat.div_add_mod (D m + s m) (2 ^ widths.getD m 0)
    rw [hs m (Nat.lt_succ_self m)] at key
    rw [Finset.sum_range_succ, Finset.sum_range_succ, digitStart_succ, pow_add]
    generalize ∑ k ∈ Finset.range m, 2 ^ digitStart widths k * D k = S at ih ⊢
    generalize ∑ k ∈ Finset.range m,
      2 ^ digitStart widths k * ((D k + s k) % 2 ^ widths.getD k 0) = R at ih ⊢
    calc S + 2 ^ digitStart widths m * D m + s 0 = (S + s 0) + 2 ^ digitStart widths m * D m := by
          ring
      _ = R + 2 ^ digitStart widths m * (D m + s m) := by
          rw [ih (fun k hk => hs k (Nat.lt_succ_of_lt hk))]; ring
      _ = R + 2 ^ digitStart widths m * (2 ^ widths.getD m 0 * s (m + 1) +
            (D m + s m) % 2 ^ widths.getD m 0) := by rw [key]
      _ = _ := by ring

/-- The carry out of a path's digit is the carry into the next digit. -/
theorem headOutgoing_eq_headShift (term chunk : ℕ) (lane : Fin 2) :
    headOutgoing term chunk = headShift term (chunk + 1) lane := by
  unfold headOutgoing headShift headIncoming
  rw [ite_eq_right (Nat.succ_ne_zero chunk), add_zero]
  by_cases h : chunk < term
  · rw [ite_eq_left h, ite_eq_left ⟨Nat.succ_pos chunk, h⟩]
  · rw [ite_eq_right h, ite_eq_right fun h' => h h'.2]

/-- **Path `term` matches the digits** $D$ at word `lane`: every digit's carry out is the
carry of $D_k$ plus its shift. -/
def PathMatches (D : ℕ → ℕ) (widths : List ℕ) (term : ℕ) (lane : Fin 2) : Prop :=
  ∀ k < widths.length,
    (D k + headShift term k lane) / 2 ^ widths.getD k 0 = headShift term (k + 1) lane

/-- The value of factor `chunk` of path `term` on the digits $D$, as `headFactorRead_apply`
gives it on a one-hot record. -/
def headFactorValue {n : ℕ} (address : Fin n → F128) (widths : List ℕ) (D : ℕ → ℕ)
    (term chunk : ℕ) (lane : Fin 2) : F128 :=
  if (D chunk + headShift term chunk lane) / 2 ^ widths.getD chunk 0 = headOutgoing term chunk
  then eqAt (digitPoint address widths chunk) (D chunk + headShift term chunk lane) else 0

/-- The number with digits $D$. -/
def digitsValue (widths : List ℕ) (D : ℕ → ℕ) : ℕ :=
  ∑ k ∈ Finset.range widths.length, 2 ^ digitStart widths k * D k

variable {n : ℕ} (address : Fin n → F128) (D : ℕ → ℕ) (lane : Fin 2)

/-- A path's shift into the digit past the top is zero. -/
private theorem headShift_length {term : ℕ} (hterm : term < widths.length) :
    headShift term widths.length lane = 0 := by
  simp only [headShift, headIncoming, Nat.not_le.mpr hterm, and_false, ↓reduceIte,
    Nat.pos_iff_ne_zero.mp (Nat.zero_lt_of_lt hterm), zero_add]

/-- On a matching path the low digits of $A + \ell$ are the shifted digits, with no carry out. -/
private theorem matches_sum {term : ℕ} (hterm : term < widths.length)
    (hm : PathMatches D widths term lane) :
    digitsValue widths D + lane.val = ∑ k ∈ Finset.range widths.length,
      2 ^ digitStart widths k * ((D k + headShift term k lane) % 2 ^ widths.getD k 0) := by
  have h := matchingCarry_sum D (fun k => headShift term k lane) widths.length hm
  simp only [headShift_length lane hterm, Nat.mul_zero, add_zero] at h
  rw [← h]
  simp only [digitsValue, headShift, headIncoming, lt_irrefl, false_and, ↓reduceIte, zero_add]

open Classical in
/-- **The product of a path's head factors** is the equality weight at $A + \ell$ when the path
matches the digits, and zero otherwise. -/
theorem headPath_prod {term : ℕ} (hn : widths.sum = n) (hterm : term < widths.length) :
    ∏ chunk ∈ Finset.range widths.length, headFactorValue address widths D term chunk lane =
      if PathMatches D widths term lane then eqAt address (digitsValue widths D + lane.val)
      else 0 := by
  split_ifs with hm
  · rw [matches_sum D lane hterm hm,
      eqAt_digits address hn _ fun k => Nat.mod_lt _ (by positivity)]
    refine Finset.prod_congr rfl fun k hk => ?_
    rw [headFactorValue, ite_eq_left ((hm k (Finset.mem_range.mp hk)).trans
      (headOutgoing_eq_headShift term k lane).symm), digitPoint, eqAt_mod]
  · obtain ⟨k, hk, hne⟩ : ∃ k < widths.length, ¬ (D k + headShift term k lane) /
        2 ^ widths.getD k 0 = headShift term (k + 1) lane := by
      by_contra hc
      exact hm fun k hk => by_contra fun hne => hc ⟨k, hk, hne⟩
    refine Finset.prod_eq_zero (Finset.mem_range.mpr hk) ?_
    rw [headFactorValue, headOutgoing_eq_headShift term k lane, ite_eq_right hne]

/-- A matching path leaves $A + \ell$ below $2^n$. -/
private theorem matches_lt {term : ℕ} (hn : widths.sum = n) (hterm : term < widths.length)
    (hm : PathMatches D widths term lane) : digitsValue widths D + lane.val < 2 ^ n := by
  have hs : digitStart widths widths.length = n := by rw [digitStart, List.take_length, hn]
  rw [matches_sum D lane hterm hm, ← hs]
  exact (prod_eqAt_digitPoint (fun _ : Fin 0 => (0 : F128)) widths _
    (fun k => Nat.mod_lt _ (by positivity)) _).1

/-- At most one path matches the digits: matching carries are determined digit by digit, and two
paths differ in the carry out of the lower one's stopping digit. -/
private theorem matches_unique {term term' : ℕ} (hterm : term < widths.length)
    (hterm' : term' < widths.length) (hm : PathMatches D widths term lane)
    (hm' : PathMatches D widths term' lane) : term = term' := by
  have agree : ∀ k ≤ widths.length, headShift term k lane = headShift term' k lane := by
    intro k
    induction k with
    | zero => intro _; simp only [headShift, headIncoming, lt_irrefl, false_and, ↓reduceIte]
    | succ k ih =>
      intro hk
      rw [← hm k hk, ← hm' k hk, ih (Nat.le_of_succ_le hk)]
  rcases lt_trichotomy term term' with h | h | h
  · have e := agree (term + 1) (by omega)
    rw [← headOutgoing_eq_headShift, ← headOutgoing_eq_headShift] at e
    simp only [headOutgoing, lt_irrefl, h, ↓reduceIte, Nat.zero_ne_one] at e
  · exact h
  · have e := agree (term' + 1) (by omega)
    rw [← headOutgoing_eq_headShift, ← headOutgoing_eq_headShift] at e
    simp only [headOutgoing, lt_irrefl, h, ↓reduceIte, Nat.one_ne_zero] at e

/-- The carries of $D + \ell$, digit by digit: the carry into the low digit is $\ell$. -/
private def trueCarry (D : ℕ → ℕ) (widths : List ℕ) (lane : Fin 2) : ℕ → ℕ
  | 0 => lane.val
  | k + 1 => (D k + trueCarry D widths lane k) / 2 ^ widths.getD k 0

variable {D} in
/-- A carry of $D + \ell$ is at most one, for digits $D_k < 2^{w_k}$. -/
private theorem trueCarry_le_one (hD : ∀ k < widths.length, D k < 2 ^ widths.getD k 0) :
    ∀ k ≤ widths.length, trueCarry D widths lane k ≤ 1 := by
  intro k
  induction k with
  | zero => intro _; exact Nat.le_of_lt_succ lane.isLt
  | succ k ih =>
    intro hk
    have h1 := ih (Nat.le_of_succ_le hk)
    have h2 := hD k hk
    exact Nat.div_le_of_le_mul (by omega)

variable {D} in
/-- A zero carry of $D + \ell$ stays zero up to the top digit. -/
private theorem trueCarry_zero (hD : ∀ k < widths.length, D k < 2 ^ widths.getD k 0) {k : ℕ}
    (hk : trueCarry D widths lane k = 0) : ∀ i, k + i ≤ widths.length →
      trueCarry D widths lane (k + i) = 0 := by
  intro i
  induction i with
  | zero => intro _; exact hk
  | succ i ih =>
    intro hi
    show (D (k + i) + trueCarry D widths lane (k + i)) / 2 ^ widths.getD (k + i) 0 = 0
    rw [ih (by omega), add_zero]
    exact Nat.div_eq_of_lt (hD _ (by omega))

/-- The carries of $D + \ell$ match the digits and add $\ell$ to the pointer. -/
private theorem trueCarry_sum :
    digitsValue widths D + lane.val =
      (∑ k ∈ Finset.range widths.length,
        2 ^ digitStart widths k * ((D k + trueCarry D widths lane k) % 2 ^ widths.getD k 0)) +
        2 ^ digitStart widths widths.length * trueCarry D widths lane widths.length :=
  matchingCarry_sum (widths := widths) D (trueCarry D widths lane) _ fun _ _ => rfl

/-- **A path matches the digits when $A + \ell$ stays below $2^n$**: the carries of $D + \ell$
end in zero, and the path stops at the first digit that passes no carry on. -/
private theorem matches_exists (hn : widths.sum = n) (hlen : 0 < widths.length)
    (hD : ∀ k < widths.length, D k < 2 ^ widths.getD k 0)
    (hlt : digitsValue widths D + lane.val < 2 ^ n) :
    ∃ term < widths.length, PathMatches D widths term lane := by
  have hs : digitStart widths widths.length = n := by rw [digitStart, List.take_length, hn]
  have htop : trueCarry D widths lane widths.length = 0 := by
    have h := trueCarry_sum D lane (widths := widths)
    rw [hs] at h
    by_contra hne
    have : 2 ^ n ≤ 2 ^ n * trueCarry D widths lane widths.length :=
      Nat.le_mul_of_pos_right _ (Nat.pos_of_ne_zero hne)
    omega
  have hex : ∃ k, trueCarry D widths lane (k + 1) = 0 :=
    ⟨widths.length - 1, by rw [Nat.sub_add_cancel hlen]; exact htop⟩
  classical
  have hterm : Nat.find hex < widths.length := by
    have := Nat.find_min' hex (show trueCarry D widths lane (widths.length - 1 + 1) = 0 by
      rw [Nat.sub_add_cancel hlen]; exact htop)
    omega
  have agree : ∀ k ≤ widths.length,
      trueCarry D widths lane k = headShift (Nat.find hex) k lane := by
    intro k hk
    rcases k with _ | j
    · simp only [trueCarry, headShift, headIncoming, lt_irrefl, false_and, ↓reduceIte, zero_add]
    · rw [← headOutgoing_eq_headShift, headOutgoing]
      split_ifs with hj
      · have h1 := trueCarry_le_one lane hD (j + 1) hk
        have h2 := Nat.find_min hex hj
        omega
      · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt hj)
        have h := trueCarry_zero lane hD (Nat.find_spec hex) i (by omega)
        rwa [Nat.add_right_comm] at h
  exact ⟨Nat.find hex, hterm, fun k hk => by
    rw [← agree k hk.le, ← agree (k + 1) hk]
    rfl⟩

/-- **The head products summed over the carry paths** are the equality weight at $A + \ell$ when
$A + \ell < 2^n$, and zero when $A + \ell$ overflows the pointer: exactly one path matches the
digits in the first case and none in the second. -/
theorem headPaths_sum (hn : widths.sum = n) (hlen : 0 < widths.length)
    (hD : ∀ k < widths.length, D k < 2 ^ widths.getD k 0) :
    ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
        headFactorValue address widths D term chunk lane =
      if digitsValue widths D + lane.val < 2 ^ n then
        eqAt address (digitsValue widths D + lane.val) else 0 := by
  rw [Finset.sum_congr rfl fun term hterm =>
    headPath_prod address D lane hn (Finset.mem_range.mp hterm)]
  split_ifs with hlt
  · obtain ⟨t, ht, hm⟩ := matches_exists D lane hn hlen hD hlt
    rw [Finset.sum_eq_single_of_mem t (Finset.mem_range.mpr ht) fun t' ht' hne =>
      ite_eq_right fun hm' => hne (matches_unique D lane (Finset.mem_range.mp ht') ht hm' hm),
      ite_eq_left hm]
  · exact Finset.sum_eq_zero fun t ht =>
      ite_eq_right fun hm => hlt (matches_lt D lane hn (Finset.mem_range.mp ht) hm)

variable {D} in
/-- **$A + 1$ overflows the pointer exactly when every digit is at its top value** $2^{w_k} - 1$:
then the carry of $A + 1$ runs through every digit. -/
theorem add_one_lt_iff (hn : widths.sum = n)
    (hD : ∀ k < widths.length, D k < 2 ^ widths.getD k 0) :
    digitsValue widths D + 1 < 2 ^ n ↔
      ¬ ∀ k < widths.length, D k + 1 = 2 ^ widths.getD k 0 := by
  have hs : digitStart widths widths.length = n := by rw [digitStart, List.take_length, hn]
  constructor
  · intro hlt hall
    have h := matchingCarry_sum (widths := widths) D (fun _ => 1) widths.length fun k hk => by
      rw [hall k hk, Nat.div_self (Nat.two_pow_pos _)]
    rw [hs, Nat.mul_one] at h
    unfold digitsValue at hlt
    omega
  · intro hnot
    by_contra hge
    refine hnot fun k hk => ?_
    have h := trueCarry_sum D 1 (widths := widths)
    have hR := (prod_eqAt_digitPoint (fun _ : Fin 0 => (0 : F128)) widths
      (fun k => (D k + trueCarry D widths 1 k) % 2 ^ widths.getD k 0)
      (fun k => Nat.mod_lt _ (by positivity)) widths.length).1
    rw [hs, show ((1 : Fin 2) : ℕ) = 1 from rfl] at h
    rw [hs] at hR
    have htop : trueCarry D widths 1 widths.length ≠ 0 := fun h0 => by
      rw [h0, Nat.mul_zero, add_zero] at h
      omega
    have hall : ∀ j ≤ widths.length, trueCarry D widths 1 j = 1 := by
      intro j hj
      rcases j with _ | j
      · rfl
      · have h1 := trueCarry_le_one 1 hD (j + 1) hj
        have h2 : trueCarry D widths 1 (j + 1) ≠ 0 := fun h0 => htop (by
          have := trueCarry_zero 1 hD h0 (widths.length - (j + 1)) (by omega)
          rwa [Nat.add_sub_cancel' hj] at this)
        omega
    have hk1 : (D k + 1) / 2 ^ widths.getD k 0 = 1 := by
      have e : trueCarry D widths 1 (k + 1) =
          (D k + trueCarry D widths 1 k) / 2 ^ widths.getD k 0 := rfl
      rw [hall (k + 1) hk, hall k hk.le] at e
      exact e.symm
    have hDk := hD k hk
    by_contra hne
    rw [Nat.div_eq_of_lt (by omega)] at hk1
    exact Nat.zero_ne_one hk1

end Carry

section Record

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
  {widths : List ℕ} {n : ℕ} (address : Fin n → F128) (lane : Fin 2)

/-- The decoded digits of a one-hot pointer are below their radices. -/
theorem straddleDigit_lt_of_oneHot (h : PointerOneHot bit block widths) :
    ∀ k < widths.length, straddleDigit bit block k (widths.getD k 0) < 2 ^ widths.getD k 0 :=
  fun k hk => by
    have h1 := straddleDigit_le bit block (h k hk)
    have h2 := Nat.two_pow_pos (widths.getD k 0)
    omega

/-- **The head read of a one-hot base pointer, summed over its carry paths**, is the equality
weight $\mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$ at the incremented pointer when $A + \ell < 2^n$,
and zero when $A + \ell$ overflows the pointer.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::flat_products`
(lines 381-386), `crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:108-109` -/
theorem headPaths_apply (hn : widths.sum = n) (hlen : 0 < widths.length)
    (h : PointerOneHot bit block widths) :
    ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
        (headFactorRead address widths term chunk lane).apply bit block widths =
      if straddlePointer bit block widths + lane.val < 2 ^ n then
        eqAt address (straddlePointer bit block widths + lane.val) else 0 := by
  refine (Finset.sum_congr rfl fun term _ => Finset.prod_congr rfl fun chunk hc => ?_).trans
    (headPaths_sum address (fun k => straddleDigit bit block k (widths.getD k 0)) lane hn hlen
      (straddleDigit_lt_of_oneHot bit block h))
  exact headFactorRead_apply bit block address term lane (Finset.mem_range.mp hc)
    (h chunk (Finset.mem_range.mp hc))

/-- **The head read with the overflow read from the carry top cells**: the product of the top
cell reads over the base digits is the carry out of $A + 1$, and the head paths give
$\mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$ unless the word $\ell = 1$ carries out of the pointer.
In characteristic two the coefficient $1 + \ell c$ is zero exactly then.
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`
(lines 206-219) -/
theorem headPaths_apply_carry (hn : widths.sum = n) (hlen : 0 < widths.length)
    (hpos : ∀ k < widths.length, 0 < widths.getD k 0) (h : PointerOneHot bit block widths) :
    ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
        (headFactorRead address widths term chunk lane).apply bit block widths =
      (1 + (lane.val : F128) * ∏ k ∈ Finset.range widths.length,
        (carryTopRead widths k).apply bit block widths) *
        eqAt address (straddlePointer bit block widths + lane.val) := by
  have htop : ∏ k ∈ Finset.range widths.length, (carryTopRead widths k).apply bit block widths =
      if ∀ k ∈ Finset.range widths.length,
        straddleDigit bit block k (widths.getD k 0) + 1 = 2 ^ widths.getD k 0 then 1 else 0 := by
    rw [← Finset.prod_boole]
    exact Finset.prod_congr rfl fun k hk => carryTopRead_apply bit block (Finset.mem_range.mp hk)
      (hpos k (Finset.mem_range.mp hk)) (h k (Finset.mem_range.mp hk))
  rw [headPaths_apply bit block address lane hn hlen h, htop]
  rcases (by omega : lane.val = 0 ∨ lane.val = 1) with hl | hl <;> rw [hl]
  · have hA := straddlePointer_lt bit block h
    rw [hn] at hA
    rw [ite_eq_left (by omega)]
    simp only [Nat.cast_zero, zero_mul, add_zero, one_mul]
  · have hiff := add_one_lt_iff (D := fun k => straddleDigit bit block k (widths.getD k 0)) hn
      (straddleDigit_lt_of_oneHot bit block h)
    have hv : digitsValue widths (fun k => straddleDigit bit block k (widths.getD k 0)) =
        straddlePointer bit block widths := rfl
    rw [hv] at hiff
    simp only [Finset.mem_range]
    by_cases hall : ∀ k < widths.length,
        straddleDigit bit block k (widths.getD k 0) + 1 = 2 ^ widths.getD k 0
    · rw [ite_eq_right (fun hlt => hiff.mp hlt hall), ite_eq_left hall, Nat.cast_one, one_mul,
        CharTwo.add_self_eq_zero, zero_mul]
    · rw [ite_eq_left (hiff.mpr hall), ite_eq_right hall, Nat.cast_one, mul_zero, add_zero,
        one_mul]

end Record

end StraddlePointer

end BinaryJoltQed.Piop.Stages
