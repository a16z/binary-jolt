import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Pointers

/-!
# The affine pointer reads of a straddle record on the cube

On a record whose cells are bits and whose digits each set at most one indicator, every port read
of `Zicclsm/Port/Pointers.lean` takes the value that Rust's honest record gives it: the read of a
digit function is that function at the decoded digit, because the stored weights $f(v) + f(0)$
and the constant $f(0)$ add to $f(v)$ in characteristic two, and to $f(0)$ when no cell is set.

## Main statements

* `StraddlePointer.digitCellSum_of_count_le`: the set cells of a one-hot digit sum to the weight
  of the decoded digit.
* `StraddlePointer.digitRead_apply`, `StraddlePointer.equalityRead_apply`,
  `StraddlePointer.headFactorRead_apply`: a digit read is its function at the decoded digit.
* `StraddlePointer.carryTopRead_apply`: the top cell read is the carry bit of the digit.
* `StraddlePointer.byteAddressRead_apply`: the byte-address read is the lift of $8A$ for the
  decoded base pointer $A$.
* `StraddlePointer.paddingRead_apply`: the unused-pointer read weights the nonzero digits.
* `StraddlePointer.deltaWordRead_eq`: the word read is the lift of a lane of the decoded increment.
* `StraddlePointer.byteAddressRead_decodedRows`, `StraddlePointer.deltaWordRead_decodedRows`: the
  byte address and the stored word of a decoded straddle record.
* `straddleDigitWidths_pos`: every digit of a pointer of at least one bit is at least one bit wide.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (eqAt slice)
open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family)

/-- **Every digit of a pointer of at least one bit is at least one bit wide**: there are
$\lceil n/4 \rceil \le n$ digits, so each has at least $\lfloor n / \lceil n/4 \rceil \rfloor \ge 1$
bits. -/
theorem straddleDigitWidths_pos {bits digit : ℕ} (hbits : 0 < bits)
    (hd : digit < (straddleDigitWidths bits).length) :
    0 < (straddleDigitWidths bits).getD digit 0 := by
  have hlen : (straddleDigitWidths bits).length = (bits + 3) / 4 := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
  rw [hlen] at hd
  have hle : (bits + 3) / 4 ≤ bits := by omega
  have hpos : 0 < bits / ((bits + 3) / 4) := Nat.div_pos hle (by omega)
  simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.getD_eq_getElem?_getD,
    List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some]
  omega

namespace StraddlePointer

section Cells

/-- With at most one set element, the sum of `g ∘ val` over the set elements is `g` of the sum of
`val`, when `g 0 = 0`. -/
private theorem sum_ite_of_card_le_one {α M : Type} [AddCommMonoid M] (s : Finset α)
    (p : α → Prop) [DecidablePred p] (val : α → ℕ) (g : ℕ → M) (g0 : g 0 = 0)
    (h : (s.filter p).card ≤ 1) :
    ∑ x ∈ s, (if p x then g (val x) else 0) = g (∑ x ∈ s, if p x then val x else 0) := by
  rw [← Finset.sum_filter, ← Finset.sum_filter]
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp h with h0 | h1
  · rw [Finset.card_eq_zero.mp h0, Finset.sum_empty, Finset.sum_empty, g0]
  · obtain ⟨a, ha⟩ := Finset.card_eq_one.mp h1
    rw [ha, Finset.sum_singleton, Finset.sum_singleton]

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)

/-- **The set cells of a one-hot digit sum to the weight of the decoded digit**, for a weight that
vanishes at zero: no set cell gives zero, and one set cell gives the weight of its value. -/
theorem digitCellSum_of_count_le {digit width : ℕ} {weight : ℕ → F128}
    (h : straddleDigitCount bit block digit width ≤ 1) (h0 : weight 0 = 0) :
    digitCellSum bit block digit width weight =
      weight (straddleDigit bit block digit width) := by
  have hc : ((((Finset.range width).sigma fun l => Finset.range (2 ^ l))).filter
      fun x => bit (block digit x.1) x.1 x.2 = true).card ≤ 1 := by
    rw [Finset.card_eq_sum_ones, Finset.sum_filter]
    rw [straddleDigitCount, Finset.sum_sigma'] at h
    exact h
  have key := sum_ite_of_card_le_one _ _ (fun x => indicatorValue width x.1 x.2) weight h0 hc
  rw [← Finset.sum_sigma' (Finset.range width) (fun l => Finset.range (2 ^ l))
      (fun l x => if bit (block digit l) l x = true then weight (indicatorValue width l x) else 0),
    ← Finset.sum_sigma' (Finset.range width) (fun l => Finset.range (2 ^ l))
      (fun l x => if bit (block digit l) l x = true then indicatorValue width l x else 0)] at key
  exact key

/-- The set cells of a digit read only the weights of nonzero values. -/
theorem digitCellSum_congr {digit width : ℕ} {weight weight' : ℕ → F128}
    (h : ∀ value, value ≠ 0 → weight value = weight' value) :
    digitCellSum bit block digit width weight = digitCellSum bit block digit width weight' :=
  Finset.sum_congr rfl fun logBlock _ => Finset.sum_congr rfl fun x _ => by
    rw [h (indicatorValue width logBlock x) (Nat.succ_ne_zero _)]

/-- A read whose weights vanish off digit `digit` is its constant plus the set cells of that
digit. -/
theorem AffineRead.apply_single (read : AffineRead) {widths : List ℕ} {digit : ℕ}
    (hd : digit < widths.length) (hoff : ∀ d, d ≠ digit → ∀ value, read.weight d value = 0) :
    read.apply bit block widths =
      read.constant + digitCellSum bit block digit (widths.getD digit 0) (read.weight digit) := by
  refine congrArg (read.constant + ·) (Finset.sum_eq_single_of_mem digit
    (Finset.mem_range.mpr hd) fun d _ hne => ?_)
  simp only [digitCellSum, hoff d hne, ite_self, Finset.sum_const_zero]

/-- **A read of a one-hot pointer** is its constant plus each digit's weight at the decoded digit,
for weights that vanish at zero. -/
theorem AffineRead.apply_of_oneHot (read : AffineRead) {widths : List ℕ}
    (h : PointerOneHot bit block widths) (h0 : ∀ digit, read.weight digit 0 = 0) :
    read.apply bit block widths = read.constant + ∑ digit ∈ Finset.range widths.length,
      read.weight digit (straddleDigit bit block digit (widths.getD digit 0)) :=
  congrArg (read.constant + ·) (Finset.sum_congr rfl fun digit hd =>
    digitCellSum_of_count_le bit block (h digit (Finset.mem_range.mp hd)) (h0 digit))

end Cells

section Reads

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
  {widths : List ℕ}

/-- **The affine read of a digit function is the function at the decoded digit**, on a one-hot
digit: Rust's `AuxRead::digit` reads $f(v)$ from the record of digit value $v$. -/
theorem digitRead_apply {digit : ℕ} (hd : digit < widths.length)
    (h : straddleDigitCount bit block digit (widths.getD digit 0) ≤ 1) (f : ℕ → F128) :
    (digitRead digit f).apply bit block widths =
      f (straddleDigit bit block digit (widths.getD digit 0)) := by
  have hw : (digitRead digit f).weight digit = fun value => f value + f 0 := by
    funext value
    simp only [digitRead, ↓reduceIte]
  rw [AffineRead.apply_single bit block _ hd fun d hne _ => by
      simp only [digitRead, hne, ↓reduceIte], hw,
    digitCellSum_of_count_le bit block h (CharTwo.add_self_eq_zero (f 0))]
  change f 0 + (f _ + f 0) = _
  rw [add_left_comm, CharTwo.add_self_eq_zero, add_zero]

/-- **The equality read of a one-hot digit** is the digit's equality weight at its slice of the
point: the cycle reads at $r_3$, $r_4$ and $r_5$, the base direct read and the mirrored reads. -/
theorem equalityRead_apply {n : ℕ} (point : Fin n → F128) {digit : ℕ}
    (hd : digit < widths.length)
    (h : straddleDigitCount bit block digit (widths.getD digit 0) ≤ 1) :
    (equalityRead point widths digit).apply bit block widths =
      eqAt (digitPoint point widths digit) (straddleDigit bit block digit (widths.getD digit 0)) :=
  digitRead_apply bit block hd h _

/-- **A head factor of a one-hot digit** reads the equality weight at the digit's slice of the
address of the low digit of $D + s$ when the carry out of $D + s$ is the path's, and zero
otherwise, for the decoded digit $D$ and the shift $s$ of `headShift`. -/
theorem headFactorRead_apply {n : ℕ} (address : Fin n → F128) (term : ℕ) (lane : Fin 2)
    {chunk : ℕ} (hd : chunk < widths.length)
    (h : straddleDigitCount bit block chunk (widths.getD chunk 0) ≤ 1) :
    (headFactorRead address widths term chunk lane).apply bit block widths =
      let digitValue := straddleDigit bit block chunk (widths.getD chunk 0)
      if (digitValue + headShift term chunk lane) / 2 ^ widths.getD chunk 0 =
          headOutgoing term chunk
      then eqAt (digitPoint address widths chunk) (digitValue + headShift term chunk lane)
      else 0 :=
  digitRead_apply bit block hd h _

/-- **The top cell read of a one-hot digit is its carry bit**: one exactly when the decoded digit
is $2^k - 1$, so that adding a carry overflows it. -/
theorem carryTopRead_apply {chunk : ℕ} (hd : chunk < widths.length)
    (hw : 0 < widths.getD chunk 0)
    (h : straddleDigitCount bit block chunk (widths.getD chunk 0) ≤ 1) :
    (carryTopRead widths chunk).apply bit block widths =
      if straddleDigit bit block chunk (widths.getD chunk 0) + 1 = 2 ^ widths.getD chunk 0
      then 1 else 0 := by
  have hweight : (carryTopRead widths chunk).weight chunk =
      fun value => if value + 1 = 2 ^ widths.getD chunk 0 then 1 else 0 := by
    funext value
    simp only [carryTopRead, true_and]
  have h0 : (0 + 1 = 2 ^ widths.getD chunk 0) = False :=
    eq_false (Nat.ne_of_lt (by rw [Nat.zero_add]; exact Nat.one_lt_two_pow hw.ne'))
  rw [AffineRead.apply_single bit block _ hd fun d hne _ => by
      simp only [carryTopRead, hne, false_and, ↓reduceIte], hweight,
    digitCellSum_of_count_le bit block h (by simp only [h0, ↓reduceIte])]
  exact zero_add _

/-- **The unused-pointer read of a one-hot pointer** is the sum of the weights $\beta''_d$ of the
digits whose decoded value is nonzero and accepted by `holds`. -/
theorem paddingRead_apply (h : PointerOneHot bit block widths) (beta : ℕ → F128)
    (holds : ℕ → ℕ → Bool) :
    (paddingRead beta holds).apply bit block widths =
      ∑ digit ∈ Finset.range widths.length,
        let digitValue := straddleDigit bit block digit (widths.getD digit 0)
        if digitValue ≠ 0 ∧ holds digit digitValue then beta digit else 0 := by
  refine (zero_add _).trans (Finset.sum_congr rfl fun digit hd => ?_)
  rw [digitCellSum_congr bit block (weight' := fun value =>
      if value ≠ 0 ∧ holds digit value then beta digit else 0)
      fun value hv => by simp only [paddingRead, hv, ne_eq, not_false_eq_true, true_and],
    digitCellSum_of_count_le bit block (h digit (Finset.mem_range.mp hd))
      (by simp only [ne_eq, not_true_eq_false, false_and, ite_false])]

end Reads

section Address

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
  {widths : List ℕ}

/-- The lift of the zero word is zero. -/
private theorem lift_ofNat_zero (bitPoint : Fin 6 → F128) :
    lift (BitVec.ofNat 64 0) bitPoint = 0 := by
  simp only [lift, BitVec.getLsbD_ofNat, Nat.zero_testBit, Bool.and_false, Bool.false_eq_true,
    ite_false, mul_zero, Finset.sum_const_zero]

/-- **The lift splits over disjoint bits**: for $b < 2^k$ the word $2^k a + b$ has the bits of
$2^k a$ and of $b$, and the lift is linear in the bits. -/
private theorem lift_ofNat_add (bitPoint : Fin 6 → F128) (a : ℕ) {b k : ℕ} (hb : b < 2 ^ k) :
    lift (BitVec.ofNat 64 (2 ^ k * a + b)) bitPoint =
      lift (BitVec.ofNat 64 (2 ^ k * a)) bitPoint + lift (BitVec.ofNat 64 b) bitPoint := by
  simp only [lift, ← Finset.sum_add_distrib, ← mul_add]
  refine Finset.sum_congr rfl fun i _ => congrArg (_ * ·) ?_
  simp only [BitVec.getLsbD_ofNat, Nat.testBit_two_pow_mul_add a hb, Nat.testBit_two_pow_mul]
  by_cases hi : i.val < k
  · simp only [hi, ite_true, ge_iff_le, Nat.not_le.mpr hi, decide_false, Bool.false_and,
      Bool.and_false, Bool.false_eq_true, ite_false, zero_add]
  · have hbit : b.testBit i.val = false :=
      Nat.testBit_lt_two_pow (hb.trans_le (Nat.pow_le_pow_right (by norm_num) (by omega)))
    simp only [hi, ite_false, ge_iff_le, Nat.le_of_not_lt hi, decide_true, Bool.true_and, hbit,
      Bool.and_false, Bool.false_eq_true, add_zero]

/-- The low `n` digits of a one-hot pointer are below $2^s$, for the bit $s$ where digit `n`
starts. -/
private theorem partialPointer_lt (h : PointerOneHot bit block widths) {n : ℕ}
    (hn : n ≤ widths.length) :
    ∑ digit ∈ Finset.range n,
        2 ^ digitStart widths digit * straddleDigit bit block digit (widths.getD digit 0) <
      2 ^ digitStart widths n := by
  have hget : ∀ d < n, (widths.take n).getD d 0 = widths.getD d 0 := fun d hd => by
    simp only [List.getD_eq_getElem?_getD, List.getElem?_take, hd, ite_true]
  have hlen : (widths.take n).length = n := by rw [List.length_take, Nat.min_eq_left hn]
  have hoh : PointerOneHot bit block (widths.take n) := fun d hd => by
    rw [hlen] at hd
    rw [hget d hd]
    exact h d (by omega)
  have hlt := straddlePointer_lt bit block hoh
  rw [straddlePointer, hlen] at hlt
  refine lt_of_eq_of_lt (Finset.sum_congr rfl fun d hd => ?_) hlt
  have hd' := Finset.mem_range.mp hd
  rw [List.take_take, Nat.min_eq_left hd'.le, hget d hd', digitStart]

/-- **The byte-address read of a one-hot base pointer is the lift of $8A$**, for the decoded base
pointer $A$: the digits occupy disjoint bits of $8A$, so the lifts of the digits add up to it. -/
theorem byteAddressRead_apply (bitPoint : Fin 6 → F128) (h : PointerOneHot bit block widths) :
    (byteAddressRead bitPoint widths).apply bit block widths =
      lift (BitVec.ofNat 64 (8 * straddlePointer bit block widths)) bitPoint := by
  rw [AffineRead.apply_of_oneHot bit block _ h fun _ => by
    simp only [byteAddressRead, Nat.mul_zero, lift_ofNat_zero]]
  refine (zero_add _).trans ?_
  have step : ∀ n ≤ widths.length, ∑ digit ∈ Finset.range n,
      lift (BitVec.ofNat 64 (2 ^ (3 + digitStart widths digit) *
        straddleDigit bit block digit (widths.getD digit 0))) bitPoint =
      lift (BitVec.ofNat 64 (2 ^ 3 * ∑ digit ∈ Finset.range n,
        2 ^ digitStart widths digit * straddleDigit bit block digit (widths.getD digit 0)))
        bitPoint := by
    intro n
    induction n with
    | zero => intro _; rw [Finset.sum_range_zero, Finset.sum_range_zero, Nat.mul_zero,
        lift_ofNat_zero]
    | succ n ih =>
      intro hn
      have hlt := partialPointer_lt bit block h (Nat.le_of_succ_le hn)
      rw [Finset.sum_range_succ, Finset.sum_range_succ, ih (Nat.le_of_succ_le hn)]
      generalize ∑ digit ∈ Finset.range n, 2 ^ digitStart widths digit *
        straddleDigit bit block digit (widths.getD digit 0) = S at hlt ⊢
      generalize straddleDigit bit block n (widths.getD n 0) = D
      have e : 2 ^ 3 * (S + 2 ^ digitStart widths n * D) =
          2 ^ (3 + digitStart widths n) * D + 2 ^ 3 * S := by ring
      have hb : 2 ^ 3 * S < 2 ^ (3 + digitStart widths n) := by
        rw [pow_add]
        exact Nat.mul_lt_mul_of_pos_left hlt (by norm_num)
      rw [e, lift_ofNat_add bitPoint D hb, add_comm]
  exact step _ le_rfl

end Address

section Word

variable (bit : StraddleSegment → ℕ → ℕ → Bool)

/-- The number with bit `x` set exactly when `g x`, for `x < n`, is below $2^n$ and has those
bits. -/
private theorem sum_pow_testBit (g : ℕ → Bool) (n : ℕ) :
    (∑ x ∈ Finset.range n, if g x then 2 ^ x else 0) < 2 ^ n ∧
      ∀ j, (∑ x ∈ Finset.range n, if g x then 2 ^ x else 0).testBit j =
        (decide (j < n) && g j) := by
  induction n with
  | zero => exact ⟨by simp only [Finset.range_zero, Finset.sum_empty, pow_zero, Nat.lt_one_iff],
      fun j => by simp only [Finset.range_zero, Finset.sum_empty, Nat.zero_testBit,
        Nat.not_lt_zero, decide_false, Bool.false_and]⟩
  | succ n ih =>
    obtain ⟨hlt, hbit⟩ := ih
    have e : (∑ x ∈ Finset.range (n + 1), if g x then 2 ^ x else 0) =
        2 ^ n * (if g n then 1 else 0) + ∑ x ∈ Finset.range n, if g x then 2 ^ x else 0 := by
      rw [Finset.sum_range_succ, add_comm]
      cases g n <;> simp only [Bool.false_eq_true, ite_false, ite_true, Nat.mul_zero, Nat.mul_one]
    rw [e]
    refine ⟨?_, fun j => ?_⟩
    · have : 2 ^ n * (if g n then 1 else 0) ≤ 2 ^ n := by
        split <;> simp only [Nat.mul_one, Nat.mul_zero, le_refl, Nat.zero_le]
      rw [pow_succ]
      omega
    · rw [Nat.testBit_two_pow_mul_add _ hlt, hbit]
      by_cases hj : j < n
      · simp only [hj, ite_true, decide_true, Bool.true_and, show j < n + 1 by omega]
      · simp only [hj, ite_false]
        by_cases hjn : j = n
        · subst hjn
          cases g j <;> simp only [Nat.sub_self, Nat.lt_add_one, decide_true, Bool.and_true,
            Bool.and_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_testBit, Nat.testBit_one_zero]
        · have hlt1 : (if g n then 1 else 0) < 2 ^ (j - n) :=
            lt_of_le_of_lt (by split <;> omega) (Nat.one_lt_two_pow (by omega))
          rw [Nat.testBit_lt_two_pow hlt1]
          simp only [show ¬ j < n + 1 by omega, decide_false, Bool.false_and]

/-- Bit `j < 128` of the decoded increment is increment cell `j`. -/
private theorem straddleDelta_getLsbD {j : ℕ} (hj : j < 128) :
    (straddleDelta bit).getLsbD j = bit .delta 7 j := by
  rw [straddleDelta, BitVec.getLsbD_ofNat, (sum_pow_testBit (fun x => bit .delta 7 x) 128).2 j]
  simp only [hj, decide_true, Bool.true_and]

/-- **The word read of a store is the lift of a lane of its decoded increment**: lane $\ell$ of
$\Delta$ is its bits $64\ell, \dots, 64\ell + 63$, and the read weights bit $z$ of the lane by
$\mathrm{eq}(p, z)$. -/
theorem deltaWordRead_eq (bitPoint : Fin 6 → F128) (lane : Fin 2) :
    deltaWordRead bit bitPoint lane =
      lift ((straddleDelta bit).extractLsb' (64 * lane.val) 64) bitPoint := by
  have hlift : lift ((straddleDelta bit).extractLsb' (64 * lane.val) 64) bitPoint =
      ∑ z ∈ Finset.range 64, if bit .delta 7 (64 * lane.val + z) then eqAt bitPoint z else 0 := by
    have hterm : ∀ i : Fin (2 ^ 6), Protocol.eq bitPoint (Protocol.bits i) *
        (if ((straddleDelta bit).extractLsb' (64 * lane.val) 64).getLsbD i.val then 1 else 0) =
        (fun z => if bit .delta 7 (64 * lane.val + z) then eqAt bitPoint z else 0) i.val := by
      intro i
      have hi : i.val < 64 := i.isLt
      have hlane := lane.isLt
      have hfin : (⟨i.val % 2 ^ 6, Nat.mod_lt _ (Nat.two_pow_pos 6)⟩ : Fin (2 ^ 6)) = i :=
        Fin.ext (Nat.mod_eq_of_lt i.isLt)
      rw [BitVec.getLsbD_extractLsb', straddleDelta_getLsbD bit (by omega)]
      simp only [hi, decide_true, Bool.true_and, eqAt, hfin]
      split <;> simp only [mul_one, mul_zero]
    rw [lift, Finset.sum_congr rfl fun i _ => hterm i]
    exact Fin.sum_univ_eq_sum_range
      (fun z => if bit .delta 7 (64 * lane.val + z) then eqAt bitPoint z else 0) (2 ^ 6)
  rw [hlift, deltaWordRead, show 128 = 64 + 64 from rfl, Finset.sum_range_add]
  have low : ∑ z ∈ Finset.range 64,
      (if bit .delta 7 z then deltaWordWeight bitPoint lane z else 0) =
      ∑ z ∈ Finset.range 64, if bit .delta 7 z then
        (if 0 = lane.val then eqAt bitPoint z else 0) else 0 :=
    Finset.sum_congr rfl fun z hz => by
      have hz' := Finset.mem_range.mp hz
      rw [deltaWordWeight, Nat.div_eq_of_lt hz', Nat.mod_eq_of_lt hz']
  have high : ∑ z ∈ Finset.range 64,
      (if bit .delta 7 (64 + z) then deltaWordWeight bitPoint lane (64 + z) else 0) =
      ∑ z ∈ Finset.range 64, if bit .delta 7 (64 + z) then
        (if 1 = lane.val then eqAt bitPoint z else 0) else 0 :=
    Finset.sum_congr rfl fun z hz => by
      have hz' := Finset.mem_range.mp hz
      have h1 : (64 + z) / 64 = 1 := by omega
      have h2 : (64 + z) % 64 = z := by omega
      rw [deltaWordWeight, h1, h2]
  rw [low, high]
  rcases (by omega : lane.val = 0 ∨ lane.val = 1) with hl | hl <;>
    simp only [hl, Nat.mul_zero, Nat.mul_one, ↓reduceIte, Nat.zero_ne_one,
      Nat.one_ne_zero, ite_self, Finset.sum_const_zero, add_zero, zero_add]

end Word

section Rows

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) (logKRam : ℕ) {logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The byte-address read of a decoded record is the lift of its byte address**: on rank `g` of
`family` with one-hot pointers, the read of the base pointer's cells is the lift of $8A$ for the
decoded base word $A$. -/
theorem byteAddressRead_decodedRows (bitPoint : Fin 6 → F128) {family : Family} {g : ℕ}
    (h : DecodedOneHot placement ranks logKRam view d family g) :
    (byteAddressRead bitPoint (straddleDigitWidths logKRam)).apply
        (straddleRecordBit placement ranks logKRam view d family g) .base
        (straddleDigitWidths logKRam) =
      lift (BitVec.ofNat 64 (8 * (decodedRows placement ranks logKRam view d family g).baseWord))
        bitPoint :=
  byteAddressRead_apply _ _ bitPoint h.2

/-- **The word read of a decoded store is the lift of a lane of its increment**: on a rank that
decodes to the increment $\Delta$, the word read at lane $\ell$ is the lift of bits
$64\ell, \dots, 64\ell + 63$ of $\Delta$. Only a store decodes to an increment. -/
theorem deltaWordRead_decodedRows (bitPoint : Fin 6 → F128) (lane : Fin 2) {family : Family}
    {g : ℕ} {delta : BitVec 128}
    (h : (decodedRows placement ranks logKRam view d family g).delta = some delta) :
    deltaWordRead (straddleRecordBit placement ranks logKRam view d family g) bitPoint lane =
      lift (delta.extractLsb' (64 * lane.val) 64) bitPoint := by
  have hdelta : straddleDelta (straddleRecordBit placement ranks logKRam view d family g) =
      delta := by
    by_cases hf : family = .store
    · simpa only [decodedRows, hf, ↓reduceIte, Option.some.injEq] using h
    · simp only [decodedRows, hf, ↓reduceIte, reduceCtorEq] at h
  rw [deltaWordRead_eq, hdelta]

end Rows

end StraddlePointer

end BinaryJoltQed.Piop.Stages
