import BinaryJoltQed.Piop.Stages.Zicclsm.Port.WrittenTable

/-!
# The write column of the straddle store family on the cube

At a Boolean point $(k, b, j)$, a RAM word, a bit of the word and a cycle, the write column of
the store family is the record increment that the RAM history adds at that word, bit and cycle:
each live store record whose cycle is $j$ adds bit $b$ of lane 0 of its increment $\Delta$ at
its base word $A$ and bit $b$ of lane 1 at $A + 1$. This needs committed cells that are bits,
one-hot pointer digits and a RAM of at least two words. The word $A + 1$ needs no bound: when it
overflows the RAM, the head read weights lane 1 zero, and no RAM word equals $A + 1$.

## Main statements

* `StraddlePointer.writtenRecord_ofBool`: the term of one record of bit-valued, one-hot cells.
* `StraddlePointer.writtenColumn_cube`: the store family's term of
  $\mathrm{WA}_P[k, b, j]$ is the record increment `ZicclsmAdmitted.readingOf ... |>.increment`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open Interactive (OracleBundle)
open BinaryJoltQed.Protocol (bits eq_bits lift_bits)
open BinaryJoltQed.Protocol.EvalContext (eqAt)
open BinaryJoltQed.Protocol.Tables (ofBool)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Straddle (Family)

namespace StraddlePointer

section Bits

variable (bit : StraddleSegment → ℕ → ℕ → Bool)

/-- **The equality weight at a Boolean point** of an index below $2^n$ is the indicator that the
index is the point's. -/
theorem eqAt_bits_of_lt {n c : ℕ} (k : Fin (2 ^ n)) (hc : c < 2 ^ n) :
    eqAt (bits k : Fin n → F128) c = if c = k.val then 1 else 0 := by
  rw [eqAt, eq_bits]
  have hiff : k = ⟨c % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩ ↔ c = k.val := by
    rw [Fin.ext_iff]
    show k.val = c % 2 ^ n ↔ c = k.val
    rw [Nat.mod_eq_of_lt hc]
    exact eq_comm
  exact if_congr hiff rfl rfl

/-- **The word lift of bit-valued cells at a Boolean bit point** is bit $64\ell + b$ of the
decoded increment. -/
theorem deltaWordValue_ofBool (b : Fin (2 ^ 6)) (lane : Fin 2) :
    deltaWordValue (fun s w x => if bit s w x then 1 else 0) (bits b) lane =
      if (straddleDelta bit).getLsbD (64 * lane.val + b.val) then 1 else 0 := by
  have hb : b.val < 64 := b.isLt
  have hread : deltaWordValue (fun s w x => if bit s w x then 1 else 0) (bits b) lane =
      deltaWordRead bit (bits b) lane := by
    simp only [deltaWordValue, deltaWordRead, ite_mul, one_mul, zero_mul]
  rw [hread, deltaWordRead_eq, lift_bits _ b, BitVec.getLsbD_extractLsb']
  simp only [hb, decide_true, Bool.true_and]

variable {logT : ℕ}

/-- **The cycle read of one-hot bit-valued cells at a Boolean cycle** is the indicator that the
decoded cycle is that cycle. -/
theorem cyclePointRead_ofBool (h : PointerOneHot bit .cycle (straddleDigitWidths logT))
    (j : Fin (2 ^ logT)) :
    cyclePointRead (bits j : Fin logT → F128) (straddleDigitWidths logT)
        (fun s w x => if bit s w x then 1 else 0) =
      if straddlePointer bit .cycle (straddleDigitWidths logT) = j.val then 1 else 0 := by
  have hlt := straddlePointer_lt bit .cycle h
  rw [straddleDigitWidths_sum] at hlt
  have hr : ∀ k, straddleDigit bit .cycle k ((straddleDigitWidths logT).getD k 0) <
      2 ^ (straddleDigitWidths logT).getD k 0 := fun k => by
    by_cases hk : k < (straddleDigitWidths logT).length
    · exact straddleDigit_lt_of_oneHot bit .cycle h k hk
    · rw [List.getD_eq_default _ _ (by omega)]
      simp only [straddleDigit, Finset.range_zero, Finset.sum_empty, pow_zero, Nat.lt_one_iff]
  rw [← eqAt_bits_of_lt j hlt, cyclePointRead]
  refine Eq.trans ?_ (eqAt_digits (bits j) (straddleDigitWidths_sum logT) _ hr).symm
  refine Finset.prod_congr rfl fun k hk => ?_
  rw [AffineRead.eval_ofBool,
    equalityRead_apply bit .cycle _ (Finset.mem_range.mp hk) (h k (Finset.mem_range.mp hk))]

variable {logKRam : ℕ}

/-- **The head read of word `lane` of a one-hot bit-valued base pointer at a Boolean RAM word**
is the indicator that $A + \ell$ is that word; an overflowing $A + \ell$ names no word. -/
theorem headWordValue_ofBool (hk : 0 < logKRam)
    (h : PointerOneHot bit .base (straddleDigitWidths logKRam)) (k : Fin (2 ^ logKRam))
    (lane : Fin 2) :
    headWordValue (bits k : Fin logKRam → F128) (straddleDigitWidths logKRam) lane
        (fun s w x => if bit s w x then 1 else 0) =
      if k.val = straddlePointer bit .base (straddleDigitWidths logKRam) + lane.val then 1
      else 0 := by
  have hlen : 0 < (straddleDigitWidths logKRam).length := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
    omega
  simp only [headWordValue, AffineRead.eval_ofBool]
  rw [headPaths_apply bit .base _ lane (straddleDigitWidths_sum logKRam) hlen h]
  generalize straddlePointer bit .base (straddleDigitWidths logKRam) + lane.val = A
  by_cases hA : A < 2 ^ logKRam
  · rw [eqAt_bits_of_lt k hA]
    simp only [hA, ↓reduceIte, eq_comm]
  · have hne : ¬ k.val = A := fun h => hA (h ▸ k.isLt)
    simp only [hA, hne, ↓reduceIte]

/-- **The write term of one record of bit-valued, one-hot cells** at a Boolean point $(k, b, j)$:
when its cycle $C$ is $j$, bit $b$ of lane 0 of $\Delta$ at its base word $A$ and bit $b$ of
lane 1 at $A + 1$, and zero at every other word and cycle. -/
theorem writtenRecord_ofBool (hk : 0 < logKRam)
    (hc : PointerOneHot bit .cycle (straddleDigitWidths logT))
    (hb : PointerOneHot bit .base (straddleDigitWidths logKRam))
    (k : Fin (2 ^ logKRam)) (b : Fin (2 ^ 6)) (j : Fin (2 ^ logT)) :
    writtenRecord (bits k) (bits b) (bits j) (fun s w x => if bit s w x then 1 else 0) =
      if straddlePointer bit .cycle (straddleDigitWidths logT) = j.val then
        rowIncrement ⟨straddlePointer bit .cycle (straddleDigitWidths logT),
          straddlePointer bit .base (straddleDigitWidths logKRam), some (straddleDelta bit)⟩
          k.val b.val
      else 0 := by
  simp only [writtenRecord, Fin.sum_univ_two, deltaWordValue_ofBool,
    cyclePointRead_ofBool bit hc, headWordValue_ofBool bit hk hb, Fin.val_zero, Fin.val_one,
    mul_zero, mul_one, zero_add, add_zero, rowIncrement, Option.getD_some, ofBool]
  generalize straddlePointer bit .base (straddleDigitWidths logKRam) = A
  by_cases hC : straddlePointer bit .cycle (straddleDigitWidths logT) = j.val
  · by_cases h0 : k.val = A
    · have h1 : ¬ k.val = A + 1 := by omega
      simp only [eq_true hC, eq_true h0, eq_false h1, ↓reduceIte, mul_one, mul_zero, add_zero]
    · simp only [eq_true hC, eq_false h0, ↓reduceIte, mul_one, mul_zero, zero_add, mul_ite]
  · simp only [eq_false hC, ↓reduceIte, mul_zero, zero_mul, add_zero]

end Bits

/-- A filtered sum over a list range is the sum of the indicator-weighted terms. -/
theorem list_range_filter_sum (n : ℕ) (p : ℕ → Prop) [DecidablePred p] (f : ℕ → F128) :
    (((List.range n).filter fun g => decide (p g)).map f).sum =
      ∑ g ∈ Finset.range n, if p g then f g else 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.map_append, List.sum_append, ih,
      Finset.sum_range_succ]
    by_cases hn : p n <;> simp [hn]

section Column

variable (adm : ZicclsmAdmitted) {O : OracleBundle} (view : TableView adm.layout O)

/-- **The store family's write column on the cube is the record increment**: at a RAM word
$k$, a bit $b$ and a cycle $j$, for committed cells that are bits, one-hot digits on every live
record and a RAM of at least two words, the store family's `PortWrite` term is the increment
that the decoded store records add to bit $b$ of word $k$ at cycle $j$. -/
theorem writtenColumn_cube {d : O.Data}
    (cellBits : ∀ j z, view.cells d j z = 0 ∨ view.cells d j z = 1)
    (hk : 0 < adm.layout.logKRam) {m : ℕ} (hm : adm.occupancy.records .store = some m)
    (h : StraddleDigitsOneHot adm view d) (k : Fin (2 ^ adm.layout.logKRam)) (b : Fin (2 ^ 6))
    (j : Fin (2 ^ adm.layout.logT)) :
    writtenColumn adm.placement adm.ranks view d (adm.census .store).live (bits k) (bits b)
        (bits j) =
      (adm.readingOf (adm.straddleRowsOf view d)).increment k b j := by
  have hs : adm.occupancy.hasStore = true := by
    simpa only [ZicclsmOccupancy.hasStore, ZicclsmOccupancy.records,
      Option.isSome_iff_exists] using ⟨m, hm⟩
  have hcell : ∀ g, straddleRecordValue adm.placement adm.ranks adm.layout.logKRam view d
      .store g = fun s w x =>
        if straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d .store g s w x
        then 1 else 0 := fun g => funext fun s => funext fun w => funext fun x =>
    view.cellValue_eq_ite_cellSet cellBits _
  simp only [ZicclsmAdmitted.readingOf, hs, ↓reduceIte, list_range_filter_sum, writtenColumn,
    hcell]
  refine Finset.sum_congr rfl fun g hg => ?_
  have hd := h .store m hm g (Finset.mem_range.mp hg)
  rw [writtenRecord_ofBool _ hk hd.1 hd.2]
  rfl

end Column

end StraddlePointer

end BinaryJoltQed.Piop.Stages
