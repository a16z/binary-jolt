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
* `StraddlePointer.pointMultilinear_prod_digits`: a product of multilinear functions of the
  digit slices of a point is multilinear in the point.
* `StraddlePointer.writtenColumn_mle`: on all committed data the write column is the
  multilinear extension in $(a_{\mathrm{ram}}, b, r_5)$ of its values on the cube.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open Interactive (OracleBundle)
open BinaryJoltQed.Protocol (bits eq_bits lift_bits)
open BinaryJoltQed.Protocol.EvalContext (eqAt mleAt)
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

/-! ## Multilinearity -/

section Multilinear

/-- **A function of a point is multilinear** when it is the multilinear extension of its values
on the cube: $F(u) = \sum_k \mathrm{eq}(u, k)\,F(k)$. -/
def PointMultilinear {n : ℕ} (F : (Fin n → F128) → F128) : Prop :=
  ∀ u, F u = mleAt u fun k => F (bits k)

variable {n : ℕ}

/-- An equality weight $\mathrm{eq}(u, v)$ is multilinear in $u$. -/
theorem pointMultilinear_eqAt (v : ℕ) : PointMultilinear fun u : Fin n → F128 => eqAt u v := by
  intro u
  simp only [eqAt, mleAt, eq_bits, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq',
    Finset.mem_univ, ↓reduceIte]

/-- The zero function is multilinear. -/
theorem pointMultilinear_zero : PointMultilinear fun _ : Fin n → F128 => (0 : F128) := by
  intro u
  simp only [mleAt, mul_zero, Finset.sum_const_zero]

/-- A sum of two multilinear functions is multilinear. -/
theorem pointMultilinear_add {F G : (Fin n → F128) → F128} (hF : PointMultilinear F)
    (hG : PointMultilinear G) : PointMultilinear fun u => F u + G u := fun u => by
  rw [mleAt_add, ← hF u, ← hG u]

/-- A multilinear function times a constant is multilinear. -/
theorem pointMultilinear_const_mul (c : F128) {F : (Fin n → F128) → F128}
    (hF : PointMultilinear F) : PointMultilinear fun u => c * F u := fun u => by
  rw [mleAt_const_mul, ← hF u]

/-- A multilinear function gated by a condition on no coordinate is multilinear. -/
theorem pointMultilinear_ite (p : Prop) [Decidable p] {F : (Fin n → F128) → F128}
    (hF : PointMultilinear F) : PointMultilinear fun u => if p then F u else 0 := by
  by_cases hp : p
  · simpa only [hp, ↓reduceIte] using hF
  · simpa only [hp, ↓reduceIte] using pointMultilinear_zero

/-- Reading at a point commutes with a finite sum of tables. -/
theorem mleAt_finsetSum {ι : Type} (s : Finset ι) (u : Fin n → F128)
    (f : ι → Fin (2 ^ n) → F128) :
    (mleAt u fun k => ∑ i ∈ s, f i k) = ∑ i ∈ s, mleAt u (f i) := by
  simp only [mleAt, Finset.mul_sum]
  exact Finset.sum_comm

/-- A finite sum of multilinear functions is multilinear. -/
theorem pointMultilinear_sum {ι : Type} (s : Finset ι) {F : ι → (Fin n → F128) → F128}
    (hF : ∀ i ∈ s, PointMultilinear (F i)) : PointMultilinear fun u => ∑ i ∈ s, F i u :=
  fun u => by
    rw [mleAt_finsetSum]
    exact Finset.sum_congr rfl fun i hi => hF i hi u

/-- The multilinear extension as a sum over the indices below $2^n$. -/
theorem mleAt_eq_sum_range (u : Fin n → F128) (f : Fin (2 ^ n) → F128) :
    mleAt u f = ∑ x ∈ Finset.range (2 ^ n),
      eqAt u x * f ⟨x % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩ := by
  rw [mleAt, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun i _ => ?_
  have hi : (⟨i.val % 2 ^ n, Nat.mod_lt _ (Nat.two_pow_pos n)⟩ : Fin (2 ^ n)) = i :=
    Fin.ext (Nat.mod_eq_of_lt i.isLt)
  simp only [eqAt, hi]

/-- **A product of multilinear functions of the digit slices is multilinear**: when the widths
sum to the point's length, each digit's factor expands over the equality weights of its slice,
and a product of these weights over the digits is one equality weight of the whole point
(`eqAt_digits`). -/
theorem pointMultilinear_prod_digits {widths : List ℕ} (hn : widths.sum = n)
    (φ : (c : ℕ) → (Fin (widths.getD c 0) → F128) → F128)
    (hφ : ∀ c, PointMultilinear (φ c)) :
    PointMultilinear fun u : Fin n → F128 =>
      ∏ c ∈ Finset.range widths.length, φ c (digitPoint u widths c) := by
  set s := Finset.range widths.length
  let t : ℕ → Finset ℕ := fun c => Finset.range (2 ^ widths.getD c 0)
  let r : (∀ c ∈ s, ℕ) → ℕ → ℕ := fun V c => if h : c ∈ s then V c h else 0
  let coef : (∀ c ∈ s, ℕ) → F128 := fun V => ∏ x ∈ s.attach,
    φ x.1 (bits ⟨V x.1 x.2 % 2 ^ widths.getD x.1 0, Nat.mod_lt _ (Nat.two_pow_pos _)⟩)
  have hr : ∀ V ∈ s.pi t, ∀ c, r V c < 2 ^ widths.getD c 0 := fun V hV c => by
    by_cases hc : c ∈ s
    · simpa only [r, hc, dite_true] using Finset.mem_range.mp (Finset.mem_pi.mp hV c hc)
    · rw [List.getD_eq_default _ _ (by simpa only [s, Finset.mem_range, not_lt] using hc)]
      simp only [r, hc, dite_false, pow_zero, Nat.lt_one_iff]
  have hrep : (fun u : Fin n → F128 => ∏ c ∈ s, φ c (digitPoint u widths c)) = fun u =>
      ∑ V ∈ s.pi t, coef V *
        eqAt u (∑ c ∈ s, 2 ^ digitStart widths c * r V c) := by
    funext u
    rw [Finset.prod_congr rfl fun c _ => (hφ c (digitPoint u widths c)).trans
      (mleAt_eq_sum_range _ _), Finset.prod_sum]
    refine Finset.sum_congr rfl fun V hV => ?_
    rw [Finset.prod_mul_distrib, mul_comm, eqAt_digits u hn _ (hr V hV)]
    congr 1
    rw [← Finset.prod_attach s]
    exact Finset.prod_congr rfl fun x _ => by simp only [r, x.2, dite_true]
  rw [hrep]
  exact pointMultilinear_sum _ fun V _ =>
    pointMultilinear_const_mul _ (pointMultilinear_eqAt _)

/-- **An affine read with multilinear weights is multilinear**: the cells enter as constant
factors. -/
theorem pointMultilinear_eval {w : ℕ} (read : (Fin w → F128) → AffineRead)
    (cell : StraddleSegment → ℕ → ℕ → F128) (block : ℕ → ℕ → StraddleSegment)
    (widths : List ℕ) (hc : PointMultilinear fun y => (read y).constant)
    (hw : ∀ digit value, PointMultilinear fun y => (read y).weight digit value) :
    PointMultilinear fun y => (read y).eval cell block widths :=
  pointMultilinear_add hc (pointMultilinear_sum _ fun _ _ => pointMultilinear_sum _ fun _ _ =>
    pointMultilinear_sum _ fun _ _ => pointMultilinear_const_mul _ (hw _ _))

/-- The affine read of a digit function whose values are multilinear is multilinear. -/
theorem pointMultilinear_digitRead {w : ℕ} (digit : ℕ) (coef : (Fin w → F128) → ℕ → F128)
    (cell : StraddleSegment → ℕ → ℕ → F128) (block : ℕ → ℕ → StraddleSegment)
    (widths : List ℕ) (h : ∀ value, PointMultilinear fun y => coef y value) :
    PointMultilinear fun y => (digitRead digit (coef y)).eval cell block widths :=
  pointMultilinear_eval _ cell block widths (h 0) fun _ value =>
    pointMultilinear_ite _ (pointMultilinear_add (h value) (h 0))

variable (cell : StraddleSegment → ℕ → ℕ → F128)

/-- **The word lift is multilinear in the bit point**, on every record. -/
theorem deltaWordValue_mle (lane : Fin 2) (bitPoint : Fin 6 → F128) :
    (mleAt bitPoint fun b => deltaWordValue cell (bits b) lane) =
      deltaWordValue cell bitPoint lane := by
  refine (pointMultilinear_sum _ (fun x _ => pointMultilinear_const_mul _
    (pointMultilinear_ite _ (pointMultilinear_eqAt _))) bitPoint).symm

/-- **The cycle read is multilinear in the cycle point**, on every record. -/
theorem cyclePointRead_mle {m : ℕ} (point : Fin m → F128) :
    (mleAt point fun j => cyclePointRead (bits j) (straddleDigitWidths m) cell) =
      cyclePointRead point (straddleDigitWidths m) cell :=
  (pointMultilinear_prod_digits (straddleDigitWidths_sum m)
    (fun c y => (digitRead c fun value => eqAt y value).eval cell .cycle (straddleDigitWidths m))
    (fun c => pointMultilinear_digitRead c _ cell .cycle _ fun _ => pointMultilinear_eqAt _)
    point).symm

/-- **The head read of a word is multilinear in the address point**, on every record. -/
theorem headWordValue_mle {m : ℕ} (lane : Fin 2) (address : Fin m → F128) :
    (mleAt address fun k => headWordValue (bits k) (straddleDigitWidths m) lane cell) =
      headWordValue address (straddleDigitWidths m) lane cell := by
  refine (pointMultilinear_sum _ (fun term _ => pointMultilinear_prod_digits
    (straddleDigitWidths_sum m) (fun chunk y => (digitRead chunk fun value =>
      if (value + headShift term chunk lane) / 2 ^ (straddleDigitWidths m).getD chunk 0 =
        headOutgoing term chunk then eqAt y (value + headShift term chunk lane) else 0).eval
          cell .base (straddleDigitWidths m))
    (fun chunk => pointMultilinear_digitRead chunk _ cell .base _ fun _ =>
      pointMultilinear_ite _ (pointMultilinear_eqAt _))) address).symm

/-- **The write term of a record is multilinear in $(a_{\mathrm{ram}}, b, r_5)$**, on every
record: it is the multilinear extension of its values on the cube, in the nesting that the port
sums' multilinearity premise uses. -/
theorem writtenRecord_mle {logKRam logT : ℕ} (aRam : Fin logKRam → F128)
    (bitPoint : Fin 6 → F128) (r₅ : Fin logT → F128) :
    writtenRecord aRam bitPoint r₅ cell =
      mleAt r₅ fun j => mleAt aRam fun k => mleAt bitPoint fun b =>
        writtenRecord (bits k) (bits b) (bits j) cell := by
  simp only [writtenRecord, mleAt_sum, mleAt_mul_const, mleAt_const_mul, deltaWordValue_mle,
    headWordValue_mle, cyclePointRead_mle]

end Multilinear

section ColumnMultilinear

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) {logKRam logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The store family's write column is multilinear in $(a_{\mathrm{ram}}, b, r_5)$**: on all
committed data, bits or not, it is the multilinear extension of its values on the cube, as
`ZicclsmPortSumsMultilinear.written` asks of the port sums. -/
theorem writtenColumn_mle (live : ℕ) (aRam : Fin logKRam → F128) (bitPoint : Fin 6 → F128)
    (r₅ : Fin logT → F128) :
    writtenColumn placement ranks view d live aRam bitPoint r₅ =
      mleAt r₅ fun j => mleAt aRam fun k => mleAt bitPoint fun b =>
        writtenColumn placement ranks view d live (bits k) (bits b) (bits j) := by
  simp only [writtenColumn, mleAt_finsetSum]
  exact Finset.sum_congr rfl fun g _ => writtenRecord_mle _ aRam bitPoint r₅

end ColumnMultilinear

end StraddlePointer

end BinaryJoltQed.Piop.Stages
