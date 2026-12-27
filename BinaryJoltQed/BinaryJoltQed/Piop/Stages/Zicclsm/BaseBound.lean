import BinaryJoltQed.Piop.Stages.Ports.Bounds
import BinaryJoltQed.Piop.Stages.Zicclsm.Bytecode
import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables

/-!
# The base word of a straddle record is not the last RAM word

A straddle access touches the base word $A$ and the word $A + 1$, so `StraddleTablesValid` asks
$A + 1 < K$. The key link and the native bound on the RAM index do not give it: a straddling
cycle whose RAM index is $K - 1$ links to a record with $A = K - 1$. The verifier excludes it with
the port member `PortBounds`, the final carry of $A + 1$ with target zero
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:216-282`). The bound of a
record spanning two words is the carry of the base plus one
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:104-107`): its addend is one in
chunk zero and zero above (`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:46-56`,
lines 69-94), so the generate read of chunk zero and the propagate reads of the other chunks all
ask for the chunk's top digit, and the final carry is their product, one carry product. The top
digit $2^k - 1$ of a chunk of $k$ bits is the indicator of block zero.

A vanishing `PortBounds` gap (`StraddlePort.bounds_eq_zero_of_gap`) then says that every live
record has a base digit whose top cell is zero, so not set, and a one-hot base pointer with one
digit below its top is at most $K - 2$.

## Main definitions

* `liveTile`, `PortTilesLive`: the public tile of a family is the indicator of its live records.
* `BoundsCarriesReadTopCells`: the bounds carry is one product over the base digits whose factor
  tables are the committed top cells of the digits. It is unproved here.
* `StraddleBoundsRead`: the per-record form of the two, which the bound reads.

## Main statements

* `straddlePointer_add_two_le`: a one-hot pointer with a digit below its top is at most
  $2^n - 2$.
* `ZicclsmAdmitted.straddleBase_succ_lt`: `PortBounds` gives $A + 1 < K$ for every live record.
* `ZicclsmAdmitted.straddleTablesValid_of_portBounds`: one-hot digits and `PortBounds` give
  `StraddleTablesValid`.
* `ZicclsmAdmitted.straddleTablesValid_of_zicclsm`: the same from the port claims of
  `memory.bytecode`, the family tiles and the bounds carry link.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

/-! ## Digits below their top -/

/-- **Positional digits each below their radix, one of them below its top, sum to at most
$2^n - 2$**, for digit widths summing to $n$. -/
theorem digits_sum_add_two_le {widths : List ℕ} {D : ℕ → ℕ}
    (hD : ∀ n < widths.length, D n + 1 ≤ 2 ^ widths.getD n 0) {j : ℕ}
    (hj : j < widths.length) (hDj : D j + 2 ≤ 2 ^ widths.getD j 0) :
    (∑ n ∈ Finset.range widths.length, 2 ^ (widths.take n).sum * D n) + 2 ≤
      2 ^ widths.sum := by
  have step : ∀ n ≤ widths.length,
      (∑ i ∈ Finset.range n, 2 ^ (widths.take i).sum * D i) + 1 ≤ 2 ^ (widths.take n).sum ∧
        (j < n → (∑ i ∈ Finset.range n, 2 ^ (widths.take i).sum * D i) + 2 ≤
          2 ^ (widths.take n).sum) := by
    intro n
    induction n with
    | zero => exact fun _ => ⟨by simp, fun h => absurd h (Nat.not_lt_zero _)⟩
    | succ n ih =>
      intro hn
      have hlt : n < widths.length := hn
      obtain ⟨ih1, ih2⟩ := ih (Nat.le_of_lt hlt)
      have hd := hD n hlt
      have e : widths.getD n 0 = widths[n] := by
        simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hlt, Option.getD_some]
      have hdn : j = n → D n + 2 ≤ 2 ^ widths[n] := fun h => by
        rw [← e, ← h]
        exact hDj
      rw [Finset.sum_range_succ, List.sum_take_succ _ _ hlt, pow_add]
      rw [e] at hd
      generalize 2 ^ (widths.take n).sum = P at ih1 ih2 ⊢
      generalize D n = Dn at hd hdn ⊢
      generalize 2 ^ widths[n] = Q at hd hdn ⊢
      have h1 : P * Dn + P ≤ P * Q := by
        rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left P hd
      refine ⟨by omega, fun hjn => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hjn with hjn | hjn
      · have := ih2 hjn
        omega
      · have h2 : P * Dn + P * 2 ≤ P * Q := by
          rw [← Nat.mul_add]; exact Nat.mul_le_mul_left P (hdn hjn)
        omega
  have := (step _ le_rfl).2 hj
  rwa [List.take_length] at this

section Decode

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)

/-- **A one-hot digit whose top indicator is clear is at most $2^k - 2$**: the indicator of
block zero stands for the top value $2^k - 1$, and every other one for at most $2^k - 2$. -/
theorem straddleDigit_le_of_top {digit width : ℕ}
    (h : straddleDigitCount bit block digit width ≤ 1) (htop : bit (block digit 0) 0 0 = false) :
    straddleDigit bit block digit width ≤ 2 ^ width - 2 := by
  have term : ∀ logBlock ∈ Finset.range width, ∀ x ∈ Finset.range (2 ^ logBlock),
      (if bit (block digit logBlock) logBlock x then 2 ^ width - 2 ^ (logBlock + 1) + x + 1
        else 0) ≤ (2 ^ width - 2) * (if bit (block digit logBlock) logBlock x then 1 else 0) := by
    intro logBlock hl x hx
    rw [Finset.mem_range] at hl hx
    have hp : 2 ^ (logBlock + 1) ≤ 2 ^ width := Nat.pow_le_pow_right (by norm_num) hl
    cases hb : bit (block digit logBlock) logBlock x
    · simp only [Bool.false_eq_true, ↓reduceIte, mul_zero, le_refl]
    · simp only [↓reduceIte, mul_one]
      rcases logBlock with _ | l
      · rw [pow_zero] at hx
        obtain rfl : x = 0 := by omega
        exact absurd hb (by rw [htop]; exact Bool.false_ne_true)
      · have e : 2 ^ (l + 1 + 1) = 2 ^ (l + 1) * 2 := pow_succ _ _
        have e' : 2 ^ (l + 1) = 2 ^ l * 2 := pow_succ _ _
        have := Nat.one_le_two_pow (n := l)
        omega
  calc straddleDigit bit block digit width
      ≤ ∑ logBlock ∈ Finset.range width, ∑ x ∈ Finset.range (2 ^ logBlock),
          (2 ^ width - 2) * (if bit (block digit logBlock) logBlock x then 1 else 0) :=
        Finset.sum_le_sum fun l hl => Finset.sum_le_sum fun x hx => term l hl x hx
    _ = (2 ^ width - 2) * straddleDigitCount bit block digit width := by
        simp only [straddleDigitCount, Finset.mul_sum]
    _ ≤ 2 ^ width - 2 := mul_le_of_le_one_right (Nat.zero_le _) h

/-- **A one-hot pointer with a digit of positive width below its top is at most $2^n - 2$**, for
digit widths summing to $n$: its successor is below $2^n$. -/
theorem straddlePointer_add_two_le {widths : List ℕ} (h : PointerOneHot bit block widths)
    {j : ℕ} (hj : j < widths.length) (hw : 0 < widths.getD j 0)
    (htop : bit (block j 0) 0 0 = false) :
    straddlePointer bit block widths + 2 ≤ 2 ^ widths.sum := by
  refine digits_sum_add_two_le (fun n hn => ?_) hj ?_
  · have := straddleDigit_le bit block (h n hn)
    have := Nat.one_le_two_pow (n := widths.getD n 0)
    omega
  · have := straddleDigit_le_of_top bit block (h j hj) htop
    have : 2 ≤ 2 ^ widths.getD j 0 := by
      calc 2 = 2 ^ 1 := rfl
        _ ≤ _ := Nat.pow_le_pow_right (by norm_num) hw
    omega

end Decode

/-- Every digit of a pointer of positive width is at least one bit wide. -/
theorem straddleDigitWidths_getD_pos {bits i : ℕ} (hi : i < (straddleDigitWidths bits).length) :
    0 < (straddleDigitWidths bits).getD i 0 := by
  have hl : (straddleDigitWidths bits).length = (bits + 3) / 4 := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
  rw [hl] at hi
  simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.getD_eq_getElem?_getD,
    List.getElem?_map, List.getElem?_range hi, Option.map_some, Option.getD_some]
  exact Nat.add_pos_left (Nat.div_pos (by omega) (by omega)) _

/-! ## The bounds member on the decoded rows -/

/-- The straddle slot of a family: slot `false` is the load family and slot `true` the store
family. -/
def familySlotBit : Family → Bool
  | .load => false
  | .store => true

theorem ZicclsmOccupancy.slot_familySlotBit (occ : ZicclsmOccupancy) (family : Family) :
    occ.slot (familySlotBit family) = occ.records family := by
  cases family <;> rfl

/-- The declared slot of a declared family. -/
def ZicclsmOccupancy.familySlot (occ : ZicclsmOccupancy) (family : Family)
    (h : (occ.records family).isSome = true) : OccupiedSlot occ :=
  ⟨familySlotBit family, by rw [occ.slot_familySlotBit]; exact h⟩

theorem ZicclsmOccupancy.dim_familySlot (occ : ZicclsmOccupancy) {family : Family} {m : ℕ}
    (hm : occ.records family = some m) :
    occ.dim (occ.familySlot family (by rw [hm]; rfl)).1 = m := by
  show (occ.slot (familySlotBit family)).getD 0 = m
  rw [occ.slot_familySlotBit, hm, Option.getD_some]

variable (adm : ZicclsmAdmitted) {O : OracleBundle} {counts : DrawCounts}
  (G : Geometry adm.occupancy counts)

/-- **The committed cell of a record bit**: local cell `x` of `segment`, of $2^w$ cells per
record, of rank `g` of `family`, the cell that `straddleRecordBit` tests. -/
def straddleRecordCell (family : Family) (g : ℕ) (segment : StraddleSegment) (logWidth x : ℕ) :
    Option (ℕ × ℕ) :=
  recordCell (adm.placement.rects family) (adm.ranks family)
    ((segmentOrder family (straddleDigitWidths adm.layout.logT)
      (straddleDigitWidths adm.layout.logKRam)).idxOf segment) logWidth g x

theorem straddleRecordBit_eq_cellSet (view : TableView adm.layout O) (d : O.Data)
    (family : Family) (g : ℕ) (segment : StraddleSegment) (logWidth x : ℕ) :
    straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g segment
      logWidth x = view.cellSet d (straddleRecordCell adm family g segment logWidth x) :=
  rfl

/-- **A cell whose committed value is zero is not set**: a set cell holds one. -/
theorem SizedTable.cellSet_eq_false_of_cellValue_eq_zero {logT : ℕ} (view : SizedTable logT O)
    (d : O.Data) {cell : Option (ℕ × ℕ)} (h : view.cellValue d cell = 0) :
    view.cellSet d cell = false := by
  rcases cell with _ | ⟨column, row⟩
  · rfl
  · simp only [SizedTable.cellValue, SizedTable.cellIndex] at h
    simp only [SizedTable.cellSet]
    split_ifs at h ⊢ with hc
    · simp only [Option.elim_some] at h
      simp only [h, zero_ne_one, decide_false]
    · rfl

/-- **The public tile of a family**: record `g` is selected exactly when it is live, Rust's
`tile_c(g) = [g < L]`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::selects`,
lines 172-175). -/
def liveTile (live : ℕ) {n : ℕ} (g : Fin (2 ^ n)) : F128 :=
  if g.val < live then 1 else 0

/-- **The port publics carry the family tiles**: the tile of each declared family's slot is the
indicator of its live records, as the verifier computes it from the census
(`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::selects`,
lines 172-175). The composition leaves the public data `pub` a parameter, so this is the
equation that the verifier's public data satisfies by its definition. -/
def PortTilesLive
    (pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)) : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    (pub (adm.occupancy.familySlot family h)).tile = liveTile (adm.census family).live

/-- **The bounds carry reads the top cells of the base digits** (unproved here). For every
declared family the carries of its `PortBounds` member are one product over the base digits,
and at every live record `g` the committed table of digit `i`'s factor is the committed cell of
block zero of digit `i` of the record's base pointer, the indicator of its top value. Rust
builds that product from the final carry of the base plus one
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`,
lines 206-219): the generate read of digit zero and the propagate reads of the digits above it,
each a read of the one column of the top digit value
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-135`); admission makes the
pointer at least one bit wide (lines 46-56). The composition leaves the geometry `G` and the
endpoint tables `table` parameters; this is the link from the endpoint fields to the committed
cells that the pointer plan and the commitment layout make. -/
def BoundsCarriesReadTopCells
    (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (view : TableView adm.layout O) (d : O.Data) : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∃ k f, (G.shape (adm.occupancy.familySlot family h)).carries = [⟨k, f⟩] ∧
      k.val = (straddleDigitWidths adm.layout.logKRam).length ∧
      ∀ g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1),
        g.val < (adm.census family).live → ∀ i,
          table (adm.occupancy.familySlot family h) (f i) d 0 g =
            view.cellValue d (straddleRecordCell adm family g.val (.base i.val 0) 0 0)

/-- **The bounds member reads the top cells of the decoded base digits.** For every declared
family and every live record `g`: the family's tile is one at `g`; and the carries of the
family's `PortBounds` member are one product over the base digits, whose factor of digit `i`
has the committed table that is the cell of block zero of digit `i` of the record's base
pointer, its top value. `straddleBoundsRead_of_tiles` derives it from `PortTilesLive` and
`BoundsCarriesReadTopCells`. -/
def StraddleBoundsRead
    (pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (view : TableView adm.layout O) (d : O.Data) : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∀ g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1),
      g.val < (adm.census family).live →
        (pub (adm.occupancy.familySlot family h)).tile g = 1 ∧
          ∃ k f, (G.shape (adm.occupancy.familySlot family h)).carries = [⟨k, f⟩] ∧
            k.val = (straddleDigitWidths adm.layout.logKRam).length ∧
            ∀ i, table (adm.occupancy.familySlot family h) (f i) d 0 g =
              view.cellValue d (straddleRecordCell adm family g.val (.base i.val 0) 0 0)

variable {adm G} in
/-- **The tiles and the bounds carries give the bounds read**: a live record's tile is one by
the definition of the tile, and the carries read the top cells by `BoundsCarriesReadTopCells`. -/
theorem straddleBoundsRead_of_tiles {view : TableView adm.layout O} {d : O.Data}
    {pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (htile : PortTilesLive adm pub) (hcarry : BoundsCarriesReadTopCells adm G table view d) :
    StraddleBoundsRead adm G pub table view d := by
  intro family h g hg
  obtain ⟨k, f, hc, hk, htab⟩ := hcarry family h
  refine ⟨?_, k, f, hc, hk, htab g hg⟩
  simp only [htile family h, liveTile, hg, ↓reduceIte]

variable {adm G}

/-- **`PortBounds` keeps the base word off the last RAM word**: with one-hot digits, every
`PortBounds` gap zero (the input claim of the port draw, `PortGapsVanish`) and the bounds member
reading the decoded top indicators, every live record of a declared family has
$A + 1 < K$. -/
theorem ZicclsmAdmitted.straddleBase_succ_lt {view : TableView adm.layout O} {d : O.Data}
    {pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (hone : StraddleDigitsOneHot adm view d)
    (hgap : ∀ m : Member adm.occupancy,
      (G.products m).gap (pub m.slot) (fun f => table m.slot f d) (tauIdx m.slot) = 0)
    (hread : StraddleBoundsRead adm G pub table view d)
    (family : Family) (m : ℕ) (hm : adm.occupancy.records family = some m)
    (g : ℕ) (hg : g < (adm.census family).live) :
    (adm.straddleRowsOf view d family g).baseWord + 1 < 2 ^ adm.layout.logKRam := by
  have hs : (adm.occupancy.records family).isSome = true := by rw [hm]; rfl
  have hlt : g < 2 ^ adm.occupancy.dim (adm.occupancy.familySlot family hs).1 := by
    rw [adm.occupancy.dim_familySlot hm]
    exact hg.trans_le ((adm.ranks_le family m hm).1.trans (adm.ranks_le family m hm).2)
  obtain ⟨htile, k, f, hc, hk, htab⟩ := hread family hs ⟨g, hlt⟩ hg
  have hz := bounds_eq_zero_of_gap (adm.occupancy.familySlot family hs) (G.shape _) (pub _)
    (fun f => table _ f d)
    (hgap ⟨(familySlotBit family, .portBounds), (adm.occupancy.familySlot family hs).2, rfl⟩)
    ⟨g, hlt⟩
  simp only [hc, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, htile,
    one_mul, List.prod_ofFn, htab] at hz
  obtain ⟨i, -, hi0⟩ := Finset.prod_eq_zero_iff.mp hz
  have hi : straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g
      (.base i.val 0) 0 0 = false :=
    view.cellSet_eq_false_of_cellValue_eq_zero d hi0
  have hj : i.val < (straddleDigitWidths adm.layout.logKRam).length := hk ▸ i.isLt
  have := straddlePointer_add_two_le _ _ (hone family m hm g hg).2 hj
    (straddleDigitWidths_getD_pos hj) hi
  rw [straddleDigitWidths_sum] at this
  exact Nat.lt_of_succ_le this

/-- **One-hot digits and `PortBounds` give `StraddleTablesValid`**: the cycle and increment
conjuncts come from decoding (`ZicclsmAdmitted.straddleTablesValid_of_oneHot`) and the bound on
the base word's successor from `ZicclsmAdmitted.straddleBase_succ_lt`. -/
theorem ZicclsmAdmitted.straddleTablesValid_of_portBounds {view : TableView adm.layout O}
    {d : O.Data}
    {pub : (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (hone : StraddleDigitsOneHot adm view d)
    (hgap : ∀ m : Member adm.occupancy,
      (G.products m).gap (pub m.slot) (fun f => table m.slot f d) (tauIdx m.slot) = 0)
    (hread : StraddleBoundsRead adm G pub table view d) :
    StraddleTablesValid adm (adm.straddleRowsOf view d) :=
  adm.straddleTablesValid_of_oneHot hone fun family m hm g hg =>
    adm.straddleBase_succ_lt hone hgap hread family m hm g hg

/-- **The decoded tables are in range at the Zicclsm instance**: one-hot digits (a conjunct of
`ZicclsmPre`), the port claims of `memory.bytecode` at port input `p` when a family is declared
(`PortGapsVanish`, tables at the port input's points), the family tiles of the port publics
(`PortTilesLive`) and the bounds carries reading the top cells (`BoundsCarriesReadTopCells`)
give `StraddleTablesValid` on the decoded rows. With no declared family it holds outright. -/
theorem ZicclsmAdmitted.straddleTablesValid_of_zicclsm {view : TableView adm.layout O}
    {d : O.Data} {PortIn K : Type} {p : PortIn} {keyOf : PortIn → K}
    {pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1)}
    {table : K → (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
      Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128}
    (hone : StraddleDigitsOneHot adm view d)
    (hgap : adm.occupancy.any = true →
      PortGapsVanish adm G keyOf pubOf (Geometry.DrawnTables.ofTable G table) p d)
    (htile : PortTilesLive adm (pubOf p))
    (hcarry : BoundsCarriesReadTopCells adm G (table (keyOf p)) view d) :
    StraddleTablesValid adm (adm.straddleRowsOf view d) := by
  cases hany : adm.occupancy.any
  · exact fun family m hm => absurd hm (adm.records_ne_some_of_any_eq_false hany family m)
  · exact adm.straddleTablesValid_of_portBounds hone
      (fun m => (G.gapDrawn_ofTable table (keyOf p) m _ d).symm.trans (hgap hany m))
      (straddleBoundsRead_of_tiles htile hcarry)

end BinaryJoltQed.Piop.Stages
