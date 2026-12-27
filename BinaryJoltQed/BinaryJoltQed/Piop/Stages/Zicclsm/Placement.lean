import BinaryJoltQed.Piop.Stages.Zicclsm.Rows

/-!
# The segment allocator

The verifier does not check the rectangles of the committed segments: it recomputes them with
the segment allocator `Placement::new`, a function of the layout's used columns, $\log T$ and
the segments' size exponents. This module models that allocator on a layout of one trace sheet
and proves that its output is a valid placement.

The free space starts as the spare columns of the trace sheet, split into maximal aligned
power-of-two runs. The segments are placed largest first, ties in list order. Each run of equal
sizes takes the free rectangle of the largest width, then the least height, row and column, and
cuts its tiles from the top left; the rest of the rectangle goes back to the free space. When
nothing fits, the committed sheets double.

The radix trees of `FreeRects` store, for each width and height, the free positions ordered by
row then column. A list with a minimum search returns the same rectangle, so the model keeps the
free space as a list.

## Main definitions

* `Inside`, `Apart`: a rectangle is aligned and inside a table of $2^{\mathit{rows}}$ rows; two
  rectangles share no cell.
* `singleSpare`, `take`, `carve`, `grow`, `place`, `allocate`: the allocator.

## Main results

* `allocate_valid`: every successful allocation gives one rectangle per segment, each aligned,
  inside the committed table and of the segment's size, and the rectangles are pairwise apart.
-/

namespace BinaryJoltQed.Piop.Stages.SegmentAllocator

/-- The largest committed row exponent.
`crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS` (line 19) -/
def maxLogRows : ℕ := 32

/-- `MAX_SIZE + 1`, with `MAX_SIZE = MAX_LOG_ROWS + LOG_SHEET_COLUMNS`: the counting order
gives every exponent at least this one the same key, and the allocator requests this size for
them. `crates/binary-jolt-arith/src/family/segments.rs::MAX_SIZE` (line 161) and
`SegmentOrder::count` (lines 195-221) -/
def sizeCap : ℕ := 41

/-- The trailing zeros of `n` among its `k` low bits. -/
def zerosBelow : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, n => if n % 2 = 0 then zerosBelow k (n / 2) + 1 else 0

/-- The trailing zeros of a 64-bit word, 64 for zero (`u64::trailing_zeros`). -/
def trailingZeros (n : ℕ) : ℕ := zerosBelow 64 n

theorem two_pow_zerosBelow_dvd : ∀ k n, 2 ^ zerosBelow k n ∣ n
  | 0, _ => by simp [zerosBelow]
  | k + 1, n => by
    unfold zerosBelow
    split
    · next h =>
      have := Nat.mul_dvd_mul_right (two_pow_zerosBelow_dvd k (n / 2)) 2
      rwa [← pow_succ, Nat.div_mul_cancel (Nat.dvd_of_mod_eq_zero h)] at this
    · simp

theorem two_pow_trailingZeros_dvd (n : ℕ) : 2 ^ trailingZeros n ∣ n :=
  two_pow_zerosBelow_dvd 64 n

/-! ## Rectangles -/

/-- **The rectangle is aligned and inside the table**: its column and row are multiples of its
width and height, and it lies in the 256 columns and $2^{\mathit{rows}}$ rows.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::fits_in` (lines 103-113) -/
def Inside (rows : ℕ) (r : StraddleRect) : Prop :=
  2 ^ r.logColumns ∣ r.column ∧ 2 ^ r.logRows ∣ r.row ∧ r.column + 2 ^ r.logColumns ≤ 256 ∧
    r.row + 2 ^ r.logRows ≤ 2 ^ rows

/-- **Two rectangles share no cell**: one ends before the other starts in columns or in rows.
`crates/binary-jolt-arith/src/family/segments.rs::Rect::valid_set` (lines 116-145) -/
def Apart (a b : StraddleRect) : Prop :=
  a.column + 2 ^ a.logColumns ≤ b.column ∨ b.column + 2 ^ b.logColumns ≤ a.column ∨
    a.row + 2 ^ a.logRows ≤ b.row ∨ b.row + 2 ^ b.logRows ≤ a.row

/-- The rectangle `a` lies inside the rectangle `r`. -/
def Within (a r : StraddleRect) : Prop :=
  r.column ≤ a.column ∧ a.column + 2 ^ a.logColumns ≤ r.column + 2 ^ r.logColumns ∧
    r.row ≤ a.row ∧ a.row + 2 ^ a.logRows ≤ r.row + 2 ^ r.logRows

theorem Apart.symm {a b : StraddleRect} (h : Apart a b) : Apart b a := by
  unfold Apart at *
  omega

theorem Apart.of_within {a r b : StraddleRect} (h : Apart r b) (hw : Within a r) : Apart a b := by
  unfold Apart Within at *
  omega

/-- Rectangles that are apart hold no common cell. -/
theorem Apart.not_contains {a b : StraddleRect} (h : Apart a b) {column row : ℕ}
    (ha : a.Contains column row) : ¬ b.Contains column row := by
  unfold Apart StraddleRect.Contains at *
  omega

/-- **A packing**: every rectangle is aligned and inside the table, and any two are apart. -/
def Packing (rows : ℕ) (rs : List StraddleRect) : Prop :=
  (∀ r ∈ rs, Inside rows r) ∧ rs.Pairwise Apart

theorem Packing.perm {rows : ℕ} {rs ss : List StraddleRect} (h : Packing rows rs)
    (p : rs.Perm ss) : Packing rows ss :=
  ⟨fun _ hr => h.1 _ (p.mem_iff.mpr hr), h.2.perm p Apart.symm⟩

/-- Replacing a rectangle by pairwise apart rectangles inside it keeps a packing. -/
theorem Packing.replace {rows : ℕ} {r : StraddleRect} {rs ns : List StraddleRect}
    (h : Packing rows (r :: rs)) (hin : ∀ q ∈ ns, Within q r ∧ Inside rows q)
    (hp : ns.Pairwise Apart) : Packing rows (ns ++ rs) := by
  obtain ⟨hi, hr⟩ := h
  rw [List.pairwise_cons] at hr
  refine ⟨fun q hq => ?_, List.pairwise_append.mpr ⟨hp, hr.2, fun a ha b hb => ?_⟩⟩
  · rcases List.mem_append.mp hq with hq | hq
    · exact (hin q hq).2
    · exact hi q (List.mem_cons_of_mem _ hq)
  · exact (hr.1 b hb).of_within (hin a ha).1

/-- The table can grow: a packing stays one in a taller table. -/
theorem Inside.mono {rows rows' : ℕ} {r : StraddleRect} (h : Inside rows r) (le : rows ≤ rows') :
    Inside rows' r :=
  ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.trans (Nat.pow_le_pow_right (by decide) le)⟩

/-- A rectangle inside a table of at most `2^maxLogRows` rows has a size exponent below
`sizeCap`. -/
theorem Inside.size_lt {rows : ℕ} {r : StraddleRect} (h : Inside rows r)
    (hrows : rows ≤ maxLogRows) : r.logColumns + r.logRows < sizeCap := by
  have hc : r.logColumns ≤ 8 := by
    by_contra hc
    have := Nat.pow_le_pow_right (n := 2) (by omega) (show 9 ≤ r.logColumns by omega)
    have := h.2.2.1
    have : 2 ^ 9 = 512 := rfl
    omega
  have hr : r.logRows ≤ rows := by
    by_contra hr
    have := Nat.pow_le_pow_right (n := 2) (by omega) (show rows + 1 ≤ r.logRows by omega)
    have := h.2.2.2
    have := Nat.two_pow_pos rows
    rw [Nat.pow_succ] at *
    omega
  simp only [sizeCap, maxLogRows] at *
  omega

private theorem add_le_of_dvd {a b m : ℕ} (ha : m ∣ a) (hb : m ∣ b) (h : a < b) : a + m ≤ b := by
  obtain ⟨x, rfl⟩ := ha
  obtain ⟨y, rfl⟩ := hb
  have hm : 0 < m := Nat.pos_of_ne_zero (by rintro rfl; simp at h)
  have : x < y := Nat.lt_of_mul_lt_mul_left h
  have := Nat.mul_le_mul_left m (Nat.succ_le_of_lt this)
  rw [Nat.mul_succ] at this
  exact this

private theorem twice {i j : ℕ} (lt : i < j) : 2 ^ i + 2 ^ i ≤ (2 : ℕ) ^ j := by
  rw [← Nat.mul_two, ← pow_succ]
  exact Nat.pow_le_pow_right (by decide) lt

/-! ## The spare columns -/

/-- **The spare columns of a single trace sheet**, from column `column` up: maximal aligned
power-of-two runs of at most 256 columns, each $T$ rows high.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::single_spare` (lines 567-580) -/
def singleSpare (logT column : ℕ) : List StraddleRect :=
  if column < 256 then
    ⟨column, 0, min (trailingZeros column) 8, logT⟩ ::
      singleSpare logT (column + 2 ^ min (trailingZeros column) 8)
  else []
termination_by 256 - column
decreasing_by have := Nat.two_pow_pos (min (trailingZeros column) 8); omega

/-- The spare runs are aligned, inside the trace sheet, start at `column` or later, and are
pairwise apart. -/
theorem singleSpare_packing (logT column : ℕ) :
    (∀ r ∈ singleSpare logT column, column ≤ r.column) ∧
      Packing logT (singleSpare logT column) := by
  suffices ∀ n column, 256 - column = n → (∀ r ∈ singleSpare logT column, column ≤ r.column) ∧
      Packing logT (singleSpare logT column) from this _ column rfl
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro column hn
  rw [singleSpare]
  split
  · next hc =>
    have hk8 : min (trailingZeros column) 8 ≤ 8 := min_le_right _ _
    have hdvd : 2 ^ min (trailingZeros column) 8 ∣ column :=
      (Nat.pow_dvd_pow 2 (min_le_left _ _)).trans (two_pow_trailingZeros_dvd column)
    have hend : column + 2 ^ min (trailingZeros column) 8 ≤ 256 :=
      add_le_of_dvd hdvd ((Nat.pow_dvd_pow 2 hk8).trans (by decide : 2 ^ 8 ∣ 256)) hc
    have hpos := Nat.two_pow_pos (min (trailingZeros column) 8)
    obtain ⟨hge, hpack⟩ := ih _ (by omega) (column + 2 ^ min (trailingZeros column) 8) rfl
    refine ⟨fun r hr => ?_, fun r hr => ?_, List.pairwise_cons.mpr ⟨fun r hr => ?_, hpack.2⟩⟩
    · rcases List.mem_cons.mp hr with rfl | hr
      · exact le_rfl
      · have := hge r hr
        omega
    · rcases List.mem_cons.mp hr with rfl | hr
      · exact ⟨hdvd, dvd_zero _, hend, (Nat.zero_add _).le⟩
      · exact hpack.1 r hr
    · exact Or.inl (hge r hr)
  · exact ⟨fun _ h => by simp at h, fun _ h => by simp at h, List.Pairwise.nil⟩

/-! ## Taking a free rectangle -/

/-- **The take order**: the larger width first, then the smaller height, the lower row and the
lower column. `crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::take`
(lines 158-180) and `FreeRects::pop_position` (lines 136-153): a bucket's tree keeps its least
position `row · 256 + column` at its left edge. -/
def Before (a b : StraddleRect) : Prop :=
  b.logColumns < a.logColumns ∨ a.logColumns = b.logColumns ∧ (a.logRows < b.logRows ∨
    a.logRows = b.logRows ∧ (a.row < b.row ∨ a.row = b.row ∧ a.column < b.column))

instance (a b : StraddleRect) : Decidable (Before a b) := by
  unfold Before
  infer_instance

/-- One step of the minimum search over the free rectangles of at least `2^size` cells. -/
def better (size : ℕ) (acc : Option StraddleRect) (r : StraddleRect) : Option StraddleRect :=
  if size ≤ r.logColumns + r.logRows ∧ acc.all (fun b => decide (Before r b)) then some r
  else acc

/-- **Take a free rectangle** of at least `2^size` cells, first in the take order, and remove it
from the free space. `crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::take`
(lines 158-180) -/
def take (size : ℕ) (free : List StraddleRect) : Option (StraddleRect × List StraddleRect) :=
  (free.foldl (better size) none).map fun r => (r, free.erase r)

private theorem foldl_better {size : ℕ} {r : StraddleRect} :
    ∀ (l : List StraddleRect) (acc : Option StraddleRect), l.foldl (better size) acc = some r →
      acc = some r ∨ (r ∈ l ∧ size ≤ r.logColumns + r.logRows)
  | [], _, h => Or.inl h
  | x :: xs, acc, h => by
    rcases foldl_better xs _ h with h | h
    · unfold better at h
      split at h
      · next hc =>
        cases h
        exact Or.inr ⟨List.mem_cons_self .., hc.1⟩
      · exact Or.inl h
    · exact Or.inr ⟨List.mem_cons_of_mem _ h.1, h.2⟩

theorem take_spec {size : ℕ} {free rest : List StraddleRect} {r : StraddleRect}
    (h : take size free = some (r, rest)) :
    r ∈ free ∧ rest = free.erase r ∧ size ≤ r.logColumns + r.logRows := by
  obtain ⟨b, hb, he⟩ := Option.map_eq_some_iff.mp h
  cases he
  rcases foldl_better free none hb with h | h
  · cases h
  · exact ⟨h.1, rfl, h.2⟩

/-! ## Cutting tiles -/

/-- The width exponent of a tile of `2^size` cells cut from `r`: as wide as `r` allows. -/
def tileWidth (size : ℕ) (r : StraddleRect) : ℕ := min size r.logColumns

/-- The height exponent of a tile of `2^size` cells cut from `r`. -/
def tileHeight (size : ℕ) (r : StraddleRect) : ℕ := size - tileWidth size r

/-- **Tile `i`** of `2^size` cells of `r`: the tiles stack from the top left of `r`, one tile
height apart. `crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve`
(lines 218-228) -/
def tile (r : StraddleRect) (size i : ℕ) : StraddleRect :=
  ⟨r.column, r.row + i * 2 ^ tileHeight size r, tileWidth size r, tileHeight size r⟩

/-- **The rows of `r` from row `next` on**, returned to the free space as aligned blocks of the
full width of `r`: each block is as high as the trailing zeros of its first row.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` (lines 232-243) -/
def rowPieces (r : StraddleRect) (next : ℕ) : List StraddleRect :=
  if next < r.row + 2 ^ r.logRows then
    { r with row := next, logRows := trailingZeros next } ::
      rowPieces r (next + 2 ^ trailingZeros next)
  else []
termination_by r.row + 2 ^ r.logRows - next
decreasing_by have := Nat.two_pow_pos (trailingZeros next); omega

/-- **The side pieces of a single tile**: beside a tile of width `2^width` and height
`2^height`, the blocks of widths `2^width, …, 2^(w_r − 1)` at the tile's rows.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` (lines 244-253) -/
def sidePieces (r : StraddleRect) (width height : ℕ) : List StraddleRect :=
  (List.range' width (r.logColumns - width)).map fun w => ⟨r.column + 2 ^ w, r.row, w, height⟩

/-- **The rows a width guarantees**: the sum of `2^h` over the heights `h` of the free
rectangles of width `2^w`, the bit mask `populated[w]` read as a number.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects` (lines 24-30) -/
def populatedRows (free : List StraddleRect) (w : ℕ) : ℕ :=
  (((free.filter fun r => r.logColumns == w).map (·.logRows)).dedup.map (2 ^ ·)).sum

/-- **The side pieces are dropped** when the tile takes the full width of `r`, or when all
`remaining` segments fit in the tile rows of `r` and the free rows of its width.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` (lines 208-211) -/
def SkipSides (free : List StraddleRect) (r : StraddleRect) (size remaining : ℕ) : Prop :=
  tileWidth size r = r.logColumns ∨
    remaining ≤ 2 ^ (r.logRows - tileHeight size r) + populatedRows free r.logColumns

instance (free : List StraddleRect) (r : StraddleRect) (size remaining : ℕ) :
    Decidable (SkipSides free r size remaining) := by
  unfold SkipSides
  infer_instance

/-- **The number of tiles cut at once**: as many as `r` holds and the run of `run` equal sizes
needs when the side pieces are dropped, otherwise one.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` (lines 212-216) -/
def cutCount (free : List StraddleRect) (r : StraddleRect) (size run remaining : ℕ) : ℕ :=
  if SkipSides free r size remaining then min (2 ^ (r.logRows - tileHeight size r)) run else 1

/-- **Cut tiles of `2^size` cells from `r`** for a run of `run` equal sizes, with `remaining`
segments left in all: the number of tiles and the new free space. When the tiles are the last
segments nothing returns to the free space; otherwise the rows below the tiles and, unless
dropped, the side pieces do.
`crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve` (lines 185-255) -/
def carve (free : List StraddleRect) (r : StraddleRect) (size run remaining : ℕ) :
    ℕ × List StraddleRect :=
  if remaining = cutCount free r size run remaining then (cutCount free r size run remaining, free)
  else
    (cutCount free r size run remaining,
      free ++ rowPieces r (r.row + cutCount free r size run remaining * 2 ^ tileHeight size r) ++
        if SkipSides free r size remaining then [] else
          sidePieces r (tileWidth size r) (tileHeight size r))

/-- The row pieces of an aligned rectangle from a row inside it: they have its columns, start at
`next` or later, end inside it, are aligned and pairwise apart. -/
theorem rowPieces_spec (r : StraddleRect) (hrow : 2 ^ r.logRows ∣ r.row) (next : ℕ)
    (hnext : r.row < next) :
    (∀ q ∈ rowPieces r next, q.column = r.column ∧ q.logColumns = r.logColumns ∧
      next ≤ q.row ∧ q.row + 2 ^ q.logRows ≤ r.row + 2 ^ r.logRows ∧ 2 ^ q.logRows ∣ q.row) ∧
      (rowPieces r next).Pairwise Apart := by
  suffices ∀ n next, r.row + 2 ^ r.logRows - next = n → r.row < next →
      (∀ q ∈ rowPieces r next, q.column = r.column ∧ q.logColumns = r.logColumns ∧
        next ≤ q.row ∧ q.row + 2 ^ q.logRows ≤ r.row + 2 ^ r.logRows ∧ 2 ^ q.logRows ∣ q.row) ∧
        (rowPieces r next).Pairwise Apart from this _ next rfl hnext
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro next hn hnext
  rw [rowPieces]
  split
  · next hlt =>
    have hd := two_pow_trailingZeros_dvd next
    have hend : next + 2 ^ trailingZeros next ≤ r.row + 2 ^ r.logRows := by
      rcases le_or_gt (trailingZeros next) r.logRows with hle | hgt
      · exact add_le_of_dvd hd (dvd_add ((Nat.pow_dvd_pow 2 hle).trans hrow)
          (Nat.pow_dvd_pow 2 hle)) hlt
      · have := add_le_of_dvd hrow ((Nat.pow_dvd_pow 2 hgt.le).trans hd) hnext
        omega
    have hpos := Nat.two_pow_pos (trailingZeros next)
    obtain ⟨hq, hp⟩ := ih _ (by omega) (next + 2 ^ trailingZeros next) rfl (by omega)
    refine ⟨fun q hmem => ?_, List.pairwise_cons.mpr ⟨fun q hmem => ?_, hp⟩⟩
    · rcases List.mem_cons.mp hmem with rfl | hmem
      · exact ⟨rfl, rfl, le_rfl, hend, hd⟩
      · obtain ⟨h1, h2, h3, h4, h5⟩ := hq q hmem
        exact ⟨h1, h2, by omega, h4, h5⟩
    · exact Or.inr (Or.inr (Or.inl (hq q hmem).2.2.1))
  · exact ⟨fun _ h => by simp at h, List.Pairwise.nil⟩

/-- **The pieces of a cut**: cutting from an aligned rectangle `r` inside the table with at
least `2^size` cells, for a nonempty run, adds rectangles to the free space that, together with
any `k ≤ count` tiles, lie in `r`, are aligned, inside the table and pairwise apart. At least
one tile is cut, and at most the run when more than one is. -/
theorem carve_spec {rows : ℕ} {free : List StraddleRect} {r : StraddleRect}
    {size run remaining : ℕ} (hr : Inside rows r) (hsize : size ≤ r.logColumns + r.logRows)
    (hrun : 0 < run) :
    ∃ added, (carve free r size run remaining).2 = free ++ added ∧
      1 ≤ (carve free r size run remaining).1 ∧
      ((carve free r size run remaining).1 ≤ run ∨ (carve free r size run remaining).1 = 1) ∧
      ∀ k ≤ (carve free r size run remaining).1,
        (∀ q ∈ added ++ (List.range k).map (tile r size), Within q r ∧ Inside rows q) ∧
          (added ++ (List.range k).map (tile r size)).Pairwise Apart := by
  obtain ⟨hc, hrw, hcr, hrr⟩ := hr
  set W := tileWidth size r with hW
  set H := tileHeight size r with hH
  set count := cutCount free r size run remaining with hcount
  have hW1 : W = min size r.logColumns := rfl
  have hH1 : H = size - W := rfl
  have hHr : H ≤ r.logRows := by omega
  replace hW1 : W ≤ r.logColumns := by omega
  have hcap : 2 ^ (r.logRows - H) * 2 ^ H = 2 ^ r.logRows := by
    rw [← pow_add, Nat.sub_add_cancel hHr]
  have hcount1 : 1 ≤ count ∧ count ≤ 2 ^ (r.logRows - H) ∧ (count ≤ run ∨ count = 1) := by
    have := Nat.two_pow_pos (r.logRows - H)
    simp only [hcount, cutCount, ← hH]
    split
    · exact ⟨le_min (by omega) hrun, min_le_left _ _, Or.inl (min_le_right _ _)⟩
    · exact ⟨le_rfl, by omega, Or.inr rfl⟩
  have hHdvd : 2 ^ H ∣ r.row := (Nat.pow_dvd_pow 2 hHr).trans hrw
  have hpH := Nat.two_pow_pos H
  have hpW := Nat.two_pow_pos W
  have hWc := Nat.pow_le_pow_right (by decide : 0 < 2) hW1
  have hHr' := Nat.pow_le_pow_right (by decide : 0 < 2) hHr
  -- The tiles below `k ≤ count` stack inside `r` and end at or above row `next`.
  have htile : ∀ i < count, Within (tile r size i) r ∧ Inside rows (tile r size i) ∧
      r.row + i * 2 ^ H + 2 ^ H ≤ r.row + count * 2 ^ H := by
    intro i hi
    have h1 : i * 2 ^ H + 2 ^ H ≤ count * 2 ^ H := by
      rw [← Nat.succ_mul]
      exact Nat.mul_le_mul_right _ hi
    have h2 : count * 2 ^ H ≤ 2 ^ r.logRows := hcap ▸ Nat.mul_le_mul_right _ hcount1.2.1
    refine ⟨⟨le_rfl, Nat.add_le_add_left hWc _, Nat.le_add_right _ _, by
      change r.row + i * 2 ^ H + 2 ^ H ≤ _; omega⟩, ⟨(Nat.pow_dvd_pow 2 hW1).trans hc,
      dvd_add hHdvd (Dvd.intro_left _ rfl), by change r.column + 2 ^ W ≤ 256; omega, by
      change r.row + i * 2 ^ H + 2 ^ H ≤ _; omega⟩, by omega⟩
  have htiles : ∀ k ≤ count, (∀ q ∈ (List.range k).map (tile r size), Within q r ∧
      Inside rows q ∧ q.row + 2 ^ q.logRows ≤ r.row + count * 2 ^ H) ∧
      ((List.range k).map (tile r size)).Pairwise Apart := by
    intro k hk
    refine ⟨fun q hq => ?_, List.pairwise_map.mpr (List.pairwise_lt_range.imp fun {i j} hij => ?_)⟩
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hq
      obtain ⟨h1, h2, h3⟩ := htile i (lt_of_lt_of_le (List.mem_range.mp hi) hk)
      exact ⟨h1, h2, h3⟩
    · have : i * 2 ^ H + 2 ^ H ≤ j * 2 ^ H := by
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right _ hij
      have : r.row + i * 2 ^ H + 2 ^ H ≤ r.row + j * 2 ^ H := by omega
      exact Or.inr (Or.inr (Or.inl this))
  by_cases hlast : remaining = count
  · refine ⟨[], by simp only [carve, ← hcount, ite_eq_left hlast, List.append_nil], ?_⟩
    simp only [carve, ← hcount, ite_eq_left hlast, List.nil_append]
    exact ⟨hcount1.1, hcount1.2.2, fun k hk => ⟨fun q hq => ⟨((htiles k hk).1 q hq).1,
      ((htiles k hk).1 q hq).2.1⟩, (htiles k hk).2⟩⟩
  have hnext : r.row < r.row + count * 2 ^ H := by
    have := Nat.mul_le_mul_right (2 ^ H) hcount1.1
    omega
  obtain ⟨hrq, hrp⟩ := rowPieces_spec r hrw _ hnext
  have hrows : ∀ q ∈ rowPieces r (r.row + count * 2 ^ H), Within q r ∧ Inside rows q := by
    intro q hq
    obtain ⟨h1, h2, h3, h4, h5⟩ := hrq q hq
    exact ⟨⟨h1.ge, by rw [h1, h2], by omega, h4⟩, ⟨h2 ▸ h1 ▸ hc, h5, by rw [h1, h2]; exact hcr,
      by omega⟩⟩
  -- Every piece apart from the tiles lies at or below row `next`, or beside a single tile.
  set sides := if SkipSides free r size remaining then [] else sidePieces r W H with hsides
  have hside : ∀ q ∈ sides, count = 1 ∧ Within q r ∧ Inside rows q ∧
      r.column + 2 ^ W ≤ q.column ∧ q.row + 2 ^ q.logRows = r.row + 2 ^ H := by
    intro q hq
    simp only [hsides] at hq
    split at hq
    · simp at hq
    · next hs =>
      have h1 : count = 1 := by simp only [hcount, cutCount, ite_eq_right hs]
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hq
      obtain ⟨hw1, hw2⟩ : W ≤ w ∧ w < r.logColumns := by
        obtain ⟨_, _, rfl⟩ := List.mem_range'.mp hw
        omega
      have := twice hw2
      have h3 := Nat.pow_le_pow_right (by decide : 0 < 2) hw1
      have h4 : 2 ^ w ∣ r.column := (Nat.pow_dvd_pow 2 hw2.le).trans hc
      refine ⟨h1, ⟨by dsimp only; omega, by dsimp only; omega, le_rfl, by dsimp only; omega⟩,
        ⟨dvd_add h4 dvd_rfl, hHdvd, by dsimp only; omega, by dsimp only; omega⟩,
        by show r.column + 2 ^ W ≤ r.column + 2 ^ w; omega, rfl⟩
  have hsidep : sides.Pairwise Apart := by
    simp only [hsides]
    split
    · exact List.Pairwise.nil
    · refine List.pairwise_map.mpr ((List.pairwise_lt_range' 1).imp fun {i j} hij => ?_)
      have := twice hij
      have := Nat.pow_le_pow_right (by decide : 0 < 2) hij.le
      exact Or.inl (by dsimp only; omega)
  refine ⟨rowPieces r (r.row + count * 2 ^ H) ++ sides, ?_, ?_⟩
  · simp only [carve, ← hcount, ite_eq_right hlast, List.append_assoc]
    rfl
  simp only [carve, ← hcount, ite_eq_right hlast]
  refine ⟨hcount1.1, hcount1.2.2, fun k hk => ⟨fun q hq => ?_, ?_⟩⟩
  · rcases List.mem_append.mp hq with hq | hq
    · rcases List.mem_append.mp hq with hq | hq
      · exact hrows q hq
      · exact ⟨(hside q hq).2.1, (hside q hq).2.2.1⟩
    · exact ⟨((htiles k hk).1 q hq).1, ((htiles k hk).1 q hq).2.1⟩
  · refine List.pairwise_append.mpr ⟨List.pairwise_append.mpr ⟨hrp, hsidep, fun a ha b hb => ?_⟩,
      (htiles k hk).2, fun a ha b hb => ?_⟩
    · obtain ⟨-, -, h3, -⟩ := hrq a ha
      have := (hside b hb).2.2.2.2
      rw [(hside b hb).1, one_mul] at h3
      exact Or.inr (Or.inr (Or.inr (by omega)))
    · have hb' := (htiles k hk).1 b hb
      rcases List.mem_append.mp ha with ha | ha
      · have := (hrq a ha).2.2.1
        exact Or.inr (Or.inr (Or.inr (by omega)))
      · obtain ⟨h1, -, -, h4, -⟩ := hside a ha
        obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hb
        have : i = 0 := by have := List.mem_range.mp hi; omega
        subst this
        exact Or.inr (Or.inl (by change r.column + 2 ^ W ≤ a.column; exact h4))

/-! ## Growth -/

/-- **The sheet block added by growth** from `2^rows` committed rows: the next `2^rows` rows,
all 256 columns. -/
def sheetBlock (rows : ℕ) : StraddleRect := ⟨0, 2 ^ rows, 8, rows⟩

/-- **Double the committed sheets until a new block holds `2^size` cells**: each doubling adds a
block of the old row count; the blocks too small go to the free space. Growth past the row limit
fails. Rust stops when the row exponent equals the limit; the model stops at the limit or above,
which agrees because the exponent starts at most at the limit.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate_until` (lines 411-431) -/
def grow (logT size logSheets : ℕ) (free : List StraddleRect) :
    Option (StraddleRect × ℕ × List StraddleRect) :=
  if maxLogRows ≤ logT + logSheets then none
  else if size ≤ 8 + (logT + logSheets) then
    some (sheetBlock (logT + logSheets), logSheets + 1, free)
  else grow logT size (logSheets + 1) (free ++ [sheetBlock (logT + logSheets)])
termination_by maxLogRows - (logT + logSheets)

/-- Growth stays within the row limit, holds the request, and adds aligned blocks above the old
rows that are pairwise apart. -/
theorem grow_spec {logT size : ℕ} : ∀ {logSheets : ℕ} {free : List StraddleRect}
    {r : StraddleRect} {logSheets' : ℕ} {free' : List StraddleRect},
    grow logT size logSheets free = some (r, logSheets', free') →
      logT + logSheets' ≤ maxLogRows ∧ logSheets ≤ logSheets' ∧
        size ≤ r.logColumns + r.logRows ∧ ∃ added, free' = free ++ added ∧
          (∀ q ∈ r :: added, Inside (logT + logSheets') q ∧ 2 ^ (logT + logSheets) ≤ q.row) ∧
            (r :: added).Pairwise Apart := by
  intro logSheets
  induction h : maxLogRows - (logT + logSheets) using Nat.strong_induction_on
    generalizing logSheets with
  | _ n ih =>
  intro free r logSheets' free' hg
  rw [grow] at hg
  have hblock : ∀ k, Inside (k + 1) (sheetBlock k) := fun k =>
    ⟨dvd_zero _, dvd_rfl, by show 0 + 2 ^ 8 ≤ 256; decide, twice (Nat.lt_succ_self k)⟩
  split at hg
  · cases hg
  · next hlt =>
    split at hg
    · next hs =>
      cases hg
      refine ⟨by omega, by omega, by simp only [sheetBlock]; omega, [], by simp, ?_,
        List.pairwise_singleton _ _⟩
      intro q hq
      rcases List.mem_singleton.mp hq with rfl
      exact ⟨by rw [← Nat.add_assoc]; exact hblock _, le_rfl⟩
    · next hs =>
      obtain ⟨h1, h2, h3, added, rfl, h5, h6⟩ := ih _ (by omega) rfl hg
      have hup := Nat.pow_le_pow_right (by decide : 0 < 2)
        (by omega : logT + logSheets ≤ logT + (logSheets + 1))
      refine ⟨h1, by omega, h3, sheetBlock (logT + logSheets) :: added, by simp, ?_, ?_⟩
      · intro q hq
        rcases List.mem_cons.mp hq with rfl | hq
        · exact ⟨(h5 q (List.mem_cons_self ..)).1, by
            have := (h5 q (List.mem_cons_self ..)).2; omega⟩
        rcases List.mem_cons.mp hq with rfl | hq
        · exact ⟨(hblock _).mono (by omega), le_rfl⟩
        · exact ⟨(h5 q (List.mem_cons_of_mem _ hq)).1, by
            have := (h5 q (List.mem_cons_of_mem _ hq)).2; omega⟩
      · have hab : ∀ q ∈ r :: added, Apart q (sheetBlock (logT + logSheets)) := by
          intro q hq
          have := (h5 q hq).2
          have h2 : 2 ^ (logT + logSheets) + 2 ^ (logT + logSheets) ≤
              2 ^ (logT + (logSheets + 1)) := twice (by omega)
          exact Or.inr (Or.inr (Or.inr (by simp only [sheetBlock]; omega)))
        obtain ⟨hr, hp⟩ := List.pairwise_cons.mp h6
        refine List.pairwise_cons.mpr ⟨?_, List.pairwise_cons.mpr ⟨fun q hq =>
          (hab q (List.mem_cons_of_mem _ hq)).symm, hp⟩⟩
        intro q hq
        rcases List.mem_cons.mp hq with rfl | hq
        · exact hab r (List.mem_cons_self ..)
        · exact hr q hq

/-! ## Placing the segments -/

/-- **The allocator state**: the committed sheet bits, the free space and the placed tiles with
their segment indices. -/
structure State where
  /-- `log P_C`, the committed sheet bits. -/
  logSheets : ℕ
  /-- The free rectangles. -/
  free : List StraddleRect
  /-- The segment index and tile of each placed segment. -/
  placed : List (ℕ × StraddleRect)

/-- The free and placed rectangles of a state. -/
def State.rects (s : State) : List StraddleRect := s.free ++ s.placed.map Prod.snd

/-- **A rectangle for a request of `2^size` cells**: a free one, or the block that growth adds,
with the new sheet bits and free space.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate_until` (lines 411-431) -/
def pick (logT size : ℕ) (s : State) : Option (StraddleRect × ℕ × List StraddleRect) :=
  match take size s.free with
  | some (r, free) => some (r, s.logSheets, free)
  | none => grow logT size s.logSheets s.free

/-- The run of segments of the request size `size` at the head of the remaining segments. -/
def sizeRun (size : ℕ) (todo : List (ℕ × ℕ)) : List (ℕ × ℕ) :=
  todo.takeWhile fun x => min x.2 sizeCap == size

/-- **Place the next batch** of the run from the picked rectangle: the number of segments placed
and the new state. `crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate_until`
(lines 432-436) and `crates/binary-jolt-arith/src/family/segments/free_rects.rs::FreeRects::carve`
(lines 224-228) -/
def advance (todo : List (ℕ × ℕ)) (size : ℕ) (p : StraddleRect × ℕ × List StraddleRect)
    (placed : List (ℕ × StraddleRect)) : ℕ × State :=
  let cut := carve p.2.2 p.1 size (sizeRun size todo).length todo.length
  let batch := (sizeRun size todo).take cut.1
  (batch.length, ⟨p.2.1, cut.2,
    placed ++ (batch.map Prod.fst).zip ((List.range batch.length).map (tile p.1 size))⟩)

/-- **Place the remaining segments** `todo`, in order, with `fuel` steps: each step places at
least one segment, so the number of segments suffices. Segments of size exponent `sizeCap` or
more request `2^sizeCap` cells.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate_until` (lines 377-445) -/
def place (logT : ℕ) : ℕ → List (ℕ × ℕ) → State → Option State
  | _, [], s => some s
  | 0, _ :: _, _ => none
  | fuel + 1, (j, e) :: rest, s =>
    (pick logT (min e sizeCap) s).bind fun p =>
      let a := advance ((j, e) :: rest) (min e sizeCap) p s.placed
      place logT fuel (((j, e) :: rest).drop a.1) a.2

/-- **The placement order**: the segment indices and exponents, largest exponent first and ties
in list order; exponents of `sizeCap` or more share one key.
`crates/binary-jolt-arith/src/family/segments.rs::SegmentOrder::count` (lines 195-221) -/
def placementOrder (exponents : List ℕ) : List (ℕ × ℕ) :=
  (exponents.zipIdx.map Prod.swap).mergeSort fun a b => decide (min b.2 sizeCap ≤ min a.2 sizeCap)

/-- The rectangle placed for segment `j`, the zero rectangle when none is.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::allocate_until` (lines 391-399) -/
def rectAt (placed : List (ℕ × StraddleRect)) (j : ℕ) : StraddleRect :=
  ((placed.find? fun p => p.1 == j).map Prod.snd).getD ⟨0, 0, 0, 0⟩

/-- **The segment allocator on a layout of one trace sheet** with `used` native columns: the
committed sheet bits and one rectangle per segment, in segment order.
`crates/binary-jolt-arith/src/family/segments.rs::Placement::new` (lines 355-357), with
`Site::new` (lines 246-253) and `Placement::allocate` (lines 359-375) -/
def allocate (logT used : ℕ) (exponents : List ℕ) : Option (ℕ × List StraddleRect) :=
  if maxLogRows < logT then none
  else (place logT exponents.length (placementOrder exponents)
      ⟨0, singleSpare logT used, []⟩).map fun s =>
    (s.logSheets, (List.range exponents.length).map (rectAt s.placed))

/-! ## The allocator's output is valid -/

/-- **The allocator invariant** for the segment list `order` with `todo` left: the rows stay in
the limit, the free and placed rectangles form a packing, every segment is placed or left once,
and each placed tile has the size its segment requests. -/
structure Good (logT : ℕ) (order todo : List (ℕ × ℕ)) (s : State) : Prop where
  rows_le : logT + s.logSheets ≤ maxLogRows
  packing : Packing (logT + s.logSheets) s.rects
  perm : (s.placed.map Prod.fst ++ todo.map Prod.fst).Perm (order.map Prod.fst)
  todo_mem : ∀ x ∈ todo, x ∈ order
  sized : ∀ p ∈ s.placed, ∃ e, (p.1, e) ∈ order ∧ p.2.logColumns + p.2.logRows = min e sizeCap

theorem pick_spec {logT size : ℕ} {s : State} {p : StraddleRect × ℕ × List StraddleRect}
    (hs : logT + s.logSheets ≤ maxLogRows) (hp : Packing (logT + s.logSheets) s.rects)
    (h : pick logT size s = some p) :
    logT + p.2.1 ≤ maxLogRows ∧ size ≤ p.1.logColumns + p.1.logRows ∧
      Packing (logT + p.2.1) (p.1 :: (p.2.2 ++ s.placed.map Prod.snd)) := by
  unfold pick at h
  split at h
  · next r free ht =>
    cases h
    obtain ⟨hm, rfl, hsz⟩ := take_spec ht
    exact ⟨hs, hsz, hp.perm ((List.perm_cons_erase hm).append_right _)⟩
  · obtain ⟨h1, h2, h3, added, hfree, h5, h6⟩ := grow_spec h
    refine ⟨h1, h3, ?_⟩
    rw [hfree]
    have hle : logT + s.logSheets ≤ logT + p.2.1 := Nat.add_le_add_left h2 _
    refine Packing.perm (rs := (p.1 :: added) ++ s.rects) ⟨fun q hq => ?_, ?_⟩ ?_
    · rcases List.mem_append.mp hq with hq | hq
      · exact (h5 q hq).1
      · exact (hp.1 q hq).mono hle
    · refine List.pairwise_append.mpr ⟨h6, hp.2, fun a ha b hb => ?_⟩
      have := (h5 a ha).2
      have := (hp.1 b hb).2.2.2
      exact Or.inr (Or.inr (Or.inr (by omega)))
    · simp only [State.rects, List.cons_append, List.perm_cons, List.append_assoc]
      exact List.perm_iff_count.mpr fun a => by simp only [List.count_append]; omega

private theorem apart_of_mem {placed : List (ℕ × StraddleRect)}
    (h : (placed.map Prod.snd).Pairwise Apart) {a b : ℕ × StraddleRect} (ha : a ∈ placed)
    (hb : b ∈ placed) (hne : a ≠ b) : Apart a.2 b.2 := by
  induction placed with
  | nil => simp at ha
  | cons x xs ih =>
    rw [List.map_cons, List.pairwise_cons] at h
    rcases List.mem_cons.mp ha with ha' | ha' <;> rcases List.mem_cons.mp hb with hb' | hb'
    · exact absurd (ha'.trans hb'.symm) hne
    · rw [ha']; exact h.1 _ (List.mem_map.mpr ⟨_, hb', rfl⟩)
    · rw [hb']; exact (h.1 _ (List.mem_map.mpr ⟨_, ha', rfl⟩)).symm
    · exact ih h.2 ha' hb'

/-- **One step keeps the invariant.** -/
theorem advance_good {logT : ℕ} {order rest : List (ℕ × ℕ)} {j e : ℕ} {s : State}
    {p : StraddleRect × ℕ × List StraddleRect} (hg : Good logT order ((j, e) :: rest) s)
    (h : pick logT (min e sizeCap) s = some p) :
    Good logT order (((j, e) :: rest).drop (advance ((j, e) :: rest) (min e sizeCap) p
      s.placed).1) (advance ((j, e) :: rest) (min e sizeCap) p s.placed).2 := by
  obtain ⟨hrows, hsize, hpack⟩ := pick_spec hg.rows_le hg.packing h
  set todo := (j, e) :: rest with htodo
  set size := min e sizeCap with hsz
  have hrun : 0 < (sizeRun size todo).length := by
    simp [sizeRun, todo, size]
  obtain ⟨added, hfree, hc1, -, hpieces⟩ :=
    carve_spec (free := p.2.2) (remaining := todo.length) (hpack.1 _ (List.mem_cons_self ..))
      hsize hrun
  set cut := carve p.2.2 p.1 size (sizeRun size todo).length todo.length with hcut
  set batch := (sizeRun size todo).take cut.1 with hbatch
  have hbl : batch.length ≤ cut.1 := List.length_take_le _ _
  have hpre : batch = todo.take batch.length :=
    List.prefix_iff_eq_take.mp ((List.take_prefix _ _).trans (List.takeWhile_prefix _))
  have hfst : ((batch.map Prod.fst).zip ((List.range batch.length).map (tile p.1 size))).map
      Prod.fst = batch.map Prod.fst := List.map_fst_zip (by simp)
  have hsnd : ((batch.map Prod.fst).zip ((List.range batch.length).map (tile p.1 size))).map
      Prod.snd = (List.range batch.length).map (tile p.1 size) := List.map_snd_zip (by simp)
  obtain ⟨hin, hap⟩ := hpieces batch.length hbl
  refine ⟨hrows, ?_, ?_, fun x hx => hg.todo_mem x (List.mem_of_mem_drop hx), ?_⟩
  · refine (hpack.replace hin hap).perm ?_
    simp only [advance, State.rects, ← hcut, ← hbatch, hfree, List.map_append, hsnd]
    exact List.perm_iff_count.mpr fun a => by simp only [List.count_append]; omega
  · simp only [advance, ← hcut, ← hbatch, List.map_append, hfst, List.append_assoc]
    have htd : batch ++ todo.drop batch.length = todo := by
      nth_rewrite 1 [hpre]
      exact List.take_append_drop _ _
    rw [← List.map_append, htd]
    exact hg.perm
  · intro q hq
    simp only [advance, ← hcut, ← hbatch, List.mem_append] at hq
    rcases hq with hq | hq
    · exact hg.sized q hq
    obtain ⟨h1, h2⟩ := List.of_mem_zip hq
    obtain ⟨x, hx, hxq⟩ := List.mem_map.mp h1
    obtain ⟨i, -, hiq⟩ := List.mem_map.mp h2
    have hxr : x ∈ sizeRun size todo := List.mem_of_mem_take hx
    have hpred := List.all_eq_true.mp List.all_takeWhile x hxr
    refine ⟨x.2, hxq ▸ hg.todo_mem x (List.takeWhile_subset _ hxr), ?_⟩
    rw [← hiq]
    have hw : tileWidth size p.1 ≤ size := min_le_left _ _
    have := beq_iff_eq.mp hpred
    change tileWidth size p.1 + (size - tileWidth size p.1) = _
    omega

/-- **The placement loop keeps the invariant** and ends with every segment placed. -/
theorem place_good {logT : ℕ} {order : List (ℕ × ℕ)} :
    ∀ (fuel : ℕ) (todo : List (ℕ × ℕ)) (s s' : State), Good logT order todo s →
      place logT fuel todo s = some s' → Good logT order [] s'
  | fuel, [], s, s', hg, h => by
    cases fuel <;> (simp only [place, Option.some.injEq] at h; exact h ▸ hg)
  | 0, _ :: _, _, _, _, h => by simp [place] at h
  | fuel + 1, (j, e) :: rest, s, s', hg, h => by
    simp only [place] at h
    obtain ⟨p, hp, h⟩ := Option.bind_eq_some_iff.mp h
    exact place_good fuel _ _ _ (advance_good hg hp) h

/-- **Every successful allocation is a valid placement**: the rows stay within the limit, there
is one rectangle per segment, each aligned, inside the committed table of
$2^{\log T + \log P_C}$ rows and of the segment's size, and rectangles of distinct segments
are apart. -/
theorem allocate_valid {logT used : ℕ} {exponents : List ℕ} {logSheets : ℕ}
    {rects : List StraddleRect} (h : allocate logT used exponents = some (logSheets, rects)) :
    logT + logSheets ≤ maxLogRows ∧ rects.length = exponents.length ∧
      (∀ (i : ℕ) (r : StraddleRect), rects[i]? = some r → Inside (logT + logSheets) r ∧
        exponents[i]? = some (r.logColumns + r.logRows)) ∧
      ∀ (i i' : ℕ) (r r' : StraddleRect), rects[i]? = some r → rects[i']? = some r' → i ≠ i' →
        Apart r r' := by
  unfold allocate at h
  split at h
  · cases h
  next hlogT =>
  obtain ⟨s, hs, he⟩ := Option.map_eq_some_iff.mp h
  cases he
  have keys : (exponents.zipIdx.map Prod.swap).map Prod.fst = List.range exponents.length := by
    simp [List.map_map, Function.comp_def, List.range_eq_range']
  have hperm : ((placementOrder exponents).map Prod.fst).Perm (List.range exponents.length) :=
    keys ▸ (List.mergeSort_perm _ _).map _
  have hinit : Good logT (placementOrder exponents) (placementOrder exponents)
      ⟨0, singleSpare logT used, []⟩ := by
    refine ⟨by simp only [Nat.add_zero]; omega, ?_, by simp, fun _ hx => hx, by simp⟩
    simpa [State.rects] using (singleSpare_packing logT used).2
  have hg := place_good _ _ _ _ hinit hs
  have hplaced : (s.placed.map Prod.fst).Perm (List.range exponents.length) := by
    simpa using hg.perm.trans hperm
  have hfind : ∀ i < exponents.length, ∃ q ∈ s.placed, q.1 = i ∧ rectAt s.placed i = q.2 := by
    intro i hi
    have : i ∈ s.placed.map Prod.fst := hplaced.mem_iff.mpr (List.mem_range.mpr hi)
    obtain ⟨q, hq⟩ := Option.isSome_iff_exists.mp
      (List.find?_isSome.mpr (by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp this
        exact ⟨q, hq, beq_self_eq_true _⟩) : (s.placed.find? fun p => p.1 == i).isSome)
    refine ⟨q, List.mem_of_find?_eq_some hq, by simpa using List.find?_some hq, ?_⟩
    simp only [rectAt, hq, Option.map_some, Option.getD_some]
  have hat : ∀ (i : ℕ) (r : StraddleRect),
      ((List.range exponents.length).map (rectAt s.placed))[i]? = some r →
      ∃ q ∈ s.placed, q.1 = i ∧ r = q.2 := by
    intro i r hr
    obtain ⟨hi, hr⟩ := List.getElem?_eq_some_iff.mp hr
    simp only [List.length_map, List.length_range] at hi
    simp only [List.getElem_map, List.getElem_range] at hr
    obtain ⟨q, hq, h1, h2⟩ := hfind i hi
    exact ⟨q, hq, h1, hr ▸ h2⟩
  have hpl : (s.placed.map Prod.snd).Pairwise Apart := (List.pairwise_append.mp hg.packing.2).2.1
  have hin : ∀ q ∈ s.placed, Inside (logT + s.logSheets) q.2 := fun q hq =>
    hg.packing.1 _ (List.mem_append_right _ (List.mem_map_of_mem hq))
  refine ⟨hg.rows_le, by simp, fun i r hr => ?_, fun i i' r r' hr hr' hne => ?_⟩
  · obtain ⟨q, hq, rfl, rfl⟩ := hat i r hr
    obtain ⟨e, he, hsz⟩ := hg.sized q hq
    obtain ⟨y, hy, hyq⟩ := List.mem_map.mp ((List.mergeSort_perm _ _).mem_iff.mp he)
    have hlt := (hin q hq).size_lt hg.rows_le
    refine ⟨hin q hq, ?_⟩
    have hy' := List.mem_zipIdx_iff_getElem?.mp hy
    have hy1 : y = (e, q.1) := by
      obtain ⟨a, b⟩ := y
      simp only [Prod.swap_prod_mk, Prod.mk.injEq] at hyq
      rw [hyq.1, hyq.2]
    rw [hy1] at hy'
    rw [hy', hsz]
    have : min e sizeCap = e := by omega
    rw [this]
  · obtain ⟨q, hq, rfl, rfl⟩ := hat i r hr
    obtain ⟨q', hq', rfl, rfl⟩ := hat i' r' hr'
    exact apart_of_mem hpl hq hq' fun h => hne (h ▸ rfl)

end BinaryJoltQed.Piop.Stages.SegmentAllocator
