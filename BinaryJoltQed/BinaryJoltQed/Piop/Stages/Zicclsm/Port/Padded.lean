import BinaryJoltQed.Piop.Stages.Ports.Padding
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Drawn

/-!
# The padded endpoint tables of the `RV64I_Zicclsm` tail

Rust's endpoint tables of a straddle family, as polynomials in the port draw. The straddle
pointers are affine
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:25-27`), so:

* a digit read stores the weight $w_d + w_0$ on each stored digit and keeps the digit-zero weight
  $w_0$ as its public constant
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines 54-76); on a
  chunk that holds lane bits that constant differs between the lanes
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`, `:231-235`);
* the unused-pointer read $G$ adds the padding coefficient $\beta''_u$ of the port draw to every
  stored column of chunk $u$, and on an affine layout it has no constant (`AuxRead::add_padding`,
  `pointer.rs:124-159`; the reads at lines 511-514).

`zicclsmPaddedTables` builds these tables as `Geometry.LaneTables`: the weights
`zicclsmPaddedWeights` and the lane-indexed constants `zicclsmPaddedConst`. The members other
than the mirror certificates read no drawn field, so their gaps are those of the full reads
`zicclsmPortTable` that the tail's chunk model uses, once the digit reads agree with the full
reads (`ZicclsmOneHotReads`, which the one-hot digits give by `affineDigit_read`).

## Main definitions

* `zicclsmPortLaneTables`: endpoint tables with lane-indexed constants.
* `zicclsmPaddedWeights`, `zicclsmPaddedConst`, `zicclsmPaddedTables`: Rust's tables.
* `ZicclsmOneHotReads`: the digit reads agree with the full reads, an unproved premise.

## Main statements

* `zicclsmPadded_gapDrawn`: every member other than `OneHot` and `PortOneHot` has, for the padded
  tables, the gap of the full reads.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle} {admitted : Admitted} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  (view : TableView admitted O) (G : Geometry occ counts)

/-- **Endpoint tables with lane-indexed constants**: entry `(i, k)` of read `f` of family `s` is
`Σ_{j, z} ω_{s,f,q}(i, k, j, z) cells(j, z)`, with weights that are polynomials in the draw, and
the read's constant on lane `i` is `κ_{s,f,q}(i)`. -/
def zicclsmPortLaneTables
    (wOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
      Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex occ counts) F128)
    (κ : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) →
      MvPolynomial (DrawIndex occ counts) F128)
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f i, (κ q s f i).totalDegree ≤ (G.drawn s f).toNat) :
    G.LaneTables O (ZicclsmPortPoints admitted) where
  lin q s f d i k := ∑ j, ∑ z, wOf q s f i k j z * C (view.cells d j z)
  const := κ
  lin_le q s f _ i k := totalDegree_finsetSum_le fun j _ => totalDegree_finsetSum_le fun z _ =>
    (totalDegree_mul _ _).trans (by rw [totalDegree_C, add_zero]; exact wOf_le q s f i k j z)
  const_le := κ_le

variable {U : ℕ}
  (digitOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (padOf : (s : OccupiedSlot occ) → G.Field s → Fin U → DrawIndex occ counts)
  (colsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin U →
    Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ view.logCommittedSheets) →
    F128)
  (zeroOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) → F128)

/-- **Rust's weights of the straddle reads**: a read that `Geometry.drawn` marks, the
unused-pointer read $G$, has on each column the padding coefficients $\beta''_u$ of the draw
(`padOf`) times the indicator `colsOf` of chunk `u`'s stored columns, Rust's `add_padding` on an
affine layout (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-149`); every other read
has the affine digit weights `digitOf`, which read the earlier points only (`pointer.rs:54-76`). -/
def zicclsmPaddedWeights : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex occ counts) F128 :=
  fun q s f i k j z =>
    if G.drawn s f then ∑ u, X (padOf s f u) * C (colsOf q s f u k j z)
    else C (digitOf q s f i k j z)

theorem zicclsmPaddedWeights_le (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) (j : Fin (2 ^ admitted.logT))
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) :
    (zicclsmPaddedWeights view G digitOf padOf colsOf q s f i k j z).totalDegree ≤
      (G.drawn s f).toNat := by
  unfold zicclsmPaddedWeights
  cases G.drawn s f
  · simp only [Bool.false_eq_true, ↓reduceIte, totalDegree_C, Bool.toNat_false, le_refl]
  · simp only [↓reduceIte, Bool.toNat_true]
    exact totalDegree_finsetSum_le fun u _ =>
      (totalDegree_mul _ _).trans (by rw [totalDegree_X, totalDegree_C])

/-- **Rust's constants of the straddle reads**: the digit-zero constant `zeroOf` of a digit read,
on each lane, and no constant on the unused-pointer read of an affine layout
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:141-145`). -/
def zicclsmPaddedConst : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → MvPolynomial (DrawIndex occ counts) F128 :=
  fun q s f i => if G.drawn s f then 0 else C (zeroOf q s f i)

theorem zicclsmPaddedConst_le (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) (i : Fin (2 ^ 1)) :
    (zicclsmPaddedConst G zeroOf q s f i).totalDegree ≤ (G.drawn s f).toNat := by
  unfold zicclsmPaddedConst
  split
  · exact totalDegree_zero.le.trans (Nat.zero_le _)
  · exact (totalDegree_C _).le.trans (Nat.zero_le _)

/-- **Rust's endpoint tables of the straddle reads** as tables with lane-indexed constants. -/
abbrev zicclsmPaddedTables : G.LaneTables O (ZicclsmPortPoints admitted) :=
  zicclsmPortLaneTables view G (zicclsmPaddedWeights view G digitOf padOf colsOf)
    (zicclsmPaddedConst G zeroOf) (zicclsmPaddedWeights_le view G digitOf padOf colsOf)
    (zicclsmPaddedConst_le G zeroOf)

/-- **The digit reads agree with the full reads at the data `d`**, a premise not proved here:
every read that `Geometry.drawn` does not mark has as its stored digit weights `digitOf` read on
the committed cells plus its digit-zero constant `zeroOf` the full read with the weights `cellsOf`.
By `affineDigit_read` this holds when the zero digit of every chunk is one plus its stored
digits, which a one-hot digit (`DigitPointer.DigitOneHot`) meets in characteristic two. Rust checks
that the pointer digits are one-hot with the mirror certificates `OneHot` and `PortOneHot`
(`RecordCheck::one_hot`,
`crates/binary-jolt-verifier/src/stages/link/record.rs:310-327`; the rejection test at
`crates/binary-jolt-verifier/src/stages/link/pointer_tests.rs:254-256`). -/
def ZicclsmOneHotReads
    (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
      Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128) (d : O.Data) : Prop :=
  ∀ q s f, G.drawn s f = false → ∀ i k,
    ∑ j, ∑ z, digitOf q s f i k j z * view.cells d j z + zeroOf q s f i =
      ∑ j, ∑ z, cellsOf q s f i k j z * view.cells d j z

/-- **The members other than the mirror certificates keep their sums under the padded tables**:
for Rust's tables `zicclsmPaddedTables`, with the padding coefficients of the draw on the
unused-pointer reads and the lane-indexed digit-zero constants, every member other than `OneHot`
and `PortOneHot` has the gap of the full reads `zicclsmPortTable`, provided the digit reads agree
with the full reads (`ZicclsmOneHotReads`). -/
theorem zicclsmPadded_gapDrawn
    (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
      Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (q : ZicclsmPortPoints admitted) (m : Member occ) (h1 : m.1.2 ≠ .oneHot)
    (h2 : m.1.2 ≠ .portOneHot)
    (p : Publics (occ.dim m.1.1) (counts.cycle m.1.1) (counts.base m.1.1)) (d : O.Data)
    (hone : ZicclsmOneHotReads view G digitOf zeroOf cellsOf d) :
    (G.products m).gapDrawn p
        ((zicclsmPaddedTables view G digitOf padOf colsOf zeroOf).affine.affine q m.slot · d)
        (tauIdx m.slot) =
      (G.products m).gap p (zicclsmPortTable view G cellsOf q m.slot · d) (tauIdx m.slot) := by
  refine Geometry.gapDrawn_eq_gap _ (zicclsmPortTable view G cellsOf) q m h1 h2 p d
    fun f hf i k => ?_
  simp only [Geometry.DrawnTables.affine, Geometry.LaneTables.affine, zicclsmPortLaneTables,
    zicclsmPaddedWeights, zicclsmPaddedConst, hf, Bool.false_eq_true, ↓reduceIte, add_zero,
    ← map_mul, ← map_sum, ← map_add, zicclsmPortTable]
  exact congrArg C (hone q m.slot f hf i k)

end BinaryJoltQed.Piop.Stages
