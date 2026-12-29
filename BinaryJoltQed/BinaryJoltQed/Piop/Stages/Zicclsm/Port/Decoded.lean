import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Padded
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Points

/-!
# The decoded reads of the straddle chunks

The straddle pointers are affine
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:25-27`): a chunk of
width `w` stores the indicator cells of its nonzero values, and its zero value has no committed
cell. Rust's digit read stores the weight $w_v + w_0$ on each stored value and keeps $w_0$ as the
public constant (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines
54-76), so it reads the decoded values $\hat c$, whose zero value is one plus the stored values:
$\sum_{v \ne 0} (w_v + w_0)\, c_v + w_0 = \sum_v w_v \hat c_v$ (`affineValue_read`). This holds
for any data; when the stored values are a one-hot digit, the decoded values are the indicator of
the digit's value and the read is the equality kernel at that value (`zicclsmDecodedTable_oneHot`).

The chunk model of the tail reads each value through weights `ω` that are linear in the committed
cells (`zicclsmChunkCells`). A linear read of the zero value cannot equal Rust's read: on data
whose cells are all zero Rust's read is the constant $w_0 = \mathrm{eq}(r, 0)$ and every linear
read is zero. So the full reads that the padded tables agree with are the decoded reads
`zicclsmDecodedTable`, not `zicclsmPortTable` of `zicclsmChunkCells`.

## Main definitions

* `zicclsmDecodedValue`: a chunk value's decoded value, from the stored reads `zicclsmStoredValue`.
* `zicclsmDecodedTable`: the equality kernel at the point against the decoded values.
* `zicclsmAffineWeights`, `zicclsmZeroWeight`: Rust's digit weights and digit-zero constant.

## Main statements

* `zicclsmAffine_read`: Rust's digit read is the decoded read, for any data.
* `zicclsmDecodedTable_oneHot`: on a one-hot digit the decoded read is the equality kernel at the
  digit's value.
* `zicclsmPortSumsMultilinear_decoded`: the port sums of the decoded tables are multilinear.
* `zicclsmPaddedChunk_gapDrawn`: every member other than `OneHot` and `PortOneHot` has, for the
  padded tables of the chunk model, the gap of the decoded reads.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

/-- **The zero value of a chunk of width `w`**, the value whose indicator cell an affine layout
does not commit (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-70`). -/
def zicclsmZeroValue (w : ℕ) : Fin (2 ^ w) :=
  ⟨0, Nat.two_pow_pos w⟩

variable {O : OracleBundle} {admitted : MemoryView} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  (view : TableView admitted O) (G : Geometry occ counts) (C : ZicclsmChunkReads G admitted.logT)
  (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The decoded value `v`**: the stored read of a nonzero value, and one plus the stored reads
of the nonzero values for the zero value, the indicator that an affine layout does not commit. -/
def zicclsmDecodedValue (s : OccupiedSlot occ) (f : G.Field s) (i : Fin (2 ^ 1))
    (k : Fin (2 ^ occ.dim s.1)) (d : O.Data) (v : Fin (2 ^ C.width s f)) : F128 :=
  if v = zicclsmZeroValue (C.width s f) then
    1 + ∑ u ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
      zicclsmStoredValue view G C ω s f i k d u
  else zicclsmStoredValue view G C ω s f i k d v

/-- **The decoded read of field `f` at the port points `q`**: the equality kernel at the
coordinates of the field's batch point against the decoded values, the read of the chunk's
indicator vector that Rust's `Φ_r` read makes on an affine layout
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). -/
def zicclsmDecodedTable (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (d : O.Data) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) : F128 :=
  ∑ v, eq ((C.side s f).point q ∘ C.coord s f) (bits v) * zicclsmDecodedValue view G C ω s f i k d v

/-- **The decoded table is the kernel table of the decoded values**, so every statement about
`zicclsmKernelTable` holds for it. -/
theorem zicclsmDecodedTable_eq_kernel :
    zicclsmDecodedTable view G C ω = zicclsmKernelTable G C (zicclsmDecodedValue view G C ω) :=
  rfl

/-- **The port sums of the decoded tables are multilinear in the points**, with the public data
`zicclsmChunkPublics`: each port sum is the reading of its values on the cube
(`zicclsmPortSumsMultilinear_kernel`). -/
theorem zicclsmPortSumsMultilinear_decoded {PortIn : Type}
    (base : PortIn → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
      Fin (2 ^ admitted.logKRam) → F128) :
    ZicclsmPortSumsMultilinear (zicclsmChunkPublics base pushW) G
      (zicclsmDecodedTable view G C ω) :=
  zicclsmPortSumsMultilinear_kernel G C _ base pushW

/-- **Rust's digit weights**: each stored value `v` carries $\mathrm{eq}(r, v) + \mathrm{eq}(r, 0)$
times its cell weights, `AuxRead::digit` on an affine layout
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-75`). -/
def zicclsmAffineWeights (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) (j : Fin (2 ^ admitted.logT))
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) : F128 :=
  ∑ v ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
    (eq ((C.side s f).point q ∘ C.coord s f) (bits v) +
      eq ((C.side s f).point q ∘ C.coord s f) (bits (zicclsmZeroValue (C.width s f)))) *
      ω s f i k v j z

/-- **Rust's digit-zero constant** $\mathrm{eq}(r, 0)$ of field `f`, the public constant of
`AuxRead::digit` on an affine layout
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-70`), the same on both lanes. -/
def zicclsmZeroWeight (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (_ : Fin (2 ^ 1)) : F128 :=
  eq ((C.side s f).point q ∘ C.coord s f) (bits (zicclsmZeroValue (C.width s f)))

/-- The decoded values of the nonzero values sum to the stored reads. -/
theorem zicclsmDecodedValue_sum_erase (s : OccupiedSlot occ) (f : G.Field s) (i : Fin (2 ^ 1))
    (k : Fin (2 ^ occ.dim s.1)) (d : O.Data) :
    ∑ v ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
        zicclsmDecodedValue view G C ω s f i k d v =
      ∑ v ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
        zicclsmStoredValue view G C ω s f i k d v :=
  Finset.sum_congr rfl fun _ hv => ite_eq_right (Finset.ne_of_mem_erase hv)

/-- **Rust's digit read is the decoded read**: for any data, the digit weights read on the
committed cells plus the digit-zero constant is the equality kernel against the decoded values. -/
theorem zicclsmAffine_read (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) (d : O.Data) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) :
    ∑ j, ∑ z, zicclsmAffineWeights view G C ω q s f i k j z * view.cells d j z +
        zicclsmZeroWeight G C q s f i =
      zicclsmDecodedTable view G C ω q s f d i k := by
  have hc : zicclsmDecodedValue view G C ω s f i k d (zicclsmZeroValue (C.width s f)) =
      1 + ∑ v ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
        zicclsmDecodedValue view G C ω s f i k d v := by
    rw [zicclsmDecodedValue_sum_erase]
    unfold zicclsmDecodedValue
    exact ite_eq_left rfl
  have hd : ∀ v ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
      (eq ((C.side s f).point q ∘ C.coord s f) (bits v) +
          eq ((C.side s f).point q ∘ C.coord s f) (bits (zicclsmZeroValue (C.width s f)))) *
        zicclsmDecodedValue view G C ω s f i k d v =
      ∑ j, ∑ z, (eq ((C.side s f).point q ∘ C.coord s f) (bits v) +
          eq ((C.side s f).point q ∘ C.coord s f) (bits (zicclsmZeroValue (C.width s f)))) *
        (ω s f i k v j z * view.cells d j z) := fun v hv => by
    rw [zicclsmDecodedValue, ite_eq_right (Finset.ne_of_mem_erase hv), zicclsmStoredValue,
      Finset.mul_sum]
    simp only [Finset.mul_sum]
  rw [zicclsmDecodedTable, ← affineValue_read (zicclsmZeroValue (C.width s f))
    (fun v => eq ((C.side s f).point q ∘ C.coord s f) (bits v))
    (zicclsmDecodedValue view G C ω s f i k d) hc, Finset.sum_congr rfl hd]
  simp only [zicclsmAffineWeights, zicclsmZeroWeight, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm (s := Finset.univ.erase (zicclsmZeroValue (C.width s f)))]
  exact congrArg (· + _) (Finset.sum_congr rfl fun j _ => Finset.sum_comm)

/-- **On a one-hot digit the decoded values are its indicator**: when the stored reads of the
nonzero values are the indicator of the value `a`, the decoded value `v` is one exactly at `a`,
the zero value included, since the field has characteristic two. -/
theorem zicclsmDecodedValue_oneHot (s : OccupiedSlot occ) (f : G.Field s) (i : Fin (2 ^ 1))
    (k : Fin (2 ^ occ.dim s.1)) (d : O.Data) (a : Fin (2 ^ C.width s f))
    (hot : ∀ v ≠ zicclsmZeroValue (C.width s f),
      zicclsmStoredValue view G C ω s f i k d v = if v = a then 1 else 0)
    (v : Fin (2 ^ C.width s f)) :
    zicclsmDecodedValue view G C ω s f i k d v = if v = a then 1 else 0 := by
  have hsum : ∑ u ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)),
      zicclsmStoredValue view G C ω s f i k d u =
        if a ∈ Finset.univ.erase (zicclsmZeroValue (C.width s f)) then 1 else 0 := by
    rw [Finset.sum_congr rfl fun u hu => hot u (Finset.ne_of_mem_erase hu), Finset.sum_ite_eq']
  unfold zicclsmDecodedValue
  by_cases hv : v = zicclsmZeroValue (C.width s f)
  · rw [ite_eq_left hv, hsum]
    subst hv
    by_cases ha : a = zicclsmZeroValue (C.width s f)
    · rw [ite_eq_right fun h => (Finset.mem_erase.mp h).1 ha, add_zero, ite_eq_left ha.symm]
    · rw [ite_eq_left (Finset.mem_erase.mpr ⟨ha, Finset.mem_univ a⟩), CharTwo.add_self_eq_zero,
        ite_eq_right (Ne.symm ha)]
  · rw [ite_eq_right hv]
    exact hot v hv

/-- **On a one-hot digit the decoded read is the equality kernel at the digit's value**: the read
of field `f` is $\mathrm{eq}(r, a)$ when the stored reads are the indicator of `a`. -/
theorem zicclsmDecodedTable_oneHot (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) (d : O.Data) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1))
    (a : Fin (2 ^ C.width s f))
    (hot : ∀ v ≠ zicclsmZeroValue (C.width s f),
      zicclsmStoredValue view G C ω s f i k d v = if v = a then 1 else 0) :
    zicclsmDecodedTable view G C ω q s f d i k =
      eq ((C.side s f).point q ∘ C.coord s f) (bits a) := by
  simp only [zicclsmDecodedTable, zicclsmDecodedValue_oneHot view G C ω s f i k d a hot,
    mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]

/-- **The digit reads of the chunk model agree with its decoded reads**, for any data. -/
theorem zicclsmDigitReadsAgree_decoded (d : O.Data) :
    ZicclsmDigitReadsAgree view G (zicclsmAffineWeights view G C ω) (zicclsmZeroWeight G C)
      (zicclsmDecodedTable view G C ω) d :=
  fun q s f _ i k => zicclsmAffine_read view G C ω q s f d i k

/-- **The members other than the mirror certificates have the gap of the decoded reads**: for
Rust's tables `zicclsmPaddedTables` on the chunk model, with the digit weights
`zicclsmAffineWeights`, the digit-zero constants `zicclsmZeroWeight` and the padding coefficients
of the draw on the unused-pointer reads, every member other than `OneHot` and `PortOneHot` has the
gap of the decoded reads `zicclsmDecodedTable`, for any data. -/
theorem zicclsmPaddedChunk_gapDrawn {U : ℕ}
    (padOf : (s : OccupiedSlot occ) → G.Field s → Fin U → DrawIndex occ counts)
    (colsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin U →
      Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (q : ZicclsmPortPoints admitted) (m : Member occ) (h1 : m.1.2 ≠ .oneHot)
    (h2 : m.1.2 ≠ .portOneHot)
    (p : Publics (occ.dim m.1.1) (counts.cycle m.1.1) (counts.base m.1.1)) (d : O.Data) :
    (G.products m).gapDrawn p
        ((zicclsmPaddedTables view G (zicclsmAffineWeights view G C ω) padOf colsOf
          (zicclsmZeroWeight G C)).affine.affine q m.slot · d) (tauIdx m.slot) =
      (G.products m).gap p (zicclsmDecodedTable view G C ω q m.slot · d) (tauIdx m.slot) :=
  zicclsmPadded_gapDrawn view G _ padOf colsOf _ _ q m h1 h2 p d
    (zicclsmDigitReadsAgree_decoded view G C ω d)

end BinaryJoltQed.Piop.Stages
