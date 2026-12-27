import BinaryJoltQed.Piop.Stages.Zicclsm.Cycles
import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlots

/-!
# The agreement of ranks with cycles as a side family of `router.slots`

The link draw of `router.cycles` needs every live rank $g$ of a fitting family $P$ to agree with
the cycle $\sigma_P(g)$ that it names: the same kind code, and the same lifted RAM address at the
bit point $r_{\mathrm{bit}} = x_{0:6}$ that `router.slots` draws (`StraddleCycleTables.RanksAgree`).
Rust reads the lifted address at $r_{\mathrm{bit}}$ as a combination of committed address columns
with the word-lift weights of $r_{\mathrm{bit}}$
(`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:175-196`, `column_claims`),
so the address is the multilinear extension of a word-bit table read at the bit point
(`ZicclsmAddressBits`).

Then the agreement is a side family of `router.slots` (`ZicclsmAddressBits.rankSide`): for each
live rank, the constant difference of the kind codes, and the difference of the two word-bit
address tables in the slot variables (`bitSlotPoly`). Its input claim is that every live rank
agrees in code and in every address bit (`rankSide_zero_iff`), a claim about the committed data;
its output claim at the slot point $x$ is the agreement at the bit point $x_{0:6}$
(`rankSide_eval_iff`), which the link draw of `router.cycles` reads. The polynomials are
multilinear, and `router.slots` charges the same error for every side family
(`routerSlotsZicclsmStage_errBound`), so the check adds no error term.

## Scope

The family checks the ranks below `D.live` of each family whose link is valid (`D.LinkValid`),
with the pointer, codes and addresses of `D`. These are parameters here: nothing in this file
ties `D.live`, `D.pointer`, `D.code`, `D.recordCode` or the address tables to the admitted
census or the decoded cells, and `ZicclsmAddressBits` gives only the interpolation property of
the addresses. A choice with `D.live = 0`, or with `LinkValid` false, makes the family zero and
checks no rank. The agreement of every admitted live rank with its cycle needs these tables
built from the admitted placement and census, which is open.

## Main statements

* `ZicclsmAddressBits.rankSide_zero_iff`: the input claim.
* `ZicclsmAddressBits.rankSide_eval_iff`: the output claim at `x` is `RanksAgree` at the slots
  output.
* `ZicclsmAddressBits.ranksAgree_of_rankSide_zero`: the input claim gives the agreement at every
  slots output.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle} {occ : ZicclsmOccupancy} {t : ℕ} {Γ E : Type}

/-- The word-bit point of a slots output is the slice `x_{0:6}` of its slot point. -/
theorem SlotsPrefixOutput.slice_x_eq_bitPoint (y : SlotsPrefixOutput t Γ E) :
    slice y.x 0 6 = y.bitPoint := by
  funext i
  have lt : 0 + i.val < 17 := by omega
  simp only [slice, EvalContext.coord, lt, dite_true, SlotsPrefixOutput.bitPoint]
  exact congrArg y.x (Fin.ext (Nat.zero_add _))

/-- Reading at a point commutes with the difference of two tables. -/
private theorem mleAt_sub_tables {n : ℕ} (x : Fin n → F128) (f g : Fin (2 ^ n) → F128) :
    mleAt x (fun i => f i - g i) = mleAt x f - mleAt x g := by
  have h := mleAt_add x (fun i => f i - g i) g
  simp only [sub_add_cancel] at h
  exact eq_sub_of_add_eq h.symm

/-- **The address tables of `router.cycles` are word-bit tables read at the bit point**: the
lifted address $A(j)$ of cycle $j$ and the record address $a_g$ of rank $g$ are the multilinear
extensions of word-bit tables, read at the bit point of the slots output
(`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:175-196`). -/
structure ZicclsmAddressBits (D : StraddleCycleTables O (SlotsPrefixOutput t Γ F128) occ t) where
  /-- The address bits of cycle `j`. -/
  cycle : O.Data → ℕ → Fin (2 ^ 6) → F128
  /-- The address bits of rank `g` of a family. -/
  record : OccupiedSlot occ → O.Data → ℕ → Fin (2 ^ 6) → F128
  /-- The lifted address of a cycle is its address bits read at the bit point. -/
  address_eq : ∀ y d j, D.address y d j = mleAt y.bitPoint (cycle d j)
  /-- The record address of a rank is its address bits read at the bit point. -/
  recordAddress_eq : ∀ s y d g, D.recordAddress s y d g = mleAt y.bitPoint (record s d g)

variable (occ) in
/-- The indices of the rank side family: a family, a rank, and `false` for the kind code or
`true` for the address. -/
abbrev ZicclsmRankIndex : Type :=
  OccupiedSlot occ × ℕ × Bool

namespace ZicclsmAddressBits

variable {D : StraddleCycleTables O (SlotsPrefixOutput t Γ F128) occ t} (B : ZicclsmAddressBits D)

open scoped Classical in
/-- **The rank side family**: for a live rank `g` of a fitting family, the constant difference of
the kind codes of `g` and of its cycle, and the difference of their address bits in the slot
variables; zero otherwise. "Live" and "fitting" are read from `D` (`D.live`, `D.LinkValid`), not
from the admitted census. -/
def rankSide (d : O.Data) (i : ZicclsmRankIndex occ) : MvPolynomial (Fin 17) F128 :=
  if D.LinkValid i.1 d ∧ i.2.1 < D.live i.1 d then
    cond i.2.2
      (bitSlotPoly fun b => B.cycle d (D.pointer i.1 d i.2.1) b - B.record i.1 d i.2.1 b)
      (C (D.code d (D.pointer i.1 d i.2.1) - D.recordCode i.1 d i.2.1))
  else 0

/-- The rank side family is multilinear, so of degree at most two in each slot variable. -/
theorem degreeOf_rankSide_le (d : O.Data) (i : ZicclsmRankIndex occ) (j : Fin 17) :
    (B.rankSide d i).degreeOf j ≤ 2 := by
  unfold rankSide
  split_ifs
  · cases i.2.2
    · exact (degreeOf_C _ j).trans_le (Nat.zero_le 2)
    · exact (degreeOf_bitSlotPoly_le _ j).trans one_le_two
  · exact (degreeOf_zero j).trans_le (Nat.zero_le 2)

/-- **The side input claim**: the rank side family is zero exactly when every live rank of a
fitting family has the kind code and the address bits of the cycle it names. -/
theorem rankSide_zero_iff (d : O.Data) :
    (∀ i, B.rankSide d i = 0) ↔ ∀ s, D.LinkValid s d → ∀ g < D.live s d,
      D.code d (D.pointer s d g) = D.recordCode s d g ∧
        B.cycle d (D.pointer s d g) = B.record s d g := by
  constructor
  · intro h s hv g hg
    have h0 := h (s, g, false)
    have h1 := h (s, g, true)
    simp only [rankSide, hv, hg, and_self, ite_true, Bool.cond_false, Bool.cond_true,
      C_eq_zero, sub_eq_zero, bitSlotPoly_eq_zero_iff] at h0 h1
    exact ⟨h0, funext h1⟩
  · rintro h ⟨s, g, c⟩
    unfold rankSide
    split_ifs with hc
    · obtain ⟨code, bits⟩ := h s hc.1 g hc.2
      cases c
      · simp only [Bool.cond_false, code, sub_self, map_zero]
      · simp only [Bool.cond_true, bits, sub_self, bitSlotPoly_eq_zero_iff, implies_true]
    · rfl

/-- **The side output claim at the slot point**: the rank side family vanishes at the slot point
`y.x` exactly when every live rank of a fitting family agrees with its cycle at the slots output
`y`, the claim that the link draw of `router.cycles` reads. -/
theorem rankSide_eval_iff (y : SlotsPrefixOutput t Γ F128) (d : O.Data) :
    (∀ i, eval y.x (B.rankSide d i) = 0) ↔ ∀ s, D.LinkValid s d → D.RanksAgree y s d := by
  have addr (s : OccupiedSlot occ) (g : ℕ) :
      eval y.x (bitSlotPoly fun b => B.cycle d (D.pointer s d g) b - B.record s d g b) =
        D.address y d (D.pointer s d g) - D.recordAddress s y d g := by
    rw [eval_bitSlotPoly, mleAt_sub_tables, SlotsPrefixOutput.slice_x_eq_bitPoint,
      B.address_eq, B.recordAddress_eq]
  constructor
  · intro h s hv g hg
    have h0 := h (s, g, false)
    have h1 := h (s, g, true)
    simp only [rankSide, hv, hg, and_self, ite_true, Bool.cond_false, Bool.cond_true,
      eval_C] at h0 h1
    rw [addr] at h1
    exact ⟨sub_eq_zero.mp h0, sub_eq_zero.mp h1⟩
  · rintro h ⟨s, g, c⟩
    unfold rankSide
    split_ifs with hc
    · obtain ⟨code, address⟩ := h s hc.1 g hc.2
      cases c
      · simp only [Bool.cond_false, eval_C, code, sub_self]
      · simp only [Bool.cond_true, addr, address, sub_self]
    · exact map_zero _

/-- **The side input claim gives the agreement at every slots output.** -/
theorem ranksAgree_of_rankSide_zero (d : O.Data) (h : ∀ i, B.rankSide d i = 0)
    (y : SlotsPrefixOutput t Γ F128) (s : OccupiedSlot occ) (hv : D.LinkValid s d) :
    D.RanksAgree y s d :=
  (B.rankSide_eval_iff y d).mp (fun i => by rw [h i, map_zero]) s hv

end ZicclsmAddressBits

end BinaryJoltQed.Piop.Stages
