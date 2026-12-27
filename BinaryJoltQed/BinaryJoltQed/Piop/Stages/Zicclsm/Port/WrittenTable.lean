import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.HeadLane

/-!
# The write column of the straddle store family

The `PortWrite` member of a port family states that the record sum
$\sum_\pi \mathrm{tile}_\pi\,W_\pi(b)\,\Phi_{r_5}(\pi)\,H_\pi(a_{\mathrm{ram}})$ over the records
$\pi$ and the words of each record is the write table $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_5)$.
For the straddle store family a record has two words, lane $\ell = 0$ at its base word $A$ and
lane $\ell = 1$ at $A + 1$, and every factor is a read of the record's committed cells:

* the tile is one on the live ranks of the family and zero on the padding ranks;
* $W_\pi(b)$ is the lift at the bit point $b$ of lane $\ell$ of the increment $\Delta$;
* $\Phi_{r_5}(\pi)$ is the product over the cycle digits of their equality reads at $r_5$;
* $H_\pi(a_{\mathrm{ram}})$ is the head read of the base pointer at word $\ell$, the sum over
  the carry paths of the products of the head factors.

This file defines that sum over the committed field elements of the records, as the verifier
reads them: a cell enters each read multiplied by its weight, whether or not it is a bit.

## Main definitions

* `straddleRecordValue`: the committed field element of a local cell of a record.
* `StraddlePointer.AffineRead.eval`: an affine pointer read of field-valued cells.
* `StraddlePointer.cyclePointRead`, `StraddlePointer.headWordValue`,
  `StraddlePointer.deltaWordValue`: the cycle read, the head read of one word and the word lift.
* `StraddlePointer.writtenRecord`: the contribution of one record, summed over its two words.
* `StraddlePointer.writtenColumn`: the contribution of the store family to
  $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_5)$.

## Main statements

* `StraddlePointer.AffineRead.eval_ofBool`: on cells that are bits the field read is the read
  of the set cells, `AffineRead.apply`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open Interactive (OracleBundle)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Straddle (Family)

section Record

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) (logKRam : ℕ) {logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The committed field element of a record cell**: local cell `x` of `segment`, of $2^w$
cells per record, of rank `g` of `family`, read as the field element of its committed cell
(`SizedTable.cellValue`); `straddleRecordBit` reads the same cell as a bit. -/
def straddleRecordValue (family : Family) (g : ℕ) (segment : StraddleSegment) (logWidth x : ℕ) :
    F128 :=
  view.cellValue d (recordCell (placement.rects family) (ranks family)
    ((segmentOrder family (straddleDigitWidths logT) (straddleDigitWidths logKRam)).idxOf
      segment) logWidth g x)

end Record

namespace StraddlePointer

section Reads

/-- The weighted sum of the field elements of one digit's cells, of width `width`: the cell of
value $v$ enters multiplied by the weight of $v$. -/
def digitCellValue (cell : StraddleSegment → ℕ → ℕ → F128) (block : ℕ → ℕ → StraddleSegment)
    (digit width : ℕ) (weight : ℕ → F128) : F128 :=
  ∑ logBlock ∈ Finset.range width, ∑ h ∈ Finset.range (2 ^ logBlock),
    cell (block digit logBlock) logBlock h * weight (indicatorValue width logBlock h)

/-- **An affine read of field-valued cells**: the constant plus, for every digit, the weighted
sum of its cells. On cells that are bits this is `AffineRead.apply` (`AffineRead.eval_ofBool`).
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead` (lines 30-35) -/
def AffineRead.eval (read : AffineRead) (cell : StraddleSegment → ℕ → ℕ → F128)
    (block : ℕ → ℕ → StraddleSegment) (widths : List ℕ) : F128 :=
  read.constant + ∑ digit ∈ Finset.range widths.length,
    digitCellValue cell block digit (widths.getD digit 0) (read.weight digit)

/-- **The cycle read of a record at a cycle point**: the product over the digits of the cycle
pointer of their equality reads at their slices of `point`. At $r_5$ this is the factor
$\Phi_{r_5}$ of `PortWrite`, one read column per cycle digit.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:518-536`
(`Builder::cycle_prefix`) -/
def cyclePointRead {m : ℕ} (point : Fin m → F128) (widths : List ℕ)
    (cell : StraddleSegment → ℕ → ℕ → F128) : F128 :=
  ∏ digit ∈ Finset.range widths.length, (equalityRead point widths digit).eval cell .cycle widths

/-- **The head read of word `lane` of a record**: the products of the head factors of that word
along each carry path of the base pointer, summed over the paths. The lane field of the low
digit's factor reads this at a Boolean lane (`headFactorLaneRead_apply_lane`).
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:538-555` (`Builder::head_terms`),
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::flat_products`
(lines 381-386) -/
def headWordValue {n : ℕ} (address : Fin n → F128) (widths : List ℕ) (lane : Fin 2)
    (cell : StraddleSegment → ℕ → ℕ → F128) : F128 :=
  ∑ term ∈ Finset.range widths.length, ∏ chunk ∈ Finset.range widths.length,
    (headFactorRead address widths term chunk lane).eval cell .base widths

/-- **The word lift of a store at lane `lane`**: the increment cells weighted by
`deltaWordWeight`, the lift at the bit point of bits $64\ell, \dots, 64\ell + 63$ of $\Delta$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs:20-27`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:574-604`
(`PortFamily::word_reads`) -/
def deltaWordValue (cell : StraddleSegment → ℕ → ℕ → F128) (bitPoint : Fin 6 → F128)
    (lane : Fin 2) : F128 :=
  ∑ x ∈ Finset.range 128, cell .delta 7 x * deltaWordWeight bitPoint lane x

/-- **The `PortWrite` term of one straddle record** at the point $(a_{\mathrm{ram}}, b, r_5)$:
over the two words of the record, the word lift at $b$ times the cycle read at $r_5$ times the
head read of that word at $a_{\mathrm{ram}}$. The cycle pointer has `log T` bits and the base
pointer `log K_ram` bits. A straddle store has one increment form, the word pair of $\Delta$.
For a protected family the member adds $\mu$ times the same term with the cycle read at $r_4$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:158-213`
(`PortFamily::write`, `PortFamily::plan_write`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:122-136`
(`PortLowering::increment_forms`) -/
def writtenRecord {logKRam logT : ℕ} (aRam : Fin logKRam → F128) (bitPoint : Fin 6 → F128)
    (r₅ : Fin logT → F128) (cell : StraddleSegment → ℕ → ℕ → F128) : F128 :=
  ∑ lane : Fin 2, deltaWordValue cell bitPoint lane *
    cyclePointRead r₅ (straddleDigitWidths logT) cell *
      headWordValue aRam (straddleDigitWidths logKRam) lane cell

end Reads

section Column

variable (placement : ZicclsmPlacement) (ranks : Family → ℕ) {logKRam logT : ℕ}
  {O : OracleBundle} (view : SizedTable logT O) (d : O.Data)

/-- **The store family's term of $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_5)$**: the `PortWrite`
terms of the store records of ranks below `live`, read from the committed cells of `d`. The
tile selector of a straddle family is one on the live ranks and zero on the others, so the
padding ranks add nothing.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:447-454` (`Builder::selector`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:173-176` (`TileTable::selects`) -/
def writtenColumn (live : ℕ) (aRam : Fin logKRam → F128) (bitPoint : Fin 6 → F128)
    (r₅ : Fin logT → F128) : F128 :=
  ∑ g ∈ Finset.range live, writtenRecord aRam bitPoint r₅
    (straddleRecordValue placement ranks logKRam view d .store g)

end Column

section Bits

variable (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)

/-- **On cells that are bits the field read is the read of the set cells**: a cell of value one
adds its weight and a cell of value zero adds nothing. -/
theorem AffineRead.eval_ofBool (read : AffineRead) (widths : List ℕ) :
    read.eval (fun s w x => if bit s w x then 1 else 0) block widths =
      read.apply bit block widths := by
  simp only [AffineRead.eval, AffineRead.apply, digitCellValue, digitCellSum, ite_mul, one_mul,
    zero_mul]

end Bits

end StraddlePointer

end BinaryJoltQed.Piop.Stages
