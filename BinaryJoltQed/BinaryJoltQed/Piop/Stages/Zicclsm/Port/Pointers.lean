import BinaryJoltQed.Piop.Stages.Zicclsm.Rows
import BinaryJoltQed.Protocol.Catalogue.Semantics

/-!
# The affine pointer reads of a straddle record

A straddle record stores, for each digit of its cycle pointer and of its RAM base pointer, one
indicator cell per nonzero digit value; the value zero sets no cell. Both pointer layouts are
affine: the verifier recovers the indicator of zero as one plus the stored indicators of the digit.
So any function $f$ of one digit is an affine read of the stored cells: the weight
$f(v) + f(0)$ on the cell of value $v$ and the public constant $f(0)$.

The port reads of a straddle family are such reads:

* the equality weight of a digit at a slice of a point, for the cycle reads at $r_3$, $r_4$,
  $r_5$, the base direct read at $a_{\mathrm{ram}}$ and the mirrored reads at $1 + r_3$ and
  $1 + a_{\mathrm{ram}}$;
* one factor per base digit of each carry path of $\mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$, where
  $\ell < 2$ is the word of the two-word port;
* the top cell of each base digit, whose product over the digits is the carry out of $A + 1$;
* the lift of the aligned byte address $8A$ at the word bit point;
* the stored indicators of each digit, which the unused-pointer read $G$ weights by $\beta''$;
* the lift of each 64-bit lane of the increment $\Delta$ of a store.

## Main definitions

* `StraddlePointer.AffineRead`, `StraddlePointer.AffineRead.apply`: an affine read of a
  pointer's indicator cells and its value on a record.
* `StraddlePointer.digitRead`: the affine read of a function of one digit.
* `StraddlePointer.equalityRead`, `StraddlePointer.headFactorRead`,
  `StraddlePointer.carryTopRead`, `StraddlePointer.byteAddressRead`,
  `StraddlePointer.paddingRead`: the port reads of a straddle pointer.
* `StraddlePointer.deltaWordWeight`, `StraddlePointer.deltaWordRead`: the lift of one lane of a
  store's increment.

## Implementation notes

A read gives a weight to each pair of a digit and a nonzero value; `AffineRead.apply` sums the
weights of the set cells, whose values are those of `straddleDigit`. Rust's head reads evaluate
the multilinear extension in the lane coordinate; here the head factor and the word lift take a
Boolean lane, as the per-lane tables of a lane field do.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open scoped BigOperators
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (eqAt slice)

namespace StraddlePointer

/-- **The value of indicator `h` of block `logBlock`** of a digit of width `width`: blocks are
packed widest first, so block $\ell$ holds the values $2^k - 2^{\ell+1} + h + 1$ for $h < 2^\ell$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs::straddle_family`
(lines 37-70) -/
def indicatorValue (width logBlock h : ℕ) : ℕ := 2 ^ width - 2 ^ (logBlock + 1) + h + 1

/-- **An affine read of a pointer's indicator cells**: a weight for each digit and nonzero value,
and the public constant the verifier adds to the reported value.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead` (lines 30-35) -/
structure AffineRead where
  /-- The weight of the cell of value `value` of digit `digit`. -/
  weight : (digit value : ℕ) → F128
  /-- The public constant. -/
  constant : F128

/-- The weighted sum of the set cells of one digit of width `width`: the cells hold the values
`indicatorValue width logBlock h`. -/
def digitCellSum (bit : StraddleSegment → ℕ → ℕ → Bool) (block : ℕ → ℕ → StraddleSegment)
    (digit width : ℕ) (weight : ℕ → F128) : F128 :=
  ∑ logBlock ∈ Finset.range width, ∑ h ∈ Finset.range (2 ^ logBlock),
    if bit (block digit logBlock) logBlock h then weight (indicatorValue width logBlock h) else 0

/-- **The value of an affine read on a record**: the constant plus the weights of the set cells of
every digit, with the digit widths `widths`. `bit segment w x` is local cell `x` of a segment of
$2^w$ cells per record, as in `straddleDigit`. -/
def AffineRead.apply (read : AffineRead) (bit : StraddleSegment → ℕ → ℕ → Bool)
    (block : ℕ → ℕ → StraddleSegment) (widths : List ℕ) : F128 :=
  read.constant + ∑ digit ∈ Finset.range widths.length,
    digitCellSum bit block digit (widths.getD digit 0) (read.weight digit)

/-- **The affine read of a function `coefficient` of digit `digit`**: eliminating the indicator of
zero adds `coefficient 0` to the weight of each stored value of the digit and leaves it as the
public constant. Rust's straddle pointers are affine, so their first stored value is one.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit` (lines 54-76),
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:25-27` -/
def digitRead (digit : ℕ) (coefficient : ℕ → F128) : AffineRead where
  weight d value := if d = digit then coefficient value + coefficient 0 else 0
  constant := coefficient 0

/-- The first bit of digit `digit`: the sum of the widths below it. -/
def digitStart (widths : List ℕ) (digit : ℕ) : ℕ := (widths.take digit).sum

/-- The coordinates of `point` that digit `digit` reads, low first, zero past the end of the point.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerChunk::point`
(lines 9-16) -/
def digitPoint {n : ℕ} (point : Fin n → F128) (widths : List ℕ) (digit : ℕ) :
    Fin (widths.getD digit 0) → F128 :=
  slice point (digitStart widths digit) (widths.getD digit 0)

/-- The mirrored point $1 + u$, coordinate by coordinate.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirrored_point` (lines 326-328) -/
def mirroredPoint {n : ℕ} (point : Fin n → F128) : Fin n → F128 := fun i => 1 + point i

/-- **The equality read of a digit**: the digit's equality weight at its slice of `point`. This is
the cycle read of a straddle record at $r_3$, $r_4$ or $r_5$, the base direct read at
$a_{\mathrm{ram}}$ and, at `mirroredPoint`, the mirrored reads of the certificates.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:257-276`
(`PointerFactorPlan::bind_with_tables`) -/
def equalityRead {n : ℕ} (point : Fin n → F128) (widths : List ℕ) (digit : ℕ) : AffineRead :=
  digitRead digit fun value => eqAt (digitPoint point widths digit) value

/-! ## The head factors of the two-word port -/

/-- The carry into digit `chunk` on the path whose carry stops in digit `term`: the low digit
starts with carry zero, and each digit below `term` passes a carry on.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::visit_products`
(lines 348-379) -/
def headIncoming (term chunk : ℕ) : ℕ := if 0 < chunk ∧ chunk ≤ term then 1 else 0

/-- The carry out of digit `chunk` on the path whose carry stops in digit `term`. -/
def headOutgoing (term chunk : ℕ) : ℕ := if chunk < term then 1 else 0

/-- **The shift that digit `chunk` adds**: its incoming carry and, for the low digit, the word
`lane` of the port. The straddle port has two words, so its lane cube has one coordinate and only
the low digit, whose bits start below it, reads the lane.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::new`
(lines 95-127), `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:583-585`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs:38-49` -/
def headShift (term chunk : ℕ) (lane : Fin 2) : ℕ :=
  headIncoming term chunk + if chunk = 0 then lane.val else 0

/-- **Factor `chunk` of carry path `term` of the head read**
$\mathrm{eq}(a_{\mathrm{ram}}, A + \ell)$ at word `lane`: the coefficient of digit value $v$ is
the equality weight at the digit's slice of `address` of the low digit of $v + s$, when the carry
out of $v + s$ is the path's, and zero otherwise, for the shift $s$ of `headShift`.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::shifted_index` (lines 26-34),
`PointerFactorPlan::bind_with_tables` (lines 149-310),
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:108` -/
def headFactorRead {n : ℕ} (address : Fin n → F128) (widths : List ℕ) (term chunk : ℕ)
    (lane : Fin 2) : AffineRead :=
  digitRead chunk fun value =>
    if (value + headShift term chunk lane) / 2 ^ widths.getD chunk 0 = headOutgoing term chunk
    then eqAt (digitPoint address widths chunk) (value + headShift term chunk lane) else 0

/-! ## The carry, the byte address and the padding -/

/-- **The top cell of base digit `chunk`**: weight one on the cell of value $2^k - 1$ and constant
zero. Each of the two words of the straddle port bounds $A + 1$; adding one generates a carry
from the low digit exactly at its top value and every higher digit propagates it there, so the
product of these reads over the digits is the carry out of $A + 1$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:104-107`,
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::new` (lines 69-95),
`ScalarPlan::bind` (lines 112-142), `ScalarPlan::carry_factors` (lines 208-219) -/
def carryTopRead (widths : List ℕ) (chunk : ℕ) : AffineRead where
  weight d value := if d = chunk ∧ value + 1 = 2 ^ widths.getD chunk 0 then 1 else 0
  constant := 0

/-- **The lift of the aligned byte address $8A$** at the word bit point `bitPoint`: the sum over the
base digits of the lift of the digit's value shifted to its bits of $8A$. A straddle family reads
RAM from byte address zero, so no digit adds a constant and no carry crosses a digit.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind`
(lines 137-143), `crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::bind`
(lines 143-170), `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:522-529` -/
def byteAddressRead (bitPoint : Fin 6 → F128) (widths : List ℕ) : AffineRead where
  weight d value := lift (BitVec.ofNat 64 (2 ^ (3 + digitStart widths d) * value)) bitPoint
  constant := 0

/-- **The unused-pointer read on the columns `holds` accepts**: the weight $\beta''_d$ of digit `d`
on each of its stored cells that `holds` accepts, and constant zero. On an affine layout
$\beta''(1 + e(0))$ is $\beta''$ times the sum of the stored indicators, in characteristic two.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` (lines 124-159),
`crates/binary-jolt-verifier/src/stages/link/pointer/port.rs::MirrorCertificate::padding_piece`
(lines 95-108) -/
def paddingRead (beta : ℕ → F128) (holds : ℕ → ℕ → Bool) : AffineRead where
  weight d value := if holds d value then beta d else 0
  constant := 0

/-! ## The word of a store -/

/-- **The weight of increment cell `x` in the lift of lane `lane`**: cell $64\ell + z$ holds bit
$z$ of lane $\ell$ of $\Delta$, and the lift weights bit $z$ by $\mathrm{eq}(p, z)$.
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment` (lines 13-21),
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:46-53` -/
def deltaWordWeight (bitPoint : Fin 6 → F128) (lane : Fin 2) (x : ℕ) : F128 :=
  if x / 64 = lane.val then eqAt bitPoint (x % 64) else 0

/-- **The word read of a store** at lane `lane`: the weighted sum of the set increment cells, of
$2^7$ cells per record.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs:20-27` -/
def deltaWordRead (bit : StraddleSegment → ℕ → ℕ → Bool) (bitPoint : Fin 6 → F128)
    (lane : Fin 2) : F128 :=
  ∑ x ∈ Finset.range 128, if bit .delta 7 x then deltaWordWeight bitPoint lane x else 0

end StraddlePointer

end BinaryJoltQed.Piop.Stages
