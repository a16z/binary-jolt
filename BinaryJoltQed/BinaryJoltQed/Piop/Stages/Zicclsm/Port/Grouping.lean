import BinaryJoltQed.Piop.Stages.Ports.SentFields
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Geometry

/-!
# The sent fields of the Zicclsm port geometry

The prover does not send one endpoint value per logical read: Rust puts two reads of one pointer
digit in one sent field when `Linear::alias_index` gives them the same class, and each read keeps
its own public constant
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:551-572`). The classes are a
carry at a singleton or full support, and every plain read of the one stored column of an affine
one-bit digit (`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`).

For the Zicclsm straddle families this leaves one merge. Each base digit has at least two bits
($\log K_{\mathrm{ram}} \ge 5$) and one carry, so no base read shares a field. A cycle digit is
one bit wide only when $\log T = 1$; its read at $r_4$, at $r_5$ and at $r_3$ are plain reads of
its one column, and Rust sends them in one field, the read at $r_4$, which it lists first
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`). The merge is sound
for the tables: an equality read $f$ of a one-bit affine digit has linear part
$(f(1) + f(0))\,e_1 = e_1$, since $\mathrm{eq}(r, 0) + \mathrm{eq}(r, 1) = 1$ in characteristic
two, so the merged reads differ by their constants alone.

## Main definitions

* `zicclsmSendField`: the field whose sent value carries a logical read.
* `zicclsmGrouping`: the `Grouping` of the Zicclsm port geometry, Rust's sent fields.

## Main statements

* `zicclsmSendField_eq_self`: with $\log T \ge 2$ every logical read is sent in its own field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort ZicclsmField

/-- **No digit of a pointer of at least two bits is one bit wide**: there are
$\lceil n/4 \rceil \le n/2$ digits, so each has at least two bits; past the last digit the width
is zero. -/
theorem straddleDigitWidths_getD_ne_one {bits : ℕ} (hbits : 2 ≤ bits) (digit : ℕ) :
    (straddleDigitWidths bits).getD digit 0 ≠ 1 := by
  have hlen : (straddleDigitWidths bits).length = (bits + 3) / 4 := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
  by_cases hd : digit < (straddleDigitWidths bits).length
  · rw [hlen] at hd
    have htwo : 2 ≤ bits / ((bits + 3) / 4) :=
      (Nat.le_div_iff_mul_le (by omega)).mpr (by omega)
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.getD_eq_getElem?_getD,
      List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.getD_some]
    omega
  · rw [List.getD_eq_default _ _ (by omega)]
    omega

variable (adm : ZicclsmAdmitted)

/-- The read-point read of cycle digit `i` when the digit is one bit wide, and `f` otherwise. -/
def zicclsmCycleAlias (i : Fin (zicclsmCycleDigits adm)) (f : ZicclsmPortField adm) :
    ZicclsmPortField adm :=
  if (zicclsmCycleWidths adm).getD i.val 0 = 1 then cycleRead i else f

/-- **The field whose sent value carries a logical read**: the reads of a one-bit cycle digit at
$r_5$, at $r_3$ and at the mirrored point are sent in the field of its read at $r_4$, Rust's
alias class zero of an affine one-bit digit; every other read is sent in its own field
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`). -/
def zicclsmSendField : ZicclsmPortField adm → ZicclsmPortField adm
  | cycleValue i => zicclsmCycleAlias adm i (cycleValue i)
  | cycleLink i => zicclsmCycleAlias adm i (cycleLink i)
  | cycleMirror i => zicclsmCycleAlias adm i (cycleMirror i)
  | f => f

variable {adm}

/-- A sent field is sent in itself. -/
theorem zicclsmSendField_idem (f : ZicclsmPortField adm) :
    zicclsmSendField adm (zicclsmSendField adm f) = zicclsmSendField adm f := by
  cases f
  case cycleValue i | cycleLink i | cycleMirror i =>
    dsimp only [zicclsmSendField]
    by_cases h : (zicclsmCycleWidths adm).getD i.val 0 = 1 <;>
      simp only [zicclsmCycleAlias, h, ↓reduceIte]
  all_goals rfl

/-- A read and its sent field have one scope: the merged cycle reads are read on the records. -/
theorem onLane_zicclsmSendField (f : ZicclsmPortField adm) :
    (zicclsmSendField adm f).onLane = f.onLane := by
  cases f <;> simp only [zicclsmSendField, zicclsmCycleAlias] <;> split <;> rfl

variable (adm)

/-- **The sent fields of the Zicclsm port geometry**: the fields that are their own sent field,
with each logical read sent in `zicclsmSendField` of it, which is the first functional of its
class. Its terminal is the sent value plus the read's own constant
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:551-572`). -/
def zicclsmGrouping : Grouping (zicclsmGeometry adm) where
  Sent _ := {f : ZicclsmPortField adm // zicclsmSendField adm f = f}
  send _ f := ⟨zicclsmSendField adm f, zicclsmSendField_idem f⟩
  first _ φ := φ.1
  send_first _ φ := Subtype.ext φ.2
  lane_first _ f := onLane_zicclsmSendField f

variable {adm}

/-- **With $\log T \ge 2$ every logical read is its own sent field**: no cycle digit is one bit
wide, and the base digits never are, so `zicclsmGrouping` sends what `Geometry.model` sends. -/
theorem zicclsmSendField_eq_self (hT : 2 ≤ adm.layout.logT) (f : ZicclsmPortField adm) :
    zicclsmSendField adm f = f := by
  cases f <;> simp only [zicclsmSendField, zicclsmCycleAlias,
    straddleDigitWidths_getD_ne_one hT, ↓reduceIte]

end BinaryJoltQed.Piop.Stages
