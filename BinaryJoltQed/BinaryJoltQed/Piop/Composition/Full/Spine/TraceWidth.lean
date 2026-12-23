import BinaryJoltQed.Piop.Composition.Full.Spine.Exports
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Table

/-!
# The full shape's trace width against a committed table's column counts

`traceWidth s` is the width of the column claims that the host reads after `router.cycles`:
256 columns per committed sheet of the shape's placement. A committed table has two column
counts: its trace columns and its committed columns. This file says when each count equals
`traceWidth s`.

The answer: the committed count equals it exactly when the table's committed sheets are the
placement's. The trace count equals it exactly when the table's trace sheets are the
placement's committed sheets. So a table that grows, with fewer trace sheets than committed
sheets, has fewer trace columns than `traceWidth s`.

## Main statements

* `traceWidth_eq_committedColumns_iff`: the committed count equals the trace width.
* `traceWidth_eq_traceColumns_iff`: the trace count equals the trace width.
* `traceColumns_lt_traceWidth`: a growing table has fewer trace columns.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Spec.Full.Epoch1 (Shape)

/-- `256 * 2 ^ a = 256 * 2 ^ b` exactly when `a = b`. -/
private theorem sheetColumns_eq_iff (a b : ℕ) : 256 * 2 ^ a = 256 * 2 ^ b ↔ a = b := by
  constructor
  · intro h
    exact Nat.pow_right_injective (le_refl 2) (Nat.eq_of_mul_eq_mul_left (by norm_num) h)
  · rintro rfl
    rfl

/-- **The committed columns of a table are the trace width** exactly when the table's committed
sheet exponent is the shape's placement exponent.

How to read it: `view.committedColumns` is $256 \cdot 2^{\log P_C}$, and `traceWidth s` is
$256 \cdot 2^{\text{logSheets}}$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:207`
(`FamilyMember::committed_columns`) -/
theorem traceWidth_eq_committedColumns_iff (s : Shape) {admitted : Verifier.Admitted}
    {O : OracleBundle} (view : Reduce.Cycles.TableView admitted O) :
    view.committedColumns = traceWidth s ↔
      view.logCommittedSheets = s.core.placement.logSheets :=
  sheetColumns_eq_iff _ _

/-- **The trace columns of a table are the trace width** exactly when the table's trace sheet
exponent is the shape's placement exponent.

Why this matters: the trace columns are the length of the column vector that the final cycle
reduction reads. The trace width is the width of the host's column claims.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:212`
(`FamilyMember::trace_columns`) -/
theorem traceWidth_eq_traceColumns_iff (s : Shape) {admitted : Verifier.Admitted}
    {O : OracleBundle} (view : Reduce.Cycles.TableView admitted O) :
    view.traceColumns = traceWidth s ↔ view.logTraceSheets = s.core.placement.logSheets :=
  sheetColumns_eq_iff _ _

/-- **A growing table has fewer trace columns than the trace width.** Suppose the table's
committed sheets are the placement's and its trace sheets are fewer. Then its trace columns are
strictly fewer than `traceWidth s`.

Why each premise is there: `hCommitted` fixes the committed sheets to the shape's. `hGrows`
says the table grows, which Rust's `grows` tests.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:217`
(`FamilyMember::grows`) -/
theorem traceColumns_lt_traceWidth (s : Shape) {admitted : Verifier.Admitted}
    {O : OracleBundle} (view : Reduce.Cycles.TableView admitted O)
    (hCommitted : view.logCommittedSheets = s.core.placement.logSheets)
    (hGrows : view.logTraceSheets < view.logCommittedSheets) :
    view.traceColumns < traceWidth s := by
  have h := Nat.pow_lt_pow_right (by norm_num : 1 < 2) (hCommitted ▸ hGrows)
  show 256 * 2 ^ view.logTraceSheets < 256 * 2 ^ s.core.placement.logSheets
  omega

end BinaryJoltQed.Piop.Composition.Full.Spine
