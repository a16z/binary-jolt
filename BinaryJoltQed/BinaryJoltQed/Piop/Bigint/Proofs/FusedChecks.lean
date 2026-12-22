import BinaryJoltQed.Piop.Bigint.Defs.FusedChecks
import BinaryJoltQed.Piop.Bigint.Proofs.Bounds
import BinaryJoltQed.Piop.Bigint.Proofs.Segments

/-!
# Rust's fused path accepts the rectangles of an admitted pointer

`FusedChecks.lean` states where Rust's fused path fails. This module shows that
`RecordPieces::new` accepts the rectangles that `RecordRects::new` builds, once the trace
exponent is admitted. It states the same for the whole fused path as a named proposition.

## Main statements

* `sweepFits_of_pairwise`: falling exponents below the coordinates always fit the sweep.
* `RecordReduction.exponent_lt_logRecords`: with more than one rank span, each span exponent is
  below the record point's length.
* `RecordReduction.piecesAccept_of_recordRects`: `RecordPieces::new` accepts the rectangles.
* `RecordReduction.paddedChecks_of_fusedPath`: a segment's padded table passes its checks.
* `FusedAcceptsWhenAdmitted`: the whole fused path accepts them (stated, not proved).
-/

namespace BinaryJoltQed.Piop.Bigint

open Interactive Verifier.Transcript
open Integer.Records (dyadicRanges dyadicExponents)

open private dyadicExponents_pairwise mem_dyadicExponents dyadicExponents_two_pow
  from BinaryJoltQed.Piop.Bigint.Proofs.Fused

/-- **Falling exponents below the coordinates fit the sweep.**

Why the premises: each span then finds its exponent below the coordinates its wider neighbour
left. -/
theorem sweepFits_of_pairwise {logs : List ℕ} {left : ℕ} (falling : logs.Pairwise (· > ·))
    (below : ∀ log ∈ logs, log < left) : SweepFits left logs := by
  induction logs generalizing left with
  | nil => simp [SweepFits]
  | cons log logs ih =>
    obtain ⟨above, rest⟩ := List.pairwise_cons.mp falling
    simp only [SweepFits]
    exact ⟨below log (List.mem_cons.mpr (Or.inl rfl)), ih rest fun other mem => above other mem⟩

namespace RecordReduction

variable {O : OracleBundle} (R : RecordReduction O)

/-- **With more than one rank span, each span exponent is below the record point's length.**

Why: a set bit $e$ of the capacity $B$ has $2^e \le B \le 2^{\lceil \log_2 B \rceil}$. Equality
forces $B = 2^e$, a capacity with one rank span.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs:52` (`RecordPieces::new`) -/
theorem exponent_lt_logRecords (several : R.spanCount ≠ 1) {e : ℕ}
    (he : e ∈ dyadicExponents R.capacity) : e < R.logRecords := by
  by_contra hc
  have bit := mem_dyadicExponents.mp he
  have low : 2 ^ e ≤ R.capacity := Nat.ge_two_pow_of_testBit bit
  have high : R.capacity ≤ 2 ^ R.logRecords := Full.le_two_pow_clog2 _
  have mono : 2 ^ R.logRecords ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
  have power : R.capacity = 2 ^ e := by omega
  apply several
  simp [spanCount, dyadicRanges, power, dyadicExponents_two_pow]

/-- **`RecordPieces::new` accepts the rectangles that `RecordRects::new` builds.**

Why the premises: `h` and `rectangleCount` are as in `fusedSpans_of_recordRects`. `hT` bounds
the record point, which has at most $\log T$ coordinates. An admitted trace has
$\log T \le 31$, by `logT_le_of_traceAdmitted`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs:35` (`RecordPieces::new`) -/
theorem piecesAccept_of_recordRects {rects : List Full.Rect} {width : ℕ}
    (h : R.pointer.spans = recordRects rects R.capacity width)
    (rectangleCount : rects.length = (recordPieces width R.capacity).length)
    (hT : R.logT ≤ 64) : R.PiecesAccept rects := by
  refine ⟨R.pointer.records_le.trans hT, ?_, fun several => ?_⟩
  · have segments := (R.fusedSpans_of_recordRects h rectangleCount).segments
    rwa [h, recordRects, List.length_zipWith, ← rectangleCount, min_self] at segments
  · exact sweepFits_of_pairwise (dyadicExponents_pairwise _)
      fun _ he => R.exponent_lt_logRecords several he

/-- **On the fused path, a segment's padded table passes its checks.**

Read it as: if the claim's weights reach the segment, then the kept weights lie inside the
claim's weights and the window, and the four sizes fit 32 bits.

Why the premises: `fused` bounds the window by $2^{12}$ entries. `hT` bounds the stored
indicators by $2^{32}$, so every offset below them fits. An admitted trace has $\log T \le 31$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs:89` (`SharedTable::padded`) -/
theorem paddedChecks_of_fusedPath (fused : R.FusedPath) (hT : R.logT ≤ 32)
    {first len segment : ℕ} (head : segment * R.spanCount < R.pointer.spans.length)
    (reach : max first R.pointer.spans[segment * R.spanCount].offset <
      min (min (first + len) R.indicatorCount) (R.pointer.spans[segment * R.spanCount].offset +
        2 ^ R.pointer.spans[segment * R.spanCount].logWidth)) :
    let base := R.pointer.spans[segment * R.spanCount].offset
    let log := R.pointer.spans[segment * R.spanCount].logWidth
    let start := max first base
    let stop := min (min (first + len) R.indicatorCount) (base + 2 ^ log)
    (stop - first ≤ len ∧ start - base + (stop - start) ≤ 2 ^ log) ∧
      (start - first < 2 ^ 32 ∧ stop - start < 2 ^ 32 ∧ start - base < 2 ^ 32 ∧
        2 ^ log < 2 ^ 32) := by
  dsimp only
  have hlog : R.pointer.spans[segment * R.spanCount].logWidth ≤ 12 :=
    fused _ (List.getElem_mem head)
  have hpow : 2 ^ R.pointer.spans[segment * R.spanCount].logWidth ≤ 4096 :=
    (Nat.pow_le_pow_right (by norm_num) hlog).trans (by norm_num)
  have hind : R.indicatorCount < 4294967296 :=
    lt_of_lt_of_le R.indicatorCount_lt
      ((Nat.pow_le_pow_right (by norm_num) hT).trans (by norm_num))
  simp only [show (2 : ℕ) ^ 32 = 4294967296 by norm_num] at *
  generalize 2 ^ R.pointer.spans[segment * R.spanCount].logWidth = size at *
  generalize R.pointer.spans[segment * R.spanCount].offset = base at *
  omega

end RecordReduction

/-- **Rust's fused path accepts the rectangles of an admitted pointer** (stated, not proved).

Read it as: take a pointer whose rectangles `RecordRects::new` built from the allocator's
rectangles `rects` and the stored indicators. Suppose its trace exponent is admitted and Rust
takes the fused path. Then `fused_claims` returns its claims without an error.

Why each premise: `layout`, `rectangleCount` and `rectangleSize` are what `RecordRects::new`
builds and checks. `admitted` is the registration's trace bound, from
`logT_le_of_traceAdmitted`. `fused` is the condition under which Rust takes the fused path.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs:281` (`fused_claims`),
`crates/binary-jolt-arith/src/family/pointer/packed.rs:166` (`RecordRects::new`) -/
def FusedAcceptsWhenAdmitted : Prop :=
  ∀ (O : OracleBundle) (R : RecordReduction O) (rects : List Full.Rect),
    R.pointer.spans = recordRects rects R.capacity R.indicatorCount →
    rects.length = (recordPieces R.indicatorCount R.capacity).length →
    (∀ (k : ℕ) (hk : k < rects.length)
        (hp : k < (recordPieces R.indicatorCount R.capacity).length),
      rects[k].logCells = (recordPieces R.indicatorCount R.capacity)[k].logWidth +
        (recordPieces R.indicatorCount R.capacity)[k].logRecords) →
    R.logT ≤ Full.logTMax → R.FusedPath → R.FusedAccepts rects

end BinaryJoltQed.Piop.Bigint
