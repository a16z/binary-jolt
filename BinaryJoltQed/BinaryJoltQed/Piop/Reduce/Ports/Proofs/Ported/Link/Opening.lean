import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Link.Opening

/-!
# The sent early outputs are the record columns

The verifier binds each sent early output to the committed cells. This file proves that, when
those checks pass and the opening is sound, the sent outputs are the model's record columns at
the endpoint. That is `EarlyPartition.SentOutputsAreColumns`.

## Main statements

* `outputCheck_holds_iff`: each output's check says that the sent value is the read's value.
  It holds whether or not the output opens a tensor claim.
* `EarlyPartition.sentOutputsAreColumns_of_checks`: the sent outputs are the record columns.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle}

/-- **A sum of weights reads the sum of the reads.** The cell sum is linear in the weight. -/
theorem cellSum_sum {cycles columns : ℕ} (weights : List (Fin cycles → Fin columns → F128))
    (cells : Fin cycles → Fin columns → F128) :
    cellSum weights.sum cells = (weights.map fun weight => cellSum weight cells).sum := by
  induction weights with
  | nil => simp [cellSum]
  | cons weight rest ih =>
    rw [List.sum_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [cellSum, Pi.add_apply, add_mul, Finset.sum_add_distrib]

/-- **Dropping zero weights keeps the sum of the reads**, since a zero weight reads zero. -/
theorem sum_cellSum_keptBlocks {cycles columns : ℕ}
    (blocks : List (Fin cycles → Fin columns → F128)) (cells : Fin cycles → Fin columns → F128) :
    ((keptBlocks blocks).map fun weight => cellSum weight cells).sum =
      (blocks.map fun weight => cellSum weight cells).sum := by
  unfold keptBlocks
  induction blocks with
  | nil => rfl
  | cons weight rest ih =>
    rw [List.filter_cons]
    split
    · simp only [List.map_cons, List.sum_cons, ih]
    · rename_i zero
      have isZero : weight = 0 := by simpa using zero
      rw [ih, List.map_cons, List.sum_cons, isZero]
      simp [cellSum]

/-- **Each output's check says the sent value is the read's value.**

A flag's check opens the claim that its cell is the sent value. A pointer output's check opens
the claim that the kept blocks sum to the sent value plus the constant. With no block kept, it
checks that the sent value plus the constant is zero. In every case the check holds exactly when
the sent value is the read's value on the cells.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:36` (in `link_claims`) -/
theorem outputCheck_holds_iff {cycles columns : ℕ} (read : EarlyOutputRead cycles columns)
    (value : F128) (cells : Fin cycles → Fin columns → F128) :
    (outputCheck read value).Holds cells ↔ value = read.value cells := by
  cases read with
  | flag weight => exact eq_comm
  | pointer blocks constant =>
    have kept := sum_cellSum_keptBlocks blocks cells
    simp only [outputCheck]
    split
    · rename_i none
      rw [none, List.map_nil, List.sum_nil] at kept
      simp only [EarlyOutputCheck.Holds, EarlyOutputRead.value, ← kept, zero_sub]
      exact eq_neg_iff_add_eq_zero.symm
    · simp only [EarlyOutputCheck.Holds, EarlyTensorClaim.Holds, EarlyOutputRead.value,
        cellSum_sum, kept]
      rw [eq_sub_iff_add_eq]
      exact eq_comm

/-- **Each output's check holds** when the checks made at once pass and every opened claim
holds. -/
theorem earlyLinkChecks_hold {cycles columns wire : ℕ}
    (reads : Fin wire → EarlyOutputRead cycles columns) (cells : Fin cycles → Fin columns → F128)
    (sent : List F128) (passed : ConstantChecksPass reads sent)
    (opened : EarlyClaimsHold cells (earlyLinkClaims reads sent)) (o : Fin wire) :
    (outputCheck (reads o) (sent.getD o.val 0)).Holds cells := by
  have listed : outputCheck (reads o) (sent.getD o.val 0) ∈ earlyLinkChecks reads sent :=
    List.mem_ofFn.2 ⟨o, rfl⟩
  cases check : outputCheck (reads o) (sent.getD o.val 0) with
  | opened claim =>
    rw [check] at listed
    exact opened claim (List.mem_filterMap.2 ⟨_, listed, rfl⟩)
  | constant target =>
    rw [check] at listed
    exact passed.2 target listed

/-- **The sent early outputs are the record columns at the endpoint.**

Read the premises as follows. `passed`: the checks Rust makes at once pass, so the sent vector
has the right length and every unopened output is minus its constant. `opened`: every opened
tensor claim is true of the committed cells; the cycle reduction proves this. `columnsAreReads`:
the model's record columns are what the reads compute from those cells.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:391` (`finish_link`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:14` (`link_claims`) -/
theorem EarlyPartition.sentOutputsAreColumns_of_checks {cycles columns : ℕ}
    (P : EarlyPartition O) (data : O.Data) (point : Fin P.recordBits → F128)
    (reads : Fin P.wire → EarlyOutputRead cycles columns)
    (cells : Fin cycles → Fin columns → F128) (sent : List F128)
    (passed : ConstantChecksPass reads sent)
    (opened : EarlyClaimsHold cells (earlyLinkClaims reads sent))
    (columnsAreReads : P.ColumnsAreReads data point reads cells) :
    P.SentOutputsAreColumns data point sent := by
  unfold EarlyPartition.SentOutputsAreColumns
  apply List.ext_getElem (by rw [List.length_ofFn, passed.1])
  intro i inSent inColumns
  have bound : i < P.wire := passed.1 ▸ inSent
  have holds := (outputCheck_holds_iff _ _ _).1
    (earlyLinkChecks_hold reads cells sent passed opened ⟨i, bound⟩)
  rw [List.getElem_ofFn, columnsAreReads]
  simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem inSent] using holds

end BinaryJoltQed.Piop.Reduce.Ports.Ported
