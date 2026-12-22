import BinaryJoltQed.Piop.Bigint.Defs.Terminal
import BinaryJoltQed.Piop.Bigint.Proofs.Records
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Record
import BinaryJoltQed.Spec.Full.Proofs.Registration
import BinaryJoltQed.Piop.Bigint.Proofs.Class

/-!
# The terminal claim of an Xbigint record member

On the honest opened values the mirror constant cancels. The terminal claim is then the
weighted digit product plus the equality weight times the folded residual
(`terminalClaim_ofReads`). Rust's membership weight is the extension of the record weights
(`membershipWeight_eq`). So the terminal is the member's summand at the final point
(`terminal_eq_eval_summand`), as the hosted Sum-check needs.

## Main statements

* `RecordReduction.terminalClaim_ofReads`: the mirror constant cancels on honest reads.
* `RecordReduction.membershipWeight_eq`: Rust's weight formula is the extension of the weights.
* `RecordReduction.terminal_eq_eval_summand`: the terminal is the summand at the final point.
* `RecordReduction.readsHold_honestValues`: the honest prover's values satisfy the claims.
* `RecordReduction.recordRelation_of_encode`: records from Rust's encoder satisfy the record
  relation.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Bigint.RecordReduction

open MvPolynomial Interactive Verifier.Transcript
open Integer (cubeWeight multilinearAt)
open Integer.Bridge (tableExtension liveMass liveMask eval_tableExtension eval_liveMask
  eval_equality_table liveMass_eq_sum)

variable {O : OracleBundle} (R : RecordReduction O)

/-- **On honest reads the mirror constant cancels**: the terminal claim is the weighted digit
product plus the equality weight times the folded residual, since $c + c = 0$.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs:53` (`bigint_terminal`) -/
theorem terminalClaim_ofReads (data : O.Data) (cycle : Fin R.logT → F128)
    (draws : Fin R.mirrorCount → F128) (point : Fin R.logRecords → F128)
    (values : Fin R.outputCount → F128) (weight equality : F128)
    (hReads : R.ReadsHold data cycle draws point values) :
    R.terminalClaim values weight equality (R.mirrorConstant cycle draws) =
      R.digitProduct values weight + equality * R.foldedResidual data cycle draws point := by
  rw [terminalClaim, hReads.2, honestCombined, add_comm (R.foldedResidual data cycle draws point),
    ← add_assoc, CharTwo.add_self_eq_zero, zero_add]

/-- The live records' sum over the cube with a mask. -/
private theorem sum_range_eq_sum_fin (f : ℕ → F128) :
    ∑ record ∈ Finset.range R.live, f record =
      ∑ record : Fin (2 ^ R.logRecords), if record.val < R.live then f record else 0 := by
  have h : R.live ≤ 2 ^ R.logRecords := R.live_le.trans (Full.le_two_pow_clog2 _)
  rw [Fin.sum_univ_eq_sum_range (fun i => if i < R.live then f i else 0), ← Finset.sum_filter]
  congr 1
  ext i
  simp only [Finset.mem_range, Finset.mem_filter]
  omega

/-- **Rust's membership weight is the extension of the record weights** at $\rho$: the coverage
coefficient on the live mass, plus each tensor's weighted live mass.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs:59` (`bigint_terminal`) -/
theorem membershipWeight_eq (draws : ClassDraws R)
    (membership : List (MembershipTensor R.logRecords)) (point : Fin R.logRecords → F128) :
    R.membershipWeight draws membership point =
      multilinearAt point (R.weightTable draws membership) := by
  induction membership with
  | nil =>
    simp only [membershipWeight, weightTable, List.map_nil, List.sum_nil, add_zero, multilinearAt,
      liveMass, R.sum_range_eq_sum_fin, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by split_ifs <;> ring
  | cons t rest ih =>
    have hSplit : R.weightTable draws (t :: rest) = fun record =>
        R.weightTable draws rest record +
          if record.val < R.live then t.scalar * cubeWeight t.point record else 0 := by
      funext record
      simp only [weightTable, List.map_cons, List.sum_cons]
      split_ifs <;> ring
    rw [hSplit]
    simp only [membershipWeight, List.map_cons, List.sum_cons] at ih ⊢
    simp only [multilinearAt, mul_add, Finset.sum_add_distrib] at ih ⊢
    rw [← ih, weightedPrefixMass, R.sum_range_eq_sum_fin, Finset.mul_sum]
    have hTensor : ∑ record : Fin (2 ^ R.logRecords),
        cubeWeight point record * (if record.val < R.live then t.scalar * cubeWeight t.point record
          else 0) =
        ∑ record : Fin (2 ^ R.logRecords), t.scalar *
          (if record.val < R.live then cubeWeight t.point record * cubeWeight point record
            else 0) :=
      Finset.sum_congr rfl fun _ _ => by split_ifs <;> ring
    rw [hTensor]
    ring

/-- The substituted residual evaluates to the folded residual. -/
private theorem eval_residual (data : O.Data) (cycle : Fin R.logT → F128)
    (draws : Fin R.mirrorCount → F128) (point : Fin R.logRecords → F128) :
    eval point (aeval
        (fun read : Option (Fin R.certificateReadCount) => read.elim
          (liveMask R.logRecords R.live)
          fun k => tableExtension (R.readTable data cycle draws k))
        (R.residual cycle draws)) = R.foldedResidual data cycle draws point := by
  rw [aeval_eq_bind₁, foldedResidual]
  rw [MvPolynomial.eval, MvPolynomial.eval, eval₂Hom_bind₁]
  refine congrArg (fun g => eval₂Hom (RingHom.id F128) g (R.residual cycle draws))
    (funext fun read => ?_)
  cases read with
  | none => exact eval_liveMask point R.live
  | some k => exact eval_tableExtension point _

/-- **The terminal is the member's summand at the final point**, given honest opened values.

How to read it: `ReadsHold` says the opened values are the honest folded reads. Then the
expected final claim that Rust computes equals the summand's value at $\rho$.

Why the premise: the terminal reads the opened values, while the summand reads the committed
tables. `ReadsHold` ties the two.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs:325`
(`BigintRecordCheck::expected_final_claim`) -/
theorem terminal_eq_eval_summand (data : O.Data) (cycle : Fin R.logT → F128)
    (draws : ClassDraws R) (membership : List (MembershipTensor R.logRecords))
    (point : Fin R.logRecords → F128) (values : Fin R.outputCount → F128)
    (hReads : R.ReadsHold data cycle draws.mirror point values) :
    R.terminal cycle draws membership point values =
      eval point (R.summand cycle draws membership data) := by
  rw [terminal, R.terminalClaim_ofReads data cycle draws.mirror point values _ _ hReads, summand]
  have hEq : multilinearAt point (fun record : Fin (2 ^ R.logRecords) =>
      cubeWeight draws.tau (record : ℕ)) = Integer.Records.pointEq draws.tau point :=
    (eval_tableExtension point _).symm.trans (eval_equality_table draws.tau point)
  simp only [map_add, map_mul, map_prod, eval_tableExtension, R.eval_residual, digitProduct,
    R.membershipWeight_eq, hReads.1, honestDigit, hEq]

/-- **The honest prover's values hold**: they are the honest folded reads, so the verifier's
claims on them hold too.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs:76` (`bigint_outputs`) -/
theorem readsHold_honestValues (data : O.Data) (cycle : Fin R.logT → F128)
    (draws : Fin R.mirrorCount → F128) (point : Fin R.logRecords → F128) :
    R.ReadsHold data cycle draws point (R.honestValues data cycle draws point) ∧
      R.ReadClaimsHold data cycle draws point (R.honestValues data cycle draws point) := by
  have h : R.ReadsHold data cycle draws point (R.honestValues data cycle draws point) := by
    refine ⟨fun index => ?_, ?_⟩
    · simp only [openedDigit, honestValues, Fin.lastCases_castSucc]
    · simp only [openedCombined, honestValues, Fin.lastCases_last]
  exact ⟨h, (R.readClaimsHold_iff data cycle draws point _).mpr h⟩

/-- **Records from Rust's encoder satisfy the record relation**: each live record that the
encoder writes fits its widths and satisfies the class's equations.

Why the premise: `hEncode` says each live record is the encoder's output on its operands.
`crates/binary-jolt-arith/src/integer/bigint.rs::BigintClass::encode` -/
theorem recordRelation_of_encode (call : Ext.Bigint.Call)
    (records : Fin (2 ^ R.logRecords) → RecordValues)
    (operands : Fin (2 ^ R.logRecords) → ℕ × ℕ)
    (hEncode : ∀ record : Fin (2 ^ R.logRecords), record.val < R.live →
      encode call (operands record).1 (operands record).2 = some (records record)) :
    R.RecordRelation call records :=
  fun record hLive =>
    ⟨encode_fits call (hEncode record hLive), encode_equationsHold call (hEncode record hLive)⟩

end BinaryJoltQed.Piop.Bigint.RecordReduction
