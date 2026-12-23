import BinaryJoltQed.Piop.Bigint.Proofs.DecodedRecords
import BinaryJoltQed.Piop.Bigint.Proofs.PhaseDraws

/-!
# The Xbigint membership certificates for the decoded pointers

`Proofs/PhaseDraws.lean` gives the two membership certificates in Rust's draw shape. The
registration certificate takes the premise that every live record points inside the trace. This
file states both certificates for the classes whose pointers are decoded from the commitment.
There the premise holds for any committed pointer (`RegisteredClass.decodedRecords_valid`).

The only premise left is that every class reads a trace of the same length.

The certificates need no one-hot premise. The one-hot pointer matters when the trace side of a
membership sum is read through the committed indicators. `RecordReduction.push_decodedTable`
gives that step, from the state the pointer certificate yields.

## Main definitions

* `decodedClasses`: the registered classes with their decoded records.

## Main statements

* `decodedRegistrationPoints_checked`: the registration certificate, with no `hValid`.
* `decodedGatherCoefficients_checked`: the gather coefficient certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Bigint

open Interactive Interaction OracleComp Verifier.Transcript
open scoped ENNReal
open VirtualOperands (Weight)
open Router.Slots (Checked Errors)

variable {O : OracleBundle} {n : ℕ}

/-- **The registered classes with their decoded records**: class $j$ has the records of
`registered j`, with record reduction `reductions j` and the pointer decoded from `data`.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:348` (`RegisteredBigint::register`) -/
def decodedClasses (registered : Fin n → RegisteredClass) (reductions : Fin n → RecordReduction O)
    (data : O.Data) : Fin n → ClassRecords O :=
  fun j => (registered j).decodedRecords (reductions j) data

/-- **Every live record of every decoded class points inside the trace.**

Why the premise: `sameTrace` says every class reads a trace of $2^{\log T}$ cycles. -/
theorem decodedClasses_valid (logT : ℕ) (registered : Fin n → RegisteredClass)
    (reductions : Fin n → RecordReduction O) (sameTrace : ∀ j, (reductions j).logT = logT)
    (data : O.Data) (j : Fin n) :
    ∀ record < (decodedClasses registered reductions data j).reduction.live,
      (decodedClasses registered reductions data j).pointer record < 2 ^ logT := by
  rw [← sameTrace j]
  exact (registered j).decodedRecords_valid (reductions j) data

/-- **The registration phase is checked, for the decoded pointers.** The verifier draws the
registration vector, then runs the rest `k`. Suppose each continuation is checked from "every
class's sums close at its point". Then the whole is checked from "every class's membership
holds". The error is $\max_j m_j/q$.

How to read it: this is `registrationPoints_checked` for `decodedClasses`. Its premise that
pointers lie inside the trace is discharged.

Why the premise: `sameTrace` says every class reads a trace of $2^{\log T}$ cycles.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
theorem decodedRegistrationPoints_checked (logT : ℕ) (registered : Fin n → RegisteredClass)
    (reductions : Fin n → RecordReduction O) (sameTrace : ∀ j, (reductions j).logT = logT)
    (advice imm : Weight F128) (data : O.Data)
    {M : OracleBundle} {A : Type} {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail]
    {k : (Fin (pointCoordinates (decodedClasses registered reductions data)) → F128) →
      Choreo .oracle (.base O) M Unit Unit A tail}
    {post : A → M.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge
      (Fin (pointCoordinates (decodedClasses registered reductions data)) → F128) tail)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ =
      (maxPointLength (decodedClasses registered reductions data) : ℝ≥0∞) / Fintype.card F128)
    (children : ∀ v, Checked (k v) data
      (∀ j, (decodedClasses registered reductions data j).SumsClose logT advice imm
        (splitPoints (decodedClasses registered reductions data) v j)) post
      (errChild oracleRoles err v)) :
    Checked (.challenge _ k) data
      (∀ j, (decodedClasses registered reductions data j).MembershipHolds advice imm) post err :=
  registrationPoints_checked logT _ advice imm
    (decodedClasses_valid logT registered reductions sameTrace data) price children

/-- **The gather coefficients are checked, for the decoded pointers.** The verifier draws Rust's
coefficient vector, then runs the rest `k`. Suppose each continuation is checked from "the
router's sum closes". Then the whole is checked from "every class's membership sums close". The
error is $1/q$.

How to read it: this is `gatherCoefficients_checked` for `decodedClasses`. It has no pointer
premise.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:371` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:388` (`RegisteredBigint::register`) -/
theorem decodedGatherCoefficients_checked (logT : ℕ) (registered : Fin n → RegisteredClass)
    (reductions : Fin n → RecordReduction O) (data : O.Data)
    (taus : ∀ j, Fin (decodedClasses registered reductions data j).reduction.logRecords → F128)
    (advice imm : O.Data → Weight F128) {endpoints : ℕ} (other : (Fin endpoints → F128) → F128)
    {M : OracleBundle} {A : Type} {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail]
    {k : (Fin (endpoints + 2 * n) → F128) → Choreo .oracle (.base O) M Unit Unit A tail}
    {post : A → M.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge (Fin (endpoints + 2 * n) → F128) tail)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (children : ∀ v, Checked (k v) data
      (MembershipGathersClose logT (decodedClasses registered reductions data) taus advice imm
        data (other (splitGammas endpoints n v).1) (splitGammas endpoints n v).2) post
      (errChild oracleRoles err v)) :
    Checked (.challenge _ k) data
      (∀ j, (decodedClasses registered reductions data j).SumsClose logT (advice data)
        (imm data) (taus j)) post err :=
  gatherCoefficients_checked logT _ taus advice imm data other price children

end BinaryJoltQed.Piop.Bigint
