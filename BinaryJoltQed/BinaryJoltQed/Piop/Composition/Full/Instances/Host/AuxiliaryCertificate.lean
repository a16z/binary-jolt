import BinaryJoltQed.Piop.Composition.Full.Instances.Host.AuxiliaryStages

/-!
# The certificate of `auxiliary.opening`

`auxiliary.opening` checks every partial that the auxiliary member of `spartan.outer` reported
against the committed payload (`crates/binary-jolt-verifier/src/verifier/openings.rs:116-138`).
At the protocol level the stage queries the payload and draws nothing; its WHIR draws are ledger
rows without a node. So its certificate has no error: a run whose checks pass has every reported
partial equal to the payload's multilinear extension at its point.

## Main statements

* `auxiliaryOpening_checks_iff`: the opening's checks pass exactly when every partial is the
  slot's answer at the claim's high point.
* `auxiliaryOpeningScript_checked`: the certificate of the stage at every error, and so at the
  errors of its ledger rows (`auxiliaryOpeningScript_checked_rows`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interactive.Choreo Interaction
open Ledger.Full (FullShape)
open Spec.Full.Epoch1 (payloadBundle slotPoint slotTable_answer)
open Integer (multilinearAt bitValue)
open Router.Slots (Checked Errors)

/-- **The opening's checks pass exactly when every reported partial is the slot's answer** at
the claim's high point. -/
theorem auxiliaryOpening_checks_iff {highBits : ℕ} (claim : Openings.AuxiliaryClaim highBits)
    (payload : (Openings.auxiliarySlot highBits).bundle.Data) :
    ((Openings.auxiliaryOpening highBits claim).eval payload ⟨⟩).1.all VerifierCheck.holds =
        true ↔
      ∀ low, (Openings.auxiliarySlot highBits).I.answer payload (low, claim.highPoint) =
        claim.partials low := by
  simp only [Openings.auxiliaryOpening, withInputOracles, Choreo.eval,
    VerifierComp.eval_monadBind, VerifierComp.eval_check, VerifierComp.eval_monadPure]
  erw [VerifierComp.eval_ofFn_of_checks_eq_nil _ _ _ (fun _ => rfl)]
  simp only [VerifierComp.eval_query, List.nil_append, List.cons_append,
    List.all_cons, List.all_nil, Bool.and_true]
  exact decide_eq_true_iff

/-- **The certificate of `auxiliary.opening`.** On the post-front data `d`, with a payload of
$2^n$ bits, $7 \le n$, a run whose checks pass has every reported partial $P_b$ equal to the
payload's multilinear extension at `slotPoint (b, u)`, with `u` the claim's high point, that is
$P_b = \sum_z \mathrm{eq}(u, z) A(b + 128 z)$. The stage draws nothing, so the certificate holds
at every error and with every end claim.
`crates/binary-jolt-verifier/src/verifier/openings.rs:116-138` -/
theorem auxiliaryOpeningScript_checked (B : OracleBundle) (n : ℕ) (le : 7 ≤ n)
    (claim : Openings.AuxiliaryClaim (n - 7)) (d : (B.sum (payloadBundle n)).Data)
    {post : Unit → (B.sum (payloadBundle n)).Data → Prop}
    (err : Errors OracleProtocolSpec.done) :
    Checked (auxiliaryOpeningScript B n le claim) d
      (∀ low, claim.partials low =
        multilinearAt (slotPoint (low, claim.highPoint)) fun i => bitValue (d.2 i))
      post err := by
  by_cases holds : ∀ low, claim.partials low =
      multilinearAt (slotPoint (low, claim.highPoint)) fun i => bitValue (d.2 i)
  · exact .of_holds holds
  refine ⟨.done fun _ accept => holds fun low => ?_⟩
  have checks := accept.1
  simp only [auxiliaryOpeningScript, Integer.eval_onHost] at checks
  have all := (auxiliaryOpening_checks_iff claim _).1 (List.all_eq_true.2 checks)
  exact (all low).symm.trans (slotTable_answer le d.2 (low, claim.highPoint))

/-- **The certificate of `auxiliary.opening` at its ledger rows**: the stage's rows have no
node, and the certificate holds at their errors. -/
theorem auxiliaryOpeningScript_checked_rows (full : FullShape) (B : OracleBundle) (n : ℕ)
    (le : 7 ≤ n) (claim : Openings.AuxiliaryClaim (n - 7)) (d : (B.sum (payloadBundle n)).Data)
    {post : Unit → (B.sum (payloadBundle n)).Data → Prop} :
    Checked (auxiliaryOpeningScript B n le claim) d
      (∀ low, claim.partials low =
        multilinearAt (slotPoint (low, claim.highPoint)) fun i => bitValue (d.2 i))
      post (ledgerError (FullShape.auxiliaryRows full) OracleProtocolSpec.done) :=
  auxiliaryOpeningScript_checked B n le claim d _

end BinaryJoltQed.Piop.Composition.Full
