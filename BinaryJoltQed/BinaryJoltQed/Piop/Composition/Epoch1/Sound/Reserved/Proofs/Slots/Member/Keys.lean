import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Slots.Member.Correction
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Slots.Member.Cycle
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Slots.Member.Load
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Crossing.Proofs.Slots.Corrected

/-!
# Testing the crossing keys before interpreting the RAM read

The corrected batch has the same verifier as the actual cycle batch.
Only the semantic opening equation for the native memory member changes.
The key vector is priced at the reserved link draw.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction.MemberKeys

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open CrossingRegistration CrossingRegistration.IntegerHost Ledger Ledger.Epoch1
open Router.Slots (Checked)
open scoped ENNReal
open Memory.Bytecode.HostComposition (errors)
open CrossingWeight (Separate Combined after_checked after_facts after_error)
open private CrossingObligations.corrected_eval from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Crossing.Proofs.Slots.Corrected
open private MemberCycle.draw_input from
  BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Slots.Member.Cycle
open private CrossingRegistration.checked_contract from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private Integer.Bridge.JoinHost.runWith_sound from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private CycleSource.batch_iff from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison


/-- A sound changed configuration transfers to the original verifier. Only the members and
output claims change, and the verifier reads neither. -/
private theorem transfer_sound {a : Admitted} {o : ConfiguredOracles a} {S : Type}
    {phase : Option LinkPhase} (old : NativeConfiguration a o S phase)
    (other : LinkedStatement S phase → Fin old.batch.count → CycleMember a o.bundle)
    (claims : Set (old.batch.Out × o.bundle.Data)) {input : Set (S × o.bundle.Data)}
    {loss : ℝ≥0∞} :
    let alt : NativeConfiguration a o S phase :=
      {old with batch := {old.batch with member := other, outputClaims := claims}}
    (Choreo.oracleVerifier (configuredProtocol a phase alt none)).rbrSoundness input
      (configuredOutputLanguage alt none)
      (configuredRoundError a.logT loss phase (alt.batch.withHosted a none).count
        (alt.batch.withHosted a none).Opening) →
    (Choreo.oracleVerifier (configuredProtocol a phase old none)).rbrSoundness input
      (configuredOutputLanguage alt none)
      (configuredRoundError a.logT loss phase (old.batch.withHosted a none).count
        (old.batch.withHosted a none).Opening) := by
  intro alt sound
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨s, d⟩ bad => ?_
  refine (HostProofs.soundnessTree sound (x := (s, d)) bad).weaken id ?_
  intro tr accepted
  erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
  have eq : (configuredProtocol a phase alt none s).eval d tr =
      (configuredProtocol a phase old none s).eval d tr :=
    CrossingObligations.corrected_eval old other claims s d tr
  erw [eq]
  exact accepted

/-- The checked batch at one input, read with the output language of a changed configuration.
Stated for any host, so that Lean compares the two batches only as free variables. -/
private theorem batch_checked {a : Admitted} {o : ConfiguredOracles a} (host : JoinHost a o)
    (batch : host.Batch)
    (other : LinkedStatement host.Statement host.phase → Fin batch.batch.count →
      CycleMember a o.bundle)
    (claims : Set (batch.batch.Out × o.bundle.Data)) {input : Set (host.Statement × o.bundle.Data)}
    (loss : ℝ≥0∞) (stmt : host.Statement) (d : o.bundle.Data) :
    let alt : NativeConfiguration a o host.Statement host.phase :=
      {batch.toNativeConfiguration with
        batch := {batch.batch with member := other, outputClaims := claims}}
    (Choreo.oracleVerifier (configuredProtocol a host.phase alt none)).rbrSoundness input
      (configuredOutputLanguage alt none)
      (configuredRoundError a.logT loss host.phase (alt.batch.withHosted a none).count
        (alt.batch.withHosted a none).Opening) →
    Checked (host.runWith batch stmt) d ((stmt, d) ∈ input)
      (fun r e => (r, e) ∈ configuredOutputLanguage alt none) (host.runRoundError loss batch) :=
  fun link => Router.Slots.Checked.of_sound
    (Integer.Bridge.JoinHost.runWith_sound host batch loss
      (transfer_sound batch.toNativeConfiguration other claims link)) id (fun _ h => h)

/-- Changing the members and output claims keeps the output contract. -/
private theorem contract_of {a : Admitted} {o : ConfiguredOracles a} {S : Type}
    {phase : Option LinkPhase} (old : NativeConfiguration a o S phase)
    (other : LinkedStatement S phase → Fin old.batch.count → CycleMember a o.bundle)
    (claims : Set (old.batch.Out × o.bundle.Data)) (contract : old.OutputContract) :
    ({old with batch := {old.batch with member := other, outputClaims := claims}} :
      NativeConfiguration a o S phase).OutputContract :=
  contract

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}
    (front : IntegerLayout p) (fit : BridgeShape p) (pointer : ℕ → ℕ)
    (route : Straddle.Family → ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame)
    (z : F128)

set_option hygiene false in
local notation "original" => (CoveredCycles.integer front fit pointer route cov xs).checked
set_option hygiene false in
local notation "actual" => (CoveredCycles.joined front fit pointer route cov xs).toJoinHost
set_option hygiene false in
local notation "changed" => MemberCorrection.source front fit pointer route cov xs z
set_option hygiene false in
local notation "other" => MemberCorrection.revised front fit pointer route cov xs z

/-- Repack the same reported fields at the corrected interpretation. -/
private def repack (r : (keyBatch actual (original).links).batch.Out) :
    (keyBatch other (changed).links).batch.Out :=
  let out := (keyBatch actual (original).links).joinOutput r
  let native : (other).Output :=
    ⟨out.linked, out.point, out.nativeOpening, out.portOpening, out.values⟩
  (native, out.linked, out.point, (keyBatch actual (original).links).crossing r)

/-- The key and trace weights are still combined at the original betas. -/
private def post (y : CycleResult actual (original).links p) (d : B.Data) : Prop :=
  LiveKeep changed (repack front fit pointer route cov xs z y.result) d ∧
    CrossingWeight.Combined original y.result d y.after.betas

/-- The original cycle configuration with the corrected members and output claims. -/
private abbrev corrected : NativeConfiguration b.admitted (cycleOracles b) (actual).Statement
    (actual).phase :=
  let old := (original).checkedBatch.toNativeConfiguration
  let next := (changed).checkedBatch.toNativeConfiguration
  let claims : Set (old.batch.Out × B.Data) :=
    {q | (repack front fit pointer route cov xs z q.1, q.2) ∈ next.batch.outputClaims}
  {old with batch := {old.batch with member := next.batch.member, outputClaims := claims}}

/-- The corrected members agree with the unchanged terminal. -/
private theorem corrected_terminal :
    ((corrected front fit pointer route cov xs z).batch.withHosted b.admitted none).TerminalAgrees :=
  MemberCorrection.revised_terminal front fit pointer route cov xs z

/-- The corrected core input still fixes the key test. -/
private theorem corrected_keys (x : LinkedStatement (actual).Statement (actual).phase) (e : B.Data)
    (h : (x, e) ∈ configuredCoreInputLanguage (corrected front fit pointer route cov xs z) none) :
    (original).KeyMatching x.statement e x.links.draws :=
  ((CycleSource.batch_iff changed x e h.2).mp h.1).2

/-- The corrected configuration is sound for the key test. -/
private theorem corrected_link (s : ReplayShape) (dims : CycleDimensions actual s) :
    let n := corrected front fit pointer route cov xs z
    (Choreo.oracleVerifier (configuredProtocol b.admitted (actual).phase n none)).rbrSoundness
      {q | ∀ w, (original).KeyMatching q.1 q.2 w} (configuredOutputLanguage n none)
      (configuredRoundError b.admitted.logT (nodeError (phaseLoss s.linkGroups)) (actual).phase
        (n.batch.withHosted b.admitted none).count (n.batch.withHosted b.admitted none).Opening) :=
  let old := (original).checkedBatch.toNativeConfiguration
  let next := (changed).checkedBatch.toNativeConfiguration
  let claims : Set (old.batch.Out × B.Data) :=
    {q | (repack front fit pointer route cov xs z q.1, q.2) ∈ next.batch.outputClaims}
  MemberCycle.draw_input (corrected front fit pointer route cov xs z)
    (nodeError (phaseLoss s.linkGroups)) (corrected_terminal front fit pointer route cov xs z)
    (contract_of old next.batch.member claims (CrossingRegistration.checked_contract original))
    (original).KeyMatching (corrected_keys front fit pointer route cov xs z)
    (fun x e bad => MemberLoad.key_matching_bound original dims x e bad)

-- Unifying `post` with the corrected output claims and checking the corrected members
-- against the original batch size unfold both hosts.
set_option maxHeartbeats 500000 in
/-- A key discrepancy is tested with a corrected memory opening. The prover
sees the same checks and returns the same fields in both interpretations. -/
private theorem checked (s : ReplayShape) (dims : CycleDimensions actual s)
    (stmt : (actual).Statement) (d : B.Data) :
    Checked ((original).run stmt) d (∀ w, (original).KeyMatching stmt d w)
      (post front fit pointer route cov xs z)
      (cycleWeightError original (nodeError (phaseLoss s.linkGroups))) := by
  -- Name both configurations first. Passing them inline makes Lean compare the
  -- two batch sizes by unfolding both hosts, which exceeds the memory cap.
  let old := (original).checkedBatch.toNativeConfiguration
  let next := (changed).checkedBatch.toNativeConfiguration
  let claims : Set (old.batch.Out × B.Data) :=
    {q | (repack front fit pointer route cov xs z q.1, q.2) ∈ next.batch.outputClaims}
  have batch := batch_checked actual (original).checkedBatch next.batch.member claims
    (nodeError (phaseLoss s.linkGroups)) stmt d
    (corrected_link front fit pointer route cov xs z s dims)
  unfold CycleSource.run
  refine Router.Slots.Checked.bind_evaluated
    (q := FreeM.append (actual).afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (after_error actual) (fun _ => 0)) batch ?_
  intro tr _
  let result := (((actual).runWith (original).checkedBatch stmt).eval d tr).2
  let r := (keyBatch actual (original).links).batch.nativeOut b.admitted none result.1
  let out := (keyBatch actual (original).links).toBatch.result result.1
  let keep := LiveKeep changed (repack front fit pointer route cov xs z r) result.2
  refine Router.Slots.Checked.weaken (state := keep ∧ Separate original r result.2)
    (post := post front fit pointer route cov xs z) ?_ ?_ (fun _ _ h => h)
  · refine Router.Slots.Checked.bind_evaluated (q := OracleProtocolSpec.done)
      (cost := fun _ => 0) (after_checked original r result.2 keep) ?_
    intro u passed
    let after := (((actual).afterBatch out).eval result.2 u).2
    obtain ⟨same, datum, coverage, ram⟩ := after_facts out result.2 u passed
    refine ⟨.done fun hn accepted => hn ?_⟩
    have valid : LiveKeep changed (repack front fit pointer route cov xs z r) after.2 ∧
        Combined original r after.2 after.1.betas := accepted.2
    have preserved : after.2 = result.2 := datum
    rw [preserved] at valid
    exact ⟨valid.1, valid.2, same, preserved, coverage, ram⟩
  · rintro ⟨⟨base, prior, cells, pending, routed, ranks⟩, separate⟩
    obtain ⟨_, linked, point, opening, _, built, _⟩ := (original).runWith_shape stmt d tr
    let moved := repack front fit pointer route cov xs z r
    have shape : moved = (keyBatch other (changed).links).batch.output linked point opening := by
      have eq : r = (keyBatch actual (original).links).batch.output linked point opening := built
      change repack front fit pointer route cov xs z r = _
      rw [eq]
      rfl
    obtain ⟨weights, suffix⟩ :=
      (CrossingWeight.live_separate_iff changed moved result.2 routed ranks).mp separate
    have joined := (CrossingWeight.joined_values_iff
      ((keyBatch other (changed).links).joinOutput moved) result.2).mpr ⟨prior, suffix⟩
    have lang := ((changed).key_output_iff moved result.2 linked point opening shape).mpr
      ⟨base, joined, cells, weights, pending⟩
    exact ⟨lang.1, lang.2⟩

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction.MemberKeys
