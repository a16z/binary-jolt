import BinaryJoltQed.Piop.Stages.M.Bridge.Register
import BinaryJoltQed.Piop.Stages.SheetFoldCert
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Layer.Cube

/-!
# The certificates of M registration

Each registered claim has a *discrepancy*, its claimed value minus its weighted claim on its
source. An endpoint's discrepancy does not depend on the membership point. The `Advice` and `Imm`
discrepancies at $\tau$ are the multilinear extensions at $\tau$ of the per-record membership
errors, so a failed membership leaves a nonzero multilinear polynomial in $\tau$, which vanishes
with probability at most $m/q$. A gather's discrepancy is the combination, with the gather
coefficients, of the discrepancies of its source's claims, so the discrepancy of the summed
gather claim is the combination of all claim discrepancies; a false claim survives the uniform
coefficients with probability at most $1/q$.

## Main statements

* `membershipDrawStage_cert`: the membership draw is certified with error $m/q$.
* `gatherCombineStage_cert`: the gather draw is certified with error $1/q$.
* `registerIntegerStage_cert`, `registerIntegerStage_errBound`: M registration is certified with
  error $m/q + 1/q$.
* `RegisterView.ofBridge_pre_iff`, `RegisterView.ofBridge_gathers_iff`: on a bridge view the
  input claims and the true gathers are the languages of `Integer.Bridge.coverageProtocol`.
* `RegisterView.gatherSumHolds_of_gathersHold`: true gathers give the stage's summed claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive OracleComp CoreDefinitions ProbabilityTheory
open Verifier.Transcript (F128)
open Integer (multilinearAt cubeWeight)
open Integer.Bridge (wordBits rawField virtualClaim registeredSource registeredWeight
  registeredValue gatherWeight gatherValue bitPacking liveMass adviceMembershipWeight
  immMembershipWeight adviceMembershipValue immMembershipValue BridgeView coverageInputLanguage
  coverageOutputLanguage)
open scoped ENNReal ProbabilityTheory

variable {O : OracleBundle} {A : Type} (view : RegisterView O) (data : O.Data)
  (values : Fin view.endpointCount → F128) (point : Fin view.logRecords → F128)

/-- The advice error of each record: the live indicator minus the virtual advice bit. -/
private def adviceError (i : Fin (2 ^ view.logRecords)) : F128 :=
  if i.val < view.live then
    1 - view.virtualSource view.registration.adviceSource data i ⟨0, Nat.two_pow_pos _⟩
  else 0

/-- The immediate error of each record: the class code minus the packed virtual word. -/
private def immediateError (i : Fin (2 ^ view.logRecords)) : F128 :=
  if i.val < view.live then
    rawField (view.registration.recordCode i) -
      ∑ bit, bitPacking bit * view.virtualSource view.registration.immSource data i bit
  else 0

/-- The discrepancy of each registered claim at the membership point. -/
private def claimError (claim : Fin (view.endpointCount + 2)) : F128 :=
  registeredValue view.registration view.live point values claim -
    virtualClaim (registeredWeight view.registration view.live point claim)
      (view.virtualSource (registeredSource view.registration claim) data)

private lemma claimsHold_iff : view.ClaimsHold data values point ↔
    claimError view data values point = 0 :=
  ⟨fun h => funext fun claim => sub_eq_zero.mpr (h claim),
    fun h claim => sub_eq_zero.mp (congrFun h claim)⟩

private lemma membership_iff_errors_zero :
    view.MembershipHolds data ↔ adviceError view data = 0 ∧ immediateError view data = 0 := by
  constructor
  · intro h
    constructor <;> funext i <;> by_cases hi : i.val < view.live
    · simp only [adviceError, ite_eq_left hi, (h i hi).1, sub_self, Pi.zero_apply]
    · simp [adviceError, hi]
    · simp [immediateError, hi, (h i hi).2]
    · simp [immediateError, hi]
  · rintro ⟨ha, hi⟩ i h
    have a := congrFun ha i
    have b := congrFun hi i
    simp only [adviceError, immediateError, ite_eq_left h, Pi.zero_apply, sub_eq_zero] at a b
    exact ⟨a.symm, b.symm⟩

private lemma liveMass_eq_masked {n : ℕ} (p : Fin n → F128) {live : ℕ} (h : live ≤ 2 ^ n) :
    liveMass p live = ∑ i : Fin (2 ^ n), if i.val < live then cubeWeight p i else 0 := by
  rw [liveMass, Fin.sum_univ_eq_sum_range (fun i => if i < live then cubeWeight p i else 0),
    ← Finset.sum_filter]
  congr 1
  ext i
  simp only [Finset.mem_range, Finset.mem_filter]
  omega

private lemma advice_claimError :
    claimError view data values point (Fin.natAdd view.endpointCount 0) =
      multilinearAt point (adviceError view data) := by
  simp only [claimError, registeredValue, registeredWeight, registeredSource, Fin.append_right,
    Matrix.cons_val_zero, adviceMembershipValue, liveMass_eq_masked point view.live_le,
    virtualClaim, multilinearAt, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i.val < view.live
  · rw [Fintype.sum_eq_single (⟨0, Nat.two_pow_pos _⟩ : Fin (2 ^ wordBits))]
    · simp [adviceMembershipWeight, adviceError, hi, mul_sub]
    · intro bit hbit
      have hne : bit.val ≠ 0 := fun h => hbit (Fin.ext h)
      simp [adviceMembershipWeight, hne]
  · simp [adviceMembershipWeight, adviceError, hi]

private lemma immediate_claimError :
    claimError view data values point (Fin.natAdd view.endpointCount 1) =
      multilinearAt point (immediateError view data) := by
  simp only [claimError, registeredValue, registeredWeight, registeredSource, Fin.append_right,
    Matrix.cons_val_one, Matrix.cons_val_zero, immMembershipValue, virtualClaim, multilinearAt,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases hi : i.val < view.live <;>
    simp [immMembershipWeight, immediateError, hi, mul_sub, Finset.mul_sum, mul_assoc]

private lemma endpoint_claimError (e : Fin view.endpointCount) :
    claimError view data values point (Fin.castAdd 2 e) =
      values e - virtualClaim (view.registration.endpointWeight e)
        (view.virtualSource (view.registration.endpointSource e) data) := by
  simp only [claimError, registeredValue, registeredWeight, registeredSource, Fin.append_left]

/-- True endpoints and class membership make every registered claim true at every point. -/
private lemma claimsHold_of_pre (endpoints : view.EndpointsHold values data)
    (membership : view.MembershipHolds data) : view.ClaimsHold data values point := by
  obtain ⟨ha, hi⟩ := (membership_iff_errors_zero view data).mp membership
  refine (claimsHold_iff view data values point).mpr (funext fun claim => ?_)
  refine Fin.addCases (fun e => ?_) (fun index => ?_) claim
  · rw [endpoint_claimError]
    exact sub_eq_zero.mpr (endpoints e)
  · fin_cases index
    · refine (advice_claimError view data values point).trans ?_
      rw [ha]
      simp [multilinearAt]
    · refine (immediate_claimError view data values point).trans ?_
      rw [hi]
      simp [multilinearAt]

/-- A nonzero table's multilinear extension vanishes at a uniform point with probability at most
$n/q$. -/
private lemma prob_extension_zero_le {n : ℕ} (t : Fin (2 ^ n) → F128) (ht : t ≠ 0) :
    Pr{let p ← $ᵗ (Fin n → F128)}[multilinearAt p t = 0] ≤
      (n : ℝ≥0∞) / Fintype.card F128 := by
  have bound := Integer.LayerProof.mle_collision t 0 ht
  have zero : ∀ p : Fin n → F128, multilinearAt p (0 : Fin (2 ^ n) → F128) = 0 := fun p => by
    simp [multilinearAt]
  simp only [zero] at bound
  rw [field_card_eq_two_pow_128, ENNReal.div_eq_inv_mul, _root_.mul_comm]
  simpa only [Integer.fieldAtom, Nat.cast_pow, Nat.cast_ofNat] using bound

/-- From a false endpoint or a failed membership, every registered claim holds at a uniform
membership point with probability at most $m/q$. -/
private lemma claimsHold_prob_le
    (hfalse : ¬ (view.EndpointsHold values data ∧ view.MembershipHolds data)) :
    Pr{let p ← $ᵗ (Fin view.logRecords → F128)}[view.ClaimsHold data values p] ≤
      (view.logRecords : ℝ≥0∞) / Fintype.card F128 := by
  by_cases ha : adviceError view data = 0
  · by_cases hi : immediateError view data = 0
    · refine (prEvent_mono _ _ (fun _ => False) ?_).trans (by simp)
      intro p hold
      refine hfalse ⟨fun e => ?_, (membership_iff_errors_zero view data).mpr ⟨ha, hi⟩⟩
      apply sub_eq_zero.mp
      rw [← endpoint_claimError view data values p e]
      exact sub_eq_zero.mpr (hold _)
    · refine (prEvent_mono _ _ _ ?_).trans (prob_extension_zero_le _ hi)
      intro p hold
      rw [← immediate_claimError view data values p]
      exact sub_eq_zero.mpr (hold _)
  · refine (prEvent_mono _ _ _ ?_).trans (prob_extension_zero_le _ ha)
    intro p hold
    rw [← advice_claimError view data values p]
    exact sub_eq_zero.mpr (hold _)

/-- A gather's discrepancy is the coefficients' combination of its source's claim
discrepancies. -/
private lemma gather_error (coefficients : Fin (view.endpointCount + 2) → F128)
    (source : Fin view.sourceCount) :
    gatherValue view.registration view.live point coefficients values source -
      virtualClaim (gatherWeight view.registration view.live point coefficients source)
        (view.virtualSource source data) =
    coefficients ⬝ᵥ (fun claim => if registeredSource view.registration claim = source then
      claimError view data values point claim else 0) := by
  unfold gatherValue virtualClaim gatherWeight dotProduct
  simp only [Finset.sum_mul]
  conv_lhs =>
    rhs
    arg 2
    ext i
    rw [Finset.sum_comm]
  conv_lhs => rhs; rw [Finset.sum_comm]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun claim _ => ?_
  by_cases h : registeredSource view.registration claim = source
  · simp [claimError, h, virtualClaim, mul_sub, Finset.mul_sum, mul_assoc]
  · simp [h]

/-- The discrepancy of the summed gather claim is the coefficients' combination of all claim
discrepancies, since each claim belongs to exactly one source. -/
private lemma gatherSum_error (coefficients : Fin (view.endpointCount + 2) → F128) :
    ∑ source, gatherValue view.registration view.live point coefficients values source -
      ∑ source, virtualClaim (gatherWeight view.registration view.live point coefficients source)
        (view.virtualSource source data) =
    coefficients ⬝ᵥ claimError view data values point := by
  rw [← Finset.sum_sub_distrib]
  simp only [gather_error view data values point coefficients, dotProduct, mul_ite, mul_zero]
  rw [Finset.sum_comm]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, ite_true]

/-- True registered claims give a true summed gather claim at every coefficient vector. -/
private lemma gatherSumHolds_of_claims (hold : view.ClaimsHold data values point)
    (coefficients : Fin (view.endpointCount + 2) → F128) :
    view.GatherSumHolds
      ⟨point, coefficients, gatherValue view.registration view.live point coefficients values⟩
      data := by
  refine sub_eq_zero.mp ((gatherSum_error view data values point coefficients).trans ?_)
  rw [(claimsHold_iff view data values point).mp hold]
  exact dotProduct_zero _

/-- From a false registered claim, the summed gather claim is true at uniform coefficients with
probability at most $1/q$: its discrepancy is a nonzero linear form in the coefficients. -/
private lemma gatherSumHolds_prob_le (hfalse : ¬ view.ClaimsHold data values point) :
    Pr{let c ← $ᵗ (Fin (view.endpointCount + 2) → F128)}[view.GatherSumHolds
      ⟨point, c, gatherValue view.registration view.live point c values⟩ data] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  have hne : claimError view data values point ≠ 0 :=
    fun h => hfalse ((claimsHold_iff view data values point).mpr h)
  have hprob := prob_dotProduct_independentGenerator_eq_zero _ hne
  rw [one_div] at hprob
  refine (prEvent_mono _ _ _ ?_).trans hprob.le
  intro c h
  change c ⬝ᵥ claimError view data values point = 0
  rw [← gatherSum_error view data values point c]
  exact sub_eq_zero.mpr h

variable (Arith : A → O.Data → Prop)

/-- **The membership draw is certified** with error $m/q$. From true endpoints, class membership
and true arithmetic claims, every registered claim holds at every point $\tau$. From a false
endpoint or a failed membership, the registered claims all hold at a uniform $\tau$ with
probability at most $m/q$; false arithmetic claims stay false. -/
theorem membershipDrawStage_cert : (membershipDrawStage view Arith).Cert := by
  refine drawStage_cert (fun x d τ pre => ⟨claimsHold_of_pre view d x.endpoints τ pre.1 pre.2.1,
    pre.2.2⟩) fun x d bad => ?_
  by_cases arith : Arith x.arithmetic d
  · refine (prEvent_mono _ _ _ fun τ h => h.1).trans (claimsHold_prob_le view d x.endpoints ?_)
    exact fun h => bad ⟨h.1, h.2, arith⟩
  · exact (prEvent_mono _ _ (fun _ => False) fun _ h => arith h.2).trans (by simp)

/-- **The gather draw is certified** with error $1/q$. True registered claims give a true summed
gather claim at every coefficient vector. From a false registered claim, the summed claim is true
at uniform coefficients with probability at most $1/q$; false arithmetic claims stay false. -/
theorem gatherCombineStage_cert : (gatherCombineStage view Arith).Cert := by
  refine drawMapStage_cert (fun y d c pre =>
    ⟨gatherSumHolds_of_claims view d y.claims.endpoints y.value pre.1 c, pre.2⟩) fun y d bad => ?_
  by_cases arith : Arith y.claims.arithmetic d
  · refine (prEvent_mono _ _ _ fun c h => h.1).trans
      (gatherSumHolds_prob_le view d y.claims.endpoints y.value fun h => bad ⟨h, arith⟩)
  · exact (prEvent_mono _ _ (fun _ => False) fun _ h => arith h.2).trans (by simp)

/-- **M registration is certified**: from true endpoints, class membership and true arithmetic
claims every honest run accepts with a true summed gather claim and the arithmetic claims; from
false input claims an accepting run ends with true output claims only through a bad membership point or bad
gather coefficients. -/
theorem registerIntegerStage_cert : (registerIntegerStage view Arith).Cert :=
  (membershipDrawStage_cert view Arith).seq (gatherCombineStage_cert view Arith)
    fun _ _ => Iff.rfl

/-- **The error of M registration** is $m/q + 1/q$. -/
theorem registerIntegerStage_errBound : (registerIntegerStage view Arith).errBound =
    (view.logRecords : ℝ≥0∞) / Fintype.card F128 + (Fintype.card F128 : ℝ≥0∞)⁻¹ :=
  rfl

/-- On a bridge view, true endpoints and class membership are the true inputs of
`Integer.Bridge.coverageProtocol`. -/
theorem RegisterView.ofBridge_pre_iff (bridge : BridgeView O)
    (values : Fin bridge.registration.endpointCount → F128) (d : O.Data) :
    ((RegisterView.ofBridge bridge).EndpointsHold values d ∧
      (RegisterView.ofBridge bridge).MembershipHolds d) ↔
      (values, d) ∈ coverageInputLanguage bridge :=
  Iff.rfl

/-- On a bridge view, true gathers are the true outputs of `Integer.Bridge.coverageProtocol`. -/
theorem RegisterView.ofBridge_gathers_iff (bridge : BridgeView O)
    (output : Integer.Bridge.CoverageOutput bridge.logRecords bridge.sourceCount
      bridge.registration.endpointCount) (d : O.Data) :
    (RegisterView.ofBridge bridge).GathersHold output d ↔
      (output, d) ∈ coverageOutputLanguage bridge :=
  Iff.rfl

/-- **True gathers give the summed gather claim**, the output claim of M registration. The
converse fails: with two sources, adding the same nonzero error to both gather values keeps the
sum in characteristic two. -/
theorem RegisterView.gatherSumHolds_of_gathersHold
    (output : Integer.Bridge.CoverageOutput view.logRecords view.sourceCount view.endpointCount)
    (hold : view.GathersHold output data) : view.GatherSumHolds output data :=
  Finset.sum_congr rfl fun source _ => hold source

end BinaryJoltQed.Piop.Stages.M
