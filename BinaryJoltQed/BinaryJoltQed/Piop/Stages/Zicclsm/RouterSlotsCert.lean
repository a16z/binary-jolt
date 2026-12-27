import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlots
import BinaryJoltQed.Piop.Stages.Zicclsm.ValueBind

/-!
# The certificate of `router.slots` for `RV64I_Zicclsm`

`routerSlotsZicclsmStage_cert` certifies the mask-2 stage of `Zicclsm/RouterSlots.lean` with the
error `36 / |F|` (`routerSlotsZicclsmStage_errBound`), for every occupancy and every side family
of degree at most two, with no premise: the route algebra of the mask-2 routes is proved in
`Zicclsm/SlotsRoute.lean` (`zicclsmSlotsNative_facts`).

* With no straddle family the error is `1 / |F|` at `c`, `1 / |F|` at `c_0` and `2 / |F|` at
  each of the 17 rounds; with a family it is `1 / |F|` at `c`, `1 / |F|` at `(c_0, α)` and
  `2 / |F|` at each of the six head and eleven tail rounds. Both are `36 / |F|`.
* With a family, true pending claims (`ZicclsmSlotGathers.PendingHolds`) give the residual
  `α G(r_bit)` because the field has characteristic two: the residual is the trace share plus
  `c_mem`.

The side families on the word bits give the claims that later stages read at the bit point:
`protectionSlotSide_zero_iff` and `protectionSlotSide_post_iff` for the combined protection
residual, and `portOverlapValue_eq_zero_of_slot` for the overlap of the weighted port reads.

## Main statements

* `zicclsmSlotsDraw_cert`, `zicclsmSlotsBatch_memberFacts`, `zicclsmSlotsPrefixBatch_memberFacts`.
* `routerSlotsOrdinaryStage_cert`, `routerSlotsStraddleStage_cert` and their errors.
* `zicclsmSlotsNative_facts`, `routerSlotsZicclsmStage_cert`, `routerSlotsZicclsmStage_errBound`.
* `routerSlotsZicclsmStage_of_any_eq_false`, `zicclsmSlotsNative_fold_of_any_eq_false`: with no
  family the stage is the ordinary batch, over the configured folds with no records.
* `ZicclsmSlotGathers.holds_of_sumsTo`: the value bind's true gather sum gives the gathers'
  input claim, given that the gathers' polynomial sums to it, as the gathers built from the
  field tables' cells do (`Zicclsm/Gathers.lean`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle} {logT : ℕ} {Γ : Type}

/-- The folds of `ofFn v` are the values of `v`. -/
private theorem folds_get_ofFn (v : LaneRouter → F128) (ρ : LaneRouter) :
    (RouterSlotsFolds.ofFn v).get ρ = v ρ := by
  cases ρ <;> rfl

namespace SlotsNativeOf

variable (N : SlotsNativeOf O logT)

/-- **The native polynomial sums over the cube** to `∑_u ∑_ρ W_ρ(u) Fold_ρ(u)`. -/
theorem cubeSum_summand (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128) (d : O.Data)
    (r₁ : Fin logT → F128) :
    Hosted.cubeSum (N.summand ρ₁ c d r₁) =
      ∑ k, ∑ ρ, N.weight ρ₁ c (bits k) ρ * N.fold d r₁ (bits k) ρ := by
  have member (ρ : LaneRouter) := cubeSum_onePartProd
    [fun k => N.weight ρ₁ c (bits k) ρ, fun k => N.fold d r₁ (bits k) ρ]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one] at member
  rw [Finset.sum_comm, ← Finset.sum_congr rfl fun ρ _ => member ρ]
  simp only [summand, Hosted.cubeSum, map_sum]
  exact Finset.sum_comm

/-- Each variable of the native polynomial has degree at most two. -/
theorem degreeOf_summand_le (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128) (d : O.Data)
    (r₁ : Fin logT → F128) (k : Fin 17) : (N.summand ρ₁ c d r₁).degreeOf k ≤ 2 :=
  (MvPolynomial.degreeOf_sum_le k _ _).trans
    (Finset.sup_le fun _ _ => degreeOf_onePartProd_le _ k)

/-- **The term at the true folds is the native polynomial at `x`**, by the multilinearity of the
route weight and of the fold. -/
theorem term_honest (h : N.Facts) (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128) (d : O.Data)
    (r₁ : Fin logT → F128) (x : Fin 17 → F128) :
    ∑ ρ, N.weight ρ₁ c x ρ * (RouterSlotsFolds.ofFn (N.fold d r₁ x)).get ρ =
      MvPolynomial.eval x (N.summand ρ₁ c d r₁) := by
  simp only [summand, map_sum, eval_onePartProd, List.map_cons, List.map_nil, List.prod_cons,
    List.prod_nil, mul_one]
  refine Finset.sum_congr rfl fun ρ _ => ?_
  rw [h.weight_mle, h.fold_mle, folds_get_ofFn]

/-- **The drawn claim at false values**: by the slot-routing identity the native Sum-check claim
fails by `c_A (az − A) + c_B (bz − B′) + (cz − C″)`. -/
theorem sumcheckClaim_iff (h : N.Facts) (ρ₁ : Fin 6 → F128) (r₁ : Fin logT → F128)
    (v : SpartanOuterValues) (c : Fin 2 → F128) (d : O.Data) :
    N.SumcheckClaim ρ₁ r₁ v c d ↔
      let t := N.trueValues d ρ₁ r₁
      c 0 * (v.az - t.az) + c 1 * (v.bz - t.bz) + (v.cz - t.cz) = 0 := by
  have r := h.routing d ρ₁ r₁ c
  unfold SumcheckClaim at r ⊢
  rw [← r]
  simp only [slotClaim]
  constructor <;> intro h <;> linear_combination h

end SlotsNativeOf

/-! ## The gathers -/

namespace ZicclsmSlotGathers

variable (G : ZicclsmSlotGathers O Γ)

/-- The gathers' polynomial has degree at most two in each word-bit variable. -/
theorem degreeOf_poly_le (g : Γ) (d : O.Data) (j : Fin 6) : (G.poly g d).degreeOf j ≤ 2 :=
  (MvPolynomial.degreeOf_add_le j _ _).trans (max_le (G.trace_le g d j) (G.ram_le g d j))

/-- **The pending claims at the slot point `(r_h, r_t)`**: the trace share `ρ + c_mem` is
`α G_T(r_h)` and `c_mem` is `α G_R(r_h)`. -/
theorem pendingHolds_iff (g : Γ) (rh : Fin 6 → F128) (rt : Fin 11 → F128) (α : F128)
    (ex : F128 × F128) (ρ : F128) (d : O.Data) :
    G.PendingHolds g (zicclsmPendingOf (Fin.append rh rt) α ex ρ) d ↔
      ρ + ex.2 = α * MvPolynomial.eval rh (G.trace g d) ∧
        ex.2 = α * MvPolynomial.eval rh (G.ram g d) := by
  have bit : (fun i => Fin.append rh rt (Fin.castAdd 11 i)) = rh :=
    funext fun i => Fin.append_left rh rt i
  dsimp only [PendingHolds, zicclsmPendingOf]
  rw [bit]

/-- **True pending claims give the residual `α G(r_h)`**: in characteristic two the residual is
the trace share plus `c_mem`. -/
theorem residual_of_pendingHolds {g : Γ} {d : O.Data} {α ρ : F128} {ex : F128 × F128}
    {rh : Fin 6 → F128} (trace : ρ + ex.2 = α * MvPolynomial.eval rh (G.trace g d))
    (memory : ex.2 = α * MvPolynomial.eval rh (G.ram g d)) :
    ρ = α * MvPolynomial.eval rh (G.poly g d) := by
  rw [poly, map_add, mul_add, ← trace, ← memory, add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- **The honest exit gives true pending claims**: with `c_mem = α G_R(r_h)` and the residual
`α G(r_h)`, the trace share is `α G_T(r_h)`. -/
theorem pendingHolds_honest (g : Γ) (rh : Fin 6 → F128) (rt : Fin 11 → F128) (α c : F128)
    (d : O.Data) :
    G.PendingHolds g (zicclsmPendingOf (Fin.append rh rt) α
      (c, α * MvPolynomial.eval rh (G.ram g d)) (α * MvPolynomial.eval rh (G.poly g d))) d := by
  rw [pendingHolds_iff]
  refine ⟨?_, rfl⟩
  rw [poly, map_add, mul_add, add_assoc, CharTwo.add_self_eq_zero, add_zero]

/-- **The value bind's gather sum is the cube sum of `G`**: the gathers' polynomial sums over the
cube to the true gather sum `actual` of the value bind. It is the definition of the trace and
RAM gathers by their gather weights on the committed data, which the prover forms in
`crates/binary-jolt-prover/src/stages/hosted.rs:624-643` and the verifier binds in
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:221-240`; for the gathers built from
the cells of the field tables it holds by construction (`Zicclsm.GatherPolys.sumsTo`). -/
def SumsTo (actual : Γ → O.Data → F128) : Prop :=
  ∀ g d, Hosted.cubeSum (G.poly g d) = actual g d

/-- **A true gather sum of the value bind gives the gathers' input claim**, when the gathers'
summed claim is the value bind's claimed sum and the gathers' polynomial sums to its true sum. -/
theorem holds_of_sumsTo (A : Zicclsm.GatherAcc O Γ) (claim : G.claim = A.claimed)
    (sums : G.SumsTo A.actual) {g : Γ} {d : O.Data} (h : A.Holds g d) : G.Holds g d := by
  rw [Holds, claim, sums]
  exact h.1

end ZicclsmSlotGathers

/-! ## The draw and the batches -/

/-- **The lane draw is certified** with error `1 / |F|`. True values and true claims `Rest` give
the drawn claim at every `c` by the slot-routing identity. From false values the drawn claim is a
nonzero affine function of `c`; from true values and false `Rest` the drawn claims are false at
every `c`. -/
theorem zicclsmSlotsDraw_cert (N : SlotsNativeOf O logT) (h : N.Facts)
    (Rest : SlotsPrefixInput logT Γ → O.Data → Prop) : (zicclsmSlotsDraw N Rest).Cert := by
  refine drawStage_cert (fun y d c pre => ⟨?_, pre.2⟩) fun y d bad => ?_
  · change N.SumcheckClaim y.ρ₁ y.r₁ y.values c d
    rw [pre.1]
    exact h.routing d y.ρ₁ y.r₁ c
  by_cases hv : y.values = N.trueValues d y.ρ₁ y.r₁
  · let f : (Fin 2 → F128) → F128 := fun c => c 0
    have aff (x z : Fin 2 → F128) (s : F128) : f (x + s • z) = f x + s * (f z - f 0) := by
      simp only [f, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, sub_zero]
    have nonzero : ¬ ∀ c, f c = 0 := fun zero => one_ne_zero (zero ![1, 0])
    exact (prEvent_mono _ _ _ fun c hc => ((fun hr => bad ⟨hv, hr⟩) hc.2).elim).trans
      (prob_affine_zero f aff nonzero)
  · let t := N.trueValues d y.ρ₁ y.r₁
    let f : (Fin 2 → F128) → F128 := fun c =>
      c 0 * (y.values.az - t.az) + c 1 * (y.values.bz - t.bz) + (y.values.cz - t.cz)
    have aff (x z : Fin 2 → F128) (s : F128) : f (x + s • z) = f x + s * (f z - f 0) := by
      simp only [f, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
      ring
    have nonzero : ¬ ∀ c, f c = 0 := fun zero => hv <| by
      have h0 := zero 0
      have ha := zero ![1, 0]
      have hb := zero ![0, 1]
      simp only [f, Pi.zero_apply, zero_mul, zero_add, Matrix.cons_val_zero, Matrix.cons_val_one,
        one_mul] at h0 ha hb
      exact SpartanOuterValues.ext (sub_eq_zero.mp (by simpa only [h0, add_zero] using ha))
        (sub_eq_zero.mp (by simpa only [h0, add_zero] using hb)) (sub_eq_zero.mp h0)
    exact (prEvent_mono _ _ _ fun c hc =>
      (N.sumcheckClaim_iff h y.ρ₁ y.r₁ y.values c d).mp hc.1).trans
        (prob_affine_zero f aff nonzero)

/-- **The member facts of the ordinary batch**: the native polynomial has degree at most two in
each variable, the claim is its cube sum exactly when the Sum-check claim holds, and the true
folds give its value at `x` as the term. -/
theorem zicclsmSlotsBatch_memberFacts (N : SlotsNativeOf O logT) (h : N.Facts) :
    (zicclsmSlotsBatch (Γ := Γ) N).MemberFacts :=
  Batch.MemberFacts.ofHonest _ rfl
    (fun _ _ => ⟨fun hc _ => hc.trans (N.cubeSum_summand _ _ _ _).symm,
      fun hc => (hc ()).trans (N.cubeSum_summand _ _ _ _)⟩)
    (fun _ _ _ _ _ _ => Iff.rfl)
    (fun _ _ _ k => N.degreeOf_summand_le _ _ _ _ k)
    (fun _ _ x _ => N.term_honest h _ _ _ _ x)

/-- **The member facts of the prefix batch**: as for the ordinary batch for the native
polynomial; the gathers' polynomial has degree at most two in each head variable, and the
pending claims give the residual `α G(r_h)` and follow from the honest exit. -/
theorem zicclsmSlotsPrefixBatch_memberFacts (N : SlotsNativeOf O logT) (h : N.Facts)
    (G : ZicclsmSlotGathers O Γ) : (zicclsmSlotsPrefixBatch N G).MemberFacts where
  natDeg_le _ _ j := N.degreeOf_summand_le _ _ _ _ j
  gathDeg_le _ _ j := G.degreeOf_poly_le _ _ j
  claims_of_pre _ _ pre := ⟨pre.1.trans (N.cubeSum_summand _ _ _ _).symm, pre.2⟩
  pre_of_claims _ _ hn hg := ⟨hn.trans (N.cubeSum_summand _ _ _ _), hg⟩
  honest_exit _ _ _ _ _ _ := rfl
  honest_term _ _ x _ := N.term_honest h _ _ _ _ x
  honest_post z d rh rt _ α _ := ⟨rfl, G.pendingHolds_honest z.claims.gathers rh rt α _ d⟩
  term_of_post z d rh rt β α ex sent ρ post := by
    have hf : sent = RouterSlotsFolds.ofFn (N.fold d z.claims.r₁ (Fin.append rh rt)) := post.1
    subst hf
    exact N.term_honest h _ _ _ _ _
  residual_of_post z d rh rt β α ex sent ρ post :=
    have pending := (G.pendingHolds_iff z.claims.gathers rh rt α ex ρ d).mp post.2
    G.residual_of_pendingHolds pending.1 pending.2

/-! ## The two forms of the stage -/

variable {ι : Type}

/-- **`router.slots` with no straddle family is certified**, at the error of its draws and
rounds. -/
theorem routerSlotsOrdinaryStage_cert (N : SlotsNativeOf O logT) (h : N.Facts)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsOrdinaryStage N side degree_le).Cert :=
  Stage.Cert.seq (input := id) (zicclsmSlotsDraw_cert N h _)
    ((zicclsmSlotsBatch N).stageWithSide_cert (zicclsmSlotsBatch_memberFacts N h) _)
    fun _ _ => Iff.rfl

/-- **The error of `router.slots` with no straddle family** is `36 / |F|`: `1 / |F|` at `c`,
`1 / |F|` at `c_0` and `2 / |F|` at each of the 17 rounds of degree two. -/
theorem routerSlotsOrdinaryStage_errBound (N : SlotsNativeOf O logT)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsOrdinaryStage N side degree_le).errBound = (36 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (zicclsmSlotsBatch (Γ := Γ) N).degree j = 2 := rfl
  have rounds : (zicclsmSlotsBatch (Γ := Γ) N).rounds = 17 := rfl
  simp only [routerSlotsOrdinaryStage, Stage.seq, zicclsmSlotsDraw, drawStage,
    Batch.stageWithSide, BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, rounds, nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **`router.slots` with a straddle family is certified**, at the error of its draws and
rounds. -/
theorem routerSlotsStraddleStage_cert (N : SlotsNativeOf O logT) (h : N.Facts)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsStraddleStage N G side degree_le).Cert := by
  have card : Fintype.card F128 = 2 ^ 128 := Piop.field_card_eq_two_pow_128
  refine Stage.Cert.seq (input := id) (zicclsmSlotsDraw_cert N h _)
    ((zicclsmSlotsPrefixBatch N G).stageWithSide_cert (zicclsmSlotsPrefixBatch_memberFacts N h G)
      (fun _ => ?_) _) fun _ _ => and_assoc.symm
  change 2 < Fintype.card F128
  rw [card]
  norm_num

/-- **The error of `router.slots` with a straddle family** is `36 / |F|`: `1 / |F|` at `c`,
`1 / |F|` at `(c_0, α)`, and `2 / |F|` at each of the six head and eleven tail rounds. -/
theorem routerSlotsStraddleStage_errBound (N : SlotsNativeOf O logT) (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsStraddleStage N G side degree_le).errBound =
      (36 : ℝ≥0∞) / Fintype.card F128 := by
  change (Fintype.card F128 : ℝ≥0∞)⁻¹ + (zicclsmSlotsPrefixBatch N G).stage.errBound = _
  rw [PrefixBatch.stage_errBound]
  change (Fintype.card F128 : ℝ≥0∞)⁻¹ +
    (1 + ∑ _j : Fin 6, max ((2 : ℕ) : ℝ≥0∞) ((2 : ℕ) : ℝ≥0∞) + ∑ _k : Fin 11, ((2 : ℕ) : ℝ≥0∞)) /
      Fintype.card F128 = _
  simp only [max_self, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_ofNat, ← one_div, ENNReal.div_add_div_same]
  norm_num

/-! ## The mask-2 stage -/

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The mask-2 native data satisfies the route algebra**: the mask-2 slot-routing identity
and the multilinearity of the mask-2 route weight and fold (`Zicclsm/SlotsRoute.lean`). -/
theorem zicclsmSlotsNative_facts : (zicclsmSlotsNative adm view bitsOf).Facts where
  routing d ρ₁ r₁ c := zicclsmSlotRoutingIdentity adm (bitsOf d) _ ρ₁ r₁ c
  weight_mle ρ₁ c x ρ := zicclsmSlotWeightMultilinear adm ρ₁ c x ρ
  fold_mle d r₁ x ρ := zicclsmSlotFoldMultilinear adm (bitsOf d) _ r₁ x ρ

/-- **`router.slots` for `RV64I_Zicclsm` is certified**, for every occupancy and every side family
of degree at most two in each slot variable, with no premise. From true outer values (and, with a
straddle family, a true summed gather claim) and zero side polynomials, every honest run accepts
with the true folds at `x`, side polynomials vanishing at `x` and, with a family, true pending
claims; from false input claims a run ends with true output claims only through a bad draw. -/
theorem routerSlotsZicclsmStage_cert (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsZicclsmStage adm view bitsOf G side degree_le).Cert := by
  unfold routerSlotsZicclsmStage
  cases adm.occupancy.any
  · exact routerSlotsOrdinaryStage_cert _ (zicclsmSlotsNative_facts adm view bitsOf) side degree_le
  · exact routerSlotsStraddleStage_cert _ (zicclsmSlotsNative_facts adm view bitsOf) G side
      degree_le

/-- **The error of `router.slots` for `RV64I_Zicclsm`** is `36 / |F|` for every occupancy. -/
theorem routerSlotsZicclsmStage_errBound (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsZicclsmStage adm view bitsOf G side degree_le).errBound =
      (36 : ℝ≥0∞) / Fintype.card F128 := by
  unfold routerSlotsZicclsmStage
  cases adm.occupancy.any
  · exact routerSlotsOrdinaryStage_errBound _ side degree_le
  · exact routerSlotsStraddleStage_errBound _ G side degree_le

/-- **With no straddle family the stage is the ordinary batch** over the mask-2 routes. -/
theorem routerSlotsZicclsmStage_of_any_eq_false (h : adm.occupancy.any = false)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    routerSlotsZicclsmStage adm view bitsOf G side degree_le =
      routerSlotsOrdinaryStage (zicclsmSlotsNative adm view bitsOf) side degree_le := by
  simp only [routerSlotsZicclsmStage, h, Bool.cond_false]

/-- **With no straddle family the mask-2 folds are the configured folds with no records**, read
at the mask-2 slots: Memory word 2 reads zero (`zicclsmRouterFold_of_any_eq_false`). The route
weight is still the mask-2 one, whose Variant router carries control bit 3. -/
theorem zicclsmSlotsNative_fold_of_any_eq_false (h : adm.occupancy.any = false) (d : O.Data)
    (r₁ : Fin adm.layout.logT → F128) (x : Fin 17 → F128) (ρ : LaneRouter) :
    (zicclsmSlotsNative adm view bitsOf).fold d r₁ x ρ =
      slotFoldOf (zicclsmSourceSlot ρ) ρ.selectSlot
        (routerFoldOf
          (Constraints.Run.source adm.widths (bitsField (bitsOf d)) [] adm.pub true false)
          (fun ρ => Tables.select adm.widths (bitsField (bitsOf d)) adm.pub ρ) r₁ ρ) x := by
  change slotFoldOf _ _ (zicclsmRouterFold adm (bitsOf d) (adm.readingOf _) r₁ ρ) x = _
  rw [zicclsmRouterFold_of_any_eq_false adm h]

/-! ## Side families on the word bits -/

variable {adm view bitsOf}

/-- A side family of word-bit tables has degree at most one in each slot variable. -/
theorem degreeOf_bitSlotSide_le (table : SlotsPrefixInput logT Γ → O.Data → ι → Fin (2 ^ 6) → F128)
    (y : SlotsPrefixInput logT Γ) (d : O.Data) (i : ι) (j : Fin 17) :
    (bitSlotSide table y d i).degreeOf j ≤ 2 :=
  (degreeOf_bitSlotPoly_le _ j).trans one_le_two

/-- A side polynomial of a word-bit table is zero exactly when the table is. -/
theorem bitSlotSide_eq_zero_iff (table : SlotsPrefixInput logT Γ → O.Data → ι → Fin (2 ^ 6) → F128)
    (y : SlotsPrefixInput logT Γ) (d : O.Data) (i : ι) :
    bitSlotSide table y d i = 0 ↔ ∀ bit, table y d i bit = 0 :=
  bitSlotPoly_eq_zero_iff _

/-- At the slot point `x` a side polynomial of a word-bit table is the table at `x_{0:6}`. -/
theorem eval_bitSlotSide (table : SlotsPrefixInput logT Γ → O.Data → ι → Fin (2 ^ 6) → F128)
    (x : Fin 17 → F128) (y : SlotsPrefixInput logT Γ) (d : O.Data) (i : ι) :
    MvPolynomial.eval x (bitSlotSide table y d i) = mleAt (slice x 0 6) (table y d i) :=
  eval_bitSlotPoly _ x

variable {a t : ℕ}

/-- **The protection side claim is the combined protection claim on the cube**: every side
polynomial is zero exactly when the combined protection residual vanishes at every word and
every Boolean bit and cycle, the claim that `combinedProtection_splits_of_disjoint` splits. -/
theorem protectionSlotSide_zero_iff (H : SlotsPrefixInput logT Γ → PortMemoryHooks O a t)
    (native : SlotsPrefixInput logT Γ → O.Data → Fin 64 → Fin (2 ^ t) → F128)
    (mask : Fin (2 ^ a) → F128) (y : SlotsPrefixInput logT Γ) (d : O.Data) :
    (∀ i, bitSlotSide (protectionSlotTable H native mask) y d i = 0) ↔
      ∀ k (bit : Fin 64) (cycle : Fin (2 ^ t)),
        combinedProtectionResidual (H y) (native y d) mask d (bits bit) (bits cycle) k = 0 := by
  simp only [bitSlotSide_eq_zero_iff, combinedProtectionResidual_bits, protectionSlotTable]
  exact ⟨fun h k bit cycle => h (k, cycle) bit, fun h i bit => h i.1 bit i.2⟩

/-- **The protection side output claim** at the slot point `x`: at every word `k` and cycle `j`
the combined protection table vanishes at the bit point `x_{0:6}`. `router.cycles` then binds the
cycle variables to reach `combinedProtectionResidual` at `(x_{0:6}, r₃)`. -/
theorem protectionSlotSide_post_iff (H : SlotsPrefixInput logT Γ → PortMemoryHooks O a t)
    (native : SlotsPrefixInput logT Γ → O.Data → Fin 64 → Fin (2 ^ t) → F128)
    (mask : Fin (2 ^ a) → F128) (x : Fin 17 → F128) (y : SlotsPrefixInput logT Γ) (d : O.Data) :
    (∀ i, MvPolynomial.eval x (bitSlotSide (protectionSlotTable H native mask) y d i) = 0) ↔
      ∀ k cycle, mleAt (slice x 0 6)
        (fun bit => combinedProtectionTable (H y) (native y d) mask d k bit cycle) = 0 := by
  simp only [eval_bitSlotSide]
  exact ⟨fun h k cycle => h (k, cycle), fun h i => h i.1 i.2⟩

/-- **The overlap of the weighted port reads vanishes at the bit point** when the overlap of every
unweighted read-address table `A_w` does at every cycle: if the summed read-address table of the
accessors is `Σ_w ω_w A_w`, for weights `ω` that may depend on `α` and `r_bit`, then
`portOverlapValue` at `p` is zero. The side output claim of `overlapSlotTable` at `x` gives the
premise at `p = x_{0:6}` (`eval_bitSlotSide`). -/
theorem portOverlapValue_eq_zero_of_slot {W : Type} [Fintype W] (H : PortMemoryHooks O a t)
    (A : W → Fin (2 ^ a) → Fin (2 ^ t) → F128) (ω : W → F128) (mask : Fin (2 ^ a) → F128)
    (store : Fin (2 ^ t) → F128) (inc : Fin 64 → Fin (2 ^ t) → F128) (d : O.Data)
    (reads : ∀ k cycle, ∑ i, H.portRa i d k cycle = ∑ w, ω w * A w k cycle) (p : Fin 6 → F128)
    (zero : ∀ w cycle,
      mleAt p (fun bit => (∑ k, A w k cycle * mask k) * store cycle * inc bit cycle) = 0) :
    portOverlapValue H mask store inc d p = 0 := by
  have weighted (cycle : Fin (2 ^ t)) : ∑ i, ∑ k, H.portRa i d k cycle * mask k =
      ∑ w, ω w * ∑ k, A w k cycle * mask k := by
    rw [Finset.sum_comm]
    simp only [← Finset.sum_mul]
    simp only [reads, Finset.sum_mul]
    rw [Finset.sum_comm]
    simp only [Finset.mul_sum, mul_assoc]
  have each (cycle : Fin (2 ^ t)) :
      (mleAt p fun bit => portOverlapResidual H mask store inc d bit cycle) = 0 := by
    have split : (fun bit : Fin (2 ^ 6) => portOverlapResidual H mask store inc d bit cycle) =
        fun bit => ∑ w, ω w * ((∑ k, A w k cycle * mask k) * store cycle * inc bit cycle) := by
      funext bit
      rw [portOverlapResidual, weighted, Finset.sum_mul, Finset.sum_mul]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [split]
    refine (mleAt_sum p fun w (bit : Fin (2 ^ 6)) =>
      ω w * ((∑ k, A w k cycle * mask k) * store cycle * inc bit cycle)).trans ?_
    refine Finset.sum_eq_zero fun w _ => (mleAt_const_mul p (ω w) _).trans ?_
    rw [zero w cycle, mul_zero]
  simp only [portOverlapValue, each, Finset.sum_const_zero]

end BinaryJoltQed.Piop.Stages
