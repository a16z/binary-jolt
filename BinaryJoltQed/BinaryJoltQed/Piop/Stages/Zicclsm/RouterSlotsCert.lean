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
* With a family the stage is the generic prefix stage, certified by
  `prefixRouterSlotsSideStage_cert`; its output claim at the straddle gathers is the pending
  claims (`ZicclsmSlotGathers.toSlotsGathers_post_iff`).

The side families on the word bits give the claims that later stages read at the bit point:
`protectionSlotSide_zero_iff` and `protectionSlotSide_post_iff` for the combined protection
residual, and `portOverlapValue_eq_zero_of_slot` for the overlap of the weighted port reads.

## Main statements

* `zicclsmSlotsBatch_memberFacts`, `routerSlotsOrdinaryStage_cert` and its error: the ordinary
  form.
* `zicclsmSlotsForm_cert`, `zicclsmSlotsForm_errBound`: either form.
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

/-! ## The gathers -/

namespace ZicclsmSlotGathers

variable (G : ZicclsmSlotGathers O Γ)

/-- The input claim of the straddle gathers as gathers of the prefix stage is theirs. -/
theorem toSlotsGathers_holds (g : Γ) (d : O.Data) : G.toSlotsGathers.Holds g d ↔ G.Holds g d :=
  Iff.rfl

/-- **The output claim of the straddle gathers is the pending claims**: at a prefix output `y`,
the trace share `ρ + c_mem` is `α G_T(r_bit)` and `c_mem` is `α G_R(r_bit)`. -/
theorem toSlotsGathers_post_iff {logT : ℕ} (y : SlotsPrefixOutput logT Γ F128) (d : O.Data) :
    G.toSlotsGathers.Post y.input.gathers y.bitPoint y.alpha y.extra y.residual d ↔
      G.PendingHolds y.input.gathers y.zicclsmPending d :=
  Iff.rfl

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

/-! ## The ordinary batch -/

/-- **The member facts of the ordinary batch**: the native polynomial has degree at most two in
each variable, the claim is its cube sum exactly when the Sum-check claim holds, and the true
folds give its value at `x` as the term. -/
theorem zicclsmSlotsBatch_memberFacts (N : SlotsNative O logT) (h : N.Facts) :
    (zicclsmSlotsBatch (Γ := Γ) N).MemberFacts :=
  Batch.MemberFacts.ofHonest _ rfl
    (fun _ _ => ⟨fun hc _ => hc.trans (N.cubeSum_summand _ _ _ _).symm,
      fun hc => (hc ()).trans (N.cubeSum_summand _ _ _ _)⟩)
    (fun _ _ _ _ _ _ => Iff.rfl)
    (fun _ _ _ k => N.degreeOf_summand_le _ _ _ _ k)
    (fun _ _ x _ => N.term_honest h _ _ _ _ x)

/-! ## The two forms of the stage -/

variable {ι : Type}

/-- **`router.slots` with no straddle family is certified**, at the error of its draws and
rounds. -/
theorem routerSlotsOrdinaryStage_cert (N : SlotsNative O logT) (h : N.Facts)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsOrdinaryStage N side degree_le).Cert :=
  Stage.Cert.seq (input := id) (slotsPrefixDraw_cert N h _)
    ((zicclsmSlotsBatch N).stageWithSide_cert (zicclsmSlotsBatch_memberFacts N h) _)
    fun _ _ => Iff.rfl

/-- **The error of `router.slots` with no straddle family** is `36 / |F|`: `1 / |F|` at `c`,
`1 / |F|` at `c_0` and `2 / |F|` at each of the 17 rounds of degree two. -/
theorem routerSlotsOrdinaryStage_errBound (N : SlotsNative O logT)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsOrdinaryStage N side degree_le).errBound = (36 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (zicclsmSlotsBatch (Γ := Γ) N).degree j = 2 := rfl
  have rounds : (zicclsmSlotsBatch (Γ := Γ) N).rounds = 17 := rfl
  simp only [routerSlotsOrdinaryStage, Stage.seq, slotsPrefixDraw, drawStage,
    Batch.stageWithSide, BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, rounds, nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **`router.slots` in either form is certified**: with a straddle family by the certificate of
the prefix stage (`prefixRouterSlotsSideStage_cert`), with none by the ordinary batch's. -/
theorem zicclsmSlotsForm_cert (straddle : Bool) (N : SlotsNative O logT) (h : N.Facts)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (zicclsmSlotsForm straddle N G side degree_le).Cert := by
  cases straddle
  · exact routerSlotsOrdinaryStage_cert N h side degree_le
  · exact prefixRouterSlotsSideStage_cert N h G.toSlotsGathers side degree_le

/-- **The error of `router.slots` in either form** is `36 / |F|`. -/
theorem zicclsmSlotsForm_errBound (straddle : Bool) (N : SlotsNative O logT)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (zicclsmSlotsForm straddle N G side degree_le).errBound = (36 : ℝ≥0∞) / Fintype.card F128 := by
  cases straddle
  · exact routerSlotsOrdinaryStage_errBound N side degree_le
  · exact prefixRouterSlotsSideStage_errBound N G.toSlotsGathers side degree_le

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
    (routerSlotsZicclsmStage adm view bitsOf G side degree_le).Cert :=
  zicclsmSlotsForm_cert _ _ (zicclsmSlotsNative_facts adm view bitsOf) G side degree_le

/-- **The error of `router.slots` for `RV64I_Zicclsm`** is `36 / |F|` for every occupancy. -/
theorem routerSlotsZicclsmStage_errBound (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (routerSlotsZicclsmStage adm view bitsOf G side degree_le).errBound =
      (36 : ℝ≥0∞) / Fintype.card F128 :=
  zicclsmSlotsForm_errBound _ _ G side degree_le

/-- **With no straddle family the stage is the ordinary batch** over the mask-2 routes; the two
have the same type once `adm.occupancy.any = false`. -/
theorem routerSlotsZicclsmStage_of_any_eq_false (h : adm.occupancy.any = false)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    HEq (routerSlotsZicclsmStage adm view bitsOf G side degree_le)
      (routerSlotsOrdinaryStage (zicclsmSlotsNative adm view bitsOf) side degree_le) := by
  unfold routerSlotsZicclsmStage
  rw [h]
  rfl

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
