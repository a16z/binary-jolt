import BinaryJoltQed.Piop.Integer.Proofs.Stage.Exponent

/-!
# Product and parity checks on the live auxiliary tables

The logical bundle stores each partial table separately. We use the forest model and the
weighted Sum-check of the exponent argument with this bundle. A false node claim is tested
by the product rounds. When only parity fails, the same rounds test a nonzero parity table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.StageForest

open Interactive Interaction Sumcheck BF128Ghash ExponentModel OracleComp Choreo LayerProof
open scoped ENNReal Interactive.Choreo.ProtocolNotation


local notation "F" => ConcreteBF128Ghash

attribute [local instance] fieldComparison lawfulFieldComparison

variable (s : IntegerSystem) (a : ExponentSchedule s.logBits) {q : ℕ}
    (p : Fin s.logBits → ZMod q)

local notation "B" => logicalOracles s a

/-- The logical oracle bundle supplies the Boolean forest at all levels. -/
def tables (d : (logicalOracles s a).Data) := a.logicalBits d.1 d.2

/-- The same entries in the common field-valued model. -/
def values (d : (logicalOracles s a).Data) (l i : ℕ) := bitValue (tables s a d l i)

/-- The claim evaluated on the parent table at the specified depth. -/
def correct (table : (logicalOracles s a).Data → ℕ → ℕ → F) (l : ℕ) :
    Set (LayerState a l × (logicalOracles s a).Data) :=
  layerCorrect B a p table l

/-- The corresponding relation in the honest run with an invariant carried on the data. -/
def honest (P : (logicalOracles s a).Data → Prop) (l : ℕ) :
    Set ((LayerState a l × (logicalOracles s a).Data) × Unit) :=
  {x | P x.1.2 ∧ x.1.1.claim = multilinearAt x.1.1.point
    (a.nodeTable p (tables s a x.1.2) l)}

variable (l : ℕ)

/-- The tail after all parent coordinates have been bound. -/
private def children :
    Choreo.OracleScript (LayerState a l) B
      (LayerState a (l + 1)) B
      (PFunctor.FreeM.append layerChildrenProtocolSpec fun _ => selectorProtocolSpec) :=
  layerChildren B (tables s a) a p l

/-- A false parent claim can become true only at a bad round or selector. -/
private theorem layer_sound (hl : l < a.layerCount)
    (table : (logicalOracles s a).Data → ℕ → ℕ → F) :
    (Choreo.oracleVerifier (IntegerStage.logicalLayer s a p l)).rbrSoundnessUsing
      (correct s a p table l) (correct s a p table (l+1))
      ⟨Choreo.uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  have hr := rounds_sound B a (tables s a) p l (fun d => product a p (table d) l)
  have hi : {x : LayerState a l × (logicalOracles s a).Data |
        ((x.1.claim, (fun d => product a p (table d) l, []), x.1.point), x.2) ∈
          (layerSummand B).eqFactored.language (a.parentVars l)} = correct s a p table l :=
    Set.ext fun x => parent_iff a p l hl B table x.1 x.2
  erw [hi] at hr
  have res := Choreo.rbrSoundnessUsing_bind (layerRounds a B (tables s a) p l)
    (children s a p l) hr (layerChildren_sound B (tables s a) a p l table)
  unfold layerProtocolSpec
  erw [Choreo.uniformDraw_append]
  exact res

/-- Honest child values pass the product check and interpolate the next claim. -/
private theorem children_complete (P : (logicalOracles s a).Data → Prop) :
    Choreo.PerfectlyComplete (children s a p l)
      {x | P x.1.2 ∧ (layerProduct a p (tables s a x.1.2) l).val.eval x.1.1.point =
        x.1.1.claim} (honest s a p P (l+1)) := by
  rintro ⟨x,d⟩ w ⟨hp,hx⟩ obs hobs
  have he := eval_product a p (fun i j => bitValue (tables s a d i j)) l x.point
  simp only [product_bits, childTable_bits] at he
  have ht := hx.symm.trans he
  dsimp only at ht
  simp only [Choreo.jointRun, children, layerChildren, Choreo.withInputOracles] at hobs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hobs
  dsimp only at hobs
  rw [Choreo.jointRunAux_check, Choreo.jointRunAux_challenge] at hobs
  simp only [Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left,
    Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨_, ⟨u, -, rfl⟩, rfl⟩ := hobs
  have hv := child_interpolation a p (fun i j => bitValue (tables s a d i j)) l x.point u
  simp only [nodeTable_bits, childTable_bits] at hv
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply]
  simp only [ht, decide_true, List.all_nil, Bool.and_true, ite_true]
  exact ⟨trivial, hp, hv.symm⟩

/-- The layer is perfectly complete on Boolean tables at every parent point. -/
theorem layer_complete (hl : l < a.layerCount) (P : (logicalOracles s a).Data → Prop) :
    Choreo.PerfectlyComplete (IntegerStage.logicalLayer s a p l)
      (honest s a p P l) (honest s a p P (l+1)) := by
  have hr := rounds_complete B a (tables s a) p l P
  have hi : {x : (LayerState a l × (logicalOracles s a).Data) × Unit |
      P x.1.2 ∧ ((x.1.1.claim, (fun d => layerProduct a p (tables s a d) l, []),
        x.1.1.point), x.1.2) ∈ (layerSummand B).eqFactored.language (a.parentVars l)} =
      honest s a p P l := by
    refine Set.ext fun x => and_congr_right fun _ => ?_
    have he := parent_iff a p l hl B (fun d i j => bitValue (tables s a d i j))
      x.1.1 x.1.2
    simpa only [product_bits, nodeTable_bits] using he
  dsimp only at hr
  erw [hi] at hr
  exact Choreo.PerfectlyComplete.bind hr (children_complete s a p l P)

variable (v : (logicalOracles s a).Data → Fin (2 ^ a.maxColumnLog) → F)

/-- The selector only inserts row bits, so it leaves the tested parity unchanged. -/
private theorem parity_sound :
    (Choreo.oracleVerifier (IntegerStage.logicalLayer s a p l)).rbrSoundnessUsing
      {x | ∀ i, v x.2 i = 0}
      {x | multilinearAt (pointSegment x.1.point 0 a.maxColumnLog) (v x.2) = 0}
      ⟨Choreo.uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  unfold layerProtocolSpec layerRoundError
  erw [Choreo.uniformDraw_append]
  exact Choreo.rbrSoundnessUsing_bind _ (children s a p l)
    (layerRounds_parity_sound B (tables s a) a p l v)
    (layerChildren_parity_sound B (tables s a) a p l v)

section Loop

variable (words : Fin (2 ^ a.columnLog a.terminal) → Word)

/-- At the bottom the claim and all parity equations refer to the same leaf point. -/
def leafLanguage : Set (LayerState a a.layerCount × (logicalOracles s a).Data) :=
  {x | x.1.claim = a.leafClaim x.1.point (fun k =>
    honestLeafValue a p (values s a x.2) x.1.point k) ∧
      ParityAt a p (values s a x.2) words x.1.point}

/-- The discrepancy table of one level, repeated over the shared column domain. -/
private def residual (k : ℕ) (d : (logicalOracles s a).Data) (i : Fin (2^a.maxColumnLog)) : F :=
  parity a p (values s a d) words k (i.val % 2 ^ a.columnLog k)

/-- The repeated table interpolates to the parity test on the level's own columns. -/
private theorem eval_residual (k : ℕ) (hk : k ≤ a.nonterminalCount)
    (d : (logicalOracles s a).Data) {n : ℕ} (x : Fin n → F) :
    multilinearAt (pointSegment x 0 a.maxColumnLog) (residual s a p words k d) =
      ∑ j ∈ Finset.range (2 ^ a.columnLog k), cubeWeight (pointSegment x 0 (a.columnLog k)) j *
        parity a p (values s a d) words k j := by
  let f := parity a p (values s a d) words k
  unfold residual
  rw [multilinear_range _ (fun i => f (i % 2^a.columnLog k)),
    repeat_columns _ (columns_le a hk) f, prefix_segment _ _ (columns_le a hk)]

/-- At intermediate layers keep both the full parity equations and their evaluations. -/
def invariant (l : ℕ) : Set (LayerState a l × (logicalOracles s a).Data) :=
  {x | x ∈ correct s a p (values s a) l ∧
    (l < a.layerCount → Parities a p (values s a x.2) words) ∧
    ∀ k ≤ a.nonterminalCount, multilinearAt (pointSegment x.1.point 0 a.maxColumnLog)
      (residual s a p words k x.2) = 0}

/-- All parity evaluations are automatic at the root when the pointwise tests hold. -/
theorem invariant_root :
    invariant s a p words 0 =
      {x | x ∈ correct s a p (values s a) 0 ∧ Parities a p (values s a x.2) words} := by
  refine Set.ext fun x => ⟨fun h => ⟨h.1, h.2.1 (height a).1⟩, fun h =>
    ⟨h.1, fun _ => h.2, ?_⟩⟩
  intro k hk
  rw [eval_residual _ _ _ _ _ hk]
  exact Finset.sum_eq_zero fun j hj => by rw [h.2 _ hk _ (Finset.mem_range.mp hj), mul_zero]

/-- At the bottom the node interpolation and parity tests are the leaf language. -/
theorem invariant_leaf :
    invariant s a p words a.layerCount = leafLanguage s a p words := by
  refine Set.ext fun x => ?_
  simp only [invariant, correct, layerCorrect, leafLanguage, Set.mem_ofPred_eq,
    interpolate_leaves, lt_self_iff_false, false_implies, true_and]
  exact and_congr_right fun _ =>
    ⟨fun h k hk => (eval_residual s a p words k hk x.2 x.1.point).symm.trans (h k hk),
     fun h k hk => (eval_residual s a p words k hk x.2 x.1.point).trans (h k hk)⟩

/-- Each layer needs only one of the product and parity soundness arguments. -/
theorem invariant_sound (l : Fin a.layerCount) :
    (oracleVerifier (IntegerStage.logicalLayer s a p l)).rbrSoundnessUsing
      (invariant s a p words l) (invariant s a p words (l.val+1))
      ⟨uniformDraw (layerProtocolSpec a l)⟩ (layerRoundError a l) := by
  refine local_sound _ _ _ _ fun x d hx => ?_
  by_cases hc : (x,d) ∈ correct s a p (values s a) l
  · have hp : ¬Parities a p (values s a d) words := by
      intro hp
      refine hx ⟨hc, fun _ => hp, ?_⟩
      intro k hk
      rw [eval_residual _ _ _ _ _ hk]
      exact Finset.sum_eq_zero fun j hj => by rw [hp _ hk _ (Finset.mem_range.mp hj), mul_zero]
    unfold Parities at hp
    push Not at hp
    obtain ⟨k,hk,j,hj,hne⟩ := hp
    refine ⟨_,_,_,_,IntegerStage.logicalLayer s a p l,_,_,x,d,?_,
      parity_sound s a p l (residual s a p words k), ?_⟩
    · intro h
      have he := h ⟨j, hj.trans_le (Nat.pow_le_pow_right (by decide) (columns_le a hk))⟩
      exact hne (by simpa only [residual, Nat.mod_eq_of_lt hj] using he)
    · intro tr ha
      rw [oracleVerifier_validAcceptance_iff] at ha ⊢
      exact ⟨ha.1, ha.2.2.2 k hk⟩
  · refine ⟨_,_,_,_,IntegerStage.logicalLayer s a p l,_,_,x,d,hc,
      layer_sound s a p l l.isLt (values s a), ?_⟩
    intro tr ha
    rw [oracleVerifier_validAcceptance_iff] at ha ⊢
    exact ⟨ha.1, ha.2.1⟩

end Loop

end BinaryJoltQed.Piop.Integer.StageForest
