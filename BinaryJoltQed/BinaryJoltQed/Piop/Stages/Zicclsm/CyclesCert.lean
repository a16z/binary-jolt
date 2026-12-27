import BinaryJoltQed.Piop.Stages.Configured.Cycle.GatherCert
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.Zicclsm.Cycles
import BinaryJoltQed.Piop.Stages.Zicclsm.KeyLinkBound

/-!
# Certificate of `router.cycles` for `RV64I_Zicclsm` with a declared straddle family

`routerCyclesZicclsmStage` is certified when the native routers satisfy their member facts, and
its error is $(5t + M + 3)/|F|$ when the native batch has $t$ rounds of degree five:

* the link draw charges $(M + 1)/|F|$: a fitting family whose ranks disagree with their cycles
  passes the key link at a uniform coefficient pair and record point with probability at most
  $(m_P + 1)/|F|$ (`card_keyLink_bad_le`), and $m_P \le M$;
* the link claims charge nothing;
* the hosted batch charges $(1 + 5t)/|F|$: the hosted members have degree two, below the native
  five;
* the bind charges $1/|F|$: a false weight pair of one family survives a uniform $\beta_P$ with
  probability at most $1/|F|$.

With no declared family the stage is the native batch with its side families, at error
$(5t + 1)/|F|$ (`zicclsmCyclesPlain_errBound`). Rust's error is the same: the link phase draws
$(\alpha_K, \alpha_A, u_P)$ per family, the batch draws one coefficient per member and runs $t$
rounds whose degree is the native five, and the bind draws $\beta_P$.

## Main statements

* `StraddleCycleTables.linkAt_of_ranksAgree`: agreeing ranks give the key link at every draw.
* `straddleCycleGroup_memberFacts`: the member facts of the gather and straddle members.
* `routerCyclesZicclsmStage_cert`: the stage is certified.
* `routerCyclesZicclsmStage_errBound`: its error is $(5t + M + 3)/|F|$.
* `eval_straddleCycles`: the verifier's checks of the hosted batch, with the terminal check
  written out per member.
* `eval_routerCyclesZicclsm`: the verifier's checks of the four stages, the link draw, the link
  claims, the hosted batch and the bind draw, which are those of the hosted batch.

## References

* `crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::plan`
  (lines 158-163): the hosted degrees `CYCLE_DEGREE` over $\log T$ rounds.
* `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:145`: `CYCLE_DEGREE = 2`.
* `crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 706-760): one coefficient per
  member, then the rounds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open BinaryJoltQed.Piop.Stages.Zicclsm (KeyCoefficients pushWeight keyCycleSum keyRecordSum
  KeyLinkAt card_keyLink_bad_le)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

variable {O : OracleBundle} {NIn NOut : Type} {occ : ZicclsmOccupancy} {t : ℕ}

/-! ## The key link -/

namespace StraddleCycleTables

variable (D : StraddleCycleTables O NIn occ t)

/-- **The trace side of the key link** is the sum over the cycles that the straddle member
reduces. -/
theorem keyCycleSum_eq_sum (x : NIn) (s : OccupiedSlot occ) (d : O.Data)
    (α : KeyCoefficients F128) (u : Fin (s.recordDim) → F128) :
    keyCycleSum t (D.records s d) (D.code d) (D.address x d) α u =
      ∑ j, D.linkWeight s d u j * D.keyTable x d α j :=
  Finset.sum_range fun j => pushWeight (D.records s d) (cubeWeight u) j *
    α.combine (D.code d j) (D.address x d j)

/-- **Agreeing ranks pass the key link at every draw**: when the table fits, the trace side
pushes each rank's weight to its cycle, where the trace key is the rank's key. -/
theorem linkAt_of_ranksAgree {x : NIn} {s : OccupiedSlot occ} {d : O.Data}
    (valid : D.LinkValid s d) (agree : D.RanksAgree x s d)
    (c : (Fin 2 → F128) × (Fin s.recordDim → F128)) : D.LinkAt x s d c := by
  unfold LinkAt KeyLinkAt keyCycleSum keyRecordSum
  simp only [pushWeight, RecordTable.push, Finset.sum_mul, ite_mul, zero_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun g hg => ?_
  have live : g < D.live s d := Finset.mem_range.mp hg
  rw [Finset.sum_ite_eq]
  exact (ite_eq_left (Finset.mem_range.mpr (valid.1 g live))).trans
    (congrArg (cubeWeight c.2 g * ·) (congrArg₂ _ (agree g live).1 (agree g live).2))

end StraddleCycleTables

/-- One family's draw of a uniform link phase is uniform. -/
private theorem prob_linkDraws_coord (s : OccupiedSlot occ)
    (p : (Fin 2 → F128) × (Fin s.recordDim → F128) → Prop) :
    Pr{let c ← $ᵗ StraddleLinkDraws occ}[p (c s)] =
      Pr{let v ← $ᵗ ((Fin 2 → F128) × (Fin s.recordDim → F128))}[p v] := by
  let : SampleableType
      ((j : { j // j ≠ s }) → (Fin 2 → F128) × (Fin j.1.recordDim → F128)) :=
    SampleableType.ofFintype _
  refine (SampleableType.prEvent_uniformSample_equiv (α := StraddleLinkDraws occ)
    (Equiv.piSplitAt s fun j : OccupiedSlot occ => (Fin 2 → F128) × (Fin j.recordDim → F128))
    (fun z => p z.1)).trans ?_
  exact SampleableType.prEvent_uniformSample_fst p

/-- One family's coefficient of a uniform bind is uniform. -/
private theorem prob_bindDraws_coord (s : OccupiedSlot occ) (p : F128 → Prop) :
    Pr{let b ← $ᵗ StraddleBindDraws occ}[p (b s)] = Pr{let v ← $ᵗ F128}[p v] := by
  let : SampleableType ({ j // j ≠ s } → F128) := SampleableType.ofFintype _
  refine (SampleableType.prEvent_uniformSample_equiv (α := StraddleBindDraws occ)
    (Equiv.piSplitAt s fun _ : OccupiedSlot occ => F128) (fun z => p z.1)).trans ?_
  exact SampleableType.prEvent_uniformSample_fst p

/-- **A disagreeing family passes its key link rarely**: at a uniform coefficient pair and record
point of $m$ coordinates, with probability at most $(m + 1)/|F|$. -/
private theorem prob_linkAt_le (D : StraddleCycleTables O NIn occ t) {x : NIn}
    {s : OccupiedSlot occ} {d : O.Data} (valid : D.LinkValid s d)
    (disagree : ¬ D.RanksAgree x s d) :
    Pr{let v ← $ᵗ ((Fin 2 → F128) × (Fin s.recordDim → F128))}[D.LinkAt x s d v] ≤
      ((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have bad : ∃ g < D.live s d, D.code d (D.pointer s d g) ≠ D.recordCode s d g ∨
      D.address x d (D.pointer s d g) ≠ D.recordAddress s x d g := by
    simpa only [StraddleCycleTables.RanksAgree, not_forall, not_and_or, exists_prop]
      using disagree
  have count := card_keyLink_bad_le t (D.records s d) valid.1 valid.2 bad
  have q0 : ((Fintype.card F128 ^ (s.recordDim + 1) : ℕ) : ℝ≥0∞) ≠ 0 :=
    Nat.cast_ne_zero.mpr (pow_ne_zero _ Fintype.card_ne_zero)
  have qtop : ((Fintype.card F128 ^ (s.recordDim + 1) : ℕ) : ℝ≥0∞) ≠ ⊤ :=
    ENNReal.natCast_ne_top _
  have card : Fintype.card ((Fin 2 → F128) × (Fin s.recordDim → F128)) =
      Fintype.card F128 * Fintype.card F128 ^ (s.recordDim + 1) := by
    rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin,
      Fintype.card_fin]
    ring
  change Pr{let v ← $ᵗ ((Fin 2 → F128) × (Fin s.recordDim → F128))}[KeyLinkAt t (D.records s d)
    (D.code d) (D.address x d) (D.recordCode s d) (D.recordAddress s x d)
    (KeyCoefficients.ofVector v.1) v.2] ≤ _
  rw [SampleableType.prEvent_uniformSample, card]
  calc _ ≤ (((s.recordDim + 1) * Fintype.card F128 ^ (s.recordDim + 1) : ℕ) : ℝ≥0∞) /
        ((Fintype.card F128 * Fintype.card F128 ^ (s.recordDim + 1) : ℕ) : ℝ≥0∞) :=
        ENNReal.div_le_div_right (Nat.cast_le.mpr count) _
    _ = ((s.recordDim + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
        rw [Nat.cast_mul, Nat.cast_mul, ENNReal.mul_div_mul_right _ _ q0 qtop]
    _ ≤ ((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 :=
        ENNReal.div_le_div_right (Nat.cast_le.mpr (Nat.add_le_add_right s.recordDim_le_M 1)) _

/-! ## The link draw and the link claims -/

variable (N : Batch O NIn NOut) {ι : Type} (S : N.Side ι) (D : StraddleCycleTables O NIn occ t)

/-- **The link draw is certified**, at error $(M + 1)/|F|$. -/
theorem linkDrawStage_cert : (linkDrawStage N S D).Cert := by
  refine drawStage_cert (fun x d c pre => ⟨pre.1, fun s valid =>
    D.linkAt_of_ranksAgree valid (pre.2 s valid) _⟩) fun x d npre => ?_
  by_cases holds : x.Holds N S D d
  · obtain ⟨s, valid, disagree⟩ : ∃ s, D.LinkValid s d ∧ ¬ D.RanksAgree x.native s d := by
      by_contra none
      exact npre ⟨holds, fun s valid => not_not.mp fun h => none ⟨s, valid, h⟩⟩
    calc Pr{let c ← $ᵗ StraddleLinkDraws occ}[(⟨x, c⟩ : WithValue _ _).claims.Holds N S D d ∧
          ∀ s, D.LinkValid s d → D.LinkAt x.native s d (c s)]
        ≤ Pr{let c ← $ᵗ StraddleLinkDraws occ}[D.LinkAt x.native s d (c s)] :=
          prEvent_mono_of_support _ _ _ fun _ _ h => h.2 s valid
      _ = Pr{let v ← $ᵗ ((Fin 2 → F128) × (Fin s.recordDim → F128))}[
            D.LinkAt x.native s d v] :=
          prob_linkDraws_coord s _
      _ ≤ _ := prob_linkAt_le D valid disagree
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => holds h.1).trans_le bot_le

/-- **The link claims are certified**, at error zero: the honest $z_P$ is the trace side, which
the key link makes the record side; and true output claims give the key link back. -/
theorem linkSendStage_cert : (linkSendStage N S D).Cert :=
  sendStage_cert
    (fun _ d pre => ⟨pre.1, fun _ => rfl, fun s valid =>
      (D.keyCycleSum_eq_sum _ s d _ _).symm.trans (pre.2 s valid)⟩)
    fun _ d _ post => ⟨post.1, fun s valid =>
      (D.keyCycleSum_eq_sum _ s d _ _).trans ((post.2.1 s).symm.trans (post.2.2 s valid))⟩

/-! ## The hosted members -/

/-- The extension of the trace key is the key of the extensions. -/
private theorem mleAt_keyTable (x : NIn) (d : O.Data) (α : KeyCoefficients F128)
    (r : Fin t → F128) :
    mleAt r (D.keyTable x d α) =
      α.combine (mleAt r (cycleTable t (D.code d))) (mleAt r (cycleTable t (D.address x d))) := by
  change mleAt r (fun j => α.kind * D.code d j.val + α.address * D.address x d j.val) = _
  rw [mleAt_add, mleAt_const_mul, mleAt_const_mul]
  rfl

/-- The cube sum of the straddle member of a family. -/
private theorem link_cubeSum (y : StraddleLinkSent NIn occ) (d : O.Data) (s : OccupiedSlot occ) :
    Hosted.cubeSum
        (onePartProd [D.linkWeight s d (y.point s), D.keyTable y.native d (y.coeffs s)]) =
      ∑ j, D.linkWeight s d (y.point s) j * D.keyTable y.native d (y.coeffs s) j := by
  rw [cubeSum_onePartProd]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]

/-- The straddle member's value at a cycle point. -/
private theorem link_value (y : StraddleLinkSent NIn occ) (d : O.Data) (r : Fin t → F128)
    (s : OccupiedSlot occ) :
    mleAt r (D.linkWeight s d (y.point s)) * (y.coeffs s).combine
        (mleAt r (cycleTable t (D.code d))) (mleAt r (cycleTable t (D.address y.native d))) =
      MvPolynomial.eval r
        (onePartProd [D.linkWeight s d (y.point s), D.keyTable y.native d (y.coeffs s)]) := by
  rw [eval_onePartProd]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one, mleAt_keyTable]

variable (word : NIn → N.SentOut → OccupiedSlot occ → F128)

variable {N D word} in
/-- **The member facts of the gather and straddle members**: the input claims are their cube
sums, each member has degree at most two, and the output claims are that the sent cells are
true. When the native values give the true gathered words (`StraddleCycleTables.ReadsNative`),
the terms at the true cells, or at true output claims of both blocks, are the members' values at
$r_3$. -/
theorem straddleCycleGroup_memberFacts (hR : D.ReadsNative N word) :
    (straddleCycleGroup N D word).MemberFacts := by
  refine ⟨fun x d m k => ?_, fun x d h m => ?_, fun x d h => ?_, fun x d r m pre _ _ => ?_,
    fun _ _ _ _ _ => rfl, fun x d r β₀ s₀ residual₀ _ sent _ post₀ post m _ => ?_,
    fun _ _ _ _ _ _ _ m h => nomatch (h : (none : Option (Option (OccupiedSlot occ))) = some m)⟩
  · cases m with
    | none => exact D.gather.degreeOf_summand_le (straddleLinkInput x) d k
    | some s => exact degreeOf_onePartProd_le _ k
  · cases m with
    | none => exact h.1.trans (D.gather.cubeSum_summand (straddleLinkInput x) d).symm
    | some s => exact (h.2 s).trans (link_cubeSum D (straddleLinkInput x) d s).symm
  · exact ⟨(h none).trans (D.gather.cubeSum_summand (straddleLinkInput x) d),
      fun s => (h (some s)).trans (link_cubeSum D (straddleLinkInput x) d s)⟩
  · cases m with
    | none =>
      change D.gather.term (straddleLinkInput x) (word x.1 (N.honestSent x.1
          (N.points x.1 ((MemberWindow.last _ (le_max_left _ t)).point r)) d))
        (D.gather.honestWeights (straddleLinkInput x)
          ((MemberWindow.last _ (le_max_right N.rounds _)).point r) d) () = _
      rw [hR.honest x.1 d r pre]
      exact D.gather.eval_summand (straddleLinkInput x) d _
    | some s => exact link_value D (straddleLinkInput x) d _ s
  · have hc : sent = D.honestCells (straddleLinkInput x)
        ((MemberWindow.last _ (le_max_right N.rounds _)).point r) d := post
    subst hc
    cases m with
    | none =>
      change D.gather.term (straddleLinkInput x) (word x.1 s₀)
        (D.gather.honestWeights (straddleLinkInput x)
          ((MemberWindow.last _ (le_max_right N.rounds _)).point r) d) () = _
      rw [hR.post x.1 d r β₀ s₀ residual₀ post₀]
      exact D.gather.eval_summand (straddleLinkInput x) d _
    | some s => exact link_value D (straddleLinkInput x) d _ s

variable {N word} in
/-- **The hosted stage is certified** when the native routers satisfy their member facts and the
native values give the true gathered words: the group defers no member, and the record claims
pass through. -/
theorem straddleCyclesStage_cert (hN : N.MemberFacts) (hR : D.ReadsNative N word) :
    (straddleCyclesStage N S D word).Cert :=
  (hostExtendOn_stageWithSide_cert hN (straddleCycleGroup_memberFacts hR) (.inr rfl)
    S).besideKept (Batch.stageWithSide_keeps _ _ fun _ _ _ _ _ => rfl) _

/-! ## The bind -/

/-- A false weight pair survives a uniform coefficient with probability at most $1/|F|$. -/
private theorem prob_bind_le {a b c e : F128} (h : ¬ (a = c ∧ b = e)) :
    Pr{let v ← $ᵗ F128}[a + v * b = c + v * e] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  have same (v : F128) : a + v * b = c + v * e ↔ (a - c) + v * (b - e) = 0 := by
    rw [← sub_eq_zero]
    ring_nf
  simp only [same]
  refine prob_affine_zero (V := F128) (fun v => (a - c) + v * (b - e)) (fun x y t => ?_)
    fun zero => h ⟨?_, ?_⟩
  · simp only [smul_eq_mul]
    ring
  · simpa only [zero_mul, add_zero, sub_eq_zero] using zero 0
  · have one := zero 1
    have z := zero 0
    simp only [zero_mul, add_zero, one_mul] at one z
    rw [z, zero_add, sub_eq_zero] at one
    exact one

/-- **The bind is certified**, at error $1/|F|$. -/
theorem straddleBindDrawStage_cert : (straddleBindDrawStage N S D word).Cert := by
  refine drawStage_cert (fun o d β pre => ?_) fun o d npre => ?_
  · obtain ⟨⟨⟨native, cells⟩, side⟩, records⟩ := pre
    refine ⟨⟨⟨native, side⟩, records⟩, ?_, fun s => ?_⟩
    · change o.2.cells = _ at cells
      rw [cells]
      exact ⟨rfl, rfl⟩
    · change o.2.cells = _ at cells
      rw [cells, mleAt_add, mleAt_const_mul]
      rfl
  · by_cases base : (N.Post o.1 d ∧ S.post o.1 d) ∧ D.RecordsHold o.2.state d
    swap
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => base h.1).trans_le bot_le
    by_cases words : o.2.cells.code = mleAt o.2.r₃ (cycleTable t (D.code d)) ∧
        o.2.cells.address = mleAt o.2.r₃ (cycleTable t (D.address o.2.state.native d))
    swap
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => words h.2.1).trans_le bot_le
    obtain ⟨s, hs⟩ : ∃ s, ¬ (o.2.cells.linkWeight s =
          mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) ∧
        o.2.cells.gatherWeight s =
          mleAt o.2.r₃ (cycleTable t (D.gatherWeight s o.2.state.native d))) := by
      by_contra all
      simp only [not_exists, not_not] at all
      exact npre ⟨⟨⟨base.1.1, StraddleCells.ext words.1 words.2
        (funext fun s => (all s).1) (funext fun s => (all s).2)⟩, base.1.2⟩, base.2⟩
    calc Pr{let b ← $ᵗ StraddleBindDraws occ}[D.BoundHolds N S ⟨o, b⟩ d]
        ≤ Pr{let b ← $ᵗ StraddleBindDraws occ}[o.2.cells.linkWeight s +
            b s * o.2.cells.gatherWeight s =
            mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) +
              b s * mleAt o.2.r₃ (cycleTable t (D.gatherWeight s o.2.state.native d))] :=
          prEvent_mono_of_support _ _ _ fun b _ h => by
            have bound := h.2.2 s
            simp only [mleAt_add, mleAt_const_mul] at bound
            exact bound
      _ = Pr{let v ← $ᵗ F128}[o.2.cells.linkWeight s + v * o.2.cells.gatherWeight s =
            mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) +
              v * mleAt o.2.r₃ (cycleTable t (D.gatherWeight s o.2.state.native d))] :=
          prob_bindDraws_coord s fun v => _ + v * _ = _ + v * _
      _ ≤ _ := prob_bind_le hs

/-! ## The stage -/

/-- The link claims give the input claims of the hosted batch: the side polynomials, renamed to
the native rounds, are zero exactly when the native ones are. -/
private theorem linkSent_iff (z : StraddleLinkSent NIn occ) (d : O.Data) :
    (linkSendStage N S D).Post z d ↔ (straddleCyclesStage N S D word).Pre (z.native, z) d := by
  have side : (∀ i, (hostExtendOnSide (G := straddleCycleGroup N D word) S).poly
      (z.native, z) d i = 0) ↔
      ∀ i, S.poly z.native d i = 0 :=
    forall_congr' fun _ =>
      map_eq_zero_iff _ (MvPolynomial.rename_injective _ (MemberWindow.last _ _).injective)
  exact ⟨fun ⟨⟨⟨pre, sides⟩, gather⟩, sums, records⟩ =>
      ⟨⟨⟨pre, gather, sums⟩, side.mpr sides⟩, records⟩,
    fun ⟨⟨⟨pre, gather, sums⟩, sides⟩, records⟩ => ⟨⟨⟨pre, side.mp sides⟩, gather⟩, sums, records⟩⟩

variable {N word} in
/-- **`router.cycles` for `RV64I_Zicclsm` with a declared straddle family is certified** when the
native routers satisfy their member facts and their sent values give the true gathered words
(`StraddleCycleTables.ReadsNative`). Each block's output claims are the next block's input claims
under the names that it reads. -/
theorem routerCyclesZicclsmStage_cert (hN : N.MemberFacts) (hR : D.ReadsNative N word) :
    (routerCyclesZicclsmStage N S D word).Cert :=
  (linkDrawStage_cert N S D).seq
    ((linkSendStage_cert N S D).seq
      ((straddleCyclesStage_cert S D hN hR).seq (straddleBindDrawStage_cert N S D word)
        fun _ _ => Iff.rfl)
      (linkSent_iff N S D word))
    fun _ _ => Iff.rfl

variable {N word} in
/-- **The error of `router.cycles` with a declared straddle family** is $(5t + M + 3)/|F|$ when
the native batch has $t$ rounds of degree five: $(M + 1)/|F|$ at the link draw, $1/|F|$ at the
batch coefficients, $5/|F|$ at each of the $t$ rounds, whose degree is the native five since the
hosted members have degree two, and $1/|F|$ at the bind. -/
theorem routerCyclesZicclsmStage_errBound (rounds : N.rounds = t)
    (degree : ∀ j, N.degree j = 5) :
    (routerCyclesZicclsmStage N S D word).errBound =
      ((5 * t + occ.M + 3 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  change ((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 +
    (0 + ((hostExtendOn N (straddleCycleGroup N D word)).errBound +
      (Fintype.card F128 : ℝ≥0∞)⁻¹)) = _
  rw [hostExtendOn_errBound_five N (straddleCycleGroup N D word) rounds degree rfl
    fun _ => show 2 ≤ 5 by decide]
  push_cast [div_eq_mul_inv]
  ring

variable {N} in
/-- **The error of `router.cycles` with no declared straddle family** is $(5t + 1)/|F|$ when the
native batch has $t$ rounds of degree five, as in RV64I. -/
theorem zicclsmCyclesPlain_errBound (rounds : N.rounds = t) (degree : ∀ j, N.degree j = 5) :
    (N.stageWithSide S).errBound = ((5 * t + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  simp only [Batch.stageWithSide, BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, rounds, nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-! ## The verifier's checks -/

variable {N word} in
/-- **The verifier's checks of the hosted batch of `router.cycles`**, in transcript order, when no
native router defers. On the coefficients `β`, the rounds and the sent values `(s₀, c)` (the
native routers' cells `s₀` and the straddle cells `c`), let `r` be the batch point and `v'` the
final value of the decoded rounds from the combined claim. The verifier makes the round checks,
then the terminal check
$$v' = \sum_m \beta_m \iota_m(r)\, t_m(r, s_0)
  + \beta_G \iota_G(r) \sum_P w_P\, V_P(s_0)
  + \sum_P \beta_P \iota_P(r)\, W_P (\alpha_{K,P} C + \alpha_{A,P} A),$$
over the native routers $m$, the gather member $G$ and the straddle member of each declared
family $P$, with $\iota$ the idle factors of the tail-aligned windows. Here $(C, A)$ are the sent
code and address, and $w_P$ and $W_P$ are the sent trace weight and record weight of $P$. The
gathered word $V_P(s_0)$ is `word` of the native cells, not a sent value. The batch outputs the
output claims at the points of `r`, with no residual.
`crates/binary-jolt-verifier/src/stages/engine.rs:754-795`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:165-174` and
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:155-171` -/
theorem eval_straddleCycles (hD : N.deferred = none) (x : NIn × StraddleLinkSent NIn occ)
    (d : O.Data) (β : (hostExtendOn N (straddleCycleGroup N D word)).Member → F128)
    (rounds : OracleTranscript (hostExtendOn N (straddleCycleGroup N D word)).roundsSpec)
    (sent : N.SentOut × StraddleCells occ) :
    ((straddleCyclesStage N S D word).script x).eval d
        ((hostExtendOn N (straddleCycleGroup N D word)).transcript β rounds sent) =
      let B := hostExtendOn N (straddleCycleGroup N D word)
      let claim := B.combinedClaim x β
      let tr := B.decode claim rounds
      let r := B.point tr
      let c := sent.2
      let native := ∑ m, β (.inl m) * (B.window (.inl m)).idleScale r *
        N.term x.1 (N.points x.1 ((MemberWindow.last _ (le_max_left _ t)).point r)) sent.1 m
      let gather := ∑ P, c.gatherWeight P * word x.1 sent.1 P
      let link := ∑ P, β (.inr (some P)) * (B.window (.inr (some P))).idleScale r *
        (c.linkWeight P * (x.2.coeffs P).combine c.code c.address)
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          native + (β (.inr none) * (B.window (.inr none)).idleScale r * gather + link))⟩],
        B.makeOutput x (B.points x r) β sent none, d) := by
  have hB : (hostExtendOn N (straddleCycleGroup N D word)).deferred = none := by
    change N.deferred.elim _ _ = none
    rw [hD]
    rfl
  have split (f : (hostExtendOn N (straddleCycleGroup N D word)).Member → F128) :
      ∑ m, f m = ∑ m, f (.inl m) + (f (.inr none) + ∑ P, f (.inr (some P))) :=
    (Fintype.sum_sum_type f).trans
      (congrArg (_ + ·) (Fintype.sum_option (α := OccupiedSlot occ) fun o => f (.inr o)))
  refine ((hostExtendOn N (straddleCycleGroup N D word)).eval_stage x d β rounds sent).trans ?_
  simp only [hB, split, reduceCtorEq, ite_false, ne_eq, not_true_eq_false, false_or,
    Option.map_none]
  rfl

/-- **The transcript of `router.cycles` with a declared family**: the link draws, the link claims
$z_P$, the hosted batch's coefficients, rounds and sent values, and the bind coefficients
$\beta_P$, in this order. -/
def routerCyclesZicclsmTranscript (link : StraddleLinkDraws occ) (z : OccupiedSlot occ → F128)
    (β : (hostExtendOn N (straddleCycleGroup N D word)).Member → F128)
    (rounds : OracleTranscript (hostExtendOn N (straddleCycleGroup N D word)).roundsSpec)
    (sent : N.SentOut × StraddleCells occ) (bind : StraddleBindDraws occ) :
    OracleTranscript (routerCyclesZicclsmStage N S D word).spec :=
  (linkDrawStage N S D).seqTranscript _ ⟨link, ⟨⟩⟩ <|
    (linkSendStage N S D).seqTranscript _ ⟨z, ⟨⟩⟩ <|
      (straddleCyclesStage N S D word).seqTranscript (straddleBindDrawStage N S D word)
        ((hostExtendOn N (straddleCycleGroup N D word)).transcript β rounds sent) ⟨bind, ⟨⟩⟩

variable {N word} in
/-- **The verifier's checks of `router.cycles` with a declared family**, in transcript order, when
no native router defers. The verifier

1. draws the link coefficients and record point of every family (`link`), with no check;
2. reads the link claims $z_P$ (`z`), with no check;
3. runs the hosted batch on the native input and the link state
   $y = (x_{\mathrm{native}}, ((x, \mathrm{link}), z))$: the round checks, then the terminal
   check of `eval_straddleCycles`,
   $$v' = \sum_m \beta_m \iota_m(r)\, t_m(r, s_0)
     + \beta_G \iota_G(r) \sum_P w_P\, V_P(s_0)
     + \sum_P \beta_P \iota_P(r)\, W_P (\alpha_{K,P} C + \alpha_{A,P} A);$$
4. draws the bind coefficients $\beta_P$ (`bind`), with no check.

It outputs the hosted batch's output claims at the points of `r` with the bind coefficients, and
keeps the committed data.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` (lines 212-222),
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Cycles::inputs` (lines 402-424),
`crates/binary-jolt-verifier/src/stages/engine.rs:754-795` and
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` (lines 326-343) -/
theorem eval_routerCyclesZicclsm (hD : N.deferred = none) (x : ZicclsmCycleInput NIn)
    (d : O.Data) (link : StraddleLinkDraws occ) (z : OccupiedSlot occ → F128)
    (β : (hostExtendOn N (straddleCycleGroup N D word)).Member → F128)
    (rounds : OracleTranscript (hostExtendOn N (straddleCycleGroup N D word)).roundsSpec)
    (sent : N.SentOut × StraddleCells occ) (bind : StraddleBindDraws occ) :
    ((routerCyclesZicclsmStage N S D word).script x).eval d
        (routerCyclesZicclsmTranscript N S D word link z β rounds sent bind) =
      let y : NIn × StraddleLinkSent NIn occ := (x.native, ⟨⟨x, link⟩, z⟩)
      let B := hostExtendOn N (straddleCycleGroup N D word)
      let claim := B.combinedClaim y β
      let tr := B.decode claim rounds
      let r := B.point tr
      let c := sent.2
      let native := ∑ m, β (.inl m) * (B.window (.inl m)).idleScale r *
        N.term x.native (N.points x.native ((MemberWindow.last _ (le_max_left _ t)).point r))
          sent.1 m
      let gather := ∑ P, c.gatherWeight P * word x.native sent.1 P
      let keys := ∑ P, β (.inr (some P)) * (B.window (.inr (some P))).idleScale r *
        (c.linkWeight P * (y.2.coeffs P).combine c.code c.address)
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          native + (β (.inr none) * (B.window (.inr none)).idleScale r * gather + keys))⟩],
        ⟨B.makeOutput y (B.points y r) β sent none, bind⟩, d) := by
  have draw : ((linkDrawStage N S D).script x).eval d ⟨link, ⟨⟩⟩ = ([], ⟨x, link⟩, d) := rfl
  have send : ((linkSendStage N S D).script ⟨x, link⟩).eval d ⟨z, ⟨⟩⟩ =
      ([], ⟨⟨x, link⟩, z⟩, d) := rfl
  have bound (o : NOut × StraddleCyclesOut NIn occ t) :
      ((straddleBindDrawStage N S D word).script o).eval d ⟨bind, ⟨⟩⟩ = ([], ⟨o, bind⟩, d) := rfl
  refine (Stage.eval_seq _ _ id x d _ _).trans ?_
  erw [draw]
  dsimp only [id]
  erw [Stage.eval_seq, send]
  dsimp only
  erw [Stage.eval_seq, eval_straddleCycles S D hD]
  dsimp only
  erw [bound]
  simp only [List.nil_append, List.append_nil]
  rfl

end BinaryJoltQed.Piop.Stages
