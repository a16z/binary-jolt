import BinaryJoltQed.Piop.Stages.HostedBatchCert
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

## Main results

* `StraddleCycleTables.linkAt_of_ranksAgree`: agreeing ranks give the key link at every draw.
* `straddleCycleGroup_memberFacts`: the member facts of the gather and straddle members.
* `routerCyclesZicclsmStage_cert`: the stage is certified.
* `routerCyclesZicclsmStage_errBound`: its error is $(5t + M + 3)/|F|$.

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

/-- The sum over the cube of a finite sum of polynomials is the sum of their sums. -/
private theorem cubeSum_finsetSum {n : ℕ} {κ : Type} [Fintype κ]
    (p : κ → MvPolynomial (Fin n) F128) :
    Hosted.cubeSum (∑ s, p s) = ∑ s, Hosted.cubeSum (p s) := by
  simp only [Hosted.cubeSum, map_sum]
  exact Finset.sum_comm

/-- The extension of the trace key is the key of the extensions. -/
private theorem mleAt_keyTable (x : NIn) (d : O.Data) (α : KeyCoefficients F128)
    (r : Fin t → F128) :
    mleAt r (D.keyTable x d α) =
      α.combine (mleAt r (cycleTable t (D.code d))) (mleAt r (cycleTable t (D.address x d))) := by
  change mleAt r (fun j => α.kind * D.code d j.val + α.address * D.address x d j.val) = _
  rw [mleAt_add, mleAt_const_mul, mleAt_const_mul]
  rfl

/-- The cube sum of the gather member. -/
private theorem gather_cubeSum (y : StraddleLinkSent NIn occ) (d : O.Data) :
    Hosted.cubeSum (∑ s, onePartProd [cycleTable t (D.gatherWeight s d),
        cycleTable t (D.gatherWord s y.native d)]) =
      ∑ s, ∑ j, cycleTable t (D.gatherWeight s d) j *
        cycleTable t (D.gatherWord s y.native d) j := by
  rw [cubeSum_finsetSum]
  simp only [cubeSum_onePartProd, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    mul_one]

/-- The cube sum of the straddle member of a family. -/
private theorem link_cubeSum (y : StraddleLinkSent NIn occ) (d : O.Data) (s : OccupiedSlot occ) :
    Hosted.cubeSum
        (onePartProd [D.linkWeight s d (y.point s), D.keyTable y.native d (y.coeffs s)]) =
      ∑ j, D.linkWeight s d (y.point s) j * D.keyTable y.native d (y.coeffs s) j := by
  rw [cubeSum_onePartProd]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]

/-- The gather member's value at a cycle point. -/
private theorem gather_value (y : StraddleLinkSent NIn occ) (d : O.Data) (r : Fin t → F128) :
    ∑ s, mleAt r (cycleTable t (D.gatherWeight s d)) *
        mleAt r (cycleTable t (D.gatherWord s y.native d)) =
      MvPolynomial.eval r (∑ s, onePartProd [cycleTable t (D.gatherWeight s d),
        cycleTable t (D.gatherWord s y.native d)]) := by
  simp only [map_sum, eval_onePartProd, List.map_cons, List.map_nil, List.prod_cons,
    List.prod_nil, mul_one]

/-- The straddle member's value at a cycle point. -/
private theorem link_value (y : StraddleLinkSent NIn occ) (d : O.Data) (r : Fin t → F128)
    (s : OccupiedSlot occ) :
    mleAt r (D.linkWeight s d (y.point s)) * (y.coeffs s).combine
        (mleAt r (cycleTable t (D.code d))) (mleAt r (cycleTable t (D.address y.native d))) =
      MvPolynomial.eval r
        (onePartProd [D.linkWeight s d (y.point s), D.keyTable y.native d (y.coeffs s)]) := by
  rw [eval_onePartProd]
  simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one, mleAt_keyTable]

/-- **The member facts of the gather and straddle members**: the input claims are their cube
sums, each member has degree at most two, the terms at the true cells are the members' values at
$r_3$, and the output claims are that the sent cells are true. -/
theorem straddleCycleGroup_memberFacts : (straddleCycleGroup (NIn := NIn) D).MemberFacts :=
  Batch.MemberFacts.ofHonest _ rfl
    (fun y d => ⟨fun h m => by
        cases m with
        | none => exact Eq.trans h.1 (gather_cubeSum D y d).symm
        | some s => exact Eq.trans (h.2 s) (link_cubeSum D y d s).symm,
      fun h => ⟨Eq.trans (h none) (gather_cubeSum D y d),
        fun s => Eq.trans (h (some s)) (link_cubeSum D y d s)⟩⟩)
    (fun _ _ _ _ _ _ => Iff.rfl)
    (fun y d m k => by
      cases m with
      | none =>
        refine (MvPolynomial.degreeOf_sum_le _ _ _).trans (Finset.sup_le fun s _ => ?_)
        exact degreeOf_onePartProd_le _ k
      | some s => exact degreeOf_onePartProd_le _ k)
    (fun y d r m => by
      cases m with
      | none => exact gather_value D y d r
      | some s => exact link_value D y d r s)

variable {N} in
/-- **The hosted stage is certified** when the native routers satisfy their member facts: the
group defers no member, and the record claims pass through. -/
theorem straddleCyclesStage_cert (hN : N.MemberFacts) : (straddleCyclesStage N S D).Cert :=
  (hostExtend_stageWithSide_cert hN (straddleCycleGroup_memberFacts D) (.inr rfl) S).besideKept
    (Batch.stageWithSide_keeps _ _ fun _ _ _ _ _ => rfl) _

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
theorem straddleBindDrawStage_cert : (straddleBindDrawStage N S D).Cert := by
  refine drawStage_cert (fun o d β pre => ?_) fun o d npre => ?_
  · obtain ⟨⟨⟨native, cells⟩, side⟩, records⟩ := pre
    refine ⟨⟨⟨native, side⟩, records⟩, ?_, fun s => ?_⟩
    · change o.2.cells = _ at cells
      rw [cells]
      exact ⟨rfl, rfl, fun _ => rfl⟩
    · change o.2.cells = _ at cells
      rw [cells, mleAt_add, mleAt_const_mul]
      rfl
  · by_cases base : (N.Post o.1 d ∧ S.post o.1 d) ∧ D.RecordsHold o.2.state d
    swap
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => base h.1).trans_le bot_le
    by_cases words : o.2.cells.code = mleAt o.2.r₃ (cycleTable t (D.code d)) ∧
        o.2.cells.address = mleAt o.2.r₃ (cycleTable t (D.address o.2.state.native d)) ∧
        ∀ s, o.2.cells.gatherWord s =
          mleAt o.2.r₃ (cycleTable t (D.gatherWord s o.2.state.native d))
    swap
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => words h.2.1).trans_le bot_le
    obtain ⟨s, hs⟩ : ∃ s, ¬ (o.2.cells.linkWeight s =
          mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) ∧
        o.2.cells.gatherWeight s = mleAt o.2.r₃ (cycleTable t (D.gatherWeight s d))) := by
      by_contra all
      simp only [not_exists, not_not] at all
      exact npre ⟨⟨⟨base.1.1, StraddleCells.ext words.1 words.2.1
        (funext fun s => (all s).1) (funext fun s => (all s).2) (funext words.2.2)⟩,
        base.1.2⟩, base.2⟩
    calc Pr{let b ← $ᵗ StraddleBindDraws occ}[D.BoundHolds N S ⟨o, b⟩ d]
        ≤ Pr{let b ← $ᵗ StraddleBindDraws occ}[o.2.cells.linkWeight s +
            b s * o.2.cells.gatherWeight s =
            mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) +
              b s * mleAt o.2.r₃ (cycleTable t (D.gatherWeight s d))] :=
          prEvent_mono_of_support _ _ _ fun b _ h => by
            have bound := h.2.2 s
            simp only [mleAt_add, mleAt_const_mul] at bound
            exact bound
      _ = Pr{let v ← $ᵗ F128}[o.2.cells.linkWeight s + v * o.2.cells.gatherWeight s =
            mleAt o.2.r₃ (D.linkWeight s d (o.2.state.point s)) +
              v * mleAt o.2.r₃ (cycleTable t (D.gatherWeight s d))] :=
          prob_bindDraws_coord s fun v => _ + v * _ = _ + v * _
      _ ≤ _ := prob_bind_le hs

/-! ## The stage -/

/-- The link claims give the input claims of the hosted batch: the side polynomials, renamed to
the native rounds, are zero exactly when the native ones are. -/
private theorem linkSent_iff (z : StraddleLinkSent NIn occ) (d : O.Data) :
    (linkSendStage N S D).Post z d ↔ (straddleCyclesStage N S D).Pre (z.native, z) d := by
  have side : (∀ i, (hostExtendSide (G := straddleCycleGroup D) S).poly (z.native, z) d i = 0) ↔
      ∀ i, S.poly z.native d i = 0 :=
    forall_congr' fun _ =>
      map_eq_zero_iff _ (MvPolynomial.rename_injective _ (MemberWindow.last _ _).injective)
  exact ⟨fun ⟨⟨⟨pre, sides⟩, gather⟩, sums, records⟩ =>
      ⟨⟨⟨pre, gather, sums⟩, side.mpr sides⟩, records⟩,
    fun ⟨⟨⟨pre, gather, sums⟩, sides⟩, records⟩ => ⟨⟨⟨pre, side.mp sides⟩, gather⟩, sums, records⟩⟩

variable {N} in
/-- **`router.cycles` for `RV64I_Zicclsm` with a declared straddle family is certified** when the
native routers satisfy their member facts. Each block's output claims are the next block's input
claims under the names that it reads. -/
theorem routerCyclesZicclsmStage_cert (hN : N.MemberFacts) :
    (routerCyclesZicclsmStage N S D).Cert :=
  (linkDrawStage_cert N S D).seq
    ((linkSendStage_cert N S D).seq
      ((straddleCyclesStage_cert S D hN).seq (straddleBindDrawStage_cert N S D)
        fun _ _ => Iff.rfl)
      (linkSent_iff N S D))
    fun _ _ => Iff.rfl

variable {N} in
/-- **The error of `router.cycles` with a declared straddle family** is $(5t + M + 3)/|F|$ when
the native batch has $t$ rounds of degree five: $(M + 1)/|F|$ at the link draw, $1/|F|$ at the
batch coefficients, $5/|F|$ at each of the $t$ rounds, whose degree is the native five since the
hosted members have degree two, and $1/|F|$ at the bind. -/
theorem routerCyclesZicclsmStage_errBound (rounds : N.rounds = t)
    (degree : ∀ j, N.degree j = 5) :
    (routerCyclesZicclsmStage N S D).errBound =
      ((5 * t + occ.M + 3 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have hostRounds : (straddleCycleGroup (NIn := NIn) D).rounds = t := rfl
  have merged (j : Fin (max N.rounds (straddleCycleGroup (NIn := NIn) D).rounds)) :
      max (paddedDegree _ N.degree j) (paddedDegree _ (straddleCycleGroup (NIn := NIn) D).degree j)
        = 5 := by
    have native : max N.rounds (straddleCycleGroup (NIn := NIn) D).rounds - N.rounds = 0 := by
      rw [hostRounds, rounds, max_self, Nat.sub_self]
    have hosted : max N.rounds (straddleCycleGroup (NIn := NIn) D).rounds -
        (straddleCycleGroup (NIn := NIn) D).rounds = 0 := by
      rw [hostRounds, rounds, max_self, Nat.sub_self]
    unfold paddedDegree
    rw [dite_eq_left (native ▸ Nat.zero_le _), dite_eq_left (hosted ▸ Nat.zero_le _), degree]
    rfl
  change ((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 +
    (0 + ((hostExtend N (straddleCycleGroup D)).errBound + (Fintype.card F128 : ℝ≥0∞)⁻¹)) = _
  rw [hostExtend_errBound]
  simp only [merged, Finset.sum_const, Finset.card_univ, Fintype.card_fin, hostRounds, rounds,
    max_self, nsmul_eq_mul, Nat.cast_ofNat]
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

end BinaryJoltQed.Piop.Stages
