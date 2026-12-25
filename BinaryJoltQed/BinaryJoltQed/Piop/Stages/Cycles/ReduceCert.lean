import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.HostInput
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Native
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.Cycles.Reduce

/-!
# `reduce.cycles` is certified

This file proves that `cycleReductionStage` is perfectly complete and round-by-round sound,
from the input claims `CycleInputClaims` to the output claims `CycleOutputClaims`, with the
error `(2 + logT · D) / |F|` of `cycleReductionStage_errBound`, and with no hypothesis beyond the
input claims.

The draw of `θ` needs the two facts of `Reduce.Cycles` about its member challenge: true input
claims give true member claims at every `θ` (`afterDraw_of_input`), and false input claims give
them with probability at most `1 / |F|` (`draw_bound`), since a false claim leaves a nonzero
linear form in `θ`. `sumsHold_iff_afterDraw` reads `CycleSumsHold` as those member claims.

The batch needs only the member facts (`Batch.MemberFacts`): each member's polynomial has degree
at most `D` in each cycle variable (`native_degree`, `family_degree`); at the true column values
`C = Trace(r₆, ·)` each native term is its polynomial at `r₆` (`eval_termsPolynomial`), and so is
the family's when the table does not grow, since the trace columns are then all the committed
columns; and the deferred family's weighted value is `β_F` times its value at `r₆`, which the
endpoint claim states (`eval_family`).

## Main definitions

None: `cycleReductionStage` is defined in `Cycles/Reduce.lean`.

## Main statements

* `bytecodeAddressSum_eq`, `mirrorSum_eq_iff`: the bytecode address claim and the mirror
  identities in the form of `Reduce.Cycles`.
* `cycleInputClaims_iff`, `cycleOutputClaims_iff`: the claims are the languages of
  `Reduce.Cycles`.
* `sumsHold_iff_afterDraw`: the claims after the draw are those of `Reduce.Cycles`.
* `cycleDraw_cert`, `cycleBatch_memberFacts`: the draw is certified, and the members satisfy the
  member facts.
* `cycleReductionStage_cert`: `reduce.cycles` is certified.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Reduce.Cycles Hosted
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open CycleBatchMember
open scoped ENNReal

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted)

/-! ## The input claims -/

/-- **The bytecode address sum in the form of `Reduce.Cycles`**: the extension at `a_bc` of the
weighted table `∑_ℓ h_ℓ R_ℓ(q)`, `R_ℓ(q) = ∑_j E_ℓ(j) BcRa(q, j)`. -/
theorem bytecodeAddressSum_eq (x : ConfiguredInput view shape) (d : O.Data) :
    bytecodeAddressSum view shape x d =
      ∑ q, Protocol.eq (pointOf x.base.aBc) (Protocol.bits q) *
        Tables.bytecodeAddressClaim admitted.widths (tableBits view d) (foldOf x.base)
          (Tables.bytecodeCycleWeight (pointOf x.base.r₃) (pointOf x.base.r₄)
            (pointOf x.base.r₅)) q := by
  have groups (g : Tables.BytecodeGroup → F128) :
      ∑ ℓ, g ℓ = g .router + g .read + g .value + g .entry + g .next := by
    change ∑ ℓ ∈ {.router, .read, .value, .entry, .next}, g ℓ = _
    simp only [Finset.mem_insert, Finset.mem_singleton, reduceCtorEq, or_self,
      not_false_eq_true, Finset.sum_insert, Finset.sum_singleton, add_assoc]
  unfold bytecodeAddressSum
  refine Finset.sum_congr rfl fun q _ =>
    congrArg (Protocol.eq (pointOf x.base.aBc) (Protocol.bits q) * ·) ?_
  rw [Tables.bytecodeAddressClaim, groups]
  simp only [Tables.bytecodeWeighted, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [foldOf, Tables.bytecodeCycleWeight]
  ring

/-- **The mirror claim in the form of `Reduce.Cycles`**: the `k`-th mirror claim holds exactly
when the batched mirror residual of its chunk `c` vanishes at `(r₃, u_c)`. -/
theorem mirrorSum_eq_iff (x : ConfiguredInput view shape) (d : O.Data)
    (k : Fin shape.mirror.chunks.card) :
    (mirrorSum view shape x d k = ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
        (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)) ↔
      MvPolynomial.eval
        (Sum.elim (pointOf x.base.r₃) (digitPoint x.base (mirrorIndex shape.mirror k)))
        (OneHotMirror.batchedResidual (Protocol.mirrorFamily admitted.widths (tableBits view d)
          (mirrorIndex shape.mirror k))) = 0 := by
  have terms : termsSum (tableBits view d) (chunkMirrorTerms shape.mirror x.base (Pi.single k 1)) =
      mirrorSum view shape x d k := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [chunkMirrorTerms, List.map_map, ← Fin.sum_univ_def, Finset.sum_eq_single k]
    · have row : sheetZero (tableBits view d j) = tableBits view d j :=
        funext fun y => by simp [sheetZero, y.isLt]
      simp only [Function.comp_apply, Pi.single_eq_same, one_mul, List.map_cons, List.map_nil,
        List.prod_cons, List.prod_nil, mul_one, CycleFactor.table, row, mul_assoc]
    · intro l _ hl
      simp [Pi.single_eq_of_ne hl]
    · simp
  rw [← terms]
  exact mirrorClaim_iff_residualEval admitted shape.mirror x.base (tableBits view d) k

/-- The stage's input record read as an upstream record, through the identity map. -/
private def selfUpstream : Upstream (ConfiguredInput view shape) view shape where
  values x :=
    { x := x.base.x, r₃ := x.base.r₃, variantBits := x.base.claims.variantBits,
      posRa0 := x.base.claims.posRa0, posRa1 := x.base.claims.posRa1,
      shouldBranch := x.base.claims.shouldBranch, r₄ := x.base.r₄, aRam := x.base.aRam,
      ramRaRead := x.base.claims.ramRaRead, r₅ := x.base.r₅, ramRaVal := x.base.claims.ramRaVal,
      inc := x.base.claims.inc, aBc := x.base.aBc, addressClaim := x.base.claims.addressClaim }
  folds x := x.base.folds
  added x := x.added
  family x := x.family

/-- **The named input claims are the input language of `Reduce.Cycles`**
(`Reduce.Cycles.InputClaimsHold`), by `Reduce.Cycles.reduceCycles_input_claims_iff`. -/
theorem cycleInputClaims_iff (x : ConfiguredInput view shape) (d : O.Data) :
    CycleInputClaims view shape x d ↔ InputClaimsHold view shape x d := by
  have opening : InputClaimsHold view shape x d ↔ _ :=
    reduceCycles_input_claims_iff view shape (selfUpstream view shape) x d
  refine Iff.trans ?_ opening.symm
  have address := bytecodeAddressSum_eq view shape x d
  have mirror := mirrorSum_eq_iff view shape x d
  exact ⟨fun h => ⟨⟨h.address.trans address, h.ramRaRead, h.ramRaVal, h.variantBits, h.pos₀,
      h.pos₁, h.shouldBranch, h.inc⟩, h.added, h.family, fun k => (mirror k).1 (h.mirror k)⟩,
    fun ⟨⟨a, b, c, e, f, g, k, l⟩, m, n, p⟩ =>
      ⟨a.trans address.symm, b, c, e, f, g, k, l, m, n, fun k => (mirror k).2 (p k)⟩⟩

/-- **The named output claims are the output language of `Reduce.Cycles`**. -/
theorem cycleOutputClaims_iff (out : CyclesOutput view shape) (d : O.Data) :
    CycleOutputClaims view shape out d ↔ (out, d) ∈ outputLanguage view shape :=
  ⟨fun h => ⟨funext h.columns, h.deferred, h.endpoint⟩,
    fun h => ⟨congrFun h.1, h.2.1, h.2.2⟩⟩

/-! ## The draw -/

/-- The digit-zero correction of a position chunk is `eq` at the slice of the slot point and the
zero point. -/
private theorem eqIndex_slice {n : ℕ} (v : Vector F128 n) (l w : ℕ) :
    Exec.eqIndex (Exec.slicePt v.toArray l w) 0 =
      Protocol.eq (EvalContext.slice (pointOf v) l w) (fun _ => 0) := by
  have hv : v.toArray = Array.ofFn (pointOf v) :=
    Array.ext (by simp) fun i _ _ => by simp [pointOf]
  rw [hv, Exec.slicePt_ofFn, Exec.eqIndex_ofFn, EvalContext.eqAt]
  congr 1
  funext i
  simp [Protocol.bits]

/-- The bits-reduction claim is the third native input of `Reduce.Cycles`. -/
private theorem bits_claim {live : Bool} (x : ConfiguredInput view shape)
    (θ : CycleCoefficients shape) :
    nativeInputs x θ.toChallenge 2 = (bitsReduction : CycleBatchMember live).claim x θ := by
  change bitsReductionInput x.base θ.δ + ∑ i, θ.κ i * (x.added i).value = _
  simp only [bitsReductionInput, eqIndex_slice]
  rfl

/-- Without a live family record there are no tensor claims. -/
private theorem familySize_eq_zero (h : shape.familyCount.isSome ≠ true) :
    familySize shape = 0 := by
  unfold familySize
  cases hc : shape.familyCount <;> simp_all

/-- **The claims after the draw are those of `Reduce.Cycles`** (`Reduce.Cycles.afterDraw`): each
member's claim is its sum over the cycles exactly when the four native residuals and the tensor
residual `∑_i γ_{F,i} (∑_j ∑_z ω_i(j, z) Cells(j, z) − t_i)` vanish. -/
theorem sumsHold_iff_afterDraw (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (d : O.Data) :
    CycleSumsHold view shape ⟨x, θ⟩ d ↔ (x, d) ∈ afterDraw view shape θ.toChallenge := by
  have native (i : Fin 4) {v : F128} (hv : v = nativeInputs x θ.toChallenge i) :
      v = termsSum (view.traceRow d) (nativeTerms x θ.toChallenge i) ↔
        nativeResidual x d θ.toChallenge i = 0 :=
    hv ▸ eq_comm.trans sub_eq_zero.symm
  have tensor : ∑ i, θ.γF i * (x.family i).value =
      cubeSum (familyPolynomial view x.family θ.γF d) ↔
      ∑ i, θ.γF i * ((∑ j, ∑ z, (x.family i).weight j z * view.cells d j z) -
        (x.family i).value) = 0 := by
    rw [cube_family, eq_comm, ← sub_eq_zero]
    simp only [mul_sub, Finset.sum_sub_distrib]
  rw [afterDraw_iff]
  constructor
  · intro h
    refine ⟨fun i => ?_, ?_⟩
    · fin_cases i
      · exact (native 0 rfl).1 ((h bytecodeRead).trans (cube_terms _ _))
      · exact (native 1 rfl).1 ((h ramAddress).trans (cube_terms _ _))
      · exact (native 2 (bits_claim view shape x θ).symm).1
          ((h bitsReduction).trans (cube_terms _ _))
      · exact (native 3 rfl).1 ((h chunkMirror).trans (cube_terms _ _))
    · by_cases live : shape.familyCount.isSome = true
      · exact tensor.1 (h (family live))
      · show ∑ i : Fin (familySize shape), _ = 0
        exact Finset.sum_eq_zero fun i _ => (Nat.not_lt_zero i.val
          (lt_of_lt_of_eq i.isLt (familySize_eq_zero shape live))).elim
  · rintro ⟨hn, ht⟩ m
    cases m with
    | bytecodeRead => exact ((native 0 rfl).2 (hn 0)).trans (cube_terms _ _).symm
    | ramAddress => exact ((native 1 rfl).2 (hn 1)).trans (cube_terms _ _).symm
    | bitsReduction =>
      exact ((native 2 (bits_claim view shape x θ).symm).2 (hn 2)).trans (cube_terms _ _).symm
    | chunkMirror => exact ((native 3 rfl).2 (hn 3)).trans (cube_terms _ _).symm
    | family _ => exact tensor.2 ht

/-- **The draw of `θ` is certified** with error `1 / |F|`: true input claims give the claims after
the draw at every `θ` (`Reduce.Cycles.afterDraw_of_input`), and false input claims give them with
probability at most `1 / |F|` (`Reduce.Cycles.draw_bound`). -/
theorem cycleDraw_cert : (cycleDraw view shape).Cert := by
  refine drawStage_cert (fun x d θ pre => ?_) fun x d bad => ?_
  · exact (sumsHold_iff_afterDraw view shape x θ d).2
      (afterDraw_of_input x d ((cycleInputClaims_iff view shape x d).1 pre) _)
  · rw [← SampleableType.prEvent_uniformSample_equiv (CycleCoefficients.equiv shape)]
    exact (prEvent_mono _ _ _ fun c h => (sumsHold_iff_afterDraw view shape x _ d).1 h).trans
      (draw_bound (x, d) fun h => bad ((cycleInputClaims_iff view shape x d).2 h))

/-! ## The members -/

section Terms

variable {view shape} {live : Bool} (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
  (r₆ : Fin admitted.logT → F128) (C : Fin view.traceColumns → F128)

/-- A product of chunk factors over a list of chunks is the product over `Fin n`. -/
private theorem factors_prod {n : ℕ} (f : Fin n → CycleFactor admitted view.traceColumns) :
    (((List.finRange n).map f).map (CycleFactor.valueAt r₆ C)).prod =
      ∏ c, (f c).valueAt r₆ C := by
  rw [List.map_map, Fin.prod_univ_def]
  rfl

/-- The value of a list of factor terms is the sum of the term values over `Fin n`. -/
private theorem terms_sum {n : ℕ} (f : Fin n → FactorTerm admitted view.traceColumns) :
    termsValueAt r₆ C ((List.finRange n).map f) = ∑ i, (f i).valueAt r₆ C := by
  rw [termsValueAt, List.map_map, Fin.sum_univ_def]
  rfl

/-- The terms of `Reduce.Cycles`'s bytecode read-cycle member at `(r₆, C)` are the bytecode
member's term `(∑_ℓ h_ℓ E_ℓ(r₆)) ∏_c Chunk_c(u_c, C)`. -/
private theorem bytecode_term :
    termsValueAt r₆ C (bytecodeReadCycleTerms x.base) =
      (bytecodeRead : CycleBatchMember live).term x θ r₆ C := by
  simp only [termsValueAt, bytecodeReadCycleTerms, bytecodeChunkFactors, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons,
    factors_prod, CycleFactor.valueAt, term]
  ring

/-- The terms of `Reduce.Cycles`'s RAM address-product member at `(r₆, C)` are the RAM address
member's term `(γ₀ eq(r₄, r₆) + γ₁ eq(r₅, r₆)) ∏_c Chunk_c(u_c, C)`. -/
private theorem ram_term :
    termsValueAt r₆ C (ramRaProductTerms x.base θ.γ) =
      (ramAddress : CycleBatchMember live).term x θ r₆ C := by
  simp only [termsValueAt, ramRaProductTerms, ramChunkFactors, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons, factors_prod,
    CycleFactor.valueAt, term]
  ring

/-- The bits-reduction terms of `Reduce.Cycles` and its added-claim terms at `(r₆, C)` are
together the bits member's term, the `δ`-combination of the column reads plus `∑_i κ_i` times
the added claims' column combinations. -/
private theorem bits_term :
    termsValueAt r₆ C (bitsReductionTerms x.base θ.δ ++ addedClaimTerms x.base x.added θ.κ) =
      (bitsReduction : CycleBatchMember live).term x θ r₆ C := by
  simp only [termsValueAt, List.map_append, List.sum_append, bitsReductionTerms,
    addedClaimTerms, List.map_flatMap, sum_flatMap_fin, List.map_map, ← Fin.sum_univ_def,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Function.comp_def,
    FactorTerm.valueAt, List.prod_cons, List.prod_nil, CycleFactor.valueAt, term,
    Finset.mul_sum]
  exact congrArg₂ (· + ·) (Finset.sum_congr rfl fun _ _ => by ring)
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring)

/-- The chunk-mirror terms of `Reduce.Cycles` at `(r₆, C)` are the mirror member's term
`eq(r₃, r₆) ∑_k μ_k Chunk_{c_k}(u_{c_k}, C) Flip_{c_k}(u_{c_k}, C)`. -/
private theorem mirror_term :
    termsValueAt r₆ C (chunkMirrorTerms shape.mirror x.base θ.μ) =
      (chunkMirror : CycleBatchMember live).term x θ r₆ C := by
  rw [chunkMirrorTerms, terms_sum, term, Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => ?_
  simp only [FactorTerm.valueAt, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    CycleFactor.valueAt]
  ring

end Terms

/-- Without growth the trace columns are all the committed columns, so the family's term at the
true column values is its value at the point. -/
private theorem family_terminal {n : ℕ} (claims : Fin n → TensorClaim view) (γ : Fin n → F128)
    (d : O.Data) (r : Fin admitted.logT → F128) (hg : view.grows = false) :
    familyTerm view claims γ r (columnValuesAt view r d) =
      MvPolynomial.eval r (familyPolynomial view claims γ d) := by
  have hs : view.logTraceSheets = view.logCommittedSheets :=
    le_antisymm view.trace_le (by simpa [SizedTable.grows] using hg)
  have hw : view.traceColumns = 256 * 2 ^ view.logCommittedSheets := by
    rw [SizedTable.traceColumns, hs]
  rw [eval_family]
  refine Finset.sum_congr rfl fun i _ => congrArg (γ i * ·) ?_
  exact (finCongr hw).sum_comp (fun z => EvalContext.mleAt r
    (fun j => (claims i).weight j z) * committedValuesAt view r d z)

/-- The family is deferred exactly when it is live and the table grows. -/
private theorem deferred_family (h : shape.familyCount.isSome = true) :
    cycleDeferred view shape = some (family h) ↔ view.grows = true := by
  by_cases hg : view.grows = true <;> simp [cycleDeferred, familyDeferred, h, hg]

/-- Some member defers exactly when the family defers. -/
private theorem deferred_isSome :
    (cycleDeferred view shape).isSome = familyDeferred view shape := by
  unfold cycleDeferred
  split <;> simp_all

/-- Only the family member defers, and only when the family defers. -/
private theorem eq_family_of_deferred {m : CycleBatchMember shape.familyCount.isSome}
    (hm : cycleDeferred view shape = some m) :
    ∃ h, m = family h ∧ familyDeferred view shape = true := by
  unfold cycleDeferred at hm
  split at hm
  · exact ⟨_, (Option.some_inj.mp hm).symm, by assumption⟩
  · exact absurd hm (by simp)

/-- **At the true column values each member that does not defer has its polynomial's value at
`r₆` as its term.** -/
private theorem term_eq_eval (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (d : O.Data) (r : Fin admitted.logT → F128) (m : CycleBatchMember shape.familyCount.isSome)
    (nd : cycleDeferred view shape ≠ some m) :
    m.term x θ r (columnValuesAt view r d) = MvPolynomial.eval r (m.summand view x θ d) := by
  cases m with
  | bytecodeRead => exact (bytecode_term x θ r _).symm.trans (eval_termsPolynomial view d r _).symm
  | ramAddress => exact (ram_term x θ r _).symm.trans (eval_termsPolynomial view d r _).symm
  | bitsReduction => exact (bits_term x θ r _).symm.trans (eval_termsPolynomial view d r _).symm
  | chunkMirror => exact (mirror_term x θ r _).symm.trans (eval_termsPolynomial view d r _).symm
  | family h =>
    exact family_terminal view _ _ d r (Bool.not_eq_true _ ▸ mt (deferred_family view shape h).2 nd)

/-- **The members of `cycleBatch` satisfy the member facts.** Each member's polynomial has degree
at most `D` in each cycle variable; the claims are the cycle sums by the definition of
`CycleSumsHold`; at the true column values `C = Trace(r₆, ·)` each member that does not defer has
its polynomial's value at `r₆` as its term (the family's only when the table does not grow); and
the deferred family's weighted value is `β_F` times its value at `r₆`, which the endpoint claim
states. -/
theorem cycleBatch_memberFacts : (cycleBatch view shape).MemberFacts where
  degree_le x d m k := by
    cases m with
    | bytecodeRead => exact native_degree x.claims x.value.toChallenge d 0 k
    | ramAddress => exact native_degree x.claims x.value.toChallenge d 1 k
    | bitsReduction => exact native_degree x.claims x.value.toChallenge d 2 k
    | chunkMirror => exact native_degree x.claims x.value.toChallenge d 3 k
    | family _ => exact (family_degree view _ _ d k).trans (le_trans (by decide) (le_max_left _ _))
  claim_of_pre _ _ h := h
  pre_of_claim _ _ h := h
  honest_term x d r m _ nd := term_eq_eval view shape x.claims x.value d r m nd
  honest_post x d r β _ := by
    refine ⟨fun _ => rfl, Option.isSome_map.trans (Option.isSome_map.trans
      (deferred_isSome view shape)), fun ep hep => ?_⟩
    obtain ⟨m, hm, rfl⟩ := Option.mem_map.mp hep
    obtain ⟨m, hd, rfl⟩ := Option.mem_map.mp hm
    obtain ⟨h, rfl, -⟩ := eq_family_of_deferred view shape hd
    show β (family h) * MemberWindow.full.idleScale r *
        MvPolynomial.eval r (familyPolynomial view x.claims.family x.value.γF d) =
      familyWeight β * familyGrowthValue view x.claims.family x.value.γF r d
    rw [MemberWindow.idleScale_full, mul_one]
    unfold familyWeight
    rw [dite_eq_left_of_eq_true (eq_true h)]
    exact congrArg (β (family h) * ·) (eval_family _ _ d r)
  term_of_post x d r β sent residual post m nd := by
    rw [show sent = columnValuesAt view r d from funext post.columns]
    exact term_eq_eval view shape x.claims x.value d r m nd
  residual_of_post x d r β sent residual post m hm := by
    obtain ⟨h, rfl, deferred⟩ := eq_family_of_deferred view shape hm
    obtain ⟨ρ, rfl⟩ := Option.isSome_iff_exists.mp
      (Option.isSome_map.symm.trans (post.deferred.trans deferred))
    have endpoint := post.endpoint _ rfl
    change ρ = familyWeight β * familyGrowthValue view x.claims.family x.value.γF r d at endpoint
    show some ρ = some (β (family h) * MemberWindow.full.idleScale r *
      MvPolynomial.eval r (familyPolynomial view x.claims.family x.value.γF d))
    rw [endpoint, MemberWindow.idleScale_full, mul_one]
    unfold familyWeight
    rw [dite_eq_left_of_eq_true (eq_true h)]
    exact congrArg (fun v => some (β (family h) * v)) (eval_family _ _ d r).symm

/-- **`reduce.cycles` is certified** from the input claims `CycleInputClaims` to the output
claims `CycleOutputClaims` (`cycleReductionStage_pre`, `cycleReductionStage_post`), with the error
of `cycleReductionStage_errBound` and no hypothesis beyond the input claims: from true input
claims every honest run accepts with the true column values and, when the family defers, the true
endpoint; from false input claims a run ends with true output claims only through a bad draw of
`θ` or a bad challenge of the batch. -/
theorem cycleReductionStage_cert : (cycleReductionStage view shape).Cert :=
  Stage.Cert.seq (input := id) (cycleDraw_cert view shape)
    ((cycleBatch view shape).stage_cert (cycleBatch_memberFacts view shape)) fun _ _ => Iff.rfl

end BinaryJoltQed.Piop.Stages
