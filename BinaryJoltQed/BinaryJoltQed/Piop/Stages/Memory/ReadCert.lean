import BinaryJoltQed.Piop.Memory.Read.Proofs.DrawBounds
import BinaryJoltQed.Piop.Memory.Read.Proofs.MemberClaims
import BinaryJoltQed.Piop.Stages.BatchCert
import BinaryJoltQed.Piop.Stages.Memory.Read

/-!
# `memory.read` is certified

This file proves that the stage `memoryReadStage` is perfectly complete and round-by-round
sound, from the six input claims `Memory.Read.InputHolds` to the claims that the seven sent values
are the openings at their points (`Memory.Read.outputLanguage`). The error is `a / |F|` at the
draw of `(τ, γ, γ_p)`, `1 / |F|` at the batching coefficients and `3 / |F|` at each of the
`a + t` rounds: in total `(4a + 3t + 1) / |F|`.

The draw charges `a / |F|`: a false register claim survives `γ` with probability at most
`1 / |F|`, a false RAM claim or a nonzero `P(p, r₃)` survives `γ_p` with probability at most
`1 / |F|`, and a nonzero output residual survives `τ` with probability at most `a / |F|`. The batch
needs only the member facts: each member is a product of three multilinear extensions on its
window, its sum over the window's cube is its sum over all rounds, because its factor tables
vanish where an idle coordinate is `1` (`lowAddressZero`, `cycleZero`), and at the batch point it
is its term at the openings.

As in `Memory/Read.lean`, the output claims leave out `RamMirrorPending`, the claim that the
one-hot mirror residuals of the RAM chunks, with their cycle variables set to `r₃`, vanish at the
chunk slices of `a_ram`; the mirror check of `reduce.cycles` consumes it.

## Main definitions

None: the stage `memoryReadStage` is defined in `Memory/Read.lean`.

## Main statements

* `readBatch_memberFacts`: the members of `readBatch` satisfy `Batch.MemberFacts`.
* `readDraw_cert`: the draw of `(τ, γ, γ_p)` is certified with error `a / |F|`.
* `memoryRead_cert`: `memory.read` is certified.

## Implementation notes

The members' sums over the cube and their values at the batch point come from the lemmas of
`Piop.Memory.Read.Proofs`, which are stated for a port plan; this file reads them at the empty
plan (`emptyHooks`), where the factor tables of `Memory.Read.readFactors` are those of
`ReadMember.factors`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Memory.Read hiding readBatch
open scoped ENNReal Matrix

section Members

variable (config : ReadConfig) {O : OracleBundle} (bitsOf : O.Data → ReadBits config)

/-- At the empty port plan a member of `Memory.Read` is the product of its three native factors. -/
private theorem memberValue_empty (bits : ReadBits config) (d : O.Data) (p : Fin 6 → F128)
    (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128)
    (e : (BooleanPoint config → F128) → F128) (j : Fin 3) :
    memberValue e (readFactors config (emptyHooks config O) bits d p r₃ τ γ ((), γp) j) =
      ∏ i, e (memberFactors config bits p r₃ τ γ γp j i) := by
  rw [memberValue, Fin.prod_univ_three]
  erw [Fin.sum_univ_one]
  simp only [readFactors, empty_member_factors]
  rfl

/-- The three factors of member `j` at a point `(a_ram, r₄)` give the member's share of
`terminalClaim`. -/
private theorem product_terminal (bits : ReadBits config) (d : O.Data) (p : Fin 6 → F128)
    (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128)
    (j : Fin 3) (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128) :
    terminalClaim config p r₃ τ γ (Pi.single j 1) aRam r₄ (trueValues config bits p γp aRam r₄) =
      ∏ i, cubeValue (Fin.append aRam r₄) (memberFactors config bits p r₃ τ γ γp j i) := by
  have h := terminal_memberValue config (emptyHooks config O) bits d p r₃ τ γ ((), γp)
    (Pi.single j 1) aRam r₄
  simp only [single_dotProduct, one_mul, memberValue_empty, protectionCoefficient,
    portTrueValues_empty, portRamClaim_empty, mul_zero, add_zero] at h
  exact h.symm

/-- A member's value at the batch point is the product of its factors' extensions at its padded
point. -/
private theorem memberValue_factors (x : WithValue (ReadInput config) (ReadDraws config))
    (d : O.Data) (r : Fin (config.logKRam + config.logT) → F128) (m : ReadMember) :
    (readBatch config bitsOf).memberValue x d r m =
      ∏ i, cubeValue ((ReadMember.window config m).padPoint ((ReadMember.window config m).point r))
        (ReadMember.factors config x (bitsOf d) m i) :=
  ((ReadMember.window config m).eval_tableProduct _ _).trans
    (Finset.prod_congr rfl fun _ _ => (cubeValue_eq_eval_MLE _ _).symm)

/-- The registers member's padded point: `a_ram` with its low `a − 5` coordinates set to `0`,
then `r₄`. -/
private theorem padPoint_registers (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .registers).padPoint ((ReadMember.window config .registers).point r) =
      Fin.append (fun i => if i.val < config.logKRam - 5 then 0 else r (Fin.castAdd config.logT i))
        fun i => r (Fin.natAdd config.logKRam i) := by
  funext j
  simp only [MemberWindow.padPoint_point, ReadMember.mem_idle_registers]
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simp only [Fin.append_left, Fin.val_castAdd]
  · simp only [Fin.append_right, Fin.val_natAdd]
    exact ite_eq_right (by omega)

/-- The RAM member's padded point is the batch point. -/
private theorem padPoint_ram (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .ram).padPoint ((ReadMember.window config .ram).point r) =
      Fin.append (fun i => r (Fin.castAdd config.logT i))
        fun i => r (Fin.natAdd config.logKRam i) := by
  funext j
  rw [MemberWindow.padPoint_point]
  split_ifs with hj
  · exact ((ReadMember.window config .ram).mem_idle.mp hj j rfl).elim
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · rw [Fin.append_left]
  · rw [Fin.append_right]

/-- The output check's padded point: `a_ram`, then `0`. -/
private theorem padPoint_output (r : Fin (config.logKRam + config.logT) → F128) :
    (ReadMember.window config .output).padPoint ((ReadMember.window config .output).point r) =
      Fin.append (fun i => r (Fin.castAdd config.logT i)) 0 := by
  funext j
  simp only [MemberWindow.padPoint_point, ReadMember.mem_idle_output]
  refine Fin.addCases (fun i => ?_) (fun i => ?_) j
  · simp only [Fin.append_left, Fin.val_castAdd]
    exact ite_eq_right (by omega)
  · simp only [Fin.append_right, Fin.val_natAdd, Pi.zero_apply]
    exact ite_eq_left (by omega)

/-- The honest values give each member its value at the batch point as its term. -/
private theorem term_honest (x : WithValue (ReadInput config) (ReadDraws config)) (d : O.Data)
    (r : Fin (config.logKRam + config.logT) → F128) (m : ReadMember) :
    let B := readBatch config bitsOf
    B.term x (B.points x r) (B.honestSent x (B.points x r) d) m = B.memberValue x d r m := by
  intro B
  rw [memberValue_factors]
  cases m with
  | registers =>
    rw [padPoint_registers]
    refine Eq.trans ?_ (product_terminal config (bitsOf d) d x.claims.p x.claims.r₃ x.value.τ
      x.value.γ x.value.γp 0 _ _)
    have high (i : Fin 5) : ¬ (Fin.cast (Nat.sub_add_cancel config.ramBound)
        (Fin.natAdd (config.logKRam - 5) i)).val < config.logKRam - 5 := by
      simp only [Fin.val_cast, Fin.val_natAdd]
      omega
    have point : registerPoint (config := config)
        (fun i => if i.val < config.logKRam - 5 then 0 else r (Fin.castAdd config.logT i)) =
          registerPoint fun i => r (Fin.castAdd config.logT i) :=
      funext fun i => ite_eq_right (high i)
    have weight : registerPlacementWeight (config := config)
        (fun i => if i.val < config.logKRam - 5 then 0 else r (Fin.castAdd config.logT i)) = 1 :=
      Finset.prod_eq_one fun i _ => by
        by_cases h : i.val < config.logKRam - 5 <;> simp [h]
    simp only [B, readBatch, terminalClaim, trueValues, point, weight, Pi.single_eq_same, ne_eq,
      Fin.reduceEq, not_false_eq_true, Pi.single_eq_of_ne, zero_mul, add_zero, one_mul]
  | ram =>
    rw [padPoint_ram]
    refine Eq.trans ?_ (product_terminal config (bitsOf d) d x.claims.p x.claims.r₃ x.value.τ
      x.value.γ x.value.γp 1 _ _)
    simp only [B, readBatch, terminalClaim, Pi.single_eq_same, ne_eq, Fin.reduceEq,
      not_false_eq_true, Pi.single_eq_of_ne, zero_mul, add_zero, zero_add, one_mul]
  | output =>
    rw [padPoint_output]
    refine Eq.trans ?_ (product_terminal config (bitsOf d) d x.claims.p x.claims.r₃ x.value.τ
      x.value.γ x.value.γp 2 _ _)
    have weight : outputPlacementWeight (config := config) 0 = 1 := by
      simp [outputPlacementWeight]
    simp only [B, readBatch, terminalClaim, trueValues, weight, Pi.single_eq_same, ne_eq,
      Fin.reduceEq, not_false_eq_true, Pi.single_eq_of_ne, zero_mul, zero_add, one_mul]

/-- At the empty port plan no port writes. -/
private theorem no_writes (d : O.Data) (k : Fin (2 ^ config.logKRam)) (i : Fin 64)
    (j : Fin (2 ^ config.logT)) : portWrites config (emptyHooks config O) d k i j = 0 :=
  Fin.sum_univ_zero _

/-- **The registers member's sum** is `γ₀ Rs1(p, r₃) + γ₁ Rs2(p, r₃) + γ₂ RdPre(p, r₃)`. -/
private theorem cubeSum_registers (x : WithValue (ReadInput config) (ReadDraws config))
    (d : O.Data) :
    Hosted.cubeSum ((readBatch config bitsOf).summand x d .registers) =
      x.value.γ 0 * twoPartValue x.claims.p x.claims.r₃
          (Tables.rs1 config.widths (readFieldTable (bitsOf d)) config.pub) +
        x.value.γ 1 * twoPartValue x.claims.p x.claims.r₃
          (Tables.rs2 config.widths (readFieldTable (bitsOf d)) config.pub) +
        x.value.γ 2 * twoPartValue x.claims.p x.claims.r₃
          (Tables.rdPre config.widths (readFieldTable (bitsOf d)) config.pub) := by
  refine ((ReadMember.window config .registers).cubeSum_tableProduct _ fun z j hj one => ?_).trans
    ((Finset.sum_congr rfl fun z _ => (memberValue_empty config (bitsOf d) d x.claims.p
      x.claims.r₃ x.value.τ x.value.γ x.value.γp (fun f => f z) 0).symm).trans
        (registers_cube_sum config (emptyHooks config O) (bitsOf d) d _ _ _ _ ((), x.value.γp)))
  rw [ReadMember.mem_idle_registers] at hj
  have zero : lowAddressZero z = 0 := ite_eq_right fun low => by
    have := low ⟨j.val, by omega⟩ hj
    rw [show Fin.castAdd config.logT ⟨j.val, _⟩ = j from Fin.ext rfl, one] at this
    exact absurd this (by decide)
  rw [Fin.prod_univ_three]
  change lowAddressZero z * _ * _ * _ = 0
  rw [zero, zero_mul, zero_mul, zero_mul]

/-- **The RAM member's sum** is `RamRead(p, r₃) + γ_p P(p, r₃)`. -/
private theorem cubeSum_ram (x : WithValue (ReadInput config) (ReadDraws config)) (d : O.Data) :
    Hosted.cubeSum ((readBatch config bitsOf).summand x d .ram) =
      twoPartValue x.claims.p x.claims.r₃
          (Tables.ramRead config.widths (readFieldTable (bitsOf d)) config.pub) +
        x.value.γp * twoPartValue x.claims.p x.claims.r₃ (protectedResidual config (bitsOf d)) := by
  let hooks := emptyHooks config O
  have reads (k j) : (∑ accessor, hooks.readTable ((), x.value.γp) accessor d k j) = 0 :=
    Fin.sum_univ_zero _
  have read : portRamRead config hooks (bitsOf d) d =
      Tables.ramRead config.widths (readFieldTable (bitsOf d)) config.pub := by
    funext i j
    simp only [portRamRead, portRamVal, hooks, no_writes, mul_zero, Finset.sum_const_zero,
      add_zero]
    rfl
  have protection : combinedProtectionResidual config hooks (bitsOf d) d x.claims.p x.claims.r₃ =
      fun _ => twoPartValue x.claims.p x.claims.r₃ (protectedResidual config (bitsOf d)) := by
    funext k
    simp only [combinedProtectionResidual, portWriteResidual, twoPartValue, hooks, no_writes,
      mul_zero, Finset.sum_const_zero, add_zero]
  have constant (q : Fin config.logKRam → F128) (c : F128) : mleAt q (fun _ => c) = c :=
    cubeValue_const q c
  refine ((ReadMember.window config .ram).cubeSum_tableProduct _ fun z j hj _ =>
    ((ReadMember.window config .ram).mem_idle.mp hj j rfl).elim).trans
      ((Finset.sum_congr rfl fun z _ => (memberValue_empty config (bitsOf d) d x.claims.p
        x.claims.r₃ x.value.τ x.value.γ x.value.γp (fun f => f z) 1).symm).trans ?_)
  rw [ram_cube_sum config hooks (bitsOf d) d _ _ _ _ ((), x.value.γp)
    fun _ accessor => accessor.elim0, read, protection]
  simp only [reads, zero_mul, Finset.sum_const_zero, add_zero, protectionCoefficient, constant]

/-- **The output check's sum** is `Σ_k eq(τ, k) IoMask(k) (RamFinal(k, p) + ValIo(k, p))`. -/
private theorem cubeSum_output (x : WithValue (ReadInput config) (ReadDraws config))
    (d : O.Data) :
    Hosted.cubeSum ((readBatch config bitsOf).summand x d .output) =
      mleAt x.value.τ (outputResidual config (bitsOf d) x.claims.p) := by
  have residual : portOutputResidual config (emptyHooks config O) (bitsOf d) d x.claims.p =
      outputResidual config (bitsOf d) x.claims.p := by
    funext k
    simp only [portOutputResidual, portRamFinal, no_writes, Finset.sum_const_zero, add_zero]
    rfl
  refine ((ReadMember.window config .output).cubeSum_tableProduct _ fun z j hj one => ?_).trans
    ((Finset.sum_congr rfl fun z _ => (memberValue_empty config (bitsOf d) d x.claims.p
      x.claims.r₃ x.value.τ x.value.γ x.value.γp (fun f => f z) 2).symm).trans
        ((outputs_cube_sum config (emptyHooks config O) (bitsOf d) d _ _ _ _ ((), x.value.γp)).trans
          (congrArg _ residual)))
  rw [ReadMember.mem_idle_output] at hj
  have zero : cycleZero z = 0 := ite_eq_right fun low => by
    have := low ⟨j.val - config.logKRam, by omega⟩
    rw [show Fin.natAdd config.logKRam ⟨j.val - config.logKRam, _⟩ = j from
      Fin.ext (by simp only [Fin.val_natAdd]; omega), one] at this
    exact absurd this (by decide)
  rw [Fin.prod_univ_three]
  change _ * cycleZero z * _ * _ = 0
  rw [zero, mul_zero, zero_mul, zero_mul]

/-- **The members of `readBatch` satisfy `MemberFacts`.** No member defers, and true output
claims say that the sent values are the true openings. Each member is the product of three
multilinear extensions, so it has degree at most three in each variable. Its sum over its
window's cube is its sum over all rounds, which `registers_cube_sum`, `ram_cube_sum` and
`outputs_cube_sum` give at the empty port plan, and `ReadSumsHold` says exactly that the claims
are these sums. At the batch point it is its term at the true openings, by
`terminal_memberValue`. -/
theorem readBatch_memberFacts : (readBatch config bitsOf).MemberFacts :=
  .ofHonest _ rfl
    (fun x d => ⟨fun pre m => by
        cases m
        exacts [pre.registers.trans (cubeSum_registers config bitsOf x d).symm,
          pre.ram.trans (cubeSum_ram config bitsOf x d).symm,
          pre.output.symm.trans (cubeSum_output config bitsOf x d).symm],
      fun h => ⟨(h .registers).trans (cubeSum_registers config bitsOf x d),
        (h .ram).trans (cubeSum_ram config bitsOf x d),
        ((h .output).trans (cubeSum_output config bitsOf x d)).symm⟩⟩)
    (fun _ _ _ _ _ _ => Iff.rfl)
    (fun _ _ _ k => (MemberWindow.degreeOf_tableProduct_le _ _ k).trans (Fintype.card_fin 3).le)
    (term_honest config bitsOf)

end Members

/-! ## The draw and the stage -/

section Block

variable {O : OracleBundle} (admitted : Admitted) (bitsOf : O.Data → BitTable admitted)

/-- One bad register, RAM or output claim makes the claims after the draws true with probability
at most `a / |F|`: the registers claim through `γ` with probability at most `1 / |F|`, the RAM
claim through `γ_p` with probability at most `1 / |F|`, and the output claims through `τ` with
probability at most `a / |F|`. -/
private theorem readDraw_bound (x : InputStatement admitted) (bits : BitTable admitted)
    (bad : ¬ InputHolds admitted x bits) :
    Pr{let drawn ← $ᵗ (ReadDraws (ReadConfig.native admitted))}[
      ReadSumsHold (ReadConfig.native admitted) ⟨x, drawn⟩ bits] ≤
        ((ReadConfig.native admitted).logKRam : ℝ≥0∞) / Fintype.card F128 := by
  have small : (Fintype.card F128 : ℝ≥0∞)⁻¹ ≤
      ((ReadConfig.native admitted).logKRam : ℝ≥0∞) / Fintype.card F128 := by
    have : 1 ≤ (ReadConfig.native admitted).logKRam := le_trans (by decide) admitted.dims.ram.1
    rw [← one_div]
    exact ENNReal.div_le_div_right (by exact_mod_cast this) _
  rw [← SampleableType.prEvent_uniformSample_equiv (ReadDraws.equiv _)]
  let reads : Fin 3 → F128 := ![x.rs1Value, x.rs2Value, x.rdPreValue]
  let values : Fin 3 → F128 := ![
    twoPartValue x.p x.r₃ (Tables.rs1 admitted.widths (fieldTable bits) admitted.pub),
    twoPartValue x.p x.r₃ (Tables.rs2 admitted.widths (fieldTable bits) admitted.pub),
    twoPartValue x.p x.r₃ (Tables.rdPre admitted.widths (fieldTable bits) admitted.pub)]
  by_cases registers : reads = values
  · by_cases ram : x.ramReadValue = twoPartValue x.p x.r₃
        (Tables.ramRead admitted.widths (fieldTable bits) admitted.pub) ∧
      twoPartValue x.p x.r₃ (protectedResidual (ReadConfig.native admitted) bits) = 0
    · have outputs : ¬ ∀ k, outputResidual (ReadConfig.native admitted) bits x.p k = 0 :=
        fun outputs => bad ⟨congrFun registers 0, congrFun registers 1, congrFun registers 2,
          ram.1, ram.2, outputs⟩
      refine (prEvent_mono _ _ _ fun y h =>
        (h.output : mleAt y.1 (outputResidual (ReadConfig.native admitted) bits x.p) = 0)).trans ?_
      rw [SampleableType.prEvent_uniformSample_fst
        (fun τ => mleAt τ (outputResidual (ReadConfig.native admitted) bits x.p) = 0)]
      exact prob_mle_zero _ outputs
    · let gap := fun γp : F128 => twoPartValue x.p x.r₃
        (Tables.ramRead admitted.widths (fieldTable bits) admitted.pub) +
          γp * twoPartValue x.p x.r₃ (protectedResidual (ReadConfig.native admitted) bits) -
        x.ramReadValue
      have affine (u v t : F128) : gap (u + t • v) = gap u + t * (gap v - gap 0) := by
        simp only [gap, smul_eq_mul]
        ring
      have nonzero : ¬ ∀ γp, gap γp = 0 := fun zero => ram
        ⟨(sub_eq_zero.mp (by simpa [gap] using zero 0)).symm, by
          simpa [gap, sub_eq_zero.mp (by simpa [gap] using zero 0)] using zero 1⟩
      refine SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ fun _ =>
        SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ fun _ => ?_
      refine (prEvent_mono _ _ _ fun γp h => ?_).trans ((prob_affine_zero gap affine nonzero).trans
        small)
      exact sub_eq_zero.mpr h.ram.symm
  · refine SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ fun _ => ?_
    refine (prEvent_mono _ _ _ fun y h => (show y.1 ⬝ᵥ reads = y.1 ⬝ᵥ values by
      simp only [reads, values, dotProduct, Fin.sum_univ_three, Matrix.cons_val_zero,
        Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons, Matrix.tail_cons]
      exact h.registers)).trans ?_
    rw [SampleableType.prEvent_uniformSample_fst (fun γ => γ ⬝ᵥ reads = γ ⬝ᵥ values)]
    exact (prob_dot_eq reads values registers).trans small

/-- **The draw of `(τ, γ, γ_p)` is certified** with error `a / |F|`: true input claims give the
claims after the draws at every draw, and from false input claims the draw makes them true with
probability at most `a / |F|` (`prob_dot_eq`, `prob_affine_zero`, `prob_mle_zero`). -/
theorem readDraw_cert : (readDraw admitted bitsOf).Cert := by
  refine drawStage_cert (fun x d drawn h => ⟨?_, ?_, ?_⟩) fun x d bad =>
    readDraw_bound admitted x (bitsOf d) bad
  · exact congrArg₂ (· + ·) (congrArg₂ (· + ·) (congrArg (_ * ·) h.rs1)
      (congrArg (_ * ·) h.rs2)) (congrArg (_ * ·) h.rdPre)
  · exact (h.ramRead.trans (add_zero _).symm).trans
      (congrArg (_ + ·) (mul_eq_zero_of_right _ h.protectedWrites).symm)
  · exact (congrArg (mleAt drawn.τ) (funext h.outputs)).trans (cubeValue_const drawn.τ 0)

/-- **`memory.read` is certified**, with total error `(4a + 3t + 1) / |F|`: from true input
claims every honest run accepts with the true openings, and from false input claims a run ends
with true openings only through a bad draw of `(τ, γ, γ_p)` or a bad challenge of the batch. -/
theorem memoryRead_cert : (memoryReadStage admitted bitsOf).Cert :=
  Stage.Cert.seq (input := id) (readDraw_cert admitted bitsOf)
    ((readBatch (ReadConfig.native admitted) bitsOf).stage_cert
      (readBatch_memberFacts (ReadConfig.native admitted) bitsOf)) fun _ _ => Iff.rfl

end Block

end BinaryJoltQed.Piop.Stages
