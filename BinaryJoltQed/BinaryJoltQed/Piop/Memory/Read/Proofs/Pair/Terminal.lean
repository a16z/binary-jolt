import BinaryJoltQed.Piop.Memory.Read.Proofs.Pair.Sums

/-!
# The end of the pair batch's Sum-check

After the last round every table of the pair batch is evaluated at the round point
$(a_{\rm ram}, r_4)$. The reflected term then becomes the verifier's extra term
`pairRegisterClaim` at the true extra values (`pairTrueValues`). Two facts carry this. The
partner selectors at the register point are the selectors at the reflected register point. The
placement factor gives the placement weight $s_R$ times $\mathrm{eq}(r_3, r_4)$.

## Main statements

* `eq_bits_partnerRegister`: the equality weight of a partner register is that of the register
  at the reflected point.
* `twoPartValue_partnerRegister`: the same for the extension of a table read at partners.
* `reflected_selector_value`, `reflected_placement_value`, `state_opening_value`,
  `cycle_opening_value`: the four factors of the reflected term at the round point.
* `state_registers_value`: the native registers term over any state at the round point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open CPoly Interactive Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

open private cubeValue_append cubeValue_const register_opening register_weight
  twoPartValue_mleAt from BinaryJoltQed.Piop.Memory.Read.Proofs.Terminal

attribute [local instance] fieldComparison lawfulFieldComparison

/-! ### The partner register -/

/-- The partner flips bit zero of a register index and keeps its other bits. -/
private theorem partnerRegister_testBit : ∀ register : Fin 32, ∀ index : Fin 5,
    (partnerRegister register).val.testBit index.val =
      if index.val = 0 then !register.val.testBit index.val
      else register.val.testBit index.val := by
  decide

/-- The partner of the partner is the register itself. -/
private theorem partnerRegister_involutive : Function.Involutive partnerRegister := by
  intro register
  revert register
  decide

/-- **The equality weight of a partner register is that of the register at the reflected
point.** Read `Protocol.eq x (Protocol.bits k)` as the weight of the Boolean point of `k` at
`x`. Flipping bit zero of `k` is the same as replacing $x_0$ by $1 + x_0$. -/
theorem eq_bits_partnerRegister (x : Fin 5 → F128) (register : Fin 32) :
    Protocol.eq x (Protocol.bits (partnerRegister register)) =
      Protocol.eq (reflectPoint x) (Protocol.bits register) := by
  have two : (1 : F128) + 1 = 0 := CharTwo.add_self_eq_zero 1
  unfold Protocol.eq
  refine Finset.prod_congr rfl fun index _ => ?_
  simp only [Protocol.bits, reflectPoint, partnerRegister_testBit register index]
  by_cases zero : index.val = 0
  · simp only [zero, ↓reduceIte]
    cases register.val.testBit 0
    · simp only [Bool.not_false, ↓reduceIte, Bool.false_eq_true, add_zero]
      ring
    · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, add_zero]
      linear_combination (-1 : F128) * two
  · simp only [zero, ↓reduceIte]

/-- **A table read at partner registers extends to the table at the reflected point.** The
extension at $(x, r)$ of $(k, j) \mapsto f(\bar k, j)$ is the extension of `f` at
$(\bar x, r)$, with $\bar x$ the reflected point (`reflectPoint`).
`crates/binary-jolt-verifier/src/points.rs::reflect_register` -/
theorem twoPartValue_partnerRegister {n : ℕ} (x : Fin 5 → F128) (r : Fin n → F128)
    (f : Fin 32 → Fin (2 ^ n) → F128) :
    twoPartValue x r (fun register cycle => f (partnerRegister register) cycle) =
      twoPartValue (reflectPoint x) r f := by
  unfold twoPartValue
  refine Fintype.sum_equiv (partnerRegister_involutive.toPerm _) _ _ fun register => ?_
  rw [Function.Involutive.coe_toPerm, ← eq_bits_partnerRegister,
    partnerRegister_involutive register]

/-! ### The factors at the round point -/

section Factors

variable (config : ReadConfig) (bits : ReadBits config) (tag : Fin (2 ^ config.logT) → F128)
  (high : HighIncrements config.logT) (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
  (γHigh : Fin 3 → F128) (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128)

/-- **The placement factor at the round point is $s_R\,\mathrm{eq}(r_3, r_4)$**, with the
register placement weight $s_R$ (`registerPlacementWeight`).
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::RegistersReadCheckingSymbolic` -/
theorem reflected_placement_value :
    cubeValue (Fin.append aRam r₄) (pairRegisterFactors config bits tag high p r₃ γHigh 0) =
      registerPlacementWeight aRam * Protocol.eq r₃ r₄ :=
  register_weight config aRam r₄ r₃

/-- **The partner-selector factor at the round point is the selectors at the reflected
point.** It is $\gamma'$ combined with `rs1Reflected`, `rs2Reflected` and `rdReflected` of the
true extra values (`pairTrueValues`).
`crates/binary-jolt-verifier/src/stages/memory/read/registers_read_checking.rs::derive_opening_points` -/
theorem reflected_selector_value :
    let values := pairTrueValues config bits tag aRam r₄
    cubeValue (Fin.append aRam r₄) (pairRegisterFactors config bits tag high p r₃ γHigh 1) =
      γHigh 0 * values.rs1Reflected + γHigh 1 * values.rs2Reflected +
        γHigh 2 * values.rdReflected := by
  let table := readFieldTable bits
  let first := Tables.rs1Ra config.widths table config.pub
  let second := Tables.rs2Ra config.widths table config.pub
  let destination := Tables.rdWa config.widths table config.pub
  refine (register_opening config aRam r₄ (fun k j =>
    γHigh 0 * first (partnerRegister k) j + γHigh 1 * second (partnerRegister k) j +
      γHigh 2 * destination (partnerRegister k) j)).trans ?_
  have linear : twoPartValue (registerPoint aRam) r₄ (fun k j =>
      γHigh 0 * first (partnerRegister k) j + γHigh 1 * second (partnerRegister k) j +
        γHigh 2 * destination (partnerRegister k) j) =
      γHigh 0 * twoPartValue (registerPoint aRam) r₄ (fun k j => first (partnerRegister k) j) +
      γHigh 1 * twoPartValue (registerPoint aRam) r₄ (fun k j => second (partnerRegister k) j) +
      γHigh 2 * twoPartValue (registerPoint aRam) r₄
        (fun k j => destination (partnerRegister k) j) := by
    simp only [twoPartValue, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  refine linear.trans ?_
  rw [twoPartValue_partnerRegister, twoPartValue_partnerRegister,
    twoPartValue_partnerRegister]
  rfl

/-- **A register state factor at the round point is the opened register value** over that
state (`stateRegistersValue`).
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic` -/
theorem state_opening_value (state : Fin 32 → Fin 64 → Fin (2 ^ config.logT) → F128) :
    cubeValue (Fin.append aRam r₄)
        (fun point => mleAt p fun bit => state (registerIndex point) bit (cycleIndex point)) =
      stateRegistersValue state p aRam r₄ :=
  (register_opening config aRam r₄ (fun i j => mleAt p fun bit => state i bit j)).trans
    (twoPartValue_mleAt (registerPoint aRam) p r₄ state)

/-- **A table on the cycles alone opens at the cycle point** $r_4$. The tag factor is one. -/
theorem cycle_opening_value (f : Fin (2 ^ config.logT) → F128) :
    cubeValue (Fin.append aRam r₄) (fun point => f (cycleIndex point)) = mleAt r₄ f := by
  rw [cubeValue_append]
  simp only [cycleIndex, Fin.append_right, cubeValue_const]
  simp only [cubeValue, Equiv.apply_symm_apply]

/-- **The registers factors over a state at the round point.** Their product is
$s_R\,\mathrm{eq}(r_3, r_4)$ times $\gamma$ combined with the three selector openings, times the
opened register value over `state`.
`crates/binary-jolt-verifier/src/stages/memory/read/registers_read_checking.rs::derive_output_term` -/
theorem state_registers_value (state : Fin 32 → Fin 64 → Fin (2 ^ config.logT) → F128)
    (γ : Fin 3 → F128) :
    let values := trueValues config bits p 0 aRam r₄
    cubeValue (Fin.append aRam r₄) (registerStateFactors config bits state p r₃ γ 0) *
        cubeValue (Fin.append aRam r₄) (registerStateFactors config bits state p r₃ γ 1) *
        cubeValue (Fin.append aRam r₄) (registerStateFactors config bits state p r₃ γ 2) =
      registerPlacementWeight aRam * Protocol.eq r₃ r₄ *
        (γ 0 * values.rs1Ra + γ 1 * values.rs2Ra + γ 2 * values.rdWa) *
        stateRegistersValue state p aRam r₄ := by
  let table := readFieldTable bits
  have selectors : cubeValue (Fin.append aRam r₄) (registerStateFactors config bits state p r₃ γ 1) =
      γ 0 * twoPartValue (registerPoint aRam) r₄ (Tables.rs1Ra config.widths table config.pub) +
      γ 1 * twoPartValue (registerPoint aRam) r₄ (Tables.rs2Ra config.widths table config.pub) +
      γ 2 * twoPartValue (registerPoint aRam) r₄ (Tables.rdWa config.widths table config.pub) := by
    refine (register_opening config aRam r₄ (fun i j =>
      γ 0 * Tables.rs1Ra config.widths table config.pub i j +
      γ 1 * Tables.rs2Ra config.widths table config.pub i j +
      γ 2 * Tables.rdWa config.widths table config.pub i j)).trans ?_
    simp only [twoPartValue, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have opened : cubeValue (Fin.append aRam r₄) (registerStateFactors config bits state p r₃ γ 2) =
      stateRegistersValue state p aRam r₄ := state_opening_value config p aRam r₄ state
  rw [selectors, opened]
  exact congrArg (· * _) (congrArg (· * _) (register_weight config aRam r₄ r₃))

end Factors

end BinaryJoltQed.Piop.Memory.Read
