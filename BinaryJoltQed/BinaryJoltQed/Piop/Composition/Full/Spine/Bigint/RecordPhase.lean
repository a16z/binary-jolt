import BinaryJoltQed.Piop.Bigint.Proofs.RecordInput
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Registration

/-!
# The Xbigint record phase, as an exchange

After `router.cycles` the verifier prepares the Xbigint record reductions
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:465`, `RegisteredBigint::prepare`).

1. It checks the shape of the cycle stage's Xbigint values: one coverage count per class, the
   obsolete lane value and tag zero, one pushed weight per gather weight, and each pushed weight
   on its class at offset zero (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:477-509`).
2. It draws the `BigintRecord` phase: the pushed-weight coefficients, then per class its
   coverage coefficient $\beta$ and its pointer certificate's draws
   (`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:483-528`,
   `crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs:151-153`).
3. When the cycle stage sends the increment, it draws one coefficient for its column read
   (`crates/binary-jolt-verifier/src/verifier/lanes.rs:469`, `increment_claim`).

Each class's record member then takes the input $\mu_A P_A + \mu_I P_I + \beta\, c$
(`Bigint.RecordReduction.inputClaim`), which the bytecode batch checks.

The script runs all shape checks before the phase. Rust runs the pushed-weight checks inside the
phase, between draws, but they read only the cycle stage's values and the registration's
gathers, which are fixed before the phase. So a run that fails one rejects in both orders.

## Main definitions

* `recordsExchange`: the shape check, the phase vector and the increment coefficient.

## Main statements

* `recordsExchange_exactlyPricedBy`: the ledger's rows `BigintRecords.recordEvents` price the
  exchange exactly.
* `incrementRead_checked`: the increment's coefficient is certified at error $1/q$.
* `records_checked`: the record phase and the increment read are certified at any error that
  gives each draw $1/q$.
* `one_le_recordPhaseLoss`: the ledger charges the record phase at least loss one.
* `records_checkedAt_rows`: the same certificate at the errors of the ledger's rows
  `BigintRecords.recordEvents`.

## How the certificate reads the phase

The phase vector splits into each class's draws by `Bigint.recordDraws`, in Rust's order. Its
start claim `Bigint.RecordInputsTrue` says that each class's pointer certificate holds at its
cycle point and that the reported pushes and coverage count are the true ones. Its end claim
`Bigint.RecordInputsClose` says that each class's pointer certificate holds and that the record
member's input is the cube sum of its summand: the claim that the bytecode batch takes for the
member. A false start claim survives the phase with probability at most $1/q$
(`Bigint.prob_recordInputs_le`).

The increment read keeps the record claim and adds the column claim $\gamma \cdot
\mathrm{inc} = \gamma \cdot \mathrm{inc}^*$, for the true value $\mathrm{inc}^*$ of the
`RamPost` increment columns at the word-bit and cycle points. A false increment survives
$\gamma$ with probability at most $1/q$.

## What stays a parameter

* The Boolean `shapeOk` of the shape checks.
* The true increment value $\mathrm{inc}^*$. `incrementColumns`
  (`Full/Spine/Bigint/Increment.lean`) reads it from the committed columns, and
  `records_checkedAt_increment` states this certificate at it
  (`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:157`, `Read::Inc`).
* The sizes: `records_checkedAt_rows` asks that the ledger's record groups draw as many
  coordinates as the classes' phase vector, and that some class is placed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts

open Interactive Interaction OracleComp Verifier.Transcript
open scoped ENNReal
open Router.Slots (Checked Errors)
open Integer.Bridge (wordBits)
open Ledger (nodeError phaseLoss)
open Ledger.Epoch1 (coordinates)
open BinaryJoltQed.Piop.Bigint (RecordReduction GatherDraws recordCoordinates RecordInputsTrue
  RecordInputsClose prob_recordInputs_le prob_coefficient_le)

variable {O : OracleBundle} {R : Type}

/-- **The Xbigint record phase, as an exchange.** The verifier checks `shapeOk`, draws the
record phase's vector of `D` coordinates and then the increment's one coefficient, and passes
both on with `after` of them (the transcript after the draws, for the host).

How to read the check: `shapeOk` stands for Rust's shape checks on the cycle stage's Xbigint
values: one coverage count per class, a zero obsolete lane value and tag, as many pushed weights
as gather weights, and each gather weight on its class at offset zero.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:477` (coverage count),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:480` (obsolete lane),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:485` (pushed count),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:507` (weight class and offset),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:483` (the phase),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:534` (`increment_claim`) -/
def recordsExchange {T : Type} (D : ℕ) (shapeOk : Bool)
    (after : (Fin D → F128) → (Fin 1 → F128) → T) :
    StageExchange O R ((Fin D → F128) × (Fin 1 → F128) × T) (bigintRecordsProtocolSpec D) where
  uniform := inferInstance
  protocol _ := Choreo.check "bigint record shape" shapeOk
    (.challenge _ fun v => .challenge _ fun w => Choreo.done (v, w, after v w) (OracleMap.id O))
  public_eq _ _ := rfl

/-- **The record phase is exactly priced by its rows**: the `BigintRecord` phase over the record
groups, then the increment's plain draw. -/
theorem recordsExchange_exactlyPricedBy (records : Ledger.Full.BigintRecords) :
    ExactlyPricedBy records.recordEvents
      (bigintRecordsProtocolSpec (Ledger.Epoch1.coordinates records.recordGroups)) :=
  bigintRecords_exactlyPricedBy records

/-- **The increment read is certified at error $1/q$.** The verifier draws the column
coefficient $\gamma$ of the increment and runs the rest `k`. Suppose each continuation is
checked from "`held`, and the column claim $\gamma \cdot \mathrm{inc} = \gamma \cdot
\mathrm{inc}^*$ holds". Then the whole is checked from "`held`, and the reported increment is
the true one".

How to read it: `inc` is the cycle stage's increment value. `trueInc` is the true value of the
`RamPost` increment columns at the word-bit and cycle points, the value of Rust's column claim
divided by $\gamma$. `held` is any claim fixed before the draw, such as the record phase's end
claim.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:469` (`increment_claim`),
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:155` (`ReadPlan::column_claim`) -/
theorem incrementRead_checked {M : OracleBundle} {A : Type} {tail : OracleProtocolSpec}
    [Choreo.HasUniformChallenges tail]
    {k : (Fin 1 → F128) → Choreo .oracle (.base O) M Unit Unit A tail} {data : O.Data}
    {post : A → M.Data → Prop} {err : Errors (OracleProtocolSpec.challenge (Fin 1 → F128) tail)}
    (held : Prop) (inc trueInc : F128) (price : (Fintype.card F128 : ℝ≥0∞)⁻¹ ≤ err ⟨.inl ⟨⟩, rfl⟩)
    (children : ∀ w, Checked (k w) data (held ∧ w 0 * inc = w 0 * trueInc) post
      (errChild oracleRoles err w)) :
    Checked (.challenge _ k) data (held ∧ inc = trueInc) post err := by
  refine Checked.draw _ (fun bad => le_trans ?_ price) children
  by_cases hHeld : held
  · have hne : inc - trueInc ≠ 0 := sub_ne_zero.mpr fun h => bad ⟨hHeld, h⟩
    refine le_trans (prEvent_mono_of_support _ _ _ fun w _ h => ?_) (prob_coefficient_le hne)
    rw [mul_sub, h.2, sub_self]
  · rw [prEvent_eq_zero_of_forall_mem_support _ _ fun _ _ h => hHeld h.1]
    exact zero_le

variable {n : ℕ} {T : Type}

/-- **The record phase and the increment read are certified** at any error that gives each of
the two draws $1/q$. The start claim is that every class's pointer certificate holds and its
reported values are true (`Bigint.RecordInputsTrue`), and that the reported increment is the
true one. The end claim is that every class's record member's input is its cube sum at the
drawn phase vector (`Bigint.RecordInputsClose`), and that the increment's column claim holds at
the drawn coefficient.

How to read it: `classes` are the record reductions of the placed classes in class order,
`gathers` their registration draws, `bitPoint` and `cycles` the cycle stage's points. `pushed s j`
is class $j$'s `Advice` push for $s = 0$ and its `Imm` push for $s = 1$; `counts j` is its
coverage count. The phase vector has `Bigint.recordCoordinates classes` coordinates.

How the draws split the error: a false record claim survives the phase vector with probability
at most $1/q$ (`Bigint.prob_recordInputs_le`). Then a false increment survives its coefficient
with probability at most $1/q$ (`incrementRead_checked`).
`crates/binary-jolt-verifier/src/verifier/lanes.rs:465` (`RegisteredBigint::prepare`),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:469` (`increment_claim`) -/
theorem records_checked (classes : Fin n → RecordReduction O)
    (gathers : ∀ j, GatherDraws (classes j)) (bitPoint : Fin wordBits → F128)
    (cycles : ∀ j, Fin (classes j).logT → F128) (data : O.Data) (pushed : Fin 2 → Fin n → F128)
    (counts : Fin n → F128) (inc trueInc : F128) (shapeOk : Bool)
    (after : (Fin (recordCoordinates classes) → F128) → (Fin 1 → F128) → T) (r : R)
    {err : Errors (bigintRecordsProtocolSpec (recordCoordinates classes))}
    (recordPrice : (Fintype.card F128 : ℝ≥0∞)⁻¹ ≤ err ⟨.inl ⟨⟩, rfl⟩)
    (incrementPrice : ∀ v, (Fintype.card F128 : ℝ≥0∞)⁻¹ ≤
      errChild oracleRoles err v ⟨.inl ⟨⟩, rfl⟩) :
    Checked ((recordsExchange (O := O) (R := R) _ shapeOk after).protocol r) data
      (RecordInputsTrue classes gathers bitPoint cycles data pushed counts ∧ inc = trueInc)
      (fun out _ => RecordInputsClose classes gathers bitPoint cycles data pushed counts out.1 ∧
        out.2.1 0 * inc = out.2.1 0 * trueInc) err := by
  refine checked_check _ _ (Checked.draw (fun v =>
      RecordInputsClose classes gathers bitPoint cycles data pushed counts v ∧ inc = trueInc)
    (fun bad => le_trans ?_ recordPrice) fun v => ?_)
  · by_cases hInc : inc = trueInc
    · exact (prEvent_mono_of_support _ _ _ fun _ _ h => h.1).trans
        (prob_recordInputs_le classes gathers bitPoint cycles data pushed counts
          fun h => bad ⟨h, hInc⟩)
    · rw [prEvent_eq_zero_of_forall_mem_support _ _ fun _ _ h => hInc h.2]
      exact zero_le
  · refine incrementRead_checked _ inc trueInc (incrementPrice v) fun w => ?_
    by_cases h : RecordInputsClose classes gathers bitPoint cycles data pushed counts v ∧
        w 0 * inc = w 0 * trueInc
    · exact Checked.of_holds h
    · exact Checked.impossible fun _ => h

/-! ### The ledger's errors of the record phase -/

/-- **The record phase charges at least loss one.** Each class draws its coverage coefficient as
a linear group of loss one in its own relation, so the phase loss is at least one; with no class,
the phase enters no relation and the ledger charges loss one by convention.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem one_le_recordPhaseLoss (records : Ledger.Full.BigintRecords) :
    1 ≤ phaseLoss records.recordGroups := by
  rcases h : records.classes with _ | ⟨c, cs⟩
  · unfold Ledger.Full.BigintRecords.recordGroups
    rw [h]
    split <;> simp [phaseLoss]
  · have mem : (⟨.linear 1, [0]⟩ : Ledger.ChallengeGroup) ∈ records.recordGroups := by
      unfold Ledger.Full.BigintRecords.recordGroups
      rw [h]
      simp [List.zipIdx_cons, Ledger.group, Ledger.GroupKind.len]
    exact Bigint.loss_le_phaseLoss mem (List.mem_singleton_self 0)

/-- **The errors of the record rows, in order.** The phase has one node at the phase loss, left
out when the phase vector has no coordinate. The increment's coefficient has one node of loss
one. -/
private theorem recordRows_errors (records : Ledger.Full.BigintRecords) :
    (ledgerNodes records.recordEvents).map (·.charge.error) =
      (if coordinates records.recordGroups = 0 then []
        else [nodeError (phaseLoss records.recordGroups)]) ++ [nodeError 1] := by
  have increment : Ledger.Full.plainLinear .bigintIncrement 1 =
      [.squeeze ⟨.bigintIncrement, .plain, Ledger.group (.linear 1) 0⟩] := by
    unfold Ledger.Full.plainLinear Ledger.Full.draw
    exact ite_eq_right (by simp [coordinates_group, Ledger.GroupKind.len])
  have linear : phaseLoss (Ledger.group (.linear 1) 0) = 1 := by
    simp [Ledger.group, Ledger.GroupKind.len, phaseLoss, Ledger.relationBit,
      Ledger.GroupKind.loss]
  change (ledgerNodes (Ledger.Full.draw .bigintRecord (.phase 1) records.recordGroups ++
    Ledger.Full.plainLinear .bigintIncrement 1)).map _ = _
  rw [increment]
  unfold Ledger.Full.draw
  split
  · change [nodeError (phaseLoss _)] = [nodeError 1]
    rw [linear]
  · change [nodeError (phaseLoss _), nodeError (phaseLoss _)] = [_, nodeError 1]
    rw [linear]

/-- **The ledger's error of the record phase vector** is the phase loss over the field, when the
vector has a coordinate. -/
theorem recordRows_root (records : Ledger.Full.BigintRecords) {D : ℕ}
    (hD : coordinates records.recordGroups = D) (hPos : D ≠ 0) :
    ledgerError records.recordEvents (bigintRecordsProtocolSpec D) ⟨.inl ⟨⟩, rfl⟩ =
      nodeError (phaseLoss records.recordGroups) := by
  have errors := recordRows_errors records
  rw [hD, ite_eq_right hPos] at errors
  have wide : ¬ Subsingleton (Fin D → F128) := fun single =>
    hPos ((subsingleton_vector_iff F128 D).mp single)
  unfold ledgerError
  split
  · exact (wide ‹_›).elim
  · rw [← List.getElem?_map, errors]
    rfl

/-- **The ledger's error of the increment's coefficient** is one loss over the field, after
every phase vector. -/
theorem recordRows_increment (records : Ledger.Full.BigintRecords) {D : ℕ}
    (hD : coordinates records.recordGroups = D) (hPos : D ≠ 0) (v : Fin D → F128) :
    errChild oracleRoles (ledgerError records.recordEvents (bigintRecordsProtocolSpec D)) v
      ⟨.inl ⟨⟩, rfl⟩ = nodeError 1 := by
  have errors := recordRows_errors records
  rw [hD, ite_eq_right hPos] at errors
  have wide : ¬ Subsingleton (Fin 1 → F128) := fun single =>
    one_ne_zero ((subsingleton_vector_iff F128 1).mp single)
  have width := drawWidth_challenge (Fin D → F128)
  unfold errChild ledgerError
  split
  · exact (wide ‹_›).elim
  · rw [← List.getElem?_map, errors]
    change (_ : List ℝ≥0∞)[drawWidth oracleRoles (OraclePos.challenge (Fin D → F128)) + 0]?.getD
      ⊤ = _
    rw [width, ite_eq_right (mt (subsingleton_vector_iff F128 D).mp hPos)]
    rfl

/-- **The record phase and the increment read are certified at their ledger rows.** This is
`records_checked` at the errors of `BigintRecords.recordEvents`: the phase vector at its phase
loss over the field, which is at least $1/q$ (`one_le_recordPhaseLoss`), then the increment's
coefficient at $1/q$.

Why each premise:
* `hD`: the ledger's record groups draw as many coordinates as the classes' phase vector: two
  pushed coefficients per class, then each class's coverage coefficient and certificate draws.
* `hClasses`: some class is placed. With no class Rust places no Xbigint record and runs no
  record phase; every placed class draws at least its coverage coefficient, so the phase vector
  is then not empty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:465` (`RegisteredBigint::prepare`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:483` (the phase) -/
theorem records_checkedAt_rows (records : Ledger.Full.BigintRecords)
    (classes : Fin n → RecordReduction O) (gathers : ∀ j, GatherDraws (classes j))
    (bitPoint : Fin wordBits → F128) (cycles : ∀ j, Fin (classes j).logT → F128)
    (data : O.Data) (pushed : Fin 2 → Fin n → F128) (counts : Fin n → F128) (inc trueInc : F128)
    (shapeOk : Bool) (after : (Fin (recordCoordinates classes) → F128) → (Fin 1 → F128) → T)
    (r : R) (hD : coordinates records.recordGroups = recordCoordinates classes)
    (hClasses : n ≠ 0) :
    Checked ((recordsExchange (O := O) (R := R) _ shapeOk after).protocol r) data
      (RecordInputsTrue classes gathers bitPoint cycles data pushed counts ∧ inc = trueInc)
      (fun out _ => RecordInputsClose classes gathers bitPoint cycles data pushed counts out.1 ∧
        out.2.1 0 * inc = out.2.1 0 * trueInc)
      (ledgerError records.recordEvents (bigintRecordsProtocolSpec (recordCoordinates classes)))
    := by
  have hPos : recordCoordinates classes ≠ 0 := by
    unfold recordCoordinates
    omega
  refine records_checked classes gathers bitPoint cycles data pushed counts inc trueInc shapeOk
    after r ?_ fun v => ?_
  · rw [recordRows_root records hD hPos]
    change _ ≤ ((phaseLoss records.recordGroups : ℕ) : ℝ≥0∞) / Fintype.card F128
    rw [← one_div]
    gcongr
    exact_mod_cast one_le_recordPhaseLoss records
  · rw [recordRows_increment records hD hPos]
    change _ ≤ ((1 : ℕ) : ℝ≥0∞) / Fintype.card F128
    rw [Nat.cast_one, one_div]

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
