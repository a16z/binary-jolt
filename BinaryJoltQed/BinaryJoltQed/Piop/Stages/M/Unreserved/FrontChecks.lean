import BinaryJoltQed.Piop.Stages.M.Unreserved.Checks
import BinaryJoltQed.Piop.Stages.M.Unreserved.Slots
import BinaryJoltQed.Piop.Stages.Zicclsm.FrontChain

/-!
# The checks of `router.slots` and `router.cycles` when RV64IM reserves no M record

With no reserved M rank the verifier runs `router.slots` as the ordinary batch with no gather
(`M.unreservedSlotsStage`) and `router.cycles` with no gather, followed by the advice coverage
check with $\mathrm{count}_M = 0$ (`M.unreservedPostCycles`). This file states what each checks
on a transcript given by its challenges, rounds and messages, as formulas, so that the checks of
the whole verifier with no M record can be written out line by line (`M.eval_unreservedChain`).

## Main definitions

* `M.unreservedSlotsTranscript`, `M.unreservedPostCyclesTranscript`: the transcripts of the two
  stages.

## Main statements

* `M.eval_unreservedSlots`: `router.slots` draws `c` and `β`, runs the rounds from
  `β (c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1))` to the slot point `x`, receives the five folds `f_ρ`
  and checks `v' = β ∑_ρ W_ρ(x) f_ρ`.
* `M.eval_unreservedPostCycles`: `router.cycles` draws `β_ρ`, runs the rounds from
  `∑_ρ β_ρ f_ρ` to the cycle point `r₃`, receives the cells `v` and checks
  `v' = ∑_ρ β_ρ eq(r₁, r₃) Source_ρ(x, v) ∏_ℓ v(Select_{ρ,ℓ})`; the coverage check then checks
  `0 + 0 = 0`.

## Implementation notes

Each statement is a copy, on the concrete RV64IM stage, of a private lemma stated over any slot
configuration or any batch of cycle routers. Evaluating the concrete stages directly unfolds the
RV64IM routes and exhausts the recursion depth, while the lemmas over variables do not unfold
them.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

/-! ## The two stages over any native data -/

section Generic

variable {O : OracleBundle} {logT : ℕ} {Γ ι : Type}

/-- The checks of the ordinary `router.slots` over any native data `N`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
private theorem eval_ordinarySlots (N : SlotsNative O logT)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) (y : SlotsPrefixInput logT Γ)
    (d : O.Data) (c : Fin 2 → F128) (β : Unit → F128)
    (rounds : OracleTranscript (zicclsmSlotsBatch (Γ := Γ) N).roundsSpec)
    (folds : RouterSlotsFolds) :
    ((routerSlotsOrdinaryStage N side degree_le).script y).eval d
        ((slotsPrefixDraw N fun y d => ∀ i, side y d i = 0).seqTranscript (input := id)
          (zicclsmSlotsBatch N).stage ⟨c, ⟨⟩⟩ ((zicclsmSlotsBatch N).transcript β rounds folds)) =
      let B := zicclsmSlotsBatch (Γ := Γ) N
      let claim := β () * slotClaim y.ρ₁ c y.values
      let tr := B.decode claim rounds
      let x := B.point tr
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          β () * ∑ ρ, N.weight y.ρ₁ c x ρ * folds.get ρ)⟩], ⟨y, x, folds⟩, d) := by
  have one (f : (zicclsmSlotsBatch (Γ := Γ) N).Member → F128) : ∑ m, f m = f () :=
    Fintype.sum_unique (ι := Unit) f
  dsimp -zeta only [routerSlotsOrdinaryStage]
  refine (eval_drawStage_seq (zicclsmSlotsBatch N) _ y d c β rounds folds).trans ?_
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, one,
    show (zicclsmSlotsBatch (Γ := Γ) N).deferred = none from rfl, ne_eq, not_true_eq_false,
    false_or, Option.map_none]
  erw [BatchSpec.expected_of_full _ (fun _ => rfl) rfl]
  simp only [one]
  rfl

/-- The checks of a batch of cycle routers with a side family, followed by the coverage check
with no M coverage.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
private theorem eval_routersAbsent (R : CycleRouters O logT) (S : R.batch.Side ι)
    (Rest : CycleRoutersOutput logT R.Cell → O.Data → Prop) (c : CycleRoutersInput logT)
    (d : O.Data) (β : LaneRouter → F128) (rounds : OracleTranscript R.batch.roundsSpec)
    (v : R.Cell → F128) :
    (((R.batch.stageWithSide S).seq (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0) Rest)
        id).script c).eval d
        ((R.batch.stageWithSide S).seqTranscript (input := id)
          (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0) Rest)
          (R.batch.transcript β rounds v) ⟨⟩) =
      let claim := ∑ ρ, β ρ * c.fold ρ
      let tr := R.batch.decode claim rounds
      let r₃ := R.batch.point tr
      ((R.batch.roundChecks claim tr ++ [⟨"terminal", decide (R.batch.finalValue claim tr =
          ∑ ρ, β ρ * (eq c.r₁ r₃ * R.sourceValue c.x ρ v * ((R.selectors ρ).map v).prod))⟩]) ++
        [⟨"advice coverage", decide ((0 : F128) + 0 = 0)⟩], ⟨c, r₃, v⟩, d) := by
  have win (m : R.batch.Member) : R.batch.window m = MemberWindow.full := rfl
  refine (Stage.eval_seq (R.batch.stageWithSide S)
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0) Rest) id c d _ ⟨⟩).trans ?_
  dsimp only
  rw [Batch.stageWithSide_script]
  erw [Batch.eval_stage]
  dsimp only
  erw [eval_checkStage]
  simp only [show R.batch.deferred = none from rfl, reduceCtorEq, ↓reduceIte, ne_eq,
    not_true_eq_false, false_or, Option.map_none, win, MemberWindow.idleScale_full, mul_one]
  rfl

end Generic

variable (admitted : Admitted) {O : OracleBundle} (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted) (ctx : Routes.Context)

/-! ## `router.slots` -/

/-- **The transcript of `router.slots` with no M record**: the lane coefficients `c`, the
batching coefficient `β`, the 17 rounds and the five folds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
def unreservedSlotsTranscript (c : Fin 2 → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (zicclsmSlotsBatch (Γ := Unit) (unreservedSlotsNative admitted native bitsOf ctx)).roundsSpec)
    (folds : RouterSlotsFolds) :
    OracleTranscript (unreservedSlotsStage admitted native bitsOf ctx).spec :=
  (slotsPrefixDraw (unreservedSlotsNative admitted native bitsOf ctx)
      fun (_ : SlotsPrefixInput admitted.logT Unit) d =>
        ∀ i, unreservedSidePoly native (bitsOf d) i = 0).seqTranscript (input := id)
    (zicclsmSlotsBatch (unreservedSlotsNative admitted native bitsOf ctx)).stage
    ⟨c, ⟨⟩⟩ ((zicclsmSlotsBatch (unreservedSlotsNative admitted native bitsOf ctx)).transcript β
      rounds folds)

/-- **The checks of `router.slots` with no M record**: on the lane coefficients `c = (c_A, c_B)`,
`β`, the rounds and the folds `f_ρ`, the round checks from
`β (c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1))`, which give the slot point `x` and `v'`, then
`v' = β ∑_ρ W_ρ(x) f_ρ` with the RV64IM route weights `W_ρ`. The side families add no check.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
theorem eval_unreservedSlots (y : SlotsPrefixInput admitted.logT Unit) (d : O.Data)
    (c : Fin 2 → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (zicclsmSlotsBatch (Γ := Unit) (unreservedSlotsNative admitted native bitsOf ctx)).roundsSpec)
    (folds : RouterSlotsFolds) :
    ((unreservedSlotsStage admitted native bitsOf ctx).script y).eval d
        (unreservedSlotsTranscript admitted native bitsOf ctx c β rounds folds) =
      let B := zicclsmSlotsBatch (Γ := Unit) (unreservedSlotsNative admitted native bitsOf ctx)
      let claim := β () * (c 0 * y.values.az + c 1 * y.values.bz + y.values.cz +
        Encoding.theta ^ 4 * eq y.ρ₁ (bits (1 : Fin (2 ^ 6))))
      let tr := B.decode claim rounds
      let x := B.point tr
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          β () * ∑ ρ, routeSlotWeight (rv64imRouteTensors ctx) y.ρ₁ c x ρ * folds.get ρ)⟩],
        ⟨y, x, folds⟩, d) :=
  eval_ordinarySlots _ _ _ y d c β rounds folds

/-! ## `router.cycles` and the coverage check -/

/-- **The transcript of `router.cycles` and the coverage check with no M record**: the batching
coefficients `β_ρ`, the rounds and the sent cells; the check sends and draws nothing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
def unreservedPostCyclesTranscript (β : LaneRouter → F128)
    (rounds : OracleTranscript (unreservedCycleBatch admitted native bitsOf).roundsSpec)
    (v : (unreservedCycleRouters admitted native bitsOf).Cell → F128) :
    OracleTranscript (unreservedPostCycles admitted native bitsOf).spec :=
  (unreservedCyclesStage admitted native bitsOf).seqTranscript (input := id)
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
      (unreservedCyclesStage admitted native bitsOf).Post)
    ((unreservedCycleBatch admitted native bitsOf).transcript β rounds v) ⟨⟩

/-- **The checks of `router.cycles` and the coverage check with no M record**: on `β_ρ`, the
rounds and the cells `v`, the round checks from `∑_ρ β_ρ f_ρ`, which give the cycle point `r₃`
and `v'`, then `v' = ∑_ρ β_ρ eq(r₁, r₃) Source_ρ(x, v) ∏_ℓ v(Select_{ρ,ℓ})`, then the coverage
check `0 + 0 = 0`. The side families add no check.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
theorem eval_unreservedPostCycles (c : CycleRoutersInput admitted.logT) (d : O.Data)
    (β : LaneRouter → F128)
    (rounds : OracleTranscript (unreservedCycleBatch admitted native bitsOf).roundsSpec)
    (v : (unreservedCycleRouters admitted native bitsOf).Cell → F128) :
    ((unreservedPostCycles admitted native bitsOf).script c).eval d
        (unreservedPostCyclesTranscript admitted native bitsOf β rounds v) =
      let R := unreservedCycleRouters admitted native bitsOf
      let B := unreservedCycleBatch admitted native bitsOf
      let claim := ∑ ρ, β ρ * c.fold ρ
      let tr := B.decode claim rounds
      let r₃ := B.point tr
      ((B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          ∑ ρ, β ρ * (eq c.r₁ r₃ * R.sourceValue c.x ρ v * ((R.selectors ρ).map v).prod))⟩]) ++
        [⟨"advice coverage", decide ((0 : F128) + 0 = 0)⟩], ⟨c, r₃, v⟩, d) :=
  eval_routersAbsent _ _ _ c d β rounds v

end M

end BinaryJoltQed.Piop.Stages
