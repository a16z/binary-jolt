import BinaryJoltQed.Piop.Stages.Zicclsm.ChainSeam

/-!
# The front chain of the `RV64I_Zicclsm` verifier: `spartan.outer` through `router.cycles`

The mask-2 verifier starts with four stages: `spartan.outer` reduces the lane relation to three
values at one point, the value bind binds the straddle families' fields, `router.slots` routes
the values to the slots and `router.cycles` reduces the fold claims to the cycle point. This file
writes the four as one block, certifies it, states the verifier's checks and bounds the error.
The side tables are in `Zicclsm/ChainSides.lean` and the seam of the last two stages in
`Zicclsm/ChainSeam.lean`.

## The block

`frontChainZicclsm` is one block, one `run` line per stage in transcript order:

```
protocol
  input x
  run y ← fun _ => (spartanOuterZicclsmStage adm view bitsOf).script x
  run v ← fun _ => (Zicclsm.straddleValueBindStage start TL TS adm.occupancy).script y
  run s ← fun _ => (routerSlotsZicclsmStage adm view bitsOf G side deg).script
    (zicclsmFrontInput v)
  run w, oracles o ← fun _ => (zicclsmCyclesStage p view bitsOf adm.occupancy.any).script
    (zicclsmCyclesInput adm adm.occupancy.any s)
  output (zicclsmChainPair view bitsOf adm.occupancy.any s w), oracles o
```

Here `start` is the value bind's start (`zicclsmFrontStart`), `TL`, `TS` the load and store value
tables, `G` the gathers of the field tables' cells (`zicclsmFrontPolys`) and `side` the front's
side family (`ZicclsmFrontParams.slotSide`). `router.slots` and `router.cycles` take the form of
the admitted instance: with a family (`adm.occupancy.any`) the prefix stage and the hosted batch
with the gather member, with none the ordinary batch and the cycle routers.

| line | reads from earlier outputs |
|---|---|
| `spartan.outer` | nothing |
| value bind | `y`: all of it, passed on as `v.claims` |
| `router.slots` | `v`: `ρ₁`, `r₁`, `values` of `v.claims`, the summed gather claim |
| `router.cycles` | `s`: `r₁`, `x`, the five folds; with a family all of `s`, `residual + c_mem` |

The chain outputs `(s, w)`. The four lines are `Stage.Cert.bindScope` steps
(`frontChainZicclsm_cert`); the frame of each line holds the claims that later lines read: the
value identities, the data side claims and the claims beside the front (`zicclsmChainSide`).

## Main definitions

* `frontChainZicclsm`: the front chain, one `run` line per stage.
* `frontChainZicclsmTranscript`: its transcript, the four stages' transcripts in order.

## Main statements

* `frontChainZicclsm_eq_bind`: the block is the four stages' scripts bound in order.
* `eval_frontChainZicclsm`: the verifier's checks in transcript order, those of `spartan.outer`
  and of the value bind written out; `eval_frontChainZicclsm_slotsCycles`: those of the last two
  lines.
* `frontChainZicclsm_cert`: the chain is certified when the gather tables of `router.cycles` are
  the value bind's (`ZicclsmGatherTablesRead`); `frontChainZicclsm_cert_of_any_eq_false`: with
  no family it is certified with no premise.
* `frontChainZicclsm_errBound`, `frontChainZicclsm_errBound_lt_one`: the error is
  `(9t + 62 + valGather)/|F|` plus `(M + 2)/|F|` with a family, and below one for the admitted
  instance.

## Implementation notes

`router.slots` and `router.cycles` have output and transcript types that depend on whether a
straddle family is declared (`adm.occupancy.any`). Over a general instance their checks
therefore stay as the stages' checks in `eval_frontChainZicclsm`; `eval_routerSlotsOrdinary`,
`eval_prefixRouterSlotsSide`, `eval_zicclsmCycles` and `eval_routerCyclesZicclsm` write them out
in each form.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle OracleProtocolSpec)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle} {adm : ZicclsmAdmitted} (p : ZicclsmFrontParams adm O)
  (view : TableView adm.layout O) (bitsOf : O.Data → adm.layout.BitTable)

/-! ## The front chain -/

variable
  (CL : (m : ℕ) → Zicclsm.FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (CS : (m : ℕ) → Zicclsm.FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- `spartan.outer` of the mask-2 verifier. -/
local notation "outerZ" => spartanOuterZicclsmStage adm view bitsOf

/-- The value bind of the admitted instance's declared families. -/
local notation "bindZ" => Zicclsm.straddleValueBindStage (zicclsmFrontStart adm view bitsOf)
  (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
  adm.occupancy

/-- `router.slots` with the gathers of the cells and the front's side family. -/
local notation "slotsZ" => routerSlotsZicclsmStage adm view bitsOf
  (Zicclsm.GatherPolys.slotGathers (zicclsmFrontPolys adm view bitsOf CL CS))
  (p.slotSide view bitsOf (zicclsmFrontDelta adm view bitsOf))
  (degreeOf_frontSide_le _ (p.dataSide view bitsOf) (p.degreeOf_dataSide_le view bitsOf))

/-- `router.cycles` in the form of the admitted instance. -/
local notation "cyclesZ" => zicclsmCyclesStage p view bitsOf adm.occupancy.any

/-- **The messages and challenges of the front chain**: those of the four stages in transcript
order, and the empty output line. -/
abbrev frontChainZicclsmSpec : OracleProtocolSpec :=
  (outerZ).spec.append fun _ => (bindZ).spec.append fun _ => (slotsZ).spec.append fun _ =>
    (cyclesZ).specThenOutput

/-- **The front chain of the `RV64I_Zicclsm` verifier**: `spartan.outer`, the value bind,
`router.slots` and `router.cycles`, one `run` line each, outputting the outputs of `router.slots`
and of `router.cycles` (module docstring, "The block"). Its input claims are the residual claim
of `spartan.outer`, the value identities, the zero data side claims and the claims beside the
front (`zicclsmChainSide`); its output claims are the carried claims of `router.slots` and the
output claims of `router.cycles` (`zicclsmChainPost`). Each challenge is charged by the stage
that draws it, and the error bound is the sum of the four stage bounds. -/
def frontChainZicclsm : Stage O SpartanOuterInput (ZicclsmChainOut view bitsOf adm.occupancy.any)
    where
  spec := frontChainZicclsmSpec p view bitsOf CL CS
  script :=
    protocol
      input x
      run y ← fun _ => (outerZ).script x
      run v ← fun _ => (bindZ).script y
      run s ← fun _ => (slotsZ).script (zicclsmFrontInput v)
      run w, oracles o ← fun _ => (cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)
      output (zicclsmChainPair view bitsOf adm.occupancy.any s w), oracles o
  Pre x d := ((outerZ).Pre x d ∧
      Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
        (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d ∧
      ∀ i, p.dataSide view bitsOf d i = 0) ∧
    zicclsmChainSide adm view bitsOf adm.occupancy.any d
  Post := zicclsmChainPost p view bitsOf (zicclsmFrontDelta adm view bitsOf)
    (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers adm.occupancy.any
  err := (outerZ).errThen <| (bindZ).errThen <| (slotsZ).errThen (cyclesZ).errThenOutput
  errBound := (outerZ).errBound + (bindZ).errBound + (slotsZ).errBound + (cyclesZ).errBound

/-- **The front chain is four `run` lines and the output line**, by definition: each stage's
script followed by the rest of the block at its output. -/
theorem frontChainZicclsm_eq_bind (x : SpartanOuterInput) :
    (frontChainZicclsm p view bitsOf CL CS).script x =
      ((outerZ).script x).bind fun y =>
      ((bindZ).script y).bind fun v =>
      ((slotsZ).script (zicclsmFrontInput v)).bind fun s =>
      ((cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)).bind fun w =>
      outputLine (zicclsmChainPair view bitsOf adm.occupancy.any s w) :=
  rfl

/-- **The front chain of the `RV64I_Zicclsm` verifier is certified** when, with a declared
family, the gather tables of `router.cycles` are the value bind's (`ZicclsmGatherTablesRead`),
which holds at the cells of the admitted instance (`frontChainZicclsm_cert_cells`). The proof
runs the block one line at a time (`Stage.Cert.bindScope`, `Stage.Cert.bindComplete`) with the
seams `zicclsmFront_valueBind_pre` and `zicclsmFront_slots_pre`; the last two lines are
`soundAt_slotsCycles` and `completeAt_slotsCycles`. With no family the carried claim, the store
increment claim, holds everywhere (`Zicclsm.valueBindDeltaHolds_of_store_eq_none`). -/
theorem frontChainZicclsm_cert
    (gather : adm.occupancy.any = true →
      ZicclsmGatherTablesRead view bitsOf
        (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers) :
    (frontChainZicclsm p view bitsOf CL CS).Cert := by
  have quiet : adm.occupancy.any = false → ∀ g d, zicclsmFrontDelta adm view bitsOf g d :=
    fun h => Zicclsm.valueBindDeltaHolds_of_store_eq_none _
      (adm.records_eq_none_of_any_eq_false h).2
  have cO := spartanOuterZicclsmStage_cert adm view bitsOf
  have cV := Zicclsm.straddleValueBindStage_cert (zicclsmFrontStart adm view bitsOf)
    (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
    adm.occupancy
  have cS := routerSlotsZicclsmStage_cert adm view bitsOf
    (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers
    (p.slotSide view bitsOf (zicclsmFrontDelta adm view bitsOf))
    (degreeOf_frontSide_le (zicclsmFrontDelta adm view bitsOf) (p.dataSide view bitsOf)
      (p.degreeOf_dataSide_le view bitsOf))
  have cC := zicclsmCyclesStage_cert p view bitsOf adm.occupancy.any
  have hV := zicclsmFront_valueBind_pre adm view bitsOf
  have hS := zicclsmFront_slots_pre (p.dataSide view bitsOf) adm view bitsOf CL CS
    (p.degreeOf_dataSide_le view bitsOf)
  refine Stage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_)
    fun path => ?_
  · exact eval_bind_keeps (cO.keeps x d) (fun _ => eval_bind_keeps (cV.keeps _ d) fun _ =>
      eval_bind_keeps (cS.keeps _ d) fun _ => eval_bind_keeps (cC.keeps _ d) fun _ _ => rfl) tr
  · obtain ⟨⟨outer, values, data⟩, side⟩ := pre
    refine cO.bindComplete outer fun y h₁ => cV.bindComplete ((hV y d).mpr ⟨h₁, values⟩)
      fun v h₂ => ?_
    exact completeAt_slotsCycles p view bitsOf _ _ _ adm.occupancy.any gather quiet
      ((hS v d).mp ⟨h₂, data⟩) side
  · refine cO.bindScope (frame := _ ∧ _ ∧ zicclsmChainSide adm view bitsOf adm.occupancy.any d)
      (fun ⟨outer, values, data, side⟩ => ⟨⟨outer, values, data⟩, side⟩) fun y => ?_
    refine cV.bindScope (frame := (∀ i, p.dataSide view bitsOf d i = 0) ∧
      zicclsmChainSide adm view bitsOf adm.occupancy.any d)
      (fun ⟨h, rest⟩ => ⟨((hV y d).mp h).1, ((hV y d).mp h).2, rest⟩) fun v => ?_
    exact (soundAt_slotsCycles p view bitsOf _ _ _ adm.occupancy.any gather quiet _ d).weaken
      (fun ⟨h, side⟩ => ⟨((hS v d).mpr h).1, ((hS v d).mpr h).2, side⟩) fun _ _ h => h
  · exact (cO.sum_errThen_le (cV.sum_errThen_le (cS.sum_errThen_le cC.sum_errThenOutput_le))
      path).trans_eq (by simp only [frontChainZicclsm, add_assoc])

open Interactive in
/-- **The transcript of the front chain**: the transcripts of the four stages in order, and the
empty transcript of the output line. -/
def frontChainZicclsmTranscript (trOuter : OracleTranscript (outerZ).spec)
    (trBind : OracleTranscript (bindZ).spec) (trSlots : OracleTranscript (slotsZ).spec)
    (trCycles : OracleTranscript (cyclesZ).spec) :
    OracleTranscript (frontChainZicclsmSpec p view bitsOf CL CS) :=
  Generic.Transcript.append _ (fun _ => _) trOuter <|
  Generic.Transcript.append _ (fun _ => _) trBind <|
  Generic.Transcript.append _ (fun _ => _) trSlots <|
  Generic.Transcript.append _ (fun _ => _) trCycles ⟨⟩

open Interactive in
/-- One `run` line whose stage evaluates to `(c, y, d)`, followed by a rest that evaluates to
`(c', z)` at `y`: the checks `c ++ c'` and the rest's output and data. -/
private theorem eval_run_of {In Out B : Type} {q : OracleProtocolSpec} {s : Stage O In Out}
    {k : Out → Choreo .oracle (.base O) O Unit Unit B q} {x : In} {d : O.Data}
    {tr₁ : OracleTranscript s.spec} {tr : OracleTranscript q} {c c'} {y : Out} {z}
    (h : (s.script x).eval d tr₁ = (c, y, d)) (hk : (k y).eval d tr = (c', z)) :
    ((s.script x).bind k).eval d (Generic.Transcript.append _ (fun _ => _) tr₁ tr) =
      (c ++ c', z) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]
  dsimp only
  rw [hk]

open Interactive in
/-- **The checks of the last two lines of the front chain**, `router.slots` and `router.cycles`,
as the checks of the two stages in the form of the admitted instance, at the output of the value
bind `v`. -/
theorem eval_frontChainZicclsm_slotsCycles (d : O.Data)
    (v : Zicclsm.ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy)
    (trSlots : OracleTranscript (slotsZ).spec) (trCycles : OracleTranscript (cyclesZ).spec) :
    (((slotsZ).script (zicclsmFrontInput v)).bind fun s =>
        ((cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)).bind fun w =>
          outputLine (zicclsmChainPair view bitsOf adm.occupancy.any s w)).eval d
        (Generic.Transcript.append _ (fun _ => _) trSlots
          (Generic.Transcript.append _ (fun _ => _) trCycles ⟨⟩)) =
      let slots := ((slotsZ).script (zicclsmFrontInput v)).eval d trSlots
      let cycles := ((cyclesZ).script
        (zicclsmCyclesInput adm adm.occupancy.any slots.2.1)).eval d trCycles
      (slots.1 ++ cycles.1,
        zicclsmChainPair view bitsOf adm.occupancy.any slots.2.1 cycles.2.1, d) := by
  erw [eval_stage_bind (routerSlotsZicclsmStage_cert adm view bitsOf _ _ _),
    eval_stage_bind (zicclsmCyclesStage_cert p view bitsOf _)]
  exact Prod.ext (congrArg (_ ++ ·) (List.append_nil _)) rfl

open Interactive in
/-- **The verifier's checks of the front chain**, one `run` line at a time in transcript order.

1. `spartan.outer` (`eval_laneOuter`): on the draws `τ`, `β`, the rounds and the sent values
   `az`, `bz`, `cz`, the round checks of the rounds decoded from the claim `0`, which give the
   point `r`, then the terminal check `v' = β · eq(τ, r) · (az · bz + cz)`. The output point is
   `ρ₁ = r_{0..5}`, `r₁ = r_{6..}`.
2. The value bind (`Zicclsm.eval_straddleValueBind`): for each declared family, loads first, the
   check `∑_i v_i = 0` on the sent fields (`Zicclsm.straddleValueBindChecks`); its output is the
   outer output with each family's point, fields and coefficients as read off the transcript.
3. `router.slots` and 4. `router.cycles`: the checks of each stage in the form of the admitted
   instance (`eval_frontChainZicclsm_slotsCycles`). Their transcripts and outputs have types that
   depend on whether a straddle family is declared, so for a general instance they stay as the
   stages' checks: `eval_routerSlotsOrdinary` and `eval_prefixRouterSlotsSide` write those of
   `router.slots` in either form, `eval_zicclsmCycles` and `eval_routerCyclesZicclsm` those of
   `router.cycles` with a family.

The chain outputs the outputs of `router.slots` and `router.cycles` and keeps the committed data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:223-243` (the value bind between
`spartan.outer` and `router.slots`),
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` (lines 106-120:
the input of `router.cycles`). -/
theorem eval_frontChainZicclsm (x : SpartanOuterInput) (d : O.Data)
    (τ : Fin (6 + adm.layout.logT) → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)).roundsSpec)
    (sent : SpartanOuterValues)
    (load : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 6) 0) adm.occupancy.load)
    (store : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 7) 1) adm.occupancy.store)
    (trSlots : OracleTranscript (slotsZ).spec) (trCycles : OracleTranscript (cyclesZ).spec) :
    ((frontChainZicclsm p view bitsOf CL CS).script x).eval d
        (frontChainZicclsmTranscript p view bitsOf CL CS
          (laneOuterTranscript adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
            τ β rounds sent)
          (Zicclsm.straddleValueBindTranscript (zicclsmFrontStart adm view bitsOf)
            (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
            adm.occupancy load store)
          trSlots trCycles) =
      -- `spartan.outer`: rounds from the claim 0 to the point `r`, then `az`, `bz`, `cz`
      let B := laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
      let tr := B.decode 0 rounds
      let r := B.point tr
      let outer : LaneOuterOutput adm.layout.logT :=
        ⟨fun i => r (Fin.castAdd adm.layout.logT i), fun i => r (Fin.natAdd 6 i), sent⟩
      -- the value bind: one zero-sum check per declared family
      let bind : Zicclsm.ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy :=
        ⟨outer, load, store⟩
      -- `router.slots` and `router.cycles`, in the form of the admitted instance
      let slots := ((slotsZ).script (zicclsmFrontInput bind)).eval d trSlots
      let cycles := ((cyclesZ).script
        (zicclsmCyclesInput adm adm.occupancy.any slots.2.1)).eval d trCycles
      ((B.roundChecks 0 tr ++
          [⟨"terminal", decide (B.finalValue 0 tr =
            β () * (eq τ r * (sent.az * sent.bz + sent.cz)))⟩]) ++
        (Zicclsm.straddleValueBindChecks adm.occupancy load store ++ (slots.1 ++ cycles.1)),
        zicclsmChainPair view bitsOf adm.occupancy.any slots.2.1 cycles.2.1, d) := by
  rw [frontChainZicclsm_eq_bind]
  unfold frontChainZicclsmTranscript
  exact eval_run_of
    (eval_laneOuter adm.layout.logT (zicclsmOuterWitness adm view bitsOf) x d τ β rounds sent)
    (eval_run_of (Zicclsm.eval_straddleValueBind _ _ _ adm.occupancy _ d load store)
      (eval_frontChainZicclsm_slotsCycles p view bitsOf CL CS d _ trSlots trCycles))

/-- **The front chain with no declared family is certified**, with no premise. -/
theorem frontChainZicclsm_cert_of_any_eq_false (h : adm.occupancy.any = false) :
    (frontChainZicclsm p view bitsOf CL CS).Cert :=
  frontChainZicclsm_cert p view bitsOf CL CS fun t => absurd (h.symm.trans t) Bool.false_ne_true

/-- **The error of the front chain** is `(9t + 64 + M + valGather)/|F|` with a declared family
and `(9t + 62 + valGather)/|F|` without one: `(4t + 25)/|F|` for `spartan.outer`,
`valGather/|F|` for the value bind, `36/|F|` for `router.slots` and `(5t + M + 3)/|F|` or
`(5t + 1)/|F|` for `router.cycles`. For the admitted instance the numerator is at most $2^{12}$,
so the error is at most $2^{12}/2^{128}$ (`frontChainZicclsm_errBound_le`). -/
theorem frontChainZicclsm_errBound :
    (frontChainZicclsm p view bitsOf CL CS).errBound =
      ((9 * adm.layout.logT + 62 + adm.occupancy.valGather +
        cond adm.occupancy.any (adm.occupancy.M + 2) 0 : ℕ) : ℝ≥0∞) /
        Fintype.card F128 := by
  rw [show (frontChainZicclsm p view bitsOf CL CS).errBound = (outerZ).errBound +
      (bindZ).errBound + (slotsZ).errBound + (cyclesZ).errBound from rfl,
    spartanOuterZicclsmStage_errBound, Zicclsm.straddleValueBindStage_errBound,
    routerSlotsZicclsmStage_errBound, zicclsmCyclesStage_errBound, ENNReal.div_add_div_same,
    ENNReal.div_add_div_same, ENNReal.div_add_div_same]
  congr 1
  cases adm.occupancy.any <;> simp only [Bool.cond_true, Bool.cond_false] <;> push_cast <;> ring

/-- A count of at most $2^k$ over the field size is at most $2^k / 2^{128}$. -/
theorem natCast_div_fieldCard_le {n k : ℕ} (h : n ≤ 2 ^ k) :
    (n : ℝ≥0∞) / Fintype.card F128 ≤ 2 ^ k / 2 ^ 128 := by
  rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128, Nat.cast_pow,
    Nat.cast_ofNat]
  refine ENNReal.div_le_div_right ?_ _
  have h' : (n : ℝ≥0∞) ≤ ((2 ^ k : ℕ) : ℝ≥0∞) := Nat.cast_le.mpr h
  rwa [Nat.cast_pow, Nat.cast_ofNat] at h'

/-- $2^k / 2^{128}$ is below one for $k < 128$. -/
theorem two_pow_div_fieldCard_lt_one {k : ℕ} (hk : k < 128) :
    (2 : ℝ≥0∞) ^ k / 2 ^ 128 < 1 := by
  have h : ((2 ^ k : ℕ) : ℝ≥0∞) < ((2 ^ 128 : ℕ) : ℝ≥0∞) :=
    Nat.cast_lt.mpr (Nat.pow_lt_pow_right (by norm_num) hk)
  rw [Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat, ← one_mul ((2 : ℝ≥0∞) ^ 128)] at h
  exact ENNReal.div_lt_of_lt_mul h

/-- **The value bind's numerator is at most 79** for the admitted instance: every record
dimension is at most 32 (`ZicclsmAdmitted.records_le`). -/
theorem ZicclsmAdmitted.valGather_le (adm : ZicclsmAdmitted) : adm.occupancy.valGather ≤ 79 :=
  adm.occupancy.valGather_le_of_records_le adm.records_le

variable (adm) in
/-- The numerator of the front's error is at most $2^{12}$: with $\log T \le 255$
(`ZicclsmAdmitted.logT_lt`), `valGather` at most 79 and $M \le 32$ it is at most 2470. -/
theorem frontChainZicclsm_numerator_le :
    9 * adm.layout.logT + 62 + adm.occupancy.valGather +
      cond adm.occupancy.any (adm.occupancy.M + 2) 0 ≤ 2 ^ 12 := by
  have ht := adm.logT_lt
  have hv := adm.valGather_le
  have hM := adm.M_le
  cases adm.occupancy.any <;> simp only [Bool.cond_true, Bool.cond_false] <;> omega

/-- **The front chain's error is at most $2^{12}/2^{128}$** for every admitted instance: the
numerator of `frontChainZicclsm_errBound` is at most $2^{12}$
(`frontChainZicclsm_numerator_le`). The bound $2^{11}$ fails: at $\log T = 255$ with both
families of dimension 32 the numerator is 2470. -/
theorem frontChainZicclsm_errBound_le :
    (frontChainZicclsm p view bitsOf CL CS).errBound ≤ 2 ^ 12 / 2 ^ 128 := by
  rw [frontChainZicclsm_errBound]
  exact natCast_div_fieldCard_le (frontChainZicclsm_numerator_le adm)

/-- **The front chain's error is below one** for every admitted instance
(`frontChainZicclsm_errBound_le`). -/
theorem frontChainZicclsm_errBound_lt_one :
    (frontChainZicclsm p view bitsOf CL CS).errBound < 1 :=
  (frontChainZicclsm_errBound_le p view bitsOf CL CS).trans_lt
    (two_pow_div_fieldCard_lt_one (by norm_num))

end BinaryJoltQed.Piop.Stages
