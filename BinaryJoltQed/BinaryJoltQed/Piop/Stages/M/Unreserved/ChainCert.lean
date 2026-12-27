import BinaryJoltQed.Piop.Stages.M.Unreserved.Chain

/-!
# The certificate of the RV64IM verifier when it reserves no M record

The block `M.unreservedChain` is certified from five claims about the committed data
(`M.UnreservedChainPre`), given that the trace view and the bit table read the same committed
data and given one unproved premise, the seam between `router.cycles` and the tail
(`M.UnreservedCyclesFeedTail`). The other links are proved: `spartan.outer` to `router.slots`
(`M.spartanOuter_post_iff_unreservedSlots_pre`), `router.slots` to `router.cycles`
(`M.unreservedSlots_post_iff_cycles_folds`, `M.unreservedPostCycles_pre_iff`), and the tail
(`M.unreservedTailStage_cert`). The claims of `router.slots` at the slot point that
`router.cycles` does not carry (`EntryPc` and the outputs at `x`) pass through it as a claim
about the kept slot point (`M.unreservedPostCycles_keeps`).

## Main definitions

* `M.UnreservedChainPre`: the five claims about the committed data.
* `M.UnreservedCyclesFeedTail`: the unproved seam between `router.cycles` and the tail.
* `M.unreservedChainStage`: the block as a stage.

## Main statements

* `M.unreservedPostCycles_pre_iff`: the input claims of `router.cycles` with no M record.
* `M.completeAt_unreservedChain`, `M.soundAt_unreservedChain`: completeness and soundness.
* `M.unreservedChainStage_cert`: the certificate.
* `M.unreservedChainStage_errBound`: the error in closed form, equal to that of plain RV64I.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

namespace M

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted) (ctx : Routes.Context)

/-- **The input claims of `router.cycles` with no M record**: the fold claims of the cycle
routers, every chunk one-hot, no cycle fetches an `ADVICE` row, the protected-write residual
vanishes at `x_{0:6}` at every cycle, and `PosMirrorAtSlot` at `x`. -/
theorem unreservedPostCycles_pre_iff (c : CycleRoutersInput admitted.logT) (d : O.Data) :
    (unreservedPostCycles admitted native bitsOf).Pre c d ↔
      (unreservedCycleRouters admitted native bitsOf).FoldsHold c d ∧
        (ChunksOneHot admitted.widths (bitsField (bitsOf d)) ∧
          ∀ j, unreservedAdviceCycle admitted native (bitsOf d) j = 0) ∧
        (∀ j, mleAt (slice c.x 0 6) (fun i => protectedResidual (bitsOf d) i j native.pub) = 0) ∧
          PosMirrorAtSlot admitted c.x (bitsOf d) := by
  refine and_congr Iff.rfl ?_
  rw [Batch.Side.prod_zero_iff, Batch.Side.prod_zero_iff, Batch.Side.prod_zero_iff]
  refine and_congr (and_congr (cycleMirrorCoeff_eq_zero_iff (bitsOf d)) ?_) (and_congr ?_
    (posMirrorCyclePoly_eq_zero_iff c.x (bitsOf d)))
  · exact ⟨fun h => (unreservedAdviceCycle_zero_iff admitted native (bitsOf d)).mp (h ()),
      fun h _ => (unreservedAdviceCycle_zero_iff admitted native (bitsOf d)).mpr h⟩
  · exact ⟨fun h => (unreservedProtectedCyclePoly_zero_iff admitted native c.x (bitsOf d)).mp
      (h ()), fun h _ => (unreservedProtectedCyclePoly_zero_iff admitted native c.x _).mpr h⟩

/-- **The input claims of the RV64IM verifier with no M record**, five claims about the committed
bit table `bitsOf d` and the configured program. -/
structure UnreservedChainPre (d : O.Data) : Prop where
  /-- The lane residual vanishes at every row and cycle, on the configured rows and the RV64IM
  routes. -/
  residual : OuterResidualVanishes (bitsOf d) native.pub (rv64imRouteTensors ctx)
  /-- `EntryPc`, `OutputsAgree`, `ProtectedStoresKeep` on the configured rows, and the position
  chunks one-hot. -/
  slots : UnreservedSlotInvariants native (bitsOf d)
  /-- Every chunk is one-hot. -/
  oneHot : ChunksOneHot admitted.widths (bitsField (bitsOf d))
  /-- No cycle fetches an `ADVICE` row of the configured program. -/
  noAdvice : ∀ j, unreservedAdviceCycle admitted native (bitsOf d) j = 0
  /-- The final row of the configured rows is the claimed halt. -/
  halts : ConfiguredFinalRowHalts native

variable (view : TableView admitted O) (mirror : MirrorSet admitted.widths)
  (oracle : TraceOracle view)

/-- **The seam between `router.cycles` and the tail, unproved here.** The output claims of
`router.cycles` with no M record (the sent cells are the cell tables at `(x, r₃)`, and the side
output claims at `r₃`: the restricted mirror claims, the `ADVICE` lane, the protected-write
residual and `PosMirrorAtCycle`), with `EntryPc` and the outputs read at the slot point and the
claimed halt, are exactly the claims before the tail at `M.unreservedTailInputOf mirror c`. This
is `routerCyclesDeferred_post_iff_tailPre` on the configured rows, with the `Advice` term of
`memory.bytecode`, whose true value at `r₃` is the extension of the `ADVICE` lane
(`M.AdviceVanishes`). Rust builds the tail input from the cells of `router.cycles` in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:192-203` and runs
`memory.read` in `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-56`.

The claims of `reduce.cycles` follow from the side output claims by the helpers that hold for any
row table (`mirrorSum_oneBit`, `mirrorSum_positionChunk_iff`, `positionChunk_untested`). The terms
of `memory.bytecode` need the configured analogue of `bytecodeTerms_iff`: its next and entry terms
swap the row and cycle sums as `termTrueValue_next` and `termTrueValue_entry` do on the admitted
rows, and its membership term reads the configured lane sum at the claimed halt. -/
def UnreservedCyclesFeedTail : Prop :=
  ∀ c d, (unreservedPostCycles admitted native bitsOf).Post c d ∧
      UnreservedEntryAt native c.input.x (bitsOf d) ∧
      (∀ k, outputResidual (bitsOf d) (slice c.input.x 0 6) k native.pub = 0) ∧
      ConfiguredFinalRowHalts native ↔
    UnreservedTailHolds native view (plainRv64iShape mirror) bitsOf
      (unreservedTailInputOf mirror c) d

/-- **The RV64IM verifier with no M record as a stage**: the block `M.unreservedChain`, from
`M.UnreservedChainPre` to nothing pending, with the sum of the four stage errors as its error
bound. -/
def unreservedChainStage : Stage O SpartanOuterInput Unit where
  spec := unreservedChainSpec admitted native bitsOf ctx view mirror oracle
  script := unreservedChain admitted native bitsOf ctx view mirror oracle
  Pre _ d := UnreservedChainPre admitted native bitsOf ctx d
  Post _ _ := True
  err := (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).errThen <|
    (unreservedSlotsStage admitted native bitsOf ctx).errThen <|
      (unreservedPostCycles admitted native bitsOf).errThen
        (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).errThenOutput
  errBound := (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).errBound +
    (unreservedSlotsStage admitted native bitsOf ctx).errBound +
    (unreservedPostCycles admitted native bitsOf).errBound +
    (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).errBound

variable {admitted native bitsOf ctx view mirror oracle}

/-- **The verifier with no M record is complete**: from the five claims every honest run accepts
and keeps the committed data. -/
theorem completeAt_unreservedChain (agrees : TableAgrees view bitsOf)
    (feeds : UnreservedCyclesFeedTail admitted native bitsOf view mirror)
    {x : SpartanOuterInput} {d : O.Data} (pre : UnreservedChainPre admitted native bitsOf ctx d) :
    CompleteAt (unreservedChain admitted native bitsOf ctx view mirror oracle x) d
      fun _ e => e = d ∧ True := by
  rw [unreservedChain_eq_bind]
  refine (spartanOuterStage_cert admitted bitsOf native.pub (rv64imRouteTensors ctx)).bindComplete
    pre.residual fun v post₁ => ?_
  refine (unreservedSlotsStage_cert admitted native bitsOf ctx).bindComplete
    ((spartanOuter_post_iff_unreservedSlots_pre admitted native bitsOf ctx v d).mp
      ⟨post₁, pre.slots⟩) fun s post₂ => ?_
  obtain ⟨folds, entry, outputs, prot, pos⟩ :=
    (unreservedSlots_post_iff_cycles_folds admitted native bitsOf ctx s d).mp post₂
  refine (unreservedPostCycles_cert admitted native bitsOf).bindCompleteKeeps
    (unreservedPostCycles_keeps admitted native bitsOf)
    ((unreservedPostCycles_pre_iff admitted native bitsOf _ d).mpr
      ⟨folds, ⟨pre.oneHot, pre.noAdvice⟩, prot, pos⟩) fun c post₃ keep => ?_
  have hx : c.input.x = s.x := congrArg CycleRoutersInput.x keep
  refine (unreservedTailStage_cert native bitsOf oracle agrees).bindComplete
    ((feeds c d).mp ⟨post₃, by rw [hx]; exact entry, by rw [hx]; exact outputs, pre.halts⟩)
    fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The verifier with no M record is sound**: from false claims a run accepts only through a bad
challenge of one of its four stages. Each claim is carried past the `run` lines until the stage
that tests it: the claims at the slot point that `router.cycles` does not carry pass through it
at the kept slot point. -/
theorem soundAt_unreservedChain (agrees : TableAgrees view bitsOf)
    (feeds : UnreservedCyclesFeedTail admitted native bitsOf view mirror)
    (x : SpartanOuterInput) (d : O.Data) :
    SoundAt (unreservedChain admitted native bitsOf ctx view mirror oracle x) d
      (UnreservedChainPre admitted native bitsOf ctx d) (fun _ _ => True)
      (unreservedChainStage admitted native bitsOf ctx view mirror oracle).err := by
  rw [unreservedChain_eq_bind]
  refine (spartanOuterStage_cert admitted bitsOf native.pub (rv64imRouteTensors ctx)).bindScope
    (frame := UnreservedSlotInvariants native (bitsOf d) ∧
      (ChunksOneHot admitted.widths (bitsField (bitsOf d)) ∧
        ∀ j, unreservedAdviceCycle admitted native (bitsOf d) j = 0) ∧
      ConfiguredFinalRowHalts native)
    (fun ⟨residual, slots, ⟨oneHot, noAdvice⟩, halts⟩ =>
      ⟨residual, slots, oneHot, noAdvice, halts⟩) fun v => ?_
  refine (unreservedSlotsStage_cert admitted native bitsOf ctx).bindScope
    (frame := (ChunksOneHot admitted.widths (bitsField (bitsOf d)) ∧
        ∀ j, unreservedAdviceCycle admitted native (bitsOf d) j = 0) ∧
      ConfiguredFinalRowHalts native)
    (fun ⟨pre, rest⟩ => by
      obtain ⟨post, slots⟩ :=
        (spartanOuter_post_iff_unreservedSlots_pre admitted native bitsOf ctx v d).mpr pre
      exact ⟨post, slots, rest⟩) fun s => ?_
  refine (unreservedPostCycles_cert admitted native bitsOf).bindScopeKeeps
    (unreservedPostCycles_keeps admitted native bitsOf)
    (frame := UnreservedEntryAt native s.x (bitsOf d) ∧
      (∀ k, outputResidual (bitsOf d) (slice s.x 0 6) k native.pub = 0) ∧
      ConfiguredFinalRowHalts native)
    (fun ⟨pre, entry, outputs, halts⟩ => by
      obtain ⟨folds, sides, prot, pos⟩ :=
        (unreservedPostCycles_pre_iff admitted native bitsOf _ d).mp pre
      exact ⟨(unreservedSlots_post_iff_cycles_folds admitted native bitsOf ctx s d).mpr
        ⟨folds, entry, outputs, prot, pos⟩, sides, halts⟩) fun c keep => ?_
  have hx : c.input.x = s.x := congrArg CycleRoutersInput.x keep
  refine (unreservedTailStage_cert native bitsOf oracle agrees).bindScope (frame := True)
    (fun ⟨pre, _⟩ => by
      obtain ⟨post, entry, outputs, halts⟩ := (feeds c d).mpr pre
      rw [hx] at entry outputs
      exact ⟨post, entry, outputs, halts⟩) fun _ => ?_
  exact soundAt_output fun _ => ⟨trivial, trivial⟩

/-- **The certificate of the RV64IM verifier with no M record**, from the five claims
`M.UnreservedChainPre` to nothing pending, at the sum of the four stage errors. It holds when the
trace view and the bit table read the same committed data (`TableAgrees`) and the seam between
`router.cycles` and the tail holds (`M.UnreservedCyclesFeedTail`, unproved). -/
theorem unreservedChainStage_cert (agrees : TableAgrees view bitsOf)
    (feeds : UnreservedCyclesFeedTail admitted native bitsOf view mirror) :
    (unreservedChainStage admitted native bitsOf ctx view mirror oracle).Cert :=
  Stage.Cert.of_inputs
    (fun x d tr => by
      rw [show (unreservedChainStage admitted native bitsOf ctx view mirror oracle).script x =
        unreservedChain admitted native bitsOf ctx view mirror oracle x from rfl,
        unreservedChain_eq_bind]
      exact eval_bind_keeps ((spartanOuterStage_cert admitted bitsOf native.pub
          (rv64imRouteTensors ctx)).keeps _ d)
        (fun _ => eval_bind_keeps ((unreservedSlotsStage_cert admitted native bitsOf ctx).keeps _ d)
          fun _ => eval_bind_keeps ((unreservedPostCycles_cert admitted native bitsOf).keeps _ d)
            fun _ => eval_bind_keeps ((unreservedTailStage_cert native bitsOf oracle
              agrees).keeps _ d) fun _ _ => rfl) tr)
    (fun _ _ pre => completeAt_unreservedChain agrees feeds pre)
    (soundAt_unreservedChain agrees feeds)
    fun path => ((spartanOuterStage_cert admitted bitsOf native.pub
        (rv64imRouteTensors ctx)).sum_errThen_le
      ((unreservedSlotsStage_cert admitted native bitsOf ctx).sum_errThen_le
        ((unreservedPostCycles_cert admitted native bitsOf).sum_errThen_le
          (unreservedTailStage_cert native bitsOf oracle agrees).sum_errThenOutput_le))
        path).trans_eq (by simp only [unreservedChainStage, add_assoc])

/-- **The error of `router.cycles` with no M record** is `(5t + 1) / |F|`, with `t = log T`: one
draw of `β` and `t` rounds of degree five. The side families are multilinear and add nothing, and
the advice coverage check after it draws nothing (`M.unreservedPostCycles_errBound`). -/
theorem unreservedCycleBatch_errBound :
    (unreservedPostCycles admitted native bitsOf).errBound =
      (5 * admitted.logT + 1 : ℝ≥0∞) / Fintype.card F128 := by
  have q : (Fintype.card F128 : NNReal) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have degree (j) : (unreservedCycleBatch admitted native bitsOf).degree j = 5 := rfl
  have rounds : (unreservedCycleBatch admitted native bitsOf).rounds = admitted.logT := rfl
  rw [unreservedPostCycles_errBound]
  simp only [BatchSpec.errBound, degree, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    rounds, nsmul_eq_mul, Nat.cast_ofNat, ENNReal.coe_div q]
  push_cast [div_eq_mul_inv]
  ring

/-- **The error of the RV64IM verifier with no M record** in closed form,
`(4a + 2b + (16 + D) t + s + 70) / |F|`, the sum of
`(4t + 25) / |F|` for `spartan.outer`, `36 / |F|` for `router.slots`, `(5t + 1) / |F|` for
`router.cycles` and the check after it, and the five tail stages
`(4a + 3t + 1) + (4t + 2) + (2b + 2) + (2 + t D) + (s + 1)` over `|F|`
(`M.unreservedTailStage_errBound`), for `a = log K_ram`, `b = log K_bc`, `t = log T`,
`s = log P_T` and the cycle degree `D` (`cycleDegree`). It is exactly the error of plain RV64I
(`rv64iStage_errBound`): each stage draws the same challenges, the configured `memory.bytecode`
folds the `Advice` coefficient into its one linear draw, and the `ADVICE` side family of
`router.cycles` is multilinear. The reserved chain (`Rv64imContext.rv64imReservedStage_errBound`)
adds to its own five-stage tail the prime-sampling and exponent errors of the BitZ front, the
hosted `spartan.outer`, the registration before `router.cycles`, the
`(log R + 2 + [readCount ≠ 0]) / |F|` of the M checks and the record reduction and auxiliary
opening of its tail. -/
theorem unreservedChainStage_errBound :
    (unreservedChainStage admitted native bitsOf ctx view mirror oracle).errBound =
      (4 * admitted.logKRam + 2 * admitted.logKBytecode +
        (16 + cycleDegree admitted) * admitted.logT + view.logTraceSheets + 70 : ℝ≥0∞) /
        Fintype.card F128 := by
  rw [show (unreservedChainStage admitted native bitsOf ctx view mirror oracle).errBound =
      (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).errBound +
        (unreservedSlotsStage admitted native bitsOf ctx).errBound +
        (unreservedPostCycles admitted native bitsOf).errBound +
        (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).errBound
      from rfl,
    spartanOuterStage_errBound admitted bitsOf native.pub (rv64imRouteTensors ctx),
    unreservedSlotsStage_errBound, unreservedCycleBatch_errBound,
    unreservedTailStage_errBound, show familyDeferred view (plainRv64iShape mirror) = false
      from rfl]
  simp only [Bool.false_eq_true, ite_false, ENNReal.div_add_div_same]
  congr 1
  ring

end M

end BinaryJoltQed.Piop.Stages
