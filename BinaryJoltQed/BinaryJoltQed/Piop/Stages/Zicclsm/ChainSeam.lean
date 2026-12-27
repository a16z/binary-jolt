import BinaryJoltQed.Piop.Stages.Zicclsm.ChainSides

/-!
# The seam of `router.slots` and `router.cycles` in the `RV64I_Zicclsm` front chain

`router.cycles` runs right after `router.slots`. It reads the slot point `x`, the five folds and
the cycle point `r₁` of `spartan.outer`, and with a straddle family the pending cycle claim
`residual + c_mem`. `memory.read` reads both outputs: `c_mem` from `router.slots` and `r₃` from
`router.cycles`. So the front chain outputs both outputs and carries the claims of
`router.slots` that `router.cycles` does not read: `c_mem = α G_R(r_bit)`, the store increment
claim of the value bind, the entry and output claims at `x`, and with no family the rank side
claims at `x`.

This file states the seam between the two stages and certifies them as the last two lines of
the front chain, in either form.

* **Folds.** The fold claims of `router.slots` are those of `router.cycles`
  (`zicclsmCycleRouters_foldsHold_iff`).
* **Protection, ranks, entry and outputs.** The side claims at `x` of `router.slots` are the side
  claims that `router.cycles` reads, or are carried past it.
* **Gathers.** With a family, `ZicclsmGatherTablesRead` makes the gather claim of
  `router.cycles` the trace share that `router.slots` leaves.

## Main definitions

* `ZicclsmFrontParams.slotSide`: the side family of `router.slots`, the store increment claim
  of the value bind beside the data side family.
* `zicclsmSlotsCarried`, `zicclsmSlotsCarriedPlain`: the claims of `router.slots` that
  `router.cycles` does not read, with and without a family.
* `zicclsmCyclesInput`, `zicclsmCyclesStage`: the input and the stage of `router.cycles` in
  either form.
* `ZicclsmChainOut`, `zicclsmChainPair`, `zicclsmChainSide`, `zicclsmChainPost`: the output of
  the chain, the claims beside it and its output claims.

## Main statements

* `slotsToCyclesZicclsmPlain_iff`, `slotsToCyclesZicclsm_iff`: the output claims of
  `router.slots` are the input claims of `router.cycles` with the carried claims, without and
  with a declared family.
* `zicclsmCyclesStage_cert`, `zicclsmCyclesStage_errBound`: `router.cycles` in either form.
* `soundAt_slotsCycles`, `completeAt_slotsCycles`: the last two lines of the chain, sound and
  complete.

## References

* the output of `router.slots`:
  `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::output` (lines 247-265);
* what `memory.read` reads: `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50`.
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

/-! ## The seam -/

variable (Delta : ZicclsmFrontOut adm → O.Data → Prop)
  (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm))

/-- **The side family of `router.slots` in the front chain**: the carried claim `Delta` of the value
bind (the store increment claim) as a constant polynomial, beside the data side family of the
chain (protection, rank agreement, entry and outputs), whose claims `router.slots` reduces to the
slot point `x`. -/
abbrev ZicclsmFrontParams.slotSide :
    SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm) → O.Data → Option p.DataIndex →
      MvPolynomial (Fin 17) F128 :=
  carrySide Delta (p.dataSide view bitsOf)

/-- **The front's side output claims at `x`**: the carried claim, the protection side claims, the
rank side claims, and the entry and output claims at `x`. -/
theorem ZicclsmFrontParams.slotSide_post_iff
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data)
    (x : Fin 17 → F128) :
    (∀ i, MvPolynomial.eval x (p.slotSide view bitsOf Delta y d i) = 0) ↔ Delta y.gathers d ∧
      (∀ i, MvPolynomial.eval x (p.protectionSide d i) = 0) ∧
        (∀ i, MvPolynomial.eval x ((zicclsmLinkBits adm view bitsOf).rankSide d i) = 0) ∧
          p.IoSideAt bitsOf x d :=
  (carrySide_post_iff Delta (p.dataSide view bitsOf) y d x).trans (and_congr Iff.rfl
    (Sum.forall.trans (and_congr Iff.rfl
      (Sum.forall.trans (and_congr Iff.rfl (p.ioSide_eval_iff bitsOf x d))))))

/-- The fold claims of `router.cycles` at the input from a slots output are the slots fold
claims. -/
private theorem foldsHold_iff_slots (r₁ : Fin adm.layout.logT → F128) (x : Fin 17 → F128)
    (f : RouterSlotsFolds) (d : O.Data) :
    (zicclsmCycleRouters adm view bitsOf).FoldsHold ⟨r₁, x, f.get⟩ d ↔
      f = RouterSlotsFolds.ofFn ((zicclsmSlotsNative adm view bitsOf).fold d r₁ x) :=
  (zicclsmCycleRouters_foldsHold_iff adm view bitsOf _ d).trans (f.eq_ofFn_iff _).symm

/-- The rank side claims at the slot point `x`. -/
def ZicclsmRankSideAt (x : Fin 17 → F128) (d : O.Data) : Prop :=
  ∀ i, MvPolynomial.eval x ((zicclsmLinkBits adm view bitsOf).rankSide d i) = 0

/-- **The claims of `router.slots` that `router.cycles` does not read, with no family**: the
rank side claims and the entry and output claims at `x`. With no family the value bind carries
no claim. -/
def zicclsmSlotsCarriedPlain (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) false)
    (d : O.Data) : Prop :=
  ZicclsmRankSideAt view bitsOf y.x d ∧ p.IoSideAt bitsOf y.x d

/-- **The seam from `router.slots` to `router.cycles` with no declared family**: the output
claims of `router.slots` and the one-hot claim are the input claims of `router.cycles` at the
mapped input, together with the claims that `router.cycles` does not read
(`zicclsmSlotsCarriedPlain`), when the carried claim `Delta` holds everywhere, as it does with
no store family. -/
theorem slotsToCyclesZicclsmPlain_iff (quiet : ∀ g d, Delta g d)
    (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) false) (d : O.Data) :
    ZicclsmSlotsOutput.Holds (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta) y
        d ∧ ZicclsmChunksOneHot adm bitsOf d ↔
      ((zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)).Pre
          y.cyclesInput d ∧ zicclsmSlotsCarriedPlain p view bitsOf y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf Delta y.input d y.x
  constructor
  · rintro ⟨⟨folds, side, -⟩, mirrors⟩
    obtain ⟨-, data, ranks, io⟩ := hside.mp side
    exact ⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, ranks, io⟩
  · rintro ⟨⟨folds, sides⟩, ranks, io⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨hf.mp folds, hside.mpr ⟨quiet _ d, data, ranks, io⟩, trivial⟩, mirrors⟩

/-- **The claims of `router.slots` that `router.cycles` does not read, with a family**: the exit
field `c_mem = α G_R(r_bit)`, which `memory.read` reads, the carried claim `Delta` of the value
bind (in the front, the store increment claim), the entry and output claims at `x`, and that
every declared family's record table fits the trace, a claim on the committed data that passes
on. -/
def zicclsmSlotsCarried (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) true)
    (d : O.Data) : Prop :=
  y.pending.memory = y.pending.alpha * MvPolynomial.eval y.bitPoint (G.ram y.input.gathers d) ∧
    Delta y.input.gathers d ∧ p.IoSideAt bitsOf y.x d ∧ ZicclsmLinksValid adm view bitsOf d

/-- **The seam from `router.slots` to `router.cycles` with a declared family**: when the gather
tables are the value bind's (`ZicclsmGatherTablesRead`), the output claims of `router.slots`, the
one-hot claim and the fit of every record table (`ZicclsmLinksValid`) are the input claims of
`router.cycles` at the slots output with the pending claim `residual + c_mem`, together with the
carried claims. The rank side claims at `x` are the agreement of ranks at the slots output
(`rankSide_eval_iff`), which the link draw reads for every fitting family. Without the fit
among the claims the equivalence fails: `router.cycles` claims the agreement only of a fitting
family, while the rank side family checks every family. -/
theorem slotsToCyclesZicclsm_iff (gather : ZicclsmGatherTablesRead view bitsOf G)
    (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) true) (d : O.Data) :
    ZicclsmSlotsOutput.Holds (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta)
        y d ∧ (ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d) ↔
      (zicclsmCyclesDeclared p view bitsOf).Pre y.cycleInput d ∧
        zicclsmSlotsCarried p view bitsOf Delta G y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf Delta y.input d y.x
  have hr := (zicclsmLinkBits adm view bitsOf).rankSide_eval_iff y.toPrefix d
  have hg : (zicclsmLinkTables adm view bitsOf).GatherHolds y.toPrefix d y.pending.trace ↔
      y.pending.trace =
        y.pending.alpha * MvPolynomial.eval y.bitPoint (G.trace y.input.gathers d) := by
    rw [StraddleCycleTables.GatherHolds]
    exact Iff.of_eq (congrArg (y.pending.trace = ·) (gather y.toPrefix d))
  constructor
  · rintro ⟨⟨folds, side, trace, memory⟩, mirrors, valid⟩
    obtain ⟨acc, data, ranks, io⟩ := hside.mp side
    exact ⟨⟨⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, hg.mpr trace⟩,
      fun s _ => hr.mp ranks s⟩, memory, acc, io, valid⟩
  · rintro ⟨⟨⟨⟨folds, sides⟩, trace⟩, ranks⟩, memory, acc, io, valid⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨hf.mp folds, hside.mpr ⟨acc, data, hr.mpr fun s => ranks s (valid s), io⟩,
      hg.mp trace, memory⟩, mirrors, valid⟩

/-! ## `router.cycles` in either form -/

variable (adm) in
/-- **The input of `router.cycles` in the form `straddle`**: with a family the slots output and
the pending cycle claim, the trace share `residual + c_mem` (`ZicclsmSlotsOutput.cycleInput`),
with none `r₁`, `x` and the five folds (`ZicclsmSlotsOutput.cyclesInput`). -/
def zicclsmCyclesInput : (straddle : Bool) →
    ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle →
      cond straddle (ZicclsmCycleInput (ZicclsmSlotsOut adm)) (CycleRoutersInput adm.layout.logT)
  | true, y => y.cycleInput
  | false, y => y.cyclesInput

/-- The output of `router.cycles` in the form `straddle`. -/
abbrev ZicclsmCyclesOut (straddle : Bool) : Type :=
  cond straddle
    (WithValue (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell ×
      StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT)
      (StraddleBindDraws adm.occupancy))
    (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell)

/-- **`router.cycles` in the form `straddle`**: with a family the hosted batch with the link draw
and the gather member (`zicclsmCyclesDeclared`), with none the cycle routers with their side
families on `r₁`, `x` and the folds. -/
def zicclsmCyclesStage : (straddle : Bool) →
    Stage O (cond straddle (ZicclsmCycleInput (ZicclsmSlotsOut adm))
      (CycleRoutersInput adm.layout.logT)) (ZicclsmCyclesOut view bitsOf straddle)
  | true => zicclsmCyclesDeclared p view bitsOf
  | false => (zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)

/-- `router.cycles` is certified in either form. -/
theorem zicclsmCyclesStage_cert (straddle : Bool) :
    (zicclsmCyclesStage p view bitsOf straddle).Cert := by
  cases straddle
  · exact (zicclsmCycleBatch adm view bitsOf).stageWithSide_cert
      (zicclsmCycleBatch_memberFacts adm view bitsOf) _
  · exact routerCyclesZicclsmStage_cert _ _
      ((zicclsmCycleBatch_memberFacts adm view bitsOf).comap _)
      (zicclsmLinkTables_readsNative view bitsOf)

/-- **The error of `router.cycles`** is `(5t + M + 3)/|F|` with a family and `(5t + 1)/|F|`
without one. -/
theorem zicclsmCyclesStage_errBound (straddle : Bool) :
    (zicclsmCyclesStage p view bitsOf straddle).errBound =
      ((cond straddle (5 * adm.layout.logT + adm.occupancy.M + 3)
        (5 * adm.layout.logT + 1) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases straddle
  · exact zicclsmCyclesPlainConcrete_errBound adm view bitsOf (fun _ => p.H) (fun _ => p.native)
      p.mask
  · exact routerCyclesZicclsmStage_errBound _ _ rfl fun _ => rfl

/-! ## The output of the chain -/

/-- **The output of the front chain** in the form `straddle`: the output of `router.slots` and
that of `router.cycles`. -/
abbrev ZicclsmChainOut (straddle : Bool) : Type :=
  ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle ×
    ZicclsmCyclesOut view bitsOf straddle

/-- The chain's output from the outputs of `router.slots` and `router.cycles`. -/
def zicclsmChainPair : (straddle : Bool) →
    ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle →
      ZicclsmCyclesOut view bitsOf straddle → ZicclsmChainOut view bitsOf straddle
  | true, s, w => (s, w)
  | false, s, w => (s, w)

variable (adm) in
/-- **The claims about the committed data that pass beside the front**: every address chunk is
one-hot (`ZicclsmChunksOneHot`), and with a family every record table fits the trace
(`ZicclsmLinksValid`). -/
def zicclsmChainSide : (straddle : Bool) → O.Data → Prop
  | true, d => ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d
  | false, d => ZicclsmChunksOneHot adm bitsOf d

/-- **The output claims of the front chain** in the form `straddle`: the claims of
`router.slots` that `router.cycles` does not read (`zicclsmSlotsCarried`,
`zicclsmSlotsCarriedPlain`) and the output claims of `router.cycles`. -/
def zicclsmChainPost :
    (straddle : Bool) → ZicclsmChainOut view bitsOf straddle → O.Data → Prop
  | true, w, d => zicclsmSlotsCarried p view bitsOf Delta G w.1 d ∧
      (zicclsmCyclesStage p view bitsOf true).Post w.2 d
  | false, w, d => zicclsmSlotsCarriedPlain p view bitsOf w.1 d ∧
      (zicclsmCyclesStage p view bitsOf false).Post w.2 d

/-! ## The last two lines -/

variable (deg : ∀ y d i j, (p.slotSide view bitsOf Delta y d i).degreeOf j ≤ 2)

/-- **`router.slots` in the form `straddle`** with the front's side family (`slotSide`). -/
abbrev ZicclsmFrontParams.slotsForm (straddle : Bool) :
    Stage O (SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm))
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle) :=
  routerSlotsZicclsmForm (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta) deg
    straddle

/-- **The `router.slots` and `router.cycles` lines with the `output` line are sound** from the
input claims of `router.slots` and the claims beside the front, when, with a family, the gather
tables are the value bind's and, with none, the carried claim `Delta` holds everywhere. The slots
claims and the claims beside give the input claims of `router.cycles` and the carried claims
(`slotsToCyclesZicclsm_iff`, `slotsToCyclesZicclsmPlain_iff`); a false carried claim stays
false, since `router.cycles` keeps the data. -/
theorem soundAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (quiet : straddle = false → ∀ g d, Delta g d)
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data) :
    SoundAt (((p.slotsForm view bitsOf Delta G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script
          (zicclsmCyclesInput adm straddle s)).bind fun w =>
        outputLine (zicclsmChainPair view bitsOf straddle s w))
      d ((p.slotsForm view bitsOf Delta G deg straddle).Pre y d ∧
        zicclsmChainSide adm view bitsOf straddle d)
      (zicclsmChainPost p view bitsOf Delta G straddle)
      ((p.slotsForm view bitsOf Delta G deg straddle).errThen
        (zicclsmCyclesStage p view bitsOf straddle).errThenOutput) := by
  have cS :=
    routerSlotsZicclsmForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindScope (frame := zicclsmChainSide adm view bitsOf straddle d) id fun s => ?_
  have post := Iff.of_eq (congrFun (congrFun
    (routerSlotsZicclsmForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg) s) d)
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) s d
    exact cC.bindScope (frame := zicclsmSlotsCarriedPlain p view bitsOf s d)
      (fun h => ⟨post.mpr (link.mpr h).1, (link.mpr h).2⟩) fun _ =>
        soundAt_output fun h => ⟨h.2, h.1⟩
  · have link := slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) s d
    exact cC.bindScope (frame := zicclsmSlotsCarried p view bitsOf Delta G s d)
      (fun h => ⟨post.mpr (link.mpr h).1, (link.mpr h).2⟩) fun _ =>
        soundAt_output fun h => ⟨h.2, h.1⟩

/-- **The `router.slots` and `router.cycles` lines with the `output` line are complete** from
the input claims of `router.slots` and the claims beside the front, under the premises of
`soundAt_slotsCycles`. -/
theorem completeAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (quiet : straddle = false → ∀ g d, Delta g d)
    {y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)} {d : O.Data}
    (pre : (p.slotsForm view bitsOf Delta G deg straddle).Pre y d)
    (side : zicclsmChainSide adm view bitsOf straddle d) :
    CompleteAt (((p.slotsForm view bitsOf Delta G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script
          (zicclsmCyclesInput adm straddle s)).bind fun w =>
        outputLine (zicclsmChainPair view bitsOf straddle s w))
      d fun z e => e = d ∧ zicclsmChainPost p view bitsOf Delta G straddle z d := by
  have cS :=
    routerSlotsZicclsmForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindComplete pre fun s h => ?_
  have post := Iff.of_eq (congrFun (congrFun
    (routerSlotsZicclsmForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg) s) d)
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := (slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) s d).mp
      ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw⟩
  · have link := (slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) s d).mp
      ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw⟩

end BinaryJoltQed.Piop.Stages
