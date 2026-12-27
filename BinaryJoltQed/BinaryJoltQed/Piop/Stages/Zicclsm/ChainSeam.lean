import BinaryJoltQed.Piop.Stages.Zicclsm.ChainSides

/-!
# The seam of `router.slots` and `router.cycles` in the `RV64I_Zicclsm` front chain

`router.cycles` runs right after `router.slots`. It reads the slot point `x`, the five folds and
the cycle point `r₁` of `spartan.outer`, and with a straddle family the pending cycle claim
`residual + c_mem`. `memory.read` reads both outputs: `c_mem` from `router.slots` and `r₃` from
`router.cycles`. So the front chain outputs both outputs and carries the claims of
`router.slots` that `router.cycles` does not read: `c_mem = α G_R(r_bit)`, the entry and output
claims at `x`, and with no family the rank side claims at `x`. It also outputs the store family's
draws of the value bind as the field `storeIncrement`, with the store increment claim on them,
which `reduce.cycles` reads.

This file states the seam between the two stages and writes the two lines with the output line
as one named stage, `zicclsmSlotsCyclesStage`, in either form:

```
protocol
  input x
  run s ← fun _ => (p.slotsForm view bitsOf G deg straddle).script x.slots
  run w, oracles o ← fun _ => (zicclsmCyclesStage p view bitsOf straddle).script s
  output (ZicclsmChainOut.mk s w x.storeIncrement), oracles o
```

`router.cycles` reads the slots output through a `Stage.comap` of a named stage of each form:
`zicclsmCyclesDeclaredStage` on `ZicclsmSlotsOutput.cycleInput` with a family and
`zicclsmCyclesPlainStage` on `ZicclsmSlotsOutput.cyclesInput` without one.

* **Folds.** The fold claims of `router.slots` are those of `router.cycles`
  (`zicclsmCycleRouters_foldsHold_iff`).
* **Protection, ranks, entry and outputs.** The side claims at `x` of `router.slots` are the side
  claims that `router.cycles` reads, or are carried past it.
* **Gathers.** With a family, `ZicclsmGatherTablesRead` makes the gather claim of
  `router.cycles` the trace share that `router.slots` leaves.

## Main definitions

* `ZicclsmFrontParams.slotSide`: the side family of `router.slots`, the data side family.
* `zicclsmSlotsCarried`, `zicclsmSlotsCarriedPlain`: the claims of `router.slots` that
  `router.cycles` does not read, with and without a family.
* `Stage.comap`: a stage on an input read through a map.
* `ZicclsmCyclesOutput`: the output claims of `router.cycles` in either form, with the fields
  that a straddle family adds (`ZicclsmCyclesStraddle`).
* `zicclsmCyclesDeclaredStage`, `zicclsmCyclesPlainStage`: `router.cycles` with and without a
  family, outputting a `ZicclsmCyclesOutput`.
* `zicclsmCyclesStage`: `router.cycles` in either form, on the output of `router.slots`.
* `ZicclsmChainOut`, `zicclsmChainSide`, `zicclsmChainPost`: the output of the chain, the claims
  beside it and its output claims.
* `ZicclsmSlotsCyclesInput`, `zicclsmSlotsCyclesStage`: the last two lines of the chain as one
  stage.

## Main statements

* `slotsToCyclesZicclsmPlain_iff`, `slotsToCyclesZicclsm_iff`: the output claims of
  `router.slots` are the input claims of `router.cycles` with the carried claims, without and
  with a declared family.
* `zicclsmCyclesStage_cert`, `zicclsmCyclesStage_errBound`: `router.cycles` in either form.
* `eval_zicclsmCyclesPlain`: the checks of `router.cycles` with no declared family.
* `soundAt_slotsCycles`, `completeAt_slotsCycles`: the last two lines of the chain, sound and
  complete.
* `zicclsmSlotsCyclesStage_cert`: the seam stage is certified.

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

variable (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm))

/-- **The side family of `router.slots` in the front chain**: the data side family of the chain
(protection, rank agreement, entry and outputs), whose claims `router.slots` reduces to the slot
point `x`. It does not read the input claims of `router.slots`. -/
abbrev ZicclsmFrontParams.slotSide :
    SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm) → O.Data → p.DataIndex →
      MvPolynomial (Fin 17) F128 :=
  fun _ => p.dataSide view bitsOf

/-- **The front's side output claims at `x`**: the protection side claims, the rank side claims,
and the entry and output claims at `x`. -/
theorem ZicclsmFrontParams.slotSide_post_iff
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data)
    (x : Fin 17 → F128) :
    (∀ i, MvPolynomial.eval x (p.slotSide view bitsOf y d i) = 0) ↔
      (∀ i, MvPolynomial.eval x (p.protectionSide d i) = 0) ∧
        (∀ i, MvPolynomial.eval x ((zicclsmLinkBits adm view bitsOf).rankSide d i) = 0) ∧
          p.IoSideAt bitsOf x d :=
  Sum.forall.trans (and_congr Iff.rfl
    (Sum.forall.trans (and_congr Iff.rfl (p.ioSide_eval_iff bitsOf x d))))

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
rank side claims and the entry and output claims at `x`. -/
def zicclsmSlotsCarriedPlain (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) false)
    (d : O.Data) : Prop :=
  ZicclsmRankSideAt view bitsOf y.x d ∧ p.IoSideAt bitsOf y.x d

/-- **The seam from `router.slots` to `router.cycles` with no declared family**: the output
claims of `router.slots` and the one-hot claim are the input claims of `router.cycles` at the
mapped input, together with the claims that `router.cycles` does not read
(`zicclsmSlotsCarriedPlain`). -/
theorem slotsToCyclesZicclsmPlain_iff
    (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) false) (d : O.Data) :
    ZicclsmSlotsOutput.Holds (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf) y d ∧
        ZicclsmChunksOneHot adm bitsOf d ↔
      ((zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)).Pre
          y.cyclesInput d ∧ zicclsmSlotsCarriedPlain p view bitsOf y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf y.input d y.x
  constructor
  · rintro ⟨⟨folds, side, -⟩, mirrors⟩
    obtain ⟨data, ranks, io⟩ := hside.mp side
    exact ⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, ranks, io⟩
  · rintro ⟨⟨folds, sides⟩, ranks, io⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨hf.mp folds, hside.mpr ⟨data, ranks, io⟩, trivial⟩, mirrors⟩

/-- **The claims of `router.slots` that `router.cycles` does not read, with a family**: the exit
field `c_mem = α G_R(r_bit)`, which `memory.read` reads, the entry and output claims at `x`, and
that every declared family's record table fits the trace, a claim on the committed data that
passes on. -/
def zicclsmSlotsCarried (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) true)
    (d : O.Data) : Prop :=
  y.pending.memory = y.pending.alpha * MvPolynomial.eval y.bitPoint (G.ram y.input.gathers d) ∧
    p.IoSideAt bitsOf y.x d ∧ ZicclsmLinksValid adm view bitsOf d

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
    ZicclsmSlotsOutput.Holds (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf)
        y d ∧ (ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d) ↔
      (zicclsmCyclesDeclared p view bitsOf).Pre y.cycleInput d ∧
        zicclsmSlotsCarried p view bitsOf G y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf y.input d y.x
  have hr := (zicclsmLinkBits adm view bitsOf).rankSide_eval_iff y.toPrefix d
  have hg : (zicclsmLinkTables adm view bitsOf).GatherHolds y.toPrefix d y.pending.trace ↔
      y.pending.trace =
        y.pending.alpha * MvPolynomial.eval y.bitPoint (G.trace y.input.gathers d) := by
    rw [StraddleCycleTables.GatherHolds]
    exact Iff.of_eq (congrArg (y.pending.trace = ·) (gather y.toPrefix d))
  constructor
  · rintro ⟨⟨folds, side, trace, memory⟩, mirrors, valid⟩
    obtain ⟨data, ranks, io⟩ := hside.mp side
    exact ⟨⟨⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, hg.mpr trace⟩,
      fun s _ => hr.mp ranks s⟩, memory, io, valid⟩
  · rintro ⟨⟨⟨⟨folds, sides⟩, trace⟩, ranks⟩, memory, io, valid⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨hf.mp folds, hside.mpr ⟨data, hr.mpr fun s => ranks s (valid s), io⟩,
      hg.mp trace, memory⟩, mirrors, valid⟩

/-! ## `router.cycles` in either form -/

section Comap

variable {In In' Out : Type}

/-- **The stage `s` on an input read through `f`**: the verifier runs `s` on `f x`. The input
claims at `x` are those of `s` at `f x`; the messages, challenges, output claims and errors are
those of `s`. -/
def Stage.comap (s : Stage O In Out) (f : In' → In) : Stage O In' Out where
  spec := s.spec
  script x := s.script (f x)
  Pre x := s.Pre (f x)
  Post := s.Post
  err := s.err
  errBound := s.errBound

/-- **`s.comap f` is certified when `s` is**: each of its runs is a run of `s` at `f x`. -/
theorem Stage.Cert.comap {s : Stage O In Out} (c : s.Cert) (f : In' → In) : (s.comap f).Cert :=
  Stage.Cert.of_inputs (fun x => c.keeps (f x)) (fun _ _ pre => c.completeAt pre)
    (fun x d => c.soundAt (f x) d) c.bound

end Comap

variable (adm) in
/-- **What a straddle family adds to the output of `router.cycles`**: the output of the hosted
gather and straddle members and the bind coefficients $\beta_P$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:674-689` (the outputs, points and straddle
draws that `read_cycles` returns) -/
structure ZicclsmCyclesStraddle where
  /-- The output of the hosted members: the link draws and claims, passed on, the cycle point
  $r_3$ and the sent cells (code, address, record and trace weights). -/
  hosted : StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT
  /-- The bind coefficients $\beta_P$, one per declared family. -/
  bind : StraddleBindDraws adm.occupancy

variable (adm) in
/-- What a straddle family adds to the output of `router.cycles`: the hosted output and the bind
coefficients with a family (`straddle = true`), nothing with none. -/
abbrev ZicclsmCyclesPending : Bool → Type
  | true => ZicclsmCyclesStraddle adm
  | false => Unit

/-- **The output claims of `router.cycles` for `RV64I_Zicclsm`** in the form `straddle`: the
output claims of the cycle routers (their point, from $r_3$, and their sent cells), and with a
straddle family the hosted members' output and the bind coefficients. `memory.read` reads $r_3$
from it (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50`). -/
structure ZicclsmCyclesOutput (straddle : Bool) where
  /-- The output claims of the cycle routers. -/
  routers : CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell
  /-- With a straddle family, the hosted members' output and the bind coefficients
  (`ZicclsmCyclesStraddle`); nothing without one. -/
  family : ZicclsmCyclesPending adm straddle

variable {view bitsOf} in
/-- The output of the hosted batch and the bind as an output of `router.cycles` with a family. -/
def ZicclsmCyclesOutput.ofDeclared
    (w : WithValue (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell ×
      StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT)
      (StraddleBindDraws adm.occupancy)) :
    ZicclsmCyclesOutput view bitsOf true :=
  ⟨w.claims.1, ⟨w.claims.2, w.value⟩⟩

variable {view bitsOf} in
/-- An output of `router.cycles` with a family as the output of the hosted batch and the bind. -/
def ZicclsmCyclesOutput.toDeclared (o : ZicclsmCyclesOutput view bitsOf true) :
    WithValue (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell ×
      StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT)
      (StraddleBindDraws adm.occupancy) :=
  ⟨(o.routers, o.family.hosted), o.family.bind⟩

/-- **`router.cycles` with no declared family**: the cycle routers with their side families, on
`r₁`, `x` and the five folds of the slots output. -/
abbrev zicclsmCyclesPlain :
    Stage O (CycleRoutersInput adm.layout.logT)
      (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell) :=
  (zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)

/-- **`router.cycles` with a declared family, outputting a `ZicclsmCyclesOutput`**: the hosted
batch with the link draw and the gather member (`zicclsmCyclesDeclared`), on its own input with
the pending cycle claim `residual + c_mem`. Its output claims are those of the hosted batch, read
at the fields `routers` and `family`. -/
def zicclsmCyclesDeclaredStage :
    Stage O (ZicclsmCycleInput (ZicclsmSlotsOut adm)) (ZicclsmCyclesOutput view bitsOf true) :=
  (zicclsmCyclesDeclared p view bitsOf).mapOut ZicclsmCyclesOutput.ofDeclared
    (zicclsmCyclesDeclared p view bitsOf).Pre
    fun o d => (zicclsmCyclesDeclared p view bitsOf).Post o.toDeclared d

/-- **`router.cycles` with no declared family, outputting a `ZicclsmCyclesOutput`**: the cycle
routers with their side families (`zicclsmCyclesPlain`), on `r₁`, `x` and the five folds. Its
output claims are those of the cycle routers, read at the field `routers`. -/
def zicclsmCyclesPlainStage :
    Stage O (CycleRoutersInput adm.layout.logT) (ZicclsmCyclesOutput view bitsOf false) :=
  (zicclsmCyclesPlain p view bitsOf).mapOut (fun r => ⟨r, ()⟩)
    (zicclsmCyclesPlain p view bitsOf).Pre
    fun o d => (zicclsmCyclesPlain p view bitsOf).Post o.routers d

/-- **`router.cycles` in the form `straddle`**, on the output of `router.slots`: with a family
`zicclsmCyclesDeclaredStage` on the slots output with the pending cycle claim
(`ZicclsmSlotsOutput.cycleInput`), with none `zicclsmCyclesPlainStage` on `r₁`, `x` and the five
folds (`ZicclsmSlotsOutput.cyclesInput`). -/
def zicclsmCyclesStage : (straddle : Bool) →
    Stage O (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle)
      (ZicclsmCyclesOutput view bitsOf straddle)
  | true => (zicclsmCyclesDeclaredStage p view bitsOf).comap ZicclsmSlotsOutput.cycleInput
  | false => (zicclsmCyclesPlainStage p view bitsOf).comap ZicclsmSlotsOutput.cyclesInput

/-- `router.cycles` with a declared family is certified. -/
theorem zicclsmCyclesDeclaredStage_cert : (zicclsmCyclesDeclaredStage p view bitsOf).Cert :=
  Stage.Cert.mapOut (g := ZicclsmCyclesOutput.ofDeclared)
    (Pre := (zicclsmCyclesDeclared p view bitsOf).Pre)
    (Post := fun o d => (zicclsmCyclesDeclared p view bitsOf).Post o.toDeclared d)
    (routerCyclesZicclsmStage_cert _ _ ((zicclsmCycleBatch_memberFacts adm view bitsOf).comap _)
      (zicclsmLinkTables_readsNative view bitsOf))
    (fun _ _ => Iff.rfl) fun _ _ => Iff.rfl

/-- `router.cycles` with no declared family is certified. -/
theorem zicclsmCyclesPlainStage_cert : (zicclsmCyclesPlainStage p view bitsOf).Cert :=
  Stage.Cert.mapOut (g := fun r => ZicclsmCyclesOutput.mk (straddle := false) r ())
    (Pre := (zicclsmCyclesPlain p view bitsOf).Pre)
    (Post := fun o d => (zicclsmCyclesPlain p view bitsOf).Post o.routers d)
    ((zicclsmCycleBatch adm view bitsOf).stageWithSide_cert
      (zicclsmCycleBatch_memberFacts adm view bitsOf) _)
    (fun _ _ => Iff.rfl) fun _ _ => Iff.rfl

/-- `router.cycles` is certified in either form. -/
theorem zicclsmCyclesStage_cert (straddle : Bool) :
    (zicclsmCyclesStage p view bitsOf straddle).Cert := by
  cases straddle
  · exact (zicclsmCyclesPlainStage_cert p view bitsOf).comap ZicclsmSlotsOutput.cyclesInput
  · exact (zicclsmCyclesDeclaredStage_cert p view bitsOf).comap ZicclsmSlotsOutput.cycleInput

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

open Interactive OracleComp in
/-- **The verifier's checks of `router.cycles` with no declared family**, in transcript order, on
the slots output `y`, whose `r₁`, `x` and five folds form the input `c`. On the coefficients `β`,
the rounds and the sent cells, let `r` be the point of the rounds decoded
from the combined claim `∑_m β_m v_m` and `v'` the final value. The verifier makes the round
checks, then the terminal check
$$v' = \sum_\rho \beta_\rho\, \iota_\rho(r)\, t_\rho(r),$$
over the cycle routers `ρ`, where `ι_ρ` scales a router whose rounds start late and `t_ρ` is its
term at the sent cells. It outputs the routers' claims at the points of `r`, with nothing for a
straddle family, and keeps the committed data. No member defers, so the terminal check always
tests the sum. `read_cycles` runs the cycle batch through the stage engine
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:674-679`), which draws `β` and decodes the
rounds from the combined claim (`crates/binary-jolt-verifier/src/stages/engine.rs:723-737`),
reads the sent cells at the points of `r` (`engine.rs:740-742`) and checks the final value against
the weighted terms (`engine.rs:745-796`; with no deferring member, line 795). -/
theorem eval_zicclsmCyclesPlain
    (y : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) false) (d : O.Data)
    (β : (zicclsmCycleBatch adm view bitsOf).Member → F128)
    (rounds : OracleTranscript (zicclsmCycleBatch adm view bitsOf).roundsSpec)
    (sent : (zicclsmCycleBatch adm view bitsOf).SentOut) :
    ((zicclsmCyclesStage p view bitsOf false).script y).eval d
        (Generic.Transcript.append _ (fun _ => _)
          ((zicclsmCycleBatch adm view bitsOf).transcript β rounds sent) ⟨⟩) =
      let B := zicclsmCycleBatch adm view bitsOf
      let c := y.cyclesInput
      let claim := B.combinedClaim c β
      let tr := B.decode claim rounds
      let r := B.point tr
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          ∑ m, β m * (B.window m).idleScale r * B.term c (B.points c r) sent m)⟩],
        ⟨B.makeOutput c (B.points c r) β sent none, ()⟩, d) := by
  have h := (zicclsmCycleBatch adm view bitsOf).eval_stage y.cyclesInput d β rounds sent
  have hD : (zicclsmCycleBatch adm view bitsOf).deferred = none := rfl
  simp only [hD, reduceCtorEq, ↓reduceIte, ne_eq, not_true_eq_false, false_or,
    Option.map_none] at h
  refine (Stage.eval_mapOut (zicclsmCyclesPlain p view bitsOf)
    (fun r => ZicclsmCyclesOutput.mk (straddle := false) r ())
    (zicclsmCyclesPlain p view bitsOf).Pre
    (fun o d => (zicclsmCyclesPlain p view bitsOf).Post o.routers d) y.cyclesInput d
    ((zicclsmCycleBatch adm view bitsOf).transcript β rounds sent)).trans ?_
  exact congrArg (fun r => (r.1, ZicclsmCyclesOutput.mk (straddle := false) r.2.1 (), r.2.2)) h

/-! ## The output of the chain -/

/-- **The output of the front chain** in the form `straddle`: the outputs of `router.slots` and of
`router.cycles`, which `memory.read` both reads
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50`), and the store family's draws
of the value bind, for the store increment claim, which `reduce.cycles` reads from the straddle
registrations (`crates/binary-jolt-verifier/src/verifier/reduce.rs:48`). -/
structure ZicclsmChainOut (straddle : Bool) where
  /-- The output claims of `router.slots`. -/
  slots : ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle
  /-- The output claims of `router.cycles`. -/
  cycles : ZicclsmCyclesOutput view bitsOf straddle
  /-- The store family's draws, for the store increment claim (`zicclsmStoreIncrementClaim`). -/
  storeIncrement : ZicclsmStoreDraws adm

variable (adm) in
/-- **The claims about the committed data that pass beside the front**: every address chunk is
one-hot (`ZicclsmChunksOneHot`), and with a family every record table fits the trace
(`ZicclsmLinksValid`). -/
def zicclsmChainSide : (straddle : Bool) → O.Data → Prop
  | true, d => ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d
  | false, d => ZicclsmChunksOneHot adm bitsOf d

/-- **The output claims of the front chain** in the form `straddle`: the claims of
`router.slots` that `router.cycles` does not read (`zicclsmSlotsCarried`,
`zicclsmSlotsCarriedPlain`), the output claims of `router.cycles`, and the store increment claim
on the field `storeIncrement`. -/
def zicclsmChainPost :
    (straddle : Bool) → ZicclsmChainOut view bitsOf straddle → O.Data → Prop
  | true, w, d => zicclsmSlotsCarried p view bitsOf G w.slots d ∧
      (zicclsmCyclesStage p view bitsOf true).Post w.cycles d ∧
      zicclsmStoreIncrementClaim adm view bitsOf w.storeIncrement d
  | false, w, d => zicclsmSlotsCarriedPlain p view bitsOf w.slots d ∧
      (zicclsmCyclesStage p view bitsOf false).Post w.cycles d ∧
      zicclsmStoreIncrementClaim adm view bitsOf w.storeIncrement d

/-! ## The last two lines -/

variable (deg : ∀ y d i j, (p.slotSide view bitsOf y d i).degreeOf j ≤ 2)

/-- **`router.slots` in the form `straddle`** with the front's side family (`slotSide`). -/
abbrev ZicclsmFrontParams.slotsForm (straddle : Bool) :
    Stage O (SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm))
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle) :=
  routerSlotsZicclsmForm (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf) deg
    straddle

/-- **The `router.slots` and `router.cycles` lines with the `output` line are sound** from the
input claims of `router.slots`, the claims beside the front and the store increment claim on the
store family's draws `inc`, when, with a family, the gather tables are the value bind's. The slots
claims and the claims beside give the input claims of `router.cycles` and the carried claims
(`slotsToCyclesZicclsm_iff`, `slotsToCyclesZicclsmPlain_iff`); a false carried claim or a false
store increment claim stays false, since `router.cycles` keeps the data and the output line
outputs `inc` unchanged. -/
theorem soundAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (inc : ZicclsmStoreDraws adm)
    (d : O.Data) :
    SoundAt (((p.slotsForm view bitsOf G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script s).bind fun w =>
        outputLine (ZicclsmChainOut.mk s w inc))
      d ((p.slotsForm view bitsOf G deg straddle).Pre y d ∧
        zicclsmChainSide adm view bitsOf straddle d ∧
          zicclsmStoreIncrementClaim adm view bitsOf inc d)
      (zicclsmChainPost p view bitsOf G straddle)
      ((p.slotsForm view bitsOf G deg straddle).errThen
        (zicclsmCyclesStage p view bitsOf straddle).errThenOutput) := by
  have cS :=
    routerSlotsZicclsmForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindScope (frame := zicclsmChainSide adm view bitsOf straddle d ∧
    zicclsmStoreIncrementClaim adm view bitsOf inc d) id fun s => ?_
  have post := Iff.of_eq (congrFun (congrFun
    (routerSlotsZicclsmForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg) s) d)
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := slotsToCyclesZicclsmPlain_iff p view bitsOf G s d
    exact cC.bindScope (frame := zicclsmSlotsCarriedPlain p view bitsOf s d ∧
      zicclsmStoreIncrementClaim adm view bitsOf inc d)
      (fun ⟨c, carried, i⟩ => ⟨post.mpr (link.mpr ⟨c, carried⟩).1, (link.mpr ⟨c, carried⟩).2, i⟩)
      fun _ => soundAt_output fun h => ⟨h.2.1, h.1, h.2.2⟩
  · have link := slotsToCyclesZicclsm_iff p view bitsOf G (gather rfl) s d
    exact cC.bindScope (frame := zicclsmSlotsCarried p view bitsOf G s d ∧
      zicclsmStoreIncrementClaim adm view bitsOf inc d)
      (fun ⟨c, carried, i⟩ => ⟨post.mpr (link.mpr ⟨c, carried⟩).1, (link.mpr ⟨c, carried⟩).2, i⟩)
      fun _ => soundAt_output fun h => ⟨h.2.1, h.1, h.2.2⟩

/-- **The `router.slots` and `router.cycles` lines with the `output` line are complete** from
the input claims of `router.slots`, the claims beside the front and the store increment claim on
`inc`, under the premise of `soundAt_slotsCycles`. -/
theorem completeAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    {y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)} {inc : ZicclsmStoreDraws adm}
    {d : O.Data} (pre : (p.slotsForm view bitsOf G deg straddle).Pre y d)
    (side : zicclsmChainSide adm view bitsOf straddle d)
    (increment : zicclsmStoreIncrementClaim adm view bitsOf inc d) :
    CompleteAt (((p.slotsForm view bitsOf G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script s).bind fun w =>
        outputLine (ZicclsmChainOut.mk s w inc))
      d fun z e => e = d ∧ zicclsmChainPost p view bitsOf G straddle z d := by
  have cS :=
    routerSlotsZicclsmForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindComplete pre fun s h => ?_
  have post := Iff.of_eq (congrFun (congrFun
    (routerSlotsZicclsmForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg) s) d)
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := (slotsToCyclesZicclsmPlain_iff p view bitsOf G s d).mp ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw, increment⟩
  · have link := (slotsToCyclesZicclsm_iff p view bitsOf G (gather rfl) s d).mp
      ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw, increment⟩

/-! ## The last two lines as one stage -/

variable (adm) in
/-- **The input of the last two lines of the front chain**: the input claims of `router.slots`
and the store family's draws of the value bind, which pass beside both lines to the output. -/
structure ZicclsmSlotsCyclesInput where
  /-- The input claims of `router.slots`. -/
  slots : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)
  /-- The store family's draws, for the store increment claim (`zicclsmStoreIncrementClaim`). -/
  storeIncrement : ZicclsmStoreDraws adm

/-- **The `router.slots` and `router.cycles` lines of the front chain as one stage**, in the
form `straddle`:

```
protocol
  input x
  run s ← fun _ => (p.slotsForm view bitsOf G deg straddle).script x.slots
  run w, oracles o ← fun _ => (zicclsmCyclesStage p view bitsOf straddle).script s
  output (ZicclsmChainOut.mk s w x.storeIncrement), oracles o
```

`router.slots` routes the values to the slots; `router.cycles` reads its output `s`
(`zicclsmCyclesStage`, a `Stage.comap` of the stage of each form). The input claims are those of
`router.slots`, the claims beside the front (`zicclsmChainSide`) and the store increment claim on
the store draws; the output claims are `zicclsmChainPost`. Each challenge is charged by the stage
that draws it. -/
def zicclsmSlotsCyclesStage (straddle : Bool) :
    Stage O (ZicclsmSlotsCyclesInput adm) (ZicclsmChainOut view bitsOf straddle) where
  spec := (p.slotsForm view bitsOf G deg straddle).spec.append fun _ =>
    (zicclsmCyclesStage p view bitsOf straddle).specThenOutput
  script :=
    protocol
      input x
      run s ← fun _ => (p.slotsForm view bitsOf G deg straddle).script x.slots
      run w, oracles o ← fun _ => (zicclsmCyclesStage p view bitsOf straddle).script s
      output (ZicclsmChainOut.mk s w x.storeIncrement), oracles o
  Pre x d := (p.slotsForm view bitsOf G deg straddle).Pre x.slots d ∧
    zicclsmChainSide adm view bitsOf straddle d ∧
      zicclsmStoreIncrementClaim adm view bitsOf x.storeIncrement d
  Post := zicclsmChainPost p view bitsOf G straddle
  err := (p.slotsForm view bitsOf G deg straddle).errThen
    (zicclsmCyclesStage p view bitsOf straddle).errThenOutput
  errBound := (p.slotsForm view bitsOf G deg straddle).errBound +
    (zicclsmCyclesStage p view bitsOf straddle).errBound

/-- **The seam stage is the two scripts bound in order**, by definition. -/
theorem zicclsmSlotsCyclesStage_eq_bind (straddle : Bool) (x : ZicclsmSlotsCyclesInput adm) :
    (zicclsmSlotsCyclesStage p view bitsOf G deg straddle).script x =
      ((p.slotsForm view bitsOf G deg straddle).script x.slots).bind fun s =>
      ((zicclsmCyclesStage p view bitsOf straddle).script s).bind fun w =>
      outputLine (ZicclsmChainOut.mk s w x.storeIncrement) :=
  rfl

/-- **The seam stage is certified** when, with a family, the gather tables of `router.cycles` are
the value bind's: it is sound by `soundAt_slotsCycles`, complete by `completeAt_slotsCycles`, and
its error is the sum of the two stages' errors. -/
theorem zicclsmSlotsCyclesStage_cert (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G) :
    (zicclsmSlotsCyclesStage p view bitsOf G deg straddle).Cert := by
  have cS :=
    routerSlotsZicclsmForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  refine Stage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_)
    fun path => ?_
  · exact eval_bind_keeps (cS.keeps _ d) (fun _ => eval_bind_keeps (cC.keeps _ d)
      fun _ _ => rfl) tr
  · exact completeAt_slotsCycles p view bitsOf G deg straddle gather pre.1 pre.2.1 pre.2.2
  · exact soundAt_slotsCycles p view bitsOf G deg straddle gather x.slots x.storeIncrement d
  · exact cS.sum_errThen_le cC.sum_errThenOutput_le path

end BinaryJoltQed.Piop.Stages
