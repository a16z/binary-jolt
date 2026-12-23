import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.CycleJoinHost
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.CycleRows
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.NodeCounts
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.CycleJoinStep

/-!
# The cycle join priced at its rows, on the host that runs it

The cycle-join certificate `cycleJoinStep_checkedAt` takes two pricing premises. The rows must
price the router steps exactly (`exact`), and they must give the router steps' errors
(`errors`). The router steps are three: the step before the join, the configured join, and the
step after it.

This file splits both premises into the three parts. The two neighbours' parts follow from
any rows that price them exactly. The join's part is the named premise `CycleRowsPriceJoin`.

The ledger's own rows of `router.cycles` are `FullShape.routerCyclesRows`: the link phase, the
batching, the cycle Sum-check and its exit. They hold no row of the slot batch or of
`memory.value`. Rust runs those in other stages (`verify_body`). So at these rows alone the
neighbours must draw nothing.

## Main definitions

* `FullShape.routerCyclesRows`: the ledger's rows of `router.cycles`.
* `CycleRowsPriceJoin`: rows that price the configured join exactly, at the join's errors.

## Main results

* `FullShape.cycleHostRows_eq`: the host's cycle rows are those of `router.cycles`, then the
  crossing weights.
* `joinSpec_exactlyPricedBy`, `joinErrors_eq_ledgerError`: the two premises from the three
  parts.
* `HostBatches.withCycleJoin_checkedAt`: the certificate at `router.cycles` of the host that runs
  the cycle join, with no premise on the host's step.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Router.Slots (Errors)
open Spec.Full.Epoch1 (Shape)
open BinaryJoltQed.Piop.Binary (PortedClaims CycleStage DigitPointer)
open BinaryJoltQed.Piop.Keccak.Link (LocalLogsOf)
open Ledger.Full (FullShape KeccakShape lift)
open scoped ENNReal

/-! ### The ledger's rows of `router.cycles` -/

/-- **The ledger's rows of `router.cycles`.** The link phase, the absorb of the cycle inputs
when some port or crossing sends them, the batching, the cycle Sum-check and its exit. The
crossing weights that follow belong to the stage `crossing.weights`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:449` (`read_cycles`, the call of
`cycle_batch`) -/
def FullShape.routerCyclesRows (full : FullShape) : List Ledger.Epoch1.Event :=
  Ledger.Epoch1.draw .link (.phase 1) [full.linkGroups] ++
    (if full.ports.isEmpty && full.base.crossings.isEmpty then [] else [.absorb .cycleInputs]) ++
    Ledger.Epoch1.plainLinear (.batching .cycles) (5 + full.cycleMembers.length) ++
    Ledger.Epoch1.sumcheck ⟨.cycles, .binary, full.base.logT, 5, full.cycleMembers, [], []⟩ ++
    full.base.exit .cycles

/-- **The host's cycle rows are those of `router.cycles`, then the crossing weights.**
`crates/binary-jolt-verifier/src/verifier/lanes.rs:455` (`read_cycles`, the straddle bind) -/
theorem FullShape.cycleHostRows_eq (full : FullShape) :
    FullShape.cycleHostRows full = FullShape.routerCyclesRows full ++
      Ledger.Epoch1.plainLinear .straddleWeights full.base.crossings.length :=
  rfl

/-! ### The two premises from three parts -/

section Parts

variable {O : OracleBundle} (stage : CycleStage O) {preSpec afterSpec : OracleProtocolSpec}

/-- **Rows that price the configured join exactly, at the join's errors.** `exact` says that the
rows price every draw of the join and every path uses all of them. `errors` says that each draw
takes the join's own error: `linkError` for the link draw, then the batch core's errors.

How to read it: this is the join's part of the two pricing premises. It is not proved for
`FullShape.routerCyclesRows`. That needs a map from the join's configuration to the ledger shape.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
structure CycleRowsPriceJoin (linkError : ℝ≥0∞) (rows : List Ledger.Full.Event) : Prop where
  /-- The rows price the join exactly. -/
  exact : ExactlyPricedBy rows stage.spec
  /-- Each draw of the join takes the join's own error. -/
  errors : Router.Cycles.configuredRoundError stage.admitted.logT linkError stage.phase
    stage.batch.count stage.batch.Opening = ledgerError rows stage.spec

/-- **Exact prices of the three parts price the router steps exactly.** The rows are those of
the step before the join, then the join's, then those of the step after it. -/
theorem joinSpec_exactlyPricedBy {preRows joinRows afterRows : List Ledger.Full.Event}
    (pre : ExactlyPricedBy preRows preSpec) (join : ExactlyPricedBy joinRows stage.spec)
    (after : ExactlyPricedBy afterRows afterSpec) :
    ExactlyPricedBy (preRows ++ (joinRows ++ afterRows)) (stage.joinSpec preSpec afterSpec) :=
  pre.append fun _ => join.append fun _ => after

/-- **The router steps' errors are read from the rows of the three parts.** Take the errors of
the two neighbours from their rows. If the join's rows give the join's errors, then
`CycleStage.joinErrors` is the error read from all the rows.

Why the premises are there: exact prices of the first two parts place each later draw on its
own row (`ledgerError_append`). -/
theorem joinErrors_eq_ledgerError {preRows joinRows afterRows : List Ledger.Full.Event}
    (linkError : ℝ≥0∞) (pre : ExactlyPricedBy preRows preSpec)
    (join : ExactlyPricedBy joinRows stage.spec)
    (rounds : Router.Cycles.configuredRoundError stage.admitted.logT linkError stage.phase
      stage.batch.count stage.batch.Opening = ledgerError joinRows stage.spec) :
    stage.joinErrors linkError (ledgerError preRows preSpec) (ledgerError afterRows afterSpec) =
      ledgerError (preRows ++ (joinRows ++ afterRows)) (stage.joinSpec preSpec afterSpec) := by
  unfold BinaryJoltQed.Piop.Binary.CycleStage.joinErrors
  rw [rounds, ledgerError_append _ join, ledgerError_append _ pre]

end Parts

/-! ### The certificate on the host that runs the join -/

section Host

variable {s : Shape} (placed : s.core.Placed) (pc : UInt64)
  (geometry : Reduce.Ports.Epoch1.Geometry) (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (inputs : UnreadInputs s) {I σ : Type}

/-- **The certificate at `router.cycles` of the host that runs the cycle join.** The host is
`hb.withCycleJoin d`, so no premise says what its `router.cycles` step is. The step is
certified at the rows of the step before the join, the join's rows, then the rows of the step
after it. It goes from `JoinStart` to the join's output claims and the port exit claims
`PortExitHolds`.

Why each premise is there:
* `agree`, `contract`, `linkSound`, `hPre`: the configured join's own soundness, as in
  `cycleJoinStep_checkedAt`. The step before the join is sound at the errors of its rows.
* `preExact`, `afterExact`: the rows of the two neighbours price them exactly.
* `priced`: the join's rows price it exactly, at its errors. At the ledger's rows of
  `router.cycles` this is the open premise, and the neighbours' rows are empty.
* `joined_merge`: the value passed on records the router steps' output.
`crates/binary-jolt-verifier/src/verifier.rs:72` (`verify_body`, the call of `read_cycles`) -/
theorem Schedule.HostBatches.withCycleJoin_checkedAt
    (hb : Schedule.HostBatches I (committedBundle s) σ)
    (d : Schedule.CycleJoinStage I (committedBundle s) σ)
    (ext : Schedule.Extensions I (committedBundle s) σ)
    (sent : d.link.Pre → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported : d.host.Joined → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported_after : ∀ u out (data : (committedBundle s).Data) tr,
      reported ((d.link.after u out).eval data tr).2.1 = sent u)
    (linkError : ℝ≥0∞) (agree : d.stage.batch.TerminalAgrees)
    (contract : d.stage.native.OutputContract)
    (linkSound : Router.Cycles.LinkPhaseSound linkError d.stage.phase d.stage.native
      d.stage.hosted)
    (digits : DigitPointer (committedBundle s) d.view.logT) (data : (committedBundle s).Data)
    {outerOk : d.host.Outer → Prop} {preRows rows afterRows : List Ledger.Full.Event}
    (preExact : ExactlyPricedBy preRows d.preSpec)
    (afterExact : ExactlyPricedBy afterRows d.afterSpec)
    (priced : CycleRowsPriceJoin d.stage linkError rows)
    (hPre : d.link.PreSound
      (d.link.portedExit (committedInventory placed pc geometry admitted hlogs mirrors inputs)
        sent reported reported_after) digits data outerOk (ledgerError preRows d.preSpec))
    (joined : σ → d.host.Joined) (joined_merge : ∀ v z, joined (d.merge v z) = z) (i : I) :
    (Schedule.stageStep (hb.withCycleJoin d) ext .routerCycles).CheckedAt
      (preRows ++ (rows ++ afterRows)) i data
      (fun v => JoinStart d.host digits data outerOk (d.outerOf i v) (d.sigmaOf i v)
        (d.lambdasOf i v))
      (fun v => d.stage.OutputHolds (d.link.cycleOutput (joined v)) data ∧
        PortExitHolds placed pc geometry admitted hlogs mirrors inputs
          (reported (joined v)) data) := by
  rw [hb.stageStep_withCycleJoin d ext]
  exact Schedule.CycleJoinStage.toStep_checkedAt placed pc geometry admitted hlogs mirrors inputs
    d sent reported reported_after linkError agree contract linkSound digits data
    (ledgerError preRows d.preSpec) (ledgerError afterRows d.afterSpec) hPre _
    (joinSpec_exactlyPricedBy d.stage preExact priced.exact afterExact)
    (joinErrors_eq_ledgerError d.stage linkError preExact priced.exact priced.errors)
    joined joined_merge i

end Host

end BinaryJoltQed.Piop.Composition.Full
