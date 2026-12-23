import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.CycleJoinPricing

/-!
# The router steps priced at the rows of the stages where Rust runs them

The binary host's router steps are three: the step before the join, the configured cycle join,
and the step after it (`BinaryHost.CycleJoin`). Rust runs the three in three different stages.
This file names the ledger rows of each stage and places them in the full ledger.

## Rust's order

* **The slot batch** (the step before the join). Rust runs it as `router.slots`, the last step
  of `read_body`, before `router.cycles` starts.
  `crates/binary-jolt-verifier/src/verifier.rs:70` (`verify_body`, the call of `read_body`),
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:226` (`read_body`, the stage
  mark), `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:227` (the call of
  `slots::verify_stream`). Its rows are the tail of the ledger's slot section
  (`FullShape.slotEvents`): the lane and mix draws, the slot Sum-check and its exit
  (`FullShape.routerSlotsRows`). The head of that section holds the gather registrations, which
  Rust runs earlier in `read_body` (`FullShape.slotRegistrationRows`).
* **The cycle join.** Rust runs it as `router.cycles`, right after `read_body`.
  `crates/binary-jolt-verifier/src/verifier.rs:71` (the stage mark),
  `crates/binary-jolt-verifier/src/verifier.rs:72` (the call of `read_cycles`),
  `crates/binary-jolt-verifier/src/verifier/lanes.rs:449` (`read_cycles`, the call of
  `cycle_batch`). Its rows are the head of the ledger's cycle section
  (`FullShape.routerCyclesRows`): the link phase, the batching, the cycle Sum-check and its exit.
* **`memory.value`** (the step after the join). Rust runs it inside `memory::stream::verify`,
  after `memory.read`, the image and the advice reduction.
  `crates/binary-jolt-verifier/src/verifier.rs:76` (the call of `memory::stream::verify`),
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:37` (`memory.read`),
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:46` (`memory.image`),
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:54` (the advice reduction),
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:66` (the stage mark),
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (the call of
  `memory_value::verify::verify_stream`). Its rows are the ledger's value section
  (`FullShape.memoryValueRows`).

## Where one step differs from the run

The host runs the three parts as one step at `router.cycles`. That step is priced by the three
row lists joined in order. In the ledger the slot batch's rows come right before the join's rows,
so the first part sits where the run puts it. The value rows do not: the ledger puts the rows of
`FullShape.joinGapRows` between the join's rows and theirs. These are the crossing weights, the
cycle stage's add-on rows, `memory.read`, the image and the advice reduction
(`FullShape.schedule_eq_joinParts`). The one step matches the ledger's order only when those rows
are empty (`FullShape.schedule_eq_of_joinGapRows_nil`).

The scheduled host prices the whole wire by the whole ledger, stage after stage. So it needs the
step after the join placed at `memory.value`, as a schedule step of its own. One step at
`router.cycles` fits it only when the gap rows are empty.

## Main definitions

* `FullShape.slotRegistrationRows`, `FullShape.routerSlotsRows`: the two parts of the slot
  section.
* `FullShape.memoryValueRows`: the rows of `memory.value`.
* `FullShape.joinGapRows`: the rows between the join's and those of `memory.value`.

## Main results

* `FullShape.slotEvents_eq`: the slot section is the registrations, then the slot batch.
* `FullShape.schedule_eq_joinParts`: the ledger with the three parts and the gap marked.
* `FullShape.schedule_eq_of_joinGapRows_nil`: without gap rows, the three parts are adjacent.
* `Schedule.HostBatches.withCycleJoin_checkedAt_ledger`: the host's certificate at the rows of
  the three stages, joined in order.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape)
open BinaryJoltQed.Piop.Binary (PortedClaims DigitPointer)
open BinaryJoltQed.Piop.Keccak.Link (LocalLogsOf)
open Ledger.Full (FullShape KeccakShape lift)
open scoped ENNReal

namespace FullShape

variable (full : FullShape)

/-- **The gather registrations of the slot section.** The M gathers, the binary product gathers
and the crossing values and gathers. Rust draws them in `read_body` before the slot batch.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:183` (`read_body`, the call of
`register_integer`) -/
def slotRegistrationRows : List Ledger.Full.Event :=
  lift (full.base.reserved.toList.flatMap (fun bridge =>
        Ledger.Epoch1.draw .membership (.phase 1) [Ledger.group (.point bridge.logRecords) 0] ++
          Ledger.Epoch1.plainLinear .gather (bridge.endpointCount + 2)) ++
      full.base.products.flatMap (fun (product, dims) =>
        Ledger.Epoch1.draw (.binaryGather product) (.phase 2)
          (Ledger.Epoch1.gatherParts (Ledger.group (.point dims.recordBits) 0) 5
            (full.base.finalProduct = some product))) ++
      full.base.crossings.flatMap (fun (family, records) =>
        Ledger.Epoch1.draw (.straddleValue family) (.phase 1)
            [Ledger.group (.point (Ledger.Epoch1.straddleValueWidth family records)) 0] ++
          [.check (.valueIdentity family), .absorb (.straddleTerms family)] ++
          Ledger.Epoch1.draw (.straddleGather family) (.phase 1)
            (Ledger.Epoch1.gatherParts [] 3 (full.base.finalCrossing = some family))))

/-- **The rows of the slot batch, `router.slots`.** Without a closing gather, the lane and mix
draws. Then the slot Sum-check of 17 rounds, with the port prefix when some port family gathers,
and its exit.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:227` (`read_body`, the call of
`slots::verify_stream`) -/
def routerSlotsRows : List Ledger.Full.Event :=
  lift ((if full.base.gathered then [] else
        Ledger.Epoch1.plainLinear .slotLanes 2 ++
          Ledger.Epoch1.plainLinear .slotMix
            (1 + (full.base.reserved.isSome || full.bigint.isSome || full.keccak.isSome).toNat)) ++
      Ledger.Epoch1.sumcheck ⟨.slots, .binary, 17, 2, [],
        if full.slotPrefix then List.replicate 6 2 else [],
        if full.slotPrefix then
          [(6, .slotExit :: if full.keccak.isNone && full.bigint.isNone &&
            full.base.crossings.isEmpty then [] else [.slotMemory])]
        else []⟩ ++
      full.base.exit .slots)

/-- **The rows of `memory.value`**: its challenges, its batching, its Sum-check and its exit.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`, the call of
`memory_value::verify::verify_stream`) -/
def memoryValueRows : List Ledger.Full.Event :=
  lift full.base.valueEvents

/-- **The rows between the join's and those of `memory.value`.** The crossing weights, the
Xbigint record rows, the product rows and the M coverage rows of the cycle stage. Then
`memory.read`, the image of a committed program and the advice reduction.
`crates/binary-jolt-verifier/src/verifier.rs:76` (`verify_body`, the call of
`memory::stream::verify`) -/
def joinGapRows : List Ledger.Full.Event :=
  lift (Ledger.Epoch1.plainLinear .straddleWeights full.base.crossings.length) ++
    (full.bigint.map Ledger.Full.BigintRecords.recordEvents).getD [] ++
    (full.base.products.flatMap fun (product, dims) => productReadsEvents product dims.reads) ++
    lift (cycleCoverageRows full) ++ full.readEvents ++ lift full.base.imageEvents ++
    full.adviceEvents

/-- **The slot section is the registrations, then the slot batch.** -/
theorem slotEvents_eq :
    full.slotEvents = slotRegistrationRows full ++ routerSlotsRows full := by
  simp only [Ledger.Full.FullShape.slotEvents, slotRegistrationRows, routerSlotsRows,
    Ledger.Full.lift_append, List.append_assoc]

/-- **The ledger with the three parts of the router steps marked.** Before them come the front,
the registrations, Keccak, the outer batch and the gather registrations. Then the slot batch's
rows and the join's rows, one after the other. Then the gap rows, then the rows of
`memory.value`, then the rest. -/
theorem schedule_eq_joinParts :
    full.schedule =
      (full.frontEvents ++ full.registrationEvents ++ full.keccakEvents ++ full.outerEvents ++
          slotRegistrationRows full) ++
        routerSlotsRows full ++ lift (routerCyclesRows full) ++ joinGapRows full ++
        memoryValueRows full ++
        (full.bytecodeEvents ++ full.reductionEvents ++ full.openingEvents) := by
  rw [Ledger.Full.FullShape.schedule, slotEvents_eq, cycleEvents_eq, cycleHostRows_eq]
  simp only [joinGapRows, memoryValueRows, Ledger.Full.lift_append, List.append_assoc]

/-- **Without gap rows, the three parts are adjacent in the ledger.** The rows of the one step
at `router.cycles` then sit in one piece, in the order the step runs them. -/
theorem schedule_eq_of_joinGapRows_nil (empty : joinGapRows full = []) :
    full.schedule =
      (full.frontEvents ++ full.registrationEvents ++ full.keccakEvents ++ full.outerEvents ++
          slotRegistrationRows full) ++
        (routerSlotsRows full ++ (lift (routerCyclesRows full) ++ memoryValueRows full)) ++
        (full.bytecodeEvents ++ full.reductionEvents ++ full.openingEvents) := by
  rw [schedule_eq_joinParts, empty]
  simp only [List.append_nil, List.append_assoc]

end FullShape

section Host

variable {s : Shape} (placed : s.core.Placed) (pc : UInt64)
  (geometry : Reduce.Ports.Epoch1.Geometry) (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (inputs : UnreadInputs s) {I σ : Type}

/-- **The host's certificate at the rows of the three stages.** The host runs the cycle join at
`router.cycles`. Its step is certified at the slot batch's rows, then the join's rows of
`router.cycles`, then the rows of `memory.value`. These are the stages where Rust runs each part.

How to read it: this is `withCycleJoin_checkedAt` at those three row lists. The host keeps the
three parts as one step, so the certificate is at their concatenation. The ledger puts the gap
rows before the last list (`FullShape.schedule_eq_joinParts`).

Why each premise is there:
* `agree`, `contract`, `linkSound`, `hPre`: the configured join's own soundness. The slot batch
  is sound at the errors of its rows.
* `preExact`, `afterExact`: the slot batch's rows and those of `memory.value` price the two
  neighbours exactly.
* `priced`: the rows of `router.cycles` price the join exactly, at its errors.
* `joined_merge`: the value passed on records the router steps' output.
`crates/binary-jolt-verifier/src/verifier.rs:70` (`verify_body`) -/
theorem Schedule.HostBatches.withCycleJoin_checkedAt_ledger (full : FullShape)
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
    {outerOk : d.host.Outer → Prop}
    (preExact : ExactlyPricedBy (FullShape.routerSlotsRows full) d.preSpec)
    (afterExact : ExactlyPricedBy (FullShape.memoryValueRows full) d.afterSpec)
    (priced : CycleRowsPriceJoin d.stage linkError (lift (FullShape.routerCyclesRows full)))
    (hPre : d.link.PreSound
      (d.link.portedExit (committedInventory placed pc geometry admitted hlogs mirrors inputs)
        sent reported reported_after) digits data outerOk
      (ledgerError (FullShape.routerSlotsRows full) d.preSpec))
    (joined : σ → d.host.Joined) (joined_merge : ∀ v z, joined (d.merge v z) = z) (i : I) :
    (Schedule.stageStep (hb.withCycleJoin d) ext .routerCycles).CheckedAt
      (FullShape.routerSlotsRows full ++
        (lift (FullShape.routerCyclesRows full) ++ FullShape.memoryValueRows full))
      i data
      (fun v => JoinStart d.host digits data outerOk (d.outerOf i v) (d.sigmaOf i v)
        (d.lambdasOf i v))
      (fun v => d.stage.OutputHolds (d.link.cycleOutput (joined v)) data ∧
        PortExitHolds placed pc geometry admitted hlogs mirrors inputs
          (reported (joined v)) data) :=
  Schedule.HostBatches.withCycleJoin_checkedAt placed pc geometry admitted hlogs mirrors inputs
    hb d ext sent reported reported_after linkError agree contract linkSound digits data
    preExact afterExact priced hPre joined joined_merge i

end Host

end BinaryJoltQed.Piop.Composition.Full
