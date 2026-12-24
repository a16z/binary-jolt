import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.BytecodeColumns
import BinaryJoltQed.Piop.Composition.Full.Interface.WireChain

/-!
# The segments of the port parameters and the port batch

The ledger lists the port parameter draw at its own stage, `port.parameters`, just before the
bytecode batch at `memory.bytecode`. The scheduled port batch (`Schedule.PortBatchStage.toStep`)
runs at `memory.bytecode` and draws the parameters itself, before its host batch
(`portBatchSpec_eq`), as Rust does inside one call: `draw_parameters`, then `reduce`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:219`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:237`). So the parameters
must not be drawn again at `port.parameters`: a host that runs the port batch leaves its step
there empty. The schedule's `HostBatches` does not fix that step; the guarded step there is the
host's step when the port families have records and the empty step otherwise
(`guardedStep_portParameters_wireIs`).

This file gives the segments that `FullProtocolParts.fullPathErrorLe_of_segments` takes at these
two stages: none at `port.parameters`, and at `memory.bytecode` one segment that carries the rows
of both stages with the port batch's wire (`portBatchSegment`). The ledger is then the segments'
rows in stage order (`FullShape.schedule_eq_portBatchSegments`), since no row lies between the
two stages.

For a committed program this segment is not exactly priced (`portBatch_exactlyPricedBy_iff`): the
batch rows end with the static column point, which the scheduled port batch does not draw. The
port batch followed by the column draw is exactly priced for both kinds of program
(`portBatch_exactlyPricedBy_columns`).

## Main definitions

* `FullShape.portBatchRows`: the stage rows, with the port parameters moved to the batch.
* `portBatchSegment`: the one segment at `memory.bytecode`.

## Main results

* `Schedule.guardedStep_portParameters_wireIs`: the guarded step at `port.parameters` has the
  empty wire when the host's step there has.
* `Schedule.guardedStep_memoryBytecode_wireIs`: at `memory.bytecode` a port host's wire is the port
  batch.
* `FullShape.schedule_eq_portBatchSegments`: the `ledger_eq` shape with the moved rows.
* `portBatchSegment_exactlyPricedBy`, `portBatch_exactlyPricedBy_iff`: exact pricing of the
  segment, for a public program only.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Full (FullShape)
open Reduce.Ports.General (drawSpec portShapes)
open Spec.Full.Epoch1 (Shape)
open Schedule (Stage HostBatches Extensions DerivedFacts guardedStep PortBatchStage)

/-! ### The wires at the two stages -/

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The port batch draws the port parameters first**, then runs the host batch over the
add-ons' and the ports' members.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:219` (`draw_parameters`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:237` (`reduce`) -/
theorem portBatchSpec_eq (d : PortBatchStage I B σ) :
    portBatchSpec d.addons d.contracts d.ids (shape := d.shape) =
      FreeM.append (FreeM.append (drawSpec d.contracts d.ids) fun _ =>
        FreeM.append (Hosted.hostProtocolSpec d.shape
          (d.addons.precedingShapes ++ portShapes d.contracts d.ids))
          fun _ => OracleProtocolSpec.done) fun _ => OracleProtocolSpec.done :=
  rfl

/-- **The guarded step at `port.parameters` is the host's step there**, when the port families
have records, and the empty step otherwise. So its wire is the host step's segments `ps` when the
stage runs, and empty otherwise.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:215` -/
theorem guardedStep_portParameters_wireIs_of (facts : DerivedFacts) (s : Shape)
    (host : HostBatches I B σ) (ext : Extensions I B σ) {ps : List OracleProtocolSpec}
    (wire : (host.step .portParameters).toRawStep.WireIs ps) :
    (guardedStep facts s host ext .portParameters).toRawStep.WireIs
      (if Stage.runs facts s .portParameters then ps else []) := by
  change (Step.when (Stage.runs facts s .portParameters)
    (host.step .portParameters)).toRawStep.WireIs _
  cases Stage.runs facts s .portParameters
  · exact RawStep.wireIs_pass
  · exact wire

/-- **A host whose step at `port.parameters` is empty has the empty wire there**, whether or not
the stage runs. A host that runs the port batch at `memory.bytecode` must be of this kind, since
the port batch draws the parameters itself (`portBatchSpec_eq`). Today's epoch-1 batches give
the empty step at every host stage. -/
theorem guardedStep_portParameters_wireIs (facts : DerivedFacts) (s : Shape)
    (host : HostBatches I B σ) (ext : Extensions I B σ)
    (empty : (host.step .portParameters).toRawStep.WireIs []) :
    (guardedStep facts s host ext .portParameters).toRawStep.WireIs [] := by
  have wire := guardedStep_portParameters_wireIs_of facts s host ext empty
  rwa [ite_self] at wire

/-- **At `memory.bytecode` a host that runs the port batch `d` has the port batch's wire.** The
stage always runs.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:160` (the `prepare_ports_stream`
call) -/
theorem guardedStep_memoryBytecode_wireIs (facts : DerivedFacts) (s : Shape)
    (host : HostBatches I B σ) (ext : Extensions I B σ) (d : PortBatchStage I B σ)
    (ports : host.bytecode = .ports d) :
    (guardedStep facts s host ext .memoryBytecode).toRawStep.WireIs
      [portBatchSpec d.addons d.contracts d.ids (shape := d.shape)] := by
  change (host.bytecode.toStep).toRawStep.WireIs _
  rw [ports]
  exact RawStep.wireIs_ofScript _ _ _

end Schedule

/-! ### The ledger with the parameters moved to the batch -/

namespace FullShape

variable (full : FullShape)

/-- **The stage rows, with the port parameter rows moved to the bytecode batch.** The rows of
`port.parameters` come first in the rows of `memory.bytecode`, and `port.parameters` has none.
Every other stage keeps its rows. -/
def portBatchRows (st : Stage) : List Ledger.Full.Event :=
  if st = .portParameters then []
  else if st = .memoryBytecode then
    stageRows full .portParameters ++ stageRows full .memoryBytecode
  else stageRows full st

/-- Moving the parameter rows to the next stage keeps the rows of the body in order. -/
theorem body_flatMap_portBatchRows :
    Stage.body.flatMap (portBatchRows full) = Stage.body.flatMap (stageRows full) := by
  rw [body_flatMap, body_flatMap]
  simp only [portBatchRows, reduceCtorEq, ↓reduceIte, List.append_nil, List.append_assoc]

/-- **Segments that list the moved rows give the ledger, with a suffix left to the close.** This
is `schedule_eq_segments` with the port parameter rows at `memory.bytecode`: the first `k` body
stages have segments whose rows are `portBatchRows` (`rows`), the others have none (`rest`). It
gives the `ledger_eq` premise of `FullProtocolParts.fullPathErrorLe_of_segments` for a host that
runs the port batch. -/
theorem schedule_eq_portBatchSegments {α : Type*}
    (segs : Stage → List (List Ledger.Full.Event × α)) (k : ℕ)
    (rows : ∀ st ∈ Stage.body.take k, (segs st).flatMap Prod.fst = portBatchRows full st)
    (rest : ∀ st ∈ Stage.body.drop k, (segs st).flatMap Prod.fst = []) :
    full.schedule =
      (Stage.body.flatMap segs).flatMap Prod.fst ++
        (Stage.body.drop k).flatMap (portBatchRows full) := by
  have split : ∀ f : Stage → List Ledger.Full.Event,
      Stage.body.flatMap f = (Stage.body.take k).flatMap f ++ (Stage.body.drop k).flatMap f :=
    fun f => by rw [← List.flatMap_append, List.take_append_drop]
  rw [schedule_eq_stageRows, ← body_flatMap_portBatchRows, List.flatMap_assoc,
    split (portBatchRows full), split, List.flatMap_congr rows, List.flatMap_eq_nil_iff.2 rest,
    List.append_nil]

end FullShape

/-! ### The segment at `memory.bytecode` -/

section PortBatch

variable {I : Type} {B : OracleBundle} {σ : Type} (full : FullShape)
  (d : Schedule.PortBatchStage I B σ)

/-- **The one segment of the port batch**: the rows of the port parameters and the batch, with
the port batch's wire. -/
def portBatchSegment : List (List Ledger.Full.Event × OracleProtocolSpec) :=
  [(FullShape.stageRows full .portParameters ++ FullShape.stageRows full .memoryBytecode,
    Schedule.portBatchSpec d.addons d.contracts d.ids (shape := d.shape))]

/-- The segment's rows are the moved rows of `memory.bytecode`. -/
theorem flatMap_fst_portBatchSegment :
    (portBatchSegment full d).flatMap Prod.fst = FullShape.portBatchRows full .memoryBytecode := by
  simp only [portBatchSegment, FullShape.portBatchRows, reduceCtorEq, ↓reduceIte,
    List.flatMap_cons, List.flatMap_nil, List.append_nil]

/-- The segment's wire is the port batch. -/
theorem map_snd_portBatchSegment :
    (portBatchSegment full d).map Prod.snd =
      [Schedule.portBatchSpec d.addons d.contracts d.ids (shape := d.shape)] :=
  rfl

/-- **The segment is exactly priced for a public program.** -/
theorem portBatchSegment_exactlyPricedBy (h : PortBatchHasShape full d)
    (program : full.base.committed = false) :
    ∀ x ∈ portBatchSegment full d, ExactlyPricedBy x.1 x.2 := by
  intro x mem
  rw [portBatchSegment, List.mem_singleton] at mem
  rw [mem]
  exact portBatch_exactlyPricedBy full d h program

/-- The port parameter phase has a path. -/
theorem nonempty_path_drawSpec {O : OracleBundle} {S : Type}
    (contracts : Ports.PortId → Reduce.Ports.General.PortFamilyContract O S)
    (ids : List Ports.PortId) : Nonempty (FreeM.Path (drawSpec contracts ids)) := by
  unfold drawSpec
  split
  · exact ⟨⟨⟩⟩
  · exact ⟨⟨(), ⟨⟩⟩⟩

/-- **The rows of the two stages price the scheduled port batch exactly only for a public
program.** For a committed program the batch rows end with the static column point, one node
that the scheduled port batch does not draw. Rust draws it after the host batch.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:612` (`static_columns`) -/
theorem portBatch_exactlyPricedBy_iff (h : PortBatchHasShape full d) :
    ExactlyPricedBy (FullShape.stageRows full .portParameters ++
        FullShape.stageRows full .memoryBytecode)
      (Schedule.portBatchSpec d.addons d.contracts d.ids (shape := d.shape)) ↔
      full.base.committed = false := by
  refine ⟨fun priced => ?_, portBatch_exactlyPricedBy full d h⟩
  obtain ⟨draw⟩ := nonempty_path_drawSpec d.contracts d.ids
  obtain ⟨host⟩ := nonempty_path_hostProtocolSpec d.shape
    (d.addons.precedingShapes ++ portShapes d.contracts d.ids)
  have path : FreeM.Path (Schedule.portBatchSpec d.addons d.contracts d.ids (shape := d.shape)) :=
    FreeM.Path.append _ _ (FreeM.Path.append _ _ draw (FreeM.Path.append _ _ host ⟨⟩)) ⟨⟩
  have count := (portBatchSpec_pricedByNodeCount full d h).length_eq path priced
  rw [ledgerNodes_append, List.length_append, FullShape.length_ledgerNodes_portParameters,
    FullShape.length_ledgerNodes_memoryBytecode] at count
  cases committed : full.base.committed
  · rfl
  · rw [committed] at count
    simp at count

end PortBatch

end BinaryJoltQed.Piop.Composition.Full
