import BinaryJoltQed.Piop.Binary.Proofs.PortedExit
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records
import BinaryJoltQed.Piop.Memory.Read.Proofs.PairSecurity

/-!
# The memory read batch checks the port exit's memory claim

The bridge sends the memory claim $c_{\mathrm{mem}}$ and `memory.read` takes it as one more RAM
read target. This file proves that the pair read batch checks it. If the claim is false, an
accepting run of the batch with true output claims is one of the batch's priced bad events.

The read batch's input language asks that the folded reads at $p$ equal the folded target.
For an epoch-1 plan this is the virtual-read claim (`foldedReadsHold_iff_virtualReadsHold`).
With the port tables of the committed records, the true $c_{\mathrm{mem}}$ meets the same claim
(`virtualReadsHold_recordHooks`). So a true input claim forces the memory claim to be true.

## Main results

* `PortedTables.memoryHolds_of_virtualReadsHold`: the virtual-read claim gives the memory
  equation.
* `PortedTables.memoryHolds_of_pairInput`: a true input claim of the pair read batch gives it.
* `PortedTables.memoryHolds_checked`: the pair read batch's segment result, a `Checked`
  certificate whose state is the memory equation.

The result has the shape of `AddonCall.SegmentChecked` in
`Piop/Composition/Full/Defs/Schedule/Addons.lean`: a `Router.Slots.Checked` certificate of one
exchange. That module is not imported, so the shape is written out here.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Memory.Read (ReadConfig ReadBits PairReads PairReadInput pairPortProtocol pairInputLanguage
  pairOutputLanguage pairRoundError pairUniformChallenges portRamVal accessorCount writerCount
  memoryReads VirtualReadsHold)
open Memory.Read.Epoch1 (ReadPlan recordHooks virtualTarget)
open Ports.Epoch1 (CommittedRecord)
open Straddle (wordBits)
open Router.Slots (Checked)

namespace PortedTables

variable {O : OracleBundle} {providers : ℕ} (config : ReadConfig)
  (bitsOf : O.Data → ReadBits config) (plan : ReadPlan)
  (writes : Fin (writerCount plan.toPortPlan) → O.Data → List CommittedRecord)
  (tables : PortedTables O (accessorCount plan.toPortPlan) providers)
  (claims : PortedClaims providers) (data : O.Data)

/-- **The virtual-read claim gives the memory equation.** Take the port tables of the readers'
committed records. If a target of the read batch meets the virtual-read claim at the exit's
point, and that target is the memory claim, then the memory claim is true.

Why each premise is there.
* `opened`: the RAM history that the read batch opens is the history `tables.ram`.
* `cycles`, `inRam`: every reader record names a cycle of the trace and lies in RAM. Without
  them a record would fall outside the tables that the batch sums over.
* `entry`: the target at `index` is the memory claim. -/
theorem memoryHolds_of_virtualReadsHold
    (opened : ∀ (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)),
      portRamVal config (recordHooks plan tables.reads writes) (bitsOf data) data k bit cycle =
        wordBits (tables.ram data cycle.val k.val) bit.val)
    (cycles : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.cycle < 2 ^ config.logT)
    (inRam : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.InRam (2 ^ config.logKRam))
    (memory : Fin (memoryReads plan.toPortPlan) → F128)
    (index : Fin (memoryReads plan.toPortPlan)) (entry : memory index = claims.memory)
    (holds : VirtualReadsHold config (recordHooks plan tables.reads writes) (bitsOf data) data
      claims.point memory) :
    tables.MemoryHolds claims data := by
  have truth := Memory.Read.Epoch1.virtualReadsHold_recordHooks plan tables.reads writes
    (bitsOf data) data (tables.ram data) claims.point opened cycles inRam
    (fun _ => virtualTarget (tables.ram data) claims.point
      (List.ofFn fun reader => tables.reads reader data)) (fun _ => rfl)
  rw [MemoryHolds, ← entry, holds index]
  exact (truth index).symm

/-- **A true input claim of the pair read batch gives the memory equation.** The batch runs at
the epoch-1 plan `plan`, with the port tables of the readers' committed records. Its input
carries the memory claim at `index`, and its point $p$ is the exit's point.

Why each premise is there.
* `entry`: the bridge's $c_{\mathrm{mem}}$ is the batch's target. Rust moves the sent field
  into the read batch unchanged.
* `atPoint`: the batch's word-bit point is the bridge's $r_{\mathrm{bit}}$. Rust checks that
  the router output point starts with $r_{\mathrm{bit}}$.
* `opened`, `cycles`, `inRam`: as in `memoryHolds_of_virtualReadsHold`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:136` (`verify_inputs`),
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:352` (`RamReadPorts::read_memory`) -/
theorem memoryHolds_of_pairInput (reads : PairReads config O)
    (opened : ∀ (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)),
      portRamVal config (recordHooks plan tables.reads writes) (bitsOf data) data k bit cycle =
        wordBits (tables.ram data cycle.val k.val) bit.val)
    (cycles : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.cycle < 2 ^ config.logT)
    (inRam : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.InRam (2 ^ config.logKRam))
    (input : PairReadInput config plan.toPortPlan) (index : Fin (memoryReads plan.toPortPlan))
    (entry : input.1.memory plan.toPortPlan index = claims.memory)
    (atPoint : (input.1.native plan.toPortPlan).p = claims.point)
    (valid : (input, data) ∈
      pairInputLanguage config O bitsOf plan.toPortPlan (recordHooks plan tables.reads writes)
        reads) :
    tables.MemoryHolds claims data := by
  obtain ⟨holds, -, -⟩ := valid
  refine memoryHolds_of_virtualReadsHold config bitsOf plan writes tables claims data opened
    cycles inRam _ index entry ?_
  rw [← atPoint]
  exact (Memory.Read.Epoch1.foldedReadsHold_iff_virtualReadsHold plan _ (bitsOf data) data _
    _).mp holds.portReads

/-- **The pair read batch checks the memory claim.** Run the pair read batch on an input that
carries the memory claim at the exit's point. If the memory claim is false, then the batch
accepts with true output claims only on a bad draw. Each challenge is priced as in
`pairRoundError`.

How to read it: `Checked s d state post err` says that when `state` is false, the run passes
every check with `post` true with at most the error `err` at each challenge. Here `state` is the
memory equation and `post` is the batch's output language. The premises are those of
`memoryHolds_of_pairInput`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:352` (`RamReadPorts::read_memory`) -/
theorem memoryHolds_checked (reads : PairReads config O)
    (opened : ∀ (k : Fin (2 ^ config.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ config.logT)),
      portRamVal config (recordHooks plan tables.reads writes) (bitsOf data) data k bit cycle =
        wordBits (tables.ram data cycle.val k.val) bit.val)
    (cycles : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.cycle < 2 ^ config.logT)
    (inRam : ∀ reader, ∀ record ∈ (tables.reads reader data).records,
      record.InRam (2 ^ config.logKRam))
    (input : PairReadInput config plan.toPortPlan) (index : Fin (memoryReads plan.toPortPlan))
    (entry : input.1.memory plan.toPortPlan index = claims.memory)
    (atPoint : (input.1.native plan.toPortPlan).p = claims.point) :
    letI := pairUniformChallenges plan.toPortPlan config.logKRam config.logT
    Checked (pairPortProtocol config O bitsOf plan.toPortPlan (recordHooks plan tables.reads writes)
        reads input) data (tables.MemoryHolds claims data)
      (fun output _ => (output, data) ∈ pairOutputLanguage config O bitsOf plan.toPortPlan
        (recordHooks plan tables.reads writes) reads)
      (pairRoundError plan.toPortPlan config.logKRam config.logT) := by
  let _ := pairUniformChallenges plan.toPortPlan config.logKRam config.logT
  have cert := Memory.Read.pair_certificate config O bitsOf plan.toPortPlan
    (recordHooks plan tables.reads writes) reads data input (fun _ => True) Memory.Read.noMirrors
  have checked : Checked (pairPortProtocol config O bitsOf plan.toPortPlan
      (recordHooks plan tables.reads writes) reads input) data
      ((input, data) ∈ pairInputLanguage config O bitsOf plan.toPortPlan
        (recordHooks plan tables.reads writes) reads ∧ True)
      (fun output _ => (output, data) ∈ pairOutputLanguage config O bitsOf plan.toPortPlan
        (recordHooks plan tables.reads writes) reads ∧ True)
      (pairRoundError plan.toPortPlan config.logKRam config.logT) := cert.sound
  exact checked.weaken (fun h => memoryHolds_of_pairInput config bitsOf plan writes tables claims
    data reads opened cycles inRam input index entry atPoint h.1) fun _ _ h => ⟨h, trivial⟩

end PortedTables

end BinaryJoltQed.Piop.Binary
