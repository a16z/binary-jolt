import BinaryJoltQed.Piop.Composition.Full.Defs.WitnessOracle
import BinaryJoltQed.Piop.Composition.Full.Defs.CommittedRecords
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Order
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.RunInventory
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Rows
import BinaryJoltQed.Piop.Keccak.Link.Proofs.Endpoints
import BinaryJoltQed.Piop.Keccak.Link.Proofs.ExtensionFactor

/-!
# The port tables of a run, read from the full composition's committed data

The port exit reads a run's port families through a `PortInventory`. This file builds that
inventory over the committed oracles of the full verifier, `committedBundle s`. It reads from
the committed data whatever the Lean bundle can name, and it leaves the rest as inputs.

## Where Rust commits each input

Rust writes every family's records into rectangles of the committed trace sheets. One
commitment binds them all (`crates/binary-jolt-verifier/src/verifier/commitments.rs:79`,
`bind_trace`).

* Keccak corner records. Each occupied partition's padded records go into the partition's
  rectangles (`crates/binary-jolt-prover/src/family.rs:984`, `prepare_keccak_jobs`;
  `crates/binary-jolt-prover/src/family/keccak_port.rs:51`, `collect_jobs`).
* Xbigint class tables. Each class's records go into the class's rectangles
  (`crates/binary-jolt-prover/src/prover/bigint.rs:694`, `collect_jobs`). The live count is
  public: it is the header entry's count
  (`crates/binary-jolt-arith/src/family/capacity/entries.rs:103`, `RecordType::has_count`).
* Crossing records. Each crossing family's rows go into its rectangles
  (`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs:500`,
  `write_straddle_records`).
* RAM history. Rust commits no RAM history. The memory batches certify the words that the
  readers read.
* The occupied families. Public: Rust reads them from the family exponents of the descriptor
  (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:123`, `RamPortPlan::occupied`).

## What the Lean bundle names

`committedBundle s` holds the program's input oracle, the trace sheets and the advice table.
The sheets hold every committed bit, the record rectangles included. So:

* the crossing records are read here from the sheets (`crossingRecords`);
* the Keccak corners take their capacities and exponents from the admitted shape, and their
  records from the sheets (`sheetKeccakRecords`, over the cells `Full.Epoch1.KeccakPartitionCells`);
* the Xbigint live counts come from the header (`classLive`), and the class tables from the
  sheets (`sheetClassTable`, over the cells `Full.Epoch1.BigintClassCells`);
* the RAM history is an input (`UnreadInputs.ram`). No committed oracle carries it, in Rust or
  in Lean. It would come from the decoded run of the memory batches;
* the occupied families are read from the header's record entries (`occupied`).

## Where the port exit runs

Rust runs the port exit inside the cycle batch of `router.cycles`. The prefix's
`PortExit::trace` forms the cycle join's input
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:83`). `portExitStage` names that stage, and
`PortExitHolds` states the exit's claims over the tables of this file.

## Main definitions

* `committedSheets`, `crossingRecords`: the trace sheets and the crossing records they hold.
* `committedCorners`, `classLive`: the Keccak corners and the Xbigint live counts.
* `occupied`: the port families that the run occupies.
* `UnreadInputs`: the input that no Lean oracle reads yet, the RAM history.
* `baseInventory`, `committedTables`, `committedInventory`: the port inventory of a run.
* `portExitStage`, `PortExitHolds`: where the port exit runs, and what it must check there.

## Main statements

* `committedBy_committedInventory`: the inventory commits the run's tables.
* `portedExit_holds_iff`: a ported exit over the inventory holds exactly when `PortExitHolds`
  does.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Spec.Full.Epoch1 (Shape)
open BinaryJoltQed.Piop.Ports (BigintPortRecord KeccakPortRecord PortId Ram)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open BinaryJoltQed.Piop.Keccak.Link (CornerRecords LocalLogsOf)
open BinaryJoltQed.Piop.Reduce.Ports.Ported (PortedTables)
open BinaryJoltQed.Piop.Binary (PortInventory PortedClaims BinaryView BinaryHost CycleStage)
open Ledger.Full (KeccakShape)

variable {s : Shape}

/-! ## Readings of the committed data -/

/-- **The committed trace sheets** inside the full verifier's committed data. They follow the
program's input oracle, and the advice table follows them. -/
def committedSheets (data : (committedBundle s).Data) : TraceSheets s :=
  data.2.1

/-- **The committed records of a crossing family**, read from the trace sheets. Each live rank
of the family's table becomes one committed record, with the public class of its tile.

How to read it: `placed` and `pc` give the placed header, whose cell map finds the family's
cells in the sheets. `geometry` gives the public census and ranks of the crossing tables.

Why each premise: the cell map exists only for a placed shape. The decoded rows do not depend
on `pc`. `geometry` stays an input because no Lean definition builds it from the shape yet.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs:500` (`write_straddle_records`) -/
def crossingRecords (placed : s.core.Placed) (pc : UInt64)
    (geometry : Reduce.Ports.Epoch1.Geometry) (family : Reduce.Ports.StraddleFamily)
    (data : (committedBundle s).Data) : List CommittedRecord :=
  Reduce.Ports.Epoch1.liveRecords geometry family
    ((s.core.frame placed pc).decodeRow (committedSheets data) family)

/-- **The Keccak corners of a run.** Each occupied partition takes its capacity and exponent
from the admitted shape's record entries, and its records from `keccakRecords`.

Why each premise: `admitted` makes every capacity positive. `hlogs` ties the Keccak shape's
local exponents to the same entries.
`crates/binary-jolt-prover/src/family.rs:984` (`prepare_keccak_jobs`) -/
def committedCorners (admitted : s.IndexCompatible) {keccak : KeccakShape}
    (hlogs : LocalLogsOf keccak s.records)
    (keccakRecords : (committedBundle s).Data → Fin keccak.partitions.length → ℕ →
      KeccakPortRecord) (data : (committedBundle s).Data) : CornerRecords keccak s.records :=
  CornerRecords.ofAdmitted admitted hlogs (keccakRecords data)

/-- **The live count of Xbigint class `flavour`**: the count of the class's header entry, or zero
when the header has none. It is public.
`crates/binary-jolt-arith/src/family/capacity/entries.rs:103` (`RecordType::has_count`) -/
def classLive (s : Shape) (flavour : Fin 10) : ℕ :=
  s.records.liveCount (.bigint flavour)

/-- **The port families that a full shape occupies.** Rust lists a family in its RAM port plan
exactly when the family's record exponent is nonzero. That holds in three cases.

* A Keccak partition is occupied when the header has an entry for it. Its exponent is the record
  bits plus one, so it is never zero.
* An Xbigint class is occupied when its capacity is nonzero. Rust plans the key's ports from the
  placed class capacities, so a class with an empty live prefix still participates.
* A crossing family is occupied when its family capacity, the sum of its class capacities, is
  positive. Rust builds no record table for a zero capacity.

How to read it: `s.records` is the header's record entries.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:123` (`RamPortPlan::occupied`),
`crates/binary-jolt-verifier/src/statement/ports.rs:50` (`FamilyDescriptor::key_port_plan`),
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:276` (`class_exponents`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:256` (`FamilyDescriptor::bigint_capacities`),
`crates/binary-jolt-verifier/src/statement/straddle.rs:53` (`straddle_records`) -/
def occupied (s : Shape) : PortId → Bool
  | .keccak sponge => (s.records.get (.keccak sponge)).isSome
  | .bigint flavour => decide (s.records.capacityOf (.bigint flavour) ≠ 0)
  | .straddleLoad =>
    decide (_root_.BinaryJoltQed.Full.Epoch1.familyCapacity s.records .straddleLoad ≠ 0)
  | .straddleStore =>
    decide (_root_.BinaryJoltQed.Full.Epoch1.familyCapacity s.records .straddleStore ≠ 0)

/-- **The input of the port tables that no Lean oracle reads yet**: the RAM word history. Rust
commits no RAM history. The memory batches certify the words that the readers read.

How to read it: `ram data j` is the RAM before cycle `j`.
`crates/binary-jolt-verifier/src/verifier/commitments.rs:79` (`bind_trace`) -/
structure UnreadInputs (s : Shape) where
  /-- The RAM word history: the words before each cycle. -/
  ram : (committedBundle s).Data → ℕ → Ram

/-! ## The inventory of a run -/

variable (placed : s.core.Placed) (pc : UInt64) (geometry : Reduce.Ports.Epoch1.Geometry)
  (admitted : s.IndexCompatible) {keccak : KeccakShape}
  (hlogs : LocalLogsOf keccak s.records) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (inputs : UnreadInputs s)

/-- **The base inventory of a run.** It holds the RAM history, the occupied families and the
crossing records read from the sheets. Its Keccak and Xbigint records are empty here:
`committedInventory` replaces them with the run's tables.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:148` (`CycleSession::port_prefix`) -/
def baseInventory : PortInventory (committedBundle s) where
  ram := inputs.ram
  present := occupied s
  records id data := match id with
    | .straddleLoad => crossingRecords placed pc geometry .load data
    | .straddleStore => crossingRecords placed pc geometry .store data
    | _ => []

/-- **The Keccak records of a run**, read from the committed sheets: corner `c`'s record at rank
`n`. -/
def committedKeccakRecords (data : (committedBundle s).Data) :
    Fin keccak.partitions.length → ℕ → KeccakPortRecord :=
  sheetKeccakRecords keccak (committedSheets data)

/-- **The Xbigint class tables of a run**, read from the committed sheets. -/
def committedClassTables (flavour : Fin 10) (data : (committedBundle s).Data) :
    List (BigintPortRecord flavour) :=
  sheetClassTable mirrors flavour (committedSheets data)

/-- **The record tables of a run**: the Keccak corners' padded tables and the Xbigint class
tables with their header live counts, all read from the committed sheets. -/
def committedTables : PortedTables (committedBundle s) :=
  PortedTables.ofCorners
    (committedCorners admitted hlogs (committedKeccakRecords (keccak := keccak)))
    (committedClassTables mirrors) (classLive s)

/-- **The port inventory of a run**: the base inventory, with every Keccak partition and Xbigint
class reading its records from `committedTables`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:148` (`CycleSession::port_prefix`) -/
def committedInventory : PortInventory (committedBundle s) :=
  PortedTables.runInventory
    (committedCorners admitted hlogs (committedKeccakRecords (keccak := keccak)))
    (committedClassTables mirrors) (classLive s) (baseInventory placed pc geometry inputs)

/-- **The inventory of a run commits the run's tables.** This is the premise `committedBy` of the
provider laws. -/
theorem committedBy_committedInventory :
    (committedTables admitted hlogs mirrors).CommittedBy
      (committedInventory placed pc geometry admitted hlogs mirrors inputs) :=
  PortedTables.committedBy_runInventory _ _ _ _

/-! ## Where the port exit runs -/

/-- **The stage of the port exit**: `router.cycles`. Its cycle batch takes the router prefix,
whose port exit forms the cycle join's input.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:83` (`PortExit::trace`) -/
def portExitStage : Schedule.Stage :=
  .routerCycles

/-- The port exit's stage is a stage of the schedule. -/
theorem portExitStage_mem : portExitStage ∈ Schedule.Stage.all := by
  decide

/-- **What the port exit must check at `router.cycles`.** The memory claim equals the readers'
old words, and each increment claim equals its provider's increment part. Both read the run's
inventory, `committedInventory`.

How to read it: `claims` are the claims and router prefix that the prover sent before the join.
`data` is the committed data. -/
def PortExitHolds
    (claims : PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (data : (committedBundle s).Data) : Prop :=
  (committedInventory placed pc geometry admitted hlogs mirrors inputs).MemoryHolds
      claims data ∧
    (committedInventory placed pc geometry admitted hlogs mirrors inputs).IncrementsHold
      claims data

section Join

variable {view : BinaryView (committedBundle s)} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
  {stage : CycleStage (committedBundle s)}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}

omit [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec] in
/-- **A ported exit over the run's inventory holds exactly when `PortExitHolds` does.** So a
schedule whose `router.cycles` step is a cycle join with this exit checks `PortExitHolds`. -/
theorem portedExit_holds_iff (link : host.CycleJoin stage)
    (sent : link.Pre → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported : host.Joined → PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (reported_after : ∀ u out (data : (committedBundle s).Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims
      (committedInventory placed pc geometry admitted hlogs mirrors inputs).providerCount)
    (data : (committedBundle s).Data) :
    (link.portedExit
        (committedInventory placed pc geometry admitted hlogs mirrors inputs) sent
        reported reported_after).Holds claims data ↔
      PortExitHolds placed pc geometry admitted hlogs mirrors inputs claims data :=
  Iff.rfl

end Join

end BinaryJoltQed.Piop.Composition.Full
