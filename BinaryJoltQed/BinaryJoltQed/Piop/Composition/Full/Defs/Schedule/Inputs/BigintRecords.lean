import BinaryJoltQed.Piop.Integer.Defs.Catalogue
import BinaryJoltQed.Spec.Full.Epoch1.Shape

/-!
# The ledger's Xbigint records, from the shape

The full ledger lists the occupied Xbigint classes with their dimensions. Rust lists the classes
with a positive declared capacity, in flavour order. This file computes that list from the
header's capacities, as `Integer.occupiedBigint` states it.

Each class has a record exponent, read from its capacity. Each occupied class pushes two weights
in the record phase, one per membership source. The other dimensions come from Xbigint's record
phase and the port plan, which no Lean layer computes from the shape. The record
`BigintRecordParts` carries them.

## Main definitions

* `Shape.bigintCounts`: the declared capacity of each Xbigint call.
* `BigintRecordParts`: the dimensions that stay parameters.
* `Shape.bigintClass`: the ledger entry of one class.
* `membershipSourceCount`, `Shape.bigintRecords`: the ledger's Xbigint records.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Ext.Bigint (Call)
open Piop.Ledger (GroupKind)
open Piop.Ledger.Full (BigintClass BigintRecords PortFamily)

/-- **The declared capacity of an Xbigint call**, read from the header's entry of its flavour.
It is zero when the header lists no entry of that flavour.

`crates/binary-jolt-verifier/src/statement/bigint.rs:437` (`present_classes` over the counts) -/
def Shape.bigintCounts (s : Shape) (call : Call) : ℕ :=
  s.records.capacityOf (.bigint (Piop.Ports.bigintFlavour call))

/-- **The dimensions of the Xbigint records that no Lean layer computes from the shape.** Each
is to be replaced by a function of the shape.

* `certificate`, `recordMembers`, `port`: a class's pointer certificate groups, record members
  and RAM port family. They come from the class's placement and the port plan.
* `endpoints`: the number of native Xbigint endpoints.
* `increment`: whether the cycle stage sends the Xbigint increment.
* `familyClaims`: the tensor and deferred claims of the Xbigint family group. -/
structure BigintRecordParts where
  /-- The pointer certificate groups of a class's record.
  `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs::append_record_geometry` -/
  certificate : Call → List GroupKind
  /-- A class's record members at the bytecode stage. -/
  recordMembers : Call → List (List ℕ)
  /-- A class's RAM port family. -/
  port : Call → PortFamily
  /-- The number of native Xbigint endpoints. -/
  endpoints : ℕ
  /-- Whether the cycle stage sends the Xbigint increment. -/
  increment : Bool
  /-- The tensor and deferred claims of the Xbigint family group. -/
  familyClaims : ℕ

/-- **The ledger entry of one Xbigint class.** Its record exponent is the base-2 logarithm of
its capacity, rounded up. The parts give the rest.

`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:208` (`log_class_records`) -/
def Shape.bigintClass (s : Shape) (parts : BigintRecordParts) (call : Call) : BigintClass where
  logRecords := _root_.BinaryJoltQed.Full.clog2 (s.bigintCounts call)
  certificate := parts.certificate call
  recordMembers := parts.recordMembers call
  port := parts.port call

/-- **The weights that one class pushes in the record phase**: one per membership source, the
advice and the immediate.

`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs:19` (`MEMBERSHIP_SOURCES`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:175` (`class_pushed_count`) -/
def membershipSourceCount : ℕ := 2

/-- **The ledger's Xbigint records.** The classes are the occupied classes in catalogue order,
each replaced by its ledger entry. Each class pushes `membershipSourceCount` weights.

Read `s.bigintRecords parts`. The parts give the dimensions that stay parameters.

`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:168` (`pushed_count`) -/
def Shape.bigintRecords (s : Shape) (parts : BigintRecordParts) : BigintRecords where
  classes := (Piop.Integer.occupiedBigint s.bigintCounts).map (s.bigintClass parts)
  endpoints := parts.endpoints
  pushed := membershipSourceCount * (Piop.Integer.occupiedBigint s.bigintCounts).length
  increment := parts.increment
  familyClaims := parts.familyClaims

end BinaryJoltQed.Spec.Full.Epoch1
