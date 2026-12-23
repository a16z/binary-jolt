import BinaryJoltQed.Piop.Composition.Full.Spine.EndCounts
import BinaryJoltQed.Piop.Bigint.Defs.Terminal
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.RoutedClaims

/-!
# The `reduce.cycles` endpoints as the inputs of the add-on stages

Each add-on's endpoint record (`ProductReduceEnd`, `KeccakReduceEnd`, `BigintReduceEnd`) holds
lists. The Lean stages that finish them take vectors of fixed length. This file reads each
record into the inputs of its stage.

* A binary product's endpoint gives the point and the reads of `RecordReduction.ReadsHold`.
  This serves both Xgf128 and Zbc. Its other inputs are not in the record: the table data, the
  points $r_{\mathrm{bit}}, r_3, r_5$ and the record draw.
* A Keccak partition's values and its members' common point give a `KeccakEarlyEndpoint`. The
  record does not supply the partition's early link (`KeccakEarlyLink`) or its output count.
* An Xbigint record's endpoint gives the point and the values of `RecordReduction.terminal`.
  The record does not supply the cycle point, the class draws or the membership tensors.

How to read the length premises: each reader takes a proof that a list has the length the stage
expects. The well-formedness predicates of `EndCounts` give these proofs for the products.

## Main definitions

* `listVector`: a list read as a vector of its length.
* `ProductReduceEnd.recordPoint`, `ProductReduceEnd.readValues`, `ProductReduceEnd.ReadsHold`.
* `earlyMemberCount`, `KeccakReduceEnd.earlyEndpoint`.
* `BigintReduceEnd.recordPoint`, `BigintReduceEnd.recordValues`, `BigintReduceEnd.terminal`.

## Main statements

* `ProductReduceEnd.reads_length_of_wellFormed`: a well-formed endpoint has the read count of
  the record reduction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape)
open Verifier.Transcript (F128)
open Interactive (OracleBundle)
open Integer.Bridge (wordBits)
open BinaryJoltQed.Piop.Binary (BinaryKind)

variable {O : OracleBundle}

/-- **A list read as a vector**: entry `i` of the list, for a list of length `n`. -/
def listVector {n : ℕ} (l : List F128) (h : l.length = n) : Fin n → F128 :=
  fun i => l.get (Fin.cast h.symm i)

/-- Entry `i` of `listVector` is entry `i` of the list. -/
theorem listVector_apply {n : ℕ} (l : List F128) (h : l.length = n) (i : Fin n) :
    listVector l h i = l.get (Fin.cast h.symm i) :=
  rfl

/-! ## Binary products -/

namespace ProductReduceEnd

variable {logRecords : ℕ} (e : ProductReduceEnd logRecords)

/-- **The endpoint's point over the record cube of a reduction** with the same record
dimension. -/
def recordPoint (R : Piop.Binary.RecordReduction O) (h : R.logRecords = logRecords) :
    Fin R.logRecords → F128 :=
  fun j => e.point (Fin.cast h j)

/-- **The endpoint's reads as a vector** over the reduction's read positions. -/
def readValues (R : Piop.Binary.RecordReduction O) (h : e.reads.length = R.readCount) :
    Fin R.readCount → F128 :=
  listVector e.reads h

/-- The point of the reduction is the endpoint's point. -/
theorem recordPoint_apply (R : Piop.Binary.RecordReduction O) (h : R.logRecords = logRecords)
    (j : Fin R.logRecords) : e.recordPoint R h j = e.point (Fin.cast h j) :=
  rfl

/-- **The record reduction's claims at the endpoint**: each read the endpoint reports is the
read table's extension at the endpoint's point.

How to read the arguments: `data` is the committed table. `bitPoint`, `cyclePoint` and
`writePoint` are $r_{\mathrm{bit}}, r_3, r_5$ of the bytecode draws. `draws` is the record draw
of `memory.bytecode`. None of these is in the endpoint.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:253` (`verify`, `product.finish`) -/
def ReadsHold (R : Piop.Binary.RecordReduction O) (hLog : R.logRecords = logRecords)
    (hReads : e.reads.length = R.readCount) (data : O.Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint writePoint : Fin R.logT → F128) (draws : Fin R.drawCount → F128) : Prop :=
  R.ReadsHold data bitPoint cyclePoint writePoint draws (e.recordPoint R hLog)
    (e.readValues R hReads)

/-- **A well-formed endpoint has the read count of the reduction**, when the reduction has the
placement's digit count and the kind's write flag. -/
theorem reads_length_of_wellFormed {s : Shape} {kind : BinaryKind}
    (R : Piop.Binary.RecordReduction O) (hWell : e.WellFormed s kind)
    (hDigits : s.placement.pointerDigits = some R.digitCount) (hWrites : R.writes = kind.writes) :
    e.reads.length = R.readCount := by
  unfold WellFormed productReadCount at hWell
  rw [hDigits, Option.map_some, Option.some_inj] at hWell
  rw [readCount_eq_productReadCountOf R kind hWrites, hWell]

end ProductReduceEnd

/-! ## Keccak partitions -/

/-- **The number of early members of a Keccak partition**: `LinkWeights`, `LinkCount`,
`LinkTable`, `OneHot` and `GroupFlags`. Each ends at the partition's common record endpoint.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:127` (`members`) -/
def earlyMemberCount : ℕ := 5

namespace KeccakReduceEnd

variable (e : KeccakReduceEnd)

/-- **The point of partition `c`'s early members**: the point of its first member. It is empty
past the end of the list. -/
def partitionPoint (c : ℕ) : List F128 :=
  e.linkPoints.getD (earlyMemberCount * c) []

/-- **Partition `c`'s early link at its endpoint**, from the endpoint record and the partition's
link.

How to read the arguments: `link` is the partition's early link on the committed table. Its
draws, address and output count come from `memory.bytecode`, not from the endpoint. The premise
`h` says the members' point has one coordinate per record bit.
`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:259` (`finish_records`) -/
def earlyEndpoint {admitted : Verifier.Admitted} (view : Piop.Reduce.Cycles.TableView admitted O)
    (c : ℕ) (wire : ℕ)
    (link : Piop.Reduce.Ports.Ported.KeccakEarlyLink O wire (2 ^ admitted.logT)
      (256 * 2 ^ view.logCommittedSheets))
    (h : (e.partitionPoint c).length = link.recordBits) :
    Piop.Reduce.Ports.Ported.KeccakEarlyEndpoint view where
  wire := wire
  link := link
  point := listVector (e.partitionPoint c) h
  sent := e.partitionValues.getD c []

/-- The sent outputs of partition `c` are its values in the endpoint record. -/
theorem earlyEndpoint_sent {admitted : Verifier.Admitted}
    (view : Piop.Reduce.Cycles.TableView admitted O) (c wire : ℕ)
    (link : Piop.Reduce.Ports.Ported.KeccakEarlyLink O wire (2 ^ admitted.logT)
      (256 * 2 ^ view.logCommittedSheets))
    (h : (e.partitionPoint c).length = link.recordBits) :
    (e.earlyEndpoint view c wire link h).sent = e.partitionValues.getD c [] :=
  rfl

end KeccakReduceEnd

/-! ## Xbigint records -/

namespace BigintReduceEnd

variable (e : BigintReduceEnd)

/-- **Record `j`'s point over the record cube of a reduction.** -/
def recordPoint (j : Fin e.records.length) (R : Piop.Bigint.RecordReduction O)
    (h : (e.records.get j).point.length = R.logRecords) : Fin R.logRecords → F128 :=
  listVector (e.records.get j).point h

/-- **Record `j`'s outputs as a vector** over the reduction's outputs. -/
def recordValues (j : Fin e.records.length) (R : Piop.Bigint.RecordReduction O)
    (h : (e.records.get j).outputs.length = R.outputCount) : Fin R.outputCount → F128 :=
  listVector (e.records.get j).outputs h

/-- **The expected final claim of record `j`'s member** from the endpoint.

How to read the arguments: `cycle` is $r_3$, `draws` the class draws of `memory.bytecode` and
`membership` the class's membership tensors. None of these is in the endpoint.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs:325`
(`BigintRecordCheck::expected_final_claim`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:244` (`verify`, `verifier_claims`) -/
def terminal (j : Fin e.records.length) (R : Piop.Bigint.RecordReduction O)
    (hPoint : (e.records.get j).point.length = R.logRecords)
    (hValues : (e.records.get j).outputs.length = R.outputCount) (cycle : Fin R.logT → F128)
    (draws : Piop.Bigint.ClassDraws R)
    (membership : List (Piop.Bigint.MembershipTensor R.logRecords)) : F128 :=
  R.terminal cycle draws membership (e.recordPoint j R hPoint) (e.recordValues j R hValues)

end BigintReduceEnd

end BinaryJoltQed.Piop.Composition.Full.Spine
