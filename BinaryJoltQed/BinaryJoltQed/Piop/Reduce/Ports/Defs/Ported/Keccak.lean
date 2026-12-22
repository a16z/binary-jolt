import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Geometry
import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1

/-!
# The descriptor of a Keccak partition

A Keccak partition is a ported family with two flavours in flag order. The short partition has
`SHA3_256_64` and `KECCAK256_64`, with three ports: two read ports of four words and a written
port of four words. The sponge partition has `KECCAKF` and `KECCAKF_XOR`, with two ports: the
state of 25 words, read and written, and the message of 17 words, read by `KECCAKF_XOR` only.

This file fills the lowering fields of the partition's `PortedDescriptor` from the Lean model of
the committed Keccak records. Rust's lowering marks a flavour active when the key's bytecode
calls it, and only active flavours add terms. Here `called` says which flavours are active.

## Main definitions

* `keccakPortCount`, `keccakWords`, `keccakRoutes`: the ports of a partition, their word counts
  $n_{f,\pi}$ and their output views.
* `keccakLaneBits`, `keccakRecordBits`: the lane cube and the record cube.
* `keccakRow`, `keccakSelector`, `keccakIncrement`: the committed columns of the records.
* `keccakReads`, `pushedWeight`: the family's reads and its pushed weights.
* `keccakDescriptor`: the descriptor of a Keccak partition.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (KeccakPortRecord PortRecord keccakFlavour)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open Memory.Read.Epoch1 (Endpoint FamilyReads RecordWeights pointWeight)
open Straddle (wordBits)

variable {O : OracleBundle} {S : Type}

/-- **The number of ports of a Keccak partition**: those of its second flavour, which uses every
port. It is three for the short partition and two for the sponge partition.

`crates/binary-jolt-arith/src/keccak.rs:38` (`KeccakPartition::full_flavour`) -/
def keccakPortCount (sponge : Bool) : ℕ :=
  (keccakFlavour sponge 1).ports.length

/-- **The word count $n_{f,\pi}$** of port `π` of flavour `f`: the port's words when the key
calls the flavour, and zero otherwise. A port that the flavour lacks has zero words.

Read `called f` as: the key's bytecode calls flavour `f`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:174` (`FamilyLowering::new`) -/
def keccakWords (sponge : Bool) (called : Fin 2 → Bool) (f : Fin 2)
    (π : Fin (keccakPortCount sponge)) : ℕ :=
  if called f then (((keccakFlavour sponge f).ports[(π : ℕ)]?).map fun port => port.words).getD 0
  else 0

/-- **Whether port `π` of flavour `f` has an output view**: the key calls the flavour, and the
port is written. Only the written port of a Keccak flavour has an increment.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
def keccakRoutes (sponge : Bool) (called : Fin 2 → Bool) (f : Fin 2)
    (π : Fin (keccakPortCount sponge)) : Bool :=
  called f &&
    (((keccakFlavour sponge f).ports[(π : ℕ)]?).map fun port => port.direction.writes).getD false

/-- **The number $\nu$ of lane bits**: the largest $\log_2 N_\pi$, where $N_\pi$ is the power
of two that covers every active word count of port `π`.

How to read it. `Nat.clog 2 n` is $\lceil \log_2 n \rceil$, so $2^{\lceil \log_2 n \rceil}$ is
Rust's `next_power_of_two`. A port with no active word count has capacity one.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:235` (`FamilyLowering::lane_bits`) -/
def keccakLaneBits (sponge : Bool) (called : Fin 2 → Bool) : ℕ :=
  Finset.univ.sup fun π : Fin (keccakPortCount sponge) =>
    Nat.clog 2 (Finset.univ.sup fun f => keccakWords sponge called f π)

/-- **The number $m_K$ of record bits** of a partition with `capacity` records: the bit width of
`capacity - 1`.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs:408` (`KeccakPortShape::record_bits`) -/
def keccakRecordBits (capacity : ℕ) : ℕ :=
  Nat.size (capacity - 1)

/-- **The record on row `row`** of a table whose active records are `records`. Rows past the
active records hold the inactive record, whose flags and increments are zero.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/record.rs:25` (`KeccakPortRecord::dead`) -/
def keccakRow (records : List KeccakPortRecord) (row : ℕ) : KeccakPortRecord :=
  records.getD row .dead

/-- **The selector $s_f$ of flavour `f`** on a record row: the record's flag of `f`.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/geometry.rs:55` (`Selector::Flags`) -/
def keccakSelector {recordBits : ℕ} (records : List KeccakPortRecord) (f : Fin 2)
    (record : Vertex recordBits) : F128 :=
  if (keccakRow records (vertexIndex record)).flags[f] then 1 else 0

/-- **A word at the bit point** $p$: $\sum_z \mathrm{eq}(p, z)\,w_z$ over the 64 bits of `word`.
The bridge evaluates every RAM word at this point. -/
def bitPointValue (p : Fin 6 → F128) (word : BitVec 64) : F128 :=
  ∑ z ∈ Finset.range 64, pointWeight p z * wordBits word z

/-- **The increment $\Delta_\pi$** of port `π` on a lane and a record row, at the bit point.

How to read it. The ports of a record are `PortRecord.accesses`. Only the written port reads the
record's increment words, and only on its first $n_{f,\pi}$ lanes. Every other entry is zero.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/geometry.rs:41` (in `port_family`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:49` (`WordForm`) -/
def keccakIncrement {laneBits recordBits : ℕ} (sponge : Bool) (p : Fin 6 → F128)
    (records : List KeccakPortRecord) (π : Fin (keccakPortCount sponge))
    (lane : Vertex laneBits) (record : Vertex recordBits) : F128 :=
  match (PortRecord.keccak sponge (keccakRow records (vertexIndex record))).accesses[(π : ℕ)]? with
  | some access => bitPointValue p (access.increment (vertexIndex lane))
  | none => 0

/-- **The reads of a Keccak partition**: its committed records and the RAM endpoints that the
bridge registers for it. -/
def keccakReads (sponge : Bool) (records : List KeccakPortRecord) (endpoints : List Endpoint) :
    FamilyReads :=
  ⟨records.map fun record => CommittedRecord.ofPort (.keccak sponge record), endpoints⟩

/-- **A record weight as a grid table**: the weight of the record row, port and lane. -/
def pushedWeight {laneBits recordBits ports : ℕ} (weight : RecordWeights) (π : Fin ports)
    (lane : Vertex laneBits) (record : Vertex recordBits) : F128 :=
  weight (vertexIndex record) π (vertexIndex lane)

/-- **The descriptor of a Keccak partition.**

How to read it. `sponge` picks the partition and `called` its active flavours. `capacity` is
the table's admitted record count, and `records data` the active records that `data` commits.
`p` is the bridge's word-bit point and `endpoints statement` the endpoints that the bridge
registers, each with its coefficient. Both are drawn before the port reduction, so they are
parameters. The pushed input weight $\omega_{\rm In}$ sums every endpoint, and the output weight
$\omega_{\rm Out}$ only the `RamPost` endpoints. The geometry gives the remaining fields.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/geometry.rs:27` (`port_family`),
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:227` (`PortView::includes`) -/
def keccakDescriptor (sponge : Bool) (called : Fin 2 → Bool) (capacity : ℕ)
    (records : O.Data → List KeccakPortRecord) (p : Fin 6 → F128)
    (endpoints : S → List Endpoint)
    (geometry : PortedGeometry O S (keccakLaneBits sponge called) (keccakRecordBits capacity) 2
      (keccakPortCount sponge)) : PortedDescriptor O S :=
  PortedDescriptor.ofGeometry _ _ 2 _ (keccakWords sponge called) (keccakRoutes sponge called)
    (fun data => keccakSelector (records data))
    (fun data => keccakIncrement sponge p (records data))
    (fun statement => pushedWeight (FamilyReads.memoryWeight ⟨[], endpoints statement⟩))
    (fun statement => pushedWeight (FamilyReads.incrementWeight ⟨[], endpoints statement⟩))
    geometry

end BinaryJoltQed.Piop.Reduce.Ports.Ported
