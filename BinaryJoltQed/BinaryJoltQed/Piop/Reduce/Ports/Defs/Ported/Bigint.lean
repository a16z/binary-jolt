import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Keccak

/-!
# The descriptor of an Xbigint class

An Xbigint class is a ported family with one flavour, one of the ten calls `MULMOD` and `INVMOD`
over five moduli. Every port holds one 256-bit integer of four words. `MULMOD` has three ports:
the operands $A$ and $B$, read, and the result $C$, written. `INVMOD` has two ports: the operand
$B$, read, and the result $C$, written. Only the result port has an increment $\Delta_C$.

This file fills the lowering fields of the class's `PortedDescriptor` from the Lean model of the
committed Xbigint records. It differs from a Keccak partition in three ways. The class has one
flavour, which the key always calls, since a class exists only for a called flavour. Its records
commit no flags: the selector is the public live prefix $[g < \mathrm{live}]$. And every port has
four words, so the lane cube has two bits.

## Main definitions

* `bigintPortCount`, `bigintWords`, `bigintRoutes`: the ports of a class, their word counts
  $n_\pi$ and their output views.
* `bigintLaneBits`, `bigintRecordBits`: the lane cube and the record cube.
* `bigintSelector`, `bigintIncrement`: the selector and the committed increments.
* `bigintReads`: the class's reads.
* `bigintDescriptor`: the descriptor of an Xbigint class.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (BigintPortRecord PortRecord bigintCall)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open Memory.Read.Epoch1 (Endpoint FamilyReads)

variable {O : OracleBundle} {S : Type}

/-- **The number of ports of an Xbigint class**: three for `MULMOD` and two for `INVMOD`.

`crates/binary-jolt-isa/src/ports.rs:42` (`PortCall::ports`) -/
def bigintPortCount (flavour : Fin 10) : ℕ :=
  (bigintCall flavour).ports.length

/-- **The word count $n_\pi$** of port `π`: four, since every port holds one 256-bit integer.

How to read it. The class has one flavour, so the flavour index `f` ranges over `Fin 1`. The key
always calls that flavour.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:174` (`FamilyLowering::new`) -/
def bigintWords (flavour : Fin 10) (_f : Fin 1) (π : Fin (bigintPortCount flavour)) : ℕ :=
  ((bigintCall flavour).ports[(π : ℕ)]'π.isLt).words

/-- **Whether port `π` has an output view**: the port is written. Only the result port $C$ is.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
def bigintRoutes (flavour : Fin 10) (_f : Fin 1) (π : Fin (bigintPortCount flavour)) : Bool :=
  ((bigintCall flavour).ports[(π : ℕ)]'π.isLt).direction.writes

/-- **The number $\nu$ of lane bits**: the largest $\lceil \log_2 n_\pi \rceil$ over the ports.
Every port has four words, so it is two.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:235` (`FamilyLowering::lane_bits`) -/
def bigintLaneBits (flavour : Fin 10) : ℕ :=
  Finset.univ.sup fun π : Fin (bigintPortCount flavour) => Nat.clog 2 (bigintWords flavour 0 π)

/-- **The number $m_c$ of record bits** of a class with `capacity` records: the bit width of
`capacity - 1`.

`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:163` (`capacity_log`) -/
def bigintRecordBits (capacity : ℕ) : ℕ :=
  Nat.size (capacity - 1)

/-- **The selector $s$ of the class** on a record row: one on the first `live` rows, and zero on
the rest. It is public. Xbigint records commit no flags.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:116` (`TileTable::with_capacity`) -/
def bigintSelector {recordBits : ℕ} (live : ℕ) (_f : Fin 1) (record : Vertex recordBits) :
    F128 :=
  if vertexIndex record < live then 1 else 0

/-- **The increment $\Delta_\pi$** of port `π` on a lane and a record row, at the bit point.

How to read it. The ports of a record are `PortRecord.accesses`. Only the result port reads the
record's increment words $\Delta_C$, on its four lanes. Every other entry is zero, and so is
every row past the records.

`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:425` (`PortSegments::bigint`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:49` (`WordForm`) -/
def bigintIncrement {laneBits recordBits : ℕ} (flavour : Fin 10) (p : Fin 6 → F128)
    (records : List (BigintPortRecord flavour)) (π : Fin (bigintPortCount flavour))
    (lane : Vertex laneBits) (record : Vertex recordBits) : F128 :=
  match records[vertexIndex record]? with
  | some row =>
    match (PortRecord.bigint flavour row).accesses[(π : ℕ)]? with
    | some access => bitPointValue p (access.increment (vertexIndex lane))
    | none => 0
  | none => 0

/-- **The reads of an Xbigint class**: its committed records and the RAM endpoints that the
bridge registers for it. -/
def bigintReads (flavour : Fin 10) (records : List (BigintPortRecord flavour))
    (endpoints : List Endpoint) : FamilyReads :=
  ⟨records.map fun record => CommittedRecord.ofPort (.bigint flavour record), endpoints⟩

/-- **The descriptor of an Xbigint class.**

How to read it. `flavour` names the class. `capacity` is the class's admitted record count and
`live` its public count of live records. `records data` are the live records that `data`
commits. `p` is the bridge's word-bit point and `endpoints statement` the endpoints that the
bridge registers, each with its coefficient. Both are drawn before the port reduction, so they
are parameters. The pushed input weight $\omega_{\rm In}$ sums every endpoint, and the output
weight $\omega_{\rm Out}$ only the `RamPost` endpoints. The geometry gives the remaining fields.

`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:383` (`port_family`),
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:227` (`PortView::includes`) -/
def bigintDescriptor (flavour : Fin 10) (capacity live : ℕ)
    (records : O.Data → List (BigintPortRecord flavour)) (p : Fin 6 → F128)
    (endpoints : S → List Endpoint)
    (geometry : PortedGeometry O S (bigintLaneBits flavour) (bigintRecordBits capacity) 1
      (bigintPortCount flavour)) : PortedDescriptor O S :=
  PortedDescriptor.ofGeometry _ _ 1 _ (bigintWords flavour) (bigintRoutes flavour)
    (fun _ => bigintSelector live)
    (fun data => bigintIncrement flavour p (records data))
    (fun statement => pushedWeight (FamilyReads.memoryWeight ⟨[], endpoints statement⟩))
    (fun statement => pushedWeight (FamilyReads.incrementWeight ⟨[], endpoints statement⟩))
    geometry

end BinaryJoltQed.Piop.Reduce.Ports.Ported
