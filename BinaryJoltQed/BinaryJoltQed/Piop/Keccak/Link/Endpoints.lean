import BinaryJoltQed.Piop.Keccak.Defs.Opening
import BinaryJoltQed.Piop.Keccak.Link.Split

/-!
# The Keccak RAM endpoints from the partition geometry and the GKR claims

`ramEndpointsAt` takes the record tables, the GKR points and the partition shape as separate
arguments. They need not match: a corner of local exponent 0 could get a table of two records.
Rust derives each table's record exponent from the partition's capacity. This module builds the
endpoints that way. The tables come from the occupied partitions, with each corner's exponent as
the record exponent. The points come from the openings of one successful GKR tail, run on the
native statement of the same output messages. The targets come from the split values that pass
Rust's boundary split check (`Split.lean`).

## Main definitions

* `CornerRecords`: the admitted capacities and records of each occupied partition.
* `CornerRecords.tables`: the record tables, with the partitions' exponents.
* `NativeTail`: a successful GKR tail on the native statement.
* `checkedOpenings`: the RAM openings at the GKR claims and the checked split.
* `checkedEndpoints`: the RAM endpoints from the geometry and the native tail.

## Main statements

* `CornerRecords.capacity_le`: a capacity fits the cube of its exponent.
* `CornerRecords.tables_logRecords`, `CornerRecords.tables_pointer`,
  `CornerRecords.tables_live_le`: the tables fit the corners and point at the records' cycles.
* `checkedEndpoints_eq`: the checked endpoints are `ramEndpoints` at the claims' points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Keccak.Link

open Ledger.Full (KeccakShape)
open Verifier.Transcript (F128)
open VirtualOperands (RecordTable)

/-- **The admitted records of each occupied partition.** Corner `c` has an admitted capacity
`capacity c` and `live c` records read by the gathers, each a Keccak port record.

How to read it: Rust derives the local exponent from the capacity. It is the bit width of
`capacity - 1`, which is `Nat.size`. The table spans the whole capacity, padding included.

Why each premise: `capacity_pos` holds because Rust rejects an empty partition.
`cornerLog_eq` is Rust's exponent rule. `live_le` holds because the prover pads its calls to the
capacity and rejects more calls than that.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:537`, `Routing::partition`;
`crates/binary-jolt-verifier/src/stages/link/keccak_port/record.rs:119`,
`KeccakPortShape::records` -/
structure CornerRecords (keccak : KeccakShape) where
  /-- The admitted record capacity of each corner. -/
  capacity : Fin keccak.partitions.length → ℕ
  /-- Every occupied partition has room for a record. -/
  capacity_pos : ∀ c, 0 < capacity c
  /-- Each corner's local exponent is the bit width of its capacity minus one. -/
  cornerLog_eq : ∀ c, cornerLog keccak c = (capacity c - 1).size
  /-- The record count of each corner that the gathers read. -/
  live : Fin keccak.partitions.length → ℕ
  /-- The records of each corner. -/
  records : Fin keccak.partitions.length → ℕ → Ports.KeccakPortRecord
  /-- Each corner's records fit its capacity. -/
  live_le : ∀ c, live c ≤ capacity c

/-- **A capacity fits its exponent's cube**: `capacity ≤ 2 ^ cornerLog`. -/
theorem CornerRecords.capacity_le {keccak : KeccakShape} (g : CornerRecords keccak)
    (c : Fin keccak.partitions.length) : g.capacity c ≤ 2 ^ cornerLog keccak c := by
  rw [g.cornerLog_eq c]
  have := Nat.lt_size_self (g.capacity c - 1)
  have := g.capacity_pos c
  omega

/-- **The record tables of the corners.** Corner `c`'s table has the partition's local exponent
as its record exponent, its live count, and each record's own cycle as its pointer.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:501`, `Routing::new` -/
def CornerRecords.tables {keccak : KeccakShape} (g : CornerRecords keccak)
    (c : Fin keccak.partitions.length) : RecordTable :=
  ⟨cornerLog keccak c, g.live c, fun n => (g.records c n).cycle⟩

/-- Corner `c`'s table has the corner's exponent. -/
theorem CornerRecords.tables_logRecords {keccak : KeccakShape} (g : CornerRecords keccak)
    (c : Fin keccak.partitions.length) : (g.tables c).logRecords = cornerLog keccak c :=
  rfl

/-- Each pointer of corner `c`'s table is the cycle of that record. -/
theorem CornerRecords.tables_pointer {keccak : KeccakShape} (g : CornerRecords keccak)
    (c : Fin keccak.partitions.length) (n : ℕ) : (g.tables c).pointer n = (g.records c n).cycle :=
  rfl

/-- **Corner `c`'s live records fit its table**, from `live ≤ capacity ≤ 2 ^ cornerLog`. -/
theorem CornerRecords.tables_live_le {keccak : KeccakShape} (g : CornerRecords keccak)
    (c : Fin keccak.partitions.length) : (g.tables c).live ≤ 2 ^ (g.tables c).logRecords :=
  (g.live_le c).trans (g.capacity_le c)

/-- **The RAM openings at the GKR claims.** The middle and input points come from the claims'
boundary openings, the output points from the output opening. The targets and the short flags
are the checked split values.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:366`, `Routing::finish` -/
def checkedOpenings (keccak : KeccakShape) (claims : Piop.Keccak.Claims (gkrShape keccak) F128)
    (split : CheckedSplit keccak claims) : RamOpenings keccak where
  middle := openingPointOf keccak (boundaryPoint split.middle)
  middleTarget := split.targets.middle.input
  inputs := openingPointOf keccak (boundaryPoint claims.inputs)
  inputTarget := split.targets.inputs.input
  shortFlags := split.targets.shortFlags
  output := outputPointOf keccak fun i => claims.output.point (Fin.cast rfl i)

/-- **A successful GKR tail on the native statement.** The native statement comes from the
`KeccakLow` draw, the `KeccakTop` draw and the output messages. The tail verifier accepts it and
returns `claims`. Rust then passes the same output messages to the finish.

How to read it: the head and the layers are not checked here. `head`, `committed` and `claim`
are their results, which the tail reads.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:577`, `Routing::verify` -/
structure NativeTail (keccak : KeccakShape) (params : Piop.Keccak.Params F128) where
  /-- The `KeccakLow` draw. -/
  low : Fin keccak.low → F128
  /-- The `KeccakTop` draw, empty unless both partitions are occupied. -/
  top : Fin keccak.top.toNat → F128
  /-- The prover's output lanes and flags. -/
  outputs : NativeOutputs keccak
  /-- The head challenges: the segment point, then the lane point. -/
  head : Piop.Keccak.HeadChallenges (gkrShape keccak) F128
  /-- The first committed scalar. -/
  committed : F128
  /-- The last layer claim. -/
  claim : Piop.Keccak.Claim (gkrShape keccak) F128
  /-- The tail messages. -/
  messages : Piop.Keccak.TailMessages (gkrShape keccak) F128
  /-- The tail challenges. -/
  challenges : Piop.Keccak.TailChallenges (gkrShape keccak) F128
  /-- The openings that the tail returns. -/
  claims : Piop.Keccak.Claims (gkrShape keccak) F128
  /-- The tail accepts the native statement and returns `claims`. -/
  accepts : Piop.Keccak.verifyTail params (nativeStatement keccak low top outputs) head committed
    claim messages challenges = some claims

/-- **The RAM endpoints from the partition geometry, the native tail and the checked split**, in
Rust's order. The tables come from `records`. The middle, input and output points come from the
tail's openings. The `KeccakLow` draw and the output messages are the tail's own. The targets
and the short flags come from the split values that passed Rust's check.

A checked split exists only with a middle opening, as in Rust: depth 12 always has two segments.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:362`, `Routing::finish` -/
def checkedEndpoints (keccak : KeccakShape) {params : Piop.Keccak.Params F128}
    (records : CornerRecords keccak) (run : NativeTail keccak params)
    (split : CheckedSplit keccak run.claims) : List Endpoint :=
  ramEndpoints keccak records.tables run.low run.outputs (checkedOpenings keccak run.claims split)

/-- **The checked endpoints are `ramEndpoints` over the corner tables**, at the checked
openings. So every statement about `ramEndpoints` holds for them, with tables that fit the
partitions. -/
theorem checkedEndpoints_eq (keccak : KeccakShape) {params : Piop.Keccak.Params F128}
    (records : CornerRecords keccak) (run : NativeTail keccak params)
    (split : CheckedSplit keccak run.claims) :
    checkedEndpoints keccak records run split =
      ramEndpoints keccak records.tables run.low run.outputs
        (checkedOpenings keccak run.claims split) :=
  rfl

end BinaryJoltQed.Piop.Keccak.Link
