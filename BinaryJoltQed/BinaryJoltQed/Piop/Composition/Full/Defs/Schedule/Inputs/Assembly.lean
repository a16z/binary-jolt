import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Derived
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.AdviceOpening
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.BigintRecords
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.KeccakClaims
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.KeccakPartitions

/-!
# The full ledger's inputs, from the shape

The full ledger reads the record `LedgerInputs`. This file assembles one value of it from the
shape. Each field is computed from the shape as far as the present Lean layers allow. The parts
that no Lean layer computes stay parameters, gathered in `LedgerInputParts`.

## What the shape gives

* `adviceOpening`: every draw, from the advice schedule (`Shape.adviceOpening`).
* `keccakClaims`: the routed claims of the Keccak link (`Shape.keccakClaims`).
* `short`, `sponge`: the local exponent of each partition (`Shape.keccakLedgerPartition`).
* `bigint`: the occupied classes in catalogue order, their record exponents and the pushed
  weights (`Shape.bigintRecords`).

## What stays a parameter

* `arithmetic`: the BitZ front under Xbigint. Lean has no map from the joint plan to the plan in
  the M version's form, nor the sampler run and auxiliary opening of the joint plan.
* The Keccak port families' claims, and each partition's mirrors, early members and port family.
* Each Xbigint class's certificate, members and port family, and the record phase's endpoints,
  increment and family claims.

## Main definitions

* `LedgerInputParts`: the parameters.
* `Shape.ledgerInputs`: the ledger's inputs.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Ledger.Epoch1 (FrontShape)

/-- **The parts of the ledger's inputs that no Lean layer computes from the shape.**

* `arithmetic`: the plan, sampler run and auxiliary opening of the BitZ front under Xbigint.
* `keccak`: each Keccak partition's mirrors, early members and port family.
* `keccakPortClaims`: the claims of the Keccak port families.
* `bigint`: the Xbigint dimensions of `BigintRecordParts`. -/
structure LedgerInputParts where
  /-- The BitZ front under Xbigint.
  `crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426` (`IntegerLayout::from_bigint_plan`) -/
  arithmetic : FrontShape
  /-- Each Keccak partition's dimensions other than its local exponent. -/
  keccak : KeccakPartitionParts
  /-- The tensor claims and deferred claim values of the Keccak port families. -/
  keccakPortClaims : ℕ
  /-- The Xbigint dimensions other than the classes' order and exponents. -/
  bigint : BigintRecordParts

/-- **The full ledger's inputs, from the shape and the parts.**

* `arithmetic` is the parts' front.
* `short` and `sponge` are the ledger partitions at the header's Keccak capacities.
* `keccakClaims` is the routed claims plus the parts' port claims.
* `bigint` is the occupied Xbigint classes in catalogue order.
* `adviceOpening` is the draws of the advice schedule.

Read `s.ledgerInputs parts`. Pass it to `Shape.ledgerShape`.

`crates/binary-jolt-verifier/src/statement/bigint.rs:437` (`place_classes`),
`crates/binary-jolt-arith/src/keccak.rs:71` (`KeccakNative::new`),
`crates/binary-jolt-verifier/src/advice/mod.rs:184` (`AdviceRegion::schedule`) -/
def Shape.ledgerInputs (s : Shape) (parts : LedgerInputParts) : LedgerInputs where
  arithmetic := parts.arithmetic
  short := s.keccakLedgerPartition parts.keccak false
  sponge := s.keccakLedgerPartition parts.keccak true
  keccakClaims := s.keccakClaims parts.keccakPortClaims
  bigint := s.bigintRecords parts.bigint
  adviceOpening := s.adviceOpening

end BinaryJoltQed.Spec.Full.Epoch1
