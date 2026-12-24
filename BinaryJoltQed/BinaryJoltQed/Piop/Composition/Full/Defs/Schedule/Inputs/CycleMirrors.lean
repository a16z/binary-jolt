import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Inputs.KeccakPartitions

/-!
# The Keccak cycle pointer's mirror coefficients, from the shape

Each Keccak partition's record phase ends with the mirror coefficients of its cycle pointer.
Rust splits the trace exponent `log_T` into `⌈log_T / 5⌉` balanced digits. Every digit draws a
padding weight, and every digit wider than one bit also draws a mirror weight. Both partitions
use the same cycle pointer, so they draw the same number of coefficients.

This file computes that number from the shape. It fills the `recordMirrors` field of
`KeccakPartitionParts`, and `Shape.ledgerInputs` reads it. The early members and the port family
stay parameters.

## Main definitions

* `Shape.keccakCycleWidths`: the digit widths of the Keccak cycle pointer.
* `Shape.keccakRecordMirrors`: the number of mirror coefficients it draws.
* `Shape.keccakPartitionParts`: the Keccak partition parts with that mirror count.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Ledger.Full (PortFamily)

/-- **The digit widths of the Keccak cycle pointer**: the trace exponent split into
`⌈log_T / 5⌉` digits whose widths differ by at most one, widest digits first.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs:211`
(`KeccakPortShape::cycle_for_trace`),
`crates/binary-jolt-arith/src/family/pointer.rs:39` (`Pointer::balanced`),
`crates/binary-jolt-arith/src/layout.rs:62` (`balanced_widths`) -/
def Shape.keccakCycleWidths (s : Shape) : List ℕ :=
  Protocol.Layout.balancedWidths s.logT ((s.logT + 4) / 5)

/-- **The mirror coefficients of a Keccak partition's cycle pointer**: one padding weight per
digit, plus one mirror weight per digit wider than one bit. It is the last group of the
partition's record phase.

Rust lays the cycle pointer out with affine digits, where only a one-bit digit needs no mirror.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:173`
(`KeccakPortShape::link_group_lengths`),
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:243` (`MirrorCoefficients::draws`),
`crates/binary-jolt-arith/src/mirror.rs:34` (`DigitZero::needs_mirror`) -/
def Shape.keccakRecordMirrors (s : Shape) : ℕ :=
  Piop.Ledger.mirrorDraws s.keccakCycleWidths

/-- **The Keccak partition parts with the mirror count computed from the shape.** Both
partitions get `Shape.keccakRecordMirrors`. The early members and the port family are
parameters: no Lean layer computes them from the shape.

Read `s.keccakPartitionParts earlyMembers port`. Pass it to `Shape.keccakLedgerPartition`.

`crates/binary-jolt-verifier/src/statement/keccak.rs:60` (`KeccakPortFamily::place_selected`) -/
def Shape.keccakPartitionParts (s : Shape) (earlyMembers : Bool → List (List ℕ))
    (port : Bool → PortFamily) : KeccakPartitionParts where
  recordMirrors _ := s.keccakRecordMirrors
  earlyMembers := earlyMembers
  port := port

end BinaryJoltQed.Spec.Full.Epoch1
