import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Heads
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Checks

/-!
# The ported family of a descriptor

This file assembles the four members of a ported family from its descriptor, in Rust's key
order: `PortAccess`, `PortWrite`, `PortBounds`, `PortOneHot`. The write member carries the
increment summand that $\mu'$ multiplies.

## Why the write member and $\mu'$ are always present

Rust keeps `PortWrite` only when the family writes, and draws $\mu'$ only when it has an
increment residual. For a ported port both conditions are the same: the port has an increment
exactly when it has an output view. Every Xkeccak and Xbigint instruction has a written port
(`keccakCall_writes`, `bigintCall_writes`), and a family has at least one called flavour. So
every ported family writes and has a residual, and this file always includes both.

The descriptor's degree laws are the premises: each member's round degrees are positive and fit
its summand. The write degrees are at least three, as the increment summand needs.

## Main definitions

* `PortedDescriptor.DegreeLaws`: the degree laws of the four members.
* `PortedFamily.ofDescriptor`: the ported family of a descriptor.

## Main statements

* `keccakCall_writes`, `bigintCall_writes`: every ported instruction writes a nonempty port.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript MvPolynomial
open BinaryJoltQed.Piop.Hosted (HostedMember MemberShape)

variable {O : OracleBundle} {S : Type}

namespace PortedDescriptor

/-- **The degree laws of a descriptor's members**: every round degree is positive and fits the
member's summand. The write degrees are at least three, for the increment summand. -/
structure DegreeLaws (descriptor : PortedDescriptor O S) : Prop where
  /-- The access degrees are positive. -/
  accessPositive : ∀ round, 0 < descriptor.accessDegrees round
  /-- The access summand fits the access degrees. -/
  accessFits : descriptor.AccessFits
  /-- The write degrees are at least three. -/
  writeCubic : ∀ round, 3 ≤ descriptor.writeDegrees round
  /-- The write summand fits the write degrees. -/
  writeFits : descriptor.WriteFits
  /-- The bounds degrees are positive. -/
  boundsPositive : ∀ round, 0 < descriptor.boundsDegrees round
  /-- The bounds summand fits the bounds degrees. -/
  boundsFits : descriptor.BoundsFits
  /-- The one-hot degrees are positive. -/
  oneHotPositive : ∀ round, 0 < descriptor.oneHotDegrees round
  /-- The one-hot summand fits the one-hot degrees. -/
  oneHotFits : descriptor.OneHotFits

variable {descriptor : PortedDescriptor O S}

/-- The write degrees are positive, since they are at least three. -/
theorem DegreeLaws.writePositive (laws : descriptor.DegreeLaws) (round) :
    0 < descriptor.writeDegrees round := by
  have := laws.writeCubic round
  omega

end PortedDescriptor

open PortedDescriptor

/-- **Every Xkeccak instruction writes a port of at least one word.** The state port of
`KECCAKF` and `KECCAKF_XOR` is read and written. The digest port of the two hash instructions
is written.

Rust gives such a port an output view and so an increment
(`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:89`, `PortLowering::new`).
Then `FamilyLowering::writes` and `FamilyLowering::increment_residual` both hold
(`direction.rs:269`, `direction.rs:275`). So the family has the member `PortWrite`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:103`) and draws $\mu'$
(`members.rs:115`). A family has at least one called flavour (`direction.rs:174`,
`FamilyLowering::new`).

`crates/binary-jolt-isa/src/ports.rs:42` (`PortCall::ports`) -/
theorem keccakCall_writes (call : Ext.Keccak.Call) :
    ∃ port ∈ call.ports, port.direction.writes = true ∧ 0 < port.words := by
  cases call <;> decide

/-- **Every Xbigint instruction writes a port of at least one word**: its result port. The
consequences for the family's members are those of `keccakCall_writes`.

`crates/binary-jolt-xbigint/src/lib.rs:149` (`BigintFlavour::ports`),
`crates/binary-jolt-isa/src/ports.rs:77` (in `PortCall::ports`) -/
theorem bigintCall_writes (call : Ext.Bigint.Call) :
    ∃ port ∈ call.ports, port.direction.writes = true ∧ 0 < port.words := by
  cases call <;> simp [Ext.Bigint.Call.ports, Ext.Direction.writes]

/-- **The ported family of a descriptor.** Its members are `PortAccess` before the write member,
then `PortWrite` with the increment summand of $\mu'$, then `PortBounds` and `PortOneHot`.

How to read it. The draws are those of `portedGroups`, with $\tau_P$ over the record bits and
one $\eta_\pi$ per port. The access member sends the endpoint fields. Every terminal, the
increment terminal included, reads the endpoint at `first`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:94` (`PortFamily::members`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:157` (`member_target`) -/
def PortedFamily.ofDescriptor (descriptor : PortedDescriptor O S)
    (laws : descriptor.DegreeLaws) : PortedFamily O S where
  protects := descriptor.protects
  tau := descriptor.recordBits
  bounds := descriptor.ports
  mirror := descriptor.mirrorDraws
  pointBits := descriptor.pointBits
  beforeShapes := [⟨_, descriptor.accessDegrees, laws.accessPositive, descriptor.fieldCount, false⟩]
  before statement _ first :=
    [⟨_, descriptor.accessMember laws.accessPositive laws.accessFits first statement,
      descriptor.accessTarget statement⟩]
  before_shapes _ _ _ := rfl
  writeShape := descriptor.gridShape descriptor.writeDegrees laws.writePositive
  write _ slice first := descriptor.writeMember laws.writePositive laws.writeFits first slice
  writeTarget statement slice := descriptor.writeTarget statement slice
  incrementSummand := descriptor.incrementSummand
  increment statement first :=
    descriptor.incrementMember descriptor.writeDegrees laws.writeCubic first statement
  increment_summand _ _ := rfl
  residual := descriptor.residualClaim
  afterShapes := [⟨_, descriptor.boundsDegrees, laws.boundsPositive, 0, false⟩,
    ⟨_, descriptor.oneHotDegrees, laws.oneHotPositive, 0, false⟩]
  after statement slice first :=
    [⟨_, descriptor.boundsMember laws.boundsPositive laws.boundsFits first slice, 0⟩,
      ⟨_, descriptor.oneHotMember laws.oneHotPositive laws.oneHotFits first statement slice, 0⟩]
  after_shapes _ _ _ := rfl

end BinaryJoltQed.Piop.Reduce.Ports.Ported
