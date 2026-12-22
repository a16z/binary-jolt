import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Degrees
import BinaryJoltQed.Piop.Ledger.Defs.Full.Events

/-!
# The degree laws of a descriptor with scopes, and what the ledger charges

A descriptor whose degrees are the scoped ones (`PortedScopes.DegreesAgree`) satisfies the fit
laws of `PortedDescriptor.DegreeLaws`: each summand fits its degrees, and every degree is
positive. One law needs more than the scopes. `DegreeLaws.writeCubic` asks for write degree at
least three in every round, for the residual summand. Rust's residual term has three factors in
scope in a record bit, but only two in a lane bit: the selector ignores the lanes. So in a lane
bit the scoped write degree is three only when some head product has two factors in scope there.
`degreeLaws` takes that as a premise. The residual summand itself fits the scoped write degrees in
every round (`PortedScopes.degreeOf_incrementSummand_le`), so the premise is an artifact of
`writeCubic`, not of the protocol.

## The ledger

The ledger takes each port family's member degrees and parameter groups as inputs
(`Ledger.Full.PortFamily`). `FullShape.bytecodeMembers` appends `members` for each port family,
and `FullShape.portGroups` draws `parameters` in the family's relation. Nothing in the ledger
computes them. `LedgerCharges` states the inputs that Rust's scoped degrees and parameter groups
give, and `ledgerCharges_members` shows the ledger then charges the descriptor's degrees.

## Main statements

* `PortedScopes.three_le_writeDegrees`: the write degree of a record bit is at least three.
* `PortedScopes.degreeLaws`: the degree laws from the scopes.
* `PortedScopes.LedgerCharges`, `ledgerCharges_members`, `ofDescriptor_groups`: the ledger's
  inputs for a descriptor's family.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript

variable {O : OracleBundle} {S : Type}

namespace PortedScopes

variable {descriptor : PortedDescriptor O S} (scopes : PortedScopes descriptor)

/-- **The scoped write degree of a record bit is at least three** when some port is routed: the
residual term has three factors, all in scope there. -/
theorem three_le_writeDegrees {f : Fin descriptor.flavours} {π : Fin descriptor.ports}
    (routed : descriptor.routes f π) (round : Fin (descriptor.laneBits + descriptor.recordBits))
    (record : descriptor.laneBits ≤ round) : 3 ≤ scopes.writeDegrees round := by
  have count := countP_le_scopedDegree (slots := descriptor.laneBits) (round := (round : ℕ))
    (scopes.residualTerm_mem f π routed)
  have call : ColumnScope.call.uses descriptor.laneBits round = true := by
    simp [ColumnScope.uses, ColumnScope.call, Nat.not_lt.2 record]
  simp [call] at count
  exact count

/-- **The degree laws of a descriptor whose degrees are the scoped ones.**

Read `agree` as "the descriptor's degrees are Rust's scoped degrees". The premise `routed` says
some port has an output view; every ported family has one (`keccakCall_writes`,
`bigintCall_writes`). The premise `laneCubic` gives write degree three in each lane bit, which
`DegreeLaws.writeCubic` asks for and Rust need not give.

`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:745` (in `Builder::finish`) -/
theorem degreeLaws (agree : scopes.DegreesAgree) (routed : ∃ f π, descriptor.routes f π)
    (laneCubic : ∀ round : Fin (descriptor.laneBits + descriptor.recordBits),
      (round : ℕ) < descriptor.laneBits → 3 ≤ scopes.writeDegrees round) :
    descriptor.DegreeLaws where
  accessPositive round := by
    rw [agree.access]
    exact one_le_scopedDegree _ _ _
  accessFits statement data round := by
    rw [agree.access]
    exact scopes.degreeOf_access_le statement data round
  writeCubic round := by
    rw [agree.write]
    by_cases lane : (round : ℕ) < descriptor.laneBits
    · exact laneCubic round lane
    · obtain ⟨f, π, h⟩ := routed
      exact scopes.three_le_writeDegrees h round (Nat.le_of_not_lt lane)
  writeFits slice data round := by
    rw [agree.write]
    exact scopes.degreeOf_write_le slice data round
  boundsPositive round := by
    rw [agree.bounds]
    exact one_le_scopedDegree _ _ _
  boundsFits slice data round := by
    rw [agree.bounds]
    exact descriptor.degreeOf_bounds_le slice data round
  oneHotPositive round := by
    rw [agree.oneHot]
    exact one_le_scopedDegree _ _ _
  oneHotFits statement slice data round := by
    rw [agree.oneHot]
    exact descriptor.degreeOf_oneHot_le statement slice data round

/-- **A ledger port family charges a descriptor's family as Rust does**: it writes, its record
point has the descriptor's record bits, its parameter groups are the family's draws, and its member
degrees are the scoped ones.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs:105`
(`family_parameter_groups`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:745` (in `Builder::finish`) -/
structure LedgerCharges (family : Ledger.Full.PortFamily) : Prop where
  /-- The family writes RAM. -/
  writes : family.writes = true
  /-- Its record point has the descriptor's record bits. -/
  recordBits : family.recordBits = descriptor.recordBits
  /-- Its parameter groups are the family's draws. -/
  parameters : family.parameters = portedGroups descriptor.protects descriptor.recordBits
    descriptor.ports descriptor.mirrorDraws
  /-- Its member degrees are the scoped ones, in key order. -/
  members : family.members = scopes.memberDegrees

variable {scopes}

/-- **The ledger charges the descriptor's degrees**, member by member and round by round, when
its inputs follow Rust and the descriptor's degrees are the scoped ones. -/
theorem ledgerCharges_members {family : Ledger.Full.PortFamily}
    (charges : scopes.LedgerCharges family) (agree : scopes.DegreesAgree) :
    family.members = [List.ofFn descriptor.accessDegrees, List.ofFn descriptor.writeDegrees,
      List.ofFn descriptor.boundsDegrees, List.ofFn descriptor.oneHotDegrees] := by
  rw [charges.members, memberDegrees, agree.access, agree.write, agree.bounds, agree.oneHot]

/-- **The ledger draws the descriptor's family's groups**, when its inputs follow Rust. -/
theorem ofDescriptor_groups {family : Ledger.Full.PortFamily}
    (charges : scopes.LedgerCharges family) (laws : descriptor.DegreeLaws) :
    (PortedFamily.ofDescriptor descriptor laws).groups = family.parameters := by
  rw [charges.parameters]
  rfl

end PortedScopes

end BinaryJoltQed.Piop.Reduce.Ports.Ported
