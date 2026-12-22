import BinaryJoltQed.Piop.Binary.Proofs.HostSteps
import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1

/-!
# The port exit of a host with ported providers

With ported providers, the bridge sends two kinds of claim after the gather residual. The memory
claim $c_{\mathrm{mem}}$ is the old words that the virtual readers read. One increment claim
$c_{\Delta,P}$ per provider $P$ is the provider's weights on its committed increments. Both are
taken at the word-bit point $r_{\mathrm{bit}}$ that the bridge fixes. This file writes each
claim's truth as an equation over the committed records and the RAM history. It then builds the
port exit (`BinaryHost.CycleJoin.PortExit`) whose two truth fields are these equations.

## Main definitions

* `PortedClaims`: the word-bit point, the memory claim and the increment claims.
* `PortedTables`: the RAM history, the virtual readers' endpoints and the providers' endpoints.
* `PortedTables.MemoryHolds`: the memory claim is the readers' old words at the point.
* `PortedTables.IncrementsHold`: each increment claim is its provider's increment part.
* `BinaryHost.CycleJoin.portedExit`: the port exit with these two equations.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier.Transcript
open Memory.Read.Epoch1 (FamilyReads virtualTarget)

/-- **The claims of the ported exit**: the point they are taken at, the memory claim and one
increment claim per provider.

How to read it: `memory` and `increments` are the fields that Rust sends after
$c_{\mathrm{native}}$. The point is not sent. It is the native word-bit point $r_{\mathrm{bit}}$,
read from the statement of the step before the join. It is here because the truth of the two
claims depends on it.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:26` (`PortExit`) -/
structure PortedClaims (providers : ℕ) where
  /-- The word-bit point $r_{\mathrm{bit}}$ at which the bridge evaluates every RAM word. -/
  point : Fin 6 → F128
  /-- The memory claim $c_{\mathrm{mem}}$. -/
  memory : F128
  /-- The increment claim $c_{\Delta,P}$ of each provider, in provider order. -/
  increments : Fin providers → F128

/-- **The committed tables that the ported exit's claims are about.**

How to read it: `ram data` is the RAM word history by cycle. `reads` lists the endpoints and
records of each virtual reader. `provider` lists those of each provider. A family can be both a
virtual reader and a provider. Each is read from the committed data, so the tables are fixed
before any challenge of the port exit.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::register_port_gathers_with` -/
structure PortedTables (O : OracleBundle) (readers providers : ℕ) where
  /-- The RAM word history: the words before each cycle. -/
  ram : O.Data → ℕ → Ports.Ram
  /-- The endpoints and committed records of each virtual reader, in reader order. -/
  reads : Fin readers → O.Data → FamilyReads
  /-- The endpoints and committed records of each provider, in provider order. -/
  provider : Fin providers → O.Data → FamilyReads

namespace PortedTables

variable {O : OracleBundle} {readers providers : ℕ}

/-- **The memory claim is true**: it equals the old words that the virtual readers read at the
point, summed over the readers.

How to read it: `virtualTarget` adds each reader's memory part. A memory part weights the word
before each record's cycle with all of the reader's endpoint weights. `memory.read` checks this
value as one more RAM read target, after the fold $f$.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:352` (`RamReadPorts::read_memory`),
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:311` (`RamReadPorts::targets`) -/
def MemoryHolds (tables : PortedTables O readers providers) (claims : PortedClaims providers)
    (data : O.Data) : Prop :=
  claims.memory =
    virtualTarget (tables.ram data) claims.point (List.ofFn fun reader => tables.reads reader data)

/-- **Every increment claim is true**: the claim of provider $P$ equals the provider's increment
part at the point.

How to read it: `FamilyReads.incrementPart` weights each committed increment with the provider's
`RamPost` endpoint weights. `reduce.ports` takes the claim as the residual of the provider's
family. It adds $\mu'$ times the claim to the target of the write member.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:107`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:157` (`member_target`) -/
def IncrementsHold (tables : PortedTables O readers providers) (claims : PortedClaims providers)
    (data : O.Data) : Prop :=
  ∀ provider,
    claims.increments provider = (tables.provider provider data).incrementPart claims.point

end PortedTables

section Join

variable {O : OracleBundle} {view : BinaryView O} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
  {stage : CycleStage O}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}

/-- **The port exit of a host with ported providers.** Its claims are `PortedClaims`. The memory
claim is true when it equals the readers' old words (`PortedTables.MemoryHolds`). Each increment
claim is true when it equals its provider's increment part (`PortedTables.IncrementsHold`).

How to read it: `sent` and `reported` read the claims off the step before the join and off the
router steps' output. `reported_after` says the step after the join reports what was sent
before it. These three depend on the host's statements, so the caller supplies them.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:85` (`PortExit::trace`) -/
def BinaryHost.CycleJoin.portedExit {readers providers : ℕ} (link : host.CycleJoin stage)
    (tables : PortedTables O readers providers) (sent : link.Pre → PortedClaims providers)
    (reported : host.Joined → PortedClaims providers)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u) : link.PortExit where
  Claims := PortedClaims providers
  sent := sent
  reported := reported
  reported_after := reported_after
  MemoryHolds := tables.MemoryHolds
  IncrementsHold := tables.IncrementsHold

omit [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec] in
/-- **The ported exit's claims are true** exactly when the memory equation and every increment
equation hold. -/
theorem BinaryHost.CycleJoin.portedExit_holds_iff {readers providers : ℕ}
    (link : host.CycleJoin stage) (tables : PortedTables O readers providers)
    (sent : link.Pre → PortedClaims providers) (reported : host.Joined → PortedClaims providers)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims providers) (data : O.Data) :
    (link.portedExit tables sent reported reported_after).Holds claims data ↔
      tables.MemoryHolds claims data ∧ tables.IncrementsHold claims data :=
  Iff.rfl

end Join

end BinaryJoltQed.Piop.Binary
