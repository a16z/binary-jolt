import BinaryJoltQed.Piop.Binary.Proofs.PortExit.Increments
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Residual

/-!
# The port reduction checks the increment claims of the port exit

Each provider of the ported exit is a ported family of the port reduction. The family's write
member checks its residual: the reduction is sound for "the residual equals the cube sum of the
increment summand" (`portProtocol_checked_residual`). The bridge sends the residual as the
provider's increment claim $c_{\Delta,P}$. So when that cube sum is the provider's true
increment, the reduction checks the increment claims (`PortInventory.IncrementsChecked`).

The cube sum of the increment summand is the provider's true increment. That is the sum of the
`RamPost` weights on the committed increments, which Rust forms as $\sum_\pi W_\pi\,
\omega_{{\rm Out},\pi}$. The Lean does not model these summands for Keccak or Xbigint. So that
agreement is a premise here (`trueIncrement`).

## Main results

* `PortInventory.incrementsChecked_of_ports`: the port reduction gives `IncrementsChecked`.
* `PortInventory.holds_checked_of_ports`: the memory segment and the port reduction, run in
  order, check the whole ported exit, with no increment premise left.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors)
open BinaryJoltQed.Piop.Ports (PortId)
open Reduce.Ports (HostedClaim claimShapes)
open Reduce.Ports.General
open Reduce.Ports.Ported (PortedFamily residual_eq_of_inputs)

namespace PortInventory

variable {O P : OracleBundle} {S A : Type}
  {contracts : PortId → PortFamilyContract P S} {ids : List PortId}
  {shape : Hosted.NativeShape} {native : Hosted.NativePart P shape}
  {preceding : List (HostedClaim P)} {nativeTargets : Fin shape.claimCount → F128}

/-- **The port reduction checks the increment claims.** Run the port reduction at the statement
`statement a`, after an earlier stage that returned `a`. Each provider `k` is the ported family
`family k`, listed in the batch under its family's name `inventory.providerId k`. Then the
reduction checks every increment claim, and keeps the earlier stages' claims `carried`.

How to read the premises. `sentResidual` says the batch takes provider `k`'s increment claim as
the family's residual, as Rust does. `trueIncrement` says the cube sum of the family's increment
summand is the provider's true increment, when the earlier claims hold. It is the agreement of
the summand $\sum_\pi W_\pi\,\omega_{{\rm Out},\pi}$ with `FamilyReads.incrementPart`. `carry`
says the reduction keeps `carried`. `port` is the reduction's soundness for a true host input
at every draw, such as `portProtocol_checked_lawful` gives.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:104`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:178` (`member_target`) -/
theorem incrementsChecked_of_ports (inventory : PortInventory O)
    (claims : PortedClaims inventory.providerCount) (data : O.Data) (statement : A → S)
    (family : Fin inventory.providerCount → PortedFamily P S)
    (listed : ∀ k, inventory.providerId k ∈ ids)
    (named : ∀ k, contracts (inventory.providerId k) = (family k).contract)
    (sentResidual : ∀ a k, (family k).residual (statement a) = claims.increments k)
    {carried : A → P.Data → Prop}
    (trueIncrement : ∀ a d, carried a d → ∀ k,
      Hosted.cubeSum ((family k).incrementSummand (statement a) d) =
        (inventory.provider claims.router k data).incrementPart claims.router.point)
    {carriedPost portPost : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ portShapes contracts ids) → P.Data → Prop}
    {err : Errors (portProtocolSpec contracts ids shape (claimShapes preceding))}
    (carry : ∀ a d, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) d (carried a d) carriedPost err)
    (port : ∀ a d, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) d
      (∀ draws, (targetsAt contracts ids preceding nativeTargets (statement a) draws, d) ∈
        Hosted.hostInputLanguage native (membersAt contracts ids preceding (statement a) draws))
      portPost err) :
    inventory.IncrementsChecked claims data
      (fun a => portProtocol contracts ids native preceding nativeTargets (statement a)) carried
      (fun b e => carriedPost b e ∧ portPost b e) err := by
  intro a d
  have increments : Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) d (carried a d → inventory.IncrementsHold claims data) portPost err := by
    refine (port a d).weaken (fun inputs held k => ?_) fun _ _ h => h
    rw [← sentResidual a k, residual_eq_of_inputs contracts ids native preceding nativeTargets
      (family k) (statement a) d (inventory.providerId k) (listed k) (named k) inputs]
    exact trueIncrement a d held k
  exact ((carry a d).and increments).weaken (fun h => ⟨h.1, h.2 h.1⟩) fun _ _ h => h

section Join

variable {view : BinaryView O} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
  {stage : CycleStage O}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}
  {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]

/-- A segment followed by the port reduction draws uniform challenges. -/
local instance segmentThenPortsUniform :
    Choreo.HasUniformChallenges
      (FreeM.append p fun _ => portProtocolSpec contracts ids shape (claimShapes preceding)) :=
  @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance

omit [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec] in
/-- **The memory segment and the port reduction check the whole ported exit.** Run a segment
`s` that checks the memory claim, then the port reduction with each provider as a ported family.
If the port exit's claims are false, the two pass their checks with both outputs true only on a
bad draw. Each challenge has the error of its own segment.

This is `PortInventory.holds_checked` with its increment premise discharged by
`incrementsChecked_of_ports`. The premises after `memory` are those of that theorem, with
`carried` the output test `checkedOut` of `s`.

`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:85` (`PortExit::trace`) -/
theorem holds_checked_of_ports (link : host.CycleJoin stage) (inventory : PortInventory O)
    (sent : link.Pre → PortedClaims inventory.providerCount)
    (reported : host.Joined → PortedClaims inventory.providerCount)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    {s : Choreo .oracle (.base O) P Unit Unit A p} {checkedOut : A → P.Data → Prop}
    {readErr : Errors p}
    (memory : Checked s data (inventory.MemoryHolds claims data) checkedOut readErr)
    (statement : A → S) (family : Fin inventory.providerCount → PortedFamily P S)
    (listed : ∀ k, inventory.providerId k ∈ ids)
    (named : ∀ k, contracts (inventory.providerId k) = (family k).contract)
    (sentResidual : ∀ a k, (family k).residual (statement a) = claims.increments k)
    (trueIncrement : ∀ a d, checkedOut a d → ∀ k,
      Hosted.cubeSum ((family k).incrementSummand (statement a) d) =
        (inventory.provider claims.router k data).incrementPart claims.router.point)
    {carriedPost portPost : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ portShapes contracts ids) → P.Data → Prop}
    {err : Errors (portProtocolSpec contracts ids shape (claimShapes preceding))}
    (carry : ∀ a d, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) d (checkedOut a d) carriedPost err)
    (port : ∀ a d, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) d
      (∀ draws, (targetsAt contracts ids preceding nativeTargets (statement a) draws, d) ∈
        Hosted.hostInputLanguage native (membersAt contracts ids preceding (statement a) draws))
      portPost err) :
    Checked (s.bind fun a => portProtocol contracts ids native preceding nativeTargets
        (statement a)) data
      ((link.portedExit inventory sent reported reported_after).Holds claims data)
      (fun b e => carriedPost b e ∧ portPost b e)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p
        (fun _ => portProtocolSpec contracts ids shape (claimShapes preceding)) readErr
        fun _ => err) :=
  holds_checked link inventory sent reported reported_after claims data memory
    (incrementsChecked_of_ports inventory claims data statement family listed named
      sentResidual trueIncrement carry port)

end Join

end PortInventory

end BinaryJoltQed.Piop.Binary
