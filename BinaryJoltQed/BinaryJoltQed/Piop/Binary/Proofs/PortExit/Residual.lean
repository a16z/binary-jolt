import BinaryJoltQed.Piop.Binary.Proofs.PortExit.Increments
import BinaryJoltQed.Piop.Binary.Proofs.PortExit.Memory
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Residual
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Increment
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.FromDescriptor
import BinaryJoltQed.Piop.Router.Slots.Proofs.KeepsData

/-!
# The port reduction checks the increment claims of the port exit

Each provider of the ported exit is a ported family of the port reduction. The family's write
member checks its residual: the reduction is sound for "the residual equals the cube sum of the
increment summand" (`portProtocol_checked_residual`). The bridge sends the residual as the
provider's increment claim $c_{\Delta,P}$. So when that cube sum is the provider's true
increment, the reduction checks the increment claims (`PortInventory.incrementsChecked_of_ports`).

## On which data

The memory segment that runs first keeps its oracle data: the pair read batch returns the data
it starts from (`PortInventory.pairBatch_keeps`). So the port reduction runs on the exit's own
committed data `data`. Its premises are needed there only, and they speak of `data`
(`Checked.bind_of_keeps`). In particular the true-increment premise `trueIncrement` says that,
on `data`, each family's increment summand sums to its provider's increment part.

## Where the true increment comes from

The family summands exist. `PortedDescriptor.cubeSum_incrementSummand` proves that a
descriptor's summand sums to `FamilyReads.incrementPart` under the descriptor's increment laws.
`PortInventory.trueIncrement_of_descriptors` applies it to every provider. The Keccak and
Xbigint specializations of the residual check are `keccak_checked_residual` and
`bigint_checked_residual`. What remains as a premise is the identification of the data and the
registration:
* the descriptor's selector, word and increment columns on `data` follow the provider's
  committed records in the inventory;
* the descriptor's pushed output weight is the provider's `RamPost` weight under the router
  prefix, $\alpha\,\Omega_{P,\mathrm{post}}(g, r_{\mathrm{bit}})$ (the law `out`).

## Main results

* `PortInventory.incrementsChecked_of_ports`: the port reduction checks the increment claims on
  the data it runs on.
* `PortInventory.trueIncrement_of_descriptors`: the descriptor laws give `trueIncrement`.
* `PortInventory.holds_checked_of_ports`: a data-keeping memory segment and the port reduction,
  run in order, check the whole ported exit.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors)
open BinaryJoltQed.Piop.Ports (PortId)
open Reduce.Ports (HostedClaim claimShapes)
open Reduce.Ports.General
open Reduce.Ports.Ported (PortedFamily PortedDescriptor residual_eq_of_inputs)

namespace PortInventory

variable {O : OracleBundle} {S A : Type}
  {contracts : PortId → PortFamilyContract O S} {ids : List PortId}
  {shape : Hosted.NativeShape} {native : Hosted.NativePart O shape}
  {preceding : List (HostedClaim O)} {nativeTargets : Fin shape.claimCount → F128}

/-- **The port reduction checks the increment claims.** Run the port reduction on the exit's
committed data `data`, at the statement `statement a`, after an earlier stage that returned `a`.
Each provider `k` is the ported family `family k`, listed in the batch under its family's name
`inventory.providerId k`. Then the reduction checks every increment claim, and keeps the earlier
stages' claim `carried a`.

How to read the premises. `sentResidual` says the batch takes provider `k`'s increment claim as
the family's residual, as Rust does. `trueIncrement` says that, on `data`, the cube sum of the
family's increment summand is the provider's true increment, when the earlier claim holds.
It is the agreement of the summand $\sum_\pi W_\pi\,\omega_{{\rm Out},\pi}$ with
`FamilyReads.incrementPart`. `trueIncrement_of_descriptors` gives it from the descriptor laws.
`carry` says the reduction keeps `carried a`. `port` is the reduction's soundness for a true
host input at every draw, such as `portProtocol_checked_lawful` gives.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:104`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:178` (`member_target`) -/
theorem incrementsChecked_of_ports (inventory : PortInventory O)
    (claims : PortedClaims inventory.providerCount) (data : O.Data) (statement : A → S)
    (family : Fin inventory.providerCount → PortedFamily O S)
    (listed : ∀ k, inventory.providerId k ∈ ids)
    (named : ∀ k, contracts (inventory.providerId k) = (family k).contract)
    (sentResidual : ∀ a k, (family k).residual (statement a) = claims.increments k)
    {carried : A → Prop}
    (trueIncrement : ∀ a, carried a → ∀ k,
      Hosted.cubeSum ((family k).incrementSummand (statement a) data) =
        (inventory.provider claims.router k data).incrementPart claims.router.point)
    {carriedPost portPost : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ portShapes contracts ids) → O.Data → Prop}
    {err : Errors (portProtocolSpec contracts ids shape (claimShapes preceding))}
    (carry : ∀ a, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) data (carried a) carriedPost err)
    (port : ∀ a, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) data
      (∀ draws, (targetsAt contracts ids preceding nativeTargets (statement a) draws, data) ∈
        Hosted.hostInputLanguage native (membersAt contracts ids preceding (statement a) draws))
      portPost err) (a : A) :
    Checked (portProtocol contracts ids native preceding nativeTargets (statement a)) data
      (carried a ∧ inventory.IncrementsHold claims data)
      (fun b e => carriedPost b e ∧ portPost b e) err := by
  have increments : Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) data (carried a → inventory.IncrementsHold claims data) portPost err := by
    refine (port a).weaken (fun inputs held k => ?_) fun _ _ h => h
    rw [← sentResidual a k, residual_eq_of_inputs contracts ids native preceding nativeTargets
      (family k) (statement a) data (inventory.providerId k) (listed k) (named k) inputs]
    exact trueIncrement a held k
  exact ((carry a).and increments).weaken (fun h => ⟨h.1, h.2 h.1⟩) fun _ _ h => h

/-- **The descriptor laws give the true increments.** Let each provider `k` be the ported family
of a descriptor. If each descriptor's increment laws hold on `data` for the provider's reads at
the router's point, then each family's increment summand sums to the provider's true increment.
This is the premise `trueIncrement` of `incrementsChecked_of_ports`, at any statement `s`.

Why each premise is there. `degreeLaws` builds the family from the descriptor. `laws` says the
descriptor's tables on `data` follow the provider's committed records, and its pushed output
weight is the provider's `RamPost` weight under the router prefix. `flavourOf` names the flavour
of each record.

`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:199` (in `plan_write`) -/
theorem trueIncrement_of_descriptors (inventory : PortInventory O)
    (claims : PortedClaims inventory.providerCount) (data : O.Data) (s : S)
    (descriptor : Fin inventory.providerCount → PortedDescriptor O S)
    (degreeLaws : ∀ k, (descriptor k).DegreeLaws)
    (flavourOf : ∀ k, Fin (inventory.provider claims.router k data).records.length →
      Fin (descriptor k).flavours)
    (laws : ∀ k, (descriptor k).IncrementLaws s data (inventory.provider claims.router k data)
      claims.router.point (flavourOf k))
    (k : Fin inventory.providerCount) :
    Hosted.cubeSum ((PortedFamily.ofDescriptor (descriptor k) (degreeLaws k)).incrementSummand s
        data) =
      (inventory.provider claims.router k data).incrementPart claims.router.point :=
  PortedDescriptor.cubeSum_incrementSummand (laws k)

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
`s` that checks the memory claim and keeps its data, then the port reduction with each provider
as a ported family. If the port exit's claims are false, the two pass their checks with both
outputs true only on a bad draw. Each challenge has the error of its own segment.

How to read it. `keeps` says `s` returns the data it starts from. The pair read batch does
(`pairBatch_keeps`), and `memoryHolds_checked` gives `memory` for it. So the port reduction runs on
`data`, and every later premise speaks of `data` and of the output `a` of `s`. `trueIncrement`
is needed only when that output passes `s`'s output test. The other premises are those of
`incrementsChecked_of_ports`, with `carried a` that output test on `data`.

What it does not give. The output test `post` does not mention `a`, since the port reduction's
output does not contain it. So `carriedPost` must keep `s`'s output test through the port
reduction's own output.

`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:85` (`PortExit::trace`) -/
theorem holds_checked_of_ports (link : host.CycleJoin stage) (inventory : PortInventory O)
    (sent : link.Pre → PortedClaims inventory.providerCount)
    (reported : host.Joined → PortedClaims inventory.providerCount)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    {s : Choreo .oracle (.base O) O Unit Unit A p} {checkedOut : A → O.Data → Prop}
    {readErr : Errors p}
    (memory : Checked s data (inventory.MemoryHolds claims data) checkedOut readErr)
    (keeps : ∀ tr, (s.eval data tr).2.2 = data)
    (statement : A → S) (family : Fin inventory.providerCount → PortedFamily O S)
    (listed : ∀ k, inventory.providerId k ∈ ids)
    (named : ∀ k, contracts (inventory.providerId k) = (family k).contract)
    (sentResidual : ∀ a k, (family k).residual (statement a) = claims.increments k)
    (trueIncrement : ∀ a, checkedOut a data → ∀ k,
      Hosted.cubeSum ((family k).incrementSummand (statement a) data) =
        (inventory.provider claims.router k data).incrementPart claims.router.point)
    {carriedPost portPost : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ portShapes contracts ids) → O.Data → Prop}
    {err : Errors (portProtocolSpec contracts ids shape (claimShapes preceding))}
    (carry : ∀ a, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) data (checkedOut a data) carriedPost err)
    (port : ∀ a, Checked (portProtocol contracts ids native preceding nativeTargets
      (statement a)) data
      (∀ draws, (targetsAt contracts ids preceding nativeTargets (statement a) draws, data) ∈
        Hosted.hostInputLanguage native (membersAt contracts ids preceding (statement a) draws))
      portPost err) :
    Checked (s.bind fun a => portProtocol contracts ids native preceding nativeTargets
        (statement a)) data
      ((link.portedExit inventory sent reported reported_after).Holds claims data)
      (fun b e => carriedPost b e ∧ portPost b e)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p
        (fun _ => portProtocolSpec contracts ids shape (claimShapes preceding)) readErr
        fun _ => err) := by
  refine Checked.bind_of_keeps
    (mid := fun a d => checkedOut a d ∧ inventory.IncrementsHold claims data) ?_ keeps
    (incrementsChecked_of_ports inventory claims data statement family listed named
      sentResidual (carried := fun a => checkedOut a data) trueIncrement carry port)
  by_cases hIncrements : inventory.IncrementsHold claims data
  · exact memory.weaken (fun h => ⟨h, hIncrements⟩) fun _ _ h => h.1
  · exact Checked.impossible fun _ h => hIncrements h.2

end Join

end PortInventory

end BinaryJoltQed.Piop.Binary
