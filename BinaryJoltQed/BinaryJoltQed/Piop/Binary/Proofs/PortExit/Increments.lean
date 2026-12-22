import BinaryJoltQed.Piop.Binary.Proofs.PortedExit

/-!
# The port reduction's check of the increment claims, and the whole port exit

The bridge sends one increment claim $c_{\Delta,P}$ per provider. `reduce.ports` takes it as the
residual of the provider's family. It draws $\mu'$ and adds $\mu'\,c_{\Delta,P}$ to the target
of the family's write member. The member's sum gains $\mu'$ times the provider's `RamPost`
weights on its committed increments.

This file states what the port reduction must give as a named property
(`PortInventory.IncrementsChecked`). It asks for a certificate at every data the reduction may
run on. `PortExit/Residual.lean` proves the port reduction's certificate at the exit's own data
instead, after a memory segment that keeps its data.

It then joins the two checks. A false port exit is a false memory claim or a false increment
claim. The read batch prices the first and the port reduction the second. Run one after the
other, the two segments give one certificate. Its error at each challenge is that of the
segment that draws it.

## Main definitions

* `PortInventory.IncrementsChecked`: the port reduction's segment result for the increment
  claims.

## Main results

* `PortInventory.holds_checked`: the memory segment and the increment segment, run in order,
  check the whole port exit.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors)

namespace PortInventory

variable {O M N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}
  [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]

/-- **The port reduction checks the increment claims.** This is the segment result that a model
of `reduce.ports` with increment residuals must give at every data `d`. For ported families,
`incrementsChecked_of_ports` in `PortExit/Residual.lean` proves the certificate at the exit's
own data, which is where the port reduction runs after a data-keeping memory segment.

How to read it: `reduction a` is the port reduction, run on its own data `d` after an earlier
stage returned `a`. `carried a d` is what the earlier stages hand on as true. The increment
equations read the exit's fixed `claims` and committed `data`, not `a` or `d`. The certificate's
state is the conjunction of `carried a d` and every increment equation. So it is false in two
cases, for every `a` and every `d`:
* some increment claim is false, whatever `carried a d` is;
* every increment claim is true, but `carried a d` is false.
In both cases the reduction passes its checks with `post` true only on a bad draw, priced by
`err`.

What the suffix does with each fact. It discharges the increment equations, so no later stage
needs them. It preserves `carried`: when `carried a d` is false, `post` must be false too, except
on a bad draw. So `post` carries the earlier facts on to the later stages, as
`PortExit.checked_carried` does for the router steps. `holds_checked` takes `carried` to be the
memory segment's output test.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:107`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:157` (`member_target`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:183` (`PortFamily::plan_write`) -/
def IncrementsChecked (inventory : PortInventory O)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    (reduction : A → Choreo .oracle (.base M) N Unit Unit B q) (carried : A → M.Data → Prop)
    (post : B → N.Data → Prop) (err : Errors q) : Prop :=
  ∀ a d, Checked (reduction a) d (carried a d ∧ inventory.IncrementsHold claims data) post err

section Join

variable {view : BinaryView O} {drawCount : ℕ}
  {outerSpec preSpec afterSpec bytecodeSpec : OracleProtocolSpec}
  [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec]
  {stage : CycleStage O}
  {host : BinaryHost view drawCount outerSpec (stage.joinSpec preSpec afterSpec) bytecodeSpec}

omit [Choreo.HasUniformChallenges preSpec] [Choreo.HasUniformChallenges afterSpec] in
/-- **The memory segment and the increment segment check the whole port exit.** Run a segment
`s` that checks the memory claim, then a segment `reduction` that checks the increment claims
and carries `s`'s output test. If the port exit's claims are false, the two segments pass their
checks with `post` true only on a bad draw.

How to read it: a false exit has a false memory claim or a false increment claim. In the first
case `memory` prices the bad draws in `s`, and `increments` carries `s`'s failed output test. In
the second case `increments` prices them in `reduction`. The error of each challenge is that of
its own segment (`combineDraw`). For the pair read batch, `memory` is `memoryHolds_checked`.
`crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs:85` (`PortExit::trace`) -/
theorem holds_checked (link : host.CycleJoin stage) (inventory : PortInventory O)
    (sent : link.Pre → PortedClaims inventory.providerCount)
    (reported : host.Joined → PortedClaims inventory.providerCount)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims inventory.providerCount) (data : O.Data)
    {s : Choreo .oracle (.base O) M Unit Unit A p}
    {reduction : A → Choreo .oracle (.base M) N Unit Unit B q}
    {checkedOut : A → M.Data → Prop} {post : B → N.Data → Prop} {readErr : Errors p}
    {portErr : Errors q}
    (memory : Checked s data (inventory.MemoryHolds claims data) checkedOut readErr)
    (increments : inventory.IncrementsChecked claims data reduction checkedOut post portErr) :
    Checked (s.bind reduction) data
      ((link.portedExit inventory sent reported reported_after).Holds claims data) post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) readErr
        fun _ => portErr) := by
  refine Checked.bind (mid := fun a d => checkedOut a d ∧ inventory.IncrementsHold claims data)
    ?_ increments
  by_cases hIncrements : inventory.IncrementsHold claims data
  · exact memory.weaken (fun h => ⟨h, hIncrements⟩) fun _ _ h => h.1
  · exact Checked.impossible fun _ h => hIncrements h.2

end Join

end PortInventory

end BinaryJoltQed.Piop.Binary
