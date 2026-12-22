import BinaryJoltQed.Piop.Binary.Proofs.PortedExit

/-!
# The port reduction's check of the increment claims, and the whole port exit

The bridge sends one increment claim $c_{\Delta,P}$ per provider. `reduce.ports` takes it as the
residual of the provider's family. It draws $\mu'$ and adds $\mu'\,c_{\Delta,P}$ to the target
of the family's write member. The member's sum gains $\mu'$ times the provider's `RamPost`
weights on its committed increments.

The modeled port reduction (`Piop/Reduce/Ports`) has only the two crossing families. Neither
has an increment residual, so it never draws $\mu'$. So no Lean reduction checks these claims
yet. This file states what such a reduction must give as a named property
(`PortedTables.IncrementsChecked`), without proof.

It then joins the two checks. A false port exit is a false memory claim or a false increment
claim. The read batch prices the first and the port reduction the second. Run one after the
other, the two segments give one certificate. Its error at each challenge is that of the
segment that draws it.

## Main definitions

* `PortedTables.IncrementsChecked`: the port reduction's segment result for the increment
  claims. It is not proved.

## Main results

* `PortedTables.holds_checked`: the memory segment and the increment segment, run in order,
  check the whole port exit.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open scoped ENNReal
open Interactive Interaction PFunctor OracleComp Verifier.Transcript
open Router.Slots (Checked Errors)

namespace PortedTables

variable {O M N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}
  [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
  {readers providers : ℕ}

/-- **The port reduction checks the increment claims.** This is the result that a model of
`reduce.ports` with increment residuals must prove. It is not proved here: the modeled port
reduction has no residual.

How to read it: `reduction a` is the port reduction run after an earlier stage that returned
`a`. `carried a d` is what the earlier stages hand on as true. The property says this. If
`carried` holds and some increment claim is false, the reduction passes its checks with `post`
true only on a bad draw, priced by `err`. Including `carried` lets the reduction keep the
earlier stages' claims alive, as `PortExit.checked_carried` does for the router steps.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:107`
(`PortBatchInputs::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs:157` (`member_target`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:183` (`PortFamily::plan_write`) -/
def IncrementsChecked (tables : PortedTables O readers providers)
    (claims : PortedClaims providers) (data : O.Data)
    (reduction : A → Choreo .oracle (.base M) N Unit Unit B q) (carried : A → M.Data → Prop)
    (post : B → N.Data → Prop) (err : Errors q) : Prop :=
  ∀ a d, Checked (reduction a) d (carried a d ∧ tables.IncrementsHold claims data) post err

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
theorem holds_checked (link : host.CycleJoin stage) (tables : PortedTables O readers providers)
    (sent : link.Pre → PortedClaims providers) (reported : host.Joined → PortedClaims providers)
    (reported_after : ∀ u out (data : O.Data) tr,
      reported ((link.after u out).eval data tr).2.1 = sent u)
    (claims : PortedClaims providers) (data : O.Data)
    {s : Choreo .oracle (.base O) M Unit Unit A p}
    {reduction : A → Choreo .oracle (.base M) N Unit Unit B q}
    {checkedOut : A → M.Data → Prop} {post : B → N.Data → Prop} {readErr : Errors p}
    {portErr : Errors q}
    (memory : Checked s data (tables.MemoryHolds claims data) checkedOut readErr)
    (increments : tables.IncrementsChecked claims data reduction checkedOut post portErr) :
    Checked (s.bind reduction) data
      ((link.portedExit tables sent reported reported_after).Holds claims data) post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) readErr
        fun _ => portErr) := by
  refine Checked.bind (mid := fun a d => checkedOut a d ∧ tables.IncrementsHold claims data)
    ?_ increments
  by_cases hIncrements : tables.IncrementsHold claims data
  · exact memory.weaken (fun h => ⟨h, hIncrements⟩) fun _ _ h => h.1
  · exact Checked.impossible fun _ h => hIncrements h.2

end Join

end PortedTables

end BinaryJoltQed.Piop.Binary
