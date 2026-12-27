import BinaryJoltQed.Piop.Stages.M.Chain
import BinaryJoltQed.Piop.Stages.M.Outer.Handoff

/-!
# The hosted steps of the reserved RV64IM verifier

With reserved M ranks, `spartan.outer` runs the sparse prologue before its batch: for each class
block of the M layout, one per reserved opcode, the comparison draw when the class compares, the
decoder draw for `REM` and `REMW`, the sign-extension draw when the class sign-extends, and then
the draw of the auxiliary coefficients
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:761-814`;
`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241` for the hosted members). These are
the steps `Rv64imContext.outerSteps` at the decoder pieces read from the front's split
(`Rv64imContext.decoderInput`); this file names them `Rv64imContext.hostedSteps` and proves that
the front's output claims ready the hosted stage at them.

**The front alone does not ready the hosted stage.** The hosted stage's input claims include the
vanishing lane residual of the whole trace, the comparison and sign-extension facts of the M
records, the membership and one-hot claims of the bridge, and the trace facts of the M checks. The
front's output claims say nothing about them: the front reads only the M records and the
auxiliary payload. A trace whose M records are honest and whose one non-M row breaks an RV64I
constraint satisfies the front's output claims and has a nonzero lane residual. These are facts
of an honest trace, which the stages test for soundness but which completeness must assume. They
enter the chain as completeness claims about the trace data (`Rv64imContext.HonestTrace`,
carried by `OStage.besideHonest`), and do not change the soundness claims.

The bridge also reads the front's endpoint values. That they are the front's native claims is a
fact of the map from the front's normalized claims to the registration's endpoints
(`Rv64imContext.FrontEndpointsAgree`). With it, the hosted stage's input claims give back every
output claim of the front except the advice claims and the earlier stages' carried claims, which
the hosted stage carries to the tail (`Rv64imContext.frontTailClaims`).

## Main definitions

* `OStage.besideHonest`: an oracle stage with a claim about the data added for completeness only.
* `Rv64imContext.hostedSteps`: the steps of the sparse prologue and the auxiliary draw.
* `Rv64imContext.ClassRecordsHonest`: the M records pass the comparisons and are sign-extended.
* `Rv64imContext.HostedTraceFacts`, `Rv64imContext.HonestTrace`: the facts of an honest trace
  that the hosted stage and the M checks need.
* `Rv64imContext.FrontEndpointsAgree`: the front's endpoint values are its native claims.
* `Rv64imContext.hostedTailClaims`: the hosted claims that registration does not test.

## Main statements

* `OStage.Cert.besideHonest`: a certified stage stays certified.
* `Rv64imContext.outerStep_before`: the front's output claims and the class facts give the claim
  before every hosted step.
* `Rv64imContext.hostedOuter_pre_of_front`: they give the hosted stage's input claims.
* `Rv64imContext.front_post_of_hostedOuter_pre`: the hosted stage's input claims give back the
  front's output claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Integer.Records (Block)
open Integer.Bridge (BridgeView PointerCertificateView)

section Honest

variable {O₁ O₂ : OracleBundle} {In Out : Type}

/-- **An oracle stage beside a completeness claim about its input data**: the stage `s`, with the
claim `Inv` of the input data added to its completeness input claims and the same claim of `keep`
of the output data added to its completeness output claims. The soundness claims are those of
`s`: `Inv` describes an honest prover's data and is not tested. -/
def OStage.besideHonest (s : OStage O₁ O₂ In Out) (Inv : O₁.Data → Prop) :
    OStage O₁ O₂ In Out where
  spec := s.spec
  script := s.script
  keep := s.keep
  Pre := s.Pre
  Post := s.Post
  CompletePre x d := s.CompletePre x d ∧ Inv d
  CompletePost y e := s.CompletePost y e ∧ Inv (s.keep e)
  err := s.err
  errBound := s.errBound
  cErrBound := s.cErrBound

/-- **A certified oracle stage stays certified beside a completeness claim**: every run extends
the input data, which `keep` recovers, so a true claim stays true. -/
theorem OStage.Cert.besideHonest {s : OStage O₁ O₂ In Out} (c : s.Cert)
    (Inv : O₁.Data → Prop) :
    (s.besideHonest Inv).Cert where
  keeps := c.keeps
  complete x d pre := (c.complete x d pre.1).mono le_rfl fun _ _ h =>
    ⟨h.1, h.2, h.1 ▸ pre.2⟩
  sound := c.sound
  bound := c.bound

end Honest

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The hosted steps of RV64IM**: the prologue's draws over the class blocks of the M layout,
with the decoder pieces read from the front's split, then the auxiliary draw.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:761-814`,
`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241` -/
abbrev hostedSteps :
    Fin (ctx.outerSteps ctx.decoderInput).length → DrawStep ctx.front.extended ctx.FrontOutput :=
  (ctx.outerSteps ctx.decoderInput).get

/-- **The M records pass the comparisons and are sign-extended**: for every class block, the
records pass the comparison of the class, when it has one, and the destination words are
sign-extended, when the class sign-extends. These are the claims before the comparison and
sign-extension draws (`crates/binary-jolt-verifier/src/bitz/sparse.rs:738-768` and
`crates/binary-jolt-verifier/src/bitz/sparse.rs:802-814`), which an honest trace satisfies. -/
def ClassRecordsHonest (e : ctx.front.extended.Data) : Prop :=
  ∀ block ∈ ctx.front.plan.layout.classBlocks,
    (∀ c (h : block.opcode.integerClass.comparison = some c),
      (⟨block.opcode, c, h, block.logCapacity, block.records,
        fun (d : ctx.front.extended.Data) _ i =>
          ctx.front.plan.recordsOf (ctx.front.witness d.1) block.opcode i⟩ :
        M.ComparisonBlock ctx.front.extended).Passes e) ∧
    (∀ s (h : block.opcode.integerClass.signExtension = some s),
      (⟨block.opcode, s, h, signBit_lt_of_signExtension _ h, block.logCapacity,
        fun _ => block.records, fun (d : ctx.front.extended.Data) _ i =>
          ctx.front.plan.recordsOf (ctx.front.witness d.1) block.opcode i⟩ :
        M.SignExtBlock ctx.front.extended).Extended e)

variable {ctx}

/-- **The claim before each step of a class block holds** on the front's true output and records
that pass the class facts: the comparison and sign-extension claims are the class facts, and the
decoder pieces hold by the decoder handoff (`decoderStep_before`). -/
theorem blockStep_before {y : ctx.FrontOutput} {e : ctx.front.extended.Data}
    (post : ctx.integerFront.Post y e) (honest : ctx.ClassRecordsHonest e) {block : Block}
    (hb : block ∈ ctx.front.plan.layout.classBlocks)
    {s : DrawStep ctx.front.extended ctx.FrontOutput}
    (hs : s ∈ ctx.blockSteps ctx.decoderInput block) : s.Before y e := by
  unfold blockSteps at hs
  rcases List.mem_append.mp hs with hs | hs
  · rcases List.mem_append.mp hs with hs | hs
    · split at hs
      · rename_i c h
        rw [List.mem_singleton] at hs
        subst hs
        exact (honest block hb).1 c h
      · exact absurd hs List.not_mem_nil
    · exact ctx.decoderStep_before (y := (y, e)) post hb hs
  · split at hs
    · rename_i bit h
      rw [List.mem_singleton] at hs
      subst hs
      exact (honest block hb).2 bit h
    · exact absurd hs List.not_mem_nil

/-- **The claim before every hosted step holds** on the front's true output and records that pass
the class facts; the auxiliary claims are among the front's output claims
(`auxClaimsHold_of_output`). -/
theorem outerStep_before {y : ctx.FrontOutput} {e : ctx.front.extended.Data}
    (post : ctx.integerFront.Post y e) (honest : ctx.ClassRecordsHonest e)
    {s : DrawStep ctx.front.extended ctx.FrontOutput} (hs : s ∈ ctx.outerSteps ctx.decoderInput) :
    s.Before y e := by
  unfold outerSteps at hs
  rcases List.mem_append.mp hs with hs | hs
  · obtain ⟨block, hb, hs⟩ := List.mem_flatMap.mp hs
    exact blockStep_before post honest hb hs
  · rw [List.mem_singleton] at hs
    subst hs
    exact ctx.auxClaimsHold_of_output post

/-- The claim before the hosted step `i` holds (`outerStep_before`). -/
theorem hostedStep_before {y : ctx.FrontOutput} {e : ctx.front.extended.Data}
    (post : ctx.integerFront.Post y e) (honest : ctx.ClassRecordsHonest e)
    (i : Fin (ctx.outerSteps ctx.decoderInput).length) : (ctx.hostedSteps i).Before y e :=
  outerStep_before post honest (List.get_mem _ i)

variable (ctx) (view : BridgeView ctx.front.extended) (certificate : PointerCertificateView view)
  (routes : Routes.Context)

/-- **The facts of an honest trace that the hosted stage and the M checks need**: the class facts
of the M records, the vanishing lane residual at the RV64IM rows and routes, the membership and
one-hot claims that the bridge reads, and the trace facts of the M checks. -/
structure HostedTraceFacts (e : ctx.front.extended.Data) : Prop where
  /-- The records pass the comparisons and are sign-extended. -/
  classes : ctx.ClassRecordsHonest e
  /-- The lane residual vanishes. -/
  residual : OuterResidualVanishes (view.trace e) view.bytecode.pub (rv64imRouteTensors routes)
  /-- The records are class members. -/
  membership : (M.RegisterView.ofBridge view).MembershipHolds e
  /-- Every chunk of the committed witness is one-hot. -/
  oneHot : ChunksOneHot view.admitted.widths (fieldTable (view.trace e))
  /-- The trace facts of the M checks. -/
  reserved : M.ReservedTraceFacts view certificate e

/-- **The trace data is honest**: every data after the front that extends `d` has the facts of an
honest trace. Completeness assumes it at the start of the chain; no stage reads it. When the
bridge reads only the trace and not the auxiliary payload, it is a claim about `d` alone. -/
def HonestTrace (d : ctx.Bundle.Data) : Prop :=
  ∀ e, ctx.integerFront.keep e = d → ctx.HostedTraceFacts view certificate routes e

variable {frontCount sparseCount : ℕ}
  (split : frontCount + sparseCount = view.registration.endpointCount)
  (endpointsOf : ctx.FrontOutput → Fin frontCount → F128)

/-- **The front's endpoint values are its native claims**: the endpoint values `endpointsOf y`
that registration reads in its first `frontCount` slots are true exactly when the front's native
claims on the record bits hold. This is unproved here; it is a fact of the map `endpointsOf`.
Rust registers the front's normalized native leaves first among the endpoints of the M coverage
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:351-358`). -/
def FrontEndpointsAgree : Prop :=
  ∀ y e,
    (∀ claim ∈ (ctx.front.claims y.2).normalized.native, claim.Holds (ctx.front.bits e.1)) ↔
      M.EndpointsHoldAt view (endpointsOf y) (M.frontIndex view split) e

/-- The slot of the auxiliary draw, the last of the hosted steps. -/
def auxStepIndex : Fin (ctx.outerSteps ctx.decoderInput).length :=
  ⟨(ctx.outerSteps ctx.decoderInput).length - 1, by
    unfold outerSteps
    simp only [List.length_append, List.length_singleton, Nat.add_sub_cancel, Nat.lt_add_one]⟩

/-- **The hosted claims of RV64IM that registration does not test**: the sparse members' advice
claims `sparseAdvice y` on the record bits, and the output claim of the auxiliary member. Rust
appends the sparse advice endpoints to the front's advice leaves, from which it builds the advice
tensor claims of `reduce.cycles`
(`crates/binary-jolt-verifier/src/bitz/leaves.rs:370`;
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`), and it hands the
auxiliary member's point and partials to the auxiliary opening (lines 447-456); neither is a
registered endpoint. -/
def hostedTailClaims
    (sparseAdvice : M.HostedOuterOutput view ctx.hostedSteps →
      List (Integer.LogicalClaim ctx.front.plan.system.logBits))
    (y : M.HostedOuterOutput view ctx.hostedSteps) (e : ctx.front.extended.Data) : Prop :=
  (∀ claim ∈ sparseAdvice y, claim.Holds (ctx.front.bits e.1)) ∧
    (ctx.hostedSteps ctx.auxStepIndex).group.Post (y.2.2.get ctx.auxStepIndex) e

/-- **The front's true output and an honest trace give the hosted stage's input claims**: the
claim before every hosted step, the vanishing lane residual, the bridge's carried claims and the
front's carried claims. Without the honest trace the front's output claims do not give them: the
lane residual reads trace rows that the front does not read. -/
theorem hostedOuter_pre_of_front (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    {y : ctx.FrontOutput} {e : ctx.front.extended.Data} (post : ctx.integerFront.Post y e)
    (facts : ctx.HostedTraceFacts view certificate routes e) :
    (hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors routes) ctx.hostedSteps
        (M.hostedOuterCarried view split endpointsOf (ctx.frontCarry view certificate))).Pre
      (prologueStart ctx.hostedSteps y) e :=
  (hostedOuterStage_pre _ _ _ ctx.hostedSteps _ y e).mpr
    ⟨hostedStep_before post facts.classes, facts.residual,
      ⟨(agree y e).mp post.2.2.1, facts.membership, facts.oneHot⟩,
      ⟨post.1, post.2.2.2.1⟩, facts.reserved⟩

/-- **The hosted stage's input claims give back the front's output claims**: the decoder pieces
of every class block before its decoder draw give the front's decoder claims
(`decoderHandoff_rv64im`), the endpoint values that registration reads give its native claims,
the auxiliary claims before the auxiliary draw are its auxiliary claims, and the carried claims
are the rest (`frontTailClaims`). -/
theorem front_post_of_hostedOuter_pre (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    {y : ctx.FrontOutput} {e : ctx.front.extended.Data}
    (pre : (hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors routes)
        ctx.hostedSteps
        (M.hostedOuterCarried view split endpointsOf (ctx.frontCarry view certificate))).Pre
      (prologueStart ctx.hostedSteps y) e) :
    ctx.integerFront.Post y e := by
  obtain ⟨before, -, ⟨endpoints, -, -⟩, ⟨carried, advice⟩, -⟩ :=
    (hostedOuterStage_pre _ _ _ ctx.hostedSteps _ y e).mp pre
  have step : ∀ s ∈ ctx.outerSteps ctx.decoderInput, s.Before y e := fun s hs => by
    obtain ⟨i, rfl⟩ := List.get_of_mem hs
    exact before i
  refine ⟨carried, (ctx.decoderHandoff_rv64im y.2 e).mpr fun b =>
      step (decoderStep (ctx.decoderClassBlock b) fun x => ctx.decoderInput b.1 x.2) ?_,
    (agree y e).mpr endpoints, advice,
    step _ (List.mem_append_right _ (List.mem_singleton_self _))⟩
  refine List.mem_append_left _ (List.mem_flatMap.mpr ⟨b.1, b.2.1, ?_⟩)
  unfold blockSteps blockDecoderSteps
  simp only [b.2.2, ↓reduceDIte]
  exact List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self _))

end Rv64imContext

end BinaryJoltQed.Piop.Stages
