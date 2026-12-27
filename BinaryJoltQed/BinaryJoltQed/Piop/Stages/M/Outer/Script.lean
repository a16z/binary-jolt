import BinaryJoltQed.Piop.Stages.M.Outer.HostedRv64im
import BinaryJoltQed.Piop.Stages.ScopeBlock

/-!
# `spartan.outer` of RV64IM as one block

On RV64IM with a reserved M table the verifier runs `spartan.outer` in three parts
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:397-405` for the sparse
prologue, `stream.rs:415-421` for `γ`, `stream.rs:432` for the batch). This file writes them as
one block, one `run` line per stage in transcript order:

```
protocol
  input x
  run sparse ← fun _ => (ctx.sparsePrologue inputOf).script x
  run drawn ← fun _ => (ctx.auxDraw inputOf Carry).script sparse
  run u, oracles o ← fun _ => (ctx.outerHostedStage inputOf bitsOf bytecode routes).script
    (hostedOuterInputOf _ _ drawn)
  output u, oracles o
```

1. `sparse`: the verifier draws the challenges of the sparse prologue, for each reserved M block
   in opcode order the comparison draws, the decoder coefficients and the sign-extension draws;
   it checks nothing and outputs the front's claims `x` with the draws `c`.
2. `drawn`: the verifier draws the auxiliary coefficients `γ`, one per nonterminal level; it
   checks nothing and outputs the claims with `γ`.
3. `u`: the verifier draws the native point `τ` and runs the batch of the native member with the
   hosted members at the draws `c` and `γ`, which ends in the native claims, the sparse endpoint
   values and the auxiliary partials at the batch point.

## Main definitions

* `Rv64imContext.spartanOuterBlock`, `Rv64imContext.spartanOuterBlockTranscript`: the block and
  its transcript.

## Main statements

* `Rv64imContext.spartanOuterBlock_eq_bind`: the block is the three stage scripts bound in order.
* `Rv64imContext.eval_spartanOuterBlock`: the verifier's checks, as formulas.

## Implementation notes

The block is a script, not yet a certified stage, because the three stages' claims do not chain
as they stand. The claims `Carry` beside the draw of `γ` are a parameter. The input claim of the
hosted stage (`HostedOuterPre`) asks for the vanishing of the lane residual, which neither earlier
stage outputs; it depends on the data alone, so a certificate can carry it as a frame. The
prologue's claims that no member reads (`SparseUnhosted`) have no place in the hosted stage's
output (`HostedOuterOutput`): a certified block needs an `output` line that keeps them beside it,
since no check of the block tests them.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Integer.Records (Block)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped Interactive.Choreo.ProtocolNotation

namespace Rv64imContext

variable (ctx : Rv64imContext) (inputOf : Block → ctx.front.Split → DecoderInput)
  {admitted : Admitted} (bitsOf : ctx.front.extended.Data → BitTable admitted)
  (bytecode : Memory.Bytecode.NativeConfiguration admitted) (routes : Protocol.Routes.Context)
  (Carry : WithValue ctx.FrontOutput (SparseDraws (ctx.sparseSteps inputOf)) →
    ctx.front.extended.Data → Prop)

/-- **The messages and challenges of `spartan.outer` of RV64IM**: those of the sparse prologue,
of the draw of `γ` and of the hosted stage, then the `output` line. -/
abbrev spartanOuterBlockSpec : OracleProtocolSpec :=
  (ctx.sparsePrologue inputOf).spec.append fun _ =>
    (ctx.auxDraw inputOf Carry).spec.append fun _ =>
      (ctx.outerHostedStage inputOf bitsOf bytecode routes).specThenOutput

/-- **`spartan.outer` of RV64IM as a block**: the sparse prologue on the front's claims, the draw
of `γ` on its output, and the hosted stage on the input `hostedOuterInputOf` built from the
claims, the sparse draws and `γ`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:397-432` -/
def spartanOuterBlock :
    Choreo.OracleScript ctx.FrontOutput ctx.front.extended
      (HostedOuterOutput (ctx.sparseSteps inputOf) ctx.front.levels admitted) ctx.front.extended
      (ctx.spartanOuterBlockSpec inputOf bitsOf bytecode routes Carry) Unit Unit :=
  protocol
    input x
    run sparse ← fun _ => (ctx.sparsePrologue inputOf).script x
    run drawn ← fun _ => (ctx.auxDraw inputOf Carry).script sparse
    run u, oracles o ← fun _ => (ctx.outerHostedStage inputOf bitsOf bytecode routes).script
      (hostedOuterInputOf _ _ drawn)
    output u, oracles o

/-- **The block is its three `run` lines and the `output` line**, by definition. -/
theorem spartanOuterBlock_eq_bind (x : ctx.FrontOutput) :
    ctx.spartanOuterBlock inputOf bitsOf bytecode routes Carry x =
      ((ctx.sparsePrologue inputOf).script x).bind fun sparse =>
      ((ctx.auxDraw inputOf Carry).script sparse).bind fun drawn =>
      ((ctx.outerHostedStage inputOf bitsOf bytecode routes).script
        (hostedOuterInputOf _ _ drawn)).bind fun u => outputLine u :=
  rfl

/-- **The transcript of `spartan.outer` of RV64IM**: the sparse draws `c`, the auxiliary
coefficients `γ`, the native point `τ`, the batch's coefficients `β`, its rounds and its sent
values, in order. -/
def spartanOuterBlockTranscript (c : SparseDraws (ctx.sparseSteps inputOf))
    (γ : Fin ctx.front.levels.nonterminalCount → F128) (τ : Fin (6 + admitted.logT) → F128)
    (β : (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels ctx.frontAuxClaims
      Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).Member → F128)
    (rounds : OracleTranscript (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels
      ctx.frontAuxClaims Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).roundsSpec)
    (sent : (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels
      ctx.frontAuxClaims Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).SentOut) :
    OracleTranscript (ctx.spartanOuterBlockSpec inputOf bitsOf bytecode routes Carry) :=
  Generic.Transcript.append (ctx.sparsePrologue inputOf).spec
    (fun _ => (ctx.auxDraw inputOf Carry).spec.append fun _ =>
      (ctx.outerHostedStage inputOf bitsOf bytecode routes).specThenOutput)
    (sparsePrologueTranscript (ctx.sparseSteps inputOf) c) <|
    Generic.Transcript.append (ctx.auxDraw inputOf Carry).spec
      (fun _ => (ctx.outerHostedStage inputOf bitsOf bytecode routes).specThenOutput)
      (auxDrawTranscript _ _ _ _ γ) <|
      Generic.Transcript.append (ctx.outerHostedStage inputOf bitsOf bytecode routes).spec
        (fun _ => OracleProtocolSpec.done)
        (spartanOuterHostedTranscript (ctx.sparseSteps inputOf) ctx.front.levels
          ctx.frontAuxClaims Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes) τ β rounds
          sent) ⟨⟩

/-- **The verifier of `spartan.outer` of RV64IM, check by check.** On the front's claims `x`, the
sparse draws `c`, the auxiliary coefficients `γ`, the native point `τ` and the batch's
coefficients `β`, rounds and sent values, the two draws check nothing, and the verifier then
makes the checks of the hosted stage at `i = (x, c, γ)` (as in `eval_spartanOuterHosted`): the
round checks `gᵢ(0) + gᵢ(1) = targetᵢ` of the rounds decoded from the combined claim
`∑_m β_m v_m`, and the terminal check
`v' = s₀(r) · ∑_m β_m s_m(r₀) eq(τ, r₀) (az bz + cz)
  + s₁(r) · (∑_{m sparse} β_m s_m(r₁) t_m(r_s) + ∑_{m aux} β_m s_m(r₁) W̃_γ(r_a) P̃_m(r_a,low))`
at the batch point `r`, with `r₀`, `r₁`, `r_s`, `r_a` the coordinates that the native member, the
hosted members, the comparison and decoder members and the auxiliary member read. It outputs the
native claims, the sparse endpoints and the auxiliary point and partials at `r`, and keeps the
committed data. `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:397-432` -/
theorem eval_spartanOuterBlock (x : ctx.FrontOutput) (d : ctx.front.extended.Data)
    (c : SparseDraws (ctx.sparseSteps inputOf))
    (γ : Fin ctx.front.levels.nonterminalCount → F128) (τ : Fin (6 + admitted.logT) → F128)
    (β : (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels ctx.frontAuxClaims
      Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).Member → F128)
    (rounds : OracleTranscript (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels
      ctx.frontAuxClaims Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).roundsSpec)
    (sent : (spartanOuterHostedBatch (ctx.sparseSteps inputOf) ctx.front.levels
      ctx.frontAuxClaims Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes)).SentOut) :
    (ctx.spartanOuterBlock inputOf bitsOf bytecode routes Carry x).eval d
        (ctx.spartanOuterBlockTranscript inputOf bitsOf bytecode routes Carry c γ τ β rounds
          sent) =
      let steps := ctx.sparseSteps inputOf
      let levels := ctx.front.levels
      let i : HostedOuterInput steps levels := ⟨x, c, γ⟩
      let B := spartanOuterHostedBatch steps levels ctx.frontAuxClaims Prod.snd bitsOf
        bytecode.pub (rv64imRouteTensors routes)
      let G := hostedOuterGroup steps levels ctx.frontAuxClaims Prod.snd
      let y : WithValue SpartanOuterInput _ × _ := (⟨⟨⟩, τ⟩, i)
      let claim := B.combinedClaim y β
      let tr := B.decode claim rounds
      let r := B.point tr
      let r₀ := (MemberWindow.last _ (le_max_left (6 + admitted.logT) G.rounds)).point r
      let r₁ := (MemberWindow.last _ (le_max_right (6 + admitted.logT) G.rounds)).point r
      let rₛ := (MemberWindow.last _
        (le_max_left (sparseGroup steps).rounds (auxRounds levels))).point r₁
      let rₐ := (MemberWindow.last _
        (le_max_right (sparseGroup steps).rounds (auxRounds levels))).point r₁
      -- the native term: `eq(τ, r₀)` times the lane relation at the sent `az, bz, cz`
      let laneTerm := eq τ r₀ * (sent.1.az * sent.1.bz + sent.1.cz)
      -- the term of comparison or decoder member `m` at its sent endpoint values
      let sparseTerm := (sparseGroup steps).term ⟨x, c⟩ rₛ sent.2.1
      -- the term of auxiliary member `m`: `W̃_γ(r_a)` times its sent partial table at `r_a`
      let auxTerm := fun m =>
        mleAt rₐ (fun s => auxWeight levels (ctx.frontAuxClaims x) γ s.val) *
          mleAt (auxLow rₐ) (sent.2.2 m)
      let z := B.makeOutput y (B.points y r) β sent none
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
              ∑ m, β (.inl m) *
                (MemberWindow.full : MemberWindow (6 + admitted.logT)).idleScale r₀ * laneTerm +
            (MemberWindow.last _ (le_max_right _ G.rounds)).idleScale r *
              (∑ m, β (.inr (.inl m)) * (G.window (.inl m)).idleScale r₁ * sparseTerm m +
                ∑ m, β (.inr (.inr m)) * (G.window (.inr m)).idleScale r₁ * auxTerm m))⟩],
        { lane := z.1, sparseEndpoints := z.2.1, auxEndpoint := z.2.2 }, d) := by
  have aux : ((ctx.auxDraw inputOf Carry).script ⟨x, c⟩).eval d (auxDrawTranscript _ _ _ _ γ) =
      ([], ⟨⟨x, c⟩, γ⟩, d) :=
    eval_auxDraw _ _ _ _ _ d γ
  have hosted := eval_output_of (s := ctx.outerHostedStage inputOf bitsOf bytecode routes)
    (x := hostedOuterInputOf _ _ (⟨⟨x, c⟩, γ⟩ : WithValue (WithValue ctx.FrontOutput
      (SparseDraws (ctx.sparseSteps inputOf))) (Fin ctx.front.levels.nonterminalCount → F128)))
    (eval_spartanOuterHosted (ctx.sparseSteps inputOf) ctx.front.levels ctx.frontAuxClaims
      Prod.snd bitsOf bytecode.pub (rv64imRouteTensors routes) ⟨x, c, γ⟩ d τ β rounds sent)
  have drawn := eval_run_of (k := fun drawn =>
    ((ctx.outerHostedStage inputOf bitsOf bytecode routes).script
      (hostedOuterInputOf _ _ drawn)).bind fun u => outputLine u) aux hosted
  have sparse := eval_run_of (k := fun sparse =>
    ((ctx.auxDraw inputOf Carry).script sparse).bind fun drawn =>
    ((ctx.outerHostedStage inputOf bitsOf bytecode routes).script
      (hostedOuterInputOf _ _ drawn)).bind fun u => outputLine u)
    (eval_sparsePrologue (ctx.sparseSteps inputOf) x d c) drawn
  rw [spartanOuterBlock_eq_bind]
  exact sparse.trans rfl

end Rv64imContext

end BinaryJoltQed.Piop.Stages
