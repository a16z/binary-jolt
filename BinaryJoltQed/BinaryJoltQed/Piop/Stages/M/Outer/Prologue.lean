import BinaryJoltQed.Piop.Stages.HostedBatch
import BinaryJoltQed.Piop.Stages.SheetFoldCert

/-!
# One draw of the prologue of `spartan.outer`

Before the batch of `spartan.outer` on RV64IM the verifier draws the challenges of the sparse
checks, block by block in opcode order (comparison, decoder, sign extension), then the auxiliary
coefficients `γ` (`crates/binary-jolt-verifier/src/bitz/sparse.rs:703-823`, `draw_in`, and
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-425`). The draws are, per
block, `τ, ξ, α, β` for a comparison (division and remainder), `c_Q, c_G` for a decoder (`REM`,
`REMW`) and `τ, ξ` for a sign extension (W words), then `γ`, one coefficient per nonterminal level
of the exponent schedule. The prover sends nothing in the prologue; Rust reads one grinding nonce
before it (`stream.rs:397-400`), which the stages do not model. Each draw is a one-draw stage that
turns a claim `Before` about the committed data into a claim `After` at the drawn challenge,
beside claims that it does not touch: the verifier checks nothing, and soundness asks that a false
`Before` give a true `After` only at few challenges.

A `DrawStep` is such a draw, given for every type of carried claims, with its certificate and its
error, and with the hosted group of the outer batch that reads its challenge (no member for a
sign extension, whose claim is a zero claim on the destination bits that no member hosts).

## Main definitions

* `DrawStep`: one draw of the prologue and the hosted group that reads it.

## Main statements

* `DrawStep.group_pre`: the claim after the draw gives the group's input claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open scoped ENNReal

/-- **One draw of the prologue of `spartan.outer`.** The verifier draws a challenge of type
`Challenge` and checks nothing; the prover sends nothing. For every type `S` of claims, read as
claims `f s : X` beside other claims `Carry`, the stage is certified from `Before (f s) ∧ Carry s`
to `After (f s) c ∧ Carry s` with error `loss`. The group is the hosted group of the outer batch
that reads the claims and the challenge; the claim after the draw gives its input claim. -/
structure DrawStep (O : OracleBundle) (X : Type) where
  /-- The type of the challenge that the verifier draws. -/
  Challenge : Type
  /-- The value of the step's slot before its draw. No claim reads it: the claims before the
  draw do not mention the challenge. -/
  initial : Challenge
  /-- The claim before the draw. -/
  Before : X → O.Data → Prop
  /-- The claim at the drawn challenge. -/
  After : X → Challenge → O.Data → Prop
  /-- The error of the draw. -/
  loss : ℝ≥0∞
  /-- The draw over claims `S`, read through `f`, beside the claims `Carry`. -/
  stage : ∀ {S : Type}, (S → X) → (S → O.Data → Prop) → Stage O S (WithValue S Challenge)
  /-- The input claims of the draw. -/
  pre : ∀ {S : Type} (f : S → X) (Carry : S → O.Data → Prop) s d,
    (stage f Carry).Pre s d ↔ Before (f s) d ∧ Carry s d
  /-- The output claims of the draw. -/
  post : ∀ {S : Type} (f : S → X) (Carry : S → O.Data → Prop) y d,
    (stage f Carry).Post y d ↔ After (f y.claims) y.value d ∧ Carry y.claims d
  /-- The draw is certified. -/
  cert : ∀ {S : Type} (f : S → X) (Carry : S → O.Data → Prop), (stage f Carry).Cert
  /-- The error of the draw is `loss`. -/
  errBound : ∀ {S : Type} (f : S → X) (Carry : S → O.Data → Prop),
    (stage f Carry).errBound = loss
  /-- The output claims of the hosted group. -/
  Out : Type
  /-- The hosted group that reads the claims and the challenge. -/
  group : HostedGroup O (X × Challenge) Out
  /-- The group satisfies its member facts. -/
  facts : group.MemberFacts
  /-- The group defers no member. -/
  undeferred : group.deferred = none
  /-- The part of the claim after the draw that no hosted member reads: `True` when the group
  reads the whole claim, the claim itself when no member hosts it. -/
  Unhosted : X → Challenge → O.Data → Prop
  /-- The claim after the draw is the group's input claim beside its unhosted part. -/
  after_iff : ∀ x c d, After x c d ↔ group.Pre (x, c) d ∧ Unhosted x c d

/-- The claim after the draw gives the group's input claim. -/
theorem DrawStep.group_pre {O : OracleBundle} {X : Type} (s : DrawStep O X) (x : X)
    (c : s.Challenge) (d : O.Data) (h : s.After x c d) : s.group.Pre (x, c) d :=
  ((s.after_iff x c d).mp h).1

end BinaryJoltQed.Piop.Stages
