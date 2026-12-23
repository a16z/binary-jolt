import BinaryJoltQed.Piop.Keccak.ArkLib.Reduction

/-!
# The ArkLib Keccak GKR verifier against `verifyReduction`

Two verifiers of the Keccak GKR exist in this library. `verifyReduction` is a plain function of
the messages and challenges; the Keccak link reads its openings (`NativeTail.ofReduction`). The
oracle reduction `keccakGkr` is a script; its soundness theorems are about its oracle verifier.
The link may use the soundness of `keccakGkr` only if both verifiers accept the same transcripts
with the same openings. This module states that agreement as a named proposition.

## What the proof needs

The proposition is not proved here. `AcceptedOutput.lean` and `LayerAgreement.lean` prove two of
its parts.

1. Done: the decoder and encoder through `FreeM.append` and `Choreo.repeatProtocolSpec`
   (`loopRounds_loopTranscript`), and the sum-check rounds as `foldRounds`
   (`acceptedOutput_sumcheckRounds`).
2. Done: one layer of the script accepts as `verifyLayer` (`acceptedOutput_keccakLayerWith`).
3. Open: the tail accepts as `verifyTail`. This module states it as `KeccakTailMatches`.
4. Open: the head draw, the committed scalar as `valuesProtocolSpec`, the layer loop through
   `acceptedOutput_repeatUp`, and the final match with `acceptedOutput_eq_some_iff`.

One difference bounds the statement: the script draws each product point `s` from
`params.productPoints`, and `verifyReduction` takes any field element. So the agreement holds on
the challenges whose product points lie in `params.productPoints`.

## Main definitions

* `AcceptsAlike`: one transcript of the script and one run of `verifyReduction` accept the same
  openings.
* `KeccakGkrVerifierMatches`: every transcript has a run that accepts alike, and back.
* `TailAcceptsAlike`, `KeccakTailMatches`: the same two notions for the tail alone.

## Main statements

* `exists_reduction_of_eval`: under the agreement, an accepting transcript of the script gives an
  accepting run of `verifyReduction` with the same openings.
-/

namespace BinaryJoltQed.Piop.Keccak

open Interactive Interaction Choreo

variable {F : Type} [Field F] [DecidableEq F] (params : Params F) {shape : Shape}

/-- **The product points of a run lie in the script's challenge set.** Every layer's product
point `s` is in `params.productPoints`. The script draws `s` only from that set.
`crates/binary-jolt-keccak-gkr/src/transcript.rs:37`, `product_point` -/
def ProductPointsDrawn (challenges : ReductionChallenges shape F) : Prop :=
  ∀ k, (challenges.2.1 k).1 ∈ params.productPoints

/-- **A transcript of the script and a run of `verifyReduction` accept alike.** For every
openings `claims`, the script accepts transcript `tr` with output `claims` exactly when
`verifyReduction` returns `claims` on `messages` and `challenges`.

Read the left side as the script's acceptance: every check of `Choreo.eval` holds, and its output
statement is `claims`. `Choreo.oracleVerifier_verifyWith_eq_some_iff` turns it into acceptance
by the oracle verifier of `keccakGkr`. The tables `tables` are the input oracle data. The
verifier never queries them, so they change nothing.
`crates/binary-jolt-keccak-gkr/src/verify.rs:241`, `verify` -/
def AcceptsAlike (output : OutputClaim shape F) (tables : KeccakTables)
    (tr : OracleTranscript (keccakGkrProtocolSpec params shape))
    (messages : ReductionMessages shape F params.rmfe.productBits)
    (challenges : ReductionChallenges shape F) : Prop :=
  ∀ claims : Claims shape F,
    ((∀ chk ∈ ((keccakGkr params shape output).eval tables tr).1, chk.holds = true) ∧
        ((keccakGkr params shape output).eval tables tr).2.1 = claims) ↔
      verifyReduction params output messages challenges = some claims

/-- **The ArkLib verifier of the Keccak GKR is `verifyReduction`.** For every output claim and
tables, two directions hold. Every transcript of `keccakGkr` has messages and challenges, with
product points in `params.productPoints`, on which `verifyReduction` accepts alike. Every
messages and challenges with such product points have a transcript that accepts alike.

The product point premise is there because the script draws `s` from `params.productPoints` only.
The module docstring lists what a proof needs.
`crates/binary-jolt-keccak-gkr/src/verify.rs:241`, `verify` -/
def KeccakGkrVerifierMatches (shape : Shape) : Prop :=
  ∀ (output : OutputClaim shape F) (tables : KeccakTables),
    (∀ tr : OracleTranscript (keccakGkrProtocolSpec params shape),
      ∃ (messages : ReductionMessages shape F params.rmfe.productBits)
        (challenges : ReductionChallenges shape F),
        ProductPointsDrawn params challenges ∧
          AcceptsAlike params output tables tr messages challenges) ∧
    (∀ (messages : ReductionMessages shape F params.rmfe.productBits)
        (challenges : ReductionChallenges shape F),
      ProductPointsDrawn params challenges →
        ∃ tr : OracleTranscript (keccakGkrProtocolSpec params shape),
          AcceptsAlike params output tables tr messages challenges)

/-- **A tail transcript and a run of `verifyTail` accept alike.** For every openings `claims`,
the tail script accepts transcript `tr` with output `claims` exactly when `verifyTail` returns
`claims` on `messages` and `challenges`.

Read it as `AcceptsAlike` for the tail alone. The tail starts from the layer state `state`, after
the head challenges `head` and the committed scalar `committed`.
`crates/binary-jolt-keccak-gkr/src/verify.rs:484`, `verify_tail_inner` -/
def TailAcceptsAlike (output : OutputClaim shape F) (head : HeadChallenges shape F)
    (committed : F) (state : LayerState shape F) (tables : KeccakTables)
    (tr : OracleTranscript (tailProtocolSpec shape F)) (messages : TailMessages shape F)
    (challenges : TailChallenges shape F) : Prop :=
  ∀ claims : Claims shape F,
    ((∀ chk ∈ ((keccakTail params output head committed state).eval tables tr).1,
        chk.holds = true) ∧
        ((keccakTail params output head committed state).eval tables tr).2.1 = claims) ↔
      verifyTail params output head committed state.claim messages challenges = some claims

/-- **The tail of the script is `verifyTail`.** Every tail transcript has messages and
challenges that accept alike. Every messages and challenges have a tail transcript that accepts
alike. This is the open part of `KeccakGkrVerifierMatches` that concerns the tail.

No premise restricts the challenges: the tail draws every challenge from the whole field.
`crates/binary-jolt-keccak-gkr/src/verify.rs:484`, `verify_tail_inner` -/
def KeccakTailMatches (shape : Shape) : Prop :=
  ∀ (output : OutputClaim shape F) (head : HeadChallenges shape F) (committed : F)
    (state : LayerState shape F) (tables : KeccakTables),
    (∀ tr : OracleTranscript (tailProtocolSpec shape F),
      ∃ (messages : TailMessages shape F) (challenges : TailChallenges shape F),
        TailAcceptsAlike params output head committed state tables tr messages challenges) ∧
    (∀ (messages : TailMessages shape F) (challenges : TailChallenges shape F),
      ∃ tr : OracleTranscript (tailProtocolSpec shape F),
        TailAcceptsAlike params output head committed state tables tr messages challenges)

/-- **An accepting transcript of the script gives an accepting run of `verifyReduction`.** Under
`KeccakGkrVerifierMatches`, suppose the script accepts transcript `tr` with openings `claims`.
Then some messages and challenges make `verifyReduction` return the same `claims`. So
`NativeTail.ofReduction` applies to that run. -/
theorem exists_reduction_of_eval (agree : KeccakGkrVerifierMatches params shape)
    (output : OutputClaim shape F) (tables : KeccakTables)
    (tr : OracleTranscript (keccakGkrProtocolSpec params shape)) (claims : Claims shape F)
    (checks : ∀ chk ∈ ((keccakGkr params shape output).eval tables tr).1, chk.holds = true)
    (out : ((keccakGkr params shape output).eval tables tr).2.1 = claims) :
    ∃ (messages : ReductionMessages shape F params.rmfe.productBits)
      (challenges : ReductionChallenges shape F),
      ProductPointsDrawn params challenges ∧
        verifyReduction params output messages challenges = some claims := by
  obtain ⟨messages, challenges, drawn, alike⟩ := (agree output tables).1 tr
  exact ⟨messages, challenges, drawn, (alike claims).1 ⟨checks, out⟩⟩

end BinaryJoltQed.Piop.Keccak
