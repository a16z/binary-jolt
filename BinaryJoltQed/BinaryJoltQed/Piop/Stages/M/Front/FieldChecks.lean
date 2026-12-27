import BinaryJoltQed.Piop.Integer.Proofs.ModularRounds

/-!
# The checks of the PIOP over `𝔽_q`, as formulas

The prime-field prefix of the integer front chooses the prime `q` and runs the PIOP over `𝔽_q`
(`Integer.bitzFront`): a Sum-check over the record slots, the claim words, a Sum-check over the
bits and the value word. This file states every check that the verifier makes on a transcript
of the prefix as a formula in the prover's words and the verifier's draws.

Write `τ`, `η` for the record point and equation weights of the joint draw, `ρ` for the record
round challenges, `v_{e,side}` for the claim words, `λ` for the claim weights, `r` for the bit
round challenges and `u` for the value word, each decoded modulo `q`. The verifier

1. checks that the two words `q₁`, `q₂` of each record round are canonical, and folds the claim
   `c ↦ c - τ_j (q₁ + q₂) + q₁ ρ_j + q₂ ρ_j²` from `0` (`recordClaim`);
2. checks that the claim words are canonical, and the outer check
   `c = ∑ e, η_e (v_{e,left} v_{e,right} - v_{e,output})`;
3. checks that the two words `c₀`, `c₂` of each bit round are canonical, and folds the claim
   `c ↦ c₀ + (c - 2 c₀ - c₂) r_j + c₂ r_j²` from the batched claim (`bitClaim`);
4. checks that `u` is canonical, and the inner check `c' = W̃(r) · u`.

## Main definitions

* `Integer.PrimeSource.choose`: the checks and the prime of the prime choice.
* `Integer.FrontMessages.recordClaim`, `Integer.FrontMessages.bitClaim`: the claims at the end of
  the two Sum-checks.

## Main statements

* `Integer.eval_modularFront`: the verifier's checks of the PIOP over `𝔽_q`, as formulas.
* `Integer.eval_bitzFront`: the same after the prime choice.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction
open Choreo (VerifierCheck)

/-- **The prime choice on the raw draws `raw`**: its checks and the prime `q` it outputs. A
fixed prime makes no check; a sampled prime checks that Rust's sampler returns a prime on the raw
draws, and is that prime. `crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def PrimeSource.choose : PrimeSource → RawDraws → List VerifierCheck × ℕ
  | .fixed prime .., _ => ([], prime)
  | .sampled interval work, raw =>
    ([⟨"prime sampled", (drawPrime interval work raw).toOption.isSome⟩],
      sampledPrime interval work raw)

variable {system : IntegerSystem} (prime : ℕ) (messages : FrontMessages system)
  (draws : FrontDraws system)

/-- **The claim at the end of the record Sum-check**: from `0`, round `j` with words `q₁`, `q₂`
and challenge `ρ_j` maps the claim `c` to `c - τ_j (q₁ + q₂) + q₁ ρ_j + q₂ ρ_j²`.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def FrontMessages.recordClaim : ZMod prime :=
  (List.finRange system.logRecords).foldl (fun claim j =>
    let a := decodeWordOrZero prime (messages.recordRounds j).1
    let b := decodeWordOrZero prime (messages.recordRounds j).2
    let ρ := decodeWide prime (draws.recordRounds j)
    claim - (initialRecordState system prime draws.joint).recordPoint j * (a + b) + a * ρ +
      b * ρ ^ 2) 0

/-- **The claim at the end of the bit Sum-check**: from the batched
claim `∑ e, ∑ side, λ_{3e+side} (v_{e,side} - const_{e,side}(ρ))`, round `j` with words `c₀`,
`c₂` and challenge `r_j` maps `c` to `c₀ + (c - 2 c₀ - c₂) r_j + c₂ r_j²`.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def FrontMessages.bitClaim : ZMod prime :=
  (List.finRange system.logBits).foldl (fun claim j =>
    let a := decodeWordOrZero prime (messages.bitRounds j).1
    let b := decodeWordOrZero prime (messages.bitRounds j).2
    let r := decodeWide prime (draws.bitRounds j)
    a + (claim - 2 * a - b) * r + b * r ^ 2)
    (batchedQueryClaim system (fun j => decodeWide prime (draws.recordRounds j))
      (fun f => decodeWide prime (draws.weights f))
      (fun e side => decodeWordOrZero prime (messages.claims e side)))

/-- **The verifier of the PIOP over `𝔽_q`, check by check.** On the committed bits and the
transcript of the prover's words `messages` and the verifier's draws `draws` modulo `q`, the
verifier checks, in order,

* that the two words of each record round are canonical
  (`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream`);
* that the claim words `v` are canonical, and the outer check: the claim `recordClaim` at the end
  of the record Sum-check is `∑ e, η_e (v_{e,left} v_{e,right} - v_{e,output})`;
* that the two words of each bit round are canonical;
* that the value word `u` is canonical, and the inner check: the claim `bitClaim` at the end of
  the bit Sum-check is `W̃(r) · u`, where `W̃` is the multilinear extension of the query weight
  at the record point `ρ` and the claim weights `λ`.

It outputs the bit query `(q, r, u)` and leaves the bits unchanged.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` (checks `OuterCheck`, `InnerCheck`) -/
theorem eval_modularFront (bits : (integerBitsOracle system).Data) :
    (modularFront system prime).eval bits (modularFrontTranscript system messages draws) =
      let η := (initialRecordState system prime draws.joint).equationWeight
      let ρ : Fin system.logRecords → ZMod prime := fun j =>
        decodeWide prime (draws.recordRounds j)
      let v := fun e side => decodeWordOrZero prime (messages.claims e side)
      let claimWeight := fun f => decodeWide prime (draws.weights f)
      let r : Fin system.logBits → ZMod prime := fun j => decodeWide prime (draws.bitRounds j)
      let u := decodeWordOrZero prime messages.value
      (List.ofFn (fun j => (⟨"canonical record round words",
          decide ((decodeWord prime (messages.recordRounds j).1).isSome ∧
            (decodeWord prime (messages.recordRounds j).2).isSome)⟩ : VerifierCheck)) ++
        ⟨"canonical claim words",
          decide (∀ e side, (decodeWord prime (messages.claims e side)).isSome)⟩ ::
        ⟨"outer check", decide (messages.recordClaim prime draws =
          ∑ e, η e * (v e .left * v e .right - v e .output))⟩ ::
        (List.ofFn (fun j => (⟨"canonical bit round words",
          decide ((decodeWord prime (messages.bitRounds j).1).isSome ∧
            (decodeWord prime (messages.bitRounds j).2).isSome)⟩ : VerifierCheck)) ++
        [⟨"canonical value word", decide (decodeWord prime messages.value).isSome⟩,
          ⟨"inner check", decide (messages.bitClaim prime draws =
            multilinearAt r (system.queryWeight prime ρ claimWeight) * u)⟩]),
        ⟨prime, r, u⟩, bits) := by
  dsimp only [modularFront, modularFrontOn, modularFrontTranscript]
  erw [Choreo.eval_bind, eval_drawJointOn]
  dsimp only
  erw [← recordStateAfter_zero prime messages draws,
    eval_repeatUp_along_one (B := integerBitsOracle system)
    (p := fun _ => outerRoundProtocolSpec) bits
    (recordStateAfter prime messages draws) _ (recordRound system prime) _
    (eval_recordRound_after prime messages draws bits)]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval, Choreo.eval_check, Choreo.eval_check, Choreo.eval]
  erw [← bitStateAfter_zero prime messages draws,
    eval_repeatUp_along_one (B := integerBitsOracle system)
    (p := fun _ => innerRoundProtocolSpec) bits
    (bitStateAfter prime messages draws) _ (bitRound system prime) _
    (eval_bitRound_after prime messages draws bits)]
  rfl

/-- **The verifier of the prime-field prefix, check by check.** The prime choice on the raw draws
`raw` makes its checks and fixes `q` (`PrimeSource.choose`); the verifier then makes the checks of
the PIOP over `𝔽_q` (`eval_modularFront`) modulo `q`.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem eval_bitzFront (source : PrimeSource) (raw : RawDraws)
    (bits : (integerBitsOracle system).Data) :
    (bitzFront system source ()).eval bits (bitzFrontTranscript system source raw messages draws) =
      let chosen := source.choose raw
      let modular := (modularFront system chosen.2).eval bits
        (modularFrontTranscript system messages draws)
      (chosen.1 ++ modular.1, modular.2) := by
  dsimp only [bitzFront, bitzFrontOn, bitzFrontTranscript]
  erw [Choreo.eval_bind]
  cases source <;> rfl

end BinaryJoltQed.Piop.Integer
