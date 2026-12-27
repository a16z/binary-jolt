import BinaryJoltQed.Piop.Integer.Defs.Replay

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

/-- The claim after the first `k` steps of an indexed left fold. -/
private def foldUpTo {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α) (k : ℕ)
    (hk : k ≤ n) : α :=
  (List.ofFn (Fin.castLE hk)).foldl step initial

private theorem foldUpTo_succ {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α)
    (i : Fin n) :
    foldUpTo initial step (i + 1) i.isLt = step (foldUpTo initial step i i.isLt.le) i := by
  unfold foldUpTo
  rw [List.ofFn_succ', List.concat_eq_append, List.foldl_append]
  rfl

private theorem snoc_castLE {n : ℕ} {α : Type} (f : Fin n → α) (i : Fin n) :
    Fin.snoc (fun j : Fin i => f (j.castLE i.isLt.le)) (f i) =
      fun j : Fin (i + 1) => f (j.castLE i.isLt) :=
  Fin.snoc_init_self (α := fun _ => α) (fun j : Fin (i + 1) => f (j.castLE i.isLt))

/-- A loop with one check per round evaluates along the given states, then runs its tail. -/
private theorem eval_rounds {T : ℕ → Type} {B : OracleBundle} {O : Type}
    {p : OracleProtocolSpec} {n : ℕ} (data : B.Data)
    (states : (k : ℕ) → k ≤ n → T k) (checks : Fin n → VerifierCheck)
    (body : (i : Fin n) → Choreo.OracleScript (T i) B (T (i + 1)) B p)
    (trs : Fin n → OracleTranscript p)
    (step : ∀ i : Fin n, (body i (states i i.isLt.le)).eval data (trs i) =
      ([checks i], states (i + 1) i.isLt, data))
    {q : OracleProtocolSpec} (tail : Choreo.OracleScript (T n) B O B q) (tr : OracleTranscript q) :
    (Choreo.repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit)
      (p := fun _ => p) n body tail (states 0 (Nat.zero_le _))).eval data
        (repeatTranscript (fun _ => p) n trs tr) =
      let result := (tail (states n le_rfl)).eval data tr
      (List.ofFn checks ++ result.1, result.2) := by
  induction n generalizing q with
  | zero => rfl
  | succ n ih =>
    rw [Choreo.repeatUp_succ, repeatTranscript]
    erw [ih (fun k hk => states k (Nat.le_succ_of_le hk)) (fun i => checks i.castSucc)
        _ _ (fun i => step i.castSucc)]
    dsimp only
    erw [Choreo.eval_bind, step (Fin.last n)]
    rw [List.ofFn_succ' checks, List.concat_eq_append, List.append_assoc]
    rfl

private theorem eval_drawJoint (data : (integerBitsOracle system).Data) (n : ℕ)
    (joint : Fin n → WideDraw) :
    (drawJointOn (integerBitsOracle system) n prime).eval data (jointTranscript n joint) =
      ([], (prime, joint), data) := by
  cases n with
  | zero =>
    rw [show joint = Fin.elim0 by funext i; exact Fin.elim0 i]
    rfl
  | succ => rfl

/-- The verifier's record state after the first `k` record rounds. -/
private def recordStateUpTo (k : ℕ) (hk : k ≤ system.logRecords) :
    RecordRoundState system prime k :=
  let start := initialRecordState system prime draws.joint
  let step := fun claim (j : Fin system.logRecords) =>
    let a := decodeWordOrZero prime (messages.recordRounds j).1
    let b := decodeWordOrZero prime (messages.recordRounds j).2
    let ρ := decodeWide prime (draws.recordRounds j)
    claim - start.recordPoint j * (a + b) + a * ρ + b * ρ ^ 2
  ⟨start.recordPoint, start.equationWeight, foldUpTo 0 step k hk,
    fun j => decodeWide prime (draws.recordRounds (j.castLE hk))⟩

/-- The verifier's bit state after the first `k` bit rounds. -/
private def bitStateUpTo (k : ℕ) (hk : k ≤ system.logBits) : BitRoundState system prime k :=
  let start := initialBitState system (fun j => decodeWide prime (draws.recordRounds j))
    (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights
  let step := fun claim (j : Fin system.logBits) =>
    let a := decodeWordOrZero prime (messages.bitRounds j).1
    let b := decodeWordOrZero prime (messages.bitRounds j).2
    let r := decodeWide prime (draws.bitRounds j)
    a + (claim - 2 * a - b) * r + b * r ^ 2
  ⟨start.recordPoint, start.claimWeight, foldUpTo start.claim step k hk,
    fun j => decodeWide prime (draws.bitRounds (j.castLE hk))⟩

private theorem recordRound_step (bits : (integerBitsOracle system).Data)
    (i : Fin system.logRecords) :
    (recordRound system prime i (recordStateUpTo prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.recordRounds i).1, (messages.recordRounds i).2, draws.recordRounds i, ⟨⟩⟩ =
      ([⟨"canonical record round words",
          decide ((decodeWord prime (messages.recordRounds i).1).isSome ∧
            (decodeWord prime (messages.recordRounds i).2).isSome)⟩],
        recordStateUpTo prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextRecordState system i (recordStateUpTo prime messages draws i i.isLt.le)
      (messages.recordRounds i).1 (messages.recordRounds i).2 (draws.recordRounds i) =
      recordStateUpTo prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextRecordState, recordStateUpTo]
  rw [foldUpTo_succ, snoc_castLE (fun j => decodeWide prime (draws.recordRounds j)) i]

private theorem bitRound_step (bits : (integerBitsOracle system).Data) (i : Fin system.logBits) :
    (bitRound system prime i (bitStateUpTo prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.bitRounds i).1, (messages.bitRounds i).2, draws.bitRounds i, ⟨⟩⟩ =
      ([⟨"canonical bit round words",
          decide ((decodeWord prime (messages.bitRounds i).1).isSome ∧
            (decodeWord prime (messages.bitRounds i).2).isSome)⟩],
        bitStateUpTo prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextBitState system i (bitStateUpTo prime messages draws i i.isLt.le)
      (messages.bitRounds i).1 (messages.bitRounds i).2 (draws.bitRounds i) =
      bitStateUpTo prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextBitState, bitStateUpTo]
  rw [foldUpTo_succ, snoc_castLE (fun j => decodeWide prime (draws.bitRounds j)) i]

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
  have recordStart : initialRecordState system prime draws.joint =
      recordStateUpTo prime messages draws 0 (Nat.zero_le _) := by
    unfold initialRecordState recordStateUpTo
    congr 1
    exact Subsingleton.elim _ _
  have bitStart : initialBitState system
      (recordStateUpTo prime messages draws _ le_rfl).challenges
      (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights =
      bitStateUpTo prime messages draws 0 (Nat.zero_le _) := by
    dsimp only [bitStateUpTo, initialBitState]
    congr 1
    exact Subsingleton.elim _ _
  dsimp only [modularFront, modularFrontOn, modularFrontTranscript]
  erw [Choreo.eval_bind, eval_drawJoint]
  dsimp only
  erw [recordStart, eval_rounds (B := integerBitsOracle system) bits
    (recordStateUpTo prime messages draws) _ (recordRound system prime) _
    (recordRound_step prime messages draws bits)]
  dsimp only [Choreo.withInputOracles]
  erw [Choreo.eval, Choreo.eval_check, Choreo.eval_check, Choreo.eval]
  erw [bitStart, eval_rounds (B := integerBitsOracle system) bits
    (bitStateUpTo prime messages draws) _ (bitRound system prime) _
    (bitRound_step prime messages draws bits)]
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
