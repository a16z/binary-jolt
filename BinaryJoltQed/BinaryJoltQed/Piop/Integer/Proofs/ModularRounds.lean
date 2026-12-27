import BinaryJoltQed.Piop.Integer.Defs.Replay

/-!
# The rounds of the PIOP over `𝔽_q`, one at a time

The PIOP over `𝔽_q` runs two Sum-checks as loops of rounds (`Choreo.repeatUp`): the record
Sum-check and the bit Sum-check. Each round checks that its two words are canonical, draws a
challenge and folds the running claim. This file evaluates such loops round by round, without
assuming that any check passes, and writes out the verifier's state after the first `k` rounds of
each Sum-check.

## Main definitions

* `foldPrefix`: the running claim after the first `k` steps of a fold.
* `roundWordCheck`: the check that the two words of a round are canonical.
* `recordStateAfter`, `bitStateAfter`: the verifier's state after the first `k` record or bit
  rounds.

## Main statements

* `eval_repeatUp_along`: a loop whose rounds evaluate along given states makes the checks of
  every round, in order, then those of its tail.
* `eval_repeatUp_along_one`: the same when each round makes one check.
* `eval_recordRound_after`, `eval_bitRound_after`: one record or bit round moves the state from
  the first `k` rounds to the first `k + 1`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction
open Choreo (VerifierCheck)

/-- **A loop of `n` rounds, evaluated along given states.** If round `i` maps the state
`states i` to `states (i + 1)` on the transcript `trs i`, makes the checks `checks i` and keeps
the data, then the loop makes the checks of rounds `0, …, n - 1` in order, then runs its tail on
`states n`. No check is assumed to pass. -/
theorem eval_repeatUp_along {T : ℕ → Type} {B : OracleBundle} {O : Type}
    {p : ℕ → OracleProtocolSpec} {n : ℕ} (data : B.Data)
    (states : (k : ℕ) → k ≤ n → T k) (checks : Fin n → List VerifierCheck)
    (body : (i : Fin n) → Choreo.OracleScript (T i) B (T (i + 1)) B (p i))
    (trs : (i : Fin n) → OracleTranscript (p i))
    (step : ∀ i : Fin n, (body i (states i i.isLt.le)).eval data (trs i) =
      (checks i, states (i + 1) i.isLt, data))
    {q : OracleProtocolSpec} (tail : Choreo.OracleScript (T n) B O B q) (tr : OracleTranscript q) :
    (Choreo.repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit)
      (p := p) n body tail (states 0 (Nat.zero_le _))).eval data
        (repeatTranscript p n trs tr) =
      let result := (tail (states n le_rfl)).eval data tr
      ((List.ofFn checks).flatten ++ result.1, result.2) := by
  induction n generalizing q with
  | zero => rfl
  | succ n ih =>
    rw [Choreo.repeatUp_succ, repeatTranscript]
    erw [ih (fun k hk => states k (Nat.le_succ_of_le hk)) (fun i => checks i.castSucc)
        _ _ (fun i => step i.castSucc)]
    dsimp only
    erw [Choreo.eval_bind, step (Fin.last n)]
    rw [List.ofFn_succ' checks, List.concat_eq_append, List.flatten_append, List.flatten_cons,
      List.flatten_nil, List.append_nil, List.append_assoc]
    rfl

/-- **A loop of rounds with one check each**: `eval_repeatUp_along` when round `i` makes the
single check `checks i`. -/
theorem eval_repeatUp_along_one {T : ℕ → Type} {B : OracleBundle} {O : Type}
    {p : ℕ → OracleProtocolSpec} {n : ℕ} (data : B.Data)
    (states : (k : ℕ) → k ≤ n → T k) (checks : Fin n → VerifierCheck)
    (body : (i : Fin n) → Choreo.OracleScript (T i) B (T (i + 1)) B (p i))
    (trs : (i : Fin n) → OracleTranscript (p i))
    (step : ∀ i : Fin n, (body i (states i i.isLt.le)).eval data (trs i) =
      ([checks i], states (i + 1) i.isLt, data))
    {q : OracleProtocolSpec} (tail : Choreo.OracleScript (T n) B O B q) (tr : OracleTranscript q) :
    (Choreo.repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit)
      (p := p) n body tail (states 0 (Nat.zero_le _))).eval data
        (repeatTranscript p n trs tr) =
      let result := (tail (states n le_rfl)).eval data tr
      (List.ofFn checks ++ result.1, result.2) := by
  rw [eval_repeatUp_along data states (fun i => [checks i]) body trs step tail tr,
    List.ofFn_eq_map, List.ofFn_eq_map, ← List.flatMap_def, ← List.map_eq_flatMap]

/-- **The joint draw on its transcript**: with the supplied vector `joint` of wide draws, the
draw checks nothing and outputs the prime beside `joint`. A draw of length zero reads no move.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
theorem eval_drawJointOn (bundle : OracleBundle) (data : bundle.Data) (prime n : ℕ)
    (joint : Fin n → WideDraw) :
    (drawJointOn bundle n prime).eval data (jointTranscript n joint) =
      ([], (prime, joint), data) := by
  cases n with
  | zero =>
    rw [show joint = Fin.elim0 by funext i; exact Fin.elim0 i]
    rfl
  | succ => rfl

/-- **The running claim after the first `k` steps** of the fold of `step` over `0, …, n - 1`
from `initial`. At `k = n` it is the whole fold (`foldPrefix_full`). -/
def foldPrefix {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α)
    (k : ℕ) (hk : k ≤ n) : α :=
  (List.ofFn (Fin.castLE hk)).foldl step initial

/-- One more step of a fold prefix applies `step` at index `i` to the claim after `i` steps. -/
theorem foldPrefix_succ {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α)
    (i : Fin n) :
    foldPrefix initial step (i + 1) i.isLt = step (foldPrefix initial step i i.isLt.le) i := by
  unfold foldPrefix
  rw [List.ofFn_succ', List.concat_eq_append, List.foldl_append]
  rfl

/-- At full length the fold prefix is the fold over every index in order. -/
theorem foldPrefix_full {n : ℕ} {α : Type} (initial : α) (step : α → Fin n → α) :
    foldPrefix initial step n le_rfl = (List.finRange n).foldl step initial := by
  rw [← List.ofFn_id]
  rfl

/-- Appending the `i`-th challenge to the first `i` challenges gives the first `i + 1`. -/
theorem snoc_castLE_restrict {n : ℕ} {α : Type} (f : Fin n → α) (i : Fin n) :
    Fin.snoc (fun j : Fin i => f (j.castLE i.isLt.le)) (f i) =
      fun j : Fin (i + 1) => f (j.castLE i.isLt) :=
  Fin.snoc_init_self (α := fun _ => α) (fun j : Fin (i + 1) => f (j.castLE i.isLt))

section Rounds

variable {system : IntegerSystem} (prime : ℕ) (messages : FrontMessages system)
  (draws : FrontDraws system)

/-- **The check named `name` that both words of a round are canonical**, that is, that each
decodes to a residue modulo `q`.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def roundWordCheck (name : String) (words : Word × Word) : VerifierCheck :=
  ⟨name, decide ((decodeWord prime words.1).isSome ∧ (decodeWord prime words.2).isSome)⟩

/-- **The verifier's state after the first `k` record rounds**: the record point `τ` and the
equation weights `η` of the joint draw, the claim folded from `0` by
`c ↦ c - τ_j (q₁ + q₂) + q₁ ρ_j + q₂ ρ_j²` over the first `k` rounds, and the challenges
`ρ_0, …, ρ_{k-1}`. `crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def recordStateAfter (k : ℕ) (hk : k ≤ system.logRecords) : RecordRoundState system prime k :=
  let start := initialRecordState system prime draws.joint
  let step := fun claim (j : Fin system.logRecords) =>
    let a := decodeWordOrZero prime (messages.recordRounds j).1
    let b := decodeWordOrZero prime (messages.recordRounds j).2
    let ρ := decodeWide prime (draws.recordRounds j)
    claim - start.recordPoint j * (a + b) + a * ρ + b * ρ ^ 2
  ⟨start.recordPoint, start.equationWeight, foldPrefix 0 step k hk,
    fun j => decodeWide prime (draws.recordRounds (j.castLE hk))⟩

/-- **The verifier's state after the first `k` bit rounds**: the record point and claim weights
of the batched claim, the claim folded from the batched claim by
`c ↦ c₀ + (c - 2 c₀ - c₂) r_j + c₂ r_j²` over the first `k` rounds, and the challenges
`r_0, …, r_{k-1}`. `crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def bitStateAfter (k : ℕ) (hk : k ≤ system.logBits) : BitRoundState system prime k :=
  let start := initialBitState system (fun j => decodeWide prime (draws.recordRounds j))
    (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights
  let step := fun claim (j : Fin system.logBits) =>
    let a := decodeWordOrZero prime (messages.bitRounds j).1
    let b := decodeWordOrZero prime (messages.bitRounds j).2
    let r := decodeWide prime (draws.bitRounds j)
    a + (claim - 2 * a - b) * r + b * r ^ 2
  ⟨start.recordPoint, start.claimWeight, foldPrefix start.claim step k hk,
    fun j => decodeWide prime (draws.bitRounds (j.castLE hk))⟩

/-- **Record round `i`** checks that its two words are canonical and moves the verifier's state
from the first `i` record rounds to the first `i + 1`. -/
theorem eval_recordRound_after (bits : (integerBitsOracle system).Data)
    (i : Fin system.logRecords) :
    (recordRound system prime i (recordStateAfter prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.recordRounds i).1, (messages.recordRounds i).2, draws.recordRounds i, ⟨⟩⟩ =
      ([roundWordCheck prime "canonical record round words" (messages.recordRounds i)],
        recordStateAfter prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextRecordState system i (recordStateAfter prime messages draws i i.isLt.le)
      (messages.recordRounds i).1 (messages.recordRounds i).2 (draws.recordRounds i) =
      recordStateAfter prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextRecordState, recordStateAfter]
  rw [foldPrefix_succ, snoc_castLE_restrict (fun j => decodeWide prime (draws.recordRounds j)) i]

/-- **Bit round `i`** checks that its two words are canonical and moves the verifier's state
from the first `i` bit rounds to the first `i + 1`. -/
theorem eval_bitRound_after (bits : (integerBitsOracle system).Data) (i : Fin system.logBits) :
    (bitRound system prime i (bitStateAfter prime messages draws i i.isLt.le)).eval bits
      ⟨(messages.bitRounds i).1, (messages.bitRounds i).2, draws.bitRounds i, ⟨⟩⟩ =
      ([roundWordCheck prime "canonical bit round words" (messages.bitRounds i)],
        bitStateAfter prime messages draws (i + 1) i.isLt, bits) := by
  suffices nextBitState system i (bitStateAfter prime messages draws i i.isLt.le)
      (messages.bitRounds i).1 (messages.bitRounds i).2 (draws.bitRounds i) =
      bitStateAfter prime messages draws (i + 1) i.isLt by rw [← this]; rfl
  dsimp only [nextBitState, bitStateAfter]
  rw [foldPrefix_succ, snoc_castLE_restrict (fun j => decodeWide prime (draws.bitRounds j)) i]

/-- **The record state starts from the joint draw**: before any record round, the verifier's
state is the initial record state of the joint draw. -/
theorem recordStateAfter_zero :
    recordStateAfter prime messages draws 0 (Nat.zero_le _) =
      initialRecordState system prime draws.joint := by
  symm
  unfold initialRecordState recordStateAfter
  congr 1
  exact Subsingleton.elim _ _

/-- **The bit state starts from the batched claim**: before any bit round, the verifier's state
is the initial bit state at the record challenges of all record rounds. -/
theorem bitStateAfter_zero :
    bitStateAfter prime messages draws 0 (Nat.zero_le _) =
      initialBitState system (recordStateAfter prime messages draws _ le_rfl).challenges
        (fun e side => decodeWordOrZero prime (messages.claims e side)) draws.weights := by
  symm
  dsimp only [bitStateAfter, initialBitState]
  congr 1
  exact Subsingleton.elim _ _

end Rounds

end BinaryJoltQed.Piop.Integer
