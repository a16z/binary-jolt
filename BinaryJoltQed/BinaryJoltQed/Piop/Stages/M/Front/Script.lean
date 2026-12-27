import BinaryJoltQed.Piop.Stages.M.Front.Cert
import BinaryJoltQed.Piop.Stages.M.Front.FieldChecks
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Argument

/-!
# What the verifier computes in the RV64IM integer front

The integer front is three oracle stages in transcript order: the prime-field prefix, the
auxiliary commitment and the exponent checks (`M/Front/Cert.lean`). This file states what the
verifier of each stage computes on a transcript, and that the three together are the live front
of the integer development.

* The prefix (`eval_primeFieldPrefix`) runs the prime choice and the PIOP over `𝔽_q` on the
  record bits of the committed data, returns their checks, keeps the carried claims beside the
  pending query `(q, r, u)`, and leaves the data unchanged.
* The commitment (`eval_auxCommit`) checks nothing, passes the claims on unchanged, and puts the
  committed payload beside the data.
* The exponent checks (`eval_exponentChecks`) check that `q > 0`, then run the exponent forest and
  the leaf split on the record bits and the payload, and return the split beside the carried
  claims.

## Main definitions

* `Rv64imContext.integerFrontTranscript`: the transcript of the front from those of its lines.

## Main statements

* `Rv64imContext.integerFront_script`: the front's script is `IntegerStage.bitzFront`.
* `eval_ostage_run_of`: one `run` line of an oracle stage, when its checks and output are
  already written out.
* `Rv64imContext.eval_integerFront`: the verifier's checks of the whole front, line by line, on
  the transcript `integerFrontTranscript`.
* `Rv64imContext.eval_primeFieldPrefix`, `Rv64imContext.eval_auxCommit`,
  `Rv64imContext.eval_exponentChecks`: the verifier of each stage on a transcript.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O₁ O₂ N : OracleBundle} {In Out B : Type} {q : OracleProtocolSpec} in
/-- **A `run` line of an oracle stage that evaluates to `(c, y, e)`, followed by a rest that
evaluates to `(c', z)` at `y` on the data `e`**: the checks `c ++ c'` and the rest's output and
data. This is `eval_ostage_bind` with both evaluations written out, so that the checks of a block
are proved by nesting one step per `run` line. -/
theorem eval_ostage_run_of {s : OStage O₁ O₂ In Out}
    {k : Out → Choreo .oracle (.base O₂) N Unit Unit B q} {x : In} {d : O₁.Data}
    {tr₁ : OracleTranscript s.spec} {tr : OracleTranscript q} {c c'} {y : Out} {e : O₂.Data} {z}
    (h : (s.script x).eval d tr₁ = (c, y, e)) (hk : (k y).eval e tr = (c', z)) :
    ((s.script x).bind k).eval d (Generic.Transcript.append _ (fun _ => _) tr₁ tr) =
      (c ++ c', z) := by
  rw [eval_ostage_bind, h]
  dsimp only
  rw [hk]

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The front's script is the live front of the integer development**,
`IntegerStage.bitzFront` at the planner's prime source: the prime choice and the PIOP over
`𝔽_q`, the auxiliary commitment, then the exponent checks.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem integerFront_script :
    ctx.integerFront.script = ctx.front.bitzFront ctx.source :=
  rfl

/-- **The verifier of the prime-field prefix.** On the trace data `d` and a transcript `tr`, the
prefix runs the prime choice and the PIOP over `𝔽_q` (`Integer.bitzFront`) on the record
bits of `d`, with their checks, and outputs the carried claims `x` beside the pending query
`(q, r, u)` that the PIOP returns. The committed data does not change.
`crates/binary-jolt-verifier/src/bitz/front.rs:379`, `front.rs:437` -/
theorem eval_primeFieldPrefix (x : ctx.front.Stage) (d : ctx.Bundle.Data)
    (tr : OracleTranscript ctx.primeFieldPrefix.spec) :
    (ctx.primeFieldPrefix.script x).eval d tr =
      let piop := (bitzFront ctx.front.plan.system ctx.source ()).eval (ctx.front.bits d) tr
      (piop.1, (x, piop.2.1), d) :=
  (StageProof.prefix_eval ctx.front d ctx.source x tr).1

/-- **The verifier of the auxiliary commitment.** On the trace data `d` and the committed payload
`payload`, the verifier checks nothing, passes the claims `x` on unchanged, and outputs `d` beside
`payload`. `crates/binary-jolt-verifier/src/bitz/front.rs:439` -/
theorem eval_auxCommit (x : ctx.front.Stage × BitQuery ctx.front.plan.system)
    (d : ctx.Bundle.Data) (payload : ctx.front.levels.Payload) :
    (ctx.auxCommit.script x).eval d ⟨payload, ⟨⟩⟩ = ([], x, (d, payload)) :=
  rfl

/-- **The verifier of the exponent checks.** On the extended data `e` and a transcript `tr`, the
verifier checks that the modulus `q` of the pending query is positive, then runs the exponent
argument (`IntegerStage.bindRecordLeaves`: the terminal partials, the column point, the nonterminal
roots, the slot point, the product layers, the leaf values, the combination coefficients and the
source splits) on the record bits and the payload of `e`, and outputs the carried claims beside
the split. The committed data does not change.
`crates/binary-jolt-verifier/src/bitz/front.rs:440-447`, `front.rs:456` -/
theorem eval_exponentChecks (x : ctx.front.Stage × BitQuery ctx.front.plan.system)
    (e : ctx.front.extended.Data) (tr : OracleTranscript ctx.exponentChecks.spec) :
    (ctx.exponentChecks.script x).eval e tr =
      let argument := (IntegerStage.bindRecordLeaves ctx.front.plan.system ctx.front.levels
        ctx.front.catalogue.binding x.2).eval
          ((ctx.front.projection.par ctx.front.levels.tableProjection).f e) tr
      (⟨"positive modulus", decide (0 < x.2.prime)⟩ :: argument.1, (x.1, argument.2.1), e) := by
  dsimp only [exponentChecks, IntegerStage.openPartials]
  erw [Choreo.eval_check, eval_keepOracles, Choreo.eval_mapStmt, Choreo.eval_mapBundle]
  rfl

/-- **The transcript of the integer front**: the prefix's transcript `trPrefix`, the committed
payload `payload`, and the transcript `trChecks` of the exponent checks (`argumentTranscript`), in
order. -/
def integerFrontTranscript (trPrefix : OracleTranscript ctx.primeFieldPrefix.spec)
    (payload : ctx.front.levels.Payload) (trChecks : OracleTranscript ctx.exponentChecks.spec) :
    OracleTranscript ctx.integerFrontSpec :=
  Generic.Transcript.append _ (fun _ => _) trPrefix <|
    Generic.Transcript.append _ (fun _ => _) ⟨payload, ⟨⟩⟩ trChecks

/-- **The claim after the record rounds, as a formula**: from `0`, round `j` with words `a, b` and
challenge `ρ_j` maps the claim `c` to `c - τ_j (a + b) + a ρ_j + b ρ_j²`. -/
theorem FrontMessages.recordClaim_eq {system : IntegerSystem} (prime : ℕ)
    (messages : FrontMessages system) (draws : FrontDraws system) :
    messages.recordClaim prime draws = (List.finRange system.logRecords).foldl (fun c j =>
      let a := decodeWordOrZero prime (messages.recordRounds j).1
      let b := decodeWordOrZero prime (messages.recordRounds j).2
      c - (initialRecordState system prime draws.joint).recordPoint j * (a + b) +
        a * decodeWide prime (draws.recordRounds j) +
        b * decodeWide prime (draws.recordRounds j) ^ 2) 0 :=
  rfl

/-- **The claim after the bit rounds, as a formula**: from the batched claim
`∑_{e,side} λ_{3e+side} (v_{e,side} - const_{e,side}(ρ))`, round `j` with words `a, b` and
challenge `r_j` maps the claim `c` to `a + (c - 2a - b) r_j + b r_j²`. -/
theorem FrontMessages.bitClaim_eq {system : IntegerSystem} (prime : ℕ)
    (messages : FrontMessages system) (draws : FrontDraws system) :
    messages.bitClaim prime draws = (List.finRange system.logBits).foldl (fun c j =>
      let a := decodeWordOrZero prime (messages.bitRounds j).1
      let b := decodeWordOrZero prime (messages.bitRounds j).2
      a + (c - 2 * a - b) * decodeWide prime (draws.bitRounds j) +
        b * decodeWide prime (draws.bitRounds j) ^ 2)
      (∑ e, ∑ side, decodeWide prime (draws.weights (system.claimIndex e side)) *
        (decodeWordOrZero prime (messages.claims e side) -
          system.formConstantAt prime e side fun j => decodeWide prime (draws.recordRounds j))) :=
  rfl

/-- **The verifier of the integer front, check by check.** On the trace data `d`, the input
claims `x`, the raw draws `raw` of the prime, the prover's messages `messages`, the verifier's
draws `draws` of the PIOP over `𝔽_q` and `exponentDraws` of the exponent argument, the payload
`payload` and the split message `sent` (`integerFrontTranscript`, `argumentTranscript`), the
verifier checks, in order,

* the checks of the prime choice, which fixes `q` (`PrimeSource.choose`;
  `crates/binary-jolt-verifier/src/bitz/front.rs:379`);
* the checks of the PIOP over `𝔽_q` on the record bits of `d` (`eval_modularFront`;
  `front.rs:437`, `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`): the canonical
  words of each record round; the canonical claim words `v` and the outer check
  `c_rec = ∑ e, η_e (v_{e,left} v_{e,right} - v_{e,output})`, where `c_rec` is the claim that
  the record rounds reach from `0` at the zero-check point `τ` and the challenges `ρ`; the
  canonical words of each bit round; the canonical value word `u` and the inner check
  `c_bit = W̃(r) · u`, where `c_bit` is the claim that the bit rounds reach from the batched claim
  `∑_{e,side} λ_{3e+side} (v_{e,side} - const_{e,side}(ρ))` at the challenges `r`
  (`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream`);
* nothing on the payload (`front.rs:439`);
* `"positive modulus"`: `0 < q` (`front.rs:441-447`);
* the checks of the exponent argument at the bit query `(q, r, u)` on the record bits and the
  payload (`eval_bindRecordLeaves`; `front.rs::verify_exponent`): `"modulus admitted"`;
  `"terminal target"`, `T(r, p) = u` for the terminal partials `p`; in each product layer, one
  `"sum"` check per round and the `"layer product"` check that the claim folded through the
  rounds is the product of the four children, where layer `0` starts at the root claim at the
  column and slot points and layer `k + 1` at the child point of layer `k`, with the claim
  `∑_h eq(s, h) V_h` at its selector `s` (`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs`,
  `verify_layer`); the
  `"leaf claim"` at the final point `ρ`; and the `"split sum"` of the decoded split at the
  combination coefficients `α`.

It outputs `x` beside the split `(q, r, u, ρ, α, split)`, on `d` beside the payload. -/
theorem eval_integerFront (x : ctx.front.Stage) (d : ctx.Bundle.Data) (raw : RawDraws)
    (messages : ArithmeticMessages ctx.front.plan.system ctx.front.levels ctx.front.sources)
    (draws : FrontDraws ctx.front.plan.system) (exponentDraws : ExponentDraws ctx.front.levels)
    (payload : ctx.front.levels.Payload)
    (sent : Fin (logicalSplitArity ctx.front.levels ctx.front.sources) → F128) :
    (ctx.integerFront.script x).eval d (ctx.integerFrontTranscript
      (bitzFrontTranscript ctx.front.plan.system ctx.source raw messages.modular draws) payload
      (argumentTranscript messages exponentDraws sent)) =
      let levels := ctx.front.levels
      let q := (ctx.source.choose raw).2
      let system := ctx.front.plan.system
      let τ := (initialRecordState system q draws.joint).recordPoint
      let η := (initialRecordState system q draws.joint).equationWeight
      let ρ : Fin system.logRecords → ZMod q := fun j => decodeWide q (draws.recordRounds j)
      let v := fun e side => decodeWordOrZero q (messages.modular.claims e side)
      let claimWeight := fun f => decodeWide q (draws.weights f)
      let r : Fin system.logBits → ZMod q := fun j => decodeWide q (draws.bitRounds j)
      let u := decodeWordOrZero q messages.modular.value
      -- the claim after the record rounds: from `0`, round `j` with words `a, b` and challenge
      -- `ρ_j` maps the claim `c` to `c - τ_j (a + b) + a ρ_j + b ρ_j²`
      let recordClaim := (List.finRange system.logRecords).foldl (fun c j =>
        let a := decodeWordOrZero q (messages.modular.recordRounds j).1
        let b := decodeWordOrZero q (messages.modular.recordRounds j).2
        c - τ j * (a + b) + a * ρ j + b * ρ j ^ 2) 0
      -- the claim after the bit rounds: from the batched claim
      -- `∑_{e,side} λ_{3e+side} (v_{e,side} - const_{e,side}(ρ))`, round `j` with words `a, b`
      -- and challenge `r_j` maps the claim `c` to `a + (c - 2a - b) r_j + b r_j²`
      let bitClaim := (List.finRange system.logBits).foldl (fun c j =>
        let a := decodeWordOrZero q (messages.modular.bitRounds j).1
        let b := decodeWordOrZero q (messages.modular.bitRounds j).2
        a + (c - 2 * a - b) * r j + b * r j ^ 2)
        (∑ e, ∑ side, claimWeight (system.claimIndex e side) *
          (v e side - system.formConstantAt q e side ρ))
      let root : LayerState levels 0 :=
        ⟨levels.rootPoint exponentDraws.columns exponentDraws.slots, levels.rootClaim
          exponentDraws.columns exponentDraws.slots messages.roots messages.partials⟩
      -- the claim at the start of product layer `k`: the root claim at `k = 0`; after layer `k`,
      -- the claim at the child point of its rounds and selector `s`, of value `∑_h eq(s, h) V_h`
      -- over its four children `V_h` (`layerStateAfter`)
      let state := layerStateAfter root messages exponentDraws
      let leaf := state levels.layerCount le_rfl
      let α := exponentDraws.coefficients
      let target := ctx.front.catalogue.binding.target levels r leaf.point α
        (levels.combinedValue leaf.point α messages.leaves messages.partials)
      let split := valuesOfVector levels ctx.front.sources target sent
      ((ctx.source.choose raw).1 ++
        (List.ofFn (fun j => (⟨"canonical record round words",
            decide ((decodeWord q (messages.modular.recordRounds j).1).isSome ∧
              (decodeWord q (messages.modular.recordRounds j).2).isSome)⟩ :
                Choreo.VerifierCheck)) ++
          ⟨"canonical claim words",
            decide (∀ e side, (decodeWord q (messages.modular.claims e side)).isSome)⟩ ::
          ⟨"outer check", decide (recordClaim =
            ∑ e, η e * (v e .left * v e .right - v e .output))⟩ ::
          (List.ofFn (fun j => (⟨"canonical bit round words",
            decide ((decodeWord q (messages.modular.bitRounds j).1).isSome ∧
              (decodeWord q (messages.modular.bitRounds j).2).isSome)⟩ :
                Choreo.VerifierCheck)) ++
          [⟨"canonical value word", decide (decodeWord q messages.modular.value).isSome⟩,
            ⟨"inner check", decide (bitClaim =
              multilinearAt r (system.queryWeight q ρ claimWeight) * u)⟩])) ++
        ⟨"positive modulus", decide (0 < q)⟩ ::
        ⟨"modulus admitted", decide (levels.AdmitsModulus q)⟩ ::
        ⟨"terminal target", decide (levels.terminalTarget r messages.partials = u)⟩ ::
        ((List.ofFn fun i : Fin levels.layerCount =>
          List.replicate (levels.parentVars i) (⟨"sum", true⟩ : Choreo.VerifierCheck) ++
            [⟨"layer product", decide ((List.finRange (levels.parentVars i)).foldl
              (fun value round => nextLayerClaim value ((state i i.isLt.le).point round)
                ((messages.layers i).coefficients round) ((exponentDraws.layers i).rounds round))
              (state i i.isLt.le).claim = ∏ child, (messages.layers i).children child)⟩]).flatten ++
        [⟨"leaf claim", decide (levels.leafClaim leaf.point messages.leaves = leaf.claim)⟩,
          ⟨"split sum", decide ((∑ piece, split.1 piece) + (∑ level, split.2 level) = target)⟩]),
        (x, ⟨⟨q, r, u⟩, leaf.point, α, split⟩), (d, payload)) := by
  have piop := ctx.eval_primeFieldPrefix x d
    (bitzFrontTranscript ctx.front.plan.system ctx.source raw messages.modular draws)
  rw [eval_bitzFront] at piop
  dsimp only at piop
  rw [eval_modularFront, FrontMessages.recordClaim_eq, FrontMessages.bitClaim_eq] at piop
  have checks := ctx.eval_exponentChecks (x, ⟨(ctx.source.choose raw).2,
      fun j => decodeWide _ (draws.bitRounds j), decodeWordOrZero _ messages.modular.value⟩)
    (d, payload) (argumentTranscript messages exponentDraws sent)
  rw [eval_bindRecordLeaves] at checks
  rw [integerFront_eq_bind]
  exact eval_ostage_run_of piop (eval_ostage_run_of (ctx.eval_auxCommit _ d payload) checks)

end Rv64imContext

end BinaryJoltQed.Piop.Stages
