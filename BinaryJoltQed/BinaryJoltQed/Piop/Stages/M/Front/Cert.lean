import BinaryJoltQed.Piop.Stages.M.Front.Exponent
import BinaryJoltQed.Piop.Stages.OracleStageSeq
import BinaryJoltQed.Piop.Stages.Oracle.Scope

/-!
# The certificate of the RV64IM integer front

The integer front of RV64IM takes the claims before the prime choice to the normalized claims that
`spartan.outer` and the later stages consume. It is one `protocol` block of three oracle stages in
transcript order (`crates/binary-jolt-verifier/src/bitz/front.rs:364-409`, `front.rs:437-447`):

```
protocol
  input x
  run query ← fun _ => ctx.primeFieldPrefix.script x
  run sent ← fun _ => ctx.auxCommit.script query
  run fun _ => ctx.exponentChecks.script sent
```

1. `primeFieldPrefix`: the verifier fixes the prime `q` (`front.rs:379`) and runs the PIOP over
   `𝔽_q`, which ends in the pending query `(q, r, u)` on the logical record bits (`front.rs:437`).
2. `auxCommit`: the prover commits the bits of every nonterminal partial sum of the exponent
   forest at `r` (`front.rs:439`).
3. `exponentChecks`: the verifier checks the terminal partials, the exponent forest and the split
   of the leaves at the query, and outputs the leaf split (`front.rs:440-447`, `front.rs:456`).

The front runs after the trace commitment and before `spartan.outer`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149`), so the auxiliary
oracle is committed in the middle of the protocol: the front maps the committed data of the trace
to that data beside the payload (`IntegerStage.extended`). Completeness passes the honest payload
forward to the exponent checks; soundness asks nothing of the payload.

## Main definitions

* `Rv64imContext.FrontOutput`: the claims after the front, the carried claims and the leaf split.
* `Rv64imContext.integerFrontSpec`, `Rv64imContext.integerFrontBlock`: the messages and challenges
  of the front, and the front as one `protocol` block of three `run` lines.
* `Rv64imContext.integerFront`: the block as an oracle stage.

## Main statements

* `Rv64imContext.integerFront_eq_bind`, `Rv64imContext.integerFront_eq_seq`: the block is its
  three lines, and the three stages in sequence, by `rfl`.
* `Rv64imContext.integerFront_cert`: the integer front is certified under `PrimePremise`, one
  line at a time.
* `Rv64imContext.integerFront_errBound`, `Rv64imContext.integerFront_cErrBound`:
  its soundness error is that of the prefix and of the exponent checks, and its completeness error
  is the probability that the prime sampler aborts.

## Implementation notes

`bitzFrontOStage`, `bitzFrontOStage_errBound` and `bitzFrontOStage_cErrBound` are `integerFront`
and two of its theorems under the names that the composed RV64IM chain still uses; they go once
the chain uses the new names.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Piop.Integer
open scoped ENNReal Interactive.Choreo.ProtocolNotation

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The claims after the integer front**: the carried claims `x : ctx.front.Stage` beside the
leaf split, whose normalized claims on the record bits and the auxiliary payload the later stages
read. -/
abbrev FrontOutput : Type :=
  ctx.front.Stage × ctx.front.Split

/-- **The messages and challenges of the integer front**: those of the prime-field prefix, of the
auxiliary commitment and of the exponent checks, in transcript order. -/
abbrev integerFrontSpec : OracleProtocolSpec :=
  ctx.primeFieldPrefix.spec.append fun _ => ctx.auxCommit.spec.append fun _ =>
    ctx.exponentChecks.spec

/-- **The integer front of RV64IM as a block**: the prime choice and the PIOP over `𝔽_q`, which end
in the pending query `(q, r, u)` beside the carried claims; the commitment of the auxiliary
payload; then the exponent checks at that query, which end in the leaf split. Rust runs the three
in this order (`crates/binary-jolt-verifier/src/bitz/front.rs:379` for the prime,
`front.rs:437` for the PIOP, `front.rs:439` for the commitment, `front.rs:440-447` and
`front.rs::verify_exponent` for the exponent checks). -/
def integerFrontBlock :
    Choreo.OracleScript ctx.front.Stage ctx.Bundle ctx.FrontOutput ctx.front.extended
      ctx.integerFrontSpec Unit Unit :=
  protocol
    input x
    run query ← fun _ => ctx.primeFieldPrefix.script x
    run sent ← fun _ => ctx.auxCommit.script query
    run fun _ => ctx.exponentChecks.script sent

/-- **The integer front of RV64IM as an oracle stage.** It proves the integer equations of the M
records (multiplication, division and remainder) by reducing them to normalized claims on the
committed record bits and on an auxiliary payload, in three parts.

1. *The prime and the PIOP over `𝔽_q`* (`primeFieldPrefix`). The verifier fixes the prime `q`: a
   published Proth prime with no draw, or a prime sampled from raw draws of the transcript
   (`crates/binary-jolt-verifier/src/bitz/front.rs:379`). Over `𝔽_q` it draws the zero-check
   point and the equation weights together; the prover sends the record rounds of degree two and
   the claimed residues; the verifier draws the claim weights; the prover sends the bit rounds of
   degree two and the final bit value. The verifier checks every round against its target and
   ends with the pending query `(q, r, u)` on the logical record bits (`front.rs:437`).
2. *The auxiliary commitment* (`auxCommit`). The prover commits the bits of every
   nonterminal partial sum of the exponent forest at `r`; the verifier draws and checks nothing
   (`front.rs:439`).
3. *The exponent checks* (`exponentChecks`), over `F = 𝔽_{2^128}`. The prover sends the terminal
   partials (`front.rs:440`) and the verifier checks `q > 0` and the instance at the query's
   target (`front.rs:441-447`). The verifier then draws the column point, the prover sends the
   nonterminal roots, the verifier draws the slot point, and the prover and verifier run the
   Sum-check rounds of the product layers, which end in the leaf values. The verifier draws the
   combination coefficients of the leaf claims, the prover sends the source splits, and the
   verifier binds them and normalizes the leaf claims (`front.rs:456-497`, `verify_exponent`).

*Claims.* The front runs on the claims `x : ctx.front.Stage` before the prime choice over the
trace data, and ends with `x` beside the leaf split over the trace data beside the payload
(`ctx.front.extended`). The input claim is that the carried claims and the integer equations hold
(`IntegerStage.inputLanguage`); the output claim is that the carried claims and the normalized
claims on the record bits and the payload hold (`IntegerStage.outputLanguage`). The verifier runs
the front after the trace commitment and before `spartan.outer`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149`). Its script is the live
front of the integer development, `IntegerStage.bitzFront` (`integerFront_script`).
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def integerFront : OStage ctx.Bundle ctx.front.extended ctx.front.Stage ctx.FrontOutput where
  spec := ctx.integerFrontSpec
  script := ctx.integerFrontBlock
  keep := ctx.primeFieldPrefix.keep ∘ (ctx.auxCommit.keep ∘ ctx.exponentChecks.keep)
  Pre x d := (x, d) ∈ ctx.front.inputLanguage
  Post z e := (z, e) ∈ ctx.front.outputLanguage
  err := ctx.primeFieldPrefix.errThen <| ctx.auxCommit.errThen ctx.exponentChecks.err
  errBound := ctx.primeFieldPrefix.errBound +
    (ctx.auxCommit.errBound + ctx.exponentChecks.errBound)
  cErrBound := ctx.primeFieldPrefix.cErrBound +
    (ctx.auxCommit.cErrBound + ctx.exponentChecks.cErrBound)

/-- **The block is three `run` lines**, by definition: the prefix at the input claims, the
commitment at the pending query, and the exponent checks at the claims that the commitment
passes on. -/
theorem integerFront_eq_bind (x : ctx.front.Stage) :
    ctx.integerFront.script x =
      (ctx.primeFieldPrefix.script x).bind fun query =>
      (ctx.auxCommit.script query).bind fun sent =>
      ctx.exponentChecks.script sent :=
  rfl

/-- **The block is the three stages in sequence**, by definition: the same messages, checks,
claims and errors as `OStage.seq` of the prefix, the commitment and the exponent checks. -/
theorem integerFront_eq_seq :
    ctx.integerFront = ctx.primeFieldPrefix.seq (ctx.auxCommit.seq ctx.exponentChecks id) id :=
  rfl

/-- **The integer front of RV64IM is certified** when a fixed prime is at least `2 ^ logBound`
(`PrimePremise`), one line of the block at a time. Every run keeps the trace data under the
payload. From true input claims an honest run ends with true normalized claims and the honest
payload except when the prime sampler aborts: the prefix ends in a true pending query, the
commitment leaves the payload honest, and the exponent checks are perfectly complete from there.
From false input claims an accepting run ends with true normalized claims only through a bad
challenge of the prefix or of the exponent checks, whatever payload the prover committed: the
commitment passes the claims on, and the exponent checks are sound at every payload. -/
theorem integerFront_cert (prime : ctx.PrimePremise) : ctx.integerFront.Cert := by
  have query := ctx.primeFieldPrefix_cert prime
  have commit := ctx.auxCommit_cert
  have checks := ctx.exponentChecks_cert
  refine OStage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_)
    fun path => ?_
  · rw [integerFront_eq_bind]
    exact query.keep_eval_bind (keepRest := ctx.auxCommit.keep ∘ ctx.exponentChecks.keep)
      (commit.keep_eval_bind (keepRest := ctx.exponentChecks.keep) fun _ e tr =>
        checks.keeps _ e tr) x d tr
  · rw [integerFront_eq_bind]
    refine query.bindComplete pre fun q d' same₁ post₁ => ?_
    refine commit.bindComplete post₁ fun y e same₂ post₂ => ?_
    refine (checks.complete y e post₂).mono le_rfl fun z e' h => ⟨?_, h.2⟩
    exact (congrArg (ctx.primeFieldPrefix.keep ∘ ctx.auxCommit.keep) h.1).trans
      ((congrArg ctx.primeFieldPrefix.keep same₂).trans same₁)
  · rw [integerFront_eq_bind]
    refine query.bindScope (frame := True) (fun h => h.1) fun q d' _ => ?_
    refine commit.bindScope (frame := True) (fun h => ⟨h.1, trivial⟩) fun y e _ => ?_
    exact (checks.sound y e).weaken (fun h => ⟨h, trivial⟩) fun _ _ h => h
  · exact query.sum_errThen_le (commit.sum_errThen_le checks.bound) path

/-- **The soundness error of the integer front**: the prefix's (`prefixErrorBound`) and the
exponent checks' (`exponentErrorBound`); the commitment draws nothing. -/
theorem integerFront_errBound :
    ctx.integerFront.errBound = ctx.prefixErrorBound + ctx.exponentErrorBound := by
  change ctx.prefixErrorBound + (0 + ctx.exponentErrorBound) = _
  rw [zero_add]

/-- **The completeness error of the integer front** is the probability that the prime sampler
aborts: zero for a fixed prime, and `primeAbortProbability` of the sampled source otherwise. The
commitment and the exponent checks are perfectly complete. -/
theorem integerFront_cErrBound :
    ctx.integerFront.cErrBound = primeAbortProbability ctx.source := by
  change primeAbortProbability ctx.source + (0 + 0) = _
  rw [add_zero, add_zero]

/-- The integer front `integerFront` under the name that the composed RV64IM chain still uses. -/
abbrev bitzFrontOStage :
    OStage ctx.Bundle ctx.front.extended ctx.front.Stage (ctx.front.Stage × ctx.front.Split) :=
  ctx.integerFront

/-- `integerFront_errBound` under the name that the composed RV64IM chain still uses. -/
theorem bitzFrontOStage_errBound :
    ctx.bitzFrontOStage.errBound = ctx.prefixErrorBound + ctx.exponentErrorBound :=
  ctx.integerFront_errBound

/-- `integerFront_cErrBound` under the name that the composed RV64IM chain still uses. -/
theorem bitzFrontOStage_cErrBound :
    ctx.bitzFrontOStage.cErrBound = primeAbortProbability ctx.source :=
  ctx.integerFront_cErrBound

end Rv64imContext

end BinaryJoltQed.Piop.Stages
