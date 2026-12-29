import BinaryJoltQed.Piop.Stages.M.Front.Exponent
import BinaryJoltQed.Piop.Stages.OracleStageSeq

/-!
# The certificate of the RV64IM integer front

The integer front of RV64IM takes the claims before the prime choice to the normalized claims that
`spartan.outer` and the later stages consume. It is three oracle stages in transcript order
(`crates/binary-jolt-verifier/src/bitz/front.rs:366-413`, `front.rs:451-472`):

```
bitzPrefixOStage    prime choice and PIOP over F_q       front.rs:382, front.rs:451
auxSendOStage       auxiliary commitment                 front.rs:463
exponentOStage      terminal partials, forest and split  front.rs:464-472, front.rs:486
```

The front runs after the trace commitment and before `spartan.outer`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149`), so the auxiliary
oracle is committed in the middle of the protocol: the front maps the committed data of the trace
to that data beside the payload (`IntegerStage.extended`). Completeness passes the honest payload
forward to the exponent checks; soundness asks nothing of the payload.

## Main definitions

* `Rv64imContext.FrontOutput`: the claims after the front, the carried claims and the leaf split.
* `Rv64imContext.bitzFrontSentOStage`: the integer front as an oracle stage.

## Main statements

* `Rv64imContext.bitzFrontSentOStage_cert`: the integer front is certified under `PrimePremise`.
* `Rv64imContext.bitzFrontSentOStage_errBound`, `Rv64imContext.bitzFrontSentOStage_cErrBound`:
  its soundness error is `prefixErrorBound + exponentErrorBound`, and its completeness error is
  `primeAbortProbability ctx.source`, the probability that the prime sampler aborts.

The script identity `Rv64imContext.bitzFrontSentOStage_script` is in `M/Front/Script.lean`.

## Implementation notes

`bitzFrontOStage` and its three theorems (`bitzFrontOStage_cert`, `bitzFrontOStage_errBound`,
`bitzFrontOStage_cErrBound`) are the same stage under a second name, which the completeness bounds
at the planner's source use (`M/Front/Published.lean`, `M/Front/Selected.lean`). A composed RV64IM
chain that runs the front is future work.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Piop.Integer
open scoped ENNReal

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The claims after the integer front**: the carried claims `x : ctx.front.Stage` beside the
leaf split, whose normalized claims on the record bits and the auxiliary payload the later stages
read. -/
abbrev FrontOutput : Type :=
  ctx.front.Stage × ctx.front.Split

/-- **The integer front of RV64IM as an oracle stage.** It proves the integer equations of the M
records (multiplication, division and remainder) by reducing them to normalized claims on the
committed record bits and on an auxiliary payload, in three parts.

1. *The prime and the PIOP over `𝔽_q`* (`bitzPrefixOStage`). The verifier fixes the prime `q`: a
   published Proth prime with no draw, or a prime sampled from raw draws of the transcript
   (`crates/binary-jolt-verifier/src/bitz/front.rs:382`). Over `𝔽_q` it draws the zero-check
   point and the equation weights together; the prover sends the record rounds of degree two and
   the claimed residues; the verifier draws the claim weights; the prover sends the bit rounds of
   degree two and the final bit value. The verifier checks every round against its target and
   ends with the pending query `(q, r, u)` on the logical record bits (`front.rs:451`).
2. *The auxiliary commitment* (`auxSendOStage`). The prover commits the bits of every
   nonterminal partial sum of the exponent forest at `r`; the verifier draws and checks nothing
   (`front.rs:463`).
3. *The exponent checks* (`exponentOStage`), over `F = 𝔽_{2^128}`. The prover sends the terminal
   partials (`front.rs:464`) and the verifier checks `q > 0` and the instance at the query's
   target (`front.rs:465-472`). The verifier then draws the column point, the prover sends the
   nonterminal roots, the verifier draws the slot point, and the prover and verifier run the
   Sum-check rounds of the product layers, which end in the leaf values. The verifier draws the
   combination coefficients of the leaf claims, the prover sends the source splits, and the
   verifier binds them and normalizes the leaf claims (`verify_exponent`: `front.rs:597-605` for
   the forest, `front.rs:508-531` for the combination, the splits and the normalization).

*Claims.* The front runs on the claims `x : ctx.front.Stage` before the prime choice over the
trace data, and ends with `x` beside the leaf split over the trace data beside the payload
(`ctx.front.extended`). The input claim is that the carried claims and the integer equations hold
(`IntegerStage.inputLanguage`); the output claim is that the carried claims and the normalized
claims on the record bits and the payload hold (`IntegerStage.outputLanguage`). The verifier runs
the front after the trace commitment and before `spartan.outer`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149`). Its script is the live
front of the integer development, `IntegerStage.bitzFront` (`bitzFrontSentOStage_script`).
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def bitzFrontSentOStage :
    OStage ctx.Bundle ctx.front.extended ctx.front.Stage (ctx.front.Stage × ctx.front.Split) :=
  ctx.bitzPrefixOStage.seq (ctx.auxSendOStage.seq ctx.exponentOStage id) id

/-- **The integer front of RV64IM is certified** when a fixed prime is at least `2 ^ logBound`
(`PrimePremise`). Every run keeps the trace data under the payload. From true input claims an
honest run ends with true normalized claims and the honest payload except when the prime sampler
aborts. From false input claims an accepting run ends with true normalized claims only through a
bad challenge of the prefix or of the exponent checks, whatever payload the prover committed. -/
theorem bitzFrontSentOStage_cert (prime : ctx.PrimePremise) : ctx.bitzFrontSentOStage.Cert :=
  (ctx.bitzPrefixOStage_cert prime).seq
    (ctx.auxSendOStage_cert.seq ctx.exponentOStage_cert (fun _ _ h => h) fun _ _ h => h)
    (fun _ _ h => h) fun _ _ h => h

/-- **The soundness error of the integer front**: the prefix's (`prefixErrorBound`) and the
exponent checks' (`exponentErrorBound`); the commitment draws nothing. -/
theorem bitzFrontSentOStage_errBound :
    ctx.bitzFrontSentOStage.errBound = ctx.prefixErrorBound + ctx.exponentErrorBound := by
  change ctx.prefixErrorBound + (0 + ctx.exponentErrorBound) = _
  rw [zero_add]

/-- **The completeness error of the integer front** is the probability that the prime sampler
aborts: zero for a fixed prime, and `primeAbortProbability` of the sampled source otherwise. The
commitment and the exponent checks are perfectly complete. -/
theorem bitzFrontSentOStage_cErrBound :
    ctx.bitzFrontSentOStage.cErrBound = primeAbortProbability ctx.source := by
  change primeAbortProbability ctx.source + (0 + 0) = _
  rw [add_zero, add_zero]

/-- The integer front `bitzFrontSentOStage`, under a second name. -/
abbrev bitzFrontOStage :
    OStage ctx.Bundle ctx.front.extended ctx.front.Stage (ctx.front.Stage × ctx.front.Split) :=
  ctx.bitzFrontSentOStage

/-- `bitzFrontSentOStage_cert` for `bitzFrontOStage`. -/
theorem bitzFrontOStage_cert (prime : ctx.PrimePremise) : ctx.bitzFrontOStage.Cert :=
  ctx.bitzFrontSentOStage_cert prime

/-- `bitzFrontSentOStage_errBound` for `bitzFrontOStage`. -/
theorem bitzFrontOStage_errBound :
    ctx.bitzFrontOStage.errBound = ctx.prefixErrorBound + ctx.exponentErrorBound :=
  ctx.bitzFrontSentOStage_errBound

/-- `bitzFrontSentOStage_cErrBound` for `bitzFrontOStage`. -/
theorem bitzFrontOStage_cErrBound :
    ctx.bitzFrontOStage.cErrBound = primeAbortProbability ctx.source :=
  ctx.bitzFrontSentOStage_cErrBound

end Rv64imContext

end BinaryJoltQed.Piop.Stages
