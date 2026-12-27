import BinaryJoltQed.Piop.Stages.M.Front.Exponent
import BinaryJoltQed.Piop.Stages.OracleStageSeq

/-!
# The certificate of the RV64IM integer front

The integer front of RV64IM takes the claims before the prime choice to the normalized claims that
`spartan.outer` and the later stages consume. It is three oracle stages in transcript order
(`crates/binary-jolt-verifier/src/bitz/front.rs:364-409`, `front.rs:437-447`):

```
bitzPrefixOStage    prime choice and PIOP over F_q       front.rs:379, front.rs:437
auxSendOStage       auxiliary commitment                 front.rs:439
exponentOStage      terminal partials, forest and split  front.rs:440-447, front.rs:456
```

The front runs after the trace commitment and before `spartan.outer`
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:151-160`), so the auxiliary
oracle is committed in the middle of the protocol: the front maps the committed data of the trace
to that data beside the payload (`IntegerStage.extended`). Completeness passes the honest payload
forward to the exponent checks; soundness asks nothing of the payload.

## Main definitions

* `Rv64imContext.bitzFrontSentOStage`: the integer front as an oracle stage.

## Main statements

* `Rv64imContext.bitzFrontSentOStage_cert`: the integer front is certified under `PrimePremise`.
* `Rv64imContext.bitzFrontSentOStage_errBound`, `Rv64imContext.bitzFrontSentOStage_cErrBound`:
  its soundness error is that of the prefix and of the exponent checks, and its completeness error
  is the probability that the prime sampler aborts.

## Implementation notes

`bitzFrontOStage` and its three theorems are the same stage under the name that the composed
RV64IM chain uses; they go once the chain runs the three stages as lines of one script.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Piop.Integer
open scoped ENNReal

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The integer front of RV64IM as an oracle stage**: the prime-field prefix, then the
auxiliary commitment, then the exponent checks. From the claims `x` before the prime choice on the
trace data `d`, it ends with `x` beside the leaf split on `d` beside the payload. The input claim
is that the carried claims and the integer equations hold (`IntegerStage.inputLanguage`); the
output claim is that the carried claims and the normalized claims on the record bits and the
payload hold (`IntegerStage.outputLanguage`). Its script is the live front of the integer
development, `IntegerStage.bitzFront` (`bitzFrontSentOStage_script`).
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

/-- The integer front `bitzFrontSentOStage`, under the name that the composed RV64IM chain uses. -/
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
