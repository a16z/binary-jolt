import BinaryJoltQed.Piop.Stages.M.Outer.Blocks
import BinaryJoltQed.Piop.Stages.M.Outer.Hosted

/-!
# The hosted `spartan.outer` of RV64IM after its draws

On RV64IM with a reserved M table the verifier runs `spartan.outer` as three stages: the sparse
prologue `Rv64imContext.sparsePrologue`, the draw of the auxiliary coefficients
`Rv64imContext.auxDraw`, then `Rv64imContext.outerHostedStage`, which draws `τ` and runs the batch
of the native member with the hosted members
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-465`).
`outerHostedStage` is `spartanOuterHostedStage` on the data after the RV64IM front: the draws of
the sparse prologue are `Rv64imContext.sparseSteps`, the auxiliary claims are the front's, the
payload is the second component of the committed data, and the lane witness is routed from the
configured public rows by the RV64IM lane route tensor.

## Main definitions

* `Rv64imContext.outerHostedStage`: the hosted `spartan.outer` of RV64IM after its draws.

## Main statements

* `Rv64imContext.outerHostedStage_cert`: it is certified.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Integer.Records (Block)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

namespace Rv64imContext

variable (ctx : Rv64imContext) (inputOf : Block → ctx.front.Split → DecoderInput)

variable {admitted : Admitted} (bitsOf : ctx.front.extended.Data → BitTable admitted)
  (bytecode : Memory.Bytecode.NativeConfiguration admitted) (routes : Protocol.Routes.Context)

/-- **The hosted `spartan.outer` of RV64IM after its draws**, on the data after the front: the
draws of `sparseSteps`, the front's auxiliary claims over the committed payload, and the lane
witness routed from the configured public rows by the RV64IM lane route tensor
(`crates/binary-jolt-verifier/src/preprocessing.rs::route_tensors`, lines 371-378). -/
abbrev outerHostedStage :=
  spartanOuterHostedStage (ctx.sparseSteps inputOf) ctx.front.levels ctx.frontAuxClaims Prod.snd
    bitsOf bytecode.pub (rv64imRouteTensors routes)

/-- **The hosted `spartan.outer` of RV64IM after its draws is certified.** Its error is
`spartanOuterHostedStage_errBound`: `(6 + t) / |F|` for `τ` and the batch's error over the hosted
members `hostedOuterGroup`. The draws of the sparse prologue and of `γ` are not in it: they are the
errors of `sparsePrologue` and `auxDraw`, which run before this stage. -/
theorem outerHostedStage_cert : (ctx.outerHostedStage inputOf bitsOf bytecode routes).Cert :=
  spartanOuterHostedStage_cert _ _ _ _ _ _ _

end Rv64imContext

end BinaryJoltQed.Piop.Stages
