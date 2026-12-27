import BinaryJoltQed.Piop.Stages.M.ChainCert

/-!
# The RV64IM front with no carried claim

In the reserved RV64IM verifier the integer front runs right after the trace commitment
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149`): no stage runs before
it, so it carries no claim of an earlier stage. `Rv64imContext` leaves the front's carried set
abstract. This file builds the same context with every pair of stage data and committed data in
the carried set, as the composition's front context does, and proves `FrontCarriesNothing` for
it by definition.

## Main definitions

* `Rv64imContext.withNothingCarried`: the same front, prime source and layout, carrying nothing.

## Main statements

* `Rv64imContext.frontCarriesNothing_withNothingCarried`: that context carries no claim.
-/

namespace BinaryJoltQed.Piop.Stages

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The RV64IM front with no carried claim**: the context `ctx` with the front's carried set
replaced by the whole set. The front's script, layout, schedule and prime source are those of
`ctx`; only its input and output claims lose the carried identities, of which the front, the first
stage after the trace commitment, has none. -/
def withNothingCarried : Rv64imContext where
  front := { ctx.front with carried := Set.univ }
  rv64im := ctx.rv64im
  source := ctx.source
  fits := ctx.fits

/-- **The front with no carried claim carries nothing**: `FrontCarriesNothing` holds for
`withNothingCarried` by definition. -/
theorem frontCarriesNothing_withNothingCarried : ctx.withNothingCarried.FrontCarriesNothing :=
  fun _ => Set.mem_univ _

end Rv64imContext

end BinaryJoltQed.Piop.Stages
