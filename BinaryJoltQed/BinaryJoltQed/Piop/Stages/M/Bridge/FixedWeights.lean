import BinaryJoltQed.Piop.Stages.M.Chain.Hosted

/-!
# The registered endpoint weights are fixed before the front's draws

Rust builds the registered endpoints of the M coverage from the claims the front and the hosted
`spartan.outer` leave: each endpoint carries its own weight and value, and registration charges
and combines the gathers from those weights
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:86-127`, `RegisteredCoverage::register`,
which reads `endpoint.claim.omega`). The weights therefore depend on the points the verifier drew.
In the bridge model the weights belong to the public view (`BridgeView.registration`), which is
fixed before any draw. This file proves what the two endpoint premises of the reserved RV64IM
chain then force.

* `Rv64imContext.FrontEndpointsAgree` says that the front's native claims at the transcript `y`
  hold on the data `e` exactly when the endpoint values `endpointsOf y` equal the registered reads
  of `e`. Then whether those claims hold depends on `e` only through the registered reads
  (`Rv64imContext.FrontEndpointsAgree.native_of_sameReads`).
* `M.SparseEndpointsAgree` forces the same of the hosted groups' output claims and the zero claims
  of the sign extensions (`M.SparseEndpointsAgree.hosted_of_sameReads`).

**Both premises fail for a view whose weights do not follow the transcript.** Take one native
claim and one front endpoint with the fixed weight `ω`. A native claim at a drawn point `r` says
`v = ∑ₛ W_r(s) xₛ` on the record bits `x`. If `W_r` is not a multiple of `ω`, there are bit tables
`x` and `x'` with `∑ ω x = ∑ ω x'` and `∑ W_r x ≠ ∑ W_r x'`; the transcript whose claimed value is
`∑ W_r x` has a true native claim on `x` and a false one on `x'`, against `native_of_sameReads`.
The true form of either premise needs registration weights read from the stage output, as Rust's
`register` reads them; the bridge's view does not carry such weights.

## Main definitions

* `M.registeredRead`: the registered weighted read of an endpoint slot on the data.

## Main statements

* `Rv64imContext.FrontEndpointsAgree.native_of_sameReads`: under `FrontEndpointsAgree`, data with
  the same registered reads at the front's slots agree on the front's native claims.
* `M.SparseEndpointsAgree.hosted_of_sameReads`: under `SparseEndpointsAgree`, data with the same
  registered reads at the sparse slots and true claims `Left` agree on the hosted claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView virtualClaim)

namespace M

variable {O : OracleBundle} (view : BridgeView O)

/-- **The registered read of an endpoint slot**: the weighted claim of the registered endpoint
`index` on the virtual source it names, with the view's fixed weight. `EndpointsHoldAt` says the
endpoint values equal these reads. -/
def registeredRead (index : Fin view.registration.endpointCount) (d : O.Data) : F128 :=
  virtualClaim (view.registration.endpointWeight index)
    (view.virtualSource (view.registration.endpointSource index) d)

variable {view} {X : Type} {n : ℕ} {steps : Fin n → DrawStep O X} {front sparse : ℕ}
  {split : front + sparse = view.registration.endpointCount}
  {sparseOf : HostedOuterOutput view steps → Fin sparse → F128}
  {Left : HostedOuterOutput view steps → O.Data → Prop}

/-- **The sparse endpoint premise makes the hosted claims depend only on the registered reads**:
if the hosted groups' output claims and the sign-extension zero claims hold on `d`, and `d'` has
the same registered reads at the sparse slots and satisfies `Left`, then they hold on `d'`. The
hosted claims are claims at drawn points while the reads use the view's fixed weights, so the
premise fails when the weights do not follow the transcript. -/
theorem SparseEndpointsAgree.hosted_of_sameReads
    (agree : SparseEndpointsAgree view steps split sparseOf Left)
    {y : HostedOuterOutput view steps} {d d' : O.Data}
    (hosted : (∀ i, (steps i).group.Post (y.2.2.get i) d) ∧
      ∀ i, (steps i).Unhosted y.2.1.1 (y.2.1.2 i) d)
    (left : Left y d')
    (same : ∀ j, registeredRead view (sparseIndex view split j) d =
      registeredRead view (sparseIndex view split j) d') :
    (∀ i, (steps i).group.Post (y.2.2.get i) d') ∧
      ∀ i, (steps i).Unhosted y.2.1.1 (y.2.1.2 i) d' :=
  (agree y d').mpr ⟨fun j => (((agree y d).mp hosted).1 j).trans (same j), left⟩

end M

namespace Rv64imContext

variable {ctx : Rv64imContext} {view : BridgeView ctx.front.extended} {frontCount sparseCount : ℕ}
  {split : frontCount + sparseCount = view.registration.endpointCount}
  {endpointsOf : ctx.FrontOutput → Fin frontCount → F128}

/-- **The front endpoint premise makes the native claims depend only on the registered reads**:
if the front's native claims at `y` hold on the record bits of `e`, and `e'` has the same
registered reads at the front's slots, then they hold on the record bits of `e'`. The native
claims are claims at points the front drew while the reads use the view's fixed weights, so the
premise fails when the weights do not follow the transcript. -/
theorem FrontEndpointsAgree.native_of_sameReads
    (agree : ctx.FrontEndpointsAgree view split endpointsOf) {y : ctx.FrontOutput}
    {e e' : ctx.front.extended.Data}
    (hold : ∀ claim ∈ (ctx.front.claims y.2).normalized.native,
      claim.Holds (ctx.front.bits e.1))
    (same : ∀ i, M.registeredRead view (M.frontIndex view split i) e =
      M.registeredRead view (M.frontIndex view split i) e') :
    ∀ claim ∈ (ctx.front.claims y.2).normalized.native, claim.Holds (ctx.front.bits e'.1) :=
  (agree y e').mpr fun i => ((agree y e).mp hold i).trans (same i)

end Rv64imContext

end BinaryJoltQed.Piop.Stages
