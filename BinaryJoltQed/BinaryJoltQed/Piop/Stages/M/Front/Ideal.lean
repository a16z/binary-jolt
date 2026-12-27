import BinaryJoltQed.Piop.Stages.M.Front.Published
import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Endpoints

/-!
# The integer front at the ideal interval runs the published one

The composition states the planner's sampled source over `Composition.idealInterval`, which
stores the prime-count floor `P = 1`. With that floor the front's prime share is at least
`1 + 2^(-128)`, so its soundness error says nothing. Rust prices the draw with the published
floor of `Integer.publishedInterval`
(`crates/binary-jolt-verifier/src/bitz/plan/prime.rs:293-299`), and both intervals have the same
endpoints. Rust's sampler reads only the endpoints
(`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:150-153`), so the two contexts run the
same front: the same messages and challenges, the same verifier and honest prover, and the same
abort probability. Only the soundness price of the prime draw differs, and the published
context carries the useful one.

## Main definitions

* `Rv64imContext.withSource`: the same front with another prime source.
* `Rv64imContext.withInterval`: the same front with another interval of the same endpoints.
* `Rv64imContext.published`: the context at the ideal interval moved to the published one.

## Main statements

* `Rv64imContext.sampled_script`: sampled sources with the same endpoints run the same protocol.
* `Rv64imContext.withInterval_integerFront`: intervals with the same endpoints run the same
  front with the same completeness error.
* `Rv64imContext.published_integerFront`: the case of the ideal and published intervals.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Composition (idealInterval)
open BinaryJoltQed.Piop.Composition.Configured.PrimePrice (endpoints_sampled)

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The same front with another prime source**, which must fit every exponent level. -/
def withSource (source : PrimeSource) (fits : ctx.front.levels.AdmitsSource source) :
    Rv64imContext where
  front := ctx.front
  rv64im := ctx.rv64im
  source := source
  fits := fits

/-- **The same front with the sampled interval replaced** by an interval `j` that ends at the same
`H`, so that it fits the exponent levels as well. The work meter stays. -/
def withInterval {i : SamplingInterval} {work : SamplerWork}
    (sampled : ctx.source = .sampled i work) (j : SamplingInterval) (high : i.high = j.high) :
    Rv64imContext :=
  ctx.withSource (.sampled j work) (by
    have fits := ctx.fits
    rw [sampled] at fits
    show j.high ≤ _
    rw [← high]
    exact fits)

/-- Equal first protocols followed by the same second protocol are equal. -/
private theorem append_const_eq {P : PFunctor} {α β : Type _} {a b : PFunctor.FreeM P α}
    (same : a = b) (rest : PFunctor.FreeM P β) :
    (a.append fun _ => rest) = b.append fun _ => rest := by
  subst same
  rfl

/-- A sampled source's prime choice is one challenge of raw draws, whatever its interval. -/
theorem primeProtocolSpec_sampled (i j : SamplingInterval) (work : SamplerWork) :
    primeProtocolSpec (.sampled i work) = primeProtocolSpec (.sampled j work) :=
  rfl

/-- **Intervals with the same endpoints give the front the same messages and challenges.** -/
theorem withInterval_spec {i : SamplingInterval} {work : SamplerWork}
    (sampled : ctx.source = .sampled i work) (j : SamplingInterval) (high : i.high = j.high) :
    (ctx.withInterval sampled j high).integerFront.spec = ctx.integerFront.spec := by
  have prefixSpec : (ctx.withInterval sampled j high).primeFieldPrefix.spec =
      ctx.primeFieldPrefix.spec := by
    show bitzFrontProtocolSpec (.sampled j work) ctx.front.plan.system =
      bitzFrontProtocolSpec ctx.source ctx.front.plan.system
    rw [sampled, bitzFrontProtocolSpec, bitzFrontProtocolSpec, primeProtocolSpec_sampled j i work]
  have auxSpec : (ctx.withInterval sampled j high).auxCommit.spec =
      ctx.auxCommit.spec :=
    rfl
  have exponentSpec : (ctx.withInterval sampled j high).exponentChecks.spec =
      ctx.exponentChecks.spec := by
    show logicalArgumentProtocolSpec ctx.front.levels ctx.front.sources =
      logicalArgumentProtocolSpec ctx.front.levels ctx.front.sources
    rfl
  simp only [integerFront, integerFrontSpec, exponentSpec]
  rw [append_const_eq auxSpec]
  exact append_const_eq prefixSpec _

/-- **Intervals with the same endpoints give the front the same verifier and honest prover**:
at two sampled sources with the same endpoints and work meter, the front's protocol is the same,
because Rust's sampler reads only the endpoints
(`Composition.Configured.PrimePrice.endpoints_sampled`). The two fronts have the same messages
and challenges without rewriting, since a sampled source's prime choice is one challenge of raw
draws whatever its interval (`primeProtocolSpec_sampled`).
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:150-153` -/
theorem sampled_script {i j : SamplingInterval} (work : SamplerWork) (low : i.low = j.low)
    (high : i.high = j.high) (fits_i : ctx.front.levels.AdmitsSource (.sampled i work))
    (fits_j : ctx.front.levels.AdmitsSource (.sampled j work)) :
    (ctx.withSource (.sampled j work) fits_j).integerFront.script =
      (ctx.withSource (.sampled i work) fits_i).integerFront.script := by
  have same := (endpoints_sampled ctx.front work low high).2
  simp only [integerFront]
  unfold integerFrontBlock
  simp only [primeFieldPrefix, withSource]
  rw [same]
  rfl

/-- **Intervals with the same endpoints give the front the same completeness error**: Rust's
sampler aborts on the same raw draws. -/
theorem withInterval_cErrBound {i : SamplingInterval} {work : SamplerWork}
    (sampled : ctx.source = .sampled i work) (j : SamplingInterval) (low : i.low = j.low)
    (high : i.high = j.high) :
    (ctx.withInterval sampled j high).integerFront.cErrBound =
      ctx.integerFront.cErrBound := by
  rw [integerFront_cErrBound, integerFront_cErrBound]
  show primeAbortProbability (.sampled j work) = primeAbortProbability ctx.source
  rw [sampled]
  simp only [primeAbortProbability, (endpoints_sampled ctx.front work low.symm high.symm).1]

/-- **Intervals with the same endpoints run the same front**: the two contexts have the same
messages and challenges, the same verifier and honest prover as the context with its source
written as the interval `i` (which is `ctx` by `sampled`), and the same completeness error, the
probability that Rust's sampler aborts. Only the soundness price of the prime draw differs.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:150-153` -/
theorem withInterval_integerFront {i : SamplingInterval} {work : SamplerWork}
    (sampled : ctx.source = .sampled i work) (j : SamplingInterval) (low : i.low = j.low)
    (high : i.high = j.high) (fits_i : ctx.front.levels.AdmitsSource (.sampled i work)) :
    (ctx.withInterval sampled j high).integerFront.spec = ctx.integerFront.spec ∧
      (ctx.withInterval sampled j high).integerFront.script =
        (ctx.withSource (.sampled i work) fits_i).integerFront.script ∧
      (ctx.withInterval sampled j high).integerFront.cErrBound =
        ctx.integerFront.cErrBound :=
  ⟨ctx.withInterval_spec sampled j high, ctx.sampled_script work low high fits_i _,
    ctx.withInterval_cErrBound sampled j low high⟩

/-- **The context at the ideal interval moved to the published one**: the same front and work
meter, with the published interval of the same row exponent and choice, which has the same
endpoints and the published prime-count floor. -/
def published (hCount : PublishedPrimeCountBound) {rank : Fin 12} {choice : Fin 5}
    {work : SamplerWork} (ideal : ctx.source = .sampled (idealInterval rank choice) work) :
    Rv64imContext :=
  ctx.withInterval ideal (publishedInterval hCount rank choice) rfl

/-- **The front at the ideal interval runs the front at the published one**: the two contexts
have the same messages and challenges, the same verifier and honest prover as the context with
its source written as the ideal interval (which is `ctx` by `ideal`), and the same completeness
error. The published context carries the useful soundness price, `1/P + 2^(-128)`
for the prime (`Rv64imContext.prefixErrorBound_le_planned`). -/
theorem published_integerFront (hCount : PublishedPrimeCountBound) {rank : Fin 12}
    {choice : Fin 5} {work : SamplerWork}
    (ideal : ctx.source = .sampled (idealInterval rank choice) work)
    (fits : ctx.front.levels.AdmitsSource (.sampled (idealInterval rank choice) work)) :
    (ctx.published hCount ideal).integerFront.spec = ctx.integerFront.spec ∧
      (ctx.published hCount ideal).integerFront.script =
        (ctx.withSource (.sampled (idealInterval rank choice) work) fits).integerFront.script ∧
      (ctx.published hCount ideal).integerFront.cErrBound = ctx.integerFront.cErrBound :=
  ctx.withInterval_integerFront ideal (publishedInterval hCount rank choice) rfl rfl fits

end Rv64imContext

end BinaryJoltQed.Piop.Stages
