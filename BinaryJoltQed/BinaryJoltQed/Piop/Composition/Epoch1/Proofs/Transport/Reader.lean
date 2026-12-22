import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Transport.Exchange
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.VerifierAttachment

/-!
# Evaluation of the public reader at arbitrary pointers

The arithmetic reader, sparse draw, joint report and coverage draw are common
prefixes. Each prefix passes the actual returned datum to both continuations.

## Main results

* `decisionOn_run_eq_defaultRun` shows that the verifier decides the same way at every choice
  of pointers. The completeness proofs pair the honest prover with the verifier at the public
  defaults through it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier

open Interactive Interaction PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open UnreservedVerifier (Route)
open CrossingRegistration
open CrossingRegistration.IntegerHost
open private CoverageJoin.bind_eval CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

private theorem bind_congr {B C : OracleBundle} {X : Type} {s t : OracleProtocolSpec}
    (first : Script B C X s) (l r : X → Script C .empty Unit t)
    (same : ∀ x d tr, (l x).eval d tr = (r x).eval d tr)
    (d : B.Data) (tr : OracleTranscript (FreeM.append s fun _ => t)) :
    (first.bind l).eval d tr = (first.bind r).eval d tr := by
  let cut := Generic.Transcript.split s (fun _ => t) tr
  let q := first.eval d cut.1
  exact (CoverageJoin.bind_eval first l d tr).trans
    ((congrArg (fun z : RunSlots.Outcome => (q.1 ++ z.1, z.2))
      (same q.2.1 q.2.2 cut.2)).trans (CoverageJoin.bind_eval first r d tr).symm)

private theorem align_congr {B : OracleBundle} {s t : OracleProtocolSpec} (e : s = t)
    (l r : Script B .empty Unit s) (same : ∀ d tr, l.eval d tr = r.eval d tr)
    (d : B.Data) (tr : OracleTranscript t) :
    (CoverageJoin.align e l).eval d tr = (CoverageJoin.align e r).eval d tr := by
  subst t
  exact same d tr

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1600000 in
private theorem sparse_eq {input : FrontPacking} {valid : input.ReaderValid}
    {arithmetic : input.Arithmetic}
    (host : input.Host valid arithmetic (SparseReport.selected input valid arithmetic).queries)
    (π π' : ℕ → ℕ) (ρ σ : Route)
    (seed : (SparseReport.selected input valid arithmetic).bundle.Data)
    (d : (input.front valid arithmetic).stage.bundle.Data)
    (tr : OracleTranscript (SparseReport.moves host).spec) :
    (SparseReport.run host π ρ seed).eval d tr =
      (SparseReport.run host π' σ seed).eval d tr := by
  unfold SparseReport.run
  refine bind_congr _ _ _ ?_ d tr
  intro result
  unfold SparseReport.afterSplit
  refine bind_congr _ _ _ ?_
  intro sparse
  unfold SparseReport.afterDraw
  refine bind_congr _ _ _ ?_
  intro output
  unfold ReboundCoverage.afterReport
  refine align_congr _ _ _ ?_
  unfold ReboundCoverage.bindCoverage
  refine bind_congr _ _ _ ?_
  intro cov data tail
  let r := host.setup.rebind result.2 sparse output
  let fit := CoverageJoin.reboundShape host.setup (CoverageJoin.host_configuration host)
    result.2 sparse output
  exact CoveredCycles.afterCoverage_eval_pointers r.layout fit cov r.certificate r.access seed
    (π, ρ) (π', σ) data tail

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem eval_eq {s : Shape} (π : ℕ → ℕ) (ρ : Route) (i : Instance s)
    (d : OracleBundle.empty.Data) (tr : OracleTranscript (spec s)) :
    (run π ρ i).eval d tr = (defaultRun i).eval d tr := by
  let π' := fun _ : ℕ => 0
  let σ := UnreservedVerifier.zeroRoute
  by_cases off : s.placement.integer = none
  · exact (run_off_eval π ρ i d tr off).trans
      ((RouteCycles.run_eq off i ρ σ (d, tr.1)
        (WireShape.pull i (GroupedSlots.pull (rest_off off) tr.2))).trans
        (run_off_eval π' σ i d tr off).symm)
  · let k := input off i
    let t := CommonSchedule.pull off k (GroupedSlots.pull (rest_on off) tr.2)
    exact (run_reserved_eval π ρ i d tr off).trans
      ((sparse_eq k.host π π' ρ σ k.seed (k.read tr.1) t).trans
        (run_reserved_eval π' σ i d tr off).symm)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- **The verifier ignores the pointers.** Fix M pointers `π` and a crossing route `ρ`. On every
transcript, the verifier at `π` and `ρ` decides as the verifier at the public defaults.

Read `decisionOn (i, d) tr` as the verdict and the output on the full transcript `tr`. The
honest prover of `binaryJoltReduction` runs `run` at the pointers of its sheets, while the
verifier runs `defaultRun`. This equality connects the two. Without an integer reservation
it follows from `RoutedProver.decision_eq` and `run_off_cast`.

With a reservation it holds for the same reason. Both sides use one host `input on i`, which
reads no pointer. The two sides differ only in the `π` and `ρ` passed to `SparseReport.run`.
These set the honest gather values, while every check reads the reported values, as in
`RouteCycles.run_eq`.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
theorem decisionOn_run_eq_defaultRun {s : Shape} (π : ℕ → ℕ) (ρ : Route) (i : Instance s)
    (d : OracleBundle.empty.Data) (tr : OracleTranscript (spec s)) :
    (Choreo.oracleVerifier (run (s := s) π ρ)).decisionOn (i, d) tr =
      (Choreo.oracleVerifier (defaultRun (s := s))).decisionOn (i, d) tr := by
  refine (Choreo.oracleVerifier_decisionOn_eq (run π ρ) i d tr).trans ?_
  refine Eq.trans ?_ (Choreo.oracleVerifier_decisionOn_eq defaultRun i d tr).symm
  exact congrArg (fun r : CrossingRegistration.RunSlots.Outcome =>
    if r.1.all Choreo.VerifierCheck.holds then some (r.2.1, r.2.2) else none)
    (eval_eq π ρ i d tr)

end BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier
