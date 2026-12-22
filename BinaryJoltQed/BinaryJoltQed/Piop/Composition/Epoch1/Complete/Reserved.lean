import BinaryJoltQed.Piop.Composition.Defs.Epoch1.Honest
import BinaryJoltQed.Piop.Composition.Defs.Epoch1.Protocol
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SparseReport
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage.Sum

/-!
# Completeness of the epoch-1 PIOP with an M reservation

These statements cover shapes whose placement reserves an M table
(`s.placement.integer ≠ none`). The wire after the sheet message is
`CommonSchedule.reservedSpec`. On it the verifier runs the BitZ front and the sparse draw. It
then runs the joint outer batch, M coverage, the grouped slots, the cycle join and the integer
suffix.

The public verifier `PublicVerifier.defaultRun` fixes the M record pointer to zero and the
crossing route to `UnreservedVerifier.zeroRoute`. Its checks do not read either choice. The
honest prover, however, computes the slot and cycle messages from the cycle of each active M
record and each active crossing record. A prover built from the default verifier would use the
wrong cycles. The honest prover here therefore reads the cycles from the sheets it sends,
as Rust does. `RoutedProver.reduction` does the same for crossings on the branch without M.

## Main definitions

* `mPointerAt` reads the cycle of each decoded M record from the sheets.
* `NamesCycles` says that a pointer and a route agree with the cycles of every active M
  record and every active crossing record.
* `routedProver` and `routedReduction`: the honest prover at the cycles read from the sheets,
  with the public verifier.

## Main results

One statement per honest piece of the reserved branch:

* `FrontPasses`: the BitZ front.
* `SparseProloguePasses`: the sparse draw.
* `ArithmeticPasses`: the sparse arithmetic members in the joint outer batch.
* `MProviderHonest`: the M provider in the slot prefix and the cycle join.

The branch as a whole:

* `ReservedLocalComplete`: perfect completeness of `PublicVerifier.run π ρ` when `π` and `ρ`
  agree with the active cycles.
* `ReservedDecisionTransport`: the public decision does not depend on `π` or `ρ`.
* `ReservedPolicyComplete` and `ReservedComplete`: zero completeness error of
  `routedReduction` for every capacity policy and for the ladder.

`Proofs/Honest/Epoch1/Reserved/` states these as theorems.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness

open Interactive Interaction OracleComp Verifier.Transcript
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open CrossingRegistration CrossingRegistration.IntegerHost
open UnreservedVerifier (Route)
open Integer Integer.Bridge
open Integer.Records (SparseOutput SparseChecksHold sparseDraw updateOutput)

variable {s : Shape}

/-! ### The cycles named by the sheets -/

/-- **The M record pointer of the honest prover.** At rank `rank` it returns the cycle stored
in the `rank`-th decoded M record. Past the active records it returns zero.

Read `i.frame.decodeInteger sheets` as the list of active M records in rank order. The
verifier's decoder reads them from the pointer columns. No check reads a value past the end.
Any constant would therefore do there.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record` -/
def mPointerAt (i : Instance s) (sheets : s.Sheets) (rank : ℕ) : ℕ :=
  (((i.frame.decodeInteger sheets)[rank]?).map (·.cycle)).getD 0

/-- **A pointer and a route agree with the active cycles.** The pointer `π` returns the cycle
of every active M record. The route `ρ` returns the cycle of every active crossing record.

The crossing condition ranges over the occupied crossing families and the ranks below their
census count. `RunSlots.routeAt i sheets f g` is the cycle stored at rank `g` of family `f`.
Padding ranks are left free because no pushed weight reads them.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
structure NamesCycles (i : Instance s) (sheets : s.Sheets) (π : ℕ → ℕ) (ρ : Route) : Prop where
  /-- At every active M rank the pointer is the stored cycle. -/
  records : ∀ rank < (i.frame.decodeInteger sheets).length, π rank = mPointerAt i sheets rank
  /-- At every active crossing rank the route is the stored cycle. -/
  crossings : ∀ f ∈ Reduce.Ports.occupiedFamilies (portGeometry i.frame),
    ∀ g < (i.frame.census f).live, ρ f g = RunSlots.routeAt i sheets f g

/-- **The honest prover reads its cycles from the sheets it sends.** It runs the prover of
`PublicVerifier.run` at the M pointer `mPointerAt i w`. Its crossing route is
`RunSlots.routeAt i w`. It fixes both before the first message.

Only the prover depends on the sheets `w`. On the branch without M the M pointer is unused,
and this is the prover of `RoutedProver.reduction`.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
def routedProver :
    OracleProver (PublicVerifier.spec s) (Instance s) .empty s.Sheets Unit .empty Unit :=
  fun i d w => Choreo.oracleProver
    (PublicVerifier.run (mPointerAt i w) (RunSlots.routeAt i w)) i d w

/-- **The honest prover with the public verifier.** The verifier is that of
`binaryJoltReduction`, built from `PublicVerifier.defaultRun`. It has no access to the
prover's cycles.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def routedReduction :
    OracleReduction (PublicVerifier.spec s) (Instance s) .empty s.Sheets Unit .empty Unit where
  prover := routedProver
  verifier := Choreo.oracleVerifier PublicVerifier.defaultRun

/-! ### The honest pieces -/

/-- **The honest BitZ front passes.** On sheets in the front's input language, every run of
the selected BitZ front accepts. It returns the same sheets and true claims for the split.

Read `SparseReport.selected input valid arithmetic` as the front that the verifier picks.
The level count chooses one or several exponent levels. The prime plan chooses a fixed or a
sampled prime.
`obs.2.2 = some obs.2.1.1` says that the verifier accepts the prover's claim. The claim's
datum, projected to the original sheets, is the input `data`. With the auxiliary payload it
lies in the stage's output language. The input language holds on honest sheets. The epoch-5
definitions of the four fronts are reused unchanged.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def FrontPasses : Prop :=
  ∀ (input : FrontPacking) (valid : input.ReaderValid) (arithmetic : input.Arithmetic)
    (data : (input.front valid arithmetic).stage.bundle.Data),
    ((), data) ∈ (input.front valid arithmetic).stage.inputLanguage →
    ∀ obs ∈ support ((SparseReport.selected input valid arithmetic).first.jointRunAux () data true),
      obs.2.2 = some obs.2.1.1 ∧
        (SparseReport.selected input valid arithmetic).queries.original.f obs.2.1.1.2 = data ∧
        (obs.2.1.1.1, (SparseReport.selected input valid arithmetic).queries.extend obs.2.1.1.2) ∈
          (input.front valid arithmetic).stage.outputLanguage

/-- **The sparse draw passes.** For every draw, the sparse draw accepts, keeps the oracle data
and appends the draws to the stage.

Read the input relation as the single pair `(earlier, data)`. The output relation says the
claim is `updateOutput earlier count draws` with the same data, for some draws. The draw has no
check. Therefore no premise is needed.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::verify` -/
def SparseProloguePasses : Prop :=
  ∀ (Stage : Type) (B : OracleBundle) (count : ℕ) (earlier : Stage) (data : B.Data),
    Choreo.PerfectlyComplete (sparseDraw Stage B count) {x | x.1 = (earlier, data)}
      {y | ∃ draws, y.1 = (updateOutput earlier count draws, data)}

/-- **The honest arithmetic members pass the joint outer batch.** For every outer draw, the
joint outer batch accepts the honest messages. It keeps the oracle data.

Read `Prologue.ofSparse queries split draw` as the sparse arithmetic members at the sparse
draw. The outer batch hosts them beside the machine's lane check.
* The lane premise makes the native claim zero. The machine rows give it on honest sheets.
* The output-language premise says that the front's claims for `split` are true.
* The record premise says that each active M record satisfies its comparison and sign checks.
The last two make every sparse member's claim true.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
def ArithmeticPasses : Prop :=
  ∀ {B : OracleBundle} {front : CommittedFront} {queries : FrontOracles B front.stage}
    (setup : FrontSetup front queries) (earlier : front.stage.Stage) (split : front.stage.Split)
    (draw : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount)
    (data : B.Data),
    (∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (jointWitness setup.placed data) row cycle = 0) →
    ((earlier, split), queries.extend data) ∈ front.stage.outputLanguage →
    (∀ opcode index, index < front.stage.plan.layout.counts opcode →
      SparseChecksHold opcode
        (front.stage.plan.recordsOf (front.stage.witness (queries.extend data).1) opcode index)) →
    ∀ obs ∈ support ((CoverageJoin.joint setup (Prologue.ofSparse queries split draw)).jointRunAux
      () data true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = data

/-- **The honest M provider passes the slot prefix and the cycle join.** For every coverage
draw, M's gather residuals sum to zero. For every slot and cycle point, M's source values are
the true sources.

Read `mProvider` as the provider that `fromM` registers first in the cycle join. Its gathers
push M's gather weights through the record table at `pointer`.
* `PointersAgree` says that `pointer` returns the cycle of every active M record.
  `NamesCycles` gives it on honest sheets.
* `VirtualAgreesWithTrace` says that each virtual source reads the trace at that cycle.
* `WeightsOnLive` says that the gather weights vanish off the active records.
* `coverageSumLanguage` says that the coverage values sum to the weighted claims.
The residual sum is the M part of the slot prefix's input claim. `NativeValuesAgree` says
that the native openings are true. Then the cycle join's terminal reads true sources.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def MProviderHonest : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (pointer : ℕ → ℕ) (data : O.Data),
    PointersAgree view data pointer → VirtualAgreesWithTrace view data →
    (∀ source, WeightsOnLive view.live (gatherWeight view.registration view.live
      coverage.membershipPoint coverage.coefficients source)) →
    (coverage, data) ∈ coverageSumLanguage view →
    let provider := mProvider view (gatherWeight view.registration view.live
      coverage.membershipPoint coverage.coefficients) coverage.gatherValues pointer
    (provider.gathers.map fun g => g.residual view.logT data).sum = 0 ∧
      ∀ bitPoint cyclePoint native, NativeValuesAgree view data bitPoint cyclePoint native →
        provider.SourcesAgree data bitPoint cyclePoint native

/-! ### The reserved branch -/

/-- **Completeness at the stored cycles.** Suppose `π` and `ρ` agree with the active cycles
of the honest sheets. Then every run of `PublicVerifier.run π ρ` on an honest input accepts.

Read the input relation as a policy input whose active cycles agree with `π` and `ρ`. Active
crossing records are allowed. `Set.univ` imposes no condition on the output.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def ReservedLocalComplete : Prop :=
  ∀ s : Shape, s.placement.integer ≠ none →
    ∀ (policy : CapacityPolicy) (π : ℕ → ℕ) (ρ : Route),
      Choreo.PerfectlyComplete (PublicVerifier.run (s := s) π ρ)
        {x | Policy.Input policy x.1.1 x.2 ∧ NamesCycles x.1.1 x.2 π ρ} Set.univ

/-- **The public decision ignores the pointer and the route.** On every transcript, the
verifier of `PublicVerifier.run π ρ` decides as the public verifier does.

Read `decisionOn` as the verdict together with the output. The equation holds on every
transcript, including rejected ones. It compares verifiers, not provers.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
def ReservedDecisionTransport : Prop :=
  ∀ s : Shape, s.placement.integer ≠ none →
    ∀ (π : ℕ → ℕ) (ρ : Route) (i : Instance s) (d : OracleBundle.empty.Data)
      (tr : OracleTranscript (PublicVerifier.spec s)),
      (Choreo.oracleVerifier (PublicVerifier.run π ρ)).decisionOn (i, d) tr =
        (Choreo.oracleVerifier PublicVerifier.defaultRun).decisionOn (i, d) tr

/-- **Completeness with an M reservation for every capacity policy.** The honest prover
succeeds with probability one on every policy input.

Read the statement as ArkLib completeness with error zero for every stateful challenge
oracle. The prover reads its cycles from the sheets. The verifier is the public one.
`crates/binary-jolt-prover/src/family/capacity.rs::CapacityRule::round` -/
def ReservedPolicyComplete : Prop :=
  ∀ s : Shape, s.placement.integer ≠ none →
    ∀ (policy : CapacityPolicy)
      (oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s))),
      (routedReduction (s := s)).completeness oracle
        {x | Policy.Input policy x.1.1 x.2} Set.univ 0

/-- **Completeness with an M reservation.** The honest prover succeeds with probability one
on every honest input with the ladder header.

Read the input relation as that of `BinaryJoltComplete`. The verifier is that of
`binaryJoltReduction`. The prover differs from the bundled one only in the cycles it reads.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
def ReservedComplete : Prop :=
  ∀ s : Shape, s.placement.integer ≠ none →
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles (PublicVerifier.spec s)),
      (routedReduction (s := s)).completeness oracle
        {x | Nonempty (HonestProverInput x.1.1 x.2)} Set.univ 0

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness
