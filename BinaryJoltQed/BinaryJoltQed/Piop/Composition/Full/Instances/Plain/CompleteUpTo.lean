import BinaryJoltQed.Piop.Composition.Full.Instances.Plain.Header
import BinaryJoltQed.Piop.Composition.Full.CompleteWithAbort
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Complete

/-!
# Completeness of today's protocol at the projected statement, up to an abort error

The prime sampler of the integer argument can abort, so the epoch-1 protocol is complete up to
the sampler's abort probability. This file states, without proof, the two statements that carry
that error to the plain parts `plainParts projectedMap`, and proves the second from the first.

## Main definitions

* `PlainCompleteTransport`: completeness of the epoch-1 reduction gives completeness of the plain
  parts at the same error, on the honest input of the shape's capacity profile read along the
  statement map.
* `ProjectedPartsCompleteUpTo`: `FullCompleteUpTo` for `plainParts projectedMap` at the epoch-1
  error of the projected shape.

## Main results

* `policyInput_of_honestRun`: the full honest input gives the epoch-1 input at the shape's
  capacity profile, with today's honest sheets.
* `ShapeProjects.policyInput`: the same at every projecting shape, at the projection map.
* `projectedPartsCompleteUpTo_of_transport`: the transport, the selection law and the size law
  give `ProjectedPartsCompleteUpTo`.
* `placementMirrors_completeUpTo`: the same at the concrete placement mirror.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Interactive Interaction
open Spec.Full.Epoch1 (Shape shapeOf TodaySelectionLaw RetainedSelection OutsidePlacement
  TabledParts placementMirrors)
open Schedule (PlainShape)

/-- **Completeness of today's script behind the full witness message, up to an error.**
Unproved. Fix a statement map, a plain shape `s` at which it is `some f`, and an error for each
epoch-1 shape. Suppose the epoch-1 reduction at `s.core` is complete up to `abort s.core` on
the inputs of the profile policy that pins the shape's declared capacities (`Policy.Input`)
under uniformly random challenges. Then the plain parts' reduction at `s` is complete up to the
same error on the full inputs whose honest sheets are such an input at `f x`. This is the
completeness counterpart of `plain_knowledgeSound`.

The policy is the shape's capacities and not the ladder: the full honest input fixes the live
counts and the final PC of the header, and the shape fixes the capacities, which the ladder need
not give.

The two honest provers read the same route: the plain parts' prover reads the record pointers
and the crossing route from its sheets at `f x` (`PlainRoute.honest`), as `binaryJoltProver`
does, while both verifiers run at the public defaults.
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`),
`crates/binary-jolt-prover/src/bitz/bridge/committed.rs::unified_pointers` -/
def PlainCompleteTransport
    (toEpoch1 : ∀ s : Shape, Option (PublicStatement s → Spec.Epoch1.Instance s.core))
    (abort : Spec.Epoch1.Shape → ℝ≥0∞) : Prop :=
  ∀ (s : Shape) (f : PublicStatement s → Spec.Epoch1.Instance s.core), PlainShape s →
    toEpoch1 s = some f →
    (∀ uniform : Choreo.HasUniformChallenges (Epoch1.binaryJoltProtocolSpec s.core),
      (Epoch1.binaryJoltReduction s.core).completeness
        (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
        {input | Epoch1.Policy.Input (.profile s.core.records.capacityOf) input.1.1 input.2}
        Set.univ (abort s.core)) →
    ∀ uniform : Choreo.HasUniformChallenges ((plainParts toEpoch1).spec s),
      ((plainParts toEpoch1).reduction s).completeness
        (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
        {input | Epoch1.Policy.Input (.profile s.core.records.capacityOf) (f input.1.1)
          ((plainParts toEpoch1).sheets s input.1 input.2)} Set.univ (abort s.core)

/-- **Completeness of today's protocol at the projected statement, up to the epoch-1 error.**
The plain parts at the projection satisfy `FullCompleteUpTo` at `SupportFlags.plain`,
with the error `abort s.core` at every lane cursor: on every honest full input `HonestRun` of
every shape that the headline reads, the honest prover convinces the verifier except with
probability at most the epoch-1 error of the projected shape.

`projectedPartsCompleteUpTo_of_transport` proves it from `PlainCompleteTransport projectedMap
abort`, the selection law and the size law of the release rows: the epoch-1 reduction is
complete with error zero at every capacity policy (`Epoch1.Completeness.policyComplete`), and the
full honest input is an epoch-1 input at the shape's capacity profile
(`ShapeProjects.policyInput`).
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def ProjectedPartsCompleteUpTo (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
    (abort : Spec.Epoch1.Shape → ℝ≥0∞) : Prop :=
  FullCompleteUpTo (fun _ => plainParts projectedMap) mirrors SupportFlags.plain
    fun s _ => abort s.core

/-- **The full honest input is an epoch-1 input at the shape's capacity profile.** Take a full
statement `x` at `shapeOf core placement plan` that projects, any input oracle data and a full
witness `w` with the full honest input `HonestRun`. Then today's honest sheets of the projection
after `w.1` steps are an input of the profile policy of the shape's capacities: the run halts
(`haltingSailRun_of_honestRun`), the profile declares the projection's header
(`profileHeader_of_honestRun`), and the sheets encode the run (`Epoch1.honestTable_of_run`).
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`) -/
theorem policyInput_of_honestRun {core : Spec.Epoch1.Shape}
    {placement : _root_.BinaryJoltQed.Full.Placement}
    {plan : Option _root_.BinaryJoltQed.Full.JointPlan}
    (x : PublicStatement (shapeOf core placement plan)) (h : x.Projects)
    (data : (programBundle (shapeOf core placement plan)).Data)
    (w : Spec.Full.Epoch1.Witness (shapeOf core placement plan))
    (honest : HonestRun (Program.committedSupplement fullTyping) (semanticInstance x data) w) :
    Epoch1.Policy.Input (.profile (shapeOf core placement plan).core.records.capacityOf)
      (x.toEpoch1 h) (Epoch1.encodeSheets (x.toEpoch1 h) w.1) := by
  have run : Spec.Epoch1.HaltingSailRun (x.toEpoch1 h) w.1 :=
    haltingSailRun_of_honestRun x h data w honest
  exact ⟨w.1, run, profileHeader_of_honestRun x h data w honest,
    Epoch1.honestTable_of_run (x.toEpoch1 h) w.1 run⟩

/-- **At a projecting shape the full honest input is an epoch-1 input of the projection** at the
shape's capacity profile, with today's honest sheets (`policyInput_of_honestRun`). -/
theorem ShapeProjects.policyInput {s : Shape} (h : ShapeProjects s) (x : PublicStatement s)
    (data : (programBundle s).Data) (w : Spec.Full.Epoch1.Witness s)
    (honest : HonestRun (Program.committedSupplement fullTyping) (semanticInstance x data) w) :
    Epoch1.Policy.Input (.profile s.core.records.capacityOf)
      ((shapeOfStatement h.plain x).toEpoch1 (h.projects x))
      (Epoch1.encodeSheets ((shapeOfStatement h.plain x).toEpoch1 (h.projects x)) w.1) := by
  obtain ⟨core, placement, plan, rfl⟩ : ∃ core placement plan, s = shapeOf core placement plan :=
    ⟨_, _, _, h.plain.eq_shapeOf⟩
  exact policyInput_of_honestRun (shapeOfStatement h.plain x) (h.projects x) data w honest

/-- **Completeness on a set of inputs gives completeness on every smaller set**, at the same
oracle, output relation and error. -/
theorem oracleCompleteness_of_subset {p : OracleProtocolSpec} {StmtIn StmtOut WitIn WitOut : Type}
    {In Out : OracleBundle} {R : OracleReduction p StmtIn In WitIn StmtOut Out WitOut}
    {oracle : StatefulOracle unifSpec (challengeSpec oracleRoles p)}
    {small large : Set ((StmtIn × In.Data) × WitIn)}
    {rel : Set (OracleVerifier.Output StmtOut Out × WitOut)} {ε : ℝ≥0∞}
    (h : R.completeness oracle large rel ε) (sub : small ⊆ large) :
    R.completeness oracle small rel ε :=
  fun stmt wit mem => h stmt wit (sub mem)

/-- **At a projecting shape the plain parts' honest sheets are an epoch-1 input of the
projection** at the shape's capacity profile, on every full honest input
(`ShapeProjects.policyInput`, with the sheets of `plainParts_sheets` at the projection map). -/
theorem ShapeProjects.policyInput_sheets {s : Shape} (h : ShapeProjects s)
    (x : PublicStatement s) (data : (programBundle s).Data) (w : Spec.Full.Epoch1.Witness s)
    (honest : HonestRun (Program.committedSupplement fullTyping) (semanticInstance x data) w) :
    Epoch1.Policy.Input (.profile s.core.records.capacityOf)
      ((shapeOfStatement h.plain x).toEpoch1 (h.projects x))
      ((plainParts projectedMap).sheets s (x, data) w) := by
  rw [plainParts_sheets projectedMap (projectedMap_eq h)]
  exact h.policyInput x data w honest

/-- **The transport gives completeness of today's protocol at the projected statement.** Take an
error for each epoch-1 shape. Under `PlainCompleteTransport projectedMap abort` (unproved), the
selection law and the size law of the release rows, the plain parts at the projection satisfy
`ProjectedPartsCompleteUpTo` at that error.

At every shape that the headline reads the map is the projection
(`ShapeProjects.of_planLayoutAdmitted`). The epoch-1 reduction is complete with error zero on
the inputs of every capacity policy (`Epoch1.Completeness.policyComplete`), so with error
`abort s.core`. The transport carries that to the parts, on the full inputs whose honest sheets
are an epoch-1 input at the shape's capacity profile, and every full honest input is one
(`ShapeProjects.policyInput_sheets`).
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`) -/
theorem projectedPartsCompleteUpTo_of_transport
    {mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors} {abort : Spec.Epoch1.Shape → ℝ≥0∞}
    (transport : PlainCompleteTransport projectedMap abort)
    (selection : TodaySelectionLaw mirrors) (release : PlainReleaseSizes mirrors) :
    ProjectedPartsCompleteUpTo mirrors abort := by
  intro s supported checked _ uniform
  beta_reduce
  have h := ShapeProjects.of_planLayoutAdmitted selection supported checked
    (release s supported checked)
  exact oracleCompleteness_of_subset
    (transport s _ h.plain (projectedMap_eq h)
      (fun _ => OracleReduction.completeness_mono
        (Epoch1.Completeness.policyComplete s.core _ _) (zero_le)) uniform)
    fun input honest => h.policyInput_sheets input.1.1 input.1.2 input.2 honest

/-- **Completeness of today's protocol at the placement mirror, up to the epoch-1 error.** At the
concrete mirror `placementMirrors outside parts`, under the transport (unproved), the size law of
the release rows (`PlainReleaseSizes`) and the retained agreement (`RetainedSelection`, which
gives the selection law by `todaySelectionLaw_placementMirrors`).
`crates/binary-jolt-prover/src/prover.rs:531` (`prove`) -/
theorem placementMirrors_completeUpTo (outside : OutsidePlacement) (parts : TabledParts)
    {abort : Spec.Epoch1.Shape → ℝ≥0∞}
    (transport : PlainCompleteTransport projectedMap abort)
    (release : PlainReleaseSizes (placementMirrors outside parts))
    (retained : RetainedSelection (placementMirrors outside parts)) :
    ProjectedPartsCompleteUpTo (placementMirrors outside parts) abort :=
  projectedPartsCompleteUpTo_of_transport transport
    (Spec.Full.Epoch1.todaySelectionLaw_placementMirrors retained) release

end BinaryJoltQed.Piop.Composition.Full
