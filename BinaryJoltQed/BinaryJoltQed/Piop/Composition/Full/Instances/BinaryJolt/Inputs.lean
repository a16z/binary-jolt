import BinaryJoltQed.Piop.Composition.Full.Instances.Plain.CompleteUpTo
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.LedgerParts
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Path
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.ShapeWires
import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.Addons
import BinaryJoltQed.Piop.Composition.Full.Spine.Objects
import BinaryJoltQed.Piop.Composition.Full.HeadlineCorollaries
import BinaryJoltQed.Piop.Composition.Full.Interface.RunProjection

/-!
# The inputs of the full protocol, and its hosted half

The full protocol is one value read by shape (`FullProtocolParts.byShape`). This file holds the
inputs of that value that no module makes concrete yet (`BinaryJoltInputs`), the hosted half
that covers every shape that is not plain (`BinaryJoltInputs.hostedParts`), and the facts about
the hosted half that the top statements read: the path facts `HostedPath`, knowledge soundness
`HostedSound` and completeness `HostedCompleteUpTo`. Rust runs one verifier for every shape
(`crates/binary-jolt-verifier/src/verifier.rs:78-100`, `verify_body`).

## Main definitions

* `FullProtocolParts.byShape`: the parts that read every field at `s` from the parts `Q s`.
* `HostedInputs`, `HostedInputs.objects`: the hosted half's inputs and its host objects.
* `HostedInputs.batches`: the host batches, which run the inputs' stage scripts
  (`hostedBatches`).
* `BinaryJoltInputs`: everything the value takes that no module makes concrete yet.
* `BinaryJoltInputs.addonStages`: the add-on stages, from the add-ons' slots.
* `BinaryJoltInputs.hostedParts`: the hosted half.
* `BinaryJoltInputs.HostedPath`, `BinaryJoltInputs.HostedSound`,
  `BinaryJoltInputs.HostedCompleteUpTo`: the hosted half's path facts, knowledge soundness and
  completeness at every admitted shape that is not plain.

## Main results

* `FullProtocolParts.HostedAt.pathErrorLeAt`: the path bound at one shape of hosted parts, from
  `spanPricedBy_of_reduction`.
* `BinaryJoltInputs.reductionBatchHasShape`: the stage `reduce.cycles` is the cycle reduction.
* `BinaryJoltInputs.StagesRun.wire`, `BinaryJoltInputs.HostedPathAt.exact`,
  `BinaryJoltInputs.closePricedBy`: the wires, exact pricing and closing price of the host
  batches, from `hostedBatches_wireIs`, `hostedLayout_segs_exact` and
  `hostedBatches_close_pricedBy`.
* `BinaryJoltInputs.hostedAt_of_hostedPathAt`: header admission and the path facts make the
  hosted half run the layout.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape slotSpanLogBits RetainedSelection OutsidePlacement TabledParts
  placementMirrors)
open Schedule (PlainShape Stage HostBatches Extensions SlotAccess Step guardedStep fullWire)
open Reduce.Cycles (reduceCyclesProtocolSpec)
open Integer (PublishedPrimeCountBound LaneCursor)

/-! ### Parts chosen by shape -/

namespace FullProtocolParts

/-- **The parts that read every field at the shape `s` from the parts `Q s`.** Each top statement
at `s` is then the statement of `Q s` at `s` (`byShape_rbrKnowledgeSoundAt_iff`). -/
def byShape (Q : Shape → FullProtocolParts) : FullProtocolParts where
  Route s := (Q s).Route s
  defaultRoute s := (Q s).defaultRoute s
  honestRoute s := (Q s).honestRoute s
  Carried s := (Q s).Carried s
  batches s := (Q s).batches s
  extensions s := (Q s).extensions s
  wireSpan s := (Q s).wireSpan s
  sheets s := (Q s).sheets s
  ledgerParts s := (Q s).ledgerParts s

variable (Q : Shape → FullProtocolParts) (s : Shape)

/-- Knowledge soundness at `s` of the chosen parts is that of `Q s`. -/
theorem byShape_rbrKnowledgeSoundAt_iff :
    (byShape Q).RbrKnowledgeSoundAt s ↔ (Q s).RbrKnowledgeSoundAt s :=
  Iff.rfl

/-- The path bound at `s` of the chosen parts is that of `Q s`. -/
theorem byShape_pathErrorLeAt_iff : (byShape Q).PathErrorLeAt s ↔ (Q s).PathErrorLeAt s :=
  Iff.rfl

end FullProtocolParts

/-- **A plain shape is supported at the plain flags**: it has a public program, no advice and no
add-on beyond M and Zicclsm. -/
theorem supportedShape_plain_of_plainShape {s : Shape} (plain : PlainShape s) :
    SupportedShape SupportFlags.plain s := by
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_, fun h => ?_⟩
  · rw [plain.publicProgram] at h
    cases h
  · rw [plain.noAdvice] at h
    cases h
  · exact absurd (plain.zbc.symm.trans h) Bool.false_ne_true
  · exact absurd (plain.xgf128.symm.trans h) Bool.false_ne_true
  · exact absurd (plain.xkeccak.symm.trans h) Bool.false_ne_true
  · exact absurd (plain.xbigint.symm.trans h) Bool.false_ne_true

/-! ### The path bound at one shape of hosted parts -/

/-- **Hosted parts meet the path bound at the shape where they run the layout**: the fields of
`HostedAt` are the premises of `spanPricedBy_of_reduction` at `s`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:204` (the joint draw),
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem FullProtocolParts.HostedAt.pathErrorLeAt {P : FullProtocolParts} {L : HostLayout}
    {s : Shape} (h : P.HostedAt L s) : P.PathErrorLeAt s :=
  FullProtocolParts.pathErrorLeAt_of_pricedBy (spanPricedBy_of_reduction (L.view s) (L.shape s)
    (P.ledger s) s.derivedFacts s (P.batches s) (P.extensions s) (L.segs s) (L.tail s) h.batch
    h.wire h.exact h.close h.ledger_eq h.span_eq)

/-- **A stage that is not an extension does not read the extensions**: it is the host's step,
guarded by its condition. -/
theorem Schedule.guardedStep_of_not_extension {I : Type} {B : OracleBundle} {σ : Type}
    (facts : Schedule.DerivedFacts) (s : Shape) (host : HostBatches I B σ)
    (ext ext' : Extensions I B σ) {st : Stage} (h : st.isExtension = false) :
    guardedStep facts s host ext st = guardedStep facts s host ext' st := by
  simp only [guardedStep, Schedule.stageStep, h, Bool.false_eq_true, ite_false]

/-! ### The inputs -/

/-- **The inputs of the hosted half that fix its host objects**: the routes, the carried values,
the sheets, the layout's inputs, the scripts of the host's stages, and the host objects and their
readers that no module defines.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
structure HostedInputs where
  /-- The prover's hidden choices at a hosted shape, such as record pointers. Concrete once the
  host batches are Rust's stage functions, which fix what they read from the prover. -/
  Route : Shape → Type
  /-- The route at which the verifier runs. It must change no public step. -/
  defaultRoute : (s : Shape) → Route s
  /-- The honest prover's route, read from the input and the witness. -/
  honestRoute : (s : Shape) → FullInput s → Spec.Full.Epoch1.Witness s → Route s
  /-- The value each hosted stage hands to the next. -/
  Carried : Shape → Type
  /-- The honest trace sheets at a hosted shape. Concrete once the hosted placement of the run's
  records is modelled. `crates/binary-jolt-prover/src/prover.rs:532` (`prove`) -/
  sheets : (s : Shape) → FullInput s → Spec.Full.Epoch1.Witness s → TraceSheets s
  /-- The ledger dimensions with no closed form here (`LedgerPartsParams`): the link-address
  degrees, the Keccak port claims, the native Xbigint endpoints and the Xbigint family claims.
  Concrete once Lean computes the port plan and the BitZ levels. -/
  ledger : LedgerPartsParams
  /-- The cycle reduction's admitted context, with the shape's trace exponent and chunk widths,
  its table view and batch shape. Concrete once the admitted context is computed from the
  statement. `crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
  reduction : ReductionInputs
  /-- The inputs of the layout's segments that the shape does not give, and the port batch's
  wire. The front's and the outer batch's inputs are built from the shape
  (`ShapeWireInputs.wires`). Concrete once the port plan and the stage dimensions are computed
  from the shape. -/
  wireInputs : ∀ s, ShapeWireInputs s
  /-- The scripts of the host's stages at each shape (`HostScripts`), at the shape's ledger at
  Rust's ledger parts. The library's scripts run `reduce.cycles`, `crossing.weights`,
  `product.reads` and `open.columns`; every other stage's scripts are typed by its segments in the
  host layout, so they fix its wire and leave its checks free. Concrete once each of those stages
  is written as Rust's stage function.
  `crates/binary-jolt-verifier/src/verifier.rs:78-100` (`verify_body`) -/
  scripts : ∀ s, HostScripts (Route s × PublicStatement s) (Carried s) s
    (s.ledgerShape (s.ledgerInputs (rustLedgerParts ledger s))) reduction
    ((wireInputs s).wires (s.ledgerShape (s.ledgerInputs (rustLedgerParts ledger s))))
  /-- The fields of the host objects that no module defines: the transcript, the draws, what
  the core certifies and the values that add-ons hand to the host (`Spine.HostParts`). -/
  host : Spine.HostParts
  /-- The reader of the host's transcript from the moves of the stages run so far. Concrete once
  the host batches are Rust's stage functions, whose messages and draws fix the transcript.
  `crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
  decode : (s : Shape) → PublicStatement s → List StageMoves → host.Transcript s
  /-- The reader of the values the host exposes to add-ons at each position, from the moves of
  the stages run so far. Concrete once the host batches are Rust's stage functions. -/
  expose : (s : Shape) → (p : HostPosition) → List StageMoves → host.Draws s p

namespace HostedInputs

variable (h : HostedInputs)

/-- **The stage wires of the hosted half**: the inputs' segment inputs, with the front's and the
outer batch's inputs built from the shape's ledger at Rust's ledger parts
(`ShapeWireInputs.wires`). -/
abbrev wires (s : Shape) : StageWires s :=
  (h.wireInputs s).wires (s.ledgerShape (s.ledgerInputs (rustLedgerParts h.ledger s)))

/-- **The host batches of the hosted half**: the stage scripts of the inputs at each shape
(`hostedBatches`). The closing script is the scripts' `finish`, which draws nothing.
`crates/binary-jolt-verifier/src/verifier.rs:78-100` (`verify_body`) -/
def batches (s : Shape) :
    HostBatches (h.Route s × PublicStatement s) (committedBundle s) (h.Carried s) :=
  hostedBatches (h.scripts s)

/-- **The parts with no add-on stage.** They carry the routes and sheets that the host objects
read. -/
def seed : FullProtocolParts where
  Route := h.Route
  defaultRoute := h.defaultRoute
  honestRoute := h.honestRoute
  Carried := h.Carried
  batches := h.batches
  extensions _ _ := Step.pass
  wireSpan _ := unitSpan oracleRoles _
  sheets := h.sheets
  ledgerParts := rustLedgerParts h.ledger

/-- **The host objects of the hosted half**: committed oracles `committedBundle`, the inputs'
routes, and the host parts. The add-ons' slots are stated over them. -/
abbrev objects : HostObjects :=
  Spine.fullHostObjects h.seed h.host

end HostedInputs

/-- **What the full protocol takes that no module makes concrete yet.** The plain half is
concrete. These fields are the placement mirror, the hosted half's inputs, the add-ons' slots
and where the carried value keeps them, and the image and advice stages.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
structure BinaryJoltInputs where
  /-- The M placement outside today's scope. Concrete once Lean models Rust's joint placement of
  the crossing prefix and of the Xbigint classes.
  `crates/binary-jolt-verifier/src/statement/integer.rs:119-170` (`prefix_entries`),
  `crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
  outside : OutsidePlacement
  /-- The planner callbacks of the mirror: the prime choice, the pricing and the plan fields.
  Concrete once Lean models the planner's tables.
  `crates/binary-jolt-verifier/src/admission/descriptor/joint.rs:190` (`joint_shape`) -/
  tabled : TabledParts
  /-- The hosted half's routes, batches, sheets, layout inputs and host objects. -/
  hosted : HostedInputs
  /-- The slots of the add-ons with exchanges (`AddonSlots`). -/
  addons : AddonSlots hosted.objects
  /-- Where the carried value keeps each add-on's transcript and results. Concrete once the host
  batches fix the carried value. -/
  access : ∀ s a, SlotAccess hosted.objects (addons.contents a) s (hosted.Carried s)
  /-- The image of a committed program and the advice stages. Concrete once those stages are
  written as Rust's stage functions.
  `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:100` (`draw_records`) -/
  imageAdvice : (s : Shape) →
    Extensions (hosted.Route s × PublicStatement s) (committedBundle s) (hosted.Carried s)

namespace BinaryJoltInputs

variable (inp : BinaryJoltInputs) (s : Shape)

/-- **The placement mirror of the inputs.** -/
abbrev mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors :=
  placementMirrors inp.outside inp.tabled

/-- **The host layout at Rust's ledger parts.** -/
abbrev layout : HostLayout :=
  hostedLayout (rustLedgerParts inp.hosted.ledger) inp.hosted.reduction inp.hosted.wires

/-- **The full ledger of a hosted shape**, at Rust's ledger parts. -/
abbrev ledgerAt : Ledger.Full.FullShape :=
  s.ledgerShape (s.ledgerInputs (rustLedgerParts inp.hosted.ledger s))

/-- **The add-on stages of the hosted half**: the add-ons' slots at the inputs' places in the
carried value, with the inputs' image and advice stages (`AddonSlots.stages`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`) -/
def addonStages : Extensions (inp.hosted.Route s × PublicStatement s) (committedBundle s)
    (inp.hosted.Carried s) :=
  inp.addons.stages s (inp.access s) (inp.imageAdvice s)

/-- **The add-on stages run the layout's stages at `s`.** Every extension stage of the body,
which runs the add-ons' slots and the image and advice stages (`addonStages`), has the layout's
segments as its wire. Unproved: the Xbigint slots and the image and advice stages are inputs.
The host stages need no such fact (`StagesRun.wire`). -/
structure StagesRun : Prop where
  /-- Every extension stage of the body has the layout's segments as its wire. -/
  addons : ∀ st ∈ Stage.body, st.isExtension = true →
    (guardedStep s.derivedFacts s (inp.hosted.batches s) (inp.addonStages s) st).toRawStep.WireIs
      ((inp.layout.segs s st).map Prod.snd)

/-- **The stage `reduce.cycles` is the cycle reduction at the ledger's trace length**
(`hostedBatches_reductionBatchHasShape`). The layout's admitted context has the shape's trace
exponent (`ReductionInputs.logT_eq`), which is the ledger's.
`crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
theorem reductionBatchHasShape :
    ReductionBatchHasShape (inp.layout.view s) (inp.layout.shape s) (inp.ledgerAt s)
      (inp.hosted.batches s) :=
  hostedBatches_reductionBatchHasShape (inp.hosted.scripts s) rfl

variable {inp s} in
/-- **Every body stage but `reduce.cycles` has the layout's segments as its wire.** A host stage
runs the inputs' scripts, whose wire is the layout's segments by their type
(`hostedBatches_wireIs`); an extension stage has it by `StagesRun.addons`. -/
theorem StagesRun.wire (h : inp.StagesRun s) : ∀ st ∈ Stage.body, st ≠ .reduceCycles →
    (guardedStep s.derivedFacts s (inp.hosted.batches s) (inp.addonStages s) st).toRawStep.WireIs
      ((inp.layout.segs s st).map Prod.snd) := by
  intro st mem red_ne
  cases ext : st.isExtension
  · rw [Schedule.guardedStep_of_not_extension _ _ _ _
      (hostedExtensions (inp.hosted.scripts s)) ext]
    exact hostedBatches_wireIs (rustLedgerParts inp.hosted.ledger) inp.hosted.wires
      (inp.hosted.scripts s) st mem red_ne
  · exact h.addons st mem ext

open Classical in
/-- **The span map of the hosted half**: the joint span on the cycle reduction and the unit span
elsewhere, where the batches run the layout (`reductionWireSpan`); the unit span where they do
not, which no statement reads.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:168` (the family draws) -/
def hostedSpan :
    SpanMap (fullWire s.derivedFacts s (inp.hosted.batches s) (inp.addonStages s)) :=
  if h : inp.StagesRun s then
    reductionWireSpan (inp.layout.view s) (inp.layout.shape s) (inp.ledgerAt s) s.derivedFacts s
      (inp.hosted.batches s) (inp.addonStages s) (inp.layout.segs s)
      (inp.reductionBatchHasShape s) h.wire
  else unitSpan oracleRoles _

/-- **The hosted half**: the stage table at the inputs' batches and add-on stages, with Rust's
ledger parts and the span map `hostedSpan`.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
def hostedParts : FullProtocolParts where
  Route := inp.hosted.Route
  defaultRoute := inp.hosted.defaultRoute
  honestRoute := inp.hosted.honestRoute
  Carried := inp.hosted.Carried
  batches := inp.hosted.batches
  extensions := inp.addonStages
  wireSpan := inp.hostedSpan
  sheets := inp.hosted.sheets
  ledgerParts := rustLedgerParts inp.hosted.ledger

/-- **The facts of the path bound that the hosted half does not give by construction.** At `s`
the add-on stages run the layout's stages (`StagesRun`), and the layout's segment inputs agree
with the shape's ledger where the shape does not fix them, so that each segment other than the
reduction's draws exactly its rows on every path (`HostedPathAt.exact`). The front's and the
outer batch's inputs are built from the shape (`ShapeWireInputs.wires`), so their agreement
needs only the facts about the integer layout (`front`) and the prologue's count (`prologue`).
The port batch is one of the full shape (`FullPortBatch`), whose ledger shape is proved, so only
the port batch's wire stays (`port`). Unproved: the add-on stages, the integer layout, the
prologue's count and the port wire are inputs. The host stages' wires and the closing script's
price hold by construction (`StagesRun.wire`, `closePricedBy`).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
structure HostedPathAt : Prop extends inp.StagesRun s where
  /-- The integer layout that the front reads has the plan's exponents and the ledger's
  equation slots, and the shared ticks are priced. -/
  front : (inp.hosted.wireInputs s).FrontFacts (inp.ledgerAt s)
  /-- The prologue draws nothing exactly when its nonce row has no coordinate. -/
  prologue : ∀ front, (inp.ledgerAt s).front = some front →
    ((inp.hosted.wireInputs s).sparseDraws = 0 ↔
      Ledger.Epoch1.coordinates front.prologueGroups = 0)
  /-- The port batch's wire is that of a port batch of the full shape. -/
  port : ∃ (I' : Type) (B' : OracleBundle) (σ' : Type)
      (port : FullPortBatch (inp.ledgerAt s) I' B' σ'),
    (inp.hosted.wires s).portBatch = Schedule.scheduledPortBatchSpec port.toStage.addons
      port.toStage.contracts port.toStage.ids port.toStage.committed
      (shape := port.toStage.shape)

variable {inp s} in
/-- **Each segment of the layout other than the reduction's draws exactly its rows**
(`hostedLayout_segs_exact`): the front's and outer inputs agree with the ledger
(`ShapeWireInputs.front_agrees`, `ShapeWireInputs.outer_agrees`), and the port batch of the full
shape has the ledger's shape (`FullPortBatch.portBatchHasShape`). -/
theorem HostedPathAt.exact (h : inp.HostedPathAt s) :
    ∀ st ∈ Stage.body, st ≠ .reduceCycles → ∀ x ∈ inp.layout.segs s st,
      ExactlyPricedBy x.1 x.2 := by
  obtain ⟨_, _, _, port, wire⟩ := h.port
  exact hostedLayout_segs_exact (rustLedgerParts inp.hosted.ledger) inp.hosted.reduction
    inp.hosted.wires s (ShapeWireInputs.front_agrees h.front)
    (ShapeWireInputs.outer_agrees h.prologue) port.toStage port.portBatchHasShape wire

/-- **The closing script draws no priced challenge**: it is the scripts' `finish`, with the empty
wire, and the layout's tail has no row (`hostedBatches_close_pricedBy`). -/
theorem closePricedBy : PricedBy (inp.layout.tail s) (inp.hosted.batches s).closeWire :=
  hostedBatches_close_pricedBy _ _ _ (inp.hosted.scripts s)

variable {inp s}

/-- **Header admission and the plan levels make the hosted half run the layout.** The ledger
equation follows from header admission (`hostedLayout_rustLedgerParts_ledger_eq`), and the span
map is the joint span by definition (`reductionWireSpan_heq`). -/
theorem hostedAt_of_hostedPathAt (h : inp.HostedPathAt s)
    (header : s.HeaderAdmitted inp.mirrors) (shaped : s.PlanShaped) :
    inp.hostedParts.HostedAt inp.layout s where
  batch := inp.reductionBatchHasShape s
  wire := h.wire
  exact := h.exact
  close := inp.closePricedBy s
  ledger_eq := hostedLayout_rustLedgerParts_ledger_eq inp.hosted.ledger inp.hosted.reduction
    inp.hosted.wires s header shaped
  span_eq := by
    show HEq (inp.hostedSpan s) _
    rw [hostedSpan, dite_eq_left h.toStagesRun]
    exact reductionWireSpan_heq _ _ _ _ _ _ _ _ _ _

variable (inp)

/-- **The path facts at every admitted shape that is not plain.** Unproved: see
`HostedPathAt`. -/
def HostedPath : Prop :=
  ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → ¬ PlainShape s → inp.HostedPathAt s

/-- **Knowledge soundness of the hosted half at every admitted shape that is not plain**, among
the shapes whose registration passes release admission, as in the top statements.
The host batches, the Xbigint slots and the image and advice stages are inputs, and
`FullProtocolParts.HostedAt` fixes their wires and pricing but not their checks. So it is proved
from facts about the core and the add-ons at the hosted half's host
(`BinaryJoltInputs.hostedSound_of_facts`).
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
def HostedSound : Prop :=
  ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → s.ReleaseAdmitted inp.mirrors →
    ¬ PlainShape s → inp.hostedParts.RbrKnowledgeSoundAt s

/-- **Completeness of the hosted half up to the sampler's abort at every admitted shape that is
not plain**, among the shapes whose registration passes release admission, as in the top
statements. The error is `fullAbortError`, the abort probability of the prime source of the
shape's joint plan at the cursor. It follows from the stages' honest facts
(`HostedCompleteUpTo.of_stages`, `Instances/BinaryJolt/HostedComplete.lean`).
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def HostedCompleteUpTo (hCount : PublishedPrimeCountBound) (work : Shape → ℕ) : Prop :=
  ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → s.ReleaseAdmitted inp.mirrors →
    ¬ PlainShape s →
    ∀ (cursor : LaneCursor) (uniform : Choreo.HasUniformChallenges (inp.hostedParts.spec s)),
      (inp.hostedParts.reduction s).completeness (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
        {input | HonestRun (Program.committedSupplement fullTyping)
          (semanticInstance input.1.1 input.1.2) input.2} Set.univ
        (fullAbortError hCount work s cursor)

variable {inp}

/-- **Knowledge soundness of the hosted half at every shape gives `HostedSound`.** -/
theorem HostedSound.of_full (h : FullRbrKnowledgeSound inp.hostedParts inp.mirrors
    SupportFlags.all) : inp.HostedSound :=
  fun s checked released _ => h s (by simp [SupportedShape, SupportFlags.all]) checked released

/-- **The composition premise `FullCompleteAtFrontSource` for the hosted half gives
`HostedCompleteUpTo`.** -/
theorem HostedCompleteUpTo.of_frontSource {hCount : PublishedPrimeCountBound} {work : Shape → ℕ}
    (h : FullCompleteAtFrontSource (fun _ => inp.hostedParts) inp.mirrors SupportFlags.all
      (fullPrimeSource hCount work)) : inp.HostedCompleteUpTo hCount work :=
  fun s checked released _ => h s (by simp [SupportedShape, SupportFlags.all]) checked released

end BinaryJoltInputs

end BinaryJoltQed.Piop.Composition.Full
