import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.HostedComplete

/-!
# The full protocol as one value, and its three top statements

The top statements of the full configuration are read at one value of `FullProtocolParts` for
each lane cursor `cursor` of the prime phase, `binaryJoltFullParts inp cursor`. At a plain shape
(add-on mask 0 to 3, a public program, no advice) it is today's protocol at the projected
statement, `plainParts projectedMap cursor`. At every other shape it
is the hosted half `inp.hostedParts`: the stage table at the host batches of the inputs and the
add-on stages read from the add-ons' slots (`AddonSlots.stages`), priced by the host layout
`hostedLayout` at Rust's ledger parts. Rust runs one verifier for every shape
(`crates/binary-jolt-verifier/src/verifier.rs:78-100`, `verify_body`), so the split is a
statement about which Lean model covers which shapes, not about Rust.

## Why the split typechecks

Every field of `FullProtocolParts` is indexed by the shape, and the wire's span map is typed by
the batches at the same shape. So reading every field at `s` from the parts chosen for `s`
(`FullProtocolParts.byShape`) is a value, and each top statement at `s` is that parts' statement
at `s`, by definition.

## The premise table

Each premise below is one of: (a) a modelling premise that stays, (b) proved elsewhere and only
needs wiring, (c) unproved. The hosted half's premises are stated at its host
`BinaryJoltInputs.fullHost` (`Instances/BinaryJolt/HostedSound.lean`).

The plain half takes no premise beyond `primeCount`. Release admission, which the top
statements quantify over, gives the size law of the release rows
(`releaseSizes_of_releaseAdmitted`); over plan admission alone the size law fails
(`exists_planLayoutAdmitted_not_releaseSizes`). The placement mirror selects today's placement
(`selectionLaw_placementMirrors`, from `retainedSelection_placementMirrors`).

Knowledge soundness, `binaryJoltFullParts_fullRbrKnowledgeSound`:
* `primeCount` (`Integer.PublishedPrimeCountBound`, `Piop/Integer/Defs/PrimePlan.lean:152`):
  each published prime count floor is at most the number of primes in its interval. (a)
* `laws` (`BinaryJoltInputs.HostLaws`): the add-ons' ledger rows sit inside the ledger, the
  host scripts ignore the route (`HostScripts.RouteFree`), and the image and advice stages do.
  (c) The batches are route-free once the scripts are (`HostedInputs.batches_routeFree`): the
  library scripts need only their readers to read the statement, and the start value, the
  closing script and the stages typed by their segments are asked the law as they stand. The
  host scripts' fields, the image and advice stages and the add-ons' rows are inputs; a concrete
  value of each, as Rust's stage functions, would prove the laws.
* `addons` (`BinaryJoltInputs.AddonSoundFacts`): what soundness reads of the add-ons'
  proofs (`SoundFacts`, `Instances/BinaryJolt/ProofFacts.lean`). (c) `bigint` is `replay`,
  `premise`, `premise_of_core`, `tail`, `keeps` and `outer` of `BigintParts.proof` (`outer` holds
  the unproved lift of the exchange before `spartan.outer`); `keccak` is `replay` and
  `sound` of `KeccakParts.provedExtension`; `gf` and `carryless` are `law` (`DecodesRun`),
  `core` (`CoreRetiresGf`, `CoreRetiresZbc`) and `route` of `proofOfDecodesRun`. The rest of
  each proof (`ProofFacts`: `honest`, `prices`, `encodes`, `sources_agree`,
  `advice`) serves completeness, the ledger and the provider contract, and the soundness
  statement does not ask for it. `prices` has a proof from exact pricing for Xkeccak
  (`KeccakParts.prices_of_exact`). (b)
* `core` (`BinaryJoltInputs.CoreFacts`): at every admitted shape that is not plain, the verifier
  after the commitments certifies the core identities (`sound`), and they make the steps of M
  and Zicclsm valid (`checks`, `CoreChecksAddon`). (c) The core identities are an input
  (`Spine.HostParts.CoreIdentities`), so no core block of the hosted host has a certificate.

The path bound, `binaryJoltFullParts_fullPathErrorLe`:
* `BinaryJoltInputs.HostedPath`: at every admitted shape that is not plain, the extension
  stages (the add-ons' slots and the image and advice stages) have the layout's segments as
  their wire (`StagesRun`), and the layout's segment inputs agree with the shape's ledger. The
  front's inputs are Rust's pinned arithmetic at the shape's plan (`ShapeWireInputs.wires`,
  `pinnedInputs`) and the outer members are the ledger's (`OuterInputs.ofShape`), so what stays
  is: the integer layout that `from_layout` reads accepts and has the ledger's equation slots,
  and the shared ticks are priced (`ShapeWireInputs.FrontFacts`); the prologue's count
  (`prologue`); and the port batch's wire (`SegmentWires.portBatch`), which is that of a port
  batch of the full shape (`FullPortBatch`), whose ledger shape is proved. The link phase,
  M's bridge view, the memory stream and the committed sheet exponent agree by theorems
  (`fullLinkPhase_agrees`, `pointerViewMatches_of_wires`, `SegmentWires.streamShape`,
  `ReductionInputs.sheets_eq`). (c) The Xbigint slots, the image and advice stages, the
  integer layout, the prologue's count and the port wire are inputs. The rest of
  `FullProtocolParts.HostedAt` is proved. The host batches run the inputs' stage scripts
  (`hostedBatches`), so `reduce.cycles` is the cycle reduction at the layout's trace length
  (`BinaryJoltInputs.reductionBatchHasShape`), every host stage has the layout's segments as its
  wire (`hostedBatches_wireIs`) and the closing script draws nothing
  (`hostedBatches_close_pricedBy`); the agreements make each segment draw exactly its rows
  (`hostedLayout_segs_exact`, from the pricing theorems of `Full/Instances/Host/Pricing.lean`
  and `Full/Interface/Host/`); header admission gives the ledger equation
  (`hostedLayout_rustLedgerParts_ledger_eq`); and the span map is `reductionWireSpan` by
  definition.

Completeness, `binaryJoltFullParts_fullCompleteUpTo`:
* At a plain shape nothing is assumed: the error is the sampler's abort error
  `Epoch1.binaryJoltAbortError` of the projected shape at the cursor
  (`placementMirrors_completeUpTo`).
* `laws` (`BinaryJoltInputs.HostLaws`), as for knowledge soundness: the honest prover follows
  the honest route and the verifier the default route, so the stages must ignore the route
  (`scripts_routeFree`, `imageAdvice_routeFree`); the host batches do when the host scripts do
  (`HostedInputs.batches_routeFree`). `rows_infix` enters only because the add-ons' proofs are
  stated at the host `fullHost`, which reads it. (c)
* `addons` (`BinaryJoltInputs.AddonFacts`): the add-ons' proofs at that host. Completeness reads
  their `honest` fields: each add-on's exchanges accept on the slices of every honest assembled
  run that places it at each position where its exchange does not keep the transcript
  (`HonestAddonPasses`). Rust's order (`ExchangePosition.addons`) is such a run
  (`AddonFacts.placed_or_keeps`),
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`). (c)
* `BinaryJoltInputs.HostedStagesComplete`: at every admitted shape that is not plain, the host
  stages' honest facts (`HostStagesHonest`): an invariant from the honest start value to the
  closing script, each host stage and each image and advice stage up to its error, the errors
  summing to at most `fullAbortError`, and inside each add-on stage the tracking of the honest
  run: before each exchange that runs, the carried value gives the call the inputs of a slice of
  an honest assembled run (`ReadsCall`). The add-on stages' completeness then follows from
  `addons` (`HostStagesHonest.extension`). (c)

## Main definitions

* `binaryJoltShapeParts`, `binaryJoltFullParts`: the parts at one shape and lane cursor, and the
  value at a lane cursor.
* `binaryJoltAbort`: the completeness error of the value.

The inputs and the hosted half are in `Instances/BinaryJolt/Inputs.lean`, its host and the
facts its knowledge soundness reads in `Instances/BinaryJolt/HostedSound.lean`.

## Main results

* `binaryJoltFullParts_fullRbrKnowledgeSound`, `binaryJoltFullParts_fullPathErrorLe`,
  `binaryJoltFullParts_fullCompleteUpTo`: the three top statements at the value, for every shape
  (`SupportFlags.all`) and every lane cursor.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape slotSpanLogBits OutsidePlacement TabledParts placementMirrors)
open Schedule (PlainShape Stage HostBatches Extensions SlotAccess Step guardedStep fullWire)
open Reduce.Cycles (reduceCyclesProtocolSpec)
open Integer (PublishedPrimeCountBound LaneCursor)

/-! ### The value -/

open Classical in
/-- **The parts that cover the shape `s`** at the lane cursor `cursor` of the prime phase:
today's protocol at the projected statement at a plain shape, the hosted half elsewhere. -/
def binaryJoltShapeParts (inp : BinaryJoltInputs) (cursor : LaneCursor) (s : Shape) :
    FullProtocolParts :=
  if PlainShape s then plainParts projectedMap cursor else inp.hostedParts

/-- **The full protocol of Binary Jolt** at the lane cursor `cursor` of the prime phase. At each
shape it is `binaryJoltShapeParts`: today's protocol at a plain shape, and the hosted half, the
host layout with the add-on stages of the inputs, at every other shape.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`),
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`) -/
def binaryJoltFullParts (inp : BinaryJoltInputs) (cursor : LaneCursor) : FullProtocolParts :=
  FullProtocolParts.byShape (binaryJoltShapeParts inp cursor)

open Classical in
/-- **The completeness error of the full protocol at a shape and lane cursor.** At a plain shape
it is the sampler's abort error of the projected shape at the cursor
(`Epoch1.binaryJoltAbortError`, zero without an M reservation); elsewhere it is the abort
probability of the joint plan's prime source (`fullAbortError`).
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def binaryJoltAbort (hCount : PublishedPrimeCountBound) (work : Shape → ℕ) (s : Shape)
    (cursor : LaneCursor) : ℝ≥0∞ :=
  if PlainShape s then Epoch1.binaryJoltAbortError s.core cursor
  else fullAbortError hCount work s cursor

section Value

variable {inp : BinaryJoltInputs} {cursor : LaneCursor} {s : Shape}

/-- At a plain shape the value is today's protocol at the projected statement. -/
theorem binaryJoltShapeParts_of_plain (plain : PlainShape s) :
    binaryJoltShapeParts inp cursor s = plainParts projectedMap cursor :=
  ite_eq_left plain

/-- At a shape that is not plain the value is the hosted half. -/
theorem binaryJoltShapeParts_of_not_plain (plain : ¬ PlainShape s) :
    binaryJoltShapeParts inp cursor s = inp.hostedParts :=
  ite_eq_right plain

end Value

/-! ### The three statements -/

variable (inp : BinaryJoltInputs)

/-- **Knowledge soundness of the full protocol at every shape.** At every lane cursor the value is
round-by-round knowledge sound for `FullRelation` at every shape that passes header admission,
the plan checks and release admission at the inputs' mirror. At a plain shape this is
`placementMirrors_fullRbrKnowledgeSound`; elsewhere it is `hostedSound_of_facts`, from the host
laws, the add-ons' proof hypotheses and the core's certificate.
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem binaryJoltFullParts_fullRbrKnowledgeSound (primeCount : PublishedPrimeCountBound)
    (laws : inp.HostLaws) (addons : inp.AddonSoundFacts laws) (core : inp.CoreFacts laws)
    (cursor : LaneCursor) :
    FullRbrKnowledgeSound (binaryJoltFullParts inp cursor) inp.mirrors SupportFlags.all := by
  intro s _ checked released
  refine (FullProtocolParts.byShape_rbrKnowledgeSoundAt_iff
    (binaryJoltShapeParts inp cursor) s).2 ?_
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain]
    exact placementMirrors_fullRbrKnowledgeSound inp.outside inp.tabled primeCount cursor s
      (supportedShape_plain_of_plainShape plain) checked released
  · rw [binaryJoltShapeParts_of_not_plain plain]
    exact BinaryJoltInputs.hostedSound_of_facts primeCount laws addons core s checked released
      plain

/-- **The path bound of the full protocol at every shape.** At every lane cursor, on every path
the value's challenge errors sum to at most the ledger total. At a plain shape this is
`projectedParts_fullPathErrorLe`, with no premise; elsewhere it follows from `HostedPath` and
header admission (`hostedAt_of_hostedPathAt`, `FullProtocolParts.HostedAt.pathErrorLeAt`).
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem binaryJoltFullParts_fullPathErrorLe (hosted : inp.HostedPath) (cursor : LaneCursor) :
    FullPathErrorLe (binaryJoltFullParts inp cursor) inp.mirrors SupportFlags.all := by
  intro s _ checked released
  refine (FullProtocolParts.byShape_pathErrorLeAt_iff (binaryJoltShapeParts inp cursor) s).2 ?_
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain]
    exact projectedParts_fullPathErrorLe inp.mirrors cursor s
      (supportedShape_plain_of_plainShape plain) checked released
  · rw [binaryJoltShapeParts_of_not_plain plain]
    exact (BinaryJoltInputs.hostedAt_of_hostedPathAt (hosted s checked plain)
      checked.toPlanHeaderAdmitted.toHeaderAdmitted
      checked.toPlanHeaderAdmitted.toPlanShaped).pathErrorLeAt

/-- **Completeness of the full protocol up to the abort error, at every shape.** At every lane
cursor, on every honest input of a shape that passes header admission, the plan checks and
release admission, the honest prover convinces the verifier under uniformly random challenges
except with probability `binaryJoltAbort`. At a plain shape this is
`placementMirrors_completeUpTo` at the sampler's abort error, with no further premise; elsewhere
it follows from the host stages' honest facts and the add-ons' proofs
(`HostedCompleteUpTo.of_stages`).
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
theorem binaryJoltFullParts_fullCompleteUpTo {hCount : PublishedPrimeCountBound}
    {work : Shape → ℕ} (laws : inp.HostLaws) (addons : inp.AddonFacts laws)
    (stages : inp.HostedStagesComplete laws addons hCount work) :
    FullCompleteUpTo (binaryJoltFullParts inp) inp.mirrors SupportFlags.all
      (binaryJoltAbort hCount work) := by
  intro s _ checked released cursor
  show ∀ uniform : Choreo.HasUniformChallenges ((binaryJoltShapeParts inp cursor s).spec s),
    ((binaryJoltShapeParts inp cursor s).reduction s).completeness
      (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
      {input | HonestRun (Program.committedSupplement fullTyping)
        (semanticInstance input.1.1 input.1.2) input.2} Set.univ
      (binaryJoltAbort hCount work s cursor)
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain, binaryJoltAbort, ite_eq_left plain]
    exact placementMirrors_completeUpTo inp.outside inp.tabled
      (abort := Epoch1.binaryJoltAbortError) (fun _ _ => le_rfl) s
      (supportedShape_plain_of_plainShape plain) checked released cursor
  · rw [binaryJoltShapeParts_of_not_plain plain, binaryJoltAbort, ite_eq_right plain]
    exact BinaryJoltInputs.HostedCompleteUpTo.of_stages laws addons stages s checked released
      plain cursor

end BinaryJoltQed.Piop.Composition.Full
