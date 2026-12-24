import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.HostedSound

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

Knowledge soundness, `binaryJoltFullParts_fullRbrKnowledgeSound`:
* `primeCount` (`Integer.PublishedPrimeCountBound`, `Piop/Integer/Defs/PrimePlan.lean:152`):
  each published prime count floor is at most the number of primes in its interval. (a)
* `release` (`PlainReleaseSizes`, `Full/Instances/Plain/Projected.lean:173`): every registration
  that the plain headline reads has trace exponents 1 to 28 and RAM exponents at most 31, as
  Rust's descriptor rows have. (c)
* `retained` (`RetainedSelection`, `Full/Embedding/Mirror/Law.lean:38`): without M, the mirror's
  retained placement projects to today's selected placement. (c)
* `laws` (`BinaryJoltInputs.HostLaws`): the add-ons' ledger rows sit inside the ledger, and the
  host batches and the image and advice stages ignore the route. (c) The host stages' scripts
  and those stages are inputs; a concrete value of each, as Rust's stage functions, would prove
  the last two, and a concrete ledger with the add-ons' rows the first.
* `addons` (`BinaryJoltInputs.AddonFacts`): the hypotheses of the add-ons' proofs. (c)
  `bigint` (`BigintProofFacts`) is a whole `ExtensionProof` of the Xbigint slots, which no
  module proves. `keccak` (`KeccakParts.ProofFacts`) is `replay`, `sound`, `honest`, `prices`,
  `encodes`, `advice` of `KeccakParts.provedExtension`; `gf` and `carryless` (`ProofFacts`) are
  `law` (`DecodesRun`), `core` (`CoreRetiresGf`, `CoreRetiresZbc`), `route`, `honest`,
  `prices`, `encodes`, `sources_agree`, `advice` of `proofOfDecodesRun`. Soundness reads only
  `replay`, `sound`, `law`, `core` and `route`; the others are fields of `ExtensionProof`.
  `prices` has a proof from exact pricing for Xkeccak (`KeccakParts.prices_of_exact`). (b)
* `core` (`BinaryJoltInputs.CoreFacts`): at every admitted shape that is not plain, the verifier
  after the commitments certifies the core identities (`sound`), and they make the steps of M
  and Zicclsm valid (`checks`, `CoreChecksAddon`). (c) The core identities are an input
  (`Spine.HostParts.CoreIdentities`), so no core block of the hosted host has a certificate.

The path bound, `binaryJoltFullParts_fullPathErrorLe`:
* `BinaryJoltInputs.HostedPath`: at every admitted shape that is not plain, the extension
  stages (the add-ons' slots and the image and advice stages) have the layout's segments as
  their wire (`StagesRun`), and the layout's segment inputs agree with the shape's ledger: the
  front and outer inputs, the link phase, M's bridge view, the memory stream, the committed
  sheet exponent, and the port batch's wire (`StageWires.portBatch`). (c) The Xbigint slots,
  the image and advice stages and the segment inputs are inputs. The rest of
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
* `release`, `retained`: as for knowledge soundness. At a plain shape nothing else is assumed:
  the error is the sampler's abort error `Epoch1.binaryJoltAbortError` of the projected shape at
  the cursor (`placementMirrors_completeUpTo`).
* `BinaryJoltInputs.HostedCompleteUpTo`: the hosted half is complete up to `fullAbortError` at
  every admitted shape that is not plain. (c) It is the restriction of
  `FullCompleteAtFrontSource` (`Full/CompleteWithAbort.lean`) to those shapes
  (`HostedCompleteUpTo.of_frontSource`). No theorem composes a stage table's completeness from
  the host's honest steps and the add-ons' `honest` fields; `exists_assembledRun` shows that
  those fields are about a run that exists at the hosted host.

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
open Spec.Full.Epoch1 (Shape slotSpanLogBits RetainedSelection OutsidePlacement TabledParts
  placementMirrors)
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
round-by-round knowledge sound for `FullRelation` at every shape that passes header admission
and the plan checks at the inputs' mirror. At a plain shape this is
`placementMirrors_fullRbrKnowledgeSound`; elsewhere it is `hostedSound_of_facts`, from the host
laws, the add-ons' proof hypotheses and the core's certificate.
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem binaryJoltFullParts_fullRbrKnowledgeSound (primeCount : PublishedPrimeCountBound)
    (release : PlainReleaseSizes inp.mirrors) (retained : RetainedSelection inp.mirrors)
    (laws : inp.HostLaws) (addons : inp.AddonFacts laws) (core : inp.CoreFacts laws)
    (cursor : LaneCursor) :
    FullRbrKnowledgeSound (binaryJoltFullParts inp cursor) inp.mirrors SupportFlags.all := by
  intro s _ checked
  refine (FullProtocolParts.byShape_rbrKnowledgeSoundAt_iff
    (binaryJoltShapeParts inp cursor) s).2 ?_
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain]
    exact placementMirrors_fullRbrKnowledgeSound inp.outside inp.tabled primeCount release
      retained cursor s (supportedShape_plain_of_plainShape plain) checked
  · rw [binaryJoltShapeParts_of_not_plain plain]
    exact BinaryJoltInputs.hostedSound_of_facts primeCount laws addons core s checked plain

/-- **The path bound of the full protocol at every shape.** At every lane cursor, on every path
the value's challenge errors sum to at most the ledger total. At a plain shape this is
`projectedParts_fullPathErrorLe`, with no premise; elsewhere it follows from `HostedPath` and
header admission (`hostedAt_of_hostedPathAt`, `FullProtocolParts.HostedAt.pathErrorLeAt`).
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem binaryJoltFullParts_fullPathErrorLe (hosted : inp.HostedPath) (cursor : LaneCursor) :
    FullPathErrorLe (binaryJoltFullParts inp cursor) inp.mirrors SupportFlags.all := by
  intro s _ checked
  refine (FullProtocolParts.byShape_pathErrorLeAt_iff (binaryJoltShapeParts inp cursor) s).2 ?_
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain]
    exact projectedParts_fullPathErrorLe inp.mirrors cursor s
      (supportedShape_plain_of_plainShape plain) checked
  · rw [binaryJoltShapeParts_of_not_plain plain]
    exact (BinaryJoltInputs.hostedAt_of_hostedPathAt (hosted s checked plain)
      checked.toPlanHeaderAdmitted.toHeaderAdmitted
      checked.toPlanHeaderAdmitted.toPlanShaped).pathErrorLeAt

/-- **Completeness of the full protocol up to the abort error, at every shape.** At every lane
cursor, on every honest input of a shape that passes header admission and the plan checks, the
honest prover convinces the verifier under uniformly random challenges except with probability
`binaryJoltAbort`. At a plain shape this is `placementMirrors_completeUpTo` at the sampler's
abort error, with no further premise; elsewhere it is `HostedCompleteUpTo`.
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
theorem binaryJoltFullParts_fullCompleteUpTo {hCount : PublishedPrimeCountBound}
    {work : Shape → ℕ}
    (release : PlainReleaseSizes inp.mirrors) (retained : RetainedSelection inp.mirrors)
    (hosted : inp.HostedCompleteUpTo hCount work) :
    FullCompleteUpTo (binaryJoltFullParts inp) inp.mirrors SupportFlags.all
      (binaryJoltAbort hCount work) := by
  intro s _ checked cursor
  show ∀ uniform : Choreo.HasUniformChallenges ((binaryJoltShapeParts inp cursor s).spec s),
    ((binaryJoltShapeParts inp cursor s).reduction s).completeness
      (.ofStateless ⟨@Choreo.uniformDraw _ uniform⟩)
      {input | HonestRun (Program.committedSupplement fullTyping)
        (semanticInstance input.1.1 input.1.2) input.2} Set.univ
      (binaryJoltAbort hCount work s cursor)
  by_cases plain : PlainShape s
  · rw [binaryJoltShapeParts_of_plain plain, binaryJoltAbort, ite_eq_left plain]
    exact placementMirrors_completeUpTo inp.outside inp.tabled
      (abort := Epoch1.binaryJoltAbortError) (fun _ _ => le_rfl) release retained s
      (supportedShape_plain_of_plainShape plain) checked cursor
  · rw [binaryJoltShapeParts_of_not_plain plain, binaryJoltAbort, ite_eq_right plain]
    exact hosted s checked plain cursor

end BinaryJoltQed.Piop.Composition.Full
