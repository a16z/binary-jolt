import BinaryJoltQed.Piop.Binary.Proofs.Canonical
import BinaryJoltQed.Piop.Composition.Full.Interface.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.CarrylessSlots

/-!
# The binary products' certificates, lifted to the whole verifier

`ExtensionProof.sound` asks a certificate of the whole verifier after the commitments,
`Host.remaining`. For a binary product, the stages of `Proofs/Products/StageOrder.lean` that have
certificates are already composed into one segment (`Binary.checked_segment`): the point $\tau$,
the outer batch, the gather draw, the cycle join, the record draw and the bytecode batch. This
file lifts that segment to the whole verifier, under one named premise, and reads off the
soundness of each product.

## What is proved, and what is assumed

* `ProductSegment`: the host's steps around one product's segment, with the facts about them that
  `Binary.checked_segment` takes as premises. The data-dependent ones stay separate premises:
  `Binary.BinaryHost.OuterSound` and `Binary.BinaryHost.CycleJoin.PreSound`.
* `ProductSegment.Lifts` (unproved): the whole verifier certifies whatever the segment certifies,
  at the ledger's error. No module defines the full verifier as a run of concrete stages, so this
  cannot be proved yet. Its docstring lists the four facts that would prove it.
* `ProductSegment.checked_remaining`: from those premises and `Lifts`, the whole verifier
  certifies the binary component's relation.
* `carryless_sound_of_segment`: the `sound` field of the carry-less product's
  `ExtensionProof`, for any premise.
* `ProductSegment.checked_remaining_gf`: the Xgf128 product's typed relation. No Xgf128 slots
  exist, so this cannot yet be the `sound` field of an `ExtensionProof`.

## Main results

* `ProductSegment.checked_remaining`
* `carryless_sound_of_segment`
* `ProductSegment.checked_remaining_gf`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Products

open scoped ENNReal
open Interactive Interaction PFunctor
open Router.Slots (Checked Errors)
open Spec.Full.Epoch1 (Shape)
open Binary (BinaryView DigitPointer BinaryHost CycleStage segment segmentErrors)
open Constraints.Run (GfRecord GfSources GfProductHolds)

/-- **The host's steps around one binary product**, with the facts about them that the segment's
certificate needs (`Binary.checked_segment`).

Read the fields in three groups.
* The host's protocol specs and the steps themselves: the outer batch, the cycle join and the
  bytecode batch (`host`, `stage`, `batch`), and the segment's input `input`.
* The cycle join's facts: the host's router steps run it (`link`), its port exit claims
  (`ports`), and its soundness (`agree`, `contract`, `linkSound`).
* The claim that the outer batch hands on (`outerOk`), and the errors of the outer batch and of
  the steps around the join.

Why the specs come with uniformity: a certificate is only defined for uniform draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:53` (`RegisteredProduct::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`) -/
structure ProductSegment {O : OracleBundle} (view : BinaryView O)
    (digits : DigitPointer O view.logT) (writes : Bool) where
  /-- The outer batch's spec. -/
  outerSpec : OracleProtocolSpec
  /-- The spec of the host's steps before the cycle join. -/
  preSpec : OracleProtocolSpec
  /-- The spec of the host's steps after the cycle join. -/
  afterSpec : OracleProtocolSpec
  /-- The bytecode batch's spec. -/
  bytecodeSpec : OracleProtocolSpec
  /-- The outer batch draws uniformly. -/
  [outerUniform : Choreo.HasUniformChallenges outerSpec]
  /-- The steps before the join draw uniformly. -/
  [preUniform : Choreo.HasUniformChallenges preSpec]
  /-- The steps after the join draw uniformly. -/
  [afterUniform : Choreo.HasUniformChallenges afterSpec]
  /-- The bytecode batch draws uniformly. -/
  [bytecodeUniform : Choreo.HasUniformChallenges bytecodeSpec]
  /-- The configured cycle join. -/
  stage : CycleStage O
  /-- The host's steps around the product. -/
  host : BinaryHost view (view.recordDrawCount digits writes) outerSpec
    (stage.joinSpec preSpec afterSpec) bytecodeSpec
  /-- The host's router steps run the cycle join. -/
  link : host.CycleJoin stage
  /-- The memory and increment claims sent before the join. -/
  ports : link.PortExit
  /-- The error of the join's link phase. -/
  linkError : ℝ≥0∞
  /-- The join's terminal claim agrees with its batch. -/
  agree : stage.batch.TerminalAgrees
  /-- The join's native part meets its output contract. -/
  contract : stage.native.OutputContract
  /-- The join's link phase is sound. -/
  linkSound : Router.Cycles.LinkPhaseSound linkError stage.phase stage.native stage.hosted
  /-- The `memory.bytecode` batch with the record member, sound by its own field. -/
  batch : host.BytecodeBatch digits writes
  /-- The segment's input. -/
  input : host.Input
  /-- The claim that the outer batch hands to the steps before the join. -/
  outerOk : host.Outer → Prop
  /-- The outer batch's error. -/
  outerErr : Errors outerSpec
  /-- The error of the steps before the join. -/
  preErr : Errors preSpec
  /-- The error of the steps after the join. -/
  afterErr : Errors afterSpec

namespace ProductSegment

variable {O : OracleBundle} {view : BinaryView O} {digits : DigitPointer O view.logT}
  {writes : Bool}

attribute [instance] outerUniform preUniform afterUniform bytecodeUniform

/-- **The errors of the segment**, per challenge: those of `Binary.segmentErrors` for the host's
steps. -/
def errors (seg : ProductSegment view digits writes) :
    Errors (Binary.segmentSpec view.logRecords (view.recordDrawCount digits writes)
      seg.outerSpec (seg.stage.joinSpec seg.preSpec seg.afterSpec) seg.bytecodeSpec) :=
  segmentErrors view.logRecords (view.recordDrawCount digits writes) seg.outerErr
    (seg.stage.joinErrors seg.linkError seg.preErr seg.afterErr) seg.batch.err

/-- **The segment's final claims**: the bytecode batch's output claims, and the deferred claims of
the cycle join (`Binary.BinaryHost.CycleJoin.DeferredClaims`). -/
def Done (seg : ProductSegment view digits writes) : seg.host.Output → O.Data → Prop :=
  seg.batch.Done (seg.link.DeferredClaims seg.ports)

/-- **The segment certifies the binary component's relation.** If the relation or `start` is
false, the segment accepts with its final claims only after a bad draw.

This is `Binary.checked_segment` at the fields of `seg`. Why each premise is there: `hOuter` is
the outer batch's soundness, `hDecoded` the decoded pointers and `hPre` the soundness of the steps
before the join. Each is the premise of the same name there.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:122` (`verify`, the `prepare` call) -/
theorem checked (seg : ProductSegment view digits writes) (data : O.Data) (start : Prop)
    (hOuter : seg.host.OuterSound seg.input data start seg.outerOk seg.outerErr)
    (hDecoded : view.PointerDecoded digits)
    (hPre : seg.link.PreSound seg.ports digits data seg.outerOk seg.preErr) :
    Checked (segment digits writes seg.host seg.input) data (view.Relation digits data ∧ start)
      seg.Done seg.errors :=
  Binary.checked_segment digits writes seg.host seg.link seg.ports seg.linkError seg.agree
    seg.contract seg.linkSound seg.input data start seg.preErr seg.afterErr hOuter hDecoded hPre
    (seg.batch.checked (seg.link.DeferredClaims seg.ports) data)

end ProductSegment

namespace ProductSegment

variable {H : Host} {s : Shape} {view : BinaryView (H.Bundle s)}
  {digits : DigitPointer (H.Bundle s) view.logT} {writes : Bool}

/-- **The whole verifier certifies what the product's segment certifies** (unproved). Take any
claim `start` on the data. Suppose the segment certifies the relation and `start`, with its final
claims as output. Then the whole verifier after the commitments certifies the same, at the
ledger's error.

Nothing proves this yet: `Host.remaining` is a field, not a run of concrete stages. Four facts
would prove it.
1. At the default route, `H.remaining s _ i` runs a prefix, the segment, then a suffix.
   Rust draws $\tau$ inside the outer phase, after the lane point
   (`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs:77`). So the segment's own draw
   of $\tau$ must be read as part of that phase.
2. The prefix keeps the data and draws nothing that the claim depends on.
3. The suffix (`reduce.cycles` and the openings) rejects false final claims `Done` after a bad
   draw only (compare `Binary.checked_through_opening` for the port exit).
4. Per challenge, the segment's errors `errors` are at most the ledger's error `H.error s`. -/
def Lifts (seg : ProductSegment view digits writes) (i : H.Instance s)
    (start : (H.Bundle s).Data → Prop) : Prop :=
  ∀ data, Checked (segment digits writes seg.host seg.input) data
      (view.Relation digits data ∧ start data) seg.Done seg.errors →
    Checked (H.remaining s (H.defaultRoute s) i) data (view.Relation digits data ∧ start data)
      (fun _ _ => True) (H.error s)

/-- **The whole verifier certifies the binary component's relation.** On every data, if the
relation or `start` is false, the whole verifier accepts only after a bad draw, at the ledger's
error.

How to read the premises: `hOuter`, `hDecoded` and `hPre` are those of `ProductSegment.checked`,
and `lifts` is the one unproved step from the segment to the whole verifier.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
theorem checked_remaining (seg : ProductSegment view digits writes) (i : H.Instance s)
    (start : (H.Bundle s).Data → Prop)
    (hOuter : ∀ data, seg.host.OuterSound seg.input data (start data) seg.outerOk seg.outerErr)
    (hDecoded : view.PointerDecoded digits)
    (hPre : ∀ data, seg.link.PreSound seg.ports digits data seg.outerOk seg.preErr)
    (lifts : seg.Lifts i start) (data : (H.Bundle s).Data) :
    Checked (H.remaining s (H.defaultRoute s) i) data (view.Relation digits data ∧ start data)
      (fun _ _ => True) (H.error s) :=
  lifts data (seg.checked data (start data) (hOuter data) hDecoded (hPre data))

/-- **The whole verifier certifies the Xgf128 product.** Take an Xgf128 view whose columns at each
live record are a typed record and its sources. If some live record breaks the field product
equation, or `start` is false, the whole verifier accepts only after a bad draw.

How to read it: this is `checked_remaining` with the relation read through
`Binary.BinaryView.gfHolds_of_relation`. `hKind` and `hColumns` are there for that step. No
Xgf128 slots exist, so the theorem names the typed relation, not an add-on's identities.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:150` (`RegisteredProduct::prepare`) -/
theorem checked_remaining_gf (hKind : view.kind = .gf128) (records : ℕ → GfRecord)
    (sources : ℕ → GfSources) (seg : ProductSegment view digits writes) (i : H.Instance s)
    (start : (H.Bundle s).Data → Prop)
    (hOuter : ∀ data, seg.host.OuterSound seg.input data (start data) seg.outerOk seg.outerErr)
    (hDecoded : view.PointerDecoded digits)
    (hPre : ∀ data, seg.link.PreSound seg.ports digits data seg.outerOk seg.preErr)
    (lifts : seg.Lifts i start) (data : (H.Bundle s).Data)
    (hColumns : ∀ record < view.live,
      view.GfColumns data record (records record) (sources record)) :
    Checked (H.remaining s (H.defaultRoute s) i) data
      ((∀ record < view.live, GfProductHolds (sources record) (records record)) ∧ start data)
      (fun _ _ => True) (H.error s) :=
  (seg.checked_remaining i start hOuter hDecoded hPre lifts data).weaken
    (fun h => ⟨view.gfHolds_of_relation digits hKind data records sources hColumns h.1, h.2⟩)
    fun _ _ h => h

end ProductSegment

open Spine (CarrylessParts)

/-- **The soundness field of the carry-less product's `ExtensionProof`**, for any premise. Where
Zbc is on, its identities are the binary component's relation. That relation is what
`ProductSegment.checked_remaining` certifies, so the premise is never used.

How to read the premises: one product segment per instance, on the carry-less view and digits,
without a write term. `hOuter`, `hDecoded` and `hPre` are the host's facts, and `lifts` is the one
unproved step to the whole verifier (`ProductSegment.Lifts`).
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`) -/
theorem carryless_sound_of_segment {H : Host} (C : CarrylessParts H.toHostObjects)
    (replay : ∀ s, Schedule.Addon.zbc.enabled s.configuration = true → ∀ i d,
      H.CoreIdentities s i d → (C.view s).Relation (C.digits s) d →
        AddonStepValid H.sup .zbc (H.semantic s i d) (H.decodeRun s i d))
    (s : Shape) (premise : H.Instance s → (H.Bundle s).Data → Prop)
    (seg : (i : H.Instance s) → ProductSegment (C.view s) (C.digits s) false)
    (start : H.Instance s → (H.Bundle s).Data → Prop)
    (hOuter : ∀ i data,
      (seg i).host.OuterSound (seg i).input data (start i data) (seg i).outerOk (seg i).outerErr)
    (hDecoded : (C.view s).PointerDecoded (C.digits s))
    (hPre : ∀ i data, (seg i).link.PreSound (seg i).ports (C.digits s) data (seg i).outerOk
      (seg i).preErr)
    (lifts : ∀ i, (seg i).Lifts i (start i)) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => premise i d → (C.slots replay).semantics.Identities s i d :=
  ExtensionProof.sound_of_checked fun i d =>
    ((seg i).checked_remaining i (start i) (hOuter i) hDecoded (hPre i) (lifts i) d).weaken
      (fun h _ _ => h.1) fun _ _ _ => trivial

end BinaryJoltQed.Piop.Composition.Full.Products
