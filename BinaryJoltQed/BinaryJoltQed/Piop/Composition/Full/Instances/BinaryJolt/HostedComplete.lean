import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.HostedSound
import BinaryJoltQed.Piop.Composition.Full.Interface.Completeness.Calls
import BinaryJoltQed.Piop.Composition.Full.Interface.Completeness.Reduction

/-!
# Completeness of the hosted half from the host stages and the add-ons' proofs

The hosted half `BinaryJoltInputs.hostedParts` is complete up to the sampler's abort error
`fullAbortError` at a shape when its stages are (`FullProtocolParts.StagesComplete`). This file
derives the add-on stages' part of that from the add-ons' honest obligations, so what remains is
about the host stages, the image and advice stages, and how the carried value tracks the honest
run (`BinaryJoltInputs.HostStagesHonest`).

## The add-on stages

An add-on stage runs the add-ons' exchanges as calls, each reading its inputs from the carried
value (`SlotContents.callAt`). Each add-on's proof says that on the slice of every honest
assembled run that places it at each position where its exchange does not keep the transcript,
its exchanges accept (`HonestAddonPasses`, `ProofFacts.honest`). So a call completes with error
zero where the carried value gives it the inputs of such a slice (`ReadsCall`): its exchange
accepts on every run, and the carried value after it is the merge of a result the exchange can
output.

The assembled runs here are in Rust's order (`ExchangePosition.addons`). Where that order does
not list an add-on, the add-on's exchange is the empty one, which keeps the transcript
(`AddonFacts.placed_or_keeps`).

## Main definitions

* `BinaryJoltInputs.HostStagesHonest`: the host stages' honest facts at a shape, with the
  tracking of the honest run at each add-on call.
* `BinaryJoltInputs.HostedStagesComplete`: those facts at every admitted shape that is not plain.

## Main results

* `BinaryJoltInputs.AddonFacts.placed_or_keeps`: in Rust's order an add-on is placed at each
  position or keeps the transcript there.
* `BinaryJoltInputs.AddonFacts.call_completes`: an add-on call read by an honest run is complete.
* `BinaryJoltInputs.HostStagesHonest.toStagesComplete`: the host stages' facts give the stages'.
* `BinaryJoltInputs.HostedCompleteUpTo.of_stages`: they give `HostedCompleteUpTo`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open scoped ENNReal
open Spec.Full.Epoch1 (Shape slotSpanLogBits)
open Schedule (Addon PlainShape SlotAccess Stage Step slotExtensions)
open Integer (PublishedPrimeCountBound LaneCursor)

/-- **A gated empty exchange keeps the transcript.** Whether the flag is on or off, the exchange
is the empty one with the transcript `t`, so every result it can output carries `t`. -/
theorem Spine.reaches_gateExchange_skip {O : Interactive.OracleBundle} {R T : Type} (on : Bool)
    (t : T) {d : O.Data} {r : R} {y : Spine.Gate on Unit × T}
    (h : (Spine.gateExchange on
      (fun _ => (StageExchange.skip ((), t) : StageExchange O R (Unit × T) _)) t).Reaches d r y) :
    y.2 = t := by
  cases on <;> exact congrArg Prod.snd (StageExchange.reaches_skip h)

namespace BinaryJoltInputs

variable {inp : BinaryJoltInputs}

/-- **Where the carried value keeps each add-on's record**, typed by the add-on's slots at the
host (`AddonFacts.slotsOf`). It is the inputs' `access`. -/
def AddonFacts.access {laws : inp.HostLaws} (f : inp.AddonFacts laws) (s : Shape) :
    (a : Addon) → SlotAccess (inp.fullHost laws).toHostObjects (f.slotsOf a).contents s
      (inp.hosted.Carried s)
  | .xbigint => inp.access s .xbigint
  | .xkeccak => inp.access s .xkeccak
  | .xgf128 => inp.access s .xgf128
  | .zbc => inp.access s .zbc
  | .m => inp.access s .m
  | .zicclsm => inp.access s .zicclsm

/-- **In Rust's order each add-on is placed at a position, or its exchange there keeps the
transcript.** Rust's order lists Xbigint before `spartan.outer` and after `router.cycles`,
Xkeccak before `spartan.outer` and `memory.bytecode`, and the two products at the other three
positions. Each add-on's exchange at the remaining positions is the empty one, gated by the
add-on's flag; M's and Zicclsm's exchanges are empty everywhere.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`),
`crates/binary-jolt-verifier/src/verifier/outer.rs:43` (`verify_outer_with_products`) -/
theorem AddonFacts.placed_or_keeps {laws : inp.HostLaws} (f : inp.AddonFacts laws) {s : Shape}
    {x : (inp.fullHost laws).Input s} {w : (inp.fullHost laws).Witness s}
    (g : AssembledRun (inp.fullHost laws) f.slotsOf ExchangePosition.addons s x w) (a : Addon)
    (q : ExchangePosition) : a ∈ ExchangePosition.addons q ∨ (g.slice a).KeepsAt q := by
  cases q <;> cases a
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.early_reaches .m)))
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.early_reaches .zicclsm)))
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.early_reaches .zbc))
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.early_reaches .xgf128))
  · exact .inl (by decide)
  · exact .inl (by decide)
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.registered_reaches .m)))
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.registered_reaches .zicclsm)))
  · exact .inl (by decide)
  · exact .inl (by decide)
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.registered_reaches .xkeccak))
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.registered_reaches .xbigint))
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.certified_reaches .m)))
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.certified_reaches .zicclsm)))
  · exact .inl (by decide)
  · exact .inl (by decide)
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.certified_reaches .xkeccak))
  · exact .inl (by decide)
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.recorded_reaches .m)))
  · exact .inr (congrArg Prod.snd (StageExchange.reaches_skip (g.recorded_reaches .zicclsm)))
  · exact .inl (by decide)
  · exact .inl (by decide)
  · exact .inl (by decide)
  · exact .inr (Spine.reaches_gateExchange_skip _ _ (g.recorded_reaches .xbigint))

/-- **An add-on call read by an honest run is complete.** At a call of a stage's exchange, if the
carried value gives the call the inputs of a slice of an honest assembled run
(`ReadsCall`), the add-on's honest obligation (`ProofFacts.honest`) makes the call's exchange
accept on every run and keep the data. -/
theorem AddonFacts.call_completes {laws : inp.HostLaws} (f : inp.AddonFacts laws) {s : Shape}
    {st : Stage} {a : Addon} {p : ExchangePosition} (mem : (a, p) ∈ st.exchanges)
    {i : inp.hosted.Route s × PublicStatement s} {d : (committedBundle s).Data}
    {v : inp.hosted.Carried s}
    (reads : ReadsCall (inp.fullHost laws) s f.slotsOf ExchangePosition.addons a
      (f.access s a) p i d v) :
    (((inp.addons.contents a).callAt s (inp.access s a) p).exchange i.2 v).Completes d i.1
      fun _ => True := by
  cases a
  · exact absurd mem (by cases st <;> simp [Stage.exchanges])
  · exact absurd mem (by cases st <;> simp [Stage.exchanges])
  · exact ReadsCall.completes (fun x w hw => f.carryless.honest s x w hw)
      (fun g q => f.placed_or_keeps g _ q) reads
  · exact ReadsCall.completes (fun x w hw => f.gf.honest s x w hw)
      (fun g q => f.placed_or_keeps g _ q) reads
  · exact ReadsCall.completes (fun x w hw => f.keccak.honest s x w hw)
      (fun g q => f.placed_or_keeps g _ q) reads
  · exact ReadsCall.completes (fun x w hw => f.bigint.honest s x w hw)
      (fun g q => f.placed_or_keeps g _ q) reads

variable (inp) in
/-- **The honest facts of the hosted half's host stages at a shape**, on the inputs `S`, up to
the error `ε`. They are the fields of `FullProtocolParts.StagesComplete` other than the add-on
stages': the invariant `inv` before each suffix of the body, each host stage's error, the image
and advice stages, the stages that do not run, the start value and the closing script.

In place of the add-on stages' completeness, `calls` asks how the carried value tracks the
honest run inside an add-on stage. An invariant `mid` runs along the stage's exchanges, from
`inv` before the stage to `inv` after it. An exchange that does not run keeps it. Before an
exchange that runs, the carried value gives the call the inputs of a slice of an honest
assembled run (`ReadsCall`), and the merge of each result the exchange can output satisfies
`mid` after it. Unproved: the carried value, its access and the host's transcript readers are
inputs (`BinaryJoltInputs.access`, `HostedInputs.decode`, `HostedInputs.expose`). In Rust the
add-ons' exchanges read the one transcript that the host stages write.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`),
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`) -/
structure HostStagesHonest (laws : inp.HostLaws) (f : inp.AddonFacts laws) (s : Shape)
    (S : Set (FullInput s × Spec.Full.Epoch1.Witness s)) (ε : ℝ≥0∞) where
  /-- The invariant before each suffix of the body. -/
  inv : List Stage → inp.hostedParts.Route s × PublicStatement s → (committedBundle s).Data →
    inp.hostedParts.Carried s → Prop
  /-- The error of each stage. -/
  err : Stage → ℝ≥0∞
  /-- The error of the closing script. -/
  closeErr : ℝ≥0∞
  /-- Each host stage that runs completes up to its error. -/
  host : ∀ st rest, st :: rest <:+ Stage.body → st.runs s.derivedFacts s = true →
    st.isExtension = false →
    ((inp.hostedParts.batches s).hostStep st).CompletesUpTo (inv (st :: rest)) (inv rest)
      (err st)
  /-- Each image and advice stage that runs completes up to its error. -/
  imageAdvice : ∀ st rest, st :: rest <:+ Stage.body → st.runs s.derivedFacts s = true →
    st.isExtension = true → st.addonOwned = false →
    (inp.imageAdvice s st).CompletesUpTo (inv (st :: rest)) (inv rest) (err st)
  /-- Inside each add-on stage that runs, the carried value tracks the honest run. -/
  calls : ∀ st rest, st :: rest <:+ Stage.body → st.runs s.derivedFacts s = true →
    st.addonOwned = true → ∃ mid : List (Addon × ExchangePosition) →
      inp.hostedParts.Route s × PublicStatement s → (committedBundle s).Data →
      inp.hostedParts.Carried s → Prop,
      (∀ i d v, inv (st :: rest) i d v → mid st.exchanges i d v) ∧
      (∀ i d v, mid [] i d v → inv rest i d v) ∧
      ∀ a p more, (a, p) :: more <:+ st.exchanges → ∀ i d v, mid ((a, p) :: more) i d v →
        (a.callsAt s.derivedFacts s p st = false → mid more i d v) ∧
        (a.callsAt s.derivedFacts s p st = true →
          ReadsCall (inp.fullHost laws) s f.slotsOf ExchangePosition.addons a
            (f.access s a) p i d v ∧
          ∀ y, (((inp.addons.contents a).callAt s (inp.access s a) p).exchange i.2 v).Reaches d
            i.1 y →
            mid more i d (((inp.addons.contents a).callAt s (inp.access s a) p).merge v y))
  /-- A stage that does not run keeps the invariant. -/
  skip : ∀ st rest, st :: rest <:+ Stage.body → st.runs s.derivedFacts s = false →
    ∀ i d x, inv (st :: rest) i d x → inv rest i d x
  /-- The start value satisfies the invariant on every honest input. -/
  start : ∀ x d w, ((x, d), w) ∈ S →
    inv Stage.body (inp.hostedParts.honestRoute s (x, d) w, x)
      (d, honestMessage s (inp.hostedParts.sheets s (x, d) w) w.2)
      ((inp.hostedParts.batches s).start (inp.hostedParts.honestRoute s (x, d) w, x))
  /-- The closing script accepts up to `closeErr` after the body. -/
  close : ∀ i d y, inv [] i d y →
    1 - closeErr ≤ @Schedule.restSuccess _ (inp.hostedParts.batches s).closeWire
      (inp.hostedParts.batches s).closeUniform ((inp.hostedParts.batches s).close i y) d
  /-- The errors sum to at most `ε`. -/
  error_le : (Stage.body.map err).sum + closeErr ≤ ε

namespace HostStagesHonest

variable {laws : inp.HostLaws} {f : inp.AddonFacts laws} {s : Shape}
  {S : Set (FullInput s × Spec.Full.Epoch1.Witness s)} {ε : ℝ≥0∞}

/-- **Each add-on stage completes, from the add-ons' proofs.** An image or advice stage is the
input's. At an add-on stage, each exchange that does not run keeps the tracking invariant, and
each one that runs completes with error zero (`AddonFacts.call_completes`). -/
theorem extension (F : inp.HostStagesHonest laws f s S ε) {st : Stage} {rest : List Stage}
    (hsuf : st :: rest <:+ Stage.body) (hrun : st.runs s.derivedFacts s = true)
    (hext : st.isExtension = true) :
    (inp.hostedParts.extensions s st).CompletesUpTo (F.inv (st :: rest)) (F.inv rest)
      (F.err st) := by
  change (slotExtensions _ s.derivedFacts s (inp.imageAdvice s) st).CompletesUpTo _ _ _
  unfold slotExtensions
  cases own : st.addonOwned
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact F.imageAdvice st rest hsuf hrun hext own
  · obtain ⟨mid, hin, hout, hcall⟩ := F.calls st rest hsuf hrun own
    simp only [↓reduceIte]
    refine (Step.chain_completesUpTo _ mid (fun _ => 0) st.exchanges fun ap more sub => ?_).mono
      hin hout (by simp)
    obtain ⟨a, p⟩ := ap
    have mem : (a, p) ∈ st.exchanges := sub.subset List.mem_cons_self
    dsimp only
    cases hc : a.callsAt s.derivedFacts s p st
    · exact (Step.completesUpTo_pass _).mono (fun _ _ _ hx => hx)
        (fun i d v hv => (hcall a p more sub i d v hv).1 hc) le_rfl
    · refine Schedule.AddonCall.completesUpTo _ fun i d v hv => ?_
      obtain ⟨reads, after⟩ := (hcall a p more sub i d v hv).2 hc
      exact (f.call_completes mem reads).of_reaches after

/-- **The host stages' honest facts give the stages' honest facts** of the hosted half: the
add-on stages' field is `HostStagesHonest.extension`. -/
def toStagesComplete (F : inp.HostStagesHonest laws f s S ε) :
    inp.hostedParts.StagesComplete s S ε where
  inv := F.inv
  err := F.err
  closeErr := F.closeErr
  host := F.host
  extension _ _ hsuf hrun hext := F.extension hsuf hrun hext
  skip := F.skip
  start := F.start
  close := F.close
  error_le := F.error_le

end HostStagesHonest

variable (inp) in
/-- **The host stages' honest facts of the hosted half** at every shape that passes the plan
checks and release admission and is not plain, on its honest inputs, up to the sampler's abort
error at each lane cursor (`HostStagesHonest`). Unproved: the host batches, the image and advice
stages, the carried value and the host's transcript readers are inputs.
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:173` (`verify_branch`) -/
def HostedStagesComplete (laws : inp.HostLaws) (f : inp.AddonFacts laws)
    (hCount : PublishedPrimeCountBound) (work : Shape → ℕ) : Prop :=
  ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → s.ReleaseAdmitted inp.mirrors →
    ¬ PlainShape s → ∀ cursor : LaneCursor,
      Nonempty (inp.HostStagesHonest laws f s
        {input | HonestRun (Program.committedSupplement fullTyping)
          (semanticInstance input.1.1 input.1.2) input.2}
        (fullAbortError hCount work s cursor))

/-- **The host stages' honest facts and the add-ons' proofs give `HostedCompleteUpTo`.** The
host laws make the host batches and the image and advice stages ignore the route
(`HostLaws.batches_routeFree`, `addonStages_routeFree`), so the reduction runs at the honest
route (`FullProtocolParts.completeness_of_stagesComplete`), and the add-on stages complete by
the add-ons' honest obligations (`HostStagesHonest.toStagesComplete`).
`crates/binary-jolt-prover/src/prover.rs:532` (`prove`),
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem HostedCompleteUpTo.of_stages {hCount : PublishedPrimeCountBound} {work : Shape → ℕ}
    (laws : inp.HostLaws) (f : inp.AddonFacts laws)
    (h : inp.HostedStagesComplete laws f hCount work) : inp.HostedCompleteUpTo hCount work :=
  fun s checked released plain cursor u => (h s checked released plain cursor).elim fun F =>
    inp.hostedParts.completeness_of_stagesComplete s (laws.batches_routeFree s)
      (addonStages_routeFree laws.imageAdvice_routeFree s) F.toStagesComplete u

end BinaryJoltInputs

end BinaryJoltQed.Piop.Composition.Full
