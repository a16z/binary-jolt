import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.Inputs
import BinaryJoltQed.Piop.Composition.Full.Spine.CoreKnowledgeSound
import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.Gf.Replay
import BinaryJoltQed.Piop.Composition.Full.Spine.ProductReplay
import BinaryJoltQed.Piop.Composition.Full.Interface.HonestAssembly

/-!
# Knowledge soundness of the hosted half, from the core and the add-ons' proofs

The hosted half `BinaryJoltInputs.hostedParts` covers every shape that is not plain. This file
builds its host, `BinaryJoltInputs.fullHost`, and proves `HostedSound` from smaller facts.

* The host is `Spine.fullHost` at the hosted half and the inputs' host parts and readers. Its
  objects are the inputs' host objects by definition (`fullHost_objects`), so the inputs' add-on
  parts are parts at this host. The add-on stages ignore the route where the image and advice
  stages do (`addonStages_routeFree`): every add-on exchange is a call.
* The add-ons with exchanges are proved add-ons at this host: Xkeccak from
  `KeccakParts.provedExtension`, Xgf128 and the carry-less product from `proofOfDecodesRun`.
  Each takes the hypotheses its module names, bundled here as `ProofFacts`. Xbigint has no
  proof in the library, so its `ExtensionProof` is a premise (`BigintProofFacts`).
* Their premises follow from the core identities: those of Xkeccak, Xgf128 and the carry-less
  product are `True`, and Xbigint's is asked to (`premisesFollow_of_lower`).
* The core supplies one block: a certificate of the core identities (`CoreFacts.sound`). No
  module certifies the core identities of the full host, so it is a premise. The core also checks
  M and Zicclsm (`CoreFacts.checks`), which have no slots.

Then `fullHost_rbrKnowledgeSound_of_coreBlocks` gives knowledge soundness at every admitted shape
that is not plain (`hostedSound_of_facts`). It is used shape by shape, so nothing is asked of the
hosted half at a plain shape beyond what the add-ons' proofs quantify over.

Completeness has no such composition yet: no theorem derives a stage table's completeness from
the add-ons' honest obligations. This file shows that those obligations are about a run that
exists (`exists_assembledRun`).

## Main definitions

* `BinaryJoltInputs.addonRows`, `BinaryJoltInputs.HostLaws`, `BinaryJoltInputs.fullHost`: the
  ledger rows of the add-ons, the laws of `Host` that the inputs do not give, and the host.
* `KeccakParts.ProofFacts`, `GfParts.ProofFacts`, `CarrylessParts.ProofFacts`,
  `BigintProofFacts`: the hypotheses of each add-on's proof.
* `BinaryJoltInputs.AddonFacts`, `BinaryJoltInputs.CoreFacts`: those of all add-ons, and the
  core's.

## Main results

* `BinaryJoltInputs.hostedSound_of_facts`: `HostedSound` from the host laws, the add-ons' facts
  and the core's.
* `BinaryJoltInputs.exists_assembledRun`: every honest input of the host has an assembled run of
  the inputs' add-ons.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape slotSpanLogBits)
open Schedule (Addon PlainShape Step AddonCall slotExtensions)
open Spine (KeccakParts GfParts CarrylessParts CoreRetiresGf CoreRetiresZbc)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)
open Integer (PublishedPrimeCountBound)

/-! ### The add-ons' proof hypotheses at a host -/

variable {H : Host}

/-- **The hypotheses of Xkeccak's proof at the host `H`**, those of
`KeccakParts.provedExtension` at every shape. Unproved: each is a fact about the Keccak
component at the host's verifier.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:114` (the Keccak chain) -/
structure Spine.KeccakParts.ProofFacts (C : KeccakParts H.toHostObjects) : Prop where
  /-- The core and the Keccak relation make the Xkeccak steps valid on the decoded run. -/
  replay : C.Replay
  /-- The verifier certifies the Keccak relation. -/
  sound : PublishedPrimeCountBound → ∀ s,
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => True → (C.slots replay).semantics.Identities s i d
  /-- An honest input passes the two Xkeccak exchanges. -/
  honest : ∀ s x w, H.HonestInput s x w → HonestAddonPasses H (C.slots replay) s x w
  /-- The ledger prices the Xkeccak exchanges. -/
  prices : ∀ s, AddonPricesMatch H .xkeccak (C.slots replay).contents s
  /-- The honest commitment holds the Keccak records in the declared placement. -/
  encodes : ∀ s x w, H.HonestInput s x w → H.EncodesRecords s x w .xkeccak
  /-- The Keccak term of the advice coverage equation is the host's. -/
  advice : ∀ s i d r,
    (C.slots replay).contents.adviceCount s i d r = H.coverageTerm s i d .xkeccak r

/-- **Xkeccak as a proved add-on**, from its hypotheses. -/
def Spine.KeccakParts.ProofFacts.proved {C : KeccakParts H.toHostObjects} (h : C.ProofFacts) :
    ProvedExtension H SupportFlags.all :=
  C.provedExtension h.replay SupportFlags.all (fun b s _ => h.sound b s)
    (fun s _ => h.honest s) (fun s _ => h.prices s) (fun s _ => h.encodes s)
    (fun s _ => h.advice s)

/-- **The hypotheses of the Xgf128 proof at the host `H`**, those of
`GfParts.proofOfDecodesRun` at every shape. Unproved: `law` and `core` are facts about the core's
model of the trace (`GfParts.DecodesRun`, `CoreRetiresGf`), and `route` is the product segment
with its unproved lift to the whole verifier.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`) -/
structure Spine.GfParts.ProofFacts (C : GfParts H.toHostObjects) where
  /-- The view reads the decoded run at each Xgf128 step. -/
  law : C.DecodesRun
  /-- Given the destination words, the core retires the Xgf128 steps. -/
  core : CoreRetiresGf H.toHostObjects
  /-- The product segment and its route to the whole verifier. -/
  route : ∀ s, Addon.xgf128.enabled s.configuration = true → C.SegmentRoute s
  /-- An honest input passes the Xgf128 exchanges. -/
  honest : ∀ s x w, H.HonestInput s x w →
    HonestAddonPasses H (C.slots (GfParts.replay_of_decodesRun law core)) s x w
  /-- The ledger prices the Xgf128 exchanges. -/
  prices : ∀ s,
    AddonPricesMatch H .xgf128 (C.slots (GfParts.replay_of_decodesRun law core)).contents s
  /-- The honest commitment holds the Xgf128 records in the declared placement. -/
  encodes : ∀ s x w, H.HonestInput s x w → H.EncodesRecords s x w .xgf128
  /-- The product's cycle providers read the native openings. -/
  sources_agree : ∀ s i e r (d : (H.Bundle s).Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin s.core.logT → F128) (native : List F128),
    H.NativeTrue s d bitPoint cyclePoint native →
    ∀ p ∈ (C.slots (GfParts.replay_of_decodesRun law core)).contents.cycleProviders s i e r,
      p.SourcesAgree d bitPoint cyclePoint native
  /-- The Xgf128 term of the advice coverage equation is the host's. -/
  advice : ∀ s i d r,
    (C.slots (GfParts.replay_of_decodesRun law core)).contents.adviceCount s i d r =
      H.coverageTerm s i d .xgf128 r

/-- **Xgf128 as a proved add-on**, from its hypotheses. -/
def Spine.GfParts.ProofFacts.proved {C : GfParts H.toHostObjects} (h : C.ProofFacts) :
    ProvedExtension H SupportFlags.all :=
  ⟨_, C.proofOfDecodesRun h.law h.core SupportFlags.all (fun s _ => h.route s)
    (fun s _ => h.honest s) (fun s _ => h.prices s) (fun s _ => h.encodes s)
    (fun s _ => h.sources_agree s) (fun s _ => h.advice s)⟩

/-- **The hypotheses of the carry-less product's proof at the host `H`**, those of
`CarrylessParts.proofOfDecodesRun` at every shape. Unproved, as for `GfParts.ProofFacts`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:204` (the products) -/
structure Spine.CarrylessParts.ProofFacts (C : CarrylessParts H.toHostObjects) where
  /-- The view reads the decoded run at each carry-less step. -/
  law : C.DecodesRun
  /-- Given the destination word, the core retires the carry-less steps. -/
  core : CoreRetiresZbc H.toHostObjects
  /-- The product segment and its route to the whole verifier. -/
  route : ∀ s, Addon.zbc.enabled s.configuration = true → C.SegmentRoute s
  /-- An honest input passes the carry-less exchanges. -/
  honest : ∀ s x w, H.HonestInput s x w →
    HonestAddonPasses H (C.slots (CarrylessParts.replay_of_decodesRun law core)) s x w
  /-- The ledger prices the carry-less exchanges. -/
  prices : ∀ s,
    AddonPricesMatch H .zbc (C.slots (CarrylessParts.replay_of_decodesRun law core)).contents s
  /-- The honest commitment holds the carry-less records in the declared placement. -/
  encodes : ∀ s x w, H.HonestInput s x w → H.EncodesRecords s x w .zbc
  /-- The product's cycle providers read the native openings. -/
  sources_agree : ∀ s i e r (d : (H.Bundle s).Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin s.core.logT → F128) (native : List F128),
    H.NativeTrue s d bitPoint cyclePoint native →
    ∀ p ∈ (C.slots (CarrylessParts.replay_of_decodesRun law core)).contents.cycleProviders s
      i e r, p.SourcesAgree d bitPoint cyclePoint native
  /-- The carry-less term of the advice coverage equation is the host's. -/
  advice : ∀ s i d r,
    (C.slots (CarrylessParts.replay_of_decodesRun law core)).contents.adviceCount s i d r =
      H.coverageTerm s i d .zbc r

/-- **The carry-less product as a proved add-on**, from its hypotheses. -/
def Spine.CarrylessParts.ProofFacts.proved {C : CarrylessParts H.toHostObjects}
    (h : C.ProofFacts) : ProvedExtension H SupportFlags.all :=
  ⟨_, C.proofOfDecodesRun h.law h.core SupportFlags.all (fun s _ => h.route s)
    (fun s _ => h.honest s) (fun s _ => h.prices s) (fun s _ => h.encodes s)
    (fun s _ => h.sources_agree s) (fun s _ => h.advice s)⟩

/-- **The proof of the Xbigint slots at the host `H`.** Unproved: no module proves Xbigint as an
add-on. Its premise must follow from the core identities, since it comes first in Rust's order
(`ExchangePosition.addons`).
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
structure BigintProofFacts (H : Host) (slots : ExtensionSlots H.toHostObjects) where
  /-- The proofs of the slots. -/
  proof : ExtensionProof H slots SupportFlags.all
  /-- The slots are Xbigint's. -/
  addon : slots.semantics.addon = .xbigint
  /-- The core identities give the slots' premise. -/
  premise_of_core : ∀ s i d, H.CoreIdentities s i d → proof.premise s i d

/-! ### The host of the hosted half -/

namespace BinaryJoltInputs

variable (inp : BinaryJoltInputs)

/-- **The ledger rows the add-ons reserve at each exchange position**, in Rust's order
(`ExchangePosition.addons`). `crates/binary-jolt-verifier/src/grinding.rs:379`
(`PhaseTable::from_statement_schedule`) -/
def addonRows (s : Shape) (p : ExchangePosition) : List Ledger.Full.Event :=
  p.addons.flatMap fun a => (inp.addons.contents a).events s p

/-- **The laws of the hosted half's host that the inputs do not give.** Unproved: the batches,
the image and advice stages and the ledger rows of the add-ons are inputs. Each becomes provable
once the input is Rust's stage function.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
structure HostLaws : Prop where
  /-- The add-ons' rows sit inside the shape's ledger.
  `crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
  rows_infix : ∀ s p, inp.addonRows s p <:+: (inp.hostedParts.ledger s).schedule
  /-- The host batches ignore the route. -/
  batches_routeFree : ∀ s, (inp.hosted.batches s).RouteFree
  /-- The image and advice stages ignore the route. -/
  imageAdvice_routeFree : ∀ s st, (inp.imageAdvice s st).RouteFree

variable {inp} in
/-- **The add-on stages ignore the route where the image and advice stages do.** Every add-on
exchange is a call, whose public part does not read the route (`AddonCall.step_routeFree`). -/
theorem addonStages_routeFree (h : ∀ s st, (inp.imageAdvice s st).RouteFree) (s : Shape)
    (st : Schedule.Stage) : (inp.addonStages s st).RouteFree := by
  unfold addonStages AddonSlots.stages slotExtensions
  cases st.addonOwned
  · exact h s st
  · refine Step.routeFree_chain _ fun a mem => ?_
    obtain ⟨_, -, rfl⟩ := List.mem_map.1 mem
    exact Step.RouteFree.when _ (AddonCall.step_routeFree _)

/-- **The host of the hosted half**: `Spine.fullHost` at the hosted half, the inputs' host parts
and readers, and the add-ons' rows.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
def fullHost (laws : inp.HostLaws) : Host :=
  Spine.fullHost inp.hostedParts inp.hosted.host inp.addonRows laws.rows_infix inp.hosted.decode
    inp.hosted.expose laws.batches_routeFree (addonStages_routeFree laws.imageAdvice_routeFree)

/-- The objects of the host are the inputs' host objects. -/
theorem fullHost_objects (laws : inp.HostLaws) :
    (inp.fullHost laws).toHostObjects = inp.hosted.objects :=
  rfl

/-- **The hypotheses of the add-ons' proofs at the host.** Unproved: see each field's type. -/
structure AddonFacts (laws : inp.HostLaws) where
  /-- Xbigint's proof. -/
  bigint : BigintProofFacts (inp.fullHost laws) inp.addons.bigint
  /-- Xkeccak's hypotheses. -/
  keccak : KeccakParts.ProofFacts (H := inp.fullHost laws) inp.addons.keccak
  /-- Xgf128's hypotheses. -/
  gf : GfParts.ProofFacts (H := inp.fullHost laws) inp.addons.gf
  /-- The carry-less product's hypotheses. -/
  carryless : CarrylessParts.ProofFacts (H := inp.fullHost laws) inp.addons.carryless

/-- **The proved add-ons, in Rust's order**: Xbigint, Xkeccak, Xgf128, the carry-less product. -/
def AddonFacts.proved {laws : inp.HostLaws} (f : inp.AddonFacts laws) :
    List (ProvedExtension (inp.fullHost laws) SupportFlags.all) :=
  [⟨_, f.bigint.proof⟩, f.keccak.proved, f.gf.proved, f.carryless.proved]

/-- **What the core of the hosted half certifies, at every admitted shape that is not plain.**
Unproved: the core identities are an input (`Spine.HostParts.CoreIdentities`).

* `sound`: the verifier after the commitments certifies the core identities.
* `checks`: the core identities make the steps of M and Zicclsm valid (`CoreChecksAddon`).

`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:81` (`read_body`) -/
structure CoreFacts (laws : inp.HostLaws) : Prop where
  /-- The verifier after the commitments certifies the core identities. -/
  sound : ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → ¬ PlainShape s →
    ClaimCertificate (fun i => (inp.fullHost laws).remaining s
      ((inp.fullHost laws).defaultRoute s) i) ((inp.fullHost laws).error s)
      ((inp.fullHost laws).CoreIdentities s)
  /-- The core checks the steps of M and Zicclsm. -/
  checks : ∀ s, s.PlanLayoutAdmitted inp.mirrors slotSpanLogBits → ¬ PlainShape s →
    ∀ a ∈ [Addon.m, .zicclsm], CoreChecksAddon (inp.fullHost laws).toHostObjects a s

/-! ### Knowledge soundness -/

variable {inp}

/-- **The premises of the proved add-ons follow from the core identities.** Xbigint's by its
`premise_of_core`; the others' premises are `True`. -/
theorem AddonFacts.premisesFollow {laws : inp.HostLaws} (f : inp.AddonFacts laws) {s : Shape}
    (base : List ((inp.fullHost laws).Block s))
    (core : ∀ i d, AllHold base i d → (inp.fullHost laws).CoreIdentities s i d) :
    PremisesFollow s base f.proved := by
  refine premisesFollow_of_lower base f.proved core fun pre p post split i d lower => ?_
  have mem : p ∈ f.proved := split ▸ List.mem_append_right pre List.mem_cons_self
  simp only [AddonFacts.proved, List.mem_cons, List.not_mem_nil, or_false] at mem
  rcases mem with rfl | rfl | rfl | rfl
  · exact f.bigint.premise_of_core s i d lower.1
  all_goals trivial

/-- **The proved add-ons cover every enabled add-on other than M and Zicclsm.** -/
theorem AddonFacts.covers {laws : inp.HostLaws} (f : inp.AddonFacts laws) (s : Shape) :
    ∀ a : Addon, a ∉ [Addon.m, .zicclsm] → a.enabled s.configuration = true →
      ∃ e ∈ f.proved.map (·.slots), e.semantics.addon = a
  | .m, out, _ | .zicclsm, out, _ => absurd (by simp) out
  | .xbigint, _, _ => ⟨_, .head _, f.bigint.addon⟩
  | .xkeccak, _, _ => ⟨_, .tail _ (.head _), rfl⟩
  | .xgf128, _, _ => ⟨_, .tail _ (.tail _ (.head _)), rfl⟩
  | .zbc, _, _ => ⟨_, .tail _ (.tail _ (.tail _ (.head _))), rfl⟩

/-- **Knowledge soundness of the hosted half from the core and the add-ons.** At every admitted
shape that is not plain, the core block is the certificate of the core identities, and the
proved add-ons are Xbigint, Xkeccak, Xgf128 and the carry-less product
(`fullHost_rbrKnowledgeSound_of_coreBlocks`). `primeCount` is the published bound on the number
of primes in each sampling interval.
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem hostedSound_of_facts (primeCount : PublishedPrimeCountBound) (laws : inp.HostLaws)
    (addons : inp.AddonFacts laws) (core : inp.CoreFacts laws) : inp.HostedSound :=
  fun s admitted _ plain =>
    Spine.fullHost_rbrKnowledgeSound_of_coreBlocks inp.hostedParts inp.hosted.host inp.addonRows
      laws.rows_infix inp.hosted.decode inp.hosted.expose laws.batches_routeFree
      (addonStages_routeFree laws.imageAdvice_routeFree) primeCount (supportedShape_all s)
      [Block.unconditional _ (core.sound s admitted plain)]
      (BlockChain.snoc _ .nil fun _ _ _ => trivial)
      (fun _ _ h => h _ List.mem_cons_self) addons.proved
      (addons.premisesFollow _ fun _ _ h => h _ List.mem_cons_self) (addons.covers s)
      (core.checks s admitted plain)

/-! ### The honest run of the add-ons -/

/-- **The slots of every add-on at the host.** M and Zicclsm have the empty slots. Their contents
are the inputs' contents (`AddonSlots.contents`) for every add-on. -/
def AddonFacts.slotsOf {laws : inp.HostLaws} (f : inp.AddonFacts laws) :
    Addon → ExtensionSlots (inp.fullHost laws).toHostObjects
  | .xbigint => inp.addons.bigint
  | .xkeccak => f.keccak.proved.slots
  | .xgf128 => f.gf.proved.slots
  | .zbc => f.carryless.proved.slots
  | a@(.m) | a@(.zicclsm) => emptySlots _ a

/-- The slots of each add-on hold the inputs' contents of that add-on. -/
theorem AddonFacts.slotsOf_contents {laws : inp.HostLaws} (f : inp.AddonFacts laws) (a : Addon) :
    (f.slotsOf a).contents = inp.addons.contents a := by
  cases a <;> rfl

/-- **Every honest input of the host has an assembled run of the inputs' add-ons.** The order at
each position is Rust's (`ExchangePosition.addons`), which lists no add-on twice. So the honest
obligations of the add-ons' proofs are about a run that happens. -/
theorem exists_assembledRun {laws : inp.HostLaws} (f : inp.AddonFacts laws) {s : Shape}
    {x : (inp.fullHost laws).Input s} {w : (inp.fullHost laws).Witness s}
    (hw : (inp.fullHost laws).HonestInput s x w) :
    Nonempty (AssembledRun (inp.fullHost laws) f.slotsOf ExchangePosition.addons s x w) :=
  AssembledRun.exists_of_honestInput f.slotsOf ExchangePosition.addons
    (fun p => by cases p <;> decide) hw

end BinaryJoltInputs

end BinaryJoltQed.Piop.Composition.Full
