import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.Inputs
import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.ProofFacts
import BinaryJoltQed.Piop.Composition.Full.Instances.BinaryJolt.RouteLaws
import BinaryJoltQed.Piop.Composition.Full.Spine.CoreKnowledgeSound
import BinaryJoltQed.Piop.Composition.Full.Interface.HonestAssembly

/-!
# Knowledge soundness of the hosted half, from the core and the add-ons' proofs

The hosted half `BinaryJoltInputs.hostedParts` covers every shape that is not plain. This file
builds its host, `BinaryJoltInputs.fullHost`, and proves `HostedSound` from smaller facts.

* The host is `Spine.fullHost` at the hosted half and the inputs' host parts and readers. Its
  objects are the inputs' host objects by definition (`fullHost_objects`), so the inputs' add-on
  parts are parts at this host. The add-on stages ignore the route where the image and advice
  stages do (`addonStages_routeFree`): every add-on exchange is a call.
* Knowledge soundness reads, of each add-on with exchanges, only its replay law and the
  certificate of its identities where the core identities hold (`SoundFacts`,
  `Instances/BinaryJolt/ProofFacts.lean`): `AddonSoundFacts`. With the core's certificate they
  certify the core identities and every add-on's identities at once (`AddonSoundFacts.certify`),
  at the same error.
* The add-ons' whole proofs (`ProofFacts`, `AddonFacts`) give proved add-ons at this host:
  Xbigint from `BigintParts.proof`, Xkeccak from `KeccakParts.provedExtension`, Xgf128 and the
  carry-less product from `proofOfDecodesRun`. Their premises follow from the core identities:
  those of Xkeccak, Xgf128 and the carry-less product are `True`, and Xbigint's is asked to
  (`premisesFollow_of_lower`).
* The core supplies one block: a certificate of the core identities (`CoreFacts.sound`). No
  module certifies the core identities of the full host, so it is a premise. The core also checks
  M and Zicclsm (`CoreFacts.checks`), which have no slots.

Then `fullHost_rbrKnowledgeSound` with the extraction `extracts_of_core_addons` gives knowledge
soundness at every admitted shape that is not plain (`hostedSound_of_facts`). It is used shape
by shape, so nothing is asked of the hosted half at a plain shape beyond what the add-ons' facts
quantify over.

Completeness composes the stages' honest facts (`Instances/BinaryJolt/HostedComplete.lean`), but
no theorem yet derives an add-on stage's fact from the add-ons' honest obligations. This file
shows that those obligations are about a run that exists (`exists_assembledRun`).

## Main definitions

* `BinaryJoltInputs.addonRows`, `BinaryJoltInputs.HostLaws`, `BinaryJoltInputs.fullHost`: the
  ledger rows of the add-ons, the laws of `Host` that the inputs do not give, and the host.
* `BinaryJoltInputs.AddonSoundFacts`, `BinaryJoltInputs.AddonFacts`: what soundness reads of
  the add-ons, and the hypotheses of their whole proofs.
* `BinaryJoltInputs.CoreFacts`: what the core certifies.

## Main results

* `BinaryJoltInputs.AddonSoundFacts.certify`: one certificate of the core identities and every
  add-on's identities.
* `BinaryJoltInputs.hostedSound_of_facts`: `HostedSound` from the host laws, the add-ons'
  soundness facts and the core's.
* `BinaryJoltInputs.exists_assembledRun`: every honest input of the host has an assembled run of
  the inputs' add-ons.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape slotSpanLogBits)
open Schedule (Addon PlainShape Step AddonCall slotExtensions)
open Spine (BigintParts KeccakParts GfParts CarrylessParts CoreRetiresGf CoreRetiresZbc)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)
open Integer (PublishedPrimeCountBound)

/-! ### The host of the hosted half -/

namespace BinaryJoltInputs

variable (inp : BinaryJoltInputs)

/-- **The ledger rows the add-ons reserve at each exchange position**, in Rust's order
(`ExchangePosition.addons`). `crates/binary-jolt-verifier/src/grinding.rs:379`
(`PhaseTable::from_statement_schedule`) -/
def addonRows (s : Shape) (p : ExchangePosition) : List Ledger.Full.Event :=
  p.addons.flatMap fun a => (inp.addons.contents a).events s p

/-- **The laws of the hosted half's host that the inputs do not give.** Unproved: the host
scripts' fields, the image and advice stages and the ledger rows of the add-ons are inputs. The
batches are route-free once the scripts' fields are (`HostedInputs.batches_routeFree`); each
law becomes provable once the input is Rust's stage function.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
structure HostLaws : Prop where
  /-- The add-ons' rows sit inside the shape's ledger.
  `crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
  rows_infix : ∀ s p, inp.addonRows s p <:+: (inp.hostedParts.ledger s).schedule
  /-- The host scripts' readers read only the statement, and their input scripts ignore the
  route (`HostScripts.RouteFree`). -/
  scripts_routeFree : ∀ s, (inp.hosted.scripts s).RouteFree
  /-- The image and advice stages ignore the route. -/
  imageAdvice_routeFree : ∀ s st, (inp.imageAdvice s st).RouteFree

variable {inp} in
/-- **The host batches ignore the route**, from the host scripts (`hostedBatches_routeFree`). -/
theorem HostLaws.batches_routeFree (laws : inp.HostLaws) (s : Shape) :
    (inp.hosted.batches s).RouteFree :=
  inp.hosted.batches_routeFree laws.scripts_routeFree s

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

/-- **What knowledge soundness reads of the add-ons at the host.** Of each add-on with exchanges,
its replay law and the certificate of its identities where the core identities hold
(`SoundFacts`). Unproved: see each field's type. -/
structure AddonSoundFacts (laws : inp.HostLaws) where
  /-- What Xbigint's soundness reads. -/
  bigint : BigintParts.SoundFacts (H := inp.fullHost laws) inp.addons.bigint
  /-- What Xkeccak's soundness reads. -/
  keccak : KeccakParts.SoundFacts (H := inp.fullHost laws) inp.addons.keccak
  /-- What the Xgf128 soundness reads. -/
  gf : GfParts.SoundFacts (H := inp.fullHost laws) inp.addons.gf
  /-- What the carry-less product's soundness reads. -/
  carryless : CarrylessParts.SoundFacts (H := inp.fullHost laws) inp.addons.carryless

/-- **The hypotheses of the add-ons' proofs at the host.** Unproved: see each field's type. -/
structure AddonFacts (laws : inp.HostLaws) where
  /-- Xbigint's proof. -/
  bigint : BigintParts.ProofFacts (H := inp.fullHost laws) inp.addons.bigint
  /-- Xkeccak's hypotheses. -/
  keccak : KeccakParts.ProofFacts (H := inp.fullHost laws) inp.addons.keccak
  /-- Xgf128's hypotheses. -/
  gf : GfParts.ProofFacts (H := inp.fullHost laws) inp.addons.gf
  /-- The carry-less product's hypotheses. -/
  carryless : CarrylessParts.ProofFacts (H := inp.fullHost laws) inp.addons.carryless

/-- **The proved add-ons, in Rust's order**: Xbigint, Xkeccak, Xgf128, the carry-less product. -/
def AddonFacts.proved {laws : inp.HostLaws} (f : inp.AddonFacts laws) :
    List (ProvedExtension (inp.fullHost laws) SupportFlags.all) :=
  [f.bigint.proved, f.keccak.proved, f.gf.proved, f.carryless.proved]

/-- **What soundness reads of the add-ons' whole proofs.** -/
def AddonFacts.toSound {laws : inp.HostLaws} (f : inp.AddonFacts laws) : inp.AddonSoundFacts laws :=
  ⟨f.bigint.toSoundFacts, f.keccak.toSoundFacts, f.gf.toSoundFacts, f.carryless.toSoundFacts⟩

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
  | .xbigint, _, _ => ⟨_, .head _, rfl⟩
  | .xkeccak, _, _ => ⟨_, .tail _ (.head _), rfl⟩
  | .xgf128, _, _ => ⟨_, .tail _ (.tail _ (.head _)), rfl⟩
  | .zbc, _, _ => ⟨_, .tail _ (.tail _ (.tail _ (.head _))), rfl⟩

/-- **The slots of the add-ons with exchanges, in Rust's order**: Xbigint, Xkeccak, Xgf128, the
carry-less product. -/
def AddonSoundFacts.slots {laws : inp.HostLaws} (f : inp.AddonSoundFacts laws) :
    List (ExtensionSlots (inp.fullHost laws).toHostObjects) :=
  [f.bigint.slots, f.keccak.slots, f.gf.slots, f.carryless.slots]

/-- **One certificate of the core identities and every add-on's identities.** Take data on which
the core identities or an add-on's identities fail. If the core identities fail, the core's
certificate rejects; otherwise the certificate of the first add-on whose identities fail does.
Each input uses one certificate, so the errors do not add up (`ClaimCertificate.and`). -/
theorem AddonSoundFacts.certify {laws : inp.HostLaws} (f : inp.AddonSoundFacts laws)
    (bound : PublishedPrimeCountBound) {s : Shape}
    (core : ClaimCertificate (fun i => (inp.fullHost laws).remaining s
      ((inp.fullHost laws).defaultRoute s) i) ((inp.fullHost laws).error s)
      ((inp.fullHost laws).CoreIdentities s)) :
    ClaimCertificate (fun i => (inp.fullHost laws).remaining s
      ((inp.fullHost laws).defaultRoute s) i) ((inp.fullHost laws).error s)
      fun i d => (inp.fullHost laws).CoreIdentities s i d ∧
        ∀ e ∈ f.slots, e.semantics.Identities s i d :=
  ((((core.and (f.bigint.certificate s)).and (f.keccak.certificate bound s)).and
    (f.gf.certificate s)).and (f.carryless.certificate s)).mono
    fun _ _ ⟨⟨⟨⟨c, b⟩, k⟩, g⟩, z⟩ => ⟨c, fun e mem => by
      simp only [AddonSoundFacts.slots, List.mem_cons, List.not_mem_nil, or_false] at mem
      rcases mem with rfl | rfl | rfl | rfl
      exacts [b c, k c, g c, z c]⟩

/-- **The add-ons with exchanges cover every enabled add-on other than M and Zicclsm.** -/
theorem AddonSoundFacts.covers {laws : inp.HostLaws} (f : inp.AddonSoundFacts laws) (s : Shape) :
    ∀ a : Addon, a ≠ .m → a ≠ .zicclsm → a.enabled s.configuration = true →
      ∃ e ∈ f.slots, e.semantics.addon = a
  | .m, out, _, _ => absurd rfl out
  | .zicclsm, _, out, _ => absurd rfl out
  | .xbigint, _, _, _ => ⟨_, .head _, rfl⟩
  | .xkeccak, _, _, _ => ⟨_, .tail _ (.head _), rfl⟩
  | .xgf128, _, _, _ => ⟨_, .tail _ (.tail _ (.head _)), rfl⟩
  | .zbc, _, _, _ => ⟨_, .tail _ (.tail _ (.tail _ (.head _))), rfl⟩

/-- **Knowledge soundness of the hosted half from the core and what soundness reads of the
add-ons.** At every admitted shape that is not plain, the core's certificate and the add-ons'
certificates give one certificate of the core identities and the identities of Xbigint,
Xkeccak, Xgf128 and the carry-less product (`AddonSoundFacts.certify`). Those identities, with
the core's check of M and Zicclsm, make the decoded witness a witness of the relation
(`extracts_of_core_addons`), and `fullHost_rbrKnowledgeSound` gives knowledge soundness.
`primeCount` is the published bound on the number of primes in each sampling interval.
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem hostedSound_of_facts (primeCount : PublishedPrimeCountBound) (laws : inp.HostLaws)
    (addons : inp.AddonSoundFacts laws) (core : inp.CoreFacts laws) : inp.HostedSound :=
  fun s admitted _ plain =>
    Spine.fullHost_rbrKnowledgeSound inp.hostedParts inp.hosted.host inp.addonRows
      laws.rows_infix inp.hosted.decode inp.hosted.expose laws.batches_routeFree
      (addonStages_routeFree laws.imageAdvice_routeFree) s
      (addons.certify primeCount (core.sound s admitted plain))
      fun i d h => extracts_of_core_addons addons.slots i d (addons.covers s)
        (core.checks s admitted plain .m (by simp)) (core.checks s admitted plain .zicclsm
          (by simp)) h.1 h.2

/-! ### The honest run of the add-ons -/

/-- **The slots of every add-on at the host.** M and Zicclsm have the empty slots. Their contents
are the inputs' contents (`AddonSlots.contents`) for every add-on. -/
def AddonFacts.slotsOf {laws : inp.HostLaws} (f : inp.AddonFacts laws) :
    Addon → ExtensionSlots (inp.fullHost laws).toHostObjects
  | .xbigint => f.bigint.proved.slots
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
