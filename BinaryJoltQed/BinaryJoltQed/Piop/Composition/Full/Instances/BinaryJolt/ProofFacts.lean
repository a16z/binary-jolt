import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.Gf.Replay
import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.ProductReplay

/-!
# The hypotheses of the add-ons' proofs at a host

Each add-on with exchanges has a proof module that builds an `ExtensionProof` of its slots from
named hypotheses: `BigintParts.proof`, `KeccakParts.provedExtension`, and `proofOfDecodesRun`
for Xgf128 and the carry-less product. This file bundles those hypotheses, at every shape, in two
records per add-on.

* `SoundFacts`: what knowledge soundness reads. These are the replay law (directly, or from the
  view's reading of the decoded run and the core's half) and the certificate of the add-on's
  identities (directly, or from the add-on's route to the whole verifier). From them each add-on
  gives its slots and a certificate that the verifier rejects data on which the core identities
  hold and the add-on's identities fail (`SoundFacts.certificate`).
* `ProofFacts`: the soundness facts and the rest of the proof's fields, which serve completeness
  (`honest`), the ledger (`prices`), the commitment (`encodes`), the provider
  contract (`sources_agree`) and the advice coverage (`advice`). They give the proved add-on
  (`ProofFacts.proved`), whose slots are the soundness facts' slots.

Every field is unproved: each is a fact about the add-on's component at the host's verifier,
named after the field of the proof module that takes it.

## Main definitions

* `BigintParts.SoundFacts`, `KeccakParts.SoundFacts`, `GfParts.SoundFacts`,
  `CarrylessParts.SoundFacts`: what each add-on's soundness reads, with its slots.
* `BigintParts.ProofFacts`, `KeccakParts.ProofFacts`, `GfParts.ProofFacts`,
  `CarrylessParts.ProofFacts`: the hypotheses of each add-on's proof, and the proved add-on.

## Main results

* `SoundFacts.certificate` (for each add-on): where the core identities hold, the verifier
  certifies the add-on's identities.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape)
open Schedule (Addon)
open Spine (BigintParts KeccakParts GfParts CarrylessParts CoreRetiresGf CoreRetiresZbc)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)
open Integer (PublishedPrimeCountBound)

variable {H : Host}

/-! ### Xbigint -/

/-- **What Xbigint's soundness reads at the host `H`.** Unproved: the docstring of
`BigintParts.proof` says what `premise`, `tail`, `keeps` and `outer` need, and `replay` is the
slots' replay law.
The premise must follow from the core identities, since Xbigint comes first in Rust's order
(`ExchangePosition.addons`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:134` (the Xbigint front),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:161` (the registration) -/
structure Spine.BigintParts.SoundFacts (C : BigintParts H.toHostObjects) where
  /-- The core and the Xbigint identities make the Xbigint steps valid on the decoded run. -/
  replay : C.Replay
  /-- What Xbigint assumes on committed data. -/
  premise : (s : Shape) → H.Instance s → (H.Bundle s).Data → Prop
  /-- The core identities give Xbigint's premise. -/
  premise_of_core : ∀ s i d, H.CoreIdentities s i d → premise s i d
  /-- The claim the front's tail hands on about its primitive, advice and auxiliary leaves. -/
  deferred : (s : Shape) → H.Instance s → C.Fronted s → (H.Bundle s).Data → Prop
  /-- The front's tail is certified at its ledger rows. -/
  tail : C.TailChecked deferred
  /-- The front's tail returns the host's data it starts from. -/
  keeps : C.TailKeeps
  /-- Where Xbigint is on, the exchange before `spartan.outer` gives the identities under the
  premise, and its certificate lifts to the whole verifier. -/
  outer : ∀ s, Addon.xbigint.enabled s.configuration = true → C.OuterRoute deferred s (premise s)

/-- The Xbigint slots at the replay law of the soundness facts. -/
abbrev Spine.BigintParts.SoundFacts.slots {C : BigintParts H.toHostObjects} (h : C.SoundFacts) :
    ExtensionSlots H.toHostObjects :=
  C.slots h.replay

/-- **Where the core identities hold, the verifier certifies Xbigint's identities.** Where
Xbigint is off its identities hold on every data; where it is on, the certificate is the one of
the exchange before `spartan.outer`, lifted (`BigintParts.sound_of_outer`). -/
theorem Spine.BigintParts.SoundFacts.certificate {C : BigintParts H.toHostObjects}
    (h : C.SoundFacts) (s : Shape) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => H.CoreIdentities s i d → h.slots.semantics.Identities s i d :=
  (BigintParts.sound_of_outer C h.replay h.tail h.keeps (h.premise s) (h.outer s)).mono
    fun i d ids core => ids (h.premise_of_core s i d core)

/-- **The hypotheses of the Xbigint proof at the host `H`**, those of `BigintParts.proof` at
every shape. Unproved: the docstring of `BigintParts.proof` says what each needs. -/
structure Spine.BigintParts.ProofFacts (C : BigintParts H.toHostObjects) extends
    Spine.BigintParts.SoundFacts C where
  /-- An honest input passes the Xbigint exchanges. -/
  honest : ∀ s x w, H.HonestInput s x w → HonestAddonPasses H (C.slots replay) s x w
  /-- The honest commitment holds the Xbigint records in the declared placement. -/
  encodes : ∀ s x w, H.HonestInput s x w → H.EncodesRecords s x w .xbigint
  /-- The slots' cycle providers read the native openings. -/
  sources_agree : ∀ s i e r (d : (H.Bundle s).Data) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin s.core.logT → F128) (native : List F128),
    H.NativeTrue s d bitPoint cyclePoint native →
    ∀ p ∈ (C.slots replay).contents.cycleProviders s i e r,
      p.SourcesAgree d bitPoint cyclePoint native
  /-- The Xbigint term of the advice coverage equation is the host's. -/
  advice : ∀ s i d r,
    (C.slots replay).contents.adviceCount s i d r = H.coverageTerm s i d .xbigint r

/-- **Xbigint as a proved add-on**, from its hypotheses. -/
def Spine.BigintParts.ProofFacts.proved {C : BigintParts H.toHostObjects} (h : C.ProofFacts) :
    ProvedExtension H SupportFlags.all :=
  ⟨_, C.proof h.replay SupportFlags.all h.premise h.tail h.keeps (fun s _ => h.outer s)
    (fun s _ => h.honest s) (fun s _ => h.encodes s)
    (fun s _ => h.sources_agree s) (fun s _ => h.advice s)⟩

/-! ### Xkeccak -/

/-- **What Xkeccak's soundness reads at the host `H`**: the replay law and the certificate of
the Keccak relation, those of `KeccakParts.provedExtension`. Unproved: each is a fact about the
Keccak component at the host's verifier.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:114` (the Keccak chain) -/
structure Spine.KeccakParts.SoundFacts (C : KeccakParts H.toHostObjects) : Prop where
  /-- The core and the Keccak relation make the Xkeccak steps valid on the decoded run. -/
  replay : C.Replay
  /-- The verifier certifies the Keccak relation. -/
  sound : PublishedPrimeCountBound → ∀ s,
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => True → (C.slots replay).semantics.Identities s i d

/-- The Xkeccak slots at the replay law of the soundness facts. -/
abbrev Spine.KeccakParts.SoundFacts.slots {C : KeccakParts H.toHostObjects} (h : C.SoundFacts) :
    ExtensionSlots H.toHostObjects :=
  C.slots h.replay

/-- **Where the core identities hold, the verifier certifies Xkeccak's identities.** Its premise
is `True`. -/
theorem Spine.KeccakParts.SoundFacts.certificate {C : KeccakParts H.toHostObjects}
    (h : C.SoundFacts) (bound : PublishedPrimeCountBound) (s : Shape) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => H.CoreIdentities s i d → h.slots.semantics.Identities s i d :=
  (h.sound bound s).mono fun _ _ ids _ => ids trivial

/-- **The hypotheses of Xkeccak's proof at the host `H`**, those of
`KeccakParts.provedExtension` at every shape. Unproved: each is a fact about the Keccak
component at the host's verifier. -/
structure Spine.KeccakParts.ProofFacts (C : KeccakParts H.toHostObjects) : Prop extends
    Spine.KeccakParts.SoundFacts C where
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

/-! ### Xgf128 -/

/-- **What the Xgf128 soundness reads at the host `H`**, those of `GfParts.proofOfDecodesRun`.
Unproved: `law` and `core` are facts about the core's model of the trace (`GfParts.DecodesRun`,
`CoreRetiresGf`), and `route` is the product segment with its unproved lift to the whole
verifier.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:118` (`RegisteredProduct::prepare`) -/
structure Spine.GfParts.SoundFacts (C : GfParts H.toHostObjects) where
  /-- The view reads the decoded run at each Xgf128 step. -/
  law : C.DecodesRun
  /-- Given the destination words, the core retires the Xgf128 steps. -/
  core : CoreRetiresGf H.toHostObjects
  /-- The product segment and its route to the whole verifier. -/
  route : ∀ s, Addon.xgf128.enabled s.configuration = true → C.SegmentRoute s

/-- The Xgf128 slots at the replay law that the soundness facts give. -/
abbrev Spine.GfParts.SoundFacts.slots {C : GfParts H.toHostObjects} (h : C.SoundFacts) :
    ExtensionSlots H.toHostObjects :=
  C.slots (GfParts.replay_of_decodesRun h.law h.core)

/-- **Where the core identities hold, the verifier certifies the Xgf128 identities**
(`GfParts.sound_of_decodesRun`). -/
theorem Spine.GfParts.SoundFacts.certificate {C : GfParts H.toHostObjects} (h : C.SoundFacts)
    (s : Shape) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => H.CoreIdentities s i d → h.slots.semantics.Identities s i d :=
  C.sound_of_decodesRun h.law h.core (fun i d => H.CoreIdentities s i d) (h.route s)

/-- **The hypotheses of the Xgf128 proof at the host `H`**, those of
`GfParts.proofOfDecodesRun` at every shape. Unproved: each is a fact about the product component
at the host's verifier. -/
structure Spine.GfParts.ProofFacts (C : GfParts H.toHostObjects) extends
    Spine.GfParts.SoundFacts C where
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

/-! ### The carry-less product -/

/-- **What the carry-less product's soundness reads at the host `H`**, those of
`CarrylessParts.proofOfDecodesRun`. Unproved, as for `GfParts.SoundFacts`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:204` (the products) -/
structure Spine.CarrylessParts.SoundFacts (C : CarrylessParts H.toHostObjects) where
  /-- The view reads the decoded run at each carry-less step. -/
  law : C.DecodesRun
  /-- Given the destination word, the core retires the carry-less steps. -/
  core : CoreRetiresZbc H.toHostObjects
  /-- The product segment and its route to the whole verifier. -/
  route : ∀ s, Addon.zbc.enabled s.configuration = true → C.SegmentRoute s

/-- The carry-less slots at the replay law that the soundness facts give. -/
abbrev Spine.CarrylessParts.SoundFacts.slots {C : CarrylessParts H.toHostObjects}
    (h : C.SoundFacts) : ExtensionSlots H.toHostObjects :=
  C.slots (CarrylessParts.replay_of_decodesRun h.law h.core)

/-- **Where the core identities hold, the verifier certifies the carry-less identities**
(`CarrylessParts.sound_of_decodesRun`). -/
theorem Spine.CarrylessParts.SoundFacts.certificate {C : CarrylessParts H.toHostObjects}
    (h : C.SoundFacts) (s : Shape) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => H.CoreIdentities s i d → h.slots.semantics.Identities s i d :=
  C.sound_of_decodesRun h.law h.core (fun i d => H.CoreIdentities s i d) (h.route s)

/-- **The hypotheses of the carry-less product's proof at the host `H`**, those of
`CarrylessParts.proofOfDecodesRun` at every shape. Unproved, as for `GfParts.ProofFacts`. -/
structure Spine.CarrylessParts.ProofFacts (C : CarrylessParts H.toHostObjects) extends
    Spine.CarrylessParts.SoundFacts C where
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

end BinaryJoltQed.Piop.Composition.Full
