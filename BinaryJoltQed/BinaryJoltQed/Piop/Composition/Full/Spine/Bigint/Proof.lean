import BinaryJoltQed.Piop.Composition.Full.Interface.Examples
import BinaryJoltQed.Piop.Composition.Full.Interface.PricedExchange
import BinaryJoltQed.Piop.Composition.Full.Spine.Bigint.Prices

/-!
# The proofs of Xbigint, as far as the stages certify them

The assembled soundness theorem reads, for each add-on, its slots together with an
`ExtensionProof` of them (`ProvedExtension`). Of the proof's seven fields it reads three:
`premise` and `sound` through the add-on's soundness block (`ExtensionProof.block`,
`blocksOf`), and `advice` through the combined advice sum
(`combinedAdviceCount_eq_coverage`). It also reads the slots' `replay` law
(`ExtensionSemantics.replay`), which turns the identities into valid steps of the decoded run.
`honest`, `prices`, `encodes` and `sources_agree` serve completeness, the ledger and the
provider contract.

The slots are `BigintParts.slots` (`Full/Spine/Bigint/Contents.lean`), which put the Xbigint
stage scripts at their exchange positions. The general lemmas below hold for any slots whose
add-on is Xbigint; `proof` applies them to that value.

* `sound`: where Xbigint is off, the identities hold on every data
  (`ExtensionSemantics.identities_of_disabled`), so the certificate is free. Only the shapes with
  Xbigint on need a certificate of the whole verifier (`sound_of_route`).
* `prices`: where Xbigint is off, the slots are empty (`ExtensionSlots.disabled_empty`), so they
  have no rows and the empty exchange at every position (`prices_of_disabled`). Where it is on,
  `BigintParts.pricesOn` (`Full/Spine/Bigint/Prices.lean`) prices them, given the tail's rows.

The other fields stay named premises of `proof`.

## Main definitions

* `BigintParts.proof`: the proofs of the slots `BigintParts.slots`, with `sound` and `prices`
  reduced to the shapes where Xbigint is on. With the slots it forms the `ProvedExtension` value
  that the assembled soundness theorem takes.

## Main results

* `BigintParts.sound_of_route`: the `sound` field at one shape from a certificate where Xbigint
  is on.
* `BigintParts.prices_of_disabled`: where Xbigint is off, the ledger prices the slots.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts

open Spec.Full.Epoch1 (Shape)
open Schedule (Addon)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)

variable {H : Host} (ext : ExtensionSlots H.toHostObjects)

/-- Where Xbigint is off, the slots' add-on is disabled. -/
private theorem disabled_of_off (addon : ext.semantics.addon = .xbigint) {s : Shape}
    (off : ¬ Addon.xbigint.enabled s.configuration = true) :
    ext.semantics.enabled s.configuration = false := by
  rw [ExtensionSemantics.enabled, addon]
  exact Bool.eq_false_of_ne_true off

/-- **The verifier certifies Xbigint's identities at one shape, given a certificate where
Xbigint is on.** Where Xbigint is off, the identities hold on every data, and a true claim has a
certificate at every error. -/
theorem sound_of_route (addon : ext.semantics.addon = .xbigint) {s : Shape}
    (premise : H.Instance s → (H.Bundle s).Data → Prop)
    (route : Addon.xbigint.enabled s.configuration = true →
      ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
        fun i d => premise i d → ext.semantics.Identities s i d) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => premise i d → ext.semantics.Identities s i d := by
  by_cases on : Addon.xbigint.enabled s.configuration = true
  · exact route on
  · exact ExtensionProof.sound_of_checked fun i d => Router.Slots.Checked.of_holds fun _ =>
      ext.semantics.identities_of_disabled s i d (disabled_of_off ext addon on)

/-- **Where the add-on is off, the ledger prices its slots.** Disabled slots are empty: they have
no rows and the empty exchange at every position, and the empty list prices the empty protocol.
-/
theorem prices_of_disabled {s : Shape} (off : ext.semantics.enabled s.configuration = false) :
    AddonPricesMatch H ext.semantics.addon ext.contents s := by
  have empty := ext.disabled_empty s off
  intro p
  refine ⟨⟨fun _ => ?_, fun _ => empty.skips p⟩, fun _ _ => empty.events p⟩
  rw [empty.events p, empty.spec p]
  exact exactlyPricedBy_done

/-- **The proofs of Xbigint's slots `BigintParts.slots`.** `sound` is `sound_of_route` and
`prices` is `prices_of_disabled` where Xbigint is off. Each other input is an unproved fact
named after its field; what each needs:

* `premise`: what Xbigint assumes on committed data. The registration assumes the membership
  of each class (`Bigint.ClassRecords.MembershipHolds`), and the record phase assumes true
  pushes and counts (`Bigint.RecordInputsTrue`), which the cycle member's certificate gives.
* `route`: a certificate of the whole verifier after the commitments where Xbigint is on. The
  stages have certificates at their ledger rows (`registration_checkedAt_shape`,
  `records_checkedAt_increment`) and the slot gathers and cycle member have the provider
  contract (`BigintGathers.provider_sourcesAgree`). Missing: the lift of these certificates
  through the host stages, as `Products.ProductSegment.checked_remaining` does for the products.
* `honest`: the honest run's Xbigint values pass each stage. Missing: completeness of each
  stage.
* `tailPriced`: where Xbigint is on, the tail's rows price the front's tail
  (`BigintParts.TailPriced`). With it `BigintParts.pricesOn` gives `prices`: the front's head,
  the registration's and the record phase's rows are the ledger's. Missing: the tail's spec as
  the library's payload and forest parts.
* `encodes`: the honest commitment holds Xbigint's records. Missing: the placement of the
  Xbigint records in the commitment.
* `sources_agree`: every provider's source values are its tables at the common points. The
  Xbigint provider has it (`BigintGathers.provider_sourcesAgree`); missing: the slots'
  providers as that provider.
* `advice`: the slots' advice term is the host's coverage term for Xbigint, the live-record
  count of the classes (`MemberClass.trueCount_eq` gives it at a one-hot pointer).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:148` (registration),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:465` (`RegisteredBigint::prepare`) -/
def proof (C : BigintParts H.toHostObjects) (replay : C.Replay) (support : SupportFlags)
    (premise : (s : Shape) → H.Instance s → (H.Bundle s).Data → Prop)
    (route : Integer.PublishedPrimeCountBound → ∀ s, SupportedShape support s →
      Addon.xbigint.enabled s.configuration = true →
      ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
        fun i d => premise s i d → (C.slots replay).semantics.Identities s i d)
    (honest : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      HonestAddonPasses H (C.slots replay) s x w)
    (tailPriced : ∀ s, SupportedShape support s → Addon.xbigint.enabled s.configuration = true →
      C.TailPriced s)
    (encodes : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      H.EncodesRecords s x w .xbigint)
    (sources_agree : ∀ s, SupportedShape support s → ∀ i e r (d : (H.Bundle s).Data)
      (bitPoint : Fin wordBits → F128) (cyclePoint : Fin s.core.logT → F128)
      (native : List F128), H.NativeTrue s d bitPoint cyclePoint native →
      ∀ p ∈ (C.slots replay).contents.cycleProviders s i e r,
        p.SourcesAgree d bitPoint cyclePoint native)
    (advice : ∀ s, SupportedShape support s → ∀ i d r,
      (C.slots replay).contents.adviceCount s i d r = H.coverageTerm s i d .xbigint r) :
    ExtensionProof H (C.slots replay) support where
  premise := premise
  sound bound s hs := sound_of_route (C.slots replay) rfl (premise s) (route bound s hs)
  honest := honest
  prices s hs := by
    by_cases on : Addon.xbigint.enabled s.configuration = true
    · exact C.pricesOn replay on (tailPriced s hs on)
    · exact prices_of_disabled (C.slots replay) (disabled_of_off (C.slots replay) rfl on)
  encodes := encodes
  sources_agree := sources_agree
  advice := advice

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
