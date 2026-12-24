import BinaryJoltQed.Piop.Composition.Full.Interface.Examples
import BinaryJoltQed.Piop.Composition.Full.Interface.PricedExchange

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

No value of Xbigint's slots exists yet: the Xbigint parts have certificates stage by stage
(`Full/Proofs/Bigint/StageChain.lean` lists them), but they are not one `SlotContents` value.
So this file takes the slots `ext` as a parameter, with the fact that their add-on is Xbigint,
and assembles the proof from what holds for every such value.

* `sound`: where Xbigint is off, the identities hold on every data
  (`ExtensionSemantics.identities_of_disabled`), so the certificate is free. Only the shapes with
  Xbigint on need a certificate of the whole verifier (`sound_of_route`).
* `prices`: where Xbigint is off, the slots are empty (`ExtensionSlots.disabled_empty`), so they
  have no rows and the empty exchange at every position (`prices_of_disabled`).

The other fields stay named premises of `proof`.

## Main definitions

* `BigintParts.proof`: the proofs of Xbigint's slots, with `sound` and `prices` reduced to the
  shapes where Xbigint is on. With the slots `ext` it forms the `ProvedExtension` value that the
  assembled soundness theorem takes.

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

/-- **The proofs of Xbigint's slots.** `sound` is `sound_of_route` and `prices` is
`prices_of_disabled` where Xbigint is off. Each other input is an unproved fact named after its
field; what each needs:

* `premise`: what Xbigint assumes on committed data. The registration assumes the membership
  of each class (`Bigint.ClassRecords.MembershipHolds`), and the record phase assumes true
  pushes and counts (`Bigint.RecordInputsTrue`), which the cycle member's certificate gives.
* `route`: a certificate of the whole verifier after the commitments where Xbigint is on. The
  stages have certificates at their ledger rows (`registration_checkedAt_shape`,
  `records_checkedAt_increment`) and the slot gathers and cycle member have the provider
  contract (`BigintGathers.provider_sourcesAgree`). Missing: the Xbigint contents as one
  `SlotContents` value and the lift of these certificates through the host stages, as
  `Products.ProductSegment.checked_remaining` does for the products.
* `honest`: the honest run's Xbigint values pass each stage. Missing: completeness of each
  stage.
* `pricesOn`: the ledger's rows price the slots where Xbigint is on. The record phase's rows
  price its exchange exactly (`recordsExchange_exactlyPricedBy`) and the outer stage is priced
  at the joint plan (`ledgerShape_outerEvents_exactlyPricedBy_jointPlan`). Missing: the
  slots' rows and specs as those exchanges.
* `encodes`: the honest commitment holds Xbigint's records. Missing: the placement of the
  Xbigint records in the commitment.
* `sources_agree`: every provider's source values are its tables at the common points. The
  Xbigint provider has it (`BigintGathers.provider_sourcesAgree`); missing: the slots'
  providers as that provider.
* `advice`: the slots' advice term is the host's coverage term for Xbigint, the live-record
  count of the classes (`MemberClass.trueCount_eq` gives it at a one-hot pointer).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:148` (registration),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:465` (`RegisteredBigint::prepare`) -/
def proof (support : SupportFlags) (addon : ext.semantics.addon = .xbigint)
    (premise : (s : Shape) → H.Instance s → (H.Bundle s).Data → Prop)
    (route : Integer.PublishedPrimeCountBound → ∀ s, SupportedShape support s →
      Addon.xbigint.enabled s.configuration = true →
      ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
        fun i d => premise s i d → ext.semantics.Identities s i d)
    (honest : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      HonestAddonPasses H ext s x w)
    (pricesOn : ∀ s, SupportedShape support s → Addon.xbigint.enabled s.configuration = true →
      AddonPricesMatch H ext.semantics.addon ext.contents s)
    (encodes : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      H.EncodesRecords s x w ext.semantics.addon)
    (sources_agree : ∀ s, SupportedShape support s → ∀ i e r (d : (H.Bundle s).Data)
      (bitPoint : Fin wordBits → F128) (cyclePoint : Fin s.core.logT → F128)
      (native : List F128), H.NativeTrue s d bitPoint cyclePoint native →
      ∀ p ∈ ext.contents.cycleProviders s i e r, p.SourcesAgree d bitPoint cyclePoint native)
    (advice : ∀ s, SupportedShape support s → ∀ i d r,
      ext.contents.adviceCount s i d r = H.coverageTerm s i d ext.semantics.addon r) :
    ExtensionProof H ext support where
  premise := premise
  sound bound s hs := sound_of_route ext addon (premise s) (route bound s hs)
  honest := honest
  prices s hs := by
    by_cases on : Addon.xbigint.enabled s.configuration = true
    · exact pricesOn s hs on
    · exact prices_of_disabled ext (disabled_of_off ext addon on)
  encodes := encodes
  sources_agree := sources_agree
  advice := advice

end BinaryJoltQed.Piop.Composition.Full.Spine.BigintParts
