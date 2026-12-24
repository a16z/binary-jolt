import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Slots
import BinaryJoltQed.Piop.Composition.Full.Interface.Examples

/-!
# Xkeccak as a proved add-on, from its remaining certificates

`ExtensionProof` asks six things of an add-on. For Xkeccak, this file proves one and takes the
others as hypotheses, each named after its field.

* `sources_agree` holds with no premise: Xkeccak gives `router.cycles` no provider
  (`KeccakParts.slots_cycleProviders`). Its RAM gathers are read by `router.slots` only
  (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:178`, `register_ram`).
* `premise` is `True`: Xkeccak assumes nothing on committed data.
* `sound`, `honest`, `prices`, `encodes` and `advice` are hypotheses of `KeccakParts.proofOf`.

## Main definitions

* `KeccakParts.proofOf`: the proofs of the Xkeccak slots, from the five remaining fields.
* `KeccakParts.provedExtension`: Xkeccak as a `ProvedExtension`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape)
open Verifier.Transcript (F128)
open Integer.Bridge (wordBits)

namespace KeccakParts

variable {H : Host} (C : KeccakParts H.toHostObjects) (replay : C.Replay)

/-- **The proofs of Xkeccak, from the five fields it does not prove.** The premise is `True`.
Source agreement holds because Xkeccak has no provider. The other fields are hypotheses named after
the fields of `ExtensionProof`.

What each hypothesis needs.
* `sound`: the verifier certifies the Keccak relation. It spans the native chain and the GKR
  (stage `keccakNative`), the RAM gathers (`keccakRam`), the early link (`keccakRecords`, with
  the partitions' early members at `memory.bytecode`) and the routing finish (`keccakFinish`).
* `honest`: an honest input passes the two Xkeccak exchanges and the early members.
* `prices`: the ledger prices `nativeEvents` and `linkEvents`.
* `encodes`: the honest commitment holds the Keccak records in the declared placement.
* `advice`: `adviceCount` is the host's Keccak term of the advice coverage equation. -/
def proofOf (support : SupportFlags)
    (sound : Integer.PublishedPrimeCountBound → ∀ s, SupportedShape support s →
      ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
        fun i d => True → (C.slots replay).semantics.Identities s i d)
    (honest : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      HonestAddonPasses H (C.slots replay) s x w)
    (prices : ∀ s, SupportedShape support s →
      AddonPricesMatch H (C.slots replay).semantics.addon (C.slots replay).contents s)
    (encodes : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      H.EncodesRecords s x w .xkeccak)
    (advice : ∀ s, SupportedShape support s → ∀ i d r,
      (C.slots replay).contents.adviceCount s i d r = H.coverageTerm s i d .xkeccak r) :
    ExtensionProof H (C.slots replay) support where
  premise _ _ _ := True
  sound := sound
  honest := honest
  prices := prices
  encodes := encodes
  sources_agree s _ i e r _ _ _ _ _ p mem := by
    rw [C.slots_cycleProviders replay s i e r] at mem
    exact absurd mem List.not_mem_nil
  advice := advice

/-- **Xkeccak as a proved add-on**, from the hypotheses of `proofOf`. -/
def provedExtension (support : SupportFlags)
    (sound : Integer.PublishedPrimeCountBound → ∀ s, SupportedShape support s →
      ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
        fun i d => True → (C.slots replay).semantics.Identities s i d)
    (honest : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      HonestAddonPasses H (C.slots replay) s x w)
    (prices : ∀ s, SupportedShape support s →
      AddonPricesMatch H (C.slots replay).semantics.addon (C.slots replay).contents s)
    (encodes : ∀ s, SupportedShape support s → ∀ x w, H.HonestInput s x w →
      H.EncodesRecords s x w .xkeccak)
    (advice : ∀ s, SupportedShape support s → ∀ i d r,
      (C.slots replay).contents.adviceCount s i d r = H.coverageTerm s i d .xkeccak r) :
    ProvedExtension H support :=
  ⟨C.slots replay, C.proofOf replay support sound honest prices encodes advice⟩

end KeccakParts

end BinaryJoltQed.Piop.Composition.Full.Spine
