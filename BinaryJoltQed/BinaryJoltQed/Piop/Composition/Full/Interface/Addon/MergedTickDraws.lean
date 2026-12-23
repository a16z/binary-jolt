import BinaryJoltQed.Piop.Chains.Defs.MergedTick
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.SharedTickDraws

/-!
# The priced draws of the shared tick with a merged draw

Rust draws the Keccak product point and then the two batching coefficients, with no message
between them. Its grinding schedule prices the three field elements as one row: the product row,
with three coordinates at loss 47. The merged tick (`Chains.mergedTick`) draws them as one
challenge. So its draws match the ledger's rows of a shared tick exactly
(`mergedTickSpec_exactlyPricedBy`). The tick as wired today takes one draw more
(`fullTick_drawsOn_eq_succ`).

## Main results

* `productRow_exactlyPricedBy`: the product row prices the merged draw.
* `mergedTickSpec_exactlyPricedBy`: the ledger's rows of a shared tick price the merged tick.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Interaction.TwoParty.Lens
open Verifier.Transcript (F128)
open Chains (Layer SplitOpening MergedChallenge mergedTickSpec oneDrawSpec)
open Ledger.Full (KeccakShape tickEvents keccakProductEvents)

variable {O : OracleBundle} {X Y : Type}

/-- **The merged challenge has more than one value.** The two coefficients alone take many
values, and a point exists because it is drawn. -/
theorem not_subsingleton_mergedChallenge {C : Type} (w : SplitOpening O Y C) :
    ¬ Subsingleton (MergedChallenge w) := by
  intro single
  obtain ⟨point⟩ := (inferInstance : Nonempty w.Point)
  have many : ¬ Subsingleton (Fin 2 → F128) := fun s =>
    absurd ((subsingleton_vector_iff 2).1 s) (by decide)
  exact many ⟨fun a b => congrArg Prod.snd (Subsingleton.elim (point, a) (point, b))⟩

/-- **The product row prices the merged draw.** The row `keccakProductEvents layer true` has one
node: three coordinates at loss 47. The merged draw is one challenge with more than one value.
`crates/binary-jolt-keccak-gkr/src/schedule.rs:53` (`gkr_phases_with_ticks`) -/
theorem productRow_exactlyPricedBy (layer : ℕ) {C : Type} (w : SplitOpening O Y C) :
    ExactlyPricedBy (keccakProductEvents layer true) (oneDrawSpec (MergedChallenge w)) :=
  PricedByNodeCount.challenge (not_subsingleton_mergedChallenge w) PricedByNodeCount.done _ rfl

/-- **The ledger's rows of a shared tick price the merged tick exactly.** The first opening and
the body of the second take no row. The merged draw takes the product row. The batched rounds,
the reports and the closings take the rows after it (`sharedTickRoundRows_exactlyPricedBy`).

The premises fix the shape of the two layers:
* the BitZ layer has `parentVars bitz` rounds, and the Keccak layer `layerRounds`;
* the BitZ opening and the Keccak body draw nothing;
* each closing draws one priced challenge, the BitZ child selector and `β`.
`crates/binary-jolt-keccak-gkr/src/schedule.rs:53` (`gkr_phases_with_ticks`),
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:366` (`Tick::verify`) -/
theorem mergedTickSpec_exactlyPricedBy {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ) {u : Layer O X} {v : Layer O Y}
    (w : SplitOpening O Y v.Claim)
    (roundsFirst : u.rounds = schedule.parentVars bitz) (roundsSecond : v.rounds = keccak.layerRounds)
    (openFirst : PricedByNodeCount 0 u.openSpec) (body : PricedByNodeCount 0 w.bodySpec)
    (closeFirst : PricedByNodeCount 1 u.closeSpec) (closeSecond : PricedByNodeCount 1 v.closeSpec) :
    ExactlyPricedBy (tickEvents schedule keccak (some bitz) (some layer)) (mergedTickSpec u v w) := by
  have whole := ExactlyPricedBy.append (openFirst [] rfl) fun _ =>
    ExactlyPricedBy.append (body [] rfl) fun _ =>
      ExactlyPricedBy.append (productRow_exactlyPricedBy layer w) fun _ =>
        sharedTickRoundRows_exactlyPricedBy schedule keccak bitz layer roundsFirst roundsSecond
          closeFirst closeSecond
  rwa [List.nil_append, List.nil_append, ← tickEvents_shared_eq] at whole

end BinaryJoltQed.Piop.Composition.Full
