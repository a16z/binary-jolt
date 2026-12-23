import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.SharedForest
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.SharedTickDraws

/-!
# The pricing premise of a shared tick

`SharedTickPriced` asks that each shared tick take exactly as many priced draws as its ledger
rows have nodes. Those rows have three nodes more than batched rounds: the product row, the
BitZ child draw and `β` (`length_ledgerNodes_tickEvents_shared`).

The tick spec as wired today, `Chains.tickSpec`, does not meet the premise. It draws the
product point and the batching coefficients as two challenges, where Rust and the ledger have
one row (`fullTick_not_exactlyPricedBy`). So this file does not discharge the premise for it.

It discharges the premise for any tick spec that counts the right number of draws
(`sharedTickPriced_of_nodeCount`). A tick that draws the product point and the coefficients as
one challenge, then runs `Chains.tickSumcheckSpec`, counts that number (`mergedTick_pricedByNodeCount`).
A merged-challenge tick spec of that form discharges the premise with no other change.

## Main results

* `sharedTickPriced_of_nodeCount`: ticks with the ledger's node count meet the premise.
* `mergedTick_pricedByNodeCount`: one merged opening draw, then the batched rounds, counts it.
* `fullTick_not_exactlyPricedBy`: today's shared tick is not exactly priced by its rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Verifier.Transcript (F128)
open Chains (Layer tickSpec tickSumcheckSpec tickRounds)
open Ledger.Full (KeccakShape tickEvents keccakDepth)
open Piop.Keccak (Params)
open Piop.Keccak.Link (gkrShape)

variable {O : OracleBundle} {X Y : Type}

/-- **Ticks with the ledger's node count meet the pricing premise.** If each shared tick
`shared bitz layer` takes one priced draw per batched round and three more on every path, then
`SharedTickPriced` holds.

The three more are the product row, the BitZ child draw and `β`. The premise `counted` is
needed only for layers that exist in their chains.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:341` (`Tick::verify`) -/
theorem sharedTickPriced_of_nodeCount {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (shared : ℕ → ℕ → OracleProtocolSpec)
    (counted : ∀ bitz layer, bitz < schedule.layerCount → layer < keccakDepth →
      PricedByNodeCount (max (schedule.parentVars bitz) keccak.layerRounds + 3)
        (shared bitz layer)) :
    SharedTickPriced schedule keccak shared := fun bitz layer inside inDepth =>
  counted bitz layer inside inDepth _ (length_ledgerNodes_tickEvents_shared schedule keccak bitz layer)

/-- **A tick with one merged opening draw counts the ledger's nodes.** The opening `opening`
takes one priced draw: the product point with the two coefficients, as Rust draws them. The
batched rounds and the closings follow as in `Chains.tickSumcheckSpec`.

The premises fix the shape of the two layers: the BitZ layer has `parentVars bitz` rounds, the
Keccak layer `layerRounds`, and each closing draws one priced challenge.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:366` (`Tick::verify`) -/
theorem mergedTick_pricedByNodeCount {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz : ℕ) {u : Layer O X} {v : Layer O Y}
    {opening : OracleProtocolSpec}
    (roundsFirst : u.rounds = schedule.parentVars bitz) (roundsSecond : v.rounds = keccak.layerRounds)
    (merged : PricedByNodeCount 1 opening)
    (closeFirst : PricedByNodeCount 1 u.closeSpec) (closeSecond : PricedByNodeCount 1 v.closeSpec) :
    PricedByNodeCount (max (schedule.parentVars bitz) keccak.layerRounds + 3)
      (FreeM.append opening fun _ => tickSumcheckSpec u v) :=
  (merged.append fun _ => tickSumcheckSpec_pricedByNodeCount closeFirst closeSecond).congr (by
    rw [tickRounds, roundsFirst, roundsSecond]
    omega)

/-- **Today's shared tick is not exactly priced by its rows.** On any path it takes one priced
draw more than its rows have nodes (`fullTick_drawsOn_eq_succ`). So `SharedTickPriced` fails for
`Chains.tickSpec`, and the shared forest needs the merged-challenge tick.

The premise `points` is needed: a product point set with one element draws nothing. The path
`path` is any run of the tick. -/
theorem fullTick_not_exactlyPricedBy {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ)
    (steps : Integer.BitzLayerSteps (Piop.Keccak.keccakTables (gkrShape keccak) F128) X schedule
      bitz)
    (params : Params F128) [SampleableType params.productPoints]
    (points : 1 < params.productPoints.card) (k : Fin (gkrShape keccak).depth)
    (path : FreeM.Path
      (tickSpec (Integer.bitzLayer schedule steps) (Piop.Keccak.chainLayer params k))) :
    ¬ ExactlyPricedBy (tickEvents schedule keccak (some bitz) (some layer))
      (tickSpec (Integer.bitzLayer schedule steps) (Piop.Keccak.chainLayer params k)) := by
  intro priced
  have more := fullTick_drawsOn_eq_succ schedule keccak bitz layer steps params points k path
  rw [priced.exact path] at more
  omega

end BinaryJoltQed.Piop.Composition.Full
