import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakNative
import BinaryJoltQed.Piop.Integer.Exponent.Chains.Stream
import BinaryJoltQed.Piop.Ledger.Proofs.Full.KeccakTicks

/-!
# The priced draws of a shared tick

A shared tick batches one BitZ layer and one Keccak layer into one Sum-check. This file counts
the priced draws of the tick as `Chains.tick` wires it, and compares them with the ledger's rows
of the tick (`Ledger.Full.tickEvents`).

Rust draws the Keccak product point and then the two batching coefficients, with no message
between them. Its grinding schedule prices these three field elements as one row: the product
row, at loss 47. The ledger has that one row. The tick spec draws the product point at the end
of the Keccak opening, and the coefficients as a second challenge. So the tick as wired takes one
priced draw more than its ledger rows (`fullTick_drawsOn_eq_succ`).

Everything from the batched rounds on matches the ledger row for row
(`sharedTickRoundRows_exactlyPricedBy`). Only the product row is split in two.

## Main definitions

* `sharedTickRoundRows`: the ledger rows of a shared tick after the product row.

## Main results

* `scheduledRounds_pricedByNodeCount`: `n` scheduled Sum-check rounds take `n` nodes.
* `tickSpec_pricedByNodeCount`: the priced draws of a tick, from those of its layers.
* `sharedTickRoundRows_exactlyPricedBy`: the joint window, the BitZ child draw and `β`.
* `fullTick_drawsOn_eq_succ`: the full tick takes one draw more than the ledger has rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Interaction.TwoParty.Lens
open Verifier.Transcript (F128)
open Chains (Layer tickSpec tickSumcheckSpec tickRounds)
open Ledger.Full (KeccakShape tickEvents tickPartnerEvents keccakBetaEvents keccakProductEvents
  sharedDegrees)
open Piop.Keccak (Params)
open Piop.Keccak.Link (gkrShape)

variable {O : OracleBundle} {X Y : Type}

/-! ### The draws of a tick -/

/-- **`n` scheduled Sum-check rounds take `n` nodes.** Each round is a prover message, then one
field element from the verifier. The degree of each round does not matter here. -/
theorem scheduledRounds_pricedByNodeCount (bound : ℕ) (degreeLeft : ℕ → ℕ) :
    ∀ n : ℕ, PricedByNodeCount n (Hosted.scheduledSumcheckProtocolSpec bound degreeLeft n)
  | 0 => PricedByNodeCount.done
  | n + 1 => by
    have round : PricedByNodeCount 1
        (Hosted.scheduledCodec bound (degreeLeft n)).roundProtocolSpec :=
      PricedByNodeCount.message fun _ =>
        PricedByNodeCount.challenge (not_subsingleton F128) PricedByNodeCount.done
    have all : PricedByNodeCount (1 + n)
        (Hosted.scheduledSumcheckProtocolSpec bound degreeLeft (n + 1)) :=
      PricedByNodeCount.append round fun _ => scheduledRounds_pricedByNodeCount bound degreeLeft n
    rwa [Nat.add_comm] at all

/-- **The draws of a tick from its batched rounds on.** The batched rounds take one node each.
The two reports are prover messages and take none. The two closings take `c` and `d`. -/
theorem tickSumcheckSpec_pricedByNodeCount {u : Layer O X} {v : Layer O Y} {c d : ℕ}
    (closeFirst : PricedByNodeCount c u.closeSpec) (closeSecond : PricedByNodeCount d v.closeSpec) :
    PricedByNodeCount (tickRounds u v + c + d) (tickSumcheckSpec u v) := by
  have whole : PricedByNodeCount (tickRounds u v + (0 + (c + d))) (tickSumcheckSpec u v) :=
    PricedByNodeCount.append (scheduledRounds_pricedByNodeCount _ _ _) fun _ =>
      PricedByNodeCount.append
        (PricedByNodeCount.message fun _ => PricedByNodeCount.message fun _ =>
          PricedByNodeCount.done)
        fun _ => PricedByNodeCount.append closeFirst fun _ => closeSecond
  rwa [Nat.zero_add, ← Nat.add_assoc] at whole

/-- **The draws of a whole tick.** The openings take `a` and `b` nodes. The coefficient draw takes
one. The batched rounds, the reports and the closings follow as in
`tickSumcheckSpec_pricedByNodeCount`.

The coefficient draw is its own challenge here, after the second layer's opening. -/
theorem tickSpec_pricedByNodeCount {u : Layer O X} {v : Layer O Y} {a b c d : ℕ}
    (openFirst : PricedByNodeCount a u.openSpec) (openSecond : PricedByNodeCount b v.openSpec)
    (closeFirst : PricedByNodeCount c u.closeSpec) (closeSecond : PricedByNodeCount d v.closeSpec) :
    PricedByNodeCount (a + b + 1 + tickRounds u v + c + d) (tickSpec u v) := by
  have many : ¬ Subsingleton (Fin 2 → F128) := fun single =>
    absurd ((subsingleton_vector_iff 2).1 single) (by decide)
  have whole : PricedByNodeCount (a + (b + ((0 + 1) + (tickRounds u v + c + d)))) (tickSpec u v) :=
    PricedByNodeCount.append openFirst fun _ => PricedByNodeCount.append openSecond fun _ =>
      PricedByNodeCount.append (PricedByNodeCount.challenge many PricedByNodeCount.done) fun _ =>
        tickSumcheckSpec_pricedByNodeCount closeFirst closeSecond
  rwa [show a + (b + ((0 + 1) + (tickRounds u v + c + d))) =
    a + b + 1 + tickRounds u v + c + d by omega] at whole

/-! ### The ledger's rows of a shared tick -/

/-- **The ledger rows of a shared tick after the product row.** The joint window of the batched
rounds, the absorbs and the tick check, the BitZ child draw, then `β`. The window has degree 5
while the BitZ layer runs and 3 after it (`sharedDegrees`).
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:341` (`Tick::verify`) -/
def sharedTickRoundRows {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ) : List Ledger.Full.Event :=
  Ledger.Full.sumcheck ⟨.tick bitz, sharedDegrees (schedule.parentVars bitz) keccak.layerRounds⟩ ++
    ([.base (.absorb (.exponentChildren bitz)), .absorb (.keccakTerminals layer),
      .check (.tickProduct bitz)] : List Ledger.Full.Event) ++
    tickPartnerEvents bitz ++ keccakBetaEvents layer

/-- **A shared tick's rows are the product row, then the rows after it.** -/
theorem tickEvents_shared_eq {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ) :
    tickEvents schedule keccak (some bitz) (some layer) =
      keccakProductEvents layer true ++ sharedTickRoundRows schedule keccak bitz layer := by
  rw [Ledger.Full.tickEvents_shared, sharedTickRoundRows]
  simp only [List.append_assoc]

/-- **The rows after the product row have one node per batched round, and two more.** The two
more are the BitZ child draw and `β`. -/
theorem length_ledgerNodes_sharedTickRoundRows {bits : ℕ}
    (schedule : Integer.ExponentSchedule bits) (keccak : KeccakShape) (bitz layer : ℕ) :
    (ledgerNodes (sharedTickRoundRows schedule keccak bitz layer)).length =
      max (schedule.parentVars bitz) keccak.layerRounds + 2 := by
  simp only [sharedTickRoundRows, ledgerNodes_append, List.length_append,
    length_ledgerNodes_sumcheck]
  have degrees : (sharedDegrees (schedule.parentVars bitz) keccak.layerRounds).length =
      max (schedule.parentVars bitz) keccak.layerRounds := by
    simp [sharedDegrees]
  rw [← degrees]
  rfl

/-- **A shared tick has three ledger nodes more than batched rounds.** They are the product row,
the BitZ child draw and `β`. -/
theorem length_ledgerNodes_tickEvents_shared {bits : ℕ}
    (schedule : Integer.ExponentSchedule bits) (keccak : KeccakShape) (bitz layer : ℕ) :
    (ledgerNodes (tickEvents schedule keccak (some bitz) (some layer))).length =
      max (schedule.parentVars bitz) keccak.layerRounds + 3 := by
  rw [tickEvents_shared_eq, ledgerNodes_append, List.length_append,
    length_ledgerNodes_sharedTickRoundRows]
  show 1 + _ = _
  omega

/-! ### The shared tick against its rows -/

/-- **The tick from its batched rounds on is exactly priced by the rows after the product row.**
Batched round `j` takes round `j` of the joint window. The BitZ closing takes the child draw.
The Keccak closing takes `β`.

The premises fix the shape of the two layers:
* the BitZ layer has `parentVars bitz` rounds, and the Keccak layer `layerRounds`;
* each closing draws one priced challenge, the BitZ child selector and `β`.
`crates/binary-jolt-verifier/src/chains.rs:134` (`Tick::shared_degrees`) -/
theorem sharedTickRoundRows_exactlyPricedBy {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ) {u : Layer O X} {v : Layer O Y}
    (roundsFirst : u.rounds = schedule.parentVars bitz) (roundsSecond : v.rounds = keccak.layerRounds)
    (closeFirst : PricedByNodeCount 1 u.closeSpec) (closeSecond : PricedByNodeCount 1 v.closeSpec) :
    ExactlyPricedBy (sharedTickRoundRows schedule keccak bitz layer) (tickSumcheckSpec u v) := by
  refine tickSumcheckSpec_pricedByNodeCount closeFirst closeSecond _ ?_
  rw [length_ledgerNodes_sharedTickRoundRows, tickRounds, roundsFirst, roundsSecond]

/-- **A shared tick as wired takes one priced draw more than its ledger rows.** On every path the
number of priced draws is the ledger's node count plus one.

The extra draw is the batching coefficients. Rust draws them right after the product point, with
no message between, and prices all three field elements as the one product row. The tick spec
draws the product point inside the Keccak opening and the coefficients as a second challenge.

The premises fix the shape of the two layers: the BitZ opening draws nothing, the Keccak opening
draws the product point, and each closing draws one challenge.
`crates/binary-jolt-keccak-gkr/src/schedule.rs:53` (`gkr_phases_with_ticks`),
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:366` (`Tick::verify`) -/
theorem tick_drawsOn_eq_succ {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ) {u : Layer O X} {v : Layer O Y}
    (roundsFirst : u.rounds = schedule.parentVars bitz) (roundsSecond : v.rounds = keccak.layerRounds)
    (openFirst : PricedByNodeCount 0 u.openSpec) (openSecond : PricedByNodeCount 1 v.openSpec)
    (closeFirst : PricedByNodeCount 1 u.closeSpec) (closeSecond : PricedByNodeCount 1 v.closeSpec)
    (path : FreeM.Path (tickSpec u v)) :
    drawsOn oracleRoles (tickSpec u v) path =
      (ledgerNodes (tickEvents schedule keccak (some bitz) (some layer))).length + 1 := by
  have whole := tickSpec_pricedByNodeCount openFirst openSecond closeFirst closeSecond
  have priced := whole (tickEvents schedule keccak (some bitz) (some layer) ++ keccakBetaEvents 0)
    (by
      rw [ledgerNodes_append, List.length_append, length_ledgerNodes_tickEvents_shared, tickRounds,
        roundsFirst, roundsSecond]
      show _ + 1 = _
      omega)
  rw [priced.exact path, ledgerNodes_append, List.length_append]
  rfl

/-- **The full configuration's shared tick takes one priced draw more than its ledger rows.** The
tick pairs BitZ layer `bitz` with Keccak layer `k` of the GKR at the joint statement's shape.

The premise `points` is needed: a product point set with one element draws nothing. -/
theorem fullTick_drawsOn_eq_succ {bits : ℕ} (schedule : Integer.ExponentSchedule bits)
    (keccak : KeccakShape) (bitz layer : ℕ)
    (steps : Integer.BitzLayerSteps (Piop.Keccak.keccakTables (gkrShape keccak) F128) X schedule
      bitz)
    (params : Params F128) [SampleableType params.productPoints]
    (points : 1 < params.productPoints.card) (k : Fin (gkrShape keccak).depth)
    (path : FreeM.Path
      (tickSpec (Integer.bitzLayer schedule steps) (Piop.Keccak.chainLayer params k))) :
    drawsOn oracleRoles
        (tickSpec (Integer.bitzLayer schedule steps) (Piop.Keccak.chainLayer params k)) path =
      (ledgerNodes (tickEvents schedule keccak (some bitz) (some layer))).length + 1 := by
  have many : ¬ Subsingleton params.productPoints := by
    intro single
    obtain ⟨a, ha, b, hb, ne⟩ := Finset.one_lt_card.1 points
    exact ne (congrArg Subtype.val (single.elim ⟨a, ha⟩ ⟨b, hb⟩))
  have pair : ¬ Subsingleton (Fin 2 → F128) := fun single =>
    absurd ((subsingleton_vector_iff 2).1 single) (by decide)
  exact tick_drawsOn_eq_succ schedule keccak bitz layer rfl (gkrShape_yVars_add_localVars keccak)
    PricedByNodeCount.done
    (PricedByNodeCount.message fun _ => PricedByNodeCount.challenge many PricedByNodeCount.done)
    (PricedByNodeCount.challenge pair PricedByNodeCount.done)
    (PricedByNodeCount.challenge (not_subsingleton F128) PricedByNodeCount.done) path

end BinaryJoltQed.Piop.Composition.Full
