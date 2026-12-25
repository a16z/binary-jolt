import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Scripts
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.CycleJoinStep
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PricedJoin
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.PortBatchLaws
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.PrefixRounds
import BinaryJoltQed.Piop.Composition.Proofs.Position.Native
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Price
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots
import BinaryJoltQed.Piop.Router.Slots.Proofs.Virtual.Security

/-!
# The certificate of the host's step at `router.slots`

The host runs `routerSlotsStep` at `router.slots`, and the scheduled host prices that stage by
the ledger's rows `FullShape.routerSlotsRows`. This file certifies the step at those rows, in
each of its three cases. Each case starts from what the slot batch reads and ends at what its
output gives.

* After a closing gather (`routerSlotsStep_checkedAt_closing`): the closing registration has
  drawn the lane pair and the mix, so the step starts from the batch's state after the carried
  pair and mix (`SlotHandoff.BatchSound.afterMix`), and the rows are the 17 rounds.
* With a gather read and no closing gather (`routerSlotsStep_checkedAt_open`): the step starts
  from the gathers' registered sum (`PrefixHandoff.Gathered`) and the native slot claims
  (`SlotHandoff.NativeClaimsHold`), and the rows are the lane row, the mix row and the rounds.
* With no gather (`routerSlotsStep_checkedAt_native`): the native batch starts from the native
  slot claims and ends in the native output language. The rows charge one loss for the lane pair,
  one for the mix and two for each round, the batch's own errors
  (`chargedBelow_routerSlotsRows_nil`).

In the two cases with gathers the step ends at a true batch output at the stored output
(`PrefixHandoff.BatchOutputHolds`).

## Main results

* `nilProtocol_keeps`: the native batch hands the committed data on unchanged.
* `chargedBelow_routerSlotsRows_nil`: without a closing gather the rows of `router.slots` charge
  each draw of the native batch at least its error.
* `routerSlotsStep_checkedAt_closing`, `routerSlotsStep_checkedAt_open`,
  `routerSlotsStep_checkedAt_native`: the step is certified at the rows of `router.slots`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Router.Slots (Checked Errors routerSlotsProtocolSpec routerSlotsRoundError
  laneCoefficientProtocolSpec foldProtocolSpec quadraticCodec slotCount)
open Router.Slots.Virtual (RoutedGather nilProtocol nilProtocolSpec nilRoundError)
open Verifier.Transcript (F128)
open Ledger.Full (FullShape)
open Schedule (Step)
open Schedule.SlotHandoff (PrefixHandoff)
open scoped ENNReal

open private native_keeps from BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots

/-! ### The native batch -/

/-- **The native batch hands the committed data on unchanged**, at every exit shape, input,
data and transcript: the exit check and the final return change nothing, and the native rounds
read the routing only.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem nilProtocol_keeps {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (input : Router.Slots.Input domain) (data : B.Data) (tr : OracleTranscript nilProtocolSpec) :
    ((nilProtocol domain routing exit input).eval data tr).2.2 = data := by
  obtain ⟨body, ⟨⟩, rfl⟩ : ∃ (u : OracleTranscript routerSlotsProtocolSpec)
      (v : OracleTranscript OracleProtocolSpec.done),
      Generic.Transcript.append routerSlotsProtocolSpec (fun _ => OracleProtocolSpec.done)
        u v = tr := ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  obtain ⟨out, -, result⟩ := native_keeps routing input data body
  unfold nilProtocol
  rw [Choreo.eval_check, Choreo.eval_bind]
  generalize (Router.Slots.nativeProtocol domain routing input).eval data body = r at result ⊢
  obtain ⟨cs, o, dd⟩ := r
  obtain ⟨-, rfl⟩ := Prod.mk.inj result
  rfl

/-- **The configured slot batch is sound at its own errors**, at any gather list
(`Router.Slots.Virtual.configured_rbr_sound`). -/
theorem configuredSlots_checked {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (gathers : List (RoutedGather B)) (sums : routing.SumsToClaim)
    (terminal : routing.FinalValueMatches) (input : Router.Slots.Input domain) (data : B.Data) :
    Checked (Router.Slots.Virtual.configuredProtocol domain routing exit gathers input) data
      ((input, data) ∈ Router.Slots.Virtual.configuredInputLanguage routing gathers)
      (fun out e => (out, e) ∈ Router.Slots.Virtual.configuredOutputLanguage routing exit gathers)
      (Router.Slots.Virtual.configuredRoundError exit gathers) :=
  Checked.of_sound (Router.Slots.Virtual.configured_rbr_sound domain B routing exit gathers sums
    terminal) id fun _ h => h

/-- **The native batch is sound at its own errors**, from the native slot claims to the native
output language: the configured batch with no gather. -/
theorem nilProtocol_checked {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (sums : routing.SumsToClaim) (terminal : routing.FinalValueMatches)
    (input : Router.Slots.Input domain) (data : B.Data) :
    Checked (nilProtocol domain routing exit input) data
      ((input, data) ∈ Router.Slots.inputLanguage routing)
      (fun out e => (out, e) ∈ Router.Slots.outputLanguage routing) nilRoundError :=
  configuredSlots_checked routing exit [] sums terminal input data

/-- The first node of rows whose node errors start with `x` charges `x`. -/
private theorem head_of_errors {e : List Ledger.Full.Event} {x : ℝ≥0∞} {rest : List ℝ≥0∞}
    (h : (ledgerNodes e).map (·.charge.error) = x :: rest) :
    ∃ node ∈ (ledgerNodes e)[0]?, x ≤ node.charge.error := by
  cases nodes : ledgerNodes e with
  | nil => rw [nodes, List.map_nil] at h; cases h
  | cons node more =>
    rw [nodes, List.map_cons] at h
    exact ⟨node, rfl, (List.cons.inj h).1.ge⟩

/-- A one-node row prices a single nontrivial draw at one loss or more. -/
private theorem chargedBelow_single {C : Type} [Nontrivial C] {e : List Ledger.Full.Event}
    (nodes : (ledgerNodes e).map (·.charge.error) = [Ledger.nodeError 1]) :
    ExactlyPricedBy e (OracleProtocolSpec.challenge C OracleProtocolSpec.done) ∧
      ChargedBelow e (OracleProtocolSpec.challenge C OracleProtocolSpec.done)
        (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  refine ⟨PricedByNodeCount.of_count (Count.challenge Count.done) e
      (by simpa using congrArg List.length nodes), ChargedBelow.challenge
    ⟨fun c => (show PEmpty from c.val).elim⟩ (fun _ => ?_)
    (fun single => (not_subsingleton C single).elim)⟩
  obtain ⟨node, mem, le⟩ := head_of_errors nodes
  refine ⟨node, mem, le_of_eq_of_le ?_ le⟩
  change (Fintype.card F128 : ℝ≥0∞)⁻¹ = ((1 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)
  rw [Nat.cast_one, one_div]

/-- The 17 rounds and the folds of the native batch draw 17 times. -/
private theorem count_nativeRounds :
    Count (FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ =>
      foldProtocolSpec) 17 :=
  (Count.sumcheck quadraticCodec 17).append (Count.message fun _ => Count.done)

/-- Rows that charge each of 17 draws two losses charge each native round its error. -/
private theorem chargedBelow_nativeRounds {rounds : List Ledger.Full.Event}
    (errors : (ledgerNodes rounds).map (·.charge.error) =
      List.replicate 17 (Ledger.nodeError 2)) :
    ChargedBelow rounds (FreeM.append (quadraticCodec.sumcheckProtocolSpec slotCount) fun _ =>
        foldProtocolSpec)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (quadraticCodec.sumcheckProtocolSpec slotCount)
        (fun _ => foldProtocolSpec) (quadraticCodec.sumcheckRbrError slotCount) fun _ _ => 0) := by
  intro c
  rw [(Configured.LinkProof.codec_cost quadraticCodec slotCount _ c).2]
  unfold ledgerError
  rw [ite_eq_right (count_nativeRounds.not_subsingleton_range c), ← List.getElem?_map,
    errors, List.getElem?_replicate]
  split <;> simp

/-- **Without a closing gather the rows of `router.slots` charge each draw of the native batch
at least its error.** The rows are the lane row and the mix row at one loss each, then 17 rounds
at two losses each (`routerSlotsRows_split_of_open`). The native batch errs at $1/q$ at the lane
pair and at the batching coefficient, and at $2/q$ at each round (`nilRoundError`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem chargedBelow_routerSlotsRows_nil (full : FullShape)
    (noClosing : full.base.gathered = false) :
    ChargedBelow (FullShape.routerSlotsRows full) nilProtocolSpec nilRoundError := by
  obtain ⟨rounds, rowsEq, nodes, errors⟩ := routerSlotsRows_split_of_open full noClosing
  let lane := Ledger.Full.lift (Ledger.Epoch1.plainLinear .slotLanes 2)
  have laneNodes : (ledgerNodes lane).map (·.charge.error) = [Ledger.nodeError 1] := rfl
  have same : (ledgerNodes (FullShape.routerSlotsRows full)).map (·.charge.error) =
      (ledgerNodes (lane ++ (lane ++ rounds))).map (·.charge.error) := by
    rw [rowsEq, ledgerNodes_append, List.map_append, nodes, ledgerNodes_append,
      ledgerNodes_append, List.map_append, List.map_append, laneNodes]
    rfl
  obtain ⟨laneExact, laneCharged⟩ := chargedBelow_single (C := Fin 2 → F128) laneNodes
  obtain ⟨scaleExact, scaleCharged⟩ := chargedBelow_single (C := F128) laneNodes
  have router : ChargedBelow (lane ++ (lane ++ rounds)) routerSlotsProtocolSpec
      routerSlotsRoundError :=
    ChargedBelow.append laneExact laneCharged fun _ =>
      ChargedBelow.append scaleExact scaleCharged fun _ => chargedBelow_nativeRounds errors
  have routerExact : ExactlyPricedBy (FullShape.routerSlotsRows full) routerSlotsProtocolSpec :=
    PricedByNodeCount.of_count count_slots _ (by
      rw [FullShape.length_ledgerNodes_routerSlotsRows, noClosing]
      rfl)
  have total := ChargedBelow.append (q := fun _ => OracleProtocolSpec.done) (e₂ := [])
    routerExact
    (fun c => (router c).trans_eq (congrFun (ledgerError_of_errors_eq _ same.symm) c))
    (ε₂ := fun _ _ => 0) fun _ => ChargedBelow.of_isEmpty
      (show IsEmpty (ChallengeNode oracleRoles OracleProtocolSpec.done) from
        ⟨fun c => (show PEmpty from c.val).elim⟩) _
  rwa [List.append_nil] at total

/-! ### The three cases -/

variable {I σ : Type} {B : OracleBundle} {d : Schedule.CycleJoinStage I B σ}
  (p : PrefixHandoff d) (setPre : σ → d.link.Pre → σ)
  (setNative : σ → Router.Slots.Output ⟨d.view.logT⟩ → σ) (data : B.Data) {finish : σ → Prop}
  (full : FullShape)

/-- **After a closing gather the step at `router.slots` is certified at its rows**: from the
batch's state after the carried lane pair and mix to `finish`, when `finish` at the stored output
gives a true batch output. The 17 rows price the rounds exactly and charge each two losses
(`routerSlotsRows_errors_of_closing`), and the handoff's prefix rounds are sound there
(`PrefixHandoff.batchSound`).
`crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseGroups::gather`,
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix_in` -/
theorem routerSlotsStep_checkedAt_closing (closing : full.base.gathered = true)
    (gathers : List (RoutedGather B))
    (finish_post : ∀ v u, finish (setPre v u) → p.BatchOutputHolds u data) (i : I) :
    (routerSlotsStep full.base.gathered gathers p setPre setNative).CheckedAt
      (FullShape.routerSlotsRows full) i data
      (fun v => (p.batchSound (routerSlotsRows_errors_of_closing full closing) data).afterMix
        (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) (p.lanesOf i v) (p.mixOf i v))
      finish := by
  have step : routerSlotsStep full.base.gathered gathers p setPre setNative =
      p.handoff.roundsStep setPre := by
    rw [closing]
    rfl
  rw [step]
  exact p.handoff.roundsStep_checkedAt setPre data finish_post _ _
    (routerSlotsRows_exactlyPricedBy_rounds full closing p.exit) i

/-- **The lane pair, the mix and a handoff's rounds are certified at their rows**, from the
gathered part and the native part of the start: the argument of
`PrefixHandoff.checked_openBatch`, for the rounds of any slot handoff `h`. -/
theorem checked_laneMixRounds (h : Schedule.SlotHandoff d)
    {gathered native :
      d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
    {post : d.link.Pre → B.Data → Prop} {laneRows rounds : List Ledger.Full.Event}
    (nodes : (ledgerNodes laneRows).map (·.charge.error) =
      [Ledger.nodeError 1, Ledger.nodeError 1])
    (sound : h.BatchSound data gathered native post
      (ledgerError rounds (slotRoundsSpec h.exit)))
    (y : d.host.Outer) (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) :
    Checked ((laneMixDraw B).bind fun draws => h.rounds y sigma lambdas draws.1 draws.2) data
      (gathered y sigma lambdas ∧ native y sigma lambdas) post
      (ledgerError (laneRows ++ rounds) (laneMixSpec.append fun _ => slotRoundsSpec h.exit)) := by
  obtain ⟨exact, rootPrice, mixPrice⟩ := laneMixRows_price nodes
  rw [← ledgerError_append _ exact]
  refine Checked.bind_of_accepts
    (mid := fun draws _ => sound.afterMix y sigma lambdas draws.1 draws.2) ?_ fun tr _ => ?_
  swap
  · rw [laneMixDraw_keeps]
    exact sound.rounds_checked y sigma lambdas _ _
  refine Checked.draw (fun lanes => sound.afterLanes y sigma lambdas lanes)
    (fun false_start => ?_) fun lanes => ?_
  · rw [rootPrice]
    by_cases held : gathered y sigma lambdas
    · exact sound.lanes_bound y sigma lambdas fun native_held =>
        false_start ⟨held, native_held⟩
    · rw [prEvent_eq_zero_of_forall_mem_support _ _ fun lanes _ after =>
        held (sound.lanes_gathered y sigma lambdas lanes after)]
      exact zero_le
  · refine Checked.draw (fun mix => sound.afterMix y sigma lambdas lanes mix)
      (fun false_lanes => ?_) fun mix => ?_
    · rw [mixPrice lanes]
      exact sound.mix_bound y sigma lambdas lanes false_lanes
    · by_cases holds : sound.afterMix y sigma lambdas lanes mix
      · exact Checked.of_holds holds
      · exact Checked.impossible fun _ accepts => holds accepts

/-- The open batch's spec has the 19 nodes of the configured batch with one gather. -/
private theorem count_laneMixRounds (exit : VirtualOperands.ExitShape) (g : RoutedGather B) :
    Count (laneMixSpec.append fun _ => slotRoundsSpec exit) (2 + 17) := by
  rw [← batchProtocolSpec_eq_laneMix]
  exact count_configuredSlots exit [g]

/-- With a gather and no closing gather, `routerSlotsStep` is the lane pair, the mix and the
handoff's rounds. -/
private theorem routerSlotsStep_open_eq (g : RoutedGather B) (gs : List (RoutedGather B)) :
    routerSlotsStep false (g :: gs) p setPre setNative =
      Step.ofScript (laneMixSpec.append fun _ => slotRoundsSpec p.handoff.exit)
        (fun i v => (laneMixDraw B).bind fun draws => p.handoff.rounds (d.outerOf i v)
          (d.sigmaOf i v) (d.lambdasOf i v) draws.1 draws.2) setPre := rfl

/-- The lane pair, the mix and a handoff's rounds keep the committed data. -/
private theorem laneMixRounds_keeps (h : Schedule.SlotHandoff d) (y : d.host.Outer)
    (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) :
    ∀ tr, (((laneMixDraw B).bind fun draws =>
      h.rounds y sigma lambdas draws.1 draws.2).eval data tr).2.2 = data :=
  Schedule.bind_keeps laneMixDraw_keeps (fun _ => h.rounds_keeps _ _ _ _ _) data

/-- **The lane pair, the mix and a handoff's rounds as a step are certified** at rows that
split into two one-loss rows and the rows of the rounds, from the gathered part and the native
part of the start, for any slot handoff `h` (`checked_laneMixRounds`). -/
private theorem laneMixStep_checkedAt (h : Schedule.SlotHandoff d) (g : RoutedGather B)
    {gathered native :
      d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
    {post : d.link.Pre → B.Data → Prop} {laneRows rounds : List Ledger.Full.Event}
    (length : (ledgerNodes (laneRows ++ rounds)).length = 2 + 17)
    (nodes : (ledgerNodes laneRows).map (·.charge.error) =
      [Ledger.nodeError 1, Ledger.nodeError 1])
    (sound : h.BatchSound data gathered native post
      (ledgerError rounds (slotRoundsSpec h.exit)))
    (finish_post : ∀ v u, finish (setPre v u) → post u data) (i : I) :
    (Step.ofScript (laneMixSpec.append fun _ => slotRoundsSpec h.exit)
        (fun i v => (laneMixDraw B).bind fun draws => h.rounds (d.outerOf i v)
          (d.sigmaOf i v) (d.lambdasOf i v) draws.1 draws.2) setPre).CheckedAt
      (laneRows ++ rounds) i data
      (fun v => gathered (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) ∧
        native (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v))
      finish :=
  Step.checkedAt_ofScript _ _ setPre _ i data
    (PricedByNodeCount.of_count (count_laneMixRounds h.exit g) _ length)
    (fun _ => laneMixRounds_keeps data h _ _ _)
    (fun _ => checked_laneMixRounds data h nodes sound _ _ _)
    (mid := fun _ u e => post u e) finish_post

/-- **With a gather read and no closing gather the step at `router.slots` is certified at its
rows**: from the gathers' registered sum and the native slot claims at the outer output and the
gather draw read from the value, to `finish`, when `finish` at the stored output gives a true
batch output. The rows are the lane row and the mix row at one loss each, then the 17 rounds
(`routerSlotsRows_split_of_open`), and the batch is certified there
(`checked_laneMixRounds`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem routerSlotsStep_checkedAt_open (noClosing : full.base.gathered = false)
    (g : RoutedGather B) (gs : List (RoutedGather B))
    (finish_post : ∀ v u, finish (setPre v u) → p.BatchOutputHolds u data) (i : I) :
    (routerSlotsStep full.base.gathered (g :: gs) p setPre setNative).CheckedAt
      (FullShape.routerSlotsRows full) i data
      (fun v => p.Gathered data (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) ∧
        p.handoff.NativeClaimsHold data (d.outerOf i v))
      finish := by
  obtain ⟨rounds, rowsEq, nodes, errors⟩ := routerSlotsRows_split_of_open full noClosing
  have length := FullShape.length_ledgerNodes_routerSlotsRows full
  rw [noClosing, rowsEq] at length
  rw [noClosing, routerSlotsStep_open_eq, rowsEq]
  exact laneMixStep_checkedAt setPre data p.handoff g length nodes (p.batchSound errors data)
    finish_post i

/-- **With no gather the step at `router.slots` is certified at its rows**: from the native slot
claims at the outer output read from the value, to `finish`, when `finish` at the stored native
output puts it in the native output language. The rows price the native batch exactly and charge
each of its draws at least its error (`chargedBelow_routerSlotsRows_nil`), and the native batch
is round-by-round sound at its errors (`Router.Slots.Virtual.configured_rbr_sound`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (the `ProofShape`
check of `SlotsShape::admits`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::Slots::mode` (the native rounds) -/
theorem routerSlotsStep_checkedAt_native (noClosing : full.base.gathered = false)
    (finish_post : ∀ v out, finish (setNative v out) →
      (out, data) ∈ Router.Slots.outputLanguage p.routing) (i : I) :
    (routerSlotsStep full.base.gathered [] p setPre setNative).CheckedAt
      (FullShape.routerSlotsRows full) i data
      (fun v => (p.inputOf (d.outerOf i v), data) ∈ Router.Slots.inputLanguage p.routing)
      finish := by
  have step : routerSlotsStep full.base.gathered [] p setPre setNative =
      Step.ofScript nilProtocolSpec
        (fun i v => nilProtocol ⟨d.view.logT⟩ p.routing p.exit (p.inputOf (d.outerOf i v)))
        setNative := by
    rw [noClosing]
    rfl
  rw [step]
  refine Step.checkedAt_ofScript _ _ setNative _ i data
    (PricedByNodeCount.of_count (count_configuredSlots (B := B) p.exit []) _ (by
      rw [FullShape.length_ledgerNodes_routerSlotsRows, noClosing]
      rfl))
    (fun v => nilProtocol_keeps _ _ _ data) (fun v => ?_)
    (mid := fun _ out e => (out, e) ∈ Router.Slots.outputLanguage p.routing) finish_post
  exact checked_of_errors_le (nilProtocol_checked p.routing p.exit p.sums p.terminal _ data)
    (chargedBelow_routerSlotsRows_nil full noClosing)

end BinaryJoltQed.Piop.Composition.Full
