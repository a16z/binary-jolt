import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Batches
import BinaryJoltQed.Piop.Composition.Full.Instances.Host.RouterSlots
import BinaryJoltQed.Piop.Composition.Full.Interface.Completeness.Calls
import BinaryJoltQed.Piop.Memory.Read.Proofs.Pair.Assembly
import BinaryJoltQed.Piop.Memory.Read.Proofs.Security
import BinaryJoltQed.Piop.Openings.Proofs.Security
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Security

/-!
# The honest facts of the host stages that run a library script

A host stage that runs a library script completes when the script's honest run accepts, keeps
the committed data, and gives an output whose merge satisfies what the next stage needs
(`Schedule.Step.ofScript_completesUpTo`). This file proves that for each such stage from the
library's statement of its honest run.

## Main results

* `Schedule.Step.ofScript_completesUpTo_of_perfect`: a script stage whose script is perfectly
  complete and keeps the committed data on every transcript completes with error zero.
* `routerSlotsStep_native_completesUpTo`: the step of `router.slots` with no gather completes
  with error zero from true native slot claims.
* `pairReadStep_completesUpTo`: the read batch of `memory.read` completes with error zero from
  true input claims.
* `HostScripts.crossingWeights_completesUpTo`: the stage `crossing.weights` completes with
  error zero.
* `HostScripts.columnOpening_completesUpTo`: the stage `column.opening` completes with error
  zero when the family endpoint is deferred.
* `HostScripts.reduceCycles_completesUpTo`: the stage `reduce.cycles` completes with error zero
  from carried values whose cycle claims hold of the committed table.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction OracleComp
open Ledger.Full (FullShape)
open Reduce.Cycles (InputClaimsHold outputLanguage reduceCycles_honest_run)
open Spec.Full.Epoch1 (Shape)
open Verifier.Transcript (F128)
open Router.Slots.Virtual (nilProtocol exitAdmitted)
open Memory.Read (ReadConfig PortPlan ReadBits PortHooks PairReads PairReadInput PairReadOutput
  pairInputLanguage pairOutputLanguage pairUniformChallenges)
open Schedule
open Schedule.SlotHandoff (PrefixHandoff)

namespace Schedule

/-- **A script stage whose script is perfectly complete and keeps the data completes with error
zero.** The stage runs the script `s` at the input that `input` reads from the carried value.
Suppose that every honest run of `s` from an input claim in `L` accepts with an output claim in
`R` (`Choreo.PerfectlyComplete`), and that `s` hands the committed data on unchanged on every
transcript. If `pre` gives an input claim in `L` and every output claim in `R` merges into a
value that satisfies `post`, then the stage completes from `pre` to `post` with error zero. -/
theorem Step.ofScript_completesUpTo_of_perfect {I σ X Y : Type} {B : OracleBundle}
    (p : OracleProtocolSpec) [u : Choreo.HasUniformChallenges p]
    (s : X → Choreo .oracle (.base B) B Unit Unit Y p) (input : I → σ → X) (merge : σ → Y → σ)
    {L : Set (X × B.Data)} {R : Set (Y × B.Data)} {pre post : I → B.Data → σ → Prop}
    (perfect : Choreo.PerfectlyComplete s {z | z.1 ∈ L} {z | z.1 ∈ R})
    (keeps : ∀ x d tr, ((s x).eval d tr).2.2 = d)
    (hin : ∀ i d x, pre i d x → (input i x, d) ∈ L)
    (hout : ∀ i d x y, pre i d x → (y, d) ∈ R → post i d (merge x y)) :
    (Step.ofScript p (fun i x => s (input i x)) merge).CompletesUpTo pre post 0 :=
  Step.ofScript_completesUpTo p _ merge fun i d x hx =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, out⟩ := perfect (input i x, d') () (hin i d' x hx) o ho
      have keep : o.2.1.1.2 = d' := by
        rw [Choreo.jointRunAux_claim_eq_evalClaim _ _ _ _ o ho]
        exact keeps _ _ _
      refine ⟨accept, keep, hout i d' x _ hx ?_⟩
      rw [← keep]
      exact out) _

end Schedule

/-- **The step of `router.slots` with no gather completes with error zero.** With no closing
gather and no gather read, the step is the native slot batch `nilProtocol` at the handoff's
routing and exit. Suppose the routing satisfies the slot identity (`SumsToClaim`) and its final
check tests the summand (`FinalValueMatches`), the exit has no memory target (else Rust rejects
the proof shape before any draw), each carried value before the step that satisfies `pre` gives
native slot claims that are true of the committed data, and each true output merges into a value
that satisfies `post`. Then the step completes from `pre` to `post` with error zero: the honest
run accepts with true folds (`Router.Slots.Virtual.configured_complete`) and keeps the data
(`nilProtocol_keeps`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
theorem routerSlotsStep_native_completesUpTo {I σ : Type} {B : OracleBundle}
    {join : CycleJoinStage I B σ} (p : PrefixHandoff join) (setPre : σ → join.link.Pre → σ)
    (setNative : σ → Router.Slots.Output ⟨join.view.logT⟩ → σ)
    (sums : p.routing.SumsToClaim) (terminal : p.routing.FinalValueMatches)
    (exit : p.exit.memory = false) {pre post : I → B.Data → σ → Prop}
    (hin : ∀ i d x, pre i d x →
      (p.inputOf (join.outerOf i x), d) ∈ Router.Slots.inputLanguage p.routing)
    (hout : ∀ i d x y, pre i d x → (y, d) ∈ Router.Slots.outputLanguage p.routing →
      post i d (setNative x y)) :
    (routerSlotsStep false [] p setPre setNative).CompletesUpTo pre post 0 :=
  Step.ofScript_completesUpTo_of_perfect _ (nilProtocol _ p.routing p.exit)
    (fun i v => p.inputOf (join.outerOf i v)) setNative
    (Reduce.Cycles.perfect_of_complete fun oracle =>
      Router.Slots.Virtual.configured_complete _ _ p.routing p.exit [] sums terminal
        (by simp [exitAdmitted, exit]) oracle)
    (nilProtocol_keeps p.routing p.exit) hin hout

section PairRead

-- Instance search does not see the uniform draws of the pair batch through its reducible spec.
attribute [local instance] pairUniformChallenges

/-- **The read batch of `memory.read` completes with error zero.** Suppose each carried value
before the batch that satisfies `pre` gives input claims about the register state with pair
writes that are true of the committed data (`pairInputLanguage`), and each true output claim
(`pairOutputLanguage`) merges into a value that satisfies `post`. Then the read step completes
from `pre` to `post` with error zero: the batch's certificate (`Memory.Read.pair_certificate`)
says that every honest run accepts, keeps the committed data and outputs a true claim.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (the call of
`memory_read::verify::verify_stream`) -/
theorem pairReadStep_completesUpTo {I σ : Type} {B : OracleBundle} (config : ReadConfig)
    (plan : PortPlan) (bitsOf : B.Data → ReadBits config) (hooks : PortHooks config B plan)
    (reads : PairReads config B) (input : I → σ → PairReadInput config plan)
    (merge : σ → PairReadOutput config plan → σ) {pre post : I → B.Data → σ → Prop}
    (hin : ∀ i d x, pre i d x →
      (input i x, d) ∈ pairInputLanguage config B bitsOf plan hooks reads)
    (hout : ∀ i d x y, pre i d x →
      (y, d) ∈ pairOutputLanguage config B bitsOf plan hooks reads →
      post i d (merge x y)) :
    (pairReadStep config plan bitsOf hooks reads input merge).CompletesUpTo pre post 0 :=
  Step.ofScript_completesUpTo _ _ merge fun i d x hx =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, keep, out, -⟩ := (Memory.Read.pair_certificate config B bitsOf plan hooks
        reads d' (input i x) (fun _ => True) Memory.Read.noMirrors).honest
        ⟨hin i d' x hx, trivial⟩ o ho
      exact ⟨accept, keep, hout i d' x _ hx out⟩) _

end PairRead

/-- Every run of a vector draw accepts and keeps the committed data. -/
theorem drawVector_honest_run (B : OracleBundle) :
    ∀ (count : ℕ) (d : B.Data),
      ∀ o ∈ support (Choreo.jointRun (Integer.Bridge.drawVector B count) () d ()),
        o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = d
  | 0, d, o, ho => by
    obtain rfl : o = _ := (mem_support_pure_iff ..).1 ho
    exact ⟨rfl, rfl⟩
  | n + 1, d, o, ho => by
    change o ∈ support ((Choreo.challenge (m := .oracle) (c := .base B) (Fin (n + 1) → F128)
      fun v => Choreo.finish (OracleMap.weaken (c₀ := .base B) (c := .base B) (OracleMap.id B))
        (pure v)).jointRunAux () d true) at ho
    rw [Choreo.jointRunAux_challenge] at ho
    erw [mem_support_bind_iff] at ho
    obtain ⟨v, -, ho⟩ := ho
    erw [mem_support_bind_iff] at ho
    obtain ⟨r, hr, ho⟩ := ho
    rw [Choreo.support_simulateQ_liftChalChallenge, Choreo.jointRunAux_finish,
      mem_support_pure_iff] at hr
    erw [mem_support_pure_iff] at ho
    subst hr ho
    exact ⟨rfl, rfl⟩

namespace HostScripts

variable {I σ : Type} {s : Shape} {full : FullShape} {red : ReductionInputs} {w : StageWires s}
  (h : HostScripts I σ s full red w)

/-- **The stage `reduce.cycles` completes with error zero.** Suppose that from each carried value
before the stage that satisfies `pre`, the cycle reduction's input claims read from it hold of the
committed table, and that each output claim that is true of the table merges into a value that
satisfies `post`. Then the stage completes from `pre` to `post` with error zero: the honest run
of the cycle reduction accepts, its output claim is true, and it keeps the committed table
(`Reduce.Cycles.reduceCycles_honest_run`).
`crates/binary-jolt-verifier/src/verifier/openings.rs:40` (`reduce::verify_stream`) -/
theorem reduceCycles_completesUpTo {pre post : I → (committedBundle s).Data → σ → Prop}
    (input : ∀ i d x, pre i d x →
      InputClaimsHold (red.view s) (red.shape s) (h.cyclesInput i x) d)
    (output : ∀ i d x y, pre i d x → (y, d) ∈ outputLanguage (red.view s) (red.shape s) →
      post i d (h.cyclesMerge x y)) :
    (h.stage .reduceCycles).CompletesUpTo pre post 0 :=
  Step.ofScript_completesUpTo _ _ _ fun i d x hx =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, true_out, keep⟩ := reduceCycles_honest_run _ d' (input i d' x hx) o ho
      refine ⟨accept, keep, output i d' x _ hx ?_⟩
      rw [← keep]
      exact true_out) _

/-- **The stage `crossing.weights` completes with error zero.** The stage draws one weight per
crossing family and checks nothing, so every run accepts and keeps the committed data. If every
draw merges into a value that satisfies `post`, the stage completes from `pre` to `post`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, `:446-448`
(`straddles.bind`) -/
theorem crossingWeights_completesUpTo {pre post : I → (committedBundle s).Data → σ → Prop}
    (output : ∀ i d x v, pre i d x → post i d (h.weightsMerge x v)) :
    (h.stage .crossingWeights).CompletesUpTo pre post 0 :=
  Step.ofScript_completesUpTo (u := Integer.Bridge.drawUniformChallenges _) _ _ _
    fun i d x hx => Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, keep⟩ := drawVector_honest_run _ _ d' o ho
      exact ⟨accept, keep, output i d' x _ hx⟩) _

/-- **The stage `column.opening` completes with error zero when the family endpoint is
deferred.** The stage runs the opening under growth `Openings.openColumns`, which is the
configured opening when the family defers (`Openings.configuredOpening`). Suppose the column
access answers with the extension of the committed cells (`Openings.ColumnAccess.Agrees`), each
carried value before the stage that satisfies `pre` gives a cycle output that is true of the
committed table, and `pre` implies `post` at the same value (the stage merges nothing). Then
the stage completes with error zero: the honest run accepts
(`Openings.configured_opening_complete`) and keeps the table
(`Openings.configured_opening_preserves_oracles`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream` -/
theorem columnOpening_completesUpTo
    (deferred : Reduce.Cycles.familyDeferred (red.view s) (red.shape s) = true)
    (agrees : h.openingAccess.Agrees) {pre post : I → (committedBundle s).Data → σ → Prop}
    (input : ∀ i d x, pre i d x →
      (h.openingInput i x, d) ∈ outputLanguage (red.view s) (red.shape s))
    (output : ∀ i d x, pre i d x → post i d x) :
    (h.stage .columnOpening).CompletesUpTo pre post 0 := by
  have perfect := Reduce.Cycles.perfect_of_complete
    (Openings.configured_opening_complete (red.view s) (red.shape s) h.openingAccess agrees)
  have keeps := Openings.configured_opening_preserves_oracles (red.view s) (red.shape s)
    h.openingAccess
  unfold Openings.configuredOpening at perfect keeps
  rw [deferred] at perfect keeps
  exact Step.ofScript_completesUpTo_of_perfect _ _ h.openingInput (fun x _ => x)
    (R := Set.univ) perfect keeps input fun i d x _ hx _ => output i d x hx

end HostScripts

end BinaryJoltQed.Piop.Composition.Full
