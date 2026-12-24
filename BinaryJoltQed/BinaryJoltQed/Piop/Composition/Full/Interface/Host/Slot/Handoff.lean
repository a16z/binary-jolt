import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.GatherPricing
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.CycleJoinStep

/-!
# The slot step after a closing gather

When a product or crossing registration closes the slot inputs with a gather, Rust's slot batch
draws the native lane pair and the slot mix right after that gather's coefficients
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165`, `draw_challenges`, and
line 176, `draw_mix`). The grinding phase of the gather accounts for both draws: one group for
the gather's coefficients widened by the lane pair, one for the mix
(`crates/binary-jolt-verifier/src/grinding/phase.rs:138`, `PhaseGroups::gather`), and the gather
itself squeezes only its coefficients
(`crates/binary-jolt-verifier/src/grinding/vector.rs:252`, `gather_lambdas`). The ledger charges
the two draws among the registration rows (`FullShape.slotRegistrationRows`), so the rows of
`router.slots` are the 17 rounds alone (`routerSlotsRows_exactlyPricedBy_rounds`).

The step at `router.slots` is then the 17 rounds (`slotRoundsSpec`) on a lane pair and a mix
carried in the value passed between stages (`SlotHandoff`). The closing registration draws
them: the lane pair is the last two coordinates of its first gather vector, and the mix is its
second vector (`FullShape.slotRegistrationSpec`).

## Where the rounds' start condition comes from

The slot batch with gathers draws the lane pair, the mix, then the rounds
(`SlotHandoff.batch`). Its soundness (`SlotHandoff.BatchSound`) is a round-by-round tree, and
the tree's state after the lane pair and the mix (`SlotHandoff.afterMix`) is the condition from
which the rounds alone are sound (`SlotHandoff.rounds_checked`). The same tree bounds the chance
that the lane pair and the mix turn a false start into a true state
(`SlotHandoff.lanes_bound`, `SlotHandoff.mix_bound`): those are the bounds that the closing
registration's two vectors carry, at the ledger's rows of that registration. So the step's
certificate starts from `afterMix` at the carried values, and the closing registration's
certificate must end there.

The epoch-1 closing block (`FinalGather.AtHistory`, `BudgetSlots.closing`) certifies the same
order of draws for one concrete crossing registration and the epoch-1 slot batch. It does not
apply here as stated: the full configuration's step before the join is an abstract script
(`BinaryHost.CycleJoin.pre`) whose wire alone is fixed (`SlotBatchHasShape`), and the closing
gather may be a product gather, whose first vector has the record point and five coefficients
before the lane pair (`productGatherParts`), not the three coefficients of `FinalGather`. So
the certificate here is proved directly from the batch's tree.

## Main definitions

* `slotHandoffSpec`: the slot batch with gathers as the lane pair, the mix and the rounds.
* `Schedule.SlotHandoff`: the rounds, with the lane pair and the mix read from the value.
* `Schedule.SlotHandoff.batch`, `BatchSound`: the slot batch and its soundness.
* `Schedule.SlotHandoff.afterLanes`, `afterMix`: the batch tree's states after the two draws.
* `Schedule.SlotHandoff.roundsStep`: the step at `router.slots` after a closing gather.

## Main results

* `Router.Slots.Checked.split_challenge`: a certificate of a challenge splits at the challenge.
* `checked_of_errors_le`: a certificate stays a certificate at larger errors.
* `Schedule.SlotHandoff.lanes_bound`, `mix_bound`, `rounds_checked`: the batch's soundness,
  split at the lane pair and the mix.
* `Schedule.SlotHandoff.roundsStep_hasShape`: the step's wire is the slot rounds'.
* `Schedule.SlotHandoff.roundsStep_checkedAt`: the step's certificate at its rows.
* `Schedule.SlotHandoff.append_append_const`: appending wires is associative.
* `Schedule.SlotHandoff.block_wire`, `block_exactlyPricedBy`, `block_checkedAt`: a registration
  step followed by the rounds step has the wire that the slot section prices, and their
  certificates compose at the slot section's rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor OracleComp
open Router.Slots (Checked Errors)
open Verifier.Transcript (F128)
open Ledger.Full (FullShape)
open VirtualOperands (ExitShape)
open Router.Slots.Virtual (Weights)
open scoped ENNReal

/-! ### Certificates at a challenge and at larger errors -/

/-- **A certificate of a challenge splits at the challenge.** It gives the state after each
value `c`, a bound on the chance that a uniform `c` makes a false start true, and a certificate
of the rest from that state at the errors below `c`. This is the converse of
`Router.Slots.Checked.draw`. -/
theorem _root_.BinaryJoltQed.Piop.Router.Slots.Checked.split_challenge {O M : OracleBundle}
    {A C : Type} [SampleableType C] {p : OracleProtocolSpec} [Choreo.HasUniformChallenges p]
    {k : C → Choreo .oracle (.base O) M Unit Unit A p} {d : O.Data} {state : Prop}
    {post : A → M.Data → Prop} {err : Errors (OracleProtocolSpec.challenge C p)}
    (cert : Checked (.challenge C k) d state post err) :
    ∃ next : C → Prop, (¬ state → Pr{let c ← $ᵗ C}[next c] ≤ err ⟨.inl ⟨⟩, rfl⟩) ∧
      ∀ c, Checked (k c) d (next c) post (errChild oracleRoles err c) := by
  obtain ⟨tree⟩ := cert
  cases tree with
  | proverMove hsender => exact absurd hsender nofun
  | challenge hrec next hbound sub => exact ⟨next, hbound, fun c => ⟨sub c⟩⟩

section Errors

open FreeM Interaction.TwoParty.Lens

/-- **A round-by-round soundness tree stays a tree at larger errors.** Each challenge node's
bound holds at any error at least as large. -/
theorem rbrSoundnessTree_of_le.{u} {P : PFunctor.{u, 0}} {roles : PFunctor.Lens P rolePoly0}
    {p : FreeM P Unit} {state : Prop} {accepts : Generic.Transcript roles p → Prop}
    {draw : QueryImpl (challengeSpec roles p) ProbComp} {ε : ChallengeNode roles p → ℝ≥0∞}
    (tree : RBRSoundnessTree roles p state accepts draw ε) :
    ∀ {ε' : ChallengeNode roles p → ℝ≥0∞}, (∀ c, ε c ≤ ε' c) →
      Nonempty (RBRSoundnessTree roles p state accepts draw ε') := by
  induction tree with
  | done h => exact fun _ => ⟨.done h⟩
  | proverMove hs next hmove _ ih =>
    exact fun le => ⟨.proverMove hs next hmove fun x => Classical.choice (ih x fun _ => le _)⟩
  | challenge hr next hbound _ ih =>
    exact fun le => ⟨.challenge hr next (fun h => (hbound h).trans (le _))
      fun x => Classical.choice (ih x fun _ => le _)⟩

/-- **A certificate stays a certificate at larger errors.** -/
theorem checked_of_errors_le {O M : OracleBundle} {A : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo .oracle (.base O) M Unit Unit A p}
    {d : O.Data} {state : Prop} {post : A → M.Data → Prop} {err err' : Router.Slots.Errors p}
    (cert : Checked s d state post err) (le : ∀ c, err c ≤ err' c) :
    Checked s d state post err' := by
  obtain ⟨tree⟩ := cert
  exact rbrSoundnessTree_of_le tree le

end Errors

/-- **The slot batch with gathers, split at its lane pair and mix**: the lane pair $(c_A, c_B)$,
the mix, then the 17 rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:153` (`verify_inputs`) -/
abbrev slotHandoffSpec (exit : ExitShape) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin 2 → F128)
    (OracleProtocolSpec.challenge Weights (slotRoundsSpec exit))

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The slot step after a closing gather.** The step before the join runs the 17 rounds of
the slot batch on a lane pair and a mix that the closing registration drew.

* `exit` is the batch's exit shape.
* `lanesOf i v` is the carried lane pair: the last two coordinates of the closing gather's first
  vector, which draws the gather's coefficients and then $(c_A, c_B)$.
* `mixOf i v` is the carried mix: the closing gather's second vector, the slot coefficient and
  the multiplier $\alpha$ that every gather takes.
* `rounds y sigma lambdas lanes mix` is the batch after its lane pair and mix, at the outer
  output `y` and the gather draw $(\sigma, \lambda)$. It returns the output of the step before
  the join and keeps the committed data (`rounds_keeps`).

`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165` (`draw_challenges`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:176` (`draw_mix`),
`crates/binary-jolt-verifier/src/grinding/phase.rs:138` (`PhaseGroups::gather`) -/
structure SlotHandoff (d : CycleJoinStage I B σ) where
  /-- The exit shape of the slot batch. -/
  exit : ExitShape
  /-- The carried lane pair. -/
  lanesOf : I → σ → Fin 2 → F128
  /-- The carried mix. -/
  mixOf : I → σ → Weights
  /-- The slot batch after its lane pair and mix. -/
  rounds : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → (Fin 2 → F128) →
    Weights → Choreo .oracle (.base B) B Unit Unit d.link.Pre (slotRoundsSpec exit)
  /-- The rounds keep the committed data. -/
  rounds_keeps : ∀ y sigma lambdas lanes mix (data : B.Data) tr,
    ((rounds y sigma lambdas lanes mix).eval data tr).2.2 = data

namespace SlotHandoff

variable {d : CycleJoinStage I B σ} (h : SlotHandoff d)

/-- **The slot batch with gathers**: it draws the lane pair, then the mix, then runs the rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:153` (`verify_inputs`) -/
def batch (y : d.host.Outer) (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) :
    Choreo .oracle (.base B) B Unit Unit d.link.Pre (slotHandoffSpec h.exit) :=
  .challenge (Fin 2 → F128) fun lanes => .challenge Weights fun mix =>
    h.rounds y sigma lambdas lanes mix

/-- **The slot batch is sound** from `start` to `post` at the errors `err`, at every outer
output and gather draw. With `start` the join start (`JoinStart`) and `post` the true join input
and port exit claims, this is the premise `BinaryHost.CycleJoin.PreSound` of the batch that
draws its own lane pair and mix. -/
def BatchSound (data : B.Data)
    (start : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop)
    (post : d.link.Pre → B.Data → Prop) (err : Errors (slotHandoffSpec h.exit)) : Prop :=
  ∀ y sigma lambdas, Checked (h.batch y sigma lambdas) data (start y sigma lambdas) post err

variable {h} {data : B.Data}
  {start : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
  {post : d.link.Pre → B.Data → Prop} {err : Errors (slotHandoffSpec h.exit)}

/-- The batch's soundness split at the lane pair and then at the mix. -/
theorem split (sound : h.BatchSound data start post err) (y : d.host.Outer)
    (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) :
    ∃ lanesOk : (Fin 2 → F128) → Prop,
      (¬ start y sigma lambdas →
        Pr{let c ← $ᵗ (Fin 2 → F128)}[lanesOk c] ≤ err ⟨.inl ⟨⟩, rfl⟩) ∧
      ∀ lanes, ∃ mixOk : Weights → Prop,
        (¬ lanesOk lanes → Pr{let c ← $ᵗ Weights}[mixOk c] ≤
          errChild oracleRoles err lanes ⟨.inl ⟨⟩, rfl⟩) ∧
        ∀ mix, Checked (h.rounds y sigma lambdas lanes mix) data (mixOk mix) post
          (errChild oracleRoles (errChild oracleRoles err lanes) mix) := by
  obtain ⟨lanesOk, bound, after⟩ := (sound y sigma lambdas).split_challenge
  exact ⟨lanesOk, bound, fun lanes => (after lanes).split_challenge⟩

/-- **The batch tree's state after the lane pair.** -/
def afterLanes (sound : h.BatchSound data start post err) (y : d.host.Outer)
    (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) (lanes : Fin 2 → F128) :
    Prop :=
  Classical.choose (split sound y sigma lambdas) lanes

/-- **The batch tree's state after the lane pair and the mix**: the start condition of the
rounds. -/
def afterMix (sound : h.BatchSound data start post err) (y : d.host.Outer)
    (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128) (lanes : Fin 2 → F128)
    (mix : Weights) : Prop :=
  Classical.choose ((Classical.choose_spec (split sound y sigma lambdas)).2 lanes) mix

variable (sound : h.BatchSound data start post err) (y : d.host.Outer)
  (sigma : Fin d.view.logRecords → F128) (lambdas : Fin 5 → F128)

/-- **A uniform lane pair makes a false start true with chance at most the batch's root
error.** This is the bound that the closing gather's first vector carries.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165` (`draw_challenges`) -/
theorem lanes_bound (false_start : ¬ start y sigma lambdas) :
    Pr{let c ← $ᵗ (Fin 2 → F128)}[afterLanes sound y sigma lambdas c] ≤ err ⟨.inl ⟨⟩, rfl⟩ :=
  (Classical.choose_spec (split sound y sigma lambdas)).1 false_start

/-- **A uniform mix makes a false state after the lane pair true with chance at most the
batch's error at the mix.** This is the bound that the closing gather's second vector carries.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:176` (`draw_mix`) -/
theorem mix_bound (lanes : Fin 2 → F128) (false_lanes : ¬ afterLanes sound y sigma lambdas lanes) :
    Pr{let c ← $ᵗ Weights}[afterMix sound y sigma lambdas lanes c] ≤
      errChild oracleRoles err lanes ⟨.inl ⟨⟩, rfl⟩ :=
  (Classical.choose_spec ((Classical.choose_spec (split sound y sigma lambdas)).2 lanes)).1
    false_lanes

/-- **The rounds are sound from the batch's state after the lane pair and the mix**, at the
batch's errors below the two draws.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:185` (`reduce_prefix_in`) -/
theorem rounds_checked (lanes : Fin 2 → F128) (mix : Weights) :
    Checked (h.rounds y sigma lambdas lanes mix) data (afterMix sound y sigma lambdas lanes mix)
      post (errChild oracleRoles (errChild oracleRoles err lanes) mix) :=
  (Classical.choose_spec ((Classical.choose_spec (split sound y sigma lambdas)).2 lanes)).2 mix

end SlotHandoff

/-! ### The step -/

namespace SlotHandoff

variable {d : CycleJoinStage I B σ} (h : SlotHandoff d)

/-- **The step at `router.slots` after a closing gather.** It runs the rounds at the outer
output, the gather draw, the lane pair and the mix read from the value, and stores its output
with `setPre`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:245` (`read_body`, the call of
`slots::verify_stream_with`), `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:185`
(`reduce_prefix_in`) -/
def roundsStep (setPre : σ → d.link.Pre → σ) : Step I B σ :=
  Step.ofScript (slotRoundsSpec h.exit)
    (fun i v => h.rounds (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v) (h.lanesOf i v)
      (h.mixOf i v)) setPre

/-- **The rounds step has the slot rounds' wire**, the counterpart of `SlotBatchHasShape` at
shapes with a closing gather. -/
theorem roundsStep_hasShape : SlotRoundsHaveShape (slotRoundsSpec h.exit) :=
  ⟨h.exit, rfl⟩

/-- **The rounds step is certified at its rows**, from the batch tree's state after the carried
lane pair and mix to any condition `finish` on the value that gives the batch's end condition at
the stored output.

Why each premise is there:
* `finish_post`: `finish` on the value after the step gives the batch's end condition.
* `sound`: the slot batch with gathers is sound.
* `exact`: the rows price the 17 rounds exactly (`routerSlotsRows_exactlyPricedBy_rounds`).
* `errors`: the rows charge each round at least the batch's error there.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:185` (`reduce_prefix_in`) -/
theorem roundsStep_checkedAt (setPre : σ → d.link.Pre → σ) (data : B.Data)
    {start : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
    {post : d.link.Pre → B.Data → Prop} {err : Errors (slotHandoffSpec h.exit)}
    {finish : σ → Prop} (finish_post : ∀ v u, finish (setPre v u) → post u data)
    (sound : h.BatchSound data start post err) (rows : List Ledger.Full.Event)
    (exact : ExactlyPricedBy rows (slotRoundsSpec h.exit))
    (errors : ∀ lanes mix c, errChild oracleRoles (errChild oracleRoles err lanes) mix c ≤
      ledgerError rows (slotRoundsSpec h.exit) c) (i : I) :
    (h.roundsStep setPre).CheckedAt rows i data
      (fun v => afterMix sound (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v)
        (h.lanesOf i v) (h.mixOf i v))
      finish :=
  Step.checkedAt_ofScript _ _ setPre rows i data exact (mid := fun _ u e => post u e)
    (fun _ => h.rounds_keeps _ _ _ _ _ data)
    (fun _ => checked_of_errors_le (rounds_checked sound _ _ _ _ _) (errors _ _)) finish_post

/-! ### The registrations and the rounds as one block -/

/-- Running `p`, then `r`, then `q` gives the same wire however the three are grouped. -/
theorem append_append_const.{u, v} {P : PFunctor.{u, v}} :
    (p r q : FreeM P Unit) →
      FreeM.append (FreeM.append p fun _ => r) (fun _ => q) =
        FreeM.append p fun _ => FreeM.append r fun _ => q
  | .pure _, _, _ => rfl
  | .liftBind a rest, r, q => congrArg (FreeM.liftBind a) (funext fun b =>
      append_append_const (rest b) r q)

variable (full : FullShape)

/-- **A registration step followed by the rounds step has the slot section's wire.** If the
registration step runs a script on `FullShape.slotRegistrationSpec`, the two steps followed by
any rest `q` run the wire that `slotEvents_exactlyPricedBy_closing` prices, followed by `q`. -/
theorem block_wire (reg : Step I B σ)
    (regWire : ∀ q, reg.wire q = FreeM.append (FullShape.slotRegistrationSpec full) fun _ => q)
    (setPre : σ → d.link.Pre → σ) (q : OracleProtocolSpec) :
    (reg.andThen (h.roundsStep setPre)).wire q =
      FreeM.append ((FullShape.slotRegistrationSpec full).append fun _ => slotRoundsSpec h.exit)
        fun _ => q := by
  change reg.wire (FreeM.append (slotRoundsSpec h.exit) fun _ => q) = _
  rw [regWire]
  exact (append_append_const _ _ q).symm

/-- **With a closing gather the slot section prices the block exactly**: the registrations, then
the rounds. -/
theorem block_exactlyPricedBy (closing : full.base.gathered = true) :
    ExactlyPricedBy full.slotEvents
      ((FullShape.slotRegistrationSpec full).append fun _ => slotRoundsSpec h.exit) :=
  slotEvents_exactlyPricedBy_closing full closing h.exit

/-- **The registrations and the rounds are certified as one block at the slot section's rows.**
The registration step must end in the batch tree's state after the lane pair and the mix that it
stored (`afterMix`): it draws them, with the bounds `lanes_bound` and `mix_bound` charged on its
closing gather's two vectors. The rounds step then ends in the batch's end condition.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:200` (`read_body`, the
registrations, and line 245, the slot batch) -/
theorem block_checkedAt (reg : Step I B σ) (setPre : σ → d.link.Pre → σ) (data : B.Data)
    {start : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
    {post : d.link.Pre → B.Data → Prop} {err : Errors (slotHandoffSpec h.exit)}
    {finish : σ → Prop} (finish_post : ∀ v u, finish (setPre v u) → post u data)
    (sound : h.BatchSound data start post err) (closing : full.base.gathered = true)
    (errors : ∀ lanes mix c, errChild oracleRoles (errChild oracleRoles err lanes) mix c ≤
      ledgerError (FullShape.routerSlotsRows full) (slotRoundsSpec h.exit) c)
    (i : I) {regStart : σ → Prop}
    (regChecked : reg.CheckedAt (FullShape.slotRegistrationRows full) i data regStart
      fun v => afterMix sound (d.outerOf i v) (d.sigmaOf i v) (d.lambdasOf i v)
        (h.lanesOf i v) (h.mixOf i v)) :
    (reg.andThen (h.roundsStep setPre)).CheckedAt full.slotEvents i data regStart finish := by
  rw [FullShape.slotEvents_eq]
  exact regChecked.andThen (h.roundsStep_checkedAt setPre data finish_post sound _
    (routerSlotsRows_exactlyPricedBy_rounds full closing h.exit) errors i)

end SlotHandoff

end Schedule

end BinaryJoltQed.Piop.Composition.Full
