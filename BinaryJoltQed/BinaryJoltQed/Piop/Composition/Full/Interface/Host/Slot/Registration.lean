import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Slot.Handoff

/-!
# The closing gather's certificate ends where the slot rounds start

When a gather closes the slot inputs, its grinding phase has two groups: the gather's
coefficients widened by the native lane pair, then the slot mix
(`crates/binary-jolt-verifier/src/grinding/phase.rs:136`, `PhaseGroups::gather`). The gather
squeezes its own coefficients (`crates/binary-jolt-verifier/src/grinding/vector.rs:249`,
`gather_lambdas`), and the slot batch then draws the lane pair and the mix
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165`, `draw_challenges`, and
line 176, `draw_mix`). The wire of the registrations reads these draws as two vectors: the first
holds the gather's $n$ coefficients followed by the lane pair, the second is the mix
(`FullShape.slotRegistrationSpec`). For a closing product gather the $n$ coefficients are the
record point and the five coefficients; for a closing crossing gather they are its three
coefficients.

This file certifies that closing draw from the gather's start condition to the slot batch's
state after the lane pair and the mix (`SlotHandoff.BatchSound.afterMix`), which is where the slot
rounds start (`SlotHandoff.roundsStep_checkedAt`). The block of the registrations and the rounds
then needs no premise about the errors, the lane pair or the mix
(`SlotHandoff.closingBlock_checkedAt`).

## The error of the first vector

The ledger charges the first vector one loss for the coefficients and the lane pair together,
plus the head's loss for a product gather's record point, since both enter one relation
(`crates/binary-jolt-verifier/src/grinding/phase.rs:136`, the comment on `gather`). The
certificate meets that charge as the epoch-1 closing block does
(`closing_gather_lanes_bound`). The slot batch's start splits into the part that the gathers'
sum carries and the native part that the lane pair tests (`SlotHandoff.BatchSound`). The state
after the lane pair keeps the first part, and the coefficients do not change the second. So if
the native part holds, the gather's check alone catches a false start, and if not, the lane pair
catches it at every coefficient vector (`prEvent_gather_joint`). The two checks share one error.

## Main definitions

* `gatherCoefficients`, `gatherLanes`: the two pieces of the closing gather's first vector.
* `closingGatherSpec`, `closingGather`: the closing gather's two draws as a script.
* `FullShape.closingPhase`: the ledger's closing gather phase.
* `Schedule.SlotHandoff.ClosingGather`: how a registration step stores the closing gather's
  draws, and the gather's own bound.
* `Schedule.SlotHandoff.closingStep`: the closing gather as a schedule step.

## Main results

* `prEvent_gather_joint`: the first vector errs once for the gather's check and the lane check.
* `exactlyPricedBy_closingGather`, `closingRows_price`: the rows of a closing gather phase price
  its two draws, at the loss of the first part and one loss.
* `FullShape.slotRegistrationRows_closing`: the registration rows end with the closing gather's
  rows.
* `Schedule.SlotHandoff.closingStep_checkedAt`: the closing gather is certified at its rows,
  ending in the batch's state after the stored lane pair and mix.
* `Schedule.SlotHandoff.closingBlock_checkedAt`: the registrations, the closing gather and the
  rounds are certified at the slot section's rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor OracleComp
open Router.Slots (Checked Errors)
open Verifier.Transcript (F128)
open Ledger.Full (FullShape)
open Router.Slots.Virtual (Weights)
open scoped ENNReal

/-! ### The first vector of a closing gather -/

/-- **The closing gather's coefficients**: the first `n` coordinates of its first vector.
`crates/binary-jolt-verifier/src/grinding/vector.rs:249` (`gather_lambdas`) -/
def gatherCoefficients {n : ℕ} (z : Fin (n + 2) → F128) : Fin n → F128 :=
  fun j => z (Fin.castAdd 2 j)

/-- **The closing gather's lane pair** $(c_A, c_B)$: the last two coordinates of its first
vector.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165` (`draw_challenges`) -/
def gatherLanes {n : ℕ} (z : Fin (n + 2) → F128) : Fin 2 → F128 :=
  fun j => z (Fin.natAdd n j)

/-- **A uniform first vector is a uniform pair of coefficients and lane pair.** -/
theorem prEvent_gather_pair {n : ℕ} (event : (Fin n → F128) → (Fin 2 → F128) → Prop) :
    Pr{let z ← $ᵗ (Fin (n + 2) → F128)}[event (gatherCoefficients z) (gatherLanes z)] =
      Pr{let w ← $ᵗ ((Fin n → F128) × (Fin 2 → F128))}[event w.1 w.2] :=
  SampleableType.prEvent_uniformSample_equiv (Fin.appendEquiv (α := F128) n 2).symm
    fun w => event w.1 w.2

/-- **The first vector errs once for the coefficients and the lane pair together.** The event
`next c lanes` implies the gather's check `gathered c`, and the lane pair tests a fact `native`
that the coefficients cannot change (`const`). If `native` holds, the gather's check alone
catches a false start (`coefBound`). If not, the lane pair catches it at every coefficient
vector (`lanesBound`). Either way the uniform first vector passes with chance at most `ε`: the
two checks share one error, not the sum of two.

This is the argument of the epoch-1 closing block, which splits on the native input in the same
way (`closing_gather_lanes_bound`).
`crates/binary-jolt-verifier/src/grinding/phase.rs:136` (`PhaseGroups::gather`: the
coefficients and the lane pair are one linear group in one relation) -/
theorem prEvent_gather_joint {n : ℕ} {native gathered : (Fin n → F128) → Prop}
    {next : (Fin n → F128) → (Fin 2 → F128) → Prop} {ε : ℝ≥0∞}
    (const : ∀ c c', native c → native c') (keeps : ∀ c lanes, next c lanes → gathered c)
    (coefBound : (∀ c, native c) → Pr{let c ← $ᵗ (Fin n → F128)}[gathered c] ≤ ε)
    (lanesBound : ∀ c, ¬ native c → Pr{let lanes ← $ᵗ (Fin 2 → F128)}[next c lanes] ≤ ε) :
    Pr{let z ← $ᵗ (Fin (n + 2) → F128)}[next (gatherCoefficients z) (gatherLanes z)] ≤ ε := by
  rw [prEvent_gather_pair]
  by_cases all : ∀ c, native c
  · refine SampleableType.prEvent_uniformSample_prod_le_of_forall_snd (fun w => next w.1 w.2)
      fun lanes => (prEvent_mono _ _ _ fun c held => keeps c lanes held).trans (coefBound all)
  · obtain ⟨c₀, false₀⟩ := not_forall.mp all
    exact SampleableType.prEvent_uniformSample_prod_le_of_forall_fst (fun w => next w.1 w.2)
      fun c => lanesBound c fun held => false₀ (const c c₀ held)

/-! ### The closing gather as a step -/

/-- **The wire of the closing gather's draws**: the first vector, $n$ coefficients then the lane
pair, then the mix.
`crates/binary-jolt-verifier/src/grinding/phase.rs:136` (`PhaseGroups::gather`) -/
abbrev closingGatherSpec (n : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin (n + 2) → F128)
    (OracleProtocolSpec.challenge Weights OracleProtocolSpec.done)

/-- **The closing gather's draws as a script**: it draws the first vector and the mix and
returns both. It keeps the committed data. -/
def closingGather (B : OracleBundle) (n : ℕ) :
    Choreo .oracle (.base B) B Unit Unit ((Fin (n + 2) → F128) × Weights)
      (closingGatherSpec n) :=
  .challenge _ fun z => .challenge Weights fun mix =>
    Choreo.done (z, mix) (OracleMap.id (Choreo.OracleScope.base B).bundle)

/-- **A closing gather phase is the closing gather's two draws.** Its first part is the head
groups and `claims` coefficients widened by the lane pair, its second the mix
(`Ledger.Epoch1.gatherParts`). -/
theorem challengesThen_closingGatherParts (head : List Ledger.ChallengeGroup) (claims : ℕ) :
    challengesThen ((Ledger.Epoch1.gatherParts head claims true).map Ledger.Epoch1.coordinates)
        OracleProtocolSpec.done =
      closingGatherSpec (Ledger.Epoch1.coordinates head + claims) := by
  simp only [Ledger.Epoch1.gatherParts, ↓reduceIte, List.map_cons, List.map_nil,
    coordinates_append, coordinates_group, Ledger.GroupKind.len, challengesThen, ← Nat.add_assoc]
  rfl

/-- **The rows of a closing gather phase price its two draws exactly.**
`crates/binary-jolt-verifier/src/grinding/phase.rs:136` (`PhaseGroups::gather`) -/
theorem exactlyPricedBy_closingGather (site : Ledger.Epoch1.Site) {guard : Ledger.Epoch1.Guard}
    (priced : guard.priced = true) (head : List Ledger.ChallengeGroup) (claims : ℕ) :
    ExactlyPricedBy (Ledger.Full.lift (Ledger.Epoch1.draw site guard
        (Ledger.Epoch1.gatherParts head claims true)))
      (closingGatherSpec (Ledger.Epoch1.coordinates head + claims)) := by
  rw [← challengesThen_closingGatherParts]
  refine exactlyPricedBy_liftPhase site priced _ fun part mem => ?_
  simp only [Ledger.Epoch1.gatherParts, ↓reduceIte, List.mem_cons, List.mem_nil_iff,
    or_false] at mem
  rcases mem with rfl | rfl <;>
    simp [coordinates_append, coordinates_group, Ledger.GroupKind.len]

/-! ### The closing gather's rows in the ledger -/

/-- **The ledger charges the closing gather's first vector the loss of its part and the mix one
loss.** The first part is the head groups and the coefficients widened by the lane pair, all in
one relation, so its loss is the head's loss plus one: one loss for a crossing gather, the record
bits plus one for a product gather. The mix is one linear group of loss one.
`crates/binary-jolt-verifier/src/grinding/phase.rs:136` (`PhaseGroups::gather`) -/
theorem closingRows_price (site : Ledger.Epoch1.Site) {guard : Ledger.Epoch1.Guard}
    (priced : guard.priced = true) (head : List Ledger.ChallengeGroup) (claims : ℕ) :
    ledgerError (Ledger.Full.lift (Ledger.Epoch1.draw site guard
        (Ledger.Epoch1.gatherParts head claims true)))
        (closingGatherSpec (Ledger.Epoch1.coordinates head + claims)) ⟨.inl ⟨⟩, rfl⟩ =
      Ledger.nodeError (Ledger.phaseLoss (head ++ Ledger.group (.linear (claims + 2)) 0)) ∧
    ∀ z, errChild oracleRoles (ledgerError (Ledger.Full.lift (Ledger.Epoch1.draw site guard
        (Ledger.Epoch1.gatherParts head claims true)))
        (closingGatherSpec (Ledger.Epoch1.coordinates head + claims))) z ⟨.inl ⟨⟩, rfl⟩ =
      Ledger.nodeError 1 := by
  have nodes : (ledgerNodes (Ledger.Full.lift (Ledger.Epoch1.draw site guard
      (Ledger.Epoch1.gatherParts head claims true)))).map (·.charge.error) =
      [Ledger.nodeError (Ledger.phaseLoss (head ++ Ledger.group (.linear (claims + 2)) 0)),
        Ledger.nodeError 1] := by
    unfold Ledger.Epoch1.draw Ledger.Epoch1.fieldDraw
    rw [ite_eq_right_of_eq_false _ _ (eq_false (by
      simp [Ledger.Epoch1.gatherParts, coordinates_append, coordinates_group,
        Ledger.GroupKind.len]))]
    simp [ledgerNodes, Ledger.Full.lift, Ledger.Full.Event.nodes, Ledger.Epoch1.Event.nodes,
      Ledger.Epoch1.Squeeze.nodes, priced, Ledger.Epoch1.gatherParts, coordinates_append,
      coordinates_group, Ledger.GroupKind.len, Ledger.Full.Node.ofBase, Ledger.Full.Charge.error,
      Ledger.Price.error, Ledger.Price.idealError, Ledger.Epoch1.Field.price]
    rfl
  have wide : ¬ Subsingleton (Fin (Ledger.Epoch1.coordinates head + claims + 2) → F128) :=
    fun single => by
      have := (subsingleton_vector_iff F128 _).mp single
      omega
  have mixWide : ¬ Subsingleton Weights := fun single => by
    have := (subsingleton_vector_iff F128 2).mp single
    omega
  have width := drawWidth_challenge (Fin (Ledger.Epoch1.coordinates head + claims + 2) → F128)
  simp only [wide, ↓reduceIte] at width
  refine ⟨?_, fun z => ?_⟩
  · unfold ledgerError
    split
    · exact (wide ‹_›).elim
    · rw [← List.getElem?_map, nodes]
      rfl
  · unfold errChild ledgerError
    split
    · exact (mixWide ‹_›).elim
    · rw [← List.getElem?_map, nodes]
      change ([_, _][drawWidth oracleRoles (OraclePos.challenge _) + 0]?.getD ⊤) = _
      rw [width]
      rfl

/-- **The closing gather's phase in the ledger**: its site, guard, head groups and number of
coefficients. The last occupied crossing family's gather closes the slot inputs; with no crossing
family, the last occupied product's gather does (`ReplayShape.finalCrossing`,
`ReplayShape.finalProduct`). A crossing gather has no head and three coefficients; a product
gather has its record point as head and five coefficients.
`crates/binary-jolt-verifier/src/grinding/phase.rs:123` (`PhaseGroups::binary_gather`),
`crates/binary-jolt-verifier/src/grinding/phase.rs:130` (`PhaseGroups::straddle_gather`) -/
def FullShape.closingPhase (full : FullShape) :
    Option (Ledger.Epoch1.Site × Ledger.Epoch1.Guard × List Ledger.ChallengeGroup × ℕ) :=
  match full.base.crossings.getLast? with
  | some (family, _) => some (.straddleGather family, .phase 1, [], 3)
  | none => full.base.products.getLast?.map fun (product, dims) =>
      (.binaryGather product, .phase 2, Ledger.group (.point dims.recordBits) 0, 5)

/-- **A shape with a closing gather has a closing phase, and its guard is priced.** -/
theorem FullShape.closingPhase_of_gathered (full : FullShape)
    (closing : full.base.gathered = true) :
    ∃ site guard head claims, FullShape.closingPhase full = some (site, guard, head, claims) ∧
      guard.priced = true := by
  unfold FullShape.closingPhase
  rcases crossing : full.base.crossings.getLast? with _ | ⟨family, records⟩
  · rcases product : full.base.products.getLast? with _ | ⟨product, dims⟩
    · simp only [Ledger.Epoch1.ReplayShape.gathered, List.getLast?_eq_none_iff.mp crossing,
        List.getLast?_eq_none_iff.mp product, List.isEmpty_nil, Bool.not_true, Bool.or_self,
        Bool.false_eq_true] at closing
    · exact ⟨_, _, _, _, rfl, rfl⟩
  · exact ⟨_, _, _, _, rfl, rfl⟩

/-- **The closing phase's guard is priced, and its first part has loss at least one.** -/
theorem FullShape.closingPhase_spec (full : FullShape)
    {site : Ledger.Epoch1.Site} {guard : Ledger.Epoch1.Guard} {head : List Ledger.ChallengeGroup}
    {claims : ℕ} (phase : FullShape.closingPhase full = some (site, guard, head, claims)) :
    guard.priced = true ∧ 1 ≤ Ledger.phaseLoss (head ++ Ledger.group (.linear (claims + 2)) 0) := by
  unfold FullShape.closingPhase at phase
  rcases crossing : full.base.crossings.getLast? with _ | ⟨family, records⟩ <;>
    rw [crossing] at phase
  · obtain ⟨⟨product, dims⟩, -, same⟩ := Option.map_eq_some_iff.mp phase
    simp only [Prod.mk.injEq] at same
    obtain ⟨rfl, rfl, rfl, rfl⟩ := same
    refine ⟨rfl, ?_⟩
    rcases dims.recordBits with _ | bits
    · decide
    · simp [Ledger.phaseLoss, Ledger.group, Ledger.GroupKind.len, Ledger.GroupKind.loss,
        Ledger.relationBit]
  · simp only [Option.some.injEq, Prod.mk.injEq] at phase
    obtain ⟨rfl, rfl, rfl, rfl⟩ := phase
    exact ⟨rfl, by decide⟩

/-- **The registration rows end with the closing gather's rows.** The ledger's schedule lists the
closing family or product last (`ReplayShape.finalCrossing`, `ReplayShape.finalProduct`), and
only its gather phase has the closing parts.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:200` (`read_body`, from
`register_integer` to the last crossing gather at line 233) -/
theorem FullShape.slotRegistrationRows_closing (full : FullShape)
    {site : Ledger.Epoch1.Site} {guard : Ledger.Epoch1.Guard} {head : List Ledger.ChallengeGroup}
    {claims : ℕ} (phase : FullShape.closingPhase full = some (site, guard, head, claims)) :
    ∃ preRows, FullShape.slotRegistrationRows full = preRows ++
      Ledger.Full.lift (Ledger.Epoch1.draw site guard
        (Ledger.Epoch1.gatherParts head claims true)) := by
  unfold FullShape.closingPhase at phase
  rcases crossing : full.base.crossings.getLast? with _ | ⟨family, records⟩ <;>
    rw [crossing] at phase
  · obtain ⟨⟨product, dims⟩, last, same⟩ := Option.map_eq_some_iff.mp phase
    simp only [Prod.mk.injEq] at same
    obtain ⟨rfl, rfl, rfl, rfl⟩ := same
    obtain ⟨init, split⟩ := List.getLast?_eq_some_iff.mp last
    have final : full.base.finalProduct = some product := by
      simp only [Ledger.Epoch1.ReplayShape.finalProduct, List.getLast?_eq_none_iff.mp crossing,
        List.isEmpty_nil, ↓reduceIte, last, Option.map_some]
    simp only [FullShape.slotRegistrationRows, List.getLast?_eq_none_iff.mp crossing, split,
      final, List.flatMap_nil, List.flatMap_append, List.flatMap_cons, List.append_nil,
      decide_true, Ledger.Full.lift_append, ← List.append_assoc]
    exact ⟨_, rfl⟩
  · simp only [Option.some.injEq, Prod.mk.injEq] at phase
    obtain ⟨rfl, rfl, rfl, rfl⟩ := phase
    obtain ⟨init, split⟩ := List.getLast?_eq_some_iff.mp crossing
    have final : full.base.finalCrossing = some family := by
      simp only [Ledger.Epoch1.ReplayShape.finalCrossing, crossing, Option.map_some]
    simp only [FullShape.slotRegistrationRows, split, final, List.flatMap_append,
      List.flatMap_cons, List.flatMap_nil, List.append_nil, decide_true, Ledger.Full.lift_append,
      ← List.append_assoc]
    exact ⟨_, rfl⟩

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

namespace SlotHandoff

variable {d : CycleJoinStage I B σ} (h : SlotHandoff d)

/-- **A condition on the outer output and the gather draw, read at a triple.** -/
abbrev onDraw {Y S L : Type} (P : Y → S → L → Prop) (t : Y × S × L) : Prop :=
  P t.1 t.2.1 t.2.2

/-- **How a registration step stores the closing gather's draws, and the gather's own bound.**

* `store v (z, mix)` is the value passed on after the closing gather draws the first vector `z`
  and the mix.
* `drawOf v c` is the outer output and the router's gather draw $(\sigma, \lambda)$ after the
  closing gather at the coefficients `c`. A closing product gather draws $(\sigma, \lambda)$ as
  its coefficients; a closing crossing gather leaves them as they were.
* `lanes_store`, `mix_store`, `draw_store`: the value passed on carries the lane pair (the last
  two coordinates of `z`), the mix, and `drawOf v` at the coefficients of `z`.
* `native_const`: the coefficients leave the native part of the slot batch's start as it was.
  The native slot input claims are fixed before the closing gather draws.
* `coefficients`: the gather's own bound. From a false `gatherStart v`, with the native part
  true, uniform coefficients make the gathered part of the batch's start true with chance at
  most `loss` losses. It comes from the soundness of the registration that the gather closes:
  the gathered part is the gather's residual check, linear in the gather's coefficients and of
  degree one in each record coordinate.

`crates/binary-jolt-verifier/src/grinding/vector.rs:249` (`gather_lambdas`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:165` (`draw_challenges`),
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:176` (`draw_mix`) -/
structure ClosingGather (i : I) (n : ℕ)
    (gathered native : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop)
    (gatherStart : σ → Prop) (loss : ℕ) where
  /-- The value passed on after the closing gather. -/
  store : σ → (Fin (n + 2) → F128) × Weights → σ
  /-- The outer output and the router's gather draw after the closing gather. -/
  drawOf : σ → (Fin n → F128) →
    d.host.Outer × (Fin d.view.logRecords → F128) × (Fin 5 → F128)
  /-- The value carries the lane pair. -/
  lanes_store : ∀ v z mix, h.lanesOf i (store v (z, mix)) = gatherLanes z
  /-- The value carries the mix. -/
  mix_store : ∀ v z mix, h.mixOf i (store v (z, mix)) = mix
  /-- The value carries the outer output and the router's gather draw. -/
  draw_store : ∀ v z mix,
    (d.outerOf i (store v (z, mix)), d.sigmaOf i (store v (z, mix)),
      d.lambdasOf i (store v (z, mix))) = drawOf v (gatherCoefficients z)
  /-- The coefficients leave the native part of the batch's start as it was. -/
  native_const : ∀ v c c', onDraw native (drawOf v c) → onDraw native (drawOf v c')
  /-- The gather's own bound on its coefficients. -/
  coefficients : ∀ v, ¬ gatherStart v → (∀ c, onDraw native (drawOf v c)) →
    Pr{let c ← $ᵗ (Fin n → F128)}[onDraw gathered (drawOf v c)] ≤ Ledger.nodeError loss

variable {h} {i : I} {n : ℕ}
  {gathered native : d.host.Outer → (Fin d.view.logRecords → F128) → (Fin 5 → F128) → Prop}
  {gatherStart : σ → Prop} {loss : ℕ}

/-- **The closing gather as a schedule step.** It draws the first vector and the mix and stores
them with `g.store`. -/
def closingStep (g : ClosingGather h i n gathered native gatherStart loss) : Step I B σ :=
  Step.ofScript (closingGatherSpec n) (fun _ _ => closingGather B n) g.store

variable {data : B.Data} {post : d.link.Pre → B.Data → Prop}
  {roundsErr : Errors (slotRoundsSpec h.exit)}

/-- The closing gather's script keeps the committed data. -/
theorem closingGather_keeps (tr) : ((closingGather B n).eval data tr).2.2 = data := rfl

/-- **The closing gather's draws are certified from the gather's start to the batch's state
after the drawn lane pair and mix**, at rows that charge the first vector `loss` losses and the
mix one loss. The first vector errs once for the gather's check and the batch's lane check
together (`prEvent_gather_joint`). -/
theorem closingGather_checked (sound : h.BatchSound data gathered native post roundsErr)
    (g : ClosingGather h i n gathered native gatherStart loss) (rows : List Ledger.Full.Event)
    (rootPrice : ledgerError rows (closingGatherSpec n) ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError loss)
    (mixPrice : ∀ z, errChild oracleRoles (ledgerError rows (closingGatherSpec n)) z
      ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError 1)
    (one : 1 ≤ loss) (v : σ) :
    Checked (closingGather B n) data (gatherStart v)
      (fun y _ => onDraw (fun o sigma lambdas => sound.afterMix o sigma lambdas (gatherLanes y.1)
        y.2) (g.drawOf v (gatherCoefficients y.1)))
      (ledgerError rows (closingGatherSpec n)) := by
  refine Checked.draw (fun z => onDraw (fun o sigma lambdas =>
      sound.afterLanes o sigma lambdas (gatherLanes z)) (g.drawOf v (gatherCoefficients z)))
    (fun false_start => ?_) fun z => ?_
  · rw [rootPrice]
    exact prEvent_gather_joint (native := fun c => onDraw native (g.drawOf v c))
      (gathered := fun c => onDraw gathered (g.drawOf v c))
      (next := fun c lanes => onDraw (fun o sigma lambdas => sound.afterLanes o sigma lambdas lanes)
        (g.drawOf v c))
      (g.native_const v) (fun _ _ held => sound.lanes_gathered _ _ _ _ held)
      (g.coefficients v false_start) fun _ false_c => (sound.lanes_bound _ _ _ false_c).trans
        (ENNReal.div_le_div_right (Nat.cast_le.mpr one) _)
  · refine Checked.draw (fun mix => onDraw (fun o sigma lambdas =>
        sound.afterMix o sigma lambdas (gatherLanes z) mix) (g.drawOf v (gatherCoefficients z)))
      (fun false_lanes => ?_) fun mix => ?_
    · rw [mixPrice z]
      exact sound.mix_bound _ _ _ _ false_lanes
    · by_cases holds : onDraw (fun o sigma lambdas =>
          sound.afterMix o sigma lambdas (gatherLanes z) mix) (g.drawOf v (gatherCoefficients z))
      · exact Checked.of_holds holds
      · exact Checked.impossible fun _ accepts => holds accepts

/-- **The closing gather is certified at its rows**, from the gather's start condition to the
slot batch's state after the stored lane pair and mix: the condition from which the slot rounds
are certified (`roundsStep_checkedAt`).

Why each premise is there:
* `sound`: the slot batch with gathers is sound, with its lane check stated.
* `g`: the step stores the draws, and the gather's own bound on its coefficients.
* `exact`, `rootPrice`, `mixPrice`, `one`: the rows price the two draws exactly, at `loss`
  losses for the first vector and one loss for the mix (`closingRows_price` at the ledger's
  rows).
`crates/binary-jolt-verifier/src/grinding/phase.rs:136` (`PhaseGroups::gather`) -/
theorem closingStep_checkedAt (sound : h.BatchSound data gathered native post roundsErr)
    (g : ClosingGather h i n gathered native gatherStart loss) (rows : List Ledger.Full.Event)
    (exact : ExactlyPricedBy rows (closingGatherSpec n))
    (rootPrice : ledgerError rows (closingGatherSpec n) ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError loss)
    (mixPrice : ∀ z, errChild oracleRoles (ledgerError rows (closingGatherSpec n)) z
      ⟨.inl ⟨⟩, rfl⟩ = Ledger.nodeError 1)
    (one : 1 ≤ loss) :
    (closingStep g).CheckedAt rows i data gatherStart
      fun w => sound.afterMix (d.outerOf i w) (d.sigmaOf i w) (d.lambdasOf i w) (h.lanesOf i w)
        (h.mixOf i w) := by
  refine Step.checkedAt_ofScript _ _ g.store rows i data exact (fun _ _ => rfl)
    (fun v => closingGather_checked sound g rows rootPrice mixPrice one v) fun v y held => ?_
  obtain ⟨z, mix⟩ := y
  dsimp only
  rw [← g.draw_store v z mix]
  rw [g.lanes_store, g.mix_store] at held
  exact held

variable (h)

/-- **The registrations, the closing gather and the slot rounds are certified as one block at
the slot section's rows**, from the registrations' start condition to any condition `finish`
that gives the batch's end condition at the stored output. The closing gather is the one the
ledger's schedule names (`FullShape.closingPhase`), and its rows end the registration rows
(`FullShape.slotRegistrationRows_closing`). The statement gives those rows before the closing
gather's, `preRows`, and certifies the block for every certificate of the registrations before
the closing gather at `preRows`. No premise names the errors, the lane pair or the mix: the
closing gather draws and stores them at the ledger's charges (`closingRows_price`,
`closingStep_checkedAt`).

Why each premise is there:
* `finish_post`: `finish` on the value after the rounds gives the batch's end condition.
* `sound`: the slot batch with gathers is sound, with its lane check stated and the rounds at
  the errors of the rows of `router.slots`.
* `closing`, `phase`: a gather closes the slot inputs, at the ledger's closing phase.
* `g`: the closing gather stores its draws, leaves the native part of the batch's start as it
  was, and has its own bound on its coefficients at the loss of its first part.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:200` (`read_body`, the
registrations, and line 245, the slot batch) -/
theorem closingBlock_checkedAt (full : FullShape) (pre : Step I B σ)
    (setPre : σ → d.link.Pre → σ) {finish : σ → Prop}
    (finish_post : ∀ v u, finish (setPre v u) → post u data)
    (sound : h.BatchSound data gathered native post
      (ledgerError (FullShape.routerSlotsRows full) (slotRoundsSpec h.exit)))
    (closing : full.base.gathered = true) {site : Ledger.Epoch1.Site}
    {guard : Ledger.Epoch1.Guard} {head : List Ledger.ChallengeGroup} {claims : ℕ}
    (phase : FullShape.closingPhase full = some (site, guard, head, claims))
    (g : ClosingGather h i (Ledger.Epoch1.coordinates head + claims) gathered native gatherStart
      (Ledger.phaseLoss (head ++ Ledger.group (.linear (claims + 2)) 0))) :
    ∃ preRows, FullShape.slotRegistrationRows full = preRows ++
        Ledger.Full.lift (Ledger.Epoch1.draw site guard
          (Ledger.Epoch1.gatherParts head claims true)) ∧
      ∀ {regStart : σ → Prop}, pre.CheckedAt preRows i data regStart gatherStart →
        ((pre.andThen (closingStep g)).andThen (h.roundsStep setPre)).CheckedAt full.slotEvents
          i data regStart finish := by
  obtain ⟨preRows, rowsEq⟩ := FullShape.slotRegistrationRows_closing full phase
  obtain ⟨priced, one⟩ := FullShape.closingPhase_spec full phase
  obtain ⟨rootPrice, mixPrice⟩ := closingRows_price site priced head claims
  refine ⟨preRows, rowsEq, fun preChecked => ?_⟩
  refine h.block_checkedAt full _ setPre data finish_post sound closing i ?_
  rw [rowsEq]
  exact preChecked.andThen (closingStep_checkedAt sound g _
    (exactlyPricedBy_closingGather site priced head claims) rootPrice mixPrice one)

end SlotHandoff

end Schedule

end BinaryJoltQed.Piop.Composition.Full
