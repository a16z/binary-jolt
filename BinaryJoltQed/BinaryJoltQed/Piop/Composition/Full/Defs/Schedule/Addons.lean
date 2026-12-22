import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Host
import BinaryJoltQed.Piop.Composition.Full.Interface.Slots
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# The add-ons' exchanges as schedule steps

An add-on fills its slots with exchanges at four positions: before `spartan.outer`, before
`router.slots`, after `router.cycles`, and before the batch of `memory.bytecode`. This file
turns each exchange into a step of the schedule. It then builds the verifier body from the host
stages and the enabled add-ons' exchanges, placed by position in Rust's order.

## Positions and stages

The stage table is finer than the four positions. Before `spartan.outer`, for example, Xbigint
runs its front and its registration, and Xkeccak its chain and its RAM gathers. Each pair is one
exchange of the add-on. So the body places all exchanges of a position at its first add-on
stage, the anchor, and runs the other add-on stages of that position as empty stages.

The stage table guards each stage by its own condition. An exchange instead runs whenever its
add-on is on, and its spec, fixed by the shape, says which of its stages draw. Where the two
guards agree, the body is the stage-table body `fullStep` (`addonBody_eq_fullStep`).

`keccakFinish` makes no draw and has no exchange position. Its checks belong to the add-on's
members of `memory.bytecode`, so the body runs it as an empty stage.

With shared ticks the Keccak chain runs inside the integer front, and `keccakNative` draws
nothing. Xkeccak's spec before `spartan.outer` then holds only its RAM gathers.

## What an add-on proves about its exchange

An add-on states its soundness at one exchange as a `Checked` certificate of that exchange alone
(`AddonCall.SegmentChecked`). The error of each challenge is read from the add-on's own ledger
rows. Lifting such a segment certificate to the whole verifier is a separate step. It needs the
host stages around the exchange and an equation between the two errors.

## The uniform draws

Each exchange value carries the fact that its challenges are uniform draws. The wire of a step
must not read an exchange value, so the call reads the same fact from the slot contents
(`SlotContents.specUniform`).

## Main definitions

* `AddonCall`: an exchange with its input read from, and its result merged into, the value
  passed between stages.
* `AddonCall.SegmentChecked`: a `Checked` certificate of one exchange, at its ledger rows.
* `SlotContents.callAt`: the call of an add-on's exchange at a position.
* `ExchangePosition.addons`, `ExchangePosition.anchor`: the add-ons of a position in Rust's
  order, and the stage where their exchanges run.
* `positionStep`, `addonBody`: the exchanges of a position, and the verifier body.

## Main results

* `positionStep_eq_enabled`: a position runs the exchanges of its enabled add-ons, in order.
* `addonBody_eq_fullStep`: where the guards agree, the body is the stage-table body.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape)

variable {R J : Type} {B : OracleBundle} {σ : Type}

/-- **An exchange as a call between stages.** The verifier serves a route of type `R` paired
with an instance of type `J`, and passes values of type `σ`.

* `exchange j x` is the exchange at the instance `j`. It reads its inputs from the value `x`.
* `merge x out` stores the exchange's result in the value passed on.

`spec` is fixed before any instance, so the wire does not depend on the run.
`crates/binary-jolt-verifier/src/grinding/phase.rs:13` (`PhaseSite`) -/
structure AddonCall (R J : Type) (B : OracleBundle) (σ : Type) where
  /-- The protocol spec of the exchange. -/
  spec : OracleProtocolSpec
  /-- Every challenge of `spec` is a uniform draw. -/
  uniform : Choreo.HasUniformChallenges spec
  /-- The result of the exchange. -/
  Out : Type
  /-- The exchange at an instance, reading its inputs from the incoming value. -/
  exchange : J → σ → StageExchange B R Out spec
  /-- The value passed on, given the incoming value and the result. -/
  merge : σ → Out → σ

namespace AddonCall

/-- **The call as a step.** At the route `r` and instance `j` it runs the exchange's protocol
on the route `r`, then merges the result. The committed oracles pass through unchanged. -/
def step (c : AddonCall R J B σ) : Step (R × J) B σ :=
  Step.ofScript c.spec (u := c.uniform) (fun rj x => (c.exchange rj.2 x).protocol rj.1) c.merge

/-- The wire of a call is the exchange's spec, then the rest. -/
theorem step_wire (c : AddonCall R J B σ) (q : OracleProtocolSpec) :
    c.step.wire q = FreeM.append c.spec fun _ => q :=
  rfl

/-- **A certificate of one exchange, at its ledger rows.** On the route `r`, the instance `j`, the
incoming value `x` and the committed data `d`, the exchange's protocol is sound. Read it as
round-by-round soundness. If `state` fails at the start, then every accepting run ends with its
checks passed and `post` true, except with the error that `events` assigns to each challenge.

`events` are the add-on's ledger rows at the exchange's position. They price each challenge of
`spec` by position. `post` reads the exchange's result and the committed data.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def SegmentChecked (c : AddonCall R J B σ) (events : List Ledger.Full.Event) (r : R) (j : J)
    (x : σ) (d : B.Data) (state : Prop) (post : c.Out → B.Data → Prop) : Prop :=
  haveI := c.uniform
  Router.Slots.Checked ((c.exchange j x).protocol r) d state post (ledgerError events c.spec)

end AddonCall

/-- **The inputs that the value passed between stages supplies to an add-on.** For each
position it gives the transcript, the host's draws there, and the add-on's earlier results.
The schedule reads them from `σ` and stores the results back. -/
structure SlotAccess (H : HostObjects) (c : SlotContents H) (s : Shape) (σ : Type) where
  /-- The current transcript. -/
  transcript : σ → H.Transcript s
  /-- The add-on's result before `spartan.outer`. -/
  early : σ → c.Early s
  /-- The add-on's result before `router.slots`. -/
  registered : σ → c.Registered s
  /-- The add-on's result after `router.cycles`. -/
  certified : σ → c.Certified s
  /-- The host's draws at each place where an exchange reads them. -/
  draws : (p : HostPosition) → σ → H.Draws s p
  /-- Store the result before `spartan.outer`. -/
  putEarly : σ → c.Early s × H.Transcript s → σ
  /-- Store the result before `router.slots`. -/
  putRegistered : σ → c.Registered s × H.Transcript s → σ
  /-- Store the result after `router.cycles`. -/
  putCertified : σ → c.Certified s × H.Transcript s → σ
  /-- Store the result before `memory.bytecode`. -/
  putRecorded : σ → c.Recorded s × H.Transcript s → σ

end Schedule

open Interactive Interaction Schedule
open Spec.Full.Epoch1 (Shape)

namespace SlotContents

variable {H : HostObjects} {σ : Type}

/-- **The call of an add-on's exchange at a position.** The slot `c` supplies the exchange, the
access `a` its inputs. The uniform draws come from the spec (`specUniform`), not from an
exchange value, so the wire reads no instance.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def callAt (c : SlotContents H) (s : Shape) (a : SlotAccess H c s σ) :
    ExchangePosition → AddonCall (H.Route s) (H.Instance s) (H.Bundle s) σ
  | .beforeOuter =>
    { spec := c.spec s .beforeOuter, uniform := c.specUniform s _
      Out := c.Early s × H.Transcript s
      exchange := fun i x => c.beforeOuter s i (a.transcript x) (a.draws .beforeOuter x)
      merge := a.putEarly }
  | .beforeSlots =>
    { spec := c.spec s .beforeSlots, uniform := c.specUniform s _
      Out := c.Registered s × H.Transcript s
      exchange := fun i x =>
        c.beforeSlots s i (a.early x) (a.transcript x) (a.draws .beforeSlots x)
      merge := a.putRegistered }
  | .afterCycles =>
    { spec := c.spec s .afterCycles, uniform := c.specUniform s _
      Out := c.Certified s × H.Transcript s
      exchange := fun i x => c.afterCycles s i (a.early x) (a.registered x) (a.transcript x)
        (a.draws .afterCycles x)
      merge := a.putCertified }
  | .beforeBytecode =>
    { spec := c.spec s .beforeBytecode, uniform := c.specUniform s _
      Out := c.Recorded s × H.Transcript s
      exchange := fun i x => c.beforeBytecode s i (a.early x) (a.registered x)
        (a.certified x) (a.transcript x) (a.draws .bytecode x)
      merge := a.putRecorded }

end SlotContents

namespace ExchangePosition

/-- **The add-ons with exchanges at a position, in Rust's order.** Xbigint runs before Xkeccak,
and the GF product before the CL product. M and Zicclsm run in host stages and have none.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`verify_arithmetic_stream`),
`crates/binary-jolt-verifier/src/verifier/outer.rs:43` (`verify_outer_with_products`) -/
def addons : ExchangePosition → List Addon
  | .beforeOuter => [.xbigint, .xkeccak]
  | .beforeSlots => [.xgf128, .zbc]
  | .afterCycles => [.xbigint, .xgf128, .zbc]
  | .beforeBytecode => [.xkeccak, .xgf128, .zbc]

/-- **The stage where the exchanges of a position run**: its first add-on stage. -/
def anchor : ExchangePosition → Stage
  | .beforeOuter => .bigintFront
  | .beforeSlots => .productRegistration
  | .afterCycles => .bigintRecords
  | .beforeBytecode => .keccakRecords

end ExchangePosition

namespace Schedule

variable {R J : Type} {B : OracleBundle} {σ : Type}

namespace Stage

/-- **The stages that the add-ons' exchanges cover.** These are the extension stages other than
the image of a committed program and the advice. -/
def addonOwned : Stage → Bool
  | bigintFront | bigintRegistration | keccakNative | keccakRam | productRegistration
  | bigintRecords | productReads | keccakRecords | productPreparation | keccakFinish => true
  | _ => false

/-- The position whose exchanges run at the stage, if the stage is an anchor. -/
def anchorOf? : Stage → Option ExchangePosition
  | bigintFront => some .beforeOuter
  | productRegistration => some .beforeSlots
  | bigintRecords => some .afterCycles
  | keccakRecords => some .beforeBytecode
  | _ => none

/-- Every anchor names its own position. -/
theorem anchorOf?_anchor (p : ExchangePosition) : p.anchor.anchorOf? = some p := by
  cases p <;> rfl

end Stage

variable (calls : Addon → ExchangePosition → AddonCall R J B σ)

/-- **The exchanges of one position.** Each add-on of the position, in order, runs its call when
it is on in the configuration `cfg`. -/
def positionStep (cfg : Bytecode.Configuration) (p : ExchangePosition) : Step (R × J) B σ :=
  Step.chain (p.addons.map fun a => Step.when (a.enabled cfg) (calls a p).step)

/-- Guarded steps keep only the enabled ones. -/
theorem chain_when_eq_filter (cfg : Bytecode.Configuration) (p : ExchangePosition) :
    ∀ addons : List Addon,
      Step.chain (addons.map fun a => Step.when (a.enabled cfg) (calls a p).step) =
        Step.chain ((addons.filter (·.enabled cfg)).map fun a => (calls a p).step)
  | [] => rfl
  | a :: rest => by
    have ih := chain_when_eq_filter cfg p rest
    rw [List.map_cons, List.filter_cons]
    cases h : a.enabled cfg
    · rw [ite_eq_right (by simp)]
      change (Step.when false (calls a p).step).andThen (Step.chain _) = _
      rw [Step.when_false, Step.pass_andThen, ih]
    · rw [ite_eq_left rfl, List.map_cons]
      change (Step.when true (calls a p).step).andThen (Step.chain _) =
        (calls a p).step.andThen (Step.chain _)
      rw [ih]
      rfl

/-- **A position runs the exchanges of its enabled add-ons, in Rust's order.** -/
theorem positionStep_eq_enabled (cfg : Bytecode.Configuration) (p : ExchangePosition) :
    positionStep calls cfg p =
      Step.chain ((p.addons.filter (·.enabled cfg)).map fun a => (calls a p).step) :=
  chain_when_eq_filter calls cfg p p.addons

/-- **The protocols of the extension stages from the add-ons' calls.** An anchor runs the
exchanges of its position. Another add-on stage is empty. The image and advice stages take
their steps from `other`. -/
def slotExtensions (cfg : Bytecode.Configuration) (other : Extensions (R × J) B σ) :
    Extensions (R × J) B σ := fun st =>
  match st.anchorOf? with
  | some p => positionStep calls cfg p
  | none => if st.addonOwned then Step.pass else other st

/-- **One stage of the body.** An add-on stage runs its slot extension unguarded: the
exchanges carry their own guard, the add-on's switch. Every other stage is guarded as in the
stage table. -/
def addonStage (facts : DerivedFacts) (s : Shape) (host : HostBatches (R × J) B σ)
    (other : Extensions (R × J) B σ) (st : Stage) : Step (R × J) B σ :=
  if st.addonOwned then slotExtensions calls s.configuration other st
  else guardedStep facts s host other st

/-- **The verifier body with the add-ons' exchanges**: every stage but `finish`, in table order.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def addonBody (facts : DerivedFacts) (s : Shape) (host : HostBatches (R × J) B σ)
    (other : Extensions (R × J) B σ) : Step (R × J) B σ :=
  Step.chain (Stage.body.map (addonStage calls facts s host other))

/-- An add-on stage is an extension stage. -/
theorem Stage.isExtension_of_addonOwned {st : Stage} (h : st.addonOwned = true) :
    st.isExtension = true := by
  cases st <;> simp_all [Stage.addonOwned, Stage.isExtension]

/-- **Where the guards agree, the body is the stage-table body.** The premise asks, at each add-on
stage, that the stage table runs it, or that its slot extension is empty. Then the stage
table's guard changes nothing. -/
theorem addonBody_eq_fullStep (facts : DerivedFacts) (s : Shape)
    (host : HostBatches (R × J) B σ) (other : Extensions (R × J) B σ)
    (agree : ∀ st, st.addonOwned = true → st.runs facts s = true ∨
      slotExtensions calls s.configuration other st = Step.pass) :
    addonBody calls facts s host other =
      fullStep facts s host (slotExtensions calls s.configuration other) := by
  unfold addonBody fullStep
  congr 1
  refine List.map_congr_left fun st _ => ?_
  unfold addonStage guardedStep stageStep
  by_cases own : st.addonOwned = true
  · rw [ite_eq_left own, ite_eq_left (Stage.isExtension_of_addonOwned own)]
    rcases agree st own with h | h
    · rw [h]; rfl
    · rw [h, Step.when_pass]
  · have same : slotExtensions calls s.configuration other st = other st := by
      cases st <;> simp_all [slotExtensions, Stage.anchorOf?, Stage.addonOwned]
    rw [ite_eq_right own, same]

end BinaryJoltQed.Piop.Composition.Full.Schedule
