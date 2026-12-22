import ArkLib.Interactive.Choreo.Composition
import ArkLib.Interactive.Choreo.Draw

/-!
# One stage of the full verifier, written in continuation-passing form

The full verifier runs its stages one after another. Each stage reads the committed oracles,
exchanges messages and challenges with the prover, and then hands over to the rest of the
verifier. This file gives that shape a name, `Step`.

A step does not know what comes after it. It receives the rest of the verifier as an argument,
together with that rest's wire. This is the form that today's verifier uses for its outer batch
(`OuterBind.run` takes the slot exchange as its child). It lets the schedule put a stage in
front of any rest, and it lets a stage stop early on a rejected reply.

A step passes a value of type `σ` to the rest. The schedule uses `σ` for the results that later
stages read, such as registered shares and drawn points.

## Main definitions

* `Rest`: the verifier from some point on, ending with no oracle and no output.
* `Step`: one stage, as a map on wires and a run that calls the rest.
* `Step.pass`: the stage that does nothing.
* `Step.andThen`: two stages in sequence.
* `Step.when`: a stage that runs only when a Boolean condition holds.
* `Step.chain`: a list of stages in sequence.

## Main results

* `Step.when_false`, `Step.when_pass`: a stage that is off, or empty, is the empty stage.
* `Step.chain_eq_pass`: a list of empty stages is the empty stage.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Interaction

/-- **The verifier from some point on.** It reads the committed oracles `B`, runs the moves of
the wire `q`, and ends with no new oracle and no output.

Read it as ArkLib's `Choreo` script in oracle mode. The prover's private state is `Unit`, so
only the public moves matter. -/
abbrev Rest (B : OracleBundle) (q : OracleProtocolSpec) : Type 1 :=
  Choreo .oracle (.base B) .empty Unit Unit Unit q

/-- **One stage of the verifier, waiting for the rest.** The stage serves every instance of
type `I` over the committed oracles `B`. It passes a value of type `σ` to the rest.

* `wire q` is the wire of the stage followed by a rest with wire `q`. It does not read the
  instance, so the public wire is the same for every instance of a shape.
* `uniform` says that the stage draws every challenge uniformly.
* `run i x q k` runs the stage at the instance `i` with incoming value `x`. On each accepting
  branch it calls the rest `k` with the outgoing value. A branch that stops early need not
  call `k`.

`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
structure Step (I : Type) (B : OracleBundle) (σ : Type) where
  /-- The wire of the stage followed by a rest with wire `q`. -/
  wire : OracleProtocolSpec → OracleProtocolSpec
  /-- The stage draws every challenge uniformly, whenever the rest does. -/
  uniform : ∀ q, Choreo.HasUniformChallenges q → Choreo.HasUniformChallenges (wire q)
  /-- The stage at an instance, given the incoming value and the rest. -/
  run : I → σ → ∀ q, (σ → Rest B q) → Rest B (wire q)

namespace Step

variable {I : Type} {B : OracleBundle} {σ : Type}

/-- **The empty stage.** It adds no move and hands its incoming value to the rest. A stage
whose condition fails runs as this stage. -/
def pass : Step I B σ where
  wire q := q
  uniform _ h := h
  run _ x _ k := k x

/-- **Two stages in sequence.** The stage `a` runs first. Its rest is the stage `b`, followed
by the rest of the verifier. -/
def andThen (a b : Step I B σ) : Step I B σ where
  wire q := a.wire (b.wire q)
  uniform q h := a.uniform _ (b.uniform q h)
  run i x q k := a.run i x (b.wire q) fun y => b.run i y q k

/-- **A stage that runs only when the condition `b` holds.** When `b` is false the stage is
the empty stage, so it adds no move.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
def when : Bool → Step I B σ → Step I B σ
  | true, a => a
  | false, _ => pass

/-- **A list of stages in sequence**, the head first. The empty list is the empty stage. -/
def chain (steps : List (Step I B σ)) : Step I B σ :=
  steps.foldr andThen pass

/-- A stage whose condition fails is the empty stage. -/
theorem when_false (a : Step I B σ) : when false a = pass :=
  rfl

/-- The empty stage stays empty under any condition. -/
theorem when_pass (b : Bool) : when b (pass : Step I B σ) = pass := by
  cases b <;> rfl

/-- The empty stage followed by a stage is that stage. -/
theorem pass_andThen (a : Step I B σ) : pass.andThen a = a :=
  rfl

/-- **A list of empty stages is the empty stage.** -/
theorem chain_eq_pass (steps : List (Step I B σ)) (empty : ∀ a ∈ steps, a = pass) :
    chain steps = pass := by
  induction steps with
  | nil => rfl
  | cons a rest ih =>
    rw [chain, List.foldr_cons, ← chain,
      ih fun b mem => empty b (List.mem_cons_of_mem a mem), empty a List.mem_cons_self]
    rfl

/-- **Sequencing two lists is the list of both.** -/
theorem chain_append (xs ys : List (Step I B σ)) :
    chain (xs ++ ys) = (chain xs).andThen (chain ys) := by
  induction xs with
  | nil => rfl
  | cons a rest ih =>
    rw [List.cons_append, chain, List.foldr_cons, ← chain, ih]
    rfl

end Step

end BinaryJoltQed.Piop.Composition.Full.Schedule
