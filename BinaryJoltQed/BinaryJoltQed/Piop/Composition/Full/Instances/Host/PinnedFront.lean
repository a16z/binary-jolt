import BinaryJoltQed.Piop.Composition.Full.Instances.Host.EarlyPricing
import BinaryJoltQed.Piop.Composition.Defs.Arithmetic

/-!
# The front's inputs from Rust's pinned arithmetic

Rust pins the BitZ front's wire from the admitted integer layout and the selected plan
(`PinnedArithmetic::from_layout`, `crates/binary-jolt-verifier/src/bitz/prepared.rs:63`), and
`verify_arithmetic_stream` reads the front from that value
(`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`). This file models that
function and defines the front's inputs `FrontInputs` from its output, so that most of
`FrontInputs.Agrees` holds by construction.

The model reads the layout as its integer system. `from_layout` rejects unless the layout has
the plan's bit and slot exponents (`prepared.rs:66-67`). The prime source is the plan's: the
fixed Proth prime at the plan's rank, or the published interval at the plan's rank and column.
The exponent schedule is the plan's, recovered by `Spec.BitzPlan.toExponentSchedule`, which also
checks that the first level has the layout's bits (`prepared.rs:68-72`).

Three checks of `from_layout` have no counterpart here, since `IntegerSystem` does not carry a
shared width or an Xbigint flag: a shared layout is not an Xbigint layout, and the layout's
shared width is the plan's (`prepared.rs:64-65`). The front's wire does not read them.

What stays an input, and why:
* the layout itself, as an integer system: Rust computes it upstream from the live counts
  (`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout`), and the library builds the
  Xbigint class layout's system nowhere;
* its equation count, which `FrontInputs.Agrees` compares with the ledger's
  (`pinnedInputs_agrees`, premises `mEquations` and `bigintEquations`);
* the sampler's work meter, which the wire does not read;
* the shared ticks of the forest and the Keccak GKR, the leaf sources and the split count,
  which the shape does not list, and the pricing of the shared ticks (`priced`).

## Main definitions

* `PinnedArithmetic`, `PinnedArithmetic.fromLayout`: the model of Rust's value and function.
* `PinnedArithmetic.frontInputs`: the front's inputs from the pinned value.
* `pinnedInputs`: the front's inputs at a shape, when `from_layout` accepts.

## Main results

* `PinnedArithmetic.frontInputs_matches`: the inputs from a pinned value at a front's plan match
  that front, given its equation count and the shared tick pricing.
* `pinnedInputs_agrees`: every front input that `from_layout` gives at the shape agrees with it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Ledger.Epoch1 (FrontShape)
open Ledger.Full (FullShape KeccakShape)
open Integer (PrimeSource IntegerSystem ExponentSchedule LeafSources SamplerWork)

/-- **Rust's pinned arithmetic**: the selected plan and the admitted layout, read as its integer
system, with the bit and slot exponents that `from_layout` checks.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic` -/
structure PinnedArithmetic where
  /-- The selected plan. -/
  plan : Spec.BitzPlan
  /-- The admitted layout, as the integer system of the argument modulo $q$. -/
  system : IntegerSystem
  /-- The layout has the plan's bit exponent. -/
  logBits : system.logBits = plan.logBits
  /-- The layout has the plan's slot exponent. -/
  logRecords : system.logRecords = plan.logSlots

namespace PinnedArithmetic

/-- **`PinnedArithmetic::from_layout`**: it accepts the layout and the plan when the layout has
the plan's bit and slot exponents, and rejects with `ProofShape` otherwise.
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PinnedArithmetic::from_layout` -/
def fromLayout (system : IntegerSystem) (plan : Spec.BitzPlan) : Option PinnedArithmetic :=
  if h : system.logBits = plan.logBits ∧ system.logRecords = plan.logSlots then
    some ⟨plan, system, h.1, h.2⟩
  else none

/-- **The prime source of a plan**: the fixed Proth prime at the plan's rank, or the published
interval at the plan's rank and column with the sampler's work meter `work`.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def planSource (plan : Spec.BitzPlan) (work : SamplerWork) : PrimeSource :=
  match plan.prime with
  | .fixed => fixedSource plan.rank
  | .sampled choice => .sampled (idealInterval plan.rank choice) work

variable (a : PinnedArithmetic)

/-- **The front's inputs from the pinned arithmetic**: the plan's prime source, the layout's
integer system and the plan's exponent schedule, with the shared ticks, the leaf sources and the
split count that the shape does not list.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def frontInputs (work : SamplerWork) (shared : ℕ → ℕ → OracleProtocolSpec)
    (sources : LeafSources) (splits : ℕ) : FrontInputs where
  shared := shared
  source := planSource a.plan work
  system := a.system
  sources := sources
  splits := splits
  schedule := a.plan.toExponentSchedule.map (a.logBits ▸ ·)

/-- Moving a schedule along an equation of bit counts and back gives it again. -/
private theorem cast_cast {m n : ℕ} (h : m = n) (h' : n = m) (schedule : ExponentSchedule n) :
    h ▸ (h' ▸ schedule : ExponentSchedule m) = schedule := by
  subst h
  rfl

/-- **The front's inputs from a pinned value at a front's plan match that front**, given the
layout's equation count and the pricing of the shared ticks on the plan's schedule. -/
theorem frontInputs_matches {front : FrontShape} (plan : a.plan = front.plan) {equations : ℕ}
    (count : a.system.equationCount = equations) {keccak : Option KeccakShape}
    (work : SamplerWork) (shared : ℕ → ℕ → OracleProtocolSpec) (sources : LeafSources)
    (splits : ℕ)
    (priced : ∀ schedule, a.plan.toExponentSchedule = some schedule → ∀ shape,
      keccak = some shape → SharedTickPriced schedule shape shared) :
    (a.frontInputs work shared sources splits).Matches front equations keccak := by
  obtain ⟨plan', system, logBits, logRecords⟩ := a
  subst plan
  refine ⟨?_, logRecords, logBits, count, fun schedule some_eq => ?_, fun none_eq => ?_,
    fun schedule some_eq shape keccak_eq => ?_⟩
  · show primeDraws front.plan.prime = sourceDraws (planSource front.plan work)
    unfold planSource
    cases front.plan.prime <;> rfl
  · obtain ⟨recovered, recovered_eq, rfl⟩ := Option.map_eq_some_iff.1 some_eq
    rw [recovered_eq]
    exact congrArg some (cast_cast _ _ _).symm
  · exact Option.map_eq_none_iff.1 none_eq
  · obtain ⟨recovered, recovered_eq, rfl⟩ := Option.map_eq_some_iff.1 some_eq
    exact (sharedTickPriced_cast shared shape logBits.symm recovered).2
      (priced recovered recovered_eq shape keccak_eq)

end PinnedArithmetic

/-- **The front's inputs at the shape**: `from_layout` at the layout `system` and the plan of the
shape's front, read as the front's inputs. None when the shape has no front or `from_layout`
rejects; Rust then runs no front or rejects the proof.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def pinnedInputs (full : FullShape) (system : IntegerSystem) (work : SamplerWork)
    (shared : ℕ → ℕ → OracleProtocolSpec) (sources : LeafSources) (splits : ℕ) :
    Option FrontInputs :=
  (full.front.bind fun front => PinnedArithmetic.fromLayout system front.plan).map
    fun a => a.frontInputs work shared sources splits

/-- **Every front input that `from_layout` gives at the shape agrees with the shape.**

Why each premise is there:
* `mEquations`, `bigintEquations`: the layout has the ledger's equation slots, the M layout's
  without Xbigint and the Xbigint version's with it. The layout is an input of `from_layout`,
  computed upstream (`crates/binary-jolt-verifier/src/bitz/prepared.rs::placed_layout`).
* `priced`: each shared tick of the plan's forest and the Keccak GKR is exactly priced by its
  rows; the shape does not list the shared ticks. -/
theorem pinnedInputs_agrees (full : FullShape) (system : IntegerSystem) (work : SamplerWork)
    (shared : ℕ → ℕ → OracleProtocolSpec) (sources : LeafSources) (splits : ℕ)
    (mEquations : ∀ front, full.xbigint = false → full.front = some front →
      system.equationCount = front.equations)
    (bigintEquations : ∀ arithmetic, full.xbigint = true → full.arithmetic = some arithmetic →
      system.equationCount = arithmetic.equations)
    (priced : ∀ front, full.front = some front → ∀ schedule,
      front.plan.toExponentSchedule = some schedule → ∀ shape, full.keccak = some shape →
        SharedTickPriced schedule shape shared) :
    ∀ inputs ∈ pinnedInputs full system work shared sources splits, inputs.Agrees full := by
  intro inputs mem
  obtain ⟨a, bound, rfl⟩ := Option.map_eq_some_iff.1 mem
  obtain ⟨front, front_eq, accepted⟩ := Option.bind_eq_some_iff.1 bound
  unfold PinnedArithmetic.fromLayout at accepted
  split at accepted
  · cases accepted
    refine ⟨fun front' xbigint front'_eq => ?_, fun arithmetic xbigint arithmetic_eq => ?_⟩
    · rw [front_eq, Option.some_inj] at front'_eq
      subst front'_eq
      exact PinnedArithmetic.frontInputs_matches _ rfl (mEquations _ xbigint front_eq) work shared
        sources splits (priced _ front_eq)
    · have arithmetic_front : full.front = some arithmetic.front := by
        rw [FullShape.front, xbigint, arithmetic_eq]
        rfl
      rw [front_eq, Option.some_inj] at arithmetic_front
      subst arithmetic_front
      exact PinnedArithmetic.frontInputs_matches _ rfl (bigintEquations _ xbigint arithmetic_eq)
        work shared sources splits (priced _ front_eq)
  · cases accepted

end BinaryJoltQed.Piop.Composition.Full
