import ArkLib.Interactive.Choreo.Completeness
import ArkLib.Interactive.Choreo.Draw

/-!
# A bounded challenge exchange of one add-on

Most of an add-on's work runs inside the shared batches of the verifier. A few steps run on
their own, between two shared batches. Each such step is a short exchange: the prover sends
values, the verifier draws challenges and checks equations. Examples are the registration of a
binary product before `router.slots` and the record phases before `memory.bytecode`.

A `StageExchange` packages one such exchange. It reads the committed oracles, adds no new
oracle, and hands the committed oracles on to the rest of the verifier. So it has the form that
a stage of the schedule takes. The protocol spec is an index of the type, so the add-on fixes it
before the exchange runs. The prover's private state is `Unit`. A route steers the honest
prover, and the law `public_eq` says that the route changes no public step. An add-on that is
off runs the empty exchange `StageExchange.skip`.

## Main definitions

* `StageExchange`: the uniform draws and the steps of one exchange over a fixed protocol spec.
* `StageExchange.skip`: the empty exchange with a fixed result.
* `StageExchange.Skips`: an exchange is the empty one.
* `StageExchange.Completes`: on given committed data and route, the honest prover always passes
  and its result satisfies a condition.

## Main results

* `StageExchange.skip_completes`: the empty exchange completes exactly when its fixed result
  satisfies the condition.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction Choreo OracleComp

/-- **One exchange of an add-on between two shared batches.** The exchange reads the committed
oracles `O`, runs over the fixed protocol spec `spec`, and returns a value of type `Out` to the
later parts of the same add-on. It ends with the committed oracles `O`, so the rest of the
verifier still reads them.

* `uniform` says that every challenge of `spec` is a uniform draw.
* `protocol r` gives the prover and verifier steps when the honest prover follows the route
  `r`. The prover's private state is `Unit`, as in every stage of the verifier.
* `public_eq` says that the route changes no challenge, check or result. Only the prover's
  messages differ.

The spec is a type index, not a field. Every value at one shape and position therefore has the
same challenge nodes, whatever the earlier draws were. That lets the ledger price the nodes.
`crates/binary-jolt-verifier/src/grinding/phase.rs:13` (`PhaseSite`) -/
structure StageExchange (O : OracleBundle) (R Out : Type) (spec : OracleProtocolSpec) where
  /-- Every challenge of `spec` is a uniform draw. -/
  uniform : Choreo.HasUniformChallenges spec
  /-- The prover and verifier steps on a route. -/
  protocol : R → Choreo .oracle (.base O) O Unit Unit Out spec
  /-- The route changes no public step. -/
  public_eq : ∀ r r', (protocol r).toPublic = (protocol r').toPublic

namespace StageExchange

variable {O : OracleBundle} {R Out : Type}

/-- **The empty exchange** with result `x`. It sends nothing, draws nothing and checks nothing. It
hands the committed oracles on unchanged. A disabled add-on runs it at every place. -/
def skip (x : Out) : StageExchange O R Out OracleProtocolSpec.done where
  uniform := inferInstance
  protocol _ := Choreo.done x (OracleMap.id O)
  public_eq _ _ := rfl

/-- The exchange `e` is the empty one, with some fixed result. The two types agree only when
`spec` is the empty spec, so the statement uses heterogeneous equality. -/
def Skips {spec : OracleProtocolSpec} (e : StageExchange O R Out spec) : Prop :=
  ∃ x : Out, HEq e (skip (O := O) (R := R) x)

theorem skip_skips (x : Out) : (skip x : StageExchange O R Out _).Skips :=
  ⟨x, HEq.rfl⟩

/-- **The exchange is complete on the data `d` and route `r` towards `post`.** Run the honest
prover on the route `r` and the verifier together on `d`. Every run ends with the verifier's
acceptance, and the verifier's result satisfies `post`.

Read `Choreo.PerfectlyComplete` as ArkLib's perfect completeness on the joint run. The input
statement and the prover's state are `Unit`. The condition `post` lets the add-on demand an
honest result. For example, a registered share must equal its true value. -/
def Completes {spec : OracleProtocolSpec} (e : StageExchange O R Out spec) (d : O.Data) (r : R)
    (post : Out → Prop) : Prop :=
  Choreo.PerfectlyComplete (fun (_ : Unit) => e.protocol r) {x | x.1.2 = d} {y | post y.1.1}

/-- **The empty exchange completes exactly when its result satisfies the condition.** It has no
check, so its only output is its fixed result. -/
theorem skip_completes (x : Out) (d : O.Data) (r : R) (post : Out → Prop) :
    (skip x : StageExchange O R Out _).Completes d r post ↔ post x := by
  dsimp only [Completes, skip]
  constructor
  · intro h
    have run := h ((), d) () rfl
    change ∀ obs ∈ support ((Choreo.finish (m := .oracle) (c := .base O)
      (OracleMap.id O) (.pure x)).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ post obs.2.1.1.1 at run
    rw [jointRunAux_finish] at run
    exact (run _ ((mem_support_pure_iff _ _).2 rfl)).2
  · rintro hx ⟨⟨⟩, e⟩ ⟨⟩ - obs hobs
    change obs ∈ support ((Choreo.finish (m := .oracle) (c := .base O)
      (OracleMap.id O) (.pure x)).jointRunAux () e true) at hobs
    rw [jointRunAux_finish, mem_support_pure_iff] at hobs
    subst hobs
    exact ⟨rfl, hx⟩

end StageExchange

end BinaryJoltQed.Piop.Composition.Full
