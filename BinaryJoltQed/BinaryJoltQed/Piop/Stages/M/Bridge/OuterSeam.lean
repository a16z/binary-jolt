import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Facts
import BinaryJoltQed.Piop.Stages.Spartan.LaneCert

/-!
# `spartan.outer` of RV64IM, then the bridge

With reserved M ranks the verifier runs `spartan.outer`, then registers the integer claims and
runs `router.slots` in prefix mode on the outer claims and the registered gathers
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:320-375`, `register_integer`).
Registration passes the outer claims `(ρ₁, r₁, az, bz, cz)` through as its arithmetic claims, and
the bridge's certificate (`M.registerThenCycles_routed_cert`) reads them as true when the sent
values are the lane values of the RV64IM routed witness at `(ρ₁, r₁)` (`M.bridgeTrueValues`).
This file composes the two stages.

`spartan.outer` over a lane witness `Z` (`laneOuterStage`) outputs the claim that the sent values
are `A`, `B′`, `C″` of `Z` at `(ρ₁, r₁)`. At the RV64IM routed witness `M.bridgeLaneWitness`, the
witness routed by the lane route tensor of the RV64IM configuration as Rust builds it
(`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`, lines 461-474), this is
exactly the bridge's arithmetic claim (`M.laneOuter_post_iff_bridgeTrueValues`).

Registration also reads the endpoint values that the integer front claims, the class membership
of the records and the one-hot claim of the committed chunks. `spartan.outer` neither reads nor
changes them, so they pass beside it: `laneOuterBeside` runs the stage on input claims `k` of any
type with a claim `Carry k d` beside, and outputs `k` again. The draw keeps its input
(`drawStage`), and the batch outputs its input beside its own output (`Batch.carry`), so a claim
that holds before the stage holds after it and a false one stays false.

## Main definitions

* `Batch.carry`: a batch read through a map of its input claims that also outputs them.
* `laneOuterDrawBeside`, `laneOuterBatchBeside`, `laneOuterBeside`: the draw of `τ`, the outer
  batch, and `spartan.outer` over a lane witness, each beside carried claims.
* `M.BridgeCarry`, `M.bridgeInput`: the endpoint claims that pass beside `spartan.outer`, and the
  input claims of registration.
* `M.outerThenBridge`: `spartan.outer` over the RV64IM routed witness, then the bridge.

## Main statements

* `laneOuterBeside_cert`, `laneOuterBeside_errBound`: the carried stage is certified with the
  error of `laneOuterStage`.
* `M.laneOuter_post_iff_bridgeTrueValues`: the outer output claim at the RV64IM routed witness
  is the bridge's arithmetic claim.
* `M.outerThenBridge_cert`: the composition is certified.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle} {In In' Out K : Type}

/-! ## Carried claims -/

/-- **A batch read through a map `f` of its input claims, that also outputs them**: the batch `B`
on the input claims `f x`, whose output is `B`'s output beside `x`. The verifier's work is `B`'s;
the input and output claims are `B`'s on `f x` and on the first component. -/
def Batch.carry (B : Batch O In Out) (f : In' → In) : Batch O In' (Out × In') where
  Member := B.Member
  rounds := B.rounds
  window := B.window
  degree := B.degree
  degree_pos := B.degree_pos
  deferred := B.deferred
  Points := B.Points
  SentOut := B.SentOut
  points x := B.points (f x)
  claim x := B.claim (f x)
  term x := B.term (f x)
  makeOutput x pts β sent residual := (B.makeOutput (f x) pts β sent residual, x)
  summand x := B.summand (f x)
  honestSent x := B.honestSent (f x)
  Pre x := B.Pre (f x)
  Post y := B.Post y.1

/-- **A carried batch satisfies the member facts of the batch.** -/
theorem Batch.MemberFacts.carry {B : Batch O In Out} (h : B.MemberFacts) (f : In' → In) :
    (B.carry f).MemberFacts where
  degree_le x := h.degree_le (f x)
  claim_of_pre x := h.claim_of_pre (f x)
  pre_of_claim x := h.pre_of_claim (f x)
  honest_term x := h.honest_term (f x)
  honest_post x := h.honest_post (f x)
  term_of_post x := h.term_of_post (f x)
  residual_of_post x := h.residual_of_post (f x)

variable (t : ℕ) (laneOf : O.Data → Fin 448 → Fin (2 ^ t) → F128) (Carry : K → O.Data → Prop)

/-- **The draw of `τ` beside carried claims**: from a vanishing lane residual and `Carry k d` to
the Sum-check claim at `τ` and `Carry k d`, with error `(6 + t) / |F|`, as `laneOuterDraw`.
`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::draw_outer` (lines 69-86) -/
def laneOuterDrawBeside : Stage O K (WithValue K (Fin (6 + t) → F128)) :=
  drawStage (Fin (6 + t) → F128) (fun k d => LaneResidualVanishes (laneOf d) ∧ Carry k d)
    (fun y d => LaneSumcheckClaim y.value (laneOf d) ∧ Carry y.claims d)
    (((6 + t : ℕ) : ℝ≥0∞) / Fintype.card F128)

/-- **The draw of `τ` beside carried claims is certified**: a vanishing lane residual gives a zero
Sum-check claim at every `τ`, a nonzero one sums to zero at a uniform `τ` with probability at most
`(6 + t) / |F|`, and a false `Carry` stays false. -/
theorem laneOuterDrawBeside_cert : (laneOuterDrawBeside t laneOf Carry).Cert := by
  refine drawStage_cert (fun x d τ h => ⟨?_, h.2⟩) fun x d bad => ?_
  · change twoPartValue _ _ _ = 0
    simp only [twoPartValue,
      show Tables.laneResidual Encoding.theta (laneOf d) = fun _ _ => 0 from funext₂ h.1,
      mul_zero, Finset.sum_const_zero]
  · by_cases carry : Carry x d
    · exact (prEvent_mono _ _ _ fun _ h => h.1).trans
        (prob_laneSumcheckClaim_le (laneOf d) fun h => bad ⟨h, carry⟩)
    · exact (prEvent_mono _ _ (fun _ => False) fun _ h => carry h.2).trans (by simp)

/-- **The outer batch beside carried claims**: `laneOuterBatch` on the drawn `τ`, outputting the
carried claims beside `(ρ₁, r₁, az, bz, cz)`, with `Carry` added to its input and output claims. -/
def laneOuterBatchBeside :
    Stage O (WithValue K (Fin (6 + t) → F128))
      (LaneOuterOutput t × WithValue K (Fin (6 + t) → F128)) :=
  ((laneOuterBatch t laneOf).carry fun y => ⟨⟨⟩, y.value⟩).stage.besideKept
    WithValue.claims (fun y => y.2.claims) Carry

/-- **`spartan.outer` over the lane witness `laneOf`, beside carried claims `Carry`**: the steps
of `laneOuterStage` on input claims `k`, which pass to the output unchanged with the claim
`Carry k d`. -/
def laneOuterBeside : Stage O K (LaneOuterOutput t × WithValue K (Fin (6 + t) → F128)) :=
  (laneOuterDrawBeside t laneOf Carry).seq (laneOuterBatchBeside t laneOf Carry) id

/-- **`spartan.outer` beside carried claims is certified**: from a vanishing lane residual and
a true `Carry k d` every honest run accepts with the true values and `k`; from a residual that
does not vanish an accepting run ends with true values only through a bad challenge, and a false
`Carry k d` stays false. -/
theorem laneOuterBeside_cert : (laneOuterBeside t laneOf Carry).Cert :=
  (laneOuterDrawBeside_cert t laneOf Carry).seq
    ((((laneOuterBatch t laneOf).carry _).stage_cert
      ((laneOuterBatch_memberFacts t laneOf).carry _)).besideKept
        (Batch.stage_keeps _ fun _ _ _ _ _ => rfl) Carry) fun _ _ => Iff.rfl

/-- **The error of `spartan.outer` beside carried claims** is that of `laneOuterStage`,
`(4t + 25) / |F|`. -/
theorem laneOuterBeside_errBound :
    (laneOuterBeside t laneOf Carry).errBound = (laneOuterStage t laneOf).errBound :=
  rfl

namespace M

open Integer.Bridge (BridgeView)

variable (view : BridgeView O) (ctx : Routes.Context)

/-- **The outer output claim at the RV64IM routed witness is the bridge's arithmetic claim**:
`az`, `bz`, `cz` are `A`, `B′`, `C″` of `M.bridgeLaneWitness` at `(ρ₁, r₁)` exactly when they are
`M.bridgeTrueValues` there. -/
theorem laneOuter_post_iff_bridgeTrueValues (y : LaneOuterOutput view.logT) (d : O.Data) :
    (laneOuterStage view.logT (bridgeLaneWitness view ctx)).Post y d ↔
      y.values = bridgeTrueValues view ctx d y.ρ₁ y.r₁ :=
  Iff.rfl

/-- **The claims that pass beside `spartan.outer`**: the endpoint values that the integer front
claims are true, the records are class members, and every chunk of the committed witness is
one-hot. Registration and `router.cycles` read them; `spartan.outer` does not. -/
def BridgeCarry (endpoints : Fin view.registration.endpointCount → F128) (d : O.Data) : Prop :=
  (RegisterView.ofBridge view).EndpointsHold endpoints d ∧
    (RegisterView.ofBridge view).MembershipHolds d ∧
    ChunksOneHot view.admitted.widths (fieldTable (view.trace d))

/-- The input claims of registration from the outer output claims and the carried endpoints: the
endpoint values as claims at the view's own weights (`RegisterView.fixedClaims`), then
`(ρ₁, r₁, az, bz, cz)` as the arithmetic claims. -/
def bridgeInput (y : LaneOuterOutput view.logT ×
    WithValue (Fin view.registration.endpointCount → F128) (Fin (6 + view.logT) → F128)) :
    RegisterInput view.registration.endpointCount (SlotsPrefixInput view.logT Unit) :=
  ⟨(RegisterView.ofBridge view).fixedClaims y.2.claims, ⟨y.1.ρ₁, y.1.r₁, y.1.values, ()⟩⟩

/-- **`spartan.outer` over the RV64IM routed witness, then M registration, prefix `router.slots`
and `router.cycles`**: the outer stage runs beside the front's endpoint values and the data
claims of the bridge (`BridgeCarry`), and registration reads its output claims and the endpoints
(`bridgeInput`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:320-375` (`register_integer`,
after the outer stage) -/
def outerThenBridge :=
  (laneOuterBeside view.logT (bridgeLaneWitness view ctx) (BridgeCarry view)).seq
    (registerThenCycles view ctx (bridgeTrueValues view ctx)) (bridgeInput view)

/-- **The outer output claims and the carried claims are the bridge's input claims**: true outer
values at the RV64IM routed witness are the arithmetic claim of registration at
`M.bridgeTrueValues`, and the carried claims are its endpoint, membership and one-hot claims. -/
theorem laneOuterBeside_post_iff_bridge_pre (y : LaneOuterOutput view.logT ×
    WithValue (Fin view.registration.endpointCount → F128) (Fin (6 + view.logT) → F128))
    (d : O.Data) :
    (laneOuterBeside view.logT (bridgeLaneWitness view ctx) (BridgeCarry view)).Post y d ↔
      (registerThenCycles view ctx (bridgeTrueValues view ctx)).Pre (bridgeInput view y) d :=
  ⟨fun h => ⟨⟨h.2.1, h.2.2.1, h.1⟩, h.2.2.2⟩, fun h => ⟨h.1.2.2, h.1.1, h.1.2.1, h.2⟩⟩

/-- **`spartan.outer` of RV64IM, then the bridge, is certified**, with no premise: the outer
stage over the RV64IM routed witness beside the bridge's carried claims, then M registration,
prefix `router.slots` and `router.cycles` at the lane values of that witness. -/
theorem outerThenBridge_cert (none : ∀ d, NoStraddleRecords view d) :
    (outerThenBridge view ctx).Cert :=
  (laneOuterBeside_cert _ _ _).seq (registerThenCycles_routed_cert view ctx none)
    (laneOuterBeside_post_iff_bridge_pre view ctx)

end M

end BinaryJoltQed.Piop.Stages
