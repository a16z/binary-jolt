import BinaryJoltQed.Piop.Composition.Full.Interface.Host.Peel.Later

/-!
# The closing gather's coefficients at the state after registration

With a closing gather the slot batch is read at the state after registration, and its gathered
part there is the registered sum of the gathers (`StateBatch.Gathered`). The closing gather's
own bound (`SlotHandoff.KeyedClosing.coefficients`) says: from a false start, uniform
coefficients make that registered sum hold rarely. Where the registered gathers split in the
order of the transcript (`CycleJoinStage.RegisteredSplit`), the registered sum is the residual
through the binary product plus the later gathers' residuals, and the bound follows from the
closing provider's own draw:

* a closing crossing family: its share is $\lambda e_0 + \ell e_1 + h e_2$ over the errors of its
  three claims, fixed before its coefficients, so the bound is one loss
  (`RegisteredSplit.crossing_coefficients`, from `prEvent_affine_eq_zero_le`);
* a closing product registered after the certified one (Zbc after Xgf128): its record point and
  coefficients peel it off at $m + 1$ losses (`RegisteredSplit.laterProduct_coefficients`, from
  `productPeel_bound`);
* the certified product closing itself, with no later gather: its record point and coefficients
  are the router's $(\sigma, \lambda)$, at $m + 1$ losses
  (`RegisteredSplit.product_coefficients`, from `SlotHandoff.product_coefficients`).

The keyed closing gathers built from these (`KeyedClosing.ofCrossingSplit`,
`KeyedClosing.ofProductSplit`) carry the bound as a proved field, so
`KeyedClosing.step_checkedAt` needs no bound of its own there. The state type is the value type:
the state after registration at coefficients `c` is a value `stateOf v c`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:204-237` (`read_body`, the
registrations), `crates/binary-jolt-verifier/src/bitz/bridge/slots.rs:53-63` (`draw_mix`, the
gathers' sum)

## Main results

* `CycleJoinStage.RegisteredSplit.registeredSum_iff`: the registered sum at a state, split.
* `RegisteredSplit.crossing_coefficients`, `RegisteredSplit.laterProduct_coefficients`,
  `RegisteredSplit.product_coefficients`: the closing gather's bound from the split.
* `SlotHandoff.KeyedClosing.ofCrossingSplit`, `SlotHandoff.KeyedClosing.ofProductSplit`: the
  keyed closing gather with that bound.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive OracleComp
open Verifier.Transcript (F128)
open Piop.Binary (BinaryView DigitPointer)
open Router.Slots.Virtual (Weights RoutedGather RegisteredSum jointValue)
open Schedule.SlotHandoff (productSigma productLambdas)
open scoped ENNReal

namespace Schedule

variable {I : Type} {B : OracleBundle} {σ : Type}

namespace CycleJoinStage

variable {d : CycleJoinStage I B σ} {i : I} {data : B.Data} {encoded : Prop}
  {gathersOf : σ → List (RoutedGather B)}

/-- **The registered sum at a state, split**: under `encoded`, the gathers' joint value is their
registered sum exactly when the residual through the binary product plus the later gathers'
residuals vanishes (`Router.Slots.Virtual.registeredSum_iff`). -/
theorem RegisteredSplit.registeredSum_iff (split : d.RegisteredSplit i data encoded gathersOf)
    (held : encoded) (w : σ) :
    RegisteredSum d.view.logT (gathersOf w) (jointValue (gathersOf w)) data ↔
      d.residualThrough i data w +
        ((split.after w).map fun g => g.residual d.view.logT data).sum = 0 := by
  rw [Router.Slots.Virtual.registeredSum_iff, split.total_eq w held]

/-- **A closing crossing family's bound from the split.** Let `stateOf v c` be the state after
the family's gather draws the coefficients `c` from the value `v`. Suppose the draw leaves the
residual through the binary product as it was (`through_state`), and the later gathers'
residuals at that state are `rest v`, fixed before the draw, plus the family's share
$\sum_k c_k e_k$ over the errors `errors v` of its claims (`after_state`). Then from a false
start, the encoding holding while the residual before the family or some claim is not zero, the
registered sum holds at the state with chance at most one loss.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:187-190` (`gather_lambdas::<3>`) -/
theorem RegisteredSplit.crossing_coefficients (split : d.RegisteredSplit i data encoded gathersOf)
    {n : ℕ} (stateOf : σ → (Fin n → F128) → σ) (rest : σ → F128)
    (errors : σ → Fin n → F128)
    (through_state : ∀ v c, d.residualThrough i data (stateOf v c) = d.residualThrough i data v)
    (after_state : ∀ v c, ((split.after (stateOf v c)).map fun g =>
      g.residual d.view.logT data).sum = rest v + dotProduct c (errors v))
    (v : σ)
    (false_start : ¬ (encoded → d.residualThrough i data v + rest v = 0 ∧ errors v = 0)) :
    Pr{let c ← $ᵗ (Fin n → F128)}[RegisteredSum d.view.logT (gathersOf (stateOf v c))
      (jointValue (gathersOf (stateOf v c))) data] ≤ Ledger.nodeError 1 := by
  obtain ⟨held, false_pair⟩ := not_imp.mp false_start
  refine (prEvent_mono _ _ (fun c => d.residualThrough i data v + rest v +
    dotProduct c (errors v) = 0) fun c sum => ?_).trans (prEvent_affine_eq_zero_le _ _ ?_)
  · rw [split.registeredSum_iff held, through_state, after_state, ← add_assoc] at sum
    exact sum
  · by_contra both
    exact false_pair ⟨not_not.mp (not_or.mp both).1, not_not.mp (not_or.mp both).2⟩

/-- **A closing product registered after the certified one: its bound from the split.** Let
`stateOf v c` be the state after the later product `view` draws its record point and five
coefficients `c` from the value `v`. Suppose the draw leaves the residual through the certified
product as it was (`through_state`), and the later gathers' residuals at that state are
`rest v`, fixed before the draw, plus the later product's gather residual at the drawn record
point and coefficients (`after_state`). Then from a false start, the encoding holding while the
residual before the later product is not zero or its claims fail, the registered sum holds at
the state with chance at most $m + 1$ losses (`productPeel_bound`, with `membership` its record
point's bound, `productMembership`).
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58-61`
(`RegisteredProduct::register`) -/
theorem RegisteredSplit.laterProduct_coefficients
    (split : d.RegisteredSplit i data encoded gathersOf) (view : BinaryView B)
    (stateOf : σ → (Fin (view.logRecords + 5) → F128) → σ) (rest : σ → F128)
    (rhoOf : σ → Fin view.logRecords → F128) (valuesOf : σ → Fin 4 → F128)
    (claims : σ → Prop)
    (through_state : ∀ v c, d.residualThrough i data (stateOf v c) = d.residualThrough i data v)
    (after_state : ∀ v c, ((split.after (stateOf v c)).map fun g =>
      g.residual d.view.logT data).sum = rest v + view.gatherResidual (rhoOf v)
        (productSigma view c) (valuesOf v) (productLambdas view c) data)
    (membership : ∀ v, ¬ claims v → Pr{let sigma ← $ᵗ (Fin view.logRecords → F128)}[
      view.GatherClaims (rhoOf v) sigma (valuesOf v) data] ≤ Ledger.nodeError view.logRecords)
    (v : σ) (false_start : ¬ (encoded → d.residualThrough i data v + rest v = 0 ∧ claims v)) :
    Pr{let c ← $ᵗ (Fin (view.logRecords + 5) → F128)}[RegisteredSum d.view.logT
      (gathersOf (stateOf v c)) (jointValue (gathersOf (stateOf v c))) data] ≤
      Ledger.nodeError (view.logRecords + 1) := by
  obtain ⟨held, false_pair⟩ := not_imp.mp false_start
  refine (prEvent_mono _ _ (fun c => d.residualThrough i data v + rest v +
    view.gatherResidual (rhoOf v) (productSigma view c) (valuesOf v) (productLambdas view c)
      data = 0) fun c sum => ?_).trans
    (productPeel_bound view data _ (rhoOf v) (valuesOf v) (membership v) false_pair)
  rw [split.registeredSum_iff held, through_state, after_state, ← add_assoc] at sum
  exact sum

/-- **The certified product closing the slot inputs: its bound from the split.** With no gather
after the binary product (`none_after`), let `stateOf v c` be the state after the product draws
its record point and five coefficients `c`, which become the router's $(\sigma, \lambda)$
(`sigma_state`, `lambdas_state`) at the same outer output (`outer_state`). Then from a false
start, the encoding holding (`encodes`) and the packed claim holding while the endpoint claim or
the membership relation fails, the registered sum holds at the state with chance at most
$m + 1$ losses (`SlotHandoff.product_coefficients`). The prior term may depend on $\sigma$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58-61`
(`RegisteredProduct::register`) -/
theorem RegisteredSplit.product_coefficients (split : d.RegisteredSplit i data encoded gathersOf)
    (digits : DigitPointer B d.view.logT)
    (encodes : encoded → digits.Encodes data d.view.logRecords (d.view.pointer data))
    (stateOf : σ → (Fin (d.view.logRecords + 5) → F128) → σ)
    (none_after : ∀ v c, split.after (stateOf v c) = [])
    (outer_state : ∀ v c, d.outerOf i (stateOf v c) = d.outerOf i v)
    (sigma_state : ∀ v c, d.sigmaOf i (stateOf v c) = productSigma d.view c)
    (lambdas_state : ∀ v c, d.lambdasOf i (stateOf v c) = productLambdas d.view c) (v : σ)
    (false_start : ¬ (encoded → (d.view.PackedClaim (d.host.endpoint (d.outerOf i v))
      (d.host.values (d.outerOf i v)) data →
        d.view.EndpointClaim (d.host.endpoint (d.outerOf i v)) (d.host.values (d.outerOf i v))
          data ∧ d.view.MembershipHolds data))) :
    Pr{let c ← $ᵗ (Fin (d.view.logRecords + 5) → F128)}[RegisteredSum d.view.logT
      (gathersOf (stateOf v c)) (jointValue (gathersOf (stateOf v c))) data] ≤
      Ledger.nodeError (d.view.logRecords + 1) := by
  obtain ⟨held, false_imp⟩ := not_imp.mp false_start
  obtain ⟨packed, false_pair⟩ := not_imp.mp false_imp
  refine (prEvent_mono _ _ (fun c => d.host.prior (d.outerOf i v) (productSigma d.view c) data +
    d.view.gatherResidual (d.host.endpoint (d.outerOf i v)) (productSigma d.view c)
      (d.host.values (d.outerOf i v)) (productLambdas d.view c) data = 0) fun c sum => ?_).trans
    (SlotHandoff.product_coefficients d.view digits data _ _
      (fun sigma => d.host.prior (d.outerOf i v) sigma data) (encodes held) packed false_pair)
  rw [split.registeredSum_iff held, none_after, List.map_nil, List.sum_nil, add_zero,
    residualThrough, outer_state, sigma_state, lambdas_state] at sum
  exact sum

end CycleJoinStage

namespace SlotHandoff

variable {d : CycleJoinStage I B σ} {i : I} {data : B.Data} {encoded : Prop}
  {gathersOf : σ → List (RoutedGather B)} {lanesOf : σ → Fin 2 → F128}
  {mixOf : σ → Weights} {keyOf : σ → σ} {native : σ → Prop}

/-- **The keyed closing gather of a closing crossing family, with its bound from the split.**
The state after registration is a value; its gathered part is the registered sum of the gathers
there, and the gather's start is "under the encoding, the residual before the family is zero and
its claims are true". The bound is `RegisteredSplit.crossing_coefficients`, at the loss `loss`
of the ledger's phase, one (`price`). -/
def KeyedClosing.ofCrossingSplit (split : d.RegisteredSplit i data encoded gathersOf) {n : ℕ}
    {loss : ℕ} (price : loss = 1) (store : σ → (Fin (n + 2) → F128) × Weights → σ)
    (stateOf : σ → (Fin n → F128) → σ)
    (lanes_store : ∀ v z mix, lanesOf (store v (z, mix)) = gatherLanes z)
    (mix_store : ∀ v z mix, mixOf (store v (z, mix)) = mix)
    (key_store : ∀ v z mix, keyOf (store v (z, mix)) = stateOf v (gatherCoefficients z))
    (native_const : ∀ v c c', native (stateOf v c) → native (stateOf v c'))
    (rest : σ → F128) (errors : σ → Fin n → F128)
    (through_state : ∀ v c, d.residualThrough i data (stateOf v c) = d.residualThrough i data v)
    (after_state : ∀ v c, ((split.after (stateOf v c)).map fun g =>
      g.residual d.view.logT data).sum = rest v + dotProduct c (errors v)) :
    KeyedClosing lanesOf mixOf keyOf n
      (fun t => RegisteredSum d.view.logT (gathersOf t) (jointValue (gathersOf t)) data) native
      (fun v => encoded → d.residualThrough i data v + rest v = 0 ∧ errors v = 0) loss where
  store := store
  stateOf := stateOf
  lanes_store := lanes_store
  mix_store := mix_store
  key_store := key_store
  native_const := native_const
  coefficients v false_start _ := by
    rw [price]
    exact split.crossing_coefficients stateOf rest errors through_state after_state v false_start

/-- **The keyed closing gather of the certified product closing the slot inputs, with its bound
from the split.** The state after registration is a value; its gathered part is the registered
sum of the gathers there, and the gather's start is "under the encoding, the packed claim gives
the endpoint claim and the membership relation". The bound is
`RegisteredSplit.product_coefficients`, at the loss `loss` of the ledger's phase, the record
bits plus one (`price`, `product_phaseLoss`). -/
def KeyedClosing.ofProductSplit (split : d.RegisteredSplit i data encoded gathersOf)
    (digits : DigitPointer B d.view.logT)
    (encodes : encoded → digits.Encodes data d.view.logRecords (d.view.pointer data))
    {loss : ℕ} (price : loss = d.view.logRecords + 1)
    (store : σ → (Fin (d.view.logRecords + 5 + 2) → F128) × Weights → σ)
    (stateOf : σ → (Fin (d.view.logRecords + 5) → F128) → σ)
    (lanes_store : ∀ v z mix, lanesOf (store v (z, mix)) = gatherLanes z)
    (mix_store : ∀ v z mix, mixOf (store v (z, mix)) = mix)
    (key_store : ∀ v z mix, keyOf (store v (z, mix)) = stateOf v (gatherCoefficients z))
    (native_const : ∀ v c c', native (stateOf v c) → native (stateOf v c'))
    (none_after : ∀ v c, split.after (stateOf v c) = [])
    (outer_state : ∀ v c, d.outerOf i (stateOf v c) = d.outerOf i v)
    (sigma_state : ∀ v c, d.sigmaOf i (stateOf v c) = productSigma d.view c)
    (lambdas_state : ∀ v c, d.lambdasOf i (stateOf v c) = productLambdas d.view c) :
    KeyedClosing lanesOf mixOf keyOf (d.view.logRecords + 5)
      (fun t => RegisteredSum d.view.logT (gathersOf t) (jointValue (gathersOf t)) data) native
      (fun v => encoded → (d.view.PackedClaim (d.host.endpoint (d.outerOf i v))
        (d.host.values (d.outerOf i v)) data → d.view.EndpointClaim
          (d.host.endpoint (d.outerOf i v)) (d.host.values (d.outerOf i v)) data ∧
            d.view.MembershipHolds data)) loss where
  store := store
  stateOf := stateOf
  lanes_store := lanes_store
  mix_store := mix_store
  key_store := key_store
  native_const := native_const
  coefficients v false_start _ := by
    rw [price]
    exact split.product_coefficients digits encodes stateOf none_after outer_state sigma_state
      lambdas_state v false_start

end SlotHandoff

end Schedule

end BinaryJoltQed.Piop.Composition.Full
