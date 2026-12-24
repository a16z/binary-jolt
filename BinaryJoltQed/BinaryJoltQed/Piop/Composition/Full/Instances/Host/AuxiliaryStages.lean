import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Outer
import BinaryJoltQed.Piop.Composition.Full.Proofs.PostFront
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Tables
import BinaryJoltQed.Piop.Integer.Proofs.Bigint.OnHost
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse
import BinaryJoltQed.Piop.Openings.Defs.Protocol

/-!
# The two stages after the BitZ front that read the auxiliary payload

The BitZ front commits the auxiliary payload after its prime and bit query
(`crates/binary-jolt-verifier/src/bitz/front.rs:389`). Two later stages read it.

* The auxiliary member of `spartan.outer` reduces the front's auxiliary claims
  $v_c = \sum_s W_c(s) A(s)$ to one point $q$ of the payload $A$: its summand is
  $W(s) A(s)$ with $W = \sum_c \gamma_c W_c$, and its outputs are the 128 partials
  $P_b = \sum_z \mathrm{eq}(q_{\ge 7}, z) A(b + 128 z)$
  (`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:1-10`). Its verifier terminal reads
  only the point and the reported partials. The payload enters the honest summand and outputs,
  and the member's claim, which holds when the front's auxiliary claims do.
* `auxiliary.opening` checks every reported partial against the payload, through the slot map
  `payloadSlot` (`crates/binary-jolt-verifier/src/verifier/openings.rs:116-138`).

Both run on the host's committed oracles `B` joined with a payload of $2^n$ bits,
`B.sum (payloadBundle n)`, which is `PostFront B s` when the shape's payload has dimension `n`
(`postFront_eq`).

## Main definitions

* `payloadValue`: the payload's bits as field values, zero past its end.
* `auxiliaryMemberShape`, `auxiliaryHostedMember`: the auxiliary member of `spartan.outer`.
* `AuxiliaryClaimsHold`: the front's auxiliary claims hold on the payload.
* `auxiliaryOpeningScript`, `auxiliaryOpeningScripts`: the stage `auxiliary.opening`.

## Main statements

* `postFront_eq`: the post-front oracles of a shape with a payload of dimension `n`.
* `auxiliaryMember_claim`: the member's claim holds when the auxiliary claims do.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction Hosted
open Ledger.Full (FullShape)
open Spec.Full.Epoch1 (Shape PostFront payloadBundle payloadSlot)
open Integer.Records (AuxiliaryShape auxiliaryMember auxiliaryPartialBits MemberClaimHolds)
open Integer.Bridge (tableExtension boundedPolynomial degreeOf_boundedPolynomial_le)
open Verifier.Transcript (F128)
open Schedule

/-- **The post-front oracles of a shape whose payload has dimension `n`** are the host's
oracles joined with a payload of $2^n$ bits. -/
theorem postFront_eq (B : OracleBundle) {s : Shape} {n : ℕ} (h : s.auxiliaryLog = some n) :
    PostFront B s = B.sum (payloadBundle n) := by
  unfold PostFront Shape.auxBundle
  rw [h]
  rfl

/-- **The payload's bits as field values**, zero past its end: the table $A$ that the auxiliary
claims and member read. -/
def payloadValue {n : ℕ} (payload : Fin (2 ^ n) → Bool) (index : ℕ) : F128 :=
  if h : index < 2 ^ n then Integer.bitValue (payload ⟨index, h⟩) else 0

/-- **The auxiliary member's window and outputs**: one round of degree two per payload variable,
and the 128 partials as its output claims.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:1-10` -/
def auxiliaryMemberShape (rounds : ℕ) : MemberShape where
  windowLength := rounds
  degrees := fun _ => 2
  degrees_pos := fun _ => by decide
  outputCount := 2 ^ auxiliaryPartialBits
  defers := false

/-- **The auxiliary member of `spartan.outer`**, on the host's oracles `B` beside a payload of
$2^n$ bits, at the auxiliary claims `aux`, the batching coefficients `gamma` and the claimed
values `values`.

* The summand is $W(X) \cdot \tilde A(X)$ with $W = \sum_c \gamma_c \tilde W_c$, the multilinear
  extensions of the claim weights and of the payload: it reads the payload.
* The honest outputs at the member's point $q$ are the 128 partials of the payload.
* The terminal reads only the point and the reported partials:
  $W(q) \sum_b \mathrm{eq}(q_{< 7}, b) P_b$.

`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:142-162` (`AuxHost::terminal`),
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:190` (`AuxDraw::terminal_in`) -/
def auxiliaryHostedMember (B : OracleBundle) (n : ℕ) (aux : AuxiliaryShape)
    (gamma values : Fin aux.claimCount → F128) :
    HostedMember (B.sum (payloadBundle n)) (auxiliaryMemberShape aux.variableCount) where
  summand data := boundedPolynomial 2
    ((∑ c, MvPolynomial.C (gamma c) * tableExtension fun s => aux.weight c s.val) *
      tableExtension fun s => payloadValue data.2 s.val)
  degreeOf_summand_le _ round := degreeOf_boundedPolynomial_le 2 _ round
  outputs data point := (auxiliaryMember aux (payloadValue data.2) gamma values).endpoints point
  expectedFinalClaim view :=
    (auxiliaryMember aux (fun _ => 0) gamma values).terminal view.windowPoint view.ownOutputs

/-- **The front's auxiliary claims hold on the payload**: every claimed value is
$v_c = \sum_s W_c(s) A(s)$ over the member's variables. This is the claim that the auxiliary
member's soundness carries to its point.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:4-5` -/
def AuxiliaryClaimsHold {n : ℕ} (aux : AuxiliaryShape) (values : Fin aux.claimCount → F128)
    (payload : Fin (2 ^ n) → Bool) : Prop :=
  ∀ c, values c =
    ∑ s ∈ Finset.range (2 ^ aux.variableCount), aux.weight c s * payloadValue payload s

/-- **The auxiliary member's claim holds when the auxiliary claims do**: the summand $W A$ on
the payload sums over the cube to $\sum_c \gamma_c v_c$, for every $\gamma$. -/
theorem auxiliaryMember_claim {n : ℕ} {aux : AuxiliaryShape}
    {values : Fin aux.claimCount → F128}
    {payload : Fin (2 ^ n) → Bool} (holds : AuxiliaryClaimsHold aux values payload)
    (gamma : Fin aux.claimCount → F128) :
    MemberClaimHolds (auxiliaryMember aux (payloadValue payload) gamma values) :=
  Integer.Records.auxiliaryMember_claimHolds aux _ values holds gamma

/-- **The script of `auxiliary.opening`** for a payload of $2^n$ bits, $7 \le n$: the opening
`Openings.auxiliaryOpening` on the auxiliary slot, read from the payload through
`payloadSlot`, keeping the post-front oracles. It queries the payload at the 128 points of the
claim's high point and checks each against its reported partial.
`crates/binary-jolt-verifier/src/verifier/openings.rs:116-138` -/
def auxiliaryOpeningScript (B : OracleBundle) (n : ℕ) (le : 7 ≤ n)
    (claim : Openings.AuxiliaryClaim (n - 7)) :
    Choreo .oracle (.base (B.sum (payloadBundle n))) (B.sum (payloadBundle n)) Unit Unit Unit
      OracleProtocolSpec.done :=
  Integer.onHost ((payloadSlot n le).comp (OracleMap.snd B (payloadBundle n)))
    (Openings.auxiliaryOpening (n - 7) claim)

variable {I σ : Type}

/-- **The stage `auxiliary.opening` at its segment**: its rows draw nothing in the protocol
(their WHIR draws have no node), and the script is `auxiliaryOpeningScript` at the pending claim
that `pending` reads from the instance and the carried value, which it keeps. -/
def auxiliaryOpeningScripts (full : FullShape) {admitted : Verifier.Admitted} {O : OracleBundle}
    (view : Reduce.Cycles.TableView admitted O) {s : Shape} (w : StageWires s)
    (B : OracleBundle) (n : ℕ) (le : 7 ≤ n)
    (pending : I → σ → Openings.AuxiliaryClaim (n - 7)) :
    SegmentScripts I (B.sum (payloadBundle n)) σ (stageSegments full view w .auxiliaryOpening) :=
  ({ Out := Unit
     uniform := Choreo.HasUniformChallenges.done
     script := fun i x => auxiliaryOpeningScript B n le (pending i x)
     merge := fun x _ => x }, PUnit.unit)

end BinaryJoltQed.Piop.Composition.Full
