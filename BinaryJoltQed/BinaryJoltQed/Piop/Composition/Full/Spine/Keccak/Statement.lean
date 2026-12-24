import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Native
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakNative
import BinaryJoltQed.Piop.Keccak.Proofs.InstanceSplit

/-!
# The routing and the statement of the native Keccak chain, certified at their ledger rows

The native Keccak chain starts with two draws around one message
(`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:121-130`, `Routing::verify_stream`).
The verifier draws the low instance coordinates (`Routing::joint`,
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:490`). The prover sends each partition's
output lanes and flags, and the verifier draws the partition coordinate
(`Routing::read_statement`, `crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:132`;
`Routing::native_statement`, `crates/binary-jolt-verifier/src/stages/link/keccak.rs:170`). The
GKR then starts from the native statement at the instance point `(low, top)`.

The certificate starts from "the viewed tables are a correct Keccak trace" (`ChainHolds`). If they
are not, the native statement is false whatever outputs the prover sends, except after a bad
`low` (a share $L/q$, `lowAgrees_prob`) or a bad `top` (a share $T/q$,
`holds_prob_of_not_lowAgrees`). The ledger charges the low draw $2L/q$ and the top draw $2T/q$
(`GroupKind.doublePoint`: the point also enters a second error event), so the bounds fit the rows.

## Main definitions

* `routingStep`, `statementStep`: the low draw, then the outputs and the top draw.

## Main statements

* `routingStep_checked`: the low draw is certified at the routing row.
* `statementStep_checked`: the outputs and the top draw are certified at the statement rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive Interaction
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open Piop.Keccak (Params ChainHolds LowAgrees keccakTables uniformProb lowAgrees_prob
  holds_prob_of_not_lowAgrees prob_uniform uniformProb_mono)
open Piop.Keccak.Link (NativeOutputs gkrShape nativeStatement low_add_top)
open Ledger.Full (KeccakShape)
open scoped ENNReal

variable {O : OracleBundle} (keccak : KeccakShape)

/-- **The low draw.** The verifier draws the low instance coordinates and outputs them.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:490` (`Routing::joint`) -/
def routingStep :
    Choreo .oracle (.base O) O Unit Unit (Fin keccak.low → F128)
      (keccakRoutingProtocolSpec keccak) :=
  .challenge _ fun low => Choreo.done low (OracleMap.id O)

/-- **The outputs and the top draw.** The prover sends the partitions' outputs (`honestOutputs`
gives the honest ones), and the verifier draws the partition coordinate.
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:132` (`Routing::read_statement`) -/
def statementStep (low : Fin keccak.low → F128)
    (honestOutputs : (Fin keccak.low → F128) → O.Data → NativeOutputs keccak) :
    Choreo .oracle (.base O) O Unit Unit (NativeOutputs keccak × (Fin keccak.top.toNat → F128))
      (keccakStatementProtocolSpec keccak) :=
  Choreo.sendDet (NativeOutputs keccak) (fun _ d => ⟨honestOutputs low d, ()⟩) fun outputs =>
    .challenge _ fun top => Choreo.done (outputs, top) (OracleMap.id O)

/-- The low draw has at least one coordinate: the instance exponent is at least nine and the
partition coordinate takes at most one. -/
theorem low_pos : 0 < keccak.low := by
  have sum := low_add_top keccak
  have nine := Piop.Keccak.Link.nine_le_instanceLog keccak
  have one : keccak.top.toNat ≤ 1 := by cases keccak.top <;> decide
  omega

/-- **The routing row charges $2L/q$**: one phase of a double point of $L$ coordinates.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem routingEvents_rootError :
    ledgerError keccak.routingEvents (keccakRoutingProtocolSpec keccak) ⟨.inl ⟨⟩, rfl⟩ =
      ((2 * keccak.low : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have wide : ¬ Subsingleton (Fin keccak.low → F128) := fun h =>
    zero_ne_one (congrFun (h.elim (fun _ => 0) fun _ => 1) ⟨0, low_pos keccak⟩)
  rw [ledgerError, ite_eq_right (by exact wide)]
  change ((ledgerNodes keccak.routingEvents)[0]?.map (·.charge.error)).getD ⊤ = _
  obtain ⟨m, hm⟩ : ∃ m, keccak.low = m + 1 := ⟨keccak.low - 1, by have := low_pos keccak; omega⟩
  simp only [ledgerNodes, KeccakShape.routingEvents, hm]
  rfl

/-- **The statement row charges the top draw at least $T/q$.** With two partitions the row is a
double point of one coordinate, $2/q$. With one partition the draw has no coordinate and no row.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem statement_topError_le (outputs : NativeOutputs keccak) :
    (keccak.top.toNat : ℝ≥0∞) / Fintype.card F128 ≤
      errChild oracleRoles
        (ledgerError keccak.statementEvents (keccakStatementProtocolSpec keccak)) outputs
        ⟨.inl ⟨⟩, rfl⟩ := by
  rcases Bool.eq_false_or_eq_true keccak.top with htop | htop
  · have wide : ¬ Subsingleton (Fin keccak.top.toNat → F128) := by
      rw [htop]
      exact fun h => zero_ne_one (congrFun (h.elim (fun _ => 0) fun _ => 1) ⟨0, by decide⟩)
    simp only [errChild, ledgerError]
    rw [ite_eq_right (by exact wide)]
    change _ ≤ ((ledgerNodes keccak.statementEvents)[drawWidth oracleRoles
      (OraclePos.message (NativeOutputs keccak)) + 0]?.map (·.charge.error)).getD ⊤
    have one : (keccak.top.toNat : ℝ≥0∞) = ((1 : ℕ) : ℝ≥0∞) := by rw [htop]; rfl
    have row : ((ledgerNodes keccak.statementEvents)[0]?.map (·.charge.error)).getD ⊤ =
        ((2 * 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
      simp only [ledgerNodes, KeccakShape.statementEvents, htop, ite_true]
      rfl
    rw [drawWidth_message, Nat.add_zero, row, one]
    gcongr
    norm_num
  · have zero : (keccak.top.toNat : ℝ≥0∞) = 0 := by rw [htop]; rfl
    rw [zero, ENNReal.zero_div]
    exact zero_le

/-- **The state after the low draw**: the viewed tables are a correct Keccak trace, or every
pair of lane tables that the output claim compares has equal partial evaluations at `low`. -/
def AfterLow (params : Params F128) (view : OracleMap O (keccakTables (gkrShape keccak) F128))
    (low : Fin keccak.low → F128) (d : O.Data) : Prop :=
  ChainHolds (gkrShape keccak) (view.f d).start (view.f d).outputs ∨
    LowAgrees params.wordBasis (gkrShape keccak) (view.f d).start (view.f d).outputs
      keccak.top.toNat low

/-- **The low draw is certified at the routing row.** If the tables viewed from `d` are not a
correct Keccak trace, the low draw keeps every compared pair's partial evaluations equal for at
most a share $L/q$ of draws, within the row's $2L/q$. Distinct words must have distinct packed
values (`Params.WordsInjective`).
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:490` (`Routing::joint`) -/
theorem routingStep_checked (params : Params F128) (hwords : params.WordsInjective)
    (view : OracleMap O (keccakTables (gkrShape keccak) F128)) (d : O.Data) :
    Checked (routingStep (O := O) keccak) d
      (ChainHolds (gkrShape keccak) (view.f d).start (view.f d).outputs)
      (fun low d' => AfterLow keccak params view low d')
      (ledgerError keccak.routingEvents (keccakRoutingProtocolSpec keccak)) := by
  refine Checked.draw (fun low => AfterLow keccak params view low d) (fun broken => ?_)
    fun low => ?_
  · rw [prob_uniform, routingEvents_rootError]
    refine le_trans (uniformProb_mono fun _ h => h.resolve_left broken) ?_
    refine le_trans (lowAgrees_prob params hwords _ broken (low_add_top keccak)) ?_
    gcongr
    omega
  · by_cases h : AfterLow keccak params view low d
    · exact Checked.of_holds h
    · exact Checked.impossible fun _ post => h post

/-- **The outputs and the top draw are certified at the statement rows.** After a low draw that
left some compared pair's partial evaluations different, the native statement at `(low, top)`
is true on the viewed tables for at most a share $T/q$ of top draws, whatever outputs the prover
sent.
`crates/binary-jolt-verifier/src/stages/link/keccak/stream.rs:132` (`Routing::read_statement`),
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:170` (`Routing::native_statement`) -/
theorem statementStep_checked (params : Params F128)
    (view : OracleMap O (keccakTables (gkrShape keccak) F128)) (low : Fin keccak.low → F128)
    (honestOutputs : (Fin keccak.low → F128) → O.Data → NativeOutputs keccak) (d : O.Data) :
    Checked (statementStep keccak low honestOutputs) d (AfterLow keccak params view low d)
      (fun r d' => (nativeStatement keccak low r.2 r.1).Holds params (view.f d').start
        (view.f d').outputs)
      (ledgerError keccak.statementEvents (keccakStatementProtocolSpec keccak)) := by
  refine Checked.message fun outputs => ?_
  refine Checked.draw (fun top => (nativeStatement keccak low top outputs).Holds params
    (view.f d).start (view.f d).outputs) (fun broken => ?_) fun top => ?_
  · rw [prob_uniform]
    exact le_trans (holds_prob_of_not_lowAgrees params _ (low_add_top keccak)
      (fun agree => broken (.inr agree)) fun top => Piop.Keccak.Link.jointLanes top outputs)
      (statement_topError_le keccak outputs)
  · by_cases h : (nativeStatement keccak low top outputs).Holds params (view.f d).start
        (view.f d).outputs
    · exact Checked.of_holds h
    · exact Checked.impossible fun _ post => h post

end BinaryJoltQed.Piop.Composition.Full.Spine
