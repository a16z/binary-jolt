import BinaryJoltQed.Piop.ClaimGraph.Node
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction

/-!
# The final cycle reduction as a node of claims

This file states the final cycle reduction (`Reduce.Cycles.reduceCycles`) as one node of the
claim graph and proves its certificate from the stage's existing theorems. The node consumes one
claim, that the reduction's input claims hold of the committed trace table
(`Reduce.Cycles.InputClaimsHold`), and produces one claim, that its output is in the output
language (`Reduce.Cycles.outputLanguage`). It reads the table and hands it on unchanged.

The certificate uses four facts about the stage:
* `Reduce.Cycles.reduceCycles_honest_run`: the honest run accepts with a true output;
* `Reduce.Cycles.reduceCycles_round_by_round_sound`: round-by-round soundness;
* `Reduce.Cycles.reduceCycles_path_error_le`: the errors along a path sum to at most
  `(2 + logT * D) / 2^128`;
* `Composition.Configured.reduceCycles_keeps_data`: every run keeps the table.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`)

## Main definitions

* `Key`, `Value`, `table`: the two claims of the stage and their meaning.
* `node`: the stage as a node.

## Main results

* `cert`: the node's certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.ClaimGraph.Cycles

open Interactive Interaction PFunctor OracleComp FreeM
open Reduce.Cycles
open Router.Slots (Checked)
open Verifier (Admitted)
open Verifier.Transcript (F128)
open scoped ENNReal

/-- The names of the stage's two claims. -/
inductive Key
  /-- The reduction's input record. -/
  | input
  /-- The reduction's output: the column values at the final point and the family endpoint. -/
  | output
  deriving DecidableEq

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted)

/-- The public value of each claim. -/
def Value : Key → Type
  | .input => ConfiguredInput view shape
  | .output => CyclesOutput view shape

/-- The meaning of each claim: the input claims hold of the table, and the output is in the
output language. -/
def table : Table F128 O (Value view shape)
  | .input => .fact fun x d => InputClaimsHold view shape x d
  | .output => .fact fun y d => (y, d) ∈ outputLanguage view shape

/-- **The final cycle reduction.** It consumes the input claim and produces the output claim. -/
def node : Node Unit (Value view shape) O O where
  Out := CyclesOutput view shape
  spec := reduceCyclesProtocolSpec view shape
  script _ pool := reduceCycles view shape (pool Key.input)
  consumes := {Key.input}
  produces := {Key.output}
  assumes := ∅
  output
    | y, .output, _ => y
    | _, .input, h => absurd h (by decide)
  back := OracleMap.id O
  keeps _ pool d tr := Composition.Configured.reduceCycles_keeps_data (pool Key.input) d tr
  compErr := 0
  err := reduceCyclesRoundError view shape
  errBound := (2 + (admitted.logT : ℝ≥0∞) *
    (Verifier.Stages.Reduce.Cycles.degree admitted : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-- The output claim after the node is the output language at the node's output. -/
theorem holds_output (pool : Pool (Value view shape)) (y : (node view shape).Out) (d : O.Data) :
    (table view shape).HoldsOn ((node view shape).next pool y) d {Key.output} ↔
      (y, d) ∈ outputLanguage view shape := by
  have mem : Key.output ∈ (node view shape).produces := Finset.mem_singleton_self _
  rw [Table.holdsOn_singleton, Node.next, Pool.write_of_mem _ _ mem]
  exact Iff.rfl

/-- **The certificate of the final cycle reduction.** -/
theorem cert : (node view shape).Cert (table view shape) (table view shape) where
  agree _ _ _ _ := Iff.rfl
  complete := (node view shape).complete_of_perfect rfl fun _ d pool pre =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, out, keep⟩ :=
        reduceCycles_honest_run (pool Key.input) d' (Table.holdsOn_singleton.1 pre) o ho
      exact ⟨accept, keep, (holds_output view shape _ _ _).2 out⟩) _
  sound _ pool d _ := by
    have sound := reduceCycles_round_by_round_sound view shape
    rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
    refine Checked.of_sound sound (fun h => ?_) fun tr h => ?_
    · change (table view shape).HoldsOn pool d {Key.input}
      rw [Table.holdsOn_singleton]
      exact h
    · exact (holds_output view shape _ _ _).1 h
  bound := reduceCycles_path_error_le view shape

end BinaryJoltQed.Piop.ClaimGraph.Cycles
