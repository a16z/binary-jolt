import BinaryJoltQed.Piop.Composition.Full.Instances.Host.EarlyPricing

/-!
# The outer members from the shape

Rust plans `spartan.outer` over hosted members given by their degree lists and output widths
(`outer_plan`, `crates/binary-jolt-verifier/src/verifier/outer.rs:180-206`). The degree lists come
from the sparse geometry and the product records (`outer_groups`, `outer.rs:164-176`), and the
ledger lists the same degree lists (`FullShape.outerMembers`). This file defines the outer
members from those lists, so that their window lengths are the ledger's by construction
(`OuterInputs.Agrees.lengths`).

Each member's output count and deferral flag stay inputs: the shape does not list them. The
window lengths do not read them.

## Main definitions

* `outerMembersOf`: one member per ledger outer member, with its degree list as its window.
* `OuterInputs.ofShape`: the outer inputs with those members.

## Main results

* `outerMembers_degree_pos`: every degree of the ledger's outer members is positive.
* `outerMembersOf_lengths`: the members have the lengths of the ledger's outer members.
* `OuterInputs.ofShape_agrees`: the outer inputs agree with the shape given the prologue's
  agreement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Ledger (sparseDegrees)
open Ledger.Epoch1 (FrontShape coordinates)
open Ledger.Full (FullShape)
open Hosted (MemberShape)

/-- **Every degree of the ledger's outer members is positive**: the sparse members have degrees
2 to 5, the auxiliary members 2 and the product members 3. -/
theorem outerMembers_degree_pos (full : FullShape) :
    ∀ ds ∈ full.outerMembers, ∀ d ∈ ds, 0 < d := by
  intro ds mem d dmem
  simp only [FullShape.outerMembers, List.mem_append, List.mem_map] at mem
  rcases mem with front | ⟨_, _, rfl⟩
  · cases hf : full.front with
    | none => simp [hf] at front
    | some f =>
      simp only [hf, Option.map_some, Option.getD_some, FrontShape.outerMembers,
        List.mem_append, List.mem_flatMap, List.mem_map, Option.mem_toList] at front
      rcases front with ⟨block, -, mem⟩ | ⟨rounds, -, rfl⟩
      · simp only [sparseDegrees, List.mem_append] at mem
        split_ifs at mem <;>
          simp only [List.mem_singleton, List.not_mem_nil, or_false, false_or] at mem <;>
          rcases mem with rfl | rfl <;>
          simp only [List.mem_append, List.mem_replicate] at dmem <;> omega
      · simp only [List.mem_replicate] at dmem
        omega
  · simp only [List.mem_replicate] at dmem
    omega

/-- **The outer members at the shape**: one member per ledger outer member, in order, whose
window has that member's degree list, with the output count `outputs k` and the deferral flag
`defers k` of the member at position `k`.
`crates/binary-jolt-verifier/src/verifier/outer.rs:180-190` (`outer_plan`) -/
def outerMembersOf (full : FullShape) (outputs : ℕ → ℕ) (defers : ℕ → Bool) :
    List MemberShape :=
  List.ofFn fun k : Fin full.outerMembers.length =>
    { windowLength := full.outerMembers[k].length
      degrees := fun r => full.outerMembers[k][r]
      degrees_pos := fun r =>
        outerMembers_degree_pos full _ (List.getElem_mem _) _ (List.getElem_mem _)
      outputCount := outputs k
      defers := defers k }

/-- **The members have the window lengths of the ledger's outer members.** -/
theorem outerMembersOf_lengths (full : FullShape) (outputs : ℕ → ℕ) (defers : ℕ → Bool) :
    full.outerMembers.map List.length =
      (outerMembersOf full outputs defers).map MemberShape.windowLength := by
  apply List.ext_getElem <;> simp [outerMembersOf]

/-- **The outer inputs at the shape**: the prologue's coefficient count `sparseDraws` and the
members `outerMembersOf`. -/
def OuterInputs.ofShape (full : FullShape) (sparseDraws : ℕ) (outputs : ℕ → ℕ)
    (defers : ℕ → Bool) : OuterInputs :=
  ⟨sparseDraws, outerMembersOf full outputs defers⟩

/-- **The outer inputs at the shape agree with it** when the prologue draws nothing exactly
when its nonce row has no coordinate (`OuterInputs.prologue_of_recovered`,
`OuterInputs.prologue_of_joint`). -/
theorem OuterInputs.ofShape_agrees (full : FullShape) (sparseDraws : ℕ) (outputs : ℕ → ℕ)
    (defers : ℕ → Bool)
    (prologue : ∀ front, full.front = some front →
      (sparseDraws = 0 ↔ coordinates front.prologueGroups = 0)) :
    (OuterInputs.ofShape full sparseDraws outputs defers).Agrees full :=
  ⟨prologue, outerMembersOf_lengths full outputs defers⟩

end BinaryJoltQed.Piop.Composition.Full
