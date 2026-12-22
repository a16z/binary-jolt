import BinaryJoltQed.Piop.Binary.Proofs.Ledger
import BinaryJoltQed.Piop.Ledger.Defs.Full.Schedule

/-!
# The binary draws in the full-configuration ledger

The full-configuration ledger keeps every epoch-1 entry as `Event.base`. Its slot stage draws
each binary product's gather phase, and its bytecode batch draws each product's record phase.
This file finds the two nodes of each product in the full ledger and reads off their prices.

* The gather phase of each product has a node priced at $m + 1$, closing or not
  (`binaryGather_mem_nodes`). It covers the membership point's $m/q$ and the gather
  coefficients' $1/q$.
* The record phase of each product has a node priced at least $m + 1$
  (`binaryRecords_mem_nodes`). It covers the record draw's $(m + 1)/q$.

The mirror certificate's error $2 \log T / q$ (`certificateError`) is a bad event over the
cycle point $r_3$. The cycle join draws $r_3$ in its rounds, and the full ledger prices each round
of that batch at its degree. The five binary draws do not charge it. The failing digit is fixed
before $r_3$ is drawn, so its residual has degree at most two in each round's coordinate
(`exists_certificateResidual`). The join carries it at its own round error
(`configured_certifies_pointer`), so no ledger row is added.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58` (`RegisteredProduct::register`)
-/

namespace BinaryJoltQed.Piop.Binary

open Ledger (phaseLoss group GroupKind)
open Ledger.Full (FullShape Node lift)

/-- **A point group and a nonempty linear group under one relation cost $m + 1$**: the
point's $m$ plus 1 for the linear coefficients. The size of the linear group does not matter. -/
theorem point_linear_phaseLoss (logRecords count : ℕ) :
    phaseLoss (group (.point logRecords) 0 ++ group (.linear (count + 1)) 0) = logRecords + 1 := by
  cases logRecords <;>
    simp [phaseLoss, group, GroupKind.len, GroupKind.loss, Ledger.relationBit, add_comm]

/-- An epoch-1 draw is in the ledger as one node per nonempty part. If its first part draws a
field element, that part is node 0, priced at its `phaseLoss`. -/
theorem squeeze_head_node {site : Ledger.Epoch1.Site} {guard : Ledger.Epoch1.Guard}
    (hPriced : guard.priced = true) {head : List Ledger.ChallengeGroup}
    {rest : List (List Ledger.ChallengeGroup)} (hHead : Ledger.Epoch1.coordinates head ≠ 0) :
    Node.ofBase ⟨.draw site 0, .binary (phaseLoss head)⟩ ∈
      (Ledger.Full.Event.base (.squeeze ⟨site, .binary, guard, head :: rest, []⟩)).nodes := by
  simp [Ledger.Full.Event.nodes, Ledger.Epoch1.Event.nodes, Ledger.Epoch1.Squeeze.nodes, hPriced,
    hHead, Ledger.Epoch1.Field.price]

/-- An epoch-1 draw whose first part draws a field element is one squeeze entry. -/
theorem mem_draw {site : Ledger.Epoch1.Site} {guard : Ledger.Epoch1.Guard}
    {head : List Ledger.ChallengeGroup} {rest : List (List Ledger.ChallengeGroup)}
    (hHead : Ledger.Epoch1.coordinates head ≠ 0) :
    Ledger.Epoch1.Event.squeeze ⟨site, .binary, guard, head :: rest, []⟩ ∈
      Ledger.Epoch1.draw site guard (head :: rest) := by
  have hAll : Ledger.Epoch1.coordinates (head :: rest).flatten ≠ 0 := by
    unfold Ledger.Epoch1.coordinates at hHead ⊢
    rw [List.flatten_cons, List.map_append, List.sum_append]
    omega
  unfold Ledger.Epoch1.draw Ledger.Epoch1.fieldDraw
  simp only [hAll, ↓reduceIte, List.mem_singleton]

/-- **Each binary product's gather phase is a node of the full ledger priced at $m + 1$.** The
ledger charges $(m + 1)/q$, which covers the membership point and the gather coefficients. Read
`(product, dims) ∈ full.base.products` as: the configuration enables this product, with record
dimension `dims.recordBits`. The closing gather adds a second node for its slot draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58` (`RegisteredProduct::register`)
-/
theorem binaryGather_mem_nodes (full : FullShape) {product : Ledger.Epoch1.Product}
    {dims : Ledger.Epoch1.ProductShape} (hMem : (product, dims) ∈ full.base.products) :
    Node.ofBase ⟨.draw (.binaryGather product) 0, .binary (dims.recordBits + 1)⟩ ∈ full.nodes := by
  obtain ⟨count, rest, hParts⟩ : ∃ count rest,
      Ledger.Epoch1.gatherParts (group (.point dims.recordBits) 0) 5
          (full.base.finalProduct = some product) =
        (group (.point dims.recordBits) 0 ++ group (.linear (count + 1)) 0) :: rest := by
    unfold Ledger.Epoch1.gatherParts
    split
    · exact ⟨6, _, rfl⟩
    · exact ⟨4, _, rfl⟩
  have hHead : Ledger.Epoch1.coordinates
      (group (.point dims.recordBits) 0 ++ group (.linear (count + 1)) 0) ≠ 0 := by
    simp [Ledger.Epoch1.coordinates, group, GroupKind.len]
  have hDraw := mem_draw (site := .binaryGather product) (guard := .phase 2) (rest := rest) hHead
  rw [← hParts] at hDraw
  have hNode := squeeze_head_node (site := .binaryGather product) (guard := .phase 2) rfl
    (rest := rest) hHead
  rw [point_linear_phaseLoss, ← hParts] at hNode
  refine List.mem_flatMap.mpr ⟨_, ?_, hNode⟩
  have hSlot : Ledger.Full.Event.base (.squeeze ⟨.binaryGather product, .binary, .phase 2,
      Ledger.Epoch1.gatherParts (group (.point dims.recordBits) 0) 5
        (full.base.finalProduct = some product), []⟩) ∈ full.slotEvents := by
    unfold FullShape.slotEvents
    apply List.mem_map_of_mem
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_right
    exact List.mem_flatMap_of_mem hMem hDraw
  simp only [FullShape.schedule, List.mem_append, hSlot, true_or, or_true]

/-- **Each binary product's record phase is a node of the full ledger priced at least $m + 1$.**
The record draw's Lean bound is $(m + 1)/q$ (`RecordReduction.reduce_round_by_round_sound`).
With mirror draws the ledger charges $m + 2$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:139` (`RegisteredProduct::prepare`)
-/
theorem binaryRecords_mem_nodes (full : FullShape) {product : Ledger.Epoch1.Product}
    {dims : Ledger.Epoch1.ProductShape} (hMem : (product, dims) ∈ full.base.products) :
    ∃ loss, dims.recordBits + 1 ≤ loss ∧
      Node.ofBase ⟨.draw (.binaryRecords product) 0, .binary loss⟩ ∈ full.nodes := by
  have hCoefficients : 0 < product.recordCoefficients := by cases product <;> decide
  have hHead : Ledger.Epoch1.coordinates (full.base.recordGroups product dims) ≠ 0 := by
    obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_lt hCoefficients
    simp [Ledger.Epoch1.ReplayShape.recordGroups, Ledger.Epoch1.coordinates, group,
      GroupKind.len, hk]
  refine ⟨phaseLoss (full.base.recordGroups product dims),
    binaryRecords_le_phaseLoss _ _ _ hCoefficients, ?_⟩
  have hDraw := mem_draw (site := .binaryRecords product) (guard := .phase 1) (rest := []) hHead
  have hNode := squeeze_head_node (site := .binaryRecords product) (guard := .phase 1) rfl
    (rest := []) hHead
  refine List.mem_flatMap.mpr ⟨_, ?_, hNode⟩
  have hBytecode : Ledger.Full.Event.base (.squeeze ⟨.binaryRecords product, .binary, .phase 1,
      [full.base.recordGroups product dims], []⟩) ∈ full.bytecodeEvents := by
    unfold FullShape.bytecodeEvents
    apply List.mem_append_right
    apply List.mem_map_of_mem
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    apply List.mem_append_left
    exact List.mem_flatMap_of_mem hMem hDraw
  simp only [FullShape.schedule, List.mem_append, hBytecode, true_or, or_true]

end BinaryJoltQed.Piop.Binary
