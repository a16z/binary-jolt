import BinaryJoltQed.Piop.Bigint.Defs.Registration
import BinaryJoltQed.Piop.Ports.Proofs.Id

/-!
# The laws of the Xbigint registration

The registered classes are the flavours with a positive count, in flavour order, each once.
Registration is empty exactly when it is skipped. Its calls are the occupied classes of the
integer catalogue, so a ledger that follows the catalogue lists the registered classes.

## Main statements

* `mem_registeredFlavours`: a flavour is registered exactly when its count is positive.
* `registeredFlavours_sorted`: the registered flavours increase strictly.
* `registration_eq_nil_iff`: nothing is registered exactly when registration is skipped.
* `capacity_pos_of_mem`, `capacity_eq_of_mem`: a registered class has its positive count as
  capacity.
* `registration_calls`: the registered calls are the catalogue's occupied classes.
* `ledgerFollowsCatalogue_iff`: a ledger follows the catalogue exactly when it lists the
  registered classes.
* `totalCapacity_le`: under the header check, all registered capacities fit in the trace.
-/

namespace BinaryJoltQed.Piop.Bigint

open Ext.Bigint (Call)

variable (counts : Fin 10 → ℕ)

/-- **A flavour is registered exactly when its count is positive.**
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:223` (`present_classes`) -/
theorem mem_registeredFlavours (flavour : Fin 10) :
    flavour ∈ registeredFlavours counts ↔ 0 < counts flavour := by
  simp [registeredFlavours, Nat.pos_iff_ne_zero]

/-- **The registered flavours increase strictly**, so each appears once and in flavour order.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem registeredFlavours_sorted : (registeredFlavours counts).Pairwise (· < ·) :=
  (List.pairwise_lt_finRange 10).filter _

/-- **Nothing is registered exactly when registration is skipped**: the registration is empty
exactly when the Xbigint counts sum to zero.
`crates/binary-jolt-verifier/src/statement/bigint.rs:418` (`place_classes`) -/
theorem registration_eq_nil_iff : registration counts = [] ↔ Skipped counts := by
  simp only [registration, List.map_eq_nil_iff, registeredFlavours, List.filter_eq_nil_iff,
    List.mem_finRange, true_implies, decide_eq_true_eq, not_not, Skipped,
    Finset.sum_eq_zero_iff, Finset.mem_univ]

/-- **A registered class has capacity equal to its count.**
`crates/binary-jolt-verifier/src/statement/bigint.rs:786` (`ClassShape::append`) -/
theorem capacity_eq_of_mem {c : RegisteredClass} (h : c ∈ registration counts) :
    c.capacity = counts c.flavour := by
  obtain ⟨flavour, -, rfl⟩ := List.mem_map.mp h
  rfl

/-- **A registered class has a positive capacity**, as Rust's record capacity check requires.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem capacity_pos_of_mem {c : RegisteredClass} (h : c ∈ registration counts) :
    0 < c.capacity := by
  obtain ⟨flavour, hMem, rfl⟩ := List.mem_map.mp h
  exact (mem_registeredFlavours counts flavour).mp hMem

/-- **The registered calls are the occupied classes of the integer catalogue**, in the same
order.

How to read it: `Integer.occupiedBigint` reads counts by call. The registration reads them by
flavour. The two orders agree because the catalogue lists the calls in flavour order.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem registration_calls :
    (registration counts).map RegisteredClass.call =
      Integer.occupiedBigint (fun call => counts (Ports.bigintFlavour call)) := by
  simp only [registration, registeredFlavours, Integer.occupiedBigint, Integer.bigintCatalogue,
    List.map_map, List.filter_map, Function.comp_def, RegisteredClass.call,
    Ports.bigintFlavour_bigintCall, Nat.pos_iff_ne_zero]

/-- **A ledger follows the catalogue exactly when it lists the registered classes**, each
replaced by its ledger entry.

Why the shape: `shape` gives the ledger entry of each call, as `LedgerFollowsCatalogue` reads
it.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:319` (`RegisteredBigint::register`) -/
theorem ledgerFollowsCatalogue_iff (records : Ledger.Full.BigintRecords)
    (shape : Call → Ledger.Full.BigintClass) :
    Integer.LedgerFollowsCatalogue records (fun call => counts (Ports.bigintFlavour call)) shape ↔
      records.classes = (registration counts).map fun c => shape c.call := by
  rw [Integer.LedgerFollowsCatalogue, ← registration_calls, List.map_map, Function.comp_def]

/-- Dropping the zero counts leaves the sum of counts unchanged. -/
theorem sum_filter_counts (flavours : List (Fin 10)) :
    ((flavours.filter fun f => decide (counts f ≠ 0)).map counts).sum =
      (flavours.map counts).sum := by
  induction flavours with
  | nil => rfl
  | cons f rest ih =>
    by_cases hf : counts f = 0 <;> simpa [List.filter_cons, hf] using ih

/-- **The registered capacities sum to all the Xbigint counts.** -/
theorem sum_capacity_registration :
    ((registration counts).map RegisteredClass.capacity).sum = ∑ f, counts f := by
  simp only [registration, registeredFlavours, List.map_map, Function.comp_def]
  rw [sum_filter_counts, Fin.sum_univ_def]

/-- **Under the header check, all registered capacities fit in the trace**: their sum is at
most $2^{\log T}$.

Why the premise: `HeaderAdmits` bounds the sum of all counts, and each registered capacity is a
count.
`crates/binary-jolt-verifier/src/statement/bigint.rs:398` (`check_bigint_header`) -/
theorem totalCapacity_le {configuration : Bytecode.Configuration} {logT : ℕ}
    {domain : Fin 10 → Full.RecordDomain} {mDomain : Fin 13 → Full.RecordDomain}
    {mCounts : Fin 13 → ℕ}
    (h : HeaderAdmits configuration logT domain mDomain counts mCounts) :
    ((registration counts).map RegisteredClass.capacity).sum ≤ 2 ^ logT := by
  rw [sum_capacity_registration]
  exact le_trans (Nat.le_add_right _ _) h.2.2.2.2

end BinaryJoltQed.Piop.Bigint
