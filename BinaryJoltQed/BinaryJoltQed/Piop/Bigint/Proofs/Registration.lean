import BinaryJoltQed.Piop.Bigint.Defs.Records
import BinaryJoltQed.Piop.Ports.Proofs.Id

/-!
# The laws of the Xbigint registration

The registered classes are the flavours with a positive capacity, in flavour order, each once.
Registration is empty exactly when it is skipped. Its calls are the occupied classes of the
integer catalogue, so a ledger that follows the catalogue lists the registered classes.

The live counts stay separate. Valid record entries put every live count within its capacity.
So every class with a live record is registered, and each registered class, rebound to its live
count, carries exactly the data of a record reduction.

## Main statements

* `mem_registeredFlavours`: a flavour is registered exactly when its capacity is positive.
* `registeredFlavours_sorted`: the registered flavours increase strictly.
* `registration_eq_nil_iff`: nothing is registered exactly when registration is skipped.
* `capacity_pos_of_mem`, `capacity_eq_of_mem`: a registered class has its positive declared
  capacity.
* `liveWithin_of_valid`: valid record entries keep every live count within its capacity.
* `mem_registeredFlavours_of_live_pos`: a class with a live record is registered.
* `live_le_capacity_of_mem`: a registered class's live count is at most its capacity.
* `exists_recordReduction_of_mem`: a registered class and a pointer give a record reduction with
  the class's capacity and live count.
* `registration_calls`: the registered calls are the catalogue's occupied classes.
* `ledgerFollowsCatalogue_iff`: a ledger follows the catalogue exactly when it lists the
  registered classes.
* `totalCapacity_le`: under the header check, all registered capacities fit in the trace.
-/

namespace BinaryJoltQed.Piop.Bigint

open Ext.Bigint (Call)
open Interactive Verifier.Transcript
open Integer.Bridge (PointerLayout)

variable (capacities : Fin 10 → ℕ)

/-- **A flavour is registered exactly when its capacity is positive**, whatever its live count.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:223` (`present_classes`) -/
theorem mem_registeredFlavours (flavour : Fin 10) :
    flavour ∈ registeredFlavours capacities ↔ 0 < capacities flavour := by
  simp [registeredFlavours, Nat.pos_iff_ne_zero]

/-- **The registered flavours increase strictly**, so each appears once and in flavour order.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem registeredFlavours_sorted : (registeredFlavours capacities).Pairwise (· < ·) :=
  (List.pairwise_lt_finRange 10).filter _

/-- **Nothing is registered exactly when registration is skipped**: the registration is empty
exactly when the Xbigint capacities sum to zero.
`crates/binary-jolt-verifier/src/statement/bigint.rs:418` (`place_classes`) -/
theorem registration_eq_nil_iff : registration capacities = [] ↔ Skipped capacities := by
  simp only [registration, List.map_eq_nil_iff, registeredFlavours, List.filter_eq_nil_iff,
    List.mem_finRange, true_implies, decide_eq_true_eq, not_not, Skipped,
    Finset.sum_eq_zero_iff, Finset.mem_univ]

/-- **A registered class has its declared capacity.**
`crates/binary-jolt-verifier/src/statement/bigint.rs:786` (`ClassShape::append`) -/
theorem capacity_eq_of_mem {c : RegisteredClass} (h : c ∈ registration capacities) :
    c.capacity = capacities c.flavour := by
  obtain ⟨flavour, -, rfl⟩ := List.mem_map.mp h
  rfl

/-- **A registered class has a positive capacity**, as Rust's record capacity check requires.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem capacity_pos_of_mem {c : RegisteredClass} (h : c ∈ registration capacities) :
    0 < c.capacity := by
  obtain ⟨flavour, hMem, rfl⟩ := List.mem_map.mp h
  exact (mem_registeredFlavours capacities flavour).mp hMem

/-- **Valid record entries keep every Xbigint live count within its capacity.**

Why the premise: `RecordEntries.valid` checks each entry's count against its capacity. An absent
type has live count and capacity zero.
`crates/binary-jolt-arith/src/family/capacity.rs:39` (`check_capacity`) -/
theorem liveWithin_of_valid {entries : Full.Epoch1.RecordEntries} (h : entries.valid = true) :
    LiveWithin (capacitiesOf entries) (livesOf entries) := by
  intro flavour
  simp only [livesOf, capacitiesOf, Full.Epoch1.RecordEntries.liveCount,
    Full.Epoch1.RecordEntries.capacityOf]
  cases hget : entries.get (.bigint flavour) with
  | none => simp
  | some entry =>
    have hMem : entry ∈ entries := List.mem_of_find?_eq_some hget
    simp only [Full.Epoch1.RecordEntries.valid, Bool.and_eq_true, List.all_eq_true] at h
    have hValid := h.1 entry hMem
    simp only [Full.Epoch1.RecordEntry.valid, Bool.and_eq_true, decide_eq_true_eq] at hValid
    simpa using hValid.2

/-- **A class with a live record is registered.**

Why the premise: a live count within its capacity makes a positive live count's capacity
positive.
`crates/binary-jolt-verifier/src/statement/bigint.rs:281` (`bind_bigint_counts`) -/
theorem mem_registeredFlavours_of_live_pos {lives : Fin 10 → ℕ}
    (hWithin : LiveWithin capacities lives) {flavour : Fin 10} (hLive : 0 < lives flavour) :
    flavour ∈ registeredFlavours capacities :=
  (mem_registeredFlavours capacities flavour).mpr (lt_of_lt_of_le hLive (hWithin flavour))

/-- **A registered class's live count is at most its capacity.**
`crates/binary-jolt-verifier/src/statement/bigint.rs:281` (`bind_bigint_counts`) -/
theorem live_le_capacity_of_mem {lives : Fin 10 → ℕ} (hWithin : LiveWithin capacities lives)
    {c : RegisteredClass} (h : c ∈ registration capacities) : c.live lives ≤ c.capacity := by
  rw [capacity_eq_of_mem capacities h]
  exact hWithin c.flavour

/-- **A registered class, rebound to its live count, gives a record reduction.**

Read it as: for any committed pointer over the class's record exponent, some record reduction
has the class's declared capacity, its live count and that pointer. Its record exponent is then
the class's, so its record point is the one the registration draws.

Why the premises: the reduction needs a positive capacity and a live count within it.
`crates/binary-jolt-verifier/src/statement/bigint.rs:827` (`ClassShape::placed`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:281` (`bind_bigint_counts`) -/
theorem exists_recordReduction_of_mem {O : OracleBundle} {lives : Fin 10 → ℕ}
    (hWithin : LiveWithin capacities lives) {c : RegisteredClass}
    (h : c ∈ registration capacities) {logT : ℕ}
    (pointer : PointerLayout O logT (Full.clog2 c.capacity)) :
    ∃ R : RecordReduction O, R.logT = logT ∧ R.capacity = c.capacity ∧ R.live = c.live lives ∧
      R.logRecords = c.logRecords :=
  ⟨⟨logT, c.capacity, c.live lives, capacity_pos_of_mem capacities h,
    live_le_capacity_of_mem capacities hWithin h, pointer⟩, rfl, rfl, rfl, rfl⟩

/-- **The registered calls are the occupied classes of the integer catalogue**, in the same
order.

How to read it: `Integer.occupiedBigint` reads capacities by call. The registration reads them
by flavour. The two orders agree because the catalogue lists the calls in flavour order.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
theorem registration_calls :
    (registration capacities).map RegisteredClass.call =
      Integer.occupiedBigint (fun call => capacities (Ports.bigintFlavour call)) := by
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
    Integer.LedgerFollowsCatalogue records (fun call => capacities (Ports.bigintFlavour call))
        shape ↔
      records.classes = (registration capacities).map fun c => shape c.call := by
  rw [Integer.LedgerFollowsCatalogue, ← registration_calls, List.map_map, Function.comp_def]

/-- Dropping the zero capacities leaves the sum of capacities unchanged. -/
theorem sum_filter_capacities (flavours : List (Fin 10)) :
    ((flavours.filter fun f => decide (capacities f ≠ 0)).map capacities).sum =
      (flavours.map capacities).sum := by
  induction flavours with
  | nil => rfl
  | cons f rest ih =>
    by_cases hf : capacities f = 0 <;> simpa [List.filter_cons, hf] using ih

/-- **The registered capacities sum to all the Xbigint capacities.** -/
theorem sum_capacity_registration :
    ((registration capacities).map RegisteredClass.capacity).sum = ∑ f, capacities f := by
  simp only [registration, registeredFlavours, List.map_map, Function.comp_def]
  rw [sum_filter_capacities, Fin.sum_univ_def]

/-- **Under the header check, all registered capacities fit in the trace**: their sum is at
most $2^{\log T}$.

Why the premise: `HeaderAdmits` bounds the sum of all declared capacities.
`crates/binary-jolt-verifier/src/statement/bigint.rs:344` (`check_bigint_header`) -/
theorem totalCapacity_le {configuration : Bytecode.Configuration} {logT : ℕ}
    {domain : Fin 10 → Full.RecordDomain} {mDomain : Fin 13 → Full.RecordDomain}
    {mCapacities : Fin 13 → ℕ}
    (h : HeaderAdmits configuration logT domain mDomain capacities mCapacities) :
    ((registration capacities).map RegisteredClass.capacity).sum ≤ 2 ^ logT := by
  rw [sum_capacity_registration]
  exact le_trans (Nat.le_add_right _ _) h.2.2.2.2

end BinaryJoltQed.Piop.Bigint
