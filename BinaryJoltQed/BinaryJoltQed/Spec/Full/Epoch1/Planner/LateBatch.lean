import BinaryJoltQed.Spec.Full.Epoch1.Planner.RequestCosts

/-!
# The late batch of sparse checks from the class catalogue

Some arithmetic classes carry sparse checks. The division classes carry comparisons, and REM and
REMW carry a packed decoder. Rust runs these checks in one late batch after the exponent forests.
Rust's `Placement::of` reads three catalogue values of each present class for that batch: the
word width and the two flags.

The model's `ClassDescriptor` records only the logical, advice, defect and row values. This module
adds the three missing values in a separate catalogue, `classSparseFlags`. It then computes the
late batch of a capacity header from that catalogue.

## Main definitions

* `SparseCheckFlags`, `classSparseFlags`: the word width and the two flags of each class.
* `sparseDimsOf`: the dimensions of one kind of sparse check over the present classes.
* `lateOfEntries`: the late batch of a capacity header, Rust's `Placement::of`.
* `requestLate`: the late batch of a schedule request, a value for `FrontendFacts.late`.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

/-! ### The catalogue values of the sparse checks -/

/-- **The catalogue values that the late batch reads.** They complete `ClassDescriptor`.

* `wordBits` is the word width `w` of the class's equations.
* `comparison` says the class has sparse comparison checks.
* `decoder` says the class has packed-REM decoder checks.

`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs:62` (`ClassDescriptor`) -/
structure SparseCheckFlags where
  /-- The word width of the class's equations. -/
  wordBits : ℕ
  /-- The class has sparse comparison checks. -/
  comparison : Bool
  /-- The class has packed-REM decoder checks. -/
  decoder : Bool
  deriving DecidableEq, Repr

/-- **The sparse-check values of an M class in `MOpcode` order.** The order is MUL, MULH,
MULHSU, MULHU, DIV, DIVU, REM, REMU, MULW, DIVW, DIVUW, REMW and REMUW. The word classes have
width 32. The quotient classes and the unsigned remainders compare. REM and REMW decode.

`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs:192` (`IntegerClass::descriptor`) -/
def mSparseFlags (opcode : Fin 13) : SparseCheckFlags :=
  match opcode.val with
  | 0 | 1 | 2 | 3 => ⟨64, false, false⟩
  | 4 | 5 | 7 => ⟨64, true, false⟩
  | 6 => ⟨64, false, true⟩
  | 8 => ⟨32, false, false⟩
  | 9 | 10 | 12 => ⟨32, true, false⟩
  | _ => ⟨32, false, true⟩

/-- **The sparse-check values of an Xbigint class.** Every flavour has width 256 and no sparse
check.

`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs:192` (`IntegerClass::descriptor`) -/
def bigintSparseFlags (_flavour : Fin 10) : SparseCheckFlags :=
  ⟨256, false, false⟩

/-- **The sparse-check values of an arithmetic class.** The 13 M classes come first, as in
`classDescriptor`.

`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs:192` (`IntegerClass::descriptor`) -/
def classSparseFlags (c : Fin 23) : SparseCheckFlags :=
  if h : c.val < 13 then mSparseFlags ⟨c.val, h⟩
  else bigintSparseFlags ⟨c.val - 13, by omega⟩

/-- **No class carries both kinds of sparse check.** -/
theorem classSparseFlags_not_both (c : Fin 23) :
    ¬ ((classSparseFlags c).comparison = true ∧ (classSparseFlags c).decoder = true) := by
  revert c; decide

/-- **Exactly REM and REMW decode.** They are the M classes at positions 6 and 11. -/
theorem classSparseFlags_decoder_iff (c : Fin 23) :
    (classSparseFlags c).decoder = true ↔ c.val = 6 ∨ c.val = 11 := by
  revert c; decide

/-! ### The late batch -/

/-- **The bit rounds of a comparison.** Every comparison key is zero-extended to 64 bits, so it
has six bit rounds.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:12` (`COMPARISON_BIT_ROUNDS`) -/
def comparisonBitRounds : ℕ := 6

/-- **The bit rounds of a decoder.** A decoder reads the `w` source bits of its packed word, so
it has `log₂ w` bit rounds.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:68` (`Placement::of`) -/
def decoderBitRounds (flags : SparseCheckFlags) : ℕ := Nat.log2 flags.wordBits

/-- **The union of two sparse dimensions.** It takes the larger value of each field.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:40` (`SparseDims::union`) -/
def SparseDims.union (a b : SparseDims) : SparseDims :=
  ⟨max a.logRecords b.logRecords, max a.bitRounds b.bitRounds⟩

/-- **The union of a list of sparse dimensions.** It is `none` for the empty list. Otherwise it
folds `SparseDims.union` from the first entry, as Rust's `reduce` does.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:37` (`SparseDims::of`) -/
def SparseDims.unionAll : List SparseDims → Option SparseDims
  | [] => none
  | d :: ds => some (ds.foldl SparseDims.union d)

/-- **The dimensions of one present class.** The record exponent is `⌈log₂ cap⌉`, which Rust
writes `(cap - 1).bit_width()`. The bit rounds come from the class's catalogue values.

Read `classSparseDims entries bitRounds c`. `bitRounds` gives the bit rounds of a class from its
catalogue values.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:33` (`SparseDims::of`) -/
def classSparseDims (entries : Full.Epoch1.RecordEntries) (bitRounds : SparseCheckFlags → ℕ)
    (c : Fin 23) : SparseDims :=
  { logRecords := _root_.BinaryJoltQed.Full.clog2 (entries.capacityOf (classRecordType c))
    bitRounds := bitRounds (classSparseFlags c) }

/-- **The dimensions of one kind of sparse check.** They are the union over the present classes
that `select` picks, or `none` when it picks none.

Read `sparseDimsOf entries select bitRounds`. `select` picks the classes of one kind by their
catalogue values. `bitRounds` gives their bit rounds.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:24` (`SparseDims::of`) -/
def sparseDimsOf (entries : Full.Epoch1.RecordEntries) (select : SparseCheckFlags → Bool)
    (bitRounds : SparseCheckFlags → ℕ) : Option SparseDims :=
  SparseDims.unionAll <|
    ((requestClasses entries).filter fun c => select (classSparseFlags c)).map
      (classSparseDims entries bitRounds)

/-- **The late batch of a capacity header.** The comparisons have six bit rounds. The decoder has
`log₂ w` bit rounds. `latePlacementOf` then places the two kinds.

`crates/binary-jolt-verifier/src/bitz/plan/late.rs:65` (`Placement::of`) -/
def lateOfEntries (entries : Full.Epoch1.RecordEntries) : Option LatePlacement :=
  latePlacementOf (sparseDimsOf entries SparseCheckFlags.comparison fun _ => comparisonBitRounds)
    (sparseDimsOf entries SparseCheckFlags.decoder decoderBitRounds)

/-- **The late batch of a schedule request.** It reads only the capacity header. Both Rust
callers, `plan_present_with` and `plan_shared`, pass the present classes of the header. So the
late batch does not depend on the Xbigint flag. This is a value for `FrontendFacts.late`.

`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:404` (`plan_present_with`),
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:501` (`plan_shared`) -/
def requestLate (_xbigint : Bool) (req : ScheduleRequest) : Option LatePlacement :=
  lateOfEntries req.entries

/-- **Without a sparse-check class the late batch is empty.** This holds for an Xbigint-only
header, for example. -/
theorem lateOfEntries_eq_none (entries : Full.Epoch1.RecordEntries)
    (h : ∀ c ∈ requestClasses entries,
      (classSparseFlags c).comparison = false ∧ (classSparseFlags c).decoder = false) :
    lateOfEntries entries = none := by
  have hc : ((requestClasses entries).filter fun c => (classSparseFlags c).comparison) = [] :=
    List.filter_eq_nil_iff.mpr fun c hc => by simp [(h c hc).1]
  have hd : ((requestClasses entries).filter fun c => (classSparseFlags c).decoder) = [] :=
    List.filter_eq_nil_iff.mpr fun c hc => by simp [(h c hc).2]
  simp [lateOfEntries, sparseDimsOf, hc, hd, SparseDims.unionAll, latePlacementOf]

end BinaryJoltQed.Spec.Full.Epoch1
