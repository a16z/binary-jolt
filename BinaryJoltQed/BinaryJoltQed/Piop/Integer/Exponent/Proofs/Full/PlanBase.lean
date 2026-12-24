import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Plan
import BinaryJoltQed.Piop.Integer.Proofs.Bigint.Layout.Complete

/-!
# The base of a joint plan over the configured table

The joint front reads a logical vector of $2^n$ bits. Rust never commits that vector. The prover
packs it (`crates/binary-jolt-prover/src/bitz/witness/packed.rs:400-461`,
`PackedLogical::new_bigint`), and the verifier's leaf compiler turns a weighted sum over it into
claims on the record sources (`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs:581-643`,
`original`, and `crates/binary-jolt-verifier/src/bitz/leaves/compile.rs:645-687`,
`bigint_original`):

* a live record's bits below its class width are read from its sources: an M record's native
  words, flags and advice, and an Xbigint record's RAM words before and after the call and its
  advice words (`BigintChunk::for_rectangle`, `compile.rs:130-163`);
* a padding record's bits enter as a public constant that the verifier computes itself
  (`DummySuffix` and `bigint_dummy_weight`, `compile.rs:354-473`);
* a column past the class width, and a position outside every rectangle, is read by no chunk,
  so it is zero.

No committed cell holds a padding bit, so no check needs to force one. This file builds the base
of a plan in that form: its committed data are the configured table, and its bits are the plan's
vector of the records that a projection of the table gives, cut to their class widths. The base's
bits are then the plan's vector of fitting live records for every table (`planBase_atPlan`), and
the joint front at that base needs one layout premise, the bound on the M capacities (`fits`).

## Main definitions

* `CatalogueClass.cutToWidths`: a record cut to the widths of its class's views.
* `planBase`: the base of a plan over the configured table and a record projection.
* `planBaseSources`: the joint sources of a plan at that base.

## Main statements

* `planBase_atPlan`: the base's bits are the plan's vector of fitting live records.
* `planBase_bitsOf_slot`: a placed bit of the base is the bit of its slot's record.
* `planBaseFront_complete`, `planBaseFront_round_by_round_sound`: the whole front at a plan,
  with only the capacity bound of Rust's admission as a premise.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive
open Ext.Bigint (Call)

/-- A record cut to the widths of its views fits them. -/
theorem Bigint.reduceToWidths_fits (call : Call) (r : Bigint.RecordValues) :
    Bigint.Fits call (Bigint.reduceToWidths call r) := by
  intro kind _
  cases kind <;> exact Nat.mod_lt _ (by positivity)

/-- **A record cut to the widths of its class.** An M record stays as it is: its logical bits
stop at the class width. An Xbigint record keeps the low bits of each view, as many as the view's
width. Rust's Xbigint record is a bit string of the class width, and the leaf compiler reads no
column past it.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs:130-163` (`BigintChunk::for_rectangle`) -/
def CatalogueClass.cutToWidths : (cls : CatalogueClass) → cls.Record → cls.Record
  | .m _, record => record
  | .bigint call, record => Bigint.reduceToWidths call record

/-- Records cut to their class widths have no set bit past the class width. -/
theorem recordsFitWidth_cutToWidths (counts : CatalogueClass → ℕ)
    (live : (cls : CatalogueClass) → ℕ → cls.Record) :
    RecordsFitWidth counts fun cls rank => cls.cutToWidths (live cls rank) :=
  recordsFitWidth counts _ fun call rank _ =>
    Bigint.reduceToWidths_fits call (live (.bigint call) rank)

/-- **The base of a joint plan over the configured table.** The committed data are the configured
table. The integer system is the plan's (`planIntegerSystem`): one record slot per slot of the
plan, the plan's $2^n$ logical bits, and as many equation slots as the class with the most
equations. The logical bits are the plan's vector of the records that `read` gives, cut to their
class widths: the rank-$i$ record of class `cls` is `read table cls i` below the live count
`counts cls` and the padding record above it, and a position that holds no slot's bit below its
class width is zero.

The projection `read` is how the configured table determines each record. Not every source is a
cell of the table. The flags and advice words are cells. The register and RAM words are the
machine state at the record's cycle, which the register and RAM read-checking arguments reduce to
the table's address and increment columns and the initial memory image. `planSourceRead` reads
each Xbigint record from its source words. Rust's leaf compiler reads those sources for the live
records only, and evaluates the padding records itself.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426-473` (`IntegerLayout::from_bigint_plan`),
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs:645-687` (`bigint_original`) -/
noncomputable def planBase (capacities counts : CatalogueClass → ℕ) (widenMask logRows : ℕ)
    (read : ConfiguredBits logRows → (cls : CatalogueClass) → ℕ → cls.Record) :
    SplitBase where
  bundle := Interactive.OracleBundle.of (ConfiguredBits logRows) (configuredBitsInterface logRows)
  system := planIntegerSystem capacities widenMask
  bitsOf table := (planLayout capacities widenMask).logicalVector
    (planRecords capacities counts fun cls rank => cls.cutToWidths (read table cls rank))

variable (capacities counts : CatalogueClass → ℕ) (widenMask logRows : ℕ)
  (read : ConfiguredBits logRows → (cls : CatalogueClass) → ℕ → cls.Record)

/-- **The base of a plan is at the plan**: for every configured table, its bits are the plan's
vector of the cut records, and those fit their widths. -/
theorem planBase_atPlan :
    (planBase capacities counts widenMask logRows read).AtPlan capacities counts widenMask :=
  ⟨rfl, fun table => ⟨_, recordsFitWidth_cutToWidths counts (read table), fun _ => rfl⟩⟩

variable {capacities counts widenMask logRows} in
/-- **A placed bit of the base is its slot's record bit.** Take a slot of the plan with class
`cls` and a logical bit below the class width at `position`. The base's bit there is that bit of
the record at the slot's rank: the cut record that `read` gives below the live count, and the
padding record above it. -/
theorem planBase_bitsOf_slot (table : ConfiguredBits logRows) {slot : ℕ}
    (hs : slot < 2 ^ (planLayout capacities widenMask).logSlots) {cls : CatalogueClass}
    (hc : (planLayout capacities widenMask).slotClass slot = some cls) {bit : ℕ}
    (hbit : bit < cls.logicalBits) {position : Fin (2 ^ (planLayout capacities widenMask).logBits)}
    (hp : (planLayout capacities widenMask).bitPosition slot bit = some position.val) :
    ∃ rank, (planBase capacities counts widenMask logRows read).bitsOf table position =
      cls.recordBit (cls.recordAtRank counts
        (fun cls rank => cls.cutToWidths (read table cls rank)) rank) bit := by
  have key := planRecords_of_slotClass (capacities := capacities) (counts := counts)
    (widenMask := widenMask) (fun cls rank => cls.cutToWidths (read table cls rank)) hc
  exact key.imp fun _ hr => (ClassLayout.logicalVector_eq_recordBit
    (planLayout_placesBitsApart _ _) _ hs hc hbit hp).trans (congrArg (cls.recordBit · bit) hr)

variable {capacities logRows} (fits : ∀ op, capacities (.m op) < 2 ^ 32)

/-- **The joint sources of a plan at its base**: the plan's M classes and Rust's Xbigint layout
of the plan, read on the base of the plan over the configured table. -/
noncomputable abbrev planBaseSources : SplitSources :=
  planJointSources (planBase_atPlan capacities counts widenMask logRows read) fits (Equiv.refl _)

/-- The integer system of the joint sources at the plan's base is the plan's. -/
theorem planBaseSources_system :
    (planBaseSources counts widenMask read fits).system = planIntegerSystem capacities widenMask :=
  rfl

/-- **Completeness of the whole front at a plan**, with Rust's prime source. The base is the
plan's base over the configured table (`planBase`), whose bits are the plan's vector of the
records that `read` gives. If the carried claims and the integer equations of the joint layout
hold and the schedule admits every prime of the source, the honest run succeeds with true pending
claims except with the sampler's abort probability.

The one premise, `fits`, says every M capacity is below $2^{32}$. Rust's admission rejects any
larger capacity (`crates/binary-jolt-verifier/src/bitz/plan/layout.rs:125-137`,
`Layout::record_entries`, `u32::try_from`).
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
theorem planBaseFront_complete
    (schedule : ExponentSchedule (planBaseSources counts widenMask read fits).system.logBits)
    (context : FullFrontContext (planBaseSources counts widenMask read fits))
    (source : PrimeSource) (hadm : schedule.AdmitsSource source) :
    (Choreo.oracleReduction
        (fullBitzFront (planBaseSources counts widenMask read fits) schedule context
          source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (fullBitzFrontProtocolSpec source
        (planBaseSources counts widenMask read fits).system schedule
        (planBaseSources counts widenMask read fits))⟩)
      {input | input.1 ∈ FullFrontContext.inputLanguage _ context}
      {output | output.1 ∈ FullFrontContext.outputLanguage _ schedule context}
      (primeAbortProbability source) :=
  planFullBitzFront_complete (planBase_atPlan capacities counts widenMask logRows read) fits
    (Equiv.refl _) schedule context source hadm

/-- **Round-by-round soundness of the whole front at a plan**, with Rust's prime source and the
errors of `fullBitzFrontRoundError` at the joint sources of the plan's base. If a carried claim
or an integer equation of the joint layout fails, acceptance with true pending claims on the M and
Xbigint classes requires a bad challenge. A fixed prime must satisfy $2^D \le q$. The one layout
premise is `fits`, as in `planBaseFront_complete`.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
theorem planBaseFront_round_by_round_sound
    (schedule : ExponentSchedule (planBaseSources counts widenMask read fits).system.logBits)
    (context : FullFrontContext (planBaseSources counts widenMask read fits))
    (source : PrimeSource)
    (hlarge : ∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ (planBaseSources counts widenMask read fits).system.logBound ≤ prime) :
    (Choreo.oracleVerifier
        (fullBitzFront (planBaseSources counts widenMask read fits) schedule context
          source)).rbrSoundness
      (FullFrontContext.inputLanguage _ context)
      (FullFrontContext.outputLanguage _ schedule context)
      (fullBitzFrontRoundError source (planBaseSources counts widenMask read fits).system
        schedule (planBaseSources counts widenMask read fits)) :=
  planFullBitzFront_round_by_round_sound
    (planBase_atPlan capacities counts widenMask logRows read) fits (Equiv.refl _) schedule
    context source hlarge

/-! ### A small plan -/

/-- One `MULMOD` class over the secp256k1 base field with capacity two. -/
private def twoMulmodCapacities : CatalogueClass → ℕ
  | .bigint (.mulmod .secp256k1Base) => 2
  | _ => 0

/-- The small plan's one span. -/
private theorem twoMulmodSpans :
    classSpans twoMulmodCapacities = [⟨.bigint (.mulmod .secp256k1Base), 0, 1, 0⟩] := by
  rw [classSpans, List.mergeSort_of_pairwise (by decide +kernel)]
  decide +kernel

/-- The integer system of the small plan has two record slots, $2^{12}$ logical bits, the two
equations of `MULMOD`, and the bound $2^{513}$. -/
example : (planIntegerSystem twoMulmodCapacities 0).logRecords = 1 ∧
    (planIntegerSystem twoMulmodCapacities 0).logBits = 12 ∧
    (planIntegerSystem twoMulmodCapacities 0).equationCount = 2 ∧
    (planIntegerSystem twoMulmodCapacities 0).logBound = 513 := by
  simp only [planIntegerSystem, ClassLayout.toIntegerSystem, planLayout, classSlotCount,
    classBitCount, classPieces, ClassLayout.equationCount, ClassLayout.logBound, twoMulmodSpans]
  rw [List.mergeSort_of_pairwise (by decide +kernel)]
  decide +kernel

end BinaryJoltQed.Piop.Integer
