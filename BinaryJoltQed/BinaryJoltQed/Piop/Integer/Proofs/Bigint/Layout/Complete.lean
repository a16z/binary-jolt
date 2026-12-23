import BinaryJoltQed.Piop.Integer.Proofs.Bigint.Front
import BinaryJoltQed.Piop.Integer.Proofs.Bigint.Layout.Records

/-!
# Completeness of the Xbigint front on the plan's layout

The front's completeness, `ClassLayout.classFront_complete`, takes a layout and a premise on
every slot's bits. On the plan's layout with the honest bit vector of `planRecords`, the slot
premise reduces to a premise on records: each record satisfies its class equations on any bits
that agree with its logical bits. For Xbigint records from Rust's encoder this is proved. For M
records it stays a premise.

## Main statements

* `planLayout_slotsInBlocks`: every used slot's class is a block's class.
* `CatalogueClass.holdsOnBits_bigint_encode`, `CatalogueClass.holdsOnBits_bigint_padding`: an
  encoded or a padding Xbigint record satisfies its class equations on its bits.
* `planFront_complete`: the front is complete on the plan's honest bit vector.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive
open Ext.Bigint (Call)

/-- **A record satisfies its class equations on its bits.** Take any bits that agree with the
record's logical bits below the class width. The class equations hold on the views decoded from
them. -/
def CatalogueClass.HoldsOnBits (cls : CatalogueClass) (record : cls.Record) : Prop :=
  ∀ bits : ℕ → Bool, (∀ i < cls.logicalBits, bits i = cls.recordBit record i) →
    cls.EquationsHoldOn (cls.decodedViews bits)

/-- **An encoded Xbigint record satisfies its class equations on its bits.**
`crates/binary-jolt-arith/src/integer/bigint.rs::BigintClass::encode` -/
theorem CatalogueClass.holdsOnBits_bigint_encode (call : Call) {a b : ℕ}
    {r : Bigint.RecordValues} (h : Bigint.encode call a b = some r) :
    (CatalogueClass.bigint call).HoldsOnBits r := fun bits hbits => by
  rw [CatalogueClass.decodedViews_bigint_record call (Bigint.encode_fits call h) _ hbits]
  exact Bigint.encode_equationsHold call h

/-- **The Xbigint padding record satisfies its class equations on its bits.**
`crates/binary-jolt-arith/src/integer/bigint.rs::BigintClass::dummy` -/
theorem CatalogueClass.holdsOnBits_bigint_padding (call : Call) :
    (CatalogueClass.bigint call).HoldsOnBits (CatalogueClass.bigint call).padding :=
  fun bits hbits => by
    rw [CatalogueClass.decodedViews_bigint_record call (Bigint.dummyRecord_fits call) _ hbits]
    exact Bigint.dummyRecord_equationsHold call

/-- **Every Xbigint record of the plan satisfies its class equations on its bits**, when each
live record comes from Rust's encoder.

The premise `hlive` says each live record of an Xbigint class is the encoding of some operands.
`crates/binary-jolt-arith/src/integer/bigint.rs::BigintClass::encode` -/
theorem CatalogueClass.holdsOnBits_bigint_recordAtRank (counts : CatalogueClass → ℕ)
    (live : (cls : CatalogueClass) → ℕ → cls.Record)
    (hlive : ∀ (call : Call) (rank : ℕ), rank < counts (.bigint call) →
      ∃ a b, Bigint.encode call a b = some (live (.bigint call) rank))
    (call : Call) (rank : ℕ) :
    (CatalogueClass.bigint call).HoldsOnBits
      ((CatalogueClass.bigint call).recordAtRank counts live rank) := by
  by_cases hr : rank < counts (.bigint call)
  · obtain ⟨a, b, h⟩ := hlive call rank hr
    simpa only [recordAtRank, hr, ↓reduceIte] using holdsOnBits_bigint_encode call h
  · simpa only [recordAtRank, hr, ↓reduceIte] using holdsOnBits_bigint_padding call

/-- **Every used slot of the plan has a block's class.** The blocks are the spans' classes. -/
theorem planLayout_slotsInBlocks (capacities : CatalogueClass → ℕ) (widenMask : ℕ) :
    (planLayout capacities widenMask).SlotsInBlocks := by
  intro slot cls hc
  simp only [planLayout, Option.map_eq_some_iff] at hc
  obtain ⟨span, hs, rfl⟩ := hc
  exact List.mem_map.mpr ⟨span, List.mem_of_find?_eq_some hs, rfl⟩

/-- **Every block of the plan reads its forms on decoded bits**, given the Xbigint statement. -/
theorem planLayout_formsDecode (capacities : CatalogueClass → ℕ) (widenMask : ℕ)
    (decodes : BigintFormsDecode) :
    ∀ cls ∈ (planLayout capacities widenMask).blocks, cls.FormsDecode := by
  rintro (op | call) _
  · exact CatalogueClass.formsDecode_m op
  · exact decodes call

/-- **The honest slot of the plan holds its rank's record.** -/
theorem planRecords_of_slotClass {capacities counts : CatalogueClass → ℕ} {widenMask : ℕ}
    (live : (cls : CatalogueClass) → ℕ → cls.Record) {slot : ℕ} {cls : CatalogueClass}
    (hc : (planLayout capacities widenMask).slotClass slot = some cls) :
    ∃ rank, planRecords capacities counts live slot cls = cls.recordAtRank counts live rank := by
  simp only [planLayout, Option.map_eq_some_iff] at hc
  obtain ⟨span, hs, -⟩ := hc
  exact ⟨span.firstRank + (slot - span.slotBase), by simp only [planRecords, hs]⟩

/-- **Completeness of the front on the plan's honest bit vector.** Take the plan's capacities and
widen mask, and the live records of each class. The honest prover's bit vector satisfies the
layout's integer equations. The honest run is accepted with a true bit query, except with the
sampler's abort probability.

Why each premise is there:
* `hBound` is the residual bound of the layout, which the integer system needs.
* `decodes` is `BigintFormsDecode`, stated and not yet proved: the Xbigint forms decode.
* `hlive` says each live Xbigint record comes from Rust's encoder.
* `hm` says each M record, live or padding, satisfies its class equations on its bits. It needs
  `Records.LayoutProof.decodedViews_record` carried to `CatalogueClass.decodedViews`, and the
  validity of the live M records.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-prover/src/bitz/witness/packed.rs:400` (`PackedLogical::new_bigint`) -/
theorem planFront_complete (capacities counts : CatalogueClass → ℕ) (widenMask : ℕ)
    (live : (cls : CatalogueClass) → ℕ → cls.Record)
    (hBound : (planLayout capacities widenMask).ResidualBounded) (decodes : BigintFormsDecode)
    (hlive : ∀ (call : Call) (rank : ℕ), rank < counts (.bigint call) →
      ∃ a b, Bigint.encode call a b = some (live (.bigint call) rank))
    (hm : ∀ (op : Records.MOpcode) (rank : ℕ),
      (CatalogueClass.m op).HoldsOnBits ((CatalogueClass.m op).recordAtRank counts live rank))
    (source : PrimeSource) :
    ((), (planLayout capacities widenMask).logicalVector (planRecords capacities counts live)) ∈
        integerLanguage ((planLayout capacities widenMask).toIntegerSystem hBound) ∧
      (Choreo.oracleReduction
          (bitzFront ((planLayout capacities widenMask).toIntegerSystem hBound) source)).completeness
        (.ofStateless ⟨Choreo.uniformDraw (bitzFrontProtocolSpec source
          ((planLayout capacities widenMask).toIntegerSystem hBound))⟩)
        {input | input.1 ∈ integerLanguage ((planLayout capacities widenMask).toIntegerSystem hBound)}
        {output | output.1 ∈
          bitQueryLanguage ((planLayout capacities widenMask).toIntegerSystem hBound)}
        (primeAbortProbability source) := by
  refine (planLayout capacities widenMask).classFront_complete hBound
    (planLayout_slotsInBlocks capacities widenMask)
    (planLayout_formsDecode capacities widenMask decodes) source _ ?_
  intro slot cls hc
  obtain ⟨rank, hr⟩ := planRecords_of_slotClass (counts := counts) live hc
  have holds : cls.HoldsOnBits (cls.recordAtRank counts live rank) := by
    rcases cls with op | call
    · exact hm op rank
    · exact CatalogueClass.holdsOnBits_bigint_recordAtRank counts live hlive call rank
  refine holds _ fun i hi => ?_
  rw [planLayout_projectBit_logicalVector capacities widenMask _ slot.isLt hc hi, hr]

end BinaryJoltQed.Piop.Integer
