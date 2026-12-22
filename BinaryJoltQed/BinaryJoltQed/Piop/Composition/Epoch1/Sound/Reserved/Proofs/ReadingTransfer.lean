import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Reading
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
import BinaryJoltQed.Piop.Integer.Records.Proofs.SourceOrder
import BinaryJoltQed.Piop.Integer.Records.Proofs.VerifiedDigits

/-!
# The packed records of the reserved reader on a reading

The reserved reader tests the packed records of the sheets. A reading of the sheets reads its
records through the pointers and the trace. On a live record the two agree when the chunks are
one-hot, the pointer digits are one-hot and class membership holds. Padding is public on both
sides. Hence the integer equations and the sparse record checks move from the packed records to
the reading.

## Main results

* `reading_record`: a reading with the packed advice words reads the packed live records.
* `arithmetic_of_packed`: the integer equations on the packed bits give `Arithmetic`.
* `sparse_of_packed`: the record checks on the packed records give `Sparse`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction

open Interactive Interaction Verifier.Transcript
open Integer Integer.Bridge Integer.Records Protocol Protocol.Tables
open CrossingRegistration CrossingRegistration.IntegerHost
open Obligations (ChunksHold)
open private rank_none rank_record from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge
open private MachineProofs.native_record MachineProofs.native_record_eq
  MachineProofs.packed_native from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront

section Packing

variable {plan : ConfiguredLayout} {packing : plan.Packing} {O : OracleBundle}
    {view : BridgeView O} {read : O.Data → packing.placement.Witness}
    (same : packing.placement.SameCommitment read view) (admitted : packing.placement.Admitted)
    (w : ArithmeticWitness view) (data : O.Data)
    (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    (selected : BytecodeSelected view data) (member : MembershipHolds view data)
    (advice : ∀ op i, i < plan.layout.counts op →
      w.advice data op i = packing.placement.advice (read data) op i)

include same admitted hot positions selected member advice

/-- **A reading with the packed advice words reads the packed live records.** The pointer
certificate selects the cycle of each live record. The words and flags there are those of the
packed decoder. The advice words agree by assumption.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new` -/
theorem reading_record (op : MOpcode) (i : ℕ) (live : i < plan.layout.counts op) :
    w.live data op i = (packedPlan packing).recordsOf (read data) op i := by
  let p := packing.placement
  let sheets := read data
  have reads := p.checked_reads read view same data admitted.2.2.2.2.2.2.1 hot positions selected
  have localBound : i < p.counts op := live.trans_eq (packing.live op).symm
  let rank := Fin.ofNat (2 ^ view.logRecords) (p.recordRanks op i).1
  have active : (p.recordRanks op i).1 < view.live := by
    rw [reads.2.1, ← not_le, ← rank_none, rank_record p op i localBound]
    simp
  have rankValue : rank.val = (p.recordRanks op i).1 :=
    Nat.mod_eq_of_lt (active.trans_le view.live_le)
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    unfold Bridge.RecordPlacement.recordAt
    rw [view.registration.placement.admitted.2.2.2, same.counts, rankValue]
    exact rank_record p op i localBound
  let cycle := p.pointer sheets op i
  let t := Fin.cast (congrArg (2 ^ ·) same.traceLength.symm) cycle
  have points : PointsTo view data rank t := by
    intro j
    have indicator := (reads.2.2.2 op i localBound).2 j
    refine indicator.trans ?_
    change boolField (decide (cycle.val = j.val)) = _
    simp only [boolField, decide_eq_true_eq, Fin.ext_iff, t, Fin.val_cast]
    simp only [eq_comm (a := cycle.val)]
  have native := MachineProofs.native_record w lookup (rankValue.trans_lt active) points
    positions selected member
  rw [advice op i live] at native
  have moved := MachineProofs.native_record_eq same.traceLength same.widths
    (same.trace data) same.publicRows t cycle rfl (p.advice sheets op i)
  exact native.trans (moved.trans (MachineProofs.packed_native packing sheets op i live).symm)

/-- **A reading with the packed advice words has the packed logical vector.** Live records
agree by `reading_record`. Padding and guard bits are public.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
theorem reading_vector :
    plan.layout.logicalVector (w.live data) = (packedPlan packing).witnessBits (read data) := by
  let records := (packedPlan packing).recordsOf (read data)
  have equal : recordAt plan.layout.counts (w.live data) =
      recordAt plan.layout.counts records := by
    funext op i
    unfold recordAt
    split
    · exact reading_record same admitted w data hot positions selected member advice op i ‹_›
    · rfl
  have slots (slot bit : ℕ) : plan.layout.slotBit (w.live data) slot bit =
      plan.layout.slotBit records slot bit := by
    unfold MLayout.slotBit
    split
    · rfl
    · rw [equal]
  change plan.layout.logicalVector (w.live data) = plan.layout.logicalVector records
  unfold MLayout.logicalVector
  funext position
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq, slots]

/-- **The integer equations move from the packed bits to the reading.** The reading has the
packed layout and reads the packed logical vector.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem reading_arithmetic (layout : w.layout = plan.layout)
    (equations : IntegerEquationsHold (packedPlan packing).system
      ((packedPlan packing).witnessBits (read data))) :
    IntegerEquationsHold (w.layout.toIntegerSystem (mLayout_residualBounded _ w.admitted))
      (w.layout.logicalVector (w.live data)) := by
  have vector := reading_vector same admitted w data hot positions selected member advice
  generalize w.live data = records at vector ⊢
  obtain ⟨_, _, _, _, _, _, _⟩ := w
  subst layout
  rw [vector]
  exact equations

/-- **The record checks move from the packed records to the reading.** Both shapes have the
class blocks of the layout. Both sources read the same live records of each block, and the
padding records are public.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem reading_checks {packed reading : SparseShape}
    (packedBlocks : packed.blocks = plan.layout.classBlocks)
    (readingBlocks : reading.blocks = plan.layout.classBlocks) (table : ℕ → SparseField)
    (checks : packed.RecordChecksHold ((packedPlan packing).sparseSources (read data) packed table))
    (sources : SparseSources reading) (live : sources.live = w.live data) :
    reading.RecordChecksHold sources := by
  intro index block found slot bound
  have other : packed.blocks[index]? = some block := by
    rw [packedBlocks, ← readingBlocks]
    exact found
  have records : sources.records index slot =
      ((packedPlan packing).sparseSources (read data) packed table).records index slot := by
    unfold SparseSources.records
    rw [found, other]
    dsimp only
    split
    · rename_i below
      have mem : block ∈ plan.layout.classBlocks := readingBlocks ▸ List.mem_of_getElem? found
      obtain ⟨op, _, rfl⟩ := List.mem_map.mp mem
      rw [live]
      exact reading_record same admitted w data hot positions selected member advice op slot below
    · rfl
  rw [records]
  exact checks index block other slot bound

end Packing

/-- **Record checks give the sparse relations.** Take a shape whose decoder pieces each have
a class block with a decoder. The claimed values can be the honest projections, and the
auxiliary values can be zero sums.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem relations_of_checks {shape : SparseShape}
    (owners : ∀ d ∈ shape.decoderPieces,
      SparseShape.hasDecoder d.opcode ∧ ∃ b ∈ shape.blocks, b.opcode = d.opcode)
    {sources : SparseSources shape} (checks : shape.RecordChecksHold sources) :
    ∃ input : PrologueInput shape, shape.SparseRelationsHold input sources := by
  have found : ∀ j : Fin shape.decoderPieces.length, ∃ (index : ℕ) (block : Records.Block),
      shape.blocks[index]? = some block ∧ block.opcode = shape.decoderPieces[j].opcode ∧
        SparseShape.hasDecoder block.opcode := by
    intro j
    obtain ⟨decoder, b, mem, op⟩ := owners _ (List.getElem_mem _)
    obtain ⟨index, get⟩ := List.mem_iff_getElem?.mp mem
    exact ⟨index, b, get, op, op ▸ decoder⟩
  choose index block get op decoder using found
  let base : PrologueInput shape := ⟨fun _ => 0, fun _ => 0, fun _ _ _ => 0, fun _ _ => 0⟩
  let values := fun j => decoderProjection (block j).opcode (block j).logCapacity
    (sources.records (index j)) (base.piece j)
  refine ⟨⟨values, fun _ => 0, fun _ _ _ => 0, fun _ _ => 0⟩, checks,
    fun j => ⟨index j, block j, get j, op j, decoder j, rfl⟩, ?_⟩
  intro _ _ _
  simp

/-- The one-hot chunks of a sheet move along equal trace lengths and widths. -/
private theorem chunks_reindex {a : Verifier.Admitted} {t : ℕ}
    {widths : Protocol.Layout.ChunkWidths}
    (time : t = a.logT) (same : widths = a.widths) (sheet : Fin (2 ^ t) → Fin 256 → Bool)
    (hot : ChunksOneHot widths fun j c => (Protocol.Tables.ofBool (sheet j c) : F128)) :
    ChunksOneHot a.widths
      (fieldTable (admitted := a) fun j => sheet (Fin.cast (congrArg (2 ^ ·) time.symm) j)) := by
  subst t widths
  exact hot

section Reader

variable {s : Spec.Epoch1.Shape} (on : s.placement.integer ≠ none) (π : ℕ → ℕ)
    (i : Spec.Epoch1.Instance s)
    (sheets : s.Sheets)

/-- **One-hot chunks select the position and bytecode row.** An agreeing reading supplies the
packed advice words. These are three premises of `reading_record`. The caller still supplies
the pointer digits and the class membership.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem reader_premises (chunks : ChunksHold i sheets) (r : ReaderReading on π i sheets) :
    let k := PublicVerifier.input on i
    PositionSelected (fieldTable ((readerBridge on i π).trace r.1.data)) ∧
      BytecodeSelected (readerBridge on i π) r.1.data ∧
      ∀ op j, j < k.u.layout.layout.counts op → r.1.witness.advice r.1.data op j =
        k.u.packing.placement.advice
          ((SparseReport.selected k.u k.v k.a).queries.original.f r.1.data) op j := by
  intro k
  have trace := reader_trace on π i sheets r r.1.data r.2.1
  have hot : ChunksOneHot (readerBridge on i π).admitted.widths
      (fieldTable ((readerBridge on i π).trace r.1.data)) := by
    rw [trace]
    exact chunks_reindex (a := (readerBridge on i π).admitted) r.1.logT.symm r.1.widths.symm
      (sheets ⟨0, Nat.two_pow_pos _⟩) chunks
  refine ⟨(selected_chunks _ _ hot).1, (selected_chunks _ _ hot).2, ?_⟩
  intro op j live
  refine (r.2.2.2.2 op j).trans ?_
  rw [r.2.1]
  change ((packedPlan k.u.packing).recordsOf (k.read sheets) op j).advice = _
  rw [MachineProofs.packed_native k.u.packing _ op j live]
  rfl

variable {π} {i} {sheets}

/-- **The packed integer equations give the integer equations of a reading.** The premises
are the one-hot chunks, the pointer digits and class membership.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem arithmetic_of_packed (chunks : ChunksHold i sheets) (r : ReaderReading on π i sheets)
    (pointers : r.1.Pointers) (member : r.1.Membership)
    (equations : let k := PublicVerifier.input on i
      IntegerEquationsHold (packedPlan k.u.packing).system
        ((packedPlan k.u.packing).witnessBits (k.read sheets))) :
    r.1.Arithmetic := by
  let k := PublicVerifier.input on i
  obtain ⟨positions, selected, advice⟩ := reader_premises on π i sheets chunks r
  exact reading_arithmetic k.host.commitment (k.u.admitted k.v) r.1.witness r.1.data pointers
    positions selected member advice r.2.2.1 (by rw [r.2.1]; exact equations)

/-- **The packed record checks give the sparse relations of a reading.** The checks may use
any shape with the class blocks of the layout. The premises are the one-hot chunks, the
pointer digits and class membership.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem sparse_of_packed (chunks : ChunksHold i sheets) (r : ReaderReading on π i sheets)
    (pointers : r.1.Pointers) (member : r.1.Membership) {shape : SparseShape}
    (blocks : shape.blocks = (PublicVerifier.input on i).u.layout.layout.classBlocks)
    (table : ℕ → SparseField)
    (checks : let k := PublicVerifier.input on i
      shape.RecordChecksHold
        ((packedPlan k.u.packing).sparseSources (k.read sheets) shape table)) :
    r.1.Sparse := by
  let k := PublicVerifier.input on i
  obtain ⟨positions, selected, advice⟩ := reader_premises on π i sheets chunks r
  have owners : ∀ d ∈ r.1.witness.sparse.decoderPieces,
      SparseShape.hasDecoder d.opcode ∧
        ∃ b ∈ r.1.witness.sparse.blocks, b.opcode = d.opcode := by
    rw [r.2.2.2.1]
    exact fun _ piece => LeafProof.decoder_owner k.sparse piece
  exact relations_of_checks owners (reading_checks k.host.commitment (k.u.admitted k.v)
    r.1.witness r.1.data pointers positions selected member advice blocks
    (r.1.witness.blocks.trans (congrArg MLayout.classBlocks r.2.2.1)) table
    (by rw [r.2.1]; exact checks) _ rfl)

end Reader

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction
