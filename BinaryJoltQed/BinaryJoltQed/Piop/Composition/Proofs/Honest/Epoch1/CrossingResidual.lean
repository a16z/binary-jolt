import BinaryJoltQed.Constraints.Run.Proofs.Statements.Epoch1

/-!
# Committed crossing records and the routed lane residual

Two facts shared by the honest machine proofs with active crossing records, both with and
without an M reservation. Clearing the source of every load record keeps an honest encoding
honest, because a load's agreement, family, result and update do not read its source. The
parity of the reconstructed records cancels the crossing correction in the routed outer witness.

## Main results

* `honestEncoding_committed`: the committed parts of honest records stay honest.
* `routed_lane_residual`: the routed outer witness has zero lane residual.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Verifier.Transcript (F128)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open Rv64i (StraddleRecord)
open Constraints.Run (MRecord)
open Constraints.Run.Epoch1 (CrossingRow laneWitness crossingCorrection familyCount_eq
  routedWitness LaneRowsHold RoutedWitnessIdentity StraddleRecordsHold)

section Encoding

open Constraints.Run (HonestEncoding IntegerEncoder)
open Rv64i (Program Window State)

variable {cfg : Bytecode.Configuration} {widths : ChunkWidths}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {prog : Program}
    {w : Window (2 ^ logKRam widths)} {encode : IntegerEncoder}
    {straddle : List StraddleRecord} {integer : List MRecord}

/-- **The committed parts of honest records stay honest.** Setting the source of every load
record to zero (`StraddleRecord.committed`) keeps an honest witness honest: a load's agreement,
family, result and update do not read its source. -/
theorem honestEncoding_committed {σ₀ : State (2 ^ logKRam widths)} {T : ℕ}
    {table : Fin T → Fin 256 → Bool}
    (honest : HonestEncoding cfg encode widths pub prog w σ₀ T table straddle integer) :
    HonestEncoding cfg encode widths pub prog w σ₀ T table
      (straddle.map StraddleRecord.committed) integer := by
  have cycle (r : StraddleRecord) : r.committed.cycle = r.cycle := by
    unfold StraddleRecord.committed
    split <;> rfl
  refine ⟨?_, ?_, honest.integerInTrace⟩
  · intro j σ before
    obtain ⟨i, bc, base, parts, fetch, lower, ob, lane, int, row, m, records⟩ :=
      honest.cycles j σ before
    refine ⟨i, bc, base, parts, fetch, lower, ob, lane, int, row, m, ?_⟩
    have atCycle : StraddleRecord.recordsAt (straddle.map StraddleRecord.committed) j.val =
        (StraddleRecord.recordsAt straddle j.val).map StraddleRecord.committed := by
      simp only [StraddleRecord.recordsAt, List.filter_map, Function.comp_def, cycle]
    rw [atCycle]
    split at records
    · obtain ⟨r, only, family, agree⟩ := records
      rw [only]
      refine ⟨r.committed, rfl, ?_⟩
      unfold StraddleRecord.committed
      split
      · exact ⟨family, agree⟩
      · rename_i load
        exact ⟨family, agree.kind, agree.baseWord, agree.offset, agree.inside, agree.oldLow,
          agree.oldHigh, fun h => (load h).elim, agree.result⟩
    · simp only [records, List.map_nil]
  · intro record mem
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp mem
    rw [cycle]
    exact honest.straddleInTrace r hr

end Encoding

/-- **Record parity cancels the crossing correction.** When the lane rows hold, the routed
witness agrees with the lane witness off the correction, and the reconstructed crossing records
satisfy their equations, the routed outer witness has zero lane residual at every row and cycle.
At each cycle the number of reconstructed records has the parity of the crossing bit, so the two
routed family counts add to zero in characteristic two. -/
theorem routed_lane_residual {t : ℕ} {cfg : Bytecode.Configuration} {w : ChunkWidths}
    {pub : PublicRows (logKRam w) (logKBytecode w)} {low : Rv64i.Word}
    {rt : Constraints.Run.ConfiguredRoutes cfg} {bits : Fin t → Fin 256 → F128}
    {rs : List CrossingRow} (lanes : LaneRowsHold cfg w bits rs pub low)
    (routing : RoutedWitnessIdentity cfg w bits rs pub low rt)
    (checked : StraddleRecordsHold cfg w bits rs pub) :
    ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (routedWitness w bits rs pub rt) row cycle = 0 := by
  obtain ⟨B, embed, holds⟩ := lanes
  obtain ⟨C, embed', identity⟩ := routing
  obtain ⟨valid, _, D, embed'', _, obligations⟩ := checked
  cases Constraints.Run.embedded_unique embed embed'
  cases Constraints.Run.embedded_unique embed embed''
  intro row j
  have parity : (StraddleRecord.recordsAt (Constraints.Run.Epoch1.records B w pub rs) j.val).length
      % 2 = (Constraints.Run.crossingBit cfg B w pub j).toNat := (obligations j).parity
  have zero : crossingCorrection (R := F128) cfg B w rs pub j = 0 := by
    unfold crossingCorrection
    split
    · rw [familyCount_eq B w pub rs valid, familyCount_eq B w pub rs valid, add_assoc,
        Constraints.Run.familyCount_sum, CharP.cast_eq_mod F128 2, parity]
      cases Constraints.Run.crossingBit cfg B w pub j <;> simp [ofBool, CharTwo.add_self_eq_zero]
    · rfl
  refine (Protocol.laneResidual_eq_residual _ (laneWitness rs B w pub cfg low j)
    j ?_ row).trans (holds j row)
  intro c hc
  rw [identity c hc j, zero, ite_self, add_zero]

end BinaryJoltQed.Piop.Composition.Epoch1
