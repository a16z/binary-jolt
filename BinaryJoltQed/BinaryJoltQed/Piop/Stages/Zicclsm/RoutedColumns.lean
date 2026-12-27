import BinaryJoltQed.Piop.Stages.Zicclsm.LaneRows
import BinaryJoltQed.Constraints.Run.Proofs.Statements

/-!
# The mask-2 routing identity at each cycle

`Constraints.Run.Routing.column` proves the routing identity for the sources of a record list.
The mask-2 sources read the decoded records through a `StraddleReading` instead: a count per
family and cycle, and an increment per RAM word, bit and cycle. No record list gives that
reading directly, since no straddle record changes bits 0-7 of RAM word 0. This file applies
`Routing.column` one cycle `j` at a time instead, with

* public rows whose initial RAM already holds the increments of the cycles before `j`
  (`withInitialRam`), so that the RAM history read at `j` is the reading's history; and
* at most one load and one store record at `j`, both with zero increment, which carry the
  parity of the two record counts (`crossingParityRecords`).

Only the cycle-`j` column of the routed witness is compared, so the records and RAM chosen for
`j` need not agree with those of other cycles. Rust routes the witness in
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` (lines 461-474).

## Main definitions

* `withInitialRam`: public rows with the initial RAM replaced.
* `crossingParityRecords`: zero-increment records at one cycle with given family parities.
* `ZicclsmCyclesStored`: every cycle fetches a stored row (unproved premise).

## Main statements

* `zicclsmRoutedColumns_of_cycles`: `ZicclsmRoutedColumns` from Boolean counts and increments,
  one-hot chunks, a stored fetched row at every cycle and no crossing load without the load
  family.
* `zicclsmRoutedColumns_of_pre`, `straddleCyclesQuiet_of_zicclsmPre`: the same under
  `ZicclsmPre`, with the stored rows (`ZicclsmCyclesStored`) and the crossing loads as premises.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.Tables (ofBool ofBool_xor PublicRows logKRam logKBytecode)
open BinaryJoltQed.Rv64i (StraddleRecord)
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

/-- The public rows `pub` with initial RAM `M` and every other field unchanged. -/
def withInitialRam {a b : ℕ} (pub : PublicRows a b) (M : Fin (2 ^ a) → BitVec 64) :
    PublicRows a b :=
  { pub with initialRam := M }

/-- A row stored in `pub` is stored in `withInitialRam pub M`: `StoresRow` reads no RAM. -/
theorem storesRow_withInitialRam {a b : ℕ} {cfg : Bytecode.Configuration} {pub : PublicRows a b}
    {M : Fin (2 ^ a) → BitVec 64} {k : Fin (2 ^ b)} {row : BytecodeRow}
    (h : Constraints.Run.StoresRow cfg pub k row) :
    Constraints.Run.StoresRow cfg (withInitialRam pub M) k row :=
  ⟨h.valid, h.variant, h.shiftKind, h.accessKind, h.keyKind, h.branch, h.store, h.rs1_lt,
    h.rs2_lt, h.rd_lt, h.rs1, h.rs2, h.rd, h.imm, h.pcImm⟩

/-- A straddle record at `cycle` with old words and source zero, so with zero increment: an
`SD` at offset 1 when `store`, an `LD` at offset 1 otherwise. -/
def crossingParityRecord (cycle : ℕ) (store : Bool) : StraddleRecord where
  cycle := cycle
  kind := if store then .SD else .LD
  offset := 1
  straddling := by cases store <;> decide
  baseWord := 0
  oldLow := 0
  oldHigh := 0
  source := 0

/-- One zero-increment load record at `cycle` when `load` and one store record when `store`. -/
def crossingParityRecords (cycle : ℕ) (load store : Bool) : List StraddleRecord :=
  (if load then [crossingParityRecord cycle false] else []) ++
    (if store then [crossingParityRecord cycle true] else [])

section Records

variable {R : Type*} [CommRing R] {T : ℕ}

/-- The family counts of `crossingParityRecords` at their cycle are the two given bits. -/
theorem familyCount_crossingParityRecords (j : Fin T) (load store isStore : Bool) :
    Constraints.Run.familyCount (R := R) (crossingParityRecords j.val load store) isStore j =
      ofBool (if isStore then store else load) := by
  cases load <;> cases store <;> cases isStore <;>
    simp [Constraints.Run.familyCount, crossingParityRecords, crossingParityRecord,
      StraddleRecord.recordsAt, ofBool, Bytecode.AccessKind.isStore]

/-- At every other cycle `crossingParityRecords` adds no increment. -/
theorem recordIncrement_crossingParityRecords {widths : Layout.ChunkWidths} (cycle : ℕ)
    (load store : Bool) (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (l : Fin T)
    (h : l.val ≠ cycle) :
    Constraints.Run.recordIncrement (R := R) widths (crossingParityRecords cycle load store) k i l =
      0 := by
  have ne : (cycle == l.val) = false := beq_eq_false_iff_ne.mpr (Ne.symm h)
  cases load <;> cases store <;>
    simp [Constraints.Run.recordIncrement, crossingParityRecords, crossingParityRecord,
      StraddleRecord.recordsAt, ne]

end Records

/-- A finite sum of Boolean field elements is Boolean in characteristic two. -/
theorem sum_ofBool_exists {ι : Type*} (s : Finset ι) (f : ι → F128)
    (h : ∀ i, ∃ b, f i = ofBool b) : ∃ b, ∑ i ∈ s, f i = ofBool b := by
  classical
  refine Finset.induction_on s ⟨false, by simp [ofBool]⟩ ?_
  intro a s ha ih
  obtain ⟨b, hb⟩ := ih
  obtain ⟨c, hc⟩ := h a
  exact ⟨c ^^ b, by rw [Finset.sum_insert ha, hc, hb, ofBool_xor]⟩

variable {adm : ZicclsmAdmitted}

/-- **The mask-2 routing identity from per-cycle facts.** If every record count and record
increment of the reading `R` is Boolean, every chunk is one-hot, every cycle fetches a stored
row, and without the load family no cycle fetches a crossing load, then `ZicclsmRoutedColumns`
holds. At cycle `j` the proof applies `Constraints.Run.Routing.column` to
`crossingParityRecords` and to the public rows whose initial RAM is XORed with the increments of
the cycles before `j`. -/
theorem zicclsmRoutedColumns_of_cycles {bits : adm.layout.BitTable}
    {R : StraddleReading adm.layout}
    (countBit : ∀ family j, ∃ b, R.count family j = ofBool b)
    (incBit : ∀ k i j, ∃ b, R.increment k i j = ofBool b)
    (chunks : ChunksOneHot adm.widths (bitsField bits))
    (stored : ∀ j, ∃ (k : Fin (2 ^ logKBytecode adm.widths)) (row : BytecodeRow),
      Layout.bytecodeIndex adm.widths (bits j) = k.val ∧
        Constraints.Run.StoresRow zicclsmConfiguration adm.pub k row)
    (admitted : Constraints.Run.CrossingLoadsAdmitted zicclsmConfiguration
      adm.occupancy.hasLoad bits adm.widths adm.pub) :
    ZicclsmRoutedColumns adm bits R := by
  intro j
  obtain ⟨bl, hl⟩ := countBit .load j
  obtain ⟨bs, hs⟩ := countBit .store j
  have sumBit : ∀ k i, ∃ b, (∑ l : Fin (2 ^ adm.layout.logT),
      (if l < j then (1 : F128) else 0) * R.increment k i l) = ofBool b := by
    intro k i
    refine sum_ofBool_exists _ _ fun l => ?_
    split_ifs
    · simpa only [one_mul] using incBit k i l
    · exact ⟨false, by simp [ofBool]⟩
  choose D hD using sumBit
  let pub' := withInitialRam adm.pub fun k => adm.pub.initialRam k ^^^ BitVec.ofFnLE (D k)
  let rs := crossingParityRecords j.val bl bs
  let bits' : Fin (2 ^ adm.layout.logT) → Fin 256 → F128 := fun t y => ofBool (bits t y)
  have ram (k : Fin (2 ^ logKRam adm.widths)) (i : Fin 64) :
      zicclsmRamVal adm bits R k i j = Constraints.Run.ramVal adm.widths bits' rs pub' k i j := by
    have none (l : Fin (2 ^ adm.layout.logT)) : (if l < j then (1 : F128) else 0) *
        Constraints.Run.recordIncrement adm.widths rs k i l = 0 := by
      by_cases hlj : l < j
      · rw [recordIncrement_crossingParityRecords _ _ _ _ _ _ (Fin.val_ne_of_ne (ne_of_lt hlj)),
          mul_zero]
      · simp only [hlj, ↓reduceIte, zero_mul]
    have init : (Tables.initialRam adm.widths pub' k i : F128) =
        Tables.initialRam adm.widths adm.pub k i + ofBool (D k i) := by
      simp only [Tables.initialRam, Tables.wordBit, pub', withInitialRam, BitVec.getLsbD_xor,
        BitVec.getLsbD_ofFnLE, Fin.is_lt, dite_true, ofBool_xor]
    simp only [zicclsmRamVal, Constraints.Run.ramVal, none, Finset.sum_const_zero, add_zero,
      Tables.ramVal, hD, init]
    rw [add_right_comm]
    rfl
  have src (r : Tables.LaneRouter)
      (s : Fin (2 ^ Constraints.Run.sourceBits zicclsmConfiguration.zicclsm r)) :
      zicclsmSource adm bits R r s j = Constraints.Run.source adm.widths bits' rs pub'
        zicclsmConfiguration.zicclsm adm.occupancy.hasLoad r s j := by
    cases r with
    | variant =>
      simp only [zicclsmSource, Constraints.Run.source, rs, familyCount_crossingParityRecords,
        hl, hs, Bool.false_eq_true, ↓reduceIte]
      rfl
    | memory =>
      simp only [zicclsmSource, Constraints.Run.source, zicclsmRamRead, Constraints.Run.ramRead,
        ram]
      rfl
    | shift => rfl
    | compare => rfl
    | branch => rfl
  have witness (c : Fin 448) : zicclsmLaneWitness adm bits R c j =
      Constraints.Run.routedWitness adm.widths bits' rs pub' (zicclsmRoutes adm) c j := by
    simp only [zicclsmLaneWitness, Constraints.Run.routedWitness, src]
    rfl
  obtain ⟨k, row, idx, st⟩ := stored j
  have col (c : Fin 448) := Constraints.Run.Routing.column (F := F128) bits adm.widths rs pub' j
    adm.lowestAddress.toBitVec zicclsmConfiguration adm.occupancy.hasLoad
    Constraints.Run.recordIncrement_eq rfl
    (Constraints.Run.hot_of_embed bits adm.widths (fun _ _ => rfl) chunks j)
    ⟨k, row, idx, storesRow_withInitialRam st⟩ c (Or.inr fun h => admitted h j)
  have corr : Constraints.Run.crossingCorrection (R := F128) zicclsmConfiguration bits adm.widths
      rs pub' j = ofBool (Constraints.Run.crossingBit zicclsmConfiguration bits adm.widths
        adm.pub j ^^ (bl ^^ bs)) := by
    simp only [Constraints.Run.crossingCorrection, rs, familyCount_crossingParityRecords,
      Bool.false_eq_true, ↓reduceIte, ofBool_xor]
    rw [add_assoc]
    rfl
  refine ⟨Constraints.Run.laneBase rs bits adm.widths pub' j,
    Constraints.Run.crossingBit zicclsmConfiguration bits adm.widths adm.pub j ^^ (bl ^^ bs),
    (col 0).2 rfl, fun c _ => ?_⟩
  refine (witness c).trans ((col c).1.trans ?_)
  rw [corr]
  rfl

/-- A list sum of Boolean field elements is Boolean in characteristic two. -/
theorem list_sum_ofBool_exists (l : List F128) (h : ∀ x ∈ l, ∃ b, x = ofBool b) :
    ∃ b, l.sum = ofBool b := by
  induction l with
  | nil => exact ⟨false, by simp [ofBool]⟩
  | cons x l ih =>
    obtain ⟨b, hb⟩ := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    obtain ⟨c, hc⟩ := h x (by simp)
    exact ⟨c ^^ b, by rw [List.sum_cons, hc, hb, ofBool_xor]⟩

/-- **The record counts of the decoded reading are Boolean**: each count is a sum of indicators
$[\sigma(g) = j]$, which is $0$ or $1$ in characteristic two. -/
theorem readingOf_count_bit (adm : ZicclsmAdmitted) (rows : StraddleRows) (family : Straddle.Family)
    (j : Fin (2 ^ adm.layout.logT)) : ∃ b, (adm.readingOf rows).count family j = ofBool b := by
  simp only [ZicclsmAdmitted.readingOf]
  split_ifs
  · simp only [KeyLink.countTable, KeyLink.pushWeight, VirtualOperands.RecordTable.push]
    refine sum_ofBool_exists _ _ fun g => ?_
    split_ifs
    · exact ⟨true, by simp [ofBool]⟩
    · exact ⟨false, by simp [ofBool]⟩
  · exact ⟨false, by simp [ofBool]⟩

/-- **The record increments of the decoded reading are Boolean**: each is a sum of increment
bits of the store rows at the cycle (`rowIncrement`). -/
theorem readingOf_increment_bit (adm : ZicclsmAdmitted) (rows : StraddleRows)
    (k : Fin (2 ^ adm.layout.logKRam)) (i : Fin 64) (j : Fin (2 ^ adm.layout.logT)) :
    ∃ b, (adm.readingOf rows).increment k i j = ofBool b := by
  simp only [ZicclsmAdmitted.readingOf]
  split_ifs
  · refine list_sum_ofBool_exists _ fun x hx => ?_
    obtain ⟨g, _, rfl⟩ := List.mem_map.mp hx
    unfold rowIncrement
    split_ifs
    · exact ⟨_, rfl⟩
    · exact ⟨_, rfl⟩
    · exact ⟨false, by simp [ofBool]⟩
  · exact ⟨false, by simp [ofBool]⟩

/-- **Every cycle fetches a stored row** (unproved premise): at every cycle the bytecode chunks
select a public row `k` that stores some bytecode row under mask 2. The vanishing residual makes
the fetched row valid (`Constraints.Run.validSelection`); what is not proved yet is that a valid
row of `RowsEncoded` public rows stores a bytecode row, which Rust's codec gives
(`crates/binary-jolt-arith/src/codec.rs::Codec::encode`). -/
def ZicclsmCyclesStored (adm : ZicclsmAdmitted) (bits : adm.layout.BitTable) : Prop :=
  ∀ j, ∃ (k : Fin (2 ^ logKBytecode adm.widths)) (row : BytecodeRow),
    Layout.bytecodeIndex adm.widths (bits j) = k.val ∧
      Constraints.Run.StoresRow zicclsmConfiguration adm.pub k row

variable {O : OracleBundle} (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The mask-2 routing identity under the input claims of the Zicclsm PIOP**, given that every
cycle fetches a stored row (`ZicclsmCyclesStored`) and that without the load family no cycle
fetches a crossing load (`Constraints.Run.CrossingLoadsAdmitted`). The counts and increments of
the decoded reading are Boolean, and one-hot chunks are a conjunct of `ZicclsmNativePre`. -/
theorem zicclsmRoutedColumns_of_pre (d : O.Data) (pre : ZicclsmPre adm view bitsOf d)
    (stored : ZicclsmCyclesStored adm (bitsOf d))
    (admitted : Constraints.Run.CrossingLoadsAdmitted zicclsmConfiguration
      adm.occupancy.hasLoad (bitsOf d) adm.widths adm.pub) :
    ZicclsmRoutedColumns adm (bitsOf d) (adm.readingOf (adm.straddleRowsOf view d)) :=
  zicclsmRoutedColumns_of_cycles (readingOf_count_bit adm _) (readingOf_increment_bit adm _)
    pre.1.2.2.2.2.1 stored admitted

/-- **No native store change at a straddling cycle under the input claims of the Zicclsm
PIOP**, given `ZicclsmCyclesStored` and `Constraints.Run.CrossingLoadsAdmitted`. -/
theorem straddleCyclesQuiet_of_zicclsmPre (d : O.Data) (pre : ZicclsmPre adm view bitsOf d)
    (stored : ZicclsmCyclesStored adm (bitsOf d))
    (admitted : Constraints.Run.CrossingLoadsAdmitted zicclsmConfiguration
      adm.occupancy.hasLoad (bitsOf d) adm.widths adm.pub) :
    StraddleCyclesQuiet adm (bitsOf d) :=
  straddleCyclesQuiet_of_routedColumns view bitsOf d pre
    (zicclsmRoutedColumns_of_pre view bitsOf d pre stored admitted)

end BinaryJoltQed.Piop.Stages
