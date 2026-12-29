import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Reports
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.LiveReads
import BinaryJoltQed.Piop.Stages.M.Bridge.MemberClaims

/-!
# The member steps' registration premises from the bridge's witness

The comparison and decoder steps meet the endpoint compiler's contract
(`M.comparisonStep_claimsAgree`, `M.decoderStep_claimsAgree`) under two premises: registration
accepts exactly the honest endpoint values on a record oracle (`RegistersHonestly`), and each
native pending claim holds on that oracle exactly when its registered claim holds at its slot
(`reads`). This file proves both from the bridge's arithmetic witness, for a record oracle that
agrees with the witness's live records (`Integer.Records.SparseOracle.Agrees`).

Registration follows from the record-level reports
`Integer.Records.SparseProof.comparison_report` and `decoder_report` once the oracle reads the
block's records (`Integer.Records.SparseProof.BlockRead`), which the witness gives for each block of its sparse shape (`blockRead_of_witness`). For `reads`,
every pending claim of a member is a padded column claim (`ColumnEntry`); when the compiler places
it at an endpoint of its own opcode and source (`SlotSourceMatches`,
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:49-56`), the registered claim reads the
same live records as the oracle (`MachineProofs.endpointReadsLive_of_witness`). A flag column reads
bit zero only, so the comparison of the two reads is weighted (`linear_holds_iff_weighted`).

## Main definitions

* `MachineProofs.columnSource`: the bridge source of a native record column.
* `MachineProofs.ColumnEntry`: a pending claim is a padded claim on one record column.
* `MachineProofs.SlotSourceMatches`: an endpoint slot has the claim's opcode and source.

## Main statements

* `MachineProofs.blockRead_of_witness`: an oracle that agrees with the witness reads each block.
* `MachineProofs.comparison_registersHonestly`, `decoder_registersHonestly`: registration accepts
  exactly the honest endpoint values.
* `MachineProofs.entry_reads`: a native column claim holds on the oracle exactly when its
  registered claim holds at a matching slot.
* `MachineProofs.comparison_reads`, `decoder_reads`: the `reads` premises of the member steps.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Verifier.Transcript Records Protocol Protocol.Tables
open Records.SparseProof (BlockRead columnBit comparison_report decoder_report read_block)
open Stages (DecoderBlock DecoderInput DecoderOutput comparisonStep decoderStep)
open Stages.M (EndpointReadsLive RegisteredClaim ComparisonBlock nativeClaim NativeClaimsHold
  OffSlotHold)

variable {O : OracleBundle} {view : BridgeView O}

/-- **The bridge source of a native record column**: the register words `rs1`, `rs2` and `rd`,
the three flags on their native cells, and the position digits on their one-hot cells; the advice
word has no native source. Rust maps a word with `word_source`
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:49-56`) and the comparison flags
directly (`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:199-223`). -/
def columnSource : SparseColumn → Option SourceId
  | .word .rs1 => some .rs1
  | .word .rs2 => some .rs2
  | .word .rd => some .rdOut
  | .word .advice => none
  | .flag .zeroDivisor => some .shouldBranch
  | .flag .overflow => some .jalrLowBit
  | .flag .keysDiffer => some .keysDiffer
  | .position digit => some (.positionOneHot digit)

/-- **A pending claim is a padded claim on one record column** of opcode `op` at live count
`live` (`registerColumn`), whose bit table vanishes off bit zero when the column is a flag.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:66-106` (`word`) -/
def ColumnEntry (op : MOpcode) (live : ℕ) (p : SparsePending) : Prop :=
  ∃ (m : ℕ) (record : Fin m → SparseField) (column : SparseColumn) (table : Fin 64 → SparseField)
    (reported : SparseField), p = registerColumn op live record column table reported ∧
    ∀ f, column = .flag f → ∀ b : Fin 64, b.val ≠ 0 → table b = 0

/-- **Slot `k` has the claim's opcode and source**: the endpoint at `k` is on the claim's opcode
and on the bridge source of its column. The endpoint compiler places each native claim so
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:89-98`). -/
def SlotSourceMatches (view : BridgeView O) (k : Fin view.registration.endpointCount) :
    SparsePending → Prop
  | .linear op column _ _ _ => (view.registration.endpoint k).opcode = op ∧
      columnSource column = some (view.registration.endpoint k).source
  | .auxiliary .. => False

/-- **An oracle that agrees with the witness reads each block of its sparse shape**: the records
`r` of the block at position `idx`, the witness's live records padded with the dummy past the
live count, are the block's records on the oracle (`fit`: the live count fits the capacity,
`crates/binary-jolt-verifier/src/bitz/sparse.rs:307-315`). -/
theorem blockRead_of_witness (witness : ArithmeticWitness view) {oracle : SparseOracle}
    {d : O.Data} (agrees : oracle.Agrees witness.sparse (witness.sources d)) {idx : ℕ} {b : Block}
    (lookup : witness.sparse.blocks[idx]? = some b) (fit : b.records ≤ 2 ^ b.logCapacity)
    {r : ℕ → MRecord} (records_eq : ∀ i, r i = recordAt (fun _ => b.records) (witness.live d)
      b.opcode i) :
    BlockRead oracle b r := by
  have read := read_block agrees lookup fit
  have same : (witness.sources d).records idx = r := by
    funext i
    rw [records_eq, SparseSources.records, lookup]
    rfl
  rwa [same] at read

/-- **Registration of a comparison accepts exactly the honest endpoint values** on an oracle that
reads the block's records (`Integer.Records.SparseProof.comparison_report`).
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:199-223` -/
theorem comparison_registersHonestly (block : ComparisonBlock O) {oracle : SparseOracle}
    {d : O.Data} {offset : ℕ}
    (read : BlockRead oracle ⟨block.opcode, block.live, block.logCapacity, offset⟩
      (block.records d)) :
    block.RegistersHonestly oracle d :=
  fun o => comparison_report read 0 0 0 0 o.point o.endpoints

/-- **Registration of a decoder accepts exactly the honest endpoint values** on an oracle that
reads the block's records (`Integer.Records.SparseProof.decoder_report`).
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
theorem decoder_registersHonestly (B : DecoderBlock O) {oracle : SparseOracle} {d : O.Data}
    {offset : ℕ} (read : BlockRead oracle ⟨B.op, B.live, B.logCapacity, offset⟩ (B.records d)) :
    B.RegistersHonestly oracle d :=
  fun y => decoder_report read (B.pieces y.input) y.point y.values

/-- **A column claim reads the same bits as its bridge source where its table does not vanish**:
for a column with bridge source `s`, the column's bit `b` of record `r`, weighted by the table, is
the source's bit weighted by the table. A flag column reads bit zero only, and its table vanishes
off bit zero (`flag`). -/
theorem table_mul_columnBit {column : SparseColumn} {s : SourceId}
    (source : columnSource column = some s) {table : Fin 64 → SparseField}
    (flag : ∀ f, column = .flag f → ∀ b : Fin 64, b.val ≠ 0 → table b = 0) (r : MRecord)
    (b : Fin 64) : table b * columnBit r b column = table b * sourceBit r s b := by
  cases column with
  | word w =>
    cases w <;> simp only [columnSource, reduceCtorEq, Option.some.injEq] at source <;>
      subst source <;>
      simp only [columnBit, sourceBit, MRecord.word, BitVec.testBit_toNat]
  | flag f =>
    by_cases hb : b.val = 0
    · cases f <;> simp only [columnSource, Option.some.injEq] at source <;> subst source <;>
        simp only [columnBit, sourceBit, MRecord.flag, hb, ↓reduceIte]
    · rw [flag f rfl b hb, zero_mul, zero_mul]
  | position digit =>
    simp only [columnSource, Option.some.injEq] at source
    subst source
    congr 1
    simp only [columnBit, sourceBit, slice, boolField, decide_eq_true_eq, pow_mul]
    norm_num [eq_comm]

/-- **A pending claim holds on the oracle exactly when its registered claim holds at slot `k`**,
when the claim at `k` reads the first `n` records `live i` through `bitOf` (`EndpointReadsLive`)
and the oracle's bits of the claim's column agree with those bits wherever the weight does not
vanish (`agree`). The weighted form of `M.linear_holds_iff`. -/
theorem linear_holds_iff_weighted {op : MOpcode} {column : SparseColumn} {n : ℕ}
    {weight : ℕ → Fin 64 → F128} {value : F128} {oracle : SparseOracle}
    {k : Fin view.registration.endpointCount} {bitOf : MRecord → Fin (2 ^ wordBits) → F128}
    {live : ℕ → MRecord} {d : O.Data} (reads : EndpointReadsLive view k bitOf live n d)
    (agree : ∀ i < n, ∀ b, weight i b * oracle.bit op i b column = weight i b * bitOf (live i) b) :
    (SparsePending.linear op column n weight value).Holds oracle ↔
      (⟨weight, value⟩ : RegisteredClaim).HoldsAt view k d := by
  unfold SparsePending.Holds Stages.M.RegisteredClaim.HoldsAt
  rw [reads]
  refine Eq.congr_right (Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun b _ => ?_)
  exact agree i (Finset.mem_range.mp hi) b

/-- A claim on a column other than the advice word is native, with its own weight and value. -/
theorem nativeClaim_linear {op : MOpcode} {column : SparseColumn} {n : ℕ}
    {weight : ℕ → Fin 64 → SparseField} {value : SparseField} (h : column ≠ .word .advice) :
    nativeClaim (.linear op column n weight value) = some ⟨weight, value⟩ := by
  cases column with
  | word w => cases w <;> first | rfl | exact absurd rfl h
  | flag => rfl
  | position => rfl

/-- **A native column claim holds on the oracle exactly when its registered claim holds at a
matching slot**: for a padded column claim of a block (`entry`) whose registered claim is `R`,
placed at a slot of its own opcode and source (`placed`), on an oracle that reads the block's
records (`read`), which are the witness's live records below the live count (`live_eq`), the
count the bridge places (`counts_eq`), with one-hot pointers and selected positions.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:66-106` -/
theorem entry_reads (witness : ArithmeticWitness view) {d : O.Data}
    (hot : view.pointer.OneHot view.live d)
    (positions : PositionSelected (fieldTable (view.trace d))) {oracle : SparseOracle} {b : Block}
    {r : ℕ → MRecord} (read : BlockRead oracle b r)
    (live_eq : ∀ i < b.records, r i = witness.live d b.opcode i)
    (counts_eq : witness.layout.counts b.opcode = b.records) {p : SparsePending}
    (entry : ColumnEntry b.opcode b.records p) {R : RegisteredClaim}
    (native : nativeClaim p = some R) {k : Fin view.registration.endpointCount}
    (placed : SlotSourceMatches view k p) :
    p.Holds oracle ↔ R.HoldsAt view k d := by
  obtain ⟨m, record, column, table, reported, rfl, flag⟩ := entry
  by_cases advice : column = .word .advice
  · subst advice
    exact absurd native
      (by simp only [registerColumn, nativeClaim, reduceCtorEq, not_false_eq_true])
  obtain ⟨value, linear⟩ : ∃ value, registerColumn b.opcode b.records record column table reported =
      .linear b.opcode column b.records (fun i bit => cubeWeight record i * table bit) value :=
    ⟨_, by simp only [registerColumn, advice, false_and, ↓reduceIte]; rfl⟩
  rw [linear] at native placed ⊢
  rw [nativeClaim_linear advice, Option.some.injEq] at native
  subst native
  obtain ⟨opcode_eq, source⟩ := placed
  have reads := endpointReadsLive_of_witness witness hot positions k (by
    rcases column with (_ | _ | _ | _) | (_ | _ | _) | _ <;>
      simp only [columnSource, Option.some.injEq, reduceCtorEq] at source <;> rw [← source] <;>
      trivial)
  rw [opcode_eq, counts_eq] at reads
  refine linear_holds_iff_weighted reads fun i hi bit => ?_
  rw [read.live i hi bit column, ← live_eq i hi, mul_assoc, mul_assoc,
    table_mul_columnBit source flag]

/-- **The position claims are padded column claims** of the block's opcode at its live count, one
per digit, on the position column. `crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:239` -/
theorem registerPositions_entries (op : MOpcode) (live : ℕ) {m : ℕ} (record : Fin m → SparseField)
    (positionPoint : Fin 6 → SparseField) (low high : SparseField) :
    ∀ p ∈ registerPositions op live record positionPoint low high, ColumnEntry op live p := by
  intro p hp
  obtain ⟨digit, rfl⟩ := List.mem_ofFn.mp hp
  exact ⟨_, _, _, _, _, rfl, fun _ h => by cases h⟩

/-- **Every pending claim of a comparison is a padded column claim** of its opcode at its live
count: the three keys on record words, the two flags with a table at bit zero, the divisor sign of
a signed target and the two position digits.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:199-223` -/
theorem registerComparison_entries (op : MOpcode) (live : ℕ) (comparison : Comparison) {m : ℕ}
    (point : Fin (12 + m) → SparseField)
    (reported : Fin comparison.target.endpointCount → SparseField) :
    ∀ p ∈ registerComparison (logCapacity := m) op live comparison point reported,
      ColumnEntry op live p := by
  have key : ∀ key bitPoint v,
      ColumnEntry op live (registerKey op live (subPoint point 12 m) key bitPoint v) := by
    intro key bitPoint v
    cases key <;> exact ⟨_, _, _, _, _, rfl, fun _ h => by cases h⟩
  have scalar : ∀ f v, ColumnEntry op live (registerColumn op live (subPoint point 12 m)
      (.flag f) (fun bit => if bit.val = 0 then 1 else 0) v) :=
    fun _ _ => ⟨_, _, _, _, _, rfl, fun _ _ _ hb => by simp only [hb, ↓reduceIte]⟩
  intro p hp
  simp only [registerComparison, List.mem_append, List.mem_cons, List.mem_nil_iff,
    or_false] at hp
  rcases hp with ((rfl | rfl | rfl | rfl | rfl) | sign) | position
  · exact key ..
  · exact key ..
  · exact key ..
  · exact scalar ..
  · exact scalar ..
  · split at sign
    · cases sign
    · rw [List.mem_singleton] at sign
      subst sign
      exact ⟨_, _, _, _, _, rfl, fun _ h => by cases h⟩
  · exact registerPositions_entries op live _ _ _ _ p position

/-- **Every pending claim of a decoder is a padded column claim** of its opcode at its live count:
the masked advice bits, then the two position digits.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
theorem registerDecoder_entries (op : MOpcode) (live : ℕ) {m bits : ℕ}
    (point : Fin (bits + 6 + m) → SparseField) (reported : Fin 3 → SparseField) :
    ∀ p ∈ registerDecoder (logCapacity := m) (bitVariables := bits) op live point reported,
      ColumnEntry op live p := by
  intro p hp
  simp only [registerDecoder, List.mem_cons] at hp
  rcases hp with rfl | position
  · exact ⟨_, _, _, _, _, rfl, fun _ h => by cases h⟩
  · exact registerPositions_entries op live _ _ _ _ p position

/-- A block's records padded past its live count agree with the witness's live records below it. -/
theorem recordAt_of_live {count : ℕ} {op : MOpcode} {d : O.Data} {witness : ArithmeticWitness view}
    {r : ℕ → MRecord} (records_eq : ∀ i, r i = recordAt (fun _ => count) (witness.live d) op i) :
    ∀ i < count, r i = witness.live d op i := fun i hi => by
  rw [records_eq, recordAt]
  simp only [hi, ↓reduceIte]

/-- **The comparison step's claims are its registered claims beside the advice claims, from the
bridge's witness**: on an oracle that agrees with the witness's live records (`agrees`), for a
comparison block that is block `idx` of the witness's sparse shape (`lookup`), whose live records
are the witness's (`live_eq`) at the count the bridge places (`counts_eq`) and fit its capacity
(`fit`), with one-hot pointers and selected positions, and with each native claim placed at a slot
of its own opcode and source (`placed`), the step's output claim holds exactly when the native
claims hold at their slots and the advice claims hold on the oracle. This discharges the premises
`RegistersHonestly` and `reads` of `M.comparisonStep_claimsAgree`.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:187-223` -/
theorem comparisonStep_claimsAgree_of_witness {X : Type} (block : ComparisonBlock O)
    (witness : ArithmeticWitness view) {d : O.Data} (hot : view.pointer.OneHot view.live d)
    (positions : PositionSelected (fieldTable (view.trace d))) {oracle : SparseOracle}
    (agrees : oracle.Agrees witness.sparse (witness.sources d)) {idx offset : ℕ}
    (lookup : witness.sparse.blocks[idx]? =
      some ⟨block.opcode, block.live, block.logCapacity, offset⟩)
    (fit : block.live ≤ 2 ^ block.logCapacity)
    (counts_eq : witness.layout.counts block.opcode = block.live)
    (live_eq : ∀ i < block.live,
      block.liveRecords d block.opcode i = witness.live d block.opcode i)
    (slot : ∀ o : block.Output, Fin (block.pending o).length → Fin view.registration.endpointCount)
    (placed : ∀ o j R, nativeClaim ((block.pending o).get j) = some R →
      SlotSourceMatches view (slot o j) ((block.pending o).get j))
    (x : X) (c : block.Draws) (o : block.Output) :
    ((comparisonStep (X := X) block).group.Post o d ∧
        (comparisonStep (X := X) block).Unhosted x c d) ↔
      NativeClaimsHold view (block.pending o) (slot o) d ∧
        OffSlotHold (block.pending o) oracle := by
  have records_eq : ∀ i, block.records d i =
      recordAt (fun _ => block.live) (witness.live d) block.opcode i := fun i => by
    unfold ComparisonBlock.records recordAt
    split_ifs with h
    · exact live_eq i h
    · rfl
  have read := blockRead_of_witness witness agrees lookup fit records_eq
  refine Stages.M.comparisonStep_claimsAgree block (comparison_registersHonestly block read) slot
    (fun o j _ native => entry_reads witness hot positions read (recordAt_of_live records_eq)
      counts_eq (registerComparison_entries _ _ _ _ _ _ (List.get_mem _ j)) native
      (placed o j _ native)) x c o

/-- **The decoder step's claims are its registered claims beside the advice claim, from the
bridge's witness**: as for the comparison (`comparisonStep_claimsAgree_of_witness`), for a decoder
block whose records are the witness's live records padded with the dummy (`records_eq`). This
discharges the premises `RegistersHonestly` and `reads` of `M.decoderStep_claimsAgree`.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
theorem decoderStep_claimsAgree_of_witness {X : Type} (B : DecoderBlock O)
    (proj : X → DecoderInput) (witness : ArithmeticWitness view) {d : O.Data}
    (hot : view.pointer.OneHot view.live d)
    (positions : PositionSelected (fieldTable (view.trace d))) {oracle : SparseOracle}
    (agrees : oracle.Agrees witness.sparse (witness.sources d)) {idx offset : ℕ}
    (lookup : witness.sparse.blocks[idx]? = some ⟨B.op, B.live, B.logCapacity, offset⟩)
    (fit : B.live ≤ 2 ^ B.logCapacity) (counts_eq : witness.layout.counts B.op = B.live)
    (records_eq : ∀ i, B.records d i = recordAt (fun _ => B.live) (witness.live d) B.op i)
    (slot : ∀ y : DecoderOutput B, Fin (B.pending y).length → Fin view.registration.endpointCount)
    (placed : ∀ y j R, nativeClaim ((B.pending y).get j) = some R →
      SlotSourceMatches view (slot y j) ((B.pending y).get j))
    (x : X) (c : Fin 2 → F128) (y : DecoderOutput B) :
    ((decoderStep B proj).group.Post y d ∧ (decoderStep B proj).Unhosted x c d) ↔
      NativeClaimsHold view (B.pending y) (slot y) d ∧ OffSlotHold (B.pending y) oracle := by
  have read := blockRead_of_witness witness agrees lookup fit records_eq
  refine Stages.M.decoderStep_claimsAgree B proj (decoder_registersHonestly B read) slot
    (fun y j _ native => entry_reads witness hot positions read (recordAt_of_live records_eq)
      counts_eq (registerDecoder_entries _ _ _ _ _ (List.get_mem _ j)) native
      (placed y j _ native)) x c y

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
