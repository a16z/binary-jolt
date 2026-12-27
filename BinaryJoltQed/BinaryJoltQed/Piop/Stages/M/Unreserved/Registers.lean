import BinaryJoltQed.Piop.Stages.M.Unreserved.Entries
import BinaryJoltQed.Constraints.Run.Proofs.Stored

/-!
# Fetched rows and register reads of the RV64IM verifier with no M record

The whole-run entries `Constraints.Run.ConstraintEquations` read the register indicators of each
cycle. This file proves, from the input claims of the chain (`M.UnreservedChainPre`), that every
cycle fetches a valid configured row and that the register reads hold:

* row 1 of the lane residual is the control residual. On an invalid row every selector vanishes,
  which leaves the residual at $\theta^4 \neq 0$; so a vanishing residual makes the fetched row
  valid, whatever the route tensor (`M.validSelection_of_routedWitness`);
* a valid row of the configured rows stores a bytecode row (`Constraints.Run.storesRow_of_valid`),
  so every cycle fetches a stored row (`M.unreservedPre_rowsStored`);
* the register indicators of a stored row are one-hot at its `rs1`, `rs2` and `rd`, and the read
  words are the register history (`M.unreservedPre_registerReads`).

## Main statements

* `M.validSelection_of_routedWitness`: a vanishing row-1 residual selects a valid row.
* `M.unreservedPre_rowsStored`: every cycle fetches a stored configured row.
* `M.unreservedPre_registerReads`: the register reads hold on the configured rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

namespace M

/-- **A vanishing row-1 residual selects a valid row, for every route tensor**: if cycle `j`
fetches public row `k` and row 1 of the lane residual of the routed witness vanishes at `j`, then
`k` is valid. On an invalid row every selector vanishes (`Configured.RowsEncoded.invalid`), so the
routed witness is the constant correction alone, and row 1 of the residual is $\theta^4$, which is
not zero. This is `Constraints.Run.validSelection` for the route tensors of the verifier.
`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns` (lines 33-83) -/
theorem validSelection_of_routedWitness {T : ℕ} {w : Layout.ChunkWidths}
    {pub : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w)}
    {cfg : Bytecode.Configuration} {low : Rv64i.Word}
    (encoded : Protocol.Configured.RowsEncoded cfg low pub) (B : Fin T → Fin 256 → Bool)
    (route : Tables.RouteTensor) (j : Fin T) (k : Fin (2 ^ Tables.logKBytecode w))
    (read : ∀ f : Fin (2 ^ Tables.logKBytecode w) → F128,
      Tables.fetch w (fun t c => Tables.ofBool (B t c)) f j = f k)
    (zero : Tables.laneResidual Encoding.theta
      (Tables.routedWitness w (fun t c => (Tables.ofBool (B t c) : F128)) pub route) 1 j = 0) :
    pub.valid k = true := by
  cases hv : pub.valid k with
  | true => rfl
  | false =>
    obtain ⟨v, s, m, c, b, _⟩ := encoded.invalid k hv
    have sel (r : Tables.LaneRouter) (h : Fin (2 ^ r.selectBits)) :
        Tables.select w (fun t y => (Tables.ofBool (B t y) : F128)) pub r h j = 0 := by
      have no : (Tables.ofBool false : F128) = 0 := rfl
      cases r <;> simp only [Tables.select, Tables.variant, Tables.shiftKind, Tables.accessKind,
        Tables.keyKind, Tables.branch, read, s, m, c, b, no, mul_zero, zero_mul]
      exact (congrArg Tables.ofBool (v h)).trans no
    have invalid : Tables.laneResidual Encoding.theta
        (Tables.routedWitness w (fun t y => (Tables.ofBool (B t y) : F128)) pub route) 1 j =
          Encoding.theta ^ 4 := by
      simp [Tables.laneResidual, Tables.laneA, Tables.laneB, Tables.laneC, Tables.laneSmallC,
        Lane.controlResidualColumn, Lane.rightKeyBitColumn, Tables.routedWitness, sel]
    exact False.elim (pow_ne_zero 4 (by decide : Encoding.theta ≠ 0) (invalid.symm.trans zero))

variable {admitted : Admitted} {native : Memory.Bytecode.NativeConfiguration admitted}
  {O : OracleBundle} {bitsOf : O.Data → BitTable admitted} {ctx : Routes.Context} {d : O.Data}

/-- **Every cycle fetches a stored configured row**: the bytecode chunks of cycle `j` select a
row `k` of the configured rows, row 1 of the vanishing lane residual on the RV64IM routes makes
`k` valid (`validSelection_of_routedWitness`), and a valid encoded row stores a bytecode row.
`crates/binary-jolt-verifier/src/public/bytecode.rs::packed_columns` (lines 33-83) -/
theorem unreservedPre_rowsStored (pre : UnreservedChainPre admitted native bitsOf ctx d)
    (j : Fin (2 ^ admitted.logT)) :
    ∃ (k : Fin (2 ^ admitted.logKBytecode)) (row : BytecodeRow),
      Layout.bytecodeIndex admitted.widths (bitsOf d j) = k.val ∧
        Constraints.Run.StoresRow native.configuration native.pub k row := by
  obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) admitted.widths
    (bitsOf d) j (fun c hc => unreservedPre_hot pre j c (by simp [Layout.constraintChunks, hc]))
  obtain ⟨row, stored⟩ := Constraints.Run.storesRow_of_valid native.encoded
    (validSelection_of_routedWitness native.encoded (bitsOf d) (rv64imRouteTensors ctx) j
      ⟨_, bound⟩ read (pre.residual 1 j))
  exact ⟨_, row, rfl, stored⟩

/-- **The register reads hold on the configured rows**: at every cycle the register indicators
are one-hot at the `rs1`, `rs2` and `rd` of the stored row the cycle fetches
(`unreservedPre_rowsStored`), and the read words are the register history.
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::output_expression` -/
theorem unreservedPre_registerReads (pre : UnreservedChainPre admitted native bitsOf ctx d) :
    RegisterReads admitted.widths (bitsField (bitsOf d)) native.pub := by
  rw [registerReads_iff_oneHot]
  intro j
  obtain ⟨k, _, addr, row⟩ := unreservedPre_rowsStored pre j
  obtain ⟨_, fetch⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) admitted.widths
    (bitsOf d) j (fun c hc => unreservedPre_hot pre j c (by simp [Layout.constraintChunks, hc]))
  have read (f : Fin (2 ^ admitted.logKBytecode) → F128) :
      Tables.fetch admitted.widths (bitsField (bitsOf d)) f j = f k :=
    (fetch f).trans (congrArg f (Fin.ext addr))
  refine ⟨⟨_, row.rs1_lt⟩, ⟨_, row.rs2_lt⟩, ⟨_, row.rd_lt⟩, ?_, ?_, ?_⟩ <;> intro u
  · rw [Tables.rs1Ra, read, row.rs1]
    simp [Fin.ext_iff, Tables.ofBool]
  · rw [Tables.rs2Ra, read, row.rs2]
    simp [Fin.ext_iff, Tables.ofBool]
  · rw [Tables.rdWa, read, row.rd]
    simp [Fin.ext_iff, Tables.ofBool]

end M

end BinaryJoltQed.Piop.Stages
