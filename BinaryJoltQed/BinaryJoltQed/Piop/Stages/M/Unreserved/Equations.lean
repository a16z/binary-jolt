import BinaryJoltQed.Piop.Stages.M.Unreserved.Lanes
import BinaryJoltQed.Machine.Run.Proofs.BaseZero
import BinaryJoltQed.Run.Statements.Common
import BinaryJoltQed.Protocol.Constraints.Indices

/-!
# The whole-run constraint entries of the RV64IM verifier with no M record

The configured extractor of the machine (`Machine.Run.extract_trace_baseLines`) consumes the
whole-run entries `Constraints.Run.ConstraintEquations`. This file proves them for an RV64IM
proof with no M record from the input claims of the chain (`M.UnreservedChainPre`), on the empty
record list, the configured lane routes without the load family, and the true column evaluations
as the claimed row.

Besides the input claims, the proof takes two facts about the instance: the configured rows use
the RV64IM codec and the route context names the admitted widths and lowest address (both fields
of `M.UnreservedMatchesInstance`), and every valid configured row stores the lowered row of an
instruction at its PC (`M.UnreservedRowsLowered`), as Rust computes the public rows of a program by
lowering it. The last fact makes the lane relation keep register `x0` at zero
(`M.unreservedPre_registerZero`). The other entries come from `M/Unreserved/Entries.lean`,
`M/Unreserved/Registers.lean` and `M/Unreserved/Lanes.lean`, from one-hot chunks, or hold for every
table.

## Main definitions

* `M.UnreservedRowsLowered`: every valid configured row lowers an instruction at its PC.

## Main statements

* `M.unreservedPre_registerZero`: register `x0` holds zero at every cycle.
* `M.unreservedPre_constraintEquations`: the whole-run constraint entries with no record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Bytecode (BytecodeRow)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

namespace M

/-- **Every valid configured row lowers an instruction at its PC**: each valid row `k` of the
configured rows stores the row that the configuration lowers some instruction at `pub.pc k` to.
This is `Constraints.Run.ListsProgram` without naming the program. Rust computes the public rows
of a public program by lowering it.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::lower`,
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::lower` -/
def UnreservedRowsLowered {admitted : Admitted}
    (native : Memory.Bytecode.NativeConfiguration admitted) : Prop :=
  ∀ k, native.pub.valid k = true → ∃ (i : Rv64i.Instr) (row : BytecodeRow),
    Rv64i.Configured.lower native.configuration admitted.lowestAddress.toBitVec (native.pub.pc k)
      i = some row ∧ Constraints.Run.StoresRow native.configuration native.pub k row

/-- The register write from the register reads and `x0` at zero: the destination register after
cycle `j` holds the write word. -/
private theorem registerWrite_of_zero {T : ℕ} {w : Layout.ChunkWidths}
    {bits : Fin T → Fin 256 → F128}
    {pub : Tables.PublicRows (Tables.logKRam w) (Tables.logKBytecode w)}
    (reads : RegisterReads w bits pub) (zero : ∀ i j, Tables.regVal w bits pub 0 i j = 0) :
    RegisterWrite w bits pub := by
  intro j
  refine ⟨fun i => zero i j, fun h i => ?_⟩
  obtain ⟨_, _, rd, -, -, selects, values⟩ := reads j
  rw [(values i).2.2]
  simp only [selects, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [Tables.regVal_succ _ _ _ rd i j h, selects, ite_eq_left rfl, one_mul]

variable {admitted : Admitted} {native : Memory.Bytecode.NativeConfiguration admitted}
  {O : OracleBundle} {bitsOf : O.Data → BitTable admitted} {ctx : Routes.Context} {d : O.Data}

/-- **Register `x0` holds zero at every cycle**: every cycle fetches a valid row
(`validSelection_of_routedWitness`), which lowers an instruction (`UnreservedRowsLowered`), and the
configured lane rows hold (`unreservedPre_laneRowsHold`); under the base lines each write to `x0`
is gated off by a store row or discarded (`Constraints.Run.regVal_zero_of_lowered_baseLines`).
`crates/binary-jolt-verifier/src/claims/registers_read_checking.rs::output_expression` -/
theorem unreservedPre_registerZero (codec : native.configuration = rv64imConfiguration)
    (ctxEq : ctx = ⟨admitted.widths, admitted.lowestAddress.toBitVec.toNat⟩)
    (lowered : UnreservedRowsLowered native)
    (pre : UnreservedChainPre admitted native bitsOf ctx d) (i : Fin 64)
    (j : Fin (2 ^ admitted.logT)) :
    Tables.regVal admitted.widths (bitsField (bitsOf d)) native.pub 0 i j = 0 := by
  obtain ⟨B, embed, holds⟩ := unreservedPre_laneRowsHold codec ctxEq pre
  cases boolBits_eq_of_embed (R := F128) (b₁ := bitsOf d) embed
  refine Constraints.Run.regVal_zero_of_lowered_baseLines (F := F128) ⟨rfl, rfl⟩
    (unreservedPre_hot pre) (fun t => ?_) holds i j
  obtain ⟨bound, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) admitted.widths
    (bitsOf d) t (fun c hc => unreservedPre_hot pre t c (by simp [Layout.constraintChunks, hc]))
  obtain ⟨ins, row, lower, stored⟩ := lowered _ (validSelection_of_routedWitness native.encoded
    (bitsOf d) (rv64imRouteTensors ctx) t ⟨_, bound⟩ read (pre.residual 1 t))
  exact ⟨_, ins, row, rfl, codec ▸ lower, codec ▸ stored⟩

/-- **The input claims give the whole-run constraint entries with no record.** Let the configured
rows use the RV64IM codec, the route context name the admitted widths and lowest address, and
every valid configured row lower an instruction (`UnreservedRowsLowered`). Then a bit table that
satisfies the input claims of the chain satisfies `Constraints.Run.ConstraintEquations` of RV64IM
on the empty record list, the configured lane routes without the load family and the statement's
panic bit, at every terminal point `r₆` with the true column evaluations as the claimed row.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantSymbolic` -/
theorem unreservedPre_constraintEquations (codec : native.configuration = rv64imConfiguration)
    (ctxEq : ctx = ⟨admitted.widths, admitted.lowestAddress.toBitVec.toNat⟩)
    (lowered : UnreservedRowsLowered native)
    (pre : UnreservedChainPre admitted native bitsOf ctx d) (r₆ : Fin admitted.logT → F128) :
    Constraints.Run.ConstraintEquations rv64imConfiguration admitted.widths (bitsField (bitsOf d))
      [] native.pub admitted.lowestAddress.toBitVec
      (Constraints.Run.laneRoute rv64imConfiguration admitted.widths
        admitted.lowestAddress.toBitVec false)
      admitted.statement.panic r₆ (Run.columnRow (bitsField (bitsOf d)) r₆) := by
  have hot := unreservedPre_hot pre
  have reads := unreservedPre_registerReads pre
  have halts := pre.halts
  change Constraints.Run.FinalRowHalts native.configuration admitted.widths native.pub
    admitted.statement.panic at halts
  rw [codec] at halts
  refine
    { laneRows := unreservedPre_laneRowsHold codec ctxEq pre
      routedWitness := unreservedPre_routedWitnessIdentity codec pre
      integerRecords := codec ▸ unreservedPre_integerRecordsHold pre []
      straddleRecords := straddleRecordsHold_nil rfl admitted.widths (bitsOf d) native.pub
      position := positionSelected_of_oneHot (bitsOf d) fun j c =>
        hot j (Layout.posChunkStart c, 3) (by fin_cases c <;> simp [Layout.constraintChunks])
      bytecodeRow := fun j => ?_
      registerReads := reads
      registerWrite :=
        registerWrite_of_zero reads (unreservedPre_registerZero codec ctxEq lowered pre)
      ramAccess := ramAccess_of_hot admitted.widths (bitsOf d) native.pub hot []
      pcSuccessor := pcSuccessor_holds _ _ _
      columnClaims := fun _ => rfl
      outputs := unreservedPre_outputsAgree pre
      initialMemory := initialMemory_holds _ _ _
      entryPc := pre.slots.entryPc
      finalRow := halts
      chunksOneHot := pre.oneHot
      ramWord := fun j => ?_
      commitment := fun j c => ?_ }
  · obtain ⟨_, read⟩ := bytecodeRowSelected_bytecodeIndex (R := F128) admitted.widths
      (bitsOf d) j (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    exact ⟨_, read⟩
  · obtain ⟨_, selected⟩ := ramWordSelected_ramIndex (R := F128) admitted.widths (bitsOf d) j
      (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
    exact ⟨_, selected⟩
  · unfold bitsField Tables.ofBool
    cases bitsOf d j c <;> simp

end M

end BinaryJoltQed.Piop.Stages
