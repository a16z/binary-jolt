import BinaryJoltQed.Piop.Stages.M.Unreserved.Equations
import BinaryJoltQed.Piop.Stages.Sail.CoreLift
import BinaryJoltQed.Machine.Run.Proofs.Sound

/-!
# From the input claims of the RV64IM verifier with no M record to an admissible Sail run

A bit table that satisfies the input claims of the chain (`M.UnreservedChainPre`) is the trace of
a Sail run over the configured rows. The input claims give the configured constraint entries on
the empty record list (`M.unreservedPre_constraintEquations`). RV64IM uses the base lines, so the
configured extractor for the base lines (`Machine.Run.extract_trace_baseLines`) reads a machine
run of the program from the table, and the protection claim and the protected code lift it to an
admissible Sail run. No premise excludes M instructions from the program or the run: the cycle
lemma of the base lines (`Rv64i.Configured.cycle_sound_rv64im`) covers every M instruction.

The premises about the program and the Sail start are facts of the instance at the admitted
context; `M/Unreserved/Sail.lean` names them.

## Main statements

* `M.unreservedRowsLowered_of_lists`: a program that lists every valid configured row gives
  `M.UnreservedRowsLowered`.
* `M.unreservedPre_admissibleSailRun`: the input claims give an admissible Sail run over the
  configured rows that halts at the declared final PC.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Rv64i (CodeWord Program Represents)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Machine.Run (AdmissibleSailRun SailPcIs)
open Interactive (OracleBundle)

namespace M

variable {admitted : Admitted} {native : Memory.Bytecode.NativeConfiguration admitted}
  {O : OracleBundle} {bitsOf : O.Data → BitTable admitted} {ctx : Protocol.Routes.Context}
  {d : O.Data}

/-- **A program that lists every valid row lowers every valid row.** If a program lists every
valid configured row under RV64IM, every valid row stores the lowered row of some instruction.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::lower` -/
theorem unreservedRowsLowered_of_lists (codec : native.configuration = rv64imConfiguration)
    {prog : Program}
    (lists : Constraints.Run.ListsProgram rv64imConfiguration prog
      admitted.lowestAddress.toBitVec native.pub) :
    UnreservedRowsLowered native := by
  intro k hv
  obtain ⟨i, row, -, lower, stored⟩ := lists k hv
  rw [codec]
  exact ⟨i, row, lower, stored⟩

/-- **The input claims give an admissible Sail run.** Let a bit table satisfy the input claims of
the RV64IM verifier with no M record at a route context with the admitted widths and lowest
address. Let the program be aligned and list every valid configured row, and let every RAM word of the
RV64IM window that holds a byte of a listed instruction be protected. If the Sail
state `s₀` represents the initial machine state of the configured rows in the RV64IM window,
then there are `n ≤ 2^logT` and Sail states `s 0 = s₀, …, s n` that form an admissible Sail run
over that window, the configured rows, the panic bit and the protected words. State `s j` is the
result of `j` iterations of the Sail loop from `s₀`, and the last state is at the declared final
PC.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem unreservedPre_admissibleSailRun (codec : native.configuration = rv64imConfiguration)
    (ctxEq : ctx = ⟨admitted.widths, admitted.lowestAddress.toBitVec.toNat⟩)
    {prog : Program} {image : ℕ → Option (BitVec 8)} {s₀ : SailState}
    (aligned : prog.Aligned)
    (lists : Constraints.Run.ListsProgram rv64imConfiguration prog
      admitted.lowestAddress.toBitVec native.pub)
    (cover : ∀ k, CodeWord prog (Constraints.Run.windowOf rv64imConfiguration _
      admitted.lowestAddress.toBitVec admitted.ramAligned admitted.ramFits) k →
        ProtectedWord admitted.protectedWords k)
    (pre : UnreservedChainPre admitted native bitsOf ctx d)
    (rep₀ : Represents prog image
      (Constraints.Run.windowOf rv64imConfiguration _ admitted.lowestAddress.toBitVec
        admitted.ramAligned admitted.ramFits) (Run.initialState native.pub) s₀) :
    ∃ n, n ≤ 2 ^ admitted.logT ∧ ∃ s : Fin (n + 1) → SailState, s 0 = s₀ ∧
      AdmissibleSailRun prog image
        (Constraints.Run.windowOf rv64imConfiguration _ admitted.lowestAddress.toBitVec
          admitted.ramAligned admitted.ramFits)
        native.pub admitted.statement.panic (ProtectedWord admitted.protectedWords) n s ∧
      (∀ j : Fin (n + 1), WholeRun.sailRun j.val s₀ = .ok () (s j)) ∧
      SailPcIs (s (Fin.last n)) admitted.finalPc.toBitVec := by
  have lines : rv64imConfiguration.BaseLines := ⟨rfl, rfl⟩
  have sound : Constraints.Run.SoundPremises rv64imConfiguration admitted.widths
      (bitsField (bitsOf d)) [] native.pub admitted.lowestAddress.toBitVec
      (Constraints.Run.laneRoute rv64imConfiguration admitted.widths
        admitted.lowestAddress.toBitVec false) admitted.statement.panic prog :=
    { dims := admitted.dims
      encoded := codec ▸ native.encoded
      aligned := aligned
      admits := fun _ _ _ _ => rfl
      lists := lists
      constraints := ⟨fun _ => 0, _, unreservedPre_constraintEquations codec ctxEq
        (unreservedRowsLowered_of_lists codec lists) pre _⟩ }
  have keep : Constraints.Run.ProtectionHolds admitted.widths (bitsField (bitsOf d)) []
      native.pub admitted.protectedWords :=
    ⟨pre.slots.protectedStoresKeep, fun _ _ _ => by
      simp [Constraints.Run.recordIncrement, Rv64i.StraddleRecord.recordsAt]⟩
  obtain ⟨trace, last⟩ := Machine.Run.extract_trace_baseLines (w := Constraints.Run.windowOf
    rv64imConfiguration _ admitted.lowestAddress.toBitVec admitted.ramAligned admitted.ramFits)
    lines sound
  rw [← trace.initial] at rep₀
  obtain ⟨n, hn, s, start, run, -, -⟩ := Machine.Run.lift_trace trace (Nat.two_pow_pos _) last
    cover (Machine.Run.extract_keeps trace sound keep) rep₀
  exact ⟨n, hn, s, start, run, sailRun_of_retires start run.steps, run.halts.1⟩

end M

end BinaryJoltQed.Piop.Stages
