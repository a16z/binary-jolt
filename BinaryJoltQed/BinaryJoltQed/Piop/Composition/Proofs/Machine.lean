import BinaryJoltQed.Piop.Composition.Statements
import BinaryJoltQed.Constraints.Run.Defs.Premises
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Replay
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles

/-!
# The honest table and the extracted run

The witness contains both the native trace and the configured records.

## Main definitions

`honestTable`, `identitiesRelation` and `replay` are in `Defs/Witness.lean`.

## Main results

* `integer_bucket_order` and `straddle_family_order` give the order within each live prefix.
* `machine_halt_of_sail_relation` recovers the halt at the selected widths.
* `honestProverInput_iff` gives the execution and encoding conditions for completeness.
* `constraintEquations_of_identities` supplies the configured equations at the last point.
* `soundPremises_of_identities` gives the source-program premises for extraction.
* `replay_of_identities` recovers the Sail run and the public final PC.
-/

namespace BinaryJoltQed.Piop.Composition

open Spec Protocol Verifier.Transcript

variable {shape : Shape} (inst : Instance shape) (mask : shape.configuration.mask = 3)

/-- Collecting at most one record per cycle preserves strict cycle order. The cycle
stored in each record must be the one at which the producer returned it. -/
private theorem records_in_cycle_order {Record : Type} (pointer : Record → ℕ)
    (produce : (cycle : ℕ) → Option {record : Record // pointer record = cycle})
    (cycles : ℕ) :
    ((List.range cycles).filterMap fun cycle => (produce cycle).map Subtype.val).Pairwise
      (fun earlier later => pointer earlier < pointer later) := by
  apply List.pairwise_filterMap.mpr
  apply List.pairwise_lt_range.imp
  intro first second lt earlier firstRecord later secondRecord
  obtain ⟨firstValue, _, rfl⟩ := Option.map_eq_some_iff.mp firstRecord
  obtain ⟨secondValue, _, rfl⟩ := Option.map_eq_some_iff.mp secondRecord
  rwa [firstValue.property, secondValue.property]

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- The producer supplies strictly increasing cycle pointers before classification. -/
theorem integer_records_order (steps : ℕ) :
    (honestIntegerRecords inst steps).Pairwise (fun earlier later => earlier.cycle < later.cycle) :=
  records_in_cycle_order Constraints.Run.MRecord.cycle
    (fun cycle => (honestCycle inst steps cycle).bind CycleWitness.integer) _

-- CHECK: crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new
/-- The records in each opcode bucket have strictly increasing cycle pointers. -/
theorem integer_bucket_order (steps : ℕ) (opcode : Constraints.Run.MOp) :
    ((honestIntegerRecords inst steps).filter fun record => record.op = opcode).Pairwise
      (fun earlier later => earlier.cycle < later.cycle) := by
  exact (integer_records_order inst steps).filter _

-- CHECK: crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records
/-- Each family numbers crossing accesses in strictly increasing cycle order. -/
theorem straddle_family_order (steps : ℕ) (family : Spec.StraddleFamily) :
    ((honestStraddleRecords inst steps).filter fun record =>
      headerFamily record.family = family).Pairwise
        (fun earlier later => earlier.cycle < later.cycle) := by
  apply List.Pairwise.filter
  exact records_in_cycle_order Rv64i.StraddleRecord.cycle
    (fun cycle => (honestCycle inst steps cycle).bind CycleWitness.straddle) _

-- CHECK: crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall
/-- At the selected chunk widths the executable machine reaches the halt of the
Sail run. Reindexing the public rows and RAM window preserves every step. -/
theorem machine_halt_of_sail_relation (steps : ℕ) (relation : SailRelation inst steps) :
    ∃ state, Rv64i.run inst.source (machineWindow inst) steps
      (Run.initialState (publicRows inst)) = some state ∧
      inst.source state.pc = some (Run.haltInstr inst.statement.panic) := by
  have reindex (ram bytecode : ℕ) (ramEq : ram = inst.base.logKRam)
      (bytecodeEq : bytecode = inst.base.logKBytecode) :
      ∃ state, Rv64i.run inst.source
        (cast (congrArg (fun bits => Rv64i.Window (2 ^ bits)) ramEq.symm)
          (ramWindow shape.configuration inst.base)) steps
        (Run.initialState (cast (congrArg₂ Tables.PublicRows ramEq.symm bytecodeEq.symm)
          inst.base.pub)) = some state ∧
        inst.source state.pc = some (Run.haltInstr inst.statement.panic) := by
    subst ram bytecode
    exact machineHalt_of_sailRelation shape inst steps relation
  exact reindex _ _ (selectedDimensions inst).1 (selectedDimensions inst).2

-- CHECK: crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::prepare_with_ram
/-- The named completeness relation is equivalent to checking the Sail run, header,
trace exponent, machine halt and encoding together. The Sail run supplies the halt. -/
theorem honestProverInput_iff (sheets : Witness shape) :
    Nonempty (HonestProverInput inst sheets) ↔
      ∃ steps, SailRelation inst steps ∧ honestHeader inst steps = some inst.header ∧
        honestTraceExponent (cycleCount sheets) = some inst.header.logT ∧
        (∃ state, Rv64i.run inst.source (machineWindow inst) steps
          (Run.initialState (publicRows inst)) = some state ∧
          inst.source state.pc = some (Run.haltInstr inst.statement.panic)) ∧
        ∃ table straddles integer,
          Constraints.Run.HonestEncoding shape.configuration Integer.encodeIntegerFields
            inst.admitted.widths (publicRows inst) inst.source (machineWindow inst)
            (Run.initialState (publicRows inst)) (2 ^ shape.logT) table straddles integer ∧
          sheets = inst.placeRecords table straddles integer := by
  constructor
  · rintro ⟨input⟩
    exact ⟨input.steps, input.run, input.header, input.traceExponent,
      machine_halt_of_sail_relation inst input.steps input.run, input.table.encoding⟩
  · rintro ⟨steps, run, header, exponent, _, encoding⟩
    exact ⟨⟨steps, run, header, exponent, ⟨encoding⟩⟩⟩

include mask

variable (sheets : Witness shape)

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::bits_at
/-- The identities on the committed mask-3 table imply the configured equations.
The point is arbitrary. Its claimed row must be the answers from the original columns. -/
theorem constraintEquations_of_identities (identities : identitiesRelation inst sheets)
    (point : Fin shape.logT → F128) (row : Fin Layout.width → F128)
    (opened : ColumnClaimsCorrect (traceBits (shape := shape) sheets) point row) :
    Constraints.Run.ConstraintEquations shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic point row := by
  exact MachineProof.equations inst sheets mask identities point row opened

-- CHECK: crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header
/-- The public rows list the source program of this mask-3 instance. The identities
supply the remaining premise of configured extraction. -/
theorem soundPremises_of_identities (identities : identitiesRelation inst sheets) :
    Constraints.Run.SoundPremises shape.configuration inst.admitted.widths
      (traceBits (shape := shape) sheets) (inst.decodeStraddle sheets) (publicRows inst)
      inst.base.lowestAddress.toBitVec (routes inst) inst.statement.panic inst.source := by
  refine Constraints.Run.soundPremises_of_validInstance F128 _ _ _ _ _ _ _ _ _ _
    (MachineProof.selectedRows inst).2 ?_
  let point : Fin shape.logT → F128 := fun _ => 0
  let row := Run.columnRow (traceBits (shape := shape) sheets) point
  exact ⟨point, row, constraintEquations_of_identities inst mask sheets identities point row
    (fun _ => rfl)⟩

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- The first halt of the mask-3 trace gives a Sail execution within the trace bound.
The selected final row binds the halt PC to this instance's header. -/
theorem replay_of_identities (identities : identitiesRelation inst sheets) :
    HaltingSailRun inst (replay inst sheets) := by
  exact MachineProof.replaySound inst sheets mask identities
    (soundPremises_of_identities inst mask sheets identities)

end BinaryJoltQed.Piop.Composition
