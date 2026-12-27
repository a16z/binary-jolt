import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.Capacity
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.Start
import BinaryJoltQed.Piop.Stages.Sail.CoreLift
import BinaryJoltQed.Machine.Run.Proofs.Statements

/-!
# The input claims of a mask-2 proof give a halting Sail run

This file is the `RV64I_Zicclsm` counterpart of `rv64iPre_haltingSailRun_of_matches`: if a bit
table satisfies the input claims `ZicclsmDecodedPre` of the Zicclsm PIOP and the value bind's
identity `Zicclsm.StraddleValueHolds` at an admitted context that matches an epoch-1 instance, the
instance has a halting Sail run (`Spec.Epoch1.HaltingSailRun`).

The proof feeds the configured Sail lift (`Machine.Run.configured_sail_extract_sound`, which
covers mask 2 through `Configuration.ZicclsmLines`) the soundness and protection premises of the
instance (`Sail/Start.lean`) on the records rebuilt from the decoded crossing rows, with the
whole-run constraint entries of `zicclsmPre_constraintEquations` and the protection entry of the
native input claims. The lifted run starts at the instance's Sail start, stays in the instance's
RAM window (which allows misaligned accesses), keeps the protected words and halts at the
declared final PC. It fits every record capacity by `ZicclsmAdmitted.fitsCapacity_of_pre`.

## Main statements

* `zicclsmPre_haltingSailRun_of_matches`: the input claims give a halting Sail run.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Spec (ramImage)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

/-- **The input claims of a mask-2 proof give a halting Sail run.** Let a mask-2 admitted context
match an epoch-1 instance `i` (`ZicclsmAdmittedMatchesInstance`). If a bit table satisfies the
input claims `ZicclsmDecodedPre` and the value bind's identity `Zicclsm.StraddleValueHolds`, then
`i` has a halting Sail run: at most `2^logT` successful Sail steps from the instance's Sail start,
admissible in the RAM window of `RV64I_Zicclsm`, that fit every record capacity, stop at the
instance's final PC on the selected halt instruction, and end in a state that holds the public
outputs (`Spec.Epoch1.PublicRun`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem zicclsmPre_haltingSailRun_of_matches {s : Shape} {i : Instance s} {adm : ZicclsmAdmitted}
    (m : ZicclsmAdmittedMatchesInstance i adm) {O : OracleBundle} {view : TableView adm.layout O}
    {bitsOf : O.Data → adm.layout.BitTable} {d : O.Data} (pre : ZicclsmDecodedPre adm view bitsOf d)
    (value : Zicclsm.StraddleValueHolds adm view bitsOf d) : ∃ n, HaltingSailRun i n := by
  obtain ⟨-, admits, -, -, -⟩ := m.sourceFacts
  have sound := m.soundPremises
    ⟨fun _ => 0, _, zicclsmPre_constraintEquations view bitsOf d pre value fun _ => 0⟩
  have protect := m.protectionPremises (zicclsmNativePre_protectionHolds adm (bitsOf d) _ pre.1
    (deltasMatch_of_valueHolds adm view bitsOf d pre value))
  obtain ⟨n, hn, st, st0, run, rep, -⟩ := Machine.Run.configured_sail_extract_sound F128
    zicclsmConfiguration zicclsmConfiguration_lines _ _ _ _ _ _ _ _ _ adm.ramAligned m.ramFits _
    (ramImage i.base) _ sound protect m.startFacts.1
  rw [m.panic_eq, m.protectedWords_eq] at run
  have run' := (m.transport fun _ _ w pub => Machine.Run.AdmissibleSailRun i.source
    (ramImage i.base) w pub i.base.statement.panic (ProtectedWord i.base.protectedWords) n st).mp
    run
  refine ⟨n, m.logT ▸ hn, st, st0, run',
    ZicclsmAdmitted.fitsCapacity_of_pre view bitsOf d pre value i.header _ admits hn
      m.censusMatchesHeader_of_matches m.validInstance rep,
    sailRun_of_retires st0 run.steps, ?_⟩
  have final : Machine.Run.SailPcIs (st (Fin.last n)) i.base.finalPc.toBitVec := run'.halts.1
  rw [(admitBase_fields i.checked).2.2.1] at final
  exact final

end BinaryJoltQed.Piop.Stages
