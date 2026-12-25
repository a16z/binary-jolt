import BinaryJoltQed.Piop.Stages.Cycles.ReduceCert
import BinaryJoltQed.Piop.Stages.OpeningsCert

/-!
# Example: the final cycle reduction, then the column opening

This file composes the final cycle reduction `reduce.cycles` (`Stages/Cycles/Reduce.lean`) with
the column opening `open.columns` (`Stages/Openings.lean`) by `Stage.seq`. The first stage
reduces its input claims to the column values `C_y = Trace(r₆, y)` and, when the family defers,
the family endpoint; the second closes those claims against the oracle of the committed trace
table. The oracle stands for the commitment opening, and the compiler to WHIR is outside the
model, as in `Stages/Openings.lean`.

## Main definitions

* `cyclesThenOpeningsStage`: the two stages in sequence.

## Main statements

* `cyclesThenOpenings_cert`: the composition is certified from `CycleInputClaims` to nothing
  pending, with the sum of the two stages' errors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.Examples

open Interactive Hosted
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : CycleBatchShape admitted) (oracle : ColumnOracle view)

/-- **`reduce.cycles`, then `open.columns`**: the column opening reads the output of the final
cycle reduction as it is. -/
def cyclesThenOpeningsStage : Stage O (CycleInput view shape) Unit :=
  (cycleReductionStage view shape).seq (columnOpeningStage view shape oracle) id

/-- **The composition is certified**: from true input claims of `reduce.cycles` every honest run
accepts, and from false ones a run accepts only through a bad challenge of one of the two
stages. The error is that of `reduce.cycles` plus that of `open.columns`. -/
theorem cyclesThenOpenings_cert :
    (cyclesThenOpeningsStage view shape oracle).Cert ∧
      (cyclesThenOpeningsStage view shape oracle).errBound =
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
          if familyDeferred view shape then
            (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
          else 0 :=
  ⟨Stage.Cert.seq (cycleReductionStage_cert view shape) (columnOpeningStage_cert view shape oracle)
      fun y d => (cycleReductionStage_post view shape y d).trans
        (columnOpeningStage_pre view shape oracle y d).symm,
    congrArg₂ (· + ·) (cycleReductionStage_errBound view shape)
      (columnOpeningStage_errBound view shape oracle)⟩

end BinaryJoltQed.Piop.Stages.Examples
