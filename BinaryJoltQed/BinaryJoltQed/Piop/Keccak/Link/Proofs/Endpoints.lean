import BinaryJoltQed.Piop.Keccak.Link.Endpoints
import BinaryJoltQed.Piop.Keccak.Link.Proofs.Sources

/-!
# The Keccak RAM endpoint lemmas over the checked endpoints

The endpoint lemmas of `Proofs/Ram.lean` and `Proofs/Sources.lean` take record tables with a
premise that each table's live records fit its record space. The checked endpoints build their
tables from the occupied partitions, which meet that premise by construction. This module
restates the lemmas over the checked endpoints, so a caller never passes raw tables.

## Main statements

* `checkedInput_residual`, `checkedOutput_residual`: what a closed endpoint says.
* `checkedEndpoints_honest`: the gathers' residuals sum to zero over the checked endpoints.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Keccak.Link

open Ledger.Full (KeccakShape)
open Verifier.Transcript (F128)
open Router.Slots.Virtual (RamSources)

variable {bundle : Interactive.OracleBundle}

/-- **What a closed input endpoint says, over the corner tables.** When the sources name the
records' port words, the input endpoint's residual is the records' input port words at the
opening point, minus the target and the constants. The tables fit the corners, so no premise on
live counts remains. -/
theorem checkedInput_residual (keccak : KeccakShape) (corners : CornerRecords keccak)
    (ramAt : ℕ → Ports.Ram) (sources : RamSources bundle) (data : bundle.Data)
    (named : SourcesName keccak corners.tables corners.records ramAt sources data)
    (o : OpeningPoint keccak) (target : F128)
    (flags : Fin keccak.partitions.length → Fin 2 → F128) :
    (inputEndpoint keccak corners.tables o target flags).residual sources data =
      inputValue keccak corners.tables corners.records ramAt o -
        (target + ∑ c, inputConstants keccak o flags c) :=
  inputEndpoint_residual keccak corners.tables corners.records ramAt sources data named
    corners.tables_live_le o target flags

/-- **What a closed output endpoint says, over the corner tables.** When the sources name the
records' new words, the output endpoint's residual is the written words at the output point,
minus the endpoint's value. -/
theorem checkedOutput_residual (keccak : KeccakShape) (corners : CornerRecords keccak)
    (ramAt : ℕ → Ports.Ram) (sources : RamSources bundle) (data : bundle.Data)
    (named : SourcesName keccak corners.tables corners.records ramAt sources data)
    (low : Fin keccak.low → F128) (outputs : NativeOutputs keccak) (q : OutputPoint keccak)
    (c : Fin keccak.partitions.length) :
    (outputEndpoint keccak corners.tables low outputs q c).residual sources data =
      outputValue keccak corners.tables corners.records ramAt low q c -
        (outputEndpoint keccak corners.tables low outputs q c).value :=
  outputEndpoint_residual keccak corners.tables corners.records ramAt sources data named
    corners.tables_live_le low outputs q c

/-- **Completeness of the Keccak RAM gathers over the checked endpoints, summed.** Take the
honest sources of the corners' records and any RAM history. Let `r` be the RAM openings at the
tail's claims and the checked split. Assume three target premises. First, the middle target plus
its constants equals the records' input port words at the middle point. Second, the same holds
for the input target at the input point. Third, each output endpoint's value equals the written
words at its point. Then, for every choice of coefficients, the two gathers' residuals sum to
zero.

The tables' live counts need no premise: the corners fit them. -/
theorem checkedEndpoints_honest (logT : ℕ) (keccak : KeccakShape)
    (corners : CornerRecords keccak)
    (ramAt : ℕ → Ports.Ram) (data : bundle.Data) {params : Piop.Keccak.Params F128}
    (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims)
    (coefficients : Fin (checkedEndpoints keccak corners run split).length → F128)
    (r : RamOpenings keccak) (hr : r = checkedOpenings keccak run.claims split)
    (middleValue : inputValue keccak corners.tables corners.records ramAt r.middle =
      r.middleTarget + ∑ c, inputConstants keccak r.middle run.outputs.flags c)
    (inputsValue : inputValue keccak corners.tables corners.records ramAt r.inputs =
      r.inputTarget + ∑ c, inputConstants keccak r.inputs
        (fun c => if cornerPartition keccak c = .short then r.shortFlags else 0) c)
    (outputsValue : ∀ c,
      outputValue keccak corners.tables corners.records ramAt run.low r.output c =
        (outputEndpoint keccak corners.tables run.low run.outputs r.output c).value) :
    ((registerGathers (honestSources keccak corners.records ramAt)
        (checkedEndpoints keccak corners run split) coefficients).map
        fun g => g.residual logT data).sum = 0 := by
  subst hr
  exact registerGathers_honest logT keccak corners.tables corners.records ramAt data
    corners.tables_live_le run.low run.outputs _ coefficients middleValue inputsValue outputsValue

end BinaryJoltQed.Piop.Keccak.Link
