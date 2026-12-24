import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Chain

/-!
# The RAM equations do not certify the GKR's output opening

`RamCertifiesBoundary` asks that closed RAM endpoints make every GKR claim true on the viewed
tables, for every claims value and every checked split. No RAM endpoint reads the value of the
output opening: Rust reads only its point
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:431`,
`partition_point(&partition.records, &claims.output.point)`), and the split check reads only the
boundary openings (`crates/binary-jolt-verifier/src/stages/link/keccak.rs:330-428`). So two
claims values that differ only in the output opening's value close the same endpoints, and at
most one of them holds. The premise holds only where no checked split closes every endpoint,
which an honest run does.

The output opening's value is fixed by the GKR tail, not by the RAM: on the native statement it
is the word claim of the joint output lanes at the head's lane point (`NativeTail.output_eq`).
A true form of the premise must therefore range over the claims of a native tail with the given
draws and outputs, not over all claims.

## Main statements

* `RamCertifiesBoundary.not_closes`: under the premise, no checked split closes every endpoint.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Verifier.Transcript (F128)
open Piop.Keccak (Claims keccakTables)
open Piop.Keccak.Link (CheckedSplit NativeOutputs gkrShape ramEndpoints checkedOpenings)
open Ledger.Full (KeccakShape)
open VirtualOperands (RecordTable)
open Router.Slots.Virtual (RamSources)

variable {O : OracleBundle} {keccak : KeccakShape}
  {tables : Fin keccak.partitions.length → RecordTable} {low : Fin keccak.low → F128}
  {outputs : NativeOutputs keccak}

/-- **`RamCertifiesBoundary` holds only where the RAM equations never close.** Under the premise,
no checked split closes every RAM endpoint.

Proof: raise the output opening's value by one. The checked split and the RAM endpoints stay the
same, since neither reads that value. The premise then makes both output openings hold on the
same table, so the two values are equal, and $1 = 0$ in the field.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:431` (the output points read only
`claims.output.point`) -/
theorem RamCertifiesBoundary.not_closes
    {view : OracleMap O (keccakTables (gkrShape keccak) F128)}
    {sources : RamSources (O.sum (keccakTables (gkrShape keccak) F128))} {d : O.Data}
    (bridge : RamCertifiesBoundary keccak tables low outputs view sources d)
    (claims : Claims (gkrShape keccak) F128) (split : CheckedSplit keccak claims) :
    ¬ ∀ e ∈ ramEndpoints keccak tables low outputs (checkedOpenings keccak claims split),
      e.residual sources (d, view.f d) = 0 := by
  intro closes
  let shifted : Claims (gkrShape keccak) F128 :=
    { claims with output := ⟨claims.output.point, claims.output.value + 1⟩ }
  let shiftedSplit : CheckedSplit keccak shifted :=
    ⟨split.targets, split.middle, split.middle_eq, split.middle_split, split.inputs_split⟩
  have original := (bridge claims split closes).2
  have raised := (bridge shifted shiftedSplit closes).2
  unfold Piop.Keccak.Opening.Holds at original raised
  exact one_ne_zero (add_eq_left.1 (raised.trans original.symm))

end BinaryJoltQed.Piop.Composition.Full.Spine
