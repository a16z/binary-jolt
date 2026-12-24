import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Chain
import BinaryJoltQed.Piop.Keccak.Link.Proofs.InputTargets

/-!
# The boundary premise of the native chain from the RAM equations

`TailCertifiesBoundary` asks that closed RAM endpoints and true routed claims make a native
tail's openings true on the viewed tables. This file splits it into its two halves. The boundary
half follows from closed pre-state endpoints, true routed checkpoint claims and the layout of
segment 0 (`CheckedSplit.boundaryHolds_of_closed`). The output half is the unproved fact
`OutputHalf`: closed post-state endpoints and true output flag claims make the output opening
true on `outputTable` (`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430-446`).

The middle opening's input endpoint uses the output flags
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:408`), which the prover claims at the
output opening's record point (`:445`). The layout of segment 0 at the middle opening reads the
flags at the middle opening's record point. For a native tail both points are the low
coordinates of the `KeccakLow` draw (`cornerRecordPoint_middle`), so the routed output flag
claims are the flags that the layout needs.

## Main definitions

* `OutputHalf`: closed post-state endpoints and true routed claims make a native tail's output
  opening true.

## Main statements

* `cornerRecordPoint_middle`: a native tail's middle record point is its output record point.
* `TailCertifiesBoundary.of_halves`: the premise from the RAM sources' content, the committed
  starts, the layout of segment 0 at both boundary points, true routed checkpoint claims and
  `OutputHalf`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Verifier.Transcript (F128)
open Piop.Keccak (Params States outputTable)
open Piop.Keccak.Link (CheckedSplit CornerRecords InputLayout NativeTail RoutedClaim
  RoutedCheckpointsHold SourcesName boundaryPoint checkedOpenings cornerPartition
  cornerRecordPoint gkrShape ramEndpoints routedOf)
open Ledger.Full (KeccakShape)
open VirtualOperands (RecordTable)
open Router.Slots.Virtual (RamSources)
open BinaryJoltQed.Full.Epoch1 (RecordEntries)

variable {O : OracleBundle} {keccak : KeccakShape} {params : Params F128}

/-- **A native tail's middle record point is its output record point.** At every corner, the
record coordinates of the middle opening are those of the output opening: both are the first
coordinates of the `KeccakLow` draw. So the output flags, claimed and routed at the output
record point, are the flags at the middle opening's record point that the middle input endpoint
needs (`InputLayout`).

Without the tail the two points are unrelated: a claims value whose middle opening has other low
coordinates than its output opening has other flags at the two points.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:408` (the middle input endpoint takes the
output flags), `crates/binary-jolt-verifier/src/stages/link/keccak.rs:445` (the output flags are
routed at the output record point) -/
theorem cornerRecordPoint_middle (run : NativeTail keccak params)
    (split : CheckedSplit keccak run.claims) (c : Fin keccak.partitions.length) :
    cornerRecordPoint (checkedOpenings keccak run.claims split).middle c =
      fun i => (checkedOpenings keccak run.claims split).output.record c i.val := by
  funext i
  have hlow := lt_of_lt_of_le i.isLt (Piop.Keccak.Link.cornerLog_le_low keccak c)
  simp only [cornerRecordPoint, Piop.Keccak.Link.checkedMiddle_low run split]
  rw [Piop.Keccak.Link.checkedOutput_record run split c i.val
    (lt_of_lt_of_le hlow (Piop.Keccak.Link.low_le_instanceLog keccak))]
  exact ((congrArg (Fin.append run.low run.top) (Fin.ext rfl)).trans
    (Fin.append_left run.low run.top ⟨i.val, hlow⟩)).symm

variable (keccak) (tables : Fin keccak.partitions.length → RecordTable) (params)

/-- **Closed RAM endpoints and true routed claims make a native tail's output opening true
(unproved).** For every native tail and checked split of its claims, if every RAM endpoint
closes on `sources` at `data` and the routed claims hold, the output opening holds on the
output table of `outputs`.

How to read it: the post-state endpoints equate the claimed output lanes with the written RAM
words at the output point, and the routed output flags fix the dead-state padding. With
`outputs` the written words of the committed records, the native statement's word claim
(`NativeTail.output_eq`) is then the output table's value. No module proves the multilinear
identity.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430-446` (`Routing::finish`),
`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:114` (`RamGatherPoint::output`) -/
def OutputHalf {bundle : OracleBundle} (routedHold : List (RoutedClaim keccak) → Prop)
    (sources : RamSources bundle) (data : bundle.Data) (outputs : ℕ → Piop.Keccak.BitState) :
    Prop :=
  ∀ (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims),
    (∀ e ∈ ramEndpoints keccak tables run.low run.outputs
      (checkedOpenings keccak run.claims split), e.residual sources data = 0) →
    routedHold (routedOf split.targets run.outputs (checkedOpenings keccak run.claims split)) →
    run.claims.output.Holds (outputTable (gkrShape keccak).nLog outputs)

variable {keccak params}

/-- **The boundary premise of the native chain from its two halves.** Let the viewed starts be
the starts built from the committed records `g` and the table `base`, let the RAM sources name
the records' port words, and let the routed claims include true checkpoint claims. If segment 0
of `base` follows `InputLayout` at both boundary points of every native tail, and `OutputHalf`
holds on the viewed outputs, closed endpoints and true routed claims make every native tail's
openings true on the viewed tables.

What remains unproved: `InputLayout` for a concrete `base`, `OutputHalf`, the identification
of the viewed starts with the committed records (`starts`), and the routed claims, which the
opening stage certifies.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:330-451` (`Routing::finish`) -/
theorem TailCertifiesBoundary.of_halves {entries : RecordEntries}
    (g : CornerRecords keccak entries) (base : States) (nonempty : keccak.partitions ≠ [])
    (ramAt : ℕ → Ports.Ram) (routedHold : List (RoutedClaim keccak) → Prop)
    (checkpoints : ∀ routed, routedHold routed → RoutedCheckpointsHold g routed)
    (view : OracleMap O (Piop.Keccak.keccakTables (gkrShape keccak) F128))
    (sources : RamSources (O.sum (Piop.Keccak.keccakTables (gkrShape keccak) F128)))
    (d : O.Data) (named : SourcesName keccak g.tables g.records ramAt sources (d, view.f d))
    (starts : (view.f d).start = g.checkpointStates base)
    (layouts : ∀ (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims),
      InputLayout g ramAt base run.outputs.flags (boundaryPoint split.middle) ∧
        InputLayout g ramAt base
          (fun c => if cornerPartition keccak c = .short then split.targets.shortFlags else 0)
          (boundaryPoint run.claims.inputs))
    (output : OutputHalf keccak params g.tables routedHold sources (d, view.f d)
      (view.f d).outputs) :
    TailCertifiesBoundary keccak g.tables params routedHold view sources d := by
  intro run split closes holds
  unfold Piop.Keccak.Claims.Holds
  rw [starts]
  exact ⟨split.boundaryHolds_of_closed run.low run.outputs g base nonempty
      (checkpoints _ holds) ramAt sources (d, view.f d) named (layouts run split).1
      (layouts run split).2 closes,
    output run split closes holds⟩

end BinaryJoltQed.Piop.Composition.Full.Spine
