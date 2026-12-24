import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Chain
import BinaryJoltQed.Piop.Keccak.Link.Proofs.SegmentZero

/-!
# The boundary premise of the native chain from the RAM equations

The native chain's certificate (`nativeChain_checked`) takes two facts about the RAM endpoints.
`TailCertifiesSegments` asks that closed endpoints and true routed claims make a native tail's
middle and input openings true on the viewed starts. It follows from closed pre-state endpoints,
true routed checkpoint claims and the layout of segment 0 (`CheckedSplit.boundaryHolds_of_closed`)
once the viewed starts are those read from the RAM. `OutputHalfWritten` asks that closed
post-state endpoints bind each partition's written lanes at the head's lane point; it is unproved
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430-446`).

The earlier output premise asked the output opening to hold on the output table at all 25 lanes.
With an occupied short partition it is false: the output opening weighs all 25 output lanes of
the short partition, and the post-state endpoint reads only its 4 written lanes
(`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:125-132`). Raising an unwritten lane
gives another accepting native tail with the same endpoints and routed claims and another output
value (`NativeTail.bump_not_both`). Rust binds those lanes through the GKR's segment part to the
permutation, not through the RAM, and `OutputHalfWritten` asks only for the written lanes.

The middle opening's input endpoint uses the output flags
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:408`), which the prover claims at the
output opening's record point (`:445`). For a native tail that point is the middle opening's
record point (`cornerRecordPoint_middle`), so with true routed flag claims the segment 0 read
from the RAM (`CornerRecords.inputStates`) follows the layout at both boundary points
(`CornerRecords.layouts_of_routed`).

## Main statements

* `TailCertifiesSegments.of_reads`: the boundary openings on the starts read from the RAM, from
  the RAM sources' content: the premise `TailCertifiesSegments` of `nativeChain_checked`.
* `OutputHalfWritten.of_empty`: with no occupied partition, `OutputHalfWritten` holds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Verifier.Transcript (F128)
open Piop.Keccak (Params)
open Piop.Keccak.Link (CornerRecords RoutedClaim RoutedClaimsHold SourcesName gkrShape)
open Ledger.Full (KeccakShape)
open VirtualOperands (RecordTable)
open Router.Slots.Virtual (RamSources)
open BinaryJoltQed.Full.Epoch1 (RecordEntries)

variable {O : OracleBundle} {keccak : KeccakShape} {params : Params F128}
  (tables : Fin keccak.partitions.length → RecordTable)

/-- **The boundary openings of every native tail from the starts read from the RAM.** Let the
viewed starts be segment 0 read from the RAM (`CornerRecords.inputStates`) with segment 1 from
the committed checkpoints, and let the RAM sources name the records' port words. Then closed
endpoints and true routed claims (`RoutedClaimsHold`: checkpoints and flags) make every native
tail's middle and input openings true on the viewed starts. It asks nothing of the output
opening, so it holds with an occupied short partition.

What remains unproved: `starts` (the viewed starts are the ones read from the committed records
and the RAM), `named` (the RAM sources' content, which `honestSources_name` gives for the honest
sources), and the routed claims, which the opening stage certifies.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:362-428` (`Routing::finish`) -/
theorem TailCertifiesSegments.of_reads {entries : RecordEntries}
    (g : CornerRecords keccak entries) (nonempty : keccak.partitions ≠ [])
    (ramAt : ℕ → Ports.Ram)
    (view : OracleMap O (Piop.Keccak.keccakTables (gkrShape keccak) F128))
    (sources : RamSources (O.sum (Piop.Keccak.keccakTables (gkrShape keccak) F128)))
    (d : O.Data) (named : SourcesName keccak g.tables g.records ramAt sources (d, view.f d))
    (starts : (view.f d).start = g.checkpointStates (g.inputStates ramAt)) :
    TailCertifiesSegments keccak g.tables params (RoutedClaimsHold g) view sources d := by
  intro run split closes holds
  rw [starts]
  have layouts := g.layouts_of_routed ramAt nonempty run split holds.2
  exact split.boundaryHolds_of_closed run.low run.outputs g _ nonempty holds.1 ramAt sources
    (d, view.f d) named layouts.1 layouts.2 closes

/-- **`OutputHalfWritten` holds with no occupied partition**: it asks nothing of a shape with no
corner. With an occupied partition it is the multilinear identity of the post-state endpoints,
which no module proves.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430` (`Routing::finish`, which builds one
post-state endpoint per occupied partition) -/
theorem OutputHalfWritten.of_empty (empty : keccak.partitions = [])
    (routedHold : List (RoutedClaim keccak) → Prop)
    (view : OracleMap O (Piop.Keccak.keccakTables (gkrShape keccak) F128))
    (sources : RamSources (O.sum (Piop.Keccak.keccakTables (gkrShape keccak) F128)))
    (d : O.Data) : OutputHalfWritten keccak tables params routedHold view sources d :=
  fun _ _ _ _ c => absurd c.isLt (by simp only [empty, List.length_nil]; omega)

end BinaryJoltQed.Piop.Composition.Full.Spine
