import BinaryJoltQed.Piop.Composition.Full.Spine.Keccak.Chain
import BinaryJoltQed.Piop.Keccak.Link.Proofs.SegmentZero
import BinaryJoltQed.Piop.Keccak.Link.Proofs.UnwrittenLanes

/-!
# The boundary premise of the native chain from the RAM equations

`TailCertifiesBoundary` asks that closed RAM endpoints and true routed claims make a native
tail's openings true on the viewed tables. This file splits it into its two halves. The boundary
half follows from closed pre-state endpoints, true routed checkpoint claims and the layout of
segment 0 (`CheckedSplit.boundaryHolds_of_closed`). The output half is the unproved fact
`OutputHalf`: closed post-state endpoints and true output flag claims make the output opening
true on `outputTable` (`crates/binary-jolt-verifier/src/stages/link/keccak.rs:430-446`).

With an occupied short partition both `OutputHalf` and `TailCertifiesBoundary` are false. The
output opening weighs all 25 output lanes of the short partition, and the post-state endpoint
reads only its 4 written lanes
(`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:125-132`). Raising an unwritten lane
gives another accepting native tail with the same endpoints and routed claims and another output
value (`NativeTail.bump_not_both`). Rust binds those lanes through the GKR to the permutation,
not through the RAM.

The middle opening's input endpoint uses the output flags
(`crates/binary-jolt-verifier/src/stages/link/keccak.rs:408`), which the prover claims at the
output opening's record point (`:445`). For a native tail that point is the middle opening's
record point (`cornerRecordPoint_middle`), so with true routed flag claims the segment 0 read
from the RAM (`CornerRecords.inputStates`) follows the layout at both boundary points
(`CornerRecords.layouts_of_routed`).

## Main definitions

* `OutputHalf`: closed post-state endpoints and true routed claims make a native tail's output
  opening true.

## Main statements

* `TailCertifiesBoundary.of_halves`: the premise from the RAM sources' content, the committed
  starts, the layout of segment 0 at both boundary points, true routed checkpoint claims and
  `OutputHalf`.
* `TailCertifiesBoundary.of_reads`: the premise on the starts read from the RAM and the
  checkpoints, under true routed claims, from the RAM sources' content and `OutputHalf`.
* `TailCertifiesSegments.of_reads`: the boundary openings alone on the same starts, with no
  `OutputHalf`: the premise of `afterStatement_segments_checked`.
* `OutputHalf.false_of_unwritten`, `TailCertifiesBoundary.false_of_unwritten`: one native tail
  with closed endpoints, true routed claims and nonzero weight on an unwritten output lane
  refutes each.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive
open Verifier.Transcript (F128)
open Piop.Keccak (Params States outputTable)
open Piop.Keccak.Link (CheckedSplit CornerRecords InputLayout NativeTail RoutedClaim
  RoutedCheckpointsHold RoutedClaimsHold SourcesName boundaryPoint bumpLane checkedOpenings
  checkedOpenings_bump cornerPartition gkrShape ramEndpoints ramEndpoints_bumpLane routedOf
  topFactor writerWords)
open Piop.Keccak (eqAt wordScale)
open Ledger.Full (KeccakShape)
open VirtualOperands (RecordTable)
open Router.Slots.Virtual (RamSources)
open BinaryJoltQed.Full.Epoch1 (RecordEntries)

variable {O : OracleBundle} {keccak : KeccakShape} {params : Params F128}

variable (keccak) (tables : Fin keccak.partitions.length → RecordTable) (params)

/-- **Closed RAM endpoints and true routed claims make a native tail's output opening true
(unproved).** For every native tail and checked split of its claims, if every RAM endpoint
closes on `sources` at `data` and the routed claims hold, the output opening holds on the
output table of `outputs`.

How to read it: the post-state endpoints equate the claimed output lanes with the written RAM
words at the output point, and the routed output flags fix the dead-state padding. With
`outputs` the written words of the committed records, the native statement's word claim
(`NativeTail.output_eq`) is then the output table's value. No module proves the multilinear
identity, and with an occupied short partition it is false (`OutputHalf.false_of_unwritten`):
no endpoint reads the short partition's lanes past its 4 written ones.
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
the records' port words, and let the routed claims include true checkpoint claims. If, whenever
the routed claims hold, segment 0 of `base` follows `InputLayout` at both boundary points of the
native tail, and `OutputHalf` holds on the viewed outputs, closed endpoints and true routed
claims make every native tail's openings true on the viewed tables.

`TailCertifiesBoundary.of_reads` discharges `layouts` and `checkpoints` for the starts read from
the RAM. What remains unproved there: `OutputHalf`, the identification of the viewed starts with
the committed records (`starts`), and the routed claims, which the opening stage certifies.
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
      routedHold (routedOf split.targets run.outputs (checkedOpenings keccak run.claims split)) →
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
      (checkpoints _ holds) ramAt sources (d, view.f d) named (layouts run split holds).1
      (layouts run split holds).2 closes,
    output run split closes holds⟩

/-- **The boundary premise of the native chain on the starts read from the RAM.** Let the viewed
starts be segment 0 read from the RAM (`CornerRecords.inputStates`) with segment 1 from the
committed checkpoints, let the RAM sources name the records' port words, and let `OutputHalf`
hold on the viewed outputs. Then closed endpoints and true routed claims (`RoutedClaimsHold`:
checkpoints and flags) make every native tail's openings true on the viewed tables.

What remains unproved: `OutputHalf`, `starts` (the viewed starts are the ones read from the
committed records and the RAM), `named` (the RAM sources' content, which `honestSources_name`
gives for the honest sources), and the routed claims, which the opening stage certifies.
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:330-451` (`Routing::finish`) -/
theorem TailCertifiesBoundary.of_reads {entries : RecordEntries}
    (g : CornerRecords keccak entries) (nonempty : keccak.partitions ≠ [])
    (ramAt : ℕ → Ports.Ram)
    (view : OracleMap O (Piop.Keccak.keccakTables (gkrShape keccak) F128))
    (sources : RamSources (O.sum (Piop.Keccak.keccakTables (gkrShape keccak) F128)))
    (d : O.Data) (named : SourcesName keccak g.tables g.records ramAt sources (d, view.f d))
    (starts : (view.f d).start = g.checkpointStates (g.inputStates ramAt))
    (output : OutputHalf keccak params g.tables (RoutedClaimsHold g) sources (d, view.f d)
      (view.f d).outputs) :
    TailCertifiesBoundary keccak g.tables params (RoutedClaimsHold g) view sources d :=
  TailCertifiesBoundary.of_halves g _ nonempty ramAt _ (fun _ h => h.1) view sources d named
    starts (fun run split holds => g.layouts_of_routed ramAt nonempty run split holds.2) output

/-- **The boundary openings of every native tail from the starts read from the RAM.** Let the
viewed starts be segment 0 read from the RAM (`CornerRecords.inputStates`) with segment 1 from
the committed checkpoints, and let the RAM sources name the records' port words. Then closed
endpoints and true routed claims (`RoutedClaimsHold`: checkpoints and flags) make every native
tail's middle and input openings true on the viewed starts. Unlike `TailCertifiesBoundary.of_reads`
it needs no `OutputHalf`, so it holds with an occupied short partition.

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

/-- **`OutputHalf` fails as soon as one native tail weighs an unwritten output lane.** Take a
native tail whose endpoints close and whose routed claims hold, and a lane `ℓ` of corner `c` at
or past the corner's written width, with nonzero weight at the tail's draws. Raising that lane
gives a native tail with the same endpoints and routed claims (`ramEndpoints_bumpLane`) and an
output value that differs by the weight, so the two output openings cannot both hold.

For the short partition the written width is 4 of the 25 lanes; the weight is the inverse word
scale times the lane factor at `ℓ` times the corner factor, nonzero away from a set of draws of
probability $O(1/q)$.
`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:125-132` (`RamGatherPoint::output`
reads `lanes.take(self.words)`) -/
theorem OutputHalf.false_of_unwritten {bundle : OracleBundle}
    {routedHold : List (RoutedClaim keccak) → Prop} {sources : RamSources bundle}
    {data : bundle.Data} {outputs : ℕ → Piop.Keccak.BitState}
    (half : OutputHalf keccak params tables routedHold sources data outputs)
    (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims)
    (closes : ∀ e ∈ ramEndpoints keccak tables run.low run.outputs
      (checkedOpenings keccak run.claims split), e.residual sources data = 0)
    (holds : routedHold
      (routedOf split.targets run.outputs (checkedOpenings keccak run.claims split)))
    (c : Fin keccak.partitions.length) (ℓ : Fin 25)
    (unwritten : writerWords (cornerPartition keccak c) ≤ ℓ.val)
    (weight : (wordScale params.wordBasis)⁻¹ * (eqAt run.head.2 ℓ.val * topFactor run.top c.val)
      ≠ 0) :
    False := by
  refine run.bump_not_both c ℓ _ weight (half run split closes holds)
    (half (run.bump c ℓ) (split.bump c ℓ) ?_ ?_)
  · show ∀ e ∈ ramEndpoints keccak tables run.low (bumpLane run.outputs c ℓ) _, _
    rw [checkedOpenings_bump, ramEndpoints_bumpLane tables run.low run.outputs _ c ℓ unwritten]
    exact closes
  · show routedHold (routedOf split.targets (bumpLane run.outputs c ℓ) _)
    rw [checkedOpenings_bump]
    exact holds

/-- **`TailCertifiesBoundary` fails as soon as one native tail weighs an unwritten output
lane.** The premise makes the output opening true on the viewed outputs, which
`OutputHalf.false_of_unwritten` refutes. With an occupied short partition the chain therefore
needs another premise: one that asks of the output opening only its written lanes, with the
GKR's segment part binding the rest.
`crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs:125-132` -/
theorem TailCertifiesBoundary.false_of_unwritten
    {routedHold : List (RoutedClaim keccak) → Prop}
    {view : OracleMap O (Piop.Keccak.keccakTables (gkrShape keccak) F128)}
    {sources : RamSources (O.sum (Piop.Keccak.keccakTables (gkrShape keccak) F128))}
    {d : O.Data} (bridge : TailCertifiesBoundary keccak tables params routedHold view sources d)
    (run : NativeTail keccak params) (split : CheckedSplit keccak run.claims)
    (closes : ∀ e ∈ ramEndpoints keccak tables run.low run.outputs
      (checkedOpenings keccak run.claims split), e.residual sources (d, view.f d) = 0)
    (holds : routedHold
      (routedOf split.targets run.outputs (checkedOpenings keccak run.claims split)))
    (c : Fin keccak.partitions.length) (ℓ : Fin 25)
    (unwritten : writerWords (cornerPartition keccak c) ≤ ℓ.val)
    (weight : (wordScale params.wordBasis)⁻¹ * (eqAt run.head.2 ℓ.val * topFactor run.top c.val)
      ≠ 0) :
    False :=
  OutputHalf.false_of_unwritten tables
    (fun run split closes holds => (bridge run split closes holds).2) run split closes holds c ℓ
    unwritten weight

end BinaryJoltQed.Piop.Composition.Full.Spine
