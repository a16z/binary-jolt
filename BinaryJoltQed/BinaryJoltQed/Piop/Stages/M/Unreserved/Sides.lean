import BinaryJoltQed.Piop.Stages.Router.Slots.DeferredDefs
import BinaryJoltQed.Protocol.Bytecode.Configured

/-!
# The side claims of `router.slots` on the configured rows

The RV64I deferred `router.slots` carries four claims about the witness as side families of its
slot batch: the first cycle fetches the entry PC (`EntryPc`), the final RAM agrees with the public
outputs (`OutputsAgree`), no store changes a protected word (`ProtectedStoresKeep`), and the two
position chunks are one-hot (`PosChunksOneHot`). The batch adds no message and no check for them
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`, lines 192-223):
the side families only carry each claim from the witness to the slot point `x`, where the tail
reads it. With RV64IM and no M record the three claims that read public rows are read on the
configured rows `NativeConfiguration.pub`, which differ from `admitted.pub` (`ADVICE` takes
selector 44 and `SUCCESS` moves to 45). This file states the four side families on those rows,
as polynomials in the 17 slot variables.

## Main definitions

* `M.unreservedEntryTable`, `M.unreservedOutputTable`: the tables of `EntryPc` and `OutputsAgree`
  on the word bits, read on the configured rows.
* `M.UnreservedSideIndex`, `M.unreservedSidePoly`: the index and the polynomials of the four side
  families, in the order entry, outputs, protected writes, position chunks.
* `M.UnreservedSlotInvariants`: the four claims on the configured rows.
* `M.UnreservedSlotsAt`: the four claims read at the slot point `x`.

## Main statements

* `M.degreeOf_unreservedSidePoly_le`: each side polynomial has degree at most two in each slot.
* `M.unreservedSlotInvariants_iff`: the four claims as a conjunction.
* `M.unreservedSidePoly_zero_iff`: the side polynomials are zero exactly when the four claims
  hold.
* `M.eval_unreservedSidePoly_iff`: they vanish at `x` exactly when the four claims hold at `x`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

variable {admitted : Admitted} (native : NativeConfiguration admitted)

/-- **The table of `EntryPc` on the configured rows**: `entry_i + PC[i, 0]` on the word bits,
with the entry PC and the fetched PC of `native.pub`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:66` (the claim
`lift(entry, p)` of the entry term) -/
def unreservedEntryTable (bits : BitTable admitted) : Fin (2 ^ 6) → F128 :=
  fun i => Tables.wordBit native.pub.entry i +
    Tables.pc admitted.widths (fieldTable bits) native.pub i ⟨0, Nat.two_pow_pos admitted.logT⟩

/-- **The table of `OutputsAgree` on the configured rows** at RAM word `k`:
`IoMask[k] (RamFinal[k, i] + ValIo[k, i])` on the word bits.
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::RamOutputCheck` (lines
35-91) -/
def unreservedOutputTable (bits : BitTable admitted) (k : Fin (2 ^ admitted.logKRam)) :
    Fin (2 ^ 6) → F128 :=
  fun i => Tables.ioMask admitted.widths native.pub k *
    (Tables.ramFinal admitted.widths (fieldTable bits) native.pub k i +
      Tables.valIo admitted.widths native.pub k i)

variable (admitted) in
/-- **The index of the four side families**: one entry claim, one output claim per RAM word, one
protected-write claim per cycle, and one mirror claim per position chunk and cycle.
No Rust counterpart: Rust has no side family, and the batch adds no message for them
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`, lines 192-223). -/
abbrev UnreservedSideIndex : Type :=
  Unit ⊕ Fin (2 ^ admitted.logKRam) ⊕ Fin (2 ^ admitted.logT) ⊕ Fin 2 × Fin (2 ^ admitted.logT)

/-- **The four side polynomials on the configured rows**: the extensions of the entry table, of
the output table at each RAM word and of the protected-write residual `P[i, j]` at each cycle in
the bit slots `0` to `5`, and the mirror residual of each position chunk at each cycle in its
digit slots (`posMirrorPoly` of the chunk `δ` at the cycle `j`, which reads no public row).
No Rust counterpart: Rust has no side family, and the batch adds no message for them
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`, lines 192-223). -/
def unreservedSidePoly (bits : BitTable admitted) :
    UnreservedSideIndex admitted → MvPolynomial (Fin 17) F128
  | .inl _ => bitSlotPoly (unreservedEntryTable native bits)
  | .inr (.inl k) => bitSlotPoly (unreservedOutputTable native bits k)
  | .inr (.inr (.inl j)) => bitSlotPoly fun i => protectedResidual bits i j native.pub
  | .inr (.inr (.inr (δ, j))) => posMirrorPoly admitted bits δ j

/-- **Each side polynomial has degree at most two in each slot**, the degree of the slot batch:
the bit-slot extensions are multilinear and the mirror residuals have degree two.
No Rust counterpart: a degree bound on the side polynomials. -/
theorem degreeOf_unreservedSidePoly_le (bits : BitTable admitted)
    (i : UnreservedSideIndex admitted) (j : Fin 17) :
    (unreservedSidePoly native bits i).degreeOf j ≤ 2 := by
  rcases i with _ | k | j' | ⟨δ, c⟩
  · exact (degreeOf_bitSlotPoly_le _ j).trans one_le_two
  · exact (degreeOf_bitSlotPoly_le _ j).trans one_le_two
  · exact (degreeOf_bitSlotPoly_le _ j).trans one_le_two
  · exact degreeOf_posMirrorPoly_le admitted bits δ c j

/-- **The four claims of `router.slots` on the configured rows**: the first cycle fetches the
entry PC, the final RAM agrees with the public outputs, no store changes a protected word, and
the position chunks are one-hot. They are `DeferredSlotInvariants` with `native.pub` in place
of `admitted.pub`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:66`,
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::RamOutputCheck` (lines
35-91), `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`
(lines 155-216),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`
(lines 50-78) -/
structure UnreservedSlotInvariants (bits : BitTable admitted) : Prop where
  /-- The first cycle fetches the entry PC of the configured rows: `PC(entry, 0)` at cycle 0.
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:66` -/
  entryPc : EntryPc admitted.widths (fieldTable bits) native.pub
  /-- The final RAM agrees with the public outputs of the configured rows on the output words.
  `crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::RamOutputCheck` -/
  outputsAgree : Protocol.OutputsAgree admitted.widths (fieldTable bits) native.pub
  /-- No store changes a protected word of the configured rows.
  `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
  protectedStoresKeep :
    ProtectedStoresKeep admitted.widths (fieldTable bits) native.pub admitted.protectedWords
  /-- Each of the two position chunks of every cycle is one-hot over its digits.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared` -/
  posChunksOneHot : PosChunksOneHot admitted bits

/-- The four claims as a conjunction, in the order of the side families.
No Rust counterpart: it reads the structure as the conjunction the side index splits into. -/
theorem unreservedSlotInvariants_iff (bits : BitTable admitted) :
    UnreservedSlotInvariants native bits ↔
      EntryPc admitted.widths (fieldTable bits) native.pub ∧
        Protocol.OutputsAgree admitted.widths (fieldTable bits) native.pub ∧
        ProtectedStoresKeep admitted.widths (fieldTable bits) native.pub admitted.protectedWords ∧
        PosChunksOneHot admitted bits :=
  ⟨fun h => ⟨h.entryPc, h.outputsAgree, h.protectedStoresKeep, h.posChunksOneHot⟩,
    fun ⟨e, o, p, c⟩ => ⟨e, o, p, c⟩⟩

/-- **`EntryPc` on the configured rows read at `x`**: `lift(entry, p) = PC(p, 0)` at the bit
point `p = x_{0:6}`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:66`, at the bit point
from `router_slots.x`
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:166-170`) -/
def UnreservedEntryAt (x : Fin 17 → F128) (bits : BitTable admitted) : Prop :=
  lift native.pub.entry (slice x 0 6) = mleAt (slice x 0 6) fun i =>
    Tables.pc admitted.widths (fieldTable bits) native.pub i ⟨0, Nat.two_pow_pos admitted.logT⟩

/-- **The four claims read at the slot point `x`**, on the configured rows: `EntryPc` at
`p = x_{0:6}`, the output residual `IoMask(k) (RamFinal(k, p) + ValIo(k, p))` zero at every RAM
word `k`, the protected-write residual `P(p, j)` zero at every cycle `j`, and the mirror residual
of each position chunk zero at its digit point (`PosMirrorAtSlot`).
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::upstream_batch` (lines 295-313),
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:166-170` -/
def UnreservedSlotsAt (x : Fin 17 → F128) (bits : BitTable admitted) : Prop :=
  UnreservedEntryAt native x bits ∧ (∀ k, outputResidual bits (slice x 0 6) k native.pub = 0) ∧
    (∀ j, mleAt (slice x 0 6) (fun i => protectedResidual bits i j native.pub) = 0) ∧
    PosMirrorAtSlot admitted x bits

/-- A sum-indexed family of propositions splits into its four parts.
No Rust counterpart: it splits a family over the side index. -/
private theorem forall_sideIndex {P : UnreservedSideIndex admitted → Prop} :
    (∀ i, P i) ↔ (P (.inl ()) ∧ (∀ k, P (.inr (.inl k))) ∧ (∀ j, P (.inr (.inr (.inl j)))) ∧
      ∀ i, P (.inr (.inr (.inr i)))) :=
  ⟨fun h => ⟨h _, fun _ => h _, fun _ => h _, fun _ => h _⟩, fun ⟨h₁, h₂, h₃, h₄⟩ i => by
    rcases i with ⟨⟩ | k | j | i
    exacts [h₁, h₂ k, h₃ j, h₄ i]⟩

/-- **The side polynomials are zero exactly when the four claims hold** on the configured rows,
over a field of characteristic two.
No Rust counterpart: it relates the side polynomials to the four claims. -/
theorem unreservedSidePoly_zero_iff (bits : BitTable admitted) :
    (∀ i, unreservedSidePoly native bits i = 0) ↔ UnreservedSlotInvariants native bits := by
  refine forall_sideIndex.trans ((and_congr ?_ (and_congr ?_ (and_congr ?_ ?_))).trans
    (unreservedSlotInvariants_iff native bits).symm)
  · refine (bitSlotPoly_eq_zero_iff _).trans (forall_congr' fun _ => ?_)
    exact CharTwo.add_eq_zero.trans eq_comm
  · exact forall_congr' fun _ => bitSlotPoly_eq_zero_iff _
  · exact (forall_congr' fun _ => bitSlotPoly_eq_zero_iff _).trans forall_comm
  · exact Prod.forall.trans (forall₂_congr fun δ j => posMirrorPoly_eq_zero_iff admitted _ δ j)

/-- **The side polynomials vanish at `x` exactly when the four claims hold at `x`**
(`UnreservedSlotsAt`): each bit-slot extension at `x` is its table read at `x_{0:6}`, and each
mirror polynomial is the mirror residual at its digit point.
No Rust counterpart: it relates the side output claims to the tables that the tail reads at `x`
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::upstream_batch`, lines 295-313). -/
theorem eval_unreservedSidePoly_iff (x : Fin 17 → F128) (bits : BitTable admitted) :
    (∀ i, eval x (unreservedSidePoly native bits i) = 0) ↔ UnreservedSlotsAt native x bits := by
  refine forall_sideIndex.trans (and_congr ?_ (and_congr ?_ (and_congr ?_ ?_)))
  · show eval x (bitSlotPoly (unreservedEntryTable native bits)) = 0 ↔ _
    unfold unreservedEntryTable
    rw [eval_bitSlotPoly, mleAt_add]
    exact CharTwo.add_eq_zero
  · refine forall_congr' fun k => ?_
    show eval x (bitSlotPoly (unreservedOutputTable native bits k)) = 0 ↔ _
    unfold unreservedOutputTable
    rw [eval_bitSlotPoly, mleAt_const_mul, outputResidual]
  · refine forall_congr' fun j => ?_
    show eval x (bitSlotPoly fun i => protectedResidual bits i j native.pub) = 0 ↔ _
    rw [eval_bitSlotPoly]
  · exact Prod.forall.trans ((posMirrorAtSlot_iff_eval admitted x bits).trans Prod.forall).symm

end M

end BinaryJoltQed.Piop.Stages
