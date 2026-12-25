import BinaryJoltQed.Piop.Stages.Cycles.Reduce
import BinaryJoltQed.Piop.Stages.Cycles.Tables
import BinaryJoltQed.Piop.Stages.Memory.Mirror

/-!
# The mirror identities of `reduce.cycles`

`reduce.cycles` tests that the one-hot chunks are well formed through one mirror identity per
chunk `c` of the mirror set, `∑_j eq(r₃, j) Chunk_c(u_c, j) Flip_c(u_c, j) = ∏_p u_{c,p}
(1 + u_{c,p})`, a field of `CycleInputClaims`. `memory.read` states its claim about the RAM
chunks in another form: the batched one-hot mirror residual of each RAM chunk of
`ramMirrorChunks` vanishes at `r₃` and the chunk's slice of `a_ram` (`RamMirrorPending`). This
file proves that the two forms agree: each identity is the vanishing of the chunk's residual at
`(r₃, u_c)`, since in characteristic two the residual there is the left side minus the right
side; and the digit point `u_c` of a RAM chunk is its slice of `a_ram`.

## Main statements

* `mirrorSum_eq_iff`: a mirror identity is the vanishing of the chunk's mirror residual.
* `ramMirror_iff_pending`: the mirror identities of the RAM chunks of `ramMirrorChunks` are the
  claim `RamMirrorPending`, when `Bits₀` is the committed bit table.

## References

* `crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` (lines 69-71):
  the summand of the identity.
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror`
  (`new_shared`, lines 50-95): the digit point of a RAM chunk is its slice of `a_ram`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : CycleBatchShape admitted)

/-- **The `k`-th mirror identity of `CycleInputClaims` is the vanishing of the mirror residual**:
`mirrorSum = ∏_p u_{c,p} (1 + u_{c,p})` holds for the `k`-th chunk `c` of the mirror set exactly
when the batched one-hot mirror residual of `c` on `Bits₀` vanishes at `(r₃, u_c)`
(`mirrorIdentity_iff_eval_residual`). -/
theorem mirrorSum_eq_iff (x : CycleInput view shape) (d : O.Data)
    (k : Fin shape.mirror.chunks.card) :
    (mirrorSum view shape x d k = ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
        (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)) ↔
      MvPolynomial.eval
        (Sum.elim (pointOf x.base.r₃) (digitPoint x.base (mirrorIndex shape.mirror k)))
        (OneHotMirror.batchedResidual (mirrorFamily admitted.widths (tableBits view d)
          (mirrorIndex shape.mirror k))) = 0 :=
  mirrorIdentity_iff_eval_residual admitted.widths (tableBits view d) _ _ _

/-- The digit point of a RAM chunk is its slice of `a_ram`. -/
private theorem digitPoint_eq_ramAddressSlice (record : CycleRecord admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) (ram : IsRamChunk admitted c) :
    digitPoint record c = ramAddressSlice admitted c (pointOf record.aRam) := by
  obtain ⟨lo, hi⟩ := ram
  obtain ⟨i, rfl⟩ : ∃ i, ramChunk admitted.widths i = c :=
    ⟨⟨c.val - admitted.widths.bytecode.length, by omega⟩, Fin.ext (Nat.add_sub_of_le lo)⟩
  funext h
  rw [digitPoint_ramChunk]
  simp only [ramAddressSlice, EvalContext.coord, ramChunk, Nat.add_sub_cancel_left]

/-- Each chunk of `ramMirrorChunks` is a chunk of the mirror set, since it is wider than one bit. -/
private theorem exists_mirrorIndex (c : Fin (Layout.constraintChunks admitted.widths).length)
    (hc : c ∈ ramMirrorChunks admitted) : ∃ k, mirrorIndex shape.mirror k = c := by
  have wide := (List.mem_filter.mp (List.mem_filter.mp hc).1).2
  have mem : c ∈ shape.mirror.chunks := by
    by_contra out
    exact absurd (shape.mirror.digitWidth_eq_one_of_not_mem c out) (bne_iff_ne.mp wide)
  have range : c ∈ Set.range (mirrorIndex shape.mirror) := by
    simpa only [mirrorIndex, Finset.range_orderEmbOfFin, Finset.mem_coe] using mem
  exact range

/-- **The RAM mirror identities are the claim `RamMirrorPending`.** When `Bits₀` is the
committed bit table `bits` read as field elements, the mirror identities of the RAM chunks of
`ramMirrorChunks` hold exactly when the claim `RamMirrorPending` that `memory.read` leaves holds at
`r₃` and `a_ram`: the digit point of each such chunk is its slice of `a_ram`, and the chunk is in
the mirror set because it is wider than one bit. -/
theorem ramMirror_iff_pending (x : CycleInput view shape) (d : O.Data) (bits : BitTable admitted)
    (hbits : tableBits view d = fieldTable bits) :
    (∀ k, mirrorIndex shape.mirror k ∈ ramMirrorChunks admitted →
        mirrorSum view shape x d k = ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
          (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)) ↔
      RamMirrorPending admitted (pointOf x.base.r₃) (pointOf x.base.aRam) bits := by
  constructor
  · intro h c hc
    obtain ⟨k, rfl⟩ := exists_mirrorIndex shape c hc
    have residual := (mirrorSum_eq_iff view shape x d k).1 (h k hc)
    rwa [hbits, digitPoint_eq_ramAddressSlice x.base _ (isRamChunk_of_mem_ramMirrorChunks _ hc)]
      at residual
  · intro h k hk
    refine (mirrorSum_eq_iff view shape x d k).2 ?_
    rw [hbits, digitPoint_eq_ramAddressSlice x.base _ (isRamChunk_of_mem_ramMirrorChunks _ hk)]
    exact h _ hk

end BinaryJoltQed.Piop.Stages
