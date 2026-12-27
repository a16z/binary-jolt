import BinaryJoltQed.Piop.Stages.Zicclsm.Port.InputCert

/-!
# One committed chunk at both batch points

`PortAccess` reads the cycle chunks of a family at the batch point `r_4` and `PortWrite` reads
them at `r_5` (and, for a protected family, at `r_4`). Rust names each such read
`Functional::Cycle { point, chunk }`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:518-536`) and builds its linear
functional from the chunk's descriptor `cycle.chunks()[chunk]` alone, with one shared group per
chunk for every point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`): the reads at `r_4`
and at `r_5` open one committed one-hot chunk at two points.

This file states the chunk weights in that form. `ZicclsmChunkKeys` adds to `ZicclsmChunkReads`
the committed chunk each field reads, and the weights `zicclsmKeyedWeights` are indexed by the
chunk rather than by the field. The cycle chunks at `r_4` and at `r_5` then share one weight
table by construction, which proves `ZicclsmChunkTwins` (`zicclsmChunkKeys_twins`) and removes
it from the tail certificate (`zicclsmTail_cert_keyed`).

## Main definitions

* `ZicclsmChunkKeys`: the chunk reads with the committed chunk of each field.
* `zicclsmKeyedWeights`: the field weights read off weights indexed by the committed chunk.

## Main statements

* `zicclsmChunkKeys_twins`: `ZicclsmChunkTwins` for the keyed weights.
* `zicclsmTail_cert_keyed`: the tail certificate with no premise on the chunk weights.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle} {admitted : MemoryView} {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- **The chunk reads with the committed chunk of each field**: beside the batch point and the
coordinates of each field (`ZicclsmChunkReads`), the committed one-hot chunk it opens. The cycle
chunk `i` read at `r_4` and read at `r_5` open the same committed chunk, and fields that open
one chunk read the same digits of the cycle index.

Rust's chunk descriptors give the instance whose committed chunks of a family are its cycle
chunks and its other committed reads: the cycle field `i` at `r_4`, at `r_5` and at the link
point has key `Functional::Cycle { point, chunk := i }`, whose functional and group index come
from the descriptor `cycle.chunks()[i]` alone
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`), and every other
field is its own key; a mirrored straddle read of chunk `i` is a different linear functional
(`LinearKind::Plain { mirrored }`, the same lines), so it is a different key. -/
structure ZicclsmChunkKeys (G : Geometry occ counts) (logT : ℕ)
    extends ZicclsmChunkReads G logT where
  /-- The committed chunks of each slot. -/
  Key : OccupiedSlot occ → Type
  /-- The committed chunk each field opens. -/
  key : (s : OccupiedSlot occ) → G.Field s → Key s
  /-- The cycle chunk `i` at `r_5` is the committed chunk of the cycle chunk `i` at `r_4`: Rust's
  key `Functional::Cycle { point, chunk }` reads the committed chunk `chunk` at the point `point`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:518-536`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:527`). -/
  key_twin : ∀ s i, key s ((G.shape s).cycleValue i) = key s ((G.shape s).cycleRead i)
  /-- Fields that open one committed chunk read the same digits of the cycle index: the verifier
  builds a chunk's linear functional from the chunk descriptor alone, whatever the point
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`). -/
  digits_key : ∀ s f f', key s f = key s f' →
    (⟨width s f, coord s f⟩ : (w : ℕ) × (Fin w → Fin logT)) = ⟨width s f', coord s f'⟩

section Keyed

variable {G : Geometry occ counts} {logT : ℕ} {Z : ℕ} (K : ZicclsmChunkKeys G logT)
  (ν : (s : OccupiedSlot occ) → K.Key s → (w : ℕ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ w) → Fin (2 ^ logT) → Fin Z → F128)

/-- **The field weights read off weights indexed by the committed chunk**: field `f` of slot `s`
reads the weights `ν s κ w` of its committed chunk `κ` on its `w` digits. Rust's one-hot cells of
a cycle chunk are those of the committed chunk, whatever the point it is read at
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`). -/
def zicclsmKeyedWeights (s : OccupiedSlot occ) (f : G.Field s) :
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ K.width s f) → Fin (2 ^ logT) → Fin Z → F128 :=
  ν s (K.key s f) (K.width s f)

/-- The equality-kernel weights of a field at batch point `x`, from its chunk `κ` and digits. -/
def zicclsmKeyedCells {s : OccupiedSlot occ} (x : Fin logT → F128) (κ : K.Key s)
    (D : (w : ℕ) × (Fin w → Fin logT)) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1))
    (j : Fin (2 ^ logT)) (z : Fin Z) : F128 :=
  ∑ v, eq (x ∘ D.2) (bits v) * ν s κ D.1 i k v j z

end Keyed

section Twins

variable (view : TableView admitted O) (G : Geometry occ counts)
  (K : ZicclsmChunkKeys G admitted.logT)
  (ν : (s : OccupiedSlot occ) → K.Key s → (w : ℕ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ w) → Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ view.logCommittedSheets) → F128)

theorem zicclsmChunkCells_keyed (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) :
    zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν) q s f =
      zicclsmKeyedCells K ν ((K.side s f).point q) (K.key s f) ⟨K.width s f, K.coord s f⟩ :=
  rfl

/-- **The cycle chunks at `r_4` and at `r_5` are one committed chunk** for the keyed weights:
both read the weights of the same chunk on the same digits, so they agree once `r_4` and `r_5`
agree. -/
theorem zicclsmChunkKeys_twins :
    ZicclsmChunkTwins view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν) := by
  intro s i q q' h
  rw [zicclsmChunkCells_keyed, zicclsmChunkCells_keyed, K.cycleRead_side, K.cycleValue_side,
    K.key_twin, K.digits_key s _ _ (K.key_twin s i)]
  exact congrArg (fun x => zicclsmKeyedCells K ν x _ _) h

end Twins

section Cert

variable (adm : ZicclsmAdmitted) {PortIn : Type} {counts : DrawCounts}
  (G : Geometry adm.occupancy counts)
  (H : PortMemoryHooks O adm.memoryView.logKRam adm.memoryView.logT)
  (bitsOf : O.Data → adm.layout.BitTable) (view : TableView adm.memoryView O)
  (mirror : MirrorSet adm.layout.widths) {ports : ℕ}
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (plan : ZicclsmPortPlan adm.occupancy H) (oracle : TraceOracle view)

/-- **The certificate of the `RV64I_Zicclsm` tail with keyed chunk weights**: as
`zicclsmTail_cert_sumHooks`, with the weights of each field those of the committed chunk it opens
(`zicclsmKeyedWeights`). The cycle chunks at `r_4` and at `r_5` then read one committed chunk by
construction, as Rust's `Functional::Cycle { point, chunk }` do
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`). Beside the data,
its hypothesis is that the trace and bit tables read the same committed data; a store family is
protected by the geometry
(`Geometry.store_protects`).

The keyed tables are not Rust's: they differ in the four ways that `zicclsmTail_cert_chunks`
lists. The pushed weights are fixed independently of the prefix point, heads and increment words
read no batch point, the digit-zero constants of the straddle pointers are zero, and the padding
weights do not read the port draw. -/
theorem zicclsmTail_cert_keyed (K : ZicclsmChunkKeys G adm.layout.logT)
    (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ adm.layout.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    (base : PortIn → (s : OccupiedSlot adm.occupancy) →
      Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
    (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
      Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ adm.layout.logKRam) → F128) (r₀ : PortIn)
    (agrees : LayoutTableAgrees view bitsOf) :
    (zicclsmTailStage adm view mirror G
      (zicclsmSentEndpointClaims view G (zicclsmConstWeights view G
        (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)))
        (Grouping.id G) order) bitsOf
      (zicclsmSumHooks plan (zicclsmFixedPublics base tile pushW) G
        (zicclsmPortTable view G
          (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν))) r₀ default)
      (plan.onSums (zicclsmFixedPublics base tile pushW) G
        (zicclsmPortTable view G
          (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν))) r₀ default)
      (zicclsmFixedPublics base tile pushW)
      (zicclsmPortLaneConstTables view G
        (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)))
      (zicclsmPortLaneConstTables_aliased view G
        (zicclsmChunkCells view G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν))) oracle).Cert :=
  zicclsmTail_cert_sumHooks adm G H bitsOf view mirror order plan oracle
    K.toZicclsmChunkReads (zicclsmKeyedWeights K ν) base tile pushW r₀ agrees
    G.store_protects (zicclsmChunkKeys_twins view G K ν)

end Cert

end BinaryJoltQed.Piop.Stages
