import BinaryJoltQed.Piop.Stages.M.Outer.Blocks
import BinaryJoltQed.Piop.Stages.M.Outer.DecoderCert

/-!
# The decoder handoff from the integer front to `spartan.outer`

The integer front ends with a split of its leaf claim into pieces, one per primitive source of the
M records (`IntegerStage.claims`). The quotient and gap pieces of the `REM` and `REMW` classes are
the *decoder pieces*: Rust partitions them out of the bound leaves
(`crates/binary-jolt-verifier/src/bitz/leaves.rs:265-268`, `BoundLeaves::split_decoder`) and hands
them to the sparse prologue of `spartan.outer`, which looks up for each piece the class block of
its opcode (`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-735`).

This file reads the two pieces of a class block from the front's split, `decoderInput`, and
proves that the front's decoder claims on the logical record bits all hold exactly when every
decoder class block's pieces hold on its records (`decoderHandoff_rv64im`).

It takes one premise, `DecoderRouting`: for every split, the front's decoder claims are paired in
order with its decoder entries, and each claim's linear functional on the logical bits equals the
entry's projection of the records of its class block, on every record assignment. This is the
decoder part of `Integer.SparseRouting`, which `Integer.configured_routing`
(`Piop/Integer/Proofs/Payload.lean`) proves from the records layer's `exponent_handoff` and
`exponent_weights`; a stage module cannot import that proof, since its import closure reaches the
router's cycle proofs. The proof here adds three facts: the decoder entries come from distinct
catalogue sources (the catalogue order is duplicate-free), the class blocks have distinct
opcodes, and a block whose class has no entry gets the zero piece, which is true on any records.

The family is indexed by the class blocks of the layout, one per reserved opcode, which is what
Rust visits (`IntegerLayout::m_blocks`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:611-615`). For a shared layout these are
the layout's blocks (`blocks_eq_classBlocks`). A per-class layout may split a class into several
spans, and the outer steps of `Rv64imContext.outerSteps` iterate those spans, so the corollary
`decoderStep_before` covers a decoder step only when its block is a class block.

## Main definitions

* `Rv64imContext.decoderWeight`, `Rv64imContext.decoderEntries`: the front's decoder pieces.
* `Rv64imContext.DecoderRouting`: the decoder claims are the entries' projections (premise).
* `Rv64imContext.decoderEntry`: the front's decoder entry of an opcode and a part.
* `Rv64imContext.decoderInput`: the two pieces of a block, read from the split.
* `Rv64imContext.DecoderClass`, `Rv64imContext.decoderClassBlock`: the decoder class blocks.

## Main statements

* `Rv64imContext.decoderHandoff_rv64im`: `DecoderHandoff` at the decoder class blocks.
* `Rv64imContext.decoderInput_holds`: the front's output gives every class block's pieces.
* `Rv64imContext.decoderStep_before`: the claim before a decoder draw of `outerStage` holds.
* `Rv64imContext.outerStage_decoder_cert`: `outerStage_cert` at `decoderInput`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Piop.Integer.Records (MOpcode MRecord Block MLayout DecoderPart DecoderPiece
  SparseShape decoderProjection recordAt dummyRecord)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- The primitive source of a decoder part: the quotient or the gap of the advice word. -/
def decoderPartSource : DecoderPart → RecordSource
  | .quotient => .quotient
  | .gap => .gap

/-- The index of a part among a block's two pieces: `0` the quotient, `1` the gap. -/
def decoderPartIndex : DecoderPart → Fin 2
  | .quotient => 0
  | .gap => 1

theorem decoderPart_index (part : DecoderPart) : decoderPart (decoderPartIndex part) = part := by
  cases part <;> rfl

/-- **The class blocks have distinct opcodes**: each reserved opcode has one class block. -/
theorem classBlock_eq {layout : MLayout} {b b' : Block} (hb : b ∈ layout.classBlocks)
    (hb' : b' ∈ layout.classBlocks) (op : b.opcode = b'.opcode) : b = b' := by
  obtain ⟨_, -, rfl⟩ := List.mem_map.mp hb
  obtain ⟨_, -, rfl⟩ := List.mem_map.mp hb'
  cases op
  rfl

/-- A class block holds the live count of its opcode. -/
theorem classBlock_records {layout : MLayout} {b : Block} (hb : b ∈ layout.classBlocks) :
    b.records = layout.counts b.opcode := by
  obtain ⟨_, -, rfl⟩ := List.mem_map.mp hb
  rfl

/-- **The split order lists each source once**: the catalogue has distinct entries, since its
order is the deduplicated list of first reads
(`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs::original_sizes`). -/
theorem catalogue_injective {plan : ConfiguredLayout} {sources : LogicalSources plan.system.logBits}
    (catalogue : SourceCatalogue plan sources) : Function.Injective catalogue.entry := by
  refine List.nodup_ofFn.mp ?_
  rw [catalogue.order]
  exact List.nodup_reverse.mpr (List.nodup_dedup _)

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The weight of a decoder piece on the local records**: the coefficient `ω(i, t)` of bit `t`
of the quotient or gap of record `i` of the catalogue source `entry`, collected from the leaf
weight `weight` on the logical bits of every slot of the record that reads that bit. It is the
formula of `Integer.decoderWeightAt` (`Piop/Integer/Defs/Routing.lean`), restated because that
module lies beyond the import wall of the stages.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original`,
`crates/binary-jolt-verifier/src/bitz/sparse/decoder.rs::DecoderWeights::contract_at` -/
def decoderWeight (weight : Fin (2 ^ ctx.front.plan.system.logBits) → F128)
    (entry : MOpcode × RecordSource) (index bit : ℕ) : F128 :=
  ∑ slot : Fin (2 ^ ctx.front.plan.layout.logSlots),
    match ctx.front.plan.layout.slotRecord slot with
    | none => 0
    | some (opcode, rank) =>
      if opcode = entry.1 then
        (((columnReads opcode).zipIdx).map fun column =>
          columnWeight ctx.front.plan weight slot column.2 *
            (column.1.map fun term =>
              if term.1 = entry.2 then
                if rank = index ∧ term.2 = bit then 1 else 0
              else 0).sum).sum
      else 0

/-- **The decoder pieces of the front's split**, in split order: each catalogue source that is a
quotient or a gap, as a decoder piece with its weight on the local records and its split value.
These are the pieces that Rust partitions out of the bound leaves
(`crates/binary-jolt-verifier/src/bitz/leaves.rs:265-268`); the list is
`Integer.IntegerStage.decoderEntries` with the weight of `decoderWeight`. -/
def decoderEntries (split : ctx.front.Split) : List (DecoderPiece × F128) :=
  (List.finRange ctx.front.sources.pieceCount).filterMap fun piece =>
    let entry := ctx.front.catalogue.entry piece
    let weight := ctx.decoderWeight (ctx.front.originalWeight split) entry
    match entry.2 with
    | .quotient => some (⟨entry.1, .quotient, weight⟩, split.values.1 piece)
    | .gap => some (⟨entry.1, .gap, weight⟩, split.values.1 piece)
    | .word _ | .flag _ => none

/-- **The front's decoder claims are the projections of its decoder entries** (a premise here;
proved beyond the import wall). For every split, the decoder claims of the front and its decoder
entries pair up in order, and for each pair: the claim's value is the entry's value, the entry's
opcode is `REM` or `REMW`, it has a class block, and on every record assignment the claim's
functional on the logical bits equals the entry's projection of the records of that block, with
the public dummy past the live count. This is the decoder field of `Integer.SparseRouting`; it
follows from `Integer.configured_routing` (`Piop/Integer/Proofs/Payload.lean`), whose decoder list
is `decoderEntries` up to unfolding `decoderWeight`.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-735` -/
def DecoderRouting : Prop :=
  ∀ split : ctx.front.Split, List.Forall₂
    (fun (c : LogicalClaim ctx.front.plan.system.logBits) (e : DecoderPiece × F128) =>
      c.value = e.2 ∧ e.1.opcode.shape = .rem ∧
      ∃ blk ∈ ctx.front.plan.layout.classBlocks, blk.opcode = e.1.opcode ∧
        ∀ records, ∑ bit, c.weight bit * bitValue (ctx.front.plan.bitsOf records bit) =
          decoderProjection blk.opcode blk.logCapacity
            (recordAt ctx.front.plan.layout.counts records blk.opcode) e.1)
    (ctx.front.claims split).decoder (ctx.decoderEntries split)

/-- **The decoder entry of an opcode and a part**: the first decoder entry of the front's split
whose catalogue source is that part of that opcode, with its weight on the local records and its
claimed value. It is unique when it exists (`decoderEntry_unique`). -/
def decoderEntry (split : ctx.front.Split) (op : MOpcode) (part : DecoderPart) :
    Option (DecoderPiece × F128) :=
  (ctx.decoderEntries split).find? fun e => decide (e.1.opcode = op ∧ e.1.part = part)

/-- **The two decoder pieces of a block, read from the front's split**: for piece `j` (`0` the
quotient, `1` the gap), the weight and the claimed value of the decoder entry of the block's
opcode, or the zero piece when the split has none. Rust looks up the class block of each decoder
piece by its opcode and fails on a piece with no block
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-724`); here the lookup goes the other way,
and a zero piece is true on any records. -/
def decoderInput (block : Block) (split : ctx.front.Split) : DecoderInput where
  weight j := ((ctx.decoderEntry split block.opcode (decoderPart j)).map fun e => e.1.weight).getD 0
  value j := ((ctx.decoderEntry split block.opcode (decoderPart j)).map Prod.snd).getD 0

/-- **The decoder class blocks**: the class blocks of the layout, one per reserved opcode, whose
class is the signed remainder (`REM`, `REMW`).
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:611-615` -/
abbrev DecoderClass : Type :=
  {b : Block // b ∈ ctx.front.plan.layout.classBlocks ∧ b.opcode.shape = .rem}

/-- The decoder block of a decoder class block, on the records of `blockRecords`, as in
`Rv64imContext.blockSteps`. -/
def decoderClassBlock (b : ctx.DecoderClass) : DecoderBlock ctx.front.extended :=
  ⟨b.1.opcode, b.2.2, b.1.logCapacity, ctx.blockRecords b.1⟩

variable {ctx} {split : ctx.front.Split}

/-- A decoder entry comes from one catalogue source, the part of its opcode, and carries that
source's weight and split value. -/
theorem decoderEntries_source {x : DecoderPiece × F128}
    (hx : x ∈ ctx.decoderEntries split) :
    ∃ p, ctx.front.catalogue.entry p = (x.1.opcode, decoderPartSource x.1.part) ∧
      x = (⟨(ctx.front.catalogue.entry p).1, x.1.part,
        ctx.decoderWeight (ctx.front.originalWeight split) (ctx.front.catalogue.entry p)⟩,
        split.values.1 p) := by
  obtain ⟨p, -, hp⟩ := List.mem_filterMap.mp hx
  refine ⟨p, ?_⟩
  dsimp only at hp
  generalize ctx.front.catalogue.entry p = en at hp ⊢
  obtain ⟨op, src⟩ := en
  cases src with
  | word _ => cases hp
  | flag _ => cases hp
  | quotient => cases hp; exact ⟨rfl, rfl⟩
  | gap => cases hp; exact ⟨rfl, rfl⟩

/-- **The decoder entries have distinct keys**: two entries of the same opcode and part are equal,
since they come from the same catalogue source. -/
theorem decoderEntry_unique {x e : DecoderPiece × F128}
    (hx : x ∈ ctx.decoderEntries split) (he : e ∈ ctx.decoderEntries split)
    (op : x.1.opcode = e.1.opcode) (part : x.1.part = e.1.part) : x = e := by
  obtain ⟨p, kp, ep⟩ := decoderEntries_source hx
  obtain ⟨q, kq, eq⟩ := decoderEntries_source he
  obtain rfl : p = q := catalogue_injective _ (by rw [kp, kq, op, part])
  rw [ep, eq, part]

/-- A found entry is a decoder entry of the opcode and part that the lookup asked for. -/
theorem decoderEntry_key {op : MOpcode} {part : DecoderPart} {e : DecoderPiece × F128}
    (h : ctx.decoderEntry split op part = some e) :
    e ∈ ctx.decoderEntries split ∧ e.1.opcode = op ∧ e.1.part = part := by
  unfold decoderEntry at h
  have key : decide (e.1.opcode = op ∧ e.1.part = part) = true :=
    List.find?_some
      (p := fun x : DecoderPiece × F128 => decide (x.1.opcode = op ∧ x.1.part = part)) h
  exact ⟨List.mem_of_find?_eq_some h, of_decide_eq_true key⟩

/-- The lookup finds every decoder entry by its opcode and part. -/
theorem decoderEntry_of_mem {e : DecoderPiece × F128} (he : e ∈ ctx.decoderEntries split) :
    ctx.decoderEntry split e.1.opcode e.1.part = some e := by
  cases hf : ctx.decoderEntry split e.1.opcode e.1.part with
  | none =>
    unfold decoderEntry at hf
    exact absurd (List.find?_eq_none.mp hf e he) (by simp)
  | some x =>
    obtain ⟨hx, op, part⟩ := decoderEntry_key hf
    rw [decoderEntry_unique hx he op part]

/-- **The piece of a found entry**: piece `j` of `decoderInput` is the entry's piece, and its
value is the entry's value. -/
theorem decoderInput_piece {b : ctx.DecoderClass} {j : Fin 2} {e : DecoderPiece × F128}
    (h : ctx.decoderEntry split b.1.opcode (decoderPart j) = some e) :
    (ctx.decoderClassBlock b).piece (ctx.decoderInput b.1 split) j = e.1 ∧
      (ctx.decoderInput b.1 split).value j = e.2 := by
  obtain ⟨-, key⟩ := decoderEntry_key h
  obtain ⟨⟨op, part, w⟩, v⟩ := e
  obtain ⟨rfl, rfl⟩ := key
  simp [DecoderBlock.piece, decoderInput, decoderClassBlock, h]

/-- On a class block the records of `blockRecords` are the live records with the dummy padding,
as the routing of the front reads them. -/
theorem blockRecords_class {b : Block} (hb : b ∈ ctx.front.plan.layout.classBlocks)
    (d : ctx.front.extended.Data) :
    ctx.blockRecords b d =
      recordAt ctx.front.plan.layout.counts (ctx.front.plan.recordsOf (ctx.front.witness d.1))
        b.opcode := by
  funext i
  unfold blockRecords recordAt
  rw [classBlock_records hb]

/-- **One routed decoder claim**, from `DecoderRouting`. For index `i` of the decoder entries,
the decoder claim at `i` exists, the entry's opcode has a decoder, and the claim holds on the
front's bits exactly when the entry's value is its projection of the records of the class block
of its opcode. -/
theorem decoder_routed (routing : ctx.DecoderRouting) (d : ctx.front.extended.Data) {i : ℕ}
    (hi : i < (ctx.decoderEntries split).length) :
    ∃ hc : i < (ctx.front.claims split).decoder.length,
      ((ctx.decoderEntries split)[i]).1.opcode.shape = .rem ∧
      ∃ blk ∈ ctx.front.plan.layout.classBlocks,
        blk.opcode = ((ctx.decoderEntries split)[i]).1.opcode ∧
        (((ctx.front.claims split).decoder[i]).Holds (ctx.front.bits d.1) ↔
          ((ctx.decoderEntries split)[i]).2 = decoderProjection blk.opcode blk.logCapacity
            (recordAt ctx.front.plan.layout.counts
              (ctx.front.plan.recordsOf (ctx.front.witness d.1)) blk.opcode)
            ((ctx.decoderEntries split)[i]).1) := by
  obtain ⟨len, pairs⟩ := List.forall₂_iff_get.mp (routing split)
  have hc : i < (ctx.front.claims split).decoder.length := len ▸ hi
  obtain ⟨hval, rem, blk, hblk, hop, hsum⟩ := pairs i hc hi
  simp only [List.get_eq_getElem] at hval rem hop hsum
  refine ⟨hc, rem, blk, hblk, hop, ?_⟩
  change _ = ∑ index, _ * bitValue (ctx.front.plan.bitsOf
    (ctx.front.plan.recordsOf (ctx.front.witness d.1)) index) ↔ _
  rw [hsum, hval]

end Rv64imContext

namespace Rv64imContext

variable (ctx : Rv64imContext)

/-- **The front's decoder claims are the decoder class blocks' pieces.** For every split of the
integer front of RV64IM and every data after the front: the front's quotient and gap claims on
the logical record bits all hold exactly when, for every class block of `REM` or `REMW`, the two
pieces that `decoderInput` reads from the split hold on the block's records. The proof uses the
decoder routing of the front (`DecoderRouting`), that the entries have distinct sources, and that
the class blocks have distinct opcodes.
`crates/binary-jolt-verifier/src/bitz/leaves.rs:265-268`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs:713-735` -/
theorem decoderHandoff_rv64im (routing : ctx.DecoderRouting) :
    DecoderHandoff ctx ctx.decoderClassBlock fun b => ctx.decoderInput b.1 := by
  intro split d
  constructor
  · intro H b j
    change (ctx.decoderInput b.1 split).value j = decoderProjection b.1.opcode b.1.logCapacity
      (ctx.blockRecords b.1 d) ((ctx.decoderClassBlock b).piece (ctx.decoderInput b.1 split) j)
    cases hf : ctx.decoderEntry split b.1.opcode (decoderPart j) with
    | none =>
      simp [decoderInput, DecoderBlock.piece, decoderClassBlock, hf, decoderProjection]
    | some e =>
      obtain ⟨piece, value⟩ := decoderInput_piece hf
      obtain ⟨mem, key⟩ := decoderEntry_key hf
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
      obtain ⟨hc, -, blk, hblk, hop, hiff⟩ := decoder_routed (split := split) routing d hi
      obtain rfl : blk = b.1 := classBlock_eq hblk b.2.1 (hop.trans key.1)
      rw [piece, value, blockRecords_class b.2.1]
      exact hiff.mp (H _ (List.getElem_mem hc))
  · intro H c hc
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hc
    have hn : i < (ctx.decoderEntries split).length :=
      (List.forall₂_iff_get.mp (routing split)).1 ▸ hi
    obtain ⟨hc', rem, blk, hblk, hop, hiff⟩ := decoder_routed (split := split) routing d hn
    refine hiff.mpr ?_
    let e := (ctx.decoderEntries split)[i]
    let b : ctx.DecoderClass := ⟨blk, hblk, hop ▸ rem⟩
    have found : ctx.decoderEntry split b.1.opcode
        (decoderPart (decoderPartIndex e.1.part)) = some e := by
      rw [decoderPart_index, show b.1.opcode = e.1.opcode from hop]
      exact decoderEntry_of_mem (List.getElem_mem hn)
    obtain ⟨piece, value⟩ := decoderInput_piece found
    have holds := H b (decoderPartIndex e.1.part)
    rw [piece, value] at holds
    change e.2 = decoderProjection blk.opcode blk.logCapacity (ctx.blockRecords blk d) e.1 at holds
    rwa [blockRecords_class hblk] at holds

/-- **The front's true output gives every decoder class block's true pieces**: on a front output
in the front's output language, the pieces that `decoderInput` reads from the split hold on the
records of every class block of `REM` or `REMW`. This is `decoderHandoff_holds` at
`decoderHandoff_rv64im`. -/
theorem decoderInput_holds (routing : ctx.DecoderRouting)
    {y : (ctx.front.Stage × ctx.front.Split) × ctx.front.extended.Data}
    (hy : y ∈ ctx.front.outputLanguage) (b : ctx.DecoderClass) :
    (ctx.decoderInput b.1 y.1.2).Holds (ctx.decoderClassBlock b) y.2 :=
  decoderHandoff_holds (ctx.decoderHandoff_rv64im routing) hy b

/-- **The claim before a decoder draw of `outerStage` holds** on a true front output, for the
decoder step of a class block: the pieces that `decoderInput` reads hold on the block's records.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:771-787` -/
theorem decoderStep_before (routing : ctx.DecoderRouting)
    {y : (ctx.front.Stage × ctx.front.Split) × ctx.front.extended.Data}
    (hy : y ∈ ctx.front.outputLanguage) {block : Block}
    (hb : block ∈ ctx.front.plan.layout.classBlocks) (h : block.opcode.shape = .rem) :
    (decoderStep (⟨block.opcode, h, block.logCapacity, ctx.blockRecords block⟩ :
      DecoderBlock ctx.front.extended) fun x : ctx.FrontOutput => ctx.decoderInput block x.2).Before
        y.1 y.2 :=
  ctx.decoderInput_holds routing hy ⟨block, hb, h⟩

/-- **A shared layout's blocks are its class blocks**, one per reserved opcode, so on a shared
layout every decoder step of `outerSteps` is the step of a class block. -/
theorem blocks_eq_classBlocks {logWidth : ℕ} {tiles : List Records.SharedTile}
    (shared : ctx.front.plan.layout.placement = .shared logWidth tiles) :
    ctx.front.plan.layout.blocks = ctx.front.plan.layout.classBlocks := by
  have admitted := ctx.front.plan.admitted.2.2
  rw [shared] at admitted
  exact admitted.1

variable {admitted : Admitted} (bitsOf : ctx.front.extended.Data → BitTable admitted)
  (Rest : ctx.FrontOutput → ctx.front.extended.Data → Prop)

/-- **The hosted `spartan.outer` of RV64IM at the decoder pieces read from the split** is
certified. With `decoderStep_before`, the claim before each decoder draw of a class block holds on
every true front output under `DecoderRouting`, in place of the handoff premise. -/
theorem outerStage_decoder_cert : (ctx.outerStage ctx.decoderInput bitsOf Rest).Cert :=
  ctx.outerStage_cert _ bitsOf Rest

end Rv64imContext

end BinaryJoltQed.Piop.Stages
