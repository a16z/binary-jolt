import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Geometry
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Twins

/-!
# The committed chunks of the Zicclsm port fields

The tail reads every endpoint field of a straddle family through the committed chunk it opens
(`ZicclsmChunkKeys`). This module gives that data for the Zicclsm port geometry
`zicclsmGeometry`: the cycle digit `i` read at $r_4$ and at $r_5$ open one committed chunk,
digit `i` of the cycle pointer, and read its coordinates of the batch point, the bits of the
cycle index that the digit covers; every other field, the carries among them, is its own chunk
and reads no coordinate of a batch point.

Rust builds the linear functional of a cycle read from the chunk descriptor
`cycle.chunks()[chunk]` alone, whatever its point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`), and the balanced
digits of the cycle pointer cover consecutive bit ranges of the cycle index, low digits first
(`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:112-142`).

## Main definitions

* `zicclsmCycleOffset`: the first cycle-index bit of a cycle digit.
* `zicclsmChunkKeys`: the committed chunks, sides, widths and coordinates of the Zicclsm fields.

## Main statements

* `zicclsmUses_sum_le`: each coordinate of a batch point is read at most once in each
  `PortAccess` and `PortWrite` product.
* `zicclsmChunkKeys_width_carry`: each carry reads no coordinate of a batch point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort ZicclsmField

variable (adm : ZicclsmAdmitted)

/-! ## The bit ranges of the cycle digits -/

/-- **The first cycle-index bit of cycle digit `i`**: the widths of the digits below it.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs::PointerLayout::affine_digits`
(lines 112-142) -/
def zicclsmCycleOffset (i : ℕ) : ℕ :=
  ((zicclsmCycleWidths adm).take i).sum

variable {adm}

/-- The offset of digit `j'` is at least the end of every digit `j` below it. -/
theorem zicclsmCycleOffset_end_le {j j' : ℕ} (hj : j < (zicclsmCycleWidths adm).length)
    (hjj : j < j') :
    zicclsmCycleOffset adm j + (zicclsmCycleWidths adm).getD j 0 ≤ zicclsmCycleOffset adm j' := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_lt hjj
  have hsucc : ((zicclsmCycleWidths adm).take (j + 1)).sum =
      zicclsmCycleOffset adm j + (zicclsmCycleWidths adm).getD j 0 := by
    rw [List.take_add, List.sum_append, List.drop_eq_getElem_cons hj]
    simp only [List.take_succ_cons, List.take_zero, List.sum_cons, List.sum_nil, add_zero,
      zicclsmCycleOffset, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj,
      Option.getD_some]
  unfold zicclsmCycleOffset at hsucc ⊢
  rw [show j + m + 1 = (j + 1) + m by omega, List.take_add, List.sum_append, hsucc]
  omega

/-- The bits of a cycle digit lie below $\log T$. -/
theorem zicclsmCycleOffset_add_lt {i k : ℕ} (hi : i < (zicclsmCycleWidths adm).length)
    (hk : k < (zicclsmCycleWidths adm).getD i 0) :
    zicclsmCycleOffset adm i + k < adm.layout.logT := by
  have hsum := List.sum_take_add_sum_drop (zicclsmCycleWidths adm) (i + 1)
  rw [List.take_add, List.sum_append, List.drop_eq_getElem_cons hi] at hsum
  have htotal := straddleDigitWidths_sum adm.layout.logT
  simp only [List.take_succ_cons, List.take_zero, List.sum_cons, List.sum_nil] at hsum
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some] at hk
  unfold zicclsmCycleOffset
  simp only [zicclsmCycleWidths] at hsum hk hi ⊢
  omega

/-- **The bit ranges of distinct cycle digits are disjoint.** -/
theorem zicclsmCycle_eq_of_mem {j j' : Fin (zicclsmCycleDigits adm)} {c : ℕ}
    (h : zicclsmCycleOffset adm j ≤ c ∧
      c < zicclsmCycleOffset adm j + (zicclsmCycleWidths adm).getD j 0)
    (h' : zicclsmCycleOffset adm j' ≤ c ∧
      c < zicclsmCycleOffset adm j' + (zicclsmCycleWidths adm).getD j' 0) : j = j' := by
  rcases lt_trichotomy j.val j'.val with hlt | heq | hgt
  · have := zicclsmCycleOffset_end_le j.2 hlt; omega
  · exact Fin.ext heq
  · have := zicclsmCycleOffset_end_le j'.2 hgt; omega

/-! ## Sides, keys and coordinates -/

variable (adm)

/-- **The batch point each field reads**: the cycle digits at $r_4$ read `r_4`, those at $r_5$
read `r_5`, and every other field reads none
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-213`). -/
def zicclsmCycleSide : ZicclsmPortField adm → ZicclsmCycleSide
  | cycleRead _ => .read
  | cycleValue _ => .value
  | _ => .quiet

variable {adm} in
/-- A head entry above digit zero reads no batch point. -/
theorem zicclsmCycleSide_pathHead (t : Fin (zicclsmBaseRest adm + 1))
    (j : Fin (zicclsmBaseRest adm)) : zicclsmCycleSide adm (pathHead t j) = .quiet := by
  unfold pathHead; split_ifs <;> rfl

/-- **The committed chunk a field opens**: the cycle digit `i` at $r_5$ opens the chunk of the
cycle digit `i` at $r_4$, `Functional::Cycle { point, chunk: i }` for both points; every other
field is its own chunk
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`). -/
def zicclsmChunkKey : ZicclsmPortField adm → ZicclsmPortField adm
  | cycleValue i => cycleRead i
  | f => f

/-- **The coordinates a committed chunk reads**: cycle digit `i` reads the bits
$[o_i, o_i + w_i)$ of the batch point, the bits of the cycle index it covers
(`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:112-142`); every other
chunk, a carry among them, reads none. -/
def zicclsmChunkDigits : ZicclsmPortField adm → (w : ℕ) × (Fin w → Fin adm.layout.logT)
  | cycleRead i => ⟨(zicclsmCycleWidths adm).getD i 0,
      fun k => ⟨zicclsmCycleOffset adm i + k, zicclsmCycleOffset_add_lt i.2 k.2⟩⟩
  | _ => ⟨0, Fin.elim0⟩

variable {adm}

/-- A committed chunk reads each of its coordinates once. -/
theorem zicclsmChunkDigits_injective (f : ZicclsmPortField adm) :
    Function.Injective (zicclsmChunkDigits adm f).2 := by
  cases f
  case cycleRead i =>
    intro a b h
    simp only [zicclsmChunkDigits, Fin.mk.injEq] at h
    exact Fin.ext (by omega)
  all_goals exact fun a => a.elim0

/-- The number of coordinates of cycle digit `j` that equal `c`: one when `c` lies in its bit
range, zero otherwise. -/
def zicclsmCycleHit (j : Fin (zicclsmCycleDigits adm)) (c : ℕ) : ℕ :=
  if zicclsmCycleOffset adm j ≤ c ∧
    c < zicclsmCycleOffset adm j + (zicclsmCycleWidths adm).getD j 0 then 1 else 0

/-- **Each bit lies in at most one cycle digit.** -/
theorem sum_zicclsmCycleHit_le (c : ℕ) : ∑ j, zicclsmCycleHit (adm := adm) j c ≤ 1 := by
  unfold zicclsmCycleHit
  rw [Finset.sum_boole, Nat.cast_id]
  exact Finset.card_le_one.mpr fun j hj j' hj' =>
    zicclsmCycle_eq_of_mem (Finset.mem_filter.mp hj).2 (Finset.mem_filter.mp hj').2

/-- The uses of a coordinate by the fields of the Zicclsm geometry, at side `σ`. -/
abbrev zicclsmUses (σ : ZicclsmCycleSide) : ZicclsmPortField adm → Fin adm.layout.logT → ℕ :=
  chunkUses (zicclsmCycleSide adm) (fun f => (zicclsmChunkDigits adm (zicclsmChunkKey adm f)).2) σ

/-- Cycle digit `j` at $r_4$ uses only the bits of its range. -/
theorem zicclsmUses_cycleRead_le (σ : ZicclsmCycleSide) (j : Fin (zicclsmCycleDigits adm))
    (c : Fin adm.layout.logT) : zicclsmUses σ (cycleRead j) c ≤ zicclsmCycleHit j c := by
  unfold zicclsmUses chunkUses zicclsmCycleHit
  split
  next h =>
    obtain ⟨k, rfl⟩ := h.2
    have hk : (k : ℕ) < (zicclsmCycleWidths adm).getD j 0 := k.2
    split
    next => exact le_rfl
    next hn => exact (hn ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk _⟩).elim
  next => exact Nat.zero_le _

/-- Cycle digit `j` at $r_5$ uses only the bits of its range. -/
theorem zicclsmUses_cycleValue_le (σ : ZicclsmCycleSide) (j : Fin (zicclsmCycleDigits adm))
    (c : Fin adm.layout.logT) : zicclsmUses σ (cycleValue j) c ≤ zicclsmCycleHit j c := by
  unfold zicclsmUses chunkUses zicclsmCycleHit
  split
  next h =>
    obtain ⟨k, rfl⟩ := h.2
    have hk : (k : ℕ) < (zicclsmCycleWidths adm).getD j 0 := k.2
    split
    next => exact le_rfl
    next hn => exact (hn ⟨Nat.le_add_right _ _, Nat.add_lt_add_left hk _⟩).elim
  next => exact Nat.zero_le _

/-- A field that reads no batch point uses no coordinate of a side that has one. -/
theorem zicclsmUses_quiet {σ : ZicclsmCycleSide} (hσ : σ ≠ .quiet) {f : ZicclsmPortField adm}
    (hf : zicclsmCycleSide adm f = .quiet) (c : Fin adm.layout.logT) :
    zicclsmUses σ f c = 0 := by
  unfold zicclsmUses chunkUses
  rw [ite_eq_right_iff]
  exact fun h => (hσ (h.1.symm.trans hf)).elim

/-- **Each coordinate of a batch point is read at most once in a product** of public columns,
the cycle digits `cycle` at that batch point and a head path: the cycle digits cover disjoint
bit ranges and the heads read no batch point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-213`). -/
theorem zicclsmUses_sum_le {n cyc base : ℕ} (b : Bool) {σ : ZicclsmCycleSide}
    (hσ : σ ≠ .quiet)
    (pre : List (Column (Publics n cyc base) (ZicclsmPortField adm) n true))
    (c : Fin adm.layout.logT) (hpre : ∀ col ∈ pre, columnUses (zicclsmUses σ) 0 col c = 0)
    (cycle : Fin (zicclsmCycleDigits adm) → ZicclsmPortField adm)
    (hcycle : ∀ j, zicclsmUses σ (cycle j) c ≤ zicclsmCycleHit j c)
    {h : ZicclsmPortField adm × (Fin (zicclsmBaseRest adm) → ZicclsmPortField adm)}
    (hh : h ∈ (zicclsmShape adm b).paths) :
    ((pre ++ reads cycle ++ Column.readLane h.1 :: reads h.2).map
      fun col => columnUses (zicclsmUses σ) 0 col c).sum ≤ 1 := by
  obtain ⟨t, rfl⟩ := List.mem_ofFn.mp hh
  have hpre' : (pre.map fun col => columnUses (zicclsmUses σ) 0 col c).sum = 0 :=
    List.sum_eq_zero fun x hx => by
      obtain ⟨col, hc, rfl⟩ := List.mem_map.mp hx
      exact hpre col hc
  have key :=
    (Finset.sum_le_sum fun j _ => hcycle j).trans (sum_zicclsmCycleHit_le (adm := adm) c)
  have e0 : ∀ b', zicclsmUses σ (headZero b') c = 0 := fun _ => zicclsmUses_quiet hσ rfl c
  have f0 : ∀ t j, zicclsmUses σ (pathHead t j) c = 0 :=
    fun t j => zicclsmUses_quiet hσ (zicclsmCycleSide_pathHead t j) c
  rw [List.map_append, List.map_append, List.sum_append, List.sum_append, hpre']
  simp only [List.map_cons, List.sum_cons, reads, Function.comp_def, columnUses,
    List.map_ofFn, List.sum_ofFn, headPath, e0, f0, Finset.sum_const_zero]
  omega

/-! ## The committed chunks of the Zicclsm geometry -/

/-- A column reads only quiet fields when its field is quiet. -/
@[simp] theorem Column.readsWithin_read {P Field : Type} {n : ℕ} {ℓ : Bool} (S : Field → Prop)
    (f : Field) : (Column.read f : Column P Field n ℓ).ReadsWithin S = S f := rfl

/-- A lane column reads only quiet fields when its field is quiet. -/
@[simp] theorem Column.readsWithin_readLane {P Field : Type} {n : ℕ} (S : Field → Prop)
    (f : Field) : (Column.readLane f : Column P Field n true).ReadsWithin S = S f := rfl

/-- A public column reads no field. -/
@[simp] theorem Column.readsWithin_pub {P Field : Type} {n : ℕ} {ℓ : Bool} (S : Field → Prop)
    (x : P → Fin (2 ^ n) → F128) :
    (Column.pub x : Column P Field n ℓ).ReadsWithin S = True := rfl

/-- A mask column reads no field. -/
@[simp] theorem Column.readsWithin_mask {P Field : Type} {n : ℕ} (S : Field → Prop)
    (x : P → Fin (2 ^ 1) → F128) :
    (Column.mask x : Column P Field n true).ReadsWithin S = True := rfl

/-- A public lane column reads no field. -/
@[simp] theorem Column.readsWithin_pubLane {P Field : Type} {n : ℕ} (S : Field → Prop)
    (x : P → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    (Column.pubLane x : Column P Field n true).ReadsWithin S = True := rfl

/-- The direct read of a base digit reads no batch point. -/
@[simp] theorem zicclsmCycleSide_baseDirectRead (i : Fin (zicclsmBaseRest adm + 1)) :
    zicclsmCycleSide adm (baseDirectRead i) = .quiet := by
  unfold baseDirectRead
  split <;> rfl

/-- **The link, one-hot, table and bounds members read no cycle digit at $r_4$ or $r_5$**: they
read the cycle digits at the link point, the mirrors, the paddings, the base and direct reads,
the heads and the carries
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:236-354`). -/
theorem zicclsmShape_quiet (s : OccupiedSlot adm.occupancy) (r : Relation)
    (h1 : r ≠ .portAccess) (h2 : r ≠ .portWrite) :
    ∀ t ∈ (relation (counts := zicclsmDrawCounts adm) s (zicclsmShape adm s.1) r).terms,
      ∀ col ∈ t.factors, col.ReadsWithin fun f => zicclsmCycleSide adm f = .quiet := by
  obtain ⟨b, hb⟩ := s
  cases r
  case portAccess => exact absurd rfl h1
  case portWrite => exact absurd rfl h2
  all_goals cases b <;>
    simp only [relation, zicclsmShape, constTerm, drawTerm, forall_mem_reads,
      forall_mem_straddleMirrorPairs, List.forall_mem_append, List.forall_mem_map,
      List.forall_mem_cons, List.forall_mem_flatMap, Option.toList_some] <;>
    simp [Relation.lanes] <;> simp [zicclsmCycleSide]

/-- The increment form reads no batch point. -/
theorem zicclsmShape_words_quiet {b : Bool} {w : ZicclsmPortField adm}
    (hw : w ∈ (zicclsmShape adm b).words) : zicclsmCycleSide adm w = .quiet := by
  cases b <;> simp [zicclsmShape] at hw
  subst hw
  rfl

/-- A property of both entries of a two-entry list holds on the list. -/
theorem forall_mem_pair_of {α : Type} {P : α → Prop} {a b : α} (ha : P a) (hb : P b) :
    ∀ x ∈ [a, b], P x := by
  intro x hx
  rcases List.mem_cons.mp hx with rfl | hx
  · exact ha
  · rcases List.mem_singleton.mp hx with rfl
    exact hb

variable (adm)

/-- **The committed chunks of the Zicclsm port fields**: the cycle digit `i` at $r_5$ opens the
chunk of the cycle digit `i` at $r_4$, which reads the bits of the cycle index that digit `i`
covers, and every other field is its own chunk and reads no coordinate of a batch point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`,
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:112-142`). -/
def zicclsmChunkKeys : ZicclsmChunkKeys (zicclsmGeometry adm) adm.layout.logT where
  side _ := zicclsmCycleSide adm
  width _ f := (zicclsmChunkDigits adm (zicclsmChunkKey adm f)).1
  coord _ f := (zicclsmChunkDigits adm (zicclsmChunkKey adm f)).2
  coord_injective _ f := zicclsmChunkDigits_injective (zicclsmChunkKey adm f)
  access_once s _ hh i :=
    zicclsmUses_sum_le s.1 (σ := .read) (by decide) _ i (forall_mem_pair_of rfl rfl) _
      (fun j => zicclsmUses_cycleRead_le _ j i) hh
  guarded_once s w hw _ hh i :=
    zicclsmUses_sum_le s.1 (σ := .read) (by decide) _ i
      (by exact forall_mem_pair_of rfl (zicclsmUses_quiet (σ := .read) (by decide)
        (zicclsmShape_words_quiet hw) i)) _ (fun j => zicclsmUses_cycleRead_le _ j i) hh
  written_once s w hw _ hh i :=
    zicclsmUses_sum_le s.1 (σ := .value) (by decide) _ i
      (by exact forall_mem_pair_of rfl (zicclsmUses_quiet (σ := .value) (by decide)
        (zicclsmShape_words_quiet hw) i)) _ (fun j => zicclsmUses_cycleValue_le _ j i) hh
  cycleRead_side _ _ := rfl
  cycleValue_side _ _ := rfl
  heads_quiet _ _ hh := by
    obtain ⟨t, rfl⟩ := List.mem_ofFn.mp hh
    exact ⟨rfl, zicclsmCycleSide_pathHead t⟩
  words_quiet _ _ hw := zicclsmShape_words_quiet hw
  router_quiet m := zicclsmShape_quiet m.slot m.1.2
  Key _ := ZicclsmPortField adm
  key _ := zicclsmChunkKey adm
  key_twin _ _ := rfl
  digits_key _ _ _ h :=
    congrArg (fun k => (⟨(zicclsmChunkDigits adm k).1, (zicclsmChunkDigits adm k).2⟩ :
      (w : ℕ) × (Fin w → Fin adm.layout.logT))) h

/-- **Each carry reads no coordinate of a batch point**: Rust's carry products read the record
cells of the base digits alone
(`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:109-142`). -/
theorem zicclsmChunkKeys_width_carry (s : OccupiedSlot adm.occupancy)
    (i : Fin (zicclsmBaseRest adm + 1)) : (zicclsmChunkKeys adm).width s (carry i) = 0 := rfl

end BinaryJoltQed.Piop.Stages
