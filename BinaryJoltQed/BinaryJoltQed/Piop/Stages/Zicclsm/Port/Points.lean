import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Degree
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Input

/-!
# The port tables as equality-kernel reads of the batch points

The port members `PortAccess` and `PortWrite` read the batch points through their columns: the
pushed weight `ω_{P,π}` reads the address point `a_ram`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:80-104`), and each cycle
chunk `Φ_{r_4}` or `Φ_{r_5}` reads some coordinates of `r_4` or `r_5` through an equality kernel
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`, `CyclePoint::Read` and
`CyclePoint::Value`). This file builds the tail's public data and field tables in that form and
proves that the port sums are multilinear in the points (`ZicclsmPortSumsMultilinear`).

`ZicclsmChunkReads` records, for each endpoint field, which batch point it reads (`side`) and at
which coordinates (`coord`), with the fact that in each product of a port member each coordinate
of a batch point is read by at most one column: the cycle chunks cover disjoint digit ranges of
the cycle index, and the heads and increment forms read no batch point.

## Main definitions

* `ZicclsmChunkReads`: the coordinates of `r_4` and `r_5` that each field reads.
* `zicclsmChunkCells`, `zicclsmChunkPublics`: the field weights and the public data read at the
  points through equality kernels.
* `zicclsmStoredValue`: a chunk value's linear read of the committed cells.
* `zicclsmKernelTable`: the equality kernel at a field's batch point against any chunk values,
  which covers both the linear chunk tables and the decoded tables of an affine layout.

## Main statements

* `zicclsmChunkTable_eq_kernel`: the linear chunk table is the kernel table of the stored reads.
* `zicclsmPortSumsMultilinear_kernel`: the port sums of every kernel table are multilinear.
* `zicclsmPortSumsMultilinear_chunks`: the port sums of the linear chunk tables are multilinear.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

namespace StraddlePort

/-! ## Columns at a varying point -/

section Columns

variable {N n : ℕ} {P Field : Type} (p : (Fin N → F128) → P)
  (tab : (Fin N → F128) → Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128)

theorem degreeWithin_eval_MLE {b : Fin N → ℕ} {m : ℕ}
    (g : (Fin N → F128) → (Fin m → Fin 2) → F128) (hg : ∀ v, DegreeWithin b fun x => g x v)
    (y : Fin m → F128) : DegreeWithin b fun x => eval y (MLE (g x)) := by
  simp only [MLE_eval]
  exact DegreeWithin.sum (F := fun v x => _ * g x v) Finset.univ fun v => (hg v).const_mul _

/-- **A column whose table entries have degree within `b`** in the varying point. -/
def ColumnWithin (b : Fin N → ℕ) : {ℓ : Bool} → Column P Field n ℓ → Prop
  | _, .mask t => ∀ i, DegreeWithin b fun x => t (p x) i
  | _, .pub t => ∀ k, DegreeWithin b fun x => t (p x) k
  | _, .pubLane t => ∀ i k, DegreeWithin b fun x => t (p x) i k
  | _, .read f => ∀ k, DegreeWithin b fun x => tab x f 0 k
  | _, .readLane f => ∀ i k, DegreeWithin b fun x => tab x f i k

theorem ColumnWithin.eval {b : Fin N → ℕ} {ℓ : Bool} (c : Column P Field n ℓ)
    (hc : ColumnWithin p tab b c) (y : Fin (n + ℓ.toNat) → F128) :
    DegreeWithin b fun x => eval y (Column.poly (p x) (tab x) c) := by
  cases c with
  | mask t =>
    simp only [Column.poly, eval_rename]
    exact degreeWithin_eval_MLE _ (fun v => hc _) _
  | pub t =>
    simp only [Column.poly, eval_rename]
    exact degreeWithin_eval_MLE _ (fun v => hc _) _
  | pubLane t =>
    simp only [Column.poly, eval_rename]
    exact degreeWithin_eval_MLE _ (fun v => hc _ _) _
  | read f =>
    simp only [Column.poly, eval_rename]
    exact degreeWithin_eval_MLE _ (fun v => hc _) _
  | readLane f =>
    simp only [Column.poly, eval_rename]
    exact degreeWithin_eval_MLE _ (fun v => hc _ _) _

/-- **A cube sum of column products** has degree within the sum of its columns' bounds. -/
theorem cubeProd_within {ℓ : Bool} (β : Column P Field n ℓ → Fin N → ℕ)
    (cols : List (Column P Field n ℓ)) (h : ∀ c ∈ cols, ColumnWithin p tab (β c) c) :
    DegreeWithin (fun i => (cols.map fun c => β c i).sum) fun x =>
      cubeProd (p x) (tab x) cols := by
  unfold cubeProd
  simp only [map_list_prod, List.map_map, Function.comp_def]
  exact DegreeWithin.sum (F := fun y x => _) Finset.univ fun y =>
    DegreeWithin.list_prod β (fun c x => eval (![0, 1] ∘ y) (Column.poly (p x) (tab x) c))
      cols fun c hc => (h c hc).eval p tab c _

end Columns

/-- **Every endpoint field the column reads satisfies `S`.** Public columns read no field. -/
def Column.ReadsWithin {P Field : Type} {n : ℕ} (S : Field → Prop) :
    {ℓ : Bool} → Column P Field n ℓ → Prop
  | _, .mask _ => True
  | _, .pub _ => True
  | _, .pubLane _ => True
  | _, .read f => S f
  | _, .readLane f => S f

end StraddlePort

namespace DegreeWithin

variable {N : ℕ} {b : Fin N → ℕ}

theorem congr {F G : (Fin N → F128) → F128} (h : DegreeWithin b F) (e : ∀ x, F x = G x) :
    DegreeWithin b G :=
  funext e ▸ h

theorem list_sum {α : Type} (F : α → (Fin N → F128) → F128) :
    ∀ L : List α, (∀ a ∈ L, DegreeWithin b (F a)) →
      DegreeWithin b fun x => (L.map fun a => F a x).sum
  | [], _ => by simpa only [List.map_nil, List.sum_nil] using const b 0
  | a :: L, h => by
    simp only [List.map_cons, List.sum_cons]
    exact (h a List.mem_cons_self).add (list_sum F L fun c hc => h c (List.mem_cons_of_mem a hc))

/-- **The reading of a table at the varying point** has degree one in each coordinate. -/
theorem mleAt_self (t : Fin (2 ^ N) → F128) : DegreeWithin (fun _ => 1) fun x => mleAt x t :=
  (sum Finset.univ fun a => ((eq_comp id Function.injective_id (bits a)).mul_const (t a)).mono
    fun _ => by split_ifs <;> omega).congr fun _ => rfl

end DegreeWithin

/-! ## The chunk coordinates -/

/-- **The batch point an endpoint field reads**: none, `r_4` or `r_5`. -/
inductive ZicclsmCycleSide where
  /-- No batch point. -/
  | quiet
  /-- The batch point `r_4` of `memory.read`. -/
  | read
  /-- The batch point `r_5` of `memory.value`. -/
  | value
  deriving DecidableEq

variable {O : OracleBundle} {admitted : MemoryView} {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- The batch point a side reads; a quiet field reads the zero point, which no port point moves. -/
def ZicclsmCycleSide.point : ZicclsmCycleSide → ZicclsmPortPoints admitted →
    Fin admitted.logT → F128
  | .quiet, _ => 0
  | .read, q => q.r₄
  | .value, q => q.r₅

section Uses

variable {Field : Type} {logT : ℕ} {width : Field → ℕ}

/-- Whether field `f` reads coordinate `i` of the batch point of side `σ`. -/
def chunkUses (side : Field → ZicclsmCycleSide) (coord : (f : Field) → Fin (width f) → Fin logT)
    (σ : ZicclsmCycleSide) (f : Field) (i : Fin logT) : ℕ :=
  if side f = σ ∧ ∃ k, coord f k = i then 1 else 0

/-- The coordinates a column reads, from the coordinates `β` its fields read and the coordinates
`push` the pushed weight reads. -/
def columnUses (β : Field → Fin logT → ℕ) (push : ℕ) {P : Type} {n : ℕ} :
    {ℓ : Bool} → Column P Field n ℓ → Fin logT → ℕ
  | _, .mask _, _ => 0
  | _, .pub _, _ => 0
  | _, .pubLane _, _ => push
  | _, .read f, i => β f i
  | _, .readLane f, i => β f i

end Uses

/-- **The coordinates of the batch points that each endpoint field reads.** A field on side
`read` reads coordinates `coord s f` of `r_4`, one on side `value` those of `r_5`, and a quiet
field reads neither. In every product of `PortAccess` and `PortWrite`, each coordinate of `r_4`
and of `r_5` is read by at most one column, as Rust's cycle chunks read disjoint digit ranges of
the cycle index and its heads and increment forms read no batch point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-213`). -/
structure ZicclsmChunkReads (G : Geometry occ counts) (logT : ℕ) where
  /-- The batch point each field reads. -/
  side : (s : OccupiedSlot occ) → G.Field s → ZicclsmCycleSide
  /-- The number of coordinates each field reads. -/
  width : (s : OccupiedSlot occ) → G.Field s → ℕ
  /-- The coordinates each field reads. -/
  coord : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (width s f) → Fin logT
  /-- A field reads each coordinate once. -/
  coord_injective : ∀ s f, Function.Injective (coord s f)
  /-- Each coordinate of `r_4` is read once in each `PortAccess` product. -/
  access_once : ∀ s, ∀ h ∈ (G.shape s).paths, ∀ i,
    ((accessColumns (n := occ.dim s.1) (G.shape s) h).map fun c =>
      columnUses (chunkUses (side s) (coord s) .read) 0 c i).sum ≤ 1
  /-- Each coordinate of `r_4` is read once in each `PortWrite` product at `r_4`. -/
  guarded_once : ∀ s, ∀ w ∈ (G.shape s).words, ∀ h ∈ (G.shape s).paths, ∀ i,
    ((writeColumns (n := occ.dim s.1) (G.shape s) (G.shape s).cycleRead w h).map fun c =>
      columnUses (chunkUses (side s) (coord s) .read) 0 c i).sum ≤ 1
  /-- Each coordinate of `r_5` is read once in each `PortWrite` product at `r_5`. -/
  written_once : ∀ s, ∀ w ∈ (G.shape s).words, ∀ h ∈ (G.shape s).paths, ∀ i,
    ((writeColumns (n := occ.dim s.1) (G.shape s) (G.shape s).cycleValue w h).map fun c =>
      columnUses (chunkUses (side s) (coord s) .value) 0 c i).sum ≤ 1
  /-- The cycle chunks of `PortAccess` and of the `μ` terms of `PortWrite` read `r_4`
  (`CyclePoint::Read`, `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:149-151`
  and `members.rs:193-196`). -/
  cycleRead_side : ∀ s i, side s ((G.shape s).cycleRead i) = .read
  /-- The cycle chunks of the main terms of `PortWrite` read `r_5` (`CyclePoint::Value`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:193-196`). -/
  cycleValue_side : ∀ s i, side s ((G.shape s).cycleValue i) = .value
  /-- The heads read no batch point: a head term puts the cycle point only on its cycle chunks
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:538-555`). -/
  heads_quiet : ∀ s, ∀ h ∈ (G.shape s).paths, side s h.1 = .quiet ∧
    ∀ i, side s (h.2 i) = .quiet
  /-- The increment forms read no batch point: `PortWrite`'s `word` column is a record read
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:190-196`). -/
  words_quiet : ∀ s, ∀ w ∈ (G.shape s).words, side s w = .quiet
  /-- The link, one-hot, table and bounds members read only fields that read no batch point:
  the link members read the cycle chunks at the link point `u`, the mirrors, the padding and
  the base read (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:51-127`),
  `PortBounds` reads the carries
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:236-281`) and `PortOneHot`
  the head or direct chunks, their mirrors and the padding
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:296-354`). -/
  router_quiet : ∀ m : Member occ, m.1.2 ≠ .portAccess → m.1.2 ≠ .portWrite →
    ∀ t ∈ (G.products m).terms, ∀ c ∈ t.factors, c.ReadsWithin fun f => side m.slot f = .quiet

/-! ## The tables and the public data -/

section Model

variable (view : TableView admitted O) (G : Geometry occ counts)
  (C : ZicclsmChunkReads G admitted.logT)
  (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The weights of field `f` at the port points `q`**: an equality kernel at the coordinates
of the field's batch point, against weights `ω` that read no point. Record `k` of a cycle chunk
is `Σ_v eq(r|_{coord}, v) ω(k, v, ·)`, Rust's `Φ_r` read of the chunk's one-hot cells
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). -/
def zicclsmChunkCells (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) (j : Fin (2 ^ admitted.logT))
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) : F128 :=
  ∑ v, eq ((C.side s f).point q ∘ C.coord s f) (bits v) * ω s f i k v j z

/-- **The stored read of value `v`** of field `f` on lane `i` and record `k`: the weights `ω` of
the value against the committed cells, the indicator cell of `v` when the layout commits one. -/
def zicclsmStoredValue (s : OccupiedSlot occ) (f : G.Field s) (i : Fin (2 ^ 1))
    (k : Fin (2 ^ occ.dim s.1)) (d : O.Data) (v : Fin (2 ^ C.width s f)) : F128 :=
  ∑ j, ∑ z, ω s f i k v j z * view.cells d j z

variable (val : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    O.Data → Fin (2 ^ C.width s f) → F128)

/-- **The equality-kernel table of the chunk values `val`** at the port points `q`: entry
`(i, k)` of field `f` is $\sum_v \mathrm{eq}(r|_{\mathrm{coord}}, v)\, \mathrm{val}(i, k, v)$, with
$r$ the field's batch point. This is Rust's `Φ_r` read of a chunk's indicator vector
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`); the values read no
port point. -/
def zicclsmKernelTable (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (d : O.Data) : Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128 :=
  fun i k => ∑ v, eq ((C.side s f).point q ∘ C.coord s f) (bits v) * val s f i k d v

/-- **The linear chunk table is the kernel table of the stored reads**: reading the committed
cells with the weights `zicclsmChunkCells` is the equality kernel against `zicclsmStoredValue`. -/
theorem zicclsmChunkTable_eq_kernel :
    zicclsmPortTable view G (zicclsmChunkCells view G C ω) =
      zicclsmKernelTable G C (zicclsmStoredValue view G C ω) := by
  funext q s f d i k
  simp only [zicclsmPortTable, zicclsmChunkCells, zicclsmKernelTable, zicclsmStoredValue,
    Finset.sum_mul, Finset.mul_sum, mul_assoc]
  exact (Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm)).symm

variable {PortIn : Type}
  (base : PortIn → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ admitted.logKRam) → F128)

/-- **The public data at the port points**: the pushed weights read the address point `a_ram`
as the reading of the tables `pushW`; the rest reads no point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:80-104`).

This differs from Rust. Rust's pushed weight reads the prefix weights `Ω` of each lane, the bit
point `r_bit`, and the lane and record coordinates of the member's point, not `a_ram`
(`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:276-339`, passed on at
`pipeline.rs:86-105`). `a_ram` enters `PortAccess` and `PortWrite` through the head read
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:206-212`), and `r_bit` enters
the address lift (`reads.rs:179-196`) and `PortWrite`'s increment form through its word reads
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:515-531`). -/
def zicclsmChunkPublics (r : PortIn) (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) :
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1) :=
  { base r s with pushed := fun i k => mleAt q.aRam (pushW r s i k) }

local notation "T" => zicclsmKernelTable G C val
local notation "Pub" => zicclsmChunkPublics base pushW

theorem zicclsmKernelTable_congr {q q' : ZicclsmPortPoints admitted}
    (h : ∀ σ : ZicclsmCycleSide, σ.point q = σ.point q') (s : OccupiedSlot occ) (f : G.Field s)
    (d : O.Data) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) :
    T q s f d i k = T q' s f d i k := by
  simp only [zicclsmKernelTable, h]

/-- The table of a field on side `σ` along a batch point `upd` that moves only side `σ`. -/
private theorem table_along (σ : ZicclsmCycleSide) (q : ZicclsmPortPoints admitted)
    (upd : (Fin admitted.logT → F128) → ZicclsmPortPoints admitted)
    (hσ : ∀ x, σ.point (upd x) = x) (hother : ∀ x τ, τ ≠ σ → τ.point (upd x) = τ.point q)
    (s : OccupiedSlot occ) (f : G.Field s) (d : O.Data) (i : Fin (2 ^ 1))
    (k : Fin (2 ^ occ.dim s.1)) :
    DegreeWithin (chunkUses (C.side s) (C.coord s) σ f) fun x => T (upd x) s f d i k := by
  have kernel (v : Fin (2 ^ C.width s f)) : DegreeWithin (chunkUses (C.side s) (C.coord s) σ f)
      fun x => eq ((C.side s f).point (upd x) ∘ C.coord s f) (bits v) := by
    by_cases hs : C.side s f = σ
    · refine ((DegreeWithin.eq_comp _ (C.coord_injective s f) (bits v)).mono fun i => ?_).congr
        fun x => by rw [hs, hσ]
      simp only [chunkUses, hs, true_and, le_refl]
    · exact (DegreeWithin.const _ (eq ((C.side s f).point q ∘ C.coord s f) (bits v))).congr
        fun x => by rw [hother x _ hs]
  exact (DegreeWithin.sum Finset.univ fun v => (kernel v).mul_const (val s f i k d v)).congr
    fun _ => rfl

variable {N : ℕ} (upd : (Fin N → F128) → ZicclsmPortPoints admitted) (r : PortIn)
  (s : OccupiedSlot occ) (d : O.Data) (β : G.Field s → Fin N → ℕ)

/-- The columns of `PortWrite` along a moving point. -/
private theorem write_within (htab : ∀ f i k, DegreeWithin (β f) fun x => T (upd x) s f d i k)
    (cycle : Fin (G.shape s).d → G.Field s) (w : G.Field s)
    (h : G.Field s × (Fin (G.shape s).rest → G.Field s)) :
    ∀ c ∈ writeColumns (n := occ.dim s.1) (G.shape s) cycle w h,
      ColumnWithin (fun x => Pub r (upd x) s) (fun x f => T (upd x) s f d)
        (columnUses β 0 c) c := by
  intro c hc
  simp only [writeColumns, reads, List.mem_append, List.mem_cons, List.mem_map,
    List.mem_nil_iff, or_false] at hc
  rcases hc with ((rfl | rfl) | ⟨f, _, rfl⟩) | rfl | ⟨f, _, rfl⟩
  · exact fun k => (DegreeWithin.const _ ((base r s).tile k)).congr fun _ => rfl
  · exact htab w
  · exact htab f 0
  · exact htab h.1
  · exact htab f 0

/-- The columns of `PortAccess` along a moving point. -/
private theorem access_within (bP : ℕ)
    (htab : ∀ f i k, DegreeWithin (β f) fun x => T (upd x) s f d i k)
    (hpush : ∀ i k, DegreeWithin (fun _ => bP) fun x => mleAt (upd x).aRam (pushW r s i k))
    (h : G.Field s × (Fin (G.shape s).rest → G.Field s)) :
    ∀ c ∈ accessColumns (n := occ.dim s.1) (G.shape s) h,
      ColumnWithin (fun x => Pub r (upd x) s) (fun x f => T (upd x) s f d)
        (columnUses β bP c) c := by
  intro c hc
  simp only [accessColumns, reads, List.mem_append, List.mem_cons, List.mem_map,
    List.mem_nil_iff, or_false] at hc
  rcases hc with ((rfl | rfl) | ⟨f, _, rfl⟩) | rfl | ⟨f, _, rfl⟩
  · exact hpush
  · exact fun k => (DegreeWithin.const _ ((base r s).tile k)).congr fun _ => rfl
  · exact htab f 0
  · exact htab h.1
  · exact htab f 0

/-- **The `PortAccess` sum along a moving point** is the reading of its values on the cube. -/
private theorem access_along (bP : ℕ)
    (htab : ∀ f i k, DegreeWithin (β f) fun x => T (upd x) s f d i k)
    (hpush : ∀ i k, DegreeWithin (fun _ => bP) fun x => mleAt (upd x).aRam (pushW r s i k))
    (hb : ∀ h ∈ (G.shape s).paths, ∀ i,
      ((accessColumns (n := occ.dim s.1) (G.shape s) h).map fun c =>
        columnUses β bP c i).sum ≤ 1) (y : Fin N → F128) :
    zicclsmAccessSum Pub G T r (upd y) d s =
      mleAt y fun j => zicclsmAccessSum Pub G T r (upd (bits j)) d s :=
  DegreeWithin.eq_mleAt (fun _ => le_rfl) ((DegreeWithin.list_sum (fun h x =>
    cubeProd (Pub r (upd x) s) (fun f => T (upd x) s f d)
      (accessColumns (n := occ.dim s.1) (G.shape s) h)) _ fun h hh =>
    (cubeProd_within (fun x => Pub r (upd x) s) (fun x f => T (upd x) s f d)
      (fun c => columnUses β bP c) _ (access_within G C val base pushW upd r s d β bP htab
        hpush h)).mono (hb h hh)).congr fun _ => rfl) y

/-- **A `PortWrite` sum along a moving point** is the reading of its values on the cube. -/
private theorem write_along (htab : ∀ f i k, DegreeWithin (β f) fun x => T (upd x) s f d i k)
    (cycle : Fin (G.shape s).d → G.Field s)
    (hb : ∀ w ∈ (G.shape s).words, ∀ h ∈ (G.shape s).paths, ∀ i,
      ((writeColumns (n := occ.dim s.1) (G.shape s) cycle w h).map fun c =>
        columnUses β 0 c i).sum ≤ 1) (y : Fin N → F128) :
    writeSum (G.shape s) cycle (Pub r (upd y) s) (fun f => T (upd y) s f d) =
      mleAt y fun j =>
        writeSum (G.shape s) cycle (Pub r (upd (bits j)) s) (fun f => T (upd (bits j)) s f d) :=
  DegreeWithin.eq_mleAt (fun _ => le_rfl) ((DegreeWithin.list_sum (fun w x =>
    ((G.shape s).paths.map fun h => cubeProd (Pub r (upd x) s) (fun f => T (upd x) s f d)
      (writeColumns (n := occ.dim s.1) (G.shape s) cycle w h)).sum) _ fun w hw =>
    DegreeWithin.list_sum _ _ fun h hh =>
    (cubeProd_within (fun x => Pub r (upd x) s) (fun x f => T (upd x) s f d)
      (fun c => columnUses β 0 c) _ (write_within G C val base pushW upd r s d β htab cycle w
        h)).mono (hb w hw h hh)).congr fun _ => rfl) y

end Model

section Directions

variable (G : Geometry occ counts) (C : ZicclsmChunkReads G admitted.logT)
  (val : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    O.Data → Fin (2 ^ C.width s f) → F128)
  {PortIn : Type}
  (base : PortIn → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ admitted.logKRam) → F128)
  (r : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data) (s : OccupiedSlot occ)

local notation "T" => zicclsmKernelTable G C val
local notation "Pub" => zicclsmChunkPublics base pushW

/-- A point that moves `a_ram` or `p` leaves the tables fixed. -/
private theorem table_fixed {N : ℕ} (upd : (Fin N → F128) → ZicclsmPortPoints admitted)
    (h : ∀ x (σ : ZicclsmCycleSide), σ.point (upd x) = σ.point q) (f : G.Field s)
    (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) :
    DegreeWithin (fun _ => 0) fun x => T (upd x) s f d i k :=
  (DegreeWithin.const _ (T q s f d i k)).congr fun x =>
    (zicclsmKernelTable_congr G C val (h x) s f d i k).symm

private theorem access_aRam :
    zicclsmAccessSum Pub G T r q d s =
      mleAt q.aRam fun k => zicclsmAccessSum Pub G T r { q with aRam := bits k } d s :=
  access_along G C val base pushW (fun x => { q with aRam := x }) r s d (fun _ _ => 0) 1
    (fun f i k => table_fixed G C val q d s _ (fun _ σ => by cases σ <;> rfl) f i k)
    (fun i k => DegreeWithin.mleAt_self _)
    (fun h _ i => by simp [accessColumns, reads, columnUses, List.sum_ofFn]) q.aRam

private theorem access_r₄ :
    zicclsmAccessSum Pub G T r q d s =
      mleAt q.r₄ fun j => zicclsmAccessSum Pub G T r { q with r₄ := bits j } d s :=
  access_along G C val base pushW (fun x => { q with r₄ := x }) r s d
    (chunkUses (C.side s) (C.coord s) .read) 0
    (fun f i k => table_along G C val .read q _ (fun _ => rfl)
      (fun _ τ hτ => by cases τ <;> first | rfl | exact absurd rfl hτ) s f d i k)
    (fun i k => (DegreeWithin.const _ (mleAt q.aRam (pushW r s i k))).congr fun _ => rfl)
    (C.access_once s) q.r₄

private theorem write_aRam (cycle : Fin (G.shape s).d → G.Field s) :
    writeSum (G.shape s) cycle (Pub r q s) (fun f => T q s f d) =
      mleAt q.aRam fun k => writeSum (G.shape s) cycle (Pub r { q with aRam := bits k } s)
        (fun f => T { q with aRam := bits k } s f d) :=
  write_along G C val base pushW (fun x => { q with aRam := x }) r s d (fun _ _ => 0)
    (fun f i k => table_fixed G C val q d s _ (fun _ σ => by cases σ <;> rfl) f i k) cycle
    (fun w _ h _ i => by simp [writeColumns, reads, columnUses, List.sum_ofFn]) q.aRam

private theorem write_p (cycle : Fin (G.shape s).d → G.Field s) :
    writeSum (G.shape s) cycle (Pub r q s) (fun f => T q s f d) =
      mleAt q.p fun b => writeSum (G.shape s) cycle (Pub r { q with p := bits b } s)
        (fun f => T { q with p := bits b } s f d) :=
  write_along G C val base pushW (fun x => { q with p := x }) r s d (fun _ _ => 0)
    (fun f i k => table_fixed G C val q d s _ (fun _ σ => by cases σ <;> rfl) f i k) cycle
    (fun w _ h _ i => by simp [writeColumns, reads, columnUses, List.sum_ofFn]) q.p

private theorem write_r₄ :
    writeSum (G.shape s) (G.shape s).cycleRead (Pub r q s) (fun f => T q s f d) =
      mleAt q.r₄ fun j => writeSum (G.shape s) (G.shape s).cycleRead
        (Pub r { q with r₄ := bits j } s) (fun f => T { q with r₄ := bits j } s f d) :=
  write_along G C val base pushW (fun x => { q with r₄ := x }) r s d
    (chunkUses (C.side s) (C.coord s) .read)
    (fun f i k => table_along G C val .read q _ (fun _ => rfl)
      (fun _ τ hτ => by cases τ <;> first | rfl | exact absurd rfl hτ) s f d i k)
    _ (C.guarded_once s) q.r₄

private theorem write_r₅ :
    writeSum (G.shape s) (G.shape s).cycleValue (Pub r q s) (fun f => T q s f d) =
      mleAt q.r₅ fun j => writeSum (G.shape s) (G.shape s).cycleValue
        (Pub r { q with r₅ := bits j } s) (fun f => T { q with r₅ := bits j } s f d) :=
  write_along G C val base pushW (fun x => { q with r₅ := x }) r s d
    (chunkUses (C.side s) (C.coord s) .value)
    (fun f i k => table_along G C val .value q _ (fun _ => rfl)
      (fun _ τ hτ => by cases τ <;> first | rfl | exact absurd rfl hτ) s f d i k)
    _ (C.written_once s) q.r₅

end Directions

/-- **The port sums of the equality-kernel tables are multilinear in the points**: with the
public data `zicclsmChunkPublics` and the kernel table of any chunk values `val`, each port sum is
the reading of its values on the cube, in `(a_ram, r_4)` for `PortAccess`, in `(a_ram, p, r_5)`
for the write at `r_5` and in `(a_ram, p, r_4)` for the write at `r_4`. -/
theorem zicclsmPortSumsMultilinear_kernel (G : Geometry occ counts)
    (C : ZicclsmChunkReads G admitted.logT)
    (val : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
      O.Data → Fin (2 ^ C.width s f) → F128)
    {PortIn : Type}
    (base : PortIn → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
      Fin (2 ^ admitted.logKRam) → F128) :
    ZicclsmPortSumsMultilinear (zicclsmChunkPublics base pushW) G (zicclsmKernelTable G C val) where
  access r q d s := by
    refine (access_aRam G C val base pushW r q d s).trans ?_
    rw [← mleAt_mleAt]
    exact congrArg (mleAt q.aRam) (funext fun k => access_r₄ G C val base pushW r _ d s)
  written r q d s :=
    (write_r₅ G C val base pushW r q d s).trans (congrArg (mleAt q.r₅) (funext fun j =>
      (write_aRam G C val base pushW r _ d s _).trans (congrArg (mleAt q.aRam) (funext fun k =>
        write_p G C val base pushW r _ d s _))))
  guarded r q d s _ := by
    rw [← twoPartValue_mleAt, ← mleAt_mleAt]
    exact (write_aRam G C val base pushW r q d s _).trans (congrArg (mleAt q.aRam) (funext
      fun k => (write_r₄ G C val base pushW r _ d s).trans (congrArg (mleAt q.r₄) (funext
        fun j => write_p G C val base pushW r _ d s _))))

/-- **The port sums of the linear chunk tables are multilinear in the points**: the public data
`zicclsmChunkPublics` and the weights `zicclsmChunkCells`, the kernel table of the stored reads
(`zicclsmChunkTable_eq_kernel`). -/
theorem zicclsmPortSumsMultilinear_chunks (view : TableView admitted O) (G : Geometry occ counts)
    (C : ZicclsmChunkReads G admitted.logT)
    (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
      Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    {PortIn : Type}
    (base : PortIn → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
      Fin (2 ^ admitted.logKRam) → F128) :
    ZicclsmPortSumsMultilinear (zicclsmChunkPublics base pushW) G
      (zicclsmPortTable view G (zicclsmChunkCells view G C ω)) := by
  rw [zicclsmChunkTable_eq_kernel]
  exact zicclsmPortSumsMultilinear_kernel G C _ base pushW

end BinaryJoltQed.Piop.Stages
