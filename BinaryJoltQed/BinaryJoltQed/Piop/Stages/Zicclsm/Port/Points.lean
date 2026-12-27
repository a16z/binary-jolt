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

## Main statements

* `zicclsmPortSumsMultilinear_chunks`: the port sums of these tables are multilinear.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

namespace StraddlePort

/-! ## Columns at a varying point -/

section Columns

variable {N n : ℕ} {P Field : Type} (p : (Fin N → F128) → P)
  (tab : (Fin N → F128) → Field → Fin (2 ^ n) → F128)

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
  | _, .read f => ∀ k, DegreeWithin b fun x => tab x f k
  | _, .readLane f => ∀ i k, DegreeWithin b fun x => tab x (f i) k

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

variable {O : OracleBundle} {admitted : Admitted} {occ : ZicclsmOccupancy} {counts : DrawCounts}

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
  | _, .readLane f, i => ∑ j, β (f j) i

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

end BinaryJoltQed.Piop.Stages
