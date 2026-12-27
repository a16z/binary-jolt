import BinaryJoltQed.Piop.Stages.Ports.Relations

/-!
# The degree bounds of the straddle port relations

Each variable's degree bound in a member is the most columns whose scope holds the variable in
one of its product terms. Counting the columns of the eight relations gives Rust's bounds: the
lane variable has degree at most two, from the pushed weight and the chunk-zero head in
`PortAccess`, and from the increment form and the head in `PortWrite`; a record variable has
degree at most $2 + d + e$ for a family of $d$ cycle chunks and $e$ base chunks, reached by the
record variables of `PortAccess` and `PortWrite` (the tile, $d$ cycle chunks, the lane column
and the $e$ chunk heads, with the pushed weight or the increment form).

Rust's test `unequal_record_windows_align_at_their_ends`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/tests.rs:236-245`) asserts the same
record bound, `cycle.chunks().len() + bases[0].chunks().len() + 2`, and a lane bound of three
for families of wider lane cubes; its comment (lines 248-251) notes that the record rounds
reach $d + e + 2$ in access and write. `Geometry.deg_portAccess` is that check: the record
degree of `PortAccess` is exactly $2 + d + e$.

## Main statements

* `Geometry.degreeBounds`: the concrete model satisfies `StraddlePortModel.DegreeBounds`.
* `Geometry.deg_portAccess`: the record bound is reached by `PortAccess`.
* `Geometry.degreeSum`: the merged degrees of the port group hosted beside a batch of degree at
  most two, with the most cycle and base chunks of the declared families.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

variable {P Field D : Type} {n : ℕ}

/-- The committed reads of `k` fields add `k` to each record variable and nothing to the lane. -/
theorem sum_deg_reads {ℓ : Bool} {k : ℕ} (f : Fin k → Field) (x : Fin (n + ℓ.toNat)) :
    ((reads (P := P) (n := n) (ℓ := ℓ) f).map (Column.deg · x)).sum =
      if x.val < ℓ.toNat then 0 else k := by
  unfold reads
  rw [List.map_map]
  have hc : (Column.deg · x) ∘ Column.read (P := P) (Field := Field) (n := n) (ℓ := ℓ) =
      fun _ => if x.val < ℓ.toNat then 0 else 1 := by
    funext _
    rfl
  rw [hc, List.map_const', List.sum_replicate, List.length_ofFn, smul_eq_mul]
  split_ifs <;> simp only [Nat.mul_zero, Nat.mul_one]

namespace Column

theorem deg_mask (t : P → Fin (2 ^ 1) → F128) (x : Fin (n + true.toNat)) :
    (mask (Field := Field) t).deg x = if x.val < 1 then 1 else 0 :=
  rfl

theorem deg_pub {ℓ : Bool} (t : P → Fin (2 ^ n) → F128) (x : Fin (n + ℓ.toNat)) :
    (pub (Field := Field) t).deg x = if x.val < ℓ.toNat then 0 else 1 :=
  rfl

theorem deg_read {ℓ : Bool} (f : Field) (x : Fin (n + ℓ.toNat)) :
    (read (P := P) f).deg x = if x.val < ℓ.toNat then 0 else 1 :=
  rfl

theorem deg_pubLane (t : P → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (x : Fin (n + true.toNat)) :
    (pubLane (Field := Field) t).deg x = 1 := by
  unfold deg; split_ifs <;> rfl

theorem deg_readLane (f : Field) (x : Fin (n + true.toNat)) :
    (readLane (P := P) f).deg x = 1 := by
  unfold deg; split_ifs <;> rfl

end Column

private theorem eq_of_mem_cond {α : Type} {b : Bool} {y t : α} (h : t ∈ cond b [y] []) :
    t = y := by
  cases b
  · exact absurd h List.not_mem_nil
  · exact List.mem_singleton.mp h

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- Counts the columns of a product term in a variable and closes the bound. -/
local macro "count_columns" : tactic => `(tactic| (
  simp only [ProductTerm.deg, constTerm, drawTerm, List.map_append, List.map_cons, List.map_nil,
    List.sum_append, List.sum_cons, List.sum_nil, sum_deg_reads, Column.deg_mask, Column.deg_pub,
    Column.deg_read, Column.deg_pubLane, Column.deg_readLane, Bool.toNat_true, Bool.toNat_false,
    Bool.cond_false, Bool.cond_true, Relation.lanes]
  split_ifs <;> omega))

/-- **The degree bound of a relation**: at most two in the lane variable and $2 + d + e$ in a
record variable, for a family of at most `d` cycle chunks and at most `e` base chunks. -/
theorem relation_deg_le (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1)) (r : Relation)
    (x : Fin (occ.dim s.1 + r.lanes.toNat)) {d e : ℕ} (hd : G.d ≤ d) (he : G.rest + 1 ≤ e) :
    (relation s G r).deg x ≤ if x.val < r.lanes.toNat then 2 else 2 + d + e := by
  refine MemberProducts.deg_le _ (by split_ifs <;> omega) fun t ht => ?_
  cases r with
  | linkWeights =>
    simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> count_columns
  | linkCount =>
    simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    subst ht
    count_columns
  | linkTable =>
    simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> count_columns
  | oneHot =>
    simp only [relation, List.mem_append, List.mem_map, List.mem_cons, List.not_mem_nil,
      or_false] at ht
    rcases ht with ⟨q, -, rfl⟩ | rfl | rfl | rfl <;> count_columns
  | portAccess =>
    simp only [relation, List.mem_map] at ht
    obtain ⟨h, -, rfl⟩ := ht
    count_columns
  | portWrite =>
    simp only [relation, List.mem_flatMap, List.mem_cons] at ht
    obtain ⟨w, -, h, -, rfl | ht⟩ := ht
    · count_columns
    · rw [eq_of_mem_cond ht]
      count_columns
  | portBounds =>
    simp only [relation, List.mem_map] at ht
    obtain ⟨q, -, rfl⟩ := ht
    have hq := q.1.isLt
    count_columns
  | portOneHot =>
    simp only [relation, List.mem_append, List.mem_map, List.mem_cons, List.mem_flatMap,
      Option.mem_toList, List.not_mem_nil, or_false] at ht
    rcases ht with ⟨q, -, rfl⟩ | rfl | ⟨g, -, rfl | rfl⟩ <;> count_columns

namespace Geometry

variable (G : Geometry occ counts) {O : OracleBundle} {In K : Type} (key : In → K)
  (pub : In → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
    Fin (2 ^ occ.dim s.1) → F128)

/-- **The concrete model has Rust's degree bounds**, for families of at most `d` cycle chunks
and at most `e` base chunks: the lane variable has degree at most two and every variable at most
$2 + d + e$. -/
theorem degreeBounds {d e : ℕ} (hd : ∀ s, (G.shape s).d ≤ d)
    (he : ∀ s, (G.shape s).rest + 1 ≤ e) : (G.model key pub table).DegreeBounds d e where
  lane m k hl hk := by
    have h1 : m.1.2.lanes.toNat = 1 := by rw [hl]; rfl
    refine (relation_deg_le m.slot (G.shape m.slot) m.1.2 k (hd _) (he _)).trans ?_
    simp only [hk, h1, Nat.zero_lt_one, ↓reduceIte, le_refl]
  record m k := (relation_deg_le m.slot (G.shape m.slot) m.1.2 k (hd _) (he _)).trans
    (by split_ifs <;> omega)

/-- **The record bound is reached**: with a head path, a record variable of `PortAccess` has
degree exactly $2 + d + e$ for the family's $d$ cycle chunks and $e$ base chunks, as Rust's
test comment states for access and write
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/tests.rs:248-251`). -/
theorem deg_portAccess (s : OccupiedSlot occ)
    (x : Fin (occ.dim s.1 + Relation.portAccess.lanes.toNat)) (hx : ¬ x.val < 1)
    (hp : (G.shape s).paths ≠ []) :
    (relation s (G.shape s) .portAccess).deg x = 2 + (G.shape s).d + ((G.shape s).rest + 1) := by
  refine le_antisymm ((relation_deg_le s _ _ x le_rfl le_rfl).trans
    (by simp only [Relation.lanes, Bool.toNat_true, hx, ↓reduceIte, le_refl])) ?_
  obtain ⟨h, hs⟩ := List.exists_mem_of_ne_nil _ hp
  refine le_trans (le_of_eq ?_) ((relation s (G.shape s) .portAccess).le_deg x _
    (List.mem_map.mpr ⟨h, hs, rfl⟩))
  simp only [ProductTerm.deg, constTerm, List.map_append, List.map_cons, List.sum_append,
    List.map_nil, List.sum_cons, List.sum_nil, sum_deg_reads, Column.deg_pub, Column.deg_pubLane,
    Column.deg_readLane, Bool.toNat_true, Bool.cond_false, Relation.lanes, hx, ↓reduceIte]
  omega

/-- The most cycle chunks of a declared family. -/
def cycleChunks : ℕ :=
  Finset.univ.sup fun s => (G.shape s).d

/-- The most base chunks of a declared family. -/
def baseChunks : ℕ :=
  Finset.univ.sup fun s => (G.shape s).rest + 1

/-- **The merged degrees of the concrete port group hosted beside a batch of degree at most
two** sum to at most $2 \max(b, M + 1) + M (d + e)$ over the $\max(b, M + 1)$ rounds, for a batch
of `b` rounds and the most cycle chunks `d` and base chunks `e` of the declared families. -/
theorem degreeSum {In₀ Out₀ : Type} (base : Batch O In₀ Out₀)
    (hb : ∀ j, base.degree j ≤ 2) :
    ∑ j : Fin (max base.rounds (occ.M + 1)),
        max (paddedDegree _ base.degree j)
          (paddedDegree _ (straddlePortGroup (G.model key pub table)).degree j) ≤
      2 * max base.rounds (occ.M + 1) + occ.M * (G.cycleChunks + G.baseChunks) :=
  straddlePortGroup_degreeSum _ base hb (G.degreeBounds key pub table
    (fun s => Finset.le_sup (f := fun s => (G.shape s).d) (Finset.mem_univ s))
    (fun s => Finset.le_sup (f := fun s => (G.shape s).rest + 1) (Finset.mem_univ s)))

end Geometry

end StraddlePort

end BinaryJoltQed.Piop.Stages
