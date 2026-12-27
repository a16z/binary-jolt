import BinaryJoltQed.Piop.Stages.Ports.Relations

/-!
# Logical reads and sent endpoint fields

A port family's members read logical functionals: a cycle chunk at the read point, at the value
point, at the link point, a mirror read, a head. Rust does not send one endpoint value per
logical functional. It groups them into sent fields: a read whose support is empty is a constant
and sends nothing, and two reads in the same alias class of one pointer digit share one sent
field (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`). The classes
are those of `Linear::alias_index`: a carry at a singleton or full support, and in an affine
binary digit every normalized read of its one committed column
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`). Each logical functional
keeps its own constant: the verifier pairs every sent field with the constant of its first
functional and of each alias (`endpoint.rs:551-572`), and the terminal of a functional is the sent
value of its field plus the functional's constant.

The value point of the cycle chunks exists only for a writing family: Rust lists the cycle
functionals as the read point, the value point when the family writes, and the link point
(`endpoint.rs:407-420`). A load family therefore sends no value-side field.

This module models both. `firstReads` is Rust's grouping, returning the first functional of each
sent field in Rust's order; `cycleReads` is the cycle part of Rust's list. `Grouping` maps the
logical reads of a `Geometry` (its `Field`s) to sent fields, and `Geometry.modelLane` is the port
model whose endpoint fields are the sent fields, with constants on the logical reads.

Rust's digit-zero constant of a chunk that holds lane bits depends on the lane: it is a dot
product of the lane and address equality tables
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`, `:231-235`).
`LaneTables` gives each logical read a constant on each lane vertex, and the terminal adds their
interpolation at the family's lane coordinate (`laneConst`). The members' claims are the sums of
the affine tables, linear part plus the constant of the entry's lane (`LaneTables.affine`), so the
honest terminal, the degree bounds and the gap bound are those of `Geometry.model` on these
tables.

## Main definitions

* `PortRead`, `firstReads`, `classFirst`: a read in Rust's order, its grouping and the first
  functional of a class.
* `CyclePoint`, `cycleKeys`, `cycleReads`: Rust's cycle functionals.
* `Grouping`: the logical reads of a geometry grouped into sent fields.
* `laneConst`, `Geometry.LaneTables`, `Geometry.LaneTables.affine`: constants on the lane vertices,
  their interpolation at the lane coordinate, and the affine tables.
* `Geometry.modelLane`: the port model with sent fields and lane constants.
* `Grouping.id`: one sent field per logical read.

## Main statements

* `firstReads_cycle_affine`: in an affine binary cycle digit, the sent cycle fields are the
  read-point chunks, one per chunk, whatever the family writes or links.
* `classFirst_cycle_affine`: the value-point and link-point reads of chunk `j` alias the
  read-point read of chunk `j`.
* `firstReads_cycle_plain`: otherwise every cycle functional is its own field, in Rust's order,
  and a load sends no value-point field (`cycleKeys_load`).
* `endpointRead_laneConst`: a field's linear read plus its interpolated constant is the read of
  its affine table; with `MemberProducts.value_congr` this is the honest terminal of
  `Geometry.modelLane`.
* `Geometry.modelLane_id_term`, `Geometry.modelLane_id_summand`: with one field per read and
  constants equal on both lanes, `Geometry.modelLane` has the terminals and polynomials of
  `Geometry.model`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

section Order

variable {Key : Type}

/-- **A read in Rust's endpoint order**: its logical functional, whether its support is empty
(`Linear::is_constant`), and its alias class, a digit and a class index within it
(`Linear::alias_index`, `crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`).
-/
structure PortRead (Key : Type) where
  /-- The logical functional. -/
  key : Key
  /-- The read has empty support: it is a constant and sends nothing. -/
  constant : Bool
  /-- The alias class, a digit and a class within it, if the read may alias. -/
  class? : Option (ℕ × ℕ)

/-- **Rust's grouping of reads into sent fields**, `EndpointGroups::add_linear`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`): the first
functional of each sent field, in order. A constant read is skipped; a read without a class adds
a field; a read with a class adds a field only if no earlier read had that class, and otherwise
becomes an alias of that read's field. `seen` holds the classes met so far. -/
def firstReads : List (ℕ × ℕ) → List (PortRead Key) → List Key
  | _, [] => []
  | seen, r :: rs =>
    if r.constant then firstReads seen rs else
    match r.class? with
    | none => r.key :: firstReads seen rs
    | some c => if c ∈ seen then firstReads seen rs else r.key :: firstReads (c :: seen) rs

/-- **The first functional of a class**: the field that a read of class `c` aliases. -/
def classFirst (c : ℕ × ℕ) : List (PortRead Key) → Option Key
  | [] => none
  | r :: rs => if !r.constant && r.class? = some c then some r.key else classFirst c rs

/-- Reads whose classes were all met add no field. -/
theorem firstReads_of_seen (seen : List (ℕ × ℕ)) (rs : List (PortRead Key))
    (h : ∀ r ∈ rs, r.constant = false ∧ ∃ c ∈ seen, r.class? = some c) :
    firstReads seen rs = [] := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨hc, c, hc', hr⟩ := h r List.mem_cons_self
    simp only [firstReads, hc, hr, hc', ↓reduceIte, Bool.false_eq_true]
    exact ih fun r' h' => h r' (List.mem_cons_of_mem _ h')

/-- Reads without classes are each their own field. -/
theorem firstReads_of_none (seen : List (ℕ × ℕ)) (rs : List (PortRead Key))
    (h : ∀ r ∈ rs, r.constant = false ∧ r.class? = none) :
    firstReads seen rs = rs.map PortRead.key := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    obtain ⟨hc, hr⟩ := h r List.mem_cons_self
    simp only [firstReads, hc, hr, Bool.false_eq_true, ↓reduceIte, List.map_cons]
    exact congrArg _ (ih fun r' h' => h r' (List.mem_cons_of_mem _ h'))

end Order

/-- **The points of a cycle read**, Rust's `CyclePoint`: `Φ_{r_4}`, `Φ_{r_5}` and the link
point. -/
inductive CyclePoint
  | read
  | value
  | link
  deriving DecidableEq

/-- **Rust's cycle functionals of a family with `d` cycle chunks**: every chunk at the read point,
then at the value point when the family writes, then at the link point when it links
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:407-420`). -/
def cycleKeys (writes links : Bool) (d : ℕ) : List (CyclePoint × Fin d) :=
  ((List.finRange d).map fun j => (.read, j)) ++
    ((if writes then (List.finRange d).map fun j => (.value, j) else []) ++
      (if links then (List.finRange d).map fun j => (.link, j) else []))

/-- **A load has no value-point functional.** -/
theorem cycleKeys_load (links : Bool) (d : ℕ) (j : Fin d) :
    (CyclePoint.value, j) ∉ cycleKeys false links d := by
  cases links <;> simp [cycleKeys]

/-- **The cycle reads in Rust's order**: a plain cycle read has nonempty support, and in an affine
binary digit (`affineBinary`) it has class zero of its chunk, otherwise no class
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-157`,
`endpoint.rs:406`). -/
def cycleReads (affineBinary writes links : Bool) (d : ℕ) :
    List (PortRead (CyclePoint × Fin d)) :=
  (cycleKeys writes links d).map fun k =>
    ⟨k, false, if affineBinary then some (k.2.val, 0) else none⟩

/-- The read-point pass of an affine binary digit adds one field per chunk. -/
private theorem firstReads_readPass {d : ℕ} (seen : List (ℕ × ℕ)) (l : List (Fin d))
    (rest : List (PortRead (CyclePoint × Fin d))) (hl : l.Nodup)
    (hs : ∀ j ∈ l, (j.val, 0) ∉ seen)
    (hr : ∀ r ∈ rest, r.constant = false ∧
      ∃ c ∈ l.map (fun j => (j.val, 0)) ++ seen, r.class? = some c) :
    firstReads seen ((l.map fun j => (⟨(.read, j), false, some (j.val, 0)⟩ :
      PortRead (CyclePoint × Fin d))) ++ rest) = l.map fun j => (.read, j) := by
  induction l generalizing seen with
  | nil => exact firstReads_of_seen seen rest hr
  | cons j l ih =>
    simp only [List.map_cons, List.cons_append, firstReads, Bool.false_eq_true, ↓reduceIte,
      hs j List.mem_cons_self]
    refine congrArg _ (ih _ (List.nodup_cons.mp hl).2 (fun i hi hm => ?_) fun r h => ?_)
    · rcases List.mem_cons.mp hm with he | he
      · exact (List.nodup_cons.mp hl).1 ((Fin.ext (congrArg Prod.fst he) : i = j) ▸ hi)
      · exact hs i (List.mem_cons_of_mem _ hi) he
    · obtain ⟨hc, c, hm, hcl⟩ := hr r h
      refine ⟨hc, c, ?_, hcl⟩
      simp only [List.map_cons, List.cons_append, List.mem_cons, List.mem_append] at hm ⊢
      tauto

/-- **In an affine binary cycle digit the sent cycle fields are the read-point chunks**: one per
chunk, in chunk order, whether or not the family writes or links. -/
theorem firstReads_cycle_affine (writes links : Bool) (d : ℕ) :
    firstReads [] (cycleReads true writes links d) = (List.finRange d).map fun j => (.read, j) := by
  rw [cycleReads, cycleKeys, List.map_append, List.map_map]
  refine firstReads_readPass [] _ _ (List.nodup_finRange d) (fun _ _ h => by cases h)
    fun r h => ?_
  obtain ⟨k, _, rfl⟩ := List.mem_map.mp h
  exact ⟨rfl, (k.2.val, 0),
    List.mem_append_left _ (List.mem_map.mpr ⟨k.2, List.mem_finRange _, rfl⟩), rfl⟩

/-- **In an affine binary cycle digit, every cycle read of chunk `j` aliases the read-point read
of chunk `j`**: the value-point and link-point reads send nothing of their own. -/
theorem classFirst_cycle_affine (writes links : Bool) {d : ℕ} (j : Fin d) :
    classFirst (j.val, 0) (cycleReads true writes links d) = some (.read, j) := by
  rw [cycleReads, cycleKeys, List.map_append, List.map_map]
  suffices h : ∀ (l : List (Fin d)) (rest : List (PortRead (CyclePoint × Fin d))), j ∈ l →
      classFirst (j.val, 0) ((l.map fun i => (⟨(.read, i), false, some (i.val, 0)⟩ :
        PortRead (CyclePoint × Fin d))) ++ rest) = some (.read, j) from
    h _ _ (List.mem_finRange j)
  intro l rest hj
  induction l with
  | nil => cases hj
  | cons i l ih =>
    simp only [List.map_cons, List.cons_append, classFirst, Bool.not_false, Bool.true_and,
      Option.some.injEq, Prod.mk.injEq, and_true]
    split_ifs with h
    · obtain rfl : i = j := Fin.ext (by simpa using h)
      rfl
    · exact ih ((List.mem_cons.mp hj).resolve_left fun he => h (by simp [he]))

/-- **Outside an affine binary digit every cycle functional is its own sent field**, in Rust's
order; with `cycleKeys_load`, a load sends no value-point field. -/
theorem firstReads_cycle_plain (writes links : Bool) (d : ℕ) :
    firstReads [] (cycleReads false writes links d) = cycleKeys writes links d := by
  rw [cycleReads, firstReads_of_none _ _ fun r h => by
    obtain ⟨k, _, rfl⟩ := List.mem_map.mp h
    exact ⟨rfl, rfl⟩, List.map_map]
  exact List.map_id _

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- **The sent fields of a geometry**: the logical reads of each family, the geometry's `Field`s,
grouped into the endpoint fields that the prover sends. `send` maps a logical read to its field,
and `first` picks the field's first functional, Rust's `FieldIndex::first`; the others are its
aliases (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`). The reads of
one field have one scope. -/
structure Grouping (G : Geometry occ counts) where
  /-- The sent endpoint fields of each family. -/
  Sent : OccupiedSlot occ → Type
  /-- The sent fields are finitely many. -/
  [sentFintype : ∀ s, Fintype (Sent s)]
  /-- Sent fields can be compared. -/
  [sentDecEq : ∀ s, DecidableEq (Sent s)]
  /-- The field that a logical read is sent in. -/
  send : (s : OccupiedSlot occ) → G.Field s → Sent s
  /-- The first functional of each sent field. -/
  first : (s : OccupiedSlot occ) → Sent s → G.Field s
  /-- A field's first functional is sent in that field. -/
  send_first : ∀ s φ, send s (first s φ) = φ
  /-- A logical read has the scope of its field's first functional. -/
  lane_first : ∀ s f, G.lane s (first s (send s f)) = G.lane s f

attribute [instance] Grouping.sentFintype Grouping.sentDecEq



/-! ### Constants on the lane vertices -/

/-- **A constant interpolated at the sampled lane point**: for a read on lane and records, the
multilinear extension at the lane coordinate `z` of the constants `κ` on the two lane vertices;
for a read on the records only, the lane-zero constant. Rust's digit-zero constant of a pointer
chunk that holds lane bits is `Σ_ℓ eq(z, ℓ) κ_ℓ`, a dot product of the lane equality table with
address equality weights
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`, `:231-235`). -/
def laneConst (lane : Bool) (z : Fin 1 → F128) (κ : Fin (2 ^ 1) → F128) : F128 :=
  if lane then mleAt z κ else κ 0

/-- A constant equal on both lane vertices is read as itself. -/
theorem laneConst_const (lane : Bool) (z : Fin 1 → F128) (κ : F128) :
    laneConst lane z (fun _ => κ) = κ := by
  cases lane
  · rfl
  · exact mleAt_const z κ

/-- **A table with lane-indexed constants reads as its linear part plus the interpolated
constant.** -/
theorem endpointRead_laneConst {n : ℕ} (lane : Bool) (z : Fin 1 → F128) (y : Fin n → F128)
    (t : Fin (2 ^ 1) → Fin (2 ^ n) → F128) (κ : Fin (2 ^ 1) → F128) :
    endpointRead lane z y t + laneConst lane z κ =
      endpointRead lane z y (fun i k => t i k + κ i) + 0 := by
  rw [add_zero]
  cases lane
  · exact (mleAt_affine y (t 0) (κ 0)).symm
  · simp only [endpointRead, laneConst, ↓reduceIte, ← mleAt_mleAt, mleAt_affine]
    exact (mleAt_add z _ _).symm

variable {P Draw Field : Type} {n : ℕ}

/-- The verifier's value of a column depends on the sent values and constants only through their
sums. -/
theorem Column.value_congr (p : P) {κ κ' sent sent' : Field → F128}
    (h : ∀ f, sent f + κ f = sent' f + κ' f) {ℓ : Bool} (x : Fin (n + ℓ.toNat) → F128)
    (c : Column P Field n ℓ) : c.value p κ sent x = c.value p κ' sent' x := by
  cases c <;> first | rfl | exact h _

theorem MemberProducts.value_congr {ℓ : Bool} (M : MemberProducts P Draw Field n ℓ) (p : P)
    (τ : Fin n → Draw) (c : Draw → F128) {κ κ' sent sent' : Field → F128}
    (h : ∀ f, sent f + κ f = sent' f + κ' f) (x : Fin (n + ℓ.toNat) → F128) :
    M.value p τ c κ sent x = M.value p τ c κ' sent' x := by
  unfold MemberProducts.value ProductTerm.value
  exact congrArg List.sum (List.map_congr_left fun t _ => congrArg (_ * ·) (congrArg (_ * ·)
    (congrArg List.prod (List.map_congr_left fun col _ => Column.value_congr p h x col))))

namespace Geometry

variable {G : Geometry occ counts} {O : OracleBundle} {K : Type}

variable (G O K) in
/-- **Tables with constants on the lane vertices**, as polynomials in the port draw: each logical
read's linear table and its constant on each lane vertex, which Rust computes from the lane and
address equality tables, so that it differs between lanes
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`, `:231-235`). -/
structure LaneTables where
  /-- The linear table of each logical read. -/
  lin : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
    Fin (2 ^ occ.dim s.1) → MvPolynomial (DrawIndex occ counts) F128
  /-- The constant of each logical read on each lane vertex. -/
  const : K → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) →
    MvPolynomial (DrawIndex occ counts) F128
  /-- A table entry has draw degree at most that of its read. -/
  lin_le : ∀ k s f d i j, (lin k s f d i j).totalDegree ≤ (G.drawn s f).toNat
  /-- A constant has draw degree at most that of its read. -/
  const_le : ∀ k s f i, (const k s f i).totalDegree ≤ (G.drawn s f).toNat

/-- **The affine tables**, the linear part plus the constant of the entry's lane, as drawn tables
with zero constants: the tables whose sums the members' claims are. -/
def LaneTables.affine (T : LaneTables G O K) : G.DrawnTables O K where
  lin k s f d i j := T.lin k s f d i j + T.const k s f i
  const _ _ _ := 0
  lin_le k s f d i j :=
    (totalDegree_add _ _).trans (max_le (T.lin_le k s f d i j) (T.const_le k s f i))
  const_le _ _ _ := totalDegree_zero.le.trans (Nat.zero_le _)

/-- Constants equal on both lane vertices. -/
def DrawnTables.toLane (T : G.DrawnTables O K) : LaneTables G O K where
  lin := T.lin
  const k s f _ := T.const k s f
  lin_le := T.lin_le
  const_le k s f _ := T.const_le k s f

/-- **The reads of one sent field have one linear table.** -/
def LaneTables.Aliased (T : LaneTables G O K) (E : Grouping G) : Prop :=
  ∀ k s f d, T.lin k s (E.first s (E.send s f)) d = T.lin k s f d

variable {In : Type}

variable (G) in
/-- **The port model with sent fields and lane constants**: the members' claims, polynomials and
gaps are those of the affine tables `T.affine`, the prover sends one value per field of the
grouping `E`, the linear table of its first functional, and the terminal reads each logical read
as the sent value of its field plus the read's constants interpolated at the family's lane
coordinate (`laneConst`; `crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:551-572`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`). -/
def modelLane (E : Grouping G) (key : In → K)
    (pub : In → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (T : LaneTables G O K) (hT : T.Aliased E) :
    StraddlePortModel occ counts O In where
  Field := E.Sent
  Key := K
  key := key
  lane s φ := G.lane s (E.first s φ)
  table k c s φ d i j := eval c (T.lin k s (E.first s φ) d i j)
  degree := (G.model key pub T.affine).degree
  degree_pos := (G.model key pub T.affine).degree_pos
  claim := (G.model key pub T.affine).claim
  summand := (G.model key pub T.affine).summand
  term x r sent m := (G.products m).value (pub x.1 m.slot) (tauIdx m.slot) x.2
    (fun f => laneConst (G.lane m.slot f) (lanePoint r m.1.1)
      fun i => eval x.2 (T.const (key x.1) m.slot f i))
    (fun f => sent m.slot (E.send m.slot f)) (m.window.point r)
  gap := (G.model key pub T.affine).gap
  degree_le := (G.model key pub T.affine).degree_le
  term_honest x d r m :=
    ((G.products m).value_congr _ _ _ (fun f => by
      dsimp only
      rw [E.lane_first, hT]
      refine (endpointRead_laneConst _ _ _ _ _).trans ?_
      show _ = endpointRead (G.lane m.slot f) _ _
        (fun i j => eval x.2 (T.lin (key x.1) m.slot f d i j + T.const (key x.1) m.slot f i)) +
          eval x.2 0
      simp only [map_add, map_zero]) _).trans
      ((G.model key pub T.affine).term_honest x d r m)
  eval_gap := (G.model key pub T.affine).eval_gap
  gap_degree := (G.model key pub T.affine).gap_degree

end Geometry


/-- **Every logical read its own sent field**, the grouping of `Geometry.model`. -/
def Grouping.id (G : Geometry occ counts) : Grouping G where
  Sent := G.Field
  send _ f := f
  first _ φ := φ
  send_first _ _ := rfl
  lane_first _ _ := rfl

namespace Geometry

variable {G : Geometry occ counts} {O : OracleBundle} {K In : Type}

theorem DrawnTables.toLane_aliased (T : G.DrawnTables O K) : T.toLane.Aliased (Grouping.id G) :=
  fun _ _ _ _ => rfl

/-- **`Geometry.model` is `Geometry.modelLane` with one field per read and constants equal on both
lanes**: the terminals agree. -/
theorem modelLane_id_term (key : In → K)
    (pub : In → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (T : G.DrawnTables O K) (x : WithValue In (PortsDraw occ counts)) (r : Fin (occ.M + 1) → F128)
    (sent : (s : OccupiedSlot occ) → G.Field s → F128) (m : Member occ) :
    (G.modelLane (Grouping.id G) key pub T.toLane T.toLane_aliased).term x r sent m =
      (G.model key pub T).term x r sent m := by
  simp only [Geometry.modelLane, Geometry.model, Grouping.id, DrawnTables.toLane, laneConst_const]

/-- **With one field per read and constants equal on both lanes, `Geometry.modelLane` has the
polynomials of `Geometry.model`**, and so its claims' sums. -/
theorem modelLane_id_summand (key : In → K)
    (pub : In → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (T : G.DrawnTables O K) (x : WithValue In (PortsDraw occ counts)) (d : O.Data)
    (m : Member occ) :
    (G.modelLane (Grouping.id G) key pub T.toLane T.toLane_aliased).summand x d m =
      (G.model key pub T).summand x d m := by
  simp only [Geometry.modelLane, Geometry.model, LaneTables.affine, DrawnTables.toLane, map_add,
    map_zero, add_zero]
  rfl

end Geometry

end StraddlePort

end BinaryJoltQed.Piop.Stages
