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
logical reads of a `Geometry` (its `Field`s) to sent fields, and `Geometry.modelVia` is the port
model whose endpoint fields are the sent fields, with constants on the logical reads.

## Main definitions

* `PortRead`, `firstReads`, `classFirst`: a read in Rust's order, its grouping and the first
  functional of a class.
* `CyclePoint`, `cycleKeys`, `cycleReads`: Rust's cycle functionals.
* `Grouping`, `Geometry.DrawnTables.Aliased`, `Geometry.modelVia`.

## Main statements

* `firstReads_cycle_affine`: in an affine binary cycle digit, the sent cycle fields are the
  read-point chunks, one per chunk, whatever the family writes or links.
* `classFirst_cycle_affine`: the value-point and link-point reads of chunk `j` alias the
  read-point read of chunk `j`.
* `firstReads_cycle_plain`: otherwise every cycle functional is its own field, in Rust's order,
  and a load sends no value-point field (`cycleKeys_load`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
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

namespace Geometry

variable {G : Geometry occ counts} {O : OracleBundle} {K : Type}

/-- **The reads of one sent field have one linear table**: every logical read's linear part is
that of its field's first functional, so they differ only in their constants, as Rust's aliased
normalized reads do (`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-150`). -/
def DrawnTables.Aliased (T : G.DrawnTables O K) (E : Grouping G) : Prop :=
  ∀ k s f d, T.lin k s (E.first s (E.send s f)) d = T.lin k s f d

variable {In : Type}

variable (G) in
/-- **The port model with sent fields**: the members' products, claims and gaps of
`Geometry.model`, but the prover sends one value per field of the grouping `E`, the table of its
first functional, and the terminal reads each logical read as the sent value of its field plus the
read's own constant (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:551-572`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`). -/
def modelVia (E : Grouping G) (key : In → K)
    (pub : In → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (T : G.DrawnTables O K) (hT : T.Aliased E) :
    StraddlePortModel occ counts O In where
  Field := E.Sent
  Key := K
  key := key
  lane s φ := G.lane s (E.first s φ)
  table k c s φ d i j := eval c (T.lin k s (E.first s φ) d i j)
  degree := (G.model key pub T).degree
  degree_pos := (G.model key pub T).degree_pos
  claim := (G.model key pub T).claim
  summand := (G.model key pub T).summand
  term x r sent m := (G.products m).value (pub x.1 m.slot) (tauIdx m.slot) x.2
    (fun f => eval x.2 (T.const (key x.1) m.slot f)) (fun f => sent m.slot (E.send m.slot f))
    (m.window.point r)
  gap := (G.model key pub T).gap
  degree_le := (G.model key pub T).degree_le
  term_honest x d r m :=
    (congrArg (fun q => (G.products m).value (pub x.1 m.slot) (tauIdx m.slot) x.2
      (fun f => eval x.2 (T.const (key x.1) m.slot f)) q (m.window.point r))
      (funext fun f => by dsimp only; rw [E.lane_first, hT]; rfl)).trans
      ((G.model key pub T).term_honest x d r m)
  eval_gap := (G.model key pub T).eval_gap
  gap_degree := (G.model key pub T).gap_degree

end Geometry

end StraddlePort

end BinaryJoltQed.Piop.Stages
