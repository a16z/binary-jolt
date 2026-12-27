import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Route

/-!
# The port sums at the port input

The port members `PortAccess` and `PortWrite` of `memory.bytecode` check the port values of
`memory.read` and `memory.value` against sums of column products over the family's records.
Their columns read the port input. The pushed weight `ω_{P,π}` is a prefix weight of the virtual
view (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:86-106`): the prefix
is built from the gather coefficient `α` and the router bit point `r_bit`
(`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:301-307`, with the low and high
weights drawn at `straddle.rs:221-224`), and the weight is evaluated at the record and bit points
(`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:276-285`). The address point `a_ram`
enters through the equality kernel of the head read
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:206-212`). The cycle reads
`Φ_{r_4}` and `Φ_{r_5}` read the batch points
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`, `CyclePoint::Read` and
`CyclePoint::Value`). The public data `pubOf` and the field tables `table` of each family read
the port points; this file proves the port sums `ZicclsmPortSumsHold` there from two facts.

The sums hold only for the tables that the memory stages read. With arbitrary port tables the
statement is false: a family with no head path has `PortAccess` sum zero, while a read table
`RA_P ≡ 1` and the fold `γ_mem = 1` give the target `1`. The true statement takes two facts.

* `ZicclsmPortHooksOnCube`: on the Boolean cube of the address, bit and cycle points, the port
  tables of `PortMemoryHooks` are the port sums. In Rust `RA_P` and `WA_P` are virtual: the port
  members define them as these sums
  (`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingOutputClaims`,
  lines 25-37). The premise is a modelling assumption: it equates the sums at every router input
  to one table that reads neither, while Rust's read weights depend on the prefix (see the
  docstring of `ZicclsmPortHooksOnCube`).
* `ZicclsmPortSumsMultilinear`: each port sum is multilinear in the points it reads, so it is
  the multilinear extension of its values on the cube. The cycle reads and the head read are
  reads through equality kernels; no proof yet constructs the port sums from those kernels, so
  this premise is open.

## The fold `γ_mem`

Lean's true `port_ra` is `γ_mem RA_P(a_ram, r₄)` (`readHonestRa`); Rust names the claim
`RA_P(a_ram, r_4)`. Rust's `PortAccess` carries the coefficient `VirtualFold`, which is `γ_mem`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::access`, lines
121-130; `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:313-318`), so the value
Rust sends under that name is the folded sum. Lean keeps the read table before the fold and
multiplies by `γ_mem` in the claim and in the products, and the two models send the same field
element.

## Main definitions

* `zicclsmAccessSum`, `zicclsmWrittenSum`, `zicclsmGuardedSum`: the port sums of a family.
* `ZicclsmPortHooksOnCube`, `ZicclsmPortSumsMultilinear`: the two facts above. Unproved.

## Main statements

* `zicclsmPortSumsHold_of`: the port sums hold at the true port values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

/-! ## The cube sums of the port terms -/

section Cube

variable {P Field D : Type} {n : ℕ}

/-- **The sum over the cube of a product of columns.** -/
def cubeProd {ℓ : Bool} (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128)
    (fs : List (Column P Field n ℓ)) : F128 :=
  ∑ y : Fin (n + ℓ.toNat) → Fin 2, eval (![0, 1] ∘ y) (fs.map (Column.poly p tab)).prod

theorem sumPoly_constTerm {ℓ : Bool} (a : P → F128) (fs : List (Column P Field n ℓ)) (p : P)
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (τ : Fin n → D) :
    (constTerm (D := D) a false fs).sumPoly p tab τ = C (a p * cubeProd p tab fs) := by
  simp only [ProductTerm.sumPoly, constTerm, Bool.cond_false, one_mul, cubeProd, map_mul,
    map_sum]

theorem sumPoly_drawTerm {ℓ : Bool} (a : P → MvPolynomial D F128)
    (ha : ∀ p, (a p).totalDegree ≤ 1) (fs : List (Column P Field n ℓ)) (p : P)
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (τ : Fin n → D) :
    (drawTerm a ha false fs).sumPoly p tab τ = a p * C (cubeProd p tab fs) := by
  simp only [ProductTerm.sumPoly, drawTerm, Bool.cond_false, one_mul, cubeProd, map_sum]

end Cube

section Sums

variable {Field : Type} {n cyc base : ℕ}

/-- **The columns of `PortAccess` on head path `h`**: the pushed weight, the tile, the cycle
chunks at `r₄` and the heads. -/
def accessColumns (Sh : Shape Field cyc base)
    (h : Field × (Fin Sh.rest → Field)) :
    List (Column (Publics n cyc base) Field n true) :=
  [.pubLane (·.pushed), .pub (·.tile)] ++ reads Sh.cycleRead ++ .readLane h.1 :: reads h.2

/-- **The columns of `PortWrite` on increment form `w` and head path `h`**: the tile, the
increment, the cycle chunks `cycle` (at `r₅` or `r₄`) and the heads. -/
def writeColumns (Sh : Shape Field cyc base) (cycle : Fin Sh.d → Field)
    (w : Field) (h : Field × (Fin Sh.rest → Field)) :
    List (Column (Publics n cyc base) Field n true) :=
  [.pub (·.tile), .readLane w] ++ reads cycle ++ .readLane h.1 :: reads h.2

/-- **The `PortAccess` sum before the fold**: `Σ_π Σ_g ω_π tile Φ_{r₄} H_π`. -/
def accessSum (Sh : Shape Field cyc base) (p : Publics n cyc base)
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) : F128 :=
  (Sh.paths.map fun h => cubeProd p tab (accessColumns Sh h)).sum

/-- **The `PortWrite` sum at the cycle chunks `cycle`**: `Σ_w Σ_π Σ_g tile W Φ H_π`. -/
def writeSum (Sh : Shape Field cyc base) (cycle : Fin Sh.d → Field) (p : Publics n cyc base)
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) : F128 :=
  (Sh.words.map fun w => (Sh.paths.map fun h => cubeProd p tab (writeColumns Sh cycle w h)).sum).sum

theorem accessColumns_withPorts (Sh : Shape Field cyc base) (h) (q : Publics n cyc base)
    (φ a w g : F128) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    (accessColumns Sh h).map (Column.poly (q.withPorts φ a w g) tab) =
      (accessColumns Sh h).map (Column.poly q tab) := by
  simp only [accessColumns, reads, List.map_append, List.map_cons, List.map_nil, List.map_map,
    Function.comp_def, Column.poly, Publics.withPorts]

theorem writeColumns_withPorts (Sh : Shape Field cyc base) (cycle : Fin Sh.d → Field) (w h)
    (q : Publics n cyc base) (φ a w' g : F128) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    (writeColumns Sh cycle w h).map (Column.poly (q.withPorts φ a w' g) tab) =
      (writeColumns Sh cycle w h).map (Column.poly q tab) := by
  simp only [writeColumns, reads, List.map_append, List.map_cons, List.map_nil, List.map_map,
    Function.comp_def, Column.poly, Publics.withPorts]

/-- The port sums read no port value. -/
theorem accessSum_withPorts (Sh : Shape Field cyc base) (q : Publics n cyc base)
    (φ a w g : F128) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    accessSum Sh (q.withPorts φ a w g) tab = accessSum Sh q tab := by
  simp only [accessSum, cubeProd, accessColumns_withPorts]

theorem writeSum_withPorts (Sh : Shape Field cyc base) (cycle : Fin Sh.d → Field)
    (q : Publics n cyc base) (φ a w g : F128) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    writeSum Sh cycle (q.withPorts φ a w g) tab = writeSum Sh cycle q tab := by
  simp only [writeSum, cubeProd, writeColumns_withPorts]

end Sums

section Terms

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {Field : Type}

/-- **`PortAccess`'s terms sum to the fold times the access sum.** -/
theorem portAccess_terms (s : OccupiedSlot occ)
    (Sh : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (τ : Fin (occ.dim s.1) → DrawIndex occ counts) :
    ((relation s Sh .portAccess).terms.map (·.sumPoly p tab τ)).sum =
      C (p.fold * accessSum Sh p tab) := by
  show ((Sh.paths.map fun h => constTerm (D := DrawIndex occ counts) (·.fold) false
    (accessColumns Sh h)).map (·.sumPoly p tab τ)).sum = _
  unfold accessSum
  induction Sh.paths with
  | nil => simp only [List.map_nil, List.sum_nil, mul_zero, map_zero]
  | cons h t ih =>
    simp only [List.map_cons, List.sum_cons, sumPoly_constTerm, mul_add, map_add] at ih ⊢
    rw [ih]

/-- The terms of one increment form of `PortWrite`. -/
private theorem portWrite_paths (s : OccupiedSlot occ)
    (Sh : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (τ : Fin (occ.dim s.1) → DrawIndex occ counts)
    (w : Field) (hs : List (Field × (Fin Sh.rest → Field))) :
    ((hs.flatMap fun h => constTerm (D := DrawIndex occ counts) (fun _ => 1) false
        (writeColumns Sh Sh.cycleValue w h) ::
      cond (guards counts s) [drawTerm (fun _ => muPoly s) (fun _ => totalDegree_muPoly_le s)
        false (writeColumns Sh Sh.cycleRead w h)] []).map (·.sumPoly p tab τ)).sum =
      C (hs.map fun h => cubeProd p tab (writeColumns Sh Sh.cycleValue w h)).sum +
        cond (guards counts s)
          (muPoly s * C (hs.map fun h => cubeProd p tab (writeColumns Sh Sh.cycleRead w h)).sum)
          0 := by
  induction hs with
  | nil => cases guards counts s <;>
      simp only [List.flatMap_nil, List.map_nil, List.sum_nil, map_zero, mul_zero,
        Bool.cond_false, Bool.cond_true, add_zero]
  | cons h t ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih]
    cases guards counts s <;>
      simp only [Bool.cond_false, Bool.cond_true, List.map_cons, List.map_nil, List.sum_cons,
        List.sum_nil, sumPoly_constTerm, sumPoly_drawTerm, one_mul, add_zero, map_add, mul_add]
    · ring

/-- **`PortWrite`'s terms sum to the write sum at `r₅` plus `μ` times the write sum at `r₄`**,
the second only for a protected family. -/
theorem portWrite_terms (s : OccupiedSlot occ)
    (Sh : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (τ : Fin (occ.dim s.1) → DrawIndex occ counts) :
    ((relation s Sh .portWrite).terms.map (·.sumPoly p tab τ)).sum =
      C (writeSum Sh Sh.cycleValue p tab) +
        cond (guards counts s) (muPoly s * C (writeSum Sh Sh.cycleRead p tab)) 0 := by
  show ((Sh.words.flatMap fun w => Sh.paths.flatMap fun h =>
    constTerm (D := DrawIndex occ counts) (fun _ => 1) false (writeColumns Sh Sh.cycleValue w h) ::
      cond (guards counts s) [drawTerm (fun _ => muPoly s) (fun _ => totalDegree_muPoly_le s)
        false (writeColumns Sh Sh.cycleRead w h)] []).map (·.sumPoly p tab τ)).sum = _
  unfold writeSum
  induction Sh.words with
  | nil => cases guards counts s <;>
      simp only [List.flatMap_nil, List.map_nil, List.sum_nil, map_zero, mul_zero,
        Bool.cond_false, Bool.cond_true, add_zero]
  | cons w t ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih, portWrite_paths]
    cases guards counts s <;>
      simp only [Bool.cond_false, Bool.cond_true, List.map_cons, List.sum_cons, map_add, mul_add,
        add_zero]
    · ring

end Terms

end StraddlePort

open StraddlePort

/-! ## The port sums at the port input -/

variable {O : OracleBundle} {admitted : Admitted}

/-- The port points with the address point and `r₄` on the cube. -/
def ZicclsmPortPoints.atRead (q : ZicclsmPortPoints admitted) (k : Fin (2 ^ admitted.logKRam))
    (j : Fin (2 ^ admitted.logT)) : ZicclsmPortPoints admitted :=
  { q with aRam := bits k, r₄ := bits j }

/-- The port points with the address point, the bit point and `r₅` on the cube. -/
def ZicclsmPortPoints.atWritten (q : ZicclsmPortPoints admitted)
    (k : Fin (2 ^ admitted.logKRam)) (b : Fin (2 ^ 6)) (j : Fin (2 ^ admitted.logT)) :
    ZicclsmPortPoints admitted :=
  { q with aRam := bits k, p := bits b, r₅ := bits j }

/-- The port points with the address point, the bit point and `r₄` on the cube. -/
def ZicclsmPortPoints.atGuarded (q : ZicclsmPortPoints admitted)
    (k : Fin (2 ^ admitted.logKRam)) (b : Fin (2 ^ 6)) (j : Fin (2 ^ admitted.logT)) :
    ZicclsmPortPoints admitted :=
  { q with aRam := bits k, p := bits b, r₄ := bits j }

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {PortIn : Type}
  {H : PortMemoryHooks O admitted.logKRam admitted.logT}

variable (plan : ZicclsmPortPlan occ H)
  (pubAt : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry occ counts)
  (tableAt : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → O.Data →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)

/-- **The `PortAccess` sum of family `s`** at router data `r`, points `q` and committed data `d`,
before the fold. -/
def zicclsmAccessSum (r : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data)
    (s : OccupiedSlot occ) : F128 :=
  accessSum (G.shape s) (pubAt r q s) fun f => tableAt q s f d

/-- **The `PortWrite` sum of family `s` at `r₅`.** -/
def zicclsmWrittenSum (r : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data)
    (s : OccupiedSlot occ) : F128 :=
  writeSum (G.shape s) (G.shape s).cycleValue (pubAt r q s) fun f => tableAt q s f d

/-- **The `PortWrite` sum of family `s` at `r₄`.** -/
def zicclsmGuardedSum (r : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data)
    (s : OccupiedSlot occ) : F128 :=
  writeSum (G.shape s) (G.shape s).cycleRead (pubAt r q s) fun f => tableAt q s f d

/-- **On the cube, the port tables are the port sums.** The read table `RA_P[k, j]` of each
family's accessor is its `PortAccess` sum at address `k` and cycle `j`; the write table
`WA_P[k, b, j]` of the store family's writer is its `PortWrite` sum at `r₅ = j`, and, for a
protected family, also at `r₄ = j`. Rust's `RA_P` and `WA_P` are virtual, defined by the port
members, and Lean's `PortMemoryHooks` names them as tables; this is the statement that the two
agree on the cube.

This is a modelling assumption, unproved and not yet derived from Rust. Each field quantifies
over every router input `r` and every port point `q`, but its right side is one hook table that
reads neither. In Rust the read weights vary with the prefix: the low and high gather weights are
drawn per family (`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:221-224`), the prefix
is built from `α` and `r_bit` (`straddle.rs:301-307`), and the pushed weight is evaluated at the
record and bit points (`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:276-285`). A fixed
hook table equal to the sums at every prefix therefore does not follow from defining the hook as
the sums; the premise needs the read hook indexed by the prefix and the bit point, or a
certificate for one prefix with its consistency with the router output proved.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`,
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingOutputClaims`
(lines 25-37) -/
structure ZicclsmPortHooksOnCube : Prop where
  /-- The read table of each accessor. -/
  access : ∀ (r : PortIn) (q : ZicclsmPortPoints admitted) d s k j,
    zicclsmAccessSum pubAt G tableAt r (q.atRead k j) d s =
    H.portRa (plan.accessor s) d k j
  /-- The write table of the writer at `r₅`. -/
  written : ∀ (r : PortIn) (q : ZicclsmPortPoints admitted) d
    (s : {s : OccupiedSlot occ // s.1 = true}) k b j,
    zicclsmWrittenSum pubAt G tableAt r (q.atWritten k b j) d s.1 = H.portWa (plan.writer s) d k b j
  /-- The write table of a protected writer at `r₄`. -/
  guarded : ∀ (r : PortIn) (q : ZicclsmPortPoints admitted) d
    (s : {s : OccupiedSlot occ // s.1 = true}), guards counts s.1 = true →
    ∀ k b j, zicclsmGuardedSum pubAt G tableAt r (q.atGuarded k b j) d s.1 =
      H.portWa (plan.writer s) d k b j

/-- **The port sums are multilinear in the points they read**: each is the multilinear extension
of its values on the cube, in `(a_ram, r₄)` for `PortAccess`, in `(a_ram, p, r₅)` for the write
at `r₅` and in `(a_ram, p, r₄)` for the write at `r₄`. Unproved: it would hold if every column
read `a_ram`, `p`, `r₄` and `r₅` through equality kernels on disjoint coordinates; Rust's head
read and cycle chunks do, but the pushed weights read the prefix instead (see
`ZicclsmPortHooksOnCube`), and no proof yet builds the sums from Rust's kernels.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:80-104`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213` -/
structure ZicclsmPortSumsMultilinear : Prop where
  /-- `PortAccess` in `(a_ram, r₄)`. -/
  access : ∀ r q d s, zicclsmAccessSum pubAt G tableAt r q d s =
    twoPartValue q.aRam q.r₄ fun k j => zicclsmAccessSum pubAt G tableAt r (q.atRead k j) d s
  /-- The write at `r₅` in `(a_ram, p, r₅)`. -/
  written : ∀ r q d s, zicclsmWrittenSum pubAt G tableAt r q d s =
    mleAt q.r₅ fun j => mleAt q.aRam fun k => mleAt q.p fun b =>
      zicclsmWrittenSum pubAt G tableAt r (q.atWritten k b j) d s
  /-- The write at `r₄` in `(a_ram, p, r₄)`. -/
  guarded : ∀ r q d s, guards counts s = true → zicclsmGuardedSum pubAt G tableAt r q d s =
    threePartValue q.aRam q.p q.r₄ fun k b j =>
      zicclsmGuardedSum pubAt G tableAt r (q.atGuarded k b j) d s

theorem zicclsmGuardedValue_readHonestWa {hasStore : Bool} (hs : hasStore = true) (d : O.Data)
    (p : Fin 6 → F128) (aRam : Fin admitted.logKRam → F128) (r₄ : Fin admitted.logT → F128)
    (w : Fin H.writers) :
    zicclsmGuardedValue hasStore (readHonestWa H d p aRam r₄ hasStore) w =
      threePartValue aRam p r₄ (H.portWa w d) := by
  subst hs
  rfl

omit plan in
/-- `PortAccess` of family `s` holds when its target is the fold times its access sum. -/
theorem zicclsmAccess_gap (s : OccupiedSlot occ)
    (P : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (tab : G.Field s → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (τ : Fin (occ.dim s.1) → DrawIndex occ counts)
    (h : P.access = P.fold * accessSum (G.shape s) P tab) :
    (G.products (zicclsmAccessMember s)).gap P tab τ = 0 := by
  show C P.access - ((relation s (G.shape s) .portAccess).terms.map (·.sumPoly P tab τ)).sum = 0
  rw [portAccess_terms, ← h, sub_self]

omit plan in
/-- `PortWrite` of the store family holds when its targets are its write sums at `r₅` and, for
a protected family, at `r₄`. -/
theorem zicclsmWrite_gap (s : {s : OccupiedSlot occ // s.1 = true})
    (P : Publics (occ.dim s.1.1) (counts.cycle s.1.1) (counts.base s.1.1))
    (tab : G.Field s.1 → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1.1) → F128)
    (τ : Fin (occ.dim s.1.1) → DrawIndex occ counts)
    (hw : P.written = writeSum (G.shape s.1) (G.shape s.1).cycleValue P tab)
    (hg : guards counts s.1 = true →
      P.guarded = writeSum (G.shape s.1) (G.shape s.1).cycleRead P tab) :
    (G.products (zicclsmWriteMember s)).gap P tab τ = 0 := by
  show C P.written + cond (guards counts s.1) (muPoly s.1 * C P.guarded) 0 -
    ((relation s.1 (G.shape s.1) .portWrite).terms.map (·.sumPoly P tab τ)).sum = 0
  rw [portWrite_terms, ← hw]
  cases h : guards counts s.1
  · simp only [Bool.cond_false, add_zero, sub_self]
  · rw [← hg h, sub_self]

/-- **The port sums hold at the true port values**: `PortAccess` sums to `γ_mem RA_P(a_ram, r₄)`
and `PortWrite` to `WA_P(a_ram, p, r₅) + μ WA_P(a_ram, p, r₄)`, given that the port tables are
the port sums on the cube and that the sums are multilinear in the points. The tables do not
read the port draw. -/
theorem zicclsmPortSumsHold_of (cube : ZicclsmPortHooksOnCube plan pubAt G tableAt)
    (multi : ZicclsmPortSumsMultilinear pubAt G tableAt) :
    ZicclsmPortSumsHold plan pubAt G (Geometry.DrawnTables.ofTable G tableAt) := by
  intro r q d m hm
  refine (G.gapDrawn_ofTable tableAt q m _ d).trans ?_
  obtain ⟨⟨b, rel⟩, hocc, hin⟩ := m
  rcases hm with hm | hm <;> dsimp only at hm <;> subst hm
  · let s : OccupiedSlot occ := ⟨b, hocc⟩
    refine zicclsmAccess_gap G s (zicclsmPortPublics plan pubAt
      ⟨r, q, zicclsmHonestPortValues H d occ.hasStore q⟩ s) (fun f => tableAt q s f d)
      (tauIdx s) ?_
    rw [show accessSum (G.shape s) (zicclsmPortPublics plan pubAt
        ⟨r, q, zicclsmHonestPortValues H d occ.hasStore q⟩ s) (fun f => tableAt q s f d) =
        zicclsmAccessSum pubAt G tableAt r q d s from accessSum_withPorts _ _ _ _ _ _ _,
      multi.access]
    exact congrArg (q.γmem * twoPartValue q.aRam q.r₄ ·)
      (funext fun k => funext fun j => (cube.access r q d s k j).symm)
  · have hb : b = true := hin
    subst hb
    let s : {s : OccupiedSlot occ // s.1 = true} := ⟨⟨true, hocc⟩, rfl⟩
    let P := zicclsmPortPublics plan pubAt
      ⟨r, q, zicclsmHonestPortValues H d occ.hasStore q⟩ s.1
    have written : writeSum (G.shape s.1) (G.shape s.1).cycleValue P (fun f => tableAt q s.1 f d)
        = zicclsmWrittenSum pubAt G tableAt r q d s.1 := writeSum_withPorts _ _ _ _ _ _ _ _
    have guarded : writeSum (G.shape s.1) (G.shape s.1).cycleRead P (fun f => tableAt q s.1 f d)
        = zicclsmGuardedSum pubAt G tableAt r q d s.1 := writeSum_withPorts _ _ _ _ _ _ _ _
    refine zicclsmWrite_gap G s P (fun f => tableAt q s.1 f d) (tauIdx s.1) ?_ fun hg => ?_
    · rw [zicclsmPortPublics_written, written, multi.written]
      exact congrArg (mleAt q.r₅) (funext fun j => congrArg (mleAt q.aRam) (funext fun k =>
        congrArg (mleAt q.p) (funext fun b' => (cube.written r q d s k b' j).symm)))
    · rw [zicclsmPortPublics_guarded, guarded, multi.guarded r q d s.1 hg]
      refine (zicclsmGuardedValue_readHonestWa (hasStore_of_slot s.1 rfl) d q.p q.aRam q.r₄
        _).trans ?_
      exact congrArg (threePartValue q.aRam q.p q.r₄)
        (funext fun k => funext fun b' => funext fun j => (cube.guarded r q d s hg k b' j).symm)

end BinaryJoltQed.Piop.Stages
