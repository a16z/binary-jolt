import BinaryJoltQed.Piop.Stages.Cycles.Defs
import BinaryJoltQed.Piop.Stages.Ports.Read
import BinaryJoltQed.Piop.Stages.Ports.Relations
import BinaryJoltQed.Piop.Stages.Ports.Value

/-!
# The port values of the `RV64I_Zicclsm` tail

`memory.read` with ports sends `port_ra` for each accessor and, with a store family, `port_wa`
at `r₄` for each writer; `memory.value` sends the port writes at `r₅`. The verifier carries
them, with the virtual-read fold `γ_mem` of `memory.read`, into the port members of
`memory.bytecode`: `PortAccess` checks `port_ra` and `PortWrite` checks the write at `r₅` plus
`μ` times the write at `r₄`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`,
lines 38-120; `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target`,
lines 172-203). The other six relations read no port value.

The endpoint fields of the port members are linear reads of the committed cells, so each
endpoint claim is a tensor claim on the committed table, which `reduce.cycles` reduces with the
family claims (`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims`,
lines 111-117).

## Scope

The port model used here is the one of `Ports/Relations.lean`, with the differences from Rust
listed in its scope. The route claims are stated over endpoint tables whose weights and constants
are polynomials in the port draw (`Geometry.DrawnTables`), and the gaps are polynomials in the
draw (`MemberProducts.gapDrawn`), so the claims of `OneHot` and `PortOneHot` include the padding
coefficients $\beta''$ of the unused-pointer reads $G$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`). The tail certificates use the
drawn tables of `Zicclsm/Port/Drawn.lean`; the equality-kernel tables of the chunk model enter
with weights that do not read the draw (`zicclsmPortConstTables`), so the padding weights of
Rust's chunks are not yet built. The store increment is one field per lane read at the record
point, where Rust opens one lane-weighted value at the sampled lane point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs:247-256`). The router
claims are carried across port points by the assumption `ZicclsmRouterReadsNoPoints`, which
Rust's members do not satisfy as stated (see its docstring).

## Main definitions

* `ZicclsmPortPlan`: the family of each accessor and of each writer.
* `ZicclsmPortInput`, `zicclsmPortInputOf`: the port input of `memory.bytecode`, from the router
  data and the outputs of `memory.read` and `memory.value`.
* `zicclsmPortPublics`: the public data of each family with the port targets set from the port
  values.
* `ZicclsmRouterPortClaims`: the claims of the port members that read no port value.
* `ZicclsmRouterReadsNoPoints`: those claims do not depend on the port points. A modelling
  assumption that Rust does not satisfy as stated (the lift reads `r_bit`, the head read and the
  mirror certificate read `a_ram`); unproved.
* `ZicclsmPortSumsHold`: the products of `PortAccess` and `PortWrite` sum to the true port
  values; `zicclsmPortSumsHold_of` proves it from the port tables on the cube.
* `zicclsmPortTable`, `zicclsmEndpointClaims`: the field tables as reads of the committed cells,
  and the endpoint claims as tensor claims.

## Main statements

* `zicclsmPortClaims_iff`: the port claims of `memory.bytecode` hold exactly when the router
  claims hold and the port values are the true ones.
* `zicclsmPortInputOf_values_iff`: the port values are the true ones exactly when the port
  openings of `memory.read` and `memory.value` are.
* `zicclsmEndpointsHold_iff`: the endpoint claims are the tensor claims `zicclsmEndpointClaims`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

/-! ## Terms that read the same public data -/

section Same

variable {P D Field : Type} {n : ℕ} {ℓ : Bool}

/-- **A term reads the same at two public data** `p` and `p'`: its coefficient and its columns
are the same at both, for every table whose entries are polynomials in the draw. -/
def ProductTerm.SameAt (t : ProductTerm P D Field n ℓ) (p p' : P) : Prop :=
  t.coef p = t.coef p' ∧ ∀ (x : Fin (n + ℓ.toNat) → F128)
    (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial D F128),
    t.factors.map (Column.drawPoly p tabP x) = t.factors.map (Column.drawPoly p' tabP x)

theorem ProductTerm.SameAt.sumPolyDrawn_eq {t : ProductTerm P D Field n ℓ} {p p' : P}
    (h : t.SameAt p p') (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial D F128)
    (τ : Fin n → D) : t.sumPolyDrawn p tabP τ = t.sumPolyDrawn p' tabP τ := by
  unfold ProductTerm.sumPolyDrawn
  rw [h.1]
  exact congrArg (_ * ·) (Finset.sum_congr rfl fun y _ => by rw [h.2])

/-- Two public data with the same target and terms give the same gap. -/
theorem MemberProducts.gapDrawn_eq_of_sameAt {M : MemberProducts P D Field n ℓ} {p p' : P}
    (target : M.target p = M.target p') (h : ∀ t ∈ M.terms, t.SameAt p p')
    (tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial D F128) (τ : Fin n → D) :
    M.gapDrawn p tabP τ = M.gapDrawn p' tabP τ := by
  unfold MemberProducts.gapDrawn
  rw [target, List.map_congr_left fun t ht => (h t ht).sumPolyDrawn_eq tabP τ]

/-- Two public data with the same target and terms give the same gap, for tables that do not
read the draw. -/
theorem MemberProducts.gap_eq_of_sameAt {M : MemberProducts P D Field n ℓ} {p p' : P}
    (target : M.target p = M.target p') (h : ∀ t ∈ M.terms, t.SameAt p p')
    (tab : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128) (τ : Fin n → D) :
    M.gap p tab τ = M.gap p' tab τ := by
  rw [← M.gapDrawn_C, ← M.gapDrawn_C]
  exact M.gapDrawn_eq_of_sameAt target h _ τ

/-- Two public data with the same terms and both gaps zero have the same target. -/
theorem MemberProducts.target_eq_of_gapDrawn {M : MemberProducts P D Field n ℓ} {p p' : P}
    (h : ∀ t ∈ M.terms, t.SameAt p p')
    {tabP : Field → Fin (2 ^ 1) → Fin (2 ^ n) → MvPolynomial D F128} {τ : Fin n → D}
    (g : M.gapDrawn p tabP τ = 0) (g' : M.gapDrawn p' tabP τ = 0) : M.target p = M.target p' := by
  unfold MemberProducts.gapDrawn at g g'
  rw [List.map_congr_left fun t ht => (h t ht).sumPolyDrawn_eq tabP τ] at g
  exact (sub_eq_zero.mp g).trans (sub_eq_zero.mp g').symm

end Same

variable {cyc base n : ℕ}

/-- **The public data with the four values that the read and value stages supply**: the virtual
fold `fold` and the targets `access`, `written` and `guarded`. -/
abbrev Publics.withPorts (q : Publics n cyc base) (fold access written guarded : F128) :
    Publics n cyc base :=
  { q with fold := fold, access := access, written := written, guarded := guarded }

/-- Closes the column goal of `SameAt` for a term whose columns read no port value. -/
local macro "same_cols" : tactic => `(tactic| simp only [constTerm, drawTerm, reads,
  List.map_append, List.map_cons, List.map_nil, List.map_map, Function.comp_def, Column.drawPoly,
  Publics.withPorts])

/-- Closes `SameAt` for a term whose coefficient and columns read no port value. -/
local macro "same_at" : tactic => `(tactic| exact ⟨by simp only [constTerm, drawTerm,
  Publics.withPorts], fun _ _ => by same_cols⟩)

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {Field : Type}

/-- **The terms of a relation do not read the port targets**, and only `PortAccess` reads the
fold: replacing the four values leaves every term the same when the fold is kept for
`PortAccess`. -/
theorem relation_sameAt (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1)) (r : Relation)
    (q : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1)) (φ a w g : F128)
    (hfold : r = .portAccess → φ = q.fold) :
    ∀ t ∈ (relation s G r).terms, t.SameAt q (q.withPorts φ a w g) := by
  intro t ht
  cases r
  · simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> same_at
  · simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    subst ht
    same_at
  · simp only [relation, List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> same_at
  · simp only [relation, List.mem_append, List.mem_map, List.mem_cons, List.not_mem_nil,
      or_false] at ht
    rcases ht with ⟨_, -, rfl⟩ | rfl | rfl | rfl <;> same_at
  · simp only [relation, List.mem_map] at ht
    obtain ⟨_, -, rfl⟩ := ht
    refine ⟨?_, fun _ _ => ?_⟩
    · show C q.fold = C φ
      rw [hfold rfl]
    · same_cols
  · simp only [relation, List.mem_flatMap, List.mem_cons] at ht
    obtain ⟨_, -, _, -, rfl | ht⟩ := ht
    · same_at
    · cases hg : guards counts s
      · simp only [hg, Bool.cond_false, List.not_mem_nil] at ht
      · simp only [hg, Bool.cond_true, List.mem_cons, List.not_mem_nil, or_false] at ht
        subst ht
        same_at
  · simp only [relation, List.mem_map] at ht
    obtain ⟨_, -, rfl⟩ := ht
    same_at
  · simp only [relation, List.mem_append, List.mem_map, List.mem_cons, List.mem_flatMap,
      List.not_mem_nil, or_false] at ht
    rcases ht with ⟨_, -, rfl⟩ | rfl | ⟨_, -, rfl | rfl⟩ <;> same_at

/-- **The relations other than `PortAccess` and `PortWrite` read no port value**: their gap is
the same with the four values replaced. -/
theorem gap_withPorts_of_router (G : Geometry occ counts) (m : Member occ)
    (hA : m.1.2 ≠ .portAccess) (hW : m.1.2 ≠ .portWrite)
    (q : Publics (occ.dim m.1.1) (counts.cycle m.1.1) (counts.base m.1.1)) (φ a w g : F128)
    (tabP : G.Field m.slot → Fin (2 ^ 1) → Fin (2 ^ occ.dim m.1.1) →
      MvPolynomial (DrawIndex occ counts) F128) :
    (G.products m).gapDrawn (q.withPorts φ a w g) tabP (tauIdx m.slot) =
      (G.products m).gapDrawn q tabP (tauIdx m.slot) := by
  have target : (G.products m).target q = (G.products m).target (q.withPorts φ a w g) := by
    unfold Geometry.products
    obtain ⟨⟨_, r⟩, _⟩ := m
    cases r <;> first | exact absurd rfl hA | exact absurd rfl hW | simp only [relation]
  exact (MemberProducts.gapDrawn_eq_of_sameAt target (relation_sameAt m.slot (G.shape m.slot)
    m.1.2 q φ a w g fun h => absurd h hA) tabP _).symm

end StraddlePort

open StraddlePort

/-! ## The port values -/

variable {O : OracleBundle} {admitted : Admitted}

variable (admitted) in
/-- **The points at which the port values are true openings**: the address point `a_ram` and
the bit point `p` of `memory.read`, the batch points `r₄` of `memory.read` and `r₅` of
`memory.value`, and the virtual-read fold `γ_mem` of `memory.read`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`
(lines 55-66) -/
structure ZicclsmPortPoints where
  /-- The address point `a_ram`. -/
  aRam : Fin admitted.logKRam → F128
  /-- The bit point `p`. -/
  p : Fin 6 → F128
  /-- The batch point `r₄` of `memory.read`. -/
  r₄ : Fin admitted.logT → F128
  /-- The batch point `r₅` of `memory.value`. -/
  r₅ : Fin admitted.logT → F128
  /-- The virtual-read fold `γ_mem`. -/
  γmem : F128

instance : Inhabited (ZicclsmPortPoints admitted) :=
  ⟨⟨0, 0, 0, 0, 0⟩⟩

/-- **The port values**: `port_ra` and `port_wa` of `memory.read`, and the port writes of
`memory.value`. -/
@[ext]
structure ZicclsmPortValues {a t : ℕ} (H : PortMemoryHooks O a t) (hasStore : Bool) where
  /-- `port_ra`, one per accessor. -/
  access : Fin H.accessors → F128
  /-- `port_wa` at `r₄`, one per writer with a store family. -/
  guarded : Fin (cond hasStore H.writers 0) → F128
  /-- The port writes at `r₅`, one per writer. -/
  written : Fin H.writers → F128

/-- **The port input of the mask-2 `memory.bytecode`**: the router data `router` of the port
members, the points of the memory stages and the port values they send. -/
structure ZicclsmPortInput (PortIn : Type) (admitted : Admitted)
    (H : PortMemoryHooks O admitted.logKRam admitted.logT) (hasStore : Bool) where
  /-- The router data. -/
  router : PortIn
  /-- The points of the memory stages. -/
  points : ZicclsmPortPoints admitted
  /-- The port values. -/
  values : ZicclsmPortValues H hasStore

/-- **The family of each port**: each declared family reads its old words virtually, so it is
one accessor, and the store family is the one writer. Rust gives accessors and writers their
values in the order of the port plan.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:67-90` -/
structure ZicclsmPortPlan (occ : ZicclsmOccupancy) {a t : ℕ} (H : PortMemoryHooks O a t) where
  /-- The accessor of each declared family. -/
  accessor : OccupiedSlot occ ≃ Fin H.accessors
  /-- The writer of the store family. -/
  writer : {s : OccupiedSlot occ // s.1 = true} ≃ Fin H.writers

/-- The `port_wa` of writer `w`, zero without a store family, where `memory.read` sends none. -/
def zicclsmGuardedValue {n : ℕ} : (hasStore : Bool) → (Fin (cond hasStore n 0) → F128) →
    Fin n → F128
  | true, v, w => v w
  | false, _, _ => 0

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {PortIn : Type} {hasStore : Bool}
  {H : PortMemoryHooks O admitted.logKRam admitted.logT}

section Route

variable (plan : ZicclsmPortPlan occ H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))

/-- **The public data of each family at a port input**: the router data's at the port points
(the pushed weights read the address point
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:80-104`), with the fold
`γ_mem`, `PortAccess`'s target `port_ra` of the family's accessor, and for the store family
`PortWrite`'s targets, its port write at `r₅` and its `port_wa` at `r₄`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:67-108` -/
def zicclsmPortPublics (x : ZicclsmPortInput PortIn admitted H hasStore)
    (s : OccupiedSlot occ) : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1) :=
  (pubOf x.router x.points s).withPorts x.points.γmem (x.values.access (plan.accessor s))
    (if h : s.1 = true then x.values.written (plan.writer ⟨s, h⟩) else 0)
    (if h : s.1 = true then zicclsmGuardedValue hasStore x.values.guarded (plan.writer ⟨s, h⟩)
      else 0)

variable (H) in
/-- **The true port values at the points `q`**: `γ_mem RA_i(a_ram, r₄)`, `WA_w(a_ram, p, r₄)`
with a store family, and `WA_w(a_ram, p, r₅)`. -/
def zicclsmHonestPortValues (d : O.Data) (hasStore : Bool) (q : ZicclsmPortPoints admitted) :
    ZicclsmPortValues H hasStore :=
  ⟨readHonestRa H d q.γmem q.aRam q.r₄, readHonestWa H d q.p q.aRam q.r₄ hasStore,
    portWriteOpenings H d q.aRam q.p q.r₅⟩

/-- **The port input from the outputs of the memory stages**: the router data, the points and
the port values of `memory.read` and `memory.value`. -/
def zicclsmPortInputOf (router : PortIn)
    (y : ReadPortsOutput admitted hasStore H.accessors (cond hasStore H.writers 0))
    (z : ValuePortsOutput admitted H.writers) : ZicclsmPortInput PortIn admitted H hasStore :=
  ⟨router, ⟨y.openings.aRam, y.openings.p, y.openings.r₄, z.native.r₅, y.γmem⟩,
    ⟨y.portRa, y.portWa, z.portWa⟩⟩

/-- **The port values of the memory stages are the true ones** exactly when `memory.read` sends
the true `port_ra` and `port_wa` and `memory.value` the true port writes, when `memory.value`
outputs the address point and bit point of `memory.read`. -/
theorem zicclsmPortInputOf_values_iff (router : PortIn)
    (y : ReadPortsOutput admitted hasStore H.accessors (cond hasStore H.writers 0))
    (z : ValuePortsOutput admitted H.writers) (d : O.Data)
    (hA : z.native.aRam = y.openings.aRam) (hp : z.native.p = y.openings.p) :
    (zicclsmPortInputOf router y z).values =
        zicclsmHonestPortValues H d hasStore (zicclsmPortInputOf router y z).points ↔
      (y.portRa = readHonestRa H d y.γmem y.openings.aRam y.openings.r₄ ∧
        y.portWa = readHonestWa H d y.openings.p y.openings.aRam y.openings.r₄ hasStore) ∧
        z.portWa = portWriteOpenings H d z.native.aRam z.native.p z.native.r₅ := by
  rw [hA, hp]
  exact ⟨fun h => ⟨⟨congrArg ZicclsmPortValues.access h, congrArg ZicclsmPortValues.guarded h⟩,
    congrArg ZicclsmPortValues.written h⟩, fun ⟨⟨a, g⟩, w⟩ => ZicclsmPortValues.ext a g w⟩

variable (G : Geometry occ counts) (table : G.DrawnTables O (ZicclsmPortPoints admitted))

/-- **The claims of the port members that read no port value**: the gap of every member other
than `PortAccess` and `PortWrite`, a polynomial in the port draw, is zero at the router data `p`
and the port points `q`. The tables are affine in the draw, so the claims of `OneHot` and
`PortOneHot` include the padding coefficients $\beta''$ of the unused-pointer reads $G$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`). -/
def ZicclsmRouterPortClaims (p : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data) : Prop :=
  ∀ m : Member occ, m.1.2 ≠ .portAccess → m.1.2 ≠ .portWrite →
    (G.products m).gapDrawn (pubOf p q m.slot) (table.affine q m.slot · d) (tauIdx m.slot) = 0

/-- **The members that read no port value read no port point**: their claims at one port point
`q` hold at every other port point `q'`. This is a modelling assumption, not a fact about Rust,
and it is not yet derived from Rust. Rust's members do read the port points:
* the address lift is built from the bit point `p` (Rust's `r_bit`)
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:179-196`) and enters the link
  class sum (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:194-197`);
* the head read binds the address point `a_ram` (`reads.rs:206-212`);
* the mirror certificate is built at `a_ram` (`reads.rs:229-240`), and `PortOneHot` reads it
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:307-315`).

A claim that vanishes at the sampled points need not vanish at other points, so this premise is
stronger than what Rust's checks give at one sample. Replacing it needs the bit point `p` and
`a_ram` dependence modelled explicitly and the transport proved from a polynomial identity or a
reduction. Unproved. -/
def ZicclsmRouterReadsNoPoints : Prop :=
  ∀ (p : PortIn) (q q' : ZicclsmPortPoints admitted) (d : O.Data),
    ZicclsmRouterPortClaims pubOf G table p q d → ZicclsmRouterPortClaims pubOf G table p q' d

/-- **The products of `PortAccess` and `PortWrite` sum to the true port values**: at every
router data, point and committed data, the gaps of the two port relations, polynomials in the
port draw with public data and tables at the points, are zero at the true port values. It
states that the column products of `PortAccess` are `γ_mem RA_P(a_ram, r₄)` and those of
`PortWrite` are `WA_P(a_ram, p, r₅) + μ WA_P(a_ram, p, r₄)` for the read and write tables of `PortMemoryHooks`;
`zicclsmPortSumsHold_of` proves it from the port tables on the cube.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-356`,
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingOutputClaims`
(lines 25-37) -/
def ZicclsmPortSumsHold : Prop :=
  ∀ (p : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data) (m : Member occ),
    m.1.2 = .portAccess ∨ m.1.2 = .portWrite →
    (G.products m).gapDrawn
      (zicclsmPortPublics plan pubOf ⟨p, q, zicclsmHonestPortValues H d occ.hasStore q⟩ m.slot)
      (table.affine q m.slot · d) (tauIdx m.slot) = 0

/-! ## The port values from the port claims -/

/-- `μ` vanishes at the zero draw. -/
theorem eval_zero_muPoly (s : OccupiedSlot occ) :
    eval 0 (muPoly (counts := counts) s) = 0 := by
  unfold muPoly
  split
  · exact eval_X ..
  · exact map_zero _

/-- **`PortWrite`'s target fixes its two values**: the write at `r₅` always, and the write at
`r₄` when the family is protected. -/
theorem portWrite_target_inj {s : OccupiedSlot occ} {a a' b b' : F128}
    (h : (C a : MvPolynomial (DrawIndex occ counts) F128) + cond (guards counts s)
      (muPoly s * C b) 0 = C a' + cond (guards counts s) (muPoly s * C b') 0) :
    a = a' ∧ (guards counts s = true → b = b') := by
  have h₀ := congrArg (eval (0 : DrawIndex occ counts → F128)) h
  simp only [map_add, eval_C] at h₀
  have zero : eval (0 : DrawIndex occ counts → F128) (cond (guards counts s) (muPoly s * C b) 0)
      = 0 ∧ eval (0 : DrawIndex occ counts → F128)
        (cond (guards counts s) (muPoly s * C b') 0) = 0 := by
    cases guards counts s
    · exact ⟨map_zero _, map_zero _⟩
    · simp only [Bool.cond_true, map_mul, eval_zero_muPoly, zero_mul, and_self]
  rw [zero.1, zero.2, add_zero, add_zero] at h₀
  refine ⟨h₀, fun hg => ?_⟩
  have h₁ := congrArg (eval fun _ : DrawIndex occ counts => (1 : F128)) h
  have one : eval (fun _ => (1 : F128)) (muPoly (counts := counts) s) = 1 := by
    unfold muPoly
    rw [dite_eq_left hg]
    exact eval_X ..
  simp only [hg, Bool.cond_true, map_add, map_mul, eval_C, one, one_mul, h₀] at h₁
  exact add_left_cancel h₁

/-- The member `PortAccess` of a declared family. -/
def zicclsmAccessMember (s : OccupiedSlot occ) : Member occ :=
  ⟨(s.1, .portAccess), s.2, rfl⟩

/-- The member `PortWrite` of the store family. -/
def zicclsmWriteMember (s : {s : OccupiedSlot occ // s.1 = true}) : Member occ :=
  ⟨(s.1.1, .portWrite), s.1.2, s.2⟩

theorem zicclsmGuardedValue_injective {n : ℕ} :
    ∀ {hs : Bool} {v v' : Fin (cond hs n 0) → F128},
      (∀ w, zicclsmGuardedValue hs v w = zicclsmGuardedValue hs v' w) → v = v'
  | true, _, _, h => funext h
  | false, _, _, _ => funext fun w => w.elim0

/-- The store family's slot gives a store family. -/
theorem hasStore_of_slot (s : OccupiedSlot occ) (h : s.1 = true) : occ.hasStore = true := by
  have := s.2
  rw [h] at this
  exact this

/-- `PortWrite`'s target. -/
theorem zicclsmWriteMember_target (s : {s : OccupiedSlot occ // s.1 = true})
    (G : Geometry occ counts)
    (p : Publics (occ.dim s.1.1) (counts.cycle s.1.1) (counts.base s.1.1)) :
    (G.products (zicclsmWriteMember s)).target p =
      C p.written + cond (guards counts s.1) (muPoly s.1 * C p.guarded) 0 :=
  rfl

/-- The store family's `PortWrite` target at `r₅` is its writer's port write. -/
theorem zicclsmPortPublics_written (x : ZicclsmPortInput PortIn admitted H hasStore)
    (s : {s : OccupiedSlot occ // s.1 = true}) :
    (zicclsmPortPublics plan pubOf x s.1).written = x.values.written (plan.writer s) := by
  show (if h : s.1.1 = true then x.values.written (plan.writer ⟨s.1, h⟩) else 0) = _
  rw [dite_eq_left s.2]

/-- The store family's `PortWrite` target at `r₄` is its writer's `port_wa`. -/
theorem zicclsmPortPublics_guarded (x : ZicclsmPortInput PortIn admitted H hasStore)
    (s : {s : OccupiedSlot occ // s.1 = true}) :
    (zicclsmPortPublics plan pubOf x s.1).guarded =
      zicclsmGuardedValue hasStore x.values.guarded (plan.writer s) := by
  show (if h : s.1.1 = true then
    zicclsmGuardedValue hasStore x.values.guarded (plan.writer ⟨s.1, h⟩) else 0) = _
  rw [dite_eq_left s.2]

/-- **The port claims give the true port values**: `PortAccess` of each family fixes its
accessor's `port_ra`, and `PortWrite` of the store family fixes its writer's port write and,
since the family is protected, its `port_wa`. -/
theorem zicclsmPortValues_of_gaps (sums : ZicclsmPortSumsHold plan pubOf G table)
    (protects : occ.hasStore = true → counts.protects = true)
    (x : ZicclsmPortInput PortIn admitted H occ.hasStore) (d : O.Data)
    (h : ∀ m : Member occ, (G.products m).gapDrawn (zicclsmPortPublics plan pubOf x m.slot)
      (table.affine x.points m.slot · d) (tauIdx m.slot) = 0) :
    x.values = zicclsmHonestPortValues H d occ.hasStore x.points := by
  obtain ⟨r, q, v⟩ := x
  have target (m : Member occ) (hm : m.1.2 = .portAccess ∨ m.1.2 = .portWrite) :
      (G.products m).target (zicclsmPortPublics plan pubOf ⟨r, q, v⟩ m.slot) =
        (G.products m).target (zicclsmPortPublics plan pubOf
          ⟨r, q, zicclsmHonestPortValues H d occ.hasStore q⟩ m.slot) :=
    MemberProducts.target_eq_of_gapDrawn (relation_sameAt m.slot (G.shape m.slot) m.1.2
      (zicclsmPortPublics plan pubOf ⟨r, q, v⟩ m.slot) q.γmem
      ((zicclsmHonestPortValues H d occ.hasStore q).access (plan.accessor m.slot))
      (if h : m.slot.1 = true then
        (zicclsmHonestPortValues H d occ.hasStore q).written (plan.writer ⟨m.slot, h⟩) else 0)
      (if h : m.slot.1 = true then zicclsmGuardedValue occ.hasStore
        (zicclsmHonestPortValues H d occ.hasStore q).guarded (plan.writer ⟨m.slot, h⟩) else 0)
      fun _ => rfl) (h m) (sums r q d m hm)
  have access (i : Fin H.accessors) :
      v.access i = (zicclsmHonestPortValues H d occ.hasStore q).access i := by
    have t : C (v.access (plan.accessor (plan.accessor.symm i))) =
        C ((zicclsmHonestPortValues H d occ.hasStore q).access
          (plan.accessor (plan.accessor.symm i))) :=
      target (zicclsmAccessMember (plan.accessor.symm i)) (.inl rfl)
    rw [Equiv.apply_symm_apply] at t
    exact C_injective _ _ t
  have write (w : Fin H.writers) :
      v.written w = (zicclsmHonestPortValues H d occ.hasStore q).written w ∧
        zicclsmGuardedValue occ.hasStore v.guarded w = zicclsmGuardedValue occ.hasStore
          (zicclsmHonestPortValues H d occ.hasStore q).guarded w := by
    have hs : (plan.writer.symm w).1.1 = true := (plan.writer.symm w).2
    have t : (G.products (zicclsmWriteMember (plan.writer.symm w))).target
          (zicclsmPortPublics plan pubOf ⟨r, q, v⟩ (plan.writer.symm w).1) =
        (G.products (zicclsmWriteMember (plan.writer.symm w))).target (zicclsmPortPublics plan pubOf
          ⟨r, q, zicclsmHonestPortValues H d occ.hasStore q⟩ (plan.writer.symm w).1) :=
      target (zicclsmWriteMember (plan.writer.symm w)) (.inr rfl)
    rw [zicclsmWriteMember_target, zicclsmWriteMember_target, zicclsmPortPublics_written,
      zicclsmPortPublics_written, zicclsmPortPublics_guarded, zicclsmPortPublics_guarded,
      Equiv.apply_symm_apply] at t
    have g : guards counts (plan.writer.symm w).1 = true := by
      simp only [guards, hs, protects (hasStore_of_slot _ hs), Bool.and_self]
    exact ⟨(portWrite_target_inj t).1, (portWrite_target_inj t).2 g⟩
  exact ZicclsmPortValues.ext (funext access)
    (zicclsmGuardedValue_injective fun w => (write w).2) (funext fun w => (write w).1)

/-- **The port claims of `memory.bytecode` are the router claims and the true port values**,
in both directions: forward, the router members read no port value
(`gap_withPorts_of_router`) and the port members fix the port values
(`zicclsmPortValues_of_gaps`); backward, the port members' gaps vanish at the true port values
(`ZicclsmPortSumsHold`). -/
theorem zicclsmPortGaps_iff (sums : ZicclsmPortSumsHold plan pubOf G table)
    (protects : occ.hasStore = true → counts.protects = true)
    (x : ZicclsmPortInput PortIn admitted H occ.hasStore) (d : O.Data) :
    (∀ m : Member occ, (G.products m).gapDrawn (zicclsmPortPublics plan pubOf x m.slot)
        (table.affine x.points m.slot · d) (tauIdx m.slot) = 0) ↔
      ZicclsmRouterPortClaims pubOf G table x.router x.points d ∧
        x.values = zicclsmHonestPortValues H d occ.hasStore x.points := by
  refine ⟨fun h => ⟨fun m hA hW => (gap_withPorts_of_router G m hA hW
      (pubOf x.router x.points m.slot)
      x.points.γmem _ _ _ _).symm.trans (h m),
      zicclsmPortValues_of_gaps plan pubOf G table sums protects x d h⟩,
    fun ⟨router, hv⟩ m => ?_⟩
  by_cases hA : m.1.2 = .portAccess
  · obtain ⟨r, q, v⟩ := x
    dsimp only at hv
    subst hv
    exact sums r q d m (.inl hA)
  by_cases hW : m.1.2 = .portWrite
  · obtain ⟨r, q, v⟩ := x
    dsimp only at hv
    subst hv
    exact sums r q d m (.inr hW)
  exact (gap_withPorts_of_router G m hA hW (pubOf x.router x.points m.slot) x.points.γmem _ _ _
    _).trans (router m hA hW)

include plan in
/-- With no family there is no port, so every port value is true. -/
theorem zicclsmPortValues_of_any_eq_false (h : occ.any = false)
    (x : ZicclsmPortInput PortIn admitted H hasStore) (d : O.Data) :
    x.values = zicclsmHonestPortValues H d hasStore x.points := by
  have empty : IsEmpty (OccupiedSlot occ) := by
    rw [(occ.any_eq_false_iff).mp h]
    exact ⟨fun ⟨s, hs⟩ => by cases s <;> exact absurd hs (by decide)⟩
  have hw : H.writers = 0 :=
    (Fintype.card_fin _).symm.trans ((Fintype.card_congr plan.writer).symm.trans
      (Fintype.card_eq_zero_iff.mpr ⟨fun s => isEmptyElim s.1⟩))
  have ha : H.accessors = 0 :=
    (Fintype.card_fin _).symm.trans ((Fintype.card_congr plan.accessor).symm.trans
      (Fintype.card_eq_zero_iff.mpr empty))
  have e₁ : IsEmpty (Fin H.writers) := hw ▸ Fin.isEmpty'
  have e₂ : IsEmpty (Fin (cond hasStore H.writers 0)) := by
    cases hasStore
    · exact Fin.isEmpty'
    · exact e₁
  have e₃ : IsEmpty (Fin H.accessors) := ha ▸ Fin.isEmpty'
  exact ZicclsmPortValues.ext (funext fun i => isEmptyElim i) (funext fun i => isEmptyElim i)
    (funext fun i => isEmptyElim i)

/-- **The port claims of `memory.bytecode`, with or without a family**: with a family they are
the router claims and the true port values (`zicclsmPortGaps_iff`); with none the port values
are true. -/
theorem zicclsmPortClaims_iff (sums : ZicclsmPortSumsHold plan pubOf G table)
    (protects : occ.hasStore = true → counts.protects = true)
    (x : ZicclsmPortInput PortIn admitted H occ.hasStore) (d : O.Data) :
    (occ.any = true → ∀ m : Member occ, (G.products m).gapDrawn
        (zicclsmPortPublics plan pubOf x m.slot) (table.affine x.points m.slot · d)
        (tauIdx m.slot) = 0) ↔
      (occ.any = true → ZicclsmRouterPortClaims pubOf G table x.router x.points d) ∧
        x.values = zicclsmHonestPortValues H d occ.hasStore x.points := by
  cases h : occ.any
  · exact ⟨fun _ => ⟨nofun, zicclsmPortValues_of_any_eq_false plan h x d⟩, fun _ => nofun⟩
  · have := zicclsmPortGaps_iff plan pubOf G table sums protects x d
    exact ⟨fun g => ⟨fun _ => (this.mp (g rfl)).1, (this.mp (g rfl)).2⟩,
      fun ⟨r, v⟩ _ => this.mpr ⟨r rfl, v⟩⟩

end Route

/-! ## The endpoint claims -/

section Endpoints

variable (view : TableView admitted O) (G : Geometry occ counts)
  (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- **The table of each endpoint field at the port points `q`**, on lane and records, a linear
read of the committed cells whose weights read the points: entry `(i, k)` of field `f` of family
`s` is `Σ_{j, z} ω_{s,f,q}(i, k, j, z) cells(j, z)`. A field on the records only uses its lane-zero
row. The cycle reads at `r₄` and `r₅` weigh the cycle pointer's chunks with equality kernels at
the batch points (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). -/
def zicclsmPortTable (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ) (f : G.Field s)
    (d : O.Data) : Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128 :=
  fun i k => ∑ j, ∑ z, cellsOf q s f i k j z * view.cells d j z

/-- **The endpoint claims as tensor claims**, in the order `order`: the endpoint value of field
`f` of family `s` is the committed cells read with the weights `ω_{s,f,q}` at the endpoints'
port points `q`, read at the family's record point and, for a field on lane and records, at its
lane coordinate, so that a lane-scoped field is one lane-weighted claim
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:297-299`). These are the port
claims that `reduce.cycles` reduces after the store increment claims.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117) -/
def zicclsmEndpointClaims {ports : ℕ} (order : Fin ports ≃ (s : OccupiedSlot occ) × G.Field s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) G.Field) (i : Fin ports) :
    TensorClaim view :=
  ⟨fun j z => endpointRead (G.lane (order i).1 (order i).2) (lanePoint e.point (order i).1.1)
    (recordPoint e.point (order i).1.1) fun l k => cellsOf e.key (order i).1 (order i).2 l k j z,
    e.values (order i).1 (order i).2⟩

/-- The multilinear extension of a linear read of the cells is the read with the extended
weights. -/
theorem mleAt_sum_cells {m T Z : ℕ} (r : Fin m → F128)
    (ω : Fin (2 ^ m) → Fin T → Fin Z → F128) (c : Fin T → Fin Z → F128) :
    mleAt r (fun k => ∑ j, ∑ z, ω k j z * c j z) =
      ∑ j, ∑ z, mleAt r (fun k => ω k j z) * c j z := by
  simp only [mleAt, Finset.mul_sum, Finset.sum_mul, mul_assoc]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm

/-- The endpoint read of a linear read of the cells, by either scope, is the read with the
weights read the same way. -/
theorem endpointRead_sum_cells {m T Z : ℕ} (lane : Bool) (x : Fin 1 → F128) (y : Fin m → F128)
    (ω : Fin (2 ^ 1) → Fin (2 ^ m) → Fin T → Fin Z → F128) (c : Fin T → Fin Z → F128) :
    endpointRead lane x y (fun i k => ∑ j, ∑ z, ω i k j z * c j z) =
      ∑ j, ∑ z, endpointRead lane x y (fun i k => ω i k j z) * c j z := by
  cases lane
  · exact mleAt_sum_cells y (ω 0) c
  · exact twoPartValue_sum_cells x y ω c

/-- **The endpoint claims are the tensor claims `zicclsmEndpointClaims`**: every endpoint value
is its field's table at the endpoints' port points, evaluated at the endpoints' port draw and read
by the field's scope, exactly when every tensor claim holds. The table is a constant polynomial in
the draw, so the evaluation is the table; the left side is written as the port model's
`EndpointsHold` reads it. -/
theorem zicclsmEndpointsHold_iff {ports : ℕ}
    (order : Fin ports ≃ (s : OccupiedSlot occ) × G.Field s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) G.Field) (d : O.Data) :
    (∀ s f, e.values s f = endpointRead (G.lane s f) (lanePoint e.point s.1)
        (recordPoint e.point s.1)
          fun i k => eval e.draw (C (zicclsmPortTable view G cellsOf e.key s f d i k))) ↔
      ∀ i, (zicclsmEndpointClaims view G cellsOf order e i).value = ∑ j, ∑ k,
        (zicclsmEndpointClaims view G cellsOf order e i).weight j k * view.cells d j k := by
  simp only [eval_C]
  have key (σ : (s : OccupiedSlot occ) × G.Field s) :
      e.values σ.1 σ.2 = endpointRead (G.lane σ.1 σ.2) (lanePoint e.point σ.1.1)
        (recordPoint e.point σ.1.1) (zicclsmPortTable view G cellsOf e.key σ.1 σ.2 d) ↔
      e.values σ.1 σ.2 = ∑ j, ∑ k, endpointRead (G.lane σ.1 σ.2) (lanePoint e.point σ.1.1)
        (recordPoint e.point σ.1.1) (fun l k' => cellsOf e.key σ.1 σ.2 l k' j k) *
          view.cells d j k :=
    iff_of_eq (congrArg (e.values σ.1 σ.2 = ·) (endpointRead_sum_cells _ _ _ _ _))
  refine ⟨fun h i => (key (order i)).mp (h _ _), fun h s f => ?_⟩
  obtain ⟨i, hi⟩ := order.surjective ⟨s, f⟩
  have := (key (order i)).mpr (h i)
  rw [hi] at this
  exact this

end Endpoints

end BinaryJoltQed.Piop.Stages
