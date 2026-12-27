import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Route
import BinaryJoltQed.Piop.Stages.Ports.SentFields

/-!
# The endpoint tables of the `RV64I_Zicclsm` tail at the port draw

Each endpoint field of a straddle family is a linear read of the committed cells plus a public
constant, and both may read the port draw. Rust builds them as `AuxRead`s
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead`):

* a digit read of an affine pointer layout moves its digit-zero coefficient to every stored digit
  and keeps it as the public constant (`pointer.rs:54-76`); that constant reads the earlier
  points, not the draw;
* the unused-pointer read $G$ adds the padding coefficient $\beta''_u$ of each chunk $u$ to the
  chunk's columns, every column for an affine layout, the digit-zero column and the constant
  otherwise (`pointer.rs:124-159`); the mirror certificate collects these reads at lines 511-529.
  Its weights and constant are linear in the draw.

`zicclsmPortDrawnTables` is this model: weights and constants are polynomials in the draw, of
degree at most one on the fields that `Geometry.drawn` marks and constant on the others. With
weights that do not read the draw and zero constants it is `DrawnTables.ofTable` of
`zicclsmPortTable` (`zicclsmPortDrawnTables_C`). The prover sends each field's linear part at the
draw, so each endpoint claim is still a tensor claim on the committed table, with the weights
evaluated at the draw (`zicclsmDrawnEndpointsHold_iff`).

## Main definitions

* `zicclsmPortDrawnTables`: the endpoint tables as polynomials in the port draw.
* `zicclsmPortConstTables`: the endpoint tables with weights that do not read the draw.
* `zicclsmDrawnEndpointClaims`: the endpoint claims as tensor claims with the drawn weights.
* `zicclsmPortLaneTables`: the endpoint tables with constants on the lane vertices.
* `zicclsmPortLaneConstTables`: the lane tables with weights that do not read the draw.
* `ZicclsmWeightsAliased`: the reads of one sent field have one set of weights.
* `zicclsmSentEndpointClaims`: the endpoint claims of the sent fields as tensor claims.

## Main statements

* `zicclsmPortDrawnTables_C`: weights constant in the draw and zero constants give
  `DrawnTables.ofTable` of `zicclsmPortTable`.
* `zicclsmDrawnEndpointsHold_iff`: the port model's endpoint claims are the tensor claims
  `zicclsmDrawnEndpointClaims`.
* `zicclsmPortLaneConstTables_affine`: lane tables that do not read the draw have the affine
  tables of `DrawnTables.ofTable` of `zicclsmPortTable`.
* `zicclsmPortLaneTables_aliased`: aliased weights give aliased tables.
* `zicclsmSentEndpointsHold_iff`: the endpoint claims of the sent fields are the tensor claims
  `zicclsmSentEndpointClaims`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle} {admitted : MemoryView} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  (view : TableView admitted O) (G : Geometry occ counts)
  (wOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex occ counts) F128)
  (κ : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    MvPolynomial (DrawIndex occ counts) F128)

/-- **The endpoint tables at the port points `q` as polynomials in the port draw**: entry
`(i, k)` of field `f` of family `s` is `Σ_{j, z} ω_{s,f,q}(i, k, j, z) cells(j, z)`, where each
weight is a polynomial in the draw, and the field's constant is `κ_{s,f,q}`. A field that
`Geometry.drawn` marks, the unused-pointer read $G$, has weights and constant of degree at most
one; every other field's weights and constant are constants in the draw
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:54-76`, `:124-159`). -/
def zicclsmPortDrawnTables
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f, (κ q s f).totalDegree ≤ (G.drawn s f).toNat) :
    G.DrawnTables O (ZicclsmPortPoints admitted) where
  lin q s f d i k := ∑ j, ∑ z, wOf q s f i k j z * C (view.cells d j z)
  const := κ
  lin_le q s f _ i k := totalDegree_finsetSum_le fun j _ => totalDegree_finsetSum_le fun z _ =>
    (totalDegree_mul _ _).trans (by rw [totalDegree_C, add_zero]; exact wOf_le q s f i k j z)
  const_le := κ_le

/-- **Endpoint tables with lane-indexed constants**: entry `(i, k)` of read `f` of family `s` is
`Σ_{j, z} ω_{s,f,q}(i, k, j, z) cells(j, z)`, with weights that are polynomials in the draw, and
the read's constant on lane `i` is `κ_{s,f,q}(i)`. On a chunk that holds lane bits Rust's
digit-zero constant differs between the lanes
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`, `:231-235`). -/
def zicclsmPortLaneTables
    (κ : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) →
      MvPolynomial (DrawIndex occ counts) F128)
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f i, (κ q s f i).totalDegree ≤ (G.drawn s f).toNat) :
    G.LaneTables O (ZicclsmPortPoints admitted) where
  lin q s f d i k := ∑ j, ∑ z, wOf q s f i k j z * C (view.cells d j z)
  const := κ
  lin_le q s f _ i k := totalDegree_finsetSum_le fun j _ => totalDegree_finsetSum_le fun z _ =>
    (totalDegree_mul _ _).trans (by rw [totalDegree_C, add_zero]; exact wOf_le q s f i k j z)
  const_le := κ_le

variable (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
  Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
  Fin (256 * 2 ^ view.logCommittedSheets) → F128)

/-- Weights that do not read the draw: the constants `cellsOf`. -/
abbrev zicclsmConstWeights : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex occ counts) F128 :=
  fun q s f i k j z => C (cellsOf q s f i k j z)

theorem zicclsmConstWeights_le (q : ZicclsmPortPoints admitted) (s : OccupiedSlot occ)
    (f : G.Field s) (i : Fin (2 ^ 1)) (k : Fin (2 ^ occ.dim s.1)) (j : Fin (2 ^ admitted.logT))
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) :
    (zicclsmConstWeights view G cellsOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat :=
  (totalDegree_C _).le.trans (Nat.zero_le _)

/-- **The endpoint tables with weights that do not read the draw** and zero constants. -/
abbrev zicclsmPortConstTables : G.DrawnTables O (ZicclsmPortPoints admitted) :=
  zicclsmPortDrawnTables view G (zicclsmConstWeights view G cellsOf) (fun _ _ _ => 0)
    (zicclsmConstWeights_le view G cellsOf) (fun _ _ _ => totalDegree_zero.le.trans (Nat.zero_le _))

/-- **Tables that do not read the draw**: weights that are constants in the draw and zero
constants give the tables `zicclsmPortTable` of `DrawnTables.ofTable`. -/
theorem zicclsmPortDrawnTables_C :
    zicclsmPortConstTables view G cellsOf =
      Geometry.DrawnTables.ofTable G (zicclsmPortTable view G cellsOf) := by
  unfold zicclsmPortConstTables zicclsmPortDrawnTables zicclsmConstWeights
    Geometry.DrawnTables.ofTable zicclsmPortTable
  congr
  funext q s f d i k
  simp only [map_sum, map_mul]

/-- **The endpoint tables with weights that do not read the draw and no constants**, as tables
with constants on the lane vertices. -/
abbrev zicclsmPortLaneConstTables : G.LaneTables O (ZicclsmPortPoints admitted) :=
  zicclsmPortLaneTables view G (zicclsmConstWeights view G cellsOf) (fun _ _ _ _ => 0)
    (zicclsmConstWeights_le view G cellsOf)
    (fun _ _ _ _ => totalDegree_zero.le.trans (Nat.zero_le _))

/-- **Lane tables that do not read the draw have the affine tables of `DrawnTables.ofTable`**:
weights constant in the draw and zero constants give the tables `zicclsmPortTable`. -/
theorem zicclsmPortLaneConstTables_affine :
    (zicclsmPortLaneConstTables view G cellsOf).affine =
      Geometry.DrawnTables.ofTable G (zicclsmPortTable view G cellsOf) := by
  unfold zicclsmPortLaneConstTables zicclsmPortLaneTables zicclsmConstWeights
    Geometry.LaneTables.affine Geometry.DrawnTables.ofTable zicclsmPortTable
  congr
  funext q s f d i k
  simp only [map_sum, map_mul, add_zero]

/-- **Lane tables that do not read the draw have one table per logical read.** -/
theorem zicclsmPortLaneConstTables_aliased :
    (zicclsmPortLaneConstTables view G cellsOf).Aliased (Grouping.id G) :=
  fun _ _ _ _ => rfl

/-- **The endpoint claims at the draw as tensor claims**: the claims `zicclsmEndpointClaims` with
the weights evaluated at the endpoints' port draw. Rust sends each field's linear part at the
drawn parameters and adds the public constant only in the terminal
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`), so the
constant does not enter the claim. -/
def zicclsmDrawnEndpointClaims {ports : ℕ}
    (order : Fin ports ≃ (s : OccupiedSlot occ) × G.Field s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) G.Field) (i : Fin ports) :
    TensorClaim view :=
  zicclsmEndpointClaims view G (fun q s f l k j z => eval e.draw (wOf q s f l k j z)) order e i

/-- **The endpoint claims at the draw are the tensor claims `zicclsmDrawnEndpointClaims`**: every
endpoint value is its field's linear table at the endpoints' port points, evaluated at their port
draw and read by the field's scope, exactly when every tensor claim with the drawn weights
holds. The left side is the port model's `EndpointsHold` for `zicclsmPortDrawnTables`. -/
theorem zicclsmDrawnEndpointsHold_iff {ports : ℕ}
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f, (κ q s f).totalDegree ≤ (G.drawn s f).toNat)
    (order : Fin ports ≃ (s : OccupiedSlot occ) × G.Field s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) G.Field) (d : O.Data) :
    (∀ s f, e.values s f = endpointRead (G.lane s f) (lanePoint e.point s.1)
        (recordPoint e.point s.1) fun i k =>
          eval e.draw ((zicclsmPortDrawnTables view G wOf κ wOf_le κ_le).lin e.key s f d i k)) ↔
      ∀ i, (zicclsmDrawnEndpointClaims view G wOf order e i).value = ∑ j, ∑ k,
        (zicclsmDrawnEndpointClaims view G wOf order e i).weight j k * view.cells d j k := by
  have h := zicclsmEndpointsHold_iff view G
    (fun q s f l k j z => eval e.draw (wOf q s f l k j z)) order e d
  simp only [eval_C, zicclsmPortTable] at h
  simp only [zicclsmPortDrawnTables, map_sum, map_mul, eval_C]
  exact h

/-! ### Sent fields -/

variable (E : Grouping G)

/-- **The reads of one sent field have one set of weights**: every logical read has the weights
of its field's first functional. Rust sends one value per field and reads every alias of the
field from it (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`). -/
def ZicclsmWeightsAliased : Prop :=
  ∀ q s f, wOf q s (E.first s (E.send s f)) = wOf q s f

/-- With one sent field per logical read, any weights are aliased. -/
theorem zicclsmWeightsAliased_id : ZicclsmWeightsAliased view G wOf (Grouping.id G) :=
  fun _ _ _ => rfl

/-- **Aliased weights give aliased tables**: the reads of one sent field have one linear table. -/
theorem zicclsmPortLaneTables_aliased
    (κL : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) →
      MvPolynomial (DrawIndex occ counts) F128)
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f i, (κL q s f i).totalDegree ≤ (G.drawn s f).toNat)
    (h : ZicclsmWeightsAliased view G wOf E) :
    (zicclsmPortLaneTables view G wOf κL wOf_le κ_le).Aliased E := fun q s f _ => by
  simp only [zicclsmPortLaneTables, h q s f]

/-- **The endpoint claims on the sent fields**, in the order `order` of the sent fields: the
value of field `φ` of family `s` is the committed cells read with the drawn weights of the
field's first functional, at the endpoints' port points and port draw, read by that
functional's scope. Rust's port claims are one per sent field
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:297-299`;
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims`, lines 111-117). -/
def zicclsmSentEndpointClaims {ports : ℕ} (order : Fin ports ≃ (s : OccupiedSlot occ) × E.Sent s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) E.Sent) (i : Fin ports) :
    TensorClaim view :=
  ⟨fun j z => endpointRead (G.lane (order i).1 (E.first _ (order i).2))
    (lanePoint e.point (order i).1.1) (recordPoint e.point (order i).1.1) fun l k =>
      eval e.draw (wOf e.key (order i).1 (E.first _ (order i).2) l k j z),
    e.values (order i).1 (order i).2⟩

/-- **The endpoint claims of the sent fields are the tensor claims `zicclsmSentEndpointClaims`**:
every sent value is the linear table of its field's first functional at the endpoints' port
points and port draw, read by that functional's scope, exactly when every tensor claim holds.
The left side is the endpoint claims of `Geometry.modelLane` for `zicclsmPortLaneTables`. -/
theorem zicclsmSentEndpointsHold_iff {ports : ℕ}
    (κL : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → Fin (2 ^ 1) →
      MvPolynomial (DrawIndex occ counts) F128)
    (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
    (κ_le : ∀ q s f i, (κL q s f i).totalDegree ≤ (G.drawn s f).toNat)
    (order : Fin ports ≃ (s : OccupiedSlot occ) × E.Sent s)
    (e : Endpoints counts (ZicclsmPortPoints admitted) E.Sent) (d : O.Data) :
    (∀ s φ, e.values s φ = endpointRead (G.lane s (E.first s φ)) (lanePoint e.point s.1)
        (recordPoint e.point s.1) fun i k => eval e.draw
          ((zicclsmPortLaneTables view G wOf κL wOf_le κ_le).lin e.key s (E.first s φ) d i k)) ↔
      ∀ i, (zicclsmSentEndpointClaims view G wOf E order e i).value = ∑ j, ∑ k,
        (zicclsmSentEndpointClaims view G wOf E order e i).weight j k * view.cells d j k := by
  have key (σ : (s : OccupiedSlot occ) × E.Sent s) :
      e.values σ.1 σ.2 = endpointRead (G.lane σ.1 (E.first _ σ.2)) (lanePoint e.point σ.1.1)
        (recordPoint e.point σ.1.1) (fun i k => eval e.draw
          ((zicclsmPortLaneTables view G wOf κL wOf_le κ_le).lin e.key σ.1 (E.first _ σ.2) d
            i k)) ↔
      e.values σ.1 σ.2 = ∑ j, ∑ k, endpointRead (G.lane σ.1 (E.first _ σ.2))
        (lanePoint e.point σ.1.1) (recordPoint e.point σ.1.1)
          (fun l k' => eval e.draw (wOf e.key σ.1 (E.first _ σ.2) l k' j k)) *
            view.cells d j k := by
    refine iff_of_eq (congrArg (e.values σ.1 σ.2 = ·) ?_)
    simp only [zicclsmPortLaneTables, map_sum, map_mul, eval_C]
    exact endpointRead_sum_cells _ _ _ _ _
  refine ⟨fun h i => (key (order i)).mp (h _ _), fun h s φ => ?_⟩
  obtain ⟨i, hi⟩ := order.surjective ⟨s, φ⟩
  have := (key (order i)).mpr (h i)
  rw [hi] at this
  exact this

end BinaryJoltQed.Piop.Stages
