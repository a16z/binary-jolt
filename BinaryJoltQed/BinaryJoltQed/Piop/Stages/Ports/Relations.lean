import BinaryJoltQed.Piop.Stages.Ports.DrawTables
import BinaryJoltQed.Piop.Stages.Ports.LaneEndpoint
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroupCert

/-!
# The straddle port relations

The eight relations of a straddle family as sums of column products, from Rust's member plans,
and the `StraddlePortModel` they build. A family has `d` cycle chunks and `e = rest + 1` base
chunks; the base's chunk zero is the one whose bits hold the lane bit, so of a head path only its
chunk-zero head depends on the lane
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:123-131`). Counting the columns of
the products gives `StraddlePortModel.DegreeBounds` for the concrete model
(`Geometry.degreeBounds`).

## Scope

The port members of the mask-2 stage differ from Rust's in the following ways, so a certificate
built on that stage does not cover the corresponding Rust checks.

* *Affine digit-zero constants.* Rust adds a constant per logical functional: the virtual zero
  digit of an affine pointer layout
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines 54-76), added
  to the sent value in the terminal
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:200-210`). On a chunk
  that holds lane bits this constant depends on the lane: it is a dot product of the lane and
  address equality tables (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:165-181`,
  `:231-235`). `Geometry.model` cannot express that: its constants (`Geometry.DrawnTables.const`)
  are one per field and the same on both lanes. `Geometry.modelLane` in `Ports/SentFields.lean`
  takes constants on the lane vertices and interpolates them at the lane coordinate. The mask-2
  stage and the tail use `Geometry.model`, `zicclsmPortDrawnTables` builds its tables from
  constants per field, and the chunk model of the tail passes zero constants
  (`zicclsmPortConstTables`).
* *Sent fields.* `Geometry.model` sends one value per field. Rust groups the logical functionals
  into sent fields, aliasing the normalized reads of an affine binary digit, and sends a
  value-point cycle field only for a writing family
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:223-258`, `:407-420`).
  `Geometry.modelLane` sends one value per group of a `Grouping`.
* *Draw-dependent padding.* Rust builds each pointer's unused-pointer read with the padding
  coefficients drawn in the same port draw (`pointer.rs:511-515`). The model's tables and
  constants may be affine in the draw (`Geometry.drawn`), the endpoint output carries the draw
  and the gap is `MemberProducts.gapDrawn`. `zicclsmPortDrawnTables` builds the endpoint tables
  with weights that are polynomials in the draw, and its endpoint claims are tensor claims with
  the weights evaluated at the draw (`zicclsmDrawnEndpointsHold_iff`). The mask-2 stage's port
  claims (`PortGapsVanish`) and the tail's route claims are the polynomial gaps of these tables,
  so the claims of `OneHot` and `PortOneHot` include the $\beta''$ terms of $G$. The chunk model
  of the tail still uses weights that do not read the draw (`zicclsmPortConstTables`).
  `zicclsmPaddedTables` builds Rust's tables, with the padding coefficients on $G$ and the
  lane-indexed digit-zero constants, and `zicclsmPadded_gapDrawn` shows that every member other
  than `OneHot` and `PortOneHot` keeps the gap of the full reads under them, given that the digit
  reads agree with the full reads (`ZicclsmOneHotReads`); the tail does not use them yet.

A lane-scoped field, such as the store increment, is one lane-weighted endpoint field read at
the family's lane coordinate, as Rust sends it (`zicclsmEndpointClaims`;
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:297-299`).

The section below describes how a faithful model of the two differences keeps the degree bounds.

## Affine reads

Rust reads each committed column as an affine functional: the prover sends the linear part $s_f$
of each endpoint field, and the terminal uses $s_f + \kappa_f$ with a constant $\kappa_f$ per
field (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:200-210`). A digit
read of an affine pointer layout moves its zero digit's coefficient into $\kappa_f$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::digit`, lines 54-76); these
constants depend only on earlier points. The exception is each pointer's unused-pointer read
$G$: its weights, and its constant on a layout that is not affine, are the padding coefficients
$\beta''_u$ of the port draw, one per chunk among the pointer's draws (`MirrorCoefficients::draws`
and `split`, lines 243-290; `AuxRead::add_padding`, lines 124-159; the certificate's reads,
lines 511-529). Rust sends one value for $G$, so its table is an affine polynomial in the draw.

The column products carry both. `Column.value` adds each field's constant to its sent linear
part, and `Column.value_honest` reads the extension of the affine tables. `MemberProducts.gapDrawn`
is a member's gap for tables whose entries are polynomials in the draw; it has total degree at
most $m_P + 1$ when each term's coefficient degree plus the draw degrees of its columns is at
most one (`MemberProducts.totalDegree_gapDrawn_le`), which the relations meet since $G$ enters
only terms with coefficient one and no other column in the draw, and it is `MemberProducts.gap`
for tables constant in the draw (`MemberProducts.gapDrawn_C`).

`Geometry.model` reads the tables at the drawn parameters: `StraddlePortModel.table` takes the
draw, `Endpoints` carries it so that `honestSent` and `EndpointsHold` evaluate the tables there,
and the gap is `gapDrawn` of the affine tables, within the budget `Geometry.budget`. What is left
is to use the concrete tables: the mask-2 stage and the tail take drawn tables, but the chunk
model passes weights constant in the draw with zero constants. The table of $G$ linear in
$\beta''$ and the digit-zero constants exist (`zicclsmPaddedTables`); next the tail takes them,
and then the bits reduction opens a claim on $G$ whose functional depends on $\beta''$.

## Main definitions

* `Publics`, `Shape`: the public data of a family at its earlier points, and its geometry.
* `relation`: the products of each relation.
* `Geometry.DrawnTables`: the tables and constants of the fields as polynomials in the draw.
* `Geometry.model`: the concrete `StraddlePortModel`.

-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace StraddlePort

/-- **The public data of a family**, from its earlier points: the lane mask `[ℓ < 1]`, the joint
tile, the trace weight, the tile, $\mathrm{eq}(u, g)$ at the link point, the pushed weight, the
coefficients `class_sum`, `α` and the virtual fold, the public mirror targets, and the targets.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::MemberValues::coefficient`,
`batch/members.rs::member_target` -/
structure Publics (n cyc base : ℕ) where
  /-- `Mask { words: 1 }`. -/
  mask : Fin (2 ^ 1) → F128
  /-- `JointTile`. -/
  jointTile : Fin (2 ^ n) → F128
  /-- `TraceWeight`. -/
  traceWeight : Fin (2 ^ n) → F128
  /-- `Tile`, the selector of a straddle family. -/
  tile : Fin (2 ^ n) → F128
  /-- `Equality` at the link point `u`. -/
  linkEq : Fin (2 ^ n) → F128
  /-- `Pushed { view: In }`. -/
  pushed : Fin (2 ^ 1) → Fin (2 ^ n) → F128
  /-- `StraddleClass`. -/
  classSum : F128
  /-- `StraddleAddress`. -/
  alpha : F128
  /-- `VirtualFold`. -/
  fold : F128
  /-- The public mirror targets of the cycle pointer, by draw index. -/
  cycleTargets : List (Fin cyc × F128)
  /-- The public mirror targets of the base pointer, by draw index. -/
  baseTargets : List (Fin base × F128)
  /-- The targets of `LinkWeights`, `LinkCount`, `LinkTable` and `PortAccess`. -/
  weights : F128
  /-- See `weights`. -/
  count : F128
  /-- See `weights`. -/
  link : F128
  /-- See `weights`. -/
  access : F128
  /-- `WA_P(a_ram, b, r_5)`. -/
  written : F128
  /-- `WA_P(a_ram, b, r_4)`. -/
  guarded : F128

/-- **The geometry of a family**: its committed reads by role.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::ColumnLayout::read_slot` -/
structure Shape (Field : Type) (cyc base : ℕ) where
  /-- The number of cycle chunks. -/
  d : ℕ
  /-- The number of base chunks after chunk zero. -/
  rest : ℕ
  /-- The cycle chunks at the link point, at `r_4` and at `r_5`. -/
  cycleLink : Fin d → Field
  /-- See `cycleLink`. -/
  cycleRead : Fin d → Field
  /-- See `cycleLink`. -/
  cycleValue : Fin d → Field
  /-- `StraddleRead::Base`. -/
  baseRead : Field
  /-- The certified cycle chunks: the mirror draw, the direct and the mirrored read. -/
  cyclePairs : List (Fin cyc × Field × Field)
  /-- The cycle's unused-pointer read. -/
  cyclePadding : Field
  /-- The certified base chunks. -/
  basePairs : List (Fin base × Field × Field)
  /-- The base's unused-pointer read, when the base pads. -/
  basePadding : Option Field
  /-- The head paths: the chunk-zero head, one field on lane and records, then the other chunks'
  heads (`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:198-212`). -/
  paths : List (Field × (Fin rest → Field))
  /-- The increment forms of a store, each one field on lane and records
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:515-534`). -/
  words : List Field
  /-- The carry products of the bounds, at most one carry per chunk. -/
  carries : List ((k : Fin (rest + 2)) × (Fin k → Field))

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- The draw coordinate of a cycle mirror coefficient. -/
def cycleIdx (s : OccupiedSlot occ) (j : Fin (counts.cycle s.1)) : DrawIndex occ counts :=
  ⟨s, .inl j⟩

/-- The draw coordinate of the record point `τ_P`. -/
def tauIdx (s : OccupiedSlot occ) (i : Fin (occ.dim s.1)) : DrawIndex occ counts :=
  ⟨s, .inr (.inr (.inl i))⟩

/-- The draw coordinate of `η`. -/
def etaIdx (s : OccupiedSlot occ) : DrawIndex occ counts :=
  ⟨s, .inr (.inr (.inr (.inl 0)))⟩

/-- The draw coordinate of a base mirror coefficient. -/
def baseIdx (s : OccupiedSlot occ) (j : Fin (counts.base s.1)) : DrawIndex occ counts :=
  ⟨s, .inr (.inr (.inr (.inr j)))⟩

/-- Whether family `s` draws `μ`: it writes, and `memory.read` checks its writes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::parameters` -/
def guards (counts : DrawCounts) (s : OccupiedSlot occ) : Bool :=
  s.1 && counts.protects

/-- `μ` of a protected store family, zero otherwise. -/
def muPoly (s : OccupiedSlot occ) : MvPolynomial (DrawIndex occ counts) F128 :=
  if h : guards counts s = true then X ⟨s, .inr (.inl ⟨0, by
    rw [show (s.1 && counts.protects) = true from h]; exact Nat.zero_lt_one⟩)⟩ else 0

theorem totalDegree_muPoly_le (s : OccupiedSlot occ) :
    (muPoly (counts := counts) s).totalDegree ≤ 1 := by
  unfold muPoly
  split
  · exact (totalDegree_X _).le
  · rw [totalDegree_zero]; exact Nat.zero_le 1

/-- A linear form `∑ a_j X_j`. -/
def linearForm {D : Type} (l : List (D × F128)) : MvPolynomial D F128 :=
  (l.map fun q => C q.2 * X q.1).sum

theorem totalDegree_linearForm_le {D : Type} (l : List (D × F128)) :
    (linearForm l).totalDegree ≤ 1 := by
  unfold linearForm
  induction l with
  | nil => simp
  | cons q l ih =>
    rw [List.map_cons, List.sum_cons]
    exact (totalDegree_add _ _).trans (max_le ((totalDegree_mul _ _).trans
      (by rw [totalDegree_C, totalDegree_X])) ih)

variable {P Field : Type} {n : ℕ} {D : Type}

/-- A term with a constant coefficient. -/
def constTerm {ℓ : Bool} (a : P → F128) (tau : Bool) (fs : List (Column P Field n ℓ)) :
    ProductTerm P D Field n ℓ :=
  ⟨fun p => C (a p), fun _ => (totalDegree_C _).le.trans (Nat.zero_le 1), tau, fs⟩

/-- A term whose coefficient is an affine polynomial in the draw. -/
def drawTerm {ℓ : Bool} (a : P → MvPolynomial D F128) (ha : ∀ p, (a p).totalDegree ≤ 1)
    (tau : Bool) (fs : List (Column P Field n ℓ)) : ProductTerm P D Field n ℓ :=
  ⟨a, ha, tau, fs⟩

/-- The committed reads of a list of fields on the records. -/
def reads {ℓ : Bool} {k : ℕ} (f : Fin k → Field) : List (Column P Field n ℓ) :=
  (List.ofFn f).map Column.read

/-- **The products of the eight relations of slot `s`**, in Rust's terms:
`LinkWeights` is `Σ_w [ℓ < 1] w ∏ cycle` over the joint tile and the trace weight; `LinkCount` is
`tile ∏ cycle`; `LinkTable` is `class_sum E + α E tile base`; `OneHot` and `PortOneHot` are the
mirror certificates `Σ β A Ā + (Σ β c) + G + G tile` times `E`; `PortAccess` is
`Σ_paths fold ω tile ∏ cycle_{r_4} ∏ heads`; `PortWrite` is
`Σ_words Σ_paths (tile W ∏ cycle_{r_5} ∏ heads + μ tile W ∏ cycle_{r_4} ∏ heads)`, with the `μ`
terms only when the family is protected (`guards`); and
`PortBounds` is `Σ η E tile ∏ carries`. `E` is $\mathrm{eq}(u, g)$ for the link members and
$\mathrm{eq}(\tau_P, g)$ for `PortBounds` and `PortOneHot`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:36-136`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-356`,
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def relation (s : OccupiedSlot occ) (G : Shape Field (counts.cycle s.1) (counts.base s.1)) :
    (r : Relation) →
      MemberProducts (Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
        (DrawIndex occ counts) Field (occ.dim s.1) r.lanes
  | .linkWeights => ⟨fun p => C p.weights, fun _ => (totalDegree_C _).le.trans (Nat.zero_le 1),
      [constTerm (fun _ => 1) false ([.mask (·.mask), .pub (·.jointTile)] ++ reads G.cycleLink),
        constTerm (fun _ => 1) false ([.mask (·.mask), .pub (·.traceWeight)] ++ reads G.cycleLink)]⟩
  | .linkCount => ⟨fun p => C p.count, fun _ => (totalDegree_C _).le.trans (Nat.zero_le 1),
      [constTerm (fun _ => 1) false (.pub (·.tile) :: reads G.cycleLink)]⟩
  | .linkTable => ⟨fun p => C p.link, fun _ => (totalDegree_C _).le.trans (Nat.zero_le 1),
      [constTerm (·.classSum) false [.pub (·.linkEq)],
        constTerm (·.alpha) false [.pub (·.linkEq), .pub (·.tile), .read G.baseRead]]⟩
  | .oneHot => ⟨fun _ => 0, fun _ => totalDegree_zero.le.trans (Nat.zero_le 1),
      G.cyclePairs.map (fun q => drawTerm (fun _ => X (cycleIdx s q.1))
          (fun _ => (totalDegree_X _).le) false [.pub (·.linkEq), .read q.2.1, .read q.2.2]) ++
        [drawTerm (fun p => linearForm (p.cycleTargets.map fun q => (cycleIdx s q.1, q.2)))
            (fun _ => totalDegree_linearForm_le _) false [.pub (·.linkEq)],
          constTerm (fun _ => 1) false [.pub (·.linkEq), .read G.cyclePadding],
          constTerm (fun _ => 1) false [.pub (·.linkEq), .read G.cyclePadding, .pub (·.tile)]]⟩
  | .portAccess => ⟨fun p => C p.access, fun _ => (totalDegree_C _).le.trans (Nat.zero_le 1),
      G.paths.map fun h => constTerm (·.fold) false
        ([.pubLane (·.pushed), .pub (·.tile)] ++ reads G.cycleRead ++ .readLane h.1 :: reads h.2)⟩
  | .portWrite => ⟨fun p => C p.written + cond (guards counts s) (muPoly s * C p.guarded) 0,
      fun _ => (totalDegree_add _ _).trans (max_le ((totalDegree_C _).le.trans (Nat.zero_le 1))
        (by cases guards counts s
            · exact totalDegree_zero.le.trans (Nat.zero_le 1)
            · exact (totalDegree_mul _ _).trans
                (by rw [totalDegree_C]; exact totalDegree_muPoly_le s))),
      G.words.flatMap fun w => G.paths.flatMap fun h =>
        constTerm (fun _ => 1) false
            ([.pub (·.tile), .readLane w] ++ reads G.cycleValue ++ .readLane h.1 :: reads h.2) ::
          cond (guards counts s)
            [drawTerm (fun _ => muPoly s) (fun _ => totalDegree_muPoly_le s) false
              ([.pub (·.tile), .readLane w] ++ reads G.cycleRead ++ .readLane h.1 :: reads h.2)]
            []⟩
  | .portBounds => ⟨fun _ => 0, fun _ => totalDegree_zero.le.trans (Nat.zero_le 1),
      G.carries.map fun q => drawTerm (fun _ => X (etaIdx s)) (fun _ => (totalDegree_X _).le)
        true (.pub (·.tile) :: reads q.2)⟩
  | .portOneHot => ⟨fun _ => 0, fun _ => totalDegree_zero.le.trans (Nat.zero_le 1),
      G.basePairs.map (fun q => drawTerm (fun _ => X (baseIdx s q.1))
          (fun _ => (totalDegree_X _).le) true [.read q.2.1, .read q.2.2]) ++
        drawTerm (fun p => linearForm (p.baseTargets.map fun q => (baseIdx s q.1, q.2)))
          (fun _ => totalDegree_linearForm_le _) true [] ::
        G.basePadding.toList.flatMap fun g =>
          [constTerm (fun _ => 1) true [.read g],
            constTerm (fun _ => 1) true [.read g, .pub (·.tile)]]⟩

/-- **The geometry of the declared families**: their endpoint fields and shapes. -/
structure Geometry (occ : ZicclsmOccupancy) (counts : DrawCounts) where
  /-- The endpoint fields of each family. -/
  Field : OccupiedSlot occ → Type
  /-- The fields are finitely many. -/
  [fieldFintype : ∀ s, Fintype (Field s)]
  /-- Fields can be compared. -/
  [fieldDecEq : ∀ s, DecidableEq (Field s)]
  /-- The shape of each family. -/
  shape : (s : OccupiedSlot occ) → Shape (Field s) (counts.cycle s.1) (counts.base s.1)
  /-- Whether each field is read on lane and records: the chunk-zero heads and the increment
  forms, Rust's `(ColumnScope::Record, lanes)`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431`). -/
  lane : (s : OccupiedSlot occ) → Field s → Bool
  /-- Every relation reads each field by its scope. -/
  reads_scoped : ∀ (s : OccupiedSlot occ) (r : Relation), (relation s (shape s) r).Scoped (lane s)
  /-- A store family is protected: the verifier sets the port families' `protected` to "the port
  plan has a writer" (`crates/binary-jolt-verifier/src/statement/ports.rs:120`), batch
  `memory.read` opens `WA_P` for every writer
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:589-605`), and the port batch
  rejects a proof whose `port_wa` claims disagree with `protected`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-53`). -/
  store_protects : occ.hasStore = true → counts.protects = true
  /-- At most 8 cycle chunks per family: Rust splits the $\log T \le 32$ cycle bits into
  $\lceil \log T / 4 \rceil$ balanced digits
  (`crates/binary-jolt-verifier/src/statement/straddle.rs:24-28`). -/
  cycle_chunks_le : ∀ s, (shape s).d ≤ 8
  /-- At most 8 base chunks per family: Rust splits the $\log K_{\mathrm{ram}} \le 32$ base bits
  into $\lceil \log K_{\mathrm{ram}} / 4 \rceil$ balanced digits
  (`crates/binary-jolt-verifier/src/statement/straddle.rs:24-28`). -/
  base_chunks_le : ∀ s, (shape s).rest + 1 ≤ 8
  /-- Whether each field's table may depend on the port draw: the unused-pointer reads $G$,
  whose weights are the padding coefficients of the draw
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`, the reads at lines
  511-529). -/
  drawn : (s : OccupiedSlot occ) → Field s → Bool
  /-- Every term of every relation has coefficient degree plus the draw degrees of its columns
  at most one: a field whose table depends on the draw enters only terms with a constant
  coefficient and no other such field, as $G$ does in the mirror certificates.

  Rust's geometry meets it. `mirror_summand` emits, per chunk, $\beta_u A_u \bar A_u$, then the
  public $\sum_u \beta_u c_u$ with no column, then $(1 + \mathrm{used})\,G$
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-371`). The terms with $A_u$ and
  $\bar A_u$ have coefficient degree one, and both reads are digit reads whose weights are
  equality tables at the earlier points, not the draw (lines 495-503 and 518-526). The terms with
  $G$, the one read that takes the padding coefficients (lines 511-514), have coefficient one
  (`MirrorSource::One`, lines 380-387). The link and port members read no such field. -/
  budget : ∀ (s : OccupiedSlot occ) (r : Relation)
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1)),
    ∀ t ∈ (relation s (shape s) r).terms,
      (t.coef p).totalDegree + (t.factors.map (Column.drawDeg fun f => (drawn s f).toNat)).sum ≤ 1
  /-- Only the mirror certificates read a field whose table depends on the draw. The drawn fields
  are the unused-pointer reads $G$, and Rust reads $G$ only in `mirror_summand`, the summand of
  `OneHot` and `PortOneHot` (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-371`,
  the reads at lines 511-514); the link and port members read digit reads, heads and increment
  forms. -/
  drawn_mirror : ∀ (s : OccupiedSlot occ) (r : Relation), r ≠ .oneHot → r ≠ .portOneHot →
    ∀ t ∈ (relation s (shape s) r).terms, ∀ col ∈ t.factors,
      Column.drawDeg (fun f => (drawn s f).toNat) col = 0

attribute [instance] Geometry.fieldFintype Geometry.fieldDecEq

namespace Geometry

variable (G : Geometry occ counts)

/-- The products of a member. -/
def products (m : Member occ) :=
  relation m.slot (G.shape m.slot) m.1.2

/-- The record point of slot `s` is the member's point at its record variables. -/
theorem recordPoint_eq (m : Member occ) (r : Fin (occ.M + 1) → F128) :
    recordPoint r m.1.1 = m.window.point r ∘ recordVar m.1.2.lanes := by
  funext j
  have h := m.len_le
  simp only [recordPoint, MemberWindow.point, Member.window, MemberWindow.last,
    MemberWindow.range]
  congr 1
  ext
  simp only [Member.len, recordVar] at h ⊢
  omega

variable (O : OracleBundle) (K : Type)

/-- **The tables of the endpoint fields as polynomials in the port draw**, at the earlier points
`K`: each field's linear table, whose entries are linear reads of the committed cells with
weights that read the points and the draw, and its public constant $\kappa_f$, which Rust adds
to the sent linear part (`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead`,
lines 54-76 and 124-159). Only a field that `drawn` marks depends on the draw, and then
affinely. -/
structure DrawnTables where
  /-- The linear table of each field. -/
  lin : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
    Fin (2 ^ occ.dim s.1) → MvPolynomial (DrawIndex occ counts) F128
  /-- The constant of each field. -/
  const : K → (s : OccupiedSlot occ) → G.Field s → MvPolynomial (DrawIndex occ counts) F128
  /-- A table entry has draw degree at most that of its field. -/
  lin_le : ∀ k s f d i j, (lin k s f d i j).totalDegree ≤ (G.drawn s f).toNat
  /-- A constant has draw degree at most that of its field. -/
  const_le : ∀ k s f, (const k s f).totalDegree ≤ (G.drawn s f).toNat

variable {O K}

/-- **Tables that do not depend on the draw**, with zero constants. -/
def DrawnTables.ofTable
    (table : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
      Fin (2 ^ occ.dim s.1) → F128) : G.DrawnTables O K where
  lin k s f d i j := C (table k s f d i j)
  const _ _ _ := 0
  lin_le _ _ _ _ _ _ := (totalDegree_C _).le.trans (Nat.zero_le _)
  const_le _ _ _ := totalDegree_zero.le.trans (Nat.zero_le _)

variable {G}

/-- A field's affine table, linear part plus constant, as polynomials in the draw. -/
def DrawnTables.affine (T : G.DrawnTables O K) (k : K) (s : OccupiedSlot occ) (f : G.Field s)
    (d : O.Data) : Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → MvPolynomial (DrawIndex occ counts) F128 :=
  fun i j => T.lin k s f d i j + T.const k s f

theorem DrawnTables.totalDegree_affine_le (T : G.DrawnTables O K) (k : K) (s : OccupiedSlot occ)
    (f : G.Field s) (d : O.Data) (i : Fin (2 ^ 1)) (j : Fin (2 ^ occ.dim s.1)) :
    (T.affine k s f d i j).totalDegree ≤ (G.drawn s f).toNat :=
  (totalDegree_add _ _).trans (max_le (T.lin_le k s f d i j) (T.const_le k s f))

variable (G) in
/-- **Tables that do not read the draw give the plain gap**: for `DrawnTables.ofTable`, a
member's gap in the draw is `MemberProducts.gap` of the tables. -/
theorem gapDrawn_ofTable
    (table : K → (s : OccupiedSlot occ) → G.Field s → O.Data → Fin (2 ^ 1) →
      Fin (2 ^ occ.dim s.1) → F128) (k : K) (m : Member occ)
    (p : Publics (occ.dim m.1.1) (counts.cycle m.1.1) (counts.base m.1.1)) (d : O.Data) :
    (G.products m).gapDrawn p ((DrawnTables.ofTable G table).affine k m.slot · d)
        (tauIdx m.slot) = (G.products m).gap p (table k m.slot · d) (tauIdx m.slot) := by
  change (G.products m).gapDrawn _ (fun f i j => C (table k m.slot f d i j) + 0) _ = _
  simp only [add_zero]
  exact MemberProducts.gapDrawn_C _ _ _ _

variable {In : Type}

variable (G) in
/-- **The concrete straddle port model**: the members' products over the public data `pub` of
each family and the tables `T` of its fields, both of which read the input: the pushed weights
read the address point, and the cycle reads `Φ_{r_4}` and `Φ_{r_5}` read the batch points of the
memory stages, which `key` takes from the input
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:80-104`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). The prover sends each
field's linear table at the drawn parameters, and the terminal adds the field's constant at the
draw (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:199-209`); the gap
is `MemberProducts.gapDrawn` of the affine tables, a polynomial in the draw. -/
def model (key : In → K)
    (pub : In → (s : OccupiedSlot occ) →
      Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (T : G.DrawnTables O K) :
    StraddlePortModel occ counts O In where
  Field := G.Field
  Key := K
  key := key
  lane := G.lane
  table k c s f d i j := eval c (T.lin k s f d i j)
  degree m k := (G.products m).deg k
  degree_pos m k := (G.products m).one_le_deg k
  claim x m := eval x.2 ((G.products m).target (pub x.1 m.slot))
  summand x d m := (G.products m).poly (pub x.1 m.slot)
    (fun f i j => eval x.2 (T.lin (key x.1) m.slot f d i j) + eval x.2 (T.const (key x.1) m.slot f))
    (tauIdx m.slot) x.2
  term x r sent m := (G.products m).value (pub x.1 m.slot) (tauIdx m.slot) x.2
    (fun f => eval x.2 (T.const (key x.1) m.slot f)) (sent m.slot) (m.window.point r)
  gap x d m := (G.products m).gapDrawn (pub x m.slot) (T.affine (key x) m.slot · d)
    (tauIdx m.slot)
  degree_le _ _ m k := (G.products m).degreeOf_poly_le _ _ _ _ k
  term_honest x d r m :=
    (congrArg (fun q => (G.products m).value (pub x.1 m.slot) (tauIdx m.slot) x.2
      (fun f => eval x.2 (T.const (key x.1) m.slot f))
      (fun f => endpointRead (G.lane m.slot f) (lanePoint r m.1.1) q
        (fun i j => eval x.2 (T.lin (key x.1) m.slot f d i j)))
      (m.window.point r)) (recordPoint_eq m r)).trans
      ((G.products m).value_honest _ _ _ _ (G.lane m.slot) _ _ _
        (G.reads_scoped m.slot m.1.2) fun h => funext fun k => (Member.point_lane m h r _ (by
          simp only [Fin.val_cast, laneCube, Fin.val_castAdd]; omega)).symm)
  eval_gap x d c m := by
    rw [(G.products m).eval_gapDrawn]
    simp only [DrawnTables.affine, map_add]
    rfl
  gap_degree x d m := (G.products m).totalDegree_gapDrawn_le _ _ _ _
    (T.totalDegree_affine_le (key x) m.slot · d) (G.budget m.slot m.1.2 _)

end Geometry

end StraddlePort

end BinaryJoltQed.Piop.Stages
