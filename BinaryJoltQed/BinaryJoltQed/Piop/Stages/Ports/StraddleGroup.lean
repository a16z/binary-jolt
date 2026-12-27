import BinaryJoltQed.Piop.Stages.HostedBatch
import BinaryJoltQed.Piop.Stages.Ports.Products
import BinaryJoltQed.Piop.Stages.TableEval
import BinaryJoltQed.Piop.Stages.Zicclsm.Occupancy

/-!
# The straddle port draw and the straddle port group

When a Zicclsm statement declares straddle records, `memory.bytecode` hosts the port members of
each declared straddle family (loads, then stores) beside its own batch. Before them the verifier
grinds once at `PhaseSite::Ports` and draws, for each declared family $P$ in key order, the
cycle mirror coefficients, $\mu$ when the family writes and the read section checks its writes,
the record point $\tau_P$ of length
$m_P$, one $\eta$ for the family's one port, and the base mirror coefficients
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`,
lines 33-85).

A family's members, in Rust's order, are `LinkWeights`, `LinkCount`, `LinkTable`, `OneHot`,
`PortAccess`, `PortWrite` (stores only), `PortBounds` and `PortOneHot`: seven for loads and
eight for stores (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::members`,
lines 93-105; `straddle/members.rs:13-19`). A straddle family has one port of two words,
so its lane cube has $\nu = 1$ variable
(`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::straddle`,
lines 37-49; `direction.rs::lane_bits`, lines 235-242). `LinkWeights`, `PortAccess` and
`PortWrite` span the lane and record variables, $1 + m_P$ rounds; the others span the record
variables only, $m_P$ rounds (`builder.rs::Builder::finish`, lines 672-708). Lanes are bound
first, and every member is tail-aligned, so the group has $M + 1$ rounds, $M = \max_P m_P$, and
the record variables of all members of family $P$ are the last $m_P$ rounds. A family of
capacity one has $m_P = 0$: its record-only members have no rounds and its lane members one.

All members of a family end at one record point $g^*$, the last $m_P$ coordinates of the batch
point, and the family sends the values of its endpoint fields there once, whichever members
read them (`batch/carrier.rs::FamilyEnd::at`, lines 75-100; `PortEndpoint`, lines 38-46). A
field on lane and records is read at the family's lane coordinate too, round $M - m_P$ of the
batch point (`lanePoint`), and sends one lane-weighted value. The output claims are these
values: the endpoint claims that the bits reduction opens.

Each member's claim and polynomial depend on the drawn parameters. Each member's *gap*, its
claim minus the sum of its polynomial over the cube, is then a polynomial in the parameters,
of total degree at most $m_P + 1$: $\tau_P$ enters through $\mathrm{eq}(\tau_P, g)$, of degree
$m_P$, and every other parameter linearly (`batch/members.rs::member_point`, lines 134-153).
The draw is sound up to $(M + 1)/|F|$ for every $M \ge 0$: when a member's gap is not the zero
polynomial, it vanishes at the draw with probability at most $(m_P + 1)/|F|$.

The exact column products of the eight relations are not written out here: a
`StraddlePortModel` gives each member's polynomial, its per-variable degree bound
(`builder.rs::MemberPlan::degrees_for`), its terminal from the endpoint values and
its gap, with the identities between them.

## Main definitions

* `ZicclsmOccupancy.slot`, `ZicclsmOccupancy.dim`: the record dimension of a slot.
* `StraddlePort.Relation`, `StraddlePort.Member`: the port members of the declared families.
* `StraddlePort.DrawIndex`, `StraddlePort.PortsDraw`: the parameters drawn at `PhaseSite::Ports`.
* `StraddlePortModel`: the polynomials, terminals and gaps of the members.
* `StraddlePortModel.roundDegree`: the merged degree of a round of the group.
* `portsDrawStage`: the draw of the port parameters.
* `straddlePortGroup`: the hosted group of the port members, with the endpoint claims as output.
* `StraddlePort.lanePoint`: the lane coordinate of a family at the group's point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open Verifier.Transcript (F128)
open scoped ENNReal

namespace ZicclsmOccupancy

variable (occ : ZicclsmOccupancy)

/-- The record dimension of slot `s`, when its family is declared: slot `false` is the load
family and slot `true` the store family, Rust's straddle slot `usize::from(kind == StraddleStore)`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:92`). -/
def slot : Bool → Option ℕ
  | false => occ.load
  | true => occ.store

/-- The record dimension $m_P$ of slot `s`, zero when the family is not declared. -/
def dim (s : Bool) : ℕ :=
  (occ.slot s).getD 0

theorem dim_le_M (s : Bool) : occ.dim s ≤ occ.M := by
  cases s
  · exact le_max_left _ _
  · exact le_max_right _ _

end ZicclsmOccupancy

namespace StraddlePort

variable (occ : ZicclsmOccupancy)

/-- **The relations of a straddle family's port members**, in Rust's member order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::members` (lines 93-105) -/
inductive Relation where
  /-- The trace weights of the link, pushed to the records. -/
  | linkWeights
  /-- The live count of the link. -/
  | linkCount
  /-- The public class codes and offsets of the link. -/
  | linkTable
  /-- The one-hot certificate of the cycle pointer. -/
  | oneHot
  /-- The read of the port, against `RA_P(a_ram, r_4)`. -/
  | portAccess
  /-- The write of the port, against `WA_P(a_ram, b, r_5) + μ WA_P(a_ram, b, r_4)`. -/
  | portWrite
  /-- The bounds of the port's words. -/
  | portBounds
  /-- The one-hot certificate of the port's base. -/
  | portOneHot
  deriving DecidableEq, Repr

/-- The relations form a finite type. -/
instance : Fintype Relation :=
  ⟨{.linkWeights, .linkCount, .linkTable, .oneHot, .portAccess, .portWrite, .portBounds,
    .portOneHot}, fun r => by cases r <;> simp⟩

/-- Whether the relation spans the lane cube, as Rust's `finish(relation, lanes)` sets it
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:135`;
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:155`, `:213`, `:282`, `:355`). -/
abbrev Relation.lanes : Relation → Bool
  | .linkWeights | .portAccess | .portWrite => true
  | .linkCount | .linkTable | .oneHot | .portBounds | .portOneHot => false

/-- Whether slot `s` has the relation: only the store family writes, so only it has
`PortWrite` (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:103`). -/
def Relation.inSlot (s : Bool) : Relation → Bool
  | .portWrite => s
  | .linkWeights | .linkCount | .linkTable | .oneHot | .portAccess | .portBounds
  | .portOneHot => true

/-- **A declared slot**: a straddle family that the statement declares. -/
def OccupiedSlot : Type :=
  {s : Bool // (occ.slot s).isSome = true}

instance : Fintype (OccupiedSlot occ) := by
  unfold OccupiedSlot
  infer_instance

instance : DecidableEq (OccupiedSlot occ) := by
  unfold OccupiedSlot
  infer_instance

/-- **A port member**: a declared slot and one of its relations. -/
def Member : Type :=
  {p : Bool × Relation // (occ.slot p.1).isSome = true ∧ p.2.inSlot p.1 = true}

instance : Fintype (Member occ) := by
  unfold Member
  infer_instance

instance : DecidableEq (Member occ) := by
  unfold Member
  infer_instance

variable {occ}

/-- The slot of a member. -/
def Member.slot (m : Member occ) : OccupiedSlot occ :=
  ⟨m.1.1, m.2.1⟩

/-- The number of variables of a member: the record dimension $m_P$, plus the lane variable
when the relation spans the lane cube. -/
def Member.len (m : Member occ) : ℕ :=
  occ.dim m.1.1 + m.1.2.lanes.toNat

theorem Member.len_le (m : Member occ) : m.len ≤ occ.M + 1 :=
  Nat.add_le_add (occ.dim_le_M _) (Bool.toNat_le _)

/-- **The window of a member**: the last `len` of the group's $M + 1$ rounds. -/
def Member.window (m : Member occ) : MemberWindow (occ.M + 1) :=
  MemberWindow.last m.len m.len_le

/-- **The record point** $g^*$ of slot `s`: the last $m_P$ coordinates of the group's point,
where every member of the family ends.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at`
(lines 75-100) -/
def recordPoint (r : Fin (occ.M + 1) → F128) (s : Bool) : Fin (occ.dim s) → F128 :=
  (MemberWindow.last (occ.dim s) ((occ.dim_le_M s).trans (Nat.le_succ _))).point r

/-- **How many mirror coefficients each family draws**: `MirrorCoefficients::draws` of its cycle
pointer and the sum over its base pointers, one or two per chunk as the chunk needs a mirror
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::draws`, lines 243-254;
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::mirror_draws`, lines 107-109). -/
structure DrawCounts where
  /-- The cycle mirror coefficients of each slot. -/
  cycle : Bool → ℕ
  /-- The base mirror coefficients of each slot. -/
  base : Bool → ℕ
  /-- Whether batch `memory.read` opens the writers' `WA_P`, so that the writing family protects
  its write with `μ`: Rust's `RamPortFields::read_writers > 0`
  (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::fields`,
  lines 202-212). -/
  protects : Bool

/-- **The parameters of one family**, in draw order: the cycle mirror coefficients, `μ` for the
writing family when `memory.read` checks its writes (`PortParameters::protected`), the record
point `τ_P`, the one `η` of its port and the base mirror coefficients. No straddle family draws
`μ′`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`
(lines 46-81);
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::parameters` -/
def FamilyDraw (counts : DrawCounts) (s : Bool) : Type :=
  Fin (counts.cycle s) ⊕ Fin (s && counts.protects).toNat ⊕ Fin (occ.dim s) ⊕ Fin 1 ⊕
    Fin (counts.base s)

instance (counts : DrawCounts) (s : Bool) : Fintype (FamilyDraw (occ := occ) counts s) := by
  unfold FamilyDraw
  infer_instance

instance (counts : DrawCounts) (s : Bool) : DecidableEq (FamilyDraw (occ := occ) counts s) := by
  unfold FamilyDraw
  infer_instance

variable (occ) in
/-- **The coordinates of the port draw**: the parameters of every declared family. -/
def DrawIndex (counts : DrawCounts) : Type :=
  (s : OccupiedSlot occ) × FamilyDraw (occ := occ) counts s.1

instance (counts : DrawCounts) : Fintype (DrawIndex occ counts) := by
  unfold DrawIndex
  infer_instance

instance (counts : DrawCounts) : DecidableEq (DrawIndex occ counts) := by
  unfold DrawIndex
  infer_instance

variable (occ) in
/-- **The port draw**: one field element per coordinate, drawn at `PhaseSite::Ports` after one
grinding nonce for the whole phase.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters`
(lines 33-85) -/
abbrev PortsDraw (counts : DrawCounts) : Type :=
  DrawIndex occ counts → F128

/-- **The output of the port group**: the earlier points and the port draw that the endpoint
fields read, the group's batch point and the value of every endpoint field of every declared
family. Rust's `PortEndpoint` holds the same values with the record point $g^*$, which
`recordPoint` reads off the batch point; each value is a linear read of the committed cells whose
weights depend on the earlier points (the address point and the batch points of the memory
stages) and, for an unused-pointer read, on the padding coefficients of the port draw
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:511-529`), so the claim it gives needs
both.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::PortEndpoint`
(lines 38-46) -/
structure Endpoints (counts : DrawCounts) (K : Type) (Field : OccupiedSlot occ → Type) where
  /-- The earlier points that the endpoint fields read. -/
  key : K
  /-- The port draw. -/
  draw : PortsDraw occ counts
  /-- The batch point of the group. -/
  point : Fin (occ.M + 1) → F128
  /-- The sent value of each endpoint field. -/
  values : (s : OccupiedSlot occ) → Field s → F128

/-- **The lane coordinate of slot `s`** at the group's point `r`: round $M - m_P$, where every
member of the family on lane and records binds its lane variable, since every member is
tail-aligned. -/
def lanePoint (r : Fin (occ.M + 1) → F128) (s : Bool) : Fin 1 → F128 :=
  fun _ => r ⟨occ.M - occ.dim s, by omega⟩

end StraddlePort

open StraddlePort

/-- **The port members of the declared straddle families.** The fields are what the column
products of the eight relations fix: the endpoint fields of each family with their tables on the
records, which read the earlier points `key` of the input; each member's per-variable degree
bound, its polynomial, its claim and its terminal from the endpoint values; and each member's
gap, its claim minus the sum of its polynomial, as a polynomial in the port draw. The last four
fields are the identities between them that the column products satisfy.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::MemberPlan` (lines 69-97),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:188-250`
(`FamilyCheck::terminal`), `batch/members.rs::member_targets` (lines 155-160) -/
structure StraddlePortModel (occ : ZicclsmOccupancy) (counts : DrawCounts) (O : OracleBundle)
    (In : Type) where
  /-- The endpoint fields of each declared family. -/
  Field : OccupiedSlot occ → Type
  /-- The fields are finitely many. -/
  [fieldFintype : ∀ s, Fintype (Field s)]
  /-- Fields can be compared. -/
  [fieldDecEq : ∀ s, DecidableEq (Field s)]
  /-- The earlier points that the tables read. -/
  Key : Type
  /-- The earlier points of an input. -/
  key : In → Key
  /-- Whether each field is read on lane and records, else on the records only. -/
  lane : (s : OccupiedSlot occ) → Field s → Bool
  /-- The table of each field on the family's lane and records at the earlier points and the
  port draw: a linear read of the committed cells whose weights read the points and the draw, the
  part of the field's value that the prover sends. A field on the records only uses its
  lane-zero row. -/
  table : Key → PortsDraw occ counts → (s : OccupiedSlot occ) → Field s → O.Data →
    Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128
  /-- The degree bound of each variable of each member, Rust's `MemberPlan::degrees_for`. -/
  degree : (m : Member occ) → Fin m.len → ℕ
  /-- Every degree bound is at least one. -/
  degree_pos : ∀ m k, 1 ≤ degree m k
  /-- The claim of each member, from the input claims and the port draw
  (`member_targets`). -/
  claim : WithValue In (PortsDraw occ counts) → Member occ → F128
  /-- The polynomial of each member in its own variables. -/
  summand : WithValue In (PortsDraw occ counts) → O.Data → (m : Member occ) →
    MvPolynomial (Fin m.len) F128
  /-- The terminal of each member at the group's point, from the endpoint values. -/
  term : WithValue In (PortsDraw occ counts) → (Fin (occ.M + 1) → F128) →
    ((s : OccupiedSlot occ) → Field s → F128) → Member occ → F128
  /-- The gap of each member as a polynomial in the port draw. -/
  gap : In → O.Data → Member occ → MvPolynomial (DrawIndex occ counts) F128
  /-- Each variable of a member has at most its degree bound. -/
  degree_le : ∀ x d m k, (summand x d m).degreeOf k ≤ degree m k
  /-- The endpoint values of the committed tables give each member its polynomial's value at its
  point as its terminal. -/
  term_honest : ∀ x d r m,
    term x r (fun s f => endpointRead (lane s f) (lanePoint r s.1) (recordPoint r s.1)
      (table (key x.1) x.2 s f d)) m =
      MvPolynomial.eval (m.window.point r) (summand x d m)
  /-- The gap at a draw is the member's claim minus the sum of its polynomial. -/
  eval_gap : ∀ x d c m,
    MvPolynomial.eval c (gap x d m) = claim ⟨x, c⟩ m - Hosted.cubeSum (summand ⟨x, c⟩ d m)
  /-- The gap of a member of family `P` has total degree at most $m_P + 1$. -/
  gap_degree : ∀ x d m, (gap x d m).totalDegree ≤ occ.dim m.1.1 + 1

attribute [instance] StraddlePortModel.fieldFintype StraddlePortModel.fieldDecEq

namespace StraddlePortModel

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {O : OracleBundle} {In : Type}
  (P : StraddlePortModel occ counts O In)

/-- **The members' claims hold**: each member's claim is the sum of its polynomial over the
cube. -/
def MembersHold (x : WithValue In (PortsDraw occ counts)) (d : O.Data) : Prop :=
  ∀ m, P.claim x m = Hosted.cubeSum (P.summand x d m)

/-- **The honest endpoint values**: each field's table at the earlier points `k` and the port
draw `c`, read at its family's record point and, for a field on lane and records, at the lane
coordinate. -/
def honestSent (k : P.Key) (c : PortsDraw occ counts) (r : Fin (occ.M + 1) → F128)
    (d : O.Data) : (s : OccupiedSlot occ) → P.Field s → F128 :=
  fun s f => endpointRead (P.lane s f) (lanePoint r s.1) (recordPoint r s.1) (P.table k c s f d)

/-- **The endpoint claims hold**: every sent field value is its table at the output's earlier
points and port draw, read at the record point and, on lane and records, at the lane
coordinate. -/
def EndpointsHold (y : Endpoints counts P.Key P.Field) (d : O.Data) : Prop :=
  ∀ s f, y.values s f = P.honestSent y.key y.draw y.point d s f

/-- **The degree of round `j` of the group**: the largest degree bound of a member variable bound
in round `j`, and `1`, the degree of an idle factor, when none is. Rust's
`HostSchedule::merge_widths` over the members' degree vectors
(`crates/binary-jolt-verifier/src/stages/hosted.rs:95-119`). -/
def roundDegree (j : Fin (occ.M + 1)) : ℕ :=
  max 1 (Finset.univ.sup fun m : Member occ => Finset.univ.sup fun k : Fin m.len =>
    if m.window.coords k = j then P.degree m k else 0)

end StraddlePortModel

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {O : OracleBundle} {In : Type}

/-- **The draw of the port parameters** (`PhaseSite::Ports`). The verifier draws the parameters
of every declared family at once and checks nothing. The input claims say that every member's
gap is the zero polynomial, that is, that every member's claim is the sum of its polynomial at
every draw; the output claims say it at the drawn parameters. The draw charges $(M + 1)/|F|$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports_stream`
(lines 221-232) -/
def portsDrawStage (P : StraddlePortModel occ counts O In) :
    Stage O In (WithValue In (PortsDraw occ counts)) :=
  drawStage (PortsDraw occ counts) (fun x d => ∀ m, P.gap x d m = 0) P.MembersHold
    (((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128)

/-- **The hosted group of the straddle port members.** Its members are the seven or eight port
members of each declared family, in $M + 1$ rounds, each tail-aligned; the degree of a round is
the merged degree bound. No port member defers its terminal. The prover sends each family's
endpoint fields once, and every member's terminal reads them. The output claims are the endpoint
claims at the batch point.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members`
(lines 428-489), `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:196` -/
def straddlePortGroup (P : StraddlePortModel occ counts O In) :
    HostedGroup O (WithValue In (PortsDraw occ counts)) (Endpoints counts P.Key P.Field) where
  Member := Member occ
  rounds := occ.M + 1
  window := Member.window
  degree := P.roundDegree
  degree_pos _ := le_max_left _ _
  deferred := none
  SentOut := (s : OccupiedSlot occ) → P.Field s → F128
  claim := P.claim
  term := P.term
  makeOutput x r _ sent _ := ⟨P.key x.1, x.2, r, sent⟩
  summand := P.summand
  honestSent x r d := P.honestSent (P.key x.1) x.2 r d
  Pre := P.MembersHold
  Post := P.EndpointsHold

end BinaryJoltQed.Piop.Stages
