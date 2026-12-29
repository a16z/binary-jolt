import BinaryJoltQed.Piop.Stages.Rv64i.Cert
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Twins
import BinaryJoltQed.Piop.Stages.Zicclsm.Seam
import BinaryJoltQed.Piop.Stages.Zicclsm.TraceGather

/-!
# The certificate of the `RV64I_Zicclsm` PIOP

This file composes the front chain and the tail of a public single-segment `RV64I_Zicclsm` proof
into one stage, `rv64iZicclsmStage`, from the empty input of `spartan.outer` to nothing pending.
Its script is the block `rv64iZicclsm` (`rv64iZicclsm_eq_script`):

```
protocol
  input x
  run w ← fun _ => (frontChainZicclsm p view bitsOf CL CS).script x
  run u, oracles o ← fun _ => (zicclsmTailStage adm view mirror G claims bitsOf H plan pub
    table oracle).script (tailOf w)
  output u, oracles o
```

with `p` the front parameters and `CL`, `CS` the cells of the admitted instance. The front
chain runs `spartan.outer`, the value bind
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:226-246`), `router.slots` and
`router.cycles`; the tail runs
`memory.read`, `memory.value`, `memory.bytecode`, `reduce.cycles` and `open.columns`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50` reads both outputs of the
front chain). The error is the sum of the front chain's error and the tail's
(`rv64iZicclsmStage_errBound`).

## The parameters

Front and tail share one set of parameters, fixed here as section variables:

* `adm`, the admitted Zicclsm instance, whose memory view `adm.memoryView` the tail reads and
  whose layout front and tail share; Rust builds the layout once
  (`crates/binary-jolt-arith/src/layout.rs::Layout::with_read_address_counts`);
* `p : ZicclsmFrontParams`: the port tables `H` of the straddle families, the native protected-write
  residual `native` and the protected words `mask`; the tables of the hosted members of
  `router.cycles` are read from the admitted instance (`zicclsmLinkTables`), their gather tables
  from the value bind (as
  `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs` builds them), and the data
  side family is `ZicclsmFrontParams.dataSide`;
* the committed table `view`, with at most $2^{32}$ rows (`ZicclsmCommittedTable`);
* the geometry `G` of the port members, which protects a store family and has at most 8 cycle
  and 8 base chunks per family (`Geometry.store_protects`, `Geometry.cycle_chunks_le`,
  `Geometry.base_chunks_le`), the routing `plan` of the port tables `H`, the public
  data `zicclsmFixedPublics base tile pushW` with fixed tiles and pushed-weight tables, the field
  tables `zicclsmChunkCells view G K (zicclsmKeyedWeights K ν)` with the weights `ν` of each
  committed chunk `K` (`ZicclsmChunkKeys`), which read `a_ram`, `r₄` and `r₅` through equality
  kernels (a simplified model of the port tables of
  `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`; see the caveats
  below), the router data
  `r₀` and the order of the port claims; the tail's read and write tables are the port sums
  (`zicclsmSumHooks`);
* `tailOf`, the tail input built from the front chain's output.

## Caveats

These caveats bound what this certificate says, as for the plain RV64I PIOP (`Rv64i/Cert.lean`,
whose other caveats on grinding, the wire format and the public checks of `memory.bytecode`
apply here too).

* **The seam is a premise.** `rv64iZicclsm_cert` takes `FrontFeedsTail` at `tailOf` as a
  hypothesis. The front chain now carries the entry and output claims that the tail reads at the
  bit point, but the seam also needs one bit table and one set of port tables for front and tail,
  and a `tailOf` built from the front chain's output (`Zicclsm/Seam.lean`).
* **The deferred opening checks one scalar.** When a family is declared and the committed table
  grows, `open.columns` takes the deferred branch, which checks the scalar claim against an ideal
  oracle of the committed table (`ColumnOracle`). Rust's deferred `open.columns` reads the 128
  endpoint partials (`crates/binary-jolt-verifier/src/verifier/openings.rs:127-130`, with
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs:47-51`); the error bound is
  the same, but the model does not check the 128-partial message.
* **The column weights are not proved equal to Rust's.** The deferred branch weighs the columns
  with the weights of the model's family claims. That these are the weights that Rust computes for
  the family members is not proved here.
* **The commitment opening stays outside the model**, as on plain RV64I: the soundness of the WHIR
  opening that replaces the oracles is not in `rv64iZicclsmStage_errBound`.
* **The keyed port tables are not Rust's.** The pushed weights are fixed tables in `a_ram`,
  chosen independently of the prefix point, where Rust evaluates them at the endpoint
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/check.rs:12-15`); heads and increment
  words read no batch point, where Rust reads its increment words at the bit point
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:515-531`).
* **The straddle pointers have no digit-zero constant.** The port field tables set the affine
  constants to zero, where Rust requires affine straddle pointers
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/geometry.rs:25-27`) and adds the
  digit-zero coefficient to every digit weight
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-73`).
* **The padding weights do not read the port draw.** Rust builds the padding read from the drawn
  mirror coefficients (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:510-511`); the
  model's weights are fixed before the draw.

## Main definitions

* `ZicclsmCommittedTable`: the table view with Rust's bound on its rows.
* `zicclsmHalts`: the final row is the halt that the statement's panic bit claims.
* `rv64iZicclsmStage`, `rv64iZicclsm`, `rv64iZicclsmSpec`: the stage, its block and its spec.

## Main statements

* `rv64iZicclsm_eq_script`, `eval_rv64iZicclsm`: the block and the verifier's checks.
* `rv64iZicclsmStage_errBound`: the error.
* `rv64iZicclsm_cert`, `rv64iZicclsm_cert_rust`: the certificate, and the certificate at the mirror
  set Rust tests.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

/-- **The committed table of an `RV64I_Zicclsm` proof**: the table view with Rust's bound on its
rows, $\log T + \log P_C \le 32$ (`MAX_LOG_ROWS`,
`crates/binary-jolt-arith/src/family/segments.rs:18-19`). The verifier rejects a placement whose
trace already passes the bound (`segments.rs:384-389`) and adds a committed sheet for the family
segments only while $\log T + \log P_C$ is below 32 (`segments.rs:414-428`). -/
structure ZicclsmCommittedTable (L : StageLayout) (O : OracleBundle) extends TableView L O where
  /-- The committed table has at most $2^{32}$ rows. -/
  rows_le : L.logT + logCommittedSheets ≤ 32

/-- The committed table has at most $2^{32}$ sheets. -/
theorem ZicclsmCommittedTable.sheets_le {L : StageLayout} {O : OracleBundle}
    (view : ZicclsmCommittedTable L O) : view.logCommittedSheets ≤ 32 :=
  (Nat.le_add_left _ _).trans view.rows_le

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (p : ZicclsmFrontParams adm O)
  (view : ZicclsmCommittedTable adm.memoryView O) (bitsOf : O.Data → adm.layout.BitTable)
  (mirror : MirrorSet adm.widths)
  (H : PortMemoryHooks O adm.memoryView.logKRam adm.memoryView.logT) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) (plan : ZicclsmPortPlan adm.occupancy H) {PortIn : Type}
  {ports : ℕ} (K : ZicclsmChunkKeys G adm.layout.logT)
  (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ adm.layout.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (base : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
  (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ adm.layout.logKRam) → F128) (r₀ : PortIn)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (oracle : TraceOracle view.toSizedTable)
  (tailOf : ZicclsmChainOut view.toSizedTable bitsOf adm.occupancy.any →
    ZicclsmTailInput view.toSizedTable adm.occupancy PortIn)

/-- The front chain at the cells of the admitted instance. -/
local notation "frontZ" => frontChainZicclsm p view.toSizedTable bitsOf
  (Zicclsm.loadCells adm view.toSizedTable bitsOf) (Zicclsm.storeCells adm view.toSizedTable bitsOf)

/-- The certificate of the front chain. -/
local notation "frontCertZ" =>
  frontChainZicclsm_cert_cells (p := p) (view := view.toSizedTable) (bitsOf := bitsOf)

/-- The field tables of the port members. -/
local notation "cellsZ" =>
  zicclsmChunkCells view.toSizedTable G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)

/-- The field tables of the port members at the port points. -/
local notation "tableZ" => zicclsmPortTable view.toSizedTable G cellsZ

/-- The field tables at the port points as tables in the port draw, with weights that do not
read the draw. -/
local notation "drawnZ" =>
  Geometry.LaneTables.affine (zicclsmPortLaneConstTables view.toSizedTable G cellsZ)

/-- The field tables at the port points as lane tables, with zero constants. -/
local notation "laneZ" => zicclsmPortLaneConstTables view.toSizedTable G cellsZ

/-- The lane tables read each field's own linear part. -/
local notation "laneZ_aliased" => zicclsmPortLaneConstTables_aliased view.toSizedTable G cellsZ

/-- The port claims of `reduce.cycles`, with the weights at the port draw. -/
local notation "claimsZ" =>
  zicclsmSentEndpointClaims view.toSizedTable G (zicclsmConstWeights view.toSizedTable G cellsZ)
    (Grouping.id G) order

/-- The public data of the port members, with fixed tiles and pushed-weight tables. -/
local notation "pubZ" => zicclsmFixedPublics base tile pushW

/-- The mask-2 tail at the equality-kernel port tables, with the read and write tables of the
memory stages read off the port sums. -/
local notation "tailZ" => zicclsmTailStage adm view.toSizedTable mirror G claimsZ bitsOf
  (zicclsmSumHooks plan pubZ G tableZ r₀ default)
  (plan.onSums pubZ G tableZ r₀ default) pubZ laneZ laneZ_aliased oracle

/-- **The claimed halt under mask 2**: the final row of the public program is the halt that the
statement's panic bit claims. `memory.bytecode` tests it
(`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`). -/
def zicclsmHalts : Prop :=
  Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub adm.statement.panic

/-- **The `RV64I_Zicclsm` PIOP**: the front chain, then the tail at `tailOf` of the front chain's
output, under the claimed halt. The input claims are those of the front chain and the claimed
halt; the output claim is `True`. -/
def rv64iZicclsmStage : Stage O SpartanOuterInput Unit :=
  ((frontZ).seq (tailZ) tailOf).assuming fun _ => zicclsmHalts adm

/-- **The messages and challenges of the `RV64I_Zicclsm` PIOP**: those of the front chain, then
those of the tail and the output line. -/
abbrev rv64iZicclsmSpec : OracleProtocolSpec :=
  (frontZ).spec.append fun _ => (tailZ).specThenOutput

/-- **The `RV64I_Zicclsm` PIOP as a block**: the front chain on the empty input, then the tail on
the input `tailOf w` built from the front chain's output `w`. -/
def rv64iZicclsm : Choreo.OracleScript SpartanOuterInput O Unit O
    (rv64iZicclsmSpec adm p view bitsOf mirror H G plan K ν base tile pushW r₀
      order oracle) Unit Unit :=
  protocol
    input x
    run w ← fun _ => (frontZ).script x
    run u, oracles o ← fun _ => (tailZ).script (tailOf w)
    output u, oracles o

/-- **The block is the script of `rv64iZicclsmStage`**, by definition. -/
theorem rv64iZicclsm_eq_script :
    rv64iZicclsm adm p view bitsOf mirror H G plan K ν base tile pushW r₀ order
        oracle tailOf =
      (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile pushW r₀
        order oracle tailOf).script :=
  rfl

/-- **The verifier's checks**, in transcript order: those of the front chain on the empty input,
then those of the tail on `tailOf` of the front chain's output. The front chain keeps the committed
data, so the tail runs on the data the block was given. -/
theorem eval_rv64iZicclsm (x : SpartanOuterInput) (d : O.Data)
    (trF : OracleTranscript (frontZ).spec) (trT : OracleTranscript (tailZ).spec) :
    (rv64iZicclsm adm p view bitsOf mirror H G plan K ν base tile pushW r₀ order
        oracle tailOf x).eval d ((frontZ).seqTranscript (tailZ) (input := tailOf) trF trT) =
      ((((frontZ).script x).eval d trF).1 ++
          (((tailZ).script (tailOf (((frontZ).script x).eval d trF).2.1)).eval d trT).1,
        (((tailZ).script (tailOf (((frontZ).script x).eval d trF).2.1)).eval d trT).2.1,
        (((tailZ).script (tailOf (((frontZ).script x).eval d trF).2.1)).eval d trT).2.2) :=
  Stage.eval_seq_keeps (frontCertZ) (tailZ) tailOf x d trF trT

/-- **The error of the `RV64I_Zicclsm` PIOP**: the front chain's
`(9t + 62 + valueBindNumerator + [family] (M + 2)) / |F|` (`frontChainZicclsm_errBound`) plus the
five terms of the tail (`zicclsmTailStage_errBound`): `(4a + 3t + 1 + [store]) / |F|` for
`memory.read`, `(4t + 2) / |F|` for `memory.value`, the error of the mask-2 `memory.bytecode`,
`(2 + t D) / |F|` for `reduce.cycles`, and for `open.columns` `(2 + 2 n) / |F|` when the family
defers and `(s + 1) / |F|` otherwise. It excludes the soundness error of the WHIR opening. -/
theorem rv64iZicclsmStage_errBound :
    (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile pushW r₀
        order oracle tailOf).errBound =
      ((9 * adm.layout.logT + 62 + adm.occupancy.valueBindNumerator +
          cond adm.occupancy.any (adm.occupancy.M + 2) 0 : ℕ) : ℝ≥0∞) / Fintype.card F128 +
        (tailZ).errBound := by
  rw [show (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile
      pushW r₀ order oracle tailOf).errBound = (frontZ).errBound + (tailZ).errBound from rfl,
    frontChainZicclsm_errBound]

/-- **The `RV64I_Zicclsm` PIOP is certified**, with the error `rv64iZicclsmStage_errBound`, when
the front chain feeds the tail at `tailOf` under the claimed halt (`FrontFeedsTail`). The other
hypothesis is that of the tail (`zicclsmTail_cert_keyed`): the trace view and the bit table
read the same committed data.
The weights of each port field are those of the committed chunk it opens
(`zicclsmKeyedWeights`), as Rust builds a chunk's functional from its descriptor whatever the
point (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:410-441`), so the cycle
chunks at `r₄` and at `r₅` read one committed chunk by construction; a store family is protected
by the geometry (`Geometry.store_protects`). The front chain is certified with no premise
(`frontChainZicclsm_cert_cells`). The tail reads the public rows of the mask-2 statement itself,
so programs with `LOAD2_X0`, `LOAD4_X0` or `LOAD8_X0` rows are covered.
The keyed port tables are a simplified model, not Rust's tables: their pushed weights are fixed
independently of the prefix point, heads and increment words read no batch point, the
digit-zero constants of the straddle pointers are zero, and the padding weights do not read the
port draw (see the caveats in the module documentation). -/
theorem rv64iZicclsm_cert (agrees : LayoutTableAgrees view.toSizedTable bitsOf)
    (seam : FrontFeedsTail (frontZ) (tailZ) tailOf fun _ => zicclsmHalts adm) :
    (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile pushW r₀
      order oracle tailOf).Cert :=
  seam.cert (frontCertZ)
    (zicclsmTail_cert_keyed adm G H bitsOf view.toSizedTable mirror order plan oracle K ν base
      tile pushW r₀ agrees)

/-- **The `RV64I_Zicclsm` PIOP is certified at the mirror set Rust tests** (`rustMirrorSet`):
`rv64iZicclsm_cert` at that set, with the same premises. -/
theorem rv64iZicclsm_cert_rust (agrees : LayoutTableAgrees view.toSizedTable bitsOf)
    (seam : FrontFeedsTail (frontZ)
      (zicclsmTailStage adm view.toSizedTable (rustMirrorSet adm.widths) G
        claimsZ bitsOf
        (zicclsmSumHooks plan pubZ G tableZ r₀ default) (plan.onSums pubZ G tableZ r₀ default)
        pubZ laneZ laneZ_aliased oracle) tailOf fun _ => zicclsmHalts adm) :
    (rv64iZicclsmStage adm p view bitsOf (rustMirrorSet adm.widths) H G plan K ν base tile pushW
      r₀ order oracle tailOf).Cert :=
  rv64iZicclsm_cert adm p view bitsOf _ H G plan K ν base tile pushW r₀ order oracle tailOf agrees
    seam

end BinaryJoltQed.Piop.Stages
