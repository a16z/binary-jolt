import BinaryJoltQed.Piop.Stages.Tail.Committed
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.BytecodeCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Tail

/-!
# The `RV64I_Zicclsm` tail of a committed program

For a committed program the verifier holds the committed metadata and the commitment to the
static table, not the bytecode rows or the image words. The committed mask-2 tail differs from
the public mask-2 tail (`zicclsmTail`, `Piop/Stages/Zicclsm/Tail.lean`) as the committed RV64I
tail differs from the public one (`Piop/Stages/Tail/Committed.lean`):

* `memory.image` runs between `memory.read` with ports and `memory.value` with port writes, at
  the point `(a_ram, p)` of `memory.read`, and `memory.value` reads the initial memory
  `RamInitialInput + v` with the image value `v` that `memory.image` sends
  (`zicclsmValueViewOfImage`).
* `memory.bytecode` is the committed mask-2 stage `memoryBytecodeZicclsmCommittedStage`: the
  prover sends the static bytecode columns at `a_bc`, and the verifier computes the folds `h_e`
  from them; with a straddle family the stage hosts the same port members as the public one.
* With a family, the port members read the port values of the two memory stages: the port input
  carries `γ_mem`, `port_ra` and `port_wa` of `memory.read` and the port writes of `memory.value`
  (`zicclsmPortInputOf`), and `PortAccess` and `PortWrite` take their targets from them
  (`zicclsmPortPublics`), as in the public mask-2 tail and as Rust's `PortBatchInputs::new` does
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:38-120`).
* `reduce.cycles` reads these sent folds in its cycle record (`zicclsmCommittedCycleRecordOf`).
* After `open.columns` the verifier checks the face claims of the bytecode face and the image face
  against the static commitment (`staticOpeningsStage`).

The block `zicclsmCommittedTail` is

```
protocol
  input x
  run y ← fun _ => (memoryReadPortsStage H hasStore bitsOf).script (zicclsmReadInputOf x)
  run v ← fun _ => memoryImage cm staticOf (zicclsmImageInputOf y)
  run z ← fun _ => (memoryValuePortsStageAt admitted bitsOf H id).script
    (zicclsmValueViewOfImage y v)
  run b ← fun _ => (memoryBytecodeZicclsmCommittedStage A bitsOf staticOf G
    ZicclsmPortInput.points (zicclsmPortPublics plan pubOf) table).script
      (zicclsmBytecodeInputOf x y z, zicclsmPortInputOf x.ports y z)
  run c ← fun _ => (cycleReductionStage view shape).script (zicclsmCommittedCycleInputOf x y z b)
  run _ ← fun _ => (columnOpeningStage view shape traceOracle).script c
  run u, oracles o ← fun _ => (staticOpeningsStage staticOracle).script (b.1.opening, v.opening)
  output u, oracles o
```

with `A` the admitted Zicclsm instance on the layout of `admitted` (`ZicclsmAdmitted.onLayout`)
and `cm` its committed metadata. The scripts read no bytecode row and no image word.

## Wiring

The lines take their inputs as in the public mask-2 tail (its module docstring lists them), with
these differences:

* `memory.image`, `zicclsmImageInputOf y`: from `memory.read`, the points `a_ram` and `p`.
* `memory.value`, `zicclsmValueViewOfImage y v`: from `memory.read`, the openings and points of
  `valueInputOfRead`; beside them `ι = RamInitialInput(a_ram, p) + v`, with the image value `v`
  of `memory.image`.
* `reduce.cycles`, `zicclsmCommittedCycleInputOf x y z b`: as `zicclsmCycleInputOf`, but the
  five folds are those the verifier computed in `memory.bytecode` from the sent static columns.
* the static openings (`staticOpeningsStage`): the face claims of `memory.bytecode`
  (`b.1.opening`) and of `memory.image` (`v.opening`).

The claims before the tail (`ZicclsmCommittedTailInputHolds`) are those of the public mask-2
tail with the membership term `κ` left out: in committed `memory.bytecode` `κ` reads the halt
table of the static rows, and on the honest key its claim is the claimed halt, which stays
(`zicclsmCommittedInputHolds_iff`).

The error of the tail is the sum of the seven stage errors (`zicclsmCommittedTailStage_errBound`);
the static openings draw nothing and add no error. With no family it is the error of the
committed RV64I tail at the same image size (`zicclsmCommittedTailStage_errBound_eq_rv64i`).

## Main definitions

* `zicclsmImageInputOf`, `zicclsmValueViewOfImage`: the inputs of `memory.image` and
  `memory.value`.
* `zicclsmCommittedCycleRecordOf`, `zicclsmCommittedCycleInputOf`: the input of `reduce.cycles`.
* `ZicclsmCommittedTailInputHolds`: the claims before the tail.
* `zicclsmCommittedTailSpec`, `zicclsmCommittedTail`, `zicclsmCommittedTailStage`: the block and
  its stage.

## Main statements

* `zicclsmCommittedTail_eq_bind`: the block is the seven stage scripts bound in order.
* `zicclsmCommittedTailStage_errBound`: the error is the sum of the stage errors.
* `zicclsmCommittedTailStage_errBound_of_any_eq_false`,
  `zicclsmCommittedTailStage_errBound_eq_rv64i`: with no family, the closed form and the equality
  with the committed RV64I tail.
* `zicclsmCommittedTailStage_errBound_le`: with a family, the closed-form bound.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` runs `memory.read`
  (lines 42-54), `memory.image` for a committed program (lines 55-60), `memory.value` with the
  image output (lines 81-104) and `memory.bytecode` (lines 106-240).
* `crates/binary-jolt-verifier/src/verifier/openings.rs::open` (lines 156-198) opens the trace
  claim together with the static face claims of `request` (lines 271-284).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle} {admitted : Admitted} {view : TableView admitted O} {PortIn : Type}
  (adm : ZicclsmAdmitted) (hL : adm.layout = admitted.layout)

/-- The committed metadata of the instance on the layout of `admitted`. -/
local notation "cmZ" => ZicclsmAdmitted.committedMeta (ZicclsmAdmitted.onLayout adm admitted hL)

/-! ## The inputs of `memory.image` and `memory.value` -/

/-- **The point of `memory.image`**: the address point `a_ram` and the bit point `p` of the
output of `memory.read` with ports.
`crates/binary-jolt-verifier/src/stages/memory/image/verify.rs:76-90` -/
def zicclsmImageInputOf {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) : ImageInput cmZ :=
  ⟨y.openings.aRam, y.openings.p⟩

/-- **The input of `memory.value` with port writes**: the value claims of `memory.read`
(`valueInputOfRead`) beside `ι = RamInitialInput(a_ram, p) + v.claim`, with `v.claim` the image
value `RamInitialImage` that the prover sent in `memory.image`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284` -/
def zicclsmValueViewOfImage {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (v : ImageOutput cmZ) :
    ValueInput admitted × F128 :=
  (valueInputOfRead y.openings, inputMemoryAtMeta cmZ y.openings.aRam y.openings.p + v.claim)

/-! ## The input of `reduce.cycles` -/

/-- **The cycle record of `reduce.cycles` for a committed mask-2 program**, as
`zicclsmCycleRecordOf`, but the folds `h_e` are the folds `b.folds` that the verifier computed
from the prover-sent static columns, in the group order router, read, value, entry, next.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`
(lines 171-279; the sent folds at lines 185-188) -/
def zicclsmCommittedCycleRecordOf (x : ZicclsmTailInput view adm.occupancy PortIn)
    {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) {wa : ℕ}
    (z : ValuePortsOutput admitted wa)
    (b : ZicclsmCommittedOutput (adm.onLayout admitted hL)) : CycleRecord admitted where
  claims :=
    { addressClaim := b.zBc
      ramRaRead := y.openings.values.ramRa
      ramRaVal := z.native.values.ramRa
      variantBits := x.variantBits
      posRa0 := x.posRa0
      posRa1 := x.posRa1
      shouldBranch := x.shouldBranch
      inc := z.native.values.inc }
  x := Vector.ofFn x.x
  r₃ := Vector.ofFn x.r₃
  r₄ := Vector.ofFn y.openings.r₄
  r₅ := Vector.ofFn z.native.r₅
  aRam := Vector.ofFn y.openings.aRam
  aBc := Vector.ofFn b.aBc
  folds := #v[b.folds .router, b.folds .read, b.folds .value, b.folds .entry, b.folds .next]

variable (mirror : MirrorSet admitted.widths) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) {ports : ℕ}
  (endpointClaims : Endpoints counts (ZicclsmPortPoints admitted) G.Field → Fin ports →
    TensorClaim view)

/-- **The input of `reduce.cycles` for a committed mask-2 program**: the committed cycle record,
the added column claims of the tail input, and the family claims, the store increment claim of
the tail input then the port claims that the endpoint values of `memory.bytecode` give.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117) -/
def zicclsmCommittedCycleInputOf (x : ZicclsmTailInput view adm.occupancy PortIn)
    {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) {wa : ℕ}
    (z : ValuePortsOutput admitted wa)
    (b : ZicclsmCommittedOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field) :
    CycleInput view (zicclsmCycleShape adm.occupancy admitted mirror ports) :=
  ⟨zicclsmCommittedCycleRecordOf adm hL x y z b.1, x.added,
    zicclsmFamily x.delta (endpointClaims b.2)⟩

/-! ## The claims before the tail -/

variable (bitsOf : O.Data → BitTable admitted)
  (H : PortMemoryHooks O admitted.memoryView.logKRam admitted.memoryView.logT)
  (plan : ZicclsmPortPlan adm.occupancy H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    O.Data → Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)

variable (view)

/-- **The claims before the committed mask-2 tail**, about the committed data `d`. They are those
of the public mask-2 tail (`ZicclsmTailInputHolds`) with the membership term `κ` of
`memory.bytecode` left out, at the committed cycle input:

* the claims of `memory.read` with ports at `zicclsmReadInputOf x`;
* the terms of `memory.bytecode` that neither `memory.read` nor `memory.value` leaves, other than
  `κ`, at every output of those two stages;
* the bytecode mirror claim at `r₃`;
* the claimed halt under mask 2 (`FinalRowHalts`): the final row of the program is the halt that
  the statement's panic bit claims. The verifier tests it through `κ` on the static rows;
* with a family, the port claims of `memory.bytecode` that read no port value
  (`ZicclsmRouterPortClaims`), at every port point;
* the claims of `reduce.cycles` that no stage of the tail leaves (`ZicclsmTailRouterClaims`). -/
structure ZicclsmCommittedTailInputHolds (x : ZicclsmTailInput view adm.occupancy PortIn)
    (d : O.Data) : Prop where
  /-- The claims of `memory.read` with ports. -/
  read : (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).Pre (zicclsmReadInputOf x) d
  /-- The terms of `memory.bytecode` that `memory.read` and `memory.value` do not leave, other
  than `κ`. -/
  bytecode : ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) t,
    ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
    t ≠ .inl .kappa →
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t
  /-- The bytecode mirror claim at `r₃`. -/
  bytecodeMirror : BytecodeMirrorRestricted admitted x.r₃ (bitsOf d)
  /-- The final row is the claimed halt under mask 2. -/
  halts : Constraints.Run.FinalRowHalts zicclsmConfiguration
    (adm.onLayout admitted hL).widths (adm.onLayout admitted hL).pub
    adm.statement.panic
  /-- With a family, the port claims of `memory.bytecode` that read no port value, at every
  port point. -/
  ports : adm.occupancy.any = true →
    ∀ q, ZicclsmRouterPortClaims pubOf G table x.ports q d
  /-- The claims of `reduce.cycles` that no stage of the tail leaves. -/
  cycles : ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) b,
    ZicclsmTailRouterClaims view
      (zicclsmCommittedCycleInputOf adm hL mirror G endpointClaims x y z b) x.delta d

/-! ## The block -/

variable (staticOf : O.Data → StaticTable (adm.onLayout admitted hL).committedMeta.shape)
  (traceOracle : TraceOracle view)  (staticOracle : StaticFaceOracle staticOf)

/-- The cycle shape of the tail. -/
local notation "shapeZ" => zicclsmCycleShape adm.occupancy admitted mirror ports

/-- The public data of the port members, with the port values of the memory stages. -/
local notation "pubZ" => zicclsmPortPublics (hasStore := adm.occupancy.hasStore) plan pubOf

/-- The committed mask-2 `memory.bytecode` of the tail, with tables at the port points of its
port input. -/
local notation "bytecodeZ" =>
  memoryBytecodeZicclsmCommittedStage (adm.onLayout admitted hL) bitsOf staticOf G
    ZicclsmPortInput.points pubZ table

variable (ports) in
/-- **The messages and challenges of the committed mask-2 tail**: those of `memory.read` with
ports, `memory.image`, `memory.value` with port writes, committed mask-2 `memory.bytecode`,
`reduce.cycles`, `open.columns` and the static openings, in order, and the output line. -/
abbrev zicclsmCommittedTailSpec : OracleProtocolSpec :=
  (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).spec.append fun _ =>
    (memoryImageBase (adm.onLayout admitted hL).committedMeta staticOf).spec.append fun _ =>
      (memoryValuePortsStageAt admitted bitsOf H id).spec.append fun _ =>
        (bytecodeZ).spec.append fun _ =>
          (cycleReductionStage view shapeZ).spec.append fun _ =>
            (columnOpeningStage view shapeZ traceOracle).spec.append fun _ =>
              (staticOpeningsStage staticOracle).specThenOutput


/-- **The `RV64I_Zicclsm` tail of a committed program**: `memory.read` with ports,
`memory.image`, `memory.value` with port writes, committed mask-2 `memory.bytecode`,
`reduce.cycles`, `open.columns` and the static openings, each on the input built from the tail
input and the earlier outputs. -/
def zicclsmCommittedTail : Choreo.OracleScript (ZicclsmTailInput view adm.occupancy PortIn) O
    Unit O (zicclsmCommittedTailSpec view adm hL mirror G ports bitsOf H plan pubOf table staticOf
      traceOracle staticOracle) Unit Unit :=
  protocol
    input x
    run y ← fun _ =>
      (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script (zicclsmReadInputOf x)
    run v ← fun _ => memoryImage cmZ staticOf (zicclsmImageInputOf adm hL y)
    run z ← fun _ => (memoryValuePortsStageAt admitted bitsOf H id).script
      (zicclsmValueViewOfImage adm hL y v)
    run b ← fun _ => (bytecodeZ).script
      (zicclsmBytecodeInputOf adm hL x y z, zicclsmPortInputOf x.ports y z)
    run c ← fun _ => (cycleReductionStage view shapeZ).script
      (zicclsmCommittedCycleInputOf adm hL mirror G endpointClaims x y z b)
    run _ ← fun _ => (columnOpeningStage view shapeZ traceOracle).script c
    run u, oracles o ← fun _ => (staticOpeningsStage staticOracle).script (b.1.opening, v.opening)
    output u, oracles o

/-- **The committed mask-2 tail as a stage**, from the claims before the tail
(`ZicclsmCommittedTailInputHolds`) to nothing pending. Each challenge is charged by the stage
that draws it, and the error bound is the sum of the stage bounds. -/
def zicclsmCommittedTailStage : Stage O (ZicclsmTailInput view adm.occupancy PortIn) Unit where
  spec := zicclsmCommittedTailSpec view adm hL mirror G ports bitsOf H plan pubOf table staticOf
    traceOracle staticOracle
  script := zicclsmCommittedTail view adm hL mirror G endpointClaims bitsOf H plan pubOf table
    staticOf traceOracle staticOracle
  Pre x d := ZicclsmCommittedTailInputHolds view adm hL mirror G endpointClaims bitsOf H pubOf
    table x d
  Post _ _ := True
  err := (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).errThen <|
    (memoryImageBase cmZ staticOf).errThen <|
      (memoryValuePortsStageAt admitted bitsOf H id).errThen <|
        (bytecodeZ).errThen <|
          (cycleReductionStage view shapeZ).errThen <|
            (columnOpeningStage view shapeZ traceOracle).errThen
              (staticOpeningsStage staticOracle).errThenOutput
  errBound := (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).errBound +
    (memoryImageBase cmZ staticOf).errBound +
    (memoryValuePortsStageAt admitted bitsOf H id).errBound + (bytecodeZ).errBound +
    (cycleReductionStage view shapeZ).errBound +
    (columnOpeningStage view shapeZ traceOracle).errBound +
    (staticOpeningsStage staticOracle).errBound

/-- **The block is seven `run` lines and the output line**, by definition. -/
theorem zicclsmCommittedTail_eq_bind (x : ZicclsmTailInput view adm.occupancy PortIn) :
    zicclsmCommittedTail view adm hL mirror G endpointClaims bitsOf H plan pubOf table staticOf
        traceOracle staticOracle x =
      ((memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script
        (zicclsmReadInputOf x)).bind fun y =>
        (memoryImage cmZ staticOf (zicclsmImageInputOf adm hL y)).bind fun v =>
          ((memoryValuePortsStageAt admitted bitsOf H id).script
            (zicclsmValueViewOfImage adm hL y v)).bind fun z =>
            ((bytecodeZ).script (zicclsmBytecodeInputOf adm hL x y z,
              zicclsmPortInputOf x.ports y z)).bind fun b =>
              ((cycleReductionStage view shapeZ).script
                (zicclsmCommittedCycleInputOf adm hL mirror G endpointClaims x y z b)).bind
                fun c => ((columnOpeningStage view shapeZ traceOracle).script c).bind fun _ =>
                  ((staticOpeningsStage staticOracle).script (b.1.opening, v.opening)).bind
                    fun u => outputLine u :=
  rfl

/-! ## The error -/

/-- **The error of the committed mask-2 tail** is the sum of the stage errors:
`(4a + 3t + 1 + [store]) / |F|` for `memory.read` with ports, `(2m + 2) / |F|` for
`memory.image`, `(4t + 2) / |F|` for `memory.value` with port writes, the error of committed
mask-2 `memory.bytecode`, `(2 + t D) / |F|` for `reduce.cycles` and, for `open.columns`,
`(2 + 2 n) / |F|` when the family defers and `(s + 1) / |F|` otherwise, with `a = log K_ram`,
`m` the log of the number of image words, `t = log T`, the cycle degree `D`, the `n` rounds of
the deferred opening and `s = log P_T`. The static openings add nothing. -/
theorem zicclsmCommittedTailStage_errBound :
    (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
        staticOf traceOracle staticOracle).errBound =
      (4 * admitted.logKRam + 3 * admitted.logT + 1 + adm.occupancy.hasStore.toNat : ℝ≥0∞) /
          Fintype.card F128 +
        (2 * adm.statement.program.logImageWords + 2 : ℝ≥0∞) / Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 + (bytecodeZ).errBound +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        if familyDeferred view shapeZ then
          (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
        else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  rw [show (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      staticOf traceOracle staticOracle).errBound = _ + _ + _ + _ + _ + _ + _ from rfl,
    memoryReadPortsStage_errBound, memoryImageBase_errBound, memoryValuePortsStageAt_errBound,
    cycleReductionStage_errBound, columnOpeningStage_errBound, staticOpeningsStage_errBound,
    add_zero]
  rfl

/-- **With no family the error is that of the committed RV64I tail** on the same table, shape,
trace oracle and image size, for any static table `staticOf₀` and static oracle `staticOracle₀`
of the RV64I tail: the store family is absent, so `memory.read` charges `(4a + 3t + 1) / |F|`,
`memory.image` charges `(2m + 2) / |F|` at the same `m`, and committed mask-2 `memory.bytecode`
is the plain stage, with the error `(2b + 3) / |F|` of committed RV64I `memory.bytecode`. -/
theorem zicclsmCommittedTailStage_errBound_eq_rv64i (h : adm.occupancy.any = false)
    (staticOf₀ : O.Data → StaticTable admitted.committedMeta.shape)
    (staticOracle₀ : StaticFaceOracle staticOf₀)
    (hm : admitted.program.logImageWords = adm.statement.program.logImageWords) :
    (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
        staticOf traceOracle staticOracle).errBound =
      (rv64iCommittedTailStage admitted view shapeZ bitsOf staticOf₀ traceOracle
        staticOracle₀).errBound := by
  have hs : adm.occupancy.hasStore = false := by
    rw [(adm.occupancy.any_eq_false_iff).mp h]
    rfl
  rw [zicclsmCommittedTailStage_errBound, rv64iCommittedTailStage_errBound,
    (congrArg Stage.errBound (memoryBytecodeZicclsmCommittedStage_of_any_eq_false
      (adm.onLayout admitted hL) bitsOf staticOf G ZicclsmPortInput.points pubZ table h)).trans
      (memoryBytecodeZicclsmCommittedPlainStage_errBound (adm.onLayout admitted hL) bitsOf
        staticOf (ZicclsmPortPoints admitted) G.Field), hs, hm, ENNReal.div_add_div_same,
    ENNReal.div_add_div_same]
  simp only [Bool.toNat_false, Nat.cast_zero, add_zero]
  refine congrArg (fun t => t / (Fintype.card F128 : ℝ≥0∞) + _ + _ + _) ?_
  ring

/-- **The closed form with no family**: `(4a + 3t + 1)/|F| + (2m + 2)/|F| + (4t + 2)/|F| +
(2b + 3)/|F| + (2 + t D)/|F| + (s + 1)/|F|`, with `b = log K_bc` and `s = log P_T`. -/
theorem zicclsmCommittedTailStage_errBound_of_any_eq_false (h : adm.occupancy.any = false) :
    (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
        staticOf traceOracle staticOracle).errBound =
      (4 * admitted.logKRam + 3 * admitted.logT + 1 : ℝ≥0∞) / Fintype.card F128 +
        (2 * adm.statement.program.logImageWords + 2 : ℝ≥0∞) / Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        (2 * admitted.logKBytecode + 3 : ℝ≥0∞) / Fintype.card F128 +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  have hs : adm.occupancy.hasStore = false := by
    rw [(adm.occupancy.any_eq_false_iff).mp h]
    rfl
  rw [zicclsmCommittedTailStage_errBound,
    (congrArg Stage.errBound (memoryBytecodeZicclsmCommittedStage_of_any_eq_false
      (adm.onLayout admitted hL) bitsOf staticOf G ZicclsmPortInput.points pubZ table h)).trans
      (memoryBytecodeZicclsmCommittedPlainStage_errBound (adm.onLayout admitted hL) bitsOf
        staticOf (ZicclsmPortPoints admitted) G.Field), hs,
    familyDeferred_zicclsmCycleShape_of_any_eq_false view adm mirror h]
  simp only [Bool.toNat_false, Nat.cast_zero, add_zero, Bool.false_eq_true, ↓reduceIte]
  rfl

/-- **The closed-form bound with a family**, for families of at most `d` cycle chunks and at most
`e` base chunks (the degree bounds `Geometry.degreeBounds`): with `M` the largest record
dimension, committed mask-2 `memory.bytecode` charges at most
`(M + 4 + 2 max(b, M + 1) + M (d + e)) / |F|`, and the other stages as in
`zicclsmCommittedTailStage_errBound`. -/
theorem zicclsmCommittedTailStage_errBound_le (h : adm.occupancy.any = true) {d e : ℕ}
    (hd : ∀ s, (G.shape s).d ≤ d) (he : ∀ s, (G.shape s).rest + 1 ≤ e) :
    (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
        staticOf traceOracle staticOracle).errBound ≤
      (4 * admitted.logKRam + 3 * admitted.logT + 1 + adm.occupancy.hasStore.toNat : ℝ≥0∞) /
          Fintype.card F128 +
        (2 * adm.statement.program.logImageWords + 2 : ℝ≥0∞) / Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        ((adm.occupancy.M + 4 + 2 * max admitted.logKBytecode (adm.occupancy.M + 1) +
          adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        if view.grows then
          (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
        else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  have deferred : familyDeferred view shapeZ = view.grows := by
    simp only [familyDeferred, zicclsmCycleShape, h, Bool.cond_true, Option.isSome_some,
      Bool.true_and]
  have bytecode := memoryBytecodeZicclsmCommittedHostedStage_errBound_le
    (adm.onLayout admitted hL) bitsOf staticOf G ZicclsmPortInput.points pubZ table hd he
  rw [zicclsmCommittedTailStage_errBound, deferred]
  exact add_le_add (add_le_add (add_le_add le_rfl ((congrArg Stage.errBound
    (memoryBytecodeZicclsmCommittedStage_of_any (adm.onLayout admitted hL) bitsOf staticOf
      G ZicclsmPortInput.points pubZ table h)).trans_le bytecode)) le_rfl) le_rfl

end BinaryJoltQed.Piop.Stages
