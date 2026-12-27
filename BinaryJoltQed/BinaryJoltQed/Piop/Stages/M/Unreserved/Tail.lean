import BinaryJoltQed.Piop.Stages.M.Tail.TailCert
import BinaryJoltQed.Piop.Stages.M.Unreserved.Middle
import BinaryJoltQed.Piop.Stages.Router.TailSeam

/-!
# The tail when RV64IM reserves no M record

With no reserved M rank the verifier runs five stages after `router.cycles`: `memory.read` and
`memory.value` on the configured rows, `memory.bytecode` with the `Advice` coefficient and a zero
`Advice` claim (`configuredBytecodeEmpty`), `reduce.cycles` with no M column claim, and
`open.columns`. There is no record reduction and no auxiliary opening
(`M/Unreserved/Path.lean`, steps 7 to 9). The block is the RV64I tail (`Stages/Tail.lean`) with
the memory stages on `NativeConfiguration.pub` and the configured `memory.bytecode`, whose folds
`h_e` carry the `Advice` coefficient in the router fold. The block is (`M.unreservedTail`):

```
protocol
  input x
  run y ← fun _ => (memoryReadStage admitted bitsOf native.pub).script (readInputOf x)
  run z ← fun _ => (memoryValueStage admitted bitsOf native.pub).script
    (valueInputOfRead y.openings)
  run b ← fun _ => (configuredBytecodeEmpty native bitsOf).script (bytecodeInputOf x y z)
  run c ← fun _ => (cycleReductionStage view shape).script
    (unreservedCycleInputOf native x y z b)
  run u, oracles o ← fun _ => (columnOpeningStage view shape oracle).script c
  output u, oracles o
```

* `memory.read` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-54`): as on
  plain RV64I, the verifier draws `τ`, `γ`, `γ_p` and `β`, runs `a + t` rounds of degree three to
  `(a_ram, r₄)` and receives the seven register and RAM values, read on the configured rows.
* `memory.value` (`stream.rs:81`): it draws `(γ_v, γ_f)` and `β`, runs `t` rounds of degree four
  to `r₅` and receives `rdWa`, `store`, `inc` and `ramRa` at `r₅`.
* `memory.bytecode` (`stream.rs:106-110`): the verifier runs the halt check on the configured
  rows, draws one coefficient per native term and one for the `Advice` term, runs `b` rounds of
  degree two to `a_bc` and receives `z_bc`. The `Advice` claim is zero, so the stage tests that
  no fetched row is an `ADVICE` row at `r₃` (`AdviceVanishes`).
* `reduce.cycles` (`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109`): it draws the
  member coefficients and `β`, runs `t` rounds of degree `D` to `r₆` and receives one value per
  trace column, with the folds of the configured `memory.bytecode` in the bytecode member.
* `open.columns` (`openings.rs:127-133`): it halves the columns down to one packed row and checks
  the partials against the oracle of the packed trace rows.

## Main definitions

* `M.unreservedTailInputOf`: the tail input from the output of `router.cycles` with no M record.
* `M.unreservedCycleRecordOf`, `M.unreservedCycleInputOf`: the input of `reduce.cycles` from the
  configured `memory.bytecode` output.
* `M.UnreservedTailHolds`: the claims before the tail.
* `M.unreservedTail`, `M.unreservedTailStage`: the block of five stages, and the block as a stage.

## Main statements

* `M.unreservedTail_eq_bind`: the block is the five stage scripts bound in order.
* `M.configuredBytecodeEmpty_keeps`: `memory.bytecode` outputs the configured input it was given.
* `M.unreservedRouterCycleClaims_transport`, `M.unreservedCycleInputClaims_iff`: the claims of
  `reduce.cycles` that the earlier stages leave.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:42-54` runs `memory.read`, and lines
  185-200 build the hosted senders of `memory.bytecode`, all empty here.
* `crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` runs `reduce.cycles` and lines
  119-125 `open.columns`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

namespace M

variable {admitted : Admitted} {O : OracleBundle} (native : NativeConfiguration admitted)
  {view : TableView admitted O} {shape : CycleBatchShape admitted}

/-! ## The inputs of the stages -/

/-- **The tail input from the output `y` of `router.cycles` with no M record**: the slot point,
the cycle point and the sent cells, as `tailInputOf` reads the RV64I cells. The Variant words
`D_0` to `D_7` are `Rs1`, `Rs2`, `RdPre`, `Imm`, `FallThroughPC`, `PCPlusImm`, `PC`, `NextPC`
(`Tables.variantWord`). The fields `rs1Ra` to `store` of the fetched claims are zero: the tail
fills them from `memory.read` and `memory.value`. There is no added column claim and no tensor
claim.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:192-203` -/
def unreservedTailInputOf (mirror : MirrorSet admitted.widths)
    (y : CycleRoutersOutput admitted.logT rv64imCycleConfig.Cell) :
    TailInput view (plainRv64iShape mirror) where
  x := y.input.x
  r₃ := y.r₃
  rs1Value := y.values (.inl (.word 0))
  rs2Value := y.values (.inl (.word 1))
  rdPreValue := y.values (.inl (.word 2))
  ramReadValue := y.values (.inl .ramRead)
  fetched :=
    { imm := y.values (.inl (.word 3))
      fallThroughPC := y.values (.inl (.word 4))
      pcPlusImm := y.values (.inl (.word 5))
      pc := y.values (.inl (.word 6))
      nextPC := y.values (.inl (.word 7))
      variant := y.values (.inl .variant)
      shiftKind := y.values (.inl .shiftKind)
      accessKind := y.values (.inl .accessKind)
      keyKind := y.values (.inl .keyKind)
      branch := y.values (.inl .branch)
      rs1Ra := 0
      rs2Ra := 0
      rdWaRead := 0
      rdWaWrite := 0
      store := 0 }
  variantBits := y.values (.inl .variantBits)
  posRa0 := y.values (.inl (.pos 0))
  posRa1 := y.values (.inl (.pos 1))
  shouldBranch := y.values (.inl .shouldBranch)
  added := Fin.elim0
  family := Fin.elim0

/-- **The cycle record of `reduce.cycles` with no M record**, as `cycleRecordOf` for RV64I, with
the address claim, the address point and the folds of the configured `memory.bytecode` output
`b`: the folds `h_e` carry the `Advice` coefficient in the router fold (`configuredFold`).
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109`, with the bytecode cells of
`memory.bytecode` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-114`) -/
def unreservedCycleRecordOf (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (b : ConfiguredBytecodeOutput admitted Unit) :
    CycleRecord admitted where
  claims :=
    { addressClaim := b.zBc
      ramRaRead := y.openings.values.ramRa
      ramRaVal := z.values.ramRa
      variantBits := x.variantBits
      posRa0 := x.posRa0
      posRa1 := x.posRa1
      shouldBranch := x.shouldBranch
      inc := z.values.inc }
  x := Vector.ofFn x.x
  r₃ := Vector.ofFn x.r₃
  r₄ := Vector.ofFn y.openings.r₄
  r₅ := Vector.ofFn z.r₅
  aRam := Vector.ofFn y.openings.aRam
  aBc := Vector.ofFn b.aBc
  folds := Vector.ofFn fun i : Fin 5 =>
    configuredFold native (rv64imAdvice native) b.input b.γ b.aBc
      (#v[.router, .read, .value, .entry, .next] : Vector BytecodeGroup 5)[i]

/-- **The input of `reduce.cycles` with no M record**: the cycle record, and the added column
claims and tensor claims of the tail input.
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109`; no integer column claim is added
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-99`) -/
def unreservedCycleInputOf (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (b : ConfiguredBytecodeOutput admitted Unit) :
    CycleInput view shape :=
  ⟨unreservedCycleRecordOf native x y z b, x.added, x.family⟩

/-- The configured input of `memory.bytecode` with a zero `Advice` claim.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-114`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:226-231` -/
abbrev unreservedBytecodeInputOf (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) : ConfiguredBytecodeInput admitted Unit :=
  ⟨bytecodeInputOf x y z, fun _ => 0⟩

/-! ## The claims before the tail -/

variable (view shape) (bitsOf : O.Data → BitTable admitted)

/-- **The claims before the tail with no M record**, about the committed data `d`, read as the
bit table `bitsOf d` by the memory stages and as the table `view` by the cycle stages. They are
the claims of `TailInputHolds` with these changes:

* the claims of `memory.read` are read on the configured rows;
* the terms of `memory.bytecode` that no stage of the tail leaves are read on the configured
  rows and include the `Advice` term, whose claimed value is zero: its true value
  `∑_k [row k is ADVICE] R_router[k]` vanishes (`AdviceVanishes`);
* the claimed halt is read on the configured rows.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-54`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` -/
structure UnreservedTailHolds (x : TailInput view shape) (d : O.Data) : Prop where
  /-- The claims of `memory.read` on the configured rows: the register and RAM values, the
  protected cycle claim and the output residuals. -/
  read : InputHolds (readInputOf x) (bitsOf d) native.pub
  /-- The RAM mirror claim of `memory.read` at `r₃`. -/
  ramMirror : RamMirrorRestricted admitted (readInputOf x).r₃ (bitsOf d)
  /-- The terms of `memory.bytecode` that `memory.read` and `memory.value` do not leave. -/
  bytecode : ∀ y z s, configuredGroup s ≠ some .read → configuredGroup s ≠ some .value →
    configuredClaimedValue native (unreservedBytecodeInputOf x y z) s =
      configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y z)
        (bitsOf d) s
  /-- The bytecode mirror claim at `r₃`. -/
  bytecodeMirror : BytecodeMirrorRestricted admitted x.r₃ (bitsOf d)
  /-- The final row of the configured rows is the claimed halt. -/
  halts : ConfiguredFinalRowHalts native
  /-- The claims of `reduce.cycles` that no stage of the tail leaves. -/
  cycles : ∀ y z b, RouterCycleClaims view shape (unreservedCycleInputOf native x y z b) d

/-! ## The block -/

variable (oracle : TraceOracle view)

/-- **The messages and challenges of the tail with no M record**: those of the five stages, in
order, and the output line.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
abbrev unreservedTailSpec : OracleProtocolSpec :=
  (memoryReadStage admitted bitsOf native.pub).spec.append fun _ =>
    (memoryValueStage admitted bitsOf native.pub).spec.append fun _ =>
      (configuredBytecodeEmpty native bitsOf).spec.append fun _ =>
        (cycleReductionStage view shape).spec.append fun _ =>
          (columnOpeningStage view shape oracle).specThenOutput

/-- **The tail with no M record**: `memory.read` and `memory.value` on the configured rows, the
configured `memory.bytecode` with a zero `Advice` claim, `reduce.cycles` and `open.columns`, each
on the input built from the tail input and the earlier outputs.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
def unreservedTail : Choreo.OracleScript (TailInput view shape) O Unit O
    (unreservedTailSpec native view shape bitsOf oracle) Unit Unit :=
  protocol
    input x
    run y ← fun _ => (memoryReadStage admitted bitsOf native.pub).script (readInputOf x)
    run z ← fun _ => (memoryValueStage admitted bitsOf native.pub).script
      (valueInputOfRead y.openings)
    run b ← fun _ => (configuredBytecodeEmpty native bitsOf).script (bytecodeInputOf x y z)
    run c ← fun _ => (cycleReductionStage view shape).script
      (unreservedCycleInputOf native x y z b)
    run u, oracles o ← fun _ => (columnOpeningStage view shape oracle).script c
    output u, oracles o

/-- **The block is five `run` lines and the output line**, by definition.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
theorem unreservedTail_eq_bind (x : TailInput view shape) :
    unreservedTail native view shape bitsOf oracle x =
      ((memoryReadStage admitted bitsOf native.pub).script (readInputOf x)).bind fun y =>
        ((memoryValueStage admitted bitsOf native.pub).script
          (valueInputOfRead y.openings)).bind fun z =>
          ((configuredBytecodeEmpty native bitsOf).script (bytecodeInputOf x y z)).bind fun b =>
            ((cycleReductionStage view shape).script
              (unreservedCycleInputOf native x y z b)).bind fun c =>
              ((columnOpeningStage view shape oracle).script c).bind fun u => outputLine u :=
  rfl

/-- **The tail with no M record as a stage**, from the claims before the tail
(`UnreservedTailHolds`) to nothing pending. Each challenge is charged by the stage that draws it,
and the error bound is the sum of the five stage bounds.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
def unreservedTailStage : Stage O (TailInput view shape) Unit where
  spec := unreservedTailSpec native view shape bitsOf oracle
  script := unreservedTail native view shape bitsOf oracle
  Pre x d := UnreservedTailHolds native view shape bitsOf x d
  Post _ _ := True
  err := (memoryReadStage admitted bitsOf native.pub).errThen <|
    (memoryValueStage admitted bitsOf native.pub).errThen <|
      (configuredBytecodeEmpty native bitsOf).errThen <|
        (cycleReductionStage view shape).errThen
          (columnOpeningStage view shape oracle).errThenOutput
  errBound := (memoryReadStage admitted bitsOf native.pub).errBound +
    (memoryValueStage admitted bitsOf native.pub).errBound +
    (configuredBytecodeEmpty native bitsOf).errBound +
    (cycleReductionStage view shape).errBound + (columnOpeningStage view shape oracle).errBound

/-! ## The claims that the stages pass on -/

/-- **`memory.bytecode` with no M record passes on its configured input**: on every transcript
the output record `b.input` is the input it was given with a zero `Advice` claim. The halt check
embeds the input, the draw passes it on, and the batch builds the output from it.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-114` -/
theorem configuredBytecodeEmpty_keeps :
    (configuredBytecodeEmpty native bitsOf).Keeps
      (fun x => (⟨x, fun _ => 0⟩ : ConfiguredBytecodeInput admitted Unit)) fun b => b.input :=
  Stage.Keeps.seq (g₁ := id) (fun _ _ _ => rfl) (Stage.Keeps.seq (drawStage_keeps id)
    (Batch.stageWithSide_keeps _ _
      (f := fun w : WithValue (ConfiguredBytecodeInput admitted Unit)
        (BytecodeTerm ⊕ Unit → F128) => w.claims)
      (g := fun b : ConfiguredBytecodeOutput admitted Unit => b.input)
      fun _ _ _ _ _ => rfl) fun _ => rfl) fun _ => rfl

variable {view shape}

/-- **The router claims of `reduce.cycles` do not depend on the memory stages**: they read the
slot point, `r₃`, the router claims, the added column and tensor claims of the tail input, and
the untested mirror identities, which read only `x_s` and `r₃` (`untestedMirror_transport`).
No Rust counterpart: a framing fact of the proof. -/
theorem unreservedRouterCycleClaims_transport {x : TailInput view shape} {d : O.Data}
    {y y' : ReadStageOutput admitted} {z z' : ValueOutput admitted}
    {b b' : ConfiguredBytecodeOutput admitted Unit}
    (h : RouterCycleClaims view shape (unreservedCycleInputOf native x y z b) d) :
    RouterCycleClaims view shape (unreservedCycleInputOf native x y' z' b') d := by
  have px (y z b) : (unreservedCycleInputOf native x y z b).base.x = Vector.ofFn x.x := rfl
  have pr (y z b) : (unreservedCycleInputOf native x y z b).base.r₃ = Vector.ofFn x.r₃ := rfl
  have cv (y z b) :
      (unreservedCycleInputOf native x y z b).base.claims.variantBits = x.variantBits := rfl
  have c₀ (y z b) : (unreservedCycleInputOf native x y z b).base.claims.posRa0 = x.posRa0 := rfl
  have c₁ (y z b) : (unreservedCycleInputOf native x y z b).base.claims.posRa1 = x.posRa1 := rfl
  have cs (y z b) :
      (unreservedCycleInputOf native x y z b).base.claims.shouldBranch = x.shouldBranch := rfl
  have ca (y z b) : (unreservedCycleInputOf native x y z b).added = x.added := rfl
  have cf (y z b) : (unreservedCycleInputOf native x y z b).family = x.family := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun k h₁ h₂ => untestedMirror_transport _ _ d k
    ((px y z b).trans (px y' z' b').symm) ((pr y z b).trans (pr y' z' b').symm) h₁ h₂
    (h.mirror k h₁ h₂)⟩
  · simpa only [px, pr, cv] using h.variantBits
  · simpa only [px, pr, c₀] using h.pos₀
  · simpa only [px, pr, c₁] using h.pos₁
  · simpa only [pr, cs] using h.shouldBranch
  · simpa only [pr, ca] using h.added
  · simpa only [cf] using h.family

/-- A sum over the five groups.
No Rust counterpart: a sum over the five bytecode groups. -/
private theorem group_sum {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

/-- **The address sum of `reduce.cycles` is the configured true address claim**, when the output
of `memory.bytecode` keeps its input and `Bits₀` is the bit table `bits` read as field elements,
as `bytecodeAddressSum_mCycleInputOf` with a record reduction.
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` -/
theorem bytecodeAddressSum_unreservedCycleInputOf {x : TailInput view shape}
    {y : ReadStageOutput admitted} {z : ValueOutput admitted}
    {b : ConfiguredBytecodeOutput admitted Unit} {d : O.Data} {bits : BitTable admitted}
    (hbits : tableBits view d = fieldTable bits)
    (keep : b.input = unreservedBytecodeInputOf x y z) :
    bytecodeAddressSum view shape (unreservedCycleInputOf native x y z b) d =
      configuredTrueAddressClaim native (rv64imAdvice native) b.input b.γ b.aBc bits := by
  obtain ⟨input, γ, aBc, zBc⟩ := b
  dsimp only at keep
  subst keep
  have weight (j) : bytecodeWeight
      (unreservedCycleInputOf native x y z ⟨unreservedBytecodeInputOf x y z, γ, aBc, zBc⟩) j =
      ∑ e, configuredFold native (rv64imAdvice native) (unreservedBytecodeInputOf x y z)
        γ aBc e * Tables.bytecodeCycleWeight x.r₃ y.openings.r₄ z.r₅ e j := by
    rw [group_sum]
    simp only [bytecodeWeight, unreservedCycleInputOf, unreservedCycleRecordOf, pointOf_ofFn,
      Tables.bytecodeCycleWeight]
    rfl
  rw [bytecodeAddressSum, hbits, show pointOf (unreservedCycleInputOf native x y z
    ⟨unreservedBytecodeInputOf x y z, γ, aBc, zBc⟩).base.aBc = aBc from pointOf_ofFn _]
  simp only [weight, configuredTrueAddressClaim, BytecodeView.trueAddressClaim, configuredFold,
    BytecodeView.readTable, Tables.bytecodeWeighted, mleAt, Finset.sum_mul, Finset.mul_sum,
    mul_assoc]
  symm
  refine Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans ?_)
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

variable (view shape) in
/-- **The input claims of `reduce.cycles` with no M record, sorted by the stage that leaves
each**: the router claims (`RouterCycleClaims`, the tensor claims among them), the address claim
and bytecode mirror claim of `memory.bytecode`, `RamRa` at `(a_ram, r₄)` and the RAM mirror claim
of `memory.read`, and `RamRa`, `Inc` at `r₅` of `memory.value`, as `CycleClaimsOfMemory` for
RV64I with the memory stages on the configured rows.
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` -/
structure UnreservedCycleClaims (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (b : ConfiguredBytecodeOutput admitted Unit) (d : O.Data)
    (bits : BitTable admitted) : Prop where
  /-- The router claims, the added column and tensor claims and the untested mirror identities. -/
  router : RouterCycleClaims view shape (unreservedCycleInputOf native x y z b) d
  /-- The address claim of `memory.bytecode`. -/
  address : ConfiguredBytecodePost native (rv64imAdvice native) b bits
  /-- The bytecode mirror claim at `r₃` and `a_bc`. -/
  bytecodeMirror : BytecodeMirrorPending admitted x.r₃ b.aBc bits
  /-- `RamRa(a_ram, r₄)`, from `memory.read`. -/
  ramRaRead : y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
    (Tables.ramRa admitted.widths (fieldTable bits))
  /-- The RAM mirror claim at `r₃` and `a_ram`, from `memory.read`. -/
  ramMirror : RamMirrorPending admitted x.r₃ y.openings.aRam bits
  /-- `RamRa(a_ram, r₅)`, from `memory.value`. -/
  ramRaVal : z.values.ramRa =
    (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).ramRa
  /-- `Inc(p, r₅)`, from `memory.value`. -/
  inc : z.values.inc = (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).inc

/-- **The input claims of `reduce.cycles` with no M record are the claims that the earlier stages
leave**, in both directions, when `memory.bytecode` keeps its input and the two readings of the
committed data agree, as `cycleInputClaims_iff` for RV64I.
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` -/
theorem unreservedCycleInputClaims_iff {x : TailInput view shape} {y : ReadStageOutput admitted}
    {z : ValueOutput admitted} {b : ConfiguredBytecodeOutput admitted Unit} {d : O.Data}
    {bits : BitTable admitted} (agrees : tableBits view d = fieldTable bits)
    (keep : b.input = unreservedBytecodeInputOf x y z) :
    CycleInputClaims view shape (unreservedCycleInputOf native x y z b) d ↔
      UnreservedCycleClaims native view shape x y z b d bits := by
  have pa : pointOf (unreservedCycleInputOf native x y z b).base.aRam = y.openings.aRam :=
    pointOf_ofFn _
  have pr₄ : pointOf (unreservedCycleInputOf native x y z b).base.r₄ = y.openings.r₄ :=
    pointOf_ofFn _
  have pr₅ : pointOf (unreservedCycleInputOf native x y z b).base.r₅ = z.r₅ := pointOf_ofFn _
  have px : pointOf (unreservedCycleInputOf native x y z b).base.x = x.x := pointOf_ofFn _
  have ramRead : tableAt (pointOf (unreservedCycleInputOf native x y z b).base.aRam)
      (pointOf (unreservedCycleInputOf native x y z b).base.r₄)
        (Tables.ramRa admitted.widths (tableBits view d)) =
      twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable bits)) := by
    rw [pa, pr₄, agrees]; rfl
  have ramVal : tableAt (pointOf (unreservedCycleInputOf native x y z b).base.aRam)
      (pointOf (unreservedCycleInputOf native x y z b).base.r₅)
        (Tables.ramRa admitted.widths (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).ramRa := by
    rw [pa, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have inc : tableAt (slice (pointOf (unreservedCycleInputOf native x y z b).base.x) 0 6)
      (pointOf (unreservedCycleInputOf native x y z b).base.r₅)
        (Tables.incTable (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).inc := by
    rw [px, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have address : (unreservedCycleInputOf native x y z b).base.claims.addressClaim =
      bytecodeAddressSum view shape (unreservedCycleInputOf native x y z b) d ↔
        ConfiguredBytecodePost native (rv64imAdvice native) b bits := by
    rw [bytecodeAddressSum_unreservedCycleInputOf native agrees keep]
    exact Iff.rfl
  have ram := ramMirror_iff_pending view shape (unreservedCycleInputOf native x y z b) d bits
    agrees
  rw [show pointOf (unreservedCycleInputOf native x y z b).base.r₃ = x.r₃ from pointOf_ofFn _,
    pa] at ram
  have bc := bytecodeMirror_iff_pending view shape (unreservedCycleInputOf native x y z b) d bits
    agrees
  rw [show pointOf (unreservedCycleInputOf native x y z b).base.r₃ = x.r₃ from pointOf_ofFn _,
    show pointOf (unreservedCycleInputOf native x y z b).base.aBc = b.aBc from pointOf_ofFn _]
    at bc
  constructor
  · intro h
    exact ⟨⟨h.variantBits, h.pos₀, h.pos₁, h.shouldBranch, h.added, h.family,
      fun k _ _ => h.mirror k⟩, address.mp h.address, bc.mp fun k _ => h.mirror k,
      h.ramRaRead.trans ramRead, ram.mp fun k _ => h.mirror k, h.ramRaVal.trans ramVal,
      h.inc.trans inc⟩
  · intro h
    refine ⟨address.mpr h.address, h.ramRaRead.trans ramRead.symm, h.ramRaVal.trans ramVal.symm,
      h.router.variantBits, h.router.pos₀, h.router.pos₁, h.router.shouldBranch,
      h.inc.trans inc.symm, h.router.added, h.router.family, fun k => ?_⟩
    by_cases hr : mirrorIndex shape.mirror k ∈ ramMirrorChunks admitted
    · exact ram.mpr h.ramMirror k hr
    by_cases hb : mirrorIndex shape.mirror k ∈ bytecodeMirrorChunks admitted
    · exact bc.mpr h.bytecodeMirror k hb
    exact h.router.mirror k hr hb

end M

end BinaryJoltQed.Piop.Stages
