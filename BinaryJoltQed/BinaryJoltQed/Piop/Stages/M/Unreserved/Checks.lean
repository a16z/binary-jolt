import BinaryJoltQed.Piop.Stages.M.Unreserved.Messages
import BinaryJoltQed.Piop.Stages.Rv64i.Checks

/-!
# The checks of the tail when RV64IM reserves no M record, as formulas

`M.eval_unreservedTail` states what the verifier of the tail with no M record
(`M.unreservedTail`, `M/Unreserved/Tail.lean`) checks on a full transcript, given by the
challenges, rounds and messages of its five stages (`M.UnreservedTailMessages`,
`M/Unreserved/Messages.lean`): line by line, what each stage draws, what it
receives and what it checks, as `eval_spartanOuter` does for one stage. The tail is not the RV64I
tail at other rows: `memory.bytecode` is the configured stage, with one more coefficient and a
zero `Advice` claim, and `reduce.cycles` reads its folds. So the statement is proved from the
stages' own check lemmas, not from the RV64I tail's.

The memory stages run on the configured rows `NativeConfiguration.pub` in place of the program's
rows. Their check lemmas `eval_memoryRead` and `eval_memoryValue` are stated on the program's rows,
so this file states them on any rows (`eval_memoryReadOn`, `eval_memoryValueOn`); the checks are
the same formulas, with the output mask and the public outputs of `memory.read` and the initial
memory of `memory.value` read on those rows.

## Main definitions

* `readTranscriptOn`, `memoryValueTranscriptOn`: the transcripts of the memory stages on given
  rows.
* `M.configuredBytecodeEmptyTranscript`: the transcript of the configured `memory.bytecode`.
* `M.UnreservedTailMessages.transcript`: the transcript of the tail, those of its five stages in
  order.

## Main statements

* `eval_memoryReadOn`, `eval_memoryValueOn`: the checks of the memory stages on given rows.
* `M.eval_configuredBytecodeEmpty`: the checks of the configured `memory.bytecode` with a zero
  `Advice` claim.
* `M.eval_unreservedTail`: the checks of the tail, stage by stage, as formulas.

## Implementation notes

The proof of `M.eval_unreservedTail` nests one `eval_run_of` step per `run` line
(`ScopeBlock.lean`), each fed with that stage's check lemma, so no rewrite walks the checks of the
earlier stages. `reduce.cycles` runs on the plain RV64I shape, whose checks are
`eval_cycleReduction_plain`. The input
builders of the tail are then unfolded by `dsimp`, and the rest is definitional.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## The memory stages on given rows -/

section Memory

variable (mem : MemoryView) {O : OracleBundle} (bitsOf : O.Data → mem.BitTable)
  (rows : Tables.PublicRows mem.logKRam mem.logKBytecode)

/-- **The transcript of `memory.read` on the rows `rows`**, as `readTranscript`: the draws `τ`,
`γ`, `γ_p`, the batching coefficients `β`, the rounds and the sent values.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` (from line 379) -/
def readTranscriptOn (τ : Fin mem.logKRam → F128) (γ : Fin 3 → F128) (γp : F128)
    (β : ReadMember → F128) (rounds : OracleTranscript (readBatch mem bitsOf rows).roundsSpec)
    (sent : ReadValues) : OracleTranscript (memoryReadStage mem bitsOf rows).spec :=
  (readDraw mem bitsOf rows).seqTranscript (input := id) (readBatch mem bitsOf rows).stage
    ⟨⟨τ, γ, γp⟩, ⟨⟩⟩ ((readBatch mem bitsOf rows).transcript β rounds sent)

/-- **The checks of `memory.read` on the rows `rows`**, the formulas of `eval_memoryRead` with the
output mask `IoMask` and the public outputs `ValIo` read on `rows`: the round checks from
`β_R (γ₀ rs1 + γ₁ rs2 + γ₂ rdPre) + β_M ramRead`, which give `(a_ram, r₄)` and `v'`, then
`v' = β_R s_R e (γ₀ rs1Ra + γ₁ rs2Ra + γ₂ rdWa) registersVal + β_M e ramRa ramVal
+ β_O s_O eq(τ, a_ram) IoMask(a_ram) (ramFinal + ValIo(a_ram, p))`, with `e = eq(r₃, r₄)`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
theorem eval_memoryReadOn (x : ReadInput mem) (d : O.Data) (τ : Fin mem.logKRam → F128)
    (γ : Fin 3 → F128) (γp : F128) (β : ReadMember → F128)
    (rounds : OracleTranscript (readBatch mem bitsOf rows).roundsSpec) (sent : ReadValues) :
    ((memoryReadStage mem bitsOf rows).script x).eval d
        (readTranscriptOn mem bitsOf rows τ γ γp β rounds sent) =
      let B := readBatch mem bitsOf rows
      let claim := β .registers * (γ 0 * x.rs1Value + γ 1 * x.rs2Value + γ 2 * x.rdPreValue) +
        β .ram * x.ramReadValue
      let tr := B.decode claim rounds
      let r := B.point tr
      let v' := B.finalValue claim tr
      let a := mem.logKRam
      let aRam : Fin a → F128 := fun i => r (Fin.castAdd mem.logT i)
      let r₄ := fun i => r (Fin.natAdd a i)
      let e := eq x.r₃ r₄
      let s_R := ∏ j : Fin a with j.val < a - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      (B.roundChecks claim tr ++
          [⟨"terminal", decide (v' = β .registers * s_R * (e *
              (γ 0 * sent.rs1Ra + γ 1 * sent.rs2Ra + γ 2 * sent.rdWa) * sent.registersVal) +
            β .ram * (e * sent.ramRa * sent.ramVal) +
            β .output * s_O * (eq τ aRam *
              mleAt aRam (Tables.ioMask mem.widths rows) * (sent.ramFinal +
                twoPartValue aRam x.p (Tables.valIo mem.widths rows))))⟩],
        ⟨⟨x.p, aRam, r₄, γp, sent⟩, x.r₃⟩, d) := by
  have split (f : (readBatch mem bitsOf rows).Member → F128) :
      ∑ m, f m = f .registers + f .ram + f .output :=
    ReadMember.sum_univ f
  dsimp -zeta only [memoryReadStage, readDraw, readTranscriptOn]
  refine (eval_drawStage_seq (readBatch mem bitsOf rows) _ x d
    (ReadDraws.mk τ γ γp) β rounds sent).trans ?_
  have output (y) : (readBatch mem bitsOf rows).claim y .output = 0 := rfl
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, BatchSpec.expected,
    split, output, show (readBatch mem bitsOf rows).deferred = none from rfl,
    reduceCtorEq, ite_false, ne_eq, not_true_eq_false, false_or, Option.map_none, mul_zero,
    add_zero]
  erw [ReadMember.idleScale_registers, ReadMember.idleScale_ram, ReadMember.idleScale_output]
  rw [mul_one]
  rfl

/-- **The transcript of `memory.value` on the rows `rows`**, as `memoryValueTranscript`.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` (from line 278) -/
def memoryValueTranscriptOn (γ : Fin 2 → F128) (β : ValueMember → F128)
    (rounds : OracleTranscript (valueBatch mem bitsOf rows).roundsSpec) (values : ValueValues) :
    OracleTranscript (memoryValueStage mem bitsOf rows).spec :=
  (valueDrawAt mem bitsOf (initialView · rows) rows).seqTranscript
    (valueBatch mem bitsOf rows).stage ⟨γ, ⟨⟩⟩
    ((valueBatch mem bitsOf rows).transcript β rounds values)

/-- **The checks of `memory.value` on the rows `rows`**, the formulas of `eval_memoryValue` with
the initial memory `ι = M̃₀(a_ram, p)` read on `rows`: the round checks from
`β_reg registersVal + β_ram (γ_v (ramVal + ι) + γ_f (ramFinal + ι))`, which give `r₅` and `v'`,
then `v' = β_reg (ℓ rdWa inc + ℓ rdWa store inc) + β_ram (γ_v ℓ ramRa store inc
+ γ_f ramRa store inc + γ_v w_p eq(r₄, r₅) store inc)`, with `ℓ = lt(r₅, r₄)`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:81-87` -/
theorem eval_memoryValueOn (x : ValueInput mem) (d : O.Data) (γ : Fin 2 → F128)
    (β : ValueMember → F128) (rounds : OracleTranscript (valueBatch mem bitsOf rows).roundsSpec)
    (rdWa store inc ramRa : F128) :
    ((memoryValueStage mem bitsOf rows).script x).eval d
        (memoryValueTranscriptOn mem bitsOf rows γ β rounds ⟨rdWa, store, inc, ramRa⟩) =
      let ι := mem.initialMemoryAt x.aRam x.p rows
      let claim := β .registers * x.registersVal +
        β .ram * (γ 0 * (x.ramVal + ι) + γ 1 * (x.ramFinal + ι))
      let tr := (valueBatch mem bitsOf rows).decode claim rounds
      let r₅ := (valueBatch mem bitsOf rows).point tr
      let v' := (valueBatch mem bitsOf rows).finalValue claim tr
      let ℓ := lt r₅ x.r₄
      let w := mem.protectionWeightAt x.γp x.aRam
      ((valueBatch mem bitsOf rows).roundChecks claim tr ++
          [⟨"terminal", decide (v' = β .registers * (ℓ * rdWa * inc + ℓ * rdWa * store * inc) +
            β .ram * (γ 0 * ℓ * ramRa * store * inc + γ 1 * ramRa * store * inc +
              γ 0 * w * eq x.r₄ r₅ * store * inc))⟩],
        ⟨x.aRam, x.p, r₅, ⟨rdWa, store, inc, ramRa⟩⟩, d) := by
  have split (f : (valueBatch mem bitsOf rows).Member → F128) :
      ∑ m, f m = f .registers + f .ram :=
    ValueMember.sum_univ f
  dsimp -zeta only [memoryValueStage, memoryValueStageAt, memoryValueTranscriptOn]
  refine (eval_drawStage_seq (valueBatch mem bitsOf rows) _ x d γ β rounds _).trans ?_
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, split,
    (valueBatch mem bitsOf rows).expected_of_full (fun _ => rfl) rfl _ _ β
      ⟨rdWa, store, inc, ramRa⟩,
    show (valueBatch mem bitsOf rows).deferred = none from rfl, ne_eq, not_true_eq_false,
    false_or, Option.map_none]
  rfl

end Memory

namespace M

variable {admitted : Admitted} {O : OracleBundle} (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted)

/-! ## The configured `memory.bytecode` -/

/-- The draw of the coefficients of the configured `memory.bytecode`, with the mirror claim
beside it, as `BytecodeView.addressStage` draws them.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges` (lines
351-360) -/
abbrev configuredEmptyDraw :=
  native.view.draw (rv64imAdvice native) ConfiguredBytecodeInput.toView bitsOf id
    fun x d => BytecodeMirrorRestricted native.view.layout x.toView.points.r₃ (bitsOf d)

/-- The halt check of the configured `memory.bytecode`, which embeds the RV64I input claims with a
zero `Advice` claim, as `BytecodeView.stage` runs it.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` (lines
325-349) -/
abbrev configuredEmptyHalt :=
  native.view.haltCheckStage (O := O)
    (fun x : BytecodeInput admitted => (⟨x, fun _ => 0⟩ : ConfiguredBytecodeInput admitted Unit))
    fun x d => native.view.InputHolds (rv64imAdvice native) x.toView (bitsOf d) ∧
      BytecodeMirrorRestricted native.view.layout x.toView.points.r₃ (bitsOf d)

/-- The transcript of the address reduction of the configured `memory.bytecode`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-117` -/
def configuredAddressTranscript (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    OracleTranscript (configuredAddressStage native (rv64imAdvice native) bitsOf).spec :=
  (configuredEmptyDraw native bitsOf).seqTranscript (input := id)
    (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).stage ⟨γ, ⟨⟩⟩
    ((configuredBytecodeBatch native (rv64imAdvice native) bitsOf).transcript β rounds z)

/-- **The transcript of the configured `memory.bytecode` with a zero `Advice` claim**: the halt
check sends and draws nothing, then the coefficients `γ` (17 native, one for `Advice`), `β`, the
rounds and `z_bc`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-117` -/
def configuredBytecodeEmptyTranscript (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    OracleTranscript (configuredBytecodeEmpty native bitsOf).spec :=
  (configuredEmptyHalt native bitsOf).seqTranscript (input := id)
    (configuredAddressStage native (rv64imAdvice native) bitsOf) ⟨⟩
    (configuredAddressTranscript native bitsOf γ β rounds z)

/-- The checks of the address reduction of the configured `memory.bytecode`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::native_terminal` (from line
1046) -/
private theorem eval_configuredAddress (x : ConfiguredBytecodeInput admitted Unit) (d : O.Data)
    (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    ((configuredAddressStage native (rv64imAdvice native) bitsOf).script x).eval d
        (configuredAddressTranscript native bitsOf γ β rounds z) =
      let B := configuredBytecodeBatch native (rv64imAdvice native) bitsOf
      let claim := β () * configuredInputClaim native x γ
      let tr := B.decode claim rounds
      let a := B.point tr
      (B.roundChecks claim tr ++
          [⟨"terminal", decide (B.finalValue claim tr =
            β () * (z + γ (.inl .kappa) * eqFinalOn native.pub a * native.view.columnSum a))⟩],
        ⟨x, γ, a, z⟩, d) := by
  have one (f : (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).Member → F128) :
      ∑ m, f m = f () :=
    Fintype.sum_unique (ι := Unit) f
  dsimp -zeta only [configuredAddressStage, BytecodeView.addressStage,
    configuredAddressTranscript]
  refine (eval_drawStage_seq (configuredBytecodeBatch native (rv64imAdvice native) bitsOf) _ x d
    γ β rounds z).trans ?_
  simp only [BatchSpec.Terminal, BatchSpec.residual, BatchSpec.combinedClaim, one,
    show (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).deferred = none from rfl,
    ne_eq, not_true_eq_false, false_or, Option.map_none]
  erw [BatchSpec.expected_of_full _ (fun _ => rfl) rfl, one]
  rfl

/-- **The checks of the configured `memory.bytecode` with a zero `Advice` claim**: the halt check
on the configured rows, then, with `c_in = ∑_s γ_s c_s` over the 17 native terms and the
`Advice` term of claim zero, the round checks from `β c_in`, which give `a_bc` and `v'`, then
`v' = β (z_bc + γ_κ eq(f, a_bc) ∑_y col_y(a_bc))` over the configured variant lanes.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
(lines 325-349) makes the halt check, and `native_terminal` the terminal check. -/
theorem eval_configuredBytecodeEmpty (x : BytecodeInput admitted) (d : O.Data)
    (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    ((configuredBytecodeEmpty native bitsOf).script x).eval d
        (configuredBytecodeEmptyTranscript native bitsOf γ β rounds z) =
      let B := configuredBytecodeBatch native (rv64imAdvice native) bitsOf
      let input : ConfiguredBytecodeInput admitted Unit := ⟨x, fun _ => 0⟩
      let claim := β () * configuredInputClaim native input γ
      let tr := B.decode claim rounds
      let a := B.point tr
      (⟨"public halt", nativeHaltCheck native⟩ :: (B.roundChecks claim tr ++
          [⟨"terminal", decide (B.finalValue claim tr =
            β () * (z + γ (.inl .kappa) * eqFinalOn native.pub a * native.view.columnSum a))⟩]),
        ⟨input, γ, a, z⟩, d) := by
  refine (Stage.eval_seq (configuredEmptyHalt native bitsOf)
    (configuredAddressStage native (rv64imAdvice native) bitsOf) id x d ⟨⟩
    (configuredAddressTranscript native bitsOf γ β rounds z)).trans ?_
  exact congrArg (fun r => (⟨"public halt", nativeHaltCheck native⟩ :: r.1, r.2.1, r.2.2))
    (eval_configuredAddress native bitsOf ⟨x, fun _ => 0⟩ d γ β rounds z)

/-! ## The tail -/

variable (view : TableView admitted O) (mirror : MirrorSet admitted.widths)
  (oracle : TraceOracle view)

/-- **The transcript of the tail with no M record** from the challenges and messages `m` of its
stages (`M.UnreservedTailMessages`): those of `memory.read` (`m.read`), `memory.value`
(`m.value`), the configured `memory.bytecode` (`m.bytecode`), `reduce.cycles` (`m.reduce`) and
`open.columns` (`m.opening`), in order.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
def UnreservedTailMessages.transcript
    (m : UnreservedTailMessages admitted native bitsOf view mirror) :
    OracleTranscript (unreservedTailSpec native view (plainRv64iShape mirror) bitsOf oracle) :=
  Generic.Transcript.append _ (fun _ => _)
    (readTranscriptOn admitted bitsOf native.pub m.read.τ m.read.γ m.read.γp m.read.β
      m.read.rounds m.read.sent) <|
  Generic.Transcript.append _ (fun _ => _)
    (memoryValueTranscriptOn admitted bitsOf native.pub m.value.γ m.value.β m.value.rounds
      ⟨m.value.rdWa, m.value.store, m.value.inc, m.value.ramRa⟩) <|
  Generic.Transcript.append _ (fun _ => _)
    (configuredBytecodeEmptyTranscript native bitsOf m.bytecode.γ m.bytecode.β
      m.bytecode.rounds m.bytecode.z) <|
  Generic.Transcript.append _ (fun _ => _)
    (cycleTranscript view (plainRv64iShape mirror) m.reduce.θ m.reduce.β m.reduce.rounds
      m.reduce.columns) <|
  Generic.Transcript.append _ (fun _ => _)
    (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits m.opening.π
      m.opening.ρ) ⟨⟩

/-- **The verifier's checks of the tail with no M record**, as formulas, on the plain RV64I cycle
shape that the RV64IM chain with no M record passes. On the transcript of the challenges and
messages `m` (`M.UnreservedTailMessages`: `m.read` holds those of `memory.read`, `m.value` those
of `memory.value`, and so on, one field per stage), the verifier runs the five stages in this
order; in each the
round checks of its decoded rounds come first (they pass on every transcript), then:

1. `memory.read` on the configured rows
   (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:42-54`): it draws `τ`,
   `γ = (γ₀, γ₁, γ₂)`, `γ_p` and `β`, runs the rounds from
   `β_R (γ₀ rs1 + γ₁ rs2 + γ₂ rdPre) + β_M ramRead` to `(a_ram, r₄)`, receives the seven read
   values and checks, with `p = x_{0:6}` and `e = eq(r₃, r₄)`,
   `v' = β_R s_R e (γ₀ rs1Ra + γ₁ rs2Ra + γ₂ rdWa) registersVal + β_M e ramRa ramVal
   + β_O s_O eq(τ, a_ram) IoMask(a_ram) (ramFinal + ValIo(a_ram, p))`, the mask and the outputs
   read on the configured rows.
2. `memory.value` on the configured rows (`stream.rs:81-87`): it draws `γ = (γ_v, γ_f)` and `β`,
   runs the rounds from `β_reg registersVal + β_ram (γ_v (ramVal + ι) + γ_f (ramFinal + ι))`,
   with `ι = M̃₀(a_ram, p)` on the configured rows, to `r₅`, receives `rdWa`, `store`, `inc`,
   `ramRa` and checks, with `ℓ = lt(r₅, r₄)` and the protection weight `w_p`,
   `v' = β_reg (ℓ rdWa inc + ℓ rdWa store inc)
   + β_ram (γ_v ℓ ramRa store inc + γ_f ramRa store inc + γ_v w_p eq(r₄, r₅) store inc)`.
3. the configured `memory.bytecode` (`stream.rs:106-110`): it checks the halt on the configured
   rows, draws `γ_s` for the 17 native terms and the `Advice` term and `β`, runs the rounds from
   `β c_in` on the input `bc` with a zero `Advice` claim to `a_bc`, receives `z_bc` and checks
   `v' = β (z_bc + γ_κ eq(f, a_bc) ∑_y col_y(a_bc))` over the configured variant lanes.
4. `reduce.cycles` (`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109`): it draws `θ`
   and `β_m`, runs the rounds from `∑_m β_m claim_m` on the input `cyc`, whose folds `h_e` carry
   the `Advice` coefficient in the router fold, to `r₆`, receives the column values `C` and checks
   `v' = ∑_m β_m term_m(r₆, C)`: no member defers on this shape.
5. `open.columns` (`openings.rs:137-150`, the path with no deferred family): it checks that no
   family endpoint is present, which holds on this shape, draws `π` and `ρ`, and checks against
   the oracle of the packed trace rows that the partials at `ρ_7` of the packed rows at
   `r₆ ‖ rev π` are those of the columns `C` folded with `π`. The fold indexes the columns of the
   sheet cube by its `2^{8+s}` cells, and `C` is indexed by the `2^8 · 2^s` trace columns; the
   two counts are equal by `pow_add` (`sheetCube_card`), not by definition, so `C` is read through
   `Fin.cast (sheetCube_card view)`.

The tail outputs nothing and keeps the committed data `d`. -/
theorem eval_unreservedTail (x : TailInput view (plainRv64iShape mirror)) (d : O.Data)
    (m : UnreservedTailMessages admitted native bitsOf view mirror) :
    (unreservedTail native view (plainRv64iShape mirror) bitsOf oracle x).eval d
        (UnreservedTailMessages.transcript native bitsOf view mirror oracle m) =
      let mem : MemoryView := admitted
      -- `memory.read`: rounds to `(a_ram, r₄)` at the bit point `p = x_{0:6}`
      let p := slice x.x 0 6
      let B_read := readBatch admitted bitsOf native.pub
      let claim_read := m.read.β .registers * (m.read.γ 0 * x.rs1Value +
        m.read.γ 1 * x.rs2Value + m.read.γ 2 * x.rdPreValue) + m.read.β .ram * x.ramReadValue
      let tr_read := B_read.decode claim_read m.read.rounds
      let r_read := B_read.point tr_read
      let aRam : Fin mem.logKRam → F128 := fun i => r_read (Fin.castAdd mem.logT i)
      let r₄ := fun i => r_read (Fin.natAdd mem.logKRam i)
      let e₄ := eq x.r₃ r₄
      let s_R := ∏ j : Fin mem.logKRam with j.val < mem.logKRam - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      -- `memory.value`: rounds to `r₅`
      let ι := mem.initialMemoryAt aRam p native.pub
      let claim_value := m.value.β .registers * m.read.sent.registersVal +
        m.value.β .ram * (m.value.γ 0 * (m.read.sent.ramVal + ι) +
          m.value.γ 1 * (m.read.sent.ramFinal + ι))
      let B_value := valueBatch admitted bitsOf native.pub
      let tr_value := B_value.decode claim_value m.value.rounds
      let r₅ := B_value.point tr_value
      let ℓ := lt r₅ r₄
      let w_p := mem.protectionWeightAt m.read.γp aRam
      -- `memory.bytecode`: the fetched claims of `x`, `rs1Ra`, `rs2Ra`, `rdWa` at `r₄` and
      -- `rdWa`, `store` at `r₅`, a zero `Advice` claim; rounds to the address point `a_bc`
      let bc : ConfiguredBytecodeInput admitted Unit :=
        ⟨{ x := x.x, aRam := aRam, r₃ := x.r₃, r₄ := r₄, r₅ := r₅,
            claims := { x.fetched with
              rs1Ra := m.read.sent.rs1Ra, rs2Ra := m.read.sent.rs2Ra,
              rdWaRead := m.read.sent.rdWa,
              rdWaWrite := m.value.rdWa, store := m.value.store } }, fun _ => 0⟩
      let B_bc := configuredBytecodeBatch native (rv64imAdvice native) bitsOf
      let claim_bc := m.bytecode.β () * configuredInputClaim native bc m.bytecode.γ
      let tr_bc := B_bc.decode claim_bc m.bytecode.rounds
      let aBc := B_bc.point tr_bc
      -- `reduce.cycles`: rounds to `r₆`, then the column values `C`
      let cyc : CycleInput view (plainRv64iShape mirror) :=
        ⟨{ claims :=
              { addressClaim := m.bytecode.z, ramRaRead := m.read.sent.ramRa,
                ramRaVal := m.value.ramRa,
                variantBits := x.variantBits, posRa0 := x.posRa0, posRa1 := x.posRa1,
                shouldBranch := x.shouldBranch, inc := m.value.inc },
            x := Vector.ofFn x.x, r₃ := Vector.ofFn x.r₃, r₄ := Vector.ofFn r₄,
            r₅ := Vector.ofFn r₅, aRam := Vector.ofFn aRam, aBc := Vector.ofFn aBc,
            folds := Vector.ofFn fun i : Fin 5 =>
              configuredFold native (rv64imAdvice native) bc m.bytecode.γ aBc
                (#v[.router, .read, .value, .entry, .next] : Vector BytecodeGroup 5)[i] },
          x.added, x.family⟩
      let B_reduce := cycleBatch view (plainRv64iShape mirror)
      let σ := ∑ k, m.reduce.β k * k.claim cyc m.reduce.θ
      let tr_reduce := B_reduce.decode σ m.reduce.rounds
      let r₆ := B_reduce.point tr_reduce
      ((B_read.roundChecks claim_read tr_read ++
          [⟨"terminal", decide (B_read.finalValue claim_read tr_read =
            m.read.β .registers * s_R * (e₄ * (m.read.γ 0 * m.read.sent.rs1Ra +
              m.read.γ 1 * m.read.sent.rs2Ra + m.read.γ 2 * m.read.sent.rdWa) *
                m.read.sent.registersVal) +
            m.read.β .ram * (e₄ * m.read.sent.ramRa * m.read.sent.ramVal) +
            m.read.β .output * s_O * (eq m.read.τ aRam *
              mleAt aRam (Tables.ioMask mem.widths native.pub) * (m.read.sent.ramFinal +
                twoPartValue aRam p (Tables.valIo mem.widths native.pub))))⟩]) ++
        ((B_value.roundChecks claim_value tr_value ++
          [⟨"terminal", decide (B_value.finalValue claim_value tr_value =
            m.value.β .registers * (ℓ * m.value.rdWa * m.value.inc +
              ℓ * m.value.rdWa * m.value.store * m.value.inc) +
            m.value.β .ram * (m.value.γ 0 * ℓ * m.value.ramRa * m.value.store * m.value.inc +
              m.value.γ 1 * m.value.ramRa * m.value.store * m.value.inc +
              m.value.γ 0 * w_p * eq r₄ r₅ * m.value.store * m.value.inc))⟩]) ++
        ((⟨"public halt", nativeHaltCheck native⟩ :: (B_bc.roundChecks claim_bc tr_bc ++
          [⟨"terminal", decide (B_bc.finalValue claim_bc tr_bc =
            m.bytecode.β () * (m.bytecode.z + m.bytecode.γ (.inl .kappa) *
              eqFinalOn native.pub aBc * native.view.columnSum aBc))⟩])) ++
        ((B_reduce.roundChecks σ tr_reduce ++
          [⟨"terminal", decide (B_reduce.finalValue σ tr_reduce =
            ∑ k, m.reduce.β k * k.term cyc m.reduce.θ r₆ m.reduce.columns)⟩]) ++
        [⟨"no family endpoint", true⟩,
          ⟨"trace opening", decide (∀ i, columnPartials
            (foldedTrueColumns view (Fin.append r₆ (m.opening.π ∘ Fin.rev)) d) (m.opening.ρ 7) i =
            columnPartials (foldColumns m.opening.π
              fun j => m.reduce.columns (Fin.cast (sheetCube_card view) j))
              (m.opening.ρ 7) i)⟩]))), (), d) := by
  have read (y) := eval_memoryReadOn admitted bitsOf native.pub y d m.read.τ m.read.γ m.read.γp
    m.read.β m.read.rounds m.read.sent
  have value (y) := eval_memoryValueOn admitted bitsOf native.pub y d m.value.γ m.value.β
    m.value.rounds m.value.rdWa m.value.store m.value.inc m.value.ramRa
  have bytecode (y) := eval_configuredBytecodeEmpty native bitsOf y d m.bytecode.γ m.bytecode.β
    m.bytecode.rounds m.bytecode.z
  have reduce (y) := eval_cycleReduction_plain admitted view mirror y d m.reduce.θ m.reduce.β
    m.reduce.rounds m.reduce.columns
  have opening (y) : ((columnOpeningStage view (plainRv64iShape mirror) oracle).script y).eval d
      (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits m.opening.π
        m.opening.ρ) = _ :=
    eval_directOpening (view := view) (shape := plainRv64iShape mirror) (oracle := oracle.bits)
      (x := y) (d := d) (π := m.opening.π) (ρ := m.opening.ρ)
  rw [unreservedTail_eq_bind, UnreservedTailMessages.transcript]
  refine (eval_run_of (read _) (eval_run_of (value _) (eval_run_of (bytecode _)
    (eval_run_of (reduce _) (eval_output_of (opening _)))))).trans ?_
  dsimp only [readInputOf, valueInputOfRead, bytecodeInputOf, unreservedCycleInputOf,
    unreservedCycleRecordOf, sheetFoldStart, SheetFoldInput.start, Option.isNone_none]
  exact Prod.ext (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·)
    (congrArg (_ :: ·) (List.cons_eq_cons.mpr
      ⟨congrArg _ (decide_eq_decide.mpr Iff.rfl), rfl⟩)))))) rfl

end M

end BinaryJoltQed.Piop.Stages
