import BinaryJoltQed.Piop.Stages.M.Unreserved.TailCert

/-!
# The checks of the tail when RV64IM reserves no M record, as formulas

`M.eval_unreservedTail` states what the verifier of the tail with no M record
(`M.unreservedTail`, `M/Unreserved/Tail.lean`) checks on a full transcript, given by the
challenges, rounds and messages of its five stages: line by line, what each stage draws, what it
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
* `M.unreservedTailTranscript`: the transcript of the tail, those of its five stages in order.

## Main statements

* `eval_memoryReadOn`, `eval_memoryValueOn`: the checks of the memory stages on given rows.
* `M.eval_configuredBytecodeEmpty`: the checks of the configured `memory.bytecode` with a zero
  `Advice` claim.
* `M.eval_runLine_of`, `M.eval_outputLine_of`: one `run` line, and the last line, when the
  stage's checks and output are already written out.
* `M.eval_unreservedTail`: the checks of the tail, stage by stage, as formulas.

## Implementation notes

The proof of `M.eval_unreservedTail` nests one `M.eval_runLine_of` step per `run` line, each fed
with that stage's check lemma, so no rewrite walks the checks of the earlier stages. The input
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
`γ`, `γ_p`, the batching coefficients `β`, the rounds and the sent values. -/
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

/-- **The transcript of `memory.value` on the rows `rows`**, as `memoryValueTranscript`. -/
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

/-! ## One `run` line -/

section Lines

variable {O : OracleBundle} {In Out B : Type} {q : OracleProtocolSpec}

/-- **A `run` line whose stage evaluates to `(c, y, d)`, followed by a rest that evaluates to
`(c', z)` at `y`**: the checks `c ++ c'` and the rest's output and data. This is
`eval_stage_bind` with both evaluations already written out, so that a block's checks are proved
by nesting one step per `run` line. -/
theorem eval_runLine_of {s : Stage O In Out} {k : Out → Choreo .oracle (.base O) O Unit Unit B q}
    {x : In} {d : O.Data} {tr₁ : OracleTranscript s.spec} {tr : OracleTranscript q} {c c'}
    {y : Out} {z} (h : (s.script x).eval d tr₁ = (c, y, d)) (hk : (k y).eval d tr = (c', z)) :
    ((s.script x).bind k).eval d (Generic.Transcript.append _ (fun _ => _) tr₁ tr) =
      (c ++ c', z) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]
  dsimp only
  rw [hk]

/-- **The last `run` line and the `output` line, when the stage evaluates to `(c, y, d)`**. -/
theorem eval_outputLine_of {s : Stage O In Out} {x : In} {d : O.Data}
    {tr₁ : OracleTranscript s.spec} {c} {y : Out} (h : (s.script x).eval d tr₁ = (c, y, d)) :
    ((s.script x).bind fun u => outputLine u).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ ⟨⟩) = (c, y, d) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]
  exact Prod.ext (List.append_nil c) rfl

end Lines

variable {admitted : Admitted} {O : OracleBundle} (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted)

/-! ## The configured `memory.bytecode` -/

/-- The draw of the coefficients of the configured `memory.bytecode`, with the mirror claim
beside it, as `BytecodeView.addressStage` draws them. -/
abbrev configuredEmptyDraw :=
  native.view.draw (rv64imAdvice native) ConfiguredBytecodeInput.toView bitsOf id
    fun x d => BytecodeMirrorRestricted native.view.layout x.toView.points.r₃ (bitsOf d)

/-- The halt check of the configured `memory.bytecode`, which embeds the RV64I input claims with a
zero `Advice` claim, as `BytecodeView.stage` runs it. -/
abbrev configuredEmptyHalt :=
  native.view.haltCheckStage (O := O)
    (fun x : BytecodeInput admitted => (⟨x, fun _ => 0⟩ : ConfiguredBytecodeInput admitted Unit))
    fun x d => native.view.InputHolds (rv64imAdvice native) x.toView (bitsOf d) ∧
      BytecodeMirrorRestricted native.view.layout x.toView.points.r₃ (bitsOf d)

/-- The transcript of the address reduction of the configured `memory.bytecode`. -/
def configuredAddressTranscript (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    OracleTranscript (configuredAddressStage native (rv64imAdvice native) bitsOf).spec :=
  (configuredEmptyDraw native bitsOf).seqTranscript (input := id)
    (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).stage ⟨γ, ⟨⟩⟩
    ((configuredBytecodeBatch native (rv64imAdvice native) bitsOf).transcript β rounds z)

/-- **The transcript of the configured `memory.bytecode` with a zero `Advice` claim**: the halt
check sends and draws nothing, then the coefficients `γ` (17 native, one for `Advice`), `β`, the
rounds and `z_bc`. -/
def configuredBytecodeEmptyTranscript (γ : BytecodeTerm ⊕ Unit → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (z : F128) :
    OracleTranscript (configuredBytecodeEmpty native bitsOf).spec :=
  (configuredEmptyHalt native bitsOf).seqTranscript (input := id)
    (configuredAddressStage native (rv64imAdvice native) bitsOf) ⟨⟩
    (configuredAddressTranscript native bitsOf γ β rounds z)

/-- The checks of the address reduction of the configured `memory.bytecode`. -/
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

/-- **The transcript of the tail with no M record**: the transcripts of `memory.read`
(`trRead`), `memory.value` (`trValue`), the configured `memory.bytecode` (`trBytecode`),
`reduce.cycles` (`trReduce`) and `open.columns` (`trOpen`), in order. -/
def unreservedTailTranscript {shape : CycleBatchShape admitted}
    (trRead : OracleTranscript (memoryReadStage admitted bitsOf native.pub).spec)
    (trValue : OracleTranscript (memoryValueStage admitted bitsOf native.pub).spec)
    (trBytecode : OracleTranscript (configuredBytecodeEmpty native bitsOf).spec)
    (trReduce : OracleTranscript (cycleReductionStage view shape).spec)
    (trOpen : OracleTranscript (columnOpeningStage view shape oracle).spec) :
    OracleTranscript (unreservedTailSpec native view shape bitsOf oracle) :=
  Generic.Transcript.append _ (fun _ => _) trRead <|
    Generic.Transcript.append _ (fun _ => _) trValue <|
      Generic.Transcript.append _ (fun _ => _) trBytecode <|
        Generic.Transcript.append _ (fun _ => _) trReduce <|
          Generic.Transcript.append _ (fun _ => _) trOpen ⟨⟩

/-- The checks of `reduce.cycles` on the plain RV64I shape, where no member defers. -/
private theorem eval_reducePlain (x : CycleInput view (plainRv64iShape mirror)) (d : O.Data)
    (θ : CycleCoefficients (plainRv64iShape mirror))
    (β : CycleBatchMember (plainRv64iShape mirror).familyCount.isSome → F128)
    (rounds : OracleTranscript (cycleBatch view (plainRv64iShape mirror)).roundsSpec)
    (C : Fin view.traceColumns → F128) :
    ((cycleReductionStage view (plainRv64iShape mirror)).script x).eval d
        (cycleTranscript view (plainRv64iShape mirror) θ β rounds C) =
      let B := cycleBatch view (plainRv64iShape mirror)
      let σ := ∑ m, β m * m.claim x θ
      let tr := B.decode σ rounds
      let r₆ := B.point tr
      (B.roundChecks σ tr ++
          [⟨"terminal", decide (B.finalValue σ tr = ∑ m, β m * m.term x θ r₆ C)⟩],
        ⟨r₆, C, none⟩, d) := by
  refine (eval_cycleReduction view (plainRv64iShape mirror) x d θ β rounds C).trans ?_
  have none : cycleDeferred view (plainRv64iShape mirror) = none := rfl
  simp only [none, ne_eq, not_true_eq_false, false_or, reduceCtorEq, ↓reduceIte, Option.map_none]

/-- **The verifier's checks of the tail with no M record**, as formulas, on the plain RV64I cycle
shape that the RV64IM chain with no M record passes. On the transcript given by each stage's
challenges, rounds and messages, the verifier runs the five stages in this order; in each the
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
4. `reduce.cycles` (`crates/binary-jolt-verifier/src/verifier/openings.rs:92-101`): it draws `θ`
   and `β_m`, runs the rounds from `∑_m β_m claim_m` on the input `cyc`, whose folds `h_e` carry
   the `Advice` coefficient in the router fold, to `r₆`, receives the column values `C` and checks
   `v' = ∑_m β_m term_m(r₆, C)`: no member defers on this shape.
5. `open.columns` (`openings.rs:129-142`, the path with no deferred family): it checks that no
   family endpoint is present, which holds on this shape, draws `π` and `ρ`, and checks against
   the oracle of the packed trace rows that the partials at `ρ_7` of the packed rows at
   `r₆ ‖ rev π` are those of the columns `C` folded with `π`.

The tail outputs nothing and keeps the committed data `d`. -/
theorem eval_unreservedTail (x : TailInput view (plainRv64iShape mirror)) (d : O.Data)
    (τRead : Fin admitted.logKRam → F128) (γRead : Fin 3 → F128) (γp : F128)
    (βRead : ReadMember → F128)
    (roundsRead : OracleTranscript (readBatch admitted bitsOf native.pub).roundsSpec)
    (sentRead : ReadValues) (γValue : Fin 2 → F128) (βValue : ValueMember → F128)
    (roundsValue : OracleTranscript (valueBatch admitted bitsOf native.pub).roundsSpec)
    (rdWa store inc ramRa : F128) (γBc : BytecodeTerm ⊕ Unit → F128) (βBc : Unit → F128)
    (roundsBc : OracleTranscript
      (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec) (zBc : F128)
    (θ : CycleCoefficients (plainRv64iShape mirror))
    (βReduce : CycleBatchMember (plainRv64iShape mirror).familyCount.isSome → F128)
    (roundsReduce : OracleTranscript (cycleBatch view (plainRv64iShape mirror)).roundsSpec)
    (C : Fin view.traceColumns → F128) (π : Fin view.logTraceSheets → F128) (ρ : Fin 8 → F128) :
    (unreservedTail native view (plainRv64iShape mirror) bitsOf oracle x).eval d
        (unreservedTailTranscript native bitsOf view oracle
          (readTranscriptOn admitted bitsOf native.pub τRead γRead γp βRead roundsRead sentRead)
          (memoryValueTranscriptOn admitted bitsOf native.pub γValue βValue roundsValue
            ⟨rdWa, store, inc, ramRa⟩)
          (configuredBytecodeEmptyTranscript native bitsOf γBc βBc roundsBc zBc)
          (cycleTranscript view (plainRv64iShape mirror) θ βReduce roundsReduce C)
          (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits π ρ)) =
      let mem : MemoryView := admitted
      -- `memory.read`: rounds to `(a_ram, r₄)` at the bit point `p = x_{0:6}`
      let p := slice x.x 0 6
      let B_read := readBatch admitted bitsOf native.pub
      let claim_read := βRead .registers * (γRead 0 * x.rs1Value + γRead 1 * x.rs2Value +
        γRead 2 * x.rdPreValue) + βRead .ram * x.ramReadValue
      let tr_read := B_read.decode claim_read roundsRead
      let r_read := B_read.point tr_read
      let aRam : Fin mem.logKRam → F128 := fun i => r_read (Fin.castAdd mem.logT i)
      let r₄ := fun i => r_read (Fin.natAdd mem.logKRam i)
      let e₄ := eq x.r₃ r₄
      let s_R := ∏ j : Fin mem.logKRam with j.val < mem.logKRam - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      -- `memory.value`: rounds to `r₅`
      let ι := mem.initialMemoryAt aRam p native.pub
      let claim_value := βValue .registers * sentRead.registersVal +
        βValue .ram * (γValue 0 * (sentRead.ramVal + ι) + γValue 1 * (sentRead.ramFinal + ι))
      let B_value := valueBatch admitted bitsOf native.pub
      let tr_value := B_value.decode claim_value roundsValue
      let r₅ := B_value.point tr_value
      let ℓ := lt r₅ r₄
      let w_p := mem.protectionWeightAt γp aRam
      -- `memory.bytecode`: the fetched claims of `x`, `rs1Ra`, `rs2Ra`, `rdWa` at `r₄` and
      -- `rdWa`, `store` at `r₅`, a zero `Advice` claim; rounds to the address point `a_bc`
      let bc : ConfiguredBytecodeInput admitted Unit :=
        ⟨{ x := x.x, aRam := aRam, r₃ := x.r₃, r₄ := r₄, r₅ := r₅,
            claims := { x.fetched with
              rs1Ra := sentRead.rs1Ra, rs2Ra := sentRead.rs2Ra, rdWaRead := sentRead.rdWa,
              rdWaWrite := rdWa, store := store } }, fun _ => 0⟩
      let B_bc := configuredBytecodeBatch native (rv64imAdvice native) bitsOf
      let claim_bc := βBc () * configuredInputClaim native bc γBc
      let tr_bc := B_bc.decode claim_bc roundsBc
      let aBc := B_bc.point tr_bc
      -- `reduce.cycles`: rounds to `r₆`, then the column values `C`
      let cyc : CycleInput view (plainRv64iShape mirror) :=
        ⟨{ claims :=
              { addressClaim := zBc, ramRaRead := sentRead.ramRa, ramRaVal := ramRa,
                variantBits := x.variantBits, posRa0 := x.posRa0, posRa1 := x.posRa1,
                shouldBranch := x.shouldBranch, inc := inc },
            x := Vector.ofFn x.x, r₃ := Vector.ofFn x.r₃, r₄ := Vector.ofFn r₄,
            r₅ := Vector.ofFn r₅, aRam := Vector.ofFn aRam, aBc := Vector.ofFn aBc,
            folds := Vector.ofFn fun i : Fin 5 =>
              configuredFold native (rv64imAdvice native) bc γBc aBc
                (#v[.router, .read, .value, .entry, .next] : Vector BytecodeGroup 5)[i] },
          x.added, x.family⟩
      let B_reduce := cycleBatch view (plainRv64iShape mirror)
      let σ := ∑ m, βReduce m * m.claim cyc θ
      let tr_reduce := B_reduce.decode σ roundsReduce
      let r₆ := B_reduce.point tr_reduce
      ((B_read.roundChecks claim_read tr_read ++
          [⟨"terminal", decide (B_read.finalValue claim_read tr_read =
            βRead .registers * s_R * (e₄ * (γRead 0 * sentRead.rs1Ra + γRead 1 * sentRead.rs2Ra +
              γRead 2 * sentRead.rdWa) * sentRead.registersVal) +
            βRead .ram * (e₄ * sentRead.ramRa * sentRead.ramVal) +
            βRead .output * s_O * (eq τRead aRam *
              mleAt aRam (Tables.ioMask mem.widths native.pub) * (sentRead.ramFinal +
                twoPartValue aRam p (Tables.valIo mem.widths native.pub))))⟩]) ++
        ((B_value.roundChecks claim_value tr_value ++
          [⟨"terminal", decide (B_value.finalValue claim_value tr_value =
            βValue .registers * (ℓ * rdWa * inc + ℓ * rdWa * store * inc) +
            βValue .ram * (γValue 0 * ℓ * ramRa * store * inc + γValue 1 * ramRa * store * inc +
              γValue 0 * w_p * eq r₄ r₅ * store * inc))⟩]) ++
        ((⟨"public halt", nativeHaltCheck native⟩ :: (B_bc.roundChecks claim_bc tr_bc ++
          [⟨"terminal", decide (B_bc.finalValue claim_bc tr_bc = βBc () * (zBc +
            γBc (.inl .kappa) * eqFinalOn native.pub aBc * native.view.columnSum aBc))⟩])) ++
        ((B_reduce.roundChecks σ tr_reduce ++
          [⟨"terminal", decide (B_reduce.finalValue σ tr_reduce =
            ∑ m, βReduce m * m.term cyc θ r₆ C)⟩]) ++
        [⟨"no family endpoint", true⟩,
          ⟨"trace opening", decide (∀ i, columnPartials
            (foldedTrueColumns view (Fin.append r₆ (π ∘ Fin.rev)) d) (ρ 7) i =
            columnPartials (foldColumns π fun j => C (Fin.cast (sheetCube_card view) j))
              (ρ 7) i)⟩]))), (), d) := by
  have read (y) := eval_memoryReadOn admitted bitsOf native.pub y d τRead γRead γp βRead
    roundsRead sentRead
  have value (y) := eval_memoryValueOn admitted bitsOf native.pub y d γValue βValue roundsValue
    rdWa store inc ramRa
  have bytecode (y) := eval_configuredBytecodeEmpty native bitsOf y d γBc βBc roundsBc zBc
  have reduce (y) := eval_reducePlain view mirror y d θ βReduce roundsReduce C
  have opening (y) : ((columnOpeningStage view (plainRv64iShape mirror) oracle).script y).eval d
      (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits π ρ) = _ :=
    eval_directOpening (view := view) (shape := plainRv64iShape mirror) (oracle := oracle.bits)
      (x := y) (d := d) (π := π) (ρ := ρ)
  rw [unreservedTail_eq_bind]
  refine (eval_runLine_of (read _) (eval_runLine_of (value _) (eval_runLine_of (bytecode _)
    (eval_runLine_of (reduce _) (eval_outputLine_of (opening _)))))).trans ?_
  dsimp only [readInputOf, valueInputOfRead, bytecodeInputOf, unreservedCycleInputOf,
    unreservedCycleRecordOf, sheetFoldStart, SheetFoldInput.start, Option.isNone_none]
  exact Prod.ext (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·)
    (congrArg (_ :: ·) (List.cons_eq_cons.mpr
      ⟨congrArg _ (decide_eq_decide.mpr Iff.rfl), rfl⟩)))))) rfl

end M

end BinaryJoltQed.Piop.Stages
