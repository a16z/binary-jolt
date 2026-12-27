import BinaryJoltQed.Piop.Stages.M.Unreserved.Tail

/-!
# The certificate of the tail when RV64IM reserves no M record

The proof follows that of the RV64IM tail (`M/Tail/TailCert.lean`) with no record reduction and
no auxiliary opening, or equally that of the RV64I tail (`Stages/TailCert.lean`) with the memory
stages on the configured rows and the configured `memory.bytecode`. The read and value terms of
`memory.bytecode` are the openings of the memory stages on the configured rows
(`configuredTrueValue_rs1Ra` and the lemmas after it), and the input claims of `reduce.cycles`
are the claims that the earlier stages leave (`M.unreservedCycleInputClaims_iff`). The tensor
claims of `reduce.cycles` are claims before the tail, as on RV64I: no stage of this tail leaves
any.

## Main definitions

* `M.UnreservedClaimsPastRead`: the claims before the tail that `memory.read` does not read.

## Main statements

* `M.completeAt_unreservedTail`, `M.soundAt_unreservedTail`: the tail is complete and sound at
  each input.
* `M.unreservedTailStage_cert`: the tail is certified, given only that the trace view and the bit
  table read the same committed data.
* `M.unreservedTailStage_errBound`: its error in closed form, that of the RV64I tail.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

namespace M

variable {admitted : Admitted} {O : OracleBundle} (native : NativeConfiguration admitted)
  {view : TableView admitted O} {shape : CycleBatchShape admitted}
  (bitsOf : O.Data → BitTable admitted) (oracle : TraceOracle view)

/-- **The terms of `memory.bytecode` outside the read and value groups do not depend on the memory
stages**: their claimed and true values read only the slot point, `r₃`, the fetched claims and
the zero `Advice` claim, so a term that holds at the input built from one pair of outputs holds
at the input built from any other.
No Rust counterpart: a framing fact of the proof. -/
theorem unreservedTerm_transport {x : TailInput view shape} {bits : BitTable admitted}
    {y y' : ReadStageOutput admitted} {z z' : ValueOutput admitted} (s : BytecodeTerm ⊕ Unit)
    (h₁ : configuredGroup s ≠ some .read) (h₂ : configuredGroup s ≠ some .value)
    (h : configuredClaimedValue native (unreservedBytecodeInputOf x y z) s =
      configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y z) bits s) :
    configuredClaimedValue native (unreservedBytecodeInputOf x y' z') s =
      configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y' z')
        bits s := by
  have hc : configuredClaimedValue native (unreservedBytecodeInputOf x y' z') s =
      configuredClaimedValue native (unreservedBytecodeInputOf x y z) s := by
    rcases s with t | ⟨⟩
    · cases t <;> first | exact absurd rfl h₁ | exact absurd rfl h₂ | rfl
    · rfl
  rw [hc, h]
  exact configuredTrueValue_congr (rv64imAdvice native) (unreservedBytecodeInputOf x y z)
    (unreservedBytecodeInputOf x y' z') h₁ h₂ rfl rfl bits

/-- **The claims before the tail that `memory.read` does not read**, which the soundness proof
carries past `memory.read` and `memory.value`: the fields of `M.UnreservedTailHolds` other than
the claims of `memory.read`.
No Rust counterpart: the frame that the soundness proof carries past `memory.read`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-54`). -/
structure UnreservedClaimsPastRead (x : TailInput view shape) (d : O.Data) : Prop where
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

/-- **The tail with no M record is complete**: from the claims before the tail, every honest run
accepts and keeps the committed data. Each stage runs on true input claims: those of
`memory.bytecode` are the terms of the tail input and the openings of the memory stages on the
configured rows, and those of `reduce.cycles` are the claims that the earlier stages leave
(`M.unreservedCycleInputClaims_iff`).
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
theorem completeAt_unreservedTail (agrees : TableAgrees view bitsOf) {x : TailInput view shape}
    {d : O.Data} (pre : UnreservedTailHolds native view shape bitsOf x d) :
    CompleteAt (unreservedTail native view shape bitsOf oracle x) d fun _ e => e = d ∧ True := by
  rw [unreservedTail_eq_bind]
  refine (memoryReadStage_cert admitted bitsOf native.pub).bindCompleteKeeps
    (memoryReadStage_keeps_rows native.pub bitsOf) ⟨pre.read, pre.ramMirror⟩
    fun y post₁ keep₁ => ?_
  obtain ⟨value, ⟨rs1, rs2, rd, ramRa⟩, ramPending⟩ :=
    (memoryReadStage_post_iff_rows native.pub bitsOf y d).mp post₁
  refine (memoryValueStage_cert admitted bitsOf native.pub).bindCompleteKeeps
    (memoryValueStage_keeps_rows native.pub bitsOf) value fun z post₂ keep₂ => ?_
  have hz : z.values = valueOpenings (bitsOf d) z.aRam z.p z.r₅ native.pub := post₂
  rw [show z.aRam = y.openings.aRam from congrArg Prod.fst keep₂,
    show z.p = y.openings.p from congrArg Prod.snd keep₂,
    show y.openings.p = slice x.x 0 6 from congrArg Prod.fst keep₁] at hz
  have holds : ConfiguredInputHolds native (rv64imAdvice native)
      (unreservedBytecodeInputOf x y z) (bitsOf d) := by
    rintro (t | ⟨⟩)
    · cases t
      case rs1Ra =>
        exact rs1.trans (configuredTrueValue_rs1Ra (native := native)
          (unreservedBytecodeInputOf x y z) (bitsOf d) y.openings.p y.openings.γp).symm
      case rs2Ra =>
        exact rs2.trans (configuredTrueValue_rs2Ra (native := native)
          (unreservedBytecodeInputOf x y z) (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaRead =>
        exact rd.trans (configuredTrueValue_rdWaRead (native := native)
          (unreservedBytecodeInputOf x y z) (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaWrite =>
        exact (congrArg ValueValues.rdWa hz).trans (configuredTrueValue_rdWaWrite
          (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6)).symm
      case store =>
        exact (congrArg ValueValues.store hz).trans (configuredTrueValue_store
          (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6)).symm
      all_goals exact pre.bytecode y z _ nofun nofun
    · exact pre.bytecode y z _ nofun nofun
  refine (configuredBytecodeEmpty_cert native bitsOf).bindCompleteKeeps
    (configuredBytecodeEmpty_keeps native bitsOf) ⟨⟨holds, pre.bytecodeMirror⟩, pre.halts⟩
    fun b post₃ keep₃ => ?_
  have pending : BytecodeMirrorPending admitted x.r₃ b.aBc (bitsOf d) := by
    have h : BytecodeMirrorPending admitted b.input.base.r₃ b.aBc (bitsOf d) := post₃.2
    rw [show b.input = unreservedBytecodeInputOf x y z from keep₃] at h
    exact h
  rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁] at ramPending
  have cycles := (unreservedCycleInputClaims_iff native (agrees d) keep₃).mpr
    ⟨pre.cycles y z b, post₃.1, pending, ramRa, ramPending, congrArg ValueValues.ramRa hz,
      congrArg ValueValues.inc hz⟩
  refine (cycleReductionStage_cert view shape).bindComplete cycles fun c post₄ => ?_
  refine (columnOpeningStage_cert view shape oracle).bindComplete
    ((columnOpeningStage_pre view shape oracle c d).mpr post₄) fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The tail with no M record is sound**: from false claims before the tail, a run accepts only
through a bad challenge of one of its five stages. Each claim before the tail is carried past the
`run` lines until the stage that tests it, and the claims that range over the outputs of the
memory stages are rebuilt from their instance at the actual outputs
(`M.unreservedTerm_transport`, `M.unreservedRouterCycleClaims_transport`).
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
theorem soundAt_unreservedTail (agrees : TableAgrees view bitsOf) (x : TailInput view shape)
    (d : O.Data) :
    SoundAt (unreservedTail native view shape bitsOf oracle x) d
      (UnreservedTailHolds native view shape bitsOf x d) (fun _ _ => True)
      (unreservedTailStage native view shape bitsOf oracle).err := by
  rw [unreservedTail_eq_bind]
  refine (memoryReadStage_cert admitted bitsOf native.pub).bindScopeKeeps
    (memoryReadStage_keeps_rows native.pub bitsOf)
    (frame := UnreservedClaimsPastRead native bitsOf x d)
    (fun ⟨⟨read, ramMirror⟩, rest⟩ =>
      ⟨read, ramMirror, rest.bytecode, rest.bytecodeMirror, rest.halts, rest.cycles⟩)
    fun y keep₁ => ?_
  refine (memoryValueStage_cert admitted bitsOf native.pub).bindScopeKeeps
    (memoryValueStage_keeps_rows native.pub bitsOf)
    (frame := UntouchedReadClaimsAt native.pub y (bitsOf d) ∧
      UnreservedClaimsPastRead native bitsOf x d)
    (fun ⟨value, untouched, rest⟩ =>
      ⟨(memoryReadStage_post_iff_rows native.pub bitsOf y d).mpr ⟨value, untouched⟩, rest⟩)
    fun z keep₂ => ?_
  have hA : z.aRam = y.openings.aRam := congrArg Prod.fst keep₂
  have hp : z.p = slice x.x 0 6 := (congrArg Prod.snd keep₂).trans (congrArg Prod.fst keep₁)
  refine (configuredBytecodeEmpty_cert native bitsOf).bindScopeKeeps
    (configuredBytecodeEmpty_keeps native bitsOf)
    (frame := (y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable (bitsOf d))) ∧
        RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d)) ∧
      (z.values.ramRa =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).ramRa ∧
        z.values.inc =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.r₅ native.pub).inc) ∧
      ∀ y z b, RouterCycleClaims view shape (unreservedCycleInputOf native x y z b) d)
    (fun ⟨⟨⟨holds, restricted⟩, halts⟩, ⟨ramRa, ramPending⟩, ⟨ramVal, inc⟩, router⟩ => ?_)
    fun b keep₃ => ?_
  · have rd := (holds (.inl .rdWaWrite)).trans (configuredTrueValue_rdWaWrite
      (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6))
    have st := (holds (.inl .store)).trans (configuredTrueValue_store
      (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6))
    refine ⟨?_, ⟨⟨(holds (.inl .rs1Ra)).trans (configuredTrueValue_rs1Ra
        (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) _ _),
      (holds (.inl .rs2Ra)).trans (configuredTrueValue_rs2Ra
        (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) _ _),
      (holds (.inl .rdWaRead)).trans (configuredTrueValue_rdWaRead
        (native := native) (unreservedBytecodeInputOf x y z) (bitsOf d) _ _), ramRa⟩,
        ramPending⟩,
      fun _ _ s h₁ h₂ => unreservedTerm_transport native s h₁ h₂ (holds s), restricted, halts,
      router⟩
    show z.values = valueOpenings (bitsOf d) z.aRam z.p z.r₅ native.pub
    rw [hA, hp]
    exact congrArg₂ (fun a c => ValueValues.mk a c z.values.inc z.values.ramRa) rd st |>.trans
      (congrArg₂ (fun a c => ValueValues.mk _ _ a c) inc ramVal)
  refine (cycleReductionStage_cert view shape).bindScope (frame := True) (fun h => ?_)
    fun c => ?_
  · have parts := (unreservedCycleInputClaims_iff native (agrees d) keep₃).mp h.1
    have pending := parts.bytecodeMirror
    rw [← show (unreservedBytecodeInputOf x y z).base.r₃ = x.r₃ from rfl,
      ← show b.input = unreservedBytecodeInputOf x y z from keep₃] at pending
    have ramMirror : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := by
      rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁]
      exact parts.ramMirror
    exact ⟨⟨parts.address, pending⟩, ⟨parts.ramRaRead, ramMirror⟩, ⟨parts.ramRaVal, parts.inc⟩,
      fun _ _ _ => unreservedRouterCycleClaims_transport native parts.router⟩
  refine (columnOpeningStage_cert view shape oracle).bindScope (frame := True)
    (fun h => ⟨(columnOpeningStage_pre view shape oracle c d).mp h.1, trivial⟩) fun u => ?_
  exact soundAt_output fun _ => ⟨columnOpeningStage_post_true view shape oracle u d, trivial⟩

/-- **The certificate of the tail with no M record**, from the claims before the tail
(`M.UnreservedTailHolds`) to nothing pending, with the sum of the five stage errors as its error
bound (`M.unreservedTailStage_errBound`). It holds when the trace view and the bit table read the
same committed data (`TableAgrees`), and under no other hypothesis.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
theorem unreservedTailStage_cert (agrees : TableAgrees view bitsOf) :
    (unreservedTailStage native view shape bitsOf oracle).Cert :=
  Stage.Cert.of_inputs
    (fun x d tr => by
      rw [show (unreservedTailStage native view shape bitsOf oracle).script x =
        unreservedTail native view shape bitsOf oracle x from rfl, unreservedTail_eq_bind]
      exact eval_bind_keeps ((memoryReadStage_cert admitted bitsOf native.pub).keeps _ d)
        (fun _ => eval_bind_keeps ((memoryValueStage_cert admitted bitsOf native.pub).keeps _ d)
          fun _ => eval_bind_keeps ((configuredBytecodeEmpty_cert native bitsOf).keeps _ d)
            fun _ => eval_bind_keeps ((cycleReductionStage_cert view shape).keeps _ d)
              fun _ => eval_bind_keeps ((columnOpeningStage_cert view shape oracle).keeps _ d)
                fun _ _ => rfl) tr)
    (fun _ _ pre => completeAt_unreservedTail native bitsOf oracle agrees pre)
    (soundAt_unreservedTail native bitsOf oracle agrees)
    fun path => ((memoryReadStage_cert admitted bitsOf native.pub).sum_errThen_le
      ((memoryValueStage_cert admitted bitsOf native.pub).sum_errThen_le
        ((configuredBytecodeEmpty_cert native bitsOf).sum_errThen_le
          ((cycleReductionStage_cert view shape).sum_errThen_le
            (columnOpeningStage_cert view shape oracle).sum_errThenOutput_le))) path).trans_eq
      (by simp only [unreservedTailStage, add_assoc])

/-- **The error of the tail with no M record** is that of the RV64I tail:
`(4a + 3t + 1) / |F|` for `memory.read`, `(4t + 2) / |F|` for `memory.value`, `(2b + 2) / |F|`
for `memory.bytecode` (the `Advice` coefficient is part of the one linear draw),
`(2 + t D) / |F|` for `reduce.cycles` and, for `open.columns`, `(2 + 2 n) / |F|` when the family
defers and `(s + 1) / |F|` otherwise, with `a = log K_ram`, `t = log T`, `b = log K_bc`, the
cycle degree `D`, the `n` rounds of the deferred opening and `s = log P_T`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-114`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-133` -/
theorem unreservedTailStage_errBound :
    (unreservedTailStage native view shape bitsOf oracle).errBound =
      (4 * admitted.logKRam + 3 * admitted.logT + 1 : ℝ≥0∞) / Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        (2 * admitted.logKBytecode + 2 : ℝ≥0∞) / Fintype.card F128 +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        if familyDeferred view shape then
          (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
        else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  rw [show (unreservedTailStage native view shape bitsOf oracle).errBound = _ + _ + _ + _ + _
      from rfl, memoryReadStage_errBound (rows := native.pub),
    memoryValueStage_errBound (rows := native.pub), configuredBytecodeEmpty_errBound,
    cycleReductionStage_errBound, columnOpeningStage_errBound]

end M

end BinaryJoltQed.Piop.Stages
