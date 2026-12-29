import BinaryJoltQed.Piop.Stages.TailCert
import BinaryJoltQed.Piop.Stages.Tail.CommittedClaims

/-!
# The certificate of the committed RV64I tail

This file certifies the committed tail `rv64iCommittedTailStage` (`Piop/Stages/Tail/Committed.lean`)
with the error `rv64iCommittedTailStage_errBound`, under two hypotheses: the trace view and the
bit table read the same committed data (`TableAgrees`), and the static table is the honest key of
the admitted program (`StaticEncodes`). The second is what the certificates of `memory.image`
and of committed `memory.bytecode` need: on another table the image value and the membership
term of an honest prover need not be the claims that the statement makes.

As in the public tail (`Piop/Stages/TailCert.lean`), the Lean outputs of the stages keep the
points of their inputs, so that later claims can be stated at the outputs: `memory.read` outputs
the bit point `p` and the cycle point `r₃` of its input (`memoryReadStage_keeps`), `memory.value`
outputs the address point `a_ram` and the bit point `p` of the claims it reads
(`memoryValueStageAt_keeps`), and committed `memory.bytecode` outputs its whole input record
(`memoryBytecodeCommittedStage_keeps`).

The two face claims leave `memory.image` and committed `memory.bytecode` and stay in scope,
unread, through `reduce.cycles` and `open.columns`, until the static openings check them.
`rv64iCommittedTail_cert` is consumed by the end-to-end certificate of a committed RV64I program.

## Main definitions

* `CommittedTailLaterClaims`: the claims before the tail that `memory.read` does not read.

## Main statements

* `memoryValueStageAt_keeps`, `memoryBytecodeCommittedStage_keeps`: the memory stages pass on the
  points of their inputs.
* `staticOpeningsStage_cert`: the static openings are certified with error zero.
* `completeAt_rv64iCommittedTail`, `soundAt_rv64iCommittedTail`: the committed tail is complete
  and sound at each input.
* `rv64iCommittedTail_cert`: the committed tail is certified.

## Implementation notes

The proofs run the tail one `run` line at a time with the steps `Stage.Cert.bindScopeKeeps` and
`Stage.Cert.bindCompleteKeeps`, each carrying the later claims beside the stage as a frame. The
claim that `memory.image` carries depends on the output of `memory.read`, so its line uses
`memoryImage_bindScope` and `memoryImage_bindComplete` with the carried claim `readImageCarried`
at that output: the input claims of `memory.value` at the image value that the prover sends. On
the honest key it holds at the true image value exactly when the value claims of `memory.read`
hold (`readImageCarried_true_iff`).

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 28-267) passes the
  router outputs to each memory stage and keeps the output of `memory.image` (lines 55-60,
  returned in `Memory` at line 255) until `openings::request` reads its face claim
  (`crates/binary-jolt-verifier/src/verifier/openings.rs:346-359`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle}

/-! ## The points that the memory stages pass on -/

variable {admitted : Admitted}

variable (admitted) (bitsOf : O.Data → BitTable admitted)
  (staticOf : O.Data → StaticTable admitted.committedMeta.shape)

/-- **`memory.value` passes on `a_ram` and `p`** at every initial memory: on every transcript its
output holds the address point and the bit point of the claims that `view` reads. -/
theorem memoryValueStageAt_keeps {I : Type} (view : I → ValueInput admitted × F128) :
    (memoryValueStageAt admitted bitsOf view).Keeps (fun i => ((view i).1.aRam, (view i).1.p))
      fun z => (z.aRam, z.p) :=
  Stage.Keeps.seq (drawStage_keeps _) (Batch.stage_keeps (valueBatchAt admitted bitsOf view)
    (f := fun w => ((view w.claims).1.aRam, (view w.claims).1.p)) (g := fun z => (z.aRam, z.p))
    fun _ _ _ _ _ => rfl) fun _ => rfl

/-- **Committed `memory.bytecode` passes on its input**: on every transcript its output record
`b.input` is the input it was given. The draw of `γ`, the batch and the draw of `ρ_col` pass it
on. -/
theorem memoryBytecodeCommittedStage_keeps :
    (memoryBytecodeCommittedStage admitted bitsOf staticOf).Keeps id fun b => b.input :=
  Stage.Keeps.seq (g₁ := fun y => y.input) (f₂ := fun y => y.input)
    (Stage.Keeps.seq (drawStage_keeps _)
      ((bytecodeCommittedBatch admitted bitsOf staticOf).stageWithSide_keeps
        (bytecodeCommittedMirror admitted bitsOf staticOf) (f := fun w => w.claims)
        (g := fun y => y.input) fun _ _ _ _ _ => rfl) fun _ => rfl)
    (by rintro _ _ ⟨_, ⟨⟩⟩; rfl) fun _ => rfl

/-! ## The static openings -/

section StaticOpenings

variable {shape : StaticShape} {staticOf : O.Data → StaticTable shape}
  (staticOracle : StaticFaceOracle staticOf)

/-- **The static openings are certified** with error zero: true face claims pass both checks,
and a passed check makes its face claim true (`staticFaceCheckStage_cert`). -/
theorem staticOpeningsStage_cert : (staticOpeningsStage staticOracle).Cert := by
  have bc := staticFaceCheckStage_cert staticOracle .bytecode
  have img := staticFaceCheckStage_cert staticOracle .image
  refine Stage.Cert.of_inputs (fun c d => eval_bind_keeps (bc.keeps c.1 d)
    fun _ => eval_bind_keeps (img.keeps c.2 d) fun _ _ => rfl) (fun c d pre => ?_) (fun c d => ?_)
    (bc.sum_errThen_le img.sum_errThenOutput_le)
  · rw [staticOpenings_eq_bind]
    exact bc.bindComplete pre.1 fun _ _ => img.bindComplete pre.2 fun _ _ =>
      completeAt_output ⟨rfl, trivial⟩
  · rw [staticOpenings_eq_bind]
    exact bc.bindScope (frame := c.2.Holds staticOf d) (fun h => h) fun _ =>
      img.bindScope (frame := True) (fun h => ⟨trivial, h.1⟩) fun _ =>
        soundAt_output fun _ => ⟨trivial, trivial⟩

end StaticOpenings

/-! ## The certificate -/

variable {admitted} {bitsOf} (view : TableView admitted O) (shape : CycleBatchShape admitted)
  {staticOf} (traceOracle : TraceOracle view) (staticOracle : StaticFaceOracle staticOf)

variable {view shape} in
variable (bitsOf) in
/-- **The claims before the committed tail that `memory.read` does not read**: the terms of
`memory.bytecode` that no stage of the tail leaves, the bytecode mirror claim at `r₃`, the claimed
halt, and the claims of `reduce.cycles` that no stage of the tail leaves, as in
`CommittedTailInputHolds`. -/
def CommittedTailLaterClaims (x : TailInput view shape) (d : O.Data) : Prop :=
  (∀ y z t, t.group ≠ some .read → t.group ≠ some .value → t ≠ .kappa →
      claimedValue (bytecodeInputOf x y z) t = termTrueValue (bytecodeInputOf x y z) (bitsOf d) t) ∧
    BytecodeMirrorRestricted admitted x.r₃ (bitsOf d) ∧
    FinalRowHalts admitted.widths admitted.pub admitted.statement.panic ∧
    ∀ y z b, RouterCycleClaims view shape (committedCycleInputOf x y z b) d

/-- **The committed tail is complete** on the honest key: from the claims before the tail, every
honest run accepts and keeps the committed data. The input claims of committed `memory.bytecode`
are the terms of the tail input, the openings of the memory stages and the claimed halt
(`bytecodeCommittedInputHolds_iff`); those of `reduce.cycles` are the claims that the memory
stages leave (`committedCycleInputClaims_iff`); the face claims that committed `memory.bytecode`
and `memory.image` leave are those that the static openings check. -/
theorem completeAt_rv64iCommittedTail (agrees : TableAgrees view bitsOf)
    (encodes : StaticEncodes admitted staticOf) {x : TailInput view shape} {d : O.Data}
    (pre : CommittedTailInputHolds view shape bitsOf x d) :
    CompleteAt (rv64iCommittedTail admitted view shape bitsOf staticOf traceOracle staticOracle x)
      d fun _ e => e = d ∧ True := by
  rw [rv64iCommittedTail_eq_bind]
  refine (memoryReadStage_cert admitted bitsOf).bindCompleteKeeps
    (memoryReadStage_keeps admitted bitsOf) pre.read fun y post₁ keep₁ => ?_
  obtain ⟨valuePre, ⟨⟨rs1, rs2, rd, ramRa⟩, ramPending⟩⟩ :=
    (memoryReadStage_post_iff bitsOf y d).mp post₁
  refine memoryImage_bindComplete _ staticOf (readImageCarried bitsOf y.openings)
    (x := imageInputOfRead y.openings)
    ((readImageCarried_true_iff bitsOf encodes y.openings d).mpr valuePre) fun v image => ?_
  refine (memoryValueStageAt_cert admitted bitsOf id).bindCompleteKeeps
    (memoryValueStageAt_keeps admitted bitsOf id)
    ((readImageCarried_iff bitsOf _ _ _ d).mp image.1) fun z value keep₂ => ?_
  have hp : y.openings.p = slice x.x 0 6 := congrArg Prod.fst keep₁
  have hr₃ : y.r₃ = x.r₃ := congrArg Prod.snd keep₁
  have hz : z.values = valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.r₅ := by
    have h : z.values = valueOpenings (bitsOf d) z.aRam z.p z.r₅ := value
    rw [show z.aRam = y.openings.aRam from congrArg Prod.fst keep₂,
      show z.p = y.openings.p from congrArg Prod.snd keep₂, hp] at h
    exact h
  have holds (t : BytecodeTerm) (hk : t ≠ .kappa) : claimedValue (bytecodeInputOf x y z)
      t = termTrueValue (bytecodeInputOf x y z) (bitsOf d) t := by
    cases t
    case rs1Ra => exact rs1.trans (termTrueValue_rs1Ra (bytecodeInputOf x y z)
      (bitsOf d) y.openings.p y.openings.γp).symm
    case rs2Ra => exact rs2.trans (termTrueValue_rs2Ra (bytecodeInputOf x y z)
      (bitsOf d) y.openings.p y.openings.γp).symm
    case rdWaRead => exact rd.trans (termTrueValue_rdWaRead (bytecodeInputOf x y z)
      (bitsOf d) y.openings.p y.openings.γp).symm
    case rdWaWrite =>
      exact (congrArg ValueValues.rdWa hz).trans
        (termTrueValue_rdWaWrite (bytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6)).symm
    case store =>
      exact (congrArg ValueValues.store hz).trans
        (termTrueValue_store (bytecodeInputOf x y z) (bitsOf d) (slice x.x 0 6)).symm
    all_goals exact pre.bytecode _ _ _ nofun nofun hk
  refine (memoryBytecodeCommittedStage_cert admitted bitsOf encodes).bindCompleteKeeps
    (memoryBytecodeCommittedStage_keeps admitted bitsOf staticOf)
    ⟨(bytecodeCommittedInputHolds_iff admitted bitsOf encodes _ d).mpr ⟨holds, pre.halts⟩,
      pre.bytecodeMirror⟩ fun b post₃ keep₃ => ?_
  have pending : BytecodeMirrorPending admitted x.r₃ b.aBc (bitsOf d) := by
    have h : BytecodeMirrorPending admitted b.input.r₃ b.aBc (bitsOf d) := post₃.2.2
    rw [show b.input = bytecodeInputOf x y z from keep₃] at h
    exact h
  rw [hr₃] at ramPending
  have cycles := (committedCycleInputClaims_iff (agrees d) keep₃).mpr
    ⟨pre.cycles _ _ _, post₃.1, pending, ramRa, ramPending, congrArg ValueValues.ramRa hz,
      congrArg ValueValues.inc hz⟩
  refine (cycleReductionStage_cert view shape).bindComplete cycles fun c post₄ => ?_
  refine (columnOpeningStage_cert view shape traceOracle).bindComplete
    ((columnOpeningStage_pre view shape traceOracle c d).mpr post₄) fun _ _ => ?_
  refine (staticOpeningsStage_cert staticOracle).bindComplete ⟨post₃.2.1, image.2⟩ fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The committed tail is sound** on the honest key: from false claims before the tail, a run
accepts only through a bad challenge of one of its stages. Each claim is read by the first stage
that tests it: the claims of `memory.read` by `memory.read`, `memory.image` and `memory.value`
(through the carried claim `readImageCarried`), the bytecode terms and the
claimed halt by committed `memory.bytecode`, the claims that the memory stages leave by
`reduce.cycles` (`committedCycleInputClaims_iff`), and the two face claims by the static openings.
The claims that range over the outputs of the memory stages are rebuilt from their instance at
the actual outputs (`bytecodeTerm_transport`, `committedRouterCycleClaims_transport`). -/
theorem soundAt_rv64iCommittedTail (agrees : TableAgrees view bitsOf)
    (encodes : StaticEncodes admitted staticOf) (x : TailInput view shape) (d : O.Data) :
    SoundAt (rv64iCommittedTail admitted view shape bitsOf staticOf traceOracle staticOracle x) d
      (CommittedTailInputHolds view shape bitsOf x d) (fun _ _ => True)
      (rv64iCommittedTailStage admitted view shape bitsOf staticOf traceOracle
        staticOracle).err := by
  rw [rv64iCommittedTail_eq_bind]
  refine (memoryReadStage_cert admitted bitsOf).bindScopeKeeps
    (memoryReadStage_keeps admitted bitsOf) (frame := CommittedTailLaterClaims bitsOf x d)
    (fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2⟩) fun y keep₁ => ?_
  refine memoryImage_bindScope _ staticOf (readImageCarried bitsOf y.openings)
    (x := imageInputOfRead y.openings)
    (frame := UntouchedReadClaims y (bitsOf d) ∧ CommittedTailLaterClaims bitsOf x d)
    (fun h => ⟨(memoryReadStage_post_iff bitsOf y d).mpr
      ⟨(readImageCarried_true_iff bitsOf encodes y.openings d).mp h.1, h.2.1⟩, h.2.2⟩)
    fun v => ?_
  refine (memoryValueStageAt_cert admitted bitsOf id).bindScopeKeeps
    (memoryValueStageAt_keeps admitted bitsOf id)
    (frame := v.opening.Holds staticOf d ∧ UntouchedReadClaims y (bitsOf d) ∧
      CommittedTailLaterClaims bitsOf x d)
    (fun h => ⟨⟨(readImageCarried_iff bitsOf _ _ _ d).mpr h.1, h.2.1⟩, h.2.2⟩) fun z keep₂ => ?_
  have hp : y.openings.p = slice x.x 0 6 := congrArg Prod.fst keep₁
  have hr₃ : y.r₃ = x.r₃ := congrArg Prod.snd keep₁
  have hA : z.aRam = y.openings.aRam := congrArg Prod.fst keep₂
  have hpv : z.p = y.openings.p := congrArg Prod.snd keep₂
  refine (memoryBytecodeCommittedStage_cert admitted bitsOf encodes).bindScopeKeeps
    (memoryBytecodeCommittedStage_keeps admitted bitsOf staticOf)
    (frame := (y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable (bitsOf d))) ∧
        RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d)) ∧
      (z.values.ramRa =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.r₅).ramRa ∧
        z.values.inc = (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.r₅).inc) ∧
      v.opening.Holds staticOf d ∧
      ∀ y z b, RouterCycleClaims view shape (committedCycleInputOf x y z b) d)
    (fun ⟨⟨inputs, restricted⟩, ⟨ramRa, ramPending⟩, ⟨ramVal, inc⟩, image, router⟩ => ?_)
    fun b keep₃ => ?_
  · obtain ⟨holds, halts⟩ :=
      (bytecodeCommittedInputHolds_iff admitted bitsOf encodes _ d).mp inputs
    have rd := (holds .rdWaWrite nofun).trans (termTrueValue_rdWaWrite _ _ (slice x.x 0 6))
    have st := (holds .store nofun).trans (termTrueValue_store _ _ (slice x.x 0 6))
    refine ⟨?_, image, ⟨⟨(holds .rs1Ra nofun).trans (termTrueValue_rs1Ra _ _ _ _),
      (holds .rs2Ra nofun).trans (termTrueValue_rs2Ra _ _ _ _),
      (holds .rdWaRead nofun).trans (termTrueValue_rdWaRead _ _ _ _), ramRa⟩, ramPending⟩,
      fun _ _ t h₁ h₂ hk => bytecodeTerm_transport t h₁ h₂ (holds t hk), restricted, halts,
      router⟩
    show z.values = valueOpenings (bitsOf d) z.aRam z.p z.r₅
    rw [hA, hpv, hp]
    exact congrArg₂ (fun a c => ValueValues.mk a c z.values.inc z.values.ramRa) rd st
      |>.trans (congrArg₂ (fun a c => ValueValues.mk _ _ a c) inc ramVal)
  refine (cycleReductionStage_cert view shape).bindScope
    (frame := v.opening.Holds staticOf d ∧ b.opening.Holds staticOf d) (fun h => ?_)
    fun c => ?_
  · have parts := (committedCycleInputClaims_iff (agrees d) keep₃).mp h.1
    have pending := parts.bytecodeMirror
    rw [← show (bytecodeInputOf x y z).r₃ = x.r₃ from rfl,
      ← show b.input = bytecodeInputOf x y z from keep₃] at pending
    have ramMirror : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := by
      rw [hr₃]
      exact parts.ramMirror
    exact ⟨⟨parts.address, h.2.2, pending⟩, ⟨parts.ramRaRead, ramMirror⟩,
      ⟨parts.ramRaVal, parts.inc⟩, h.2.1, fun _ _ _ => committedRouterCycleClaims_transport
        parts.router⟩
  refine (columnOpeningStage_cert view shape traceOracle).bindScope
    (frame := v.opening.Holds staticOf d ∧ b.opening.Holds staticOf d)
    (fun h => ⟨(columnOpeningStage_pre view shape traceOracle c d).mp h.1, h.2⟩) fun u => ?_
  refine (staticOpeningsStage_cert staticOracle).bindScope (frame := True)
    (fun h => ⟨columnOpeningStage_post_true view shape traceOracle u d, h.1.2, h.1.1⟩) fun _ => ?_
  exact soundAt_output fun _ => ⟨trivial, trivial⟩

/-- **The certificate of the committed RV64I tail**, with the error bound
`rv64iCommittedTailStage_errBound`, the sum of the errors of its seven stages. It holds when the
trace view and the bit table read the same committed data (`TableAgrees`) and the static table is
the honest key of the admitted program (`StaticEncodes`), and under no other hypothesis. -/
theorem rv64iCommittedTail_cert (agrees : TableAgrees view bitsOf)
    (encodes : StaticEncodes admitted staticOf) :
    (rv64iCommittedTailStage admitted view shape bitsOf staticOf traceOracle staticOracle).Cert :=
  have read := memoryReadStage_cert admitted bitsOf
  have image := memoryImageBase_cert admitted.committedMeta staticOf
  have value := memoryValueStageAt_cert admitted bitsOf id
  have bytecode := memoryBytecodeCommittedStage_cert admitted bitsOf encodes
  have cycles := cycleReductionStage_cert view shape
  have opening := columnOpeningStage_cert view shape traceOracle
  have statics := staticOpeningsStage_cert staticOracle
  Stage.Cert.of_inputs
    (fun x d tr => by
      rw [show (rv64iCommittedTailStage admitted view shape bitsOf staticOf traceOracle
        staticOracle).script x = rv64iCommittedTail admitted view shape bitsOf staticOf
          traceOracle staticOracle x from rfl, rv64iCommittedTail_eq_bind]
      exact eval_bind_keeps (read.keeps _ d)
        (fun _ => eval_bind_keeps (memoryImage_keeps _ staticOf _ d)
          fun _ => eval_bind_keeps (value.keeps _ d) fun _ => eval_bind_keeps (bytecode.keeps _ d)
            fun _ => eval_bind_keeps (cycles.keeps _ d) fun _ => eval_bind_keeps (opening.keeps _ d)
              fun _ => eval_bind_keeps (statics.keeps _ d) fun _ _ => rfl) tr)
    (fun _ _ pre => completeAt_rv64iCommittedTail view shape traceOracle staticOracle agrees
      encodes pre)
    (soundAt_rv64iCommittedTail view shape traceOracle staticOracle agrees encodes)
    fun path => (read.sum_errThen_le (image.sum_errThen_le (value.sum_errThen_le
      (bytecode.sum_errThen_le (cycles.sum_errThen_le (opening.sum_errThen_le
        statics.sum_errThenOutput_le))))) path).trans_eq
          (by simp only [rv64iCommittedTailStage, add_assoc])

end BinaryJoltQed.Piop.Stages
