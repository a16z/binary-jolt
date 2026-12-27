import BinaryJoltQed.Piop.Stages.Memory.BlockCommitted
import BinaryJoltQed.Piop.Stages.Ports.ReadCert
import BinaryJoltQed.Piop.Stages.Ports.ValueCert
import BinaryJoltQed.Piop.Stages.Tail.CommittedCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.CycleClaims
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.Halt
import BinaryJoltQed.Piop.Stages.Zicclsm.TailCert

/-!
# The certificate of the committed `RV64I_Zicclsm` tail

This file certifies `zicclsmCommittedTailStage` (`Piop/Stages/Zicclsm/Committed/Tail.lean`). The
proof composes the seven stages as the public mask-2 tail does (`zicclsmTail_cert_of_sums`), and
the parts that differ from the public tail are:

* `memory.image` carries the input claims of `memory.value` with port writes at the initial
  memory `ι = RamInitialInput + v`. At the true image value these are the input claims of the
  public `memory.value` with port writes at `ι = M̃₀(a_ram, p)`, when the key's image plus the
  statement's input words is the initial memory of the RV64I record (`ZicclsmImageMatches`,
  `zicclsmImageCarried_true_iff`). The public read-to-value seam then applies unchanged.
* The input claims of committed mask-2 `memory.bytecode` at the tail are the public mask-2
  claims other than `κ` and the claimed halt (`zicclsmCommittedTailBytecode_iff`), on the honest
  key (`zicclsmCommittedInputHolds_iff`).
* Committed mask-2 `memory.bytecode` outputs its input record
  (`memoryBytecodeZicclsmCommittedStage_keeps`), and its input and output claims split as those
  of the public stage (`memoryBytecodeZicclsmCommittedStage_pre`, `_post`), with the face claim of
  the sent columns among the output claims; the static openings check it and the face claim of
  `memory.image`.
* The port members read the port values of the memory stages, so the sent `port_ra`, `port_wa`
  and port writes are read back from them as in the public tail.
* The tail keeps the committed data on every transcript (`zicclsmCommittedTail_keeps`), and the
  error of every path is at most the sum of the stage errors (`zicclsmCommittedTail_sum_err_le`).

## Main definitions

* `zicclsmImageCarried`: the claim that `memory.image` carries.
* `ZicclsmImageMatches`: the key's image and the statement's inputs give the initial memory.
* `ZicclsmCommittedTailLaterClaims`: the claims before the tail that `memory.read` does not read.

## Main statements

* `zicclsmImageCarried_iff`, `zicclsmImageCarried_true_iff`: the carried claim at the sent and
  at the true image value.
* `zicclsmTrueImageEval_eq_imageRam`, `zicclsmImageMatches_of_encodes`: on the honest key of the
  same statement, the true image value is the initial image, and `ZicclsmImageMatches` holds.
* `zicclsmCommittedTailBytecode_iff`, `zicclsmCommittedBytecodeInput_of`: the input claims of
  committed mask-2 `memory.bytecode` with the claimed halt in place of `κ`.
* `zicclsmCommittedTail_keeps`, `zicclsmCommittedTail_sum_err_le`.
* `completeAt_zicclsmCommittedTail`, `soundAt_zicclsmCommittedTail`: the tail is complete and
  sound at each input.
* `zicclsmCommittedTail_cert`: the tail is certified, with the error
  `zicclsmCommittedTailStage_errBound`, under the hypotheses of the public mask-2 tail, the honest
  key (`StaticEncodesZicclsm`) and `ZicclsmImageMatches`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 28-268) passes the
  output of `memory.image` to `memory.value` (lines 81-104).
* `crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284`
  (`RamValEvaluationSymbolic::input_expression`): `RamInitialInput + RamInitialImage` is added to
  both RAM claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier (Admitted wordCount wordLE)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

variable {O : OracleBundle} {admitted : Admitted} (adm : ZicclsmAdmitted)
  (hL : adm.layout = admitted.layout)

/-! ## The claim that `memory.image` carries -/

section Image

variable (bitsOf : O.Data → BitTable admitted)
  (H : PortMemoryHooks O admitted.memoryView.logKRam admitted.memoryView.logT)
  (staticOf : O.Data → StaticTable (adm.onLayout admitted hL).committedMeta.shape)

/-- **The key's image and the statement's input words give the initial memory of the RV64I
record**: at every point `(a_ram, p)`, `RamInitialInput(a_ram, p)` from the committed metadata
plus the true image value of the static table is `M̃₀(a_ram, p)` of `admitted`. It holds when
`admitted` and `adm` admit the same statement and the static table is the honest key
(`zicclsmImageMatches_of_encodes`). The verifier adds the two to both RAM claims of
`memory.value`
(`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284`), with `RamInitialInput` of
`crates/binary-jolt-verifier/src/public/ram_init.rs::evaluate` (lines 10-17). -/
def ZicclsmImageMatches : Prop :=
  ∀ d (x : ImageInput (adm.onLayout admitted hL).committedMeta),
    inputMemoryAtMeta (adm.onLayout admitted hL).committedMeta x.aRam x.rBit +
        trueImageEval _ (staticOf d) x =
      initialMemoryAt (admitted := admitted) x.aRam x.rBit

/-- **The claim that `memory.image` carries**: the input claims of `memory.value` with port
writes at the image value `v`, the identities with port writes of the value claims of
`memory.read` at `ι = RamInitialInput(a_ram, p) + v`. It is irreducible, so that matching the
tail against the certificate of `memory.image` does not unfold it. -/
@[irreducible] def zicclsmImageCarried {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) :
    ImageInput (adm.onLayout admitted hL).committedMeta → F128 → O.Data → Prop :=
  fun _ v d => ((valueInputOfRead y.openings,
    inputMemoryAtMeta (adm.onLayout admitted hL).committedMeta y.openings.aRam y.openings.p + v),
      d) ∈ valuePortsInputLanguageAt (mem := admitted) bitsOf H

variable {hasStore : Bool} {accessors writers : ℕ}

/-- **The carried claim at the sent value is the input claim of `memory.value`** at the value
view `zicclsmValueViewOfImage`. -/
theorem zicclsmImageCarried_iff (y : ReadPortsOutput admitted hasStore accessors writers)
    (v : ImageOutput (adm.onLayout admitted hL).committedMeta) (d : O.Data) :
    zicclsmImageCarried adm hL bitsOf H y v.input v.claim d ↔
      (memoryValuePortsStageAt admitted bitsOf H id).Pre
        (zicclsmValueViewOfImage adm hL y v) d := by
  rw [zicclsmImageCarried]
  exact Iff.rfl

/-- **At the true image value the carried claim is the input claim of the public `memory.value`
with port writes** at the value claims of `memory.read`, when the key's image and the statement's
inputs give the initial memory (`ZicclsmImageMatches`). -/
theorem zicclsmImageCarried_true_iff (hm : ZicclsmImageMatches adm hL staticOf)
    (y : ReadPortsOutput admitted hasStore accessors writers) (d : O.Data) :
    zicclsmImageCarried adm hL bitsOf H y (zicclsmImageInputOf adm hL y)
        (trueImageEval _ (staticOf d) (zicclsmImageInputOf adm hL y)) d ↔
      (memoryValuePortsStage admitted bitsOf H).Pre (valueInputOfRead y.openings) d := by
  rw [zicclsmImageCarried]
  exact iff_of_eq (congrArg (fun ι => ((valueInputOfRead y.openings, ι), d) ∈
    valuePortsInputLanguageAt (mem := admitted) bitsOf H) (hm d (zicclsmImageInputOf adm hL y)))

variable {adm hL staticOf}

/-- **For an honest mask-2 key, the true image value is the initial image of the RV64I record
of the same statement** read at `(a_ram, r_bit)`, the mask-2 form of
`trueImageEval_eq_imageRam`: the image face holds word `j` of the window at row `j / 4`, word
`j % 4` (`StaticEncodesZicclsm.image`), and the image words of the statement lie in the window
(`Admitted.imageRam_eq_zero`). The key writes the image words so
(`crates/binary-jolt-prover/src/key.rs:475-480`). -/
theorem zicclsmTrueImageEval_eq_imageRam
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (same : adm.statement.program.lowestAddress = admitted.program.lowestAddress ∧
      adm.statement.program.image = admitted.program.image ∧
      adm.statement.memoryLayout = admitted.statement.memoryLayout ∧
      adm.statement.inputs = admitted.statement.inputs ∧
      adm.statement.outputs = admitted.statement.outputs)
    (x : ImageInput (adm.onLayout admitted hL).committedMeta) (d : O.Data) :
    trueImageEval _ (staticOf d) x =
      twoPartValue x.aRam x.rBit fun k i => Tables.wordBit (admitted.imageRam k) i := by
  have hs : (adm.onLayout admitted hL).committedMeta.imageStart = admitted.program.imageStart :=
    show Verifier.imageStartOf adm.statement.program.lowestAddress adm.statement.program.image =
        Verifier.imageStartOf admitted.program.lowestAddress admitted.program.image by
      rw [same.1, same.2.1]
  have hs' : (adm.onLayout admitted hL).committedMeta.imageStart =
      (adm.onLayout admitted hL).statement.program.imageStart := rfl
  have hm : 2 + (adm.onLayout admitted hL).committedMeta.shape.rowBits .image =
      admitted.program.logImageWords :=
    (Nat.add_sub_cancel' (adm.onLayout admitted hL).committedMeta.imageGeTwo).trans
      (congrArg Verifier.logImageWordsOf same.2.1)
  have hw (n : ℕ) :
      statementImageWord (adm.onLayout admitted hL).statement n = admitted.imageWord n := by
    simp only [statementImageWord, Verifier.Admitted.imageWord, ZicclsmAdmitted.onLayout, same.2.1]
    rfl
  have off (j : Fin (2 ^ (2 + (adm.onLayout admitted hL).committedMeta.shape.rowBits .image))) :
      (adm.onLayout admitted hL).committedMeta.imageStart + j.val <
        2 ^ Tables.logKRam (adm.onLayout admitted hL).committedMeta.widths := by
    have hj : j.val < 2 ^ (adm.onLayout admitted hL).committedMeta.logImageWords :=
      lt_of_lt_of_eq j.isLt
        (congrArg (2 ^ ·) (Nat.add_sub_cancel' (adm.onLayout admitted hL).committedMeta.imageGeTwo))
    have := (adm.onLayout admitted hL).committedMeta.imageInRam
    omega
  rw [trueImageEval, ← mleAt_mleAt, mleAt]
  refine Fintype.sum_of_injective (fun j => ⟨_, off j⟩) (fun a b h => Fin.ext ?_) _ _
    (fun k hk => ?_) fun j => ?_
  · have := congrArg Fin.val h
    simp only at this
    omega
  · rw [admitted.imageRam_eq_zero k fun ⟨h₁, h₂⟩ =>
      hk ⟨⟨k.val - admitted.program.imageStart, by rw [hm]; omega⟩,
        Fin.ext (by simp only; omega)⟩]
    simp [mleAt, Tables.wordBit, Tables.ofBool]
  · rw [shiftTable, dite_eq_left_of_eq_true (eq_true (off j))]
    simp only [imageWordTable, Tables.wordBit]
    congr 2
    funext i
    congr 1
    have hj : j.val / 4 <
        2 ^ ((adm.onLayout admitted hL).committedMeta.shape.logImageWords - 2) :=
      (Nat.div_lt_iff_lt_mul (by norm_num)).mpr (by
        have := lt_of_lt_of_eq j.isLt
          (pow_add 2 2 ((adm.onLayout admitted hL).committedMeta.shape.rowBits .image))
        rw [show (2 : ℕ) ^ 2 = 4 from rfl] at this
        exact lt_of_lt_of_eq this (mul_comm _ _))
    refine (encodes.image d (Tables.slice j 2 _) (Tables.slice j 0 2) i).trans ?_
    rw [hw]
    refine congrArg (fun n => (admitted.imageWord n).toBitVec.getLsbD i.val) ?_
    simp only [Tables.slice, Nat.reducePow, Nat.div_one, Nat.mod_eq_of_lt hj]
    omega

/-- **The key's image and the statement's inputs give the initial memory**
(`ZicclsmImageMatches`) when the static table is the honest mask-2 key and `adm` admits the
statement of `admitted`: the input words of the committed metadata are those of `admitted`, the
true image value is its initial image (`zicclsmTrueImageEval_eq_imageRam`), and
`M̃₀ = RamInitialInput + RamInitialImage` (`initialMemoryAt_eq_input_add_image`).
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284` adds the two terms. -/
theorem zicclsmImageMatches_of_encodes
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (same : adm.statement.program.lowestAddress = admitted.program.lowestAddress ∧
      adm.statement.program.image = admitted.program.image ∧
      adm.statement.memoryLayout = admitted.statement.memoryLayout ∧
      adm.statement.inputs = admitted.statement.inputs ∧
      adm.statement.outputs = admitted.statement.outputs) : ZicclsmImageMatches adm hL staticOf := by
  have hio : adm.io = admitted.io := by
    have h := adm.ioOf
    rw [same.2.2.1, same.2.2.2.1, same.2.2.2.2, admitted.ioOf] at h
    exact (Except.ok.inj h).symm
  have hin : (adm.onLayout admitted hL).committedMeta.inputWord =
      admitted.committedMeta.inputWord := by
    funext k
    show (if adm.io.inputIndex ≤ k ∧ k < adm.io.inputIndex + wordCount adm.statement.inputs then
        wordLE adm.statement.inputs (k - adm.io.inputIndex) else 0) =
      (if admitted.io.inputIndex ≤ k ∧ k < admitted.io.inputIndex +
          wordCount admitted.statement.inputs then
        wordLE admitted.statement.inputs (k - admitted.io.inputIndex) else 0)
    rw [hio, same.2.2.2.1]
  intro d x
  refine Eq.trans ?_ (initialMemoryAt_eq_input_add_image admitted x.aRam x.rBit).symm
  exact congrArg₂ (· + ·) (congrArg (fun W : ℕ → UInt64 => twoPartValue x.aRam x.rBit
    fun k i => Tables.wordBit (W k.val).toBitVec i) hin)
    (zicclsmTrueImageEval_eq_imageRam encodes same x d)

end Image

/-! ## The input claims of committed `memory.bytecode` -/

variable {view : TableView admitted O} {PortIn : Type} (bitsOf : O.Data → BitTable admitted)
  {staticOf : O.Data → StaticTable (adm.onLayout admitted hL).committedMeta.shape}

/-- **The input claims of committed mask-2 `memory.bytecode` at the tail** are, on the honest
key, the claims of the public mask-2 stage other than `κ` and the claimed halt
(`zicclsmCommittedInputHolds_iff`): the tail replaces the claim of `κ` by `FinalRowHalts`. -/
theorem zicclsmCommittedTailBytecode_iff
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (x : ZicclsmTailInput view adm.occupancy PortIn) {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa)
    (d : O.Data) :
    ZicclsmCommittedBytecode.InputHolds (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d)
        (staticOf d) ↔
      (∀ t, t ≠ .inl .kappa →
        ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
          ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t) ∧
        Constraints.Run.FinalRowHalts zicclsmConfiguration (adm.onLayout admitted hL).widths
          (adm.onLayout admitted hL).pub adm.statement.panic :=
  zicclsmCommittedInputHolds_iff encodes _ d

/-- **The input claims of committed mask-2 `memory.bytecode` hold** at the outputs `y` of
`memory.read` and `z` of `memory.value` when the terms of the read group and of the value group
are true there (which those two stages leave), the other terms other than `κ` are true and the
final row is the claimed halt. -/
theorem zicclsmCommittedBytecodeInput_of
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (x : ZicclsmTailInput view adm.occupancy PortIn) {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa)
    (d : O.Data)
    (left : ∀ t,
      ZicclsmBytecode.group t = some .read ∨ ZicclsmBytecode.group t = some .value →
      ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
        ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t)
    (rest : ∀ t,
      ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
      t ≠ .inl .kappa →
      ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
        ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t)
    (halts : Constraints.Run.FinalRowHalts zicclsmConfiguration (adm.onLayout admitted hL).widths
      (adm.onLayout admitted hL).pub adm.statement.panic) :
    ZicclsmCommittedBytecode.InputHolds (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d)
      (staticOf d) := by
  refine (zicclsmCommittedTailBytecode_iff adm hL bitsOf encodes x y z d).mpr
    ⟨fun t hk => ?_, halts⟩
  by_cases hr : ZicclsmBytecode.group t = some .read
  · exact left t (Or.inl hr)
  by_cases hv : ZicclsmBytecode.group t = some .value
  · exact left t (Or.inr hv)
  exact rest t hr hv hk

/-! ## The data and the error -/

variable (view) (mirror : MirrorSet admitted.widths) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) {ports : ℕ}
  (endpointClaims : Endpoints counts (ZicclsmPortPoints admitted) G.Field → Fin ports →
    TensorClaim view)
  (H : PortMemoryHooks O admitted.memoryView.logKRam admitted.memoryView.logT)
  (plan : ZicclsmPortPlan adm.occupancy H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : G.DrawnTables O (ZicclsmPortPoints admitted))
  (traceOracle : TraceOracle view) (staticOracle : StaticFaceOracle staticOf)

/-- The public data of the port members, with the port values of the memory stages. -/
local notation "pubZ" => zicclsmPortPublics (hasStore := adm.occupancy.hasStore) plan pubOf

/-- **The committed mask-2 tail keeps the committed data** on every transcript, on the honest
key: so does each of its seven stages. -/
theorem zicclsmCommittedTail_keeps
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data)
    (tr : OracleTranscript (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf
      H plan pubOf table staticOf traceOracle staticOracle).spec) :
    (((zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      staticOf traceOracle staticOracle).script x).eval d tr).2.2 = d := by
  rw [show (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      staticOf traceOracle staticOracle).script x = zicclsmCommittedTail view adm hL mirror G
        endpointClaims bitsOf H plan pubOf table staticOf traceOracle staticOracle x from rfl,
    zicclsmCommittedTail_eq_bind]
  exact eval_bind_keeps ((memoryReadPortsStage_cert H _ bitsOf).keeps _ d)
    (fun _ => eval_bind_keeps (memoryImage_keeps _ staticOf _ d)
      fun _ => eval_bind_keeps ((memoryValuePortsStageAt_cert admitted bitsOf H id).keeps _ d)
        fun _ => eval_bind_keeps ((memoryBytecodeZicclsmCommittedStage_cert
          (adm.onLayout admitted hL) bitsOf G ZicclsmPortInput.points pubZ table
            encodes).keeps _ d)
          fun _ => eval_bind_keeps ((cycleReductionStage_cert view _).keeps _ d)
            fun _ => eval_bind_keeps ((columnOpeningStage_cert view _ traceOracle).keeps _ d)
              fun _ => eval_bind_keeps ((staticOpeningsStage_cert staticOracle).keeps _ d)
                fun _ _ => rfl) tr

/-- **The error of every path is at most the stage bound** `zicclsmCommittedTailStage_errBound`,
on the honest key: each stage charges at most its bound on its part of the path. -/
theorem zicclsmCommittedTail_sum_err_le
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf) :
    ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (zicclsmCommittedTailStage view adm hL mirror G
        endpointClaims bitsOf H plan pubOf table staticOf traceOracle staticOracle).spec path,
        (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
          staticOf traceOracle staticOracle).err c ≤
      (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
        staticOf traceOracle staticOracle).errBound := fun path =>
  ((memoryReadPortsStage_cert H _ bitsOf).sum_errThen_le
    ((memoryImageBase_cert _ staticOf).sum_errThen_le
      ((memoryValuePortsStageAt_cert admitted bitsOf H id).sum_errThen_le
        ((memoryBytecodeZicclsmCommittedStage_cert (adm.onLayout admitted hL) bitsOf G
          ZicclsmPortInput.points pubZ table encodes).sum_errThen_le
          ((cycleReductionStage_cert view _).sum_errThen_le
            ((columnOpeningStage_cert view _ traceOracle).sum_errThen_le
              (staticOpeningsStage_cert staticOracle).sum_errThenOutput_le))))) path).trans_eq
    (by simp only [zicclsmCommittedTailStage, add_assoc])

/-! ## Committed mask-2 `memory.bytecode` at the tail -/

section Bytecode

variable (A : ZicclsmAdmitted) (bitsA : O.Data → A.layout.BitTable)
  (staticA : O.Data → StaticTable A.committedMeta.shape) {P : Type}
  (GA : Geometry A.occupancy counts) {K : Type} [Inhabited K] (keyOf : P → K)
  (pubA : P → (s : OccupiedSlot A.occupancy) →
    Publics (A.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tableA : GA.DrawnTables O K)

/-- **The draw of `ρ_col` passes on the input record** of the batch output. -/
theorem zicclsmStaticColDrawStage_keeps {E : Type} (EPost : E → O.Data → Prop) :
    (zicclsmStaticColDrawStage A bitsA staticA EPost).Keeps (fun y => y.1.input)
      fun y => y.1.input := by
  rintro _ _ ⟨_, ⟨⟩⟩
  rfl

/-- **Committed mask-2 `memory.bytecode` passes on its input record**: the draws of `γ` and of
the port parameters keep it beside the drawn values, the batch, alone or with the port members,
builds its output record from it, and the draw of `ρ_col` passes that record on. -/
theorem memoryBytecodeZicclsmCommittedStage_keeps :
    (memoryBytecodeZicclsmCommittedStage A bitsA staticA GA keyOf pubA tableA).Keeps Prod.fst
      fun b => b.1.input := by
  unfold memoryBytecodeZicclsmCommittedStage memoryBytecodeZicclsmCommittedHostedStage
    memoryBytecodeZicclsmCommittedPlainStage
  split
  · exact Stage.Keeps.seq (drawStage_keeps Prod.fst) (Stage.Keeps.seq
      (drawStage_keeps (fun x => x.claims.1)) (Stage.Keeps.seq
        ((zicclsmCommittedHostedBatch A bitsA staticA GA keyOf pubA tableA).stageWithSide_keeps
          (hostExtendSide (zicclsmCommittedMirror A bitsA staticA id id fun _ => rfl))
          (f := fun w => w.1.claims.1) (g := fun b => b.1.input) fun _ _ _ _ _ => rfl)
        (zicclsmStaticColDrawStage_keeps A bitsA staticA _) fun _ => rfl) fun _ => rfl)
      fun _ => rfl
  · exact Stage.Keeps.seq (drawStage_keeps Prod.fst) (Stage.Keeps.seq
      ((zicclsmCommittedBatch A bitsA staticA (PortIn := P)
        (fun y => (y, ZicclsmBytecode.noEndpoints (K := K) (Field := GA.Field)))
          Prod.fst).stageWithSide_keeps
        (zicclsmCommittedMirror A bitsA staticA _ Prod.fst fun _ => rfl)
        (f := fun w => w.claims.1) (g := fun b => b.1.input) fun _ _ _ _ _ => rfl)
      (zicclsmStaticColDrawStage_keeps A bitsA staticA _) fun _ => rfl) fun _ => rfl

/-- **The input claims of committed mask-2 `memory.bytecode`**, with and without a family: the
input claims of the committed batch, the bytecode mirror claim at `r₃` and, with a family, the
port claims. -/
theorem memoryBytecodeZicclsmCommittedStage_pre (x : ZicclsmBytecodeInput A) (p : P)
    (d : O.Data) :
    (memoryBytecodeZicclsmCommittedStage A bitsA staticA GA keyOf pubA tableA).Pre (x, p) d ↔
      (ZicclsmCommittedBytecode.InputHolds x (bitsA d) (staticA d) ∧
          BytecodeMirrorRestricted A.layout x.r₃ (bitsA d)) ∧
        (A.occupancy.any = true → PortGapsVanish A GA keyOf pubA tableA p d) := by
  cases h : A.occupancy.any
  · rw [memoryBytecodeZicclsmCommittedStage_of_any_eq_false A bitsA staticA GA keyOf pubA tableA
      h]
    exact ⟨fun ⟨a, _⟩ => ⟨a, nofun⟩, fun ⟨a, _⟩ => ⟨a, trivial⟩⟩
  · rw [memoryBytecodeZicclsmCommittedStage_of_any A bitsA staticA GA keyOf pubA tableA h]
    exact ⟨fun ⟨a, b⟩ => ⟨a, fun _ => b⟩, fun ⟨a, b⟩ => ⟨a, b rfl⟩⟩

/-- **The output claims of committed mask-2 `memory.bytecode`**, with and without a family: the
address claim with the folds of the sent columns, the face claim and the bytecode mirror claim at
`a_bc` (`ZicclsmCommittedBytecode.Post`), and with a family the endpoint claims. -/
theorem memoryBytecodeZicclsmCommittedStage_post (b : ZicclsmCommittedOutput A)
    (e : Endpoints counts K GA.Field) (d : O.Data) :
    (memoryBytecodeZicclsmCommittedStage A bitsA staticA GA keyOf pubA tableA).Post (b, e) d ↔
      ZicclsmCommittedBytecode.Post bitsA staticA b d ∧
        (A.occupancy.any = true →
          (zicclsmPortModel A GA keyOf pubA tableA).EndpointsHold e d) := by
  cases h : A.occupancy.any
  · rw [memoryBytecodeZicclsmCommittedStage_of_any_eq_false A bitsA staticA GA keyOf pubA tableA
      h]
    exact ⟨fun ⟨a, _⟩ => ⟨a, nofun⟩, fun ⟨a, _⟩ => ⟨a, trivial⟩⟩
  · rw [memoryBytecodeZicclsmCommittedStage_of_any A bitsA staticA GA keyOf pubA tableA h]
    exact ⟨fun ⟨a, b⟩ => ⟨a, fun _ => b⟩, fun ⟨a, b⟩ => ⟨a, b rfl⟩⟩

end Bytecode

/-! ## The certificate -/

section Cert

variable (wOf : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex adm.occupancy counts) F128)
  (κ : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    MvPolynomial (DrawIndex adm.occupancy counts) F128)
  (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
  (κ_le : ∀ q s f, (κ q s f).totalDegree ≤ (G.drawn s f).toNat)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)

/-- The field tables at the port points: linear reads of the committed cells with weights and
constants that are polynomials in the port draw. -/
local notation "tableZ" => zicclsmPortDrawnTables view G wOf κ wOf_le κ_le

/-- The port claims of `reduce.cycles`. -/
local notation "claimsZ" => zicclsmDrawnEndpointClaims view G wOf order

/-- The cycle shape of the tail. -/
local notation "shapeZ" => zicclsmCycleShape adm.occupancy admitted mirror ports

/-- The committed mask-2 `memory.bytecode` of the tail. -/
local notation "bytecodeZ" => memoryBytecodeZicclsmCommittedStage (adm.onLayout admitted hL) bitsOf
  staticOf G ZicclsmPortInput.points pubZ tableZ

/-- **The claims before the committed mask-2 tail that `memory.read` does not read**: the terms
of `memory.bytecode` other than `κ` that no memory stage leaves, the bytecode mirror claim at
`r₃`, the claimed halt, with a family the port claims of `memory.bytecode` that read no port
value, and the claims of `reduce.cycles` that no stage of the tail leaves. -/
def ZicclsmCommittedTailLaterClaims (x : ZicclsmTailInput view adm.occupancy PortIn)
    (d : O.Data) : Prop :=
  (∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) t,
    ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
    t ≠ .inl .kappa →
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t) ∧
  BytecodeMirrorRestricted admitted x.r₃ (bitsOf d) ∧
  Constraints.Run.FinalRowHalts zicclsmConfiguration (adm.onLayout admitted hL).widths
    (adm.onLayout admitted hL).pub adm.statement.panic ∧
  (adm.occupancy.any = true → ∀ q, ZicclsmRouterPortClaims pubOf G tableZ x.ports q d) ∧
  ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) b,
    ZicclsmTailRouterClaims view (zicclsmCommittedCycleInputOf adm hL mirror G claimsZ x y z b)
      x.delta d

/-- The claims before the tail that `memory.read` does not read. -/
local notation "laterZ" => ZicclsmCommittedTailLaterClaims adm hL view bitsOf mirror G pubOf wOf κ
  wOf_le κ_le
  order

/-- **The committed mask-2 tail is complete** on the honest key, as `completeAt_zicclsmTail`
with `memory.image` after `memory.read`: at the true image value the carried claim is the input
claim of the public `memory.value` with port writes (`zicclsmImageCarried_true_iff`), and after
`memory.image` it is the input claim of `memory.value` at the sent value
(`zicclsmImageCarried_iff`). The input claims of committed `memory.bytecode` are the terms of
the tail input, the openings of the memory stages and the claimed halt
(`zicclsmCommittedTailBytecode_iff`); those of `reduce.cycles` are the claims that the earlier
stages leave (`zicclsmCommittedCycleInputClaims_iff`); the face claims that committed
`memory.bytecode` and `memory.image` leave are those that the static openings check. -/
theorem completeAt_zicclsmCommittedTail (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (hm : ZicclsmImageMatches adm hL staticOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    {x : ZicclsmTailInput view adm.occupancy PortIn} {d : O.Data}
    (pre : ZicclsmCommittedTailInputHolds view adm hL mirror G claimsZ bitsOf H pubOf tableZ x d) :
    CompleteAt (zicclsmCommittedTail view adm hL mirror G claimsZ bitsOf H plan pubOf tableZ
      staticOf traceOracle staticOracle x) d fun _ e => e = d ∧ True := by
  rw [zicclsmCommittedTail_eq_bind]
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindCompleteKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf) pre.read
    fun y post₁ keep₁ => ?_
  obtain ⟨value, ⟨⟨rs1, rs2, rd, ramRa⟩, ramPending⟩, ra, wa⟩ :=
    (memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mp post₁
  refine memoryImage_bindComplete _ staticOf (zicclsmImageCarried adm hL bitsOf H y)
    ((zicclsmImageCarried_true_iff adm hL bitsOf H staticOf hm y d).mpr value)
    fun v ⟨carried, image⟩ => ?_
  refine (memoryValuePortsStageAt_cert admitted bitsOf H id).bindCompleteKeeps
    (memoryValuePortsStageAt_keeps H bitsOf id)
    ((zicclsmImageCarried_iff adm hL bitsOf H y v d).mp carried) fun z post₂ keep₂ => ?_
  have hz : z.native.values =
      valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅ := post₂.1
  have values := (zicclsmPortInputOf_values_iff x.ports y z d (congrArg Prod.fst keep₂)
    (congrArg Prod.snd keep₂)).mpr ⟨⟨ra, wa⟩, post₂.2⟩
  rw [show z.native.aRam = y.openings.aRam from congrArg Prod.fst keep₂,
    show z.native.p = y.openings.p from congrArg Prod.snd keep₂,
    show y.openings.p = slice x.x 0 6 from congrArg Prod.fst keep₁] at hz
  have holds : ∀ t, t ≠ .inl .kappa →
      ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
        ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t := by
    rintro (t | i) hk
    · cases t
      case rs1Ra =>
        exact rs1.trans (zicclsmTrueValue_rs1Ra hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rs2Ra =>
        exact rs2.trans (zicclsmTrueValue_rs2Ra hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaRead =>
        exact rd.trans (zicclsmTrueValue_rdWaRead hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaWrite =>
        exact (congrArg ValueValues.rdWa hz).trans (zicclsmTrueValue_rdWaWrite hpub
          (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6)).symm
      case store =>
        exact (congrArg ValueValues.store hz).trans (zicclsmTrueValue_store hpub
          (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6)).symm
      case kappa => exact absurd rfl hk
      all_goals exact pre.bytecode y z _ nofun nofun hk
    · exact pre.bytecode y z _ nofun nofun hk
  refine (memoryBytecodeZicclsmCommittedStage_cert (adm.onLayout admitted hL) bitsOf G
    ZicclsmPortInput.points pubZ tableZ encodes).bindCompleteKeeps
    (memoryBytecodeZicclsmCommittedStage_keeps (adm.onLayout admitted hL) bitsOf staticOf G
      ZicclsmPortInput.points pubZ tableZ)
    ((memoryBytecodeZicclsmCommittedStage_pre (adm.onLayout admitted hL) bitsOf staticOf G
      ZicclsmPortInput.points pubZ tableZ _ (zicclsmPortInputOf x.ports y z) d).mpr
      ⟨⟨(zicclsmCommittedTailBytecode_iff adm hL bitsOf encodes x y z d).mpr
          ⟨holds, pre.halts⟩, pre.bytecodeMirror⟩,
        (zicclsmPortClaims_iff plan pubOf G tableZ sums protects _ d).mpr
          ⟨fun any => pre.ports any _, values⟩⟩) fun b post₃ keep₃ => ?_
  obtain ⟨⟨address, opening, pending⟩, endpoints⟩ :=
    (memoryBytecodeZicclsmCommittedStage_post (adm.onLayout admitted hL) bitsOf staticOf G
      ZicclsmPortInput.points pubZ tableZ b.1 b.2 d).mp post₃
  have pending' : BytecodeMirrorPending admitted x.r₃ b.1.aBc (bitsOf d) := by
    rw [show b.1.input = zicclsmBytecodeInputOf adm hL x y z from keep₃] at pending
    exact pending
  have ramPending' : RamMirrorPending admitted x.r₃ y.openings.aRam (bitsOf d) := by
    have h : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := ramPending
    rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁] at h
    exact h
  have cycles := (zicclsmCommittedCycleInputClaims_iff mirror claimsZ (agrees d) keep₃).mpr
    ⟨pre.cycles y z b,
      fun any => (zicclsmDrawnEndpointsHold_iff view G wOf κ wOf_le κ_le order b.2 d).mp
        (endpoints any),
      address, pending', ramRa, ramPending', congrArg ValueValues.ramRa hz,
      congrArg ValueValues.inc hz⟩
  refine (cycleReductionStage_cert view shapeZ).bindComplete cycles fun c post₄ => ?_
  refine (columnOpeningStage_cert view shapeZ traceOracle).bindComplete
    ((columnOpeningStage_pre view shapeZ traceOracle c d).mpr post₄) fun _ _ => ?_
  refine (staticOpeningsStage_cert staticOracle).bindComplete ⟨opening, image⟩ fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The committed mask-2 tail is sound** on the honest key, as `soundAt_zicclsmTail` with
`memory.image` after `memory.read` and the static openings at the end. Each claim is read by the
first stage that tests it: the value claims of `memory.read` by `memory.image` through the
carried claim (`zicclsmImageCarried_true_iff`), the bytecode terms other than `κ` and the claimed
halt by committed `memory.bytecode` (`zicclsmCommittedTailBytecode_iff`), the sent port values by
its port members (`zicclsmPortClaims_iff`, `zicclsmPortInputOf_values_iff`), the claims that the
memory stages leave by `reduce.cycles` (`zicclsmCommittedCycleInputClaims_iff`), and the two face
claims by the static openings. The claims that range over the outputs of the memory stages are
rebuilt from their instance at the actual outputs (`zicclsmBytecodeTerm_transport`,
`zicclsmCommittedTailRouterClaims_transport`). -/
theorem soundAt_zicclsmCommittedTail (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (hm : ZicclsmImageMatches adm hL staticOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G tableZ)
    (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    SoundAt (zicclsmCommittedTail view adm hL mirror G claimsZ bitsOf H plan pubOf tableZ
        staticOf traceOracle staticOracle x) d
      (ZicclsmCommittedTailInputHolds view adm hL mirror G claimsZ bitsOf H pubOf tableZ x d)
      (fun _ _ => True)
      (zicclsmCommittedTailStage view adm hL mirror G claimsZ bitsOf H plan pubOf tableZ staticOf
        traceOracle staticOracle).err := by
  rw [zicclsmCommittedTail_eq_bind]
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindScopeKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf) (frame := laterZ x d)
    (fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩) fun y keep₁ => ?_
  refine memoryImage_bindScope _ staticOf (zicclsmImageCarried adm hL bitsOf H y)
    (frame := UntouchedReadPortsClaims H adm.occupancy.hasStore bitsOf y d ∧ laterZ x d)
    (fun h => ⟨(memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mpr
      ⟨(zicclsmImageCarried_true_iff adm hL bitsOf H staticOf hm y d).mp h.1, h.2.1⟩, h.2.2⟩)
    fun v => ?_
  refine (memoryValuePortsStageAt_cert admitted bitsOf H id).bindScopeKeeps
    (memoryValuePortsStageAt_keeps H bitsOf id)
    (frame := v.opening.Holds staticOf d ∧
      UntouchedReadPortsClaims H adm.occupancy.hasStore bitsOf y d ∧ laterZ x d)
    (fun h => ⟨⟨(zicclsmImageCarried_iff adm hL bitsOf H y v d).mpr h.1, h.2.1⟩, h.2.2⟩)
    fun z keep₂ => ?_
  have hA : z.native.aRam = y.openings.aRam := congrArg Prod.fst keep₂
  have hp : z.native.p = slice x.x 0 6 :=
    (congrArg Prod.snd keep₂).trans (congrArg Prod.fst keep₁)
  refine (memoryBytecodeZicclsmCommittedStage_cert (adm.onLayout admitted hL) bitsOf G
    ZicclsmPortInput.points pubZ tableZ encodes).bindScopeKeeps
    (memoryBytecodeZicclsmCommittedStage_keeps (adm.onLayout admitted hL) bitsOf staticOf G
      ZicclsmPortInput.points pubZ tableZ)
    (frame := v.opening.Holds staticOf d ∧
      (y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable (bitsOf d))) ∧
        RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d)) ∧
      (z.native.values.ramRa =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa ∧
        z.native.values.inc =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.native.r₅).inc) ∧
      ∀ {hasStore : Bool} {accessors writers wa : ℕ}
        (y : ReadPortsOutput admitted hasStore accessors writers)
        (z : ValuePortsOutput admitted wa) b,
        ZicclsmTailRouterClaims view (zicclsmCommittedCycleInputOf adm hL mirror G claimsZ x y z b)
          x.delta d)
    (fun h => ?_) fun b keep₃ => ?_
  · obtain ⟨⟨⟨inputs, restricted⟩, portGaps⟩, image, ⟨ramRa, ramPending⟩,
      ⟨ramVal, inc⟩, router⟩ := And.imp_left (memoryBytecodeZicclsmCommittedStage_pre
        (adm.onLayout admitted hL) bitsOf staticOf G ZicclsmPortInput.points pubZ tableZ _ _ d).mp h
    obtain ⟨holds, halts⟩ :=
      (zicclsmCommittedTailBytecode_iff adm hL bitsOf encodes x y z d).mp inputs
    obtain ⟨routerPorts, values⟩ :=
      (zicclsmPortClaims_iff plan pubOf G tableZ sums protects _ d).mp portGaps
    obtain ⟨⟨ra, wa⟩, hwa⟩ := (zicclsmPortInputOf_values_iff x.ports y z d hA
      (congrArg Prod.snd keep₂)).mp values
    have rd := (holds (.inl .rdWaWrite) nofun).trans (zicclsmTrueValue_rdWaWrite hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6))
    have st := (holds (.inl .store) nofun).trans (zicclsmTrueValue_store hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6))
    have rs1 := (holds (.inl .rs1Ra) nofun).trans (zicclsmTrueValue_rs1Ra hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rs2 := (holds (.inl .rs2Ra) nofun).trans (zicclsmTrueValue_rs2Ra hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rdRead := (holds (.inl .rdWaRead) nofun).trans (zicclsmTrueValue_rdWaRead hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    refine ⟨And.intro ?_ hwa, image, ⟨⟨⟨rs1, rs2, rdRead, ramRa⟩, ramPending⟩, ra, wa⟩,
      fun _ _ t h₁ h₂ hk => zicclsmBytecodeTerm_transport t h₁ h₂ (holds t hk), restricted,
      halts, fun any q => routerFixed _ _ q d (routerPorts any), router⟩
    show z.native.values = valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅
    rw [hA, hp]
    exact congrArg₂ (fun a c => ValueValues.mk a c z.native.values.inc z.native.values.ramRa) rd
      st |>.trans (congrArg₂ (fun a c => ValueValues.mk _ _ a c) inc ramVal)
  refine (cycleReductionStage_cert view shapeZ).bindScope
    (frame := v.opening.Holds staticOf d ∧ b.1.opening.Holds staticOf d) (fun h => ?_)
    fun c => ?_
  · have parts := (zicclsmCommittedCycleInputClaims_iff mirror claimsZ (agrees d) keep₃).mp h.1
    have pending : BytecodeMirrorPending admitted b.1.input.r₃ b.1.aBc (bitsOf d) := by
      rw [show b.1.input = zicclsmBytecodeInputOf adm hL x y z from keep₃]
      exact parts.bytecodeMirror
    have ramMirror : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := by
      rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁]
      exact parts.ramMirror
    exact ⟨(memoryBytecodeZicclsmCommittedStage_post (adm.onLayout admitted hL) bitsOf staticOf G
        ZicclsmPortInput.points pubZ tableZ b.1 b.2 d).mpr ⟨⟨parts.address, h.2.2, pending⟩,
          fun any => (zicclsmDrawnEndpointsHold_iff view G wOf κ wOf_le κ_le order b.2 d).mpr
            (parts.endpoints any)⟩,
      h.2.1, ⟨parts.ramRaRead, ramMirror⟩, ⟨parts.ramRaVal, parts.inc⟩,
      fun _ _ _ => zicclsmCommittedTailRouterClaims_transport mirror claimsZ parts.router⟩
  refine (columnOpeningStage_cert view shapeZ traceOracle).bindScope
    (frame := v.opening.Holds staticOf d ∧ b.1.opening.Holds staticOf d)
    (fun h => ⟨(columnOpeningStage_pre view shapeZ traceOracle c d).mp h.1, h.2⟩) fun u => ?_
  refine (staticOpeningsStage_cert staticOracle).bindScope (frame := True)
    (fun h => ⟨columnOpeningStage_post_true view shapeZ traceOracle u d, h.1.2, h.1.1⟩)
    fun _ => ?_
  exact soundAt_output fun _ => ⟨trivial, trivial⟩

/-- **The certificate of the committed `RV64I_Zicclsm` tail**, with the error bound
`zicclsmCommittedTailStage_errBound`, the sum of the seven stage errors. Its hypotheses are those
of the public mask-2 tail (`zicclsmTail_cert_of_sums`): the trace view and the bit table read the
same committed data (`TableAgrees`), the public rows of the mask-2 layout are those of the
admitted statement, a store family is protected, which the verifier checks
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-54`), the port
products sum to the true port values (`ZicclsmPortSumsHold`) and the members that read no port
value read no port point (`ZicclsmRouterReadsNoPoints`); and two about the key: the static table
is the honest key (`StaticEncodesZicclsm`), and its image plus the statement's input words is the
initial memory (`ZicclsmImageMatches`). -/
theorem zicclsmCommittedTail_cert (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (hm : ZicclsmImageMatches adm hL staticOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G tableZ) :
    (zicclsmCommittedTailStage view adm hL mirror G claimsZ bitsOf H plan pubOf tableZ staticOf
      traceOracle staticOracle).Cert :=
  Stage.Cert.of_inputs
    (fun x d tr => zicclsmCommittedTail_keeps adm hL view bitsOf mirror G claimsZ H plan pubOf
      tableZ traceOracle staticOracle encodes x d tr)
    (fun _ _ pre => completeAt_zicclsmCommittedTail adm hL view bitsOf mirror G H plan pubOf
      traceOracle staticOracle wOf κ wOf_le κ_le order agrees hpub encodes hm protects sums pre)
    (soundAt_zicclsmCommittedTail adm hL view bitsOf mirror G H plan pubOf traceOracle
      staticOracle wOf κ wOf_le κ_le order agrees hpub encodes hm protects sums routerFixed)
    (zicclsmCommittedTail_sum_err_le adm hL view bitsOf mirror G claimsZ H plan pubOf tableZ
      traceOracle staticOracle encodes)

end Cert

end BinaryJoltQed.Piop.Stages
