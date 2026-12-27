import BinaryJoltQed.Piop.Stages.Memory.BlockCommitted
import BinaryJoltQed.Piop.Stages.Ports.ReadCert
import BinaryJoltQed.Piop.Stages.Ports.ValueCert
import BinaryJoltQed.Piop.Stages.Tail.CommittedCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.Halt
import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.Tail

/-!
# Toward the certificate of the committed `RV64I_Zicclsm` tail

This file proves the parts of the certificate of `zicclsmCommittedTailStage`
(`Piop/Stages/Zicclsm/Committed/Tail.lean`) that differ from the public mask-2 tail:

* `memory.image` carries the input claims of `memory.value` with port writes at the initial
  memory `ι = RamInitialInput + v`. At the true image value these are the input claims of the
  public `memory.value` with port writes at `ι = M̃₀(a_ram, p)`, when the key's image plus the
  statement's input words is the initial memory of the RV64I record (`ZicclsmImageMatches`,
  `zicclsmImageCarried_true_iff`). The public read-to-value seam then applies unchanged.
  `ZicclsmImageMatches` holds on the honest mask-2 key when `adm` admits the statement of the
  RV64I record (`zicclsmImageMatches_of_encodes`).
* The input claims of committed mask-2 `memory.bytecode` at the tail are the public mask-2
  claims other than `κ` and the claimed halt (`zicclsmCommittedTailBytecode_iff`), on the honest
  key (`zicclsmCommittedInputHolds_iff`).
* The tail keeps the committed data on every transcript (`zicclsmCommittedTail_keeps`), and the
  error of every path is at most the sum of the stage errors (`zicclsmCommittedTail_sum_err_le`).

## Main definitions

* `zicclsmImageCarried`: the claim that `memory.image` carries.
* `ZicclsmImageMatches`: the key's image and the statement's inputs give the initial memory.

## Main statements

* `zicclsmImageCarried_iff`, `zicclsmImageCarried_true_iff`: the carried claim at the sent and
  at the true image value.
* `zicclsmTrueImageEval_eq_imageRam`, `zicclsmImageMatches_of_encodes`: on the honest key the
  true image value is the initial image, and `ZicclsmImageMatches` holds.
* `zicclsmCommittedTailBytecode_iff`, `zicclsmCommittedBytecodeInput_of`: the input claims of
  committed mask-2 `memory.bytecode` with the claimed halt in place of `κ`.
* `zicclsmCommittedTail_keeps`, `zicclsmCommittedTail_sum_err_le`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 28-269) passes the
  output of `memory.image` to `memory.value` (lines 81-104).
* `crates/binary-jolt-verifier/src/claims/val_evaluation.rs:251-284`
  (`RamValEvaluationSymbolic::input_expression`): `RamInitialInput + RamInitialImage` is added to
  both RAM claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

variable {O : OracleBundle} {admitted : Admitted} (adm : ZicclsmAdmitted)
  (hL : adm.layout = admitted.layout)

/-! ## The claim that `memory.image` carries -/

section Image

variable (bitsOf : O.Data → BitTable admitted)
  (H : PortMemoryHooks O admitted.logKRam admitted.logT)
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
      d) ∈ valuePortsInputLanguageAt bitsOf H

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
    valuePortsInputLanguageAt bitsOf H) (hm d (zicclsmImageInputOf adm hL y)))

variable {adm hL}

/-- **For an honest mask-2 key, the true image value is the initial image of the RV64I record
of the same statement** read at `(a_ram, r_bit)`, the mask-2 form of
`trueImageEval_eq_imageRam`: the image face holds word `j` of the window at row `j / 4`, word
`j % 4` (`StaticEncodesZicclsm.image`), and the image words of the statement lie in the window
(`Admitted.imageRam_eq_zero`). The key writes the image words so
(`crates/binary-jolt-prover/src/key.rs:475-480`). -/
theorem zicclsmTrueImageEval_eq_imageRam
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (same : adm.statement = admitted.statement)
    (x : ImageInput (adm.onLayout admitted hL).committedMeta) (d : O.Data) :
    trueImageEval _ (staticOf d) x =
      twoPartValue x.aRam x.rBit fun k i => Tables.wordBit (admitted.imageRam k) i := by
  have hs : (adm.onLayout admitted hL).committedMeta.imageStart = admitted.program.imageStart :=
    congrArg (·.program.imageStart) same
  have hm : 2 + (adm.onLayout admitted hL).committedMeta.shape.rowBits .image =
      admitted.program.logImageWords :=
    (Nat.add_sub_cancel' (adm.onLayout admitted hL).committedMeta.imageGeTwo).trans
      (congrArg (·.program.logImageWords) same)
  have hw (n : ℕ) : statementImageWord adm.statement n = admitted.imageWord n := by
    rw [same]
    rfl
  have off (j : Fin (2 ^ (2 + (adm.onLayout admitted hL).committedMeta.shape.rowBits .image))) :
      admitted.program.imageStart + j.val < 2 ^ admitted.logKRam := by
    have := j.isLt
    rw [hm] at this
    have := admitted.imageInRam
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
    simp [mleAt, Tables.wordBit, ofBool]
  · rw [shiftTable, hs, dite_eq_left_of_eq_true (eq_true (off j))]
    simp only [imageWordTable, Tables.wordBit]
    congr 2
    funext i
    congr 1
    have hj : j.val / 4 < 2 ^ (adm.onLayout admitted hL).committedMeta.shape.rowBits .image :=
      (Nat.div_lt_iff_lt_mul (by norm_num)).mpr (by
        have := lt_of_lt_of_eq j.isLt
          (pow_add 2 2 ((adm.onLayout admitted hL).committedMeta.shape.rowBits .image))
        rw [show (2 : ℕ) ^ 2 = 4 from rfl] at this
        exact lt_of_lt_of_eq this (mul_comm _ _))
    refine (encodes.image d (Tables.slice j 2 _) (Tables.slice j 0 2) i).trans ?_
    rw [hw, congrArg (·.program.imageStart) same]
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
    (same : adm.statement = admitted.statement) : ZicclsmImageMatches adm hL staticOf := by
  have hio : adm.io = admitted.io := by
    have h := adm.ioOf
    rw [same, admitted.ioOf] at h
    exact (Except.ok.inj h).symm
  have hin : (adm.onLayout admitted hL).committedMeta.inputWord =
      admitted.committedMeta.inputWord := by
    funext k
    simp only [CommittedMeta.inputWord, ZicclsmAdmitted.committedMeta, Admitted.committedMeta,
      ZicclsmAdmitted.onLayout, hio, same]
  intro d x
  rw [initialMemoryAt_eq_input_add_image admitted, zicclsmTrueImageEval_eq_imageRam encodes same]
  simp only [inputMemoryAtMeta, hin]
  rfl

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
  (endpointClaims : Endpoints G.Field → Fin ports → TensorClaim view)
  (H : PortMemoryHooks O admitted.logKRam admitted.logT)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)
  (traceOracle : TraceOracle view) (staticOracle : StaticFaceOracle staticOf)

/-- **The committed mask-2 tail keeps the committed data** on every transcript, on the honest
key: so does each of its seven stages. -/
theorem zicclsmCommittedTail_keeps
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf)
    (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data)
    (tr : OracleTranscript (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf
      H pubOf table staticOf traceOracle staticOracle).spec) :
    (((zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table staticOf
      traceOracle staticOracle).script x).eval d tr).2.2 = d := by
  rw [show (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table
      staticOf traceOracle staticOracle).script x = zicclsmCommittedTail view adm hL mirror G
        endpointClaims bitsOf H pubOf table staticOf traceOracle staticOracle x from rfl,
    zicclsmCommittedTail_eq_bind]
  exact eval_bind_keeps ((memoryReadPortsStage_cert H _ bitsOf).keeps _ d)
    (fun _ => eval_bind_keeps (memoryImage_keeps _ staticOf _ d)
      fun _ => eval_bind_keeps ((memoryValuePortsStageAt_cert admitted bitsOf H id).keeps _ d)
        fun _ => eval_bind_keeps ((memoryBytecodeZicclsmCommittedStage_cert
          (adm.onLayout admitted hL) bitsOf G pubOf table encodes).keeps _ d)
          fun _ => eval_bind_keeps ((cycleReductionStage_cert view _).keeps _ d)
            fun _ => eval_bind_keeps ((columnOpeningStage_cert view _ traceOracle).keeps _ d)
              fun _ => eval_bind_keeps ((staticOpeningsStage_cert staticOracle).keeps _ d)
                fun _ _ => rfl) tr

/-- **The error of every path is at most the stage bound** `zicclsmCommittedTailStage_errBound`,
on the honest key: each stage charges at most its bound on its part of the path. -/
theorem zicclsmCommittedTail_sum_err_le
    (encodes : StaticEncodesZicclsm (adm.onLayout admitted hL) staticOf) :
    ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (zicclsmCommittedTailStage view adm hL mirror G
        endpointClaims bitsOf H pubOf table staticOf traceOracle staticOracle).spec path,
        (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table
          staticOf traceOracle staticOracle).err c ≤
      (zicclsmCommittedTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table staticOf
        traceOracle staticOracle).errBound := fun path =>
  ((memoryReadPortsStage_cert H _ bitsOf).sum_errThen_le
    ((memoryImageBase_cert _ staticOf).sum_errThen_le
      ((memoryValuePortsStageAt_cert admitted bitsOf H id).sum_errThen_le
        ((memoryBytecodeZicclsmCommittedStage_cert (adm.onLayout admitted hL) bitsOf G pubOf table
          encodes).sum_errThen_le ((cycleReductionStage_cert view _).sum_errThen_le
            ((columnOpeningStage_cert view _ traceOracle).sum_errThen_le
              (staticOpeningsStage_cert staticOracle).sum_errThenOutput_le))))) path).trans_eq
    (by simp only [zicclsmCommittedTailStage, add_assoc])

end BinaryJoltQed.Piop.Stages
