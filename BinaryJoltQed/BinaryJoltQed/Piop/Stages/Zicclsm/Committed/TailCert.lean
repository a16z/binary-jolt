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
`admitted` and `adm` admit the same statement and the static table is the honest key; that
proof does not exist yet, and this statement is unproved. The verifier adds the two to both RAM
claims of `memory.value`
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
  (endpointClaims : Endpoints (ZicclsmPortPoints admitted) G.Field → Fin ports →
    TensorClaim view)
  (H : PortMemoryHooks O admitted.logKRam admitted.logT) (plan : ZicclsmPortPlan adm.occupancy H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    O.Data → Fin (2 ^ adm.occupancy.dim s.1) → F128)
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

end BinaryJoltQed.Piop.Stages
