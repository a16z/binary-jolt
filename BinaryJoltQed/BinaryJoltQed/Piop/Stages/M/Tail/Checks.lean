import BinaryJoltQed.Piop.Stages.M.Tail.Tail

/-!
# The verifier's checks on the RV64IM tail

This file states what the verifier checks on a full transcript of the RV64IM tail, in
transcript order, as `eval_rv64iTail` does for RV64I: the checks of each of the six stages, each
run on the input built from the tail input and the earlier outputs.

## Main definitions

* `rv64imTailTranscript`: a transcript of the tail from the six stage transcripts.

## Main statements

* `eval_rv64imTail`: the checks of the tail, stage by stage.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:42-54` runs `memory.read`, lines
  81-104 `memory.value` and lines 187-232 `memory.bytecode` with its hosted senders.
* `crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` runs `reduce.cycles`, lines
  119-143 `open.columns`, and lines 212-234 the auxiliary opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Piop.Integer (ExponentSchedule)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} (bview : BridgeView O) (certificate : PointerCertificateView bview)
  (view : TableView bview.admitted O) (shape : CycleBatchShape bview.admitted)
  {logBits : ℕ} (levels : ExponentSchedule logBits) (otherCount : ℕ)
  (family : (Fin otherCount → TensorClaim view) → MRecordOutput bview certificate →
    Fin (familySize shape) → TensorClaim view)
  (bitsOf : O.Data → BitTable bview.admitted) (oracle : TraceOracle view)
  (aux : AuxClaimOracle levels O)

/-- **The transcript of the RV64IM tail**: the transcripts of `memory.read` (`trRead`),
`memory.value` (`trValue`), `memory.bytecode` with the record reduction (`trBytecode`),
`reduce.cycles` (`trCycles`), `open.columns` (`trOpen`) and the auxiliary opening (`trAux`), in
order. -/
def rv64imTailTranscript
    (trRead : OracleTranscript (memoryReadStage bview.admitted bitsOf bview.bytecode.pub).spec)
    (trValue : OracleTranscript (memoryValueStage bview.admitted bitsOf bview.bytecode.pub).spec)
    (trBytecode : OracleTranscript (configuredBytecodeWithM bview certificate bitsOf).spec)
    (trCycles : OracleTranscript (cycleReductionStage view shape).spec)
    (trOpen : OracleTranscript (columnOpeningStage view shape oracle).spec)
    (trAux : OracleTranscript (auxOpeningStage levels aux).spec) :
    OracleTranscript (rv64imTailSpec bview certificate view shape levels bitsOf oracle aux) :=
  Generic.Transcript.append _ (fun _ => _) trRead <|
    Generic.Transcript.append _ (fun _ => _) trValue <|
      Generic.Transcript.append _ (fun _ => _) trBytecode <|
        Generic.Transcript.append _ (fun _ => _) trCycles <|
          Generic.Transcript.append _ (fun _ => _) trOpen <|
            Generic.Transcript.append _ (fun _ => _) trAux ⟨⟩

/-- **The verifier's checks on the RV64IM tail**, in transcript order, each stage on the input
built from the tail input `x` and the earlier outputs:

* `memory.read` at the slot's bit point and `r₃` (`eval_memoryRead`);
* `memory.value` at the output of `memory.read` (`eval_memoryValue`);
* `memory.bytecode` with the record reduction: the halt check on the configured rows, the round
  checks of the merged batch from `β_bc c_in + β_rec c_rec`, and the terminal check, whose record
  term is `mRecordTerminal` at the record point `ρ`;
* `reduce.cycles` at the cycle input, with the pointer claims of the reads at `ρ` among its
  tensor claims (`eval_cycleReduction`);
* the endpoint and opening checks of `open.columns` (`eval_columnOpeningStage`);
* the auxiliary opening's checks of the partials against the auxiliary oracle
  (`eval_auxOpening`), none when the schedule has one level.

The tail outputs nothing and keeps the committed data. -/
theorem eval_rv64imTail (x : MTailInput bview certificate view shape levels otherCount)
    (d : O.Data)
    (trRead : OracleTranscript (memoryReadStage bview.admitted bitsOf bview.bytecode.pub).spec)
    (trValue : OracleTranscript (memoryValueStage bview.admitted bitsOf bview.bytecode.pub).spec)
    (trBytecode : OracleTranscript (configuredBytecodeWithM bview certificate bitsOf).spec)
    (trCycles : OracleTranscript (cycleReductionStage view shape).spec)
    (trOpen : OracleTranscript (columnOpeningStage view shape oracle).spec)
    (trAux : OracleTranscript (auxOpeningStage levels aux).spec) :
    (rv64imTail bview certificate view shape levels otherCount family bitsOf oracle aux x).eval d
        (rv64imTailTranscript bview certificate view shape levels bitsOf oracle aux trRead trValue
          trBytecode trCycles trOpen trAux) =
      let read := ((memoryReadStage bview.admitted bitsOf bview.bytecode.pub).script
        (mReadInputOf x)).eval d trRead
      let value := ((memoryValueStage bview.admitted bitsOf bview.bytecode.pub).script
        (valueInputOfRead read.2.1.openings)).eval d trValue
      let bytecode := ((configuredBytecodeWithM bview certificate bitsOf).script
        (mBytecodeInputOf x read.2.1 value.2.1, (x.weights, x.record))).eval d trBytecode
      let cycles := ((cycleReductionStage view shape).script
        (mCycleInputOf family x read.2.1 value.2.1 bytecode.2.1)).eval d trCycles
      let opening := ((columnOpeningStage view shape oracle).script cycles.2.1).eval d trOpen
      let auxOpening := ((auxOpeningStage levels aux).script x.aux).eval d trAux
      (read.1 ++ (value.1 ++ (bytecode.1 ++ (cycles.1 ++ (opening.1 ++ auxOpening.1)))), (),
        d) := by
  rw [rv64imTail_eq_bind, rv64imTailTranscript,
    Stage.Cert.eval_bind (memoryReadStage_cert bview.admitted bitsOf bview.bytecode.pub),
    Stage.Cert.eval_bind (memoryValueStage_cert bview.admitted bitsOf bview.bytecode.pub),
    Stage.Cert.eval_bind (configuredBytecodeWithM_cert bview certificate bitsOf),
    Stage.Cert.eval_bind (cycleReductionStage_cert view shape),
    Stage.Cert.eval_bind (columnOpeningStage_cert view shape oracle),
    Stage.Cert.eval_bind_output (auxOpeningStage_cert levels aux)]

end BinaryJoltQed.Piop.Stages
