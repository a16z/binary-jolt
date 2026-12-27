import BinaryJoltQed.Piop.Stages.M.Chain
import BinaryJoltQed.Piop.Stages.M.Front.Published
import BinaryJoltQed.Piop.Stages.M.Tail.PointerFamily

/-!
# The certificate of the reserved RV64IM verifier

With reserved M ranks the verifier runs, after the trace commitment, the integer front, the hosted
`spartan.outer`, M registration, prefix `router.slots`, `router.cycles`, the M checks after it,
and the tail (`memory.read` to the auxiliary opening)
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:151-160` and lines 217-219;
`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). This file composes the three
oracle stages

```
bitzFrontOStage   (prime choice, auxiliary commitment, exponent checks)
reservedMiddle    (hosted spartan.outer, bridge, M checks after router.cycles)
rv64imTailOStage  (memory.read, memory.value, memory.bytecode, reduce.cycles, open.columns,
                   auxiliary opening)
```

with the tail beside the trace facts `M.ReservedTraceFacts`, which no stage tests.

**The seam into the tail is a premise.** The middle leaves the claims that the bridge and the
M checks do not reduce: the front's output claims, among them the advice claims that
`reduce.cycles` tests as tensor claims, the output claims of every hosted group, the claims of
the prologue, the output claims of `router.cycles` and the folded claims of the M checks. The
tail's input claims must give them back (`Rv64imContext.TailChecksMiddle`), and the middle's
output claims must give the tail's (`Rv64imContext.MiddleReadiesTail`). Neither is proved here:
both depend on the map `toTail` from the middle's output to the tail's input, which reads the
concrete hosted steps.

## Main definitions

* `Rv64imContext.rv64imReservedOStage`: the reserved RV64IM verifier after the trace commitment.

## Main statements

* `Rv64imContext.rv64imReserved_cert`: it is certified at the planner's prime source, under the
  premises of its pieces and the seams that are not proved.
* `Rv64imContext.rv64imReservedStage_errBound`, `Rv64imContext.rv64imReservedStage_cErrBound`:
  its soundness error is the sum of the pieces' errors, and its completeness error is the
  probability that the prime sampler aborts.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView PointerCertificateView wordBits)
open scoped ENNReal

namespace Rv64imContext

variable (ctx : Rv64imContext) (view : BridgeView ctx.front.extended)
  (certificate : PointerCertificateView view) {n : ℕ} (routes : Routes.Context)
  (steps : Fin n → DrawStep ctx.front.extended ctx.FrontOut)
  (endpointsOf : ctx.FrontOut → Fin view.registration.endpointCount → F128)
  (advice : M.CyclesNativeOut view → F128)
  (tview : TableView view.admitted ctx.front.extended) (shape : CycleBatchShape view.admitted)
  (otherCount : ℕ) (sheets : tview.logCommittedSheets = view.pointer.committedSheetsLog)
  (size : familySize shape = certificate.readCount + otherCount)
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
  (oracle : TraceOracle tview) (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)

/-- The output claims of the middle: the hosted claims, the router's and the M checks'. -/
abbrev ReservedMiddleOut : Type :=
  (M.HostedOuterOutput view steps × M.CyclesOut view) ×
    (ctx.reservedRecordView view certificate advice).Folded

/-- The tail at the RV64IM tensor claims (`M.pointerFamily`), on the bridge's trace. -/
abbrev reservedTail :=
  rv64imTailOStage view certificate tview shape ctx.front.levels otherCount
    (M.pointerFamily view certificate tview sheets size) weights view.trace oracle aux

variable (toTail : ctx.ReservedMiddleOut view certificate steps advice →
  MTailInput view certificate tview shape ctx.front.levels otherCount)

/-- **The middle's output claims give the tail's input claims** at `toTail`. This is unproved
here; completeness alone uses it. The tail reads the slot and cycle points, the claims of
`router.cycles`, the record claim of the M checks (`M.mRecordClaimHolds_of_bridgeCoverage`), the
front's advice claims as tensor claims and the auxiliary member's partials
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). -/
def MiddleReadiesTail : Prop :=
  ∀ w e, (ctx.reservedMiddle view certificate routes steps endpointsOf advice).Post w e →
    MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) weights view.trace aux (toTail w) e

/-- **The tail's input claims give back the middle's output claims** at `toTail`, beside the
trace facts: every claim that the middle leaves is one that the tail tests. This is unproved
here; soundness uses it. The middle leaves the front's output claims, among them the advice
claims that `reduce.cycles` tests as tensor claims
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`), the hosted groups' output claims,
the prologue's claims, the output claims of `router.cycles` and the M checks' folded claims. -/
def TailChecksMiddle : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) weights view.trace aux (toTail w) e →
    M.ReservedTraceFacts view certificate e →
    (ctx.reservedMiddle view certificate routes steps endpointsOf advice).Post w e

/-- **The reserved RV64IM verifier after the trace commitment**: the integer front, then the
middle from the start of the hosted prologue, then the tail at `toTail` beside the trace
facts. -/
def rv64imReservedOStage :=
  (ctx.bitzFrontOStage.seq
      (OStage.ofStage (ctx.reservedMiddle view certificate routes steps endpointsOf advice))
      (prologueStart steps)).seq
    ((ctx.reservedTail view certificate tview shape otherCount sheets size weights oracle
      aux).beside (M.ReservedTraceFacts view certificate)) toTail

/-- **The reserved RV64IM verifier is certified.** Its premises are those of the pieces: the
context's prime source is the one the planner chooses (`planned`, of the front; the planner's
fixed prime is above the residual bound, so there is no premise on the prime), the `Advice(r₃)`
cell is the advice selector (`adviceTrue`, of the M checks), and the tail's `rows` and `cells`;
and the seams that are not proved: the front readies the hosted stage (`outer`, completeness),
and the seam into the tail (`ready` for completeness, `checks` for soundness). The seam from the
front into the hosted stage is proved for soundness: the hosted stage carries the front's output
claims. -/
theorem rv64imReserved_cert {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (outer : ctx.FrontReadiesOuter view certificate routes steps endpointsOf)
    (adviceTrue : M.AdviceCellTrue view advice) (rows : ReadRowsAgree view.bytecode)
    (cells : PointerCellsAgree view tview)
    (ready : ctx.MiddleReadiesTail view certificate routes steps endpointsOf advice tview shape
      otherCount cells.sheets size weights aux toTail)
    (checks : ctx.TailChecksMiddle view certificate routes steps endpointsOf advice tview shape
      otherCount cells.sheets size weights aux toTail) :
    (ctx.rv64imReservedOStage view certificate routes steps endpointsOf advice tview shape
      otherCount cells.sheets size weights oracle aux toTail).Cert := by
  refine ((ctx.bitzFrontOStage_cert_planned planned).seq
      (ctx.reservedMiddle_cert view certificate routes steps endpointsOf advice adviceTrue).toOStage
      (fun y e post => ?_) fun y e pre => ?_).seq
    ((M.rv64imTailOStage_cert_pointerFamily (weights := weights) (oracle := oracle) (aux := aux)
      (agrees := cells.tableAgrees) (rows := rows) (cells := cells) (size := size)).beside _)
    (fun w e post =>
      ⟨ready w e post, (ctx.frontCarry_of_kept view certificate steps endpointsOf post.1).2⟩)
    fun w e pre => checks w e pre.1 pre.2
  · obtain ⟨before, residual, carry, facts⟩ := outer y e post
    exact (hostedOuterStage_pre _ _ _ steps _ y e).mpr ⟨before, residual, carry, post, facts⟩
  · exact ((hostedOuterStage_pre _ _ _ steps _ y e).mp pre).2.2.2.1

/-- **The soundness error of the reserved RV64IM verifier** is the sum of the pieces' errors:
the front's prefix and exponent checks, the hosted `spartan.outer` (in closed form by
`hostedOuterStage_errBound`), the bridge (`M.registerThenCycles_errBound`), the M checks
$(m + 2 + [r > 0])/|F|$, and the tail (`rv64imTailErrBound_eq`). -/
theorem rv64imReservedStage_errBound :
    (ctx.rv64imReservedOStage view certificate routes steps endpointsOf advice tview shape
      otherCount sheets size weights oracle aux toTail).errBound =
      ctx.prefixErrorBound + ctx.exponentErrorBound +
        ((hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors routes) steps
            (M.hostedBridgeRest view endpointsOf (ctx.frontCarry view certificate))).errBound +
          (M.registerThenCycles view routes (M.bridgeTrueValues view routes)).errBound +
          ((view.logRecords + 2 +
            if (M.bridgeCycleSources view).readCount = 0 then 0 else 1 : ℕ) : ℝ≥0∞) /
            Fintype.card F128) +
        rv64imTailErrBound view certificate tview shape ctx.front.levels weights view.trace
          oracle aux := by
  change ctx.bitzFrontOStage.errBound +
      (ctx.reservedMiddle view certificate routes steps endpointsOf advice).errBound +
      rv64imTailErrBound view certificate tview shape ctx.front.levels weights view.trace
        oracle aux = _
  rw [bitzFrontOStage_errBound, reservedMiddle_errBound]

/-- **The completeness error of the reserved RV64IM verifier** is the probability that the
prime sampler aborts: the middle and the tail are perfectly complete. -/
theorem rv64imReservedStage_cErrBound :
    (ctx.rv64imReservedOStage view certificate routes steps endpointsOf advice tview shape
      otherCount sheets size weights oracle aux toTail).cErrBound =
      Integer.primeAbortProbability ctx.source := by
  change ctx.bitzFrontOStage.cErrBound + 0 + 0 = _
  rw [add_zero, add_zero, bitzFrontOStage_cErrBound]

end Rv64imContext

end BinaryJoltQed.Piop.Stages
