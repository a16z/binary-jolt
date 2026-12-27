import BinaryJoltQed.Piop.Stages.M.ChainCert
import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Concrete

/-!
# From the output of the reserved RV64IM middle to the input of the tail

The tail of the reserved RV64IM verifier reads its input from the middle's output
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`): the slot and cycle points and the
sent cells of `router.cycles`, the `Advice(r₃)` cell, the record claim that the M checks leave,
the tensor claims of `reduce.cycles` built from the advice claims
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:332-334`) and the auxiliary
member's point and partials. This file builds that map (`Rv64imContext.reservedTailInput`) and
proves what holds of it.

**What the middle's output fixes.** Every field is read from the M checks' output, which carries
the output of `router.cycles` together with the claims that the M checks' output claims are about;
the bridge's copy of the router output is not tied to it by any output claim. The points, the
eighteen native cells and the `Advice(r₃)` cell come from the native batch, the record claim and
its challenges from the pointer certificate draws (`M.recordInputOfCoverage`), and the auxiliary
claim from the last hosted group (`Rv64imContext.hostedAuxClaim`). The added column claims and the
tensor claims of `reduce.cycles` depend on the tail's batch shape and family count, which the
reserved verifier leaves abstract, so the map takes them as parameters.

**The seam conditions of `Rv64imContext.rv64imReserved_cert` at this map.**

* `toAux` holds by definition (`Rv64imContext.reservedTailInput_aux`).
* The record claim holds at the gather weights that the registration drew
  (`Rv64imContext.reservedTailInput_recordHolds`). The tail instead reads it at a fixed weight table
  `weights`, so `MiddleReadiesTail` is false as stated: the registered weights depend on the
  registration's challenges (`combine_gathers` draws one coefficient per registered endpoint,
  `crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90`), and a run whose registered
  weights differ from `weights` satisfies the middle's output claims and not the tail's record
  claim. `MiddleReadiesTail` also asks for claims that no stage of the middle leaves: the
  protected-write and output claims of `memory.read`, the entry and membership terms of
  `memory.bytecode` and the claimed halt (`ConfiguredFinalRowHalts`, a fact of the public rows).
* `TailChecksCycles` is false as stated: the M checks carry the whole output claim of
  `router.cycles`, including the gather's claim that each sent weight $W_j(r_3)$ is the true one,
  but the tail reads the weights only through the record claim $\sum_j c_j W_j + \beta\,
  \mathrm{count}_M$. With one source and a drawn coefficient $c_0 = 0$, a false sent weight leaves
  every input claim of the tail true. The true form needs the M checks to carry only the native
  claims of `router.cycles` and the gather's cells, and to give back the weights and the column
  reads from their own input claims (`M.RecordView.PushedHold`, `M.RecordView.ReadsHold`).

## Main definitions

* `M.baseCell`: a native cell of the output of `router.cycles` for RV64IM.
* `Rv64imContext.reservedTailInput`: the tail input from the middle's output.

## Main statements

* `Rv64imContext.reservedTailInput_aux`: its auxiliary claim is the auxiliary member's output.
* `Rv64imContext.reservedTailInput_recordHolds`: on the middle's output claims, its record claim
  holds at the registered gather weights.
* `Rv64imContext.reservedTailInput_readValues`: on the middle's output claims, its four read
  claims of `memory.read` hold.
* `Rv64imContext.rv64imReserved_cert_reservedTailInput`: the reserved verifier is certified at this
  map, without the condition `toAux`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView PointerCertificateView wordBits)

namespace M

variable {O : OracleBundle} (view : BridgeView O)

/-- **A native cell** `k` of the output of `router.cycles` for RV64IM: the sent value of one of
the eighteen RV64I cells (`RouterBaseCell`).
`crates/binary-jolt-verifier/src/claims/router_cycle.rs:58-78` -/
def baseCell (z : CyclesNativeOut view) (k : RouterBaseCell) : F128 :=
  z.values (Sum.inl (Sum.inl k))

end M

namespace Rv64imContext

variable (ctx : Rv64imContext) (view : BridgeView ctx.front.extended)
  (certificate : PointerCertificateView view) (routes : Routes.Context)
  {frontCount sparseCount : ℕ}
  (split : frontCount + sparseCount = view.registration.endpointCount)
  (endpointsOf : ctx.FrontOut → Fin frontCount → F128)
  (sparseOf : M.HostedOuterOutput view ctx.hostedSteps → Fin sparseCount → F128)
  (sparseAdvice : M.HostedOuterOutput view ctx.hostedSteps →
    List (Integer.LogicalClaim ctx.front.plan.system.logBits))
  (advice : M.CyclesNativeOut view → F128)
  (tview : TableView view.admitted ctx.front.extended) (shape : CycleBatchShape view.admitted)
  (otherCount : ℕ)
  (added : ctx.ReservedMiddleOut view certificate advice →
    Fin shape.addedCount → AddedColumnClaim tview.traceColumns)
  (others : ctx.ReservedMiddleOut view certificate advice → Fin otherCount → TensorClaim tview)

/-- **The output of `router.cycles` that the M checks carry**: the input of the M checks inside
their output. -/
abbrev middleCycles (w : ctx.ReservedMiddleOut view certificate advice) : M.CyclesOut view :=
  w.2.claims.claims.claims.claims.claims

/-- **The tail input from the middle's output** `w`, at the added column claims `added` and the
other tensor claims `others` of `reduce.cycles`. The slot point, the cycle point and the cells
are those of the native batch of `router.cycles` that the M checks carry; the source words
$D_0, \dots, D_7$ are Rs1, Rs2, RdPre, Imm, FT, PCImm, PC, NextPC. The fields `rs1Ra` to `store`
of the fetched claims are zero: the tail fills them from `memory.read` and `memory.value`. The
record claim is the one the pointer certificate draws produce, and the auxiliary claim is the
last hosted group's output.
`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`;
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`
(lines 124-146) -/
def reservedTailInput (w : ctx.ReservedMiddleOut view certificate advice) :
    MTailInput view certificate tview shape ctx.front.levels otherCount where
  x := (ctx.middleCycles view certificate advice w).1.input.x
  r₃ := (ctx.middleCycles view certificate advice w).1.r₃
  rs1Value := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 0)
  rs2Value := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 1)
  rdPreValue := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 2)
  ramReadValue := M.baseCell view (ctx.middleCycles view certificate advice w).1 .ramRead
  fetched :=
    { imm := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 3)
      fallThroughPC := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 4)
      pcPlusImm := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 5)
      pc := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 6)
      nextPC := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.word 7)
      variant := M.baseCell view (ctx.middleCycles view certificate advice w).1 .variant
      shiftKind := M.baseCell view (ctx.middleCycles view certificate advice w).1 .shiftKind
      accessKind := M.baseCell view (ctx.middleCycles view certificate advice w).1 .accessKind
      keyKind := M.baseCell view (ctx.middleCycles view certificate advice w).1 .keyKind
      branch := M.baseCell view (ctx.middleCycles view certificate advice w).1 .branch
      rs1Ra := 0
      rs2Ra := 0
      rdWaRead := 0
      rdWaWrite := 0
      store := 0 }
  advice := advice (ctx.middleCycles view certificate advice w).1
  variantBits := M.baseCell view (ctx.middleCycles view certificate advice w).1 .variantBits
  posRa0 := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.pos 0)
  posRa1 := M.baseCell view (ctx.middleCycles view certificate advice w).1 (.pos 1)
  shouldBranch := M.baseCell view (ctx.middleCycles view certificate advice w).1 .shouldBranch
  added := added w
  others := others w
  record := M.recordInputOfCoverage view certificate (M.bridgeCycleSources view) advice w.2.claims
  aux := ctx.hostedAuxClaim view w.1.1

/-- **The tail's auxiliary claim is the auxiliary member's output**: the condition `toAux` of
`rv64imReserved_cert` holds at `reservedTailInput`. -/
theorem reservedTailInput_aux (w : ctx.ReservedMiddleOut view certificate advice) :
    (ctx.reservedTailInput view certificate advice tview shape otherCount added others w).aux =
      ctx.hostedAuxClaim view w.1.1 :=
  rfl

/-- **On the middle's output claims the tail's record claim holds at the registered gather
weights**: $c_{\mathrm{rec}}$ is the sum of the record summand over the record cube for the
weights $\Omega_j$ that the registration drew in this run (`M.registeredGatherWeights`), not for a
fixed table. Rust hands the record reduction the gathers that registration accumulated with drawn
coefficients (`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90`). -/
theorem reservedTailInput_recordHolds (w : ctx.ReservedMiddleOut view certificate advice)
    (e : ctx.front.extended.Data)
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) :
    MRecordClaimHolds view certificate
      (M.registeredGatherWeights view (ctx.middleCycles view certificate advice w).2.state)
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others w).record
      e :=
  M.mRecordClaimHolds_of_bridgeCycles view certificate advice w.2 e post.2

/-- **On the middle's output claims the tail's four read claims hold**: the claimed `Rs1`, `Rs2`,
`RdPre` and `RamRead` at $(x_{0:6}, r_3)$ are the true values of the bridge's trace on the
configured rows, the fields `rs1` to `ramRead` of the read claims of `memory.read`. They are sent
cells of the native batch of `router.cycles`, whose output claims the M checks carry.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` (lines 259-280) -/
theorem reservedTailInput_readValues (w : ctx.ReservedMiddleOut view certificate advice)
    (e : ctx.front.extended.Data)
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) :
    let x := ctx.reservedTailInput view certificate advice tview shape otherCount added others w
    let bits := fieldTable (view.trace e)
    x.rs1Value = twoPartValue (EvalContext.slice x.x 0 6) x.r₃
        (Tables.rs1 view.admitted.widths bits view.bytecode.pub) ∧
      x.rs2Value = twoPartValue (EvalContext.slice x.x 0 6) x.r₃
        (Tables.rs2 view.admitted.widths bits view.bytecode.pub) ∧
      x.rdPreValue = twoPartValue (EvalContext.slice x.x 0 6) x.r₃
        (Tables.rdPre view.admitted.widths bits view.bytecode.pub) ∧
      x.ramReadValue = twoPartValue (EvalContext.slice x.x 0 6) x.r₃
        (Tables.ramRead view.admitted.widths bits view.bytecode.pub) := by
  have cells := post.2.1.1.1.1
  exact ⟨(congrFun cells (Sum.inl (Sum.inl (.word 0)))).trans
      (mleAt_mleAt_eq_twoPartValue _ _ _),
    (congrFun cells (Sum.inl (Sum.inl (.word 1)))).trans (mleAt_mleAt_eq_twoPartValue _ _ _),
    (congrFun cells (Sum.inl (Sum.inl (.word 2)))).trans (mleAt_mleAt_eq_twoPartValue _ _ _),
    (congrFun cells (Sum.inl (Sum.inl .ramRead))).trans (mleAt_mleAt_eq_twoPartValue _ _ _)⟩

variable (size : familySize shape = certificate.readCount + otherCount)
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
  (oracle : TraceOracle tview) (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)

/-- **The reserved RV64IM verifier is certified at `reservedTailInput`**, under the premises of
`rv64imReserved_cert` without `toAux`, which holds at this map (`reservedTailInput_aux`). The
conditions `ready` and `checksCycles` are false as stated (see the module docstring); they stay
premises until the tail reads the registered gather weights and the M checks carry only what the
tail gives back. -/
theorem rv64imReserved_cert_reservedTailInput {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice)
    (cells : PointerCellsAgree view tview)
    (ready : ctx.MiddleReadiesTail view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount cells.sheets size weights aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others))
    (carried : ctx.FrontCarriesNothing)
    (checksAdvice : ctx.TailChecksAdvice view certificate sparseAdvice advice tview shape
      otherCount cells.sheets size weights aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others))
    (checksCycles : ctx.TailChecksCycles view certificate advice tview shape otherCount
      cells.sheets size weights aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others))
    (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size weights oracle aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others)).Cert :=
  ctx.rv64imReserved_cert view certificate routes split endpointsOf sparseOf sparseAdvice advice
    tview shape otherCount size weights oracle aux _ planned agree sparse adviceTrue cells ready
    carried checksAdvice checksCycles
    (ctx.reservedTailInput_aux view certificate advice tview shape otherCount added others) reads

end Rv64imContext

end BinaryJoltQed.Piop.Stages
