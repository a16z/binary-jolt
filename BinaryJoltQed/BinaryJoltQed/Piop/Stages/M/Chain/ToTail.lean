import BinaryJoltQed.Piop.Stages.M.ChainCert
import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Concrete
import BinaryJoltQed.Piop.Stages.M.Chain.Columns

/-!
# From the output of the reserved RV64IM middle to the input of the tail

The tail of the reserved RV64IM verifier reads its input from the middle's output
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`): the slot and cycle points and the
sent cells of `router.cycles`, the `Advice(r₃)` cell, the record claim that the M checks leave,
the tensor claims of `reduce.cycles` built from the advice claims
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`) and the auxiliary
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
* The tail input carries the gather weights that the registration drew in this run, and the
  record claim holds at them (`Rv64imContext.reservedTailInput_recordHolds`): the registered
  weights depend on the registration's challenges (`combine_gathers` draws one coefficient per
  registered endpoint, `crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90`).
  `MiddleReadiesTail` also asks for claims that no stage of the middle leaves: the
  protected-write and output claims of `memory.read`, the entry and membership terms of
  `memory.bytecode` and the claimed halt (`ConfiguredFinalRowHalts`, a fact of the public rows).
  It serves completeness only, so the protected-write and output claims and the halt come from
  the trace facts that the middle carries (`M.ReservedTraceFacts`), as `router.slots` binds them
  in RV64I. `Rv64imContext.middleReadiesTail_reservedTailInput` proves it with the read, record,
  mirror, tensor and auxiliary claims, from one premise on the router claims
  (`Rv64imContext.MiddleGivesTailCycles`) and one on the bytecode terms
  (`Rv64imContext.MiddleGivesBytecodeTerms`).
* `TailChecksAdvice` is a fact of the map `others` alone, false for a general `others`; it holds
  when `others` lists the advice tensor claims (`Rv64imContext.othersGiveAdvice_of_listed`).
* `TailChecksCycles` was false when the M checks carried the whole output claim of
  `router.cycles`, including the gather's claim that each sent weight $W_j(r_3)$ is the true one:
  the tail reads the weights only through the record claim $\sum_j c_j W_j + \beta\,
  \mathrm{count}_M$, so with one source and a drawn coefficient $c_0 = 0$ a false sent weight
  leaves every input claim of the tail true. The M checks now carry only the claims of
  `router.cycles` that they do not test (`M.CyclesCarried`) and give back the weights and the
  column reads from their own input claims (`M.cyclesPost_iff_carried`). In that form the record
  part and the folded column claim are proved
  (`Rv64imContext.tailChecksCycles_reservedTailInput`). The agreement of the native and gather
  cycle points, which the tail does not test, the verifier checks before the tail
  (`Rv64imContext.cyclePointCheck`, as Rust's router check,
  `crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`). The other carried claims
  (`M.CyclesTailClaims`) and the advice cell stay one premise
  (`Rv64imContext.TailGivesRouterClaims`).

## Main definitions

* `M.baseCell`: a native cell of the output of `router.cycles` for RV64IM.
* `M.CyclesTailClaims`: the claims of `router.cycles` that the tail tests.
* `Rv64imContext.reservedTailInput`: the tail input from the middle's output.
* `Rv64imContext.TailGivesRouterClaims`: the tail's input claims give back the carried claims of
  `router.cycles`, the advice cell and the folded column claim (unproved).
* `Rv64imContext.MiddleGivesBytecodeTerms`: the middle's output claims give the bytecode terms
  that the memory stages do not leave (unproved).
* `Rv64imContext.MiddleGivesTailCycles`: the middle's output claims give the tail's router claims
  (unproved).
* `Rv64imContext.OthersGiveAdvice`: true tensor claims `others` give the advice claims (false
  for a general `others`).
* `Rv64imContext.AdviceTensorsRead`: the advice tensor map reads the record bits of the advice
  claims.
* `Rv64imContext.OthersListAdvice`: `others` lists the advice tensor claims.

## Main statements

* `M.cyclesCarried_of_tailClaims`: those claims and the agreement of the cycle points are the
  carried claims.
* `Rv64imContext.reservedTailInput_aux`: its auxiliary claim is the auxiliary member's output.
* `Rv64imContext.reservedTailInput_recordHolds`: on the middle's output claims, its record claim
  holds at the registered gather weights.
* `Rv64imContext.reservedTailInput_readValues`: on the middle's output claims, its four read
  claims of `memory.read` hold.
* `Rv64imContext.reservedTailInput_mirrors`: on the middle's output claims, its restricted RAM and
  bytecode mirror claims hold.
* `M.recordClaim_eq_recordTotal`: a true record input claim makes the M checks' record claim
  true.
* `Rv64imContext.tailChecksCycles_reservedTailInput`: `TailChecksCycles` at this map from
  `TailGivesRouterClaims`.
* `Rv64imContext.middleReadiesTail_reservedTailInput`: `MiddleReadiesTail` at this map from
  `MiddleGivesTailCycles` and `MiddleGivesBytecodeTerms`.
* `Rv64imContext.others_of_listed`: on the middle's output claims the listed tensor claims hold.
* `Rv64imContext.othersGiveAdvice_of_listed`: `OthersGiveAdvice` from `OthersListAdvice` and
  `AdviceTensorsRead`.
* `Rv64imContext.tailChecksAdvice_reservedTailInput`: `TailChecksAdvice` at this map from
  `OthersGiveAdvice`.
* `Rv64imContext.rv64imReserved_cert_reservedTailInput`: the reserved verifier is certified at this
  map, without the condition `toAux`, with `TailGivesRouterClaims` for `TailChecksCycles`,
  `MiddleGivesTailCycles` with `MiddleGivesBytecodeTerms` for `MiddleReadiesTail` and
  `OthersListAdvice` with `AdviceTensorsRead` for `TailChecksAdvice`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open Integer.Bridge (BridgeView PointerCertificateView wordBits pointerResidual)

namespace M

variable {O : OracleBundle} (view : BridgeView O)

/-- **A native cell** `k` of the output of `router.cycles` for RV64IM: the sent value of one of
the eighteen RV64I cells (`RouterBaseCell`).
`crates/binary-jolt-verifier/src/claims/router_cycle.rs:58-78` -/
def baseCell (z : CyclesNativeOut view) (k : RouterBaseCell) : F128 :=
  z.values (Sum.inl (Sum.inl k))

/-- **The claims of `router.cycles` that the tail tests**: the carried claims
(`M.CyclesCarried`) without the claim that the native and gather cycle points agree, that is the
output claims of `router.cycles` without that claim (`rv64imRouterCyclesStage`), once the
gather's weights and column reads are made true. The tail reads the native cells, the mirror side
and the gather's record claim; it does not test the agreement, which Rust's router check
rejects (`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`). -/
def CyclesTailClaims (z : CyclesOut view) (d : O.Data) : Prop :=
  (rv64imRouterCyclesStage (rv64imCycleBatch view.admitted view.bytecode view.trace)
    (rv64imMirrorSide view.admitted view.bytecode view.trace) (bridgeCycleSources view)
    (fun v e => v (BridgeGatherCell.routerCell e)) fun c => EvalContext.slice c.x 0 6).Post
      (withTrueGather view z d) d

/-- **The carried claims are the tail's claims with the agreement of the cycle points.** -/
theorem cyclesCarried_of_tailClaims {z : CyclesOut view} {d : O.Data}
    (tail : CyclesTailClaims view z d) (same : z.1.r₃ = z.2.r₃) : CyclesCarried view z d :=
  ⟨tail.1, tail.2, same⟩

variable (certificate : PointerCertificateView view)

/-- **A true record input claim makes the M checks' record claim true**, the converse of
`M.mRecordClaimHolds_of_bridgeCycles`: if $c_{\mathrm{rec}}$, built from the pointer certificate
draws, is the sum of the record summand over the record cube at the registered gather weights,
then it is the sum the record member proves, the true part
$\sum_j c_j \bar W_j + \beta\,\overline{\mathrm{count}}$ plus the residual sum. The record cube
sum is that sum on every trace, because the direct digit products extend the pointer indicators
(`Integer.Bridge.PointerLayout.digitProduct_eq_indicator`).
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90` -/
theorem recordClaim_eq_recordTotal {NOut : Type} (advice : NOut → F128)
    (u : (bridgeRecordView view certificate (bridgeCycleSources view) advice).Folded)
    (d : O.Data)
    (holds : MRecordClaimHolds view certificate
      (registeredGatherWeights view u.claims.claims.claims.claims.claims.2.state)
      (recordInputOfCoverage view certificate (bridgeCycleSources view) advice u.claims) d) :
    (bridgeRecordView view certificate (bridgeCycleSources view) advice).recordClaim u.claims =
      (bridgeRecordView view certificate (bridgeCycleSources view) advice).recordTotal
        u.claims d := by
  unfold MRecordClaimHolds mRecordReductionSummand recordInputOfCoverage at holds
  dsimp only at holds
  rw [holds, RecordView.recordTotal, RecordView.recordBase, RecordView.mirrorSum,
    cubeSum_recordSummand, Integer.Bridge.recordInputClaim]
  refine (congrArg₂ (· + ·) (congrArg₂ (· + ·) (Finset.sum_congr rfl fun j _ => ?_) ?_) ?_).symm
  · rw [bridgeRecordView_truePushed view certificate _ advice _ d
      (bridgeCycleSources_pushesRecords view)
      (fun record _ => view.pointer.digitProduct_eq_indicator d record _)
      (registeredGatherWeights_onLive view _) j]
    exact congrArg (· * _)
      (congrFun (gatherCoefficients_recordDrawVector view certificate _ _ _) j).symm
  · exact congrArg (· * _) (coverageCoefficient_recordDrawVector view certificate _ _ _).symm
  · exact congrArg₂ multilinearAt (certificatePoint_recordDrawVector view certificate _ _ _).symm
      (congrArg (pointerResidual certificate d _)
        (mirrorCoefficients_recordDrawVector view certificate _ _ _).symm)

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
  weights := M.registeredGatherWeights view (ctx.middleCycles view certificate advice w).2.state
  record := M.recordInputOfCoverage view certificate (M.bridgeCycleSources view) advice w.2.claims
  aux := ctx.hostedAuxClaim view w.1.1

/-- **The tail's auxiliary claim is the auxiliary member's output**: the condition `toAux` of
`rv64imReserved_cert` holds at `reservedTailInput`. -/
theorem reservedTailInput_aux (w : ctx.ReservedMiddleOut view certificate advice) :
    (ctx.reservedTailInput view certificate advice tview shape otherCount added others w).aux =
      ctx.hostedAuxClaim view w.1.1 :=
  rfl

/-- **On the middle's output claims the tail's record claim holds**: $c_{\mathrm{rec}}$ is the
sum of the record summand over the record cube for the weights $\Omega_j$ that the registration
drew in this run (`M.registeredGatherWeights`), the weights the tail input carries. Rust hands the
record reduction the gathers that registration accumulated with drawn coefficients
(`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90`). -/
theorem reservedTailInput_recordHolds (w : ctx.ReservedMiddleOut view certificate advice)
    (e : ctx.front.extended.Data)
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) :
    MRecordClaimHolds view certificate
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others w).weights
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
  (oracle : TraceOracle tview) (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)

section Cycles

variable (sheets : tview.logCommittedSheets = view.pointer.committedSheetsLog)

/-- **The tail's input claims give back the claims of `router.cycles` that the tail tests**, at
`reservedTailInput`: on true input claims of the tail and the trace facts, the claims of
`router.cycles` that the tail tests (`M.CyclesTailClaims`: the native cells, the mirror side and
the gather's cells) and the `Advice(r₃)` cell are true. This is unproved here. `memory.read`,
`memory.bytecode` and `reduce.cycles` read the native cells and the `Advice` term of
`memory.bytecode` reads the advice cell
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). The agreement of the two cycle
points is not part of it: the verifier checks it (`cyclePointCheck`). The record claim and the
folded column claim are proved (`tailChecksCycles_reservedTailInput`). -/
def TailGivesRouterClaims : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others w) e →
    M.ReservedTraceFacts view certificate e →
    M.CyclesTailClaims view (ctx.middleCycles view certificate advice w) e ∧
      (ctx.reservedRecordView view certificate advice).advice
          (ctx.middleCycles view certificate advice w) =
        (ctx.reservedRecordView view certificate advice).trueAdvice
          (ctx.middleCycles view certificate advice w) e

/-- **The added column claim at `slot` is the M checks' folded column claim**: the column claim
that the M checks hand `reduce.cycles`, built from the read coefficients and the sent column
reads (`M.foldedColumnClaim`). Rust merges it into the column claims of `reduce.cycles`
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:775-776`). -/
def AddedIsFolded (slot : Fin shape.addedCount) : Prop :=
  ∀ w, added w slot = M.foldedColumnClaim view tview (ctx.middleCycles view certificate advice w)
    w.2.value

/-- **The tail's input claims give back the folded column claim** at `reservedTailInput`: the
added column claim at `slot` is the folded column claim of the M checks, so the router claims of
`reduce.cycles` read at the native cycle point, which is the gather's, give
$\sum_k \gamma_k\,\mathrm{read}_k = \sum_k \gamma_k\,\overline{\mathrm{read}}_k$
(`M.foldedReads_of_added`). -/
theorem foldedReads_reservedTailInput (agree : TableAgrees tview view.trace)
    (slot : Fin shape.addedCount)
    (folded : ctx.AddedIsFolded view certificate advice tview shape added slot)
    (w : ctx.ReservedMiddleOut view certificate advice) (e : ctx.front.extended.Data)
    (tail : MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others w) e)
    (same : ctx.ReservedPointsAgree view certificate advice w) :
    ∑ k, w.2.value k * (ctx.reservedRecordView view certificate advice).reads
        (ctx.middleCycles view certificate advice w) k =
      ∑ k, w.2.value k * (ctx.reservedRecordView view certificate advice).trueReads
        (ctx.middleCycles view certificate advice w) e k := by
  have h := (tail.cycles ⟨⟨0, 0, 0, 0, ⟨0, 0, 0, 0, 0, 0, 0⟩⟩, 0⟩ ⟨0, 0, 0, ⟨0, 0, 0, 0⟩⟩
    (⟨(mBytecodeInputOf
        (ctx.reservedTailInput view certificate advice tview shape otherCount added others w)
        ⟨⟨0, 0, 0, 0, ⟨0, 0, 0, 0, 0, 0, 0⟩⟩, 0⟩ ⟨0, 0, 0, ⟨0, 0, 0, 0⟩⟩).1, 0, 0, 0⟩,
      ⟨(ctx.reservedTailInput view certificate advice tview shape otherCount added others
        w).record, 0, 0⟩)).added slot
  change (added w slot).value = ∑ j, Protocol.eq
      (pointOf (Vector.ofFn (ctx.middleCycles view certificate advice w).1.r₃)) (Protocol.bits j) *
    ∑ y, (added w slot).columnWeight y * tview.traceRow e j y at h
  rw [pointOf_ofFn, same, folded w] at h
  exact M.foldedReads_of_added view tview agree _ _ e h

/-- **The tail's input claims give back the M checks' output claims** at `reservedTailInput`,
when they give back the carried claims of `router.cycles` (`TailGivesRouterClaims`). The record
claim is proved: the tail reads $c_{\mathrm{rec}}$ at the registered gather weights, and a true
$c_{\mathrm{rec}}$ is the sum the record member proves (`M.recordClaim_eq_recordTotal`). The
folded column claim is proved when the added column claim at `slot` is the M checks' column claim
and the two cycle points agree (`foldedReads_reservedTailInput`). -/
theorem tailChecksCycles_reservedTailInput
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount added others
      size aux sheets)
    (agree : TableAgrees tview view.trace) (slot : Fin shape.addedCount)
    (folded : ctx.AddedIsFolded view certificate advice tview shape added slot) :
    ctx.TailChecksCycles view certificate advice tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) :=
  fun w e tail facts same =>
    ⟨⟨M.cyclesCarried_of_tailClaims view (router w e tail facts).1 same,
      (router w e tail facts).2⟩,
    M.recordClaim_eq_recordTotal view certificate advice w.2 e tail.record,
    ctx.foldedReads_reservedTailInput view certificate advice tview shape otherCount added others
      size aux sheets agree slot folded w e tail same⟩

/-- **True tensor claims of `reduce.cycles` give the advice claims**: whenever the tensor claims
`others w` hold of the committed table, the front's advice claims and the sparse members' advice
claims hold on the record bits. It is a fact of the map `others` alone, which reads neither the
tail nor the transcript, and it is false for a general `others`; `othersGiveAdvice_of_listed`
proves it for the map Rust builds (`front::advice_claims`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`;
`extend_integer_advice`, `crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). -/
def OthersGiveAdvice : Prop :=
  ∀ (w : ctx.ReservedMiddleOut view certificate advice) (e : ctx.front.extended.Data),
    (∀ j, TensorClaimHolds tview (others w j) e) →
    (∀ claim ∈ (ctx.front.claims w.1.1.2.1.1.2).normalized.advice,
      claim.Holds (ctx.front.bits e.1)) ∧
    ∀ claim ∈ sparseAdvice w.1.1, claim.Holds (ctx.front.bits e.1)

/-- **The advice tensor map reads the record bits of every advice claim of the run**: for each
of the front's and the sparse members' advice claims, the tensor claim `toTensor claim` over the
committed table holds exactly when the claim on the record bits holds, because its cell weight puts
the weight of each record bit on the committed cell that stores that bit. `front::advice_claims`
builds these tensor claims from the integer placement
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`);
`Rv64imContext.adviceTensorsRead_adviceTensor` proves it for that map. It is false over all
claims: a claim that weights a bit with no committed cell reads nothing of it. -/
def AdviceTensorsRead
    (toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview) : Prop :=
  ∀ w : ctx.ReservedMiddleOut view certificate advice,
    ∀ claim ∈ (ctx.front.claims w.1.1.2.1.1.2).normalized.advice ++ sparseAdvice w.1.1,
      ∀ e : ctx.front.extended.Data,
        TensorClaimHolds tview (toTensor claim) e ↔ claim.Holds (ctx.front.bits e.1)

/-- **The other tensor claims are the advice tensor claims**: `others w` lists, in order, the
images under `toTensor` of the front's advice claims followed by the sparse members' advice claims.
Rust appends exactly these to the family of `reduce.cycles` (`extend_integer_advice`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). -/
def OthersListAdvice
    (toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview) : Prop :=
  ∀ w : ctx.ReservedMiddleOut view certificate advice, List.ofFn (others w) =
    ((ctx.front.claims w.1.1.2.1.1.2).normalized.advice ++ sparseAdvice w.1.1).map toTensor

/-- **`OthersGiveAdvice` holds when `others` lists the advice tensor claims** of a map that reads
the record bits. `OthersGiveAdvice` is false for a general `others`: with `otherCount = 0` its
premise is empty, and a front advice claim with weight zero and value one fails. -/
theorem othersGiveAdvice_of_listed
    {toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview}
    (read : ctx.AdviceTensorsRead view certificate sparseAdvice advice tview toTensor)
    (listed : ctx.OthersListAdvice view certificate sparseAdvice advice tview otherCount others
      toTensor) :
    ctx.OthersGiveAdvice view certificate sparseAdvice advice tview otherCount others := by
  intro w e holds
  have all : ∀ claim ∈ (ctx.front.claims w.1.1.2.1.1.2).normalized.advice ++ sparseAdvice w.1.1,
      claim.Holds (ctx.front.bits e.1) := fun claim mem => by
    have image : toTensor claim ∈ List.ofFn (others w) := listed w ▸ List.mem_map_of_mem mem
    obtain ⟨j, hj⟩ := List.mem_ofFn.mp image
    exact (read w claim mem e).mp (hj ▸ holds j)
  exact ⟨fun claim mem => all claim (List.mem_append_left _ mem),
    fun claim mem => all claim (List.mem_append_right _ mem)⟩

/-- **The tail's input claims give back the advice claims** at `reservedTailInput`, when true
tensor claims `others` give them (`OthersGiveAdvice`): the tail's input claims include the tensor
claims of `reduce.cycles` other than the pointer claims (`MTailInputHolds.others`). -/
theorem tailChecksAdvice_reservedTailInput
    (give : ctx.OthersGiveAdvice view certificate sparseAdvice advice tview otherCount others) :
    ctx.TailChecksAdvice view certificate sparseAdvice advice tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) :=
  fun w e tail => give w e tail.others

/-- **The middle's output claims give the bytecode terms that the memory stages do not leave** at
`reservedTailInput`: every term of `memory.bytecode` outside the `read` and `value` groups (the
fetched cells, the `Advice` term, and the entry and membership terms) has its true value at the
tail input. This is unproved here. The configured analogue of `bytecodeTerms_iff`, which
`M/Unreserved` is proving, reduces it to the fetched cells, which are native cells that the
middle's output claims make true, to the entry PC (`M.ReservedTraceFacts.entry`) and to the
claimed halt (`M.ReservedTraceFacts.halts`), all in the middle's output claims.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:640-652` -/
def MiddleGivesBytecodeTerms : Prop :=
  ∀ w e, (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post w e →
    let x := ctx.reservedTailInput view certificate advice tview shape otherCount added others w
    ∀ y z s, configuredGroup s ≠ some .read → configuredGroup s ≠ some .value →
      configuredClaimedValue view.bytecode (mBytecodeInputOf x y z).1 s =
        configuredTrueValue view.bytecode (rv64imAdvice view.bytecode)
          (mBytecodeInputOf x y z).1 (view.trace e) s

/-- **On the middle's output claims the restricted RAM and bytecode mirror claims hold** at the
tail input's cycle point $r_3$: the M checks carry the output claim of the mirror side family of
`router.cycles` (`rv64imMirrorSide`), that every chunk's batched mirror residual vanishes at the
native cycle point (`ChunkMirrorsRestricted`), and the RAM and bytecode mirror claims are claims
on some of those chunks. The side family's summand is
$\mathrm{eq}(r_3, j) \sum_c \mu_c\,\mathrm{Chunk}_c(a_c, j)\,\mathrm{Chunk}_c(1 + a_c, j)$
(`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs:69-74`). -/
theorem reservedTailInput_mirrors (w : ctx.ReservedMiddleOut view certificate advice)
    (e : ctx.front.extended.Data)
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) :
    let x := ctx.reservedTailInput view certificate advice tview shape otherCount added others w
    RamMirrorRestricted view.admitted (mReadInputOf x).r₃ (view.trace e) ∧
      BytecodeMirrorRestricted view.admitted x.r₃ (view.trace e) := by
  have side : ChunkMirrorsRestricted view.admitted (ctx.middleCycles view certificate advice w).1.r₃
      (view.trace e) := post.2.1.1.2.1
  exact ⟨side.ram, side.bytecode⟩

/-- **The middle's output claims give the tail's router claims** at `reservedTailInput`: the
router claims of `reduce.cycles` other than its tensor claims (`MRouterCycleClaims`). This is
unproved here. In RV64I the output claims of `router.cycles` give them
(`routerCyclesDeferred_post_iff_tailPre`); here the native cells give the `VariantBits`, `Pos` and
`ShouldBranch` claims only on a table that agrees with the bridge's trace, so the premise assumes
it. Without it the statement is false: on the zero table, a run whose true `VariantBits` cell is
nonzero breaks it. The folded column claim, which the M checks prove at the gather's cycle point,
gives the added column claims at the native cycle point, which is the same point on the middle's
output claims (`reservedPointsAgree_of_post`).
The restricted mirror claims are proved (`reservedTailInput_mirrors`), and the bytecode terms
(`MiddleGivesBytecodeTerms`) and the tensor claims `others` (`others_of_listed`) are separate.
`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104` -/
def MiddleGivesTailCycles : Prop :=
  TableAgrees tview view.trace →
  ∀ w e, (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post w e →
    ∀ y z b, MRouterCycleClaims tview shape (mCycleInputOf (M.pointerFamily view certificate tview
      sheets size) (ctx.reservedTailInput view certificate advice tview shape otherCount added
        others w) y z b) e

/-- **On the middle's output claims the other tensor claims hold**, when `others` lists the advice
tensor claims (`OthersListAdvice`) of a map that reads the record bits (`AdviceTensorsRead`): the
middle carries the front's advice claims (`frontTailClaims`) and the sparse members' advice claims
(`hostedTailClaims`) on the record bits. -/
theorem others_of_listed
    {toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview}
    (tensors : ctx.AdviceTensorsRead view certificate sparseAdvice advice tview toTensor)
    (listed : ctx.OthersListAdvice view certificate sparseAdvice advice tview otherCount others
      toTensor)
    (w : ctx.ReservedMiddleOut view certificate advice) (e : ctx.front.extended.Data)
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) (j : Fin otherCount) :
    TensorClaimHolds tview (others w j) e := by
  have mem : others w j ∈ List.ofFn (others w) := List.mem_ofFn.mpr ⟨j, rfl⟩
  rw [listed w] at mem
  obtain ⟨claim, mem, image⟩ := List.mem_map.mp mem
  rw [← image]
  refine (tensors w claim mem e).mpr ?_
  rcases List.mem_append.mp mem with front | sparse
  · exact post.1.2.1.2 claim front
  · exact post.1.1.1 claim sparse

/-- **The middle's output claims give the tail's input claims** at `reservedTailInput`, when they
give the router claims (`MiddleGivesTailCycles`) and the bytecode terms
(`MiddleGivesBytecodeTerms`), `others` lists the advice tensor claims and the auxiliary opening
reads the committed payload. The four read claims (`reservedTailInput_readValues`), the restricted
mirror claims (`reservedTailInput_mirrors`), the record claim at the registered gather weights
(`reservedTailInput_recordHolds`), the other tensor claims (`others_of_listed`) and the auxiliary
partials (`auxPost_iff_auxOpeningHolds`) are proved; the protected-write and output claims of
`memory.read` and the claimed halt come from the trace facts that the middle carries
(`M.ReservedTraceFacts`). -/
theorem middleReadiesTail_reservedTailInput
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size sheets)
    (agree : TableAgrees tview view.trace)
    (terms : ctx.MiddleGivesBytecodeTerms view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others)
    {toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview}
    (tensors : ctx.AdviceTensorsRead view certificate sparseAdvice advice tview toTensor)
    (listed : ctx.OthersListAdvice view certificate sparseAdvice advice tview otherCount others
      toTensor)
    (reads : ∀ e, aux.f e = e.2) :
    ctx.MiddleReadiesTail view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) := by
  intro w e post
  have facts := post.1.2.2
  obtain ⟨ram, mirror⟩ := ctx.reservedTailInput_mirrors view certificate routes split endpointsOf
    sparseOf sparseAdvice advice tview shape otherCount added others w e post
  obtain ⟨rs1, rs2, rdPre, ramRead⟩ := ctx.reservedTailInput_readValues view certificate routes
    split endpointsOf sparseOf sparseAdvice advice tview shape otherCount added others w e post
  exact ⟨⟨⟨rs1, rs2, rdPre, ramRead, facts.protectedWrites _ _, fun k => facts.outputs _ k⟩, ram⟩,
    terms w e post, mirror, facts.halts,
    ctx.reservedTailInput_recordHolds view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others w e post,
    ctx.others_of_listed view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview otherCount others tensors listed w e post, rest agree w e post,
    (ctx.auxPost_iff_auxOpeningHolds view aux reads w.1.1 e).mp post.1.1.2⟩

end Cycles

/-- **The reserved RV64IM verifier is certified at `reservedTailInput`**, under the premises of
`rv64imReserved_cert` without `toAux`, which holds at this map (`reservedTailInput_aux`), and
with `router` (`TailGivesRouterClaims`) in place of `checksCycles`, whose record part is proved
and whose folded column claim follows from `tableAgree` and `folded` at outputs whose cycle
points agree, which the verifier checks (`tailChecksCycles_reservedTailInput`), and with `rest`
(`MiddleGivesTailCycles`) and `terms` (`MiddleGivesBytecodeTerms`) in place of `ready`, whose
read, record, auxiliary, protected-write, output and halt parts are proved
(`middleReadiesTail_reservedTailInput`). `TailChecksAdvice` holds when `others` lists the images
of the advice claims (`listed`) under a tensor map that reads the record bits (`tensors`)
(`othersGiveAdvice_of_listed`, `tailChecksAdvice_reservedTailInput`). -/
theorem rv64imReserved_cert_reservedTailInput {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) {rows : Spec.Shape} (inst : Spec.Instance rows)
    (read : ctx.front.extended.Data → Spec.Instance.Sheets rows)
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : rows.configuration.zicclsm = false)
    (cells : PointerCellsAgree view tview)
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size cells.sheets)
    (terms : ctx.MiddleGivesBytecodeTerms view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others)
    (carried : ctx.FrontCarriesNothing)
    {toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview}
    (tensors : ctx.AdviceTensorsRead view certificate sparseAdvice advice tview toTensor)
    (listed : ctx.OthersListAdvice view certificate sparseAdvice advice tview otherCount others
      toTensor)
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount added
      others size aux cells.sheets)
    (tableAgree : TableAgrees tview view.trace) (slot : Fin shape.addedCount)
    (folded : ctx.AddedIsFolded view certificate advice tview shape added slot)
    (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size oracle aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others)).Cert :=
  ctx.rv64imReserved_cert view certificate routes split endpointsOf sparseOf sparseAdvice advice
    tview shape otherCount size oracle aux _ planned agree sparse adviceTrue inst read decoded
    noZicclsm cells
    (ctx.middleReadiesTail_reservedTailInput view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size aux cells.sheets rest tableAgree
      terms tensors listed reads)
    carried
    (ctx.tailChecksAdvice_reservedTailInput view certificate sparseAdvice advice tview shape
      otherCount added others size aux cells.sheets
      (ctx.othersGiveAdvice_of_listed view certificate sparseAdvice advice tview otherCount others
        tensors listed))
    (ctx.tailChecksCycles_reservedTailInput view certificate advice tview shape otherCount added
      others size aux cells.sheets router tableAgree slot folded)
    (ctx.reservedTailInput_aux view certificate advice tview shape otherCount added others) reads

end Rv64imContext

end BinaryJoltQed.Piop.Stages
