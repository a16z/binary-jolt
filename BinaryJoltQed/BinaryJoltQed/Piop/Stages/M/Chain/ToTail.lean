import BinaryJoltQed.Piop.Stages.M.ChainCert
import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Concrete

/-!
# From the output of the reserved RV64IM middle to the input of the tail

The tail of the reserved RV64IM verifier reads its input from the middle's output
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`): the slot and cycle points and the
sent cells of `router.cycles`, the `Advice(r₃)` cell, the record claim that the M checks leave,
the tensor claims of `reduce.cycles` built from the advice claims
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:352-354`) and the auxiliary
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
  in RV64I. `Rv64imContext.middleReadiesTail_reservedTailInput` proves it with the read, record
  and auxiliary claims, from one premise on the claims about the native cells, the mirror claims
  and the tensor claims (`Rv64imContext.MiddleGivesTailCycles`).
* `TailChecksCycles` was false when the M checks carried the whole output claim of
  `router.cycles`, including the gather's claim that each sent weight $W_j(r_3)$ is the true one:
  the tail reads the weights only through the record claim $\sum_j c_j W_j + \beta\,
  \mathrm{count}_M$, so with one source and a drawn coefficient $c_0 = 0$ a false sent weight
  leaves every input claim of the tail true. The M checks now carry only the claims of
  `router.cycles` that they do not test (`M.CyclesCarried`) and give back the weights and the
  column reads from their own input claims (`M.cyclesPost_iff_carried`). In that form the record
  part is proved (`Rv64imContext.tailChecksCycles_reservedTailInput`); the carried claims, the
  advice cell and the folded column claim stay one premise
  (`Rv64imContext.TailGivesRouterClaims`).

## Main definitions

* `M.baseCell`: a native cell of the output of `router.cycles` for RV64IM.
* `Rv64imContext.reservedTailInput`: the tail input from the middle's output.
* `Rv64imContext.TailGivesRouterClaims`: the tail's input claims give back the carried claims of
  `router.cycles`, the advice cell and the folded column claim (unproved).
* `Rv64imContext.MiddleGivesTailCycles`: the middle's output claims give the tail's claims about
  the native cells, the mirror claims and the tensor claims (unproved).
* `Rv64imContext.OthersGiveAdvice`: true tensor claims `others` give the advice claims
  (unproved).

## Main statements

* `Rv64imContext.reservedTailInput_aux`: its auxiliary claim is the auxiliary member's output.
* `Rv64imContext.reservedTailInput_recordHolds`: on the middle's output claims, its record claim
  holds at the registered gather weights.
* `Rv64imContext.reservedTailInput_readValues`: on the middle's output claims, its four read
  claims of `memory.read` hold.
* `M.recordClaim_eq_recordTotal`: a true record input claim makes the M checks' record claim
  true.
* `Rv64imContext.tailChecksCycles_reservedTailInput`: `TailChecksCycles` at this map from
  `TailGivesRouterClaims`.
* `Rv64imContext.middleReadiesTail_reservedTailInput`: `MiddleReadiesTail` at this map from
  `MiddleGivesTailCycles`.
* `Rv64imContext.tailChecksAdvice_reservedTailInput`: `TailChecksAdvice` at this map from
  `OthersGiveAdvice`.
* `Rv64imContext.rv64imReserved_cert_reservedTailInput`: the reserved verifier is certified at this
  map, without the condition `toAux`, with `TailGivesRouterClaims` for `TailChecksCycles`,
  `MiddleGivesTailCycles` for `MiddleReadiesTail` and `OthersGiveAdvice` for `TailChecksAdvice`.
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

/-- **The tail's input claims give back the claims of `router.cycles` that the M checks carry**,
at `reservedTailInput`: on true input claims of the tail and the trace facts, the carried claims
of `router.cycles` (`M.CyclesCarried`: the native cells, the mirror side and the gather's cells)
and the `Advice(r₃)` cell are true, and so is the folded column claim
$\sum_k \gamma_k\,\mathrm{read}_k = \sum_k \gamma_k\,\overline{\mathrm{read}}_k$. This is
unproved here. `memory.read`, `memory.bytecode` and `reduce.cycles` read the native cells, the
`Advice` term of `memory.bytecode` reads the advice cell, and Rust hands the folded column claim to
`reduce.cycles` as an added column claim (`ReadPlan::column_claim`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:137-169`), which `reservedTailInput` takes
as the parameter `added`. -/
def TailGivesRouterClaims : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others w) e →
    M.ReservedTraceFacts view certificate e →
    (ctx.reservedRecordView view certificate advice).Keep (M.CyclesCarried view)
        (ctx.middleCycles view certificate advice w) e ∧
      ∑ k, w.2.value k * (ctx.reservedRecordView view certificate advice).reads
          (ctx.middleCycles view certificate advice w) k =
        ∑ k, w.2.value k * (ctx.reservedRecordView view certificate advice).trueReads
          (ctx.middleCycles view certificate advice w) e k

/-- **The tail's input claims give back the M checks' output claims** at `reservedTailInput`,
when they give back the carried claims of `router.cycles` (`TailGivesRouterClaims`). The record
claim is proved: the tail reads $c_{\mathrm{rec}}$ at the registered gather weights, and a true
$c_{\mathrm{rec}}$ is the sum the record member proves (`M.recordClaim_eq_recordTotal`). -/
theorem tailChecksCycles_reservedTailInput
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount added others
      size aux sheets) :
    ctx.TailChecksCycles view certificate advice tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) :=
  fun w e tail facts => ⟨(router w e tail facts).1,
    M.recordClaim_eq_recordTotal view certificate advice w.2 e tail.record,
    (router w e tail facts).2⟩

/-- **True tensor claims of `reduce.cycles` give the advice claims**: whenever the tensor claims
`others w` hold of the committed table, the front's advice claims and the sparse members' advice
claims hold on the record bits. This is unproved here; it is a fact of the map `others` from the
advice leaves to tensor claims, which the reserved verifier leaves abstract (`front::advice_claims`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:352-354`;
`extend_integer_advice`, `crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). It reads
neither the tail nor the transcript. -/
def OthersGiveAdvice : Prop :=
  ∀ (w : ctx.ReservedMiddleOut view certificate advice) (e : ctx.front.extended.Data),
    (∀ j, TensorClaimHolds tview (others w j) e) →
    (∀ claim ∈ (ctx.front.claims w.1.1.2.1.1.2).normalized.advice,
      claim.Holds (ctx.front.bits e.1)) ∧
    ∀ claim ∈ sparseAdvice w.1.1, claim.Holds (ctx.front.bits e.1)

/-- **The tail's input claims give back the advice claims** at `reservedTailInput`, when true
tensor claims `others` give them (`OthersGiveAdvice`): the tail's input claims include the tensor
claims of `reduce.cycles` other than the pointer claims (`MTailInputHolds.others`). -/
theorem tailChecksAdvice_reservedTailInput
    (give : ctx.OthersGiveAdvice view certificate sparseAdvice advice tview otherCount others) :
    ctx.TailChecksAdvice view certificate sparseAdvice advice tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) :=
  fun w e tail => give w e tail.others

/-- **The middle's output claims give the tail's claims about the native cells, the mirror
claims and the tensor claims** at `reservedTailInput`: the restricted RAM and bytecode mirror
claims at $r_3$, the terms of `memory.bytecode` that the memory stages do not leave (the fetched
cells, the `Advice` term and the entry and membership terms), the tensor claims `others` and the
router claims of `reduce.cycles`. This is unproved here. In RV64I the output claims of
`router.cycles` give them (`routerCyclesDeferred_post_iff_tailPre`); here they also depend on the
parameters `added` and `others`, which the reserved verifier leaves abstract, and the entry term
on an honest trace (`EntryPc` for RV64I).
`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104` -/
def MiddleGivesTailCycles : Prop :=
  ∀ w e, (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post w e →
    let x := ctx.reservedTailInput view certificate advice tview shape otherCount added others w
    RamMirrorRestricted view.admitted (mReadInputOf x).r₃ (view.trace e) ∧
      (∀ y z s, configuredGroup s ≠ some .read → configuredGroup s ≠ some .value →
        configuredClaimedValue view.bytecode (mBytecodeInputOf x y z).1 s =
          configuredTrueValue view.bytecode (rv64imAdvice view.bytecode)
            (mBytecodeInputOf x y z).1 (view.trace e) s) ∧
      BytecodeMirrorRestricted view.admitted x.r₃ (view.trace e) ∧
      (∀ j, TensorClaimHolds tview (x.others j) e) ∧
      ∀ y z b, MRouterCycleClaims tview shape
        (mCycleInputOf (M.pointerFamily view certificate tview sheets size) x y z b) e

/-- **The middle's output claims give the tail's input claims** at `reservedTailInput`, when they
give the claims about the native cells, the mirror claims and the tensor claims
(`MiddleGivesTailCycles`) and the auxiliary opening reads the committed payload. The four read
claims (`reservedTailInput_readValues`), the record claim at the registered gather weights
(`reservedTailInput_recordHolds`) and the auxiliary partials (`auxPost_iff_auxOpeningHolds`) are
proved; the protected-write and output claims of `memory.read` and the claimed halt come from the
trace facts that the middle carries (`M.ReservedTraceFacts`). -/
theorem middleReadiesTail_reservedTailInput
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size sheets)
    (reads : ∀ e, aux.f e = e.2) :
    ctx.MiddleReadiesTail view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount sheets size aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others) := by
  intro w e post
  have facts := post.1.2.2
  obtain ⟨ram, bytecode, mirror, tensors, cycles⟩ := rest w e post
  obtain ⟨rs1, rs2, rdPre, ramRead⟩ := ctx.reservedTailInput_readValues view certificate routes
    split endpointsOf sparseOf sparseAdvice advice tview shape otherCount added others w e post
  exact ⟨⟨⟨rs1, rs2, rdPre, ramRead, facts.protectedWrites _ _, fun k => facts.outputs _ k⟩, ram⟩,
    bytecode, mirror, facts.halts,
    ctx.reservedTailInput_recordHolds view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others w e post,
    tensors, cycles, (ctx.auxPost_iff_auxOpeningHolds view aux reads w.1.1 e).mp post.1.1.2⟩

end Cycles

/-- **The reserved RV64IM verifier is certified at `reservedTailInput`**, under the premises of
`rv64imReserved_cert` without `toAux`, which holds at this map (`reservedTailInput_aux`), and
with `router` (`TailGivesRouterClaims`) in place of `checksCycles`, whose record part is proved
(`tailChecksCycles_reservedTailInput`), and with `rest` (`MiddleGivesTailCycles`) in place of
`ready`, whose read, record, auxiliary, protected-write, output and halt parts are proved
(`middleReadiesTail_reservedTailInput`). `TailChecksAdvice` becomes `give` (`OthersGiveAdvice`),
a fact of the map `others` alone (`tailChecksAdvice_reservedTailInput`). -/
theorem rv64imReserved_cert_reservedTailInput {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) (none : ∀ d, M.NoStraddleRecords view d)
    (cells : PointerCellsAgree view tview)
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size cells.sheets)
    (carried : ctx.FrontCarriesNothing)
    (give : ctx.OthersGiveAdvice view certificate sparseAdvice advice tview otherCount others)
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount added
      others size aux cells.sheets)
    (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size oracle aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount added others)).Cert :=
  ctx.rv64imReserved_cert view certificate routes split endpointsOf sparseOf sparseAdvice advice
    tview shape otherCount size oracle aux _ planned agree sparse adviceTrue none cells
    (ctx.middleReadiesTail_reservedTailInput view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount added others size aux cells.sheets rest reads)
    carried
    (ctx.tailChecksAdvice_reservedTailInput view certificate sparseAdvice advice tview shape
      otherCount added others size aux cells.sheets give)
    (ctx.tailChecksCycles_reservedTailInput view certificate advice tview shape otherCount added
      others size aux cells.sheets router)
    (ctx.reservedTailInput_aux view certificate advice tview shape otherCount added others) reads

end Rv64imContext

end BinaryJoltQed.Piop.Stages
