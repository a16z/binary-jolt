import BinaryJoltQed.Piop.Stages.M.Chain.ToTail

/-!
# The RV64IM tail input as Rust builds it

`Rv64imContext.reservedTailInput` takes the added column claims and the other tensor claims of
`reduce.cycles` as parameters. This file fixes both as Rust builds them in the reserved RV64IM
verifier and instantiates `Rv64imContext.rv64imReserved_cert_reservedTailInput` there.

* **The other tensor claims.** Rust appends the sparse members' advice endpoints to the front's
  normalized advice (`NormalizedLeaves::append_sparse`,
  `crates/binary-jolt-verifier/src/bitz/leaves.rs:358-371`), turns each into a tensor claim on
  the committed table (`front::advice_claims`,
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`) and appends those
  after the pointer reads of the M family (`extend_integer_advice`,
  `crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). The family's size is the length
  of that list (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:63-64`);
  the model fixes the count `otherCount` in the batch shape, so the list must have that length
  (`Rv64imContext.AdviceCountFixed`).
* **The added column claim.** The cycle phase starts with no column claim and merges in the M
  checks' column claim (`crates/binary-jolt-verifier/src/verifier/lanes.rs:736`, lines 775-776);
  `merge_columns` adds two claims into one
  (`crates/binary-jolt-verifier/src/verifier/bigint.rs:7-20`), and RV64IM has no other column
  claim, so every added column claim is the folded column claim `M.foldedColumnClaim`.

## Main definitions

* `Rv64imContext.adviceClaimList`: the front's advice claims, then the sparse members'.
* `Rv64imContext.AdviceCountFixed`: that list has `otherCount` claims in every run (unproved).
* `Rv64imContext.adviceOthers`: the other tensor claims, the images of that list.
* `Rv64imContext.foldedAdded`: the added column claims, each the folded column claim.

## Main statements

* `Rv64imContext.othersListAdvice_adviceOthers`: `OthersListAdvice` holds by definition.
* `Rv64imContext.addedIsFolded_foldedAdded`: `AddedIsFolded` holds by definition at every slot.
* `Rv64imContext.rv64imReserved_cert_adviceTailInput`: the reserved verifier is certified at the
  tail input with these claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView PointerCertificateView)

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

/-- **The advice claims of the middle's output `w`, in Rust's order**: the front's normalized
advice claims, then the sparse members' advice claims, as `NormalizedLeaves::append_sparse`
appends them (`crates/binary-jolt-verifier/src/bitz/leaves.rs:358-371`). -/
def adviceClaimList (w : ctx.ReservedMiddleOut view certificate advice) :
    List (Integer.LogicalClaim ctx.front.plan.system.logBits) :=
  (ctx.front.claims w.1.1.2.1.1.2).normalized.advice ++ sparseAdvice w.1.1

/-- **The number of advice claims is the batch's count of other tensor claims**, in every run.
This is unproved here. Rust sizes the family of `reduce.cycles` by the claims it is handed
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:63-64`), while the model
fixes `otherCount` in the batch shape; the count of advice claims is a fact of the catalogue and
of the sparse members' shape, not of the transcript. -/
def AdviceCountFixed : Prop :=
  ∀ w, (ctx.adviceClaimList view certificate sparseAdvice advice w).length = otherCount

/-- **The other tensor claims of `reduce.cycles` as Rust builds them**: claim `j` is the image
under the advice map `toTensor` of advice claim `j` (`adviceClaimList`). Rust appends these after
the pointer reads of the M family (`extend_integer_advice`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). -/
def adviceOthers
    (toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview)
    (count : ctx.AdviceCountFixed view certificate sparseAdvice advice otherCount)
    (w : ctx.ReservedMiddleOut view certificate advice) (j : Fin otherCount) : TensorClaim tview :=
  ((ctx.adviceClaimList view certificate sparseAdvice advice w).map toTensor).get
    (j.cast (by rw [List.length_map, count w]))

/-- **The other tensor claims list the advice tensor claims**: `OthersListAdvice` holds for
`adviceOthers` by definition. -/
theorem othersListAdvice_adviceOthers
    (toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview)
    (count : ctx.AdviceCountFixed view certificate sparseAdvice advice otherCount) :
    ctx.OthersListAdvice view certificate sparseAdvice advice tview otherCount
      (ctx.adviceOthers view certificate sparseAdvice advice tview otherCount toTensor count)
      toTensor := by
  intro w
  refine List.ext_get (by rw [List.length_ofFn, ← count w, adviceClaimList, List.length_map])
    fun n _ _ => ?_
  simp only [List.get_eq_getElem, List.getElem_ofFn, adviceOthers, Fin.val_cast]
  rfl

/-- **The added column claims of `reduce.cycles` as Rust builds them**: every one is the folded
column claim of the M checks (`M.foldedColumnClaim`). The cycle phase starts with no column claim
and merges in the M checks' claim
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:736`, lines 775-776). -/
def foldedAdded (w : ctx.ReservedMiddleOut view certificate advice) (_ : Fin shape.addedCount) :
    AddedColumnClaim tview.traceColumns :=
  M.foldedColumnClaim view tview (ctx.middleCycles view certificate advice w) w.2.value

/-- **Every added column claim is the folded column claim**: `AddedIsFolded` holds for
`foldedAdded` by definition. -/
theorem addedIsFolded_foldedAdded (slot : Fin shape.addedCount) :
    ctx.AddedIsFolded view certificate advice tview shape
      (ctx.foldedAdded view certificate advice tview shape) slot :=
  fun _ => rfl

variable (size : familySize shape = certificate.readCount + otherCount)
  (oracle : TraceOracle tview) (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)

/-- **The reserved RV64IM verifier is certified at the tail input Rust builds**: the other tensor
claims are the advice tensor claims (`adviceOthers`) and the added column claims are the folded
column claim (`foldedAdded`). Compared with `rv64imReserved_cert_reservedTailInput`, the premises
`listed` and `folded` hold by definition, `tableAgree` follows from `cells`, and the premise
`slot` becomes `columns`: the batch has an added column claim, as Rust's cycle phase has one
after the M checks merge theirs in
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:775-776`). `count` fixes the number of advice
claims (`AdviceCountFixed`). -/
theorem rv64imReserved_cert_adviceTailInput {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) (none : ∀ d, M.NoStraddleRecords view d)
    (cells : PointerCellsAgree view tview)
    {toTensor : Integer.LogicalClaim ctx.front.plan.system.logBits → TensorClaim tview}
    (count : ctx.AdviceCountFixed view certificate sparseAdvice advice otherCount)
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.adviceOthers view certificate sparseAdvice advice tview otherCount toTensor count)
      size cells.sheets)
    (terms : ctx.MiddleGivesBytecodeTerms view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.adviceOthers view certificate sparseAdvice advice tview otherCount toTensor count))
    (carried : ctx.FrontCarriesNothing)
    (tensors : ctx.AdviceTensorsRead view tview toTensor)
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.adviceOthers view certificate sparseAdvice advice tview otherCount toTensor count)
      size aux cells.sheets)
    (shared : ctx.MiddleCyclePointsShared view certificate advice)
    (columns : 0 < shape.addedCount) (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size oracle aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount
        (ctx.foldedAdded view certificate advice tview shape)
        (ctx.adviceOthers view certificate sparseAdvice advice tview otherCount toTensor
          count))).Cert :=
  ctx.rv64imReserved_cert_reservedTailInput view certificate routes split endpointsOf sparseOf
    sparseAdvice advice tview shape otherCount _ _ size oracle aux planned agree sparse adviceTrue
    none cells rest terms carried tensors
    (ctx.othersListAdvice_adviceOthers view certificate sparseAdvice advice tview otherCount
      toTensor count)
    router cells.tableAgrees shared ⟨0, columns⟩
    (ctx.addedIsFolded_foldedAdded view certificate advice tview shape ⟨0, columns⟩) reads

end Rv64imContext

end BinaryJoltQed.Piop.Stages
