import BinaryJoltQed.Piop.Stages.M.Chain.ToTail
import BinaryJoltQed.Piop.Integer.Defs.CellRead
import BinaryJoltQed.Piop.Stages.M.Front.Carried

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
  `crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). The tensor claim moves the weight
  of each logical bit onto the committed cell at its address (`Rv64imContext.adviceTensor`), so it
  reads the claim's bits when those are committed there. The family's size is the length of that
  list (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:63-64`); the model
  fixes the count `otherCount` in the batch shape, and the front's share of it is fixed by the
  catalogue (`Rv64imContext.length_frontAdvice`).
* **The added column claim.** The cycle phase starts with no column claim and merges in the M
  checks' column claim (`crates/binary-jolt-verifier/src/verifier/lanes.rs:736`, lines 775-776);
  `merge_columns` adds two claims into one
  (`crates/binary-jolt-verifier/src/verifier/bigint.rs:7-20`), and RV64IM has no other column
  claim, so every added column claim is the folded column claim `M.foldedColumnClaim`.

## Main definitions

* `Rv64imContext.adviceClaimList`: the front's advice claims, then the sparse members'.
* `Rv64imContext.AdviceCountFixed`: that list has `otherCount` claims in every run.
* `Rv64imContext.frontAdviceCount`: the number of the front's advice claims.
* `Rv64imContext.SparseAdviceCountFixed`: the sparse members fill the rest (unproved).
* `Rv64imContext.adviceTensor`: the advice map at the committed addresses of the logical bits.
* `Rv64imContext.AdviceBitsCommitted`: every addressed bit is committed at its address
  (unproved).
* `Rv64imContext.AdviceClaimsAddressed`: every advice claim weights only addressed bits
  (unproved).
* `Rv64imContext.adviceOthers`: the other tensor claims, the images of that list.
* `Rv64imContext.addressedOthers`: `adviceOthers` at the advice map.
* `Rv64imContext.foldedAdded`: the added column claims, each the folded column claim.

## Main statements

* `Rv64imContext.length_frontAdvice`: the front's advice list has a fixed length.
* `Rv64imContext.adviceCountFixed_of_sparse`: `AdviceCountFixed` from `SparseAdviceCountFixed`.
* `Rv64imContext.adviceTensor_holds_iff`: the advice tensor claim reads the claim's bits.
* `Rv64imContext.adviceTensorsRead_adviceTensor`: `AdviceTensorsRead` for the advice map.
* `Rv64imContext.othersListAdvice_adviceOthers`: `OthersListAdvice` holds by definition.
* `Rv64imContext.addedIsFolded_foldedAdded`: `AddedIsFolded` holds by definition at every slot.
* `Rv64imContext.rv64imReserved_cert_adviceTailInput`: the reserved verifier is certified at the
  tail input with these claims.
* `Rv64imContext.rv64imReserved_cert_withNothingCarried`: the same at the context whose front
  carries no earlier claim, without the premise `carried`.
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
  (endpointsOf : ctx.FrontOutput → Fin frontCount → F128)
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
Rust sizes the family of `reduce.cycles` by the claims it is handed
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:63-64`), while the model
fixes `otherCount` in the batch shape. `adviceCountFixed_of_sparse` proves it from the count of
the sparse members' advice claims. -/
def AdviceCountFixed : Prop :=
  ∀ w, (ctx.adviceClaimList view certificate sparseAdvice advice w).length = otherCount

/-- **The number of the front's advice claims**: the source classes of advice kind, which are not
decoder inputs. It is fixed by the catalogue (`BoundLeaves::normalize_endpoints`,
`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints`). -/
def frontAdviceCount : ℕ :=
  ((List.finRange ctx.front.sources.pieceCount).filter fun p =>
    decide (ctx.front.sources.kind p = .advice) && !(ctx.front.sources.kind p).IsDecoder).length

/-- **The front has `frontAdviceCount` advice claims in every run**: the split values and the
drawn weights do not change which source classes are advice. -/
theorem length_frontAdvice (split : ctx.front.Split) :
    (ctx.front.claims split).normalized.advice.length = ctx.frontAdviceCount := by
  simp only [Integer.IntegerStage.claims, Integer.LeafBinding.claims, Integer.normalizeEndpoints,
    Integer.splitDecoder, List.filter_filter, List.ofFn_eq_map, List.filter_map, List.length_map]
  rfl

/-- **The sparse members' advice claims fill the other tensor claims after the front's**: in every
run the sparse members hand `otherCount - frontAdviceCount` advice claims. This is unproved here:
the model takes the sparse members' advice claims `sparseAdvice` as a parameter, while Rust appends
the advice endpoints of the sparse batch, whose number its shape fixes
(`NormalizedLeaves::append_sparse`, `crates/binary-jolt-verifier/src/bitz/leaves.rs:358-371`). -/
def SparseAdviceCountFixed : Prop :=
  ∀ u, ctx.frontAdviceCount + (sparseAdvice u).length = otherCount

/-- **The advice list has `otherCount` claims** when the sparse members' share is fixed: the front's
share is (`length_frontAdvice`). -/
theorem adviceCountFixed_of_sparse
    (sparse : ctx.SparseAdviceCountFixed view sparseAdvice otherCount) :
    ctx.AdviceCountFixed view certificate sparseAdvice advice otherCount := fun w => by
  rw [adviceClaimList, List.length_append, length_frontAdvice, sparse]

/-- **The advice map that `front::advice_claims` builds**, at the committed address `address i`
of each logical bit $i$: the tensor claim puts the weight of each bit on the cell at its address
(`Integer.addressedWeight`) and keeps the value
(`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`). The stage model has no advice
placement, so the addresses are a parameter; the configured placement gives them by
`MPlacement.adviceCell`. -/
def adviceTensor (address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ))
    (claim : Integer.LogicalClaim ctx.front.plan.system.logBits) : TensorClaim tview where
  weight := Integer.addressedWeight Finset.univ claim.weight address
  value := claim.value

/-- **Every addressed logical bit is committed at its address**: the committed cell at
`address i` is bit $i$ of the front's record bits. This is unproved here; Rust commits the advice
tensor claims at the cells of the integer placement
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:336-339`), which store the advice
words of the records; `MPlacement.ReadsAdvice` is the configured form. -/
def AdviceBitsCommitted
    (address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ)) : Prop :=
  ∀ (e : ctx.front.extended.Data) i, address i ≠ none →
    Integer.cellRead (tview.cells e) (address i) = Integer.bitValue (ctx.front.bits e.1 i)

/-- **Every advice claim weights only addressed bits**: each bit that an advice claim of the run
weights has an address. This is unproved here; an advice claim weights the bits of its source
class (`crates/binary-jolt-verifier/src/bitz/leaves.rs::BoundLeaves::normalize_endpoints`), and
the integer placement addresses every advice bit (`MPlacement.adviceCell`). -/
def AdviceClaimsAddressed
    (address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ)) : Prop :=
  ∀ w, ∀ claim ∈ ctx.adviceClaimList view certificate sparseAdvice advice w,
    ∀ i, claim.weight i ≠ 0 → address i ≠ none

/-- **The advice tensor claim reads the claim's bits**: when every bit that `claim` weights is
committed at its address, the tensor claim holds of the committed table exactly when the claim
holds on the record bits (`Integer.sum_addressedWeight_mul`). -/
theorem adviceTensor_holds_iff
    (address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ))
    {claim : Integer.LogicalClaim ctx.front.plan.system.logBits} {e : ctx.front.extended.Data}
    (placed : ∀ i, claim.weight i ≠ 0 →
      Integer.cellRead (tview.cells e) (address i) = Integer.bitValue (ctx.front.bits e.1 i)) :
    TensorClaimHolds tview (ctx.adviceTensor view tview address claim) e ↔
      claim.Holds (ctx.front.bits e.1) := by
  change claim.value = ∑ j, ∑ z, Integer.addressedWeight Finset.univ claim.weight address j z *
    tview.cells e j z ↔ _
  rw [Integer.sum_addressedWeight_mul]
  refine Eq.congr_right (Finset.sum_congr rfl fun i _ => ?_)
  by_cases zero : claim.weight i = 0
  · rw [zero, zero_mul, zero_mul]
  · rw [placed i zero]

/-- **`AdviceTensorsRead` holds for the advice map**: every advice claim of the run weights only
addressed bits, and those are committed at their addresses. -/
theorem adviceTensorsRead_adviceTensor
    {address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ)}
    (committed : ctx.AdviceBitsCommitted view tview address)
    (addressed : ctx.AdviceClaimsAddressed view certificate sparseAdvice advice address) :
    ctx.AdviceTensorsRead view certificate sparseAdvice advice tview
      (ctx.adviceTensor view tview address) :=
  fun w claim mem _ => ctx.adviceTensor_holds_iff view tview address fun i used =>
    committed _ i (addressed w claim mem i used)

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

/-- **The other tensor claims at the advice map**: `adviceOthers` for `adviceTensor` at the
addresses `address`, of length `otherCount` by `adviceCountFixed_of_sparse`. -/
abbrev addressedOthers (address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ))
    (count : ctx.SparseAdviceCountFixed view sparseAdvice otherCount) :
    ctx.ReservedMiddleOut view certificate advice → Fin otherCount → TensorClaim tview :=
  ctx.adviceOthers view certificate sparseAdvice advice tview otherCount
    (ctx.adviceTensor view tview address)
    (ctx.adviceCountFixed_of_sparse view certificate sparseAdvice advice otherCount count)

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
claims are the advice tensor claims of the advice map at the addresses `address`
(`addressedOthers`) and the added column claims are the folded column claim (`foldedAdded`).
Compared with `rv64imReserved_cert_reservedTailInput`, the premises `listed` and `folded` hold by
definition, `tableAgree` follows from `cells`, `tensors` follows from `committed` and `addressed`
(`adviceTensorsRead_adviceTensor`), and the premise `slot` becomes `columns`: the batch has an
added column claim, as Rust's cycle phase has one after the M checks merge theirs in
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:775-776`). `count` fixes the number of the
sparse members' advice claims (`SparseAdviceCountFixed`). -/
theorem rv64imReserved_cert_adviceTailInput {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) {rows : Spec.Shape} (inst : Spec.Instance rows)
    (read : ctx.front.extended.Data → Spec.Instance.Sheets rows)
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : rows.configuration.zicclsm = false)
    (cells : PointerCellsAgree view tview)
    {address : Fin (2 ^ ctx.front.plan.system.logBits) → Option (ℕ × ℕ)}
    (count : ctx.SparseAdviceCountFixed view sparseAdvice otherCount)
    (rest : ctx.MiddleGivesTailCycles view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.addressedOthers view certificate sparseAdvice advice tview otherCount address count)
      size cells.sheets)
    (terms : ctx.MiddleGivesBytecodeTerms view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.addressedOthers view certificate sparseAdvice advice tview otherCount address count))
    (carried : ctx.FrontCarriesNothing)
    (committed : ctx.AdviceBitsCommitted view tview address)
    (addressed : ctx.AdviceClaimsAddressed view certificate sparseAdvice advice address)
    (router : ctx.TailGivesRouterClaims view certificate advice tview shape otherCount
      (ctx.foldedAdded view certificate advice tview shape)
      (ctx.addressedOthers view certificate sparseAdvice advice tview otherCount address count)
      size aux cells.sheets)
    (columns : 0 < shape.addedCount) (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size oracle aux
      (ctx.reservedTailInput view certificate advice tview shape otherCount
        (ctx.foldedAdded view certificate advice tview shape)
        (ctx.addressedOthers view certificate sparseAdvice advice tview otherCount address
          count))).Cert :=
  ctx.rv64imReserved_cert_reservedTailInput view certificate routes split endpointsOf sparseOf
    sparseAdvice advice tview shape otherCount (ctx.foldedAdded view certificate advice tview shape)
    (ctx.addressedOthers view certificate sparseAdvice advice tview otherCount address count) size
    oracle aux planned agree sparse adviceTrue inst read decoded noZicclsm cells rest terms carried
    (ctx.adviceTensorsRead_adviceTensor view certificate sparseAdvice advice tview committed
      addressed)
    (ctx.othersListAdvice_adviceOthers view certificate sparseAdvice advice tview otherCount
      (ctx.adviceTensor view tview address)
      (ctx.adviceCountFixed_of_sparse view certificate sparseAdvice advice otherCount count))
    router cells.tableAgrees ⟨0, columns⟩
    (ctx.addedIsFolded_foldedAdded view certificate advice tview shape ⟨0, columns⟩) reads

section NothingCarried

variable (c : Rv64imContext) (view : BridgeView c.withNothingCarried.front.extended)
  (certificate : PointerCertificateView view) (routes : Routes.Context)
  {frontCount sparseCount : ℕ}
  (split : frontCount + sparseCount = view.registration.endpointCount)
  (endpointsOf : c.withNothingCarried.FrontOutput → Fin frontCount → F128)
  (sparseOf : M.HostedOuterOutput view c.withNothingCarried.hostedSteps → Fin sparseCount → F128)
  (sparseAdvice : M.HostedOuterOutput view c.withNothingCarried.hostedSteps →
    List (Integer.LogicalClaim c.withNothingCarried.front.plan.system.logBits))
  (advice : M.CyclesNativeOut view → F128)
  (tview : TableView view.admitted c.withNothingCarried.front.extended)
  (shape : CycleBatchShape view.admitted) (otherCount : ℕ)
  (size : familySize shape = certificate.readCount + otherCount) (oracle : TraceOracle tview)
  (aux : AuxClaimOracle c.withNothingCarried.front.levels c.withNothingCarried.front.extended)

/-- **The reserved RV64IM verifier is certified at the tail input Rust builds, with the front
carrying nothing**: `rv64imReserved_cert_adviceTailInput` at the context `c.withNothingCarried`,
whose front carries no claim of an earlier stage, so the premise `carried` holds by definition
(`frontCarriesNothing_withNothingCarried`). -/
theorem rv64imReserved_cert_withNothingCarried {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound}
    (planned : c.withNothingCarried.PlannedSource hProth hCount)
    (agree : c.withNothingCarried.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view c.withNothingCarried.hostedSteps split sparseOf
      (c.withNothingCarried.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) {rows : Spec.Shape} (inst : Spec.Instance rows)
    (read : c.withNothingCarried.front.extended.Data → Spec.Instance.Sheets rows)
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : rows.configuration.zicclsm = false)
    (cells : PointerCellsAgree view tview)
    {address : Fin (2 ^ c.withNothingCarried.front.plan.system.logBits) → Option (ℕ × ℕ)}
    (count : c.withNothingCarried.SparseAdviceCountFixed view sparseAdvice otherCount)
    (rest : c.withNothingCarried.MiddleGivesTailCycles view certificate routes split endpointsOf
      sparseOf sparseAdvice advice tview shape otherCount
      (c.withNothingCarried.foldedAdded view certificate advice tview shape)
      (c.withNothingCarried.addressedOthers view certificate sparseAdvice advice tview otherCount
        address count)
      size cells.sheets)
    (terms : c.withNothingCarried.MiddleGivesBytecodeTerms view certificate routes split
      endpointsOf sparseOf sparseAdvice advice tview shape otherCount
      (c.withNothingCarried.foldedAdded view certificate advice tview shape)
      (c.withNothingCarried.addressedOthers view certificate sparseAdvice advice tview otherCount
        address count))
    (committed : c.withNothingCarried.AdviceBitsCommitted view tview address)
    (addressed : c.withNothingCarried.AdviceClaimsAddressed view certificate sparseAdvice advice
      address)
    (router : c.withNothingCarried.TailGivesRouterClaims view certificate advice tview shape
      otherCount (c.withNothingCarried.foldedAdded view certificate advice tview shape)
      (c.withNothingCarried.addressedOthers view certificate sparseAdvice advice tview otherCount
        address count)
      size aux cells.sheets)
    (columns : 0 < shape.addedCount) (reads : ∀ e, aux.f e = e.2) :
    (c.withNothingCarried.rv64imReservedOStage view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount cells.sheets size oracle aux
      (c.withNothingCarried.reservedTailInput view certificate advice tview shape otherCount
        (c.withNothingCarried.foldedAdded view certificate advice tview shape)
        (c.withNothingCarried.addressedOthers view certificate sparseAdvice advice tview
          otherCount address count))).Cert :=
  c.withNothingCarried.rv64imReserved_cert_adviceTailInput view certificate routes split
    endpointsOf sparseOf sparseAdvice advice tview shape otherCount size oracle aux planned agree
    sparse adviceTrue inst read decoded noZicclsm cells count rest terms
    c.frontCarriesNothing_withNothingCarried committed addressed router columns reads

end NothingCarried

end Rv64imContext

end BinaryJoltQed.Piop.Stages
