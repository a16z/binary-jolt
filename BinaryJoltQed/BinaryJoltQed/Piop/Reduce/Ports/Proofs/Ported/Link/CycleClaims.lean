import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Languages
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.Opening

/-!
# The early claims hold when the cycle reduction's input claims hold

The early link claims join the tensor claims of the cycle reduction's family member. That stage
takes them as input claims about the committed table. This file proves that the cycle stage's
input claims give `EarlyClaimsHold`, the premise of the early opening.

## The two forms agree

An early tensor claim and a cycle tensor claim have the same form. Both are a weight on each
cell, indexed by cycle row and committed column, and a claimed value. Both say that the weighted
sum of the cells is the value. So the translation keeps the weight and the value
(`EarlyTensorClaim.toCycles`), and the two statements are the same sum.

## The one missing fact

The cycle stage's input names its family claims by index. Nothing here says that the early claims
are among them. That is `EarlyClaimsInFamily`. The Keccak link stage supplies it. Rust places each
partition's early claims before the GKR record claims
(`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:301`, in `finish`;
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:101`, `prepend_record_claims`).

No Lean model of the link stage exposes those claims yet. The cycle stage's record projection
takes its family claims as a free field (`Cycles.Upstream.family`). The one field it needs is the
link stage's routed claims, each partition's early claims first, with the law that each routed
claim is a family claim. `EarlyClaimsInFamily` then follows by membership.

## Main definitions

* `EarlyTensorClaim.toCycles`: an early claim as a tensor claim of the cycle reduction.
* `EarlyClaimsInFamily`: every early claim is one of the family member's tensor claims.

## Main statements

* `earlyClaimsHold_of_inputClaimsHold`: the cycle input claims give `EarlyClaimsHold`.
* `EarlyPartition.sentOutputsAreColumns_of_inputClaims`: the sent outputs are the record columns,
  from the cycle input claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- **An early claim as a tensor claim of the cycle reduction**: the same cell weights and the
same value.

The early claim's grid is indexed by the cycle rows and the committed columns of `view`.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs:836` (`TensorClaim`) -/
def EarlyTensorClaim.toCycles {view : Cycles.TableView admitted O}
    (claim : EarlyTensorClaim (2 ^ admitted.logT) (256 * 2 ^ view.logCommittedSheets)) :
    Cycles.TensorClaim view :=
  ⟨claim.weight, claim.value⟩

/-- **The early claims are among the family member's tensor claims.**

Each claim of `claims` is, after `toCycles`, the family claim at some index of `input`. The Keccak
link stage supplies this fact: it hands each partition's early claims to the cycle reduction.

`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:290` (`finish`),
`crates/binary-jolt-verifier/src/stages/link/keccak.rs:101` (`prepend_record_claims`) -/
def EarlyClaimsInFamily (view : Cycles.TableView admitted O) (shape : Cycles.BatchShape admitted)
    (input : Cycles.ConfiguredInput view shape)
    (claims : List (EarlyTensorClaim (2 ^ admitted.logT) (256 * 2 ^ view.logCommittedSheets))) :
    Prop :=
  ∀ claim ∈ claims, ∃ index, input.family index = claim.toCycles

/-- **An early claim holds exactly when its cycle form does.** Both say that the weighted sum of
`view.cells data` is the claimed value. -/
theorem EarlyTensorClaim.holds_iff_toCycles {view : Cycles.TableView admitted O}
    (claim : EarlyTensorClaim (2 ^ admitted.logT) (256 * 2 ^ view.logCommittedSheets))
    (data : O.Data) :
    claim.Holds (view.cells data) ↔
      ∑ j, ∑ z, claim.toCycles.weight j z * view.cells data j z = claim.toCycles.value :=
  Iff.rfl

/-- **The cycle input claims give the early opening's premise.**

Read the premises as follows. `holds`: the cycle reduction's input claims are true of `data`;
its family clause says each family claim is true of `view.cells data`. `placed`: each early
claim is one of those family claims. -/
theorem earlyClaimsHold_of_inputClaimsHold {view : Cycles.TableView admitted O}
    {shape : Cycles.BatchShape admitted} {input : Cycles.ConfiguredInput view shape}
    {data : O.Data}
    {claims : List (EarlyTensorClaim (2 ^ admitted.logT) (256 * 2 ^ view.logCommittedSheets))}
    (holds : Cycles.InputClaimsHold view shape input data)
    (placed : EarlyClaimsInFamily view shape input claims) :
    EarlyClaimsHold (view.cells data) claims := by
  intro claim member
  obtain ⟨index, same⟩ := placed claim member
  have family := holds.2.2.2.2.2.1 index
  rw [same] at family
  exact (claim.holds_iff_toCycles data).2 family

/-- **The sent early outputs are the record columns, from the cycle input claims.**

This is `EarlyPartition.sentOutputsAreColumns_of_checks` with its opening premise discharged by
the cycle reduction. `passed`: the checks Rust makes at once pass. `holds` and `placed`: the cycle
input claims hold, and the early claims are among them. `columnsAreReads`: the model's record
columns are what the reads compute from the committed cells. -/
theorem EarlyPartition.sentOutputsAreColumns_of_inputClaims {view : Cycles.TableView admitted O}
    {shape : Cycles.BatchShape admitted} {input : Cycles.ConfiguredInput view shape}
    (P : EarlyPartition O) (data : O.Data) (point : Fin P.recordBits → F128)
    (reads : Fin P.wire → EarlyOutputRead (2 ^ admitted.logT) (256 * 2 ^ view.logCommittedSheets))
    (sent : List F128) (passed : ConstantChecksPass reads sent)
    (holds : Cycles.InputClaimsHold view shape input data)
    (placed : EarlyClaimsInFamily view shape input (earlyLinkClaims reads sent))
    (columnsAreReads : P.ColumnsAreReads data point reads (view.cells data)) :
    P.SentOutputsAreColumns data point sent :=
  P.sentOutputsAreColumns_of_checks data point reads (view.cells data) sent passed
    (earlyClaimsHold_of_inputClaimsHold holds placed) columnsAreReads

end BinaryJoltQed.Piop.Reduce.Ports.Ported
