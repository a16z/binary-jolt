import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.BatchTerms
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.KeccakResidual
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.BigintResidual

/-!
# The Keccak and Xbigint residual checks, from the reader law

`keccak_checked_residual` and `bigint_checked_residual` take the premise `agree`: every member of
the batch, the ported family's included, has its terminal equal to its summand. This file
restates both theorems with that premise split (`termsAgree_of_ported`). The ported family's
part follows from its descriptor's reader law `FieldsOpenColumns`, and its link members' part
from `LinksReadFields`. The premise `others` covers
only the native part, the earlier claims and the other families.

## What the reader law asks of the model

The Keccak and Xbigint descriptors take their endpoint fields and readers from a
`PortedGeometry`, a parameter. The law says that each reader picks, out of the honest fields
at the member's point, the opening of the column it stands for. For a Keccak partition these
columns are the selectors and masked increments of `keccakSelector` and `keccakIncrement`, and
the geometry's cycle, head, carry, base and padding columns. For an Xbigint class they are the
same with `bigintSelector` and `bigintIncrement`. Rust sends these fields from the access member
(`with_port_members`). It checks them as tensor claims of the next batch
(`PortClaims::new_fused`). The geometry that builds the fields must prove the law.

## Main statements

* `keccak_checked_residual_of_opened`: `keccak_checked_residual` with the reader law.
* `bigint_checked_residual_of_opened`: `bigint_checked_residual` with the reader law.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Interaction Verifier.Transcript
open BinaryJoltQed.Piop.Ports (PortId KeccakPortRecord BigintPortRecord)
open Router.Slots (Checked)
open Memory.Bytecode.HostComposition (errors)
open Memory.Read.Epoch1 (Endpoint)
open General

variable {O : OracleBundle} {S : Type}
  (contracts : PortId → PortFamilyContract O S) (ids : List PortId)
  {shape : Hosted.NativeShape} (native : Hosted.NativePart O shape)
  (preceding : List (HostedClaim O)) (nativeTargets : Fin shape.claimCount → F128)

/-- **The port reduction checks the Keccak increment residual, given the reader law.** This is
`keccak_checked_residual` with its premise `agree` replaced by three premises.

Why each new premise is there:
* `opens`: the Keccak descriptor's readers find each column's opening in the honest fields.
  With it the Keccak members' terminals are their summands (`ofDescriptor_claims_agree`).
* `reads`: each link member's terminal is its summand on the honest fields. The link
  development proves it for `LinkAddr` and `LinkWeights`.
* `agreeOthers`: the native part, the earlier claims and every other family agree.

The other premises are those of `keccak_checked_residual`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:125` (`prepare_ports`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem keccak_checked_residual_of_opened (sponge : Bool) (called : Fin 2 → Bool) (capacity : ℕ)
    (records : O.Data → List KeccakPortRecord) (p : Fin 6 → F128) (endpoints : S → List Endpoint)
    (geometry : PortedGeometry O S (keccakLaneBits sponge called) (keccakRecordBits capacity) 2
      (keccakPortCount sponge))
    (laws : (keccakDescriptor sponge called capacity records p endpoints geometry).DegreeLaws)
    (statement : S) (data : O.Data) (listed : PortId.keccak sponge ∈ ids)
    (address : LinkMember O S)
    (named : contracts (.keccak sponge) =
      ((PortedFamily.ofDescriptor (keccakDescriptor sponge called capacity records p endpoints
        geometry) laws).withLinks
        (keccakLinks address)).contract)
    {post : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ General.portShapes contracts ids) →
        O.Data → Prop}
    (others : ∀ id ∈ ids, id ≠ .keccak sponge → (contracts id).Lawful)
    (opens : (keccakDescriptor sponge called capacity records p endpoints
      geometry).FieldsOpenColumns)
    (reads : (keccakDescriptor sponge called capacity records p endpoints
      geometry).LinksReadFields (keccakLinks address))
    (agreeOthers : OthersTermsAgree contracts ids native preceding statement (.keccak sponge))
    (finish : ∀ draws result e, result.2.2.2.2.isNone = true →
      post (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage native
        (membersAt contracts ids preceding statement draws))
    (fits : (records data).length ≤ capacity)
    (active : ∀ record ∈ records data, KeccakCalled called record) :
    Checked (portProtocol contracts ids native preceding nativeTargets statement) data
      (geometry.residualClaim statement =
        (keccakReads sponge (records data) (endpoints statement)).incrementPart p)
      post
      (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError shape (claimShapes preceding ++ General.portShapes contracts ids))
        (fun _ => 0))) :=
  keccak_checked_residual contracts ids native preceding nativeTargets sponge called capacity
    records p endpoints geometry laws statement data listed address named others
    (termsAgree_of_ported contracts ids native preceding laws opens reads statement listed named
      agreeOthers)
    finish fits active

/-- **The port reduction checks the Xbigint increment residual, given the reader law.** This is
`bigint_checked_residual` with its premise `agree` replaced by three premises.

Why each new premise is there:
* `opens`: the Xbigint descriptor's readers find each column's opening in the honest fields.
  With it the Xbigint members' terminals are their summands (`ofDescriptor_claims_agree`).
* `reads`: each link member's terminal is its summand on the honest fields. The link
  development proves it for `LinkAddr` and `LinkWeights`.
* `agreeOthers`: the native part, the earlier claims and every other family agree.

The other premises are those of `bigint_checked_residual`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:125` (`prepare_ports`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem bigint_checked_residual_of_opened (flavour : Fin 10) (capacity live : ℕ)
    (records : O.Data → List (BigintPortRecord flavour)) (p : Fin 6 → F128)
    (endpoints : S → List Endpoint)
    (geometry : PortedGeometry O S (bigintLaneBits flavour) (bigintRecordBits capacity) 1
      (bigintPortCount flavour))
    (laws : (bigintDescriptor flavour capacity live records p endpoints geometry).DegreeLaws)
    (statement : S) (data : O.Data) (listed : PortId.bigint flavour ∈ ids)
    (address weights : LinkMember O S)
    (named : contracts (.bigint flavour) =
      ((PortedFamily.ofDescriptor (bigintDescriptor flavour capacity live records p endpoints
        geometry) laws).withLinks
        (bigintLinks address weights)).contract)
    {post : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ General.portShapes contracts ids) →
        O.Data → Prop}
    (others : ∀ id ∈ ids, id ≠ .bigint flavour → (contracts id).Lawful)
    (opens : (bigintDescriptor flavour capacity live records p endpoints
      geometry).FieldsOpenColumns)
    (reads : (bigintDescriptor flavour capacity live records p endpoints
      geometry).LinksReadFields (bigintLinks address weights))
    (agreeOthers : OthersTermsAgree contracts ids native preceding statement (.bigint flavour))
    (finish : ∀ draws result e, result.2.2.2.2.isNone = true →
      post (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage native
        (membersAt contracts ids preceding statement draws))
    (fits : live ≤ capacity) (table : live ≤ (records data).length) :
    Checked (portProtocol contracts ids native preceding nativeTargets statement) data
      (geometry.residualClaim statement =
        (bigintReads flavour ((records data).take live) (endpoints statement)).incrementPart p)
      post
      (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError shape (claimShapes preceding ++ General.portShapes contracts ids))
        (fun _ => 0))) :=
  bigint_checked_residual contracts ids native preceding nativeTargets flavour capacity live
    records p endpoints geometry laws statement data listed address weights named others
    (termsAgree_of_ported contracts ids native preceding laws opens reads statement listed named
      agreeOthers)
    finish fits table

end BinaryJoltQed.Piop.Reduce.Ports.Ported
