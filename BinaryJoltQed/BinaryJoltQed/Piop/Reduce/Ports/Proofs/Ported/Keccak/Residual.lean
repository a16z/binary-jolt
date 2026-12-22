import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.KeccakResidual
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak.CornerTable
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak.Flags

/-!
# The port reduction checks the increment residual of a Keccak corner

`keccak_checked_residual` takes the Keccak records as a parameter and assumes they fit the
capacity and each set the one flag of a called flavour. This file states the same soundness for
the committed table of one corner of the Keccak link, padding included. The table fits by
construction, and the flag premises are the two facts the link's checks give: at most one flag
per row, and a set flag is of a called flavour.

## Main statements

* `keccakCorner_checked_residual`: the port reduction is sound for "the Keccak residual of
  corner `c` is the true increment of its committed table".
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Interaction Verifier.Transcript
open BinaryJoltQed.Piop.Ports (PortId KeccakPortRecord)
open BinaryJoltQed.Piop.Keccak.Link (CornerRecords cornerCapacity cornerPartition partitionSponge)
open Ledger.Full (KeccakShape)
open BinaryJoltQed.Full.Epoch1 (RecordEntries)
open Router.Slots (Checked)
open Memory.Bytecode.HostComposition (errors)
open Memory.Read.Epoch1 (Endpoint)
open General

variable {O : OracleBundle} {S : Type}
  (contracts : PortId → PortFamilyContract O S) (ids : List PortId)
  {shape : Hosted.NativeShape} (native : Hosted.NativePart O shape)
  (preceding : List (HostedClaim O)) (nativeTargets : Fin shape.claimCount → F128)

/-- **The port reduction checks the increment residual of a Keccak corner.** If the bridge's
claim $c_{\Delta,P}$ for corner `c` is not the true increment of the corner's committed table,
the verifier accepts with output `post` only on a bad draw. The error is the phase error and the
host error.

How to read it. `corner data` is the Keccak records that `data` commits, by corner and rank. The
descriptor's records are corner `c`'s table, padding included, and its capacity is the corner's
admitted capacity. This should replace `keccak_checked_residual`, whose `active` premise fails
on a padded table.

Why each premise is there:
* `laws`, `listed`, `named`, `others`, `agree`, `finish`: as in `keccak_checked_residual`.
* `exclusive`: at most one flag per row, which the link's `GroupFlags` member checks.
* `calledFlags`: a set flag is of a called flavour, which the link to the trace gives.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:125` (`prepare_ports`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:183` (`plan_write`) -/
theorem keccakCorner_checked_residual {keccak : KeccakShape} {entries : RecordEntries}
    (corner : O.Data → CornerRecords keccak entries) (c : Fin keccak.partitions.length)
    (called : Fin 2 → Bool) (p : Fin 6 → F128) (endpoints : S → List Endpoint)
    (geometry : PortedGeometry O S (keccakLaneBits (partitionSponge (cornerPartition keccak c))
      called) (keccakRecordBits (cornerCapacity keccak entries c)) 2
      (keccakPortCount (partitionSponge (cornerPartition keccak c))))
    (laws : (keccakDescriptor (partitionSponge (cornerPartition keccak c)) called
      (cornerCapacity keccak entries c) (fun data => cornerPortTable (corner data) c) p endpoints
      geometry).DegreeLaws)
    (statement : S) (data : O.Data)
    (listed : PortId.keccak (partitionSponge (cornerPartition keccak c)) ∈ ids)
    (named : contracts (.keccak (partitionSponge (cornerPartition keccak c))) =
      (PortedFamily.ofDescriptor (keccakDescriptor (partitionSponge (cornerPartition keccak c))
        called (cornerCapacity keccak entries c) (fun data => cornerPortTable (corner data) c) p
        endpoints geometry) laws).contract)
    {post : PortOutput contracts ids ×
      Hosted.HostOutput shape (claimShapes preceding ++ General.portShapes contracts ids) →
        O.Data → Prop}
    (others : ∀ id ∈ ids, id ≠ .keccak (partitionSponge (cornerPartition keccak c)) →
      (contracts id).Lawful)
    (agree : ∀ draws,
      Hosted.TermsAgree native (membersAt contracts ids preceding statement draws))
    (finish : ∀ draws result e, result.2.2.2.2.isNone = true →
      post (portOutput contracts ids draws preceding result, result) e →
      (result, e) ∈ Hosted.hostOutputLanguage native
        (membersAt contracts ids preceding statement draws))
    (exclusive : ∀ record ∈ cornerPortTable (corner data) c, KeccakFlagsExclusive record)
    (calledFlags :
      ∀ record ∈ cornerPortTable (corner data) c, KeccakFlagsCalled called record) :
    Checked (portProtocol contracts ids native preceding nativeTargets statement) data
      (geometry.residualClaim statement =
        (keccakReads (partitionSponge (cornerPartition keccak c)) (cornerPortTable (corner data) c)
          (endpoints statement)).incrementPart p)
      post
      (errors (drawErrors contracts ids) (errors (q := OracleProtocolSpec.done)
        (Hosted.hostRbrError shape (claimShapes preceding ++ General.portShapes contracts ids))
        (fun _ => 0))) := by
  have lawful : ∀ id ∈ ids, (contracts id).Lawful := fun id hid => by
    by_cases h : id = .keccak (partitionSponge (cornerPartition keccak c))
    · subst h
      rw [named]
      exact PortedDescriptor.ofDescriptor_contract_lawful _ laws
    · exact others id hid h
  exact (portProtocol_checked_residual_of_lawful contracts ids native preceding nativeTargets
      (PortedFamily.ofDescriptor _ laws) statement data _ listed named lawful agree finish).weaken
    (fun h => h.trans (cubeSum_keccakIncrement_of_idle _ called _ _ p endpoints geometry
      statement data (cornerPortTable_fits (corner data) c) fun record hr =>
        keccakCalledOrIdle_of_flags (exclusive record hr) (calledFlags record hr)))
    fun _ _ h => h

end BinaryJoltQed.Piop.Reduce.Ports.Ported
