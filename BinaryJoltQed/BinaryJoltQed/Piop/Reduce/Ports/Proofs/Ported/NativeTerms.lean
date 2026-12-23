import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.PlacedCapacity
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.PrecedingTerms
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.Early
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Hosted

/-!
# The native terms of the port batch's host agree

The port members close the host of `memory.bytecode`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:169`). That host's native part is the
configured bytecode address claim, `bytecodeNative`. Its terms agree by
`bytecode_native_terms_agree`, at every trace, configuration, occupancy, point and coefficient
vector. So the premise `nativeAgree` of the port batch holds whenever the native part is the
bytecode native part (`bytecode_nativeTermsAgree`).

With the placed crossing tables and the record laws, the host's premise for a batch with two
ported families then needs only the reader laws of the ported families and the own-terminal law
of each earlier record member (`termsAgree_of_bytecode_host`). The early Keccak link members need
no such law: they read the `GroupFlags` block, which is honest in this host.

## Main statements

* `bytecode_nativeTermsAgree`: the native terms of the bytecode host agree.
* `termsAgree_of_bytecode_host`: the host's premise for the bytecode host with two ported
  families, the crossing families, the early Keccak link members and earlier record members.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (PortId)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Piop.Memory.Bytecode (bytecodeNative bytecode_native_terms_agree
  NativeConfiguration Occupancy Points addedDraws)
open Epoch1 (Geometry Input PlacedBits)
open General

/-- **The native terms of the bytecode host agree.** At every native point and oracle datum,
each native claim's term is its summand.

`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
theorem bytecode_nativeTermsAgree {admitted : Verifier.Admitted} {bundle : OracleBundle}
    (trace : bundle.Data → BitTable admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128) :
    Hosted.NativeTermsAgree
      (bytecodeNative (bundle := bundle) trace native occupancy points coefficients) :=
  bytecode_native_terms_agree admitted bundle trace native occupancy points coefficients

variable {S : Type} {admitted : Verifier.Admitted} {bundle : OracleBundle}
  (contracts : PortId → PortFamilyContract bundle S) (ids : List PortId)

/-- **The host's premise for the bytecode host with two ported families.** The native part is
the bytecode address claim. The earlier claims are the early Keccak link members, then record
members that read only their own outputs. The crossing families read their tables from the
placed sheets.

Why each premise is there:
* `firstLaws` to `secondNamed`: the two ported families, as in `termsAgree_of_two_ported`.
* `crossing`: every other listed family is a straddle family over the placed sheets.
* `split`: the earlier claims are the early members of `partitions`, then `records`, Rust's
  host order. The early members read the `GroupFlags` outputs, so they lack the own-terminal law.
* `laws`: each record member has the own-terminal law, such as
  `integerRecord_ownTerminalLaw`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem termsAgree_of_bytecode_host (trace : bundle.Data → BitTable admitted)
    (native : NativeConfiguration admitted) (occupancy : Occupancy) (points : Points admitted)
    (coefficients : Fin (17 + addedDraws native occupancy) → F128)
    (preceding : List (HostedClaim bundle)) (statement : S)
    {firstDescriptor secondDescriptor : PortedDescriptor bundle S}
    (firstLaws : firstDescriptor.DegreeLaws) (secondLaws : secondDescriptor.DegreeLaws)
    (firstOpens : firstDescriptor.FieldsOpenColumns)
    (secondOpens : secondDescriptor.FieldsOpenColumns)
    {firstLinks secondLinks : List (LinkMember bundle S)}
    (firstReads : firstDescriptor.LinksReadFields firstLinks)
    (secondReads : secondDescriptor.LinksReadFields secondLinks) {first second : PortId}
    (firstListed : first ∈ ids) (secondListed : second ∈ ids) (distinct : second ≠ first)
    (firstNamed : contracts first =
      ((PortedFamily.ofDescriptor firstDescriptor firstLaws).withLinks firstLinks).contract)
    (secondNamed : contracts second =
      ((PortedFamily.ofDescriptor secondDescriptor secondLaws).withLinks secondLinks).contract)
    (frame : PlacedHeader) (bits : bundle.Data → PlacedBits frame)
    (input : S → Input (Geometry.ofPlaced frame))
    (crossing : ∀ id ∈ ids, id ≠ first → id ≠ second →
      ∃ family, contracts id = crossingContract _ family (placedView frame bits) input)
    (partitions : List (EarlyPartition bundle)) (records : List (HostedClaim bundle))
    (split : preceding = earlyClaims partitions ++ records)
    (laws : ∀ c ∈ records, OwnTerminalLaw c) (draws : Draws contracts ids) :
    Hosted.TermsAgree (bytecodeNative (bundle := bundle) trace native occupancy points coefficients)
      (membersAt contracts ids preceding statement draws) :=
  termsAgree_of_two_ported_placed contracts ids _ preceding statement firstLaws secondLaws
    firstOpens secondOpens firstReads secondReads firstListed secondListed distinct firstNamed
    secondNamed frame bits input crossing
    (bytecode_nativeTermsAgree trace native occupancy points coefficients)
    (split ▸ precedingTermsAgree_of_early contracts ids _ partitions records statement laws)
    draws

end BinaryJoltQed.Piop.Reduce.Ports.Ported
