import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.CrossingBatch
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Keccak
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Bigint

/-!
# The terms of a port batch with two ported families agree

A full batch may host a Keccak partition and an Xbigint class beside the crossing families.
The host needs `Hosted.TermsAgree` for all its members. This file derives it from the reader laws
of each ported family and its link members, the unused-rank law of the crossing tables, and the
agreement of the native terms and the earlier claims.

The proof takes the first ported family apart with `termsAgree_of_ported`. The second ported
family and the crossing families give `OthersTermsAgree` family by family.

## Main statements

* `termsAgree_of_two_ported`: the host's premise for any two ported families.
* `termsAgree_of_keccak_bigint`: the same for a Keccak partition and an Xbigint class.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (PortId KeccakPortRecord BigintPortRecord)
open Epoch1 (Geometry Input Tables PastCapacityUnused)
open Memory.Read.Epoch1 (Endpoint)
open General

variable {O : OracleBundle} {S : Type}
  (contracts : PortId → PortFamilyContract O S) (ids : List PortId)
  {shape : Hosted.NativeShape} (native : Hosted.NativePart O shape)
  (preceding : List (HostedClaim O)) (statement : S)

/-- **The host's premise for a batch with two ported families.** Families `first` and `second`
are the ported families of `firstDescriptor` and `secondDescriptor`, each followed by its link
members. Every other listed family is a crossing family. Then the batch's terms agree at every draw.

Why each premise is there:
* `firstListed`, `firstNamed`, `secondListed`, `secondNamed`: the batch runs each ported family
  under its name.
* `distinct`: the two ported families are different families.
* `firstOpens`, `secondOpens`: each family's readers find its columns in its honest fields.
* `firstReads`, `secondReads`: each link member's terminal agrees on its family's honest fields.
* `crossing`, `unused`: every other family is a straddle family, and its tables leave the ranks
  past its capacity unused.
* `nativeAgree`, `early`: the native terms and the earlier claims agree.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem termsAgree_of_two_ported {firstDescriptor secondDescriptor : PortedDescriptor O S}
    (firstLaws : firstDescriptor.DegreeLaws) (secondLaws : secondDescriptor.DegreeLaws)
    (firstOpens : firstDescriptor.FieldsOpenColumns)
    (secondOpens : secondDescriptor.FieldsOpenColumns)
    {firstLinks secondLinks : List (LinkMember O S)}
    (firstReads : firstDescriptor.LinksReadFields firstLinks)
    (secondReads : secondDescriptor.LinksReadFields secondLinks) {first second : PortId}
    (firstListed : first ∈ ids) (secondListed : second ∈ ids) (distinct : second ≠ first)
    (firstNamed : contracts first =
      ((PortedFamily.ofDescriptor firstDescriptor firstLaws).withLinks firstLinks).contract)
    (secondNamed : contracts second =
      ((PortedFamily.ofDescriptor secondDescriptor secondLaws).withLinks secondLinks).contract)
    (geometry : Geometry) (view : O.Data → Tables geometry) (input : S → Input geometry)
    (crossing : ∀ id ∈ ids, id ≠ first → id ≠ second →
      ∃ family, contracts id = crossingContract geometry family view input)
    (unused : ∀ data family, PastCapacityUnused geometry family (view data family))
    (nativeAgree : Hosted.NativeTermsAgree native)
    (early : PrecedingTermsAgree contracts ids native preceding statement)
    (draws : Draws contracts ids) :
    Hosted.TermsAgree native (membersAt contracts ids preceding statement draws) := by
  refine termsAgree_of_ported contracts ids native preceding firstLaws firstOpens firstReads
    statement firstListed firstNamed ?_ draws
  refine othersTermsAgree_of_families contracts ids native preceding statement first nativeAgree
    early fun id listed other => ?_
  by_cases ported : id = second
  · subst ported
    exact ported_familyTermsAgree contracts ids native preceding statement secondLaws secondOpens
      secondReads listed secondNamed
  · obtain ⟨family, named⟩ := crossing id listed other ported
    exact crossing_familyTermsAgree contracts ids native preceding statement geometry family
      view input listed named (unused · family)

/-- **The host's premise for a batch with a Keccak partition and an Xbigint class.** The batch
runs the Keccak partition `sponge` and the Xbigint class `flavour` as ported families, with
their link members in Rust's order (`keccakLinks`, `bigintLinks`). Every other listed family is
a crossing family. Then the batch's terms agree at every draw.

The descriptors, their degree laws, their link members and their reader laws enter whole. The
premises are those of `termsAgree_of_two_ported`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
theorem termsAgree_of_keccak_bigint (sponge : Bool) (called : Fin 2 → Bool)
    (keccakCapacity : ℕ) (keccakRecords : O.Data → List KeccakPortRecord)
    (keccakWeights : Fin 6 → F128) (keccakEndpoints : S → List Endpoint)
    (keccakGeometry : PortedGeometry O S (keccakLaneBits sponge called)
      (keccakRecordBits keccakCapacity) 2 (keccakPortCount sponge))
    (keccakLaws : (keccakDescriptor sponge called keccakCapacity keccakRecords keccakWeights
      keccakEndpoints keccakGeometry).DegreeLaws)
    (keccakOpens : (keccakDescriptor sponge called keccakCapacity keccakRecords keccakWeights
      keccakEndpoints keccakGeometry).FieldsOpenColumns)
    (keccakAddress : LinkMember O S)
    (keccakReads : (keccakDescriptor sponge called keccakCapacity keccakRecords keccakWeights
      keccakEndpoints keccakGeometry).LinksReadFields (keccakLinks keccakAddress))
    (keccakListed : PortId.keccak sponge ∈ ids)
    (keccakNamed : contracts (.keccak sponge) =
      ((PortedFamily.ofDescriptor (keccakDescriptor sponge called keccakCapacity keccakRecords
        keccakWeights keccakEndpoints keccakGeometry) keccakLaws).withLinks
        (keccakLinks keccakAddress)).contract)
    (flavour : Fin 10) (bigintCapacity live : ℕ)
    (bigintRecords : O.Data → List (BigintPortRecord flavour)) (bigintWeights : Fin 6 → F128)
    (bigintEndpoints : S → List Endpoint)
    (bigintGeometry : PortedGeometry O S (bigintLaneBits flavour)
      (bigintRecordBits bigintCapacity) 1 (bigintPortCount flavour))
    (bigintLaws : (bigintDescriptor flavour bigintCapacity live bigintRecords bigintWeights
      bigintEndpoints bigintGeometry).DegreeLaws)
    (bigintOpens : (bigintDescriptor flavour bigintCapacity live bigintRecords bigintWeights
      bigintEndpoints bigintGeometry).FieldsOpenColumns)
    (bigintAddress bigintWeightLink : LinkMember O S)
    (bigintReads : (bigintDescriptor flavour bigintCapacity live bigintRecords bigintWeights
      bigintEndpoints bigintGeometry).LinksReadFields (bigintLinks bigintAddress bigintWeightLink))
    (bigintListed : PortId.bigint flavour ∈ ids)
    (bigintNamed : contracts (.bigint flavour) =
      ((PortedFamily.ofDescriptor (bigintDescriptor flavour bigintCapacity live bigintRecords
        bigintWeights bigintEndpoints bigintGeometry) bigintLaws).withLinks
        (bigintLinks bigintAddress bigintWeightLink)).contract)
    (geometry : Geometry) (view : O.Data → Tables geometry) (input : S → Input geometry)
    (crossing : ∀ id ∈ ids, id ≠ .keccak sponge → id ≠ .bigint flavour →
      ∃ family, contracts id = crossingContract geometry family view input)
    (unused : ∀ data family, PastCapacityUnused geometry family (view data family))
    (nativeAgree : Hosted.NativeTermsAgree native)
    (early : PrecedingTermsAgree contracts ids native preceding statement)
    (draws : Draws contracts ids) :
    Hosted.TermsAgree native (membersAt contracts ids preceding statement draws) :=
  termsAgree_of_two_ported contracts ids native preceding statement keccakLaws bigintLaws
    keccakOpens bigintOpens keccakReads bigintReads keccakListed bigintListed (by simp) keccakNamed
    bigintNamed geometry view input crossing unused nativeAgree early draws

end BinaryJoltQed.Piop.Reduce.Ports.Ported
