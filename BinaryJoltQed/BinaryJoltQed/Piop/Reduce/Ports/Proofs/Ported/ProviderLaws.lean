import BinaryJoltQed.Piop.Binary.Proofs.PortedExit
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.FromDescriptor
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Bigint
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak

/-!
# The descriptor laws of the port exit's providers

The port exit checks each provider's increment claim when the provider's ported family sums to
the provider's true increment. `PortInventory.trueIncrement_of_descriptors` gives that sum from
the descriptor's increment laws, taken against the provider's reads in the inventory. This file
proves those laws for the two ported families, a Keccak partition and an Xbigint class.

The laws were proved against the reads built from the descriptor's own records
(`keccakDescriptor_incrementLaws`, `bigintDescriptor_incrementLaws`). What remains is to identify
those reads with the provider's reads. Two facts do it:
* the data: the inventory's committed records of the family are the descriptor's live records;
* the registration: the descriptor's endpoints are those that the router gives the family, at
  the router's word-bit point.

## Main statements

* `keccakProvider_incrementLaws`, `bigintProvider_incrementLaws`: the increment laws against the
  provider's reads.
* `cubeSum_keccakProvider`, `cubeSum_bigintProvider`: the family's increment summand sums to the
  provider's true increment. These discharge the premise of `trueIncrement_of_descriptors` for
  a Keccak or an Xbigint provider.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (BigintPortRecord KeccakPortRecord PortRecord)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open Memory.Read.Epoch1 (Endpoint FamilyReads)
open BinaryJoltQed.Piop.Binary (PortInventory RouterPrefix)

variable {O : OracleBundle} {S : Type}

/-- **The increment laws move along equal reads.** Laws against `reads'` hold against equal
reads `reads`, with the same flavour of each record. -/
theorem PortedDescriptor.IncrementLaws.of_reads_eq {descriptor : PortedDescriptor O S}
    {statement : S} {data : O.Data} {p : Fin 6 → F128} {reads reads' : FamilyReads}
    (same : reads = reads') {flavourOf' : Fin reads'.records.length → Fin descriptor.flavours}
    (laws : descriptor.IncrementLaws statement data reads' p flavourOf')
    (flavourOf : Fin reads.records.length → Fin descriptor.flavours)
    (agree : ∀ r, flavourOf r = flavourOf' ⟨r, same ▸ r.2⟩) :
    descriptor.IncrementLaws statement data reads p flavourOf := by
  subst same
  have : flavourOf = flavourOf' := funext agree
  subst this
  exact laws

/-- The flavour of row `r` of a Keccak provider: the flag index of row `r` of the table. -/
def keccakProviderFlavour (records : List KeccakPortRecord) (reads : FamilyReads)
    (r : Fin reads.records.length) : Fin 2 :=
  keccakFlagOf (keccakRow records r)

/-- **A Keccak provider's reads are the reads of its records.** The provider at slot `k` is the
partition `sponge`. The inventory commits the partition's active records `records`, and the
descriptor's endpoints are those that the router gives the partition. -/
theorem provider_eq_keccakReads (inventory : PortInventory O) (router : RouterPrefix)
    (k : Fin inventory.providerCount) (data : O.Data) (statement : S) (sponge : Bool)
    (records : List KeccakPortRecord) (endpoints : S → List Endpoint)
    (named : inventory.providerId k = .keccak sponge)
    (committed : inventory.records (.keccak sponge) data =
      records.map fun record => CommittedRecord.ofPort (.keccak sponge record))
    (registered : endpoints statement = router.endpoints (.keccak sponge)) :
    inventory.provider router k data = keccakReads sponge records (endpoints statement) := by
  rw [Binary.PortInventory.provider, named, committed, registered]
  rfl

/-- **An Xbigint provider's reads are the reads of its live records.** The provider at slot `k`
is the class `flavour`. The inventory commits the first `live` rows of the class's table, and
the descriptor's endpoints are those that the router gives the class. -/
theorem provider_eq_bigintReads (inventory : PortInventory O) (router : RouterPrefix)
    (k : Fin inventory.providerCount) (data : O.Data) (statement : S) (flavour : Fin 10)
    (live : ℕ) (table : List (BigintPortRecord flavour)) (endpoints : S → List Endpoint)
    (named : inventory.providerId k = .bigint flavour)
    (committed : inventory.records (.bigint flavour) data =
      (table.take live).map fun record => CommittedRecord.ofPort (.bigint flavour record))
    (registered : endpoints statement = router.endpoints (.bigint flavour)) :
    inventory.provider router k data =
      bigintReads flavour (table.take live) (endpoints statement) := by
  rw [Binary.PortInventory.provider, named, committed, registered]
  rfl

section Keccak

variable (inventory : PortInventory O) (router : RouterPrefix) (k : Fin inventory.providerCount)
  (sponge : Bool) (capacity : ℕ) (records : O.Data → List KeccakPortRecord)
  (endpoints : S → List Endpoint)
  (geometry : PortedGeometry O S (keccakLaneBits sponge keccakKeyCalls)
    (keccakRecordBits capacity) 2 (keccakPortCount sponge))

/-- **A Keccak provider meets the increment laws** of its descriptor under the key's plan.

How to read it. The descriptor is that of partition `sponge` under `keccakKeyCalls`, the plan of
a key, at the router's word-bit point. The laws are taken against the provider's reads.

Why each premise is there:
* `named`, `committed`, `registered`: the provider is the partition, the inventory commits the
  descriptor's active records, and the descriptor's endpoints are the router's.
* `fits`: the table's admitted capacity holds every active record.
* `oneFlag`: every active record sets exactly one flag. Rust's record admission checks it. The
  key's plan activates both flavours, so no other condition on the flavour is needed.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/geometry.rs:27` (`port_family`),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:149` (`CycleSession::port_prefix`) -/
theorem keccakProvider_incrementLaws (data : O.Data) (statement : S)
    (named : inventory.providerId k = .keccak sponge)
    (committed : inventory.records (.keccak sponge) data =
      (records data).map fun record => CommittedRecord.ofPort (.keccak sponge record))
    (registered : endpoints statement = router.endpoints (.keccak sponge))
    (fits : (records data).length ≤ capacity)
    (oneFlag : ∀ record ∈ records data,
      record.flags = #v[true, false] ∨ record.flags = #v[false, true]) :
    (keccakDescriptor sponge keccakKeyCalls capacity records router.point endpoints
      geometry).IncrementLaws statement data (inventory.provider router k data) router.point
      (keccakProviderFlavour (records data) _) :=
  PortedDescriptor.IncrementLaws.of_reads_eq
    (provider_eq_keccakReads inventory router k data statement sponge (records data) endpoints
      named committed registered)
    (keccakDescriptor_incrementLaws sponge keccakKeyCalls capacity records router.point endpoints
      geometry statement data fits fun record mem => by
        rcases oneFlag record mem with h | h
        exacts [Or.inl ⟨h, rfl⟩, Or.inr ⟨h, rfl⟩])
    _ fun _ => rfl

/-- **A Keccak provider's family sums to its true increment.** The cube sum of the family's
increment summand is the provider's increment part at the router's point. This is the premise
`trueIncrement` of `incrementsChecked_of_ports` for a Keccak provider. The premises are those of
`keccakProvider_incrementLaws`, and `degreeLaws` builds the family. -/
theorem cubeSum_keccakProvider (data : O.Data) (statement : S)
    (degreeLaws : (keccakDescriptor sponge keccakKeyCalls capacity records router.point endpoints
      geometry).DegreeLaws)
    (named : inventory.providerId k = .keccak sponge)
    (committed : inventory.records (.keccak sponge) data =
      (records data).map fun record => CommittedRecord.ofPort (.keccak sponge record))
    (registered : endpoints statement = router.endpoints (.keccak sponge))
    (fits : (records data).length ≤ capacity)
    (oneFlag : ∀ record ∈ records data,
      record.flags = #v[true, false] ∨ record.flags = #v[false, true]) :
    Hosted.cubeSum ((PortedFamily.ofDescriptor _ degreeLaws).incrementSummand statement data) =
      (inventory.provider router k data).incrementPart router.point :=
  PortedDescriptor.cubeSum_incrementSummand
    (keccakProvider_incrementLaws inventory router k sponge capacity records endpoints geometry
      data statement named committed registered fits oneFlag)

end Keccak

section Bigint

variable (inventory : PortInventory O) (router : RouterPrefix) (k : Fin inventory.providerCount)
  (flavour : Fin 10) (capacity live : ℕ) (records : O.Data → List (BigintPortRecord flavour))
  (endpoints : S → List Endpoint)
  (geometry : PortedGeometry O S (bigintLaneBits flavour) (bigintRecordBits capacity) 1
    (bigintPortCount flavour))

/-- **An Xbigint provider meets the increment laws** of its descriptor, at the router's word-bit
point, against the provider's reads.

Why each premise is there:
* `named`, `committed`, `registered`: the provider is the class, the inventory commits the first
  `live` rows of the class's table, and the descriptor's endpoints are the router's.
* `fits`, `table`: the capacity holds the live records, and the table has a row for each.

`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:383` (`port_family`),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:149` (`CycleSession::port_prefix`) -/
theorem bigintProvider_incrementLaws (data : O.Data) (statement : S)
    (named : inventory.providerId k = .bigint flavour)
    (committed : inventory.records (.bigint flavour) data =
      ((records data).take live).map fun record => CommittedRecord.ofPort (.bigint flavour record))
    (registered : endpoints statement = router.endpoints (.bigint flavour))
    (fits : live ≤ capacity) (table : live ≤ (records data).length) :
    (bigintDescriptor flavour capacity live records router.point endpoints geometry).IncrementLaws
      statement data (inventory.provider router k data) router.point (fun _ => (0 : Fin 1)) :=
  PortedDescriptor.IncrementLaws.of_reads_eq
    (provider_eq_bigintReads inventory router k data statement flavour live (records data)
      endpoints named committed registered)
    (bigintDescriptor_incrementLaws flavour capacity live records router.point endpoints geometry
      statement data fits table)
    _ fun _ => rfl

/-- **An Xbigint provider's family sums to its true increment.** The cube sum of the family's
increment summand is the provider's increment part at the router's point. This is the premise
`trueIncrement` of `incrementsChecked_of_ports` for an Xbigint provider. The premises are those
of `bigintProvider_incrementLaws`, and `degreeLaws` builds the family. -/
theorem cubeSum_bigintProvider (data : O.Data) (statement : S)
    (degreeLaws : (bigintDescriptor flavour capacity live records router.point endpoints
      geometry).DegreeLaws)
    (named : inventory.providerId k = .bigint flavour)
    (committed : inventory.records (.bigint flavour) data =
      ((records data).take live).map fun record => CommittedRecord.ofPort (.bigint flavour record))
    (registered : endpoints statement = router.endpoints (.bigint flavour))
    (fits : live ≤ capacity) (table : live ≤ (records data).length) :
    Hosted.cubeSum ((PortedFamily.ofDescriptor _ degreeLaws).incrementSummand statement data) =
      (inventory.provider router k data).incrementPart router.point :=
  PortedDescriptor.cubeSum_incrementSummand
    (bigintProvider_incrementLaws inventory router k flavour capacity live records endpoints
      geometry data statement named committed registered fits table)

end Bigint

end BinaryJoltQed.Piop.Reduce.Ports.Ported
