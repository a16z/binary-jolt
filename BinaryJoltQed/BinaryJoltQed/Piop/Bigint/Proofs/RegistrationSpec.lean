import BinaryJoltQed.Piop.Bigint.Proofs.DecodedCertificates
import BinaryJoltQed.Piop.Composition.Full.Interface.AddonPricing
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Inputs.BigintRecords
import BinaryJoltQed.Piop.Ports.Proofs.Id

/-!
# The Xbigint registration certificates match the registration spec

`bigintRegistrationProtocolSpec` draws a point vector of `coordinates (bigintPointGroups
records)` field elements, then a coefficient vector of `endpoints + 2 * classes.length`. The
certificates of `Proofs/DecodedCertificates.lean` draw a point vector of `pointCoordinates` and
a coefficient vector of `endpoints + 2 * n`, for $n$ classes. This file proves the two sizes
agree for the classes that the shape registers.

The classes are the registered classes of the header's capacities, in flavour order. Each
class's record reduction must have the class's capacity. `RegisteredClass.recordReduction`
gives it that capacity (`recordReduction_capacity` in `Proofs/Registration.lean`).

## Main definitions

* `shapeRegistration`: the classes that the shape registers.

## Main statements

* `coordinates_bigintPointGroups`: the point vector of the spec has $\sum_j m_j$ elements.
* `shapeRegistration_length`: the number of registered classes is the ledger's class count.
* `decoded_pointCoordinates`: the point vectors of the certificate and of the spec agree.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Bigint

open Interactive Verifier.Transcript
open Ledger (ChallengeGroup GroupKind group)
open Ledger.Epoch1 (coordinates)
open Composition.Full (bigintPointGroups coordinates_group)

/-- The groups of a list of classes, each with its own relation, draw the sum of the class point
lengths. -/
private theorem coordinates_flatMap_point :
    ∀ l : List (Ledger.Full.BigintClass × ℕ),
      coordinates (l.flatMap fun p => group (.point p.1.logRecords) p.2) =
        (l.map fun p => p.1.logRecords).sum
  | [] => rfl
  | p :: rest => by
    have head := coordinates_group (.point p.1.logRecords) p.2
    have tail := coordinates_flatMap_point rest
    unfold coordinates at head tail ⊢
    rw [List.flatMap_cons, List.map_append, List.sum_append, head, tail]
    simp [GroupKind.len]

/-- **The point vector of the registration spec has $\sum_j m_j$ elements**: one point per
occupied class, of the class's record exponent.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
theorem coordinates_bigintPointGroups (records : Ledger.Full.BigintRecords) :
    coordinates (bigintPointGroups records) = (records.classes.map (·.logRecords)).sum := by
  rw [bigintPointGroups, coordinates_flatMap_point]
  conv_rhs => rw [← List.zipIdx_map_fst 0 records.classes, List.map_map]
  rfl

variable (s : Spec.Full.Epoch1.Shape)

/-- **The classes that the shape registers**: the flavours with a positive declared capacity, in
flavour order, each with that capacity.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
abbrev shapeRegistration : List RegisteredClass :=
  registration fun flavour => s.records.capacityOf (.bigint flavour)

/-- **The registered classes are the ledger's classes, one for one.** This is the second size
of `bigintRegistrationProtocolSpec`: two coefficients per class.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:319` (`RegisteredBigint::register`) -/
theorem shapeRegistration_length (parts : Spec.Full.Epoch1.BigintRecordParts) :
    (shapeRegistration s).length = (s.bigintRecords parts).classes.length := by
  rw [s.bigintRecords_classes parts, List.length_map]

/-- The ledger entry of each registered class has the class's record exponent. -/
private theorem ledger_logRecords (parts : Spec.Full.Epoch1.BigintRecordParts) :
    ((s.bigintRecords parts).classes.map (·.logRecords)) =
      (shapeRegistration s).map fun c => Full.clog2 c.capacity := by
  rw [s.bigintRecords_classes parts, List.map_map]
  simp [registration, Spec.Full.Epoch1.Shape.bigintClass, Spec.Full.Epoch1.Shape.bigintCounts,
    RegisteredClass.call]

/-- **The point vectors of the certificate and of the spec agree.** For the registered classes
with their decoded records, `pointCoordinates` is `coordinates (bigintPointGroups records)`.

How to read it: class $j$ is entry $j$ of `shapeRegistration s`. Its record reduction is
`reductions j`. The equality holds for any committed data.

Why the premise: `capacity` says each record reduction has its class's capacity. Its record
exponent is then the class's. `recordReduction_capacity` discharges it for
`RegisteredClass.recordReduction`.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
theorem decoded_pointCoordinates {O : OracleBundle} (parts : Spec.Full.Epoch1.BigintRecordParts)
    (reductions : Fin (shapeRegistration s).length → RecordReduction O)
    (capacity : ∀ j, (reductions j).capacity = ((shapeRegistration s)[j.1]).capacity)
    (data : O.Data) :
    pointCoordinates (decodedClasses (fun j => (shapeRegistration s)[j.1]) reductions data) =
      coordinates (bigintPointGroups (s.bigintRecords parts)) := by
  rw [coordinates_bigintPointGroups, ledger_logRecords, ← Fin.sum_univ_fun_getElem]
  refine Finset.sum_congr rfl fun j _ => ?_
  change Full.clog2 (reductions j).capacity = _
  rw [capacity j]

end BinaryJoltQed.Piop.Bigint
