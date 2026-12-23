import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.RoutedFamily

/-!
# The cycle stage's family claims as production counts them

`familyOfGroups` lists each group's claims, then the claims its deferred families materialize.
Production Rust never materializes them. It keeps each deferred family's sent values, draws one
coefficient per value, and checks the families directly at the terminal. This file states the
values and counts production uses, and proves that the model's family has exactly those values,
in that order, when each group's materialized claims carry its families' values.

## What Rust does

* `FamilyClaims::split_ordered` sorts the groups by code. It keeps each group's claims, moves its
  deferred families aside, and records the pair of counts $(t, d)$: the group's claims, and the
  total `claim_count` of its deferred families
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:186`).
* `claim_count` is the length of the family's `values`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs:223`).
* The family member draws, for each group in order, $t$ coefficients and then $d$ coefficients
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:156`, `bind`).
* Its input claim pairs the regular coefficients with the claims' values, and the deferred
  coefficients with the families' `values`, in order
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:232`, `input_claim`).
* `materialize_claims`, when it succeeds, makes one claim per value, with that value
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs:233`).

So the $k$-th coefficient drawn multiplies the $k$-th entry of `splitOrderedValues`.

## Main definitions

* `splitOrderedValues`: the values production pairs with the family coefficients, in draw order.
* `splitOrderedSchedule`: production's draw schedule, one pair of counts per group.
* `DeferredClaimsAreValues`: each group's materialized claims carry its families' values.

## Main statements

* `orderedFamilyClaims_values`: the model's family values are production's values.
* `orderedFamilyClaims_length`: the model's family size is the schedule's total.
* `familyOfGroups_value`: claim `i` of the model's family has production's `i`-th value.
* `KeccakRoutedGroups.group_values`: the Keccak group's values are the early, GKR and port claims'
  values, then the deferred Keccak port families' values.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} {view : Cycles.TableView admitted O}

/-- **The groups in code order**, a stable sort, as `split_ordered` and `ordered` both sort them.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:193` (in
`split_ordered`) -/
def sortedGroups (groups : List (FamilyGroup view)) : List (FamilyGroup view) :=
  groups.mergeSort fun first second => decide (first.code ≤ second.code)

/-- **The values production pairs with the family coefficients**, in draw order: for each group in
code order, its claims' values, then each deferred family's `values`.

How to read it. `familyValues group` lists the `values` of each deferred family that `group`
registered, in registration order.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:186` (`split_ordered`),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:232` (`input_claim`) -/
def splitOrderedValues (groups : List (FamilyGroup view))
    (familyValues : FamilyGroup view → List (List F128)) : List F128 :=
  (sortedGroups groups).flatMap fun group =>
    group.claims.map (·.value) ++ (familyValues group).flatten

/-- **Production's draw schedule**: for each group in code order, the number of its claims and the
total number of its deferred families' values.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:206` (in
`split_ordered`) -/
def splitOrderedSchedule (groups : List (FamilyGroup view))
    (familyValues : FamilyGroup view → List (List F128)) : List (ℕ × ℕ) :=
  (sortedGroups groups).map fun group =>
    (group.claims.length, ((familyValues group).map List.length).sum)

/-- **Each group's materialized claims carry its deferred families' values**, in order.

Why it is a premise. The model's `FamilyGroup.deferred` is the claims that the families
materialize. `materialize_claims`, when it succeeds, makes one claim per value with that value.
This premise says it succeeded for each family. Production never calls it, so nothing in Rust
checks this. `ordered` drops a family whose materialization fails, and then the model's list is
shorter than production's count.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/deferred.rs:233`
(`materialize_claims`) -/
def DeferredClaimsAreValues (groups : List (FamilyGroup view))
    (familyValues : FamilyGroup view → List (List F128)) : Prop :=
  ∀ group ∈ groups, group.deferred.map (·.value) = (familyValues group).flatten

/-- **The model's family values are production's values**, in draw order.

Why the premise is there. `DeferredClaimsAreValues` ties each group's materialized claims to its
families' sent values. -/
theorem orderedFamilyClaims_values {groups : List (FamilyGroup view)}
    {familyValues : FamilyGroup view → List (List F128)}
    (values : DeferredClaimsAreValues groups familyValues) :
    (orderedFamilyClaims groups).map (·.value) = splitOrderedValues groups familyValues := by
  simp only [orderedFamilyClaims, splitOrderedValues, sortedGroups, List.map_flatMap,
    List.map_append]
  refine List.flatMap_congr fun group mem => ?_
  rw [values group (List.mem_mergeSort.1 mem)]

/-- **The model's family size is the schedule's total**: the sum of $t + d$ over the groups. -/
theorem orderedFamilyClaims_length {groups : List (FamilyGroup view)}
    {familyValues : FamilyGroup view → List (List F128)}
    (values : DeferredClaimsAreValues groups familyValues) :
    (orderedFamilyClaims groups).length =
      ((splitOrderedSchedule groups familyValues).map fun counts => counts.1 + counts.2).sum := by
  rw [← List.length_map (f := (·.value)), orderedFamilyClaims_values values]
  simp only [splitOrderedValues, splitOrderedSchedule, List.length_flatMap, List.length_append,
    List.length_map, List.length_flatten, List.map_map]
  rfl

/-- **Claim `i` of the model's family has production's `i`-th value.**

How to read it. `familyOfGroups groups familySize_eq` indexes the family claims as the cycle stage
does. Production multiplies its `i`-th drawn coefficient by the `i`-th entry of
`splitOrderedValues`. -/
theorem familyOfGroups_value {batch : Cycles.BatchShape admitted}
    {groups : List (FamilyGroup view)} {familyValues : FamilyGroup view → List (List F128)}
    (values : DeferredClaimsAreValues groups familyValues)
    (familySize_eq : (orderedFamilyClaims groups).length = Cycles.familySize batch)
    (index : Fin (Cycles.familySize batch)) :
    (familyOfGroups groups familySize_eq index).value =
      (splitOrderedValues groups familyValues)[index.val]'(by
        rw [← orderedFamilyClaims_values values, List.length_map, familySize_eq]
        exact index.isLt) := by
  simp only [familyOfGroups, ← orderedFamilyClaims_values values, List.getElem_map]
  rfl

/-- **The Keccak group's values**: the early claims' values, the GKR claims' values and the port
claims' values, then the values of the deferred Keccak port families.

How to read it. `familyValues` lists the `values` of each deferred Keccak port family. The premise
says the model's deferred Keccak claims carry them.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:106` (`extend_keccak`) -/
theorem KeccakRoutedGroups.group_values (routed : KeccakRoutedGroups view)
    (familyValues : List (List F128))
    (values : routed.deferred.map (·.value) = familyValues.flatten) :
    routed.group.claims.map (·.value) ++ familyValues.flatten =
      (routed.partitions.flatMap fun endpoint =>
          endpoint.claims.map EarlyTensorClaim.toCycles).map (·.value) ++
        routed.gkr.map (·.value) ++ routed.ports.map (·.value) ++
        routed.deferred.map (·.value) := by
  rw [values, KeccakRoutedGroups.group, toRouted_claims]
  simp only [List.map_append, List.append_assoc]

end BinaryJoltQed.Piop.Reduce.Ports.Ported
