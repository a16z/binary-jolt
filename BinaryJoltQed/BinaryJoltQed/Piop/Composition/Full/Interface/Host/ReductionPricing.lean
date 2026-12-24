import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.SharedTickDraws
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.PathError

/-!
# The ledger rows of the cycle reduction against its protocol

Rust's cycle reduction `reduce.cycles` draws the native coefficients, then one coefficient per
family claim, group by group, then the host batch: the batching coefficients and one challenge
per Sum-check round. The ledger has one row for the native coefficients, one row per family group
with a claim (`FullShape.familyEvents`), one for the batching and one per round
(`FullShape.reductionEvents`).

The protocol of the stage, `Reduce.Cycles.reduceCyclesProtocolSpec`, draws the native and the
family coefficients as one challenge (`MemberCoefficients`). So every path of it takes
$\log T + 2$ priced draws, whatever the family groups (`reduceCycles_pricedByNodeCount`). The
rows have $\log T + 2 + f$ nodes, where $f$ counts the family groups with a claim
(`length_ledgerNodes_reductionEvents`).

So the rows price the protocol exactly if and only if no family group has a claim
(`reductionEvents_exactlyPricedBy_iff`). Each family group with a claim, such as the GF group,
adds one node that no draw reads, and the next stage's draws would read the wrong rows. The rows
without the family rows price the protocol exactly at every shape
(`reductionJointEvents_exactlyPricedBy`). Exact pricing of the rows with their family rows needs a
protocol that draws the family coefficients as Rust does, one draw per group after the native
draw.

The statements read the ledger shape's family claim counts. The only link to the protocol's
parameters is the trace length: the admitted $\log T$ is the ledger shape's.

## Main definitions

* `reductionFamilyCounts`: the claim counts of the family groups, in Rust's draw order.
* `reductionJointEvents`: the rows of the cycle reduction without the family rows.

## Main results

* `reduceCycles_pricedByNodeCount`: every path of the stage takes $\log T + 2$ priced draws.
* `length_ledgerNodes_reductionEvents`: the rows have $\log T + 2 + f$ nodes.
* `reductionJointEvents_exactlyPricedBy`: the rows without the family rows price the stage
  exactly.
* `reductionEvents_exactlyPricedBy_iff`: the rows price the stage exactly if and only if no
  family group has a claim.
* `not_exactlyPricedBy_reductionEvents_of_gf`: with the GF group they do not.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Verifier.Transcript (F128)
open Ledger.Full (FullShape lift gammaEvents)
open Reduce.Cycles (TableView BatchShape MemberCoefficients reduceCyclesProtocolSpec nativeShape
  familyShapes)
open private Reduce.Cycles.cycle_host_rounds from
  BinaryJoltQed.Piop.Reduce.Cycles.Proofs.PathError

/-! ### The draws of the stage -/

section Draws

variable {admitted : Verifier.Admitted} {O : OracleBundle}

/-- The member coefficients have more than one value: their first part is five field elements. -/
theorem not_subsingleton_memberCoefficients (shape : BatchShape admitted) :
    ¬ Subsingleton (MemberCoefficients shape) := by
  rintro ⟨single⟩
  have first := congrFun (congrArg Prod.fst (single (0, 0, 0, 0, 0) (1, 0, 0, 0, 0))) 0
  exact zero_ne_one first

/-- **Every path of the cycle reduction takes $\log T + 2$ priced draws.** The member
coefficients are one draw, the batching coefficients another, and each of the $\log T$ rounds
draws one field element. The trace column values and the members' output claims are prover
messages. The family claims change no count: their coefficients are part of the first draw.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:194` (`draw_family`),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:264` (`reduce_stream`) -/
theorem reduceCycles_pricedByNodeCount (view : TableView admitted O)
    (shape : BatchShape admitted) :
    PricedByNodeCount (admitted.logT + 2) (reduceCyclesProtocolSpec view shape) := by
  have batching : ¬ Subsingleton (Fin ((nativeShape view shape).claimCount +
      (familyShapes view shape).length) → F128) := fun single => by
    have zero := (subsingleton_vector_iff F128 _).1 single
    simp only [nativeShape] at zero
    omega
  let native := nativeShape view shape
  let members := familyShapes view shape
  have terminal : PricedByNodeCount 0 (Hosted.hostTerminalProtocolSpec native members) :=
    PricedByNodeCount.message fun _ => PricedByNodeCount.message fun _ => PricedByNodeCount.done
  have rounds : PricedByNodeCount (Hosted.hostRounds native members + 0)
      (FreeM.append (Hosted.hostRoundsProtocolSpec native members) fun _ =>
        Hosted.hostTerminalProtocolSpec native members) :=
    PricedByNodeCount.append (scheduledRounds_pricedByNodeCount _ _ _) fun _ => terminal
  have host : PricedByNodeCount (0 + 1 + (Hosted.hostRounds native members + 0))
      (Hosted.hostProtocolSpec native members) :=
    PricedByNodeCount.append (PricedByNodeCount.challenge batching PricedByNodeCount.done)
      fun _ => rounds
  have whole : PricedByNodeCount (0 + 1 + (Hosted.hostRounds native members + 0) + 0 + 1)
      (reduceCyclesProtocolSpec view shape) :=
    PricedByNodeCount.challenge (not_subsingleton_memberCoefficients shape)
      (PricedByNodeCount.append (k₂ := 0) host fun _ => PricedByNodeCount.done)
  have count : 0 + 1 + (Hosted.hostRounds native members + 0) + 0 + 1 = admitted.logT + 2 := by
    rw [Reduce.Cycles.cycle_host_rounds]
    omega
  rw [← count]
  exact whole

/-- `n` scheduled Sum-check rounds have a path: each round message has a value. -/
theorem nonempty_path_scheduledRounds (bound : ℕ) (degreeLeft : ℕ → ℕ) :
    ∀ n, Nonempty (FreeM.Path (Hosted.scheduledSumcheckProtocolSpec bound degreeLeft n))
  | 0 => ⟨⟨⟩⟩
  | n + 1 => (nonempty_path_scheduledRounds bound degreeLeft n).map fun path =>
    FreeM.Path.append (Hosted.scheduledCodec bound (degreeLeft n)).roundProtocolSpec _
      ⟨fun _ => (0 : F128), (), ⟨⟩⟩ path

/-- **The cycle reduction has a path.** Each of its prover messages is a vector of field
elements, so the zero vector is a value of each. A challenge has one branch. -/
theorem nonempty_path_reduceCycles (view : TableView admitted O) (shape : BatchShape admitted) :
    Nonempty (FreeM.Path (reduceCyclesProtocolSpec view shape)) :=
  (nonempty_path_scheduledRounds _ _ _).map fun rounds =>
    ⟨(), FreeM.Path.append _ _
      (FreeM.Path.append _ _ ⟨(), ⟨⟩⟩
        (FreeM.Path.append _ _ rounds
          ⟨fun _ => (0 : F128), fun _ _ => (0 : F128), ⟨⟩⟩)) ⟨⟩⟩

end Draws

/-- **Rows that price a protocol exactly have its draw count.** If every path of `p` takes `k`
priced draws and `p` has a path, then rows pricing `p` exactly have `k` nodes. -/
theorem ExactlyPricedBy.length_eq {e : List Ledger.Full.Event} {p : OracleProtocolSpec} {k : ℕ}
    (h : ExactlyPricedBy e p) (count : PricedByNodeCount k p) (path : FreeM.Path p) :
    (ledgerNodes e).length = k := by
  rw [← h.exact path, (count (unitRows k) (length_ledgerNodes_unitRows k)).exact path,
    length_ledgerNodes_unitRows]

/-! ### The rows of the stage -/

/-- **The claim counts of the family groups of the cycle reduction**, in Rust's draw order: GF
(kind 1), Keccak (2), M (3), CL (4), Xbigint (6), the crossings (9). A group's count is its tensor
claims plus its deferred claims, and Rust draws one coefficient per claim. Without the family
member there is no group.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:156`
(`FamilyMember::bind`) -/
def reductionFamilyCounts (full : FullShape) : List ℕ :=
  if !full.familyReduction then [] else
    full.gfGroups.map (fun group => group.2.1 + group.2.2) ++
      (full.keccak.map (·.familyClaims)).toList ++
      full.integerCarrylessGroups.map (fun group => group.2.1 + group.2.2) ++
      (full.bigint.map (·.familyClaims)).toList ++
      full.straddleGroups.map fun group => group.2.1 + group.2.2

/-- A plain draw of the full ledger has one node, or none when it draws nothing. -/
theorem length_ledgerNodes_fullPlainLinear (site : Ledger.Full.Site) (n : ℕ) :
    (ledgerNodes (Ledger.Full.plainLinear site n)).length = if n = 0 then 0 else 1 := by
  rw [Ledger.Full.plainLinear, ledgerNodes_draw_length site _ rfl, coordinates_group]
  rfl

/-- A count's row: one node for a positive count, none for zero. -/
private theorem row_count (n : ℕ) :
    (if n = 0 then 0 else 1) = [n].countP (· ≠ 0) := by
  by_cases zero : n = 0 <;> simp [zero]

/-- The coefficient rows of a list of family groups have one node per group with a claim. -/
theorem length_ledgerNodes_gammaEvents :
    ∀ groups : List (Ledger.Epoch1.FamilyGroup × ℕ × ℕ),
      (ledgerNodes (lift (gammaEvents groups))).length =
        (groups.map fun group => group.2.1 + group.2.2).countP (· ≠ 0)
  | [] => rfl
  | (family, tensor, deferred) :: groups => by
    change (ledgerNodes (lift (Ledger.Epoch1.plainLinear (.familyGammas family)
      (tensor + deferred) ++ gammaEvents groups))).length = _
    rw [Ledger.Full.lift_append, ledgerNodes_append, List.length_append,
      length_ledgerNodes_plainLinear, length_ledgerNodes_gammaEvents groups, List.map_cons,
      ← List.singleton_append, List.countP_append, row_count, Nat.add_comm]

/-- The coefficient row of an optional family group has one node when the group has a claim. -/
theorem length_ledgerNodes_optionGamma {α : Type} (site : Ledger.Full.Site) (count : α → ℕ) :
    ∀ group : Option α,
      (ledgerNodes ((group.map fun x => Ledger.Full.plainLinear site (count x)).getD [])).length =
        (group.map count).toList.countP (· ≠ 0)
  | none => rfl
  | some x => by
    rw [Option.map_some, Option.getD_some, length_ledgerNodes_fullPlainLinear, row_count]
    rfl

/-- **The family rows have one node per family group with a claim.** -/
theorem length_ledgerNodes_familyEvents (full : FullShape) :
    (ledgerNodes full.familyEvents).length = (reductionFamilyCounts full).countP (· ≠ 0) := by
  unfold FullShape.familyEvents reductionFamilyCounts
  cases full.familyReduction
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte, ledgerNodes_append,
      List.length_append, List.countP_append, length_ledgerNodes_gammaEvents,
      length_ledgerNodes_optionGamma]

/-- **The rows of the cycle reduction without the family rows**: the native coefficients, the
batching, the Sum-check rounds, the terminal check and the absorb of the outputs.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`) -/
def reductionJointEvents (full : FullShape) : List Ledger.Full.Event :=
  lift (Ledger.Epoch1.plainLinear (.challenges .reduction) full.reduceChallenges) ++
    lift (Ledger.Epoch1.plainLinear (.batching .reduction) (4 + full.reductionMembers.length) ++
      Ledger.Epoch1.sumcheck ⟨.reduction, .binary, full.base.logT, full.base.reduceDegree,
        full.reductionMembers, [], []⟩ ++
      Ledger.Epoch1.exit .reduction full.closure)

/-- The rows of the cycle reduction are the native row, the family rows, then the rest. -/
theorem reductionEvents_eq (full : FullShape) :
    full.reductionEvents =
      lift (Ledger.Epoch1.plainLinear (.challenges .reduction) full.reduceChallenges) ++
        full.familyEvents ++
        lift (Ledger.Epoch1.plainLinear (.batching .reduction) (4 + full.reductionMembers.length) ++
          Ledger.Epoch1.sumcheck ⟨.reduction, .binary, full.base.logT, full.base.reduceDegree,
            full.reductionMembers, [], []⟩ ++
          Ledger.Epoch1.exit .reduction full.closure) :=
  rfl

/-- The rounds of the cycle reduction have one node per cycle variable. -/
theorem length_ledgerNodes_reductionRounds (full : FullShape) :
    (ledgerNodes (lift (Ledger.Epoch1.sumcheck ⟨.reduction, .binary, full.base.logT,
      full.base.reduceDegree, full.reductionMembers, [], []⟩))).length = full.base.logT := by
  have total : (Ledger.hostedDegrees full.base.logT full.base.reduceDegree
      full.reductionMembers).length = full.base.logT := by
    unfold FullShape.reductionMembers
    cases full.familyReduction <;> simp [Ledger.hostedDegrees]
  unfold Ledger.Epoch1.sumcheck
  split_ifs with empty
  · rw [← total, List.isEmpty_iff.1 empty]
    rfl
  · simp [ledgerNodes, lift, Ledger.Full.Event.nodes, Ledger.Epoch1.Event.nodes,
      Ledger.Epoch1.Window.nodes, Ledger.Epoch1.Window.degrees, total]

/-- **The rows without the family rows have $\log T + 2$ nodes**: the native row, the batching
row and one row per round. -/
theorem length_ledgerNodes_reductionJointEvents (full : FullShape) :
    (ledgerNodes (reductionJointEvents full)).length = full.base.logT + 2 := by
  have native : full.reduceChallenges ≠ 0 := by
    unfold FullShape.reduceChallenges
    omega
  rw [reductionJointEvents, Ledger.Full.lift_append, Ledger.Full.lift_append, ledgerNodes_append,
    ledgerNodes_append, ledgerNodes_append, List.length_append, List.length_append,
    List.length_append, length_ledgerNodes_plainLinear, length_ledgerNodes_plainLinear,
    length_ledgerNodes_reductionRounds, ite_eq_right native, ite_eq_right (by omega)]
  change 1 + (1 + full.base.logT + 0) = _
  omega

/-- **The rows of the cycle reduction have $\log T + 2 + f$ nodes**, where $f$ counts the family
groups with a claim. -/
theorem length_ledgerNodes_reductionEvents (full : FullShape) :
    (ledgerNodes full.reductionEvents).length =
      full.base.logT + 2 + (reductionFamilyCounts full).countP (· ≠ 0) := by
  have joint := length_ledgerNodes_reductionJointEvents full
  rw [reductionJointEvents, ledgerNodes_append, List.length_append] at joint
  rw [reductionEvents_eq, ledgerNodes_append, ledgerNodes_append, List.length_append,
    List.length_append, length_ledgerNodes_familyEvents]
  omega

/-! ### Exact pricing -/

section Pricing

variable {admitted : Verifier.Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted) (full : FullShape)

/-- **The rows of the cycle reduction without the family rows price the stage exactly.** The
native row prices the joint draw of the member coefficients, the batching row the batching
coefficients, and the round rows the rounds. `logT` says that the ledger shape has the admitted
trace length. -/
theorem reductionJointEvents_exactlyPricedBy (logT : admitted.logT = full.base.logT) :
    ExactlyPricedBy (reductionJointEvents full) (reduceCyclesProtocolSpec view shape) :=
  reduceCycles_pricedByNodeCount view shape _ <| by
    rw [length_ledgerNodes_reductionJointEvents, logT]

/-- **The rows of the cycle reduction price the stage exactly if and only if no family group has
a claim.** The stage draws the native and the family coefficients as one challenge, while the
ledger gives each family group with a claim its own row after the native row. So each such group
leaves one row that no draw of the stage reads.

The rows fail at the smallest family case, a family member with the GF group alone
(`not_exactlyPricedBy_reductionEvents_of_gf`). `logT` says that the ledger shape has the admitted
trace length.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:204` (the native draw),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:172` (the family draws) -/
theorem reductionEvents_exactlyPricedBy_iff (logT : admitted.logT = full.base.logT) :
    ExactlyPricedBy full.reductionEvents (reduceCyclesProtocolSpec view shape) ↔
      ∀ n ∈ reductionFamilyCounts full, n = 0 := by
  have count := reduceCycles_pricedByNodeCount view shape
  have silent : (reductionFamilyCounts full).countP (· ≠ 0) = 0 ↔
      ∀ n ∈ reductionFamilyCounts full, n = 0 := by
    simp only [List.countP_eq_zero, ne_eq, decide_not, Bool.not_eq_eq_eq_not, Bool.not_true,
      decide_eq_false_iff_not, Decidable.not_not]
  rw [← silent]
  constructor
  · intro h
    obtain ⟨path⟩ := nonempty_path_reduceCycles view shape
    have nodes := h.length_eq count path
    rw [length_ledgerNodes_reductionEvents, logT] at nodes
    omega
  · intro none
    exact count _ (by rw [length_ledgerNodes_reductionEvents, none, logT])

/-- **With the GF group the rows do not price the stage exactly.** The GF group always has a
claim: its stored outputs include the count. So the rows have at least
$\log T + 3$ nodes, and every path of the stage takes $\log T + 2$ draws.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:172` (the family draws) -/
theorem not_exactlyPricedBy_reductionEvents_of_gf (logT : admitted.logT = full.base.logT)
    (family : full.familyReduction = true) {dims : Ledger.Epoch1.ProductShape}
    (gf : full.base.gf = some dims) :
    ¬ ExactlyPricedBy full.reductionEvents (reduceCyclesProtocolSpec view shape) := by
  rw [reductionEvents_exactlyPricedBy_iff view shape full logT]
  intro silent
  have zero := silent (dims.storedOutputs .gf + 0) (by
    simp [reductionFamilyCounts, family, FullShape.gfGroups, gf])
  exact Nat.succ_ne_zero _ zero

end Pricing

end BinaryJoltQed.Piop.Composition.Full
