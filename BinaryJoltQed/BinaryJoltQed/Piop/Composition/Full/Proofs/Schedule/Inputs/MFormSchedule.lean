import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Inputs.Arithmetic
import BinaryJoltQed.Spec.Full.Epoch1.PlanLevels

/-!
# An admitted joint plan has an M-form exponent schedule

Admission checks the chain rule on the joint plan (`JointPlan.levelsAdmitted`). The M version
checks the same rule again when it recovers the exponent schedule (`toExponentSchedule`). This
file proves that the first check implies the second. So `MFormRecovers` holds for every admitted
joint plan, and the front premise holds at the ledger's front under header admission.

The proof also shows that the largest row exponent of an admitted plan lies in 1 to 12. So the
clamp in `primeRank` never binds on an admitted plan, and the M-form plan stores the true
largest row exponent.

## Main results

* `levelChain_getElem`: what the chain rule says about each level.
* `Full.JointPlan.mFormRecovers_of_levelsAdmitted`: admission gives `MFormRecovers`.
* `Shape.frontMatches_arithmeticInput_of_planShaped`: the front premise under the plan's checks.
-/

namespace BinaryJoltQed.Spec.Full.Epoch1

open Piop.Integer (ExponentSchedule chainLogBits)
open private checkedSchedule from BinaryJoltQed.Spec.Defs.Plan

/-- The bit exponent after level zero is the chain's start for the shifted row list. -/
theorem chainLogBits_succ (n : ℕ) (rows : ℕ → ℕ) :
    ∀ i, chainLogBits n rows (i + 1) = chainLogBits (n - rows 0 + 7) (fun k => rows (k + 1)) i
  | 0 => rfl
  | i + 1 => by
    show chainLogBits n rows (i + 1) - rows (i + 1) + 7 = _
    rw [chainLogBits_succ n rows i]
    rfl

/-- **What the chain rule says about each level.** Level `i` of a chain from `2^n` bits has the
chain's bit exponent at `i`, is admitted under the cap, and is nonterminal unless it is last.

Read `levelChain_getElem chain i h`. The chain's bit exponents are computed from the levels' row
exponents, read as a function that is zero past the last level.

`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs:37` (`Level`) -/
theorem levelChain_getElem {cap : ℕ} :
    ∀ {n : ℕ} {levels : List _root_.BinaryJoltQed.Full.JointLevel},
      _root_.BinaryJoltQed.Full.levelChain cap n levels = true →
      ∀ i (h : i < levels.length),
        levels[i].n = chainLogBits n (fun k => (levels.map (·.r))[k]?.getD 0) i ∧
        levels[i].admitted cap = true ∧ (i + 1 < levels.length → levels[i].terminal = false)
  | _, [], _, _, h => absurd h (by simp)
  | n, [level], chain, 0, _ => by
    simp only [_root_.BinaryJoltQed.Full.levelChain, Bool.and_eq_true, beq_iff_eq] at chain
    exact ⟨chain.1.1, chain.2, by simp⟩
  | _, [_], _, _ + 1, h => absurd h (by simp)
  | n, level :: next :: rest, chain, i, h => by
    simp only [_root_.BinaryJoltQed.Full.levelChain, Bool.and_eq_true, beq_iff_eq,
      Bool.not_eq_true'] at chain
    obtain ⟨⟨⟨first, nonterminal⟩, admitted⟩, tail⟩ := chain
    cases i with
    | zero => exact ⟨first, admitted, fun _ => nonterminal⟩
    | succ j =>
      obtain ⟨bits, tailAdmitted, tailTerminal⟩ :=
        levelChain_getElem tail j (by simpa using h)
      refine ⟨?_, tailAdmitted, fun more => tailTerminal (by simpa using more)⟩
      rw [chainLogBits_succ]
      simpa using bits

/-- The running maximum is at least its start. -/
private theorem le_foldl_max_start :
    ∀ (rows : List ℕ) (start : ℕ), start ≤ rows.foldl max start
  | [], _ => le_rfl
  | row :: rows, start => (le_max_left start row).trans (le_foldl_max_start rows _)

/-- The running maximum is at least each entry. -/
private theorem le_foldl_max :
    ∀ (rows : List ℕ) (start x : ℕ), x ∈ rows → x ≤ rows.foldl max start
  | [], _, _, h => absurd h List.not_mem_nil
  | row :: rows, start, x, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact (le_max_right start x).trans (le_foldl_max_start rows _)
    · exact le_foldl_max rows _ x h

/-- The running maximum is at most a common bound of its start and its entries. -/
private theorem foldl_max_le {bound : ℕ} :
    ∀ (rows : List ℕ) (start : ℕ), start ≤ bound →
    (∀ x ∈ rows, x ≤ bound) → rows.foldl max start ≤ bound
  | [], _, h, _ => h
  | row :: rows, start, h, all =>
    foldl_max_le rows _ (max_le h (all row (by simp))) fun x hx => all x (by simp [hx])

/-- **The largest row exponent of an admitted chain is the supremum of its rows**, and it lies
in 1 to 12. -/
private theorem rMax_facts {plan : _root_.BinaryJoltQed.Full.JointPlan}
    (nonempty : 0 < plan.levels.length)
    (rows : ∀ i (h : i < plan.levels.length),
      1 ≤ plan.levels[i].r ∧ plan.levels[i].r ≤ 12) :
    (Finset.range plan.levels.length).sup (fun k => (plan.levels.map (·.r))[k]?.getD 0) =
        plan.rMax ∧ 1 ≤ plan.rMax ∧ plan.rMax ≤ 12 := by
  have mem : ∀ k (h : k < plan.levels.length), plan.levels[k].r ∈ plan.levels.map (·.r) :=
    fun k h => List.mem_map.mpr ⟨_, List.getElem_mem h, rfl⟩
  have entry : ∀ x ∈ plan.levels.map (·.r), 1 ≤ x ∧ x ≤ 12 := by
    intro x hx
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
    simpa using rows k (by simpa using hk)
  refine ⟨le_antisymm ?_ ?_, ?_, ?_⟩
  · refine Finset.sup_le fun k hk => ?_
    have hk : k < plan.levels.length := Finset.mem_range.mp hk
    simpa [hk, Full.JointPlan.rMax] using le_foldl_max _ 0 _ (mem k hk)
  · refine foldl_max_le _ 0 (Nat.zero_le _) fun x hx => ?_
    obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hx
    have hk' : k < plan.levels.length := by simpa using hk
    have := Finset.le_sup (f := fun k => (plan.levels.map (·.r))[k]?.getD 0)
      (Finset.mem_range.mpr hk')
    simpa [hk'] using this
  · exact (rows 0 nonempty).1.trans (le_foldl_max _ 0 _ (mem 0 nonempty))
  · exact foldl_max_le _ 0 (Nat.zero_le _) fun x hx => (entry x hx).2

/-- **The facts the M version's level check needs, from admission.** Each level has the chain's
bit exponent and a row exponent in 1 to 12 and at most its bits. A level before the last has at
least eight row bits and fewer row bits than bits. -/
private theorem level_facts {plan : _root_.BinaryJoltQed.Full.JointPlan}
    (chain : _root_.BinaryJoltQed.Full.levelChain _root_.BinaryJoltQed.Full.bitzRLogCap
      plan.logN plan.levels = true) (i : ℕ) (h : i < plan.levels.length) :
    plan.levels[i].n = chainLogBits plan.logN (fun k => (plan.levels.map (·.r))[k]?.getD 0) i ∧
      1 ≤ plan.levels[i].r ∧ plan.levels[i].r ≤ 12 ∧
      plan.levels[i].r ≤ plan.levels[i].n ∧
      (i + 1 < plan.levels.length →
        8 ≤ plan.levels[i].r ∧ plan.levels[i].r < plan.levels[i].n) := by
  obtain ⟨bits, admitted, terminal⟩ := levelChain_getElem chain i h
  simp only [_root_.BinaryJoltQed.Full.JointLevel.admitted, Bool.and_eq_true, Bool.or_eq_true,
    decide_eq_true_eq] at admitted
  obtain ⟨⟨⟨low, high⟩, bounded⟩, continues⟩ := admitted
  refine ⟨bits, by simpa using low, high, by simpa using bounded, fun more => ?_⟩
  rcases continues with last | step
  · simp [terminal more] at last
  · simpa using step

/-- **An admitted joint plan has an M-form exponent schedule.** The M version's level check
accepts its levels, and its largest row exponent lies in 1 to 12.

Read `plan.mFormRecovers_of_levelsAdmitted admitted`. Admission at either version suffices:
the M check reads only the chain rule and the global cap of twelve row bits.

`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs:37` (`Level`) -/
theorem _root_.BinaryJoltQed.Full.JointPlan.mFormRecovers_of_levelsAdmitted
    {plan : _root_.BinaryJoltQed.Full.JointPlan} {xbigint : Bool}
    (admitted : plan.levelsAdmitted xbigint = true) : plan.MFormRecovers := by
  unfold _root_.BinaryJoltQed.Full.JointPlan.levelsAdmitted at admitted
  simp only [Bool.and_eq_true] at admitted
  obtain ⟨⟨⟨⟨⟨_, nonempty⟩, _⟩, chain⟩, _⟩, _⟩ := admitted
  have positive : 0 < plan.levels.length := by
    cases hl : plan.levels with
    | nil => simp [hl] at nonempty
    | cons => simp
  have facts := level_facts chain
  obtain ⟨sup, low, high⟩ :=
    rMax_facts positive fun i h => ⟨(facts i h).2.1, (facts i h).2.2.1⟩
  refine ⟨?_, low, high⟩
  have rows : plan.toBitzPlan.levels.map Spec.BitzLevel.rows = plan.levels.map (·.r) := by
    simp [Full.JointPlan.toBitzPlan]
  unfold Spec.BitzPlan.toExponentSchedule
  rw [rows]
  simp only [checkedSchedule]
  split
  · split
    · simp only [Option.bind_eq_bind, Option.bind_some, guard]
      split
      · rfl
      · rename_i bad
        refine absurd ⟨?_, ?_⟩ bad
        · apply List.ext_getElem
          · simp [Spec.exponentLevels, ExponentSchedule.levelCount, Full.JointPlan.toBitzPlan]
            omega
          · intro i hi _
            have hi' : i < plan.levels.length := by
              simp [Spec.exponentLevels, ExponentSchedule.levelCount] at hi
              omega
            have := (facts i hi').1
            simp [Spec.exponentLevels, Full.JointPlan.toBitzPlan, ExponentSchedule.logBits, hi',
              this]
        · have length : plan.levels.length - 1 + 1 = plan.levels.length := by omega
          simp only [ExponentSchedule.maxRowLog, ExponentSchedule.levelCount, List.length_map,
            length, sup, Spec.BitzPlan.maxRows, Full.JointPlan.toBitzPlan, primeRank]
          omega
    · rename_i next
      refine absurd (fun level => ?_) next
      have hl : level.val + 1 < plan.levels.length := by
        have := level.isLt
        simp only [List.length_map] at this
        omega
      obtain ⟨bits, -, -, -, step⟩ := facts level (by omega)
      have := step hl
      rw [bits] at this
      simpa [Nat.lt_of_succ_lt hl, Full.JointPlan.toBitzPlan, Piop.Integer.nonterminalRowLogMin]
        using this
  · rename_i bad
    refine absurd (fun level => ?_) bad
    have hl : level.val < plan.levels.length := by
      have := level.isLt
      simp only [List.length_map] at this
      omega
    obtain ⟨bits, low, -, bounded, -⟩ := facts level hl
    rw [bits] at bounded
    simpa [hl, Full.JointPlan.toBitzPlan] using And.intro low bounded

/-- **The front premise holds at the front from the joint plan** under the plan's own checks.
The other parts of the inputs are free.

Read `s.frontMatches_arithmeticInput_of_planShaped parts shaped`. `Shape.PlanShaped` is part of
`Shape.PlanHeaderAdmitted`, so header admission with the plan's checks discharges the premise. -/
theorem Shape.frontMatches_arithmeticInput_of_planShaped (s : Shape) (parts : LedgerInputParts)
    (shaped : s.PlanShaped) :
    FrontMatches s (s.ledgerInputs { parts with arithmetic := s.arithmeticInput }) :=
  s.frontMatches_arithmeticInput parts fun plan mem =>
    plan.mFormRecovers_of_levelsAdmitted (shaped.levels plan mem)

end BinaryJoltQed.Spec.Full.Epoch1
