import BinaryJoltQed.Piop.ClaimGraph.Graph
import BinaryJoltQed.Piop.Hosted.Proofs.Loop
import BinaryJoltQed.Piop.Hosted.Proofs.Statements

/-!
# A chain of two nodes: a draw, then a sum-check from a sum claim to an evaluation claim

This file instantiates the claim graph on the smallest chain with a real reduction, and proves
every field. The verifier first draws one challenge and records it. It then runs the scheduled
sum-check over `n` rounds of degree `b` (`Hosted.scheduledSumcheck`): from the claim that the
polynomial `f` of the committed data sums to `v` over the Boolean cube, it leaves the claim that
`f` takes the value the prover reports at the drawn point.

The chain's three properties follow from the kernel: `complete` (error zero), `sound` (at the
errors of the sum-check's rounds), and `path_error_le` (at most `n * b / |F|` along a path).

## Main definitions

* `Key`, `Value`, `table`: the three claims and their meaning.
* `drawNode`, `sumNode`, `chain`: the two nodes and the chain.

## Main results

* `drawNode_cert`, `sumNode_cert`: the certificates of the two nodes.
* `complete`, `sound`, `path_error_le`: the kernel's theorems applied to the chain.
-/

noncomputable section

namespace BinaryJoltQed.Piop.ClaimGraph.SumToEval

open Interactive Interaction PFunctor OracleComp FreeM
open Composition.Full.Schedule (Rest)
open Router.Slots (Checked Errors)
open Verifier.Transcript (F128)
open scoped ENNReal NNReal

/-- The names of the chain's claims: the drawn point, the sum claim, and the evaluation claim. -/
inductive Key
  /-- The challenge that the first node draws. -/
  | point
  /-- The sum of `f` over the cube. -/
  | sum
  /-- The value of `f` at the sum-check's point. -/
  | eval
  deriving DecidableEq

variable (n : ℕ)

/-- The public value of each claim. -/
def Value : Key → Type
  | .point => F128
  | .sum => F128
  | .eval => (Fin n → F128) × F128

variable {O : OracleBundle} (f : O.Data → MvPolynomial (Fin n) F128)

/-- The meaning of each claim: the point claims nothing, the sum claim sums `f` over the cube,
and the evaluation claim evaluates `f`. -/
def table : Table F128 O (Value n)
  | .point => Claim.drawn
  | .sum => Claim.sum f
  | .eval => Claim.eval f

/-- The script that draws one challenge and keeps the committed data. -/
def drawScript (O : OracleBundle) :
    Choreo .oracle (.base O) O Unit Unit F128
      (OracleProtocolSpec.challenge F128 OracleProtocolSpec.done) :=
  Choreo.challenge (m := .oracle) (c := .base O) F128 fun v =>
    Choreo.finish (OracleMap.weaken (c₀ := .base O) (c := .base O) (OracleMap.id O)) (pure v)

/-- **The draw.** It consumes nothing and records its challenge under `point`.
`crates/binary-jolt-verifier/src/stages/engine.rs:49-53` (`draw`) -/
def drawNode (O : OracleBundle) : Node Unit (Value n) O O where
  Out := F128
  spec := OracleProtocolSpec.challenge F128 OracleProtocolSpec.done
  script _ _ := drawScript O
  consumes := ∅
  produces := {Key.point}
  assumes := ∅
  output
    | r, .point, _ => r
    | _, .sum, h => absurd h (by decide)
    | _, .eval, h => absurd h (by decide)
  back := OracleMap.id O
  keeps _ _ _ _ := rfl
  compErr := 0
  err _ := 0
  errBound := 0

/-- The symbolic summand of degree `b`, which records the challenges. -/
abbrev summand (O : OracleBundle) (b : ℕ) :=
  (Hosted.symbolicSummand O b).recordChallenges

/-- **The scheduled loop over the symbolic summand keeps the committed data.** Restated from the
private `Router.Slots.scheduled_fixes` and `Router.Slots.symbolic_fixes`. -/
theorem scheduled_keeps (b : ℕ) (degree : ℕ → ℕ) :
    ∀ (k : ℕ) (input : F128 × (summand O b).Stmt k) (d : O.Data)
      (tr : OracleTranscript (Hosted.scheduledSumcheckProtocolSpec b degree k)),
      ((Hosted.scheduledSumcheck (summand O b) degree k Unit input).eval d tr).2.2 = d
  | 0, _, _, _ => rfl
  | k + 1, input, d, tr => by
    let spec := (Hosted.scheduledCodec b (degree k)).roundProtocolSpec
    let rest := fun _ : Path spec => Hosted.scheduledSumcheckProtocolSpec b degree k
    obtain ⟨⟨msg, r, ⟨⟩⟩, tail, rfl⟩ : ∃ first tail,
        tr = Generic.Transcript.append spec rest first tail :=
      ⟨_, _, (Generic.Transcript.append_split spec rest tr).symm⟩
    dsimp only [Hosted.scheduledSumcheck]
    erw [Choreo.repeatDown_succ, Choreo.eval_bind]
    let mid := ((summand O b).roundWith ![0, 1] (Hosted.scheduledCodec b (degree k)) k Unit
      input).eval d ⟨msg, r, ⟨⟩⟩
    exact scheduled_keeps b degree k mid.2.1 mid.2.2 tail

variable (b : ℕ)

/-- The degree schedule of the sum-check: `b` in every round. -/
abbrev schedule : ℕ → ℕ :=
  Hosted.degreeLeftOf fun _ : Fin n => b

/-- **The sum-check.** It consumes the sum claim and produces the evaluation claim at the point
of its challenges, with the value the prover reports.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def sumNode : Node Unit (Value n) O O where
  Out := F128 × (summand O b).Stmt 0
  spec := Hosted.scheduledSumcheckProtocolSpec b (schedule n b) n
  script _ pool := Hosted.scheduledSumcheck (summand O b) (schedule n b) n Unit
    (pool Key.sum, (fun data => Hosted.boundedInput b (f data), []))
  consumes := {Key.sum}
  produces := {Key.eval}
  assumes := ∅
  output
    | y, .eval, _ => (Hosted.pointOfChallenges n y.2.2, y.1)
    | _, .point, h => absurd h (by decide)
    | _, .sum, h => absurd h (by decide)
  back := OracleMap.id O
  keeps _ _ d tr := scheduled_keeps b _ n _ d tr
  compErr := 0
  err := Hosted.scheduledRbrError b (schedule n b) n
  errBound := n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)

/-- The tables before and after a node over one bundle agree everywhere. -/
theorem agree_self (S : Finset Key) : (table n f).Agree (table n f) (OracleMap.id O) S :=
  fun _ _ _ _ => Iff.rfl

/-- **The draw's certificate.** Every run accepts and keeps the data, it consumes nothing, and it
has no error. -/
theorem drawNode_cert : (drawNode n O).Cert (table n f) (table n f) where
  agree := agree_self n f _
  complete := (drawNode n O).complete_of_perfect rfl fun _ d _ _ =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      change o ∈ support ((drawScript O).jointRunAux () d' true) at ho
      rw [drawScript, Choreo.jointRunAux_challenge] at ho
      erw [mem_support_bind_iff] at ho
      obtain ⟨v, -, ho⟩ := ho
      erw [mem_support_bind_iff] at ho
      obtain ⟨r, hr, ho⟩ := ho
      rw [Choreo.support_simulateQ_liftChalChallenge, Choreo.jointRunAux_finish,
        mem_support_pure_iff] at hr
      erw [mem_support_pure_iff] at ho
      subst hr ho
      exact ⟨rfl, rfl, fun k hk => by
        rw [Finset.mem_singleton.mp hk]
        trivial⟩) _
  sound _ _ _ _ := Checked.of_holds fun _ hk => absurd hk (Finset.notMem_empty _)
  bound _ := by simp only [drawNode, Finset.sum_const_zero, le_refl]

/-- A table holds on one key exactly when that key's claim holds. -/
theorem holdsOn_singleton {B : OracleBundle} (T : Table F128 B (Value n)) (pool : Pool (Value n))
    (data : B.Data) (k : Key) : T.HoldsOn pool data {k} ↔ (T k).Holds (pool k) data :=
  ⟨fun h => h k (Finset.mem_singleton_self k), fun h j hj => by
    rw [Finset.mem_singleton.mp hj]
    exact h⟩

/-- The evaluation claim after the sum-check is the claim that the reported value is `f` at the
recorded point. -/
theorem holds_eval (pool : Pool (Value n)) (y : (sumNode n f b).Out) (data : O.Data) :
    (table n f).HoldsOn ((sumNode n f b).next pool y) data {Key.eval} ↔
      y.1 = MvPolynomial.eval (Hosted.pointOfChallenges n y.2.2) (f data) := by
  have mem : Key.eval ∈ (sumNode n f b).produces := Finset.mem_singleton_self _
  rw [holdsOn_singleton, Node.next, Pool.write_of_mem _ _ mem]
  exact eq_comm

/-- The sum claim is the cube sum of `f`. -/
theorem holds_sum (pool : Pool (Value n)) (data : O.Data) :
    (table n f).HoldsOn pool data {Key.sum} ↔ pool Key.sum = Hosted.cubeSum (f data) := by
  rw [holdsOn_singleton]
  exact eq_comm

/-- A round of degree `b` at most charges `b / |F|`. -/
theorem schedule_le (k : ℕ) : schedule n b k ≤ b := by
  unfold schedule Hosted.degreeLeftOf
  split_ifs
  exacts [le_rfl, Nat.zero_le _]

/-- **The sum-check's certificate**, for a polynomial of degree at most `b ≥ 1` in each
variable: completeness at error zero (`Hosted.scheduledPerfectlyComplete`), soundness at the
errors of its rounds (`Router.Slots.Checked.scheduled`), and `n * b / |F|` along a path. -/
theorem sumNode_cert (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (sumNode n f b).Cert (table n f) (table n f) where
  agree := agree_self n f _
  complete := (sumNode n f b).complete_of_perfect rfl fun _ d pool pre =>
    Choreo.oracleReduction_completeness_of_jointRun _ _ _ (by
      rintro ⟨⟨⟩, d'⟩ ⟨⟩ (same : d' = d) o ho
      subst same
      obtain ⟨accept, same, out⟩ := Hosted.scheduledPerfectlyComplete (O := O)
        (fun _ : Fin n => b) f (· = d') (fun _ => pos) (fun _ => le_rfl) deg
        Hosted.scheduled_codec_recovers (pool Key.sum, d') () ⟨rfl, (holds_sum n f _ _).1 pre⟩
        o ho
      exact ⟨accept, same, (holds_eval n f b _ _ _).2 out⟩) _
  sound _ pool d _ :=
    (Checked.scheduled b n (fun _ => b) (fun _ => rfl) f deg (pool Key.sum) d fun _ => True).weaken
      (fun h => (holds_sum n f _ _).2 h.2) fun y data h => ⟨trivial, (holds_eval n f b _ _ _).1 h⟩
  bound path := by
    refine (Choreo.sum_challengeNodesOn_repeatDownNodes_le n OracleProtocolSpec.done _ _
      (fun k => (((schedule n b k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) 0
      (fun k => (Hosted.scheduledCodec b (schedule n b k)).sum_challengeNodesOn_roundProtocolSpec_le
        _) (fun tail => by rcases tail with ⟨⟩; simp) path).trans ?_
    rw [add_zero]
    refine (Finset.sum_le_card_nsmul _ _ (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)
      fun k _ => ?_).trans_eq (by simp [nsmul_eq_mul, sumNode])
    exact ENNReal.coe_le_coe.mpr (by gcongr; exact_mod_cast schedule_le n b k)

/-- **The chain**: the draw, then the sum-check. -/
def chain : Graph Unit (Value n) F128 O (table n f) O (table n f) :=
  .cons (table n f) (drawNode n O) (.cons (table n f) (sumNode n f b) (.done (table n f)))

/-- Both nodes are certified. -/
theorem chain_certified (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) :
    (chain n f b).Certified :=
  ⟨drawNode_cert n f, sumNode_cert n f b pos deg, trivial⟩

/-- Both nodes are placed, from the sum claim alone, at rank zero with no fact. -/
theorem chain_wired : (chain n f b).Wired (fun _ => 0) ∅ {Key.sum} :=
  ⟨⟨Finset.disjoint_empty_left _, Finset.Subset.refl _, by simp [drawNode],
      by simp [drawNode], by simp [drawNode], Finset.empty_subset _⟩,
    ⟨Finset.disjoint_empty_left _, Finset.empty_subset _, by simp [sumNode],
      by simp [sumNode], by simp [sumNode, drawNode, Node.Cert.after],
      by simp [sumNode, drawNode, Node.Cert.after]⟩, trivial⟩

/-- **Completeness of the chain.** From a true sum claim, the chain followed by a rest that
accepts up to `δ` from true final claims accepts up to `δ`. -/
theorem complete (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) (q : OracleProtocolSpec)
    [hq : Choreo.HasUniformChallenges q] (k : Pool (Value n) → Rest O q) (δ : ℝ≥0∞) (d : O.Data)
    (pool : Pool (Value n)) (pre : pool Key.sum = Hosted.cubeSum (f d))
    (rest : ∀ pool' d', (table n f).HoldsOn pool' d' ((chain n f b).final {Key.sum}) →
      1 - δ ≤ success (k pool') d') :
    1 - δ ≤ @success O ((chain n f b).wire q) ((chain n f b).uniform q hq)
      ((chain n f b).run () pool q k) d := by
  have h := (chain n f b).complete (chain_certified n f b pos deg) _ (chain_wired n f b) q k δ ()
    d pool ((holds_sum n f _ _).2 pre) rest
  simpa only [chain, Graph.compErr, drawNode, sumNode, add_zero, zero_add] using h

/-- **Soundness of the chain.** If the sum claim is false, a run that passes every check and
reaches true final claims needs a bad challenge of the sum-check. -/
theorem sound (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) (q : OracleProtocolSpec)
    [hq : Choreo.HasUniformChallenges q] (k : Pool (Value n) → Rest O q)
    (fin : Unit → OracleBundle.empty.Data → Prop) (cost : Errors q) (d : O.Data)
    (pool : Pool (Value n))
    (rest : ∀ pool' d', Checked (k pool') d'
      ((table n f).HoldsOn pool' d' ((chain n f b).final {Key.sum})) fin cost) :
    @Checked O .empty Unit ((chain n f b).wire q) ((chain n f b).uniform q hq)
      ((chain n f b).run () pool q k) d (pool Key.sum = Hosted.cubeSum (f d)) fin
      ((chain n f b).errs q cost) := by
  let := (chain n f b).uniform q hq
  exact ((chain n f b).sound (chain_certified n f b pos deg) _ (chain_wired n f b)
    (Finset.empty_subset _) q k fin cost () d pool rest).weaken (holds_sum n f _ _).1
    fun _ _ h => h

/-- **The chain's errors along a path** are at most `n * b / |F|` and the rest's bound. -/
theorem path_error_le (pos : 1 ≤ b) (deg : ∀ d i, (f d).degreeOf i ≤ b) (q : OracleProtocolSpec)
    (cost : Errors q) (c : ℝ≥0∞)
    (hcost : ∀ path, ∑ x ∈ challengeNodesOn oracleRoles q path, cost x ≤ c)
    (path : Path ((chain n f b).wire q)) :
    ∑ x ∈ challengeNodesOn oracleRoles ((chain n f b).wire q) path,
        (chain n f b).errs q cost x ≤
      n * (((b : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) + c := by
  have h := Graph.errs_le q cost c hcost (chain n f b) (chain_certified n f b pos deg) path
  simpa only [chain, Graph.errBound, drawNode, sumNode, add_zero, zero_add] using h

end BinaryJoltQed.Piop.ClaimGraph.SumToEval
