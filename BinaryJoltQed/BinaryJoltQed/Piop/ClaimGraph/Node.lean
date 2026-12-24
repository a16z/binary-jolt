import BinaryJoltQed.Piop.ClaimGraph.Claim
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Step
import BinaryJoltQed.Piop.Integer.Proofs.CompleteBind
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# One stage as a node of claims, and its certificate

A stage of the verifier reads some claims, runs one script of messages, challenges and checks,
and leaves new claims. This file names that form, a `Node`, and its certificate, `Node.Cert`.

A node runs one script over the committed oracles `B` and ends with the oracles `B'`. The script
reads the instance and the pool of public values. It returns a value that the node writes into
the names it produces. Every other name keeps its value (`Pool.write`), so no stage can change a
claim it does not declare. A node over one bundle is the schedule's script step
(`Node.toStep` is `Step.ofScript`).

The certificate has two security fields over the node's script, and the bound of its errors:

* `complete`: when the consumed claims hold, the honest run passes the node's checks and leaves
  produced claims that hold, except with probability at most `compErr`;
* `sound`: when the assumed claims hold and some consumed claim is false, a run that passes the
  checks and leaves true produced claims needs a bad challenge (`Router.Slots.Checked`);
* `bound`: along every path of the script, the challenge errors sum to at most `errBound`.

The claims that a node does not produce keep their truth (`Table.holdsOn_write_of_disjoint`), so
the framing of untouched claims is proved here once (`Cert.complete_framed`, `Cert.sound_step`)
and no stage states it.

## Main definitions

* `Node`, `Node.run`, `Node.wire`: a stage and its run before any rest of the verifier.
* `Node.toStep`: a node over one bundle as a schedule step.
* `success`: the probability that the honest run of a rest of the verifier accepts.
* `Node.Cert`: the certificate of a node.

## Main results

* `Node.Cert.complete_framed`: completeness that keeps every untouched claim.
* `Node.Cert.sound_step`: soundness of the node followed by any rest, at a rank threshold.
* `Node.complete_of_perfect`: a perfectly complete script gives the completeness field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.ClaimGraph

open Interactive Interaction PFunctor
open Composition.Full.Schedule (Rest Step)
open Router.Slots (Checked Errors)
open scoped ENNReal

/-- **One stage of the verifier as a node of claims.** The node serves every instance of type
`I`. It reads the committed oracles `B` and hands the rest the oracles `B'`; `back` answers the
queries of `B` from `B'`, so the claims about `B` still make sense after the node.

* `script i pool` is the stage's script at the instance `i` and the public values `pool`. Only
  public values are its arguments: the honest prover computes its messages from the committed
  data inside the script.
* `output y k` is the value that the result `y` writes at the produced name `k`.
* `keeps` says that the oracles of `B` are those the node started with, read through `back`.
* `compErr`, `err` and `errBound` are the node's errors, which its certificate justifies.

`crates/binary-jolt-verifier/src/stages/engine.rs:480-538` (`Batch`: inputs, points, outputs) -/
structure Node (I : Type) {K : Type} [DecidableEq K] (V : K → Type) (B B' : OracleBundle) where
  /-- The result of the script. -/
  Out : Type
  /-- The wire of the script. -/
  spec : OracleProtocolSpec
  /-- The script draws every challenge uniformly. -/
  [uniform : Choreo.HasUniformChallenges spec]
  /-- The script at an instance and the public values. -/
  script : I → Pool V → Choreo .oracle (.base B) B' Unit Unit Out spec
  /-- The names whose claims the node reduces. -/
  consumes : Finset K
  /-- The names whose claims the node leaves. -/
  produces : Finset K
  /-- The names whose claims the node's soundness assumes. -/
  assumes : Finset K
  /-- The value of each produced name. -/
  output : Out → (k : K) → k ∈ produces → V k
  /-- The oracles `B` read from the oracles `B'`. -/
  back : OracleMap B' B
  /-- The node hands on the oracles it started with, on every transcript. -/
  keeps : ∀ i pool d tr, back.f ((script i pool).eval d tr).2.2 = d
  /-- The completeness error: a bound on the chance that the honest run fails. -/
  compErr : ℝ≥0∞
  /-- The soundness error of each challenge of the script. -/
  err : Errors spec
  /-- A bound on the sum of the errors `err` along one path of the script. -/
  errBound : ℝ≥0∞

attribute [instance] Node.uniform

namespace Node

variable {I : Type} {K : Type} [DecidableEq K] {V : K → Type} {B B' : OracleBundle}
  (n : Node I V B B')

/-- The pool after the node, from the pool before it and the script's result. -/
def next (pool : Pool V) (y : n.Out) : Pool V :=
  pool.write n.produces (n.output y)

/-- The wire of the node followed by a rest with wire `q`. -/
abbrev wire (q : OracleProtocolSpec) : OracleProtocolSpec :=
  FreeM.append n.spec fun _ => q

/-- **The node, then the rest.** The rest `k` starts from the pool that the node writes. -/
def run (i : I) (pool : Pool V) (q : OracleProtocolSpec) (k : Pool V → Rest B' q) :
    Rest B (n.wire q) :=
  (n.script i pool).bind fun y => k (n.next pool y)

/-- **A node over one bundle is the schedule's script step.** -/
def toStep (n : Node I V B B) : Step I B (Pool V) :=
  Step.ofScript n.spec n.script n.next

/-- The step of a node runs as the node. -/
theorem toStep_run (n : Node I V B B) (i : I) (pool : Pool V) (q : OracleProtocolSpec)
    (k : Pool V → Rest B q) : n.toStep.run i pool q k = n.run i pool q k :=
  rfl

end Node

/-- **The probability that the honest run of a rest accepts**, from the data `d`, with every
challenge drawn uniformly. The rest ends with no oracle and no output. -/
abbrev success {B : OracleBundle} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (k : Rest B q) (d : B.Data) : ℝ≥0∞ :=
  Integer.honestSuccess k (Choreo.uniformDraw q) () d true Set.univ

variable {I : Type} {K : Type} [DecidableEq K] {V : K → Type} {B B' : OracleBundle}
  {F : Type} [CommSemiring F]

/-- **The certificate of a node**, between the claim table `T` before it and `T'` after it.

* `agree`: the two tables mean the same outside the produced names, read through `back`.
* `complete`: take a rest `k` that accepts up to `δ` from every pool that the node can leave with
  true produced claims. From true consumed claims, the node followed by `k` accepts up to
  `compErr + δ`.
* `sound`: from true assumed claims, the script is sound from the consumed claims to the produced
  claims at the errors `err`.
* `bound`: the errors `err` sum to at most `errBound` along every path.

`crates/binary-jolt-verifier/src/stages/engine.rs:457-465` (`Checked`: what a batch leaves) -/
structure Node.Cert (n : Node I V B B') (T : Table F B V) (T' : Table F B' V) : Prop where
  /-- The tables agree outside the produced names. -/
  agree : T.Agree T' n.back n.produces
  /-- The honest run passes and leaves true produced claims, up to `compErr`. -/
  complete : ∀ (q : OracleProtocolSpec) [Choreo.HasUniformChallenges q] (k : Pool V → Rest B' q)
    (δ : ℝ≥0∞) (i : I) (d : B.Data) (pool : Pool V), T.HoldsOn pool d n.consumes →
    (∀ y d', n.back.f d' = d → T'.HoldsOn (n.next pool y) d' n.produces →
      1 - δ ≤ success (k (n.next pool y)) d') →
    1 - (n.compErr + δ) ≤ success (n.run i pool q k) d
  /-- From true assumed claims, a false consumed claim leaves a false produced claim unless a
  challenge is bad. -/
  sound : ∀ i pool d, T.HoldsOn pool d n.assumes →
    Checked (n.script i pool) d (T.HoldsOn pool d n.consumes)
      (fun y d' => T'.HoldsOn (n.next pool y) d' n.produces) n.err
  /-- The errors along each path sum to at most `errBound`. -/
  bound : ∀ path, ∑ c ∈ challengeNodesOn oracleRoles n.spec path, n.err c ≤ n.errBound

namespace Node.Cert

variable {n : Node I V B B'} {T : Table F B V} {T' : Table F B' V}

/-- **Completeness that keeps every untouched claim.** Let `G` be names that the node does not
produce. From true consumed claims and true claims of `G`, the node followed by `k` accepts up to
`compErr + δ`, when `k` accepts up to `δ` from every pool with true produced claims and true
claims of `G`. -/
theorem complete_framed (c : n.Cert T T') {G : Finset K}
    (disj : Disjoint G n.produces) (q : OracleProtocolSpec) [Choreo.HasUniformChallenges q]
    (k : Pool V → Rest B' q) (δ : ℝ≥0∞) (i : I) (d : B.Data) (pool : Pool V)
    (pre : T.HoldsOn pool d (n.consumes ∪ G))
    (rest : ∀ y d', n.back.f d' = d → T'.HoldsOn (n.next pool y) d' (n.produces ∪ G) →
      1 - δ ≤ success (k (n.next pool y)) d') :
    1 - (n.compErr + δ) ≤ success (n.run i pool q k) d := by
  rw [Table.holdsOn_union] at pre
  refine c.complete q k δ i d pool pre.1 fun y d' back hp => rest y d' back ?_
  refine Table.holdsOn_union.2 ⟨hp, ?_⟩
  rw [Node.next, Table.holdsOn_write_of_disjoint c.agree disj, back]
  exact pre.2

/-- The claims of `S` at or below the rank `t`. -/
def below (rank : K → ℕ) (t : ℕ) (S : Finset K) : Finset K :=
  S.filter fun k => rank k ≤ t

/-- The claims of `S` strictly below the rank `t`. -/
def under (rank : K → ℕ) (t : ℕ) (S : Finset K) : Finset K :=
  S.filter fun k => rank k < t

/-- **How a node sits in a chain at a rank threshold.** The names `P` are pending before the node:
produced or given, and not yet consumed. The names `facts` are claims that no node produces.

* `facts_kept`: the node does not produce a fact;
* `assumes_facts`: every assumed claim is a fact;
* `assumes_lt`: every assumed claim ranks below every consumed claim;
* `produces_le`: every produced claim ranks at or below every consumed claim;
* `fresh`: the node does not overwrite a pending claim it does not consume;
* `consumes_pending`: the node consumes only pending claims. -/
structure Placed (n : Node I V B B') (rank : K → ℕ) (facts P : Finset K) : Prop where
  facts_kept : Disjoint facts n.produces
  assumes_facts : n.assumes ⊆ facts
  assumes_lt : ∀ a ∈ n.assumes, ∀ c ∈ n.consumes, rank a < rank c
  produces_le : ∀ p ∈ n.produces, ∀ c ∈ n.consumes, rank p ≤ rank c
  fresh : Disjoint (P \ n.consumes) n.produces
  consumes_pending : n.consumes ⊆ P

/-- **The state of a chain at the threshold `t`**: if every fact below `t` holds, every pending
claim at or below `t` holds. Soundness follows the false pending claims of least rank. -/
def Below (T : Table F B V) (rank : K → ℕ) (facts P : Finset K) (t : ℕ) (pool : Pool V)
    (d : B.Data) : Prop :=
  T.HoldsOn pool d (under rank t facts) → T.HoldsOn pool d (below rank t P)

/-- The names pending after a node: those pending before and not consumed, and those produced. -/
def after (n : Node I V B B') (P : Finset K) : Finset K :=
  P \ n.consumes ∪ n.produces

/-- **A certificate with a weaker post on the runs of the script.** The post may be weakened at
the outputs that the script gives, not at every output. -/
theorem checked_weaken_runs {M : OracleBundle} {A : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {s : Choreo .oracle (.base B) M Unit Unit A p} {d : B.Data}
    {state prior : Prop} {post result : A → M.Data → Prop} {e : Errors p}
    (cert : Checked s d state post e) (start : state → prior)
    (finish : ∀ tr, result (s.eval d tr).2.1 (s.eval d tr).2.2 →
      post (s.eval d tr).2.1 (s.eval d tr).2.2) :
    Checked s d prior result e := by
  obtain ⟨tree⟩ := cert
  exact ⟨tree.weaken (mt start) fun tr h => ⟨h.1, finish tr h.2⟩⟩

/-- The facts below a threshold keep their truth across a node that produces no fact. -/
theorem facts_after (c : n.Cert T T') {rank : K → ℕ} {facts : Finset K}
    (kept : Disjoint facts n.produces) (t : ℕ) (pool : Pool V) (y : n.Out) {d : B.Data}
    {d' : B'.Data} (hb : n.back.f d' = d) :
    T'.HoldsOn (n.next pool y) d' (under rank t facts) ↔ T.HoldsOn pool d (under rank t facts) := by
  have disj : Disjoint (under rank t facts) n.produces :=
    Disjoint.mono_left (Finset.filter_subset _ _) kept
  rw [Node.next, Table.holdsOn_write_of_disjoint c.agree disj, hb]

/-- **Soundness of a node followed by any rest, at the rank threshold `t`.** Suppose the rest
`k` is sound at the threshold `t` from the pending claims after the node, at every pool the node
can leave. Then the node followed by `k` is sound at the threshold `t` from the pending claims
before it, at the node's errors followed by the rest's.

Why: if the facts below `t` hold and a pending claim at or below `t` is false, either that claim
is untouched by the node and stays false, or the node consumes it. In the second case its
assumed claims rank below it, so they are facts below `t` and hold, and the node's soundness
leaves a false produced claim, whose rank is at most `t`. -/
theorem sound_step (c : n.Cert T T') {rank : K → ℕ} {facts P : Finset K}
    (placed : Placed n rank facts P) (t : ℕ) (q : OracleProtocolSpec)
    [Choreo.HasUniformChallenges q] (k : Pool V → Rest B' q)
    (fin : Unit → OracleBundle.empty.Data → Prop) (cost : Errors q) (i : I) (d : B.Data)
    (pool : Pool V)
    (rest : ∀ y d', n.back.f d' = d →
      Checked (k (n.next pool y)) d' (Below T' rank facts (after n P) t (n.next pool y) d')
        fin cost) :
    Checked (n.run i pool q k) d (Below T rank facts P t pool d) fin
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles n.spec (fun _ => q) n.err fun _ => cost) := by
  classical
  by_cases good : Below T rank facts P t pool d
  · exact Checked.of_holds good
  obtain ⟨hF, hS⟩ := not_imp.mp good
  have frame : Disjoint (below rank t (P \ n.consumes)) n.produces :=
    Disjoint.mono_left (Finset.filter_subset _ _) placed.fresh
  have sub : below rank t (P \ n.consumes) ⊆ below rank t (after n P) :=
    Finset.filter_subset_filter _ Finset.subset_union_left
  refine Checked.bind_of_accepts
    (mid := fun y d' => Below T' rank facts (after n P) t (n.next pool y) d') ?_
    fun tr _ => rest _ _ (n.keeps i pool d tr)
  by_cases hG : T.HoldsOn pool d (below rank t (P \ n.consumes))
  · obtain ⟨c0, hc0, false0⟩ : ∃ c0 ∈ below rank t P, ¬ (T c0).Holds (pool c0) d := by
      by_contra h
      exact hS fun k hk => by_contra fun hk' => h ⟨k, hk, hk'⟩
    obtain ⟨hP, ht⟩ := Finset.mem_filter.mp hc0
    have hC : c0 ∈ n.consumes := by
      by_contra hC
      exact false0 (hG c0 (Finset.mem_filter.mpr ⟨Finset.mem_sdiff.mpr ⟨hP, hC⟩, ht⟩))
    have hA : T.HoldsOn pool d n.assumes := fun a ha =>
      hF a (Finset.mem_filter.mpr ⟨placed.assumes_facts ha,
        (placed.assumes_lt a ha c0 hC).trans_le ht⟩)
    refine checked_weaken_runs (c.sound i pool d hA) (fun h => absurd (h c0 hC) false0)
      fun tr h p hp => ?_
    have hb := n.keeps i pool d tr
    refine h ((facts_after c placed.facts_kept t pool _ hb).2 hF) p ?_
    exact Finset.mem_filter.mpr ⟨Finset.mem_union_right _ hp,
      (placed.produces_le p hp c0 hC).trans ht⟩
  · refine Checked.impossible fun tr h => hG ?_
    have hb := n.keeps i pool d tr
    have after := (h ((facts_after c placed.facts_kept t pool _ hb).2 hF)).mono sub
    rwa [Node.next, Table.holdsOn_write_of_disjoint c.agree frame, hb] at after

/-- **The honest step at the pending claims.** If the pending claims hold before the node, the
node followed by `k` accepts up to `compErr + δ`, when `k` accepts up to `δ` from every pool after
the node whose pending claims hold. -/
theorem complete_step (c : n.Cert T T') {rank : K → ℕ} {facts P : Finset K}
    (placed : Placed n rank facts P) (q : OracleProtocolSpec) [Choreo.HasUniformChallenges q]
    (k : Pool V → Rest B' q) (δ : ℝ≥0∞) (i : I) (d : B.Data) (pool : Pool V)
    (pre : T.HoldsOn pool d P)
    (rest : ∀ y d', n.back.f d' = d → T'.HoldsOn (n.next pool y) d' (after n P) →
      1 - δ ≤ success (k (n.next pool y)) d') :
    1 - (n.compErr + δ) ≤ success (n.run i pool q k) d := by
  classical
  refine c.complete_framed placed.fresh q k δ i d pool ?_ fun y d' hb h => rest y d' hb ?_
  · exact pre.mono (Finset.union_subset placed.consumes_pending Finset.sdiff_subset)
  · rwa [after, Finset.union_comm]

end Node.Cert

/-- **A perfectly complete script gives the completeness field at error zero.** Suppose the
node's completeness error is zero and, from true consumed claims, the script is complete with
error zero towards outputs whose data reads back to the start and whose produced claims hold.
Then the node followed by any rest that accepts up to `δ` from those outputs accepts up to
`δ`. -/
theorem Node.complete_of_perfect (n : Node I V B B') {T : Table F B V} {T' : Table F B' V}
    (zero : n.compErr = 0) (h : ∀ i d pool, T.HoldsOn pool d n.consumes →
      (Choreo.oracleReduction fun (_ : Unit) => n.script i pool).completeness
        (.ofStateless ⟨Choreo.uniformDraw n.spec⟩) {z | z.1.2 = d}
        {z | n.back.f z.1.2 = d ∧ T'.HoldsOn (n.next pool z.1.1) z.1.2 n.produces} 0)
    (q : OracleProtocolSpec) [Choreo.HasUniformChallenges q] (k : Pool V → Rest B' q)
    (δ : ℝ≥0∞) (i : I) (d : B.Data) (pool : Pool V) (pre : T.HoldsOn pool d n.consumes)
    (rest : ∀ y d', n.back.f d' = d → T'.HoldsOn (n.next pool y) d' n.produces →
      1 - δ ≤ success (k (n.next pool y)) d') :
    1 - (n.compErr + δ) ≤ success (n.run i pool q k) d := by
  rw [zero, zero_add]
  have tail : (Choreo.oracleReduction fun y => k (n.next pool y)).completeness
      (.ofStateless ⟨Choreo.uniformDraw q⟩)
      {z | n.back.f z.1.2 = d ∧ T'.HoldsOn (n.next pool z.1.1) z.1.2 n.produces} Set.univ δ := by
    refine (Integer.complete_iff_honestSuccess _ _ _ _ _).2 ?_
    rintro ⟨y, d'⟩ ⟨⟩ ⟨hb, hy⟩
    exact rest y d' hb hy
  exact (Integer.complete_iff_honestSuccess _ _ _ _ _).1
    (Integer.perfect_bind_complete (h i d pool pre) tail) ((), d) () rfl

end BinaryJoltQed.Piop.ClaimGraph
