import BinaryJoltQed.Piop.ClaimGraph.Node

/-!
# A chain of nodes, and its completeness and soundness from the nodes' certificates

The verifier runs its stages in the order of the transcript. Each stage is a `Node` that reads
claims and leaves claims, and a stage may commit new oracles. This file chains nodes in that
order (`Graph`) and proves once, for every chain:

* `Graph.complete`: from true pending claims, the honest run of the chain followed by a rest
  accepts except with probability at most the sum of the nodes' completeness errors and the
  rest's;
* `Graph.sound`: from a false pending claim, a run that passes every check and reaches true
  final claims needs a bad challenge (`Router.Slots.Checked`), at the errors of the nodes;
* `Graph.errs_le`: along every path, those errors sum to at most the sum of the nodes' bounds.

## Order of soundness and order of the transcript

A node may assume claims for its soundness that a later node establishes. The cycle reduction,
for example, establishes the chunk claims late, while earlier stages assume them
(`crates/binary-jolt-verifier/src/verifier.rs:78`, `verify_body`). Soundness does not follow the
transcript then. It follows a rank on claims (`Node.Cert.Placed`): every assumed claim is a fact
that no node produces and that ranks below every claim the node consumes, and every produced
claim ranks at or below every claim the node consumes. The proof fixes the least rank `t` of a
false given claim. Every fact below `t` then holds, so every node that consumes a false claim at
or below `t` may use its own soundness, and the false claim travels down the chain to the final
claims.

## Main definitions

* `Graph`: nodes in transcript order, each from the claim table of its oracles to the next.
* `Graph.run`, `Graph.wire`, `Graph.errs`: the chain before a rest, its wire and its errors.
* `Graph.Certified`: every node has its certificate.
* `Graph.Wired`: every node is placed in the chain at the pending claims before it.
-/

noncomputable section

namespace BinaryJoltQed.Piop.ClaimGraph

open Interactive Interaction PFunctor
open Composition.Full.Schedule (Rest)
open Router.Slots (Checked Errors)
open Node.Cert (Placed Below after below under)
open scoped ENNReal

/-- **Nodes in transcript order.** A chain starts at the oracles `B` with the claim table `T`
and ends at the oracles `E` with the table `TE`. Each node goes from the table of its start to
the table of the next node's start.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
inductive Graph (I : Type) {K : Type} [DecidableEq K] (V : K → Type) (F : Type)
    [CommSemiring F] : (B : OracleBundle) → Table F B V → (E : OracleBundle) → Table F E V →
    Type 1
  /-- The empty chain. -/
  | done {B : OracleBundle} (T : Table F B V) : Graph I V F B T B T
  /-- A node, then a chain from the node's end. -/
  | cons {B B' E : OracleBundle} {T : Table F B V} (T' : Table F B' V) {TE : Table F E V}
      (n : Node I V B B') (rest : Graph I V F B' T' E TE) : Graph I V F B T E TE

namespace Graph

variable {I : Type} {K : Type} [DecidableEq K] {V : K → Type} {F : Type} [CommSemiring F]
  {E : OracleBundle} {TE : Table F E V}

/-- The wire of the chain followed by a rest with wire `q`. -/
def wire : {B : OracleBundle} → {T : Table F B V} → Graph I V F B T E TE → OracleProtocolSpec →
    OracleProtocolSpec
  | _, _, done _, q => q
  | _, _, cons _ n rest, q => n.wire (rest.wire q)

/-- The chain draws every challenge uniformly, whenever the rest does. -/
@[reducible] def uniform : {B : OracleBundle} → {T : Table F B V} → (g : Graph I V F B T E TE) →
    (q : OracleProtocolSpec) → Choreo.HasUniformChallenges q →
    Choreo.HasUniformChallenges (g.wire q)
  | _, _, done _, _, h => h
  | _, _, cons _ n rest, q, h =>
    @Choreo.HasUniformChallenges.append n.spec (fun _ => rest.wire q) n.uniform
      fun _ => rest.uniform q h

/-- **The chain, then the rest.** Each node hands its pool to the next. -/
def run : {B : OracleBundle} → {T : Table F B V} → (g : Graph I V F B T E TE) → I → Pool V →
    (q : OracleProtocolSpec) → (Pool V → Rest E q) → Rest B (g.wire q)
  | _, _, done _, _, pool, _, k => k pool
  | _, _, cons _ n rest, i, pool, q, k => n.run i pool (rest.wire q) fun p => rest.run i p q k

/-- **The errors of the chain followed by a rest with errors `cost`.** -/
def errs : {B : OracleBundle} → {T : Table F B V} → (g : Graph I V F B T E TE) →
    (q : OracleProtocolSpec) → Errors q → Errors (g.wire q)
  | _, _, done _, _, cost => cost
  | _, _, cons _ n rest, q, cost =>
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles n.spec (fun _ => rest.wire q) n.err
      fun _ => rest.errs q cost

/-- The sum of the nodes' completeness errors. -/
def compErr : {B : OracleBundle} → {T : Table F B V} → Graph I V F B T E TE → ℝ≥0∞
  | _, _, done _ => 0
  | _, _, cons _ n rest => n.compErr + rest.compErr

/-- The sum of the nodes' bounds on their errors along a path. -/
def errBound : {B : OracleBundle} → {T : Table F B V} → Graph I V F B T E TE → ℝ≥0∞
  | _, _, done _ => 0
  | _, _, cons _ n rest => n.errBound + rest.errBound

/-- **Every node has its certificate**, between the tables before and after it. -/
def Certified : {B : OracleBundle} → {T : Table F B V} → Graph I V F B T E TE → Prop
  | _, _, done _ => True
  | _, T, cons T' n rest => n.Cert T T' ∧ rest.Certified

/-- **Every node is placed in the chain**, from the pending names `P` before the chain. -/
def Wired (rank : K → ℕ) (facts : Finset K) : {B : OracleBundle} → {T : Table F B V} →
    Graph I V F B T E TE → Finset K → Prop
  | _, _, done _, _ => True
  | _, _, cons _ n rest, P => Placed n rank facts P ∧ rest.Wired rank facts (after n P)

/-- The names pending after the chain, from the names `P` pending before it. -/
def final : {B : OracleBundle} → {T : Table F B V} → Graph I V F B T E TE → Finset K →
    Finset K
  | _, _, done _, P => P
  | _, _, cons _ n rest, P => rest.final (after n P)

/-- **Completeness of the chain.** Suppose every node is certified and placed, and the pending
claims `P` hold before the chain. Take a rest `k` that accepts up to `δ` from every pool whose
final pending claims hold. Then the chain followed by `k` accepts except with probability at most
the sum of the nodes' completeness errors and `δ`. -/
theorem complete {rank : K → ℕ} {facts : Finset K} :
    ∀ {B : OracleBundle} {T : Table F B V} (g : Graph I V F B T E TE), g.Certified →
    ∀ (P : Finset K), g.Wired rank facts P → ∀ (q : OracleProtocolSpec)
      [hq : Choreo.HasUniformChallenges q] (k : Pool V → Rest E q) (δ : ℝ≥0∞) (i : I)
      (d : B.Data) (pool : Pool V), T.HoldsOn pool d P →
      (∀ pool' d', TE.HoldsOn pool' d' (g.final P) → 1 - δ ≤ success (k pool') d') →
      1 - (g.compErr + δ) ≤ @success B (g.wire q) (g.uniform q hq) (g.run i pool q k) d
  | _, _, done _, _, _, _, _, _, _, _, _, _, _, pre, rest => by
    rw [compErr, zero_add]
    exact rest _ _ pre
  | _, _, cons _ n tail, h, P, w, q, hq, k, δ, i, d, pool, pre, rest => by
    obtain ⟨cert, certs⟩ := h
    obtain ⟨placed, wired⟩ := w
    let := tail.uniform q hq
    rw [compErr, add_assoc]
    exact cert.complete_step placed (tail.wire q) _ _ i d pool pre fun y d' _ h =>
      complete tail certs _ wired q k δ i d' _ h rest

/-- **Soundness of the chain at a rank threshold.** Suppose every node is certified and placed.
Take a rest `k` that is sound at the threshold `t` from the final pending claims, at every pool
and data. Then the chain followed by `k` is sound at the threshold `t` from the pending claims
`P`, at the chain's errors followed by the rest's. -/
theorem sound_below {rank : K → ℕ} {facts : Finset K} (t : ℕ)
    (fin : Unit → OracleBundle.empty.Data → Prop) :
    ∀ {B : OracleBundle} {T : Table F B V} (g : Graph I V F B T E TE), g.Certified →
    ∀ (P : Finset K), g.Wired rank facts P → ∀ (q : OracleProtocolSpec)
      [hq : Choreo.HasUniformChallenges q] (k : Pool V → Rest E q) (cost : Errors q) (i : I)
      (d : B.Data) (pool : Pool V),
      (∀ pool' d', Checked (k pool') d' (Below TE rank facts (g.final P) t pool' d') fin cost) →
      @Checked B .empty Unit (g.wire q) (g.uniform q hq) (g.run i pool q k) d
        (Below T rank facts P t pool d) fin (g.errs q cost)
  | _, _, done _, _, _, _, _, _, _, _, _, _, _, rest => rest _ _
  | _, _, cons _ n tail, h, P, w, q, hq, k, cost, i, d, pool, rest => by
    obtain ⟨cert, certs⟩ := h
    obtain ⟨placed, wired⟩ := w
    let := tail.uniform q hq
    exact cert.sound_step placed t (tail.wire q) _ fin _ i d pool fun y d' _ =>
      sound_below t fin tail certs _ wired q k cost i d' _ rest

/-- **Soundness of the chain.** Suppose every node is certified and placed in the chain from the
pending names `P`, and every fact is among `P`. Take a rest `k` that is sound from the final
pending claims, at every pool and data. Then the chain followed by `k` is sound from the claims
`P`: if one of them is false, a run that passes every check and ends with `fin` true needs a
bad challenge, at the chain's errors followed by the rest's.

The proof applies `sound_below` at the least rank of a false claim of `P`. -/
theorem sound {rank : K → ℕ} {facts : Finset K} {B : OracleBundle} {T : Table F B V}
    (g : Graph I V F B T E TE) (certs : g.Certified) (P : Finset K)
    (wired : g.Wired rank facts P) (given : facts ⊆ P) (q : OracleProtocolSpec)
    [hq : Choreo.HasUniformChallenges q] (k : Pool V → Rest E q)
    (fin : Unit → OracleBundle.empty.Data → Prop) (cost : Errors q) (i : I) (d : B.Data)
    (pool : Pool V)
    (rest : ∀ pool' d', Checked (k pool') d' (TE.HoldsOn pool' d' (g.final P)) fin cost) :
    @Checked B .empty Unit (g.wire q) (g.uniform q hq) (g.run i pool q k) d
      (T.HoldsOn pool d P) fin (g.errs q cost) := by
  classical
  let := g.uniform q hq
  by_cases holds : T.HoldsOn pool d P
  · exact Checked.of_holds holds
  have ex : ∃ t, ∃ c ∈ P, rank c ≤ t ∧ ¬ (T c).Holds (pool c) d := by
    by_contra none
    exact holds fun c hc => by_contra fun hf => none ⟨rank c, c, hc, le_rfl, hf⟩
  obtain ⟨c, hc, hle, hf⟩ := Nat.find_spec ex
  have facts_hold : T.HoldsOn pool d (under rank (Nat.find ex) facts) := fun a ha => by
    obtain ⟨hfact, hlt⟩ := Finset.mem_filter.mp ha
    by_contra hfa
    exact Nat.find_min ex hlt ⟨a, given hfact, le_rfl, hfa⟩
  have bad : ¬ Below T rank facts P (Nat.find ex) pool d := fun h =>
    hf (h facts_hold c (Finset.mem_filter.mpr ⟨hc, hle⟩))
  refine (sound_below (Nat.find ex) fin g certs P wired q k cost i d pool fun pool' d' =>
    (rest pool' d').weaken (fun h _ => h.mono (Finset.filter_subset _ _)) fun _ _ h => h).weaken
    (fun h => absurd h bad) fun _ _ h => h

/-- **The errors of the chain along a path.** If the rest's errors `cost` sum to at most `b`
along every path, the chain's errors sum to at most the sum of the nodes' bounds and `b`. -/
theorem errs_le (q : OracleProtocolSpec) (cost : Errors q) (b : ℝ≥0∞)
    (hcost : ∀ path, ∑ c ∈ challengeNodesOn oracleRoles q path, cost c ≤ b) :
    ∀ {B : OracleBundle} {T : Table F B V} (g : Graph I V F B T E TE), g.Certified →
    ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (g.wire q) path, g.errs q cost c ≤
      g.errBound + b
  | _, _, done _, _, path => by
    rw [errBound, zero_add]
    exact hcost path
  | _, _, cons _ n tail, h, path => by
    obtain ⟨cert, certs⟩ := h
    refine (sum_challengeNodesOn_combineDraw n.spec (fun _ => tail.wire q) n.err
      (fun _ => tail.errs q cost) path).le.trans ?_
    rw [errBound, add_assoc]
    exact add_le_add (cert.bound _) (errs_le q cost b hcost tail certs _)

end Graph

end BinaryJoltQed.Piop.ClaimGraph
