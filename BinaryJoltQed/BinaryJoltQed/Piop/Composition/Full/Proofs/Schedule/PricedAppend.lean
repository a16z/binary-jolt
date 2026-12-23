import BinaryJoltQed.Piop.Composition.Full.Interface.Pricing
import ArkLib.Interactive.Composition

/-!
# The ledger error of two protocols in sequence

A protocol priced by the rows `e₁`, followed by a protocol priced by the rows `e₂`, is priced by
`e₁ ++ e₂`. This holds when the first protocol uses all of its rows on every path. Then the
first challenge of the second protocol lands on the first node of `e₂`.

The schedule uses this to add up the errors of its stages. Each stage's certificate reads its
errors from its own rows, and the whole verifier reads them from the full ledger.

## Exact pricing

`PricedBy` only asks that each challenge has a node. A stage that draws fewer challenges than
its rows have nodes would shift every later stage onto the wrong nodes. So composition needs
exact pricing (`PricedExactly`): every complete path draws exactly as many challenges as the
rows have nodes.

## Main definitions

* `pathChallenges`: the number of challenges on a complete path.
* `PricedExactly`: the rows price every challenge, and every path uses all of their nodes.

## Main results

* `ledgerError_append`: the combined error of two exactly priced protocols in sequence is the
  ledger error of the concatenated rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Interaction.TwoParty.Lens
open Router.Slots (Errors)
open scoped ENNReal

/-- **The number of challenges on a complete path.** Read it by recursion on the path. A
finished protocol has none. Below a move, the count grows by one when the move is a challenge.
-/
def pathChallenges : (p : OracleProtocolSpec) → FreeM.Path p → ℕ
  | .pure _, _ => 0
  | .liftBind a next, ⟨b, path⟩ =>
    open Classical in
    (if owner oracleRoles a = .receiver then 1 else 0) + pathChallenges (next b) path

/-- **The rows price the protocol exactly.** Every challenge has a node (`PricedBy`), and every
complete path draws exactly as many challenges as the rows have nodes.

The second part is what composition needs. Without it, a stage that draws fewer challenges
than its rows would move the next stage's challenges onto its own leftover nodes.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def PricedExactly (events : List Ledger.Full.Event) (p : OracleProtocolSpec) : Prop :=
  PricedBy events p ∧ ∀ path : FreeM.Path p, pathChallenges p path = (ledgerNodes events).length

/-- The error of the node at position `k` of a list, or `⊤` past its end. -/
private def nodeError (ns : List Ledger.Full.Node) (k : ℕ) : ℝ≥0∞ :=
  ((ns[k]?).map (·.charge.error)).getD ⊤

private theorem nodeError_cons_succ (n : Ledger.Full.Node) (ns : List Ledger.Full.Node) (k : ℕ) :
    nodeError (n :: ns) (1 + k) = nodeError ns k := by
  simp [nodeError, Nat.add_comm 1 k]

private theorem nodeError_append_left {ns₁ : List Ledger.Full.Node}
    (ns₂ : List Ledger.Full.Node) {k : ℕ} (h : k < ns₁.length) : nodeError (ns₁ ++ ns₂) k = nodeError ns₁ k := by
  simp [nodeError, List.getElem?_append_left h]

/-- The error family of a list of nodes on a protocol, by challenge position. -/
private def errorsAt (ns : List Ledger.Full.Node) (p : OracleProtocolSpec) : Errors p :=
  fun n => nodeError ns (challengeIndex oracleRoles p n.1)

/-- **The combined error at a node list.** This is `ledgerError_append` with the rows replaced
by their nodes, proved by recursion on the first protocol. -/
private theorem errorsAt_append :
    (p : OracleProtocolSpec) → (q : FreeM.Path p → OracleProtocolSpec) →
    (ns₁ ns₂ : List Ledger.Full.Node) →
    (∀ n : ChallengeNode oracleRoles p, challengeIndex oracleRoles p n.1 < ns₁.length) →
    (∀ path : FreeM.Path p, pathChallenges p path = ns₁.length) →
    ∀ c, combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p q (errorsAt ns₁ p)
      (fun path => errorsAt ns₂ (q path)) c = errorsAt (ns₁ ++ ns₂) (p.append q) c
  | .pure _, q, ns₁, ns₂, _, exact, c => by
    have empty : ns₁ = [] := List.eq_nil_of_length_eq_zero (exact ⟨⟩).symm
    subst empty
    rfl
  | .liftBind a next, q, ns₁, ns₂, priced, _, ⟨.inl x, h⟩ =>
    nodeError_append_left ns₂ (priced ⟨.inl x, h⟩) |>.symm
  | .liftBind a next, q, ns₁, ns₂, priced, exact, ⟨.inr ⟨b, c⟩, h⟩ => by
    classical
    change combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (next b) (fun path => q ⟨b, path⟩)
        (fun c => nodeError ns₁ ((if owner oracleRoles a = .receiver then 1 else 0) +
          challengeIndex oracleRoles (next b) c.1))
        (fun path => errorsAt ns₂ (q ⟨b, path⟩)) ⟨c, h⟩ =
      nodeError (ns₁ ++ ns₂) ((if owner oracleRoles a = .receiver then 1 else 0) +
        challengeIndex oracleRoles ((next b).append fun path => q ⟨b, path⟩) c)
    by_cases recv : owner oracleRoles a = .receiver
    · simp only [ite_eq_left recv]
      obtain ⟨n₀, ns, rfl⟩ : ∃ n₀ ns, ns₁ = n₀ :: ns := by
        have pos := priced ⟨.inl ⟨⟩, recv⟩
        exact List.exists_cons_of_length_pos pos
      simp only [List.cons_append, nodeError_cons_succ]
      refine errorsAt_append (next b) (fun path => q ⟨b, path⟩) ns ns₂ (fun n => ?_)
        (fun path => ?_) ⟨c, h⟩
      · have := priced ⟨.inr ⟨b, n.1⟩, n.2⟩
        simp only [challengeIndex, ite_eq_left recv, List.length_cons] at this
        omega
      · have := exact ⟨b, path⟩
        simp only [pathChallenges, ite_eq_left recv, List.length_cons] at this
        omega
    · simp only [ite_eq_right recv, Nat.zero_add]
      refine errorsAt_append (next b) (fun path => q ⟨b, path⟩) ns₁ ns₂ (fun n => ?_)
        (fun path => ?_) ⟨c, h⟩
      · have := priced ⟨.inr ⟨b, n.1⟩, n.2⟩
        simpa only [challengeIndex, ite_eq_right recv, Nat.zero_add] using this
      · have := exact ⟨b, path⟩
        simpa only [pathChallenges, ite_eq_right recv, Nat.zero_add] using this

/-- **The ledger error of two protocols in sequence.** Let the rows `e₁` price `p` exactly, and
let `e₂` be any rows. On the protocol `p` followed by `q`, the error that combines `p`'s
errors from `e₁` with each suffix's errors from `e₂` is the error read from `e₁ ++ e₂`.

How to read it: `combineDraw` is the error of a composed certificate (`Checked.bind`). The
right side is how the full verifier reads its errors from the full ledger (`Host.error`). -/
theorem ledgerError_append {e₁ e₂ : List Ledger.Full.Event} {p : OracleProtocolSpec}
    (q : FreeM.Path p → OracleProtocolSpec) (exact : PricedExactly e₁ p) :
    combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p q (ledgerError e₁ p)
        (fun path => ledgerError e₂ (q path)) =
      ledgerError (e₁ ++ e₂) (p.append q) := by
  funext c
  have nodes : ledgerNodes (e₁ ++ e₂) = ledgerNodes e₁ ++ ledgerNodes e₂ := by
    simp [ledgerNodes, List.flatMap_append]
  change _ = errorsAt (ledgerNodes (e₁ ++ e₂)) (p.append q) c
  rw [nodes]
  exact errorsAt_append p q _ _ exact.1 exact.2 c

end BinaryJoltQed.Piop.Composition.Full
