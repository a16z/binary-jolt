import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ProductExchanges

/-!
# Pricing a protocol by its number of priced draws

Exact pricing reads only the number of ledger nodes (`ExactlyPricedBy.of_length_eq`). So for a
long protocol it is enough to count: a protocol whose every path takes `n` priced draws is
exactly priced by every row list with `n` nodes (`DrawCount`). This file builds such counts from
the protocol's parts: messages, oracle messages and single-valued challenges count nothing, a
challenge with more than one value counts one, and appended or repeated parts add their counts.

## Main definitions

* `DrawCount`: every row list with `n` nodes exactly prices the protocol.
* `unitRows`: a row list with `n` nodes, one per plain draw.

## Main results

* `ExactlyPricedBy.append`: exactly priced parts price the appended protocol.
* `DrawCount.challenge`, `DrawCount.vector`, `DrawCount.message`, `DrawCount.oracle`: one move.
* `DrawCount.append`, `DrawCount.repeat`, `DrawCount.repeatDown`: parts in a row.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Interaction.TwoParty.Lens

/-! ### Appending exactly priced parts -/

/-- **The draws on a path of an appended protocol are those of its two parts.** -/
theorem drawsOn_append :
    ∀ (p : OracleProtocolSpec) (q : FreeM.Path p → OracleProtocolSpec)
      (path : FreeM.Path (p.append q)),
      drawsOn oracleRoles (p.append q) path =
        drawsOn oracleRoles p (FreeM.Path.split p q path).1 +
          drawsOn oracleRoles (q (FreeM.Path.split p q path).1) (FreeM.Path.split p q path).2
  | .pure _, _, _ => (Nat.zero_add _).symm
  | .liftBind a next, q, ⟨b, path⟩ => by
    change drawWidth oracleRoles a + drawsOn oracleRoles _ path = drawWidth oracleRoles a + _ + _
    rw [drawsOn_append (next b) (fun rest => q ⟨b, rest⟩) path, Nat.add_assoc]
    rfl

/-- **Exactly priced parts price the appended protocol.** The rows `e₁` exactly price `p`, and
the rows `e₂` exactly price every continuation `q path`. Then `e₁ ++ e₂` exactly price `p`
followed by `q`.

The continuation's rows may not depend on the path: every path of `p` must leave the same rows
for what follows. -/
theorem ExactlyPricedBy.append {e₁ e₂ : List Ledger.Full.Event} {p : OracleProtocolSpec}
    {q : FreeM.Path p → OracleProtocolSpec} (first : ExactlyPricedBy e₁ p)
    (rest : ∀ path, ExactlyPricedBy e₂ (q path)) :
    ExactlyPricedBy (e₁ ++ e₂) (p.append q) where
  priced := pricedBy_append first fun path => (rest path).priced
  exact path := by
    rw [drawsOn_append, first.exact, (rest _).exact, ledgerNodes_append, List.length_append]

/-! ### Counts -/

/-- **Every row list with `n` nodes exactly prices the protocol.** Read `DrawCount p n` as: every
path of `p` takes `n` priced draws, and each priced draw finds a row. -/
def DrawCount (p : OracleProtocolSpec) (n : ℕ) : Prop :=
  ∀ e : List Ledger.Full.Event, (ledgerNodes e).length = n → ExactlyPricedBy e p

/-- **A row list with `n` nodes**: `n` plain draws of one coefficient each. -/
def unitRows (n : ℕ) : List Ledger.Full.Event :=
  (List.replicate n 1).flatMap (Ledger.Full.plainLinear .bigintGathers)

/-- `unitRows n` has `n` nodes. -/
theorem length_ledgerNodes_unitRows (n : ℕ) : (ledgerNodes (unitRows n)).length = n := by
  rw [unitRows, length_ledgerNodes_plainRun _ _ fun m mem => by
    rw [List.eq_of_mem_replicate mem]; exact one_ne_zero, List.length_replicate]

/-- A count may be restated by an equal number. -/
theorem DrawCount.congr {p : OracleProtocolSpec} {n m : ℕ} (h : DrawCount p n) (same : n = m) :
    DrawCount p m :=
  same ▸ h

/-- The empty protocol counts no draw. -/
theorem DrawCount.done : DrawCount OracleProtocolSpec.done 0 := fun _ empty =>
  exactlyPricedBy_done.of_length_eq (by rw [empty]; rfl)

/-- **A challenge in front adds its width**: one if it has more than one value, none otherwise. -/
theorem DrawCount.challenge {C : Type} {rest : OracleProtocolSpec} {n : ℕ}
    (h : DrawCount rest n) :
    DrawCount (OracleProtocolSpec.challenge C rest)
      (drawWidth oracleRoles (OraclePos.challenge C) + n) := fun e count =>
  (ExactlyPricedBy.challenge (length_ledgerNodes_unitRows _)
      (h _ (length_ledgerNodes_unitRows n))).of_length_eq
    (by rw [ledgerNodes_append, List.length_append, length_ledgerNodes_unitRows,
      length_ledgerNodes_unitRows, count])

/-- **A vector of `k` values from a set with two points has one value exactly when `k = 0`.** -/
theorem subsingleton_vector_iff' (X : Type) [Nontrivial X] (k : ℕ) :
    Subsingleton (Fin k → X) ↔ k = 0 := by
  constructor
  · intro single
    by_contra pos
    obtain ⟨x, y, ne⟩ := exists_pair_ne X
    exact ne (congrFun (single.elim (fun _ => x) (fun _ => y)) ⟨0, Nat.pos_of_ne_zero pos⟩)
  · rintro rfl
    infer_instance

/-- **A vector challenge in front adds one draw, or none when it is empty.** The entries come
from a set with two points, such as a field. -/
theorem DrawCount.vector (X : Type) [Nontrivial X] (k : ℕ) {rest : OracleProtocolSpec} {n : ℕ}
    (h : DrawCount rest n) :
    DrawCount (OracleProtocolSpec.challenge (Fin k → X) rest) ((if k = 0 then 0 else 1) + n) := by
  refine (DrawCount.challenge h).congr ?_
  rw [drawWidth_challenge]
  by_cases zero : k = 0
  · rw [ite_eq_left zero, ite_eq_left ((subsingleton_vector_iff' X k).2 zero)]
  · rw [ite_eq_right zero,
      ite_eq_right fun single => zero ((subsingleton_vector_iff' X k).1 single)]

/-- **A challenge from a set with two points in front adds one draw.** -/
theorem DrawCount.single (X : Type) [Nontrivial X] {rest : OracleProtocolSpec} {n : ℕ}
    (h : DrawCount rest n) : DrawCount (OracleProtocolSpec.challenge X rest) (1 + n) := by
  refine (DrawCount.challenge h).congr ?_
  rw [drawWidth_challenge, ite_eq_right fun single => not_subsingleton X single]

/-- **A prover message in front adds nothing.** Each continuation counts the same. -/
theorem DrawCount.message {X : Type} {rest : X → OracleProtocolSpec} {n : ℕ}
    (h : ∀ x, DrawCount (rest x) n) : DrawCount (OracleProtocolSpec.message X rest) n :=
  fun e count => ExactlyPricedBy.message fun x => h x e count

/-- A prover message that ends the protocol counts nothing. -/
theorem DrawCount.messageDone (X : Type) :
    DrawCount (OracleProtocolSpec.message X fun _ => OracleProtocolSpec.done) 0 :=
  DrawCount.message fun _ => DrawCount.done

/-- An oracle message is sent by the prover, so it takes no row. -/
theorem drawWidth_oracle (X : Type) (interface : OracleInterface X) :
    drawWidth oracleRoles (OraclePos.oracle X interface) = 0 := by
  unfold drawWidth
  rw [ite_eq_right]
  rintro ⟨sender, -⟩
  cases sender

/-- **An oracle message in front adds nothing.** The prover moves, so the verifier draws
nothing. -/
theorem DrawCount.oracle {X : Type} {interface : OracleInterface X} {rest : OracleProtocolSpec}
    {n : ℕ} (h : DrawCount rest n) : DrawCount (OracleProtocolSpec.oracle X interface rest) n :=
  fun e count => {
    priced := by
      rintro ⟨m, own⟩ draw
      rcases m with root | ⟨u, m⟩
      · cases own
      · change drawWidth oracleRoles (OraclePos.oracle X interface) +
          challengeIndex oracleRoles rest m < _
        rw [drawWidth_oracle, Nat.zero_add]
        exact (h e count).priced ⟨m, own⟩ draw
    exact := by
      rintro ⟨u, path⟩
      change drawWidth oracleRoles (OraclePos.oracle X interface) +
        drawsOn oracleRoles rest path = _
      rw [drawWidth_oracle, Nat.zero_add, (h e count).exact path] }

/-- **Appended parts add their counts.** Every continuation counts the same. -/
theorem DrawCount.append {p : OracleProtocolSpec} {q : FreeM.Path p → OracleProtocolSpec}
    {n m : ℕ} (first : DrawCount p n) (rest : ∀ path, DrawCount (q path) m) :
    DrawCount (p.append q) (n + m) := fun e count =>
  (ExactlyPricedBy.append (first _ (length_ledgerNodes_unitRows n))
      fun path => rest path _ (length_ledgerNodes_unitRows m)).of_length_eq
    (by rw [ledgerNodes_append, List.length_append, length_ledgerNodes_unitRows,
      length_ledgerNodes_unitRows, count])

/-- **Repeated parts add their counts.** Part `i` counts `k i`, and the rest counts `m`. -/
theorem DrawCount.repeat (p : ℕ → OracleProtocolSpec) (k : ℕ → ℕ)
    (parts : ∀ i, DrawCount (p i) (k i)) :
    ∀ (n : ℕ) {q : OracleProtocolSpec} {m : ℕ}, DrawCount q m →
      DrawCount (Choreo.repeatProtocolSpec p n q) (((List.range n).map k).sum + m)
  | 0, _, _, rest => rest.congr (Nat.zero_add _).symm
  | n + 1, _, _, rest =>
    (DrawCount.repeat p k parts n ((parts n).append fun _ => rest)).congr (by
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
      omega)

/-- **Repeated parts, last index first, add their counts.** -/
theorem DrawCount.repeatDown (p : ℕ → OracleProtocolSpec) (k : ℕ → ℕ)
    (parts : ∀ i, DrawCount (p i) (k i)) :
    ∀ (n : ℕ) {q : OracleProtocolSpec} {m : ℕ}, DrawCount q m →
      DrawCount (Choreo.repeatDownProtocolSpec p n q) (((List.range n).map k).sum + m)
  | 0, _, _, rest => rest.congr (Nat.zero_add _).symm
  | n + 1, _, _, rest =>
    ((parts n).append fun _ => DrawCount.repeatDown p k parts n rest).congr (by
      rw [List.range_succ, List.map_append, List.sum_append]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
      omega)

end BinaryJoltQed.Piop.Composition.Full
