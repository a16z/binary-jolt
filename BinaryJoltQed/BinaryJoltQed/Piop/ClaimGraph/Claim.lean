import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Step

/-!
# Claims over committed oracles, and the pool of claims the verifier holds

A sum-check stage reads claims and leaves claims. Each claim names a statement about the committed
oracles, such as "the polynomial `f` of the trace takes the value `v` at the point `r`", and the
verifier holds its public part: here the point `r` and the value `v`. This file separates the two.

* A `Claim F B T` is the statement. It is fixed when the protocol is written, and it reads the
  oracle data of the bundle `B` and a public value of type `T`.
* A `Pool V` is what the verifier holds at one moment of a run: for each claim name `k`, one
  public value of type `V k`. The pool is a function on names, so a stage that writes some names
  leaves every other name as it was, and two stages that share a name need no cast between
  lengths.

A drawn point is an entry of the pool whose claim is always true (`Claim.drawn`). So "the points
drawn so far" are the entries that a stage wrote when it drew them.

The four kinds of claims are those of the Rust stage declarations
(`crates/binary-jolt-verifier/src/stages/engine.rs:480-538`, the `Batch` trait): an evaluation of
a committed polynomial, a sum over the Boolean cube, a weighted residual left by a deferred member,
and a fact about the oracles with no point.

## Main definitions

* `Claim`, `Claim.Holds`: a claim and its truth at a public value and oracle data.
* `Claim.pull`: a claim read through an oracle map.
* `Pool`, `Pool.write`: the verifier's public values, and the update of some names.
* `Table`, `Table.HoldsOn`: a claim for every name, and the truth of a set of names in a pool.

## Main results

* `Claim.holds_pull`: a pulled claim holds exactly when the claim holds of the mapped data.
* `Pool.write_of_not_mem`: a write keeps every name it does not write.
* `Table.holdsOn_write_of_disjoint`: the claims of names that a write does not touch keep
  their truth.
-/

namespace BinaryJoltQed.Piop.ClaimGraph

open Interactive

/-- **A claim about the committed oracles `B`, whose public part has type `T`.** The verifier
holds a value of type `T`. The claim says how that value relates to the oracle data.

* `eval f`: the value is a point `r` and a scalar `v`, and the polynomial `f d` of the data `d`
  takes the value `v` at `r`.
* `sum f`: the value is a scalar `v`, and the sum of `f d` over the Boolean cube `{0, 1}ⁿ` is
  `v`.
* `residual n f`: the value is weights `w`, points `r` and a scalar `v`, and
  `∑ j, w j * f j d (r j) = v`. A deferred member leaves this claim instead of a checked
  terminal, and a later stage discharges it without dividing by the weight
  (`crates/binary-jolt-verifier/src/stages/hosted.rs:245-248`, `residual`).
* `fact P`: the claim is the predicate `P` of the value and the data.
  `crates/binary-jolt-verifier/src/stages/engine.rs:436-441` (`Endpoint`: a point and a
  weight) -/
inductive Claim (F : Type) [CommSemiring F] (B : OracleBundle) : Type → Type 1
  /-- The polynomial `f d` takes the value `v` at the point `r`. -/
  | eval {n : ℕ} (f : B.Data → MvPolynomial (Fin n) F) : Claim F B ((Fin n → F) × F)
  /-- The sum of `f d` over the Boolean cube is `v`. -/
  | sum {n : ℕ} (f : B.Data → MvPolynomial (Fin n) F) : Claim F B F
  /-- The weighted sum of the evaluations `f j d (r j)` is `v`. -/
  | residual {m : ℕ} (n : Fin m → ℕ) (f : (j : Fin m) → B.Data → MvPolynomial (Fin (n j)) F) :
      Claim F B ((Fin m → F) × ((j : Fin m) → Fin (n j) → F) × F)
  /-- The predicate `P` of the value and the data. -/
  | fact {T : Type} (P : T → B.Data → Prop) : Claim F B T

namespace Claim

variable {F : Type} [CommSemiring F] {B B' : OracleBundle} {T : Type}

/-- **The truth of a claim at the public value `t` and the oracle data `d`.** -/
def Holds : {T : Type} → Claim F B T → T → B.Data → Prop
  | _, eval f, t, d => MvPolynomial.eval t.1 (f d) = t.2
  | _, sum f, v, d => ∑ x : Fin _ → Fin 2, MvPolynomial.eval ((![0, 1] : Fin 2 → F) ∘ x) (f d) = v
  | _, residual _ f, t, d => ∑ j, t.1 j * MvPolynomial.eval (t.2.1 j) (f j d) = t.2.2
  | _, fact P, t, d => P t d

/-- **A drawn value.** The entry records a challenge the verifier drew. It claims nothing, so it
is always true. -/
def drawn : Claim F B T :=
  fact fun _ _ => True

/-- **A claim read through an oracle map.** The map `m` answers the queries of `B` from the
oracles `B'`. The pulled claim reads the oracles `B'` and states the claim of the data that `m`
gives. A stage that commits more oracles keeps its earlier claims this way.
`crates/binary-jolt-verifier/src/bitz/front.rs:389` (the auxiliary commitment) -/
def pull (m : OracleMap B' B) : {T : Type} → Claim F B T → Claim F B' T
  | _, eval f => eval fun d => f (m.f d)
  | _, sum f => sum fun d => f (m.f d)
  | _, residual n f => residual n fun j d => f j (m.f d)
  | _, fact P => fact fun t d => P t (m.f d)

/-- **A pulled claim holds exactly when the claim holds of the mapped data.** -/
theorem holds_pull (m : OracleMap B' B) :
    ∀ {T : Type} (c : Claim F B T) (t : T) (d : B'.Data), (c.pull m).Holds t d ↔ c.Holds t (m.f d)
  | _, eval _, _, _ => Iff.rfl
  | _, sum _, _, _ => Iff.rfl
  | _, residual _ _, _, _ => Iff.rfl
  | _, fact _, _, _ => Iff.rfl

end Claim

/-- **The public values the verifier holds**: one value of type `V k` for each claim name `k`.
`crates/binary-jolt-verifier/src/stages/engine.rs:457-465` (`Checked`: what a batch leaves) -/
abbrev Pool {K : Type} (V : K → Type) : Type :=
  (k : K) → V k

namespace Pool

variable {K : Type} [DecidableEq K] {V : K → Type}

/-- **Write the names of `S`.** The name `k ∈ S` gets the value `out k`, and every other name
keeps its value. A stage writes the claims it produces this way. -/
def write (S : Finset K) (out : (k : K) → k ∈ S → V k) (pool : Pool V) : Pool V :=
  fun k => if h : k ∈ S then out k h else pool k

/-- A write keeps every name it does not write. -/
theorem write_of_not_mem {S : Finset K} (out : (k : K) → k ∈ S → V k) (pool : Pool V) {k : K}
    (h : k ∉ S) : write S out pool k = pool k :=
  by simp only [write, h, ↓reduceDIte]

/-- A write gives each written name its new value. -/
theorem write_of_mem {S : Finset K} (out : (k : K) → k ∈ S → V k) (pool : Pool V) {k : K}
    (h : k ∈ S) : write S out pool k = out k h :=
  by simp only [write, h, ↓reduceDIte]

end Pool

/-- **A claim for every name**, over the oracles `B`. The table is fixed by the protocol. A run
holds a `Pool` of public values for the same names. -/
abbrev Table {K : Type} (F : Type) [CommSemiring F] (B : OracleBundle) (V : K → Type) : Type 1 :=
  (k : K) → Claim F B (V k)

namespace Table

variable {K : Type} {F : Type} [CommSemiring F] {B B' : OracleBundle} {V : K → Type}

/-- **The claims of the names in `S` hold** at the pool `pool` and the oracle data `d`. -/
def HoldsOn (T : Table F B V) (pool : Pool V) (d : B.Data) (S : Finset K) : Prop :=
  ∀ k ∈ S, (T k).Holds (pool k) d

/-- The claims of a union hold when those of both parts hold. -/
theorem holdsOn_union [DecidableEq K] {T : Table F B V} {pool : Pool V} {d : B.Data}
    {S S' : Finset K} : T.HoldsOn pool d (S ∪ S') ↔ T.HoldsOn pool d S ∧ T.HoldsOn pool d S' := by
  simp only [HoldsOn, Finset.mem_union, or_imp, forall_and]

/-- The claims of a smaller set hold when those of a larger set hold. -/
theorem HoldsOn.mono {T : Table F B V} {pool : Pool V} {d : B.Data} {S S' : Finset K}
    (h : T.HoldsOn pool d S) (sub : S' ⊆ S) : T.HoldsOn pool d S' :=
  fun k hk => h k (sub hk)

/-- The claims of a one-name set hold exactly when the claim of that name holds. -/
theorem holdsOn_singleton [DecidableEq K] {T : Table F B V} {pool : Pool V} {d : B.Data}
    {k : K} : T.HoldsOn pool d {k} ↔ (T k).Holds (pool k) d :=
  ⟨fun h => h k (Finset.mem_singleton_self k), fun h j hj => by
    rw [Finset.mem_singleton.mp hj]
    exact h⟩

/-- **Two tables that agree on the names outside `S`, read through `m`.** A stage that may change
the oracles from `B` to `B'` keeps the meaning of every claim it does not produce: at the data
`d'` of `B'` the claim of `k ∉ S` holds exactly when the earlier claim holds of `m.f d'`. -/
def Agree (T : Table F B V) (T' : Table F B' V) (m : OracleMap B' B) (S : Finset K) : Prop :=
  ∀ k ∉ S, ∀ t d', (T' k).Holds t d' ↔ (T k).Holds t (m.f d')

/-- **A table and its pullback agree everywhere.** -/
theorem agree_pull (T : Table F B V) (m : OracleMap B' B) (S : Finset K) :
    T.Agree (fun k => (T k).pull m) m S :=
  fun k _ => Claim.holds_pull m (T k)

/-- **The claims of untouched names keep their truth.** Suppose the names of `G` are not written
by the write of `S`, and the tables agree outside `S`. Then the claims of `G` hold after the write
at `d'` exactly when they held before at `m.f d'`. -/
theorem holdsOn_write_of_disjoint [DecidableEq K] {T : Table F B V} {T' : Table F B' V}
    {m : OracleMap B' B} {S G : Finset K} (agree : T.Agree T' m S) (disj : Disjoint G S)
    (out : (k : K) → k ∈ S → V k) (pool : Pool V) (d' : B'.Data) :
    T'.HoldsOn (pool.write S out) d' G ↔ T.HoldsOn pool (m.f d') G := by
  refine forall₂_congr fun k hk => ?_
  have hS : k ∉ S := Finset.disjoint_left.mp disj hk
  rw [Pool.write_of_not_mem out pool hS]
  exact agree k hS _ _

end Table

end BinaryJoltQed.Piop.ClaimGraph
