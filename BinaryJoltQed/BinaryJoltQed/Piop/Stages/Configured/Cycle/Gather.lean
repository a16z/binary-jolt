import BinaryJoltQed.Piop.Stages.HostedBatch
import BinaryJoltQed.Piop.Stages.TableEval

/-!
# The gather member of `router.cycles`

When `router.slots` ran in prefix mode, it leaves a pending cycle claim for `router.cycles`:
$c = \sum_k \sum_j W_k(j)\,V_k(j)$ over the $2^t$ cycles, one term per gathered source $k$, with
$W_k$ the pushed weight of the source and $V_k$ its gathered trace word, both read at the
word-bit point of `router.slots`. Rust proves it with one hosted member of `router.cycles`, the
gather member, of degree two over the $t$ cycle rounds: at the cycle point $r_3$ the prover
sends the weights $W_k(r_3)$, and the member's terminal is $\sum_k W_k(r_3)\,V_k(r_3)$, with each
word $V_k(r_3)$ computed from sent cells.

A mask with several gathering parts joins their terms into this one member (M first, then the
straddle scalars, `crates/binary-jolt-verifier/src/verifier/lanes.rs::Gather::pairs`, lines
269-312), so the member here is generic over a finite set of terms (`CycleGather`), and
`CycleGather.append` joins two such sets.

## Main definitions

* `cycleTable`: a table on the naturals read on the cycles.
* `CycleGather`: the gather terms, their weight and word tables, and how the terminal reads each
  word from the sent cells.
* `CycleGather.append`: the terms of two gathers, as one gather.
* `CycleGather.group`: the gather member as a hosted group of one member.
* `CycleGather.stage`: a native batch with a side family, hosted with the gather member.

`Configured/Cycle/GatherCert.lean` certifies the stage and computes its error.

## Implementation notes

Rust reads a word that is a native router output (a register value, `Advice(r_3)`, a fold) from
the native router's cells. A hosted member's term reads only its group's sent values
(`hostExtend`), so here the gather member receives its own copy of each such cell
(`CycleGather.Words`), and the honest prover sends the value twice. The verifier checks nothing
about the copy beyond the batch's final check, in which it enters the gather's term; the output
claims of the group say that the copy is the true cell, as the native output claims say of the
native cell. The copy draws no challenge, so the error is the batch's.

## References

* `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs` (lines 147-177): the
  terminal pairs $(W_k, \alpha_k S_k)$; `CYCLE_DEGREE = 2` (line 145).
* `crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::members`
  (lines 138-147): the joined gather is one hosted member.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- A table on the naturals read on the $2^t$ cycles. -/
def cycleTable (t : ℕ) (f : ℕ → F128) : Fin (2 ^ t) → F128 :=
  fun j => f j.val

/-- **The terms of the gather member** over the $2^t$ cycles, read from input claims of type
`Γ`: for each term $k$ its weight table $W_k$ and word table $V_k$, the type of the cells the
terminal reads the words from, the word $V_k(r_3)$ that the terminal computes from those cells,
and the honest cells, from which it computes the true word. -/
structure CycleGather (O : OracleBundle) (Γ : Type) (t : ℕ) where
  /-- The gather terms. -/
  Term : Type
  /-- The terms are finitely many. -/
  [fintype : Fintype Term]
  /-- The cells the terminal reads the words from. -/
  Words : Type
  /-- The weight table $W_k$. -/
  weight : Γ → O.Data → Term → ℕ → F128
  /-- The word table $V_k$. -/
  word : Γ → O.Data → Term → ℕ → F128
  /-- The word $V_k(r_3)$ that the terminal computes from the sent cells. -/
  wordAt : Γ → Words → Term → F128
  /-- The honest cells at the cycle point. -/
  honestWords : Γ → (Fin t → F128) → O.Data → Words
  /-- At the honest cells, the terminal computes the true word. -/
  wordAt_honest : ∀ y r d k, wordAt y (honestWords y r d) k = mleAt r (cycleTable t (word y d k))

attribute [instance] CycleGather.fintype

namespace CycleGather

variable {O : OracleBundle} {Γ : Type} {t : ℕ} (G : CycleGather O Γ t)

/-- **The sum that the gather member reduces**: $\sum_k \sum_j W_k(j)\,V_k(j)$. -/
def cubeTotal (y : Γ) (d : O.Data) : F128 :=
  ∑ k, ∑ j, cycleTable t (G.weight y d k) j * cycleTable t (G.word y d k) j

/-- **The pending claim `c` is true**: it is the sum that the gather member reduces. -/
def Holds (y : Γ) (d : O.Data) (c : F128) : Prop :=
  c = G.cubeTotal y d

/-- The gather member's polynomial in the cycle variables: $\sum_k \tilde W_k \tilde V_k$. -/
def summand (y : Γ) (d : O.Data) : MvPolynomial (Fin t) F128 :=
  ∑ k, onePartProd [cycleTable t (G.weight y d k), cycleTable t (G.word y d k)]

/-- The terminal at the sent weights `w` and cells `v`: $\sum_k w_k\,V_k(r_3)$. -/
def term (y : Γ) (w : G.Term → F128) (v : G.Words) : F128 :=
  ∑ k, w k * G.wordAt y v k

/-- The true weights $W_k(r)$ at the cycle point `r`. -/
def honestWeights (y : Γ) (r : Fin t → F128) (d : O.Data) : G.Term → F128 :=
  fun k => mleAt r (cycleTable t (G.weight y d k))

/-- **The terms of two gathers, as one gather**, the first gather's terms first. Rust joins the
M terms and the straddle scalars into one gather member this way.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Gather::pairs` (lines 269-312) -/
def append (G₁ G₂ : CycleGather O Γ t) : CycleGather O Γ t where
  Term := G₁.Term ⊕ G₂.Term
  Words := G₁.Words × G₂.Words
  weight y d := Sum.elim (G₁.weight y d) (G₂.weight y d)
  word y d := Sum.elim (G₁.word y d) (G₂.word y d)
  wordAt y v := Sum.elim (G₁.wordAt y v.1) (G₂.wordAt y v.2)
  honestWords y r d := (G₁.honestWords y r d, G₂.honestWords y r d)
  wordAt_honest y r d
    | .inl k => G₁.wordAt_honest y r d k
    | .inr k => G₂.wordAt_honest y r d k

end CycleGather

/-- The output of the gather member: the input claims, the cycle point and the sent cells. -/
structure CycleGather.Out {O : OracleBundle} {Γ : Type} {t : ℕ} (G : CycleGather O Γ t) where
  /-- The input claims, passed on. -/
  state : Γ
  /-- The cycle point $r_3$. -/
  r₃ : Fin t → F128
  /-- The sent weights $W_k(r_3)$. -/
  weights : G.Term → F128
  /-- The sent cells. -/
  words : G.Words

namespace CycleGather

variable {O : OracleBundle} {Γ : Type} {t : ℕ} (G : CycleGather O Γ t)

/-- **The gather member** as a hosted group of one member over the $t$ cycle rounds, of degree
two, not deferred, with input claim `claim y`. Its output claims say that the sent weights and
cells are the true ones at $r_3$.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::plan`
(lines 158-163) and `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs`
(lines 147-177) -/
def group (claim : Γ → F128) : HostedGroup O Γ G.Out where
  Member := Unit
  rounds := t
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  SentOut := (G.Term → F128) × G.Words
  claim y _ := claim y
  term y _ c _ := G.term y c.1 c.2
  makeOutput y r _ c _ := ⟨y, r, c.1, c.2⟩
  summand y d _ := G.summand y d
  honestSent y r d := (G.honestWeights y r d, G.honestWords y r d)
  Pre y d := G.Holds y d (claim y)
  Post o d := o.weights = G.honestWeights o.state o.r₃ d ∧ o.words = G.honestWords o.state o.r₃ d

/-- **A native batch hosted with the gather member**, with the native side family moved to the
native rounds. -/
def stage {NIn NOut : Type} (N : Batch O NIn NOut) {ι : Type} (S : N.Side ι)
    (claim : Γ → F128) : Stage O (NIn × Γ) (NOut × G.Out) :=
  (hostExtend N (G.group claim)).stageWithSide (hostExtendSide S)

end CycleGather

end BinaryJoltQed.Piop.Stages
