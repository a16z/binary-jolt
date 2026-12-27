import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlotsCert

/-!
# The straddle gathers of `router.slots` from the value bind's tables

The value bind leaves one summed claim: the gather sum $G = \sum_P (\lambda_P v_{P,0} +
\mathrm{lo}_P v_{P,1} + \mathrm{hi}_P v_{P,2})$, whose true value is
$\sum_P \sum_{i < 3} c_{P,i} \tilde T_{P,i}(z_P)$. Rust batches the gathers of `router.slots`
under one coefficient $\alpha$ and checks only their sum, so the claim that enters
`router.slots` is this summed claim, and its gather polynomial must sum over the word-bit cube
to the true gather sum.

Each field table of the value bind reads one committed source: the trace part reads the trace
word at the record's cycle (`RdOut` for a load, `RdPreValue` for a store), and the two old-word
parts read the RAM word before the record's cycle. A field table $T_i$ is the pull-back of its
source $S_i$ along a cell map: $T_i(x) = S_i(b, k)$ when the cell of $x$ is the word bit $b$ and
the rest $k$ of the source index (the cycle, or the word and the cycle), and $T_i(x) = 0$ when
$x$ reads no cell. Rust's gather weight is then
$\omega(b, k) = \sum_x \mathrm{eq}(z, x)\,[\mathrm{cell}(x) = (b, k)]$
(`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw`, lines 153-175,
builds it as `tile_weights` over the bits that `backwards` maps), and the gather polynomial in
the six word-bit variables is $\sum_k c\,\tilde\omega(b, k)\,\tilde S(b, k)$. Its sum over the
cube is $c\,\tilde T(z)$ (`cubeSum_cellGather`), with no further premise.

`GatherPolys` holds the trace and RAM gather polynomials of a `GatherAcc` with the proof that they
sum to its true gather sum. `valueBindPolys` builds them along the value bind of the declared
families, and `GatherPolys.slotGathers` gives the gathers of `router.slots` whose input claim is
the value bind's summed claim (`GatherPolys.holds_iff`).

## Main definitions

* `cellWeight`, `cellGather`: the gather weight and the gather polynomial of a pulled-back table.
* `Zicclsm.FamilyCells`: the cell maps and sources of a family's three gathered field tables.
* `Zicclsm.GatherPolys`, `Zicclsm.GatherPolys.step`, `Zicclsm.valueBindPolys`: the gather
  polynomials along the value bind.
* `Zicclsm.GatherPolys.slotGathers`: the gathers of `router.slots`.

## Main statements

* `cubeSum_cellGather`: the gather polynomial sums to `c T̃(z)`.
* `eval_cellGather`: at the bit point it is `∑_k c ω̃(r_bit, k) S̃(r_bit, k)`, the form that
  `router.cycles` (trace) and `memory.read` (RAM) reduce.
* `Zicclsm.GatherPolys.sumsTo`, `Zicclsm.GatherPolys.holds_iff`: the gathers' input claim is the
  value bind's true gather sum.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

variable {O : OracleBundle} {n : ℕ} {K : Type} [Fintype K] [DecidableEq K]

/-- **The gather weight** of a table pulled back along `cell`: at word bit `b` and source index
`k`, the reading at `z` of the indicator of the points whose cell is `(b, k)`. -/
def cellWeight (z : Fin n → F128) (cell : Fin (2 ^ n) → Option (Fin (2 ^ 6) × K))
    (b : Fin (2 ^ 6)) (k : K) : F128 :=
  mleAt z fun x => if cell x = some (b, k) then 1 else 0

/-- **The gather polynomial** of a table pulled back along `cell` from the source `S`, with
coefficient `c`: `∑_k (c ω(·, k))~ · S(·, k)~` in the six word-bit variables. -/
def cellGather (c : F128) (z : Fin n → F128) (cell : Fin (2 ^ n) → Option (Fin (2 ^ 6) × K))
    (S : Fin (2 ^ 6) → K → F128) : MvPolynomial (Fin 6) F128 :=
  ∑ k, onePartProd [fun b => c * cellWeight z cell b k, fun b => S b k]

variable (c : F128) (z : Fin n → F128) (cell : Fin (2 ^ n) → Option (Fin (2 ^ 6) × K))
  (S : Fin (2 ^ 6) → K → F128)

/-- The gather polynomial has degree at most two in each word-bit variable. -/
theorem degreeOf_cellGather_le (j : Fin 6) : (cellGather c z cell S).degreeOf j ≤ 2 :=
  (MvPolynomial.degreeOf_sum_le j _ _).trans
    (Finset.sup_le fun _ _ => degreeOf_onePartProd_le _ j)

/-- **The gather polynomial sums over the word-bit cube to `c T̃(z)`**, where `T` is the table
pulled back from `S` along `cell`. -/
theorem cubeSum_cellGather :
    Hosted.cubeSum (cellGather c z cell S) =
      c * mleAt z fun x => (cell x).elim 0 fun p => S p.1 p.2 := by
  have sum : Hosted.cubeSum (cellGather c z cell S) =
      ∑ k, ∑ b, c * cellWeight z cell b k * S b k := by
    simp only [cellGather, Hosted.cubeSum, map_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    have each := cubeSum_onePartProd [fun b => c * cellWeight z cell b k, fun b => S b k]
    simp only [Hosted.cubeSum] at each
    rw [each]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
  have each (k : K) (b : Fin (2 ^ 6)) : c * cellWeight z cell b k * S b k =
      c * mleAt z fun x => if cell x = some (b, k) then S b k else 0 := by
    rw [mul_assoc, cellWeight, ← mleAt_mul_const]
    congr 2
    funext x
    split_ifs <;> simp only [one_mul, zero_mul]
  calc Hosted.cubeSum (cellGather c z cell S)
      = c * ∑ k, ∑ b, mleAt z fun x => if cell x = some (b, k) then S b k else 0 := by
        simp only [sum, each, Finset.mul_sum]
    _ = c * mleAt z fun x => ∑ k, ∑ b, if cell x = some (b, k) then S b k else 0 := by
        rw [mleAt_sum]
        simp only [mleAt_sum]
    _ = _ := by
        congr 2
        funext x
        rcases cell x with _ | ⟨b₀, k₀⟩
        · simp only [reduceCtorEq, ite_false, Finset.sum_const_zero, Option.elim_none]
        · simp only [Option.some.injEq, Prod.mk.injEq, ite_and, Finset.sum_ite_eq,
            Finset.mem_univ, ite_true, Option.elim_some]

/-- **The gather polynomial at the bit point `p`**: `∑_k (c ω(·, k))~(p) S(·, k)~(p)`. For the
trace gather `k` is the cycle and `router.cycles` reduces the sum over the cycles; for the RAM
gathers `k` is the word and the cycle, and `memory.read` reads the sum as its virtual read. -/
theorem eval_cellGather (p : Fin 6 → F128) :
    MvPolynomial.eval p (cellGather c z cell S) =
      ∑ k, mleAt p (fun b => c * cellWeight z cell b k) * mleAt p fun b => S b k := by
  simp only [cellGather, map_sum, eval_onePartProd, List.map_cons, List.map_nil,
    List.prod_cons, List.prod_nil, mul_one]

namespace Zicclsm

variable {X : Type} {e : ℕ}

/-- **The cells of a straddle family's gathered field tables**: the trace field reads a trace
source by word bit and an index in `KT` (the cycle), and the two old-word fields read one RAM
source by word bit and an index in `KR` (the word and the cycle), each through its own cell map
from the points of the family's cube. Each field table is the pull-back of its source.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::trace_source` (lines 144-150) and
`straddle.rs:234-240` (the RAM gathers on `SourceId::RamPre`) -/
structure FamilyCells (O : OracleBundle) (n e : ℕ)
    (T : O.Data → Fin (3 + e) → Fin (2 ^ n) → F128) where
  /-- The index of the trace source after the word bit. -/
  KT : Type
  /-- The trace source indices are finite. -/
  [fintypeT : Fintype KT]
  /-- The trace source indices have decidable equality. -/
  [decEqT : DecidableEq KT]
  /-- The index of the RAM source after the word bit. -/
  KR : Type
  /-- The RAM source indices are finite. -/
  [fintypeR : Fintype KR]
  /-- The RAM source indices have decidable equality. -/
  [decEqR : DecidableEq KR]
  /-- The cell of each point of the cube in the trace source. -/
  traceCell : O.Data → Fin (2 ^ n) → Option (Fin (2 ^ 6) × KT)
  /-- The trace source, by word bit and index. -/
  traceSource : O.Data → Fin (2 ^ 6) → KT → F128
  /-- The cell of each point of the cube in the RAM source, for the old words at `A` and
  `A + 1`. -/
  ramCell : Fin 2 → O.Data → Fin (2 ^ n) → Option (Fin (2 ^ 6) × KR)
  /-- The RAM source, by word bit and index. -/
  ramSource : O.Data → Fin (2 ^ 6) → KR → F128
  /-- The trace field table is the pull-back of the trace source. -/
  pulls_trace : ∀ d x,
    T d (Fin.castAdd e 0) x = (traceCell d x).elim 0 fun p => traceSource d p.1 p.2
  /-- Each old-word field table is the pull-back of the RAM source. -/
  pulls_ram : ∀ l d x,
    T d (Fin.castAdd e l.succ) x = (ramCell l d x).elim 0 fun p => ramSource d p.1 p.2

attribute [instance] FamilyCells.fintypeT FamilyCells.decEqT FamilyCells.fintypeR
  FamilyCells.decEqR

variable {T : O.Data → Fin (3 + e) → Fin (2 ^ n) → F128}

/-- **The trace field's gather sums to its coefficient times its reading at the point.** -/
theorem FamilyCells.cubeSum_trace (F : FamilyCells O n e T) (c : F128) (z : Fin n → F128)
    (d : O.Data) :
    Hosted.cubeSum (cellGather c z (F.traceCell d) (F.traceSource d)) =
      c * mleAt z (T d (Fin.castAdd e 0)) := by
  rw [cubeSum_cellGather]
  congr 2
  funext x
  exact (F.pulls_trace d x).symm

/-- **An old-word field's gather sums to its coefficient times its reading at the point.** -/
theorem FamilyCells.cubeSum_ram (F : FamilyCells O n e T) (l : Fin 2) (c : F128)
    (z : Fin n → F128) (d : O.Data) :
    Hosted.cubeSum (cellGather c z (F.ramCell l d) (F.ramSource d)) =
      c * mleAt z (T d (Fin.castAdd e l.succ)) := by
  rw [cubeSum_cellGather]
  congr 2
  funext x
  exact (F.pulls_ram l d x).symm

/-- **The gather polynomials of claims with a gather sum**: the trace gathers' polynomial `G_T`
and the RAM gathers' polynomial `G_R` in the six word-bit variables, of degree at most two in
each, whose sum over the cube is the true gather sum. -/
structure GatherPolys (A : GatherAcc O X) where
  /-- The trace gathers' polynomial `G_T`. -/
  trace : X → O.Data → MvPolynomial (Fin 6) F128
  /-- The RAM gathers' polynomial `G_R`. -/
  ram : X → O.Data → MvPolynomial (Fin 6) F128
  /-- `G_T` has degree at most two in each word-bit variable. -/
  trace_le : ∀ x d j, (trace x d).degreeOf j ≤ 2
  /-- `G_R` has degree at most two in each word-bit variable. -/
  ram_le : ∀ x d j, (ram x d).degreeOf j ≤ 2
  /-- `G_T + G_R` sums over the cube to the true gather sum. -/
  sums : ∀ x d, Hosted.cubeSum (trace x d + ram x d) = A.actual x d

/-- With an empty gather sum the gather polynomials are zero. -/
def GatherPolys.start (Pre : X → O.Data → Prop) :
    GatherPolys (GatherAcc.start (O := O) Pre) where
  trace _ _ := 0
  ram _ _ := 0
  trace_le _ _ j := (MvPolynomial.degreeOf_zero j).trans_le (Nat.zero_le 2)
  ram_le _ _ j := (MvPolynomial.degreeOf_zero j).trans_le (Nat.zero_le 2)
  sums _ _ := by simp only [add_zero, Hosted.cubeSum, map_zero, Finset.sum_const_zero]; rfl

/-- **The gather polynomials after a family**: `G_T` gains the trace gather with coefficient
`λ_P`, and `G_R` the two old-word gathers with coefficients `lo_P` and `hi_P`, all at the
family's point `z_P`. -/
def GatherPolys.step {A : GatherAcc O X} (P : GatherPolys A) (F : FamilyCells O n e T) :
    GatherPolys (gatherAcc A T) where
  trace y d := P.trace y.claims.claims.claims d +
    cellGather (y.value 0) y.claims.claims.value (F.traceCell d) (F.traceSource d)
  ram y d := P.ram y.claims.claims.claims d +
    (cellGather (y.value 1) y.claims.claims.value (F.ramCell 0 d) (F.ramSource d) +
      cellGather (y.value 2) y.claims.claims.value (F.ramCell 1 d) (F.ramSource d))
  trace_le y d j := (MvPolynomial.degreeOf_add_le j _ _).trans
    (max_le (P.trace_le _ d j) (degreeOf_cellGather_le _ _ _ _ j))
  ram_le y d j := (MvPolynomial.degreeOf_add_le j _ _).trans
    (max_le (P.ram_le _ d j) ((MvPolynomial.degreeOf_add_le j _ _).trans
      (max_le (degreeOf_cellGather_le _ _ _ _ j) (degreeOf_cellGather_le _ _ _ _ j))))
  sums y d := by
    rw [add_add_add_comm, cubeSum_add, P.sums, cubeSum_add, cubeSum_add, F.cubeSum_trace,
      F.cubeSum_ram, F.cubeSum_ram]
    simp only [gatherAcc, Fin.sum_univ_three, Fin.succ_zero_eq_one, Fin.succ_one_eq_two]
    ring

variable (TL : (m : ℕ) → O.Data → Fin (3 + 0) → Fin (2 ^ (m + 6)) → F128)
  (TS : (m : ℕ) → O.Data → Fin (3 + 1) → Fin (2 ^ (m + 7)) → F128)

/-- **The gather polynomials after the value bind** of the families `load` and `store`, loads
first, from the cells `CL m` and `CS m` of a family of record dimension `m`. -/
def valueBindPolys {A : GatherAcc O X} (P : GatherPolys A)
    (CL : (m : ℕ) → FamilyCells O (m + 6) 0 (TL m))
    (CS : (m : ℕ) → FamilyCells O (m + 7) 1 (TS m)) :
    (load store : Option ℕ) → GatherPolys (valueBindAcc A TL TS load store)
  | none, none => P
  | some mL, none => P.step (CL mL)
  | none, some mS => P.step (CS mS)
  | some mL, some mS => (P.step (CL mL)).step (CS mS)

variable {A : GatherAcc O X}

/-- **The gathers of `router.slots`** from gather polynomials: the summed claim is the value
bind's claimed gather sum. -/
def GatherPolys.slotGathers (P : GatherPolys A) : ZicclsmSlotGathers O X where
  claim := A.claimed
  trace := P.trace
  ram := P.ram
  trace_le := P.trace_le
  ram_le := P.ram_le

/-- **The gathers' polynomial sums to the value bind's true gather sum**, by construction. -/
theorem GatherPolys.sumsTo (P : GatherPolys A) : P.slotGathers.SumsTo A.actual :=
  P.sums

/-- **The gathers' input claim is the value bind's summed claim**: the claimed gather sum is the
cube sum of the gathers' polynomial exactly when it is the true gather sum. -/
theorem GatherPolys.holds_iff (P : GatherPolys A) (x : X) (d : O.Data) :
    P.slotGathers.Holds x d ↔ A.claimed x = A.actual x d := by
  change A.claimed x = Hosted.cubeSum (P.trace x d + P.ram x d) ↔ _
  rw [P.sums]

end Zicclsm

end BinaryJoltQed.Piop.Stages
