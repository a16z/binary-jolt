import BinaryJoltQed.Piop.Stages.M.Chain
import BinaryJoltQed.Piop.Stages.TailClaims

/-!
# The folded column claim of the RV64IM bridge

After `router.cycles` the M checks draw one coefficient $\gamma_k$ per column read of the read
plan and hand `reduce.cycles` one added column claim: the value $\sum_k \gamma_k\,\mathrm{read}_k$
of the sent column reads, with the column weight $\sum_k \gamma_k w_k$, where $w_k$ is one on the
column of a column read and $\mathrm{eq}(r_{\mathrm{bit}}, y)$ on increment column $y$
(`ReadPlan::column_claim`, `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:133-169`;
the M checks call it at `crates/binary-jolt-verifier/src/verifier/lanes.rs:775-776`).

This file defines that claim (`M.foldedColumnClaim`) and proves that, when it holds at the
gather's cycle point $r_3$ as an added column claim of `reduce.cycles`, the M checks' folded column
claim $\sum_k \gamma_k\,\mathrm{read}_k = \sum_k \gamma_k\,\overline{\mathrm{read}}_k$ holds
(`M.foldedReads_of_added`). It needs the trace view of `reduce.cycles` and the bridge's trace to
agree on sheet 0 (`TableAgrees`), where every column that a read names lies.

## Main definitions

* `M.columnReadWeight`: the weight of one column read on a trace column.
* `M.foldedColumnClaim`: the added column claim that the M checks hand `reduce.cycles`.

## Main statements

* `M.sum_columnReadWeight_traceRow`: the weighted trace row is the read's table.
* `M.foldedReads_of_added`: the added column claim gives the folded column claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (cubeWeight)
open Integer.Bridge (BridgeView BridgeRead wordBits)

namespace M

variable {O : OracleBundle} (view : BridgeView O)

/-- **The weight of a column read on trace column `n`** at the word-bit point `p`: one on the
column of a column read, and $\mathrm{eq}(p, n)$ on the increment columns $n < 64$. -/
def columnReadWeight (p : Fin wordBits → F128) : BridgeRead → ℕ → F128
  | .increment, n => if n < 2 ^ wordBits then cubeWeight p n else 0
  | .column c, n => if n = c.val then 1 else 0

/-- Every read weighs nothing past sheet 0. -/
theorem columnReadWeight_high (p : Fin wordBits → F128) :
    ∀ (r : BridgeRead) {n : ℕ}, 256 ≤ n → columnReadWeight p r n = 0
  | .increment, n, h => by
    have low : ¬ n < 2 ^ wordBits := by rw [show (2 : ℕ) ^ wordBits = 64 from rfl]; omega
    simp only [columnReadWeight, low, ↓reduceIte]
  | .column c, n, h => by
    have ne : n ≠ c.val := by have := c.isLt; omega
    simp only [columnReadWeight, ne, ↓reduceIte]

/-- **Read `k` of the read plan**: read `k` of its source, in registration order. -/
abbrev planRead (k : Fin (bridgeCycleSources view).readCount) : BridgeRead :=
  localRead (view.registration.source ((gatherReadIndex view).symm k).1)
    ((gatherReadIndex view).symm k).2

variable (tview : TableView view.admitted O)

/-- **The added column claim of the M checks** at the output `z` of `router.cycles` and the read
coefficients `γ`: the column weight $\sum_k \gamma_k w_k$ at the word-bit point and the value
$\sum_k \gamma_k\,\mathrm{read}_k$ of the sent column reads.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs:133-169` (`ReadPlan::column_claim`) -/
def foldedColumnClaim (z : CyclesOut view) (γ : Fin (bridgeCycleSources view).readCount → F128) :
    AddedColumnClaim tview.traceColumns where
  columnWeight y := ∑ k, γ k * columnReadWeight z.2.state.pending.bitPoint (planRead view k) y
  value := ∑ k, γ k * z.2.words.2 k

/-- A sum over `Fin W` of a function of the index that vanishes from `m ≤ W` on is its sum over
`Fin m`. -/
theorem sum_fin_eq_of_high {m W : ℕ} (le : m ≤ W) (g : ℕ → F128)
    (high : ∀ n, m ≤ n → g n = 0) : ∑ y : Fin W, g y = ∑ y : Fin m, g y := by
  rw [Fin.sum_univ_eq_sum_range g W, Fin.sum_univ_eq_sum_range g m]
  exact (Finset.sum_subset (Finset.range_mono le) fun n _ out =>
    high n (not_lt.mp fun lt => out (Finset.mem_range.mpr lt))).symm

/-- **The weighted trace row of `reduce.cycles` is the read's table**: on agreeing trace views,
$\sum_y w(y)\,\mathrm{Trace}(j, y)$ is the column, or the increment word at `p`, that the bridge
reads at cycle `j`. -/
theorem sum_columnReadWeight_traceRow (agree : TableAgrees tview view.trace) (d : O.Data)
    (p : Fin wordBits → F128) (r : BridgeRead) (j : Fin (2 ^ view.logT)) :
    ∑ y : Fin tview.traceColumns, columnReadWeight p r y * tview.traceRow d j y =
      gatherReadTable view d p r j := by
  have wide : 256 ≤ tview.traceColumns := Nat.le_mul_of_pos_right _ (Nat.two_pow_pos _)
  have row (y : Fin 256) : tview.traceRow d j ⟨y, lt_of_lt_of_le y.isLt wide⟩ =
      fieldTable (view.trace d) j y := by
    rw [← agree d]
    simp only [tableBits, sheetZero, lt_of_lt_of_le y.isLt wide, dite_true]
  calc ∑ y : Fin tview.traceColumns, columnReadWeight p r y * tview.traceRow d j y
      = ∑ y : Fin tview.traceColumns,
          columnReadWeight p r y * Tables.column (fieldTable (view.trace d)) j y :=
        Finset.sum_congr rfl fun y _ => by
          by_cases low : y.val < 256
          · simp only [Tables.column, low, dite_true]
            rw [← row ⟨y, low⟩]
          · rw [columnReadWeight_high p r (not_lt.mp low), zero_mul, zero_mul]
    _ = ∑ y : Fin 256, columnReadWeight p r y * Tables.column (fieldTable (view.trace d)) j y :=
        sum_fin_eq_of_high wide (fun n => columnReadWeight p r n *
          Tables.column (fieldTable (view.trace d)) j n) fun n h => by
            rw [columnReadWeight_high p r h, zero_mul]
    _ = gatherReadTable view d p r j := by
        cases r with
        | column c =>
          simp only [columnReadWeight, gatherReadTable, ite_mul, one_mul, zero_mul, Fin.val_inj,
            Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        | increment =>
          simp only [gatherReadTable]
          have le : 2 ^ wordBits ≤ 256 := by rw [show (2 : ℕ) ^ wordBits = 64 from rfl]; omega
          refine (sum_fin_eq_of_high le (fun n => columnReadWeight p .increment n *
            Tables.column (fieldTable (view.trace d)) j n) fun n h => ?_).trans
            (Finset.sum_congr rfl fun c _ => ?_)
          · simp only [columnReadWeight, not_lt.mpr h, ↓reduceIte, zero_mul]
          · simp only [columnReadWeight, c.isLt, ↓reduceIte]

/-- **The added column claim gives the M checks' folded column claim**: if the column claim of
the M checks holds of the trace view of `reduce.cycles` at the gather's cycle point $r_3$, then
$\sum_k \gamma_k\,\mathrm{read}_k$ is the same combination of the true column reads at $r_3$, the
claim that the M checks leave for `reduce.cycles` (`RecordView.FoldedPost`). -/
theorem foldedReads_of_added (agree : TableAgrees tview view.trace) (z : CyclesOut view)
    (γ : Fin (bridgeCycleSources view).readCount → F128) (d : O.Data)
    (added : (foldedColumnClaim view tview z γ).value = ∑ j, eq z.2.r₃ (bits j) *
      ∑ y, (foldedColumnClaim view tview z γ).columnWeight y * tview.traceRow d j y) :
    ∑ k, γ k * z.2.words.2 k =
      ∑ k, γ k * ((bridgeCycleSources view).gather.honestWords z.2.state z.2.r₃ d).2 k := by
  have inner (j : Fin (2 ^ view.logT)) :
      ∑ y, (foldedColumnClaim view tview z γ).columnWeight y * tview.traceRow d j y =
        ∑ k, γ k * gatherReadTable view d z.2.state.pending.bitPoint (planRead view k) j := by
    simp only [foldedColumnClaim, Finset.sum_mul, mul_assoc]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun k _ => by
      rw [← Finset.mul_sum, sum_columnReadWeight_traceRow view tview agree]
  refine added.trans ?_
  simp only [inner, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  change _ = γ k * EvalContext.mleAt z.2.r₃ (cycleTable view.logT (onCycles
    (gatherReadTable view d z.2.state.pending.bitPoint (planRead view k))))
  rw [cycleTable_onCycles, EvalContext.mleAt, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

end M

end BinaryJoltQed.Piop.Stages
