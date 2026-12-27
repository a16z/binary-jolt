import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Bridge

/-!
# A reserved M table with no live record

The verifier selects the coverage path by whether the M placement has a pointer, not by the live
count. The pointer exists exactly when some opcode has a positive capacity
(`crates/binary-jolt-arith/src/integer/advice.rs:51-78`, where `AdviceLayout::new` returns
`None` only for zero reserved ranks, and
`crates/binary-jolt-arith/src/integer/placement.rs:368-371`), and the live counts bind later
(`crates/binary-jolt-verifier/src/statement/integer.rs:35-49`). With a
pointer, `read_coverage` reads one contribution
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:136-156`), and `prepare` draws the
pointer certificate (lines 159-191) whatever the live count. A reserved table whose live prefix is
empty therefore runs the ordinary pointer checks, `M.postCyclesMStage` on `M.bridgeRecordView`.

`BridgeView` describes exactly the reserved tables (`BridgeView.reserved_pos`), and its live count
may be zero. The certificate `M.RecordView.postCyclesMStage_cert` and the trace facts of
`M.bridgeRecordView_coveragePre` have no premise on the live count, so they cover this case. This
file states what changes when the live prefix is empty: the honest prover sends the contribution
zero, and the coverage identity at every cycle says that the advice selector is zero.

## Main statements

* `M.bridgeRecordView_trueCount_eq_zero`: with no live record the true contribution is zero.
* `M.adviceTable_eq_zero_of_live_eq_zero`: with no live record the coverage identity makes the
  advice selector zero.
* `M.reservedEmpty_coveragePre`: with no live record, a zero advice selector and the pointer
  identities give the input claims of the pointer checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open Integer.Bridge (BridgeView PointerCertificateView PointerIdentities liveCountTable)

namespace M

variable {O : OracleBundle} {NIn NOut Γ : Type} {n : ℕ}

variable {N : Batch O NIn NOut} {ι : Type} (S : N.Side ι) (view : BridgeView O)
  (certificate : PointerCertificateView view) (T : CycleSources O Γ view.logT n)
  (advice : NOut → F128) (Rest : NOut × T.gather.Out → O.Data → Prop)
  (z : NOut × T.gather.Out) (d : O.Data)

/-- **With no live record the true coverage contribution is zero**: the sum
$\sum_{i < \mathit{live}} \prod_u D_u(i)(r_3)$ is empty, so the honest prover sends the one
contribution $\mathrm{count}_M = 0$ that the pointer path reads. -/
theorem bridgeRecordView_trueCount_eq_zero (empty : view.live = 0) :
    (bridgeRecordView view certificate T advice).trueCount z d = 0 := by
  change (∑ i : Fin (2 ^ view.logRecords), if i.val < view.live then _ else 0) = 0
  simp only [empty, Nat.not_lt_zero, ite_false, Finset.sum_const_zero]

/-- **With no live record the advice selector is zero**: the coverage identity at every cycle,
$\sum_{i < \mathit{live}} P_i(t) + \mathrm{other}(t) = \mathrm{Advice}(t)$, has an empty sum and
no other family, so $\mathrm{Advice}(t) = 0$.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:19-36` -/
theorem adviceTable_eq_zero_of_live_eq_zero (empty : view.live = 0)
    (coverage : ∀ cycle, liveCountTable view d cycle + view.otherCountTable d cycle =
      view.adviceTable d cycle) (cycle : Fin (2 ^ view.logT)) :
    view.adviceTable d cycle = 0 := by
  rw [← coverage cycle]
  simp only [liveCountTable, empty, Nat.not_lt_zero, ite_false, Finset.sum_const_zero,
    BridgeView.otherCountTable, add_zero]

/-- **A reserved M table with no live record passes the pointer checks' input claims**: on a
true output of `router.cycles`, the carried claims, the pointer identities, a committed table with
every digit at zero (`OneHot 0`: no record is live) and the coverage identity at every cycle give
the input claims of `M.postCyclesMStage` on `M.bridgeRecordView`. This is
`M.bridgeRecordView_coveragePre` at live count zero; the coverage identity there reduces to
$\mathrm{Advice} \equiv 0$ (`M.adviceTable_eq_zero_of_live_eq_zero`). -/
theorem reservedEmpty_coveragePre (post : (rv64imRouterCyclesStage N S T).Post z d)
    (keep : (bridgeRecordView view certificate T advice).Keep Rest z d)
    (identities : PointerIdentities view certificate d) (empty : view.live = 0)
    (hot : view.pointer.OneHot 0 d) (zero : ∀ cycle, view.adviceTable d cycle = 0) :
    (bridgeRecordView view certificate T advice).CoveragePre Rest z d := by
  refine bridgeRecordView_coveragePre S view certificate T advice Rest z d post keep identities
    (by rw [empty]; exact hot) fun cycle => ?_
  rw [zero cycle]
  simp only [liveCountTable, empty, Nat.not_lt_zero, ite_false, Finset.sum_const_zero,
    BridgeView.otherCountTable, add_zero]

end M

end BinaryJoltQed.Piop.Stages
