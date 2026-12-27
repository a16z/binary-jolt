import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Bridge
import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Empty

/-!
# From `router.cycles` to the M checks for an empty M table

When the M table has no reserved ranks, the verifier reads no coverage contribution, takes
$\mathrm{count}_M = 0$ and checks $0 + \mathrm{Advice}(r_3) = 0$
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`,
lines 136-156, and `check_coverage`, lines 262-280). The column reads that the M gather member
of `router.cycles` sent still go to `reduce.cycles`.

`M.emptyCyclesView` reads the values of `M.EmptyView` from the output of
`M.rv64imRouterCyclesStage`: the gather member's sent column reads and the native cell
`Advice(r_3)`, with the gather member's honest column reads at $r_3$ as the true reads. On a true
output of `router.cycles`, the input claims of `M.emptyPostCyclesMStage` are the carried claims
and the coverage identity. On the bridge, with no live record, the coverage identity at every
cycle says that the advice selector is zero, so it holds at $r_3$.

## Scope

Zero live records and no reservation are different cases, and only the second is Rust's empty
path. Rust selects the coverage path by the presence of the placement pointer, not by the live
count (`crates/binary-jolt-verifier/src/statement/integer.rs:22-26`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:142` and `:269`), and every positive
reservation has a pointer. A `BridgeView` always has a positive reservation
(`BridgeView.reserved_pos`), so `M.emptyBridgeView_coveragePre`, whose premise is
`view.live = 0`, is about a reserved table with no live record: Rust runs the ordinary pointer
checks on such a table, which this file does not model. When coverage is absent altogether, Rust
skips the M preparation and its column claim and checks the advice coverage with
$\mathrm{count}_M = 0$ only (`crates/binary-jolt-verifier/src/verifier/lanes.rs:772-787`), so the
read-plan draw of `M.emptyPostCyclesMStage` is not part of that path either.

## Main definitions

* `M.emptyCyclesView`: the view of the empty-table checks on the output of `router.cycles`.
* `M.emptyBridgeView`: the same view with the bridge's advice selector at $r_3$ as the true
  $\mathrm{Advice}(r_3)$.

## Main statements

* `M.emptyCyclesView_coveragePre`: a true output of `router.cycles`, the carried claims and
  $\overline{\mathrm{Advice}}(r_3) = 0$ give the input claims of the empty-table checks.
* `M.emptyBridgeView_coveragePre`: on the bridge with no live record, the coverage identity at
  every cycle gives them.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open Integer.Bridge (BridgeView liveCountTable)

namespace M

variable {O : OracleBundle} {NIn NOut Γ : Type} {t n : ℕ}

/-- **The view of the empty-table checks on the output of `router.cycles`**: the column reads
are the gather member's sent reads, $\mathrm{Advice}(r_3)$ is the native cell `advice`, and the
true column reads are the gather member's honest reads at $r_3$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:772-778` -/
def emptyCyclesView (T : CycleSources O Γ t n) (advice : NOut → F128)
    (trueAdvice : NOut × T.gather.Out → O.Data → F128) :
    EmptyView O (NOut × T.gather.Out) T.readCount where
  reads z := z.2.words.2
  advice z := advice z.1
  trueReads z d := (T.gather.honestWords z.2.state z.2.r₃ d).2
  trueAdvice := trueAdvice

variable {N : Batch O NIn NOut} {ι : Type} (S : N.Side ι) (T : CycleSources O Γ t n)
  (advice : NOut → F128) (Rest : NOut × T.gather.Out → O.Data → Prop)
  (z : NOut × T.gather.Out) (d : O.Data)

/-- **A true output of `router.cycles` gives the input claims of the empty-table checks**: the
gather member's output claims make the column reads true, so with the carried claims and a zero
true $\mathrm{Advice}(r_3)$ the input claims of `M.emptyPostCyclesMStage` hold. -/
theorem emptyCyclesView_coveragePre (trueAdvice : NOut × T.gather.Out → O.Data → F128)
    (post : (rv64imRouterCyclesStage N S T).Post z d)
    (keep : (emptyCyclesView T advice trueAdvice).Keep Rest z d)
    (zero : trueAdvice z d = 0) :
    (emptyCyclesView T advice trueAdvice).CoveragePre Rest z d := by
  obtain ⟨⟨-, gather⟩, -⟩ := post
  exact ⟨keep, congrArg Prod.snd gather.2, (zero_add _).trans zero⟩

/-- **The view of the empty-table checks on the bridge**: the true $\mathrm{Advice}(r_3)$ is the
extension of the bridge's advice selector at $r_3$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` (lines 262-280) -/
def emptyBridgeView (view : BridgeView O) (T : CycleSources O Γ view.logT n)
    (advice : NOut → F128) : EmptyView O (NOut × T.gather.Out) T.readCount :=
  emptyCyclesView T advice fun z d => multilinearAt z.2.r₃ (view.adviceTable d)

/-- With no live record, the coverage identity at every cycle makes the advice selector zero. -/
private theorem adviceTable_eq_zero (view : BridgeView O) (empty : view.live = 0)
    (coverage : ∀ cycle, liveCountTable view d cycle + view.otherCountTable d cycle =
      view.adviceTable d cycle) (cycle : Fin (2 ^ view.logT)) :
    view.adviceTable d cycle = 0 := by
  rw [← coverage cycle]
  simp only [liveCountTable, empty, Nat.not_lt_zero, ite_false, Finset.sum_const_zero,
    BridgeView.otherCountTable, add_zero]

/-- **On the bridge, a true output of `router.cycles` for an M table with no live record gives the
input claims of the empty-table checks.** The premise `empty` says that the live opcode counts
sum to zero (`BridgeView.live_eq`); the reservation is still positive (`BridgeView.reserved_pos`),
so Rust takes the pointer path on this table, not the empty path (see the module's scope).
`coverage` is the advice coverage identity at every cycle, which the trace satisfies. -/
theorem emptyBridgeView_coveragePre (view : BridgeView O) (T : CycleSources O Γ view.logT n)
    (Rest : NOut × T.gather.Out → O.Data → Prop) (z : NOut × T.gather.Out)
    (post : (rv64imRouterCyclesStage N S T).Post z d)
    (keep : (emptyBridgeView view T advice).Keep Rest z d) (empty : view.live = 0)
    (coverage : ∀ cycle, liveCountTable view d cycle + view.otherCountTable d cycle =
      view.adviceTable d cycle) :
    (emptyBridgeView view T advice).CoveragePre Rest z d := by
  refine emptyCyclesView_coveragePre S T advice Rest z d _ post keep ?_
  have hzero : view.adviceTable d = 0 := funext (adviceTable_eq_zero d view empty coverage)
  simp only [hzero, multilinearAt, Pi.zero_apply, mul_zero, Finset.sum_const_zero]

end M

end BinaryJoltQed.Piop.Stages
