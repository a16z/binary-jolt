import BinaryJoltQed.Piop.Stages.Beside
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Concrete
import BinaryJoltQed.Piop.Stages.M.Bridge.Seam

/-!
# From prefix `router.slots` to `router.cycles` for RV64IM, and the bridge's cells

Prefix `router.slots` leaves the slot point `x`, the five sent folds, the coefficient `α` and the
residual; `router.cycles` reads `r₁` of `spartan.outer`, `x` and the folds for its native
routers, and the pending cycle claim $(r_{\mathrm{bit}}, \alpha, c)$ for its gather member
(`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`, lines
592-686, with `r_bit` the first six coordinates of `x`, line 617). This file

1. builds that input from the output of prefix `router.slots`
   (`SlotsPrefixOutput.rv64imCyclesInput`) and proves that the input claims of `router.cycles`
   are the output claims of M registration, then prefix `router.slots`, and the one-hot claim
   (`rv64imCyclesConcreteStage_pre_iff`). The gather's input claim is the output claim of the
   prefix on the residual through `M.rv64imSlotsGathers_post_iff`, with the gather weights of
   the registered claims (`RegisteredGathers.weights`) in both stages. The fold of the prefix's
   native data is the cube sum of the cycle router's member (`bridgeCycleFold`), so the claims
   of the prefix on the sent folds are the fold claims of `router.cycles`;
2. certifies registration, prefix `router.slots` and `router.cycles` in sequence under the
   one-hot claim, with no premise beyond the route algebra (`registerThenCycles_cert`), and gives
   its error as the sum of the three (`registerThenCycles_errBound`);
3. proves that the eight native cells the gather member reads are the RV64IM router cells at
   $r_3$ that `SourceId::native_value` reads
   (`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value`, lines
   296-346; the cells are the fields of `RouterCycleValues`,
   `crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues`, lines 13-42):
   `Rs1`, `Rs2`, `RdPre` and `Imm` are the Variant words $D_0, \dots, D_3$ at
   $x_{0:6} = r_{\mathrm{bit}}$, `RamPre` is the Memory cell `RamRead`, `Branch` and `SB` are the
   Branch cells, and `Advice` is the wire cell (`bridgeCell_eq_router`);
4. models `ReadPlan::new` as a list (`bridgeReadPlan`) and proves that read `i` of the gather
   member, indexed by `finSigmaFinEquiv`, is entry `i` of the plan (`bridgeReadPlan_get`).

## The side families

RV64IM has no side family beside the chunk mirrors (`rv64imMirrorSide`). The hosted members of
`router.cycles` are the flag and class port links, the joined gather and the occupied straddle
families
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::members`, lines
138-147); RV64IM has no port link and no straddle family, so the gather is the only hosted member.
The only claim at $r_3$ that `reduce.cycles` checks as a zero of the witness, not as an opening
of a router cell or column, is `ChunkMirror`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`, lines
203-210); `BytecodeReadCycle` (lines 190-199) and `BitsReduction` (line 219) reduce the sent
cells and column reads.

## Main definitions

* `M.bridgeCycleFold`, `M.bridgeSlotsNative`: the cycle routers' fold, as the prefix's fold.
* `SlotsPrefixOutput.rv64imCyclesInput`: the input of `router.cycles` from the prefix output.
* `M.registerThenCycles`: registration, prefix `router.slots`, then `router.cycles`.
* `M.bridgeReadPlan`: the read plan of a list of sources.

## Main statements

* `M.bridgeCycleSources_holds_iff`: the gather's input claim is the prefix output claim.
* `M.rv64imCyclesConcreteStage_pre_iff`: the input claims of `router.cycles` are the output
  claims of registration and prefix `router.slots`, and the one-hot claim.
* `M.registerThenCycles_cert`, `M.registerThenCycles_errBound`.
* `M.bridgeCell_eq_router`, `M.bridgeGatherNative_eq_router`: the gather's cells are the router
  cells.
* `M.bridgeReadPlan_get`: read `i` of the gather member is entry `i` of the read plan.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-- The word-bit point of a prefix output is the slice $x_{0:6}$ of its slot point. -/
theorem SlotsPrefixOutput.bitPoint_eq_slice {logT : ℕ} {Γ Extra : Type}
    (y : SlotsPrefixOutput logT Γ Extra) : y.bitPoint = slice y.x 0 6 := by
  funext i
  have h : 0 + i.val < 17 := by omega
  simp only [SlotsPrefixOutput.bitPoint, slice, EvalContext.coord, h, dite_true]
  exact congrArg y.x (Fin.ext (Nat.zero_add _).symm)

/-- **The input of `router.cycles` from the output of prefix `router.slots`**: the cycle point
`r₁` of `spartan.outer`, the slot point `x` and the sent folds for the native routers; the
registration's claims and the pending cycle claim (`M.rv64imPending`) for the gather member.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` (lines 592-686:
`self.slots.x` and `self.slots.claims.router_short`, lines 617 and 664) -/
def SlotsPrefixOutput.rv64imCyclesInput {logT n : ℕ} {Γ : Type}
    (y : SlotsPrefixOutput logT Γ Unit) : CycleRoutersInput logT × M.RouterCyclesInput Γ n :=
  (⟨y.input.r₁, y.x, y.folds.get⟩, ⟨y.input.gathers, M.rv64imPending y⟩)

/-- **The gather's input at $x_{0:6}$ is the prefix's pending claim**: the prefix already ends at
the word-bit point $x_{0:6}$ (`SlotsPrefixOutput.bitPoint_eq_slice`). -/
theorem SlotsPrefixOutput.rv64imCyclesInput_atBit {logT n : ℕ} {Γ : Type}
    (y : SlotsPrefixOutput logT Γ Unit) :
    (y.rv64imCyclesInput (n := n)).2.atBit (slice y.x 0 6) = (y.rv64imCyclesInput (n := n)).2 := by
  rw [← y.bitPoint_eq_slice]
  rfl

namespace M

open Integer (cubeWeight)
open Integer.Bridge (BridgeView atBitPoint prefixGatherSummand wordBits)

variable {O : OracleBundle} (view : BridgeView O)

/-! ## The gather's input claim -/

/-- The prefix gather polynomial of source `j` at the word-bit point is the cycle sum of the
gather member's term `j`. -/
theorem bridgeCycleSources_eval
    (y : RouterCyclesInput (RegisteredGathers view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data)
    (none : NoStraddleRecords view d) (j : Fin view.sourceCount) :
    MvPolynomial.eval y.pending.bitPoint
        (prefixGatherSummand view (y.registered.weights view) j d) =
      ∑ τ, cycleTable view.logT ((bridgeCycleSources view).weight y d j) τ *
        cycleTable view.logT (fun τ => (bridgeCycleSources view).sourceAt y
          (fun e => (bridgeCycleSources view).cell y d e τ)
          (fun i => (bridgeCycleSources view).read y d i τ) j) τ := by
  rw [bridgeCycleSources_source view y d none, prefixGatherSummand, map_sum]
  refine Finset.sum_congr rfl fun τ _ => ?_
  rw [map_mul, Integer.Bridge.eval_tableExtension, Integer.Bridge.eval_tableExtension]
  show _ = cycleTable view.logT (onCycles _) τ * _
  rw [cycleTable_onCycles]
  rfl

/-- **The gather's input claim is the prefix output claim**: the residual is the cycle sum of
the M terms exactly when it is $\sum_j \alpha_j G_j(r_{\mathrm{bit}})$ for the bridge's gather
polynomials, when the bridge decodes no straddle record. -/
theorem bridgeCycleSources_holds_iff
    (y : RouterCyclesInput (RegisteredGathers view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data)
    (none : NoStraddleRecords view d) :
    (bridgeCycleSources view).gather.Holds y d y.pending.residual ↔
      y.pending.residual = ∑ j, y.pending.alphas j * MvPolynomial.eval y.pending.bitPoint
        (prefixGatherSummand view (y.registered.weights view) j d) :=
  ((bridgeCycleSources view).holds_iff y d _).trans (Eq.congr_right
    (Finset.sum_congr rfl fun j _ => by rw [bridgeCycleSources_eval view y d none]))

/-! ## The native folds -/

/-- **The fold of router `ρ`** at the cycle point `r₁` and the slot point `x`: the cube sum
$\sum_j \mathrm{eq}(r_1, j)\,\mathrm{Source}_\rho(x, j) \prod_\ell \mathrm{Select}_{\rho,\ell}(x,
j)$ of the router's member in `router.cycles`. -/
def bridgeCycleFold (d : O.Data) (r₁ : Fin view.logT → F128) (x : Fin 17 → F128)
    (ρ : LaneRouter) : F128 :=
  ∑ j, (((bridgeCycleRouters view).factors d ⟨r₁, x, fun _ => 0⟩ ρ).map fun f => f j).prod

/-- **The native data of prefix `router.slots`** on a bridge view, with the cycle routers' fold
(`bridgeCycleFold`): the RV64IM lane routes at `ctx` and the true lane values `trueValues`. -/
abbrev bridgeSlotsNative (ctx : Routes.Context)
    (trueValues : O.Data → (Fin 6 → F128) → (Fin view.logT → F128) → SpartanOuterValues) :
    SlotsNative O view.logT :=
  rv64imSlotsNative ctx (bridgeCycleFold view) trueValues

/-- The fold claims of the cycle routers at the sent folds are the claim that the sent folds are
the folds. -/
theorem bridgeFoldsHold_iff (d : O.Data) (r₁ : Fin view.logT → F128) (x : Fin 17 → F128)
    (folds : RouterSlotsFolds) :
    (bridgeCycleRouters view).FoldsHold ⟨r₁, x, folds.get⟩ d ↔
      folds = RouterSlotsFolds.ofFn (bridgeCycleFold view d r₁ x) := by
  obtain ⟨v, s, m, c, b⟩ := folds
  simp only [RouterSlotsFolds.ofFn, RouterSlotsFolds.mk.injEq]
  constructor
  · intro h
    exact ⟨h .variant, h .shift, h .memory, h .compare, h .branch⟩
  · rintro ⟨hv, hs, hm, hc, hb⟩ ρ
    cases ρ
    exacts [hv, hs, hm, hc, hb]

/-! ## The sequence -/

variable (ctx : Routes.Context)
  (trueValues : O.Data → (Fin 6 → F128) → (Fin view.logT → F128) → SpartanOuterValues)

/-- **M registration, prefix `router.slots`, then `router.cycles`**, on a bridge view, with the
claim that every chunk of the committed witness is one-hot added to the input claims.
Registration reads the endpoint claims, each with its weight and value, and the outer claims; it
sends nothing, draws the membership point $\tau$ and the gather coefficients $c$, and checks
nothing. The prefix `router.slots` and `router.cycles` then run as
`eval_rv64imPrefixRouterSlots` and `eval_rv64imCycles` state: the cycle stage reads `r₁`, `x`,
the folds and the pending cycle claim of the prefix (`SlotsPrefixOutput.rv64imCyclesInput`).
Both later stages read the gather weights from the registered claims that registration passes
on (`RegisteredGathers.weights`), as Rust's gathers carry the weights of the registered claims
(`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs:69-90`, `combine_gathers`;
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:152-177`). -/
def registerThenCycles :=
  ((registerThenSlots view (bridgeSlotsNative view ctx trueValues)).seq
    (rv64imCyclesConcreteStage view) SlotsPrefixOutput.rv64imCyclesInput).assuming
    fun d => ChunksOneHot view.admitted.widths (fieldTable (view.trace d))

/-- **The input claims of `router.cycles` are the output claims of the prefix and the one-hot
claim**: the native fold claims are the prefix's claims on the sent folds; with no straddle
record, the gather's input claim is the prefix's output claim on the residual
(`M.rv64imSlotsGathers_post_iff`); the mirror side claim is that every chunk is one-hot. -/
theorem rv64imCyclesConcreteStage_pre_iff
    (y : SlotsPrefixOutput view.logT (RegisteredGathers view.logRecords view.sourceCount
      view.registration.endpointCount) Unit) (d : O.Data) (none : NoStraddleRecords view d) :
    (rv64imCyclesConcreteStage view).Pre y.rv64imCyclesInput d ↔
      (registerThenSlots view (bridgeSlotsNative view ctx trueValues)).Post y d ∧
        ChunksOneHot view.admitted.widths (fieldTable (view.trace d)) := by
  refine and_congr (and_congr (bridgeFoldsHold_iff view d _ _ _) ?_) ?_
  · show (bridgeCycleSources view).gather.Holds
        ((y.rv64imCyclesInput (n := view.sourceCount)).2.atBit (slice y.x 0 6)) d
        y.residual ↔ _
    rw [SlotsPrefixOutput.rv64imCyclesInput_atBit]
    exact (bridgeCycleSources_holds_iff view _ d none).trans
      (rv64imSlotsGathers_post_iff (bridgeGather view) (bridgeGather_le view) y d).symm
  · refine (forall_congr' fun i => ?_).trans (cycleMirrorCoeff_eq_zero_iff (view.trace d))
    exact (MvPolynomial.rename_injective _ (MemberWindow.last _ _).injective).eq_iff'
      (map_zero _)

/-- **M registration, prefix `router.slots` and `router.cycles` in sequence are certified** on a
bridge view under the one-hot claim, from the route algebra of the prefix's native data (the
premise of `registerThenSlots_cert`) and the absence of straddle records, which holds for a view
that an admitted instance without Zicclsm decodes (`M.noStraddleRecords_of_rv64im`). -/
theorem registerThenCycles_cert (h : (bridgeSlotsNative view ctx trueValues).Facts)
    (none : ∀ d, NoStraddleRecords view d) :
    (registerThenCycles view ctx trueValues).Cert :=
  (registerThenSlots_cert view _ h).seq_assuming (rv64imRouterCyclesConcrete_cert view)
    (fun y d post oneHot =>
      (rv64imCyclesConcreteStage_pre_iff view ctx trueValues y d (none d)).mpr ⟨post, oneHot⟩)
    fun y d => (rv64imCyclesConcreteStage_pre_iff view ctx trueValues y d (none d)).mp

/-- **The error of M registration, prefix `router.slots` and `router.cycles`** is the sum of the
three: $m/q + 1/q$ for registration, $36/q$ for the prefix and $(5t + 1)/q$ for `router.cycles`,
with $m$ the record variables and $t$ the cycle variables. -/
theorem registerThenCycles_errBound :
    (registerThenCycles view ctx trueValues).errBound =
      (view.logRecords : ℝ≥0∞) / Fintype.card F128 + (Fintype.card F128 : ℝ≥0∞)⁻¹ +
        (36 : ℝ≥0∞) / Fintype.card F128 +
          ((5 * view.logT + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  change (registerThenSlots view _).errBound + (rv64imCyclesConcreteStage view).errBound = _
  rw [registerThenSlots_errBound, rv64imRouterCyclesConcrete_errBound]

/-! ## The cells -/

/-- **Each native cell table of the bridge is its router cell's table**: at the word-bit point
$x_{0:6}$ and with no straddle record, the bridge's source of the cell is the RV64IM router table
of `e.routerCell` at `x`, on every cycle. -/
theorem bridgeCellTable_eq (d : O.Data) (x : Fin 17 → F128) (none : NoStraddleRecords view d)
    (e : BridgeGatherCell) :
    atBitPoint (slice x 0 6) (view.nativeSource e.source d) =
      (bridgeCycleRouters view).table d x e.routerCell := by
  rw [atBitPoint_nativeSource view d _ none, bridgeCycleRouters_table]

/-- **The gather's native cells are the router cells at $r_3$**: when the word-bit point of the
pending claim is $x_{0:6}$, the extension at any cycle point `r` of each native cell table of the
gather member is the RV64IM router's true cell `e.routerCell` at `(x, r)`, the value that
`SourceId::native_value` reads.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value` (lines 314-334) -/
theorem bridgeCell_eq_router
    (y : RouterCyclesInput (RegisteredGathers view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data) (x : Fin 17 → F128)
    (hx : y.pending.bitPoint = slice x 0 6) (r : Fin view.logT → F128) (e : BridgeGatherCell) :
    mleAt r (cycleTable view.logT ((bridgeCycleSources view).cell y d e)) =
      (bridgeCycleRouters view).honest d x r e.routerCell := by
  change mleAt r (cycleTable view.logT
    (onCycles (bridgeRouterCell view d y.pending.bitPoint e))) = _
  rw [cycleTable_onCycles, hx, ← bridgeCycleRouters_table]
  rfl

/-- **The true native values of the gather's terminal are the router cells**: on the input that
the prefix output gives (`SlotsPrefixOutput.rv64imCyclesInput`), the true native cells of the
gather member at `r` are the RV64IM router's true cells at `(x, r)`. -/
theorem bridgeGatherNative_eq_router
    (y : SlotsPrefixOutput view.logT (RegisteredGathers view.logRecords view.sourceCount
      view.registration.endpointCount) Unit) (d : O.Data) (r : Fin view.logT → F128) :
    (bridgeCycleSources view).gather.honestNative
        (y.rv64imCyclesInput (n := view.sourceCount)).2 r d =
      fun e => (bridgeCycleRouters view).honest d y.x r e.routerCell :=
  funext fun e => bridgeCell_eq_router view _ d y.x y.bitPoint_eq_slice r e

/-! ## The read plan -/

private theorem getElem?_append_length {α : Type} (l₁ l₂ : List α) (m : ℕ) :
    (l₁ ++ l₂)[l₁.length + m]? = l₂[m]? := by
  rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]

/-- Entry $\sum_{i<j} |L_i| + k$ of the concatenation of the lists $L_0, \dots, L_{n-1}$ is
entry `k` of $L_j$. -/
theorem getElem_flatten_ofFn {α : Type} {n : ℕ} (f : Fin n → List α) (j : Fin n)
    (k : Fin (f j).length) :
    (List.ofFn f).flatten[∑ i : Fin j, (f (Fin.castLE j.2.le i)).length + k]? =
      some (f j)[k] := by
  induction n with
  | zero => exact j.elim0
  | succ n ih =>
    rw [List.ofFn_succ, List.flatten_cons]
    obtain ⟨j, hj⟩ := j
    cases j with
    | zero =>
      rw [Fin.sum_univ_zero, zero_add]
      exact (List.getElem?_append_left (k.isLt : (k : ℕ) < (f 0).length)).trans
        (List.getElem?_eq_getElem k.isLt)
    | succ j =>
      rw [Fin.sum_univ_succ, add_assoc]
      exact (getElem?_append_length _ _ _).trans
        (ih (fun i => f i.succ) ⟨j, Nat.lt_of_succ_lt_succ hj⟩ k)

/-- **The read plan of a list of sources**: the reads of each source in `SourceId::reads` order,
the sources in list order.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` (lines 89-102) -/
def bridgeReadPlan (sources : List Integer.Bridge.SourceId) : List Integer.Bridge.BridgeRead :=
  (sources.map Integer.Bridge.SourceId.reads).flatten

/-- **Read `i` of the gather member is entry `i` of the read plan** of the registered sources in
registration order (`BridgeView.composition`): the index `finSigmaFinEquiv ⟨j, k⟩` that
`M.bridgeCycleSources` gives read `k` of source `j` is its place in `ReadPlan::new`. -/
theorem bridgeReadPlan_get (i : Fin (∑ j, (view.registration.source j).reads.length)) :
    (bridgeReadPlan view.composition)[(i : ℕ)]? =
      some (localRead (view.registration.source ((gatherReadIndex view).symm i).1)
        ((gatherReadIndex view).symm i).2) := by
  obtain ⟨σ, rfl⟩ := (gatherReadIndex view).surjective i
  rw [Equiv.symm_apply_apply, bridgeReadPlan, BridgeView.composition, List.map_ofFn,
    finSigmaFinEquiv_apply]
  refine (getElem_flatten_ofFn (fun j => (view.registration.source j).reads) σ.1 σ.2).trans ?_
  exact congrArg some (List.getD_eq_getElem _ _ σ.2.isLt).symm

end M

end BinaryJoltQed.Piop.Stages
