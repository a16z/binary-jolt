import BinaryJoltQed.Piop.Integer.Bridge.Defs.Coverage
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Position
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Routers
import BinaryJoltQed.Piop.Stages.M.Bridge.CyclesCert

/-!
# `router.cycles` for RV64IM at its native batch and the bridge's sources

`M.rv64imRouterCyclesStage` takes the native batch, its side family and the M sources as
parameters. Here they are the RV64IM routers with the $\mathrm{Advice}(r_3)$ cell
(`rv64imCycleBatch`), the mirrors (`rv64imMirrorSide`), and the sources of a bridge view
(`bridgeCycleSources`): the pushed weight of each registered source at the word-bit point, the eight
native cells `Rs1, Rs2, RdPre, Imm, Advice, RamPre, Branch, SB` and the column reads of the read
plan, with the affine form of `SourceId::native_value`. The stage is certified with no premise, at
error $(5t + 1)/|F|$.

The affine form gives, at every cycle, the bridge's source at the word-bit point
(`bridgeCycleSources_source`), so the output claim of prefix `router.slots` on the residual,
$c = \sum_j \alpha_j G_j(r_{\mathrm{bit}})$ for the bridge's gather polynomials $G_j$, is the
input claim of the gather member (`bridgeCycleSources_holds`).

## Main definitions

* `BridgeGatherCell`: the native cells that the sources read.
* `BridgeGatherCell.routerCell`, `M.bridgeRouterCell`: the router cell of each native cell, and
  its table at the word-bit point.
* `M.NoStraddleRecords`: the bridge decodes no straddle record.
* `M.bridgeCycleSources`: the sources of a bridge view.
* `M.rv64imCyclesGroup`, `M.rv64imCyclesBatch`: the gather member and the merged batch.
* `M.rv64imCyclesSide`: the mirrors, with the check that the routers and the gather read one
  cycle point $r_3$.
* `M.rv64imCyclesConcreteStage`: the stage at the RV64IM batch and the bridge's sources.

## Main statements

* `M.atBitPoint_nativeSource`: with no straddle record, the bridge's cells are the router cells.
* `M.bridgeCycleSources_readsNative`: the gather reads the true cells from the routers.
* `M.bridgeCycleSources_source`: with no straddle record, the affine form is the bridge's source
  on the cycles.
* `M.bridgeCycleSources_holds`: the prefix output claim gives the gather's input claim.
* `M.rv64imCyclesConcreteStage_pointsAgree`: the routers' cycle point is the gather's.
* `M.rv64imCyclesConcreteStage_post_routed`: the output claims give those of
  `M.rv64imRouterCyclesStage`.
* `M.eval_rv64imCycles`: the verifier's checks, the round checks and the terminal formula.
* `M.rv64imRouterCyclesConcrete_cert`, `M.rv64imRouterCyclesConcrete_errBound`.

## Implementation notes

Read `i` of the plan is read `k` of source `j` for `finSigmaFinEquiv ⟨j, k⟩ = i`, the order of
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::new` (lines 89-102): the reads
of each source in registration order, each source's reads in `SourceId::reads` order (lines
37-77); `M.bridgeReadPlan_get` in `Cycles/Link.lean` proves it. The cells are the router tables
at the word-bit point (`M.bridgeRouterCell`); with no straddle record they are the bridge's native
tables (`BridgeView.nativeSource`) there (`M.atBitPoint_nativeSource`).

## References

* `crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value`
  (lines 296-346): the value of each source from the native cells and the column reads.
* `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::Read` (lines 28-35).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-- **The native cells that the M sources read** at $(r_{\mathrm{bit}}, r_3)$: the `router.cycles`
outputs that `SourceId::native_value` returns or adds a read to.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value` (lines 314-334) -/
inductive BridgeGatherCell where
  | rs1 | rs2 | rdPre | imm | advice | ramPre | branch | shouldBranch
  deriving DecidableEq

instance : Fintype BridgeGatherCell where
  elems := {.rs1, .rs2, .rdPre, .imm, .advice, .ramPre, .branch, .shouldBranch}
  complete x := by cases x <;> simp

/-- The source that each cell opens. -/
def BridgeGatherCell.source : BridgeGatherCell → Integer.Bridge.SourceId
  | .rs1 => .rs1
  | .rs2 => .rs2
  | .rdPre => .rdPre
  | .imm => .imm
  | .advice => .advice
  | .ramPre => .ramPre
  | .branch => .branch
  | .shouldBranch => .shouldBranch

namespace M

open Integer (cubeWeight)
open Integer.Bridge (BridgeView SourceId BridgeRead CoverageOutput gatherWeight atBitPoint
  pushedWeightTable prefixGatherSummand wordBits binaryPosition_eq oneHotPosition_eq)

/-! ## The sources -/

/-- The native cell of each source: itself for a source that `router.cycles` outputs, `RdPre`
for `RdOut` and `RamPre` for `RamPost`, none for a source read from columns only.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value` (lines 336-343) -/
def gatherCellOf : SourceId → Option BridgeGatherCell
  | .rs1 => some .rs1
  | .rs2 => some .rs2
  | .rdPre => some .rdPre
  | .imm => some .imm
  | .advice => some .advice
  | .ramPre => some .ramPre
  | .branch => some .branch
  | .shouldBranch => some .shouldBranch
  | .rdOut => some .rdPre
  | .ramPost => some .ramPre
  | .jalrLowBit | .keysDiffer | .position _ | .positionOneHot _ => none

/-- **The weight of read `k` of a source** at the word-bit point `p`: one for the `Inc` read
and the flag columns; for a binary position digit, $\sum_{b<3} [\text{bit } b \text{ of } k+1]
\,\mathrm{eq}(p, b)$; for a one-hot digit, $\mathrm{eq}(p, k+1) + \mathrm{eq}(p, 0)$.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::native_value` (lines 336-345) -/
def gatherReadWeight (p : Fin wordBits → F128) : SourceId → ℕ → F128
  | .rdOut, k | .ramPost, k | .jalrLowBit, k | .keysDiffer, k => if k = 0 then 1 else 0
  | .position _, k => ∑ bit : Fin 3, if (k + 1).testBit bit then cubeWeight p bit else 0
  | .positionOneHot _, k => cubeWeight p (k + 1) + cubeWeight p 0
  | _, _ => 0

/-- The constant term of a source: $\mathrm{eq}(p, 0)$ for a one-hot digit, zero otherwise. -/
def gatherOffset (p : Fin wordBits → F128) : SourceId → F128
  | .positionOneHot _ => cubeWeight p 0
  | _ => 0

variable {O : OracleBundle} (view : BridgeView O)

/-- **The table of a column read** on the cycles at the word-bit point `p`: the `Inc` word
$\sum_{y<64} \mathrm{eq}(p, y)\,\mathrm{Bits}[y]$ or one column $\mathrm{Bits}[c]$.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::Read` (lines 28-35) -/
def gatherReadTable (d : O.Data) (p : Fin wordBits → F128) :
    BridgeRead → Fin (2 ^ view.logT) → F128
  | .increment, τ => ∑ c : Fin (2 ^ wordBits),
      cubeWeight p c * Tables.column (fieldTable (view.trace d)) τ c
  | .column c, τ => Tables.column (fieldTable (view.trace d)) τ c

/-- Read `k` of source `s`, in `SourceId::reads` order. -/
abbrev localRead (s : SourceId) (k : ℕ) : BridgeRead := s.reads.getD k .increment

/-- The plan index of read `k` of source `j`, in registration order. -/
abbrev gatherReadIndex :
    (Σ j : Fin view.sourceCount, Fin (view.registration.source j).reads.length) ≃
      Fin (∑ j, (view.registration.source j).reads.length) :=
  finSigmaFinEquiv

/-- A table on the cycles as a function on the naturals, zero past the last cycle. -/
def onCycles {t : ℕ} (f : Fin (2 ^ t) → F128) : ℕ → F128 :=
  fun τ => if h : τ < 2 ^ t then f ⟨τ, h⟩ else 0

theorem cycleTable_onCycles {t : ℕ} (f : Fin (2 ^ t) → F128) : cycleTable t (onCycles f) = f :=
  funext fun j => by simp only [cycleTable, onCycles, j.isLt, dite_true]

/-- **The RV64IM router cell of each native cell of the bridge**: `Rs1`, `Rs2`, `RdPre` and
`Imm` are the Variant words $D_0, \dots, D_3$, `RamPre` the Memory cell `RamRead`, `Branch` and
`SB` the Branch cells, `Advice` the wire cell.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:387-410` (the cells of
`RouterCycleValues`) -/
def _root_.BinaryJoltQed.Piop.Stages.BridgeGatherCell.routerCell :
    BridgeGatherCell → rv64imCycleConfig.Cell ⊕ Unit
  | .rs1 => .inl (.inl (.word 0))
  | .rs2 => .inl (.inl (.word 1))
  | .rdPre => .inl (.inl (.word 2))
  | .imm => .inl (.inl (.word 3))
  | .advice => .inr ()
  | .ramPre => .inl (.inl .ramRead)
  | .branch => .inl (.inl .branch)
  | .shouldBranch => .inl (.inl .shouldBranch)

/-- The RV64IM cycle routers on the bridge's trace and configured rows. -/
abbrev bridgeCycleRouters : CycleRouters O view.logT :=
  rv64imCycleRouters view.admitted view.bytecode view.trace

/-- **The router table of each native cell at the word-bit point** `p`: the RV64IM cell table
`e.routerCell`, which reads the slot point only through its first six coordinates
(`bridgeCycleRouters_table`). -/
def bridgeRouterCell (d : O.Data) (p : Fin wordBits → F128) :
    BridgeGatherCell → Fin (2 ^ view.logT) → F128
  | .rs1 => fun j => mleAt p fun a => Tables.variantWord view.admitted.widths
      (fieldTable (view.trace d)) view.bytecode.pub 0 a j
  | .rs2 => fun j => mleAt p fun a => Tables.variantWord view.admitted.widths
      (fieldTable (view.trace d)) view.bytecode.pub 1 a j
  | .rdPre => fun j => mleAt p fun a => Tables.variantWord view.admitted.widths
      (fieldTable (view.trace d)) view.bytecode.pub 2 a j
  | .imm => fun j => mleAt p fun a => Tables.variantWord view.admitted.widths
      (fieldTable (view.trace d)) view.bytecode.pub 3 a j
  | .advice => rv64imAdviceTable view.admitted view.bytecode (view.trace d)
  | .ramPre => fun j => mleAt p fun a => Tables.ramRead view.admitted.widths
      (fieldTable (view.trace d)) view.bytecode.pub a j
  | .branch => Tables.branch view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub
  | .shouldBranch => Tables.sbTable (fieldTable (view.trace d))

/-- **The router table of a native cell at the slot point `x`** is its table at the word-bit
point $x_{0:6}$. -/
theorem bridgeCycleRouters_table (d : O.Data) (x : Fin 17 → F128) (e : BridgeGatherCell) :
    (bridgeCycleRouters view).table d x e.routerCell = bridgeRouterCell view d (slice x 0 6) e := by
  cases e <;> rfl

/-- **The bridge decodes no straddle record** from the committed data `d`. It holds for RV64IM,
whose `router.cycles` has no straddle family
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::members`, lines
138-147) and no native increment cell (`CyclesShape::native_reads`, lines 166-172, where the
increment is present only with Zicclsm): `M.noStraddleRecords_of_rv64im` proves it for a view
that an admitted instance without Zicclsm decodes. With a straddle record the bridge's `RamPre`
adds the record increments to the native read, which the RV64IM `RamRead` cell does not. -/
def NoStraddleRecords (d : O.Data) : Prop :=
  view.straddles d = []

/-- A table read at the word-bit point is its extension in the word bits. -/
private theorem atBitPoint_mleAt {t : ℕ} (p : Fin wordBits → F128)
    (T : Fin (2 ^ wordBits) → Fin (2 ^ t) → F128) (τ : Fin (2 ^ t)) :
    atBitPoint p T τ = mleAt p (fun a => T a τ) := by
  simp only [atBitPoint, mleAt, Integer.Bridge.eq_bits_cubeWeight]

private theorem atBitPoint_const {t : ℕ} (p : Fin wordBits → F128) (g : Fin (2 ^ t) → F128)
    (τ : Fin (2 ^ t)) : atBitPoint p (fun _ => g) τ = g τ := by
  rw [atBitPoint, ← Finset.sum_mul, Integer.Bridge.sum_cubeWeight, one_mul]

/-- With no straddle record, the RAM read word is the native one. -/
private theorem ramRead_nil {T : ℕ} (widths : Layout.ChunkWidths)
    (bits : Fin T → Fin 256 → F128)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)) :
    Constraints.Run.ramRead widths bits [] pub = Tables.ramRead widths bits pub := by
  funext i j
  simp [Constraints.Run.ramRead, Constraints.Run.ramVal, Constraints.Run.recordIncrement,
    Rv64i.StraddleRecord.recordsAt, Tables.ramRead]

/-- **Each native cell table of the bridge is its router table**: with no straddle record, the
bridge's source of the cell read at the word-bit point `p` is `bridgeRouterCell` at `p`, on every
cycle. -/
theorem atBitPoint_nativeSource (d : O.Data) (p : Fin wordBits → F128)
    (none : NoStraddleRecords view d) (e : BridgeGatherCell) :
    atBitPoint p (view.nativeSource e.source d) = bridgeRouterCell view d p e := by
  funext τ
  cases e with
  | rs1 | rs2 | rdPre | imm => exact atBitPoint_mleAt _ _ τ
  | advice | branch | shouldBranch => exact atBitPoint_const _ _ τ
  | ramPre =>
    show atBitPoint _ (fun bit cycle => Constraints.Run.ramRead view.admitted.widths
      (fieldTable (view.trace d)) (view.straddles d) view.bytecode.pub bit cycle) τ = _
    rw [none, ramRead_nil]
    exact atBitPoint_mleAt _ _ τ

/-- **The M sources of a bridge view**: the pushed weight of each source's gather weight, the
native cells and the column reads at the word-bit point of the pending claim, and the affine
form of `SourceId::native_value`.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs` (lines 147-177) -/
def bridgeCycleSources :
    CycleSources O (CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
      view.logT view.sourceCount where
  Cell := BridgeGatherCell
  readCount := ∑ j, (view.registration.source j).reads.length
  weight y d j := onCycles (atBitPoint y.pending.bitPoint (pushedWeightTable view
    (gatherWeight view.registration view.live y.registered.membershipPoint
      y.registered.coefficients j) d))
  cell y d e := onCycles (bridgeRouterCell view d y.pending.bitPoint e)
  read y d i := onCycles (gatherReadTable view d y.pending.bitPoint
    (localRead (view.registration.source ((gatherReadIndex view).symm i).1)
      ((gatherReadIndex view).symm i).2))
  offset y j := gatherOffset y.pending.bitPoint (view.registration.source j)
  cellCoeff _ j e := if gatherCellOf (view.registration.source j) = some e then 1 else 0
  readCoeff y j i := if ((gatherReadIndex view).symm i).1 = j then
    gatherReadWeight y.pending.bitPoint (view.registration.source j)
      ((gatherReadIndex view).symm i).2 else 0

/-! ## The sources on the cycles -/

private theorem cell_sum (o : Option BridgeGatherCell) (f : BridgeGatherCell → F128) :
    ∑ e, (if o = some e then (1 : F128) else 0) * f e = o.elim 0 f := by
  cases o <;> simp

/-- **The affine form of a source is the bridge's source** at the word-bit point `p`, at every
cycle: the constant, the native cell and the weighted column reads add up to
$\sum_b \mathrm{eq}(p, b)\,S(b, \tau)$. -/
theorem gatherSource_eq (d : O.Data) (p : Fin wordBits → F128) (s : SourceId)
    (τ : Fin (2 ^ view.logT)) :
    gatherOffset p s + ∑ e, (if gatherCellOf s = some e then (1 : F128) else 0) *
        atBitPoint p (view.nativeSource e.source d) τ +
      ∑ k : Fin s.reads.length, gatherReadWeight p s k *
        gatherReadTable view d p (localRead s k) τ =
      atBitPoint p (view.nativeSource s d) τ := by
  rw [cell_sum, Fin.sum_univ_eq_sum_range (fun k => gatherReadWeight p s k *
    gatherReadTable view d p (localRead s k) τ) s.reads.length]
  have hConst (g : Fin (2 ^ view.logT) → F128) : atBitPoint p (fun _ => g) τ = g τ := by
    rw [atBitPoint, ← Finset.sum_mul, Integer.Bridge.sum_cubeWeight, one_mul]
  cases s with
  | rs1 | rs2 | rdPre | branch | shouldBranch | advice | imm | ramPre =>
    simp [gatherOffset, gatherCellOf, BridgeGatherCell.source, SourceId.reads]
  | rdOut | ramPost =>
    simp [gatherOffset, gatherCellOf, BridgeGatherCell.source, SourceId.reads, gatherReadWeight,
      localRead, gatherReadTable, atBitPoint, BridgeView.nativeSource, mul_add,
      Finset.sum_add_distrib, Tables.incTable, Layout.incColumn]
  | jalrLowBit =>
    simp [gatherOffset, gatherCellOf, SourceId.reads, gatherReadWeight, localRead,
      gatherReadTable]
    exact (hConst fun c => Tables.column (fieldTable (view.trace d)) c
      Layout.jalrLowBitColumn).symm
  | keysDiffer =>
    simp [gatherOffset, gatherCellOf, SourceId.reads, gatherReadWeight, localRead,
      gatherReadTable]
    exact (hConst fun c => Tables.column (fieldTable (view.trace d)) c
      Layout.keysDifferColumn).symm
  | position chunk =>
    have hRead (e : Fin 7) : gatherReadTable view d p (localRead (.position chunk) e) τ =
        Tables.column (fieldTable (view.trace d)) τ (Layout.posColumn chunk e) := by
      simp [localRead, SourceId.reads, gatherReadTable]
    have hLen : (SourceId.position chunk).reads.length = 7 := by simp [SourceId.reads]
    rw [hLen, ← Fin.sum_univ_eq_sum_range (fun k => gatherReadWeight p (.position chunk) k *
      gatherReadTable view d p (localRead (.position chunk) k) τ) 7]
    simp only [hRead, gatherOffset, gatherCellOf, Option.elim, add_zero, gatherReadWeight]
    rw [show atBitPoint p (view.nativeSource (.position chunk) d) τ = _ from
      binaryPosition_eq (fieldTable (view.trace d)) chunk τ p, zero_add]
    exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  | positionOneHot chunk =>
    have hRead (e : Fin 7) : gatherReadTable view d p (localRead (.positionOneHot chunk) e) τ =
        Tables.column (fieldTable (view.trace d)) τ (Layout.posColumn chunk e) := by
      simp [localRead, SourceId.reads, gatherReadTable]
    have hLen : (SourceId.positionOneHot chunk).reads.length = 7 := by simp [SourceId.reads]
    rw [hLen, ← Fin.sum_univ_eq_sum_range (fun k => gatherReadWeight p (.positionOneHot chunk) k *
      gatherReadTable view d p (localRead (.positionOneHot chunk) k) τ) 7]
    simp only [hRead, gatherOffset, gatherCellOf, Option.elim, add_zero, gatherReadWeight]
    rw [show atBitPoint p (view.nativeSource (.positionOneHot chunk) d) τ = _ from
      oneHotPosition_eq (fieldTable (view.trace d)) chunk τ p]
    exact congrArg (cubeWeight p 0 + ·) (Finset.sum_congr rfl fun _ _ => mul_comm _ _)

/-- The reads of the plan with the coefficients of source `j` are the reads of `j`. -/
private theorem plan_sum (j : Fin view.sourceCount) (w : ℕ → F128) (R : BridgeRead → F128) :
    ∑ i, (if ((gatherReadIndex view).symm i).1 = j then w ((gatherReadIndex view).symm i).2
        else 0) * R (localRead (view.registration.source ((gatherReadIndex view).symm i).1)
          ((gatherReadIndex view).symm i).2) =
      ∑ k : Fin (view.registration.source j).reads.length,
        w k * R (localRead (view.registration.source j) k) := by
  refine ((gatherReadIndex view).symm.sum_comp fun σ => (if σ.1 = j then w σ.2 else 0) *
    R (localRead (view.registration.source σ.1) σ.2)).trans ?_
  rw [Fintype.sum_sigma, Finset.sum_eq_single j]
  · simp only [ite_true]
  · intro j' _ hj
    exact Finset.sum_eq_zero fun k _ => by simp [hj]
  · intro h
    exact absurd (Finset.mem_univ j) h

/-- **The sources of a bridge view on the cycles are the bridge's sources** at the word-bit
point, when the bridge decodes no straddle record: the affine form `sourceAt`, on the router
cells and the reads at each cycle, is
$\tau \mapsto \sum_b \mathrm{eq}(r_{\mathrm{bit}}, b)\,S_j(b, \tau)$. -/
theorem bridgeCycleSources_source
    (y : RouterCyclesInput (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data)
    (none : NoStraddleRecords view d) (j : Fin view.sourceCount) :
    cycleTable view.logT (fun τ => (bridgeCycleSources view).sourceAt y
        (fun e => (bridgeCycleSources view).cell y d e τ)
        (fun i => (bridgeCycleSources view).read y d i τ) j) =
      atBitPoint y.pending.bitPoint (view.sourceTable j d) := by
  funext τ
  have hτ : (τ : ℕ) < 2 ^ view.logT := τ.isLt
  have hcell (e : BridgeGatherCell) : bridgeRouterCell view d y.pending.bitPoint e =
      atBitPoint y.pending.bitPoint (view.nativeSource e.source d) :=
    (atBitPoint_nativeSource view d _ none e).symm
  rw [BridgeView.sourceTable,
    ← gatherSource_eq view d y.pending.bitPoint (view.registration.source j) τ]
  simp only [cycleTable, CycleSources.sourceAt, bridgeCycleSources, onCycles, hτ, dite_true,
    Fin.eta, hcell]
  exact congrArg (_ + ·)
    (plan_sum view j _ fun q => gatherReadTable view d y.pending.bitPoint q τ)

/-- **The prefix output claim gives the gather's input claim**: when the residual of the
pending claim is $\sum_j \alpha_j G_j(r_{\mathrm{bit}})$ for the bridge's gather polynomials
$G_j$ at the registered gather weights (`M.rv64imSlotsGathers_post_iff`) and the bridge
decodes no straddle record, the residual is the cycle sum of the M terms. -/
theorem bridgeCycleSources_holds
    (y : RouterCyclesInput (CoverageOutput view.logRecords view.sourceCount
      view.registration.endpointCount) view.sourceCount) (d : O.Data)
    (none : NoStraddleRecords view d)
    (post : y.pending.residual = ∑ j, y.pending.alphas j * MvPolynomial.eval y.pending.bitPoint
      (prefixGatherSummand view (gatherWeight view.registration view.live
        y.registered.membershipPoint y.registered.coefficients) j d)) :
    (bridgeCycleSources view).gather.Holds y d y.pending.residual := by
  refine (bridgeCycleSources view).holds_of_slots _ (fun j => ?_) post
  rw [bridgeCycleSources_source view y d none, prefixGatherSummand, map_sum]
  refine Finset.sum_congr rfl fun τ _ => ?_
  rw [map_mul, Integer.Bridge.eval_tableExtension, Integer.Bridge.eval_tableExtension]
  show _ = cycleTable view.logT (onCycles _) τ * _
  rw [cycleTable_onCycles]
  rfl

/-! ## The stage -/

/-- **The gather member of `router.cycles` for RV64IM** on the bridge's sources, hosted on the
RV64IM routers: its terminal reads cell `e` from the routers' sent cell `e.routerCell`
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:152-177`), and its word-bit point is
$x_{0:6}$ of the native slot point (`crates/binary-jolt-verifier/src/verifier/lanes.rs:617`). -/
abbrev rv64imCyclesGroup :=
  (bridgeCycleSources view).gather.groupOn (rv64imCycleBatch view.admitted view.bytecode view.trace)
    (fun v e => v (BridgeGatherCell.routerCell e)) (cyclesGatherInput fun c => slice c.x 0 6)
    fun y => y.pending.residual

/-- **The merged batch of `router.cycles` for RV64IM**: the five routers with the
$\mathrm{Advice}(r_3)$ cell and the gather member, over the $t$ cycle rounds. -/
abbrev rv64imCyclesBatch :=
  hostExtendOn (rv64imCycleBatch view.admitted view.bytecode view.trace) (rv64imCyclesGroup view)

/-- **The side family of `router.cycles` for RV64IM**: the mirrors, with the check that the
routers' cycle point $r_3$ is the gather's. Both are the last $t$ coordinates of the one batch
point, so every output passes it. Rust checks it after the batch: it rejects a proof whose
gather endpoint point is not the native branch's point
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`). -/
abbrev rv64imCyclesSide :=
  (hostExtendOnSide (G := rv64imCyclesGroup view)
      (rv64imMirrorSide view.admitted view.bytecode view.trace)).withCheck
    (fun z => z.1.r₃ = z.2.r₃) fun _ _ _ _ _ => rfl

/-- **`router.cycles` for RV64IM at its native batch and the bridge's sources**: the merged
batch `rv64imCyclesBatch` with the side family `rv64imCyclesSide`. Its input claims are the
routers' fold claims, the mirrors' one-hot claim and the gather's residual claim. Its output
claims are the routers' cells at $r_3$, the gather's weights and column reads at $r_3$, the
mirrors at $r_3$, and that the routers and the gather read the same $r_3$. Without the last
claim it is `rv64imRouterCyclesStage` at these parameters
(`rv64imCyclesConcreteStage_post_routed`). The verifier's checks are `eval_rv64imCycles`. -/
abbrev rv64imCyclesConcreteStage :=
  (rv64imCyclesBatch view).stageWithSide (rv64imCyclesSide view)

/-- **The output claims of `router.cycles` for RV64IM give those of the generic stage**: drop the
check that the two cycle points agree. -/
theorem rv64imCyclesConcreteStage_post_routed {z : _} {d : O.Data}
    (post : (rv64imCyclesConcreteStage view).Post z d) :
    (rv64imRouterCyclesStage (rv64imCycleBatch view.admitted view.bytecode view.trace)
      (rv64imMirrorSide view.admitted view.bytecode view.trace) (bridgeCycleSources view)
      (fun v e => v (BridgeGatherCell.routerCell e)) fun c => slice c.x 0 6).Post z d :=
  ⟨post.1, post.2.1⟩

/-- **The routers and the gather read one cycle point**: on the output claims of `router.cycles`
for RV64IM, the routers' cycle point $r_3$ is the gather's. -/
theorem rv64imCyclesConcreteStage_pointsAgree {z : _} {d : O.Data}
    (post : (rv64imCyclesConcreteStage view).Post z d) : z.1.r₃ = z.2.r₃ :=
  post.2.2

/-- **The gather reads the true cells from the routers' sent values**: at the routers' honest
cells, and at sent cells whose native output claim is true, cell `e.routerCell` at the slot point
`x` and the cycle point $r_3$ is the gather's true cell `e` at the word-bit point $x_{0:6}$,
since the router table reads `x` only through $x_{0:6}$ (`bridgeCycleRouters_table`). -/
theorem bridgeCycleSources_readsNative :
    (bridgeCycleSources view).gather.ReadsNative
      (rv64imCycleBatch view.admitted view.bytecode view.trace)
      (fun v e => v (BridgeGatherCell.routerCell e))
      (cyclesGatherInput fun c => slice c.x 0 6) where
  honest x d r _ := funext fun e => by
    change mleAt _ ((bridgeCycleRouters view).table d x.1.x e.routerCell) =
      mleAt _ (cycleTable view.logT (onCycles _))
    rw [cycleTable_onCycles]
    exact congrArg (mleAt _) (bridgeCycleRouters_table view d x.1.x e)
  post x d r β s₀ residual post := funext fun e => by
    change s₀ = _ at post
    rw [post]
    change mleAt _ ((bridgeCycleRouters view).table d x.1.x e.routerCell) =
      mleAt _ (cycleTable view.logT (onCycles _))
    rw [cycleTable_onCycles]
    exact congrArg (mleAt _) (bridgeCycleRouters_table view d x.1.x e)

/-- **`router.cycles` for RV64IM is certified** at its native batch and the bridge's sources,
with no premise. -/
theorem rv64imRouterCyclesConcrete_cert : (rv64imCyclesConcreteStage view).Cert :=
  Batch.stageWithSide_cert (hostExtendOn_memberFacts (rv64imCycleBatch_memberFacts _ _ _)
    ((bridgeCycleSources view).gather.groupOn_memberFacts (bridgeCycleSources_readsNative view) _)
    (.inr rfl)) _

/-- **The checks of `router.cycles` for RV64IM.** With `β` the coefficients of the five routers
and the gather member, $g_i$, $r_i$ the $t$ rounds decoded from the combined claim
$\sum_\rho \beta_\rho\,\mathrm{fold}_\rho + \beta_M c$, $r_3$ the cycle point, $v$ the routers'
sent cells, $W_j$ the sent weights and $u$ the sent column reads, the verifier checks the rounds
and then
$$g_{t-1}(r_{t-1}) = \sum_\rho \beta_\rho\,\mathrm{eq}(r_1, r_3)\,\mathrm{src}_\rho(x, v)
  \prod_\ell v(\mathrm{Sel}_{\rho,\ell})
  + \beta_M \sum_j W_j\,\alpha_j\,S_j(v, u),$$
the router terms (`CycleRouters.term`) and the gather's, where $S_j$ is source `j` at the
word-bit point $x_{0:6}$, read from the routers' cells (`CycleSources.sourceAt`). Its output
claims are the routers' cells and the gather's weights and reads, both at the one point $r_3$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` (lines 592-686)
and `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:152-177` -/
theorem eval_rv64imCycles (x : CycleRoutersInput view.admitted.logT ×
      RouterCyclesInput (CoverageOutput view.logRecords view.sourceCount
        view.registration.endpointCount) view.sourceCount)
    (d : O.Data) (β : (rv64imCyclesBatch view).Member → F128)
    (rounds : OracleTranscript (rv64imCyclesBatch view).roundsSpec)
    (sent : (rv64imCyclesBatch view).SentOut) :
    ((rv64imCyclesConcreteStage view).script x).eval d
        ((rv64imCyclesBatch view).transcript β rounds sent) =
      let claim := (rv64imCyclesBatch view).combinedClaim x β
      let tr := (rv64imCyclesBatch view).decode claim rounds
      let r₃ := (rv64imCyclesGroup view).nativePoint ((rv64imCyclesBatch view).point tr)
      let y := cyclesGatherInput (fun c => slice c.x 0 6) x
      ((rv64imCyclesBatch view).roundChecks claim tr ++
          [⟨"terminal", decide ((rv64imCyclesBatch view).finalValue claim tr =
            ∑ ρ, β (.inl ρ) *
                (rv64imCycleRouters view.admitted view.bytecode view.trace).term x.1 r₃ sent.1 ρ +
              β (.inr ()) * ∑ j, sent.2.1 j * (y.pending.alphas j *
                (bridgeCycleSources view).sourceAt y (fun e => sent.1 e.routerCell) sent.2.2 j))⟩],
        (⟨x.1, r₃, sent.1⟩, ⟨y, r₃, sent.2.1, sent.2.2⟩), d) := by
  have native (m)
      (r : Fin (rv64imCycleBatch view.admitted view.bytecode view.trace).rounds → F128) :
      ((rv64imCycleBatch view.admitted view.bytecode view.trace).window m).idleScale r = 1 :=
    MemberWindow.idleScale_full r
  have hosted (m) (r : Fin (rv64imCyclesGroup view).rounds → F128) :
      ((rv64imCyclesGroup view).window m).idleScale r = 1 :=
    MemberWindow.idleScale_full r
  have block (n : ℕ) (h : n ≤ max view.admitted.logT view.logT)
      (r : Fin (max view.admitted.logT view.logT) → F128) (hn : n = view.admitted.logT) :
      (MemberWindow.last n h).idleScale r = 1 :=
    Finset.prod_eq_one fun j hj => absurd (MemberWindow.mem_idle_last.mp hj) <| by
      change ¬ (j : ℕ) < max view.admitted.logT view.admitted.logT - n
      omega
  have idle₀ (r : Fin (rv64imCyclesBatch view).rounds → F128) :
      (MemberWindow.last _ (le_max_left _ (rv64imCyclesGroup view).rounds)).idleScale r = 1 :=
    block _ _ r rfl
  have idle₁ (r : Fin (rv64imCyclesBatch view).rounds → F128) :
      (MemberWindow.last _ (le_max_right
        (rv64imCycleBatch view.admitted view.bytecode view.trace).rounds _)).idleScale r = 1 :=
    block _ _ r rfl
  have single (f : (rv64imCyclesGroup view).Member → F128) : ∑ k, f k = f () :=
    Finset.sum_singleton f ()
  refine (eval_hostExtendOn _ _ rfl rfl x d β rounds sent).trans ?_
  simp only [native, hosted, single, mul_one]
  rw [idle₀, idle₁, one_mul, one_mul]
  refine Prod.ext ?_ rfl
  exact congrArg (fun b : Bool => (_ : List Choreo.VerifierCheck) ++ [⟨"terminal", b⟩])
    (decide_eq_decide.mpr Iff.rfl)

/-- **The error of `router.cycles` for RV64IM** at its native batch and the bridge's sources is
$(5t + 1)/|F|$. -/
theorem rv64imRouterCyclesConcrete_errBound :
    (rv64imCyclesConcreteStage view).errBound =
      ((5 * view.logT + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128 :=
  rv64imRouterCyclesStage_errBound (rv64imMirrorSide view.admitted view.bytecode view.trace)
    (bridgeCycleSources view) (fun v e => v (BridgeGatherCell.routerCell e))
    (fun c => slice c.x 0 6) rfl fun _ => rfl

end M

end BinaryJoltQed.Piop.Stages
