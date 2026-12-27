import BinaryJoltQed.Piop.Stages.Configured.Cycle.Routers
import BinaryJoltQed.Piop.Stages.Router.Mirror
import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Protocol.Bytecode.Configured

/-!
# The cycle routers of RV64IM

The native batch of `router.cycles` under RV64IM (`CycleRouterConfig.routers`): the eighteen
RV64I cells, no count cell, no `Inc` cell, and the Memory word index at the one slot `x_9`, so
each router's source is the RV64I source `Tables.source` read at the source slots of `x`
(`LaneRouter.sourceSlot`). The tables read the configured public rows of RV64IM
(`NativeConfiguration.pub`), with `ADVICE` and `SUCCESS` rows.

When an advice family has a record the prover also sends $\mathrm{Advice}(r_3)$, the `ADVICE`
selector lane at the cycle point (`CycleRouters.withWire`): a wire cell outside every summand, which
the gather, the links and the advice coverage read.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantOutputClaims` (lines
72-76) and `crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::advice` (lines
107-110). The native cells in wire order are the ten Variant cells, `Advice`, five Shift and Memory
cells and three Compare and Branch cells
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::native_reads`, lines
166-172); the hosted members after the five routers are the gather alone, since RV64IM has no port
link and no straddle family (`CyclesShape::members`, lines 138-147).

## Main definitions

* `CycleRouters.withWire`: routers with sent cells that no summand reads.
* `rv64imCycleConfig`: the RV64I cells, with the one Memory slot.
* `rv64imCellTable`, `rv64imSourceTable`: the cell tables and the source tables at `x`.
* `rv64imCycleRouters`, `rv64imCycleBatch`, `rv64imMirrorSide`: the routers with the `Advice`
  cell, their batch and its mirror side family.

## Main statements

* `rv64imSourceTable_mle`: the source tables at `r₃` are the verifier's sources.
* `rv64imCycleBatch_memberFacts`, `rv64imCycleBatch_rounds`, `rv64imCycleBatch_degree`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice eqAt)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration adviceRowTable)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace CycleRouters

variable {O : OracleBundle} {t : ℕ} (R : CycleRouters O t)

/-- **The routers with wire cells** `W`: the prover sends them after the rounds beside the native
cells, and no summand, source or selector reads them, so the members, their terms and the
error are those of `R`; the output claims add that the sent wire cells are their tables read at
`r₃`. -/
def withWire (W : Type) [Fintype W]
    (wire : O.Data → (Fin 17 → F128) → W → Fin (2 ^ t) → F128) : CycleRouters O t where
  Cell := R.Cell ⊕ W
  table d x := Sum.elim (R.table d x) (wire d x)
  source := R.source
  sourceValue x ρ v := R.sourceValue x ρ (v ∘ Sum.inl)
  selectors ρ := (R.selectors ρ).map Sum.inl
  selectors_length ρ := by simpa only [List.length_map] using R.selectors_length ρ
  source_mle d x r ρ := R.source_mle d x r ρ

end CycleRouters

/-- **The RV64IM cells**: no count cell, no `Inc` cell, and the Memory word index at the one
slot `x_9` (`routes::word_slots_for`).
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits` (lines 136-147) -/
def rv64imCycleConfig : CycleRouterConfig where
  Count := Empty
  countSource := Empty.elim
  inc := false
  memoryBits := 1

section Tables

variable {t : ℕ} (widths : Layout.ChunkWidths) (bits : Fin (2 ^ t) → Fin 256 → F128)
  (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
  (x : Fin 17 → F128)

/-- A table on the 64 word bits and the cycles, read at the bit point `x_{0:6}`. -/
abbrev rv64imWordAt (T : Fin 64 → Fin (2 ^ t) → F128) : Fin (2 ^ t) → F128 :=
  fun j => mleAt (slice x 0 6) fun a : Fin 64 => T a j

/-- A selector table on `b` index bits and the cycles, read at the slice `x_{l:l+b}`. -/
abbrev rv64imSliceAt {b : ℕ} (l : ℕ) (T : Fin (2 ^ b) → Fin (2 ^ t) → F128) :
    Fin (2 ^ t) → F128 :=
  fun j => mleAt (slice x l b) fun a => T a j

/-- **The table of each RV64IM cell at the slot point `x`**: the RV64I cells at the slices of `x`
that `router.cycles` opens them at.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleVariant`
(`derive_opening_points`, lines 263-295) -/
def rv64imCellTable : rv64imCycleConfig.Cell → Fin (2 ^ t) → F128
  | .inl (.word n) => rv64imWordAt x (Tables.variantWord widths bits pub n)
  | .inl .variantBits => rv64imSliceAt x 0 (Tables.variantBits widths bits)
  | .inl .variant => rv64imSliceAt x 10 (Tables.variant widths bits pub)
  | .inl .shiftKind => rv64imSliceAt x 12 (Tables.shiftKind widths bits pub)
  | .inl (.pos δ) => rv64imSliceAt x (6 + 3 * δ.val) (Tables.posTable bits δ)
  | .inl .ramRead => rv64imWordAt x (Tables.ramRead widths bits pub)
  | .inl .accessKind => rv64imSliceAt x 11 (Tables.accessKind widths bits pub)
  | .inl .keyKind => rv64imSliceAt x 14 (Tables.keyKind widths bits pub)
  | .inl .branch => Tables.branch widths bits pub
  | .inl .shouldBranch => Tables.sbTable bits
  | .inr (.inl f) => Empty.elim f
  | .inr (.inr ⟨_, h⟩) => absurd h Bool.false_ne_true

/-- **The source table of router `ρ` at `x`**: the RV64I source read at the source slots of `x`,
$y \mapsto \mathrm{Source}_\rho(x_{\mathrm{src}}, y)$. -/
def rv64imSourceTable (ρ : LaneRouter) : Fin (2 ^ t) → F128 :=
  fun j => mleAt (fun i => x (ρ.sourceSlot i)) fun s => Tables.source widths bits pub ρ s j

variable (r : Fin t → F128)

/-- The verifier's source of router `ρ` at the true cells at `r`. -/
abbrev rv64imTrueSource (ρ : LaneRouter) : F128 :=
  rv64imCycleConfig.sourceValue x ρ fun k => mleAt r (rv64imCellTable widths bits pub x k)

private theorem shift_mle :
    mleAt r (rv64imSourceTable widths bits pub x .shift) =
      rv64imTrueSource widths bits pub x r .shift := by
  have hPoint : (fun i => x (LaneRouter.sourceSlot .shift i)) = slice x 0 6 := by
    funext i; fin_cases i <;> rfl
  unfold rv64imSourceTable
  rw [hPoint]
  rfl

private theorem branch_mle :
    mleAt r (rv64imSourceTable widths bits pub x .branch) =
      rv64imTrueSource widths bits pub x r .branch := by
  have hPoint : (fun i => x (LaneRouter.sourceSlot .branch i)) =
      Fin.append (slice x 0 6) (slice x 6 1) := by
    funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ t)) := mleAt_selectPair (slice x 0 6) (slice x 6 1)
    (fun a => Tables.ft widths bits pub a j) (fun a => Tables.pcImm widths bits pub a j)
  unfold rv64imSourceTable
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source, hPair, mleAt_add, mleAt_const_mul]
  rfl

private theorem memory_mle :
    mleAt r (rv64imSourceTable widths bits pub x .memory) =
      rv64imTrueSource widths bits pub x r .memory := by
  have hPoint : (fun i => x (LaneRouter.sourceSlot .memory i)) =
      Fin.append (slice x 0 6) (slice x 9 1) := by
    funext i; fin_cases i <;> rfl
  have hPair (j : Fin (2 ^ t)) := mleAt_selectPair (slice x 0 6) (slice x 9 1)
    (fun a => Tables.ramRead widths bits pub a j) (fun a => Tables.rdPre widths bits pub a j)
  have hInc : rv64imCycleConfig.inc = false := rfl
  unfold rv64imSourceTable
  rw [hPoint]
  simp only [rv64imTrueSource, CycleRouterConfig.sourceValue, hInc, Bool.false_eq_true,
    dite_false, add_zero]
  simp only [Tables.LaneRouter.sourceBits, Tables.source, hPair, mleAt_add, mleAt_const_mul]
  rfl

private theorem compare_mle :
    mleAt r (rv64imSourceTable widths bits pub x .compare) =
      rv64imTrueSource widths bits pub x r .compare := by
  have hPoint : (fun i => x (LaneRouter.sourceSlot .compare i)) =
      Fin.append (slice x 0 6) (slice x 12 2) := by
    funext i; fin_cases i <;> rfl
  have hWord (n : Fin 3) (j : Fin (2 ^ t)) :=
    mleAt_selectWord (slice x 0 6) (slice x 12 2) n.val (by omega) (fun a =>
      Tables.compareWord widths bits pub n a j)
  have hOne : mleAt (Fin.append (slice x 0 6) (slice x 12 2)) (fun s =>
      if (Tables.slice s 6 2).val = 3 ∧ (Tables.slice s 0 6).val = 0 then 1 else 0) =
      eqAt (slice x 0 6) 0 * eqAt (slice x 12 2) 3 := by
    rw [mul_comm, ← one_mul (eqAt (slice x 0 6) 0), ← mleAt_point (slice x 0 6) 0 (by decide) 1,
      ← mleAt_selectWord _ _ 3 (by decide)]
    simp only [ite_mul, one_mul, zero_mul, ite_and]
  unfold rv64imSourceTable
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [mleAt_add, mleAt_sum, hWord, hOne, mleAt_const_mul, mleAt_const]
  rw [Fin.sum_univ_three]
  rfl

private theorem variant_mle :
    mleAt r (rv64imSourceTable widths bits pub x .variant) =
      rv64imTrueSource widths bits pub x r .variant := by
  have hSplit : slice x 0 10 = Fin.append (slice x 0 6) (slice x 6 4) := by
    funext i; fin_cases i <;> rfl
  have hPoint : (fun i => x (LaneRouter.sourceSlot .variant i)) =
      Fin.append (slice x 0 6) (slice x 6 4) := by
    rw [← hSplit]; funext i; fin_cases i <;> rfl
  have hWord (n : Fin 8) (j : Fin (2 ^ t)) :=
    mleAt_selectWord (slice x 0 6) (slice x 6 4) n.val (by omega) (fun a =>
      Tables.variantWord widths bits pub n a j)
  have hCount (g : rv64imCycleConfig.Count → F128) : ∑ f, g f = 0 :=
    Finset.sum_eq_zero fun f _ => Empty.elim f
  unfold rv64imSourceTable
  rw [hPoint]
  simp only [Tables.LaneRouter.sourceBits, Tables.source]
  simp only [mleAt_add, mleAt_sum, hWord, mleAt_const_mul, mleAt_const,
    mleAt_point (Fin.append (slice x 0 6) (slice x 6 4)) 768 (by decide)]
  rw [← hSplit]
  simp only [rv64imTrueSource, CycleRouterConfig.sourceValue, hCount, add_zero, one_mul]
  rfl

/-- **The RV64IM source tables at `r₃` are the verifier's sources** at the true cells. -/
theorem rv64imSourceTable_mle (ρ : LaneRouter) :
    mleAt r (rv64imSourceTable widths bits pub x ρ) = rv64imTrueSource widths bits pub x r ρ := by
  cases ρ
  exacts [variant_mle widths bits pub x r, shift_mle widths bits pub x r,
    memory_mle widths bits pub x r, compare_mle widths bits pub x r,
    branch_mle widths bits pub x r]

end Tables

/-! ## The routers and their batch -/

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted)

/-- **The `Advice` lane** on the cycles: the fetched `ADVICE` row indicator,
$\sum_k \mathrm{BcRa}[k, j]\,[\text{row } k \text{ is ADVICE}]$, the table of
$\mathrm{Advice}(r_3)$.
`crates/binary-jolt-verifier/src/claims/router_cycle.rs::RouterCycleVariantOutputClaims` (lines
72-76) -/
def rv64imAdviceTable (w : BitTable admitted) : Fin (2 ^ admitted.logT) → F128 :=
  Tables.fetch admitted.widths (fieldTable w) (adviceRowTable native)

/-- **The cycle routers of RV64IM with an advice record** on the committed data: the RV64IM
cells and source tables of the bit table on the configured rows, and the `Advice` wire cell. -/
def rv64imCycleRouters : CycleRouters O admitted.logT :=
  (rv64imCycleConfig.routers
    (fun d x => rv64imCellTable admitted.widths (fieldTable (bitsOf d)) native.pub x)
    (fun d x => rv64imSourceTable admitted.widths (fieldTable (bitsOf d)) native.pub x)
    fun _ x r ρ => rv64imSourceTable_mle _ _ _ x r ρ).withWire Unit
    fun d _ _ => rv64imAdviceTable admitted native (bitsOf d)

/-- **The native batch of `router.cycles` for RV64IM with an advice record.** -/
abbrev rv64imCycleBatch :
    Batch O (CycleRoutersInput admitted.logT)
      (CycleRoutersOutput admitted.logT (rv64imCycleRouters admitted native bitsOf).Cell) :=
  (rv64imCycleRouters admitted native bitsOf).batch

/-- The member facts of the RV64IM native batch. -/
theorem rv64imCycleBatch_memberFacts : (rv64imCycleBatch admitted native bitsOf).MemberFacts :=
  (rv64imCycleRouters admitted native bitsOf).batch_memberFacts

/-- The RV64IM native batch has the `t` cycle rounds. -/
theorem rv64imCycleBatch_rounds :
    (rv64imCycleBatch admitted native bitsOf).rounds = admitted.logT :=
  rfl

/-- Every round of the RV64IM native batch has degree five. -/
theorem rv64imCycleBatch_degree (j : Fin (rv64imCycleBatch admitted native bitsOf).rounds) :
    (rv64imCycleBatch admitted native bitsOf).degree j = 5 :=
  rfl

/-- **The mirror side family of RV64IM**: for each chunk `c` and digit monomial `s`, the
coefficient `h_{c,s}` of `U^s` in the batched mirror residual (`cycleMirrorCoeff`), as in RV64I.
The side claim is that every chunk is one-hot, and the side output claim is
`ChunkMirrorsRestricted` at `r₃`.
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` (lines 69-71) -/
def rv64imMirrorSide :
    (rv64imCycleBatch admitted native bitsOf).Side (MirrorMonomial admitted) where
  poly _ d i := cycleMirrorCoeff (bitsOf d) i
  degree_le _ d i k := (degreeOf_cycleMirrorCoeff_le (bitsOf d) i k).trans (by show 1 ≤ 5; omega)
  post y d := ChunkMirrorsRestricted admitted y.r₃ (bitsOf d)
  post_iff _ d r _ _ _ := (forall_eval_cycleMirrorCoeff_iff (bitsOf d) r).symm

end BinaryJoltQed.Piop.Stages
