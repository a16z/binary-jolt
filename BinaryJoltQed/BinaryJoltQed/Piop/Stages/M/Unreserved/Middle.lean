import BinaryJoltQed.Piop.Stages.M.Unreserved.Path
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Routers
import BinaryJoltQed.Protocol.Bytecode.Configured

/-!
# `router.cycles` and the checks after it when RV64IM reserves no M record

With no reserved M rank `router.cycles` hosts no M gather and sends no `Advice(r₃)`
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273`;
`crates/binary-jolt-verifier/src/proof/router_cycle.rs:100-110`), and after it the verifier
checks the advice coverage with $\mathrm{count}_M = 0$ and nothing else
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:772-787`). This file builds that piece: the
RV64IM cycle routers on the configured rows without the `Advice` wire cell, with the mirror side
family and the `ADVICE` side family, followed by `M.absentPostCyclesStage` at the zero residual,
which has no port flag and no `Advice(r₃)` to add. `M/Unreserved/Path.lean` traces the whole
verifier.

## Main definitions

* `M.unreservedCycleRouters`, `M.unreservedCycleBatch`, `M.unreservedMirrorSide`: the RV64IM
  routers without the `Advice` cell, their batch and its mirror side family.
* `M.unreservedAdviceCycle`, `M.unreservedAdviceSide`: the `ADVICE` lane of each cycle, and the
  side family that binds its extension at `r₃`.
* `M.unreservedCyclesStage`: `router.cycles` with no gather.
* `M.unreservedPostCycles`: `router.cycles`, then the advice coverage check with
  $\mathrm{count}_M = 0$.

## Main statements

* `M.unreservedPostCycles_cert`: the piece is certified, with no premise.
* `M.unreservedPostCycles_errBound`: its error is that of the native batch; the check adds zero.
* `M.unreservedPostCycles_post_iff`: its output claims are those of `router.cycles`.
* `M.EmptyView.emptyPostCyclesMStage_errBound_zero`: the checks of the empty path at read count
  zero have error zero, so dropping the empty read-plan draw changes no error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration adviceRowTable)
open MvPolynomial (MLE MLE' MLE_degreeOf)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted)

/-- **The cycle routers of RV64IM with no M record**: the RV64IM cells and source tables of the
bit table on the configured rows, without the `Advice` wire cell, which `router.cycles` sends
only when an advice family is occupied.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::LinkPresence::advice` (lines 107-110) -/
def unreservedCycleRouters : CycleRouters O admitted.logT :=
  rv64imCycleConfig.routers
    (fun d x => rv64imCellTable admitted.widths (fieldTable (bitsOf d)) native.pub x)
    (fun d x => rv64imSourceTable admitted.widths (fieldTable (bitsOf d)) native.pub x)
    fun _ x r ρ => rv64imSourceTable_mle _ _ _ x r ρ

/-- **The native batch of `router.cycles` for RV64IM with no M record.** -/
abbrev unreservedCycleBatch :
    Batch O (CycleRoutersInput admitted.logT)
      (CycleRoutersOutput admitted.logT (unreservedCycleRouters admitted native bitsOf).Cell) :=
  (unreservedCycleRouters admitted native bitsOf).batch

/-- **The mirror side family of the batch with no M record**, the same family as
`rv64imMirrorSide`: the side claim is that every chunk is one-hot, and the side output claim is
`ChunkMirrorsRestricted` at `r₃`.
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` (lines 69-71) -/
def unreservedMirrorSide :
    (unreservedCycleBatch admitted native bitsOf).Side (MirrorMonomial admitted) where
  poly _ d i := cycleMirrorCoeff (bitsOf d) i
  degree_le _ d i k := (degreeOf_cycleMirrorCoeff_le (bitsOf d) i k).trans (by show 1 ≤ 5; omega)
  post y d := ChunkMirrorsRestricted admitted y.r₃ (bitsOf d)
  post_iff _ d r _ _ _ := (forall_eval_cycleMirrorCoeff_iff (bitsOf d) r).symm

/-- **The `ADVICE` lane of cycle `j`**: `∑_k [row k is ADVICE] Ra_bc[k, j]`, which is 1 when the
cycle fetches an `ADVICE` row of the configured program and 0 otherwise. -/
def unreservedAdviceCycle (bits : BitTable admitted) (j : Fin (2 ^ admitted.logT)) : F128 :=
  ∑ k, adviceRowTable native k * Tables.bcRa admitted.widths (fieldTable bits) k j

/-- **The `ADVICE` side family**: the side claim is that the extension of the `ADVICE` lane is the
zero polynomial, that is, no cycle fetches an `ADVICE` row, and the side output claim is that the
extension vanishes at `r₃`. With no M record `memory.bytecode` tests the `Advice` term against the
claim zero, a claim at `r₃` (`M.AdviceVanishes`); this family charges its Schwartz-Zippel error
to `router.cycles`, where `r₃` is drawn, at no extra error since the lane is multilinear. -/
def unreservedAdviceSide : (unreservedCycleBatch admitted native bitsOf).Side Unit where
  poly _ d _ := MLE' (unreservedAdviceCycle admitted native (bitsOf d))
  degree_le _ d _ k := by
    show (MLE' _).degreeOf k ≤ 5
    unfold MLE'
    exact (MLE_degreeOf _ k).trans (by omega)
  post y d := MvPolynomial.eval y.r₃ (MLE' (unreservedAdviceCycle admitted native (bitsOf d))) = 0
  post_iff _ _ _ _ _ _ := ⟨fun h _ => h, fun h => h ()⟩

/-- **`router.cycles` for RV64IM with no M record**: the native batch with the mirror and
`ADVICE` side families and no hosted member, since the cycle shape registers no M read.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273` -/
def unreservedCyclesStage :=
  (unreservedCycleBatch admitted native bitsOf).stageWithSide
    ((unreservedMirrorSide admitted native bitsOf).prod
      (unreservedAdviceSide admitted native bitsOf))

/-- **`router.cycles` with no M record is certified.** -/
theorem unreservedCyclesStage_cert : (unreservedCyclesStage admitted native bitsOf).Cert :=
  Batch.stageWithSide_cert (unreservedCycleRouters admitted native bitsOf).batch_memberFacts _

/-- **`router.cycles`, then the advice coverage with $\mathrm{count}_M = 0$**: the check after
`router.cycles` reads no coverage contribution, no port flag count and no `Advice(r₃)`, so its
residual is the constant zero, and it carries the output claims of `router.cycles`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:782-786` -/
def unreservedPostCycles :=
  (unreservedCyclesStage admitted native bitsOf).seq
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
      (unreservedCyclesStage admitted native bitsOf).Post) id

/-- **`router.cycles` and the check after it are certified** with no premise: the check's input
claims are the output claims of `router.cycles` (`M.absentPostCyclesStage_pre_iff`). -/
theorem unreservedPostCycles_cert : (unreservedPostCycles admitted native bitsOf).Cert :=
  (unreservedCyclesStage_cert admitted native bitsOf).seq (absentPostCyclesStage_cert _ _ _)
    fun y d => (absentPostCyclesStage_pre_iff _ y d).symm

/-- **The error of `router.cycles` and the check after it** is that of the native batch: the
check draws nothing. -/
theorem unreservedPostCycles_errBound :
    (unreservedPostCycles admitted native bitsOf).errBound =
      (unreservedCycleBatch admitted native bitsOf).errBound := by
  change _ + 0 = _
  rw [add_zero]
  rfl

/-- **The output claims are those of `router.cycles`**: the check passes the claims on. -/
theorem unreservedPostCycles_post_iff (y) (d : O.Data) :
    (unreservedPostCycles admitted native bitsOf).Post y d ↔
      (unreservedCyclesStage admitted native bitsOf).Post y d :=
  absentPostCyclesStage_post_iff _ y d

/-- **The empty path at read count zero has error zero**: with no column read the read-plan draw
has error zero, so the checks of `M.emptyPostCyclesMStage` cost what the absent check costs. -/
theorem EmptyView.emptyPostCyclesMStage_errBound_zero {I : Type} (V : EmptyView O I 0)
    (Rest : I → O.Data → Prop) : (emptyPostCyclesMStage V Rest).errBound = 0 := by
  rw [EmptyView.emptyPostCyclesMStage_errBound]
  simp only [readPlanError, ↓reduceIte]

end M

end BinaryJoltQed.Piop.Stages
