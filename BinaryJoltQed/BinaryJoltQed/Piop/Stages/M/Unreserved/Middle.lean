import BinaryJoltQed.Piop.Stages.M.Unreserved.Path
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Routers
import BinaryJoltQed.Protocol.Bytecode.Configured
import BinaryJoltQed.Piop.Stages.Router.Cycles.Deferred

/-!
# `router.cycles` and the checks after it when RV64IM reserves no M record

With no reserved M rank `router.cycles` hosts no M gather and sends no `Advice(r₃)`
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273`;
`crates/binary-jolt-verifier/src/proof/router_cycle.rs:100-110`), and after it the verifier
checks the advice coverage with $\mathrm{count}_M = 0$ and nothing else
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`). This file builds that piece: the
RV64IM cycle routers on the configured rows without the `Advice` wire cell, with the mirror side
family at the tested address chunks and the `ADVICE` side family, followed by
`M.absentPostCyclesStage` at the zero residual, which has no port flag and no `Advice(r₃)` to
add. `M/Unreserved/Path.lean` traces the whole verifier.

## Main definitions

* `M.unreservedCycleRouters`, `M.unreservedCycleBatch`, `M.unreservedMirrorSide`: the RV64IM
  routers without the `Advice` cell, their batch and its mirror side family at the tested RAM and
  bytecode chunks.
* `M.unreservedAdviceCycle`, `M.unreservedAdviceSide`: the `ADVICE` lane of each cycle, and the
  side family that binds its extension at `r₃`.
* `M.unreservedProtectedCyclePoly`, `M.unreservedProtectedSide`, `M.unreservedPosMirrorSide`: the
  protected-write and position mirror side families, which carry the claims of `router.slots`
  at the slot point `x` to `(x, r₃)`, as `routerCyclesDeferredStage` does on the admitted rows.
* `M.unreservedCyclesStage`: `router.cycles` with no gather.
* `M.unreservedPostCyclesScript`, `M.unreservedPostCycles`: `router.cycles`, then the advice
  coverage check with $\mathrm{count}_M = 0$, as one `protocol` block of two `run` lines, and the
  block as a stage.

## Main statements

* `M.unreservedPostCyclesScript_eq_bind`: the block is its two `run` lines, by `rfl`.
* `M.unreservedPostCycles_cert`: the piece is certified, with no premise.
* `M.unreservedPostCycles_errBound`: its error is that of the native batch; the check adds zero.
* `M.unreservedPostCycles_post_iff`: its output claims are those of `router.cycles`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration adviceRowTable)
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open MvPolynomial (MLE MLE' MLE_degreeOf MLE_eq_zero_iff)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped Interactive.Choreo.ProtocolNotation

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

/-- **The native batch of `router.cycles` for RV64IM with no M record.**
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::batch` (lines 161-190), with the
source and selector slots of the configuration
(`crates/binary-jolt-verifier/src/public/routes.rs:305-314`) -/
abbrev unreservedCycleBatch :
    Batch O (CycleRoutersInput admitted.logT)
      (CycleRoutersOutput admitted.logT (unreservedCycleRouters admitted native bitsOf).Cell) :=
  (unreservedCycleRouters admitted native bitsOf).batch

/-- The address mirror side polynomials vanish at `r` exactly when the restricted RAM and bytecode
mirror claims hold at `r`: `h_{c,s}(r)` is the coefficient of `U^s` in `Q_c(r, ·)`
(`eval_cycleMirrorCoeff`).
No Rust counterpart: it rewrites the restricted mirror claims as the vanishing of the side
polynomials. -/
theorem addressMirror_post_iff_eval (bits : BitTable admitted) (r : Fin admitted.logT → F128) :
    RamMirrorRestricted admitted r bits ∧ BytecodeMirrorRestricted admitted r bits ↔
      ∀ i : AddressMirrorMonomial admitted,
        MvPolynomial.eval r (cycleMirrorCoeff bits i.val) = 0 := by
  refine ⟨fun ⟨hr, hb⟩ i => ?_, fun h => ⟨fun c hc => ?_, fun c hc => ?_⟩⟩
  · rw [eval_cycleMirrorCoeff]
    rcases i.2 with hc | hc
    · rw [hr _ hc]
      rfl
    · rw [hb _ hc]
      rfl
  · exact MvPolynomial.ext _ _ fun s =>
      (eval_cycleMirrorCoeff bits ⟨c, s⟩ r).symm.trans (h ⟨⟨c, s⟩, .inl hc⟩)
  · exact MvPolynomial.ext _ _ fun s =>
      (eval_cycleMirrorCoeff bits ⟨c, s⟩ r).symm.trans (h ⟨⟨c, s⟩, .inr hc⟩)

/-- **The mirror side family of the batch with no M record**, the address mirror side family of
`routerCyclesDeferredStage`: the side claim is that the RAM and bytecode chunks that
`reduce.cycles` tests at their address points are one-hot (`AddressChunksOneHot`), and the side
output claim is that their batched mirror residuals vanish at `r₃`, the restricted mirror claims
of `memory.read` and `memory.bytecode`. The position chunks are left to the position mirror side
family, since `reduce.cycles` tests them only at the digit point sliced from `x`, and the other
chunks have one-bit digits, one-hot on every bit table (`chunksOneHot_iff_pos_and_address`).
`crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` (lines 699-706) -/
def unreservedMirrorSide :
    (unreservedCycleBatch admitted native bitsOf).Side (AddressMirrorMonomial admitted) where
  poly _ d i := cycleMirrorCoeff (bitsOf d) i.val
  degree_le _ d i k :=
    (degreeOf_cycleMirrorCoeff_le (bitsOf d) i.val k).trans (by show 1 ≤ 5; omega)
  post y d := RamMirrorRestricted admitted y.r₃ (bitsOf d) ∧
    BytecodeMirrorRestricted admitted y.r₃ (bitsOf d)
  post_iff _ d r _ _ _ := addressMirror_post_iff_eval admitted (bitsOf d) r

/-- The address mirror side polynomials are zero exactly when the tested address chunks are
one-hot.
No Rust counterpart: it names the side claim that `reduce.cycles` tests through
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`
(lines 50-78). -/
theorem unreservedMirrorSide_zero_iff (c : CycleRoutersInput admitted.logT) (d : O.Data) :
    (∀ i, (unreservedMirrorSide admitted native bitsOf).poly c d i = 0) ↔
      AddressChunksOneHot admitted (bitsOf d) :=
  addressMirrorSide_zero_iff (bitsOf := bitsOf) ⟨c.r₁, c.x, 0, 0, 0, 0, 0⟩ d

/-- **The `ADVICE` lane of cycle `j`**: `∑_k [row k is ADVICE] Ra_bc[k, j]`, which is 1 when the
cycle fetches an `ADVICE` row of the configured program and 0 otherwise.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:226-231` (the `Advice`
term at `r₃`) -/
def unreservedAdviceCycle (bits : BitTable admitted) (j : Fin (2 ^ admitted.logT)) : F128 :=
  ∑ k, adviceRowTable native k * Tables.bcRa admitted.widths (fieldTable bits) k j

/-- **The `ADVICE` side family**: the side claim is that the extension of the `ADVICE` lane is the
zero polynomial, that is, no cycle fetches an `ADVICE` row, and the side output claim is that the
extension vanishes at `r₃`. With no M record `memory.bytecode` tests the `Advice` term against the
claim zero, a claim at `r₃` (`M.AdviceVanishes`); this family charges its Schwartz-Zippel error
to `router.cycles`, where `r₃` is drawn, at no extra error since the lane is multilinear.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:226-231`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs:219-227` (no `Advice(r₃)`
cell without an advice record) -/
def unreservedAdviceSide : (unreservedCycleBatch admitted native bitsOf).Side Unit where
  poly _ d _ := MLE' (unreservedAdviceCycle admitted native (bitsOf d))
  degree_le _ d _ k := by
    show (MLE' _).degreeOf k ≤ 5
    unfold MLE'
    exact (MLE_degreeOf _ k).trans (by omega)
  post y d := MvPolynomial.eval y.r₃ (MLE' (unreservedAdviceCycle admitted native (bitsOf d))) = 0
  post_iff _ _ _ _ _ _ := ⟨fun h _ => h, fun h => h ()⟩

/-- **The `ADVICE` lane vanishes exactly when its extension is the zero polynomial.**
No Rust counterpart: a multilinear extension is zero exactly when its table is. -/
theorem unreservedAdviceCycle_zero_iff (bits : BitTable admitted) :
    MLE' (unreservedAdviceCycle admitted native bits) = 0 ↔
      ∀ j, unreservedAdviceCycle admitted native bits j = 0 := by
  rw [MLE', MLE_eq_zero_iff]
  exact (finFunctionFinEquiv.surjective.forall
    (p := fun j => unreservedAdviceCycle admitted native bits j = 0)).symm

/-- **The protected-write polynomial on the configured rows**: the extension of
`j ↦ P(x_{0:6}, j)`, as `protectedCyclePoly` on the admitted rows.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` (lines
155-216) -/
def unreservedProtectedCyclePoly (x : Fin 17 → F128) (bits : BitTable admitted) :
    MvPolynomial (Fin admitted.logT) F128 :=
  MLE fun j => mleAt (slice x 0 6) fun i =>
    protectedResidual bits i (finFunctionFinEquiv j) native.pub

/-- The protected-write polynomial on the configured rows is zero exactly when the residual
vanishes at `x_{0:6}` at every cycle.
No Rust counterpart: a multilinear extension is zero exactly when its table is. -/
theorem unreservedProtectedCyclePoly_zero_iff (x : Fin 17 → F128) (bits : BitTable admitted) :
    unreservedProtectedCyclePoly admitted native x bits = 0 ↔
      ∀ j, mleAt (slice x 0 6) (fun i => protectedResidual bits i j native.pub) = 0 := by
  rw [unreservedProtectedCyclePoly, MLE_eq_zero_iff]
  refine ⟨fun h j => ?_, fun h j => h _⟩
  simpa only [Equiv.apply_symm_apply] using h (finFunctionFinEquiv.symm j)

/-- **The protected-write side family on the configured rows**: the side claim is that the
residual vanishes at `x_{0:6}` at every cycle, and the side output claim is that it vanishes at
`(x_{0:6}, r₃)`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` (lines
155-216) -/
def unreservedProtectedSide : (unreservedCycleBatch admitted native bitsOf).Side Unit where
  poly c d _ := unreservedProtectedCyclePoly admitted native c.x (bitsOf d)
  degree_le _ _ _ k := (MLE_degreeOf _ k).trans (by show 1 ≤ 5; omega)
  post y d :=
    MvPolynomial.eval y.r₃ (unreservedProtectedCyclePoly admitted native y.input.x (bitsOf d)) = 0
  post_iff _ _ _ _ _ _ := ⟨fun h _ => h, fun h => h ()⟩

/-- **The position mirror side family**, as `posMirrorCycleSide`: the side claim is
`PosMirrorAtSlot` at `x`, and the side output claim is `PosMirrorAtCycle` at `(x, r₃)`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`
(lines 50-78, the digit points sliced from `x`) -/
def unreservedPosMirrorSide : (unreservedCycleBatch admitted native bitsOf).Side (Fin 2) where
  poly c d δ := posMirrorCyclePoly c.x (bitsOf d) δ
  degree_le _ _ _ k := (MLE_degreeOf _ k).trans (by show 1 ≤ 5; omega)
  post y d := PosMirrorAtCycle admitted y.input.x y.r₃ (bitsOf d)
  post_iff c d r _ _ _ := posMirrorAtCycle_iff_eval c.x (bitsOf d) r

/-- **The four side families of `router.cycles` with no M record as one.**
No Rust counterpart: Rust has no side family, and the side claims are tested after
`router.cycles` (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:93-96`). -/
abbrev unreservedCyclesSide :=
  ((unreservedMirrorSide admitted native bitsOf).prod
      (unreservedAdviceSide admitted native bitsOf)).prod
    ((unreservedProtectedSide admitted native bitsOf).prod
      (unreservedPosMirrorSide admitted native bitsOf))

/-- **`router.cycles` for RV64IM with no M record**: the native batch with the mirror, `ADVICE`,
protected-write and position mirror side families and no hosted member, since the cycle shape
registers no M read.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273` -/
def unreservedCyclesStage :=
  (unreservedCycleBatch admitted native bitsOf).stageWithSide
    (unreservedCyclesSide admitted native bitsOf)

/-- **`router.cycles` with no M record is certified.**
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::batch` (lines 161-190) -/
theorem unreservedCyclesStage_cert : (unreservedCyclesStage admitted native bitsOf).Cert :=
  Batch.stageWithSide_cert (unreservedCycleRouters admitted native bitsOf).batch_memberFacts _

/-- **The messages and challenges of `router.cycles` and the check after it**: those of
`router.cycles`; the check sends and draws nothing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
abbrev unreservedPostCyclesSpec : Interactive.OracleProtocolSpec :=
  (unreservedCyclesStage admitted native bitsOf).spec.append fun _ =>
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
      (unreservedCyclesStage admitted native bitsOf).Post).specThenOutput

/-- **`router.cycles`, then the advice coverage with $\mathrm{count}_M = 0$, as a block**:
`router.cycles` on the input `c`, then the coverage check on its output, whose residual is the
constant zero since it reads no coverage contribution, no port flag count and no `Advice(r₃)`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
def unreservedPostCyclesScript : Interactive.Choreo.OracleScript (CycleRoutersInput admitted.logT)
    O (CycleRoutersOutput admitted.logT (unreservedCycleRouters admitted native bitsOf).Cell) O
    (unreservedPostCyclesSpec admitted native bitsOf) Unit Unit :=
  protocol
    input c
    run y ← fun _ => (unreservedCyclesStage admitted native bitsOf).script c
    run u, oracles o ← fun _ =>
      (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
        (unreservedCyclesStage admitted native bitsOf).Post).script y
    output u, oracles o

/-- **The block is `router.cycles`, then the coverage check, then the output line**, by
definition.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
theorem unreservedPostCyclesScript_eq_bind (c : CycleRoutersInput admitted.logT) :
    unreservedPostCyclesScript admitted native bitsOf c =
      ((unreservedCyclesStage admitted native bitsOf).script c).bind fun y =>
        ((absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
          (unreservedCyclesStage admitted native bitsOf).Post).script y).bind fun u =>
            outputLine u :=
  rfl

/-- **`router.cycles`, then the advice coverage with $\mathrm{count}_M = 0$**, as a stage: the
block `M.unreservedPostCyclesScript`, from the input claims of `router.cycles` to its output
claims, which the check passes on. Each challenge is charged by `router.cycles`.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
def unreservedPostCycles : Stage O (CycleRoutersInput admitted.logT)
    (CycleRoutersOutput admitted.logT (unreservedCycleRouters admitted native bitsOf).Cell) where
  spec := unreservedPostCyclesSpec admitted native bitsOf
  script := unreservedPostCyclesScript admitted native bitsOf
  Pre := (unreservedCyclesStage admitted native bitsOf).Pre
  Post := (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
    (unreservedCyclesStage admitted native bitsOf).Post).Post
  err := (unreservedCyclesStage admitted native bitsOf).errThen
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
      (unreservedCyclesStage admitted native bitsOf).Post).errThenOutput
  errBound := (unreservedCyclesStage admitted native bitsOf).errBound +
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0)
      (unreservedCyclesStage admitted native bitsOf).Post).errBound

/-- **`router.cycles` and the check after it are certified** with no premise: the check's input
claims are the output claims of `router.cycles` (`M.absentPostCyclesStage_pre_iff`).
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
theorem unreservedPostCycles_cert : (unreservedPostCycles admitted native bitsOf).Cert :=
  (unreservedCyclesStage_cert admitted native bitsOf).seq (input := id)
    (absentPostCyclesStage_cert _ _ _)
    fun y d => (absentPostCyclesStage_pre_iff _ y d).symm

/-- **The error of `router.cycles` and the check after it** is that of the native batch: the
check draws nothing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
theorem unreservedPostCycles_errBound :
    (unreservedPostCycles admitted native bitsOf).errBound =
      (unreservedCycleBatch admitted native bitsOf).errBound := by
  change _ + 0 = _
  rw [add_zero]
  rfl

/-- **The output claims are those of `router.cycles`**: the check passes the claims on.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
theorem unreservedPostCycles_post_iff (y) (d : O.Data) :
    (unreservedPostCycles admitted native bitsOf).Post y d ↔
      (unreservedCyclesStage admitted native bitsOf).Post y d :=
  absentPostCyclesStage_post_iff _ y d

end M

end BinaryJoltQed.Piop.Stages
