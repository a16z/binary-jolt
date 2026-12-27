import BinaryJoltQed.Piop.Stages.Zicclsm.Committed.Tail
import BinaryJoltQed.Piop.Stages.Zicclsm.TailSeams

/-!
# The input claims of `reduce.cycles` in the committed `RV64I_Zicclsm` tail

In the committed mask-2 tail, `reduce.cycles` reads the folds `h_e` that the verifier computed
from the static columns the prover sent in committed `memory.bytecode`
(`zicclsmCommittedCycleRecordOf`), not the folds of the public rows. This file states the seam
between the earlier stages and `reduce.cycles` at that cycle input, as `zicclsmCycleInputClaims_iff`
does for the public mask-2 tail:

* the address sum of `reduce.cycles` is the address claim with the sent folds
  `∑_e h_e R̃_e(a_bc)` (`zicclsmCommittedAddressSum_eq`), for any folds, so for the folds of
  false columns too;
* the input claims of `reduce.cycles` are the claims that the earlier stages leave
  (`zicclsmCommittedCycleInputClaims_iff`);
* the claims that no stage of the tail leaves do not depend on the memory stages
  (`zicclsmCommittedTailRouterClaims_transport`).

## Main definitions

* `ZicclsmCommittedCycleClaimsOfMemory`: the input claims of `reduce.cycles`, sorted by the stage
  that leaves each.

## Main statements

* `zicclsmCommittedAddressSum_eq`, `zicclsmCommittedCycleInputClaims_iff`,
  `zicclsmCommittedTailRouterClaims_transport`.

## References

* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`
  (lines 171-279; the sent folds at lines 185-188).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (slice mleAt)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {admitted : Admitted} {O : OracleBundle}
  {view : TableView admitted O} {adm : ZicclsmAdmitted} {hL : adm.layout = admitted.layout}
  {PortIn : Type} (mirror : MirrorSet admitted.widths) {counts : DrawCounts}
  {G : Geometry adm.occupancy counts} {ports : ℕ}
  (endpointClaims : Endpoints counts (ZicclsmPortPoints admitted) G.Field → Fin ports →
    TensorClaim view)
  {hs : Bool} {a w wa : ℕ}

/-- The cycle input of `reduce.cycles` in the committed tail. -/
local notation "cinZ" => zicclsmCommittedCycleInputOf adm hL mirror G endpointClaims

/-- A sum over the five bytecode groups. -/
private theorem sum_five_bytecodeGroups {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

/-- **The address sum of `reduce.cycles` is the address claim with the sent folds**, as
`bytecodeAddressSum_eq_addressClaimWithFolds` for the committed RV64I tail: when `b` keeps its
input and `Bits₀` is the committed bit table `bits`, `∑_q eq(a_bc, q) ∑_j W_bc(j) BcRa(q, j)`
is `∑_e h_e R̃_e(a_bc)` with the folds `h_e` of `b`, since `R_e[q] = ∑_j E_e(j) BcRa(q, j)` and
`W_bc(j) = ∑_e h_e E_e(j)`. It holds for any folds, in particular those of false columns. -/
theorem zicclsmCommittedAddressSum_eq {x : ZicclsmTailInput view adm.occupancy PortIn}
    {y : ReadPortsOutput admitted hs a w} {z : ValuePortsOutput admitted wa}
    {b : ZicclsmCommittedOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field} {d : O.Data}
    {bits : BitTable admitted} (agrees : tableBits view d = fieldTable bits)
    (keep : b.1.input = zicclsmBytecodeInputOf adm hL x y z) :
    bytecodeAddressSum view (zicclsmCycleShape adm.occupancy admitted mirror ports)
        (cinZ x y z b) d =
      ZicclsmCommittedBytecode.addressClaimWithFolds b.1.input b.1.aBc b.1.folds bits := by
  have pr₃ : pointOf (cinZ x y z b).base.r₃ = x.r₃ := pointOf_ofFn _
  have pr₄ : pointOf (cinZ x y z b).base.r₄ = y.openings.r₄ := pointOf_ofFn _
  have pr₅ : pointOf (cinZ x y z b).base.r₅ = z.native.r₅ := pointOf_ofFn _
  have pb : pointOf (cinZ x y z b).base.aBc = b.1.aBc := pointOf_ofFn _
  have weight (j) : bytecodeWeight (cinZ x y z b) j =
      ∑ e, b.1.folds e * Tables.bytecodeCycleWeight x.r₃ y.openings.r₄ z.native.r₅ e j := by
    rw [sum_five_bytecodeGroups]
    simp only [bytecodeWeight, pr₃, pr₄, pr₅, Tables.bytecodeCycleWeight]
    rfl
  rw [bytecodeAddressSum, agrees, pb, keep]
  simp only [ZicclsmCommittedBytecode.addressClaimWithFolds, weight, ZicclsmBytecode.readTable,
    BytecodeView.readTable,
    ZicclsmBytecodeInput.points, Tables.bytecodeWeighted, mleAt, Finset.sum_mul,
    Finset.mul_sum, mul_assoc]
  exact Eq.symm (Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)))

/-- **The input claims of the mask-2 `reduce.cycles`, sorted by the stage that leaves each**, as
`CycleClaimsOfMemory`: the claims that no stage of the tail leaves (`ZicclsmTailRouterClaims`),
with a family the port claims of `memory.bytecode`, its address and bytecode mirror claims,
`RamRa` at `(a_ram, r₄)` and the RAM mirror claim of `memory.read`, and `RamRa`, `Inc` at `r₅`
of `memory.value`. -/
structure ZicclsmCommittedCycleClaimsOfMemory (x : ZicclsmTailInput view adm.occupancy PortIn)
    (y : ReadPortsOutput admitted hs a w) (z : ValuePortsOutput admitted wa)
    (b : ZicclsmCommittedOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field) (d : O.Data)
    (bits : BitTable admitted) : Prop where
  /-- The claims of `reduce.cycles` that no stage of the tail leaves. -/
  router : ZicclsmTailRouterClaims view (cinZ x y z b)
    x.delta d
  /-- With a family, the port claims that the endpoint values of `memory.bytecode` give. -/
  endpoints : adm.occupancy.any = true → ∀ i, (endpointClaims b.2 i).value =
    ∑ j, ∑ k, (endpointClaims b.2 i).weight j k * view.cells d j k
  /-- The address claim of `memory.bytecode` with the folds of the sent columns. -/
  address : b.1.zBc =
    ZicclsmCommittedBytecode.addressClaimWithFolds b.1.input b.1.aBc b.1.folds bits
  /-- The bytecode mirror claim at `r₃` and `a_bc`. -/
  bytecodeMirror : BytecodeMirrorPending admitted x.r₃ b.1.aBc bits
  /-- `RamRa(a_ram, r₄)`, from `memory.read`. -/
  ramRaRead : y.openings.values.ramRa =
    twoPartValue y.openings.aRam y.openings.r₄ (Tables.ramRa admitted.widths (fieldTable bits))
  /-- The RAM mirror claim at `r₃` and `a_ram`, from `memory.read`. -/
  ramMirror : RamMirrorPending admitted x.r₃ y.openings.aRam bits
  /-- `RamRa(a_ram, r₅)`, from `memory.value`. -/
  ramRaVal : z.native.values.ramRa =
    (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa
  /-- `Inc(p, r₅)`, from `memory.value`. -/
  inc : z.native.values.inc = (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).inc

/-- **The input claims of the mask-2 `reduce.cycles` are the claims that the earlier stages
leave**, in both directions, as `cycleInputClaims_iff`, when `b` keeps its input and the two
readings of the committed data agree. The family claims split into the store increment claims of
the tail input and the port claims of `memory.bytecode` (`forall_zicclsmFamily_iff`). -/
theorem zicclsmCommittedCycleInputClaims_iff {x : ZicclsmTailInput view adm.occupancy PortIn}
    {y : ReadPortsOutput admitted hs a w} {z : ValuePortsOutput admitted wa}
    {b : ZicclsmCommittedOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field} {d : O.Data}
    {bits : BitTable admitted} (agrees : tableBits view d = fieldTable bits)
    (keep : b.1.input = zicclsmBytecodeInputOf adm hL x y z) :
    CycleInputClaims view (zicclsmCycleShape adm.occupancy admitted mirror ports)
        (cinZ x y z b) d ↔
      ZicclsmCommittedCycleClaimsOfMemory mirror endpointClaims x y z b d bits := by
  have pr₃ : pointOf (cinZ x y z b).base.r₃ =
      x.r₃ := pointOf_ofFn _
  have pa : pointOf (cinZ x y z b).base.aRam =
      y.openings.aRam := pointOf_ofFn _
  have pr₄ : pointOf (cinZ x y z b).base.r₄ =
      y.openings.r₄ := pointOf_ofFn _
  have pr₅ : pointOf (cinZ x y z b).base.r₅ =
      z.native.r₅ := pointOf_ofFn _
  have px : pointOf (cinZ x y z b).base.x = x.x :=
    pointOf_ofFn _
  have pb : pointOf (cinZ x y z b).base.aBc =
      b.1.aBc := pointOf_ofFn _
  have ramRead : tableAt (pointOf (cinZ x y z
      b).base.aRam) (pointOf (cinZ x y z b).base.r₄)
      (Tables.ramRa admitted.widths (tableBits view d)) =
      twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable bits)) := by
    rw [pa, pr₄, agrees]
    rfl
  have ramVal : tableAt (pointOf (cinZ x y z
      b).base.aRam) (pointOf (cinZ x y z b).base.r₅)
      (Tables.ramRa admitted.widths (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa := by
    rw [pa, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have inc : tableAt (slice (pointOf (cinZ x y z
      b).base.x) 0 6) (pointOf (cinZ x y z
      b).base.r₅) (Tables.incTable (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).inc := by
    rw [px, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have address :
      (cinZ x y z b).base.claims.addressClaim =
        bytecodeAddressSum view (zicclsmCycleShape adm.occupancy admitted mirror ports)
          (cinZ x y z b) d ↔
      b.1.zBc =
        ZicclsmCommittedBytecode.addressClaimWithFolds b.1.input b.1.aBc b.1.folds bits := by
    rw [zicclsmCommittedAddressSum_eq mirror endpointClaims agrees keep]
    exact Iff.rfl
  have family := forall_zicclsmFamily_iff (L := admitted) (mirror := mirror) x.delta
    (endpointClaims b.2) fun t => t.value = ∑ j, ∑ k, t.weight j k * view.cells d j k
  have ram := ramMirror_iff_pending view (zicclsmCycleShape adm.occupancy admitted mirror ports)
    (cinZ x y z b) d bits agrees
  rw [pr₃, pa] at ram
  have bc := bytecodeMirror_iff_pending view (zicclsmCycleShape adm.occupancy admitted mirror ports)
    (cinZ x y z b) d bits agrees
  rw [pr₃, pb] at bc
  constructor
  · intro h
    have hf := family.mp h.family
    exact ⟨⟨h.variantBits, h.pos₀, h.pos₁, h.shouldBranch, h.added, hf.1,
      fun k _ _ => h.mirror k⟩, hf.2, address.mp h.address, bc.mp fun k _ => h.mirror k,
      h.ramRaRead.trans ramRead, ram.mp fun k _ => h.mirror k, h.ramRaVal.trans ramVal,
      h.inc.trans inc⟩
  · intro h
    refine ⟨address.mpr h.address, h.ramRaRead.trans ramRead.symm, h.ramRaVal.trans ramVal.symm,
      h.router.variantBits, h.router.pos₀, h.router.pos₁, h.router.shouldBranch,
      h.inc.trans inc.symm, h.router.added, family.mpr ⟨h.router.delta, h.endpoints⟩,
      fun k => ?_⟩
    by_cases hr : mirrorIndex (zicclsmCycleShape adm.occupancy admitted mirror ports).mirror k ∈
      ramMirrorChunks admitted
    · exact ram.mpr h.ramMirror k hr
    by_cases hb : mirrorIndex (zicclsmCycleShape adm.occupancy admitted mirror ports).mirror k ∈
      bytecodeMirrorChunks admitted
    · exact bc.mpr h.bytecodeMirror k hb
    exact h.router.mirror k hr hb

/-- **The claims of the mask-2 `reduce.cycles` that no stage of the tail leaves do not depend on
the memory stages**, as `routerCycleClaims_transport`: they read the slot point, `r₃`, the
router and added column claims of the tail input, and the untested mirror identities. -/
theorem zicclsmCommittedTailRouterClaims_transport {x : ZicclsmTailInput view adm.occupancy PortIn}
    {d : O.Data} {hs' : Bool} {a' w' wa' : ℕ} {y : ReadPortsOutput admitted hs a w}
    {y' : ReadPortsOutput admitted hs' a' w'} {z : ValuePortsOutput admitted wa}
    {z' : ValuePortsOutput admitted wa'}
    {b b' : ZicclsmCommittedOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field}
    (h : ZicclsmTailRouterClaims view (cinZ x y z b)
      x.delta d) :
    ZicclsmTailRouterClaims view (cinZ x y' z' b')
      x.delta d := by
  have px : (cinZ x y z b).base.x =
      (cinZ x y' z' b').base.x := rfl
  have pr : (cinZ x y z b).base.r₃ =
      (cinZ x y' z' b').base.r₃ := rfl
  have pc : (cinZ x y z b).base.claims =
      { (cinZ x y' z' b').base.claims with
        addressClaim := b.1.zBc
        ramRaRead := y.openings.values.ramRa
        ramRaVal := z.native.values.ramRa
        inc := z.native.values.inc } := rfl
  have pa : (cinZ x y z b).added =
      (cinZ x y' z' b').added := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, h.delta, fun k h₁ h₂ =>
    untestedMirror_transport _ _ d k px pr h₁ h₂ (h.mirror k h₁ h₂)⟩
  · have := h.variantBits
    rw [px, pr, pc] at this
    exact this
  · have := h.pos₀
    rw [px, pr, pc] at this
    exact this
  · have := h.pos₁
    rw [px, pr, pc] at this
    exact this
  · have := h.shouldBranch
    rw [pr, pc] at this
    exact this
  · have := h.added
    rw [pr, pa] at this
    exact this

end BinaryJoltQed.Piop.Stages
