import BinaryJoltQed.Piop.Stages.TailClaims
import BinaryJoltQed.Piop.Stages.M.Tail.Tail

/-!
# The claims that the stages of the RV64IM tail pass to each other

As for RV64I (`Stages/TailClaims.lean`), each stage of the tail leaves claims that a later stage
reads. Under RV64IM `memory.bytecode` reads the configured rows and outputs the record
reduction's reads, so three facts change.

* `memory.read` and `memory.value` state their register and store openings through the rows of
  the admitted program, and `memory.bytecode` reads them through the configured rows. The two
  agree when the configured register and store selectors are the admitted ones (`ReadRowsAgree`),
  and then a configured read or value term is the RV64I term (`configuredTrueValue_inl`).
* The address claim of `reduce.cycles` is the true address claim of the configured stage, with
  the `Advice` term in the router fold (`bytecodeAddressSum_mCycleInputOf`).
* The input claims of `reduce.cycles` are the claims that the earlier stages leave, the tensor
  claims included (`mCycleInputClaims_iff`).

## Main definitions

* `ReadRowsAgree`: the configured register and store selectors are those of the admitted rows.
* `MCycleClaimsOfMemory`: the input claims of `reduce.cycles`, sorted by the stage that leaves
  each.

## Main statements

* `configuredTrueValue_inl`: a configured read or value term is the RV64I term.
* `bytecodeAddressSum_mCycleInputOf`: the address sum of `reduce.cycles` is the configured true
  address claim.
* `mRouterCycleClaims_transport`: the router claims do not depend on the memory stages.
* `mCycleInputClaims_iff`: the input claims of `reduce.cycles` are the claims that the earlier
  stages leave.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {admitted : Admitted}

/-! ## The read and value terms on the configured rows -/

/-- **The configured register and store selectors are those of the admitted rows**: the
selectors `Rs1Ra`, `Rs2Ra`, `RdWa` and `Store` of the configured rows `native.pub` are those of
the admitted rows `admitted.pub`, through which `memory.read` and `memory.value` state their
openings (`trueValues`, `valueOpenings`). This is unproved here. In Rust these openings are
claims on the committed trace that `memory.bytecode` alone reduces to the program's rows, and
there is one set of rows
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:47-60`, the register selectors
that `memory.bytecode` reads;
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::batch_from_points`,
the rows it reads them on). The Lean read and value stages are those of RV64I and read the
admitted rows, so the RV64IM tail needs the two readings to agree. -/
def ReadRowsAgree (native : NativeConfiguration admitted) : Prop :=
  native.pub.rs1Ra = admitted.pub.rs1Ra ∧ native.pub.rs2Ra = admitted.pub.rs2Ra ∧
    native.pub.rdWa = admitted.pub.rdWa ∧ native.pub.store = admitted.pub.store

/-- **A configured read or value term is the RV64I term**, when the register and store selectors
agree: the true value of `Rs1Ra`, `Rs2Ra`, `RdWa` at `r₄` or `r₅`, or `Store` on the configured
rows is its true value on the admitted rows. -/
theorem configuredTrueValue_inl {native : NativeConfiguration admitted}
    (agree : ReadRowsAgree native) (x : ConfiguredBytecodeInput admitted Unit)
    (bits : BitTable admitted) {t : BytecodeTerm}
    (ht : t.group = some .read ∨ t.group = some .value) :
    configuredTrueValue native (rv64imAdvice native) x bits (.inl t) =
      termTrueValue x.base bits t := by
  obtain ⟨h₁, h₂, h₃, h₄⟩ := agree
  cases t
  case rs1Ra =>
    show ∑ k, mleAt (registerPoint x.base.aRam) (fun u => Tables.ofBool (native.pub.rs1Ra k u)) *
      bytecodeReadTable x.base bits .read k = _
    rw [h₁]
    rfl
  case rs2Ra =>
    show ∑ k, mleAt (registerPoint x.base.aRam) (fun u => Tables.ofBool (native.pub.rs2Ra k u)) *
      bytecodeReadTable x.base bits .read k = _
    rw [h₂]
    rfl
  case rdWaRead =>
    show ∑ k, mleAt (registerPoint x.base.aRam) (fun u => Tables.ofBool (native.pub.rdWa k u)) *
      bytecodeReadTable x.base bits .read k = _
    rw [h₃]
    rfl
  case rdWaWrite =>
    show ∑ k, mleAt (registerPoint x.base.aRam) (fun u => Tables.ofBool (native.pub.rdWa k u)) *
      bytecodeReadTable x.base bits .value k = _
    rw [h₃]
    rfl
  case store =>
    show ∑ k, Tables.ofBool (native.pub.store k) * bytecodeReadTable x.base bits .value k = _
    rw [h₄]
    rfl
  all_goals exact absurd ht (by decide)

/-! ## The claims of `reduce.cycles` -/

variable {O : OracleBundle} {bview : BridgeView O} {certificate : PointerCertificateView bview}
  {view : TableView bview.admitted O} {shape : CycleBatchShape bview.admitted}
  {logBits : ℕ} {levels : Integer.ExponentSchedule logBits} {otherCount : ℕ}
  (family : (Fin otherCount → TensorClaim view) → MRecordOutput bview certificate →
    Fin (familySize shape) → TensorClaim view)

/-- A sum over the five groups. -/
private theorem group_sum {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

/-- **The address sum of `reduce.cycles` is the configured true address claim**, when the
output of `memory.bytecode` keeps its input and `Bits₀` is the bit table `bits` read as field
elements: `∑_q eq(a_bc, q) ∑_j w(j) BcRa(q, j)` with `w(j) = ∑_e h_e E_e(j)` is
`∑_e h_e R̃_e(a_bc)`, since `R_e[q] = ∑_j E_e(j) BcRa(q, j)`. The folds `h_e` are those of the
configured stage, the `Advice` term in the router fold. -/
theorem bytecodeAddressSum_mCycleInputOf
    {x : MTailInput bview certificate view shape levels otherCount}
    {y : ReadStageOutput bview.admitted} {z : ValueOutput bview.admitted}
    {b : ConfiguredBytecodeOutput bview.admitted Unit × MRecordOutput bview certificate}
    {d : O.Data} {bits : BitTable bview.admitted} (hbits : tableBits view d = fieldTable bits)
    (keep : b.1.input = (mBytecodeInputOf x y z).1) :
    bytecodeAddressSum view shape (mCycleInputOf family x y z b) d =
      configuredTrueAddressClaim bview.bytecode (rv64imAdvice bview.bytecode) b.1.input b.1.γ
        b.1.aBc bits := by
  obtain ⟨⟨input, γ, aBc, zBc⟩, r⟩ := b
  dsimp only at keep
  subst keep
  have weight (j) : bytecodeWeight
      (mCycleInputOf family x y z (⟨(mBytecodeInputOf x y z).1, γ, aBc, zBc⟩, r)) j =
      ∑ e, configuredFold bview.bytecode (rv64imAdvice bview.bytecode) (mBytecodeInputOf x y z).1
        γ aBc e * Tables.bytecodeCycleWeight x.r₃ y.openings.r₄ z.r₅ e j := by
    rw [group_sum]
    simp only [bytecodeWeight, mCycleInputOf, mCycleRecordOf, pointOf_ofFn,
      Tables.bytecodeCycleWeight]
    rfl
  rw [bytecodeAddressSum, hbits, show pointOf (mCycleInputOf family x y z
    (⟨(mBytecodeInputOf x y z).1, γ, aBc, zBc⟩, r)).base.aBc = aBc from pointOf_ofFn _]
  simp only [weight, configuredTrueAddressClaim, BytecodeView.trueAddressClaim, configuredFold,
    BytecodeView.readTable, Tables.bytecodeWeighted, mleAt, Finset.sum_mul, Finset.mul_sum,
    mul_assoc]
  symm
  refine Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans ?_)
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- **The router claims of `reduce.cycles` do not depend on the memory stages**: they read the
slot point, `r₃`, the router claims and the added column claims of the tail input, and the
untested mirror identities, which read only `x_s` and `r₃` (`untestedMirror_transport`). So they
hold at the cycle input built from any outputs once they hold at the one built from some
outputs. -/
theorem mRouterCycleClaims_transport
    {x : MTailInput bview certificate view shape levels otherCount} {d : O.Data}
    {y y' : ReadStageOutput bview.admitted} {z z' : ValueOutput bview.admitted}
    {b b' : ConfiguredBytecodeOutput bview.admitted Unit × MRecordOutput bview certificate}
    (h : MRouterCycleClaims view shape (mCycleInputOf family x y z b) d) :
    MRouterCycleClaims view shape (mCycleInputOf family x y' z' b') d := by
  have px (y z b) : (mCycleInputOf family x y z b).base.x = Vector.ofFn x.x := rfl
  have pr (y z b) : (mCycleInputOf family x y z b).base.r₃ = Vector.ofFn x.r₃ := rfl
  have cv (y z b) : (mCycleInputOf family x y z b).base.claims.variantBits = x.variantBits := rfl
  have c₀ (y z b) : (mCycleInputOf family x y z b).base.claims.posRa0 = x.posRa0 := rfl
  have c₁ (y z b) : (mCycleInputOf family x y z b).base.claims.posRa1 = x.posRa1 := rfl
  have cs (y z b) : (mCycleInputOf family x y z b).base.claims.shouldBranch = x.shouldBranch :=
    rfl
  have ca (y z b) : (mCycleInputOf family x y z b).added = x.added := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, fun k h₁ h₂ => untestedMirror_transport _ _ d k
    ((px y z b).trans (px y' z' b').symm) ((pr y z b).trans (pr y' z' b').symm) h₁ h₂
    (h.mirror k h₁ h₂)⟩
  · simpa only [px, pr, cv] using h.variantBits
  · simpa only [px, pr, c₀] using h.pos₀
  · simpa only [px, pr, c₁] using h.pos₁
  · simpa only [pr, cs] using h.shouldBranch
  · simpa only [pr, ca] using h.added

variable (view shape) in
/-- **The input claims of `reduce.cycles`, sorted by the stage that leaves each**, at the cycle
input built from the tail input `x` and the outputs `y`, `z`, `b` of the memory stages, about the
bit table `bits`: the router claims (`MRouterCycleClaims`), the tensor claims, the address claim
and bytecode mirror claim of `memory.bytecode` (`ConfiguredBytecodePost`,
`BytecodeMirrorPending`), `RamRa` at `(a_ram, r₄)` and the RAM mirror claim of `memory.read`,
and `RamRa`, `Inc` at `r₅` of `memory.value`, as `CycleClaimsOfMemory` for RV64I. -/
structure MCycleClaimsOfMemory (x : MTailInput bview certificate view shape levels otherCount)
    (y : ReadStageOutput bview.admitted) (z : ValueOutput bview.admitted)
    (b : ConfiguredBytecodeOutput bview.admitted Unit × MRecordOutput bview certificate)
    (d : O.Data) (bits : BitTable bview.admitted) : Prop where
  /-- The router claims, the added column claims and the untested mirror identities. -/
  router : MRouterCycleClaims view shape (mCycleInputOf family x y z b) d
  /-- The tensor claims, the pointer claims among them. -/
  family : ∀ i, TensorClaimHolds view ((mCycleInputOf family x y z b).family i) d
  /-- The address claim of `memory.bytecode`. -/
  address : ConfiguredBytecodePost bview.bytecode (rv64imAdvice bview.bytecode) b.1 bits
  /-- The bytecode mirror claim at `r₃` and `a_bc`. -/
  bytecodeMirror : BytecodeMirrorPending bview.admitted x.r₃ b.1.aBc bits
  /-- `RamRa(a_ram, r₄)`, from `memory.read`. -/
  ramRaRead : y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
    (Tables.ramRa bview.admitted.widths (fieldTable bits))
  /-- The RAM mirror claim at `r₃` and `a_ram`, from `memory.read`. -/
  ramMirror : RamMirrorPending bview.admitted x.r₃ y.openings.aRam bits
  /-- `RamRa(a_ram, r₅)`, from `memory.value`. -/
  ramRaVal : z.values.ramRa = (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅).ramRa
  /-- `Inc(p, r₅)`, from `memory.value`. -/
  inc : z.values.inc = (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅).inc

/-- **The input claims of `reduce.cycles` are the claims that the earlier stages leave**, in both
directions, at the cycle input built from the outputs `y`, `z`, `b`, when `b` keeps its input
and the two readings of the committed data agree, as `cycleInputClaims_iff` for RV64I. The
address claim is the configured one (`bytecodeAddressSum_mCycleInputOf`). -/
theorem mCycleInputClaims_iff {x : MTailInput bview certificate view shape levels otherCount}
    {y : ReadStageOutput bview.admitted} {z : ValueOutput bview.admitted}
    {b : ConfiguredBytecodeOutput bview.admitted Unit × MRecordOutput bview certificate}
    {d : O.Data} {bits : BitTable bview.admitted} (agrees : tableBits view d = fieldTable bits)
    (keep : b.1.input = (mBytecodeInputOf x y z).1) :
    CycleInputClaims view shape (mCycleInputOf family x y z b) d ↔
      MCycleClaimsOfMemory view shape family x y z b d bits := by
  have pr₃ : pointOf (mCycleInputOf family x y z b).base.r₃ = x.r₃ := pointOf_ofFn _
  have pa : pointOf (mCycleInputOf family x y z b).base.aRam = y.openings.aRam := pointOf_ofFn _
  have pr₄ : pointOf (mCycleInputOf family x y z b).base.r₄ = y.openings.r₄ := pointOf_ofFn _
  have pr₅ : pointOf (mCycleInputOf family x y z b).base.r₅ = z.r₅ := pointOf_ofFn _
  have px : pointOf (mCycleInputOf family x y z b).base.x = x.x := pointOf_ofFn _
  have pb : pointOf (mCycleInputOf family x y z b).base.aBc = b.1.aBc := pointOf_ofFn _
  have ramRead : tableAt (pointOf (mCycleInputOf family x y z b).base.aRam)
      (pointOf (mCycleInputOf family x y z b).base.r₄)
        (Tables.ramRa bview.admitted.widths (tableBits view d)) =
      twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa bview.admitted.widths (fieldTable bits)) := by
    rw [pa, pr₄, agrees]
    rfl
  have ramVal : tableAt (pointOf (mCycleInputOf family x y z b).base.aRam)
      (pointOf (mCycleInputOf family x y z b).base.r₅)
        (Tables.ramRa bview.admitted.widths (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅).ramRa := by
    rw [pa, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have inc : tableAt (slice (pointOf (mCycleInputOf family x y z b).base.x) 0 6)
      (pointOf (mCycleInputOf family x y z b).base.r₅) (Tables.incTable (tableBits view d)) =
      (valueOpenings bits y.openings.aRam (slice x.x 0 6) z.r₅).inc := by
    rw [px, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have address : (mCycleInputOf family x y z b).base.claims.addressClaim =
      bytecodeAddressSum view shape (mCycleInputOf family x y z b) d ↔
        ConfiguredBytecodePost bview.bytecode (rv64imAdvice bview.bytecode) b.1 bits := by
    rw [bytecodeAddressSum_mCycleInputOf family agrees keep]
    exact Iff.rfl
  have ram := ramMirror_iff_pending view shape (mCycleInputOf family x y z b) d bits agrees
  rw [pr₃, pa] at ram
  have bc := bytecodeMirror_iff_pending view shape (mCycleInputOf family x y z b) d bits agrees
  rw [pr₃, pb] at bc
  constructor
  · intro h
    exact ⟨⟨h.variantBits, h.pos₀, h.pos₁, h.shouldBranch, h.added, fun k _ _ => h.mirror k⟩,
      h.family, address.mp h.address, bc.mp fun k _ => h.mirror k, h.ramRaRead.trans ramRead,
      ram.mp fun k _ => h.mirror k, h.ramRaVal.trans ramVal, h.inc.trans inc⟩
  · intro h
    refine ⟨address.mpr h.address, h.ramRaRead.trans ramRead.symm, h.ramRaVal.trans ramVal.symm,
      h.router.variantBits, h.router.pos₀, h.router.pos₁, h.router.shouldBranch,
      h.inc.trans inc.symm, h.router.added, h.family, fun k => ?_⟩
    by_cases hr : mirrorIndex shape.mirror k ∈ ramMirrorChunks bview.admitted
    · exact ram.mpr h.ramMirror k hr
    by_cases hb : mirrorIndex shape.mirror k ∈ bytecodeMirrorChunks bview.admitted
    · exact bc.mpr h.bytecodeMirror k hb
    exact h.router.mirror k hr hb

end BinaryJoltQed.Piop.Stages
