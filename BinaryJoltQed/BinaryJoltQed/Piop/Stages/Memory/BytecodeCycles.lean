import BinaryJoltQed.Piop.Stages.Cycles.Reduce
import BinaryJoltQed.Piop.Stages.Memory.Bytecode

/-!
# From `memory.bytecode` to the address claim of `reduce.cycles`

`memory.bytecode` leaves the address claim `z_bc = ∑_e h_e R̃_e(a_bc)` (`BytecodePost`), and the
verifier passes `z_bc`, `a_bc`, the folds `h_e` and the cycle points to `reduce.cycles`, whose
input claim `CycleInputClaims.address` states `z_bc = ∑_q eq(a_bc, q) ∑_j w(j) BcRa(q, j)` with
the cycle weight `w(j) = ∑_e h_e E_e(j)` (`bytecodeWeight`). This file proves that the first
gives the second when the cycle record carries the output of `memory.bytecode`
(`BytecodeFeeds`) and the committed bit table is `Bits₀`. It covers the RV64I public program
only.

## Main definitions

* `BytecodeFeeds`: the cycle record carries the output of `memory.bytecode`.

## Main statements

* `addressClaim_of_bytecodePost`: the true address claim of `memory.bytecode` is the address
  claim of `CycleInputClaims`.

## References

* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs`: `Output` (lines 48-57)
  holds the address point and claim, and `finish` (lines 296-323) computes the folds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {admitted : Admitted} {O : OracleBundle}

/-- **The cycle record carries the output `y` of `memory.bytecode`**: its cycle points and
address point are those of `y`, its folds are `h_e = bytecodeFold` at `a_bc` in the group order
router, read, value, entry, next, and its address claim is `z_bc`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 48-57) and
`finish` (lines 296-323) -/
structure BytecodeFeeds (y : BytecodeOutput admitted) (record : CycleRecord admitted) : Prop where
  /-- The router cycle point `r₃`. -/
  r₃ : pointOf record.r₃ = y.input.r₃
  /-- The read cycle point `r₄`. -/
  r₄ : pointOf record.r₄ = y.input.r₄
  /-- The value cycle point `r₅`. -/
  r₅ : pointOf record.r₅ = y.input.r₅
  /-- The address point `a_bc`. -/
  aBc : pointOf record.aBc = y.aBc
  /-- The folds `h_e`. -/
  folds : record.folds = #v[bytecodeFold y.input y.γ y.aBc .router,
    bytecodeFold y.input y.γ y.aBc .read, bytecodeFold y.input y.γ y.aBc .value,
    bytecodeFold y.input y.γ y.aBc .entry, bytecodeFold y.input y.γ y.aBc .next]
  /-- The address claim `z_bc`. -/
  address : record.claims.addressClaim = y.z

/-- A sum over the five groups. -/
private theorem group_sum {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

variable (view : TableView admitted O) (shape : CycleBatchShape admitted)

/-- **The true address claim of `memory.bytecode` is the address claim of `CycleInputClaims`**
(RV64I public program): when the cycle record carries the output `y` and the committed bit table
is `Bits₀`, `z_bc = ∑_e h_e R̃_e(a_bc)` is `∑_q eq(a_bc, q) ∑_j w(j) BcRa(q, j)`, since
`R_e[q] = ∑_j E_e(j) BcRa(q, j)` and `w(j) = ∑_e h_e E_e(j)`. -/
theorem addressClaim_of_bytecodePost (x : CycleInput view shape) (d : O.Data)
    (bits : BitTable admitted) (hbits : tableBits view d = fieldTable bits)
    (y : BytecodeOutput admitted) (feeds : BytecodeFeeds y x.base) (post : BytecodePost y bits) :
    x.base.claims.addressClaim = bytecodeAddressSum view shape x d := by
  have weight (j) : bytecodeWeight x j = ∑ e, bytecodeFold y.input y.γ y.aBc e *
      Tables.bytecodeCycleWeight y.input.r₃ y.input.r₄ y.input.r₅ e j := by
    rw [group_sum]
    simp only [bytecodeWeight, feeds.folds, ← feeds.r₃, ← feeds.r₄, ← feeds.r₅,
      Tables.bytecodeCycleWeight]
    rfl
  rw [feeds.address, post, honestAddressClaim, bytecodeAddressSum, hbits, feeds.aBc]
  simp only [weight, readTable, Tables.bytecodeWeighted, mleAt, Finset.sum_mul, Finset.mul_sum,
    mul_assoc]
  exact Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _))

end BinaryJoltQed.Piop.Stages
