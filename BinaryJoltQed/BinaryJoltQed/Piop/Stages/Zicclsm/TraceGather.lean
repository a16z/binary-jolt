import BinaryJoltQed.Piop.Stages.Zicclsm.FrontCells
import BinaryJoltQed.Piop.Stages.Zicclsm.FrontChain

/-!
# The gather tables of `router.cycles` read from the value bind

With a declared straddle family, `router.slots` leaves the pending cycle claim
$\mathrm{residual} + c_{\mathrm{mem}} = \alpha\, G_T(r_{\mathrm{bit}})$, and the gather member of
`router.cycles` reduces it as $\sum_P \sum_j W^{tr}_P(j)\,V_P(j)$ over the cycles $j$
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-650`). The front chain is certified once
the tables $W^{tr}_P$ and $V_P$ of `router.cycles` make that sum the claim of `router.slots`
(`ZicclsmFrontParams.GatherTablesRead`). This file builds these tables from the value bind, as
Rust does, and proves that property.

The trace gather of family $P$ in `router.slots` is
$\sum_j (\lambda_P \omega_P(\cdot, j))^\sim(r_{\mathrm{bit}})\,
S_P(\cdot, j)^\sim(r_{\mathrm{bit}})$ (`Zicclsm.GatherPolys.eval_step_trace`): $\omega_P$ is the
gather weight of the value point $z_P$ that the value bind draws, $\lambda_P$ the family's trace
coefficient and $S_P$ its trace source
(`RdOut` for loads, `RdPreValue` for stores), indexed by word bit and cycle. Rust pairs each
source's pushed weight with $\alpha$ times the source at $r_{\mathrm{bit}}$
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs`, lines 147-177), so here

* the gather weight of $P$ at cycle $j$ is $W^{tr}_P(j) = (\lambda_P \omega_P(\cdot, j))^\sim
  (r_{\mathrm{bit}})$, which reads the value point and the coefficients of the value bind and the
  bit point of `router.slots`;
* the gather word of $P$ at cycle $j$ is $V_P(j) = \alpha\, S_P(\cdot, j)^\sim(r_{\mathrm{bit}})$.

The scaling by $\beta_P$ that `Straddles::bind` applies afterwards
(`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind`, lines 326-345)
belongs to the bind draw of `router.cycles`, not to these tables.

## Main definitions

* `Zicclsm.valueBindTraceWeight`, `Zicclsm.valueBindTraceWord`: the pushed weight and the source
  at the bit point of each family after the value bind, zero for an undeclared family.
* `zicclsmGatherWeight`, `zicclsmGatherWord`: the gather tables of `router.cycles`.
* `ZicclsmFrontParams.withGathers`: the front parameters with these gather tables.

## Main statements

* `Zicclsm.eval_valueBindPolys_trace`: the trace gathers at the bit point are the sum over the
  families and the cycles of weight times source.
* `ZicclsmFrontParams.gatherTablesRead_of_eq`: these tables satisfy `GatherTablesRead`.
* `frontChainZicclsm_cert_withGathers`: the front chain at the cells of the admitted instance and
  these tables is certified, with no premise.

## Scope

`withGathers` fixes only the two gather tables. The other tables of the hosted members of
`router.cycles` stay arbitrary fields of `p.D`: the live count, the pointer, the cycle code, the
record code, the address and the record address (`StraddleCycleTables`). `ZicclsmAddressBits`
only says that the addresses are word-bit tables read at the bit point; nothing here ties these
tables to the admitted census or to the decoded cells. The certificate with no premise is
therefore a statement about the abstract stage for every choice of these tables, not the
agreement of every admitted live rank with its cycle: with `D.live = 0`, for instance, the rank
side family is zero and no rank is checked (`ZicclsmAddressBits.rankSide`). Constructing these
tables from the admitted placement, census and committed data, with their agreement proved, is
open.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle}

/-- **A sum over the declared slots** is the sum over both slots of a function that vanishes on
the undeclared ones. -/
theorem StraddlePort.OccupiedSlot.sum_val_eq {M : Type} [AddCommMonoid M] (occ : ZicclsmOccupancy)
    (f : Bool → M) (h : ∀ s, (occ.slot s).isSome = false → f s = 0) :
    ∑ s : OccupiedSlot occ, f s.1 = ∑ s, f s := by
  rw [← Fintype.sum_subtype_add_sum_subtype (fun s => (occ.slot s).isSome = true) f,
    Fintype.sum_eq_zero (fun s : {s // ¬ (occ.slot s).isSome = true} => f s.1)
      (fun s => h s.1 (Bool.eq_false_iff.mpr s.2)), add_zero]
  rfl

namespace Zicclsm

/-- A table on the $2^t$ cycles as a table on the naturals, zero past the last cycle. -/
def ofCycles {t : ℕ} (f : Fin (2 ^ t) → F128) : ℕ → F128 :=
  fun j => if h : j < 2 ^ t then f ⟨j, h⟩ else 0

theorem cycleTable_ofCycles {t : ℕ} (f : Fin (2 ^ t) → F128) : cycleTable t (ofCycles f) = f :=
  funext fun j => by simp only [cycleTable, ofCycles, j.isLt, dite_true]

section Family

variable {X : Type} {n e : ℕ} {T : O.Data → Fin (3 + e) → Fin (2 ^ n) → F128}
  (F : FamilyCells O n e T)

/-- **The pushed trace weight of a family at source index `k`**: the gather weight
$\omega(\cdot, k)$ of the value point $z_P$, times the trace coefficient $\lambda_P$, read at the
bit point `r` (`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::draw`,
lines 153-175). -/
def traceGatherWeight (y : Gathered X n e) (d : O.Data) (r : Fin 6 → F128) (k : F.KT) : F128 :=
  mleAt r fun b => y.value 0 * cellWeight y.claims.claims.value (F.traceCell d) b k

/-- **The trace source of a family at source index `k`**, read at the bit point `r`
(`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::trace_source`, lines 144-150). -/
def traceGatherWord (d : O.Data) (r : Fin 6 → F128) (k : F.KT) : F128 :=
  mleAt r fun b => F.traceSource d b k

end Family

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable) {X : Type}

/-- **The pushed trace weight of slot `s` after the value bind**, on the cycles: that of the load
family for slot `false` and of the store family for slot `true`, with the draws of that family,
and zero when the slot is not declared. -/
def valueBindTraceWeight : (load store : Option ℕ) → Bool → ValueBindOut X load store →
    O.Data → (Fin 6 → F128) → Fin (2 ^ adm.layout.logT) → F128
  | none, none, _, _, _, _ => 0
  | some m, none, false, y, d, r => traceGatherWeight (loadCells adm view bitsOf m) y d r
  | some _, none, true, _, _, _ => 0
  | none, some _, false, _, _, _ => 0
  | none, some m, true, y, d, r => traceGatherWeight (storeCells adm view bitsOf m) y d r
  | some m, some _, false, y, d, r =>
    traceGatherWeight (loadCells adm view bitsOf m)
      (show Gathered (Gathered X (m + 6) 0) _ 1 from y).claims.claims.claims d r
  | some _, some m, true, y, d, r => traceGatherWeight (storeCells adm view bitsOf m) y d r

/-- **The trace source of slot `s`**, on the cycles at the bit point: `RdOut` for the load family
and `RdPreValue` for the store family, zero when the slot is not declared. -/
def valueBindTraceWord : (load store : Option ℕ) → Bool → O.Data → (Fin 6 → F128) →
    Fin (2 ^ adm.layout.logT) → F128
  | some m, _, false, d, r => traceGatherWord (loadCells adm view bitsOf m) d r
  | none, _, false, _, _ => 0
  | _, some m, true, d, r => traceGatherWord (storeCells adm view bitsOf m) d r
  | _, none, true, _, _ => 0

/-- **An undeclared slot has no trace weight.** -/
theorem valueBindTraceWeight_eq_zero (occ : ZicclsmOccupancy) (s : Bool)
    (hs : (occ.slot s).isSome = false) (y : ValueBindOut X occ.load occ.store) (d : O.Data)
    (r : Fin 6 → F128) : valueBindTraceWeight adm view bitsOf occ.load occ.store s y d r = 0 := by
  obtain ⟨load, store⟩ := occ
  cases load <;> cases store <;> cases s <;>
    first
    | rfl
    | (simp only [ZicclsmOccupancy.slot, Option.isSome_some, Bool.true_eq_false] at hs)

/-- **The trace gathers after the value bind at the bit point `r`**: the trace gathers before it
plus, for each declared family and each cycle, the pushed weight times the source. -/
theorem eval_valueBindPolys_trace {A : GatherAcc O X} (P : GatherPolys A) :
    ∀ (load store : Option ℕ) (y : ValueBindOut X load store) (d : O.Data) (r : Fin 6 → F128),
      MvPolynomial.eval r ((valueBindPolys (loadValueTables adm view bitsOf)
          (storeValueTables adm view bitsOf) P (loadCells adm view bitsOf)
          (storeCells adm view bitsOf) load store).trace y d) =
        MvPolynomial.eval r (P.trace y.base d) + ∑ s : Bool, ∑ j,
          valueBindTraceWeight adm view bitsOf load store s y d r j *
            valueBindTraceWord adm view bitsOf load store s d r j
  | none, none, y, d, r => by
    simp only [valueBindPolys, ValueBindOut.base, valueBindTraceWeight, Pi.zero_apply, zero_mul,
      Finset.sum_const_zero, add_zero]
  | some m, none, y, d, r => by
    refine (GatherPolys.eval_step_trace P (loadCells adm view bitsOf m) y d r).trans ?_
    rw [Fintype.sum_bool]
    simp only [valueBindTraceWeight, Pi.zero_apply, zero_mul, Finset.sum_const_zero, zero_add]
    rfl
  | none, some m, y, d, r => by
    refine (GatherPolys.eval_step_trace P (storeCells adm view bitsOf m) y d r).trans ?_
    rw [Fintype.sum_bool]
    simp only [valueBindTraceWeight, Pi.zero_apply, zero_mul, Finset.sum_const_zero, add_zero]
    rfl
  | some mL, some mS, y, d, r => by
    refine (GatherPolys.eval_step_trace (P.step (loadCells adm view bitsOf mL))
      (storeCells adm view bitsOf mS) y d r).trans ?_
    rw [GatherPolys.eval_step_trace P (loadCells adm view bitsOf mL), Fintype.sum_bool, add_assoc,
      add_comm (∑ _, _ * _) (∑ _, _ * _)]
    rfl

end Zicclsm

open Zicclsm

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The gather weight of `router.cycles`** for a declared slot, at a slots output `y`:
$W^{tr}_P(j) = (\lambda_P \omega_P(\cdot, j))^\sim(r_{\mathrm{bit}})$, from the value point and
coefficients that the value bind drew and the bit point of `router.slots`
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs`, lines 147-177, the
proof's pushed weight). -/
def zicclsmGatherWeight (s : OccupiedSlot adm.occupancy) (y : ZicclsmSlotsOut adm)
    (d : O.Data) : ℕ → F128 :=
  ofCycles (valueBindTraceWeight adm view bitsOf adm.occupancy.load adm.occupancy.store s.1
    y.input.gathers d y.bitPoint)

/-- **The gather word of `router.cycles`** for a declared slot, at a slots output `y`:
$V_P(j) = \alpha\, S_P(\cdot, j)^\sim(r_{\mathrm{bit}})$, the gathers' coefficient times the
family's trace source at the bit point
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::cycle_pairs`, lines 147-177,
`domain.scale(&source, alpha)`). -/
def zicclsmGatherWord (s : OccupiedSlot adm.occupancy) (y : ZicclsmSlotsOut adm)
    (d : O.Data) : ℕ → F128 :=
  ofCycles fun j => y.alpha *
    valueBindTraceWord adm view bitsOf adm.occupancy.load adm.occupancy.store s.1 d y.bitPoint j

variable {adm} {a : ℕ} (p : ZicclsmFrontParams adm O a)

/-- **The gather tables read from the value bind are the value bind's**: when the gather tables
of `D` are `zicclsmGatherWeight` and `zicclsmGatherWord`, the cycle sum that the gather member of
`router.cycles` reduces is $\alpha\, G_T(r_{\mathrm{bit}})$ for the gathers of `router.slots` at
the cells of the admitted instance. -/
theorem ZicclsmFrontParams.gatherTablesRead_of_eq
    (weight : p.D.gatherWeight = zicclsmGatherWeight adm view bitsOf)
    (word : p.D.gatherWord = zicclsmGatherWord adm view bitsOf) :
    p.GatherTablesRead (zicclsmFrontPolys adm view bitsOf (loadCells adm view bitsOf)
      (storeCells adm view bitsOf)).slotGathers := by
  intro y d
  rw [weight, word]
  simp only [zicclsmGatherWeight, zicclsmGatherWord, cycleTable_ofCycles]
  dsimp only [zicclsmFrontPolys, GatherPolys.slotGathers]
  rw [eval_valueBindPolys_trace]
  dsimp only [GatherPolys.start]
  rw [map_zero, zero_add, Finset.mul_sum]
  refine (OccupiedSlot.sum_val_eq adm.occupancy (fun s => ∑ j,
      valueBindTraceWeight adm view bitsOf _ _ s y.input.gathers d y.bitPoint j *
        (y.alpha * valueBindTraceWord adm view bitsOf _ _ s d y.bitPoint j))
      fun s hs => ?_).trans (Finset.sum_congr rfl fun s _ => ?_)
  · simp only [valueBindTraceWeight_eq_zero adm view bitsOf _ s hs, Pi.zero_apply, zero_mul,
      Finset.sum_const_zero]
  · rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _

/-- **The front parameters with the gather tables read from the value bind**: `D` keeps its
record and address tables and takes `zicclsmGatherWeight` and `zicclsmGatherWord` as its gather
tables. The live count, pointer, code, record code, address and record address of `D` stay as
`p` gives them, unconstrained by the admitted census. -/
def ZicclsmFrontParams.withGathers : ZicclsmFrontParams adm O a :=
  { p with
    D := { p.D with
      gatherWeight := zicclsmGatherWeight adm view bitsOf
      gatherWord := zicclsmGatherWord adm view bitsOf }
    bits := ⟨p.bits.cycle, p.bits.record, p.bits.address_eq, p.bits.recordAddress_eq⟩ }

/-- **The front parameters with the gather tables read from the value bind satisfy
`GatherTablesRead`**. -/
theorem ZicclsmFrontParams.gatherTablesRead_withGathers :
    (p.withGathers view bitsOf).GatherTablesRead (zicclsmFrontPolys adm view bitsOf
      (loadCells adm view bitsOf) (storeCells adm view bitsOf)).slotGathers :=
  (p.withGathers view bitsOf).gatherTablesRead_of_eq view bitsOf rfl rfl

/-- **The front chain of the `RV64I_Zicclsm` verifier is certified**, with no premise, at the
cells of the admitted instance and the gather tables read from the value bind, for every choice
of the remaining tables of `p.D` (live count, pointer, codes and addresses), which this statement
does not tie to the admitted census. -/
theorem frontChainZicclsm_cert_withGathers :
    (frontChainZicclsm (p.withGathers view bitsOf) view bitsOf (loadCells adm view bitsOf)
      (storeCells adm view bitsOf)).Cert :=
  frontChainZicclsm_cert _ view bitsOf _ _ fun _ => p.gatherTablesRead_withGathers view bitsOf

end BinaryJoltQed.Piop.Stages
