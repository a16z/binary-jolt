import BinaryJoltQed.Piop.Stages.Zicclsm.FrontCells
import BinaryJoltQed.Piop.Stages.Zicclsm.FrontChain

/-!
# The gather tables of `router.cycles` read from the value bind

With a declared straddle family, `router.slots` leaves the pending cycle claim
$\mathrm{residual} + c_{\mathrm{mem}} = \alpha\, G_T(r_{\mathrm{bit}})$, and the gather member of
`router.cycles` reduces it as $\sum_P \sum_j W^{tr}_P(j)\,V_P(j)$ over the cycles $j$
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-650`). The front chain is certified once
the tables $W^{tr}_P$ and $V_P$ of `router.cycles` make that sum the claim of `router.slots`
(`ZicclsmGatherTablesRead`). The tables `zicclsmGatherWeight` and `zicclsmGatherWord` read the
value bind, as Rust does; this file proves that property.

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

## Main statements

* `Zicclsm.eval_valueBindPolys_trace`: the trace gathers at the bit point are the sum over the
  families and the cycles of weight times source.
* `zicclsmGatherTablesRead_cells`: the gather tables (`zicclsmGatherWeight`, `zicclsmGatherWord`)
  satisfy `ZicclsmGatherTablesRead`.
* `frontChainZicclsm_cert_cells`: the front chain at the cells of the admitted instance is
  certified, with no premise.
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

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable) {X : Type}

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

/-- **The gather tables read from the value bind are the value bind's**: with the gather tables
`zicclsmGatherWeight` and `zicclsmGatherWord`, the cycle sum that the gather member of
`router.cycles` reduces is $\alpha\, G_T(r_{\mathrm{bit}})$ for the gathers of `router.slots` at
the cells of the admitted instance. -/
theorem zicclsmGatherTablesRead_cells :
    ZicclsmGatherTablesRead view bitsOf (zicclsmFrontPolys adm view bitsOf
      (loadCells adm view bitsOf) (storeCells adm view bitsOf)).slotGathers := by
  intro y d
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

variable {adm} (p : ZicclsmFrontParams adm O)

/-- **The front chain of the `RV64I_Zicclsm` verifier is certified**, with no premise, at the
cells of the admitted instance. Every table of `router.cycles` is read from the admitted
instance (`zicclsmLinkTables`): the live counts from the census, the pointers and record keys
from the decoded rows, the cycle keys from the bit table and the gather tables from the value
bind. -/
theorem frontChainZicclsm_cert_cells :
    (frontChainZicclsm p view bitsOf (loadCells adm view bitsOf)
      (storeCells adm view bitsOf)).Cert :=
  frontChainZicclsm_cert p view bitsOf _ _ fun _ => zicclsmGatherTablesRead_cells adm view bitsOf

end BinaryJoltQed.Piop.Stages
