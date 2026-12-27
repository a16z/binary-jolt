import BinaryJoltQed.Piop.Stages.Zicclsm.CycleRouters
import BinaryJoltQed.Piop.Stages.Zicclsm.FrontCells
import BinaryJoltQed.Piop.Stages.Zicclsm.RankSide

/-!
# The tables of the hosted members of `router.cycles` under mask 2

The hosted members of `router.cycles` read, for each declared straddle family $P$, its live count
$L_P$ and cycle pointers $\sigma_P(g)$, the kind code $C(j)$ and lifted address $A(j)$ of every
cycle, the record-side code $c_g$ and lifted address $a_g$ of every rank, and the gather tables
$W^{tr}_P$, $V_P$ (`StraddleCycleTables`). This file builds them from the admitted instance
(`zicclsmLinkTables`), so that no table of `router.cycles` is a free parameter:

* the live count is the public census of the family and the pointer of rank $g$ is the cycle of
  its decoded row (`ZicclsmAdmitted.straddleRowsOf`), the record table that the key link reads
  (`Straddle.Table.records`);
* the code and the address of cycle $j$ are the kind code of the access of the row it fetches and
  its relative byte address $8 \cdot \mathrm{ramIndex} + (\mathrm{pos} \bmod 8)$, read from the
  bit table as in `Straddle.linkCycleOf`; the address is read at the bit point
  $r_{\mathrm{bit}}$ of `router.slots`, as Rust binds the address cell to the committed address
  columns with the word-lift weights of $r_{\mathrm{bit}}$
  (`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:175-196`);
* the record-side code and address are those of the decoded table (`Straddle.Table.recordCode`,
  `Straddle.Table.recordAddress`);
* the gather weight of $P$ at cycle $j$ is $(\lambda_P \omega_P(\cdot, j))^\sim(r_{\mathrm{bit}})$
  and its gather word is $\alpha\, S_P(\cdot, j)^\sim(r_{\mathrm{bit}})$, read from the value
  bind's draws (`zicclsmGatherWeight`, `zicclsmGatherWord`).

Both addresses are multilinear readings of word-bit tables at the bit point
(`zicclsmLinkBits`), so the agreement of ranks with cycles is a side family of `router.slots`
(`ZicclsmAddressBits.rankSide`).

## Main definitions

* `zicclsmCycleCode`, `zicclsmCycleAddress`: the key words of a cycle.
* `zicclsmGatherWeight`, `zicclsmGatherWord`: the gather tables.
* `zicclsmLinkTables`, `zicclsmLinkBits`: the tables of the hosted members and their address
  bits.
* `zicclsmIncCell`, `zicclsmNativeWord`: the gathered word from the routers' sent cells.
* `ZicclsmLinksValid`: every declared family's record table fits the trace.

## Main statements

* `zicclsmLinksValid_of_tablesValid`: the decoded tables in range give `ZicclsmLinksValid`.
* `zicclsmNativeWord_honest`: the routers' true cells give the true gathered word.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Piop.Straddle (Family Table kindCodeField)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {O : OracleBundle}

/-- The claims of `router.slots` with a family: a prefix output over the value bind's claims. -/
abbrev ZicclsmSlotsOut (adm : ZicclsmAdmitted) : Type :=
  SlotsPrefixOutput adm.layout.logT (ZicclsmFrontOut adm) F128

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

/-- **The kind code $C(j)$ of cycle `j`** under mask 2: the code of the access kind of the row
that cycle `j` fetches, zero for a row without RAM access and past the last cycle
(`Straddle.linkCycleOf`). -/
def zicclsmCycleCode (bits : adm.layout.BitTable) (j : ℕ) : F128 :=
  if hj : j < 2 ^ adm.layout.logT then
    match (Constraints.Run.laneRow zicclsmConfiguration bits adm.widths adm.pub
        ⟨j, hj⟩).accessKind zicclsmConfiguration with
    | some kind => kindCodeField kind
    | none => 0
  else 0

/-- **The relative RAM byte address of cycle `j`**: $8 \cdot \mathrm{ramIndex} +
(\mathrm{pos} \bmod 8)$ from the cycle's trace row, zero past the last cycle
(`Straddle.linkCycleOf`). -/
def zicclsmCycleAddress (bits : adm.layout.BitTable) (j : ℕ) : BitVec 64 :=
  if hj : j < 2 ^ adm.layout.logT then
    ((laneParts bits adm.widths ⟨j, hj⟩).ramIndex <<< 3) ^^^
      (((laneParts bits adm.widths ⟨j, hj⟩).pos.zeroExtend 64) &&& 7#64)
  else 0

/-- The decoded table of the family of a declared slot at committed data `d`. -/
abbrev zicclsmSlotTable (s : OccupiedSlot adm.occupancy) (d : O.Data) : Table (slotFamily s.1) :=
  adm.table (slotFamily s.1) (adm.straddleRowsOf view d (slotFamily s.1))

/-- **The record address bits of rank `g`**: the word bits of $8A_g$ plus those of the class
offset $o$, zero off the live prefix, so that their reading at a bit point is the record-side
lifted address (`Straddle.Table.recordAddress`). -/
def zicclsmRecordBits (s : OccupiedSlot adm.occupancy) (d : O.Data) (g : ℕ) :
    Fin (2 ^ 6) → F128 :=
  fun b => (((zicclsmSlotTable adm view s d).pairAt g).map fun pair =>
    Tables.wordBit (BitVec.ofNat 64 (8 * ((zicclsmSlotTable adm view s d).row g).baseWord)) b +
      Tables.wordBit (BitVec.ofNat 64 pair.offset) b).getD 0

/-- **The tables of the hosted members of `router.cycles`** under mask 2, built from the public
census, the decoded straddle rows, the bit table and the value bind's draws. -/
def zicclsmLinkTables :
    StraddleCycleTables O (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT where
  live s _ := (adm.census (slotFamily s.1)).live
  pointer s d g := (adm.straddleRowsOf view d (slotFamily s.1) g).cycle
  code d j := zicclsmCycleCode adm (bitsOf d) j
  address y d j := lift (zicclsmCycleAddress adm (bitsOf d) j) y.bitPoint
  recordCode s d g := (zicclsmSlotTable adm view s d).recordCode g
  recordAddress s y d g := (zicclsmSlotTable adm view s d).recordAddress y.bitPoint g
  gatherWeight := zicclsmGatherWeight adm view bitsOf
  gatherWord := zicclsmGatherWord adm view bitsOf

/-- The multilinear reading of a word's bits at a bit point is its lift. -/
private theorem mleAt_wordBit_eq_lift (U : BitVec 64) (p : Fin 6 → F128) :
    mleAt p (Tables.wordBit (R := F128) U) = lift U p := by
  simp only [EvalContext.mleAt, lift, Tables.wordBit, Tables.ofBool]

/-- **The addresses of the hosted members are word-bit tables read at the bit point.** -/
def zicclsmLinkBits : ZicclsmAddressBits (zicclsmLinkTables adm view bitsOf) where
  cycle d j b := Tables.wordBit (zicclsmCycleAddress adm (bitsOf d) j) b
  record := zicclsmRecordBits adm view
  address_eq _ _ _ := (mleAt_wordBit_eq_lift _ _).symm
  recordAddress_eq s y d g := by
    change Table.recordAddress _ _ _ = _
    unfold Table.recordAddress zicclsmRecordBits
    cases (zicclsmSlotTable adm view s d).pairAt g with
    | none => exact (mleAt_const _ 0).symm
    | some pair =>
      dsimp only [Option.map_some, Option.getD_some]
      rw [mleAt_add, mleAt_wordBit_eq_lift, mleAt_wordBit_eq_lift]

/-! ## The gathered words from the routers' cells -/

/-- **The `Inc` cell that the load family's source reads**: for slot `false`, the router's `Inc`
cell, which the routers send exactly when the load family is declared; zero for slot `true`.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:328-334` (`RdOut` with no column read is
`rd_pre_value + inc`, an error when `inc` is absent) -/
def zicclsmIncCell (v : (zicclsmCycleConfig adm.occupancy).Cell → F128) : Bool → F128
  | false => if h : adm.occupancy.hasLoad = true then v (.inr (.inr ⟨(), h⟩)) else 0
  | true => 0

/-- **The gathered word that the gather terminal computes from the routers' sent cells** `v`, for
a declared slot: $\alpha\,(\mathrm{RdPre}(r_3) + \mathrm{Inc}(r_3))$ for the load family, whose
source is `RdOut`, and $\alpha\,\mathrm{RdPre}(r_3)$ for the store family, whose source is
`RdPreValue`. Rust pairs each pushed weight with `α` times the source that
`SourceId::native_value` reads from `RouterCycleValues`, and sends no word of its own.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:165-174` and
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:316,328-334` -/
def zicclsmNativeWord (y : ZicclsmSlotsOut adm)
    (v : (zicclsmCycleConfig adm.occupancy).Cell → F128) (s : OccupiedSlot adm.occupancy) : F128 :=
  y.alpha * (v (.inl (.word 2)) + zicclsmIncCell adm v s.1)

/-- The word-bit point of a slots output is the slice $x_{0:6}$ of its slot point. -/
private theorem bitPoint_eq_slice (y : ZicclsmSlotsOut adm) : y.bitPoint = slice y.x 0 6 := by
  funext i
  have h : 0 + i.val < 17 := by omega
  simp only [SlotsPrefixOutput.bitPoint, slice, EvalContext.coord, h, dite_true]
  exact congrArg y.x (Fin.ext (Nat.zero_add _).symm)

/-- The trace source of a family at a cycle, read at the word bits `p`: `RdPre` at `p`, plus
`Inc` at `p` for the load family. -/
private theorem mleAt_straddleSource (d : O.Data) (family : Family) (p : Fin 6 → F128)
    (j : Fin (2 ^ adm.layout.logT)) :
    mleAt p (fun b : Fin (2 ^ 6) => straddleSource adm bitsOf d family j b) =
      mleAt p (fun b : Fin 64 => Tables.rdPre adm.widths (bitsField (bitsOf d)) adm.pub b j) +
        if family = .load then
          mleAt p (fun b : Fin 64 => Tables.incTable (bitsField (bitsOf d)) b j) else 0 := by
  split_ifs with hf
  · rw [← mleAt_add]
    refine congrArg (mleAt p) (funext fun b => ?_)
    rw [straddleSource, dite_eq_left ⟨j.isLt, b.isLt⟩, ite_eq_left hf]
    rfl
  · rw [add_zero]
    refine congrArg (mleAt p) (funext fun b => ?_)
    rw [straddleSource, dite_eq_left ⟨j.isLt, b.isLt⟩, ite_eq_right hf, add_zero]
    rfl

/-- **The routers' true cells give the true gathered word**: at the cells of the decoded rows at
the slot point `x` of `y` and a cycle point `r`, `zicclsmNativeWord` is $V_P(r)$, the gather word
`zicclsmGatherWord` read at `r`. The routers read `RdPre` and `Inc` at $x_{0:6}$, which is the
bit point at which the value bind gathers the trace source. -/
theorem zicclsmNativeWord_honest (y : ZicclsmSlotsOut adm) (d : O.Data)
    (r : Fin adm.layout.logT → F128) (s : OccupiedSlot adm.occupancy) :
    zicclsmNativeWord adm y
        (fun k => mleAt r (zicclsmCellTable adm (bitsOf d) (zicclsmReadingOf adm view d) y.x k))
        s =
      mleAt r (cycleTable adm.layout.logT (zicclsmGatherWord adm view bitsOf s y d)) := by
  rw [zicclsmGatherWord, cycleTable_ofCycles, mleAt_const_mul, zicclsmNativeWord]
  refine congrArg (y.alpha * ·) ?_
  obtain ⟨b, hb⟩ := s
  cases b with
  | false =>
    obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp (show adm.occupancy.load.isSome = true from hb)
    have hL : adm.occupancy.hasLoad = true := hb
    have hw : valueBindTraceWord adm view bitsOf adm.occupancy.load adm.occupancy.store false d
        y.bitPoint = traceGatherWord (loadCells adm view bitsOf m) d y.bitPoint := by
      rw [hm]
      cases adm.occupancy.store <;> rfl
    rw [hw, zicclsmIncCell, dite_eq_left hL, ← mleAt_add]
    refine congrArg (mleAt r) (funext fun j => ?_)
    change _ = mleAt y.bitPoint (fun b : Fin (2 ^ 6) => straddleSource adm bitsOf d .load j b)
    rw [mleAt_straddleSource, ite_eq_left rfl, bitPoint_eq_slice]
    rfl
  | true =>
    obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp (show adm.occupancy.store.isSome = true from hb)
    have hw : valueBindTraceWord adm view bitsOf adm.occupancy.load adm.occupancy.store true d
        y.bitPoint = traceGatherWord (storeCells adm view bitsOf m) d y.bitPoint := by
      rw [hm]
      cases adm.occupancy.load <;> rfl
    rw [hw, zicclsmIncCell, add_zero]
    refine congrArg (mleAt r) (funext fun j => ?_)
    change _ = mleAt y.bitPoint (fun b : Fin (2 ^ 6) => straddleSource adm bitsOf d .store j b)
    rw [mleAt_straddleSource, ite_eq_right (by decide), add_zero, bitPoint_eq_slice]
    rfl

/-- **Every declared family's record table fits the trace**: each live pointer names a cycle and
the live count is at most $2^{m_P}$ (`StraddleCycleTables.LinkValid`). The link draw of
`router.cycles` is sound for a family whose table fits. -/
def ZicclsmLinksValid (d : O.Data) : Prop :=
  ∀ s, (zicclsmLinkTables adm view bitsOf).LinkValid s d

/-- The family of a declared slot is declared at the slot's record dimension. -/
theorem zicclsmSlot_records_eq {occ : ZicclsmOccupancy} (s : OccupiedSlot occ) :
    occ.records (slotFamily s.1) = some (occ.dim s.1) := by
  obtain ⟨b, hb⟩ := s
  have key : occ.slot b = some (occ.dim b) := by
    show occ.slot b = some ((occ.slot b).getD 0)
    cases h : occ.slot b with
    | none => rw [h] at hb; exact absurd hb Bool.false_ne_true
    | some m => rfl
  cases b <;> exact key

/-- **The decoded tables in range give the fitting record tables**: a live record's cycle is a
cycle of the trace (`StraddleTablesValid`) and a declared table has $L \le R \le 2^{m}$
(`ZicclsmAdmitted.ranks_le`). -/
theorem zicclsmLinksValid_of_tablesValid (d : O.Data)
    (h : StraddleTablesValid adm (adm.straddleRowsOf view d)) :
    ZicclsmLinksValid adm view bitsOf d :=
  fun s => ⟨fun g hg => (h _ _ (zicclsmSlot_records_eq s) g hg).1,
    (adm.ranks_le _ _ (zicclsmSlot_records_eq s)).1.trans
      (adm.ranks_le _ _ (zicclsmSlot_records_eq s)).2⟩

end BinaryJoltQed.Piop.Stages
