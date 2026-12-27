import BinaryJoltQed.Piop.Stages.M.Outer.Batch
import BinaryJoltQed.Piop.Stages.ScopeBlock
import BinaryJoltQed.Piop.Stages.Zicclsm.CyclesConcrete
import BinaryJoltQed.Piop.Stages.Zicclsm.FoldSeam
import BinaryJoltQed.Piop.Stages.Zicclsm.LinkTables
import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlotsCert
import BinaryJoltQed.Piop.Stages.Zicclsm.SeamCarry

/-!
# The parameters and side families of the `RV64I_Zicclsm` front chain

The front chain of the mask-2 verifier (`Zicclsm/FrontChain.lean`) runs `spartan.outer`, the value
bind, `router.slots` and `router.cycles`. The two router stages carry side families: polynomials
whose input claims say that a table of the committed data is zero, and whose output claims say
that it vanishes at the stage's point. This file fixes those tables and the stage
`router.cycles` with a declared family at the tables of the admitted instance.

* **Protection.** The data side family holds the combined protection table on the word bits
  (`ZicclsmFrontParams.protectionSide`); its claim at the slot point `x` is the protection side
  claim of `router.cycles`.
* **Ranks.** It also holds the rank side family (`ZicclsmAddressBits.rankSide`): every live rank
  agrees with its cycle in code and address bits. The link draw of `router.cycles` reads that
  agreement at the bit point `x_{0:6}`.
* **Entry and outputs.** It also holds the table of `EntryPc` and, at each RAM word, the output
  table with the port writes (`ZicclsmFrontParams.ioSide`). `router.cycles` reads neither; the
  tail's `memory.bytecode` reads the entry term and its `memory.read` the output claim.
* **Mirrors.** That every address chunk is one-hot (`ZicclsmChunksOneHot`) is a claim about the
  committed data, beside the front.
* **Gathers.** With a family the native input of `router.cycles` is the whole slots output, so the
  gather tables may read `α`, the bit point and the value bind's claims.
  `ZicclsmGatherTablesRead` says that their cycle sum is `α G_T(r_bit)`, the trace gathers that
  `router.slots` leaves.

## Main definitions

* `ZicclsmFrontParams`: the data side tables, with the side families of `router.slots`
  (`ZicclsmFrontParams.dataSide`) and of `router.cycles` (`ZicclsmFrontParams.cycleSides`).
* `ZicclsmSlotsOutput.cyclesInput`, `ZicclsmSlotsOutput.cycleInput`: the input of
  `router.cycles` from the output of `router.slots`, without and with a family;
  `ZicclsmSlotsOutput.toPrefix`: that output as the prefix output that the hosted batch reads.
* `ZicclsmGatherTablesRead`: the gather tables of `router.cycles` are the value bind's.
* `zicclsmCyclesDeclared`: `router.cycles` with a declared family at the admitted tables.

## Main statements

* `ZicclsmFrontParams.ioSide_eval_iff`: the entry and output side claims at a point.
* `ZicclsmFrontParams.sides_zero_iff`: the input side claims of `router.cycles` are the
  protection and rank claims.
* `eval_zicclsmCycles`: the checks of the hosted batch of `router.cycles` at the admitted tables.
* `eval_zicclsmCyclesDeclared`: the checks of `router.cycles` with a declared family, with the
  link and bind draws.

## Implementation notes

The gather claim of `router.cycles` must match the claim of `router.slots`,
`residual + c_mem = α G_T(r_bit)`, which depends on `α`. The native input of the cycle routers
(`CycleRoutersInput`) does not carry `α`, so with a family the hosted batch reads the whole slots
output through `SlotsPrefixOutput.cyclesInput` (`Batch.comap`).

## References

* the input of `router.cycles`:
  `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` (lines 106-120);
* the gather member: `crates/binary-jolt-verifier/src/verifier/lanes.rs:638-650`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle OracleProtocolSpec)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle}

/-- **A side family read through a map `f` of the input claims**, a side family of
`B.comap f`. -/
def Batch.Side.comap {In In' Out ι : Type} {B : Batch O In Out} (S : B.Side ι) (f : In' → In) :
    (B.comap f).Side ι where
  poly x := S.poly (f x)
  degree_le x := S.degree_le (f x)
  post := S.post
  post_iff x := S.post_iff (f x)

/-- The folds are those of `v` exactly when each fold is. -/
theorem RouterSlotsFolds.eq_ofFn_iff (f : RouterSlotsFolds) (v : LaneRouter → F128) :
    f = RouterSlotsFolds.ofFn v ↔ ∀ ρ, f.get ρ = v ρ :=
  ⟨fun h ρ => h ▸ by cases ρ <;> rfl,
    fun h => RouterSlotsFolds.ext (h .variant) (h .shift) (h .memory) (h .compare) (h .branch)⟩

/-! ## The inputs of `router.cycles` -/

variable {logT : ℕ} {Γ : Type}

/-- **The native input of `router.cycles` from `router.slots` with no family**: `r₁`, `x` and the
five folds (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`,
lines 106-120). -/
def SlotsOrdinaryOutput.cyclesInput (y : SlotsOrdinaryOutput logT Γ) : CycleRoutersInput logT :=
  ⟨y.input.r₁, y.x, y.folds.get⟩

/-- **The native input of the cycle routers from a prefix `router.slots`**: `r₁`, `x` and the
five folds. -/
def SlotsPrefixOutput.cyclesInput {E : Type} (y : SlotsPrefixOutput logT Γ E) :
    CycleRoutersInput logT :=
  ⟨y.input.r₁, y.x, y.folds.get⟩

/-- **The native input of the cycle routers from `router.slots`** in either form: `r₁`, `x` and
the five folds. -/
def ZicclsmSlotsOutput.cyclesInput {straddle : Bool} (y : ZicclsmSlotsOutput logT Γ straddle) :
    CycleRoutersInput logT :=
  ⟨y.input.r₁, y.x, y.folds.get⟩

/-- **The output of `router.slots` with a family as a prefix output**, which the hosted batch of
`router.cycles` reads: the exit field `c_mem` is the memory claim and the residual is
`trace + c_mem`, so that the trace share `residual + c_mem` is the trace claim in characteristic
two. -/
def ZicclsmSlotsOutput.toPrefix (y : ZicclsmSlotsOutput logT Γ true) :
    SlotsPrefixOutput logT Γ F128 :=
  ⟨y.input, y.x, y.folds, y.pending.alpha, y.pending.memory, y.pending.trace + y.pending.memory⟩

/-- **The input of `router.cycles` with a family**: the slots output, and the pending cycle claim,
the trace share `residual + c_mem` (`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-639`).
-/
def ZicclsmSlotsOutput.cycleInput (y : ZicclsmSlotsOutput logT Γ true) :
    ZicclsmCycleInput (SlotsPrefixOutput logT Γ F128) :=
  ⟨y.toPrefix, y.pending.trace⟩

/-! ## The parameters of the chain -/

/-- **The parameters that the front chain and the tail share**: the port tables `H` of the
straddle families over the `log K_ram` RAM address bits, the native protected-write residual and
the protected words. The tables of the hosted members of `router.cycles` are not parameters: they
are read from the admitted instance (`zicclsmLinkTables`). -/
structure ZicclsmFrontParams (adm : ZicclsmAdmitted) (O : OracleBundle) where
  /-- The port tables of the straddle families. -/
  H : PortMemoryHooks O adm.layout.logKRam adm.layout.logT
  /-- The native protected-write residual, by word bit and cycle. -/
  native : O.Data → Fin 64 → Fin (2 ^ adm.layout.logT) → F128
  /-- The protected words. -/
  mask : Fin (2 ^ adm.layout.logKRam) → F128

variable {adm : ZicclsmAdmitted} (p : ZicclsmFrontParams adm O)

namespace ZicclsmFrontParams

/-- The index of the protection side family: a RAM word and a cycle. -/
abbrev ProtectionIndex (_ : ZicclsmFrontParams adm O) : Type :=
  Fin (2 ^ adm.layout.logKRam) × Fin (2 ^ adm.layout.logT)

/-- **The protection side family**: at word `k` and cycle `j`, the combined protection table
`bit ↦ native[bit, j] + C(k) Σ_P WA_P[k, bit, j]` on the word bits (`bitSlotPoly`). -/
def protectionSide (d : O.Data) (i : p.ProtectionIndex) : MvPolynomial (Fin 17) F128 :=
  bitSlotPoly fun bit => combinedProtectionTable p.H (p.native d) p.mask d i.1 bit i.2

/-- The protection side family has degree at most one, so at most two, in each slot variable. -/
theorem degreeOf_protectionSide_le (d : O.Data) (i : p.ProtectionIndex) (j : Fin 17) :
    (p.protectionSide d i).degreeOf j ≤ 2 :=
  (degreeOf_bitSlotPoly_le _ j).trans one_le_two

variable (view : TableView adm.layout O) (bitsOf : O.Data → adm.layout.BitTable)

variable (adm) in
/-- **The table of `EntryPc` under mask 2** on the word bits: `entry_i + PC[i, 0]`, which
vanishes exactly when cycle 0 fetches the entry PC. -/
def _root_.BinaryJoltQed.Piop.Stages.zicclsmEntryTable (d : O.Data) : Fin (2 ^ 6) → F128 :=
  fun i => Tables.wordBit adm.pub.entry i +
    Tables.pc adm.widths (bitsField (bitsOf d)) adm.pub i ⟨0, Nat.two_pow_pos adm.layout.logT⟩

/-- **The table of the output check with the port writes** on the word bits at RAM word `k`:
`IoMask[k] (RamFinal⁺[k, i] + ValIo[k, i])`, with `RamFinal⁺` the final RAM plus every port
write of `H` (`portRamFinal`). It vanishes exactly when the final RAM with the port writes agrees
with the public outputs at word `k`. -/
def outputTable (d : O.Data) (k : Fin (2 ^ adm.layout.logKRam)) : Fin (2 ^ 6) → F128 :=
  fun i => Tables.ioMask adm.widths adm.pub k *
    (portRamFinal p.H (Tables.ramFinal adm.widths (bitsField (bitsOf d)) adm.pub) d k i +
      Tables.valIo adm.widths adm.pub k i)

/-- **The entry and output side family**: at `inl ()` the table of `EntryPc` (`entryTable`), at
`inr k` the output table at RAM word `k` (`outputTable`), each on the word bits. Their claims at
the slot point are the entry term of `memory.bytecode`, whose entry PC Rust lifts at the bit
point (`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:49-66`), and the
output claim of `memory.read`, whose six bit coordinates Rust takes from `router.slots`
(`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs:43-51`). -/
def ioSide (d : O.Data) : Unit ⊕ Fin (2 ^ adm.layout.logKRam) → MvPolynomial (Fin 17) F128
  | .inl () => bitSlotPoly (zicclsmEntryTable adm bitsOf d)
  | .inr k => bitSlotPoly (p.outputTable bitsOf d k)

/-- The entry and output side family has degree at most two in each slot variable. -/
theorem degreeOf_ioSide_le (d : O.Data) (i) (j : Fin 17) : (p.ioSide bitsOf d i).degreeOf j ≤ 2 :=
  match i with
  | .inl () => (degreeOf_bitSlotPoly_le _ j).trans one_le_two
  | .inr _ => (degreeOf_bitSlotPoly_le _ j).trans one_le_two

/-- **The entry and output claims at the slot point `x`**: `lift(entry, p) = PC(p, 0)` and
`IoMask(k) (RamFinal⁺(k, p) + ValIo(k, p)) = 0` at every RAM word `k`, at the bit point
`p = x_{0:6}`. -/
def IoSideAt (x : Fin 17 → F128) (d : O.Data) : Prop :=
  lift adm.pub.entry (slice x 0 6) = mleAt (slice x 0 6) (fun i =>
      Tables.pc adm.widths (bitsField (bitsOf d)) adm.pub i
        ⟨0, Nat.two_pow_pos adm.layout.logT⟩) ∧
    ∀ k, Tables.ioMask adm.widths adm.pub k * mleAt (slice x 0 6) (fun i =>
      portRamFinal p.H (Tables.ramFinal adm.widths (bitsField (bitsOf d)) adm.pub) d k i +
        Tables.valIo adm.widths adm.pub k i) = 0

/-- The entry and output side polynomials vanish at `x` exactly when `IoSideAt x` holds. -/
theorem ioSide_eval_iff (x : Fin 17 → F128) (d : O.Data) :
    (∀ i, MvPolynomial.eval x (p.ioSide bitsOf d i) = 0) ↔ p.IoSideAt bitsOf x d := by
  refine Sum.forall.trans (and_congr ?_ (forall_congr' fun k => ?_))
  · change (Unit → MvPolynomial.eval x (bitSlotPoly (zicclsmEntryTable adm bitsOf d)) = 0) ↔ _
    rw [forall_const, eval_bitSlotPoly]
    unfold zicclsmEntryTable
    rw [mleAt_add]
    exact CharTwo.add_eq_zero
  · change MvPolynomial.eval x (bitSlotPoly (p.outputTable bitsOf d k)) = 0 ↔ _
    rw [eval_bitSlotPoly]
    unfold outputTable
    rw [mleAt_const_mul]

/-- The index of the data side family of the front. -/
abbrev DataIndex : Type :=
  p.ProtectionIndex ⊕ ZicclsmRankIndex adm.occupancy ⊕ (Unit ⊕ Fin (2 ^ adm.layout.logKRam))

/-- **The data side family of the front**: the combined protection table (`protectionSide`), the
rank side family of the admitted tables (`ZicclsmAddressBits.rankSide` at `zicclsmLinkBits`) and
the entry and output tables (`ioSide`). -/
def dataSide (d : O.Data) : p.DataIndex → MvPolynomial (Fin 17) F128 :=
  Sum.elim (p.protectionSide d)
    (Sum.elim ((zicclsmLinkBits adm view bitsOf).rankSide d) (p.ioSide bitsOf d))

/-- The data side family has degree at most two in each slot variable. -/
theorem degreeOf_dataSide_le (d : O.Data) (i) (j : Fin 17) :
    (p.dataSide view bitsOf d i).degreeOf j ≤ 2 :=
  match i with
  | .inl i => p.degreeOf_protectionSide_le d i j
  | .inr (.inl i) => (zicclsmLinkBits adm view bitsOf).degreeOf_rankSide_le d i j
  | .inr (.inr i) => p.degreeOf_ioSide_le bitsOf d i j

end ZicclsmFrontParams

variable (adm) in
/-- **Every address chunk is one-hot**: the mirror side claims of `router.cycles`
(`cycleMirrorCoeff_eq_zero_iff`), a claim about the committed data. -/
def ZicclsmChunksOneHot (bitsOf : O.Data → adm.layout.BitTable) (d : O.Data) : Prop :=
  ∀ i : MirrorMonomial adm.layout, cycleMirrorCoeff (bitsOf d) i = 0

variable (view : TableView adm.layout O) (bitsOf : O.Data → adm.layout.BitTable)

/-- **The gather tables are the value bind's**: at every slots output, the cycle sum
`∑_P ∑_j W^tr_P(j) V_P(j)` that the gather member of `router.cycles` reduces, with the gather
tables `zicclsmGatherWeight` and `zicclsmGatherWord`, is `α G_T(r_bit)`, the trace gathers that
`router.slots` leaves. Rust builds the gather member from the pending claim of the prefix and its
weights (`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-650`). It holds for the gathers
of the field tables' cells (`zicclsmGatherTablesRead_cells`). -/
def ZicclsmGatherTablesRead (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm)) : Prop :=
  ∀ (y : ZicclsmSlotsOut adm) d, ∑ s, ∑ j,
    cycleTable adm.layout.logT (zicclsmGatherWeight adm view bitsOf s y d) j *
      cycleTable adm.layout.logT (zicclsmGatherWord adm view bitsOf s y d) j =
    y.alpha * MvPolynomial.eval y.bitPoint (G.trace y.input.gathers d)

/-- The side families of `router.cycles` at the chain's port tables. -/
abbrev ZicclsmFrontParams.cycleSides :
    (zicclsmCycleBatch adm view bitsOf).Side
      (MirrorMonomial adm.layout ⊕ Fin (2 ^ adm.layout.logKRam)) :=
  zicclsmCycleSides adm view bitsOf (fun _ => p.H) (fun _ => p.native) p.mask

/-- **The side claims of `router.cycles` are the mirror claims and the front's data side claims at
`x`.** -/
theorem ZicclsmFrontParams.sides_zero_iff (c : CycleRoutersInput adm.layout.logT) (d : O.Data) :
    (∀ i, (p.cycleSides view bitsOf).poly c d i = 0) ↔
      ZicclsmChunksOneHot adm bitsOf d ∧
        ∀ i, MvPolynomial.eval c.x (p.protectionSide d i) = 0 :=
  Sum.forall.trans (and_congr Iff.rfl
    ((zicclsmProtectionSide_zero_iff adm view bitsOf (fun _ => p.H) (fun _ => p.native) p.mask
      c d).trans (by
        simp only [ZicclsmFrontParams.protectionSide, eval_bitSlotPoly, Prod.forall]
        exact Iff.rfl)))

/-- **The routers' sent cells give the gathered words of the admitted instance**: through the
slots output, the routers read `RdPre` and `Inc` at the slot point, and `zicclsmNativeWord` of
their true cells is the gather word of `zicclsmLinkTables` at $r_3$
(`zicclsmNativeWord_honest`). -/
theorem zicclsmLinkTables_readsNative :
    (zicclsmLinkTables adm view bitsOf).ReadsNative
      ((zicclsmCycleBatch adm view bitsOf).comap fun y : ZicclsmSlotsOut adm => y.cyclesInput)
      (zicclsmNativeWord adm) where
  honest y d _ _ := funext fun s => zicclsmNativeWord_honest adm view bitsOf y d _ s
  post y d _ _ s₀ _ post := by
    change s₀ = _ at post
    rw [post]
    exact funext fun s => zicclsmNativeWord_honest adm view bitsOf y d _ s

/-- **`router.cycles` with a declared family**, its native batch and side families reading the
slots output, and its gather terminal reading the routers' `RdPre` and `Inc` cells
(`zicclsmNativeWord`). -/
def zicclsmCyclesDeclared :
    Stage O (ZicclsmCycleInput (ZicclsmSlotsOut adm))
      (WithValue (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell ×
        StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT)
        (StraddleBindDraws adm.occupancy)) :=
  routerCyclesZicclsmStage
    ((zicclsmCycleBatch adm view bitsOf).comap fun y : ZicclsmSlotsOut adm => y.cyclesInput)
    ((p.cycleSides view bitsOf).comap fun y : ZicclsmSlotsOut adm => y.cyclesInput)
    (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm)

open Interactive OracleComp in
/-- **The verifier's checks of the hosted batch of `router.cycles` with a declared family**, at
the mask-2 routers: `eval_straddleCycles` with the gathered word read from the routers' cells.
The terminal check is
$$v' = \sum_\rho \beta_\rho \iota_\rho(r)\, t_\rho(r, s_0)
  + \beta_G \iota_G(r) \sum_P w_P\, \alpha\,(\mathrm{RdPre}(r_3) + [P = L]\,\mathrm{Inc}(r_3))
  + \sum_P \beta_P \iota_P(r)\, W_P (\alpha_{K,P} C + \alpha_{A,P} A),$$
where $\mathrm{RdPre}(r_3)$ and $\mathrm{Inc}(r_3)$ are the routers' sent cells and $\alpha$ is the
gathers' coefficient of `router.slots`; the load family $L$ reads `RdOut`, the store family
`RdPreValue` (`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:316,328-334`). -/
theorem eval_zicclsmCycles (x : ZicclsmSlotsOut adm × StraddleLinkSent (ZicclsmSlotsOut adm)
      adm.occupancy) (d : O.Data)
    (β : (hostExtendOn ((zicclsmCycleBatch adm view bitsOf).comap
      fun y : ZicclsmSlotsOut adm => y.cyclesInput)
      (straddleCycleGroup _ (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm))).Member →
      F128)
    (rounds : OracleTranscript (hostExtendOn ((zicclsmCycleBatch adm view bitsOf).comap
      fun y : ZicclsmSlotsOut adm => y.cyclesInput)
      (straddleCycleGroup _ (zicclsmLinkTables adm view bitsOf)
        (zicclsmNativeWord adm))).roundsSpec)
    (sent : ((zicclsmCycleConfig adm.occupancy).Cell → F128) × StraddleCells adm.occupancy) :
    ((straddleCyclesStage ((zicclsmCycleBatch adm view bitsOf).comap
        fun y : ZicclsmSlotsOut adm => y.cyclesInput)
        ((p.cycleSides view bitsOf).comap fun y : ZicclsmSlotsOut adm => y.cyclesInput)
        (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm)).script x).eval d
        ((hostExtendOn ((zicclsmCycleBatch adm view bitsOf).comap
          fun y : ZicclsmSlotsOut adm => y.cyclesInput)
          (straddleCycleGroup _ (zicclsmLinkTables adm view bitsOf)
            (zicclsmNativeWord adm))).transcript β rounds sent) =
      let N := (zicclsmCycleBatch adm view bitsOf).comap
        fun y : ZicclsmSlotsOut adm => y.cyclesInput
      let B := hostExtendOn N
        (straddleCycleGroup N (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm))
      let claim := B.combinedClaim x β
      let tr := B.decode claim rounds
      let r := B.point tr
      let c := sent.2
      let native := ∑ m, β (.inl m) * (B.window (.inl m)).idleScale r *
        N.term x.1 (N.points x.1 ((MemberWindow.last _ (le_max_left _ adm.layout.logT)).point r))
          sent.1 m
      let gather := ∑ P, c.gatherWeight P *
        (x.1.alpha * (sent.1 (.inl (.word 2)) + zicclsmIncCell adm sent.1 P.1))
      let link := ∑ P, β (.inr (some P)) * (B.window (.inr (some P))).idleScale r *
        (c.linkWeight P * (x.2.coeffs P).combine c.code c.address)
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          native + (β (.inr none) * (B.window (.inr none)).idleScale r * gather + link))⟩],
        B.makeOutput x (B.points x r) β sent none, d) :=
  eval_straddleCycles _ _ rfl x d β rounds sent

open Interactive OracleComp in
/-- **The verifier's checks of `router.cycles` with a declared family**, at the mask-2 routers:
`eval_routerCyclesZicclsm` with the gathered word read from the routers' cells. The verifier draws
the link coefficients and record points (`link`) and reads the link claims $z_P$ (`z`), with no
check; it runs the hosted batch on $y = (x_{\mathrm{native}}, ((x, \mathrm{link}), z))$, whose
round checks come first and whose terminal check is
$$v' = \sum_\rho \beta_\rho \iota_\rho(r)\, t_\rho(r, s_0)
  + \beta_G \iota_G(r) \sum_P w_P\, \alpha\,(\mathrm{RdPre}(r_3) + [P = L]\,\mathrm{Inc}(r_3))
  + \sum_P \beta_P \iota_P(r)\, W_P (\alpha_{K,P} C + \alpha_{A,P} A);$$
then it draws the bind coefficients $\beta_P$ (`bind`), with no check. It outputs the hosted
batch's output claims at the points of `r` with the bind coefficients. -/
theorem eval_zicclsmCyclesDeclared (x : ZicclsmCycleInput (ZicclsmSlotsOut adm)) (d : O.Data)
    (link : StraddleLinkDraws adm.occupancy) (z : OccupiedSlot adm.occupancy → F128)
    (β : (hostExtendOn ((zicclsmCycleBatch adm view bitsOf).comap
      fun y : ZicclsmSlotsOut adm => y.cyclesInput)
      (straddleCycleGroup _ (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm))).Member →
      F128)
    (rounds : OracleTranscript (hostExtendOn ((zicclsmCycleBatch adm view bitsOf).comap
      fun y : ZicclsmSlotsOut adm => y.cyclesInput)
      (straddleCycleGroup _ (zicclsmLinkTables adm view bitsOf)
        (zicclsmNativeWord adm))).roundsSpec)
    (sent : ((zicclsmCycleConfig adm.occupancy).Cell → F128) × StraddleCells adm.occupancy)
    (bind : StraddleBindDraws adm.occupancy) :
    ((zicclsmCyclesDeclared p view bitsOf).script x).eval d
        (routerCyclesZicclsmTranscript _
          ((p.cycleSides view bitsOf).comap fun y : ZicclsmSlotsOut adm => y.cyclesInput)
          (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm) link z β rounds sent
          bind) =
      let N := (zicclsmCycleBatch adm view bitsOf).comap
        fun y : ZicclsmSlotsOut adm => y.cyclesInput
      let y : ZicclsmSlotsOut adm × StraddleLinkSent (ZicclsmSlotsOut adm) adm.occupancy :=
        (x.native, ⟨⟨x, link⟩, z⟩)
      let B := hostExtendOn N
        (straddleCycleGroup N (zicclsmLinkTables adm view bitsOf) (zicclsmNativeWord adm))
      let claim := B.combinedClaim y β
      let tr := B.decode claim rounds
      let r := B.point tr
      let c := sent.2
      let native := ∑ m, β (.inl m) * (B.window (.inl m)).idleScale r *
        N.term x.native
          (N.points x.native ((MemberWindow.last _ (le_max_left _ adm.layout.logT)).point r))
          sent.1 m
      let gather := ∑ P, c.gatherWeight P *
        (x.native.alpha * (sent.1 (.inl (.word 2)) + zicclsmIncCell adm sent.1 P.1))
      let keys := ∑ P, β (.inr (some P)) * (B.window (.inr (some P))).idleScale r *
        (c.linkWeight P * (y.2.coeffs P).combine c.code c.address)
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          native + (β (.inr none) * (B.window (.inr none)).idleScale r * gather + keys))⟩],
        ⟨B.makeOutput y (B.points y r) β sent none, bind⟩, d) :=
  eval_routerCyclesZicclsm _ _ rfl x d link z β rounds sent bind

end BinaryJoltQed.Piop.Stages
