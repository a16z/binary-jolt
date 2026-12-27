import BinaryJoltQed.Piop.Stages.M.Outer.Batch
import BinaryJoltQed.Piop.Stages.Zicclsm.CyclesConcrete
import BinaryJoltQed.Piop.Stages.Zicclsm.FoldSeam
import BinaryJoltQed.Piop.Stages.Zicclsm.LinkTables
import BinaryJoltQed.Piop.Stages.Zicclsm.RouterSlotsCert
import BinaryJoltQed.Piop.Stages.Zicclsm.SeamCarry

/-!
# The front chain of the `RV64I_Zicclsm` verifier: `spartan.outer` through `router.cycles`

The mask-2 verifier runs `router.cycles` right after `router.slots`. It hands on the slot point
`x`, the five folds and the cycle point `r₁` of `spartan.outer`
(`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`, lines 106-120).
With a straddle family it also hands on the pending cycle claim `residual + c_mem`, which the
gather member of `router.cycles` reduces with the weights of the prefix: the gathers' coefficient
`α`, the bit point and the value bind's draws
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-650`). `memory.read` reads both outputs:
`c_mem` from `router.slots` and `r₃` from `router.cycles`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50`, with
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::output`, lines 247-265). So the
chain runs the front and `router.cycles` with `Stage.seqCarry`. It outputs both outputs, and
carries the claims of `router.slots` that `router.cycles` does not read: `c_mem = α G_R(r_bit)`
the store increment claim of the value bind, the entry and output claims at `x`, and with no
family the rank side claims at `x`, which then have no index.

## The seam

* **Folds.** The fold claims of `router.slots` are the fold claims of `router.cycles`
  (`zicclsmCycleRouters_foldsHold_iff`).
* **Protection.** The data side family of the front holds the combined protection table on the
  word bits (`ZicclsmFrontParams.protectionSide`), so its claim at `x` is the protection side
  claim of `router.cycles`.
* **Mirrors.** That every address chunk is one-hot (`ZicclsmChunksOneHot`) is a claim about the
  committed data, beside the front.
* **Gathers.** With a family the native input of `router.cycles` is the whole slots output, so the
  gather tables may read `α`, the bit point and the value bind's claims. `ZicclsmGatherTablesRead`
  says that they are the value bind's tables: their cycle sum is `α G_T(r_bit)`.
* **Ranks.** The link draw of `router.cycles` reads the agreement of ranks with cycles at the bit
  point `x_{0:6}`. The data side family of the front also holds the rank side family
  (`ZicclsmAddressBits.rankSide`), whose input claim is that every live rank agrees with its cycle
  in code and address bits, and whose claim at `x` is that agreement at the bit point. The tables
  of ranks and cycles are those of the admitted instance (`zicclsmLinkTables`). `router.cycles`
  claims the agreement only of a family whose record table fits the trace, so the fit of every
  table (`ZicclsmLinksValid`) is an input claim beside the front, carried to the output.
* **Entry and outputs.** The data side family also holds the table of `EntryPc` and, at each RAM
  word, the output table with the port writes (`ZicclsmFrontParams.ioSide`). `router.cycles` reads
  neither; the chain carries their claims at `x` (`ZicclsmFrontParams.IoSideAt`) to the tail,
  whose `memory.bytecode` reads the entry term and whose `memory.read` reads the output claim at
  the bit point `x_{0:6}`.

## Main definitions

* `ZicclsmFrontParams`: the data side tables of the front, with the side families of
  `router.slots` (`ZicclsmFrontParams.dataSide`) and of `router.cycles`
  (`ZicclsmFrontParams.cycleSides`).
* `zicclsmCyclesDeclared`: `router.cycles` with a declared family, at the tables of the admitted
  instance.
* `zicclsmSlotsCarried`, `zicclsmSlotsCarriedPlain`: the claims of `router.slots` that
  `router.cycles` does not read, carried past it.
* `zicclsmCyclesCarry`, `ZicclsmChainOut`: `router.cycles` after the front, and the chain's output.
* `frontChainZicclsm`: the front chain.

## Main statements

* `slotsToCyclesZicclsmPlain_iff`, `slotsToCyclesZicclsm_iff`: the output claims of
  `router.slots` are the input claims of `router.cycles` with the carried claims, without and with
  a declared family.
* `eval_zicclsmCycles`: the checks of the hosted batch of `router.cycles` at the tables of the
  admitted instance.
* `frontChainZicclsm_cert`: the chain is certified when the gather tables of `router.cycles` are
  the value bind's (`ZicclsmGatherTablesRead`).
* `frontChainZicclsm_errBound`, `frontChainZicclsm_errBound_lt_one`: its error, and that it is
  below one for the admitted instance.

## Implementation notes

The gather claim of `router.cycles` must match the claim of `router.slots`,
`residual + c_mem = α G_T(r_bit)`, which depends on `α`. The native input of the cycle routers
(`CycleRoutersInput`) does not carry `α`, so with a family the hosted batch reads the whole slots
output through `SlotsPrefixOutput.cyclesInput` (`Batch.comap`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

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

/-- **The input of `router.cycles` with a family**: the slots output, and the pending cycle claim
`residual + c_mem` (`crates/binary-jolt-verifier/src/verifier/lanes.rs:638-639`). -/
def SlotsPrefixOutput.zicclsmCycleInput (y : SlotsPrefixOutput logT Γ F128) :
    ZicclsmCycleInput (SlotsPrefixOutput logT Γ F128) :=
  ⟨y, y.residual + y.extra⟩

/-! ## The output claims of `router.slots` in either form -/

variable {ι : Type}

/-- **The output claims of `router.slots`** in the form `straddle`: the folds at `x`, with a
family the pending claims, and each side polynomial vanishing at `x`. -/
def zicclsmSlotsClaims (N : SlotsNative O logT) (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128) :
    (straddle : Bool) → ZicclsmSlotsOutput logT Γ straddle → O.Data → Prop
  | true, y, d => (y.folds = RouterSlotsFolds.ofFn (N.fold d y.input.r₁ y.x) ∧
      G.PendingHolds y.input.gathers y.zicclsmPending d) ∧
      ∀ i, MvPolynomial.eval y.x (side y.input d i) = 0
  | false, y, d => y.folds = RouterSlotsFolds.ofFn (N.fold d y.input.r₁ y.x) ∧
      ∀ i, MvPolynomial.eval y.x (side y.input d i) = 0

/-- The output claims of `router.slots` in either form are `zicclsmSlotsClaims`. -/
theorem zicclsmSlotsForm_post (straddle : Bool) (N : SlotsNative O logT)
    (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    ∀ y d, (zicclsmSlotsForm straddle N G side degree_le).Post y d ↔
      zicclsmSlotsClaims N G side straddle y d := by
  cases straddle <;> exact fun _ _ => Iff.rfl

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

/-! ## The seam -/

variable (Delta : ZicclsmFrontOut adm → O.Data → Prop)
  (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm))

/-- **The side family of `router.slots` in the front chain**: the carried claim `Delta` of the value
bind (the store increment claim) as a constant polynomial, beside the data side family of the
chain (protection, rank agreement, entry and outputs), whose claims `router.slots` reduces to the
slot point `x`. -/
abbrev ZicclsmFrontParams.slotSide :
    SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm) → O.Data → Option p.DataIndex →
      MvPolynomial (Fin 17) F128 :=
  frontSide Delta (p.dataSide view bitsOf)

/-- **The front's side output claims at `x`**: the carried claim, the protection side claims, the
rank side claims, and the entry and output claims at `x`. -/
theorem ZicclsmFrontParams.slotSide_post_iff
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data)
    (x : Fin 17 → F128) :
    (∀ i, MvPolynomial.eval x (p.slotSide view bitsOf Delta y d i) = 0) ↔ Delta y.gathers d ∧
      (∀ i, MvPolynomial.eval x (p.protectionSide d i) = 0) ∧
        (∀ i, MvPolynomial.eval x ((zicclsmLinkBits adm view bitsOf).rankSide d i) = 0) ∧
          p.IoSideAt bitsOf x d :=
  (frontSide_post_iff Delta (p.dataSide view bitsOf) y d x).trans (and_congr Iff.rfl
    (Sum.forall.trans (and_congr Iff.rfl
      (Sum.forall.trans (and_congr Iff.rfl (p.ioSide_eval_iff bitsOf x d))))))

/-- The fold claims of `router.cycles` at the input from a slots output are the slots fold
claims. -/
private theorem foldsHold_iff_slots (r₁ : Fin adm.layout.logT → F128) (x : Fin 17 → F128)
    (f : RouterSlotsFolds) (d : O.Data) :
    (zicclsmCycleRouters adm view bitsOf).FoldsHold ⟨r₁, x, f.get⟩ d ↔
      f = RouterSlotsFolds.ofFn ((zicclsmSlotsNative adm view bitsOf).fold d r₁ x) :=
  (zicclsmCycleRouters_foldsHold_iff adm view bitsOf _ d).trans (f.eq_ofFn_iff _).symm

/-- The rank side claims at the slot point `x`. -/
def ZicclsmRankSideAt (x : Fin 17 → F128) (d : O.Data) : Prop :=
  ∀ i, MvPolynomial.eval x ((zicclsmLinkBits adm view bitsOf).rankSide d i) = 0

/-- **The claims of `router.slots` that `router.cycles` does not read, with no family**: the
rank side claims and the entry and output claims at `x`. With no family the value bind carries
no claim. -/
def zicclsmSlotsCarriedPlain (y : SlotsOrdinaryOutput adm.layout.logT (ZicclsmFrontOut adm))
    (d : O.Data) : Prop :=
  ZicclsmRankSideAt view bitsOf y.x d ∧ p.IoSideAt bitsOf y.x d

/-- **The seam from `router.slots` to `router.cycles` with no declared family**: the output
claims of `router.slots` and the one-hot claim are the input claims of `router.cycles` at the
mapped input, together with the claims that `router.cycles` does not read
(`zicclsmSlotsCarriedPlain`), when the carried claim `Delta` holds everywhere, as it does with
no store family. -/
theorem slotsToCyclesZicclsmPlain_iff (quiet : ∀ g d, Delta g d)
    (y : SlotsOrdinaryOutput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data) :
    zicclsmSlotsClaims (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta) false y
        d ∧ ZicclsmChunksOneHot adm bitsOf d ↔
      ((zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)).Pre
          y.cyclesInput d ∧ zicclsmSlotsCarriedPlain p view bitsOf y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf Delta y.input d y.x
  constructor
  · rintro ⟨⟨folds, side⟩, mirrors⟩
    obtain ⟨-, data, ranks, io⟩ := hside.mp side
    exact ⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, ranks, io⟩
  · rintro ⟨⟨folds, sides⟩, ranks, io⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨hf.mp folds, hside.mpr ⟨quiet _ d, data, ranks, io⟩⟩, mirrors⟩

/-- **The claims of `router.slots` that `router.cycles` does not read, with a family**: the exit
field `c_mem = α G_R(r_bit)`, which `memory.read` reads, the carried claim `Delta` of the value
bind (in the front, the store increment claim), the entry and output claims at `x`, and that
every declared family's record table fits the trace, a claim on the committed data that passes
on. -/
def zicclsmSlotsCarried (y : ZicclsmSlotsOut adm) (d : O.Data) : Prop :=
  y.extra = y.alpha * MvPolynomial.eval y.bitPoint (G.ram y.input.gathers d) ∧
    Delta y.input.gathers d ∧ p.IoSideAt bitsOf y.x d ∧ ZicclsmLinksValid adm view bitsOf d

/-- **The seam from `router.slots` to `router.cycles` with a declared family**: when the gather
tables are the value bind's (`ZicclsmGatherTablesRead`), the output claims of `router.slots`, the
one-hot claim and the fit of every record table (`ZicclsmLinksValid`) are the input claims of
`router.cycles` at the slots output with the pending claim `residual + c_mem`, together with the
carried claims. The rank side claims at `x` are the agreement of ranks at the slots output
(`rankSide_eval_iff`), which the link draw reads for every fitting family. Without the fit
among the claims the equivalence fails: `router.cycles` claims the agreement only of a fitting
family, while the rank side family checks every family. -/
theorem slotsToCyclesZicclsm_iff (gather : ZicclsmGatherTablesRead view bitsOf G)
    (y : ZicclsmSlotsOut adm) (d : O.Data) :
    zicclsmSlotsClaims (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta) true
        y d ∧ (ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d) ↔
      (zicclsmCyclesDeclared p view bitsOf).Pre y.zicclsmCycleInput d ∧
        zicclsmSlotsCarried p view bitsOf Delta G y d := by
  have hf := foldsHold_iff_slots view bitsOf y.input.r₁ y.x y.folds d
  have hs := p.sides_zero_iff view bitsOf y.cyclesInput d
  have hside := p.slotSide_post_iff view bitsOf Delta y.input d y.x
  have hr := (zicclsmLinkBits adm view bitsOf).rankSide_eval_iff y d
  have hg : (zicclsmLinkTables adm view bitsOf).GatherHolds y d (y.residual + y.extra) ↔
      y.residual + y.extra =
        y.alpha * MvPolynomial.eval y.bitPoint (G.trace y.input.gathers d) := by
    rw [StraddleCycleTables.GatherHolds, ← gather y d]
    rfl
  constructor
  · rintro ⟨⟨⟨folds, trace, memory⟩, side⟩, mirrors, valid⟩
    obtain ⟨acc, data, ranks, io⟩ := hside.mp side
    exact ⟨⟨⟨⟨hf.mpr folds, hs.mpr ⟨mirrors, data⟩⟩, hg.mpr trace⟩,
      fun s _ => hr.mp ranks s⟩, memory, acc, io, valid⟩
  · rintro ⟨⟨⟨⟨folds, sides⟩, trace⟩, ranks⟩, memory, acc, io, valid⟩
    obtain ⟨mirrors, data⟩ := hs.mp sides
    exact ⟨⟨⟨hf.mp folds, hg.mp trace, memory⟩,
      hside.mpr ⟨acc, data, hr.mpr fun s => ranks s (valid s), io⟩⟩, mirrors, valid⟩

/-! ## The chain -/

/-- **The output of the front chain** in the form `straddle`: the output of `router.slots` and
that of `router.cycles`. -/
abbrev ZicclsmChainOut (straddle : Bool) : Type :=
  cond straddle
    (ZicclsmSlotsOut adm × WithValue (CycleRoutersOutput adm.layout.logT
      (zicclsmCycleRouters adm view bitsOf).Cell × StraddleCyclesOut (ZicclsmSlotsOut adm)
        adm.occupancy adm.layout.logT) (StraddleBindDraws adm.occupancy))
    (SlotsOrdinaryOutput adm.layout.logT (ZicclsmFrontOut adm) ×
      CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell)

/-- **`router.cycles` after a stage that outputs the claims of `router.slots`**, outputting both
outputs (`Stage.seqCarry`). With a family: the one-hot claim and the fit of every record table
beside the first stage, `router.cycles` on the slots output with the pending claim, and the
carried claims `zicclsmSlotsCarried`. With none: the one-hot claim beside the first stage, the
cycle routers with their side families on `r₁`, `x` and the folds, and
`zicclsmSlotsCarriedPlain` carried. -/
def zicclsmCyclesCarry : (straddle : Bool) →
    Stage O SpartanOuterInput
        (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle) →
      Stage O SpartanOuterInput (ZicclsmChainOut view bitsOf straddle)
  | true, s =>
    (s.beside fun d => ZicclsmChunksOneHot adm bitsOf d ∧
        ZicclsmLinksValid adm view bitsOf d).seqCarry (zicclsmCyclesDeclared p view bitsOf)
        SlotsPrefixOutput.zicclsmCycleInput
      (zicclsmSlotsCarried p view bitsOf Delta G)
  | false, s =>
    (s.beside (ZicclsmChunksOneHot adm bitsOf)).seqCarry
      ((zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf))
      SlotsOrdinaryOutput.cyclesInput (zicclsmSlotsCarriedPlain p view bitsOf)

/-- **The chain after a certified stage with the output claims of `router.slots` is certified**,
when, with a family, the gather tables are the value bind's and, with none, the carried claim
holds everywhere. -/
theorem zicclsmCyclesCarry_cert (straddle : Bool)
    (s : Stage O SpartanOuterInput
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle))
    (c : s.Cert) (post : ∀ y d, s.Post y d ↔
      zicclsmSlotsClaims (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta)
        straddle y d)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (quiet : straddle = false → ∀ g d, Delta g d) :
    (zicclsmCyclesCarry p view bitsOf Delta G straddle s).Cert := by
  cases straddle <;> dsimp only [zicclsmCyclesCarry]
  · refine (c.beside _).seqCarry ((zicclsmCycleBatch adm view bitsOf).stageWithSide_cert
      (zicclsmCycleBatch_memberFacts adm view bitsOf) _) (fun y d h => ?_) fun y d h k => ?_
    · exact (slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) y d).mp
        ⟨(post y d).mp h.1, h.2⟩
    · have back := (slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) y d).mpr
        ⟨h, k⟩
      exact ⟨(post y d).mpr back.1, back.2⟩
  · refine (c.beside _).seqCarry (routerCyclesZicclsmStage_cert _ _
      ((zicclsmCycleBatch_memberFacts adm view bitsOf).comap _)
      (zicclsmLinkTables_readsNative view bitsOf)) (fun y d h => ?_)
      fun y d h k => ?_
    · exact (slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) y d).mp
        ⟨(post y d).mp h.1, h.2⟩
    · have back := (slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) y d).mpr
        ⟨h, k⟩
      exact ⟨(post y d).mpr back.1, back.2⟩

/-- **The error of the chain after a stage** is that stage's error plus `(5t + M + 3)/|F|` with a
family and `(5t + 1)/|F|` without one. -/
theorem zicclsmCyclesCarry_errBound (straddle : Bool)
    (s : Stage O SpartanOuterInput
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle)) :
    (zicclsmCyclesCarry p view bitsOf Delta G straddle s).errBound = s.errBound +
      ((cond straddle (5 * adm.layout.logT + adm.occupancy.M + 3)
        (5 * adm.layout.logT + 1) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases straddle
  · exact congrArg (s.errBound + ·)
      (zicclsmCyclesPlainConcrete_errBound adm view bitsOf (fun _ => p.H) (fun _ => p.native)
        p.mask)
  · exact congrArg (s.errBound + ·) (routerCyclesZicclsmStage_errBound _ _ rfl fun _ => rfl)

/-! ## The front chain -/

variable
  (CL : (m : ℕ) → Zicclsm.FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (CS : (m : ℕ) → Zicclsm.FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- **The front chain of the `RV64I_Zicclsm` verifier**: `spartan.outer`, the value bind and
`router.slots` with the combined protection table and the rank side family as data side family
(`outerToSlotsZicclsm`), then `router.cycles`, outputting the outputs of `router.slots` and of
`router.cycles`. Its input claims are those of the front, among them that every live rank agrees
with its cycle, and the one-hot claim; its output claims are the carried claims and the output
claims of `router.cycles`. -/
def frontChainZicclsm : Stage O SpartanOuterInput (ZicclsmChainOut view bitsOf adm.occupancy.any) :=
  zicclsmCyclesCarry p view bitsOf (zicclsmFrontDelta adm view bitsOf)
    (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers adm.occupancy.any
    (outerToSlotsZicclsm (p.dataSide view bitsOf) adm view bitsOf CL CS
      (p.degreeOf_dataSide_le view bitsOf))

/-- **The front chain of the `RV64I_Zicclsm` verifier is certified** when, with a declared
family, the gather tables of `router.cycles` are the value bind's (`ZicclsmGatherTablesRead`),
which holds at the cells of the admitted instance (`frontChainZicclsm_cert_cells`). -/
theorem frontChainZicclsm_cert
    (gather : adm.occupancy.any = true →
      ZicclsmGatherTablesRead view bitsOf
        (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers) :
    (frontChainZicclsm p view bitsOf CL CS).Cert :=
  zicclsmCyclesCarry_cert p view bitsOf _ _ adm.occupancy.any _
    (outerToSlotsZicclsm_cert _ adm view bitsOf CL CS _)
    (zicclsmSlotsForm_post adm.occupancy.any _ _ _ _) gather fun h =>
      Zicclsm.valueBindDeltaHolds_of_store_eq_none _ (adm.records_eq_none_of_any_eq_false h).2

/-- **The front chain with no declared family is certified**, with no premise. -/
theorem frontChainZicclsm_cert_of_any_eq_false (h : adm.occupancy.any = false) :
    (frontChainZicclsm p view bitsOf CL CS).Cert :=
  frontChainZicclsm_cert p view bitsOf CL CS fun t => absurd (h.symm.trans t) Bool.false_ne_true

/-- **The error of the front chain** is `(9t + 64 + M + valGather)/|F|` with a declared family
and `(9t + 62 + valGather)/|F|` without one: the front's `(4t + 61 + valGather)/|F|` and
`router.cycles`' `(5t + M + 3)/|F|` or `(5t + 1)/|F|`. For the admitted instance the numerator is
at most $2^{12}$, so the error is at most $2^{12}/2^{128}$ (`frontChainZicclsm_errBound_le`). -/
theorem frontChainZicclsm_errBound :
    (frontChainZicclsm p view bitsOf CL CS).errBound =
      ((9 * adm.layout.logT + 62 + adm.occupancy.valGather +
        cond adm.occupancy.any (adm.occupancy.M + 2) 0 : ℕ) : ℝ≥0∞) /
        Fintype.card F128 := by
  rw [frontChainZicclsm, zicclsmCyclesCarry_errBound]
  rw [outerToSlotsZicclsm_errBound, ENNReal.div_add_div_same]
  congr 1
  cases adm.occupancy.any <;> simp only [Bool.cond_true, Bool.cond_false] <;> push_cast <;> ring

/-- A count of at most $2^k$ over the field size is at most $2^k / 2^{128}$. -/
theorem natCast_div_fieldCard_le {n k : ℕ} (h : n ≤ 2 ^ k) :
    (n : ℝ≥0∞) / Fintype.card F128 ≤ 2 ^ k / 2 ^ 128 := by
  rw [show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128, Nat.cast_pow,
    Nat.cast_ofNat]
  refine ENNReal.div_le_div_right ?_ _
  have h' : (n : ℝ≥0∞) ≤ ((2 ^ k : ℕ) : ℝ≥0∞) := Nat.cast_le.mpr h
  rwa [Nat.cast_pow, Nat.cast_ofNat] at h'

/-- $2^k / 2^{128}$ is below one for $k < 128$. -/
theorem two_pow_div_fieldCard_lt_one {k : ℕ} (hk : k < 128) :
    (2 : ℝ≥0∞) ^ k / 2 ^ 128 < 1 := by
  have h : ((2 ^ k : ℕ) : ℝ≥0∞) < ((2 ^ 128 : ℕ) : ℝ≥0∞) :=
    Nat.cast_lt.mpr (Nat.pow_lt_pow_right (by norm_num) hk)
  rw [Nat.cast_pow, Nat.cast_pow, Nat.cast_ofNat, ← one_mul ((2 : ℝ≥0∞) ^ 128)] at h
  exact ENNReal.div_lt_of_lt_mul h

/-- **The value bind's numerator is at most 79** for the admitted instance: every record
dimension is at most 32 (`ZicclsmAdmitted.records_le`). -/
theorem ZicclsmAdmitted.valGather_le (adm : ZicclsmAdmitted) : adm.occupancy.valGather ≤ 79 :=
  adm.occupancy.valGather_le_of_records_le adm.records_le

variable (adm) in
/-- The numerator of the front's error is at most $2^{12}$: with $\log T \le 255$
(`ZicclsmAdmitted.logT_lt`), `valGather` at most 79 and $M \le 32$ it is at most 2470. -/
theorem frontChainZicclsm_numerator_le :
    9 * adm.layout.logT + 62 + adm.occupancy.valGather +
      cond adm.occupancy.any (adm.occupancy.M + 2) 0 ≤ 2 ^ 12 := by
  have ht := adm.logT_lt
  have hv := adm.valGather_le
  have hM := adm.M_le
  cases adm.occupancy.any <;> simp only [Bool.cond_true, Bool.cond_false] <;> omega

/-- **The front chain's error is at most $2^{12}/2^{128}$** for every admitted instance: the
numerator of `frontChainZicclsm_errBound` is at most $2^{12}$
(`frontChainZicclsm_numerator_le`). The bound $2^{11}$ fails: at $\log T = 255$ with both
families of dimension 32 the numerator is 2470. -/
theorem frontChainZicclsm_errBound_le :
    (frontChainZicclsm p view bitsOf CL CS).errBound ≤ 2 ^ 12 / 2 ^ 128 := by
  rw [frontChainZicclsm_errBound]
  exact natCast_div_fieldCard_le (frontChainZicclsm_numerator_le adm)

/-- **The front chain's error is below one** for every admitted instance
(`frontChainZicclsm_errBound_le`). -/
theorem frontChainZicclsm_errBound_lt_one :
    (frontChainZicclsm p view bitsOf CL CS).errBound < 1 :=
  (frontChainZicclsm_errBound_le p view bitsOf CL CS).trans_lt
    (two_pow_div_fieldCard_lt_one (by norm_num))

end BinaryJoltQed.Piop.Stages
