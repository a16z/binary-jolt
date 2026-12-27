import BinaryJoltQed.Piop.Stages.M.Outer.Batch
import BinaryJoltQed.Piop.Stages.ScopeBlock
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
chain outputs both outputs, and carries the claims of `router.slots` that `router.cycles` does
not read: `c_mem = α G_R(r_bit)`, the store increment claim of the value bind, the entry and
output claims at `x`, and with no family the rank side claims at `x`, which then have no index.

## The block

`frontChainZicclsm` is one block, one `run` line per stage in transcript order:

```
protocol
  input x
  run y ← fun _ => (spartanOuterZicclsmStage adm view bitsOf).script x
  run v ← fun _ => (Zicclsm.straddleValueBindStage start TL TS adm.occupancy).script y
  run s ← fun _ => (routerSlotsZicclsmStage adm view bitsOf G side deg).script
    (zicclsmFrontInput v)
  run w, oracles o ← fun _ => (zicclsmCyclesStage p view bitsOf adm.occupancy.any).script
    (zicclsmCyclesInput adm adm.occupancy.any s)
  output (zicclsmChainPair view bitsOf adm.occupancy.any s w), oracles o
```

Here `start` is the value bind's start (`zicclsmFrontStart`), `TL`, `TS` the load and store value
tables, `G` the gathers of the field tables' cells (`zicclsmFrontPolys`) and `side` the front's
side family (`ZicclsmFrontParams.slotSide`). `router.slots` and `router.cycles` take the form of
the admitted instance: with a family (`adm.occupancy.any`) the prefix stage and the hosted batch
with the gather member, with none the ordinary batch and the cycle routers.

| line | reads from earlier outputs |
|---|---|
| `spartan.outer` | nothing |
| value bind | `y`: all of it, passed on as `v.claims` |
| `router.slots` | `v`: `ρ₁`, `r₁`, `values` of `v.claims`, the summed gather claim |
| `router.cycles` | `s`: `r₁`, `x`, the five folds; with a family all of `s`, `residual + c_mem` |

The chain outputs `(s, w)`. The four lines are `Stage.Cert.bindScope` steps
(`frontChainZicclsm_cert`); the frame of each line holds the claims that later lines read: the
value identities, the data side claims and the claims beside the front (`zicclsmChainSide`).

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
* `zicclsmCyclesDeclared`, `zicclsmCyclesStage`: `router.cycles` with a declared family, at the
  tables of the admitted instance, and in either form.
* `zicclsmSlotsCarried`, `zicclsmSlotsCarriedPlain`: the claims of `router.slots` that
  `router.cycles` does not read, carried past it.
* `frontChainZicclsm`, `ZicclsmChainOut`, `zicclsmChainPost`: the front chain, its output and its
  output claims.

## Main statements

* `slotsToCyclesZicclsmPlain_iff`, `slotsToCyclesZicclsm_iff`: the output claims of
  `router.slots` are the input claims of `router.cycles` with the carried claims, without and with
  a declared family.
* `eval_zicclsmCycles`: the checks of the hosted batch of `router.cycles` at the tables of the
  admitted instance.
* `frontChainZicclsm_eq_bind`: the block is the four stages' scripts bound in order.
* `eval_frontChainZicclsm`: the verifier's checks, those of the four stages in transcript order.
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

/-! ## `router.cycles` in either form -/

variable (adm) in
/-- **The input of `router.cycles` in the form `straddle`**: with a family the slots output and
the pending cycle claim `residual + c_mem` (`SlotsPrefixOutput.zicclsmCycleInput`), with none
`r₁`, `x` and the five folds (`SlotsOrdinaryOutput.cyclesInput`). -/
def zicclsmCyclesInput : (straddle : Bool) →
    ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle →
      cond straddle (ZicclsmCycleInput (ZicclsmSlotsOut adm)) (CycleRoutersInput adm.layout.logT)
  | true, y => y.zicclsmCycleInput
  | false, y => y.cyclesInput

/-- The output of `router.cycles` in the form `straddle`. -/
abbrev ZicclsmCyclesOut (straddle : Bool) : Type :=
  cond straddle
    (WithValue (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell ×
      StraddleCyclesOut (ZicclsmSlotsOut adm) adm.occupancy adm.layout.logT)
      (StraddleBindDraws adm.occupancy))
    (CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell)

/-- **`router.cycles` in the form `straddle`**: with a family the hosted batch with the link draw
and the gather member (`zicclsmCyclesDeclared`), with none the cycle routers with their side
families on `r₁`, `x` and the folds. -/
def zicclsmCyclesStage : (straddle : Bool) →
    Stage O (cond straddle (ZicclsmCycleInput (ZicclsmSlotsOut adm))
      (CycleRoutersInput adm.layout.logT)) (ZicclsmCyclesOut view bitsOf straddle)
  | true => zicclsmCyclesDeclared p view bitsOf
  | false => (zicclsmCycleBatch adm view bitsOf).stageWithSide (p.cycleSides view bitsOf)

/-- `router.cycles` is certified in either form. -/
theorem zicclsmCyclesStage_cert (straddle : Bool) :
    (zicclsmCyclesStage p view bitsOf straddle).Cert := by
  cases straddle
  · exact (zicclsmCycleBatch adm view bitsOf).stageWithSide_cert
      (zicclsmCycleBatch_memberFacts adm view bitsOf) _
  · exact routerCyclesZicclsmStage_cert _ _
      ((zicclsmCycleBatch_memberFacts adm view bitsOf).comap _)
      (zicclsmLinkTables_readsNative view bitsOf)

/-- **The error of `router.cycles`** is `(5t + M + 3)/|F|` with a family and `(5t + 1)/|F|`
without one. -/
theorem zicclsmCyclesStage_errBound (straddle : Bool) :
    (zicclsmCyclesStage p view bitsOf straddle).errBound =
      ((cond straddle (5 * adm.layout.logT + adm.occupancy.M + 3)
        (5 * adm.layout.logT + 1) : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases straddle
  · exact zicclsmCyclesPlainConcrete_errBound adm view bitsOf (fun _ => p.H) (fun _ => p.native)
      p.mask
  · exact routerCyclesZicclsmStage_errBound _ _ rfl fun _ => rfl

/-! ## The output of the chain -/

/-- **The output of the front chain** in the form `straddle`: the output of `router.slots` and
that of `router.cycles`. -/
abbrev ZicclsmChainOut (straddle : Bool) : Type :=
  cond straddle
    (ZicclsmSlotsOut adm × ZicclsmCyclesOut view bitsOf true)
    (SlotsOrdinaryOutput adm.layout.logT (ZicclsmFrontOut adm) ×
      ZicclsmCyclesOut view bitsOf false)

/-- The chain's output from the outputs of `router.slots` and `router.cycles`. -/
def zicclsmChainPair : (straddle : Bool) →
    ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle →
      ZicclsmCyclesOut view bitsOf straddle → ZicclsmChainOut view bitsOf straddle
  | true, s, w => (s, w)
  | false, s, w => (s, w)

variable (adm) in
/-- **The claims about the committed data that pass beside the front**: every address chunk is
one-hot (`ZicclsmChunksOneHot`), and with a family every record table fits the trace
(`ZicclsmLinksValid`). -/
def zicclsmChainSide : (straddle : Bool) → O.Data → Prop
  | true, d => ZicclsmChunksOneHot adm bitsOf d ∧ ZicclsmLinksValid adm view bitsOf d
  | false, d => ZicclsmChunksOneHot adm bitsOf d

/-- **The output claims of the front chain** in the form `straddle`: the claims of
`router.slots` that `router.cycles` does not read (`zicclsmSlotsCarried`,
`zicclsmSlotsCarriedPlain`) and the output claims of `router.cycles`. -/
def zicclsmChainPost :
    (straddle : Bool) → ZicclsmChainOut view bitsOf straddle → O.Data → Prop
  | true, w, d => zicclsmSlotsCarried p view bitsOf Delta G w.1 d ∧
      (zicclsmCyclesStage p view bitsOf true).Post w.2 d
  | false, w, d => zicclsmSlotsCarriedPlain p view bitsOf w.1 d ∧
      (zicclsmCyclesStage p view bitsOf false).Post w.2 d

/-! ## The last two lines -/

variable (deg : ∀ y d i j, (p.slotSide view bitsOf Delta y d i).degreeOf j ≤ 2)

/-- **`router.slots` in the form `straddle`** with the front's side family (`slotSide`). -/
abbrev ZicclsmFrontParams.slotsForm (straddle : Bool) :
    Stage O (SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm))
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle) :=
  zicclsmSlotsForm straddle (zicclsmSlotsNative adm view bitsOf) G (p.slotSide view bitsOf Delta)
    deg

/-- **The `router.slots` and `router.cycles` lines with the `output` line are sound** from the
input claims of `router.slots` and the claims beside the front, when, with a family, the gather
tables are the value bind's and, with none, the carried claim `Delta` holds everywhere. The slots
claims and the claims beside give the input claims of `router.cycles` and the carried claims
(`slotsToCyclesZicclsm_iff`, `slotsToCyclesZicclsmPlain_iff`); a false carried claim stays
false, since `router.cycles` keeps the data. -/
theorem soundAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (quiet : straddle = false → ∀ g d, Delta g d)
    (y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)) (d : O.Data) :
    SoundAt (((p.slotsForm view bitsOf Delta G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script
          (zicclsmCyclesInput adm straddle s)).bind fun w =>
        outputLine (zicclsmChainPair view bitsOf straddle s w))
      d ((p.slotsForm view bitsOf Delta G deg straddle).Pre y d ∧
        zicclsmChainSide adm view bitsOf straddle d)
      (zicclsmChainPost p view bitsOf Delta G straddle)
      ((p.slotsForm view bitsOf Delta G deg straddle).errThen
        (zicclsmCyclesStage p view bitsOf straddle).errThenOutput) := by
  have cS := zicclsmSlotsForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindScope (frame := zicclsmChainSide adm view bitsOf straddle d) id fun s => ?_
  have post := zicclsmSlotsForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg s d
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) s d
    exact cC.bindScope (frame := zicclsmSlotsCarriedPlain p view bitsOf s d)
      (fun h => ⟨post.mpr (link.mpr h).1, (link.mpr h).2⟩) fun _ =>
        soundAt_output fun h => ⟨h.2, h.1⟩
  · have link := slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) s d
    exact cC.bindScope (frame := zicclsmSlotsCarried p view bitsOf Delta G s d)
      (fun h => ⟨post.mpr (link.mpr h).1, (link.mpr h).2⟩) fun _ =>
        soundAt_output fun h => ⟨h.2, h.1⟩

/-- **The `router.slots` and `router.cycles` lines with the `output` line are complete** from
the input claims of `router.slots` and the claims beside the front, under the premises of
`soundAt_slotsCycles`. -/
theorem completeAt_slotsCycles (straddle : Bool)
    (gather : straddle = true → ZicclsmGatherTablesRead view bitsOf G)
    (quiet : straddle = false → ∀ g d, Delta g d)
    {y : SlotsPrefixInput adm.layout.logT (ZicclsmFrontOut adm)} {d : O.Data}
    (pre : (p.slotsForm view bitsOf Delta G deg straddle).Pre y d)
    (side : zicclsmChainSide adm view bitsOf straddle d) :
    CompleteAt (((p.slotsForm view bitsOf Delta G deg straddle).script y).bind fun s =>
        ((zicclsmCyclesStage p view bitsOf straddle).script
          (zicclsmCyclesInput adm straddle s)).bind fun w =>
        outputLine (zicclsmChainPair view bitsOf straddle s w))
      d fun z e => e = d ∧ zicclsmChainPost p view bitsOf Delta G straddle z d := by
  have cS := zicclsmSlotsForm_cert straddle _ (zicclsmSlotsNative_facts adm view bitsOf) G _ deg
  refine cS.bindComplete pre fun s h => ?_
  have post := zicclsmSlotsForm_post straddle (zicclsmSlotsNative adm view bitsOf) G _ deg s d
  have cC := zicclsmCyclesStage_cert p view bitsOf straddle
  cases straddle
  · have link := (slotsToCyclesZicclsmPlain_iff p view bitsOf Delta G (quiet rfl) s d).mp
      ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw⟩
  · have link := (slotsToCyclesZicclsm_iff p view bitsOf Delta G (gather rfl) s d).mp
      ⟨post.mp h, side⟩
    exact cC.bindComplete link.1 fun w hw => completeAt_output ⟨rfl, link.2, hw⟩

/-! ## The front chain -/

variable
  (CL : (m : ℕ) → Zicclsm.FamilyCells O (m + 6) 0 (Zicclsm.loadValueTables adm view bitsOf m))
  (CS : (m : ℕ) → Zicclsm.FamilyCells O (m + 7) 1 (Zicclsm.storeValueTables adm view bitsOf m))

/-- `spartan.outer` of the mask-2 verifier. -/
local notation "outerZ" => spartanOuterZicclsmStage adm view bitsOf

/-- The value bind of the admitted instance's declared families. -/
local notation "bindZ" => Zicclsm.straddleValueBindStage (zicclsmFrontStart adm view bitsOf)
  (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
  adm.occupancy

/-- `router.slots` with the gathers of the cells and the front's side family. -/
local notation "slotsZ" => routerSlotsZicclsmStage adm view bitsOf
  (Zicclsm.GatherPolys.slotGathers (zicclsmFrontPolys adm view bitsOf CL CS))
  (p.slotSide view bitsOf (zicclsmFrontDelta adm view bitsOf))
  (degreeOf_frontSide_le _ (p.dataSide view bitsOf) (p.degreeOf_dataSide_le view bitsOf))

/-- `router.cycles` in the form of the admitted instance. -/
local notation "cyclesZ" => zicclsmCyclesStage p view bitsOf adm.occupancy.any

/-- **The messages and challenges of the front chain**: those of the four stages in transcript
order, and the empty output line. -/
abbrev frontChainZicclsmSpec : OracleProtocolSpec :=
  (outerZ).spec.append fun _ => (bindZ).spec.append fun _ => (slotsZ).spec.append fun _ =>
    (cyclesZ).specThenOutput

/-- **The front chain of the `RV64I_Zicclsm` verifier**: `spartan.outer`, the value bind,
`router.slots` and `router.cycles`, one `run` line each, outputting the outputs of `router.slots`
and of `router.cycles` (module docstring, "The block"). Its input claims are the residual claim
of `spartan.outer`, the value identities, the zero data side claims and the claims beside the
front (`zicclsmChainSide`); its output claims are the carried claims of `router.slots` and the
output claims of `router.cycles` (`zicclsmChainPost`). Each challenge is charged by the stage
that draws it, and the error bound is the sum of the four stage bounds. -/
def frontChainZicclsm : Stage O SpartanOuterInput (ZicclsmChainOut view bitsOf adm.occupancy.any)
    where
  spec := frontChainZicclsmSpec p view bitsOf CL CS
  script :=
    protocol
      input x
      run y ← fun _ => (outerZ).script x
      run v ← fun _ => (bindZ).script y
      run s ← fun _ => (slotsZ).script (zicclsmFrontInput v)
      run w, oracles o ← fun _ => (cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)
      output (zicclsmChainPair view bitsOf adm.occupancy.any s w), oracles o
  Pre x d := ((outerZ).Pre x d ∧
      Zicclsm.StraddleValuesHold (Zicclsm.loadValueTables adm view bitsOf)
        (Zicclsm.storeValueTables adm view bitsOf) adm.occupancy d ∧
      ∀ i, p.dataSide view bitsOf d i = 0) ∧
    zicclsmChainSide adm view bitsOf adm.occupancy.any d
  Post := zicclsmChainPost p view bitsOf (zicclsmFrontDelta adm view bitsOf)
    (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers adm.occupancy.any
  err := (outerZ).errThen <| (bindZ).errThen <| (slotsZ).errThen (cyclesZ).errThenOutput
  errBound := (outerZ).errBound + (bindZ).errBound + (slotsZ).errBound + (cyclesZ).errBound

/-- **The front chain is four `run` lines and the output line**, by definition: each stage's
script followed by the rest of the block at its output. -/
theorem frontChainZicclsm_eq_bind (x : SpartanOuterInput) :
    (frontChainZicclsm p view bitsOf CL CS).script x =
      ((outerZ).script x).bind fun y =>
      ((bindZ).script y).bind fun v =>
      ((slotsZ).script (zicclsmFrontInput v)).bind fun s =>
      ((cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)).bind fun w =>
      outputLine (zicclsmChainPair view bitsOf adm.occupancy.any s w) :=
  rfl

/-- **The front chain of the `RV64I_Zicclsm` verifier is certified** when, with a declared
family, the gather tables of `router.cycles` are the value bind's (`ZicclsmGatherTablesRead`),
which holds at the cells of the admitted instance (`frontChainZicclsm_cert_cells`). The proof
runs the block one line at a time (`Stage.Cert.bindScope`, `Stage.Cert.bindComplete`) with the
seams `zicclsmFront_valueBind_pre` and `zicclsmFront_slots_pre`; the last two lines are
`soundAt_slotsCycles` and `completeAt_slotsCycles`. With no family the carried claim, the store
increment claim, holds everywhere (`Zicclsm.valueBindDeltaHolds_of_store_eq_none`). -/
theorem frontChainZicclsm_cert
    (gather : adm.occupancy.any = true →
      ZicclsmGatherTablesRead view bitsOf
        (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers) :
    (frontChainZicclsm p view bitsOf CL CS).Cert := by
  have quiet : adm.occupancy.any = false → ∀ g d, zicclsmFrontDelta adm view bitsOf g d :=
    fun h => Zicclsm.valueBindDeltaHolds_of_store_eq_none _
      (adm.records_eq_none_of_any_eq_false h).2
  have cO := spartanOuterZicclsmStage_cert adm view bitsOf
  have cV := Zicclsm.straddleValueBindStage_cert (zicclsmFrontStart adm view bitsOf)
    (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
    adm.occupancy
  have cS := routerSlotsZicclsmStage_cert adm view bitsOf
    (zicclsmFrontPolys adm view bitsOf CL CS).slotGathers
    (p.slotSide view bitsOf (zicclsmFrontDelta adm view bitsOf))
    (degreeOf_frontSide_le (zicclsmFrontDelta adm view bitsOf) (p.dataSide view bitsOf)
      (p.degreeOf_dataSide_le view bitsOf))
  have cC := zicclsmCyclesStage_cert p view bitsOf adm.occupancy.any
  have hV := zicclsmFront_valueBind_pre adm view bitsOf
  have hS := zicclsmFront_slots_pre (p.dataSide view bitsOf) adm view bitsOf CL CS
    (p.degreeOf_dataSide_le view bitsOf)
  refine Stage.Cert.of_inputs (fun x d tr => ?_) (fun x d pre => ?_) (fun x d => ?_)
    fun path => ?_
  · exact eval_bind_keeps (cO.keeps x d) (fun _ => eval_bind_keeps (cV.keeps _ d) fun _ =>
      eval_bind_keeps (cS.keeps _ d) fun _ => eval_bind_keeps (cC.keeps _ d) fun _ _ => rfl) tr
  · obtain ⟨⟨outer, values, data⟩, side⟩ := pre
    refine cO.bindComplete outer fun y h₁ => cV.bindComplete ((hV y d).mpr ⟨h₁, values⟩)
      fun v h₂ => ?_
    exact completeAt_slotsCycles p view bitsOf _ _ _ adm.occupancy.any gather quiet
      ((hS v d).mp ⟨h₂, data⟩) side
  · refine cO.bindScope (frame := _ ∧ _ ∧ zicclsmChainSide adm view bitsOf adm.occupancy.any d)
      (fun ⟨outer, values, data, side⟩ => ⟨⟨outer, values, data⟩, side⟩) fun y => ?_
    refine cV.bindScope (frame := (∀ i, p.dataSide view bitsOf d i = 0) ∧
      zicclsmChainSide adm view bitsOf adm.occupancy.any d)
      (fun ⟨h, rest⟩ => ⟨((hV y d).mp h).1, ((hV y d).mp h).2, rest⟩) fun v => ?_
    exact (soundAt_slotsCycles p view bitsOf _ _ _ adm.occupancy.any gather quiet _ d).weaken
      (fun ⟨h, side⟩ => ⟨((hS v d).mpr h).1, ((hS v d).mpr h).2, side⟩) fun _ _ h => h
  · exact (cO.sum_errThen_le (cV.sum_errThen_le (cS.sum_errThen_le cC.sum_errThenOutput_le))
      path).trans_eq (by simp only [frontChainZicclsm, add_assoc])

open Interactive in
/-- **The transcript of the front chain**: the transcripts of the four stages in order, and the
empty transcript of the output line. -/
def frontChainZicclsmTranscript (trOuter : OracleTranscript (outerZ).spec)
    (trBind : OracleTranscript (bindZ).spec) (trSlots : OracleTranscript (slotsZ).spec)
    (trCycles : OracleTranscript (cyclesZ).spec) :
    OracleTranscript (frontChainZicclsmSpec p view bitsOf CL CS) :=
  Generic.Transcript.append _ (fun _ => _) trOuter <|
  Generic.Transcript.append _ (fun _ => _) trBind <|
  Generic.Transcript.append _ (fun _ => _) trSlots <|
  Generic.Transcript.append _ (fun _ => _) trCycles ⟨⟩

open Interactive in
/-- One `run` line whose stage evaluates to `(c, y, d)`, followed by a rest that evaluates to
`(c', z)` at `y`: the checks `c ++ c'` and the rest's output and data. -/
private theorem eval_run_of {In Out B : Type} {q : OracleProtocolSpec} {s : Stage O In Out}
    {k : Out → Choreo .oracle (.base O) O Unit Unit B q} {x : In} {d : O.Data}
    {tr₁ : OracleTranscript s.spec} {tr : OracleTranscript q} {c c'} {y : Out} {z}
    (h : (s.script x).eval d tr₁ = (c, y, d)) (hk : (k y).eval d tr = (c', z)) :
    ((s.script x).bind k).eval d (Generic.Transcript.append _ (fun _ => _) tr₁ tr) =
      (c ++ c', z) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]
  dsimp only
  rw [hk]

open Interactive in
/-- **The checks of the last two lines of the front chain**, `router.slots` and `router.cycles`,
as the checks of the two stages in the form of the admitted instance, at the output of the value
bind `v`. -/
theorem eval_frontChainZicclsm_slotsCycles (d : O.Data)
    (v : Zicclsm.ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy)
    (trSlots : OracleTranscript (slotsZ).spec) (trCycles : OracleTranscript (cyclesZ).spec) :
    (((slotsZ).script (zicclsmFrontInput v)).bind fun s =>
        ((cyclesZ).script (zicclsmCyclesInput adm adm.occupancy.any s)).bind fun w =>
          outputLine (zicclsmChainPair view bitsOf adm.occupancy.any s w)).eval d
        (Generic.Transcript.append _ (fun _ => _) trSlots
          (Generic.Transcript.append _ (fun _ => _) trCycles ⟨⟩)) =
      let slots := ((slotsZ).script (zicclsmFrontInput v)).eval d trSlots
      let cycles := ((cyclesZ).script
        (zicclsmCyclesInput adm adm.occupancy.any slots.2.1)).eval d trCycles
      (slots.1 ++ cycles.1,
        zicclsmChainPair view bitsOf adm.occupancy.any slots.2.1 cycles.2.1, d) := by
  erw [eval_stage_bind (routerSlotsZicclsmStage_cert adm view bitsOf _ _ _),
    eval_stage_bind (zicclsmCyclesStage_cert p view bitsOf _)]
  exact Prod.ext (congrArg (_ ++ ·) (List.append_nil _)) rfl

open Interactive in
/-- **The verifier's checks of the front chain**, one `run` line at a time in transcript order.

1. `spartan.outer` (`eval_laneOuter`): on the draws `τ`, `β`, the rounds and the sent values
   `az`, `bz`, `cz`, the round checks of the rounds decoded from the claim `0`, which give the
   point `r`, then the terminal check `v' = β · eq(τ, r) · (az · bz + cz)`. The output point is
   `ρ₁ = r_{0..5}`, `r₁ = r_{6..}`.
2. The value bind (`Zicclsm.eval_straddleValueBind`): for each declared family, loads first, the
   check `∑_i v_i = 0` on the sent fields (`Zicclsm.straddleValueBindChecks`); its output is the
   outer output with each family's point, fields and coefficients as read off the transcript.
3. `router.slots` and 4. `router.cycles`: the checks of each stage in the form of the admitted
   instance (`eval_frontChainZicclsm_slotsCycles`). Their transcripts and outputs have types that
   depend on whether a straddle family is declared, so for a general instance they stay as the
   stages' checks: `eval_routerSlotsOrdinary` and `eval_prefixRouterSlotsSide` write those of
   `router.slots` in either form, `eval_zicclsmCycles` and `eval_routerCyclesZicclsm` those of
   `router.cycles` with a family.

The chain outputs the outputs of `router.slots` and `router.cycles` and keeps the committed data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:223-243` (the value bind between
`spartan.outer` and `router.slots`),
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream` (lines 106-120:
the input of `router.cycles`). -/
theorem eval_frontChainZicclsm (x : SpartanOuterInput) (d : O.Data)
    (τ : Fin (6 + adm.layout.logT) → F128) (β : Unit → F128)
    (rounds : OracleTranscript
      (laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)).roundsSpec)
    (sent : SpartanOuterValues)
    (load : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 6) 0) adm.occupancy.load)
    (store : Zicclsm.IfDeclared (fun m => Zicclsm.ValueDraws (m + 7) 1) adm.occupancy.store)
    (trSlots : OracleTranscript (slotsZ).spec) (trCycles : OracleTranscript (cyclesZ).spec) :
    ((frontChainZicclsm p view bitsOf CL CS).script x).eval d
        (frontChainZicclsmTranscript p view bitsOf CL CS
          (laneOuterTranscript adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
            τ β rounds sent)
          (Zicclsm.straddleValueBindTranscript (zicclsmFrontStart adm view bitsOf)
            (Zicclsm.loadValueTables adm view bitsOf) (Zicclsm.storeValueTables adm view bitsOf)
            adm.occupancy load store)
          trSlots trCycles) =
      -- `spartan.outer`: rounds from the claim 0 to the point `r`, then `az`, `bz`, `cz`
      let B := laneOuterBatch adm.layout.logT (zicclsmOuterWitness adm view bitsOf)
      let tr := B.decode 0 rounds
      let r := B.point tr
      let outer : LaneOuterOutput adm.layout.logT :=
        ⟨fun i => r (Fin.castAdd adm.layout.logT i), fun i => r (Fin.natAdd 6 i), sent⟩
      -- the value bind: one zero-sum check per declared family
      let bind : Zicclsm.ValueBindOutput (LaneOuterOutput adm.layout.logT) adm.occupancy :=
        ⟨outer, load, store⟩
      -- `router.slots` and `router.cycles`, in the form of the admitted instance
      let slots := ((slotsZ).script (zicclsmFrontInput bind)).eval d trSlots
      let cycles := ((cyclesZ).script
        (zicclsmCyclesInput adm adm.occupancy.any slots.2.1)).eval d trCycles
      ((B.roundChecks 0 tr ++
          [⟨"terminal", decide (B.finalValue 0 tr =
            β () * (eq τ r * (sent.az * sent.bz + sent.cz)))⟩]) ++
        (Zicclsm.straddleValueBindChecks adm.occupancy load store ++ (slots.1 ++ cycles.1)),
        zicclsmChainPair view bitsOf adm.occupancy.any slots.2.1 cycles.2.1, d) := by
  rw [frontChainZicclsm_eq_bind]
  unfold frontChainZicclsmTranscript
  exact eval_run_of
    (eval_laneOuter adm.layout.logT (zicclsmOuterWitness adm view bitsOf) x d τ β rounds sent)
    (eval_run_of (Zicclsm.eval_straddleValueBind _ _ _ adm.occupancy _ d load store)
      (eval_frontChainZicclsm_slotsCycles p view bitsOf CL CS d _ trSlots trCycles))

/-- **The front chain with no declared family is certified**, with no premise. -/
theorem frontChainZicclsm_cert_of_any_eq_false (h : adm.occupancy.any = false) :
    (frontChainZicclsm p view bitsOf CL CS).Cert :=
  frontChainZicclsm_cert p view bitsOf CL CS fun t => absurd (h.symm.trans t) Bool.false_ne_true

/-- **The error of the front chain** is `(9t + 64 + M + valGather)/|F|` with a declared family
and `(9t + 62 + valGather)/|F|` without one: `(4t + 25)/|F|` for `spartan.outer`,
`valGather/|F|` for the value bind, `36/|F|` for `router.slots` and `(5t + M + 3)/|F|` or
`(5t + 1)/|F|` for `router.cycles`. For the admitted instance the numerator is at most $2^{12}$,
so the error is at most $2^{12}/2^{128}$ (`frontChainZicclsm_errBound_le`). -/
theorem frontChainZicclsm_errBound :
    (frontChainZicclsm p view bitsOf CL CS).errBound =
      ((9 * adm.layout.logT + 62 + adm.occupancy.valGather +
        cond adm.occupancy.any (adm.occupancy.M + 2) 0 : ℕ) : ℝ≥0∞) /
        Fintype.card F128 := by
  rw [show (frontChainZicclsm p view bitsOf CL CS).errBound = (outerZ).errBound +
      (bindZ).errBound + (slotsZ).errBound + (cyclesZ).errBound from rfl,
    spartanOuterZicclsmStage_errBound, Zicclsm.straddleValueBindStage_errBound,
    routerSlotsZicclsmStage_errBound, zicclsmCyclesStage_errBound, ENNReal.div_add_div_same,
    ENNReal.div_add_div_same, ENNReal.div_add_div_same]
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
