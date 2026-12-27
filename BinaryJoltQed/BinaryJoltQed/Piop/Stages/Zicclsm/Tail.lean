import BinaryJoltQed.Piop.Stages.Ports.Degrees
import BinaryJoltQed.Piop.Stages.Ports.Read
import BinaryJoltQed.Piop.Stages.Ports.Value
import BinaryJoltQed.Piop.Stages.Tail
import BinaryJoltQed.Piop.Stages.Zicclsm.BytecodeCert
import BinaryJoltQed.Piop.Stages.Zicclsm.FieldTables
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Route

/-!
# The `RV64I_Zicclsm` tail: five stages in one block

The tail of a public single-segment `RV64I_Zicclsm` proof runs, in transcript order,
`memory.read` with the straddle ports, `memory.value` with the port writes, `memory.bytecode` with
the hosted port members, `reduce.cycles` and `open.columns`. The block `zicclsmTail` is

```
protocol
  input x
  run y ← fun _ => (memoryReadPortsStage H hasStore bitsOf).script (zicclsmReadInputOf x)
  run z ← fun _ => (memoryValuePortsStage admitted bitsOf H).script (valueInputOfRead y.openings)
  run b ← fun _ => (memoryBytecodeZicclsmStage A bitsOf G ZicclsmPortInput.points
    (zicclsmPortPublics plan pubOf) table).script
      (zicclsmBytecodeInputOf x y z, zicclsmPortInputOf x.ports y z)
  run c ← fun _ => (cycleReductionStage view shape).script (zicclsmCycleInputOf x y z b)
  run u, oracles o ← fun _ => (columnOpeningStage view shape oracle).script c
  output u, oracles o
```

with `hasStore` the store family's presence and `A` the admitted Zicclsm instance on the layout
of `admitted` (`ZicclsmAdmitted.onLayout`).

* The port members of `memory.bytecode` read the port values of the two memory stages: the
  port input carries `γ_mem`, `port_ra` and `port_wa` of `memory.read` and the port writes of
  `memory.value` (`zicclsmPortInputOf`), and `PortAccess` and `PortWrite` take their targets
  from them (`zicclsmPortPublics`), as Rust's `PortBatchInputs::new` does
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:38-120`).

* The straddle families change the shape of `reduce.cycles` (`zicclsmCycleShape`): with a family
  declared, the bits reduction reduces `IncLink` when the load family is declared and then the
  straddle address claim, and the family member reduces the store increment claim when the store
  family is declared and then the port endpoint claims. Without a family it has the RV64I shape.
* The `IncLink` claim follows the load family, not the presence of some family: Rust reduces it
  when `router.cycles` sends `Inc`
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:234-240`), which it does only
  with a load family
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs:406`).
* `open.columns` takes the deferred branch exactly when a family is declared and the committed
  table grows (`familyDeferred`), and the sheet fold otherwise; the tail is stated for both.

## Wiring

Each line runs on an input that a named function builds from the tail input `x` and the outputs
`y`, `z`, `b` of the earlier lines; the table lists what each takes from where.

* `memory.read`, `zicclsmReadInputOf x`: from `x`, the bit point `p = x_{s,0:6}`, `r₃`, the
  claims `rs1`, `rs2`, `rdPre`, `ramRead` and, with a family, `c_mem`.
* `memory.value`, `valueInputOfRead y.openings`: from `memory.read`, the openings
  `registersVal`, `ramVal`, `ramFinal`, the points `a_ram`, `p`, `r₄` and `γ_p`.
* `memory.bytecode`, `zicclsmBytecodeInputOf x y z`: from `x`, `x_s`, `r₃`, the fetched claims
  and `Code(r₃)`; from `memory.read`, `a_ram`, `r₄`, `rs1Ra`, `rs2Ra` and the read `rdWa`; from
  `memory.value`, `r₅`, the written `rdWa` and `store`. Beside it, `zicclsmPortInputOf x.ports y z`:
  the router data of `x`; from `memory.read`, `a_ram`, `p`, `r₄`, `γ_mem`, `port_ra` and
  `port_wa`; from `memory.value`, `r₅` and the port writes.
* `reduce.cycles`, `zicclsmCycleInputOf x y z b`: from `x`, `x_s`, `r₃`, the claims
  `VariantBits`, `Pos₀`, `Pos₁`, `ShouldBranch`, the added column claims and the store increment
  claim; from `memory.read`, the read `ramRa`, `a_ram` and `r₄`; from `memory.value`, the value
  `ramRa`, `Inc` and `r₅`; from `memory.bytecode`, the address claim `z_bc`, the address point
  `a_bc`, the five folds and the endpoint values, which give the port claims.
* `open.columns`: the output of `reduce.cycles` as it is.

The error of the tail is the sum of the five stage errors (`zicclsmTailStage_errBound`). With no
family it is the RV64I tail's error (`zicclsmTailStage_errBound_eq_rv64i`); with one it is at
most the closed form of `zicclsmTailStage_errBound_le`.

## Main definitions

* `ZicclsmAdmitted.onLayout`: the admitted Zicclsm instance moved to an equal layout.
* `zicclsmCycleShape`, `zicclsmFamily`: the batch shape of `reduce.cycles` and its family claims.
* `ZicclsmTailInput`, `zicclsmReadInputOf`, `zicclsmBytecodeInputOf`, `zicclsmCycleRecordOf`,
  `zicclsmCycleInputOf`: the tail input and the input of each stage.
* `ZicclsmTailRouterClaims`, `ZicclsmTailInputHolds`: the claims before the tail.
* `zicclsmTailSpec`, `zicclsmTail`, `zicclsmTailStage`: the block and its stage.

## Main statements

* `ZicclsmAdmitted.onLayout_eq`: moving to an equal layout gives the same instance.
* `zicclsmTailStage_errBound`: the error is the sum of the five stage errors.
* `zicclsmTailStage_errBound_of_any_eq_false`, `zicclsmTailStage_errBound_eq_rv64i`: with no
  family, the closed form and the equality with the RV64I tail.
* `zicclsmTailStage_errBound_le`: with a family, the closed-form bound.

## Scope

* With no family declared the tail still runs the port read stage, but on an empty plan: there
  is no accessor and no writer, so the tail input carries no `c_mem` and `memory.read` draws only
  `(τ, γ, γ_p)` (`zicclsmReadDraws_of_any_eq_false`), as Rust's empty plan does
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:190-195`). The no-family
  statements are equalities of error bounds, not of protocols.
* The closed-form bound with a family (`zicclsmTailStage_errBound_le`) needs a declared family
  and the two geometry bounds `d` and `e` on the cycle and base chunks.
* The port model of `memory.bytecode` differs from Rust's port members as the scope of
  `Ports/Relations.lean` lists (affine constants, draw-dependent padding, the lane-weighted
  store increment).

## Implementation notes

`memory.read` and `memory.value` with ports are stated over an RV64I `Admitted` record, and
`memory.bytecode` over the Zicclsm instance. The tail takes both, with equal layouts, and runs
`memory.bytecode` on the Zicclsm instance moved to the layout of `admitted`, which is the same
instance (`ZicclsmAdmitted.onLayout_eq`), so that every stage reads one bit table `bitsOf`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`: `memory.read`
  (lines 42-54), `memory.value` (lines 81-104) and `memory.bytecode` with the port members
  (lines 106-240).
* `crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117): the store
  increment claims come before the straddle port claims
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::take_straddles`,
  lines 202-205).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::draw_challenges`
  (lines 400-438): five coefficients, `IncLink`'s when linked, then the straddle coefficients;
  the one straddle claim is the address claim
  (`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::column_claims`,
  lines 175-196).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::draw_family` (lines 284-300):
  the family member is present exactly when some family record is live.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal Interactive.Choreo.ProtocolNotation

/-! ## The layout of the instance -/

namespace ZicclsmAdmitted

/-- **The admitted instance on an equal layout** `L`: the same statement, occupancy, census and
placement, with the layout `L` and the public rows of the statement at its sizes. It is the same
instance (`onLayout_eq`); its layout is `L` by definition, so stages stated over another record
with layout `L` read the same bit table. -/
def onLayout (adm : ZicclsmAdmitted) (L : StageLayout) (h : adm.layout = L) :
    ZicclsmAdmitted where
  statement := adm.statement
  header := adm.header
  layout := L
  logT_eq := h ▸ adm.logT_eq
  logKRam_eq := h ▸ adm.logKRam_eq
  ramFive := h ▸ adm.ramFive
  logKBytecode_eq := h ▸ adm.logKBytecode_eq
  pub := statementPublicRows adm.statement adm.io adm.header.finalPc L.logKRam L.logKBytecode
  ramAligned := adm.ramAligned
  admissible := h ▸ adm.admissible
  protectedWords := adm.protectedWords
  protectedOf := h ▸ adm.protectedOf
  occupancy := adm.occupancy
  census := adm.census
  ranks := adm.ranks
  ranks_le := adm.ranks_le
  records_clog := adm.records_clog
  ranks_lt := adm.ranks_lt
  placement := adm.placement
  rects_eq_nil := adm.rects_eq_nil
  io := adm.io
  ioOf := adm.ioOf
  pub_eq := rfl
  imageInRam := adm.imageInRam
  finalChecked := adm.finalChecked

/-- **Moving to an equal layout gives the same instance.** -/
theorem onLayout_eq (adm : ZicclsmAdmitted) (L : StageLayout) (h : adm.layout = L) :
    adm.onLayout L h = adm := by
  subst h
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, pub_eq⟩ := adm
  subst pub_eq
  rfl

end ZicclsmAdmitted

/-! ## The shape of `reduce.cycles` -/

variable {O : OracleBundle}

/-- **The batch shape of `reduce.cycles` under mask 2**, with `ports` straddle port claims. With
no family declared it is the RV64I shape: no added claim and no family member. With a family
declared the bits reduction adds `IncLink` when the load family is declared, then the straddle
address claim, and the family member reduces the store increment claim when the store family is
declared, then the `ports` port claims.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:221-240`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::draw_family` (lines 284-300) -/
def zicclsmCycleShape (occ : ZicclsmOccupancy) (L : StageLayout) (mirror : MirrorSet L.widths)
    (ports : ℕ) : CycleBatchShape L where
  mirror := mirror
  addedCount := occ.hasLoad.toNat + occ.any.toNat
  familyCount := cond occ.any (some (occ.hasStore.toNat + ports)) none

/-- Without a family the shape has no added claim and no family member. -/
theorem zicclsmCycleShape_of_any_eq_false {occ : ZicclsmOccupancy} (h : occ.any = false)
    (L : StageLayout) (mirror : MirrorSet L.widths) (ports : ℕ) :
    zicclsmCycleShape occ L mirror ports = ⟨mirror, 0, none⟩ := by
  have hl : occ.hasLoad = false := by
    rw [(occ.any_eq_false_iff).mp h]
    rfl
  simp only [zicclsmCycleShape, h, hl, Bool.toNat_false, Bool.cond_false, Nat.add_zero]

/-- The family member reduces at most the store increment claim and the port claims. -/
theorem familySize_zicclsmCycleShape_le (occ : ZicclsmOccupancy) (L : StageLayout)
    (mirror : MirrorSet L.widths) (ports : ℕ) :
    familySize (zicclsmCycleShape occ L mirror ports) ≤ occ.hasStore.toNat + ports := by
  unfold familySize zicclsmCycleShape
  cases occ.any
  · exact Nat.zero_le _
  · exact le_rfl

/-- **The family claims of `reduce.cycles`**: the store increment claim when the store family is
declared, then the port claims, as `take_straddles` orders them
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:202-205`). -/
def zicclsmFamily {T : Type} {occ : ZicclsmOccupancy} {L : StageLayout}
    {mirror : MirrorSet L.widths} {ports : ℕ} (delta : Fin occ.hasStore.toNat → T)
    (endpoints : Fin ports → T) : Fin (familySize (zicclsmCycleShape occ L mirror ports)) → T :=
  fun i => Fin.append delta endpoints
    ⟨i.val, i.isLt.trans_le (familySize_zicclsmCycleShape_le occ L mirror ports)⟩

/-! The four occupancy regimes: `IncLink` follows the load family alone. -/

example (L : StageLayout) (mirror : MirrorSet L.widths) (n : ℕ) :
    (zicclsmCycleShape ⟨none, none⟩ L mirror n).addedCount = 0 ∧
      (zicclsmCycleShape ⟨none, none⟩ L mirror n).familyCount = none := ⟨rfl, rfl⟩

example (L : StageLayout) (mirror : MirrorSet L.widths) (n : ℕ) :
    (zicclsmCycleShape ⟨some 0, none⟩ L mirror n).addedCount = 2 ∧
      (zicclsmCycleShape ⟨some 0, none⟩ L mirror n).familyCount = some n := by
  refine ⟨rfl, ?_⟩
  show some (0 + n) = some n
  rw [Nat.zero_add]

example (L : StageLayout) (mirror : MirrorSet L.widths) (n : ℕ) :
    (zicclsmCycleShape ⟨none, some 0⟩ L mirror n).addedCount = 1 ∧
      (zicclsmCycleShape ⟨none, some 0⟩ L mirror n).familyCount = some (1 + n) := ⟨rfl, rfl⟩

example (L : StageLayout) (mirror : MirrorSet L.widths) (n : ℕ) :
    (zicclsmCycleShape ⟨some 2, some 1⟩ L mirror n).addedCount = 2 ∧
      (zicclsmCycleShape ⟨some 2, some 1⟩ L mirror n).familyCount = some (1 + n) :=
  ⟨rfl, rfl⟩

/-! ## The input of the tail -/

variable {admitted : Admitted} (view : TableView admitted O) (occ : ZicclsmOccupancy)
  (PortIn : Type)

/-- **The input of the mask-2 tail**: the points and claims that the stages before the tail
leave for it. Over the RV64I tail input (`TailInput`) it adds, when a family is declared, the
virtual read `c_mem` of `router.slots` and the code claim `Code(r₃)` of `router.cycles`; it
also adds the router data of the port members of `memory.bytecode` and, when the store family is
declared, the store increment claim of the straddle value bind. The added column claims are
`IncLink` when the load family is declared and the straddle address claim when a family is.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`
(lines 356-378), `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:221-240` -/
structure ZicclsmTailInput where
  /-- The slot point `x_s` of `router.slots`; its first six coordinates are the bit point `p`. -/
  x : Fin 17 → F128
  /-- The cycle point `r₃` of `router.cycles`. -/
  r₃ : Fin admitted.logT → F128
  /-- The claimed value of `Rs1(p, r₃)`. -/
  rs1Value : F128
  /-- The claimed value of `Rs2(p, r₃)`. -/
  rs2Value : F128
  /-- The claimed value of `RdPre(p, r₃)`. -/
  rdPreValue : F128
  /-- The claimed value of `RamRead⁺(p, r₃)`. -/
  ramReadValue : F128
  /-- The claimed virtual read `c_mem` of `router.slots`, present when a family is declared:
  the plan gives each declared family an accessor (`zicclsmReadsVirtually_eq_any`), and Rust
  takes `c_mem` as an `Option` that `memory.read` accepts exactly when a family reads
  virtually (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:480-503`,
  `crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:354-371`). -/
  cMem : Fin occ.any.toNat → F128
  /-- The fetched claims of `router.cycles` that `memory.bytecode` reads, as in `TailInput`. -/
  fetched : Verifier.Stages.Memory.Bytecode.Claims
  /-- The code claim `Code(r₃)`, present when a family is declared. -/
  code : Fin occ.any.toNat → F128
  /-- The router data of the port members of `memory.bytecode`; the port values come from
  `memory.read` and `memory.value`. -/
  ports : PortIn
  /-- The claim `VariantBits(x_{s,0:10}, r₃)`. -/
  variantBits : F128
  /-- The claim `Pos₀(x_{s,6:9}, r₃)`. -/
  posRa0 : F128
  /-- The claim `Pos₁(x_{s,9:12}, r₃)`. -/
  posRa1 : F128
  /-- The claim `ShouldBranch(r₃)`. -/
  shouldBranch : F128
  /-- The added column claims: `IncLink` with a load family, then the straddle address claim. -/
  added : Fin (occ.hasLoad.toNat + occ.any.toNat) → AddedColumnClaim view.traceColumns
  /-- The store increment claim of the straddle value bind, with a store family. -/
  delta : Fin occ.hasStore.toNat → TensorClaim view

variable {view occ PortIn}

/-! ## The input of each stage -/

/-- **The input of `memory.read` with ports**: the bit point `p = x_{s,0:6}`, `r₃`, the four read
claims and, when a family reads virtually, the virtual read `c_mem` of the tail input, which is
present exactly when a family is declared. Under a port plan both conditions are `occ.any`
(`zicclsmReadsVirtually_eq_any`), so the sum over the present `c_mem` is that one value.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::ReadInputs::upstream`
(lines 490-503) and `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:42-54` -/
def zicclsmReadInputOf {virtual : Bool} (x : ZicclsmTailInput view occ PortIn) :
    ReadPortsInput admitted virtual :=
  ⟨⟨slice x.x 0 6, x.r₃, x.rs1Value, x.rs2Value, x.rdPreValue, x.ramReadValue⟩,
    fun _ => ∑ i, x.cMem i⟩

/-- **A family reads virtually exactly when one is declared**: the plan gives each declared
family one accessor, so `memory.read` takes `c_mem` and draws `γ_mem` exactly when
`occ.any`. -/
theorem zicclsmReadsVirtually_eq_any {a t : ℕ} {H : PortMemoryHooks O a t}
    (plan : ZicclsmPortPlan occ H) : H.readsVirtually = occ.any := by
  have card : H.accessors = Fintype.card (OccupiedSlot occ) :=
    (Fintype.card_fin _).symm.trans (Fintype.card_congr plan.accessor).symm
  rw [PortMemoryHooks.readsVirtually, card]
  cases any : occ.any with
  | false =>
    have : IsEmpty (OccupiedSlot occ) := by
      rw [(occ.any_eq_false_iff).mp any]
      exact ⟨fun ⟨s, hs⟩ => by cases s <;> exact absurd hs (by decide)⟩
    exact decide_eq_false (not_not.mpr Fintype.card_eq_zero)
  | true =>
    have : Nonempty (OccupiedSlot occ) := by
      rcases occ with ⟨_ | _, _ | _⟩
      · exact absurd any (by decide)
      all_goals first | exact ⟨⟨false, rfl⟩⟩ | exact ⟨⟨true, rfl⟩⟩
    exact decide_eq_true Fintype.card_ne_zero

/-- **With no family `memory.read` draws exactly `(τ, γ, γ_p)`**: there is no writer address and
no fold `γ_mem`, as Rust's `RamProtection::draw` draws only `γ_p` on an empty port plan
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:190-195`), after `τ` and `γ`. -/
theorem zicclsmReadDraws_of_any_eq_false
    {H : PortMemoryHooks O admitted.memoryView.logKRam admitted.memoryView.logT}
    (plan : ZicclsmPortPlan occ H) (h : occ.any = false) :
    Nonempty (ReadPortsDraws admitted H.readsVirtually occ.hasStore ≃
      (Fin admitted.logKRam → F128) × (Fin 3 → F128) × F128) := by
  have store : occ.hasStore = false := by
    rw [(occ.any_eq_false_iff).mp h]
    rfl
  rw [zicclsmReadsVirtually_eq_any plan, h, store]
  exact ⟨(ReadPortsDraws.equiv admitted false false).symm.trans
    { toFun := fun d => (d.1, d.2.1, d.2.2.2.1)
      invFun := fun d => (d.1, d.2.1, fun i => i.elim0, d.2.2, fun i => i.elim0)
      left_inv := fun _ => Prod.ext rfl (Prod.ext rfl (Prod.ext (funext fun i => i.elim0)
        (Prod.ext rfl (funext fun i => i.elim0))))
      right_inv := fun _ => rfl }⟩

variable (adm : ZicclsmAdmitted) (hL : adm.layout = admitted.layout)

/-- **The input of the mask-2 `memory.bytecode`**, as `bytecodeInputOf`, with the code claim
of the tail input.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::upstream_cells`
(lines 157-223) -/
def zicclsmBytecodeInputOf (x : ZicclsmTailInput view adm.occupancy PortIn)
    {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) {wa : ℕ}
    (z : ValuePortsOutput admitted wa) :
    ZicclsmBytecodeInput (adm.onLayout admitted hL) where
  x := x.x
  aRam := y.openings.aRam
  r₃ := x.r₃
  r₄ := y.openings.r₄
  r₅ := z.native.r₅
  claims := { x.fetched with
    rs1Ra := y.openings.values.rs1Ra
    rs2Ra := y.openings.values.rs2Ra
    rdWaRead := y.openings.values.rdWa
    rdWaWrite := z.native.values.rdWa
    store := z.native.values.store }
  code := x.code

/-- **The cycle record of `reduce.cycles`** under mask 2, as `cycleRecordOf`: the address claim,
the address point and the folds of the mask-2 `memory.bytecode` output `b`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`
(lines 171-279) -/
def zicclsmCycleRecordOf (x : ZicclsmTailInput view adm.occupancy PortIn)
    {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) {wa : ℕ}
    (z : ValuePortsOutput admitted wa) (b : ZicclsmBytecodeOutput (adm.onLayout admitted hL)) :
    CycleRecord admitted where
  claims :=
    { addressClaim := b.zBc
      ramRaRead := y.openings.values.ramRa
      ramRaVal := z.native.values.ramRa
      variantBits := x.variantBits
      posRa0 := x.posRa0
      posRa1 := x.posRa1
      shouldBranch := x.shouldBranch
      inc := z.native.values.inc }
  x := Vector.ofFn x.x
  r₃ := Vector.ofFn x.r₃
  r₄ := Vector.ofFn y.openings.r₄
  r₅ := Vector.ofFn z.native.r₅
  aRam := Vector.ofFn y.openings.aRam
  aBc := Vector.ofFn b.aBc
  folds := #v[ZicclsmBytecode.fold b.input b.γ b.aBc .router,
    ZicclsmBytecode.fold b.input b.γ b.aBc .read, ZicclsmBytecode.fold b.input b.γ b.aBc .value,
    ZicclsmBytecode.fold b.input b.γ b.aBc .entry, ZicclsmBytecode.fold b.input b.γ b.aBc .next]

variable (mirror : MirrorSet admitted.widths) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) {ports : ℕ}
  (endpointClaims : Endpoints counts (ZicclsmPortPoints admitted) G.Field → Fin ports →
    TensorClaim view)

/-- **The input of `reduce.cycles`** under mask 2: the cycle record, the added column claims of
the tail input, and the family claims, the store increment claim of the tail input then the
port claims `endpointClaims` that the endpoint values of `memory.bytecode` give.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117) -/
def zicclsmCycleInputOf (x : ZicclsmTailInput view adm.occupancy PortIn)
    {hasStore : Bool} {accessors writers : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) {wa : ℕ}
    (z : ValuePortsOutput admitted wa)
    (b : ZicclsmBytecodeOutput (adm.onLayout admitted hL) ×
      Endpoints counts (ZicclsmPortPoints admitted) G.Field) :
    CycleInput view (zicclsmCycleShape adm.occupancy admitted mirror ports) :=
  ⟨zicclsmCycleRecordOf adm hL x y z b.1, x.added, zicclsmFamily x.delta (endpointClaims b.2)⟩

/-! ## The claims before the tail -/

variable (view) in
/-- **The claims of `reduce.cycles` that the stages before the tail leave**, at the cycle input
`c`: the router claims, the added column claims, the store increment claims `delta` and the
untested mirror identities, as `RouterCycleClaims`. The port claims are not among them:
`memory.bytecode` leaves them. -/
structure ZicclsmTailRouterClaims {shape : CycleBatchShape admitted} (c : CycleInput view shape)
    {n : ℕ} (delta : Fin n → TensorClaim view) (d : O.Data) : Prop where
  /-- `VariantBits(x_{s,0:10}, r₃)`. -/
  variantBits : c.base.claims.variantBits =
    tableAt (slice (pointOf c.base.x) 0 10) (pointOf c.base.r₃)
      (Tables.variantBits admitted.widths (tableBits view d))
  /-- `Pos₀(x_{s,6:9}, r₃)`. -/
  pos₀ : c.base.claims.posRa0 =
    tableAt (slice (pointOf c.base.x) 6 3) (pointOf c.base.r₃)
      (Tables.posTable (tableBits view d) 0)
  /-- `Pos₁(x_{s,9:12}, r₃)`. -/
  pos₁ : c.base.claims.posRa1 =
    tableAt (slice (pointOf c.base.x) 9 3) (pointOf c.base.r₃)
      (Tables.posTable (tableBits view d) 1)
  /-- `ShouldBranch(r₃)`. -/
  shouldBranch : c.base.claims.shouldBranch =
    ∑ j, Protocol.eq (pointOf c.base.r₃) (Protocol.bits j) * Tables.sbTable (tableBits view d) j
  /-- Each added column claim. -/
  added : ∀ i, (c.added i).value = ∑ j, Protocol.eq (pointOf c.base.r₃) (Protocol.bits j) *
    ∑ y, (c.added i).columnWeight y * view.traceRow d j y
  /-- Each store increment claim. -/
  delta : ∀ i, (delta i).value = ∑ j, ∑ z, (delta i).weight j z * view.cells d j z
  /-- The mirror identity of each chunk of the mirror set outside the tested chunks. -/
  mirror : ∀ k, mirrorIndex shape.mirror k ∉ ramMirrorChunks admitted →
    mirrorIndex shape.mirror k ∉ bytecodeMirrorChunks admitted →
    mirrorSum view shape c d k = ∏ p, digitPoint c.base (mirrorIndex shape.mirror k) p *
      (1 + digitPoint c.base (mirrorIndex shape.mirror k) p)

variable (bitsOf : O.Data → BitTable admitted)
  (H : PortMemoryHooks O admitted.memoryView.logKRam admitted.memoryView.logT)
  (plan : ZicclsmPortPlan adm.occupancy H)
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) → G.Field s →
    O.Data → Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → F128)

variable (view)

/-- **The claims before the mask-2 tail**, about the committed data `d`:

* the claims of `memory.read` with ports at `zicclsmReadInputOf x`;
* the terms of `memory.bytecode` that neither `memory.read` nor `memory.value` leaves, the code
  term among them, at every output of those two stages;
* the bytecode mirror claim at `r₃` and the claimed halt under mask 2;
* with a family, the port claims of `memory.bytecode` that read no port value
  (`ZicclsmRouterPortClaims`), at every port point;
* the claims of `reduce.cycles` that no stage of the tail leaves (`ZicclsmTailRouterClaims`). -/
structure ZicclsmTailInputHolds (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    Prop where
  /-- The claims of `memory.read` with ports. -/
  read : (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).Pre (zicclsmReadInputOf x) d
  /-- The terms of `memory.bytecode` that `memory.read` and `memory.value` do not leave. -/
  bytecode : ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) t,
    ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t
  /-- The bytecode mirror claim at `r₃`. -/
  bytecodeMirror : BytecodeMirrorRestricted admitted x.r₃ (bitsOf d)
  /-- The final row is the claimed halt under mask 2. -/
  halts : Constraints.Run.FinalRowHalts zicclsmConfiguration (adm.onLayout admitted hL).widths
    (adm.onLayout admitted hL).pub adm.statement.panic
  /-- With a family, the port claims of `memory.bytecode` that read no port value, at every
  port point. -/
  ports : adm.occupancy.any = true →
    ∀ q, ZicclsmRouterPortClaims pubOf G table x.ports q d
  /-- The claims of `reduce.cycles` that no stage of the tail leaves. -/
  cycles : ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) b,
    ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm hL mirror G endpointClaims x y z b)
      x.delta d

/-! ## The block -/

variable (oracle : TraceOracle view)

/-- The cycle shape of the tail. -/
local notation "shapeZ" => zicclsmCycleShape adm.occupancy admitted mirror ports

/-- The public data of the port members, with the port values of the memory stages. -/
local notation "pubZ" => zicclsmPortPublics (hasStore := adm.occupancy.hasStore) plan pubOf

/-- The mask-2 `memory.bytecode`, with tables at the port points of its port input. -/
local notation "bytecodeZ" =>
  memoryBytecodeZicclsmStage (adm.onLayout admitted hL) bitsOf G ZicclsmPortInput.points pubZ table

variable (ports) in
/-- **The messages and challenges of the mask-2 tail**: those of the five stages, in order, and
the output line. -/
abbrev zicclsmTailSpec : OracleProtocolSpec :=
  (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).spec.append fun _ =>
    (memoryValuePortsStage admitted bitsOf H).spec.append fun _ =>
      (bytecodeZ).spec.append
        fun _ => (cycleReductionStage view shapeZ).spec.append fun _ =>
          (columnOpeningStage view shapeZ oracle).specThenOutput

/-- **The `RV64I_Zicclsm` tail**: `memory.read` with ports, `memory.value` with port writes,
the mask-2 `memory.bytecode`, `reduce.cycles` and `open.columns`, each on the input built from
the tail input and the earlier outputs. With no family declared it still runs the port read
stage, which draws `γ_mem` and takes `c_mem`; Rust's empty plan draws neither
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:190-195`), so in that case this
script is not Rust's tail, although the error bounds agree (`zicclsmTailStage_errBound_eq_rv64i`).
-/
def zicclsmTail : Choreo.OracleScript (ZicclsmTailInput view adm.occupancy PortIn) O Unit O
    (zicclsmTailSpec view adm hL mirror G ports bitsOf H plan pubOf table oracle) Unit Unit :=
  protocol
    input x
    run y ← fun _ =>
      (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script (zicclsmReadInputOf x)
    run z ← fun _ =>
      (memoryValuePortsStage admitted bitsOf H).script (valueInputOfRead y.openings)
    run b ← fun _ => (bytecodeZ).script
      (zicclsmBytecodeInputOf adm hL x y z, zicclsmPortInputOf x.ports y z)
    run c ← fun _ => (cycleReductionStage view shapeZ).script
      (zicclsmCycleInputOf adm hL mirror G endpointClaims x y z b)
    run u, oracles o ← fun _ => (columnOpeningStage view shapeZ oracle).script c
    output u, oracles o

/-- **The mask-2 tail as a stage**, from the claims before the tail (`ZicclsmTailInputHolds`) to
nothing pending. Each challenge is charged by the stage that draws it, and the error bound is the
sum of the five stage bounds. -/
def zicclsmTailStage : Stage O (ZicclsmTailInput view adm.occupancy PortIn) Unit where
  spec := zicclsmTailSpec view adm hL mirror G ports bitsOf H plan pubOf table oracle
  script := zicclsmTail view adm hL mirror G endpointClaims bitsOf H plan pubOf table oracle
  Pre x d := ZicclsmTailInputHolds view adm hL mirror G endpointClaims bitsOf H pubOf table x d
  Post _ _ := True
  err := (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).errThen <|
    (memoryValuePortsStage admitted bitsOf H).errThen <|
      (bytecodeZ).errThen <|
        (cycleReductionStage view shapeZ).errThen
          (columnOpeningStage view shapeZ oracle).errThenOutput
  errBound := (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).errBound +
    (memoryValuePortsStage admitted bitsOf H).errBound +
    (bytecodeZ).errBound +
    (cycleReductionStage view shapeZ).errBound + (columnOpeningStage view shapeZ oracle).errBound

/-! ## The error -/

/-- **The error of the mask-2 tail** is the sum of the five stage errors:
`(4a + 3t + 1 + [store]) / |F|` for `memory.read` with ports, `(4t + 2) / |F|` for `memory.value`
with port writes, the error of the mask-2 `memory.bytecode`, `(2 + t D) / |F|` for
`reduce.cycles` and, for `open.columns`, `(2 + 2 n) / |F|` when the family defers and
`(s + 1) / |F|` otherwise, with `a = log K_ram`, `t = log T`, the cycle degree `D`, the `n` rounds
of the deferred opening and `s = log P_T`. -/
theorem zicclsmTailStage_errBound :
    (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      oracle).errBound =
      (4 * admitted.logKRam + 3 * admitted.logT + 1 + adm.occupancy.hasStore.toNat : ℝ≥0∞) /
          Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        (bytecodeZ).errBound +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        if familyDeferred view shapeZ then
          (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
        else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  rw [show (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf
      table oracle).errBound = _ + _ + _ + _ + _ from rfl,
    memoryReadPortsStage_errBound, memoryValuePortsStage, memoryValuePortsStageAt_errBound,
    cycleReductionStage_errBound, columnOpeningStage_errBound]

/-- With no family the family member is absent, so `open.columns` folds the sheets. -/
theorem familyDeferred_zicclsmCycleShape_of_any_eq_false (h : adm.occupancy.any = false) :
    familyDeferred view shapeZ = false := by
  simp only [familyDeferred, zicclsmCycleShape, h, Bool.cond_false, Option.isSome_none,
    Bool.false_and]

/-- **With no family the error is that of the RV64I tail** on the same table, shape and opening
oracle. This is an equality of numbers only: the scripts differ, since this tail still draws the
memory fold of the port read stage, which Rust's empty plan does not
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs:190-195`). The bounds agree
because the store family is absent, so `memory.read` charges `(4a + 3t + 1) / |F|`, and the
mask-2 `memory.bytecode` is the plain stage with the error `(2b + 2) / |F|`
(`memoryBytecodeZicclsmPlainStage_errBound_eq`). -/
theorem zicclsmTailStage_errBound_eq_rv64i (h : adm.occupancy.any = false) :
    (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      oracle).errBound =
      (rv64iTailStage admitted view shapeZ bitsOf oracle).errBound := by
  have hs : adm.occupancy.hasStore = false := by
    rw [(adm.occupancy.any_eq_false_iff).mp h]
    rfl
  rw [zicclsmTailStage_errBound, rv64iTailStage_errBound,
    (congrArg Stage.errBound (memoryBytecodeZicclsmStage_of_any_eq_false
      (adm.onLayout admitted hL) bitsOf G ZicclsmPortInput.points pubZ table h)).trans
      (memoryBytecodeZicclsmPlainStage_errBound (adm.onLayout admitted hL) bitsOf
        (PortIn := ZicclsmPortInput PortIn admitted H adm.occupancy.hasStore)
        (ZicclsmPortPoints admitted) G.Field), hs]
  simp only [Bool.toNat_false, Nat.cast_zero, add_zero]
  rfl

/-- **The closed form with no family**: `(4a + 3t + 1)/|F| + (4t + 2)/|F| + (2b + 2)/|F| +
(2 + t D)/|F| + (s + 1)/|F|`, with `b = log K_bc` and `s = log P_T`. -/
theorem zicclsmTailStage_errBound_of_any_eq_false (h : adm.occupancy.any = false) :
    (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      oracle).errBound =
      (4 * admitted.logKRam + 3 * admitted.logT + 1 : ℝ≥0∞) / Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        (2 * admitted.logKBytecode + 2 : ℝ≥0∞) / Fintype.card F128 +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  rw [zicclsmTailStage_errBound_eq_rv64i view adm hL mirror G endpointClaims bitsOf H plan pubOf
    table oracle h, rv64iTailStage_errBound,
    familyDeferred_zicclsmCycleShape_of_any_eq_false view adm mirror h]
  simp only [Bool.false_eq_true, ↓reduceIte]

/-- **The closed-form bound with a family**, for families of at most `d` cycle chunks and at most
`e` base chunks (the degree bounds `Geometry.degreeBounds`): with `M` the largest record
dimension, `memory.bytecode` charges at most `(M + 3 + 2 max(b, M + 1) + M (d + e)) / |F|`, and
the other four stages as in `zicclsmTailStage_errBound`. -/
theorem zicclsmTailStage_errBound_le (h : adm.occupancy.any = true) {d e : ℕ}
    (hd : ∀ s, (G.shape s).d ≤ d) (he : ∀ s, (G.shape s).rest + 1 ≤ e) :
    (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H plan pubOf table
      oracle).errBound ≤
      (4 * admitted.logKRam + 3 * admitted.logT + 1 + adm.occupancy.hasStore.toNat : ℝ≥0∞) /
          Fintype.card F128 +
        (4 * admitted.logT + 2 : ℝ≥0∞) / Fintype.card F128 +
        ((adm.occupancy.M + 3 + 2 * max admitted.logKBytecode (adm.occupancy.M + 1) +
          adm.occupancy.M * (d + e) : ℕ) : ℝ≥0∞) / Fintype.card F128 +
        (2 + admitted.logT * cycleDegree admitted : ℝ≥0∞) / Fintype.card F128 +
        if view.grows then
          (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
        else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128 := by
  have deferred : familyDeferred view shapeZ = view.grows := by
    simp only [familyDeferred, zicclsmCycleShape, h, Bool.cond_true, Option.isSome_some,
      Bool.true_and]
  have bytecode := memoryBytecodeZicclsmHostedStage_errBound_le (adm.onLayout admitted hL) bitsOf
    G ZicclsmPortInput.points pubZ table (G.degreeBounds (O := O)
      (In := ZicclsmBytecodeState (adm.onLayout admitted hL)
        (ZicclsmPortInput PortIn admitted H adm.occupancy.hasStore))
      (fun x => x.claims.2.points) (fun x => pubZ x.claims.2)
      (Geometry.DrawnTables.ofTable G table) hd he)
  rw [zicclsmTailStage_errBound, deferred]
  exact add_le_add (add_le_add (add_le_add le_rfl ((congrArg Stage.errBound
    (memoryBytecodeZicclsmStage_of_any (adm.onLayout admitted hL) bitsOf G
      ZicclsmPortInput.points pubZ table h)).trans_le
      bytecode)) le_rfl) le_rfl

end BinaryJoltQed.Piop.Stages
