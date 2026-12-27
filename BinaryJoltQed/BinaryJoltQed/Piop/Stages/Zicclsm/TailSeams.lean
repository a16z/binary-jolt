import BinaryJoltQed.Piop.Stages.Memory.BytecodeCycles
import BinaryJoltQed.Piop.Stages.Ports.ValueCert
import BinaryJoltQed.Piop.Stages.TailClaims
import BinaryJoltQed.Piop.Stages.Zicclsm.Tail

/-!
# The seams between the stages of the `RV64I_Zicclsm` tail

Each stage of the mask-2 tail reads claims that an earlier stage leaves. This file states, for
each pair, which output claims of the earlier stage are input claims of the later one, in both
directions: forward for completeness, backward for soundness.

* `memory.read` with ports leaves the openings `registersVal`, `ramVal` and `ramFinal` with the
  port writes, which are the input claims of `memory.value` with port writes
  (`memoryReadPortsStage_post_iff`). The other openings, the sent `port_ra` and `port_wa` and the
  RAM mirror claim stay for later stages (`UntouchedReadPortsClaims`).
* The read and value terms of the mask-2 `memory.bytecode` are the openings that `memory.read`
  and `memory.value` leave (`zicclsmTrueValue_rs1Ra` and after). Every other term reads only the
  tail input (`zicclsmBytecodeTerm_transport`).
* The input claims and output claims of the mask-2 `memory.bytecode`, with and without a family,
  in one form (`memoryBytecodeZicclsmStage_pre`, `memoryBytecodeZicclsmStage_post`).
* The input claims of `reduce.cycles` are the claims that the memory stages and
  `memory.bytecode` leave, with the port claims of `memory.bytecode` among the family claims
  (`zicclsmCycleInputClaims_iff`).

## Main definitions

* `UntouchedReadPortsClaims`: the claims of `memory.read` with ports that `memory.value` does not
  read.
* `ZicclsmCycleClaimsOfMemory`: the input claims of `reduce.cycles`, sorted by the stage that
  leaves each.

## Main statements

* `memoryReadPortsStage_post_iff`: the port analogue of `memoryReadStage_post_iff`.
* `zicclsmTrueValue_rs1Ra`, `_rs2Ra`, `_rdWaRead`, `_rdWaWrite`, `_store`: the read and value
  terms of `memory.bytecode`.
* `zicclsmBytecodeTerm_transport`: the other terms do not depend on the memory stages.
* `zicclsmCycleInputClaims_iff`: the Zicclsm analogue of `cycleInputClaims_iff`.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 42-104):
  `memory.value` reads the output of `memory.read`.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::upstream_cells`
  (lines 157-223): `memory.bytecode` reads the openings of `memory.read` and `memory.value`.
* `crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117): the family
  claims of `reduce.cycles` are the store increment claims then the port claims.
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

variable {O : OracleBundle}

/-! ## `memory.read` with ports to `memory.value` with port writes -/

section ReadValue

variable {mem : MemoryView} (H : PortMemoryHooks O mem.logKRam mem.logT)
  (hasStore : Bool)
  (bitsOf : O.Data → mem.BitTable)

/-- **The protected state with the port writes is the port history of the protected table**:
`RamVal⁺ + γ_p C Store Inc` is `RamVal + γ_p C Store Inc` plus the earlier port writes. -/
theorem readPortProtected_eq (bits : mem.BitTable) (d : O.Data) (γp : F128) :
    readPortProtected H bits d γp = portRamVal H (Tables.protectedRamVal mem.widths
      (bitsField bits) mem.pub mem.protectedWords γp) d := by
  funext k i j
  simp only [readPortProtected, readPortRam, portRamVal, Tables.protectedRamVal]
  exact add_right_comm _ _ _

/-- **The claims of `memory.read` with ports that `memory.value` does not read**: those of
`memory.read` (`rs1Ra`, `rs2Ra`, `rdWa` and `ramRa` are the true openings
`MemoryView.trueValues`, and the RAM mirror claim holds), and the sent `port_ra` and `port_wa`,
which are their true values. No Rust counterpart: a relation of the soundness proof. -/
def UntouchedReadPortsClaims
    (y : ReadPortsOutput mem hasStore H.accessors (cond hasStore H.writers 0))
    (d : O.Data) : Prop :=
  (let v := mem.trueValues (bitsOf d) y.openings.p y.openings.γp y.openings.aRam y.openings.r₄;
    (y.openings.values.rs1Ra = v.rs1Ra ∧ y.openings.values.rs2Ra = v.rs2Ra ∧
      y.openings.values.rdWa = v.rdWa ∧ y.openings.values.ramRa = v.ramRa) ∧
      RamMirrorPending mem.layout y.r₃ y.openings.aRam (bitsOf d)) ∧
    y.portRa = readHonestRa H d y.γmem y.openings.aRam y.openings.r₄ ∧
    y.portWa = readHonestWa H d y.openings.p y.openings.aRam y.openings.r₄ hasStore

/-- **The input claims of `memory.value` with port writes are the value claims of `memory.read`
with ports**: at the input built from `y`, the identities with port writes hold exactly when
`registersVal`, `ramVal` and `ramFinal` are the openings with the port writes
(`valuePortsInputLanguage_iff`). -/
theorem memoryValuePortsStage_pre_valueInputOfRead (y : ReadOutput mem) (d : O.Data) :
    (memoryValuePortsStage mem bitsOf H).Pre y.valueInput d ↔
      y.values.registersVal =
          (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).registersVal ∧
        y.values.ramVal = (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).ramVal ∧
        y.values.ramFinal =
          (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).ramFinal := by
  refine (valuePortsInputLanguage_iff (mem := mem) bitsOf H _ d).trans ?_
  simp only [ReadOutput.valueInput, readPortTrueValues, MemoryView.trueValues,
    readPortProtected_eq, threePartValue, twoPartValue, mleAt, Finset.mul_sum, mul_assoc]

/-- **The output claims of `memory.read` with ports are the input claims of `memory.value` with
port writes and the claims it does not read**, the port analogue of `memoryReadStage_post_iff`.
Forward, for completeness: true openings give the identities with port writes at
`ReadOutput.valueInput`. Backward, for soundness: the identities and the untouched claims give all
the openings, the port values and the mirror claim. -/
theorem memoryReadPortsStage_post_iff
    (y : ReadPortsOutput mem hasStore H.accessors (cond hasStore H.writers 0))
    (d : O.Data) :
    (memoryReadPortsStage H hasStore bitsOf).Post y d ↔
      (memoryValuePortsStage mem bitsOf H).Pre y.openings.valueInput d ∧
        UntouchedReadPortsClaims H hasStore bitsOf y d := by
  rw [memoryReadPortsStage_post, memoryValuePortsStage_pre_valueInputOfRead, ReadValues.ext_iff]
  exact ⟨fun ⟨⟨⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩, ra, wa⟩, m⟩ =>
      ⟨⟨h₄, h₆, h₇⟩, ⟨⟨h₁, h₂, h₃, h₅⟩, m⟩, ra, wa⟩,
    fun ⟨⟨h₄, h₆, h₇⟩, ⟨⟨h₁, h₂, h₃, h₅⟩, m⟩, ra, wa⟩ =>
      ⟨⟨⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩, ra, wa⟩, m⟩⟩

end ReadValue

/-! ## The read and value terms of `memory.bytecode` -/

section Terms

variable {adm : ZicclsmAdmitted}

/-- **The register point of the mask-2 stage is that of `memory.read`**: both read the top five
coordinates of `a_ram`, which exist since admission gives `log K_ram ≥ 5`
(`ZicclsmAdmitted.ramFive`). -/
theorem zicclsmRegisterPoint_eq (aRam : Fin adm.layout.logKRam → F128) :
    ZicclsmBytecode.registerPoint aRam = adm.memoryView.registerPoint aRam := by
  funext i
  have h5 : 5 ≤ adm.layout.logKRam := adm.ramFive
  have h : adm.layout.logKRam - 5 + i.val < adm.layout.logKRam := by
    have := i.isLt
    omega
  simp only [ZicclsmBytecode.registerPoint, h, ↓reduceDIte]
  rfl

/-- **A register term of the mask-2 stage is an opening of the register column `col`** at
`(a_reg, r)`, when its row reads `col` at the register point and its table is the bytecode table
weighted by `eq(r, ·)`: `∑_k ρ̃_k(a_reg) ∑_j eq(r, j) BcRa[k, j]` is the two-part extension at
`(a_reg, r)` of the fetched column (`sum_mle_mul_weighted`). -/
theorem zicclsmTrueValue_register (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    {t : BytecodeTerm} (r : Fin adm.layout.logT → F128)
    (col : Fin (2 ^ adm.layout.logKBytecode) → Fin (2 ^ 5) → Bool)
    (hrow : ∀ k, ZicclsmBytecode.row x (.inl t) k =
      mleAt (ZicclsmBytecode.registerPoint x.aRam) fun u => Tables.ofBool (col k u))
    (htable : ∀ k, ZicclsmBytecode.table x bits (.inl t) k =
      ∑ j, eq r (Protocol.bits j) * Tables.bcRa adm.widths (bitsField bits) k j) :
    ZicclsmBytecode.trueValue x bits (.inl t) = twoPartValue (adm.memoryView.registerPoint x.aRam)
      r fun u j => ∑ k, Tables.bcRa adm.widths (bitsField bits) k j * Tables.ofBool (col k u) := by
  rw [ZicclsmBytecode.trueValue_eq_sum, ← zicclsmRegisterPoint_eq]
  simp only [hrow, htable]
  exact sum_mle_mul_weighted _ r (fun k u => Tables.ofBool (col k u))
    (fun k j => Tables.bcRa adm.widths (bitsField bits) k j)

/-- **The true `Rs1Ra` term is the opening of `memory.read`**: at the register point of `a_ram`
and `r₄`, `∑_k ρ_{rs1}(k) R_read[k]` is `Rs1Ra(a_reg, r₄)` (`MemoryView.trueValues`). -/
theorem zicclsmTrueValue_rs1Ra (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rs1Ra) =
      (adm.memoryView.trueValues bits p γp x.aRam x.r₄).rs1Ra :=
  zicclsmTrueValue_register x bits x.r₄ adm.pub.rs1Ra (fun _ => rfl) fun _ => rfl

/-- **The true `Rs2Ra` term is the opening of `memory.read`**. -/
theorem zicclsmTrueValue_rs2Ra (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rs2Ra) =
      (adm.memoryView.trueValues bits p γp x.aRam x.r₄).rs2Ra :=
  zicclsmTrueValue_register x bits x.r₄ adm.pub.rs2Ra (fun _ => rfl) fun _ => rfl

/-- **The true `RdWa` term at `r₄` is the opening of `memory.read`**. -/
theorem zicclsmTrueValue_rdWaRead (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rdWaRead) =
      (adm.memoryView.trueValues bits p γp x.aRam x.r₄).rdWa :=
  zicclsmTrueValue_register x bits x.r₄ adm.pub.rdWa (fun _ => rfl) fun _ => rfl

/-- **The true `RdWa` term at `r₅` is the opening of `memory.value`**: `∑_k ρ_{rd}(k)
R_value[k]` is `RdWa(a_reg, r₅)` (`MemoryView.valueOpenings`). -/
theorem zicclsmTrueValue_rdWaWrite (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (p : Fin 6 → F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rdWaWrite) =
      (adm.memoryView.valueOpenings bits x.aRam p x.r₅).rdWa :=
  (zicclsmTrueValue_register x bits x.r₅ adm.pub.rdWa (fun _ => rfl) fun _ => rfl).trans
    (mleAt_mleAt_eq_twoPartValue _ _ _).symm

/-- **The true `Store` term is the opening of `memory.value`**: `∑_k Store_k R_value[k]` is
`Store(r₅)` (`MemoryView.valueOpenings`). -/
theorem zicclsmTrueValue_store (x : ZicclsmBytecodeInput adm) (bits : adm.layout.BitTable)
    (p : Fin 6 → F128) :
    ZicclsmBytecode.trueValue x bits (.inl .store) =
      (adm.memoryView.valueOpenings bits x.aRam p x.r₅).store :=
  sum_mul_weighted x.r₅ (fun k => Tables.ofBool (adm.pub.store k))
    (fun k j => Tables.bcRa adm.widths (bitsField bits) k j)

end Terms

/-! ## The claims of the mask-2 `memory.bytecode` -/

section Bytecode

variable (adm : ZicclsmAdmitted) (bits : O.Data → adm.layout.BitTable) {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts) {K : Type} [Inhabited K]
  (keyOf : PortIn → K)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (E : Grouping G) (table : G.LaneTables O K) (hT : table.Aliased E)

/-- **The input claims of the mask-2 `memory.bytecode`**, with and without a family: the input
claims of the address batch, the bytecode mirror claim at `r₃`, with a family the port claims,
and the claimed halt. -/
theorem memoryBytecodeZicclsmStage_pre (x : ZicclsmBytecodeInput adm) (p : PortIn)
    (d : O.Data) :
    (memoryBytecodeZicclsmStage adm bits G keyOf pubOf E table hT).Pre (x, p) d ↔
      ((ZicclsmBytecode.InputHolds x (bits d) ∧
          BytecodeMirrorRestricted adm.layout x.r₃ (bits d)) ∧
        (adm.occupancy.any = true → PortGapsVanish adm G keyOf pubOf table.affine p d)) ∧
      Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub
        adm.statement.panic := by
  cases h : adm.occupancy.any
  · rw [memoryBytecodeZicclsmStage_of_any_eq_false adm bits G keyOf pubOf E table hT h]
    exact ⟨fun ⟨⟨a, _⟩, c⟩ => ⟨⟨a, nofun⟩, c⟩, fun ⟨⟨a, _⟩, c⟩ => ⟨⟨a, trivial⟩, c⟩⟩
  · rw [memoryBytecodeZicclsmStage_of_any adm bits G keyOf pubOf E table hT h]
    exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, fun _ => b⟩, c⟩, fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, b rfl⟩, c⟩⟩

/-- **The output claims of the mask-2 `memory.bytecode`**, with and without a family: the true
address claim, with a family the endpoint claims, and the bytecode mirror claim at `a_bc`. -/
theorem memoryBytecodeZicclsmStage_post (b : ZicclsmBytecodeOutput adm)
    (e : Endpoints counts K E.Sent) (d : O.Data) :
    (memoryBytecodeZicclsmStage adm bits G keyOf pubOf E table hT).Post (b, e) d ↔
      (ZicclsmBytecode.Post b (bits d) ∧
        (adm.occupancy.any = true →
          (zicclsmPortModel adm G keyOf pubOf E table hT).EndpointsHold e d)) ∧
      BytecodeMirrorPending adm.layout b.input.r₃ b.aBc (bits d) := by
  cases h : adm.occupancy.any
  · rw [memoryBytecodeZicclsmStage_of_any_eq_false adm bits G keyOf pubOf E table hT h]
    exact ⟨fun ⟨a, c⟩ => ⟨⟨a, nofun⟩, c⟩, fun ⟨⟨a, _⟩, c⟩ => ⟨a, c⟩⟩
  · rw [memoryBytecodeZicclsmStage_of_any adm bits G keyOf pubOf E table hT h]
    exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, fun _ => b⟩, c⟩, fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, b rfl⟩, c⟩⟩

omit [Inhabited K] in
/-- **Drawn tables read on both lanes have the port claims of the drawn tables**: the affine
tables of `DrawnTables.toLane` are the drawn tables' affine tables plus a zero constant, so the
port claims are the same. -/
theorem portGapsVanish_toLane (T : G.DrawnTables O K) (p : PortIn) (d : O.Data) :
    PortGapsVanish adm G keyOf pubOf T.toLane.affine p d ↔
      PortGapsVanish adm G keyOf pubOf T p d := by
  have h : T.toLane.affine.affine = T.affine :=
    funext fun _ => funext fun _ => funext fun _ => funext fun _ => funext fun _ =>
      funext fun _ => add_zero _
  unfold PortGapsVanish
  rw [h]

end Bytecode

/-! ## The terms that the memory stages do not leave -/

section Transport

section Congr

variable {A : ZicclsmAdmitted} (x₁ x₂ : ZicclsmBytecodeInput A) {t : ZicclsmBytecodeTerm A}
  (h₁ : ZicclsmBytecode.group t ≠ some .read) (h₂ : ZicclsmBytecode.group t ≠ some .value)
include h₁ h₂

/-- The row of a term outside the read and value groups reads only the slot point. -/
theorem zicclsmRow_congr (hx : x₁.x = x₂.x) :
    ZicclsmBytecode.row x₁ t = ZicclsmBytecode.row x₂ t := by
  rcases t with t | i
  · cases t <;> first | exact absurd rfl h₁ | exact absurd rfl h₂ |
      simp only [ZicclsmBytecode.row_inl, ZicclsmBytecode.nativeRow, BytecodeView.nativeRow,
        ZicclsmBytecodeInput.points, hx]
  · simp only [ZicclsmBytecode.row_inr]

/-- The table of a term outside the read and value groups reads only `r₃`. -/
theorem zicclsmTable_congr (hr : x₁.r₃ = x₂.r₃) (bits : A.layout.BitTable) :
    ZicclsmBytecode.table x₁ bits t = ZicclsmBytecode.table x₂ bits t := by
  rw [ZicclsmBytecode.table_eq, ZicclsmBytecode.table_eq]
  cases hg : ZicclsmBytecode.group t with
  | none => rfl
  | some e =>
    cases e with
    | router =>
      show ZicclsmBytecode.readTable x₁ bits .router = ZicclsmBytecode.readTable x₂ bits .router
      simp only [ZicclsmBytecode.readTable, BytecodeView.readTable, ZicclsmBytecodeInput.points,
        bytecodeCycleWeight_router, hr]
    | read => exact absurd hg h₁
    | value => exact absurd hg h₂
    | entry =>
      show ZicclsmBytecode.readTable x₁ bits .entry = ZicclsmBytecode.readTable x₂ bits .entry
      simp only [ZicclsmBytecode.readTable, BytecodeView.readTable, bytecodeCycleWeight_entry]
    | next =>
      show ZicclsmBytecode.readTable x₁ bits .next = ZicclsmBytecode.readTable x₂ bits .next
      simp only [ZicclsmBytecode.readTable, BytecodeView.readTable, ZicclsmBytecodeInput.points,
        bytecodeCycleWeight_next, hr]

/-- The true value of a term outside the read and value groups reads only the slot point and
`r₃`. -/
theorem zicclsmTrueValue_congr (hx : x₁.x = x₂.x) (hr : x₁.r₃ = x₂.r₃)
    (bits : A.layout.BitTable) :
    ZicclsmBytecode.trueValue x₁ bits t = ZicclsmBytecode.trueValue x₂ bits t := by
  rw [ZicclsmBytecode.trueValue_eq_sum, ZicclsmBytecode.trueValue_eq_sum,
    zicclsmRow_congr x₁ x₂ h₁ h₂ hx, zicclsmTable_congr x₁ x₂ h₁ h₂ hr]

end Congr

variable {adm : ZicclsmAdmitted} {view : TableView adm.layout O}
  {PortIn : Type}

/-- **The terms of the mask-2 `memory.bytecode` outside the read and value groups do not depend
on the memory stages**: their claimed and true values read only the slot point, `r₃`, the
fetched claims and the code claim of the tail input, so a term that holds at the input built
from one pair of outputs `(y, z)` holds at the input built from any other. -/
theorem zicclsmBytecodeTerm_transport {x : ZicclsmTailInput view adm.occupancy PortIn}
    {bits : adm.layout.BitTable} {hs hs' : Bool} {a a' w w' wa wa' : ℕ}
    {y : ReadPortsOutput adm.memoryView hs a w} {y' : ReadPortsOutput adm.memoryView hs' a' w'}
    {z : ValuePortsOutput adm.memoryView wa} {z' : ValuePortsOutput adm.memoryView wa'}
    (t : ZicclsmBytecodeTerm adm)
    (h₁ : ZicclsmBytecode.group t ≠ some .read) (h₂ : ZicclsmBytecode.group t ≠ some .value)
    (h : ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm x y z) bits t) :
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm x y' z') t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm x y' z') bits t := by
  have hc : ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm x y' z') t =
      ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm x y z) t := by
    rcases t with t | i
    · cases t <;> first | exact absurd rfl h₁ | exact absurd rfl h₂ | rfl
    · rfl
  have ht := zicclsmTrueValue_congr (zicclsmBytecodeInputOf adm x y z)
    (zicclsmBytecodeInputOf adm x y' z') h₁ h₂ rfl rfl bits
  rw [hc, h]
  exact ht

end Transport

/-! ## `memory.bytecode` and the memory stages to `reduce.cycles` -/

section Cycles

/-- **A claim holds of every family claim exactly when it holds of each store increment claim
and, with a family, of each port claim**: the family is the store increment claims then the port
claims, and it is empty without a family, when there is no store increment claim either. -/
theorem forall_zicclsmFamily_iff {T : Type} {occ : ZicclsmOccupancy} {L : StageLayout}
    {mirror : MirrorSet L.widths} {ports : ℕ} (delta : Fin occ.hasStore.toNat → T)
    (endpoints : Fin ports → T) (P : T → Prop) :
    (∀ i, P (zicclsmFamily (L := L) (mirror := mirror) delta endpoints i)) ↔
      (∀ i, P (delta i)) ∧ (occ.any = true → ∀ i, P (endpoints i)) := by
  cases h : occ.any
  · have hs : occ.hasStore.toNat = 0 := by
      rw [(Bool.or_eq_false_iff.mp h).2]
      rfl
    have hf : familySize (zicclsmCycleShape occ L mirror ports) = 0 := by
      simp only [familySize, zicclsmCycleShape, h]
      rfl
    exact ⟨fun _ => ⟨fun i => absurd i.isLt (by omega), nofun⟩,
      fun _ i => absurd i.isLt (by omega)⟩
  · have hf : familySize (zicclsmCycleShape occ L mirror ports) = occ.hasStore.toNat + ports := by
      simp only [familySize, zicclsmCycleShape, h]
      rfl
    constructor
    · intro hP
      exact ⟨fun i => Fin.append_left delta endpoints i ▸ hP ⟨i.val, by omega⟩,
        fun _ i => Fin.append_right delta endpoints i ▸ hP ⟨occ.hasStore.toNat + i.val, by omega⟩⟩
    · rintro ⟨hd, he⟩ j
      show P (Fin.append delta endpoints ⟨j.val, _⟩)
      exact Fin.addCases (motive := fun k => P (Fin.append delta endpoints k))
        (fun i => (Fin.append_left delta endpoints i).symm ▸ hd i)
        (fun i => (Fin.append_right delta endpoints i).symm ▸ he rfl i) _

/-- A sum over the five groups. -/
private theorem sum_bytecodeGroup {M : Type} [AddCommMonoid M] (g : BytecodeGroup → M) :
    ∑ e, g e = g .router + g .read + g .value + g .entry + g .next := by
  show ∑ e ∈ {.router, .read, .value, .entry, .next}, g e = _
  simp [add_assoc]

variable {adm : ZicclsmAdmitted} {view : TableView adm.layout O}
  {PortIn : Type} (mirror : MirrorSet adm.layout.widths) {counts : DrawCounts}
  {G : Geometry adm.occupancy counts} {E : Grouping G} {ports : ℕ}
  (endpointClaims : Endpoints counts (ZicclsmPortPoints adm.memoryView) E.Sent → Fin ports →
    TensorClaim view)
  {hs : Bool} {a w wa : ℕ}

/-- **The true address claim of the mask-2 `memory.bytecode` is the address sum of
`reduce.cycles`** at the cycle input built from its output `b`, when `b` keeps its input and
`Bits₀` is the committed bit table `bits`, as `addressClaim_of_bytecodePost`: the cycle record
carries the folds `h_e` of `b`, and the code term is a router term. -/
theorem zicclsmTrueAddressClaim_eq {x : ZicclsmTailInput view adm.occupancy PortIn}
    {y : ReadPortsOutput adm.memoryView hs a w} {z : ValuePortsOutput adm.memoryView wa}
    {b : ZicclsmBytecodeOutput adm ×
      Endpoints counts (ZicclsmPortPoints adm.memoryView) E.Sent} {d : O.Data}
    {bits : adm.layout.BitTable} (agrees : tableBits view d = bitsField bits)
    (keep : b.1.input = zicclsmBytecodeInputOf adm x y z) :
    ZicclsmBytecode.trueAddressClaim b.1.input b.1.γ b.1.aBc bits =
      bytecodeAddressSum view (zicclsmCycleShape adm.occupancy adm.layout mirror ports)
        (zicclsmCycleInputOf adm mirror G endpointClaims x y z b) d := by
  obtain ⟨⟨input, γ, aBc, zBc⟩, e⟩ := b
  dsimp only at keep
  subst keep
  have pr₃ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      (⟨zicclsmBytecodeInputOf adm x y z, γ, aBc, zBc⟩, e)).base.r₃ = x.r₃ := pointOf_ofFn _
  have pr₄ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      (⟨zicclsmBytecodeInputOf adm x y z, γ, aBc, zBc⟩, e)).base.r₄ = y.openings.r₄ :=
    pointOf_ofFn _
  have pr₅ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      (⟨zicclsmBytecodeInputOf adm x y z, γ, aBc, zBc⟩, e)).base.r₅ = z.native.r₅ :=
    pointOf_ofFn _
  have pb : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      (⟨zicclsmBytecodeInputOf adm x y z, γ, aBc, zBc⟩, e)).base.aBc = aBc := pointOf_ofFn _
  have weight (j) : bytecodeWeight (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      (⟨zicclsmBytecodeInputOf adm x y z, γ, aBc, zBc⟩, e)) j =
      ∑ e, ZicclsmBytecode.fold (zicclsmBytecodeInputOf adm x y z) γ aBc e *
        Tables.bytecodeCycleWeight x.r₃ y.openings.r₄ z.native.r₅ e j := by
    rw [sum_bytecodeGroup]
    simp only [bytecodeWeight, pr₃, pr₄, pr₅, Tables.bytecodeCycleWeight]
    rfl
  refine (ZicclsmBytecode.trueAddressClaim_eq_sum _ _ _ _).trans ?_
  rw [bytecodeAddressSum, agrees, pb]
  simp only [weight, ZicclsmBytecode.readTable, BytecodeView.readTable,
    ZicclsmBytecodeInput.points, Tables.bytecodeWeighted, mleAt, Finset.sum_mul,
    Finset.mul_sum, mul_assoc]
  exact Finset.sum_comm.trans (Finset.sum_congr rfl fun _ _ => Finset.sum_comm.trans
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _))

/-- **The input claims of the mask-2 `reduce.cycles`, sorted by the stage that leaves each**, as
`CycleClaimsOfMemory`: the claims that no stage of the tail leaves (`ZicclsmTailRouterClaims`),
with a family the port claims of `memory.bytecode`, its address and bytecode mirror claims,
`RamRa` at `(a_ram, r₄)` and the RAM mirror claim of `memory.read`, and `RamRa`, `Inc` at `r₅` of
`memory.value`. No Rust counterpart: a relation of the soundness proof. -/
structure ZicclsmCycleClaimsOfMemory (x : ZicclsmTailInput view adm.occupancy PortIn)
    (y : ReadPortsOutput adm.memoryView hs a w) (z : ValuePortsOutput adm.memoryView wa)
    (b : ZicclsmBytecodeOutput adm ×
      Endpoints counts (ZicclsmPortPoints adm.memoryView) E.Sent) (d : O.Data)
    (bits : adm.layout.BitTable) : Prop where
  /-- The claims of `reduce.cycles` that no stage of the tail leaves. -/
  router : ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm mirror G endpointClaims x y z b)
    x.delta d
  /-- With a family, the port claims that the endpoint values of `memory.bytecode` give. -/
  endpoints : adm.occupancy.any = true → ∀ i, (endpointClaims b.2 i).value =
    ∑ j, ∑ k, (endpointClaims b.2 i).weight j k * view.cells d j k
  /-- The address claim of `memory.bytecode`. -/
  address : ZicclsmBytecode.Post b.1 bits
  /-- The bytecode mirror claim at `r₃` and `a_bc`. -/
  bytecodeMirror : BytecodeMirrorPending adm.layout x.r₃ b.1.aBc bits
  /-- `RamRa(a_ram, r₄)`, from `memory.read`. -/
  ramRaRead : y.openings.values.ramRa =
    twoPartValue y.openings.aRam y.openings.r₄ (Tables.ramRa adm.layout.widths (bitsField bits))
  /-- The RAM mirror claim at `r₃` and `a_ram`, from `memory.read`. -/
  ramMirror : RamMirrorPending adm.layout x.r₃ y.openings.aRam bits
  /-- `RamRa(a_ram, r₅)`, from `memory.value`. -/
  ramRaVal : z.native.values.ramRa =
    (adm.memoryView.valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa
  /-- `Inc(p, r₅)`, from `memory.value`. -/
  inc : z.native.values.inc =
    (adm.memoryView.valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).inc

/-- **The input claims of the mask-2 `reduce.cycles` are the claims that the earlier stages
leave**, in both directions, as `cycleInputClaims_iff`, when `b` keeps its input and the two
readings of the committed data agree. The family claims split into the store increment claims of
the tail input and the port claims of `memory.bytecode` (`forall_zicclsmFamily_iff`). -/
theorem zicclsmCycleInputClaims_iff {x : ZicclsmTailInput view adm.occupancy PortIn}
    {y : ReadPortsOutput adm.memoryView hs a w} {z : ValuePortsOutput adm.memoryView wa}
    {b : ZicclsmBytecodeOutput adm ×
      Endpoints counts (ZicclsmPortPoints adm.memoryView) E.Sent} {d : O.Data}
    {bits : adm.layout.BitTable} (agrees : tableBits view d = bitsField bits)
    (keep : b.1.input = zicclsmBytecodeInputOf adm x y z) :
    CycleInputClaims view (zicclsmCycleShape adm.occupancy adm.layout mirror ports)
        (zicclsmCycleInputOf adm mirror G endpointClaims x y z b) d ↔
      ZicclsmCycleClaimsOfMemory mirror endpointClaims x y z b d bits := by
  have pr₃ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₃ =
      x.r₃ := pointOf_ofFn _
  have pa : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.aRam =
      y.openings.aRam := pointOf_ofFn _
  have pr₄ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₄ =
      y.openings.r₄ := pointOf_ofFn _
  have pr₅ : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₅ =
      z.native.r₅ := pointOf_ofFn _
  have px : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.x = x.x :=
    pointOf_ofFn _
  have pb : pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.aBc =
      b.1.aBc := pointOf_ofFn _
  have ramRead : tableAt (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      b).base.aRam) (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₄)
      (Tables.ramRa adm.layout.widths (tableBits view d)) =
      twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa adm.layout.widths (bitsField bits)) := by
    rw [pa, pr₄, agrees]
    rfl
  have ramVal : tableAt (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      b).base.aRam) (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₅)
      (Tables.ramRa adm.layout.widths (tableBits view d)) =
      (adm.memoryView.valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa := by
    rw [pa, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have inc : tableAt (slice (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      b).base.x) 0 6) (pointOf (zicclsmCycleInputOf adm mirror G endpointClaims x y z
      b).base.r₅) (Tables.incTable (tableBits view d)) =
      (adm.memoryView.valueOpenings bits y.openings.aRam (slice x.x 0 6) z.native.r₅).inc := by
    rw [px, pr₅, agrees]
    exact (mleAt_mleAt_eq_twoPartValue _ _ _).symm
  have address :
      (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.claims.addressClaim =
        bytecodeAddressSum view (zicclsmCycleShape adm.occupancy adm.layout mirror ports)
        (zicclsmCycleInputOf adm mirror G endpointClaims x y z b) d ↔
      ZicclsmBytecode.Post b.1 bits := by
    rw [← zicclsmTrueAddressClaim_eq mirror endpointClaims agrees keep]
    exact Iff.rfl
  have family := forall_zicclsmFamily_iff (L := adm.layout) (mirror := mirror) x.delta
    (endpointClaims b.2) fun t => t.value = ∑ j, ∑ k, t.weight j k * view.cells d j k
  have ram := ramMirror_iff_pending view (zicclsmCycleShape adm.occupancy adm.layout mirror ports)
    (zicclsmCycleInputOf adm mirror G endpointClaims x y z b) d bits agrees
  rw [pr₃, pa] at ram
  have bc := bytecodeMirror_iff_pending view
    (zicclsmCycleShape adm.occupancy adm.layout mirror ports)
    (zicclsmCycleInputOf adm mirror G endpointClaims x y z b) d bits agrees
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
    by_cases hr : mirrorIndex (zicclsmCycleShape adm.occupancy adm.layout mirror ports).mirror k ∈
      ramMirrorChunks adm.layout
    · exact ram.mpr h.ramMirror k hr
    by_cases hb : mirrorIndex (zicclsmCycleShape adm.occupancy adm.layout mirror ports).mirror k ∈
      bytecodeMirrorChunks adm.layout
    · exact bc.mpr h.bytecodeMirror k hb
    exact h.router.mirror k hr hb

/-- **The claims of the mask-2 `reduce.cycles` that no stage of the tail leaves do not depend on
the memory stages**, as `routerCycleClaims_transport`: they read the slot point, `r₃`, the
router and added column claims of the tail input, and the untested mirror identities. -/
theorem zicclsmTailRouterClaims_transport {x : ZicclsmTailInput view adm.occupancy PortIn}
    {d : O.Data} {hs' : Bool} {a' w' wa' : ℕ} {y : ReadPortsOutput adm.memoryView hs a w}
    {y' : ReadPortsOutput adm.memoryView hs' a' w'} {z : ValuePortsOutput adm.memoryView wa}
    {z' : ValuePortsOutput adm.memoryView wa'}
    {b b' : ZicclsmBytecodeOutput adm ×
      Endpoints counts (ZicclsmPortPoints adm.memoryView) E.Sent}
    (h : ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm mirror G endpointClaims x y z b)
      x.delta d) :
    ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm mirror G endpointClaims x y' z' b')
      x.delta d := by
  have px : (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.x =
      (zicclsmCycleInputOf adm mirror G endpointClaims x y' z' b').base.x := rfl
  have pr : (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.r₃ =
      (zicclsmCycleInputOf adm mirror G endpointClaims x y' z' b').base.r₃ := rfl
  have pc : (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).base.claims =
      { (zicclsmCycleInputOf adm mirror G endpointClaims x y' z' b').base.claims with
        addressClaim := b.1.zBc
        ramRaRead := y.openings.values.ramRa
        ramRaVal := z.native.values.ramRa
        inc := z.native.values.inc } := rfl
  have pa : (zicclsmCycleInputOf adm mirror G endpointClaims x y z b).added =
      (zicclsmCycleInputOf adm mirror G endpointClaims x y' z' b').added := rfl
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

end Cycles

end BinaryJoltQed.Piop.Stages
