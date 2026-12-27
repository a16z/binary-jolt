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

## Main statements

* `memoryReadPortsStage_post_iff`: the port analogue of `memoryReadStage_post_iff`.
* `zicclsmTrueValue_rs1Ra`, `_rs2Ra`, `_rdWaRead`, `_rdWaWrite`, `_store`: the read and value
  terms of `memory.bytecode`.
* `zicclsmBytecodeTerm_transport`: the other terms do not depend on the memory stages.

## References

* `crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 42-104):
  `memory.value` reads the output of `memory.read`.
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::upstream_cells`
  (lines 157-223): `memory.bytecode` reads the openings of `memory.read` and `memory.value`.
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

variable {admitted : Admitted} {O : OracleBundle}

/-! ## `memory.read` with ports to `memory.value` with port writes -/

section ReadValue

variable (H : PortMemoryHooks O admitted.logKRam admitted.logT) (hasStore : Bool)
  (bitsOf : O.Data → BitTable admitted)

/-- **The protected state with the port writes is the port history of the protected table**:
`RamVal⁺ + γ_p C Store Inc` is `RamVal + γ_p C Store Inc` plus the earlier port writes. -/
theorem readPortProtected_eq (bits : BitTable admitted) (d : O.Data) (γp : F128) :
    readPortProtected H bits d γp = portRamVal H (Tables.protectedRamVal admitted.widths
      (fieldTable bits) admitted.pub admitted.protectedWords γp) d := by
  funext k i j
  simp only [readPortProtected, readPortRam, portRamVal, Tables.protectedRamVal]
  exact add_right_comm _ _ _

/-- **The claims of `memory.read` with ports that `memory.value` does not read**: those of
`memory.read` (`UntouchedReadClaims`: `rs1Ra`, `rs2Ra`, `rdWa`, `ramRa` and the RAM mirror
claim), and the sent `port_ra` and `port_wa`, which are their true values. -/
def UntouchedReadPortsClaims
    (y : ReadPortsOutput admitted hasStore H.accessors (cond hasStore H.writers 0))
    (d : O.Data) : Prop :=
  UntouchedReadClaims y.toStage (bitsOf d) ∧
    y.portRa = readHonestRa H d y.γmem y.openings.aRam y.openings.r₄ ∧
    y.portWa = readHonestWa H d y.openings.p y.openings.aRam y.openings.r₄ hasStore

/-- **The input claims of `memory.value` with port writes are the value claims of `memory.read`
with ports**: at the input built from `y`, the identities with port writes hold exactly when
`registersVal`, `ramVal` and `ramFinal` are the openings with the port writes
(`valuePortsInputLanguage_iff`). -/
theorem memoryValuePortsStage_pre_valueInputOfRead (y : ReadOutput admitted) (d : O.Data) :
    (memoryValuePortsStage admitted bitsOf H).Pre (valueInputOfRead y) d ↔
      y.values.registersVal =
          (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).registersVal ∧
        y.values.ramVal = (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).ramVal ∧
        y.values.ramFinal =
          (readPortTrueValues H (bitsOf d) d y.p y.γp y.aRam y.r₄).ramFinal := by
  refine (valuePortsInputLanguage_iff bitsOf H _ d).trans ?_
  simp only [valueInputOfRead, readPortTrueValues, trueValues, readPortProtected_eq,
    threePartValue, twoPartValue, mleAt, Finset.mul_sum, mul_assoc]

/-- **The output claims of `memory.read` with ports are the input claims of `memory.value` with
port writes and the claims it does not read**, the port analogue of `memoryReadStage_post_iff`.
Forward, for completeness: true openings give the identities with port writes at
`valueInputOfRead`. Backward, for soundness: the identities and the untouched claims give all
the openings, the port values and the mirror claim. -/
theorem memoryReadPortsStage_post_iff
    (y : ReadPortsOutput admitted hasStore H.accessors (cond hasStore H.writers 0))
    (d : O.Data) :
    (memoryReadPortsStage H hasStore bitsOf).Post y d ↔
      (memoryValuePortsStage admitted bitsOf H).Pre (valueInputOfRead y.openings) d ∧
        UntouchedReadPortsClaims H hasStore bitsOf y d := by
  rw [memoryReadPortsStage_post, memoryValuePortsStage_pre_valueInputOfRead, ReadValues.ext_iff]
  exact ⟨fun ⟨⟨⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩, ra, wa⟩, m⟩ =>
      ⟨⟨h₄, h₆, h₇⟩, ⟨⟨h₁, h₂, h₃, h₅⟩, m⟩, ra, wa⟩,
    fun ⟨⟨h₄, h₆, h₇⟩, ⟨⟨h₁, h₂, h₃, h₅⟩, m⟩, ra, wa⟩ =>
      ⟨⟨⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩, ra, wa⟩, m⟩⟩

end ReadValue

/-! ## The read and value terms of `memory.bytecode` -/

section Terms

variable (adm : ZicclsmAdmitted) (hL : adm.layout = admitted.layout)

/-- **The register point of the mask-2 stage is that of `memory.read`**: both read the top five
coordinates of `a_ram`, which exist since admission gives `log K_ram ≥ 5`. -/
theorem zicclsmRegisterPoint_eq (aRam : Fin admitted.logKRam → F128) :
    ZicclsmBytecode.registerPoint aRam = registerPoint aRam := by
  funext i
  have h5 : 5 ≤ admitted.logKRam := admitted.dims.ram.1
  have h : admitted.logKRam - 5 + i.val < admitted.logKRam := by
    have := i.isLt
    omega
  simp only [ZicclsmBytecode.registerPoint, h, ↓reduceDIte]
  rfl

/-- **The RV64I record of a mask-2 bytecode input**: the same points and claims, without the
straddle code claim. -/
def ZicclsmBytecodeInput.native (x : ZicclsmBytecodeInput (adm.onLayout admitted hL)) :
    BytecodeInput admitted :=
  ⟨x.x, x.aRam, x.r₃, x.r₄, x.r₅, x.claims⟩

/-- **A term of the mask-2 stage with the RV64I row is the RV64I term**: when the row functions
agree, the tables are the same weighted bytecode table of the term's group. -/
theorem zicclsmTrueValue_eq_native (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) {t : BytecodeTerm} {e : BytecodeGroup} (he : t.group = some e)
    (hrow : ZicclsmBytecode.nativeRow x t = termRow (x.native adm hL) t) :
    ZicclsmBytecode.trueValue x bits (.inl t) = termTrueValue (x.native adm hL) bits t := by
  unfold ZicclsmBytecode.trueValue termTrueValue ZicclsmBytecode.table termTable
  simp only [ZicclsmBytecode.row, ZicclsmBytecode.group, Sum.elim_inl, he, hrow]
  rfl

variable {adm hL} (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
include hpub

/-- **The register rows of the mask-2 stage are the RV64I rows** when the two admitted records
have the same public rows: both read the same register column at the same register point. -/
theorem zicclsmNativeRow_register (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (col : Tables.PublicRows admitted.logKRam admitted.logKBytecode →
      Fin (2 ^ admitted.logKBytecode) → Fin (2 ^ 5) → Bool)
    (k : Fin (2 ^ admitted.logKBytecode)) :
    (mleAt (ZicclsmBytecode.registerPoint x.aRam) fun u =>
        Tables.ofBool (col (adm.onLayout admitted hL).pub k u)) =
      mleAt (registerPoint x.aRam) fun u => Tables.ofBool (col admitted.pub k u) := by
  rw [hpub]
  exact congrArg (fun r => mleAt r fun u => Tables.ofBool (col admitted.pub k u))
    (zicclsmRegisterPoint_eq x.aRam)

/-- **The true `Rs1Ra` term is the opening of `memory.read`**, as `termTrueValue_rs1Ra`. -/
theorem zicclsmTrueValue_rs1Ra (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rs1Ra) = (trueValues bits p γp x.aRam x.r₄).rs1Ra :=
  (zicclsmTrueValue_eq_native _ _ x bits (t := .rs1Ra) rfl (funext
    (zicclsmNativeRow_register hpub x (·.rs1Ra)))).trans (termTrueValue_rs1Ra _ bits p γp)

/-- **The true `Rs2Ra` term is the opening of `memory.read`**. -/
theorem zicclsmTrueValue_rs2Ra (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rs2Ra) = (trueValues bits p γp x.aRam x.r₄).rs2Ra :=
  (zicclsmTrueValue_eq_native _ _ x bits (t := .rs2Ra) rfl (funext
    (zicclsmNativeRow_register hpub x (·.rs2Ra)))).trans (termTrueValue_rs2Ra _ bits p γp)

/-- **The true `RdWa` term at `r₄` is the opening of `memory.read`**. -/
theorem zicclsmTrueValue_rdWaRead (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) (p : Fin 6 → F128) (γp : F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rdWaRead) =
      (trueValues bits p γp x.aRam x.r₄).rdWa :=
  (zicclsmTrueValue_eq_native _ _ x bits (t := .rdWaRead) rfl (funext
    (zicclsmNativeRow_register hpub x (·.rdWa)))).trans (termTrueValue_rdWaRead _ bits p γp)

/-- **The true `RdWa` term at `r₅` is the opening of `memory.value`**. -/
theorem zicclsmTrueValue_rdWaWrite (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) (p : Fin 6 → F128) :
    ZicclsmBytecode.trueValue x bits (.inl .rdWaWrite) =
      (valueOpenings bits x.aRam p x.r₅).rdWa :=
  (zicclsmTrueValue_eq_native _ _ x bits (t := .rdWaWrite) rfl (funext
    (zicclsmNativeRow_register hpub x (·.rdWa)))).trans (termTrueValue_rdWaWrite _ bits p)

/-- **The true `Store` term is the opening of `memory.value`**. -/
theorem zicclsmTrueValue_store (x : ZicclsmBytecodeInput (adm.onLayout admitted hL))
    (bits : BitTable admitted) (p : Fin 6 → F128) :
    ZicclsmBytecode.trueValue x bits (.inl .store) = (valueOpenings bits x.aRam p x.r₅).store :=
  (zicclsmTrueValue_eq_native _ _ x bits (t := .store) rfl (funext fun k =>
    congrArg (fun P => Tables.ofBool (Tables.PublicRows.store P k)) hpub)).trans
    (termTrueValue_store _ bits p)

end Terms

/-! ## The claims of the mask-2 `memory.bytecode` -/

section Bytecode

variable (adm : ZicclsmAdmitted) (bits : O.Data → adm.layout.BitTable) {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The input claims of the mask-2 `memory.bytecode`**, with and without a family: the input
claims of the address batch, the bytecode mirror claim at `r₃`, with a family the port claims,
and the claimed halt. -/
theorem memoryBytecodeZicclsmStage_pre (x : ZicclsmBytecodeInput adm) (p : PortIn)
    (d : O.Data) :
    (memoryBytecodeZicclsmStage adm bits G pubOf table).Pre (x, p) d ↔
      ((ZicclsmBytecode.InputHolds x (bits d) ∧
          BytecodeMirrorRestricted adm.layout x.r₃ (bits d)) ∧
        (adm.occupancy.any = true → PortGapsVanish adm G pubOf table p d)) ∧
      Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub
        adm.statement.panic := by
  cases h : adm.occupancy.any
  · rw [memoryBytecodeZicclsmStage_of_any_eq_false adm bits G pubOf table h]
    exact ⟨fun ⟨⟨a, _⟩, c⟩ => ⟨⟨a, nofun⟩, c⟩, fun ⟨⟨a, _⟩, c⟩ => ⟨⟨a, trivial⟩, c⟩⟩
  · rw [memoryBytecodeZicclsmStage_of_any adm bits G pubOf table h]
    exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, fun _ => b⟩, c⟩, fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, b rfl⟩, c⟩⟩

/-- **The output claims of the mask-2 `memory.bytecode`**, with and without a family: the true
address claim, with a family the endpoint claims, and the bytecode mirror claim at `a_bc`. -/
theorem memoryBytecodeZicclsmStage_post (b : ZicclsmBytecodeOutput adm) (e : Endpoints G.Field)
    (d : O.Data) :
    (memoryBytecodeZicclsmStage adm bits G pubOf table).Post (b, e) d ↔
      (ZicclsmBytecode.Post b (bits d) ∧
        (adm.occupancy.any = true → (zicclsmPortModel adm G pubOf table).EndpointsHold e d)) ∧
      BytecodeMirrorPending adm.layout b.input.r₃ b.aBc (bits d) := by
  cases h : adm.occupancy.any
  · rw [memoryBytecodeZicclsmStage_of_any_eq_false adm bits G pubOf table h]
    exact ⟨fun ⟨a, c⟩ => ⟨⟨a, nofun⟩, c⟩, fun ⟨⟨a, _⟩, c⟩ => ⟨a, c⟩⟩
  · rw [memoryBytecodeZicclsmStage_of_any adm bits G pubOf table h]
    exact ⟨fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, fun _ => b⟩, c⟩, fun ⟨⟨a, b⟩, c⟩ => ⟨⟨a, b rfl⟩, c⟩⟩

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
      simp only [ZicclsmBytecode.row, Sum.elim_inl, ZicclsmBytecode.nativeRow, hx]
  · simp only [ZicclsmBytecode.row, Sum.elim_inr]

/-- The table of a term outside the read and value groups reads only `r₃`. -/
theorem zicclsmTable_congr (hr : x₁.r₃ = x₂.r₃) (bits : A.layout.BitTable) :
    ZicclsmBytecode.table x₁ bits t = ZicclsmBytecode.table x₂ bits t := by
  unfold ZicclsmBytecode.table
  cases hg : ZicclsmBytecode.group t with
  | none => rfl
  | some e =>
    cases e with
    | router =>
      show ZicclsmBytecode.readTable x₁ bits .router = ZicclsmBytecode.readTable x₂ bits .router
      simp only [ZicclsmBytecode.readTable, bytecodeCycleWeight_router, hr]
    | read => exact absurd hg h₁
    | value => exact absurd hg h₂
    | entry =>
      show ZicclsmBytecode.readTable x₁ bits .entry = ZicclsmBytecode.readTable x₂ bits .entry
      simp only [ZicclsmBytecode.readTable, bytecodeCycleWeight_entry]
    | next =>
      show ZicclsmBytecode.readTable x₁ bits .next = ZicclsmBytecode.readTable x₂ bits .next
      simp only [ZicclsmBytecode.readTable, bytecodeCycleWeight_next, hr]

/-- The true value of a term outside the read and value groups reads only the slot point and
`r₃`. -/
theorem zicclsmTrueValue_congr (hx : x₁.x = x₂.x) (hr : x₁.r₃ = x₂.r₃)
    (bits : A.layout.BitTable) :
    ZicclsmBytecode.trueValue x₁ bits t = ZicclsmBytecode.trueValue x₂ bits t := by
  unfold ZicclsmBytecode.trueValue
  rw [zicclsmRow_congr x₁ x₂ h₁ h₂ hx, zicclsmTable_congr x₁ x₂ h₁ h₂ hr]

end Congr

variable {view : TableView admitted O} {adm : ZicclsmAdmitted} {hL : adm.layout = admitted.layout}
  {PortIn : Type}

/-- **The terms of the mask-2 `memory.bytecode` outside the read and value groups do not depend
on the memory stages**: their claimed and true values read only the slot point, `r₃`, the
fetched claims and the code claim of the tail input, so a term that holds at the input built
from one pair of outputs `(y, z)` holds at the input built from any other. -/
theorem zicclsmBytecodeTerm_transport {x : ZicclsmTailInput view adm.occupancy PortIn}
    {bits : BitTable admitted} {hs hs' : Bool} {a a' w w' wa wa' : ℕ}
    {y : ReadPortsOutput admitted hs a w} {y' : ReadPortsOutput admitted hs' a' w'}
    {z : ValuePortsOutput admitted wa} {z' : ValuePortsOutput admitted wa'}
    (t : ZicclsmBytecodeTerm (adm.onLayout admitted hL))
    (h₁ : ZicclsmBytecode.group t ≠ some .read) (h₂ : ZicclsmBytecode.group t ≠ some .value)
    (h : ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) bits t) :
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y' z') t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y' z') bits t := by
  have hc : ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y' z') t =
      ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t := by
    rcases t with t | i
    · cases t <;> first | exact absurd rfl h₁ | exact absurd rfl h₂ | rfl
    · rfl
  have ht := zicclsmTrueValue_congr (zicclsmBytecodeInputOf adm hL x y z)
    (zicclsmBytecodeInputOf adm hL x y' z') h₁ h₂ rfl rfl bits
  rw [hc, h]
  exact ht

end Transport

end BinaryJoltQed.Piop.Stages
