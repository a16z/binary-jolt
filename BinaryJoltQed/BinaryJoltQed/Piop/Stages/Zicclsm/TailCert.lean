import BinaryJoltQed.Piop.Stages.Cycles.ReduceCert
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.OpeningsCert
import BinaryJoltQed.Piop.Stages.Ports.ReadCert
import BinaryJoltQed.Piop.Stages.TailCert
import BinaryJoltQed.Piop.Stages.Zicclsm.BytecodeCert
import BinaryJoltQed.Piop.Stages.Zicclsm.TailSeams

/-!
# The certificate of the `RV64I_Zicclsm` tail

As in the RV64I tail (`Piop/Stages/TailCert.lean`), the outputs of the memory stages keep the
points of their inputs, so that the claims a later stage reads can be stated at the output.
`Stage.Keeps` says that on every transcript each stage outputs the points it was given:

* `memory.read` with ports outputs the bit point `p` and the cycle point `r₃` of its input;
* `memory.value` with port writes outputs the address point `a_ram` and the bit point `p`;
* the mask-2 `memory.bytecode`, with or without the port members, outputs its whole input record.

The certificate composes the five stages through the seams of `Zicclsm/TailSeams.lean`. It
needs `memory.read` to have no port accessor and no writer. Otherwise the sent `port_ra` and
`port_wa` of `memory.read` and the port writes of `memory.value` are output claims that no later
stage of the Lean tail reads: the port input of `memory.bytecode` comes from the tail input, not
from these outputs, so the tail with no output claim is not sound. In Rust the port batch reads
them (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`,
lines 38-70).

## Main definitions

* `ZicclsmEndpointLink`: the port claims of `reduce.cycles` are the endpoint claims of
  `memory.bytecode`. Unproved; a hypothesis of the certificate.
* `ZicclsmTailLaterClaims`: the claims before the tail that `memory.read` does not read.

## Main statements

* `memoryReadPortsStage_keeps`, `memoryValuePortsStageAt_keeps`, `memoryBytecodeZicclsmStage_keeps`:
  each memory stage of the mask-2 tail outputs the points of its input.
* `completeAt_zicclsmTail`, `soundAt_zicclsmTail`: the tail is complete and, with no port
  accessor and no writer, sound at each input.
* `zicclsmTail_cert`: the tail is certified, with the error `zicclsmTailStage_errBound`.

## References

* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output` (lines 48-60) and
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Output` (lines 50-59): the
  outputs that the later stages read.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (slice)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

variable {admitted : Admitted} {O : OracleBundle}
  (H : PortMemoryHooks O admitted.logKRam admitted.logT) (hasStore : Bool)
  (bitsOf : O.Data → BitTable admitted)

/-- **`memory.read` with ports passes on `p` and `r₃`**: the joint draw passes on its input, and
the batch builds its output with the input's `p` and `r₃`. -/
theorem memoryReadPortsStage_keeps :
    (memoryReadPortsStage H hasStore bitsOf).Keeps (fun x => (x.base.p, x.base.r₃))
      fun y => (y.openings.p, y.r₃) :=
  Stage.Keeps.seq (drawStage_keeps _) ((readPortsBatch H hasStore bitsOf).stageWithSide_keeps
    (readPortsMirror H hasStore bitsOf) (f := fun w => (w.claims.base.p, w.claims.base.r₃))
    (g := fun y => (y.openings.p, y.r₃)) fun _ _ _ _ _ => rfl) fun _ => rfl

/-- **`memory.value` with port writes passes on `a_ram` and `p`** of the value input that `view`
reads from its input. -/
theorem memoryValuePortsStageAt_keeps {I : Type} (view : I → ValueInput admitted × F128) :
    (memoryValuePortsStageAt admitted bitsOf H view).Keeps
      (fun x => ((view x).1.aRam, (view x).1.p)) fun z => (z.native.aRam, z.native.p) :=
  Stage.Keeps.seq (drawStage_keeps _) (Batch.stage_keeps (valuePortsBatchAt admitted bitsOf H view)
    (f := fun w => ((view w.claims).1.aRam, (view w.claims).1.p))
    (g := fun z => (z.native.aRam, z.native.p)) fun _ _ _ _ _ => rfl) fun _ => rfl

variable (adm : ZicclsmAdmitted) (bits : O.Data → adm.layout.BitTable) {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts)
  (pubOf : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : (s : OccupiedSlot adm.occupancy) → G.Field s → O.Data →
    Fin (2 ^ adm.occupancy.dim s.1) → F128)

/-- **The mask-2 `memory.bytecode` passes on its input record**: the halt check passes its input
on, the draws of `γ` and of the port parameters keep it beside the drawn values, and the address
batch, alone or with the port members, builds its output record from it. -/
theorem memoryBytecodeZicclsmStage_keeps :
    (memoryBytecodeZicclsmStage adm bits G pubOf table).Keeps Prod.fst fun b => b.1.input := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) (Stage.Keeps.seq (drawStage_keeps (fun x => x.claims.1))
        ((zicclsmHostedBatch adm bits G pubOf table).stageWithSide_keeps
          (hostExtendSide (zicclsmBytecodeMirror adm bits id id fun _ => rfl))
          (f := fun w => w.1.claims.1) (g := fun b => b.1.input) fun _ _ _ _ _ => rfl)
        fun _ => rfl) fun _ => rfl) fun _ => rfl
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) ((zicclsmBytecodeBatch adm bits (PortIn := PortIn)
        (fun y => (y, ZicclsmBytecode.noEndpoints (Field := G.Field))) Prod.fst).stageWithSide_keeps
        (zicclsmBytecodeMirror adm bits _ Prod.fst fun _ => rfl) (f := fun w => w.claims.1)
        (g := fun b => b.1.input) fun _ _ _ _ _ => rfl) fun _ => rfl) fun _ => rfl

/-! ## The certificate -/

section Cert

variable (view : TableView admitted O) (hL : adm.layout = admitted.layout)
  (mirror : MirrorSet admitted.widths) {ports : ℕ}
  (endpointClaims : Endpoints G.Field → Fin ports → TensorClaim view) (oracle : TraceOracle view)

/-- The cycle shape of the tail. -/
local notation "shapeZ" => zicclsmCycleShape adm.occupancy admitted mirror ports

/-- **The mask-2 tail as nested binds**, one per stage. -/
theorem zicclsmTail_eq_bind (x : ZicclsmTailInput view adm.occupancy PortIn) :
    zicclsmTail view adm hL mirror G endpointClaims bitsOf H pubOf table oracle x =
      ((memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script
          (zicclsmReadInputOf x)).bind fun y =>
        ((memoryValuePortsStage admitted bitsOf H).script (valueInputOfRead y.openings)).bind
          fun z => ((memoryBytecodeZicclsmStage (adm.onLayout admitted hL) bitsOf G pubOf
            table).script (zicclsmBytecodeInputOf adm hL x y z, x.ports)).bind fun b =>
            ((cycleReductionStage view shapeZ).script
              (zicclsmCycleInputOf adm hL mirror G endpointClaims x y z b)).bind fun c =>
              ((columnOpeningStage view shapeZ oracle).script c).bind fun u => outputLine u :=
  rfl

/-- **The port claims of `reduce.cycles` are the endpoint claims of `memory.bytecode`**: with a
family, at every endpoint value `e` and committed data `d`, the port model's endpoint claims
hold exactly when the tensor claims that `endpointClaims` builds from `e` do. Unproved: the
verifier builds the port claims of the family member from the endpoint values, and this states
that `endpointClaims` is that construction.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::family_claims` (lines 111-117) and
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles`
(lines 202-205) -/
def ZicclsmEndpointLink : Prop :=
  adm.occupancy.any = true → ∀ e d,
    (zicclsmPortModel (adm.onLayout admitted hL) G pubOf table).EndpointsHold e d ↔
      ∀ i, (endpointClaims e i).value =
        ∑ j, ∑ k, (endpointClaims e i).weight j k * view.cells d j k

/-- **The claims before the mask-2 tail that `memory.read` does not read**, as
`TailLaterClaims`: the terms of `memory.bytecode` that no memory stage leaves, the bytecode
mirror claim at `r₃`, the claimed halt, with a family the port claims of `memory.bytecode`, and
the claims of `reduce.cycles` that no stage of the tail leaves. -/
def ZicclsmTailLaterClaims (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    Prop :=
  (∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) t,
    ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm hL x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) t) ∧
  BytecodeMirrorRestricted admitted x.r₃ (bitsOf d) ∧
  Constraints.Run.FinalRowHalts zicclsmConfiguration (adm.onLayout admitted hL).widths
    (adm.onLayout admitted hL).pub adm.statement.panic ∧
  (adm.occupancy.any = true → PortGapsVanish (adm.onLayout admitted hL) G pubOf table x.ports d) ∧
  ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput admitted hasStore accessors writers) (z : ValuePortsOutput admitted wa) b,
    ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm hL mirror G endpointClaims x y z b)
      x.delta d

/-- **The mask-2 tail is complete**, as `completeAt_rv64iTail`: the read and value terms of
`memory.bytecode` are the openings of the memory stages (`zicclsmTrueValue_rs1Ra` and after),
and the input claims of `reduce.cycles` are the claims that the earlier stages leave
(`zicclsmCycleInputClaims_iff`), the port claims through `ZicclsmEndpointLink`. With no writer
the output claims of `memory.value` are its native openings. -/
theorem completeAt_zicclsmTail (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub) (noWrites : H.writers = 0)
    (link : ZicclsmEndpointLink adm G pubOf table view hL endpointClaims)
    {x : ZicclsmTailInput view adm.occupancy PortIn} {d : O.Data}
    (pre : ZicclsmTailInputHolds view adm hL mirror G endpointClaims bitsOf H pubOf table x d) :
    CompleteAt (zicclsmTail view adm hL mirror G endpointClaims bitsOf H pubOf table oracle x) d
      fun _ e => e = d ∧ True := by
  rw [zicclsmTail_eq_bind]
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindCompleteKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf) pre.read
    fun y post₁ keep₁ => ?_
  obtain ⟨value, ⟨⟨rs1, rs2, rd, ramRa⟩, ramPending⟩, -⟩ :=
    (memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mp post₁
  refine (memoryValuePortsStage_cert admitted bitsOf H).bindCompleteKeeps
    (memoryValuePortsStageAt_keeps H bitsOf initialView) value fun z post₂ keep₂ => ?_
  have hz : z.native.values =
      valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅ :=
    (memoryValuePortsStageAt_post_iff admitted bitsOf noWrites initialView z d).mp post₂
  rw [show z.native.aRam = y.openings.aRam from congrArg Prod.fst keep₂,
    show z.native.p = y.openings.p from congrArg Prod.snd keep₂,
    show y.openings.p = slice x.x 0 6 from congrArg Prod.fst keep₁] at hz
  have holds : ZicclsmBytecode.InputHolds (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) := by
    rintro (t | i)
    · cases t
      case rs1Ra =>
        exact rs1.trans (zicclsmTrueValue_rs1Ra hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rs2Ra =>
        exact rs2.trans (zicclsmTrueValue_rs2Ra hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaRead =>
        exact rd.trans (zicclsmTrueValue_rdWaRead hpub (zicclsmBytecodeInputOf adm hL x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaWrite =>
        exact (congrArg ValueValues.rdWa hz).trans (zicclsmTrueValue_rdWaWrite hpub
          (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6)).symm
      case store =>
        exact (congrArg ValueValues.store hz).trans (zicclsmTrueValue_store hpub
          (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6)).symm
      all_goals exact pre.bytecode y z _ nofun nofun
    · exact pre.bytecode y z _ nofun nofun
  refine (memoryBytecodeZicclsmStage_cert (adm.onLayout admitted hL) bitsOf G pubOf
    table).bindCompleteKeeps (memoryBytecodeZicclsmStage_keeps (adm.onLayout admitted hL) bitsOf
      G pubOf table)
    ((memoryBytecodeZicclsmStage_pre (adm.onLayout admitted hL) bitsOf G pubOf table _ x.ports
      d).mpr ⟨⟨⟨holds, pre.bytecodeMirror⟩, pre.ports⟩, pre.halts⟩) fun b post₃ keep₃ => ?_
  obtain ⟨⟨address, endpoints⟩, pending⟩ := (memoryBytecodeZicclsmStage_post
    (adm.onLayout admitted hL) bitsOf G pubOf table b.1 b.2 d).mp post₃
  have pending' : BytecodeMirrorPending admitted x.r₃ b.1.aBc (bitsOf d) := by
    rw [show b.1.input = zicclsmBytecodeInputOf adm hL x y z from keep₃] at pending
    exact pending
  have ramPending' : RamMirrorPending admitted x.r₃ y.openings.aRam (bitsOf d) := by
    have h : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := ramPending
    rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁] at h
    exact h
  have cycles := (zicclsmCycleInputClaims_iff mirror endpointClaims (agrees d) keep₃).mpr
    ⟨pre.cycles y z b, fun any => (link any b.2 d).mp (endpoints any), address, pending',
      ramRa, ramPending', congrArg ValueValues.ramRa hz, congrArg ValueValues.inc hz⟩
  refine (cycleReductionStage_cert view shapeZ).bindComplete cycles fun c post₄ => ?_
  refine (columnOpeningStage_cert view shapeZ oracle).bindComplete
    ((columnOpeningStage_pre view shapeZ oracle c d).mpr post₄) fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The mask-2 tail is sound when `memory.read` has no port accessor and no writer**, as
`soundAt_rv64iTail`. Each step reads the claims back from the later input claims
(`memoryReadPortsStage_post_iff`, `zicclsmTrueValue_rs1Ra` and after,
`zicclsmCycleInputClaims_iff`), and the claims before the tail that range over the outputs of the
memory stages are rebuilt from their instance at the actual outputs
(`zicclsmBytecodeTerm_transport`, `zicclsmTailRouterClaims_transport`). The sent `port_ra` and
`port_wa` of `memory.read` and the port writes of `memory.value` are output claims that no later
stage of the tail reads, so the hypotheses `noReads` and `noWrites` make them empty. -/
theorem soundAt_zicclsmTail (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub) (noReads : H.accessors = 0)
    (noWrites : H.writers = 0) (link : ZicclsmEndpointLink adm G pubOf table view hL endpointClaims)
    (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    SoundAt (zicclsmTail view adm hL mirror G endpointClaims bitsOf H pubOf table oracle x) d
      (ZicclsmTailInputHolds view adm hL mirror G endpointClaims bitsOf H pubOf table x d)
      (fun _ _ => True)
      (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table oracle).err := by
  rw [zicclsmTail_eq_bind]
  have hw : cond adm.occupancy.hasStore H.writers 0 = 0 := by
    rw [noWrites]
    cases adm.occupancy.hasStore <;> rfl
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindScopeKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf)
    (frame := ZicclsmTailLaterClaims bitsOf adm G pubOf table view hL mirror endpointClaims x d)
    (fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩) fun y keep₁ => ?_
  refine (memoryValuePortsStage_cert admitted bitsOf H).bindScopeKeeps
    (memoryValuePortsStageAt_keeps H bitsOf initialView)
    (frame := UntouchedReadClaims y.toStage (bitsOf d) ∧
      ZicclsmTailLaterClaims bitsOf adm G pubOf table view hL mirror endpointClaims x d)
    (fun h => ⟨(memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mpr
      ⟨h.1, h.2.1, funext fun i => absurd i.isLt (by omega),
        funext fun i => absurd i.isLt (by omega)⟩, h.2.2⟩)
    fun z keep₂ => ?_
  have hA : z.native.aRam = y.openings.aRam := congrArg Prod.fst keep₂
  have hp : z.native.p = slice x.x 0 6 :=
    (congrArg Prod.snd keep₂).trans (congrArg Prod.fst keep₁)
  refine (memoryBytecodeZicclsmStage_cert (adm.onLayout admitted hL) bitsOf G pubOf
    table).bindScopeKeeps (memoryBytecodeZicclsmStage_keeps (adm.onLayout admitted hL) bitsOf
      G pubOf table)
    (frame := (y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa admitted.widths (fieldTable (bitsOf d))) ∧
        RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d)) ∧
      (z.native.values.ramRa =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.native.r₅).ramRa ∧
        z.native.values.inc =
          (valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6) z.native.r₅).inc) ∧
      ∀ {hasStore : Bool} {accessors writers wa : ℕ}
        (y : ReadPortsOutput admitted hasStore accessors writers)
        (z : ValuePortsOutput admitted wa) b,
        ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm hL mirror G endpointClaims x y z b)
          x.delta d)
    (fun h => ?_) fun b keep₃ => ?_
  · obtain ⟨⟨⟨⟨holds, restricted⟩, portGaps⟩, halts⟩, ⟨ramRa, ramPending⟩, ⟨ramVal, inc⟩,
      router⟩ := And.imp_left (memoryBytecodeZicclsmStage_pre (adm.onLayout admitted hL) bitsOf G
        pubOf table _ _ d).mp h
    have rd := (holds (.inl .rdWaWrite)).trans (zicclsmTrueValue_rdWaWrite hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6))
    have st := (holds (.inl .store)).trans (zicclsmTrueValue_store hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) (slice x.x 0 6))
    have rs1 := (holds (.inl .rs1Ra)).trans (zicclsmTrueValue_rs1Ra hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rs2 := (holds (.inl .rs2Ra)).trans (zicclsmTrueValue_rs2Ra hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rdRead := (holds (.inl .rdWaRead)).trans (zicclsmTrueValue_rdWaRead hpub
      (zicclsmBytecodeInputOf adm hL x y z) (bitsOf d) y.openings.p y.openings.γp)
    refine ⟨(memoryValuePortsStageAt_post_iff admitted bitsOf noWrites initialView z d).mpr ?_,
      ⟨⟨rs1, rs2, rdRead, ramRa⟩, ramPending⟩,
      fun _ _ t h₁ h₂ => zicclsmBytecodeTerm_transport t h₁ h₂ (holds t), restricted, halts,
      portGaps, router⟩
    show z.native.values = valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅
    rw [hA, hp]
    exact congrArg₂ (fun a c => ValueValues.mk a c z.native.values.inc z.native.values.ramRa) rd
      st |>.trans (congrArg₂ (fun a c => ValueValues.mk _ _ a c) inc ramVal)
  refine (cycleReductionStage_cert view shapeZ).bindScope (frame := True) (fun h => ?_)
    fun c => ?_
  · have parts := (zicclsmCycleInputClaims_iff mirror endpointClaims (agrees d) keep₃).mp h.1
    have pending : BytecodeMirrorPending admitted b.1.input.r₃ b.1.aBc (bitsOf d) := by
      rw [show b.1.input = zicclsmBytecodeInputOf adm hL x y z from keep₃]
      exact parts.bytecodeMirror
    have ramMirror : RamMirrorPending admitted y.r₃ y.openings.aRam (bitsOf d) := by
      rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁]
      exact parts.ramMirror
    exact ⟨(memoryBytecodeZicclsmStage_post (adm.onLayout admitted hL) bitsOf G pubOf table b.1
        b.2 d).mpr ⟨⟨parts.address, fun any => (link any b.2 d).mpr (parts.endpoints any)⟩,
          pending⟩,
      ⟨parts.ramRaRead, ramMirror⟩, ⟨parts.ramRaVal, parts.inc⟩,
      fun _ _ _ => zicclsmTailRouterClaims_transport mirror endpointClaims parts.router⟩
  refine (columnOpeningStage_cert view shapeZ oracle).bindScope (frame := True)
    (fun h => ⟨(columnOpeningStage_pre view shapeZ oracle c d).mp h.1, trivial⟩) fun u => ?_
  exact soundAt_output fun _ => ⟨columnOpeningStage_post_true view shapeZ oracle u d, trivial⟩

/-- **The certificate of the `RV64I_Zicclsm` tail** when `memory.read` has no port accessor and
no writer, with the error bound `zicclsmTailStage_errBound`, the sum of the five stage errors. Its
other hypotheses: the trace view and the bit table read the same committed data
(`TableAgrees`), the public rows of the mask-2 layout are those of the admitted statement, and
the port claims of `reduce.cycles` are the endpoint claims of `memory.bytecode`
(`ZicclsmEndpointLink`). -/
theorem zicclsmTail_cert (agrees : TableAgrees view bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub) (noReads : H.accessors = 0)
    (noWrites : H.writers = 0)
    (link : ZicclsmEndpointLink adm G pubOf table view hL endpointClaims) :
    (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table oracle).Cert :=
  Stage.Cert.of_inputs
    (fun x d tr => by
      rw [show (zicclsmTailStage view adm hL mirror G endpointClaims bitsOf H pubOf table
        oracle).script x = zicclsmTail view adm hL mirror G endpointClaims bitsOf H pubOf table
          oracle x from rfl, zicclsmTail_eq_bind]
      exact eval_bind_keeps ((memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).keeps _ d)
        (fun _ => eval_bind_keeps ((memoryValuePortsStage_cert admitted bitsOf H).keeps _ d)
          fun _ => eval_bind_keeps ((memoryBytecodeZicclsmStage_cert (adm.onLayout admitted hL)
            bitsOf G pubOf table).keeps _ d)
            fun _ => eval_bind_keeps ((cycleReductionStage_cert view shapeZ).keeps _ d)
              fun _ => eval_bind_keeps ((columnOpeningStage_cert view shapeZ oracle).keeps _ d)
                fun _ _ => rfl) tr)
    (fun _ _ pre => completeAt_zicclsmTail H bitsOf adm G pubOf table view hL mirror
      endpointClaims oracle agrees hpub noWrites link pre)
    (soundAt_zicclsmTail H bitsOf adm G pubOf table view hL mirror endpointClaims oracle agrees
      hpub noReads noWrites link)
    fun path => ((memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).sum_errThen_le
      ((memoryValuePortsStage_cert admitted bitsOf H).sum_errThen_le
        ((memoryBytecodeZicclsmStage_cert (adm.onLayout admitted hL) bitsOf G pubOf
          table).sum_errThen_le
          ((cycleReductionStage_cert view shapeZ).sum_errThen_le
            (columnOpeningStage_cert view shapeZ oracle).sum_errThenOutput_le))) path).trans_eq
      (by simp only [zicclsmTailStage, add_assoc])

end Cert

end BinaryJoltQed.Piop.Stages
