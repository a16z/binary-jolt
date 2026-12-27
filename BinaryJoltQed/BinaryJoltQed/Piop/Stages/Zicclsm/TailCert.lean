import BinaryJoltQed.Piop.Stages.Cycles.ReduceCert
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.OpeningsCert
import BinaryJoltQed.Piop.Stages.Ports.ReadCert
import BinaryJoltQed.Piop.Stages.TailCert
import BinaryJoltQed.Piop.Stages.Zicclsm.BytecodeCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Drawn
import BinaryJoltQed.Piop.Stages.Zicclsm.TailSeams

/-!
# The certificate of the `RV64I_Zicclsm` tail

As in the RV64I tail (`Piop/Stages/TailCert.lean`), the outputs of the memory stages keep the
points of their inputs, so that the claims a later stage reads can be stated at the output.
`Stage.Keeps` says that on every transcript each stage outputs the points it was given:

* `memory.read` with ports outputs the bit point `p` and the cycle point `r₃` of its input;
* `memory.value` with port writes outputs the address point `a_ram` and the bit point `p`;
* the mask-2 `memory.bytecode`, with or without the port members, outputs its whole input record.

The certificate composes the five stages through the seams of `Zicclsm/TailSeams.lean`. The
port members of `memory.bytecode` read the sent `port_ra` and `port_wa` of `memory.read` and the
port writes of `memory.value` (`zicclsmPortInputOf`), as Rust's port batch does
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::PortBatchInputs::new`,
lines 38-120), so every output claim of the memory stages has a reader. The port claims of
`reduce.cycles` are the tensor claims that the endpoint values give, with the weights at the
port draw (`zicclsmDrawnEndpointClaims`).

## Main definitions

* `ZicclsmTailLaterClaims`: the claims before the tail that `memory.read` does not read.
* `zicclsmTailTranscript`: the transcript of the tail, the five stage transcripts in order.

## Main statements

* `memoryReadPortsStage_keeps`, `memoryValuePortsStageAt_keeps`, `memoryBytecodeZicclsmStage_keeps`:
  each memory stage of the mask-2 tail outputs the points of its input.
* `eval_zicclsmTail`: the verifier's checks, those of the five stages in transcript order.
* `eval_zicclsmTail_checks`: the same checks with the round checks and the terminal check of
  `memory.read`, `memory.value` and `reduce.cycles` written out as formulas.
* `completeAt_zicclsmTail`, `soundAt_zicclsmTail`: the tail is complete and sound at each input.
* `zicclsmTail_cert_of_sums`: the tail is certified, with the error `zicclsmTailStage_errBound`.
  Beyond the table agreement, it assumes that a store family is protected,
  that the port products sum to the true port values (`ZicclsmPortSumsHold`) and that the
  members that read no port value read no port point (`ZicclsmRouterReadsNoPoints`).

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

section Keeps

variable {mem : MemoryView} {O : OracleBundle}
  (H : PortMemoryHooks O mem.logKRam mem.logT) (hasStore : Bool) (bitsOf : O.Data → mem.BitTable)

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
theorem memoryValuePortsStageAt_keeps {I : Type} (view : I → ValueInput mem × F128) :
    (memoryValuePortsStageAt mem bitsOf H view).Keeps
      (fun x => ((view x).1.aRam, (view x).1.p)) fun z => (z.native.aRam, z.native.p) :=
  Stage.Keeps.seq (drawStage_keeps _) (Batch.stage_keeps (valuePortsBatchAt mem bitsOf H view)
    (f := fun w => ((view w.claims).1.aRam, (view w.claims).1.p))
    (g := fun z => (z.native.aRam, z.native.p)) fun _ _ _ _ _ => rfl) fun _ => rfl

end Keeps

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (bits : O.Data → adm.layout.BitTable)
  {PortIn : Type}
  {counts : DrawCounts} (G : Geometry adm.occupancy counts) {K : Type} [Inhabited K]
  (keyOf : PortIn → K)
  (pubB : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (E : Grouping G) (tableB : G.LaneTables O K) (hT : tableB.Aliased E)

/-- **The mask-2 `memory.bytecode` passes on its input record**: the halt check passes its input
on, the draws of `γ` and of the port parameters keep it beside the drawn values, and the address
batch, alone or with the port members, builds its output record from it. -/
theorem memoryBytecodeZicclsmStage_keeps :
    (memoryBytecodeZicclsmStage adm bits G keyOf pubB E tableB hT).Keeps Prod.fst
      fun b => b.1.input := by
  unfold memoryBytecodeZicclsmStage
  split
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) (Stage.Keeps.seq (drawStage_keeps (fun x => x.claims.1))
        ((zicclsmHostedBatch adm bits G keyOf pubB E tableB hT).stageWithSide_keeps
          (hostExtendSide (zicclsmBytecodeMirror adm bits id id fun _ => rfl))
          (f := fun w => w.1.claims.1) (g := fun b => b.1.input) fun _ _ _ _ _ => rfl)
        fun _ => rfl) fun _ => rfl) fun _ => rfl
  · exact Stage.Keeps.seq (g₁ := Prod.fst) (fun _ _ _ => rfl) (Stage.Keeps.seq
      (drawStage_keeps _) ((zicclsmBytecodeBatch adm bits (PortIn := PortIn)
        (fun y => (y, ZicclsmBytecode.noEndpoints (K := K) (Field := E.Sent)))
          Prod.fst).stageWithSide_keeps
        (zicclsmBytecodeMirror adm bits _ Prod.fst fun _ => rfl) (f := fun w => w.claims.1)
        (g := fun b => b.1.input) fun _ _ _ _ _ => rfl) fun _ => rfl) fun _ => rfl

/-! ## The certificate -/

section Cert

variable (H : PortMemoryHooks O adm.memoryView.logKRam adm.memoryView.logT)
  (bitsOf : O.Data → adm.layout.BitTable)
  (pubOf : PortIn → ZicclsmPortPoints adm.memoryView → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (view : TableView adm.memoryView O)
  (mirror : MirrorSet adm.layout.widths) {ports : ℕ}
  (wOf : ZicclsmPortPoints adm.memoryView → (s : OccupiedSlot adm.occupancy) → G.Field s →
    Fin (2 ^ 1) → Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ adm.layout.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → MvPolynomial (DrawIndex adm.occupancy counts) F128)
  (κ : ZicclsmPortPoints adm.memoryView → (s : OccupiedSlot adm.occupancy) → G.Field s →
    MvPolynomial (DrawIndex adm.occupancy counts) F128)
  (wOf_le : ∀ q s f i k j z, (wOf q s f i k j z).totalDegree ≤ (G.drawn s f).toNat)
  (κ_le : ∀ q s f, (κ q s f).totalDegree ≤ (G.drawn s f).toNat)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (plan : ZicclsmPortPlan adm.occupancy H) (oracle : TraceOracle view)

/-- The cycle shape of the tail. -/
local notation "shapeZ" => zicclsmCycleShape adm.occupancy adm.layout mirror ports

/-- The public data of the port members, with the port values of the memory stages. -/
local notation "pubZ" => zicclsmPortPublics (hasStore := adm.occupancy.hasStore) plan pubOf

/-- The field tables at the port points: linear reads of the committed cells with weights and
constants that are polynomials in the port draw. -/
local notation "tableZ" => zicclsmPortDrawnTables view G wOf κ wOf_le κ_le

/-- One sent field per logical read, the grouping of the field tables. -/
local notation "idZ" => Grouping.id G

/-- The field tables with their constants on both lanes. -/
local notation "laneZ" =>
  Geometry.DrawnTables.toLane (zicclsmPortDrawnTables view G wOf κ wOf_le κ_le)

/-- The field tables read on both lanes have one table per sent field. -/
local notation "laneZ_aliased" =>
  Geometry.DrawnTables.toLane_aliased (zicclsmPortDrawnTables view G wOf κ wOf_le κ_le)

/-- The port points of a port input, at which the field tables are read. -/
local notation "keyZ" => ZicclsmPortInput.points

/-- The port claims of `reduce.cycles`. -/
local notation "claimsZ" => zicclsmDrawnEndpointClaims view G wOf order

/-- **The mask-2 tail as nested binds**, one per stage. -/
theorem zicclsmTail_eq_bind (x : ZicclsmTailInput view adm.occupancy PortIn) :
    zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle x =
      ((memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script
          (zicclsmReadInputOf x)).bind fun y =>
        ((memoryValuePortsStage adm.memoryView bitsOf H).script y.openings.valueInput).bind
          fun z => ((memoryBytecodeZicclsmStage adm bitsOf G
            keyZ pubZ idZ laneZ laneZ_aliased).script (zicclsmBytecodeInputOf adm x y z,
              zicclsmPortInputOf x.ports y z)).bind fun b =>
            ((cycleReductionStage view shapeZ).script
              (zicclsmCycleInputOf adm mirror G claimsZ x y z b)).bind fun c =>
              ((columnOpeningStage view shapeZ oracle).script c).bind fun u => outputLine u :=
  rfl

/-- **The transcript of the mask-2 tail**: the transcripts of `memory.read` with ports
(`trRead`), `memory.value` with port writes (`trValue`), the mask-2 `memory.bytecode`
(`trBytecode`), `reduce.cycles` (`trCycles`) and `open.columns` (`trOpen`), in order. Rust reads the
memory stages in this order in `verify`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:42-108`). -/
def zicclsmTailTranscript
    (trRead : OracleTranscript (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).spec)
    (trValue : OracleTranscript (memoryValuePortsStage adm.memoryView bitsOf H).spec)
    (trBytecode : OracleTranscript (memoryBytecodeZicclsmStage adm bitsOf
      G keyZ pubZ idZ laneZ laneZ_aliased).spec)
    (trCycles : OracleTranscript (cycleReductionStage view shapeZ).spec)
    (trOpen : OracleTranscript (columnOpeningStage view shapeZ oracle).spec) :
    OracleTranscript (zicclsmTailSpec adm view mirror G ports bitsOf H plan pubOf tableZ
      oracle) :=
  Generic.Transcript.append _ (fun _ => _) trRead <|
    Generic.Transcript.append _ (fun _ => _) trValue <|
      Generic.Transcript.append _ (fun _ => _) trBytecode <|
        Generic.Transcript.append _ (fun _ => _) trCycles <|
          Generic.Transcript.append _ (fun _ => _) trOpen ⟨⟩

/-- **The verifier's checks of the mask-2 tail**, stage by stage in transcript order: those of
`memory.read` with ports on the tail input's bit point, `r₃`, read claims and `c_mem`
(`zicclsmReadInputOf`); of `memory.value` with port writes on the openings of `memory.read`; of
the mask-2 `memory.bytecode` on the input record built from the tail input and both memory
outputs (`zicclsmBytecodeInputOf`) beside the port values of both (`zicclsmPortInputOf`); of
`reduce.cycles` on the cycle input with the port claims of the endpoint values
(`zicclsmCycleInputOf`); and of `open.columns` on the output of `reduce.cycles`. The tail
outputs nothing and keeps the committed data. This form holds on every transcript and keeps each
stage's checks as a sub-evaluation; `eval_zicclsmTail_checks` writes the round and terminal
checks of `memory.read`, `memory.value` and `reduce.cycles` out as formulas.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 42-240) -/
theorem eval_zicclsmTail (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data)
    (trRead : OracleTranscript (memoryReadPortsStage H adm.occupancy.hasStore bitsOf).spec)
    (trValue : OracleTranscript (memoryValuePortsStage adm.memoryView bitsOf H).spec)
    (trBytecode : OracleTranscript (memoryBytecodeZicclsmStage adm bitsOf
      G keyZ pubZ idZ laneZ laneZ_aliased).spec)
    (trCycles : OracleTranscript (cycleReductionStage view shapeZ).spec)
    (trOpen : OracleTranscript (columnOpeningStage view shapeZ oracle).spec) :
    (zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle x).eval d
        (zicclsmTailTranscript adm G H bitsOf pubOf view mirror wOf κ wOf_le κ_le plan oracle
          trRead
          trValue trBytecode trCycles trOpen) =
      let read := ((memoryReadPortsStage H adm.occupancy.hasStore bitsOf).script
        (zicclsmReadInputOf x)).eval d trRead
      let value := ((memoryValuePortsStage adm.memoryView bitsOf H).script
        read.2.1.openings.valueInput).eval d trValue
      let bytecode := ((memoryBytecodeZicclsmStage adm bitsOf G keyZ pubZ
        idZ laneZ laneZ_aliased).script (zicclsmBytecodeInputOf adm x read.2.1 value.2.1,
          zicclsmPortInputOf x.ports read.2.1 value.2.1)).eval d trBytecode
      let cycles := ((cycleReductionStage view shapeZ).script
        (zicclsmCycleInputOf adm mirror G claimsZ x read.2.1 value.2.1 bytecode.2.1)).eval d
          trCycles
      let opening := ((columnOpeningStage view shapeZ oracle).script cycles.2.1).eval d trOpen
      (read.1 ++ (value.1 ++ (bytecode.1 ++ (cycles.1 ++ opening.1))), (), d) := by
  rw [zicclsmTail_eq_bind, zicclsmTailTranscript,
    Stage.Cert.eval_bind (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf),
    Stage.Cert.eval_bind (memoryValuePortsStage_cert adm.memoryView bitsOf H),
    Stage.Cert.eval_bind (memoryBytecodeZicclsmStage_cert adm bitsOf G keyZ
      pubZ idZ laneZ laneZ_aliased),
    Stage.Cert.eval_bind (cycleReductionStage_cert view shapeZ),
    Stage.Cert.eval_bind (columnOpeningStage_cert view shapeZ oracle)]
  exact Prod.ext (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·)
    (congrArg (_ ++ ·) (List.append_nil _))))) rfl

/-- **The verifier's checks of the mask-2 tail as formulas**, in transcript order, on a transcript
whose `memory.read`, `memory.value` and `reduce.cycles` parts are given by their draws, rounds and
sent values. With `p = x_{s,0:6}` the bit point of the tail input, the verifier makes

* `memory.read` with ports (`eval_memoryReadPorts`): the round checks from
  `σ_R = readPortsCombinedClaim`, which give `(a_ram, r₄)`, then `"terminal"`:
  `v'_R = readPortsTerminalValue`;
* `memory.value` with port writes (`eval_memoryValuePortsAt`), on the openings of `memory.read`
  and `ι = M̃₀(a_ram, p)`: the round checks from
  `σ_V = β_R registersVal + β_M (γ_v (ramVal + ι) + γ_f (ramFinal + ι))`, which give `r₅`, then
  `"terminal"`: `v'_V = β_R (ℓ rdWa inc + ℓ rdWa store inc + 0) + β_M (γ_v ℓ ramRa store inc +
  γ_f ramRa store inc + γ_v w eq(r₄, r₅) store inc + (γ_v ℓ + γ_f) Σ_P wa_P)`, with
  `ℓ = LT(r₅, r₄)` and `w = γ_p C̃(a_ram)`;
* the checks of the mask-2 `memory.bytecode` on its wired input (a sub-evaluation);
* `reduce.cycles` (`eval_cycleReduction`) on the cycle input built from the tail input and the
  three earlier outputs: the round checks from `σ_C = Σ_m β_m claim_m`, which give `r₆`, then
  `"terminal"`: the family defers or `v'_C = Σ_m β_m term_m(r₆, C)` over the members that do not
  defer;
* the checks of `open.columns` on the output of `reduce.cycles` (a sub-evaluation,
  `eval_columnOpeningStage`).

The tail outputs nothing and keeps the committed data. This is `eval_zicclsmTail` with each of
the three stages rewritten by its own evaluation lemma.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` (lines 42-240) -/
theorem eval_zicclsmTail_checks (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data)
    (draws : ReadPortsDraws adm.memoryView H.readsVirtually adm.occupancy.hasStore)
    (βR : ReadMember → F128)
    (roundsR : OracleTranscript (readPortsBatch H adm.occupancy.hasStore bitsOf).roundsSpec)
    (sent : ReadPortsValues H.accessors (cond adm.occupancy.hasStore H.writers 0))
    (γ : Fin 2 → F128) (βV : ValueMember → F128)
    (roundsV : OracleTranscript (valuePortsBatchAt adm.memoryView bitsOf H initialView).roundsSpec)
    (rdWa store inc ramRa : F128) (wa : Fin H.writers → F128)
    (trBytecode : OracleTranscript (memoryBytecodeZicclsmStage adm bitsOf
      G keyZ pubZ idZ laneZ laneZ_aliased).spec)
    (θ : CycleCoefficients shapeZ)
    (βC : CycleBatchMember
      (zicclsmCycleShape adm.occupancy adm.layout mirror ports).familyCount.isSome → F128)
    (roundsC : OracleTranscript (cycleBatch view shapeZ).roundsSpec)
    (C : Fin view.traceColumns → F128)
    (trOpen : OracleTranscript (columnOpeningStage view shapeZ oracle).spec) :
    (zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle x).eval d
        (zicclsmTailTranscript adm G H bitsOf pubOf view mirror wOf κ wOf_le κ_le plan oracle
          (readPortsTranscript H adm.occupancy.hasStore bitsOf draws βR roundsR sent)
          (memoryValuePortsTranscriptAt adm.memoryView bitsOf H initialView γ βV roundsV
            ⟨rdWa, store, inc, ramRa⟩ wa)
          trBytecode (cycleTranscript view shapeZ θ βC roundsC C) trOpen) =
      let xR : ReadPortsInput adm.memoryView H.readsVirtually := zicclsmReadInputOf x
      let BR := readPortsBatch H adm.occupancy.hasStore bitsOf
      let σR := readPortsCombinedClaim H adm.occupancy.hasStore xR draws βR
      let trR := BR.decode σR roundsR
      let aRam : Fin adm.layout.logKRam → F128 := fun i => BR.point trR (Fin.castAdd _ i)
      let r₄ : Fin adm.layout.logT → F128 := fun i => BR.point trR (Fin.natAdd _ i)
      let p := xR.base.p
      let y : ReadPortsOutput adm.memoryView adm.occupancy.hasStore H.accessors
          (cond adm.occupancy.hasStore H.writers 0) :=
        ⟨⟨p, aRam, r₄, draws.γp, sent.base⟩, xR.base.r₃, draws.q, draws.γmem, sent.portRa,
          sent.portWa⟩
      let BV := valuePortsBatchAt adm.memoryView bitsOf H initialView
      let ι := adm.memoryView.initialMemoryAt aRam p
      let σV := βV .registers * sent.base.registersVal +
        βV .ram * (γ 0 * (sent.base.ramVal + ι) + γ 1 * (sent.base.ramFinal + ι))
      let trV := BV.decode σV roundsV
      let r₅ := BV.point trV
      let ℓ := lt r₅ r₄
      let w := adm.memoryView.protectionWeightAt draws.γp aRam
      let z : ValuePortsOutput adm.memoryView H.writers :=
        ⟨⟨aRam, p, r₅, ⟨rdWa, store, inc, ramRa⟩⟩, wa⟩
      let bytecode := ((memoryBytecodeZicclsmStage adm bitsOf G keyZ pubZ
        idZ laneZ laneZ_aliased).script
          (zicclsmBytecodeInputOf adm x y z, zicclsmPortInputOf x.ports y z)).eval d trBytecode
      let xC := zicclsmCycleInputOf adm mirror G claimsZ x y z bytecode.2.1
      let BC := cycleBatch view shapeZ
      let σC := ∑ m, βC m * m.claim xC θ
      let trC := BC.decode σC roundsC
      let r₆ := BC.point trC
      let eC := ∑ m, if cycleDeferred view shapeZ = some m then 0 else βC m * m.term xC θ r₆ C
      let opening := ((columnOpeningStage view shapeZ oracle).script
        ⟨r₆, C, ((cycleDeferred view shapeZ).map fun _ => BC.finalValue σC trC - eC).map
          fun ρ => ⟨xC.family, θ.γF, familyWeight βC, ρ⟩⟩).eval d trOpen
      ((BR.roundChecks σR trR ++ [⟨"terminal", decide (BR.finalValue σR trR =
          readPortsTerminalValue H adm.occupancy.hasStore xR draws βR aRam r₄ sent)⟩]) ++
        ((BV.roundChecks σV trV ++ [⟨"terminal", decide (BV.finalValue σV trV =
            βV .registers * (ℓ * rdWa * inc + ℓ * rdWa * store * inc + 0) +
            βV .ram * (γ 0 * ℓ * ramRa * store * inc + γ 1 * ramRa * store * inc +
              γ 0 * w * eq r₄ r₅ * store * inc + (γ 0 * ℓ + γ 1) * ∑ i, wa i))⟩]) ++
          (bytecode.1 ++ ((BC.roundChecks σC trC ++ [⟨"terminal",
            decide (cycleDeferred view shapeZ ≠ none ∨ BC.finalValue σC trC = eC)⟩]) ++
              opening.1))), (), d) := by
  erw [eval_zicclsmTail]
  simp only [← memoryReadPorts_eq_script, eval_memoryReadPorts, memoryValuePortsStage,
    eval_memoryValuePortsAt, ← cycleReduction_eq_script, eval_cycleReduction]
  rfl

/-- **The claims before the mask-2 tail that `memory.read` does not read**, as
`TailLaterClaims`: the terms of `memory.bytecode` that no memory stage leaves, the bytecode
mirror claim at `r₃`, the claimed halt, with a family the port claims of `memory.bytecode` that
read no port value, and the claims of `reduce.cycles` that no stage of the tail leaves. No Rust
counterpart: a relation of the soundness proof. -/
def ZicclsmTailLaterClaims (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    Prop :=
  (∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput adm.memoryView hasStore accessors writers)
    (z : ValuePortsOutput adm.memoryView wa) t,
    ZicclsmBytecode.group t ≠ some .read → ZicclsmBytecode.group t ≠ some .value →
    ZicclsmBytecode.claimed (zicclsmBytecodeInputOf adm x y z) t =
      ZicclsmBytecode.trueValue (zicclsmBytecodeInputOf adm x y z) (bitsOf d) t) ∧
  BytecodeMirrorRestricted adm.layout x.r₃ (bitsOf d) ∧
  Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths
    adm.pub adm.statement.panic ∧
  (adm.occupancy.any = true → ∀ q, ZicclsmRouterPortClaims pubOf G tableZ x.ports q d) ∧
  ∀ {hasStore : Bool} {accessors writers wa : ℕ}
    (y : ReadPortsOutput adm.memoryView hasStore accessors writers)
    (z : ValuePortsOutput adm.memoryView wa) b,
    ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm mirror G claimsZ x y z b)
      x.delta d

/-- **The mask-2 tail is complete**, as `completeAt_rv64iTail`: the read and value terms of
`memory.bytecode` are the openings of the memory stages (`zicclsmTrueValue_rs1Ra` and after),
the port members hold at the true port values that the memory stages send
(`zicclsmPortClaims_iff`), and the input claims of `reduce.cycles` are the claims that the
earlier stages leave (`zicclsmCycleInputClaims_iff`), the port claims through
`zicclsmDrawnEndpointsHold_iff`. -/
theorem completeAt_zicclsmTail (agrees : LayoutTableAgrees view bitsOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    {x : ZicclsmTailInput view adm.occupancy PortIn} {d : O.Data}
    (pre : ZicclsmTailInputHolds adm view mirror G claimsZ bitsOf H pubOf tableZ x d) :
    CompleteAt (zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle x) d
      fun _ e => e = d ∧ True := by
  rw [zicclsmTail_eq_bind]
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindCompleteKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf) pre.read
    fun y post₁ keep₁ => ?_
  obtain ⟨value, ⟨⟨rs1, rs2, rd, ramRa⟩, ramPending⟩, ra, wa⟩ :=
    (memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mp post₁
  refine (memoryValuePortsStage_cert adm.memoryView bitsOf H).bindCompleteKeeps
    (memoryValuePortsStageAt_keeps H bitsOf initialView) value fun z post₂ keep₂ => ?_
  have hz : z.native.values =
      adm.memoryView.valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅ := post₂.1
  have values := (zicclsmPortInputOf_values_iff x.ports y z d (congrArg Prod.fst keep₂)
    (congrArg Prod.snd keep₂)).mpr ⟨⟨ra, wa⟩, post₂.2⟩
  rw [show z.native.aRam = y.openings.aRam from congrArg Prod.fst keep₂,
    show z.native.p = y.openings.p from congrArg Prod.snd keep₂,
    show y.openings.p = slice x.x 0 6 from congrArg Prod.fst keep₁] at hz
  have holds : ZicclsmBytecode.InputHolds (zicclsmBytecodeInputOf adm x y z) (bitsOf d) := by
    rintro (t | i)
    · cases t
      case rs1Ra =>
        exact rs1.trans (zicclsmTrueValue_rs1Ra (zicclsmBytecodeInputOf adm x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rs2Ra =>
        exact rs2.trans (zicclsmTrueValue_rs2Ra (zicclsmBytecodeInputOf adm x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaRead =>
        exact rd.trans (zicclsmTrueValue_rdWaRead (zicclsmBytecodeInputOf adm x y z)
          (bitsOf d) y.openings.p y.openings.γp).symm
      case rdWaWrite =>
        exact (congrArg ValueValues.rdWa hz).trans (zicclsmTrueValue_rdWaWrite
          (zicclsmBytecodeInputOf adm x y z) (bitsOf d) (slice x.x 0 6)).symm
      case store =>
        exact (congrArg ValueValues.store hz).trans (zicclsmTrueValue_store
          (zicclsmBytecodeInputOf adm x y z) (bitsOf d) (slice x.x 0 6)).symm
      all_goals exact pre.bytecode y z _ nofun nofun
    · exact pre.bytecode y z _ nofun nofun
  refine (memoryBytecodeZicclsmStage_cert adm bitsOf G
    keyZ pubZ idZ laneZ laneZ_aliased).bindCompleteKeeps
      (memoryBytecodeZicclsmStage_keeps adm bitsOf G keyZ pubZ idZ laneZ laneZ_aliased)
    ((memoryBytecodeZicclsmStage_pre adm bitsOf G keyZ pubZ idZ laneZ laneZ_aliased _
      (zicclsmPortInputOf x.ports y z) d).mpr ⟨⟨⟨holds, pre.bytecodeMirror⟩,
        fun any => (portGapsVanish_toLane adm G keyZ pubZ tableZ _ d).mpr
          ((zicclsmPortClaims_iff plan pubOf G tableZ sums protects _ d).mpr
            ⟨fun any => pre.ports any _, values⟩ any)⟩,
        pre.halts⟩) fun b post₃ keep₃ => ?_
  obtain ⟨⟨address, endpoints⟩, pending⟩ := (memoryBytecodeZicclsmStage_post
    adm bitsOf G keyZ pubZ idZ laneZ laneZ_aliased b.1 b.2 d).mp post₃
  have pending' : BytecodeMirrorPending adm.layout x.r₃ b.1.aBc (bitsOf d) := by
    rw [show b.1.input = zicclsmBytecodeInputOf adm x y z from keep₃] at pending
    exact pending
  have ramPending' : RamMirrorPending adm.layout x.r₃ y.openings.aRam (bitsOf d) := by
    have h : RamMirrorPending adm.layout y.r₃ y.openings.aRam (bitsOf d) := ramPending
    rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁] at h
    exact h
  have cycles := (zicclsmCycleInputClaims_iff mirror claimsZ (agrees d) keep₃).mpr
    ⟨pre.cycles y z b,
      fun any => (zicclsmDrawnEndpointsHold_iff view G wOf κ wOf_le κ_le order b.2 d).mp
        (endpoints any),
      address, pending', ramRa, ramPending', congrArg ValueValues.ramRa hz,
      congrArg ValueValues.inc hz⟩
  refine (cycleReductionStage_cert view shapeZ).bindComplete cycles fun c post₄ => ?_
  refine (columnOpeningStage_cert view shapeZ oracle).bindComplete
    ((columnOpeningStage_pre view shapeZ oracle c d).mpr post₄) fun _ _ => ?_
  exact completeAt_output ⟨rfl, trivial⟩

/-- **The mask-2 tail is sound**, as `soundAt_rv64iTail`. Each step reads the claims back from
the later input claims (`memoryReadPortsStage_post_iff`, `zicclsmTrueValue_rs1Ra` and after,
`zicclsmCycleInputClaims_iff`), and the claims before the tail that range over the outputs of the
memory stages are rebuilt from their instance at the actual outputs
(`zicclsmBytecodeTerm_transport`, `zicclsmTailRouterClaims_transport`). The sent `port_ra` and
`port_wa` of `memory.read` and the port writes of `memory.value` are read back from the port
members of `memory.bytecode` (`zicclsmPortClaims_iff`, `zicclsmPortInputOf_values_iff`). -/
theorem soundAt_zicclsmTail (agrees : LayoutTableAgrees view bitsOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G tableZ)
    (x : ZicclsmTailInput view adm.occupancy PortIn) (d : O.Data) :
    SoundAt (zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle x) d
      (ZicclsmTailInputHolds adm view mirror G claimsZ bitsOf H pubOf tableZ x d)
      (fun _ _ => True)
      (zicclsmTailStage adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle).err := by
  rw [zicclsmTail_eq_bind]
  refine (memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).bindScopeKeeps
    (memoryReadPortsStage_keeps H adm.occupancy.hasStore bitsOf)
    (frame := ZicclsmTailLaterClaims adm G bitsOf pubOf view mirror wOf κ wOf_le κ_le order x d)
    (fun h => ⟨h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2⟩) fun y keep₁ => ?_
  refine (memoryValuePortsStage_cert adm.memoryView bitsOf H).bindScopeKeeps
    (memoryValuePortsStageAt_keeps H bitsOf initialView)
    (frame := UntouchedReadPortsClaims H adm.occupancy.hasStore bitsOf y d ∧
      ZicclsmTailLaterClaims adm G bitsOf pubOf view mirror wOf κ wOf_le κ_le order x d)
    (fun h => ⟨(memoryReadPortsStage_post_iff H adm.occupancy.hasStore bitsOf y d).mpr
      ⟨h.1, h.2.1⟩, h.2.2⟩)
    fun z keep₂ => ?_
  have hA : z.native.aRam = y.openings.aRam := congrArg Prod.fst keep₂
  have hp : z.native.p = slice x.x 0 6 :=
    (congrArg Prod.snd keep₂).trans (congrArg Prod.fst keep₁)
  refine (memoryBytecodeZicclsmStage_cert adm bitsOf G
    keyZ pubZ idZ laneZ laneZ_aliased).bindScopeKeeps
      (memoryBytecodeZicclsmStage_keeps adm bitsOf G keyZ pubZ idZ laneZ laneZ_aliased)
    (frame := (y.openings.values.ramRa = twoPartValue y.openings.aRam y.openings.r₄
        (Tables.ramRa adm.layout.widths (bitsField (bitsOf d))) ∧
        RamMirrorPending adm.layout y.r₃ y.openings.aRam (bitsOf d)) ∧
      (z.native.values.ramRa =
          (adm.memoryView.valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6)
            z.native.r₅).ramRa ∧
        z.native.values.inc =
          (adm.memoryView.valueOpenings (bitsOf d) y.openings.aRam (slice x.x 0 6)
            z.native.r₅).inc) ∧
      ∀ {hasStore : Bool} {accessors writers wa : ℕ}
        (y : ReadPortsOutput adm.memoryView hasStore accessors writers)
        (z : ValuePortsOutput adm.memoryView wa) b,
        ZicclsmTailRouterClaims view (zicclsmCycleInputOf adm mirror G claimsZ x y z b)
          x.delta d)
    (fun h => ?_) fun b keep₃ => ?_
  · obtain ⟨⟨⟨⟨holds, restricted⟩, portGaps⟩, halts⟩, ⟨ramRa, ramPending⟩, ⟨ramVal, inc⟩,
      router⟩ := And.imp_left (memoryBytecodeZicclsmStage_pre adm bitsOf G
        keyZ pubZ idZ laneZ laneZ_aliased _ _ d).mp h
    obtain ⟨routerPorts, values⟩ :=
      (zicclsmPortClaims_iff plan pubOf G tableZ sums protects _ d).mp fun any =>
        (portGapsVanish_toLane adm G keyZ pubZ tableZ _ d).mp (portGaps any)
    obtain ⟨⟨ra, wa⟩, hwa⟩ := (zicclsmPortInputOf_values_iff x.ports y z d hA
      (congrArg Prod.snd keep₂)).mp values
    have rd := (holds (.inl .rdWaWrite)).trans (zicclsmTrueValue_rdWaWrite
      (zicclsmBytecodeInputOf adm x y z) (bitsOf d) (slice x.x 0 6))
    have st := (holds (.inl .store)).trans (zicclsmTrueValue_store
      (zicclsmBytecodeInputOf adm x y z) (bitsOf d) (slice x.x 0 6))
    have rs1 := (holds (.inl .rs1Ra)).trans (zicclsmTrueValue_rs1Ra
      (zicclsmBytecodeInputOf adm x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rs2 := (holds (.inl .rs2Ra)).trans (zicclsmTrueValue_rs2Ra
      (zicclsmBytecodeInputOf adm x y z) (bitsOf d) y.openings.p y.openings.γp)
    have rdRead := (holds (.inl .rdWaRead)).trans (zicclsmTrueValue_rdWaRead
      (zicclsmBytecodeInputOf adm x y z) (bitsOf d) y.openings.p y.openings.γp)
    refine ⟨And.intro ?_ hwa, ⟨⟨⟨rs1, rs2, rdRead, ramRa⟩, ramPending⟩, ra, wa⟩,
      fun _ _ t h₁ h₂ => zicclsmBytecodeTerm_transport t h₁ h₂ (holds t), restricted, halts,
      fun any q => routerFixed _ _ q d (routerPorts any), router⟩
    show z.native.values =
      adm.memoryView.valueOpenings (bitsOf d) z.native.aRam z.native.p z.native.r₅
    rw [hA, hp]
    exact congrArg₂ (fun a c => ValueValues.mk a c z.native.values.inc z.native.values.ramRa) rd
      st |>.trans (congrArg₂ (fun a c => ValueValues.mk _ _ a c) inc ramVal)
  refine (cycleReductionStage_cert view shapeZ).bindScope (frame := True) (fun h => ?_)
    fun c => ?_
  · have parts := (zicclsmCycleInputClaims_iff mirror claimsZ (agrees d) keep₃).mp h.1
    have pending : BytecodeMirrorPending adm.layout b.1.input.r₃ b.1.aBc (bitsOf d) := by
      rw [show b.1.input = zicclsmBytecodeInputOf adm x y z from keep₃]
      exact parts.bytecodeMirror
    have ramMirror : RamMirrorPending adm.layout y.r₃ y.openings.aRam (bitsOf d) := by
      rw [show y.r₃ = x.r₃ from congrArg Prod.snd keep₁]
      exact parts.ramMirror
    exact ⟨(memoryBytecodeZicclsmStage_post adm bitsOf G keyZ pubZ idZ laneZ laneZ_aliased b.1
        b.2 d).mpr ⟨⟨parts.address, fun any =>
          (zicclsmDrawnEndpointsHold_iff view G wOf κ wOf_le κ_le order b.2 d).mpr
            (parts.endpoints any)⟩,
          pending⟩,
      ⟨parts.ramRaRead, ramMirror⟩, ⟨parts.ramRaVal, parts.inc⟩,
      fun _ _ _ => zicclsmTailRouterClaims_transport mirror claimsZ parts.router⟩
  refine (columnOpeningStage_cert view shapeZ oracle).bindScope (frame := True)
    (fun h => ⟨(columnOpeningStage_pre view shapeZ oracle c d).mp h.1, trivial⟩) fun u => ?_
  refine soundAt_output fun _ => ⟨?_, trivial⟩
  unfold columnOpeningStage
  split <;> trivial

/-- **The certificate of the `RV64I_Zicclsm` tail**, with the error bound
`zicclsmTailStage_errBound`, the sum of the five stage errors. Its hypotheses: the trace view and
the bit table read the same committed data (`LayoutTableAgrees`), a store family is protected, which
the verifier checks
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:47-54`), the port
products sum to the true port values (`ZicclsmPortSumsHold`), and the members that read no port
value read no port point (`ZicclsmRouterReadsNoPoints`). -/
theorem zicclsmTail_cert_of_sums (agrees : LayoutTableAgrees view bitsOf)
    (protects : adm.occupancy.hasStore = true → counts.protects = true)
    (sums : ZicclsmPortSumsHold plan pubOf G tableZ)
    (routerFixed : ZicclsmRouterReadsNoPoints pubOf G tableZ) :
    (zicclsmTailStage adm view mirror G claimsZ bitsOf H plan pubOf tableZ oracle).Cert :=
  Stage.Cert.of_inputs
    (fun x d tr => by
      rw [show (zicclsmTailStage adm view mirror G claimsZ bitsOf H plan pubOf tableZ
        oracle).script x = zicclsmTail adm view mirror G claimsZ bitsOf H plan pubOf tableZ
          oracle x from rfl, zicclsmTail_eq_bind]
      exact eval_bind_keeps ((memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).keeps _ d)
        (fun _ => eval_bind_keeps ((memoryValuePortsStage_cert adm.memoryView bitsOf H).keeps _ d)
          fun _ => eval_bind_keeps ((memoryBytecodeZicclsmStage_cert adm
            bitsOf G keyZ pubZ idZ laneZ laneZ_aliased).keeps _ d)
            fun _ => eval_bind_keeps ((cycleReductionStage_cert view shapeZ).keeps _ d)
              fun _ => eval_bind_keeps ((columnOpeningStage_cert view shapeZ oracle).keeps _ d)
                fun _ _ => rfl) tr)
    (fun _ _ pre => completeAt_zicclsmTail adm G H bitsOf pubOf view mirror wOf κ wOf_le κ_le
      order plan oracle agrees protects sums pre)
    (soundAt_zicclsmTail adm G H bitsOf pubOf view mirror wOf κ wOf_le κ_le order plan oracle
      agrees protects sums routerFixed)
    fun path => ((memoryReadPortsStage_cert H adm.occupancy.hasStore bitsOf).sum_errThen_le
      ((memoryValuePortsStage_cert adm.memoryView bitsOf H).sum_errThen_le
        ((memoryBytecodeZicclsmStage_cert adm bitsOf G
          keyZ pubZ idZ laneZ laneZ_aliased).sum_errThen_le
          ((cycleReductionStage_cert view shapeZ).sum_errThen_le
            (columnOpeningStage_cert view shapeZ oracle).sum_errThenOutput_le))) path).trans_eq
      (by simp only [zicclsmTailStage, add_assoc])

end Cert

end BinaryJoltQed.Piop.Stages
