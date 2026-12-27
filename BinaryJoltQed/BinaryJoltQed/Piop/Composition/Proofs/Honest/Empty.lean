import BinaryJoltQed.Piop.Composition.Proofs.Honest.Columns
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Host
import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Outer
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Input
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Slots
import BinaryJoltQed.Piop.Composition.Statements

/-!
# The empty integer branch

The outer report passes straight to the slot and cycle routers. The port claims
still use the original sheets and the straddle families of the admitted header.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor.FreeM Spec Ledger
open OracleComp Reduce.Cycles Openings Verifier.Transcript Memory Reduce.Ports
open Router Integer.Bridge Hosted
open private scheduled_members from BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports

variable {bundle : OracleBundle} {admitted : Verifier.Admitted} {view : TableView admitted bundle}
  {geometry : PortGeometry} {native : Bytecode.NativeConfiguration admitted}

/-- With no M endpoints, registration passes the outer claims straight to the slot routers. -/
private theorem empty_prefix {domain : Slots.TraceDomain} {oracles : Slots.MachineOracles domain}
    (tables : Slots.MachineTables oracles) (load : Bool) (data : oracles.bundle.Data)
    (rest : Slots.Output domain → Batches oracles.bundle)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (tables.witness load data) row cycle = 0)
    (continueWith : ∀ slots, (slots, data) ∈
      Slots.outputLanguage (Slots.NativeRouting.configured tables load) →
      (rest slots).CompleteAt data) :
    (Batches.applyBatch (Integer.emptyFront Unit oracles.bundle) () (fun _ => none) fun _ =>
      outer tables load noMembers Fin.elim0 fun result =>
        Batches.applyBatch (emptyCoverageProtocol (O := oracles.bundle) 0) Fin.elim0
            (fun _ => none) fun _ =>
          Batches.applyBatch (Slots.configuredProtocol domain
            (Slots.NativeRouting.configured tables load) [] noMembers)
            (slotInput (domain := domain) (shapes := []) result)
            (PhaseMap.hosted .routerSlots 2) rest).CompleteAt data := by
  refine Batches.complete_step fun front hf => ?_
  simp only [Integer.emptyFront, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hf
  subst front
  refine ⟨rfl, Batches.complete_step fun result hr => ?_⟩
  obtain ⟨accepted, kept, _, valid⟩ := outer_empty_honest tables load data lanes result hr
  refine ⟨accepted, ?_⟩
  rw [kept]
  refine Batches.complete_step fun coverage hc => ?_
  simp only [emptyCoverageProtocol, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at hc
  subst coverage
  refine ⟨rfl, Batches.complete_step fun slots hs => ?_⟩
  obtain ⟨accepted, kept, _, reported⟩ := empty_slots_complete tables load _ data valid slots hs
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact continueWith _ reported

/-- The absent advice selector and the other family counts all contribute zero. -/
private theorem empty_preparation (data : bundle.Data) (router : RouterClaims admitted geometry)
    (absent : router.advice = 0) (rest : Batches bundle) (complete : rest.CompleteAt data) :
    (Batches.applyBatch (emptyRecordPreparation (O := bundle))
      (⟨Fin.elim0, Fin.elim0, router.advice, 0⟩ : RecordPreparationInput 0 0)
      (fun _ => none) fun _ => rest).CompleteAt data := by
  refine Batches.complete_step fun o ho => ?_
  simp only [emptyRecordPreparation, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff, zero_add, absent] at ho
  subst o
  exact ⟨rfl, complete⟩

variable {shape : Shape} {inst : Instance shape} {sheets : Witness shape}

/-- A port report keeps the schedule abstract while the bytecode host is specialized. -/
private structure ScheduledReport (ports : PortSchedule bundle)
    (params : ParameterOutput ports.geometry) {hostShape : NativeShape}
    (part : NativePart bundle hostShape) (data : bundle.Data)
    (result : HostOutput hostShape ports.shapes) : Prop where
  /-- The hosted openings agree with the tables for these parameters. -/
  valid : (result, data) ∈ hostOutputLanguage part (ports.members params)

/-- Without a record member the bytecode output reports exactly the scheduled ports. -/
private theorem ports_only_honest (host : PortsOnlyHost bundle) (input : host.batch.Input)
    (data : bundle.Data) (truth : (input, data) ∈ host.batch.inputLanguage) :
    ∀ o ∈ support ((host.batch.run input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ o.2.1.1.1.1 = input ∧
      (host.batch.addressOutput o.2.1.1.1, host.trace data) ∈
        Bytecode.configuredOutputLanguage host.admitted host.bytecode host.occupancy ∧
      o.2.1.1.1.2.2.1.1 = o.2.1.1.1.1.ports ∧
      ScheduledReport host.schedule o.2.1.1.1.2.2.1
        (host.batch.native o.2.1.1.1.1 o.2.1.1.1.2.1) data o.2.1.1.1.2.2.2 := by
  intro o ho
  obtain ⟨accepted, kept, saved, valid⟩ :=
    bytecode_batch_honest (.portsOnly host) input data truth o ho
  exact ⟨accepted, kept, saved, valid.1, valid.2.1, ⟨valid.2.2⟩⟩

/-- Transporting the port windows to their public sizes preserves the member reports. -/
private theorem port_reports (placement : PortPlacement geometry view)
    (params : ParameterOutput (schedule placement).geometry)
    {hostShape : NativeShape} (part : NativePart bundle hostShape) (data : bundle.Data)
    (binary : placement.Binary data) :
    ∀ result : HostOutput hostShape (schedule placement).shapes,
      ScheduledReport (schedule placement) params part data result →
      PortClaimsHold view data (portTensors placement params.1 params.2 0 result) := by
  intro result reported
  let report (windows : List MemberShape) (members : HostedMembers bundle windows) : Prop :=
    ∀ result : HostOutput hostShape windows, (result, data) ∈ hostOutputLanguage part members →
      PortClaimsHold view data (portTensors placement params.1 params.2 0 result)
  have trueReports := scheduled_members (schedule placement) params 0 report
    (port_claims_true placement params.1 params.2 part [] data binary)
  exact trueReports result reported.valid

end BinaryJoltQed.Piop.Composition
