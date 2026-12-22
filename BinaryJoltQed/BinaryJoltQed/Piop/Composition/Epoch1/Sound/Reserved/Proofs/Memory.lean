import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Join
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.RecordHost
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryBudget

/-!
# The integer record through memory and the final opening

The address batch checks the Advice selector at the same cycle point as record preparation.
Its record and port members open separate suffixes of the joint point. The final reduction
authenticates these reports and the extra column on the original commitment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction

open Interactive Interaction PFunctor FreeM Hosted Verifier Verifier.Transcript
open Integer.Bridge CrossingRegistration
open Router.Slots (Checked)
open Reduce.Cycles (pointOf)
open Reduce.Ports (HostedClaim claimShapes occupiedFamilies)
open Reduce.Ports.Epoch1 (Geometry placedRows crossingShapes portProtocol portProtocolSpec
  portDrawSpec portDrawProtocol hostMembers hostTargets)
open Verifier.Stages.Reduce.Cycles (degree)
open private bridge_mle from BinaryJoltQed.Piop.Composition.Proofs.Interfaces
open private CrossingRegistration.jointWire CrossingRegistration.bytecode_read from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PortTransport
open private IntegerHost.finishMoves IntegerHost.integer_finish from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerSchedule
open private CrossingRegistration.carry_checked from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind

variable {B : OracleBundle} {v : BridgeView B} {p : Placement (committedTable v)}
    (m : MJoin v) (s : IntegerSource m p) (y : CycleResult m.toJoinHost s.checked.links p)
    (claims : MemoryClaims (geometry := portGeometry p.frame) v.bytecode
      (committedTable v) ((Crossings.fromRouter y.after).sources s.checked.records))

/-- The M mask includes the Advice consumer for both values of the straddle bit. -/
private theorem advice_enabled (v : BridgeView B) : v.bytecode.configuration.adv = true := by
  rw [v.configured]
  cases v.bytecode.configuration.zicclsm <;> rfl

/-- Project the native selector authenticated by the address coefficients to the
table used by the parity identity. -/
private theorem advice_checked (d : B.Data)
    (before : CheckedPorts.BeforeCoefficients s.checked y claims d) :
    m.toJoinHost.advice y.after.output =
      Integer.multilinearAt (m.toJoinHost.cyclePoint y.after.output) (v.adviceTable d) := by
  have h := ((CheckedPorts.before_iff s.checked y claims d).mp before).1.2.1.1.2.1
    (advice_enabled v)
  have enabled : Memory.Bytecode.advicePresent s.checked.native (bytecodeOccupancy p.frame) =
      true := Bool.and_eq_true_iff.mpr ⟨integer_present m s, advice_enabled v⟩
  have same : (s.checked.bytecode y claims).adviceClaim.value = m.toJoinHost.advice y.after.output := by
    change Memory.Bytecode.AddedClaim.value
      (addedClaim (Memory.Bytecode.advicePresent s.checked.native (bytecodeOccupancy p.frame))
        (m.toJoinHost.advice y.after.output)) = _
    rw [enabled]
    rfl
  rw [same, s.same_advice] at h
  rw [bridge_mle]
  exact h

/-- Neither the late port draw nor the joint sumcheck replaces the commitment. -/
private theorem port_data {shape : NativeShape} (g : Geometry)
    (view : B.Data → Reduce.Ports.Epoch1.Tables g) (native : NativePart B shape)
    (input : Reduce.Ports.Epoch1.Input g) (r : HostedClaim B) (ts : Fin shape.claimCount → F128)
    (d : B.Data) (tr : OracleTranscript (portProtocolSpec g shape [r.shape])) :
    ((portProtocol (O := B) g view native [r] ts input).eval d tr).2.2 = d := by
  let q := hostProtocolSpec shape (r.shape :: crossingShapes g)
  let tail := FreeM.append q fun _ => OracleProtocolSpec.done
  obtain ⟨draw, rest, rfl⟩ :
      ∃ (x : OracleTranscript (portDrawSpec g)) (y : OracleTranscript tail),
        tr = Generic.Transcript.append (portDrawSpec g) (fun _ => tail) x y :=
    ⟨_, _, (Generic.Transcript.append_split (portDrawSpec g) (fun _ => tail) tr).symm⟩
  obtain ⟨body, ⟨⟩, rfl⟩ :
      ∃ (x : OracleTranscript q) (y : OracleTranscript OracleProtocolSpec.done),
        rest = Generic.Transcript.append q (fun _ => OracleProtocolSpec.done) x y :=
    ⟨_, _, (Generic.Transcript.append_split q (fun _ => OracleProtocolSpec.done) rest).symm⟩
  let z := ((portDrawProtocol (O := B) g ()).eval d draw).2.1
  have hd := SharedHost.draw_data (O := B) g d draw
  dsimp only [portProtocol]
  erw [Choreo.eval_bind]
  dsimp only
  erw [Choreo.eval_bind, hd.2]
  exact Memory.Bytecode.host_data native (hostMembers g view input z [r])
    (hostTargets (shape := shape) g view input z [r] ts) d body

/-- The final reduction uses the address points fixed before the joint draw. -/
private theorem bytecode_data (r : HostedClaim B) (d : B.Data)
    (tr : OracleTranscript (CrossingRegistration.jointWire p v.bytecode [r])) :
    let result := ((s.checked.bytecodeProtocol y claims [r] ()).eval d tr).2
    result.2 = d ∧ result.1.address.points = (s.checked.bytecode y claims).base.points := by
  let q := portProtocolSpec (.ofPlaced p.frame) (addressShape v.admitted) [r.shape]
  let body := (Generic.Transcript.split q (fun _ => OracleProtocolSpec.done) tr.2).1
  have run := CrossingRegistration.bytecode_read s.checked y claims [r] d tr
  refine ⟨(congrArg (fun result => result.2.2) run).trans ?_, ?_⟩
  · exact port_data (B := B) (.ofPlaced p.frame) (fun x => placedRows p.frame (p.bit x))
      (s.checked.addressPart y claims tr.1) (y.ports s.checked.records claims) r
      (fun _ => Memory.Bytecode.configuredInputClaim v.admitted v.bytecode
        (bytecodeOccupancy p.frame) (s.checked.bytecode y claims) tr.1) d body
  · exact congrArg (fun result => result.2.1.1.points) run

set_option maxHeartbeats 1000000 in
/-- Discharge preparation at the actual host return. The fixed part of the result keeps
the address and crossing equations needed at the preceding memory and cycle batches. -/
theorem bytecode_preparation_checked {c : PointerCertificateView v}
    (prepared : RecordPreparation v c (Integer.Bridge.readPlan v).length)
    (front : IntegerLayout p) (access : FrontAccess front) (d : B.Data)
    {wire : OracleProtocolSpec} [u : Choreo.HasUniformChallenges wire] :
    let g := Geometry.ofPlaced p.frame
    let view := committedTable v
    let r := integerRecord m y.after prepared
    let input := m.mInput y.after.output y.after.outcome
    let x := m.toJoinHost.cyclePoint y.after.output
    let added := s.checked.addedColumns y (fun _ => integerColumn m y.after prepared)
    let rest := fun out : s.checked.BytecodeResult [r] =>
      let pointer := integerTensors m y.after prepared (shapes := crossingShapes g) out.hosted
      let advice := front.front.endpoints.advice.map (front.physical.adviceClaim view)
      s.checked.finish y claims out.address (fun _ =>
        ⟨integerColumn m y.after prepared, pointer ++ advice⟩)
        out.ports.draws out.ports.point out.ports.fields access.opening
    let tail := s.checked.withBytecode y claims [r] rest
    let width := 17 + Memory.Bytecode.addedDraws v.bytecode (bytecodeOccupancy p.frame)
    let rows := BytecodeRows.front width :: (BytecodeRows.lateRows g ++
      BytecodeRows.hostRows (addressShape v.admitted) (r.shape :: crossingShapes g))
    let ns := (OpeningRows.window view view.grows).map Prod.snd
    let last := RowBlocks.nativeRow :: RowBlocks.batchRow ::
      (PublicRows.roundNodes .reduction v.admitted.logT (degree v.admitted) ++ ns)
    ∀ runs : tail.Follows wire, Checked (tail.run wire runs) d
      ((((input, prepared), d) ∈ recordPreparationOutputLanguage v c m.weights
          (m.toJoinHost.bitPoint y.after.output) x (Integer.Bridge.readPlan v).get ∧
        m.toJoinHost.advice y.after.output = Integer.multilinearAt x (v.adviceTable d) ∧
        CheckedPorts.BeforeCoefficients s.checked y claims d ∧
        PacketClaims.Added view added d x ∧
        ∃ out : s.checked.BytecodeResult [r],
          out.address.points = (s.checked.bytecode y claims).base.points ∧
          PacketClaims.Canonical view (s.checked.nativeInput y claims out.address) d ∧
          PacketClaims.Delta
            (s.checked.packet y claims out.ports.draws out.ports.point out.ports.fields)
            (placedRows p.frame (p.bit d))) ∧ AdviceOpening front access d)
      (fun _ _ => True) (PathBudget.atNode u.uniform (rows.map Prod.snd ++ last)) := by
  intro g view r input x added rest tail width rows ns last runs
  let moves := IntegerHost.finishMoves (tableWindows v.bytecode view (portGeometry p.frame))
    p.frame (registeredWindows v (Integer.Bridge.readPlan v) front.front.endpoints)
    access.opening.hasAuxiliary
  let _ : Choreo.HasUniformChallenges moves.spec := ⟨moves.uniform⟩
  have follows : ∀ out, (rest out).Follows moves.spec :=
    IntegerHost.integer_finish m s c front access y prepared claims
  have joint := RecordHost.record_bytecode_checked s.checked y claims r rfl
    (fun data h eq => record_terminal v c m.weights (m.toJoinHost.bitPoint y.after.output)
      x prepared.pointerDraws data h.windowPoint h rfl eq) d
  let keep := PacketClaims.Added view added d x ∧
    ∃ out : s.checked.BytecodeResult [r],
      out.address.points = (s.checked.bytecode y claims).base.points ∧
      PacketClaims.Canonical view (s.checked.nativeInput y claims out.address) d ∧
      PacketClaims.Delta
        (s.checked.packet y claims out.ports.draws out.ports.point out.ports.fields)
        (placedRows p.frame (p.bit d)) ∧
      ∀ claim ∈ integerColumn m y.after prepared, Reduce.Cycles.termsSum (view.traceRow d)
        (Reduce.Cycles.addedClaimTerms (s.checked.nativeInput y claims out.address)
          ![claim] ![1]) = claim.value
  have first := CrossingRegistration.carry_checked joint.2 (keep ∧ AdviceOpening front access d)
  let occupied := !(occupiedFamilies (portGeometry p.frame)).isEmpty
  refine Checked.weaken (checked_split_at_batch (b := moves.spec)
    (s.checked.bytecodeProtocol y claims [r] ())
    (PhaseMap.hosted .memoryBytecode (2 + occupied.toNat)) rest follows runs d
    (rows.map Prod.snd ++ last) last
    (fun w => PathBudget.atNode_prepend_binary moves.uniform w joint.1 last) first ?_)
    ?_ (fun _ _ h => h)
  · intro tr result _
    obtain ⟨same, points⟩ := bytecode_data m s y claims r d tr
    have data : result.2.2 = d := same
    rw [data]
    refine (final_reduction_checked m s y claims prepared front access result.2.1 d points
      (wire := moves.spec) (follows result.2.1)).weaken ?_ (fun _ _ h => h)
    rintro ⟨reports, canon, columns, delta, column, ao⟩
    exact ⟨reports, ⟨columns, result.2.1, points, canon, delta, column⟩, ao⟩
  · rintro ⟨⟨before, target⟩, ⟨columns, out, points, canon, delta, column⟩, ao⟩
    have point : pointOf (s.checked.nativeInput y claims out.address).r₃ = x := by
      funext j
      change (Vector.ofFn x)[j] = _
      simp
    exact ⟨⟨prepared_record_output m y.after prepared d _ point target column,
      advice_checked m s y claims d before, before, columns, out, points, canon, delta⟩, ao⟩

open private BadCycle.carry from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BadCycle
open Ledger
open PathBudget (atNode)

set_option maxHeartbeats 1200000 in
/-- The two memory batches preserve the data used in the pointer and parity identities.
Each batch consumes its own window before the address check. -/
theorem memory_batches_carry {q wire : OracleProtocolSpec} [uq : Choreo.HasUniformChallenges q]
    [u : Choreo.HasUniformChallenges wire] (d : B.Data) (pending : Prop)
    (next : MemoryClaims (geometry := portGeometry p.frame) v.bytecode
      (committedTable v) ((Crossings.fromRouter y.after).sources s.checked.records) → Batches B)
    (runs : ∀ cl, (next cl).Follows q)
    (h : (s.checked.withMemory y (fun cl _ => next cl)).Follows wire)
    (rs vs : List PublicRows.Row) (ns : List Ledger.Epoch1.Node)
    (rdraws : MemoryBudget.Draws (Memory.Read.configuredProtocolSpec
      (Epoch1.readPlan (portGeometry p.frame)).toPortPlan v.admitted.logKRam v.admitted.logT) rs)
    (vdraws : BinaryDraws (Memory.Value.valueEvaluationProtocolSpec v.admitted.logT
      (Memory.Read.writerCount (Epoch1.readPlan (portGeometry p.frame)).toPortPlan)) vs)
    (later : ∀ cl, Checked ((next cl).run q (runs cl)) d pending
      (fun _ _ => True) (atNode uq.uniform ns)) :
    Checked ((s.checked.withMemory y (fun cl _ => next cl)).run wire h) d pending
      (fun _ _ => True) (atNode u.uniform (rs.map Prod.snd ++ (vs.map Prod.snd ++ ns))) := by
  let g := portGeometry p.frame
  let plan := (Epoch1.readPlan g).toPortPlan
  let sources := (Crossings.fromRouter y.after).sources s.checked.records
  let reads := y.reads v.bytecode
  let target := slotTarget g y.fields
  let hooks := readHooks (geometry := g) v.bytecode sources
  let read := Memory.Read.Epoch1.readProtocol (readConfig v.bytecode) B s.checked.trace
    (Epoch1.readPlan g) hooks (reads.toInput, target)
  let view := valueView (geometry := g) v.bytecode (committedTable v) sources reads
  let value := fun r : Memory.Read.ConfiguredOutput (readConfig v.bytecode) plan =>
    Memory.Value.recordProtocol _ view (Memory.Read.ConfiguredOutput.native plan r)
  let claim := fun (r : Memory.Read.ConfiguredOutput (readConfig v.bytecode) plan)
      (z : Memory.Read.ReadOutput (readConfig v.bytecode) ×
        Memory.Value.ValueClaims (valueTables (geometry := g) v.bytecode (committedTable v) sources)) =>
    (⟨reads, target, slotTarget_present g y.fields, r, z.2⟩ :
      MemoryClaims (geometry := g) v.bytecode (committedTable v) sources)
  let rest := fun r => Batches.step (value r) (PhaseMap.hosted .memoryValue 2)
    (fun z => next (claim r z))
  let mid := FreeM.append (Memory.Value.valueEvaluationProtocolSpec v.admitted.logT
    (Memory.Read.writerCount plan)) fun _ => q
  have follows : ∀ r, (rest r).Follows mid := fun r =>
    ⟨q, rfl, fun z => runs (claim r z)⟩
  let um : Choreo.HasUniformChallenges mid := inferInstance
  refine checked_split_at_batch (b := mid) read (PhaseMap.hosted .memoryRead 3) rest follows h d
    _ (vs.map Prod.snd ++ ns) (fun w => (rdraws.prepend um.uniform w _).2)
    (BadCycle.carry read d pending (BinaryDraws.price rs)) ?_
  intro tr rd _
  have kept : rd.2.2 = d := BadCycle.read_data (readConfig v.bytecode) B s.checked.trace
    (Epoch1.readPlan g) hooks (reads.toInput, target) d tr
  refine checked_split_at_batch (b := q) (value rd.2.1) (PhaseMap.hosted .memoryValue 2)
    (fun z => next (claim rd.2.1 z)) (fun z => runs (claim rd.2.1 z))
    (follows rd.2.1) rd.2.2 _ ns (fun w => PathBudget.atNode_prepend_binary uq.uniform w vdraws ns)
    (BadCycle.carry (value rd.2.1) rd.2.2 pending (BinaryDraws.price vs)) ?_
  intro t vals _
  have same : vals.2.2 = d := (Memory.Value.record_evaluation_keeps_record _ _ view
    (Memory.Read.ConfiguredOutput.native plan rd.2.1) rd.2.2 t).2.2.1.trans kept
  rw [same]
  exact later _

/-- The shared vector is nonempty even if there are no column reads. Its single
row precedes the two memory batches on every path. -/
theorem preparation_price_split (c : PointerCertificateView v) (n : ℕ)
    {q : OracleProtocolSpec} (u : Choreo.UniformChallenges q)
    (w : Choreo.UniformChallenges (FreeM.append (sharedRecordProtocolSpec v c n) fun _ => q))
    (ns : List Ledger.Epoch1.Node) :
    atNode w (⟨.draw .pointerCertificate 0, .binary (v.logRecords + 3)⟩ :: ns) =
      Memory.Bytecode.HostComposition.errors (sharedRecordRbrError v c n) (atNode u ns) := by
  let row : Ledger.Epoch1.Node := ⟨.draw .pointerCertificate 0, .binary (v.logRecords + 3)⟩
  have draws : BinaryDraws (sharedRecordProtocolSpec v c n) [(pointerDrawCount v c + n, row)] :=
    .message fun _ => .vector (by unfold pointerDrawCount; omega) .done
  let t : Choreo.UniformChallenges (sharedRecordProtocolSpec v c n) :=
    .message _ fun _ => .challenge _ .done
  have cost := (PathBudget.binary_price_append t draws ns).symm.trans (record_preparation_price c n t ns)
  exact (PathBudget.atNode_prepend_binary u w draws ns).trans
    (congrArg (fun e => Memory.Bytecode.HostComposition.errors e (atNode u ns)) cost)

set_option maxHeartbeats 1600000 in
/-- At the returned cycle point, the suffix checks the pointer certificate and the
multilinear parity equation together. The schedule of the suffix can be transported
independently of the actual cycle messages. -/
theorem memory_suffix_checked (c : PointerCertificateView v)
    (front : IntegerLayout p) (access : FrontAccess front) (d : B.Data)
    (rs vs : List PublicRows.Row)
    (rdraws : MemoryBudget.Draws (Memory.Read.configuredProtocolSpec
      (Epoch1.readPlan (portGeometry p.frame)).toPortPlan v.admitted.logKRam v.admitted.logT) rs)
    (vdraws : BinaryDraws (Memory.Value.valueEvaluationProtocolSpec v.admitted.logT
      (Memory.Read.writerCount (Epoch1.readPlan (portGeometry p.frame)).toPortPlan)) vs)
    {wire : OracleProtocolSpec} [u : Choreo.HasUniformChallenges wire]
    (runs : (withInteger m s c front access y).Follows wire) :
    let g := Geometry.ofPlaced p.frame
    let view := committedTable v
    let width := 17 + Memory.Bytecode.addedDraws v.bytecode (bytecodeOccupancy p.frame)
    let rows := BytecodeRows.front width :: (BytecodeRows.lateRows g ++
      BytecodeRows.hostRows (addressShape v.admitted) (recordShape v c :: crossingShapes g))
    let ns := (OpeningRows.window view view.grows).map Prod.snd
    let last := RowBlocks.nativeRow :: RowBlocks.batchRow ::
      (PublicRows.roundNodes .reduction v.admitted.logT (degree v.admitted) ++ ns)
    Checked ((withInteger m s c front access y).run wire runs) d
      (m.residualsAt c y.after.output d ∧ AdviceOpening front access d) (fun _ _ => True)
      (atNode u.uniform (⟨.draw .pointerCertificate 0, .binary (v.logRecords + 3)⟩ ::
        (rs.map Prod.snd ++ (vs.map Prod.snd ++ (rows.map Prod.snd ++ last))))) := by
  intro g view width rows ns last
  let reads := Integer.Bridge.readPlan v
  let x := m.toJoinHost.cyclePoint y.after.output
  let input := m.mInput y.after.output y.after.outcome
  let plan := (Epoch1.readPlan (portGeometry p.frame)).toPortPlan
  let finish := IntegerHost.finishMoves (tableWindows v.bytecode view (portGeometry p.frame))
    p.frame (registeredWindows v reads front.front.endpoints) access.opening.hasAuxiliary
  let joint := (Moves.batch (OracleProtocolSpec.challenge s.checked.AddressCoefficients
    (FreeM.append (portProtocolSpec g (addressShape v.admitted) [recordShape v c])
      fun _ => OracleProtocolSpec.done))).followedBy finish
  let mem := (Moves.batch (Memory.Read.configuredProtocolSpec plan v.admitted.logKRam
    v.admitted.logT)).followedBy ((Moves.batch (Memory.Value.valueEvaluationProtocolSpec
      v.admitted.logT (Memory.Read.writerCount plan))).followedBy joint)
  let _ : Choreo.HasUniformChallenges joint.spec := ⟨joint.uniform⟩
  let _ : Choreo.HasUniformChallenges mem.spec := ⟨mem.uniform⟩
  let next := fun (prep : RecordPreparation v c reads.length)
      (cl : MemoryClaims (geometry := portGeometry p.frame) v.bytecode view
        ((Crossings.fromRouter y.after).sources s.checked.records)) =>
    s.checked.withBytecode y cl [integerRecord m y.after prep] fun out =>
      let pointer := integerTensors m y.after prep (shapes := crossingShapes g) out.hosted
      let advice := front.front.endpoints.advice.map (front.physical.adviceClaim view)
      s.checked.finish y cl out.address (fun _ => ⟨integerColumn m y.after prep, pointer ++ advice⟩)
        out.ports.draws out.ports.point out.ports.fields access.opening
  have follows : ∀ prep cl, (next prep cl).Follows joint.spec := fun prep cl =>
    ⟨finish.spec, rfl, IntegerHost.integer_finish m s c front access y prep cl⟩
  let rest := fun z : RecordPreparationInput v.sourceCount reads.length ×
      RecordPreparation v c reads.length =>
    s.checked.withMemory y (fun cl _ => next z.2 cl)
  have runsMem : ∀ z, (rest z).Follows mem.spec := by
    intro z
    exact Batches.follows_step rfl fun _ => Batches.follows_step rfl fun _ => follows z.2 _
  let later := rs.map Prod.snd ++ (vs.map Prod.snd ++ (rows.map Prod.snd ++ last))
  refine checked_split_at_batch (b := mem.spec) (prepareSharedRecords v c x reads.length input)
    (recordPhaseId v c reads.length) rest runsMem runs d _ later
    (fun w => preparation_price_split c reads.length mem.uniform w later)
    (CrossingRegistration.carry_checked (sampled_identities_checked m s c y.after d)
      (AdviceOpening front access d)) ?_
  rintro ⟨contribution, draws, ⟨⟩⟩ result _
  let prep := result.2.1.2
  refine memory_batches_carry m s y (q := joint.spec) d _ (next prep) (follows prep)
    (runsMem result.2.1) rs vs (rows.map Prod.snd ++ last) rdraws vdraws ?_
  intro cl
  exact (bytecode_preparation_checked m s y cl prep front access d (wire := joint.spec)
    (follows prep cl)).weaken (fun h => ⟨⟨h.1.1, h.1.2.1⟩, h.2⟩) (fun _ _ h => h)

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction
