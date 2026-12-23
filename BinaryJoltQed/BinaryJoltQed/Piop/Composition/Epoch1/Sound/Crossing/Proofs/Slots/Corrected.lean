import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PaddedCycles
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Correction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Cycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ChosenKeys
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching

/-!
# A corrected cycle member for the load-only key check

For each input statement and datum the correction coefficient is fixed
before the link draw. Subtracting the corresponding protected word from
the memory source preserves its five-factor form. The other four routers
and the provider sources do not read the changed RAM cell.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingObligations

open Interactive Interaction Protocol Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles (TableView)
open EvalContext (mleAt slice)
open Configured.LinkProof (adjust wordCoefficient unchanged_term)
open private Configured.LinkProof.product_initial Configured.LinkProof.adjusted_term from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Correction
open private Configured.LinkProof.core_eval_eq from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Sparse.Cycles
open private extend_eq extend_constant from BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues
open private Native.joined_part Native.scalar_only Native.store_cell Native.load_cell from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.ProviderAgreement

variable {a : Admitted} {o : ConfiguredOracles a}
    {view : TableView a o.bundle} {p : Placement view} (plan : Native o p)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-- The corrected source is a linear combination of the two cycle tables. -/
private theorem corrected_mle (x : Fin a.logT → F128)
    (u b : Fin (2 ^ a.logT) → F128) (w c : F128) :
    mleAt x (fun i => u i - w * (c * b i)) = mleAt x u - w * (c * mleAt x b) := by
  simp only [mleAt, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
  apply congrArg (fun r => mleAt x u - r)
  exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- The changed member depends only on the slot statement. At every cycle
point its terminal uses exactly the corrected RAM opening. -/
private theorem corrected_routers (scale : plan.Statement → o.bundle.Data → F128) :
    ∃ members : plan.Statement → Fin 5 → CycleMember a o.bundle,
      ∀ (s : plan.Statement) (x : Fin a.logT → F128) (d : o.bundle.Data) (i : Fin 5),
        let u := plan.input s
        let z := scale s d * tableAt a (Memory.Read.protectedResidual (readConfig plan.program)
          (plan.trace d)) (slice u.slotPoint 0 6) x
        Protocol.eq u.outerCyclePoint x * Configured.routerTerm plan.program.configuration.zicclsm
          u.slotPoint (adjust (plan.opening u x d).cells z) i =
          ((members s i).poly (FixedCycleCoordinates.initial a) d).eval x := by
  let wide := plan.program.configuration.zicclsm
  let changed (s : plan.Statement) (d : o.bundle.Data) :=
    let u := plan.input s
    let f := plan.factors u 2 d
    let b := cycleFactor a (Memory.Read.protectedResidual (readConfig plan.program) (plan.trace d))
      (slice u.slotPoint 0 6)
    fun i : Fin 5 => if i = 1 then
      fun j => f 1 j - wordCoefficient wide u.slotPoint * (scale s d * b j)
    else f i
  let memory (s : plan.Statement) : CycleMember a o.bundle :=
    { poly := fun fixed d => Router.Cycles.cycleProduct fixed (changed s d)
      degreeOf_le := fun fixed d => cycleProduct_degreeOf_le fixed (changed s d)
      partialEvalFirst_poly := fun fixed d => partialEvalFirst_cycleProduct fixed (changed s d) }
  refine ⟨fun s i => if i = 2 then memory s else plan.member (plan.input s) i, ?_⟩
  intro s x d i u z
  have original (k : Fin 5) :
      Protocol.eq u.outerCyclePoint x * Configured.routerTerm wide u.slotPoint
        (plan.opening u x d).cells k =
        (Router.Cycles.cycleProduct (FixedCycleCoordinates.initial a)
          (plan.factors u k d)).eval x :=
    (plan.router_product u x d k).symm.trans
      (Configured.LinkProof.product_initial x (plan.factors u k d)).symm
  dsimp only
  by_cases h : i = 2
  case neg =>
    rw [ite_eq_right h, unchanged_term _ _ _ _ i h]
    exact original i
  subst i
  rw [ite_eq_left rfl]
  let m := changed s d
  let f := plan.factors u 2 d
  let v := (plan.opening u x d).cells
  have diff : mleAt x (m 1) = mleAt x (f 1) - wordCoefficient wide u.slotPoint * z := by
    simp only [m, changed, ite_true, f, z, tableAt, u]
    apply corrected_mle (a := a)
  have eq : mleAt x (f 0) = Protocol.eq u.outerCyclePoint x := extend_eq _ _
  have pos : mleAt x (f 2) = v.base.pos0 := rfl
  have access : mleAt x (f 3) = v.base.accessKind := rfl
  have one : mleAt x (f 4) = 1 := extend_constant _ _
  have same (j : Fin 5) (hj : j ≠ 1) : m j = f j := by
    simp only [m, changed, hj, ite_false, f, u]
  change Protocol.eq u.outerCyclePoint x * Configured.routerTerm wide u.slotPoint
    (adjust v z) 2 = (Router.Cycles.cycleProduct (FixedCycleCoordinates.initial a) m).eval x
  rw [Configured.LinkProof.adjusted_term, mul_sub, original 2,
    Configured.LinkProof.product_initial, Configured.LinkProof.product_initial, diff,
    same 0 (by decide), same 2 (by decide), same 3 (by decide), same 4 (by decide),
    eq, pos, access, one]
  ring

/-- A crossing provider reads the destination and increment coordinates.
For both possible registration orders these are unchanged by the correction. -/
private theorem corrected_scalar {B : OracleBundle} {n : ℕ}
    (lo st : Option (Join.CrossingGather B)) (data : B.Data)
    (b : Fin 6 → F128) (x : Fin n → F128)
    (v : CycleValues false (lo.map (·.table.logRecords)).isSome
      (st.map (·.table.logRecords)).isSome) (z : F128) :
    (Join.crossingProvider (logT := n) lo st).SourcesAgree data b x v.expanded →
    (Join.crossingProvider (logT := n) lo st).SourcesAgree data b x (adjust v z).expanded := by
  intro old term
  refine Eq.trans ?_ (old term)
  have read (i : ℕ) :
      (((lo.toList.map fun _ => true) ++ st.toList.map fun _ => false)[i]?).elim 0
        (Join.crossingSource (adjust v z).expanded) =
      (((lo.toList.map fun _ => true) ++ st.toList.map fun _ => false)[i]?).elim 0
        (Join.crossingSource v.expanded) := by
    have store : Join.crossingSource (adjust v z).expanded false =
        Join.crossingSource v.expanded false :=
      (Native.store_cell (adjust v z)).trans (Native.store_cell v).symm
    -- Past the list end both sides are `0`. Plain `rfl` first compares the two
    -- source functions, which fails only after unfolding them.
    have none_elim {f g : Bool → F128} : Option.elim none 0 f = Option.elim none 0 g :=
      (Option.elim_none 0 f).trans (Option.elim_none 0 g).symm
    cases lo with
    | none =>
      cases st with
      | none => exact none_elim
      | some c =>
        cases i with
        | zero => exact store
        | succ => exact none_elim
    | some c =>
      have load : Join.crossingSource (adjust v z).expanded true =
          Join.crossingSource v.expanded true :=
        (Native.load_cell (adjust v z) rfl).trans (Native.load_cell v rfl).symm
      cases i with
      | zero => exact load
      | succ j =>
        cases st with
        | none => exact none_elim
        | some c =>
          cases j with
          | zero => exact store
          | succ => exact none_elim
  exact read term.val

/-- The joined split is fixed before any cycle draw. Its scalar provider
continues to read the same columns at every reported point. -/
private theorem corrected_sources (sources : plan.host.SourcesAgree)
    (l : LinkedStatement plan.Statement plan.host.phase) (x : Fin a.logT → F128)
    (d : o.bundle.Data) (z : F128) :
    ∀ pair ∈ plan.host.joined l.statement, pair.1.SourcesAgree d pair.2.bitPoint x
      (adjust (plan.opening (plan.input l.statement) x d).cells z).expanded := by
  intro pair mem
  let v := plan.opening (plan.input l.statement) x d
  have old : pair.1.SourcesAgree d pair.2.bitPoint x v.cells.expanded :=
    sources l x v d rfl pair mem
  have provider := (Native.joined_part (domain := ⟨a.logT⟩) (exit := plan.host.exit)
    plan.registered l.statement pair mem).1
  have scalar := Native.scalar_only plan.load plan.store pair.1 provider
  rw [scalar] at old ⊢
  exact corrected_scalar plan.load plan.store d pair.2.bitPoint x v.cells z old

open PFunctor in
/-- On a fixed transcript both configurations check the same messages.
Only the prover's summands and the output predicate differ. -/
private theorem corrected_eval {S : Type} {phase : Option LinkPhase}
    (batch : NativeConfiguration a o S phase)
    (other : LinkedStatement S phase → Fin batch.batch.count → CycleMember a o.bundle)
    (claims : Set (batch.batch.Out × o.bundle.Data))
    (s : S) (d : o.bundle.Data) (tr : OracleTranscript
      (configuredProtocolSpec a.logT phase batch.batch.count batch.batch.Opening)) :
    let changed : NativeConfiguration a o S phase :=
      {batch with batch := {batch.batch with member := other, outputClaims := claims}}
    (configuredProtocol a phase changed none s).eval d tr =
      (configuredProtocol a phase batch none s).eval d tr := by
  cases phase with
  | none =>
    exact Configured.LinkProof.core_eval_eq batch.batch.toMemberBatch
      (batch.batch.firstRouter a none) other claims batch.batch.openingAt s d tr
  | some phase =>
    rw [← Generic.Transcript.append_split (linkPhaseSpec phase) (fun _ =>
      configuredCoreSpec a.logT batch.batch.count batch.batch.Opening) tr]
    generalize Generic.Transcript.split _ _ tr = parts
    rcases parts with ⟨⟨draws, targets, ⟨⟩⟩, rest⟩
    have run := Configured.LinkProof.core_eval_eq batch.batch.toMemberBatch
      (batch.batch.firstRouter a none) other claims batch.batch.openingAt
      (LinkedInput.mk s draws targets) d rest
    dsimp only [configuredProtocol]
    conv_lhs => erw [Choreo.eval_bind]
    conv_rhs => erw [Choreo.eval_bind]
    dsimp only [linkPhase, Choreo.eval, Choreo.withInputOracles]
    exact run

open Integer.Bridge.AdapterProofs
open private forall_append from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Adapter
open private CycleSource.members_iff from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching

-- Kernel checking dominates: the witness and `full` are stated on `alt`, the goal on
-- `plan.host`, and their batch sizes and openings agree only after unfolding both.
set_option maxHeartbeats 250000 in
/-- Attach the original keys to corrected routers. The part of the input
that precedes the key draw includes the joined claim exactly when the
registry has a provider. Neither choice alters the public terminal. -/
private theorem corrected_batch
    (members : plan.Statement → Fin 5 → CycleMember a o.bundle)
    (cells : plan.Statement → (Fin a.logT → F128) → o.bundle.Data → plan.Cells)
    (terminal : ∀ (s : plan.Statement) (x : Fin a.logT → F128) (d : o.bundle.Data) (i : Fin 5),
      Protocol.eq (plan.input s).outerCyclePoint x * Configured.routerTerm
        plan.program.configuration.zicclsm (plan.input s).slotPoint (cells s x d).cells i =
        ((members s i).poly (FixedCycleCoordinates.initial a) d).eval x)
    (sources : plan.host.registered.joins = true →
      ∀ (l : LinkedStatement plan.Statement plan.host.phase) x d,
        ∀ pair ∈ plan.host.joined l.statement, pair.1.SourcesAgree d pair.2.bitPoint x
          (cells l.statement x d).cells.expanded) :
    let k := keyBatch plan.host plan.source.links
    let claims : Set (k.batch.Out × o.bundle.Data) := {q |
      let out := k.joinOutput q.1
      out.nativeOpening = cells out.linked.statement out.point q.2 ∧
      out.portOpening = plan.host.ports.openingAt out.linked out.point q.2 ∧
      (plan.host.registered.joins = true → ∀ j : Fin plan.host.registered.outputCount,
        out.values j = (plan.registered.honestOutputs q.2 (plan.host.bitPoint out)
          (plan.host.cyclePoint out)).getD j 0) ∧
      k.crossing q.1 = plan.source.links.openingAt out.linked out.point q.2}
    ∃ (other : LinkedStatement plan.Statement plan.host.phase →
        Fin k.batch.count → CycleMember a o.bundle)
      (fixed : plan.Statement → o.bundle.Data → Prop),
      let batch := {k.batch with member := other, outputClaims := claims}
      batch.toMemberBatch.TerminalAgrees ∧
      ∀ (l : LinkedStatement plan.Statement plan.host.phase) (d : o.bundle.Data),
        plan.source.pending (plan.input l.statement).slotPoint l.links d →
        ((l, d) ∈ batch.inputLanguage ↔ fixed l.statement d ∧
          plan.source.KeyMatching l.statement d l.links.draws) := by
  let routers := {plan.routers with
    member := fun l => members l.statement
    openingAt := fun l => cells l.statement
    outputClaims := {q | q.1.2.2 = cells q.1.1.statement q.1.2.1 q.2}}
  let alt : JoinHost a o := {plan.host with
    native := {plan.configurationAt with batch := routers}
    sharedInput := fun _ => rfl
    nativeWire := rfl}
  let src : CycleSource alt p :=
    ⟨plan.source.contract, plan.program, plan.configuration, plan.families, plan.layout⟩
  have native : alt.native.batch.toMemberBatch.TerminalAgrees := by
    intro l x opening d valid
    change opening = cells l.statement x d at valid
    subst opening
    exact terminal l.statement x d
  have pair := src.portPair_terminal native
  let prior := fun (s : plan.Statement) (d : o.bundle.Data) =>
    ∀ i : Fin 5, (((plan.input s).folds i, FixedCycleCoordinates.initial a), d) ∈
      (members s i).toSummand.language ![0, 1] a.logT
  have port (l : LinkedStatement plan.Statement plan.host.phase) (d : o.bundle.Data) :
      (l, d) ∈ alt.portPair.inputLanguage ↔ prior l.statement d := by
    let P (z : F128) (m : CycleMember a o.bundle) :=
      ((z, FixedCycleCoordinates.initial a), d) ∈ m.toSummand.language ![0, 1] a.logT
    refine (forall_append P (routers.claim l) (alt.portLinks.claim l)
      (routers.member l) (alt.portLinks.member l)).trans ?_
    exact ⟨fun h => h.1, fun h => ⟨h, fun i => Fin.elim0 i⟩⟩
  have extend (b : NativeBatch a o plan.Statement plan.host.phase)
      (l : LinkedStatement plan.Statement plan.host.phase) (d : o.bundle.Data)
      (pending : plan.source.pending (plan.input l.statement).slotPoint l.links d) :
      (l, d) ∈ (attachKeyLinks b plan.source.links).inputLanguage ↔
        (l, d) ∈ b.inputLanguage ∧ plan.source.KeyMatching l.statement d l.links.draws := by
    let P (z : F128) (m : CycleMember a o.bundle) :=
      ((z, FixedCycleCoordinates.initial a), d) ∈ m.toSummand.language ![0, 1] a.logT
    exact (forall_append P (b.claim l) (plan.source.links.claim l)
      (b.member l) (plan.source.links.member l)).trans
        (and_congr Iff.rfl (CycleSource.members_iff plan.source l d pending))
  by_cases joins : plan.host.registered.joins = true
  · have agree : alt.SourcesAgree := by
      intro l x opening d valid
      change opening = cells l.statement x d at valid
      subst opening
      exact sources joins l x d
    have full := attachKeys_terminal alt.gatherBatch plan.source.links
      (alt.gatherBatch_terminalAgrees src.contract pair agree)
    rw [keyBatch, ite_eq_left joins]
    intro k claims
    refine ⟨(attachKeyLinks alt.gatherBatch plan.source.links).member,
      fun s d => prior s d ∧ Join.claimValue (plan.host.joined s) =
        Hosted.cubeSum (Join.joinSummand a.logT (plan.host.joined s) d), ?_⟩
    intro batch
    constructor
    · intro l x opening d valid
      obtain ⟨n, portEq, joint, links⟩ := valid
      exact full l x opening d ⟨⟨⟨n, portEq, n, portEq⟩, joint joins⟩, links⟩
    · intro l d pending
      exact (extend alt.gatherBatch l d pending).trans (and_congr
        ((alt.gatherBatch_inputLanguage_iff l d).trans (and_congr (port l d) Iff.rfl)) Iff.rfl)
  · have base : alt.portBatch.toMemberBatch.TerminalAgrees := by
      intro l x opening d valid
      obtain ⟨_, _, n, ports⟩ := valid
      exact pair l x opening d ⟨n, ports⟩
    have full := attachKeys_terminal alt.portBatch plan.source.links base
    rw [keyBatch, ite_eq_right joins]
    intro k claims
    refine ⟨(attachKeyLinks alt.portBatch plan.source.links).member, prior, ?_⟩
    intro batch
    constructor
    · intro l x opening d valid
      obtain ⟨n, portEq, _, links⟩ := valid
      exact full l x opening d ⟨⟨n, portEq, n, portEq⟩, links⟩
    · intro l d pending
      exact (extend alt.portBatch l d pending).trans (and_congr
        ((alt.portBatch_inputLanguage_iff l d).trans (port l d)) Iff.rfl)

open scoped ENNReal
open PFunctor FreeM Ledger Ledger.Epoch1
open CrossingRegistration
open CrossingWeight (Separate Combined after_checked after_facts after_error)
open Router.Slots (Checked)
open Memory.Bytecode.HostComposition (errors)
open private Native.sound_of_matching from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhaseSoundness
open private Native.core_at_draw from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoreMatching
open private CycleSource.input_of_targets from BinaryJoltQed.Piop.Composition.Proofs.Reduction.Input
open private CrossingRegistration.checked_contract from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private Integer.Bridge.JoinHost.runWith_sound from
  BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
open private key_fields opening_iff from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchResult

/-- A revised family of summands can be used on the original wire if the
terminal matches those summands on the revised output relation. -/
private theorem corrected_transfer {S : Type} {phase : Option LinkPhase}
    (old : NativeConfiguration a o S phase)
    (other : LinkedStatement S phase → Fin old.batch.count → CycleMember a o.bundle)
    (claims : Set (old.batch.Out × o.bundle.Data)) (loss : ℝ≥0∞) :
    let alt : NativeConfiguration a o S phase :=
      {old with batch := {old.batch with member := other, outputClaims := claims}}
    (alt.batch.withHosted a none).TerminalAgrees → old.OutputContract →
    LinkPhaseSound loss phase alt none →
    (Choreo.oracleVerifier (configuredProtocol a phase old none)).rbrSoundness
      (configuredInputLanguage phase alt none) (configuredOutputLanguage alt none)
      (configuredRoundError a.logT loss phase old.batch.count old.batch.Opening) := by
  intro alt terminal contract link
  have sound := configured_round_by_round_sound a o S phase alt none loss terminal contract link
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨s,d⟩ bad => ?_
  refine (HostProofs.soundnessTree sound (x := (s,d)) bad).weaken id ?_
  intro tr accepted
  erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
  have eq : (configuredProtocol a phase alt none s).eval d tr =
      (configuredProtocol a phase old none s).eval d tr :=
    corrected_eval old other claims s d tr
  erw [eq]
  exact accepted

/-- The corrected router and join identities are fixed before the link draw.
Only the key matching test contributes a link error. -/
private theorem corrected_run
    (other : LinkedStatement plan.Statement plan.host.phase →
      Fin plan.source.checkedBatch.batch.count → CycleMember a o.bundle)
    (claims : Set (plan.source.checkedBatch.batch.Out × o.bundle.Data))
    (fixed : plan.Statement → o.bundle.Data → Prop)
    (stmt : plan.Statement) (d : o.bundle.Data) :
    let old : NativeConfiguration a o plan.Statement plan.host.phase :=
      plan.source.checkedBatch.toNativeConfiguration
    let revised : NativeBatch a o plan.Statement plan.host.phase :=
      ⟨⟨⟨old.batch.count, other, old.batch.claim, old.batch.Opening, old.batch.openingAt,
          old.batch.Out, old.batch.output, claims⟩, old.batch.terminal⟩,
        old.batch.routers_le, old.batch.outputSlotPoint, old.batch.outputCyclePoint,
        old.batch.outputLinks⟩
    let alt : NativeConfiguration a o plan.Statement plan.host.phase :=
      ⟨old.view, revised, old.linkClaimsAt, old.pendingLinks, old.familyHolds⟩
    let loss := nodeError (phaseLoss plan.cycleProjection.linkGroups)
    alt.batch.toMemberBatch.TerminalAgrees →
    (∀ (l : LinkedStatement plan.Statement plan.host.phase) (data : o.bundle.Data),
      plan.source.pending (plan.input l.statement).slotPoint l.links data →
      ((l, data) ∈ alt.batch.inputLanguage ↔ fixed l.statement data ∧
        plan.source.KeyMatching l.statement data l.links.draws)) →
    Checked (plan.host.runWith plan.source.checkedBatch stmt) d
      (∀ draws, plan.source.KeyMatching stmt d draws)
      (fun r data => (r, data) ∈ configuredOutputLanguage alt none)
      (plan.host.runRoundError loss plan.source.checkedBatch) := by
  intro old revised alt loss terminal matchesAt
  have project (l : LinkedStatement plan.Statement plan.host.phase) (data : o.bundle.Data)
      (core : (l, data) ∈ configuredCoreInputLanguage alt none) :
      fixed l.statement data ∧ plan.source.KeyMatching l.statement data l.links.draws :=
    (matchesAt l data core.2).mp core.1
  have link : LinkPhaseSound loss plan.host.phase alt none := by
    refine Native.sound_of_matching (S := plan.Statement) alt fixed plan.source.KeyMatching
      loss project ?_ (plan.key_matching_bound plan.cycle_dimensions)
    intro s data prior allDraws
    refine CycleSource.input_of_targets plan.source s data alt plan.source.targetCount rfl
      ⟨fun f _ => plan.valid data f, plan.source.keySums_of_matching s data allDraws⟩ ?_
    intro l same targets
    subst s
    exact ⟨(matchesAt l data targets).mpr ⟨prior, allDraws l.links.draws⟩, targets⟩
  have sound := Integer.Bridge.JoinHost.runWith_sound plan.host plan.source.checkedBatch loss
    (corrected_transfer old other claims loss terminal
      (CrossingRegistration.checked_contract plan.source) link)
  refine Checked.of_sound sound ?_ (fun _ h => h)
  intro input draws
  obtain ⟨l, same, drawn, core⟩ := Native.core_at_draw alt stmt d input draws
  rw [← same, ← drawn]
  exact (project l d core).2

-- Unifying the output claims of `corrected_run` with `keep` and the pending links
-- unfolds the key batch.
set_option maxHeartbeats 700000 in
/-- Before the crossing draw each key weight must be individually correct.
After it the same corrected opening travels with the combined equations. -/
private theorem corrected_cycle
    (members : plan.Statement → Fin 5 → CycleMember a o.bundle)
    (cells : plan.Statement → (Fin a.logT → F128) → o.bundle.Data → plan.Cells)
    (terminal : ∀ (s : plan.Statement) (x : Fin a.logT → F128) (d : o.bundle.Data) (i : Fin 5),
      Protocol.eq (plan.input s).outerCyclePoint x * Configured.routerTerm
        plan.program.configuration.zicclsm (plan.input s).slotPoint (cells s x d).cells i =
        ((members s i).poly (FixedCycleCoordinates.initial a) d).eval x)
    (sources : plan.host.registered.joins = true →
      ∀ (l : LinkedStatement plan.Statement plan.host.phase) x d,
        ∀ pair ∈ plan.host.joined l.statement, pair.1.SourcesAgree d pair.2.bitPoint x
          (cells l.statement x d).cells.expanded)
    (stmt : plan.Statement) (d : o.bundle.Data) :
    let k := keyBatch plan.host plan.source.links
    let keep := fun (r : k.batch.Out) (data : o.bundle.Data) =>
      let out := k.joinOutput r
      out.nativeOpening = cells out.linked.statement out.point data ∧
      out.portOpening = plan.host.ports.openingAt out.linked out.point data ∧
      (k.crossing r).cells = (plan.source.links.openingAt out.linked out.point data).cells ∧
      plan.source.pending (plan.input out.linked.statement).slotPoint out.linked.links data ∧
      Route plan.source data ∧ LiveRanks plan.source data
    let loss := nodeError (phaseLoss plan.cycleProjection.linkGroups)
    Checked (plan.source.run stmt) d (∀ draws, plan.source.KeyMatching stmt d draws)
      (fun y data => keep y.result data ∧ Combined plan.source y.result data y.after.betas)
      (cycleWeightError plan.source loss) := by
  intro k keep loss
  let claims : Set (k.batch.Out × o.bundle.Data) := {q |
    let out := k.joinOutput q.1
    out.nativeOpening = cells out.linked.statement out.point q.2 ∧
    out.portOpening = plan.host.ports.openingAt out.linked out.point q.2 ∧
    (plan.host.registered.joins = true → ∀ j : Fin plan.host.registered.outputCount,
      out.values j = (plan.registered.honestOutputs q.2 (plan.host.bitPoint out)
        (plan.host.cyclePoint out)).getD j 0) ∧
    k.crossing q.1 = plan.source.links.openingAt out.linked out.point q.2}
  obtain ⟨other, fixed, terms, matchesAt⟩ := corrected_batch plan members cells terminal sources
  have batch := corrected_run plan other claims fixed stmt d terms matchesAt
  unfold CycleSource.run
  refine Checked.bind_evaluated
    (q := FreeM.append plan.host.afterBatchSpec fun _ => OracleProtocolSpec.done)
    (cost := errors (q := OracleProtocolSpec.done) (after_error plan.host) (fun _ => 0)) batch ?_
  intro tr _
  let result := ((plan.host.runWith plan.source.checkedBatch stmt).eval d tr).2
  let r := k.batch.nativeOut a none result.1
  let out := k.joinOutput r
  refine Checked.weaken (state := keep r result.2 ∧ Separate plan.source r result.2)
    (post := fun y data => keep y.result data ∧ Combined plan.source y.result data y.after.betas)
    ?_ ?_ (fun _ _ h => h)
  · refine Checked.bind_evaluated (q := OracleProtocolSpec.done)
      (cost := fun _ => 0) (after_checked plan.source r result.2 (keep r result.2)) ?_
    intro u passed
    let post := ((plan.host.afterBatch out).eval result.2 u).2
    obtain ⟨same, datum, coverage, ram⟩ := after_facts out result.2 u passed
    refine ⟨.done fun hn accepted => hn ?_⟩
    have valid : keep r post.2 ∧ Combined plan.source r post.2 post.1.betas := accepted.2
    have preserved : post.2 = result.2 := datum
    rw [preserved] at valid
    exact ⟨valid.1, valid.2, same, preserved, coverage, ram⟩
  · rintro ⟨⟨native, ports, shared, pending, route, ranks⟩, separate⟩
    obtain ⟨weights, suffix⟩ :=
      (CrossingWeight.live_separate_iff plan.source r result.2 route ranks).mp separate
    have joined := (CrossingWeight.joined_values_iff out result.2).mpr
      ⟨fun _ => by
        change (List.ofFn out.values).take 0 =
          (plan.registered.honestOutputs result.2 (plan.host.bitPoint out)
            (plan.host.cyclePoint out)).take 0
        simp only [List.take_zero], suffix⟩
    refine ⟨⟨native, ports, joined, (opening_iff _ _).mpr ⟨shared, weights⟩⟩, ?_⟩
    obtain ⟨_, l, x, opening, _, built, _⟩ := plan.source.runWith_shape stmt d tr
    have actual : r = k.batch.output l x opening := built
    have points : k.batch.outputSlotPoint r = (plan.input out.linked.statement).slotPoint ∧
        k.batch.outputLinks r = out.linked.links := by
      unfold out
      rw [actual]
      obtain ⟨_, _, slot, _, links, _⟩ := key_fields (host := plan.host) plan.source.links
        l x result.2 opening
      exact ⟨slot, links⟩
    exact (congrArg₂ (fun s l => plan.source.pending s l result.2) points.1 points.2).mpr pending

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingObligations
