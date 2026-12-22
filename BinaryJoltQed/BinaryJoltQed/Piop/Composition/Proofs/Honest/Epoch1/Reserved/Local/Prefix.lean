import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.AlignedSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Arithmetic
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Reserved.Front

/-!
# The honest reserved prefix

The commitment fixes the input of the selected reader. At each wire alignment the
supported return and verdict are unchanged. The continuation receives the split,
the auxiliary data and the actual supported report of the joint batch.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness

open Interactive Interaction OracleComp Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance CapacityPolicy)
open Commitment (Bundle)
open CrossingRegistration CrossingRegistration.IntegerHost
open Integer Integer.Bridge
open Integer.Records (SparseOutput SparseShape SparsePlan SparseChecksHold sparseDraw sparseDrawProtocolSpec)
open UnreservedVerifier (Route)
open private WireShape.cast_support from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.AlignedSupport
open private PublicVerifier.Branch PublicVerifier.Branch.scripts PublicVerifier.branch_on from
  BinaryJoltQed.Piop.Composition.Defs.Epoch1.PublicVerifier
open private CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

section Support

variable {B C : OracleBundle} {X : Type} {r t u : OracleProtocolSpec}

/-- Split a supported run and pass its exact return to the child. -/
private theorem pass_then (first : Script B C X r) (next : X → Script C .empty Unit t)
    (d : B.Data)
    (step : ∀ m ∈ support (first.jointRunAux () d true), m.2.2 = some m.2.1.1 ∧
      ∀ tail ∈ support ((next m.2.1.1.1).jointRunAux () m.2.1.1.2 true),
        tail.2.2 = some tail.2.1.1) :
    ∀ obs ∈ support ((first.bind next).jointRunAux () d true), obs.2.2 = some obs.2.1.1 := by
  intro obs h
  obtain ⟨mid, hm, last, hl, rfl⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
    (p₂ := fun _ => t) first (fun _ => next) () d true obs).mp h
  obtain ⟨passed, child⟩ := step mid hm
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [unit, passed, Option.isSome_some] at hl
  exact child last hl

/-- The public alignment only reindexes the first transcript. -/
private theorem align_then (eq : r = u) (first : Script B C X r)
    (next : X → Script C .empty Unit t) (d : B.Data)
    (step : ∀ m ∈ support (first.jointRunAux () d true), m.2.2 = some m.2.1.1 ∧
      ∀ tail ∈ support ((next m.2.1.1.1).jointRunAux () m.2.1.1.2 true),
        tail.2.2 = some tail.2.1.1) :
    ∀ obs ∈ support (((CoverageJoin.align eq first).bind next).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 := by
  subst u
  exact pass_then first next d step

/-- The rebound schedule can be checked on the actual coverage wire. -/
private theorem align_last (eq : r = u) (script : Script B .empty Unit r) (d : B.Data)
    (passes : ∀ obs ∈ support (script.jointRunAux () d true), obs.2.2 = some obs.2.1.1) :
    ∀ obs ∈ support ((CoverageJoin.align eq script).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 := by
  subst u
  exact passes

end Support

variable {B : OracleBundle} {front : CommittedFront} {queries : FrontOracles B front.stage}
    {plan : SparsePlan} (setup : FrontSetup front queries)
    (fit : setup.bridge.bytecode.configuration = setup.placed.frame.registration.configuration)
    (π : ℕ → ℕ) (ρ : Route) (seed : B.Data) (pinned : front.Pinned plan)

set_option maxHeartbeats 1600000 in
/-- The sparse draw preserves the input to the joint report. Only reports that
the prover actually returns need a proof of coverage and the suffix. -/
private theorem split_passes (earlier : front.stage.Stage) (split : front.stage.Split)
    (d : B.Data)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (jointWitness setup.placed d) row cycle = 0)
    (output : ((earlier, split), queries.extend d) ∈ front.stage.outputLanguage)
    (checks : ∀ op j, j < front.stage.plan.layout.counts op →
      SparseChecksHold op (front.stage.plan.recordsOf (front.stage.witness (queries.extend d).1) op j))
    (resume : ∀ draw : SparseOutput front.stage.Stage (front.stage.sparseShape split).drawCount,
      ∀ m ∈ support ((CoverageJoin.joint setup (Prologue.ofSparse queries split draw)).jointRunAux
        () d true),
      ∀ tail ∈ support ((ReboundCoverage.afterReport setup fit π ρ seed split draw
        m.2.1.1.1).jointRunAux () d true), tail.2.2 = some tail.2.1.1) :
    ∀ obs ∈ support ((SparseReport.afterSplit setup fit π ρ seed pinned (earlier, split)).jointRunAux
      () d true), obs.2.2 = some obs.2.1.1 := by
  let n := (front.stage.sparseShape split).drawCount
  have same := congrArg (fun shape : SparseShape => sparseDrawProtocolSpec shape.drawCount)
    (pinned_shape pinned split)
  refine align_then same (sparseDraw front.stage.Stage B n earlier)
    (SparseReport.afterDraw setup fit π ρ seed pinned split) d ?_
  intro m hm
  obtain ⟨ok, draws, returned⟩ :=
    sparsePrologue_passes front.stage.Stage B n earlier d (earlier, d) () rfl m hm
  have kept : m.2.1.1.2 = d := congrArg Prod.snd returned
  refine ⟨ok, ?_⟩
  rw [kept]
  let x := m.2.1.1.1
  have windows := congrArg (fun shapes => (CoverageJoin.outerMoves setup.bridge.logT shapes).spec)
    (prologue_windows pinned queries split x)
  refine align_then windows (CoverageJoin.joint setup (Prologue.ofSparse queries split x))
    (ReboundCoverage.afterReport setup fit π ρ seed split x) d ?_
  intro report hr
  obtain ⟨passed, kept'⟩ := arithmetic_passes setup earlier split x d lanes output checks report hr
  refine ⟨passed, ?_⟩
  rw [kept']
  exact resume x report hr

section Reader

variable {u : FrontPacking} {v : u.ReaderValid} {a : u.Arithmetic}
    (host : u.Host v a (SparseReport.selected u v a).queries)

/-- Keep both the original sheet projection and the split claims after the front. -/
private theorem reader_passes (aux : (SparseReport.selected u v a).bundle.Data)
    (data : (u.front v a).stage.bundle.Data)
    (input : ((), data) ∈ (u.front v a).stage.inputLanguage)
    (resume : ∀ result d, (SparseReport.selected u v a).queries.original.f d = data →
      (result, (SparseReport.selected u v a).queries.extend d) ∈ (u.front v a).stage.outputLanguage →
      ∀ tail ∈ support ((SparseReport.afterSplit host.setup (CoverageJoin.host_configuration host)
        π ρ aux (u.pinned v a) result).jointRunAux () d true), tail.2.2 = some tail.2.1.1) :
    ∀ obs ∈ support ((SparseReport.run host π ρ aux).jointRunAux () data true),
      obs.2.2 = some obs.2.1.1 := by
  refine pass_then (SparseReport.selected u v a).first
    (SparseReport.afterSplit host.setup (CoverageJoin.host_configuration host)
      π ρ aux (u.pinned v a)) data ?_
  intro m hm
  obtain ⟨ok, original, output⟩ := front_passes u v a data input m hm
  exact ⟨ok, resume _ _ original output⟩

end Reader

variable {s : Shape} (on : s.placement.integer ≠ none) (policy : CapacityPolicy)

set_option maxHeartbeats 1600000 in
/-- Attach exactly the policy sheets and pass their cycle names through the public wire. -/
private theorem attach_reserved
    (run : ∀ (i : Instance s) (w : s.Sheets), Policy.Input policy i w → NamesCycles i w π ρ →
      let k := PublicVerifier.input on i
      ∀ obs ∈ support ((SparseReport.run k.host π ρ k.seed).jointRunAux () (k.read w) true),
        obs.2.2 = some obs.2.1.1) :
    Choreo.PerfectlyComplete (PublicVerifier.run (s := s) π ρ)
      {x | Policy.Input policy x.1.1 x.2 ∧ NamesCycles x.1.1 x.2 π ρ} Set.univ := by
  let L : Set ((Instance s × OracleBundle.empty.Data) × s.Sheets) :=
    {x | Policy.Input policy x.1.1 x.2 ∧ NamesCycles x.1.1 x.2 π ρ}
  refine (iff_of_eq (congrArg (fun b : PublicVerifier.Branch s =>
    Choreo.PerfectlyComplete (SheetExtraction.withSheets (PublicVerifier.Branch.scripts b π ρ))
      L Set.univ) (PublicVerifier.branch_on on))).mpr ?_
  refine Choreo.PerfectlyComplete.bind
    (s₁ := Choreo.attachWitness (StmtIn := Instance s) (In := .empty)
      (SheetExtraction.sheetInterface s)) (s₂ := PublicVerifier.reservedRemaining on π ρ)
    (relMid := {x | Policy.Input policy x.1.1 x.1.2.2 ∧ NamesCycles x.1.1 x.1.2.2 π ρ})
    (Choreo.attachWitness_perfectlyComplete
      (rel := fun x bits => Policy.Input policy x.1 bits ∧ NamesCycles x.1 bits π ρ)
      (L := {y | Policy.Input policy y.1 y.2.2 ∧ NamesCycles y.1 y.2.2 π ρ})
      (fun _ _ _ h => h)) ?_
  rintro ⟨i, d⟩ ⟨⟩ h obs play
  have input : Policy.Input policy i d.2 ∧ NamesCycles i d.2 π ρ := h
  let k := PublicVerifier.input on i
  have localPlay := (WireShape.cast_support (CommonSchedule.spec_eq on k)
    ((SparseReport.run k.host π ρ k.seed).mapBundle (c' := .base (Bundle s)) k.toStage)
    d true obs).mp play
  rw [Choreo.jointRunAux_mapBundle, PackedInput.firstSheets] at localPlay
  exact ⟨run i d.2 input.1 input.2 _ localPlay, Set.mem_univ _⟩

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedCompleteness
