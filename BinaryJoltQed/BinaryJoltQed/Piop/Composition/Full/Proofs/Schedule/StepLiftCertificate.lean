import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.StepLift
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.SpanCertificate

/-!
# Certificates of stages run beside an added oracle

After the BitZ front commits the auxiliary payload
(`crates/binary-jolt-verifier/src/bitz/front.rs:389`), the later stages run on the host's
committed oracles `B` with the payload `E` beside them. A stage that does not read the payload is
the lift of a stage at `B` (`Step.liftAux`). Its run at `(d, e)` evaluates as the stage's run at
`d`, so every certificate of the stage at `d` is a certificate of the lift at `(d, e)`, at the
same rows and between the same conditions on the value passed on. No stage is proved again.

## Main definitions

* `HostBatches.liftAux`, `Extensions.liftAux`: the host's stages and the extensions, each run
  beside the added oracle; the closing script reads the left part.

## Main statements

* `Step.CheckedAt.liftAux`, `Step.SpanCheckedAt.liftAux`: a step certificate at `d` is one of
  any lift at `(d, e)`.
* `fullStep_auxLift`: the body of the lifted host and extensions is a lift of the body.
* `fullRemaining_liftAux_checked`: a certificate of the full verifier at `d` is one of the
  lifted verifier at `(d, e)`, at the same rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open Interactive Interaction
open Router.Slots (Checked)
open Spec.Full.Epoch1 (Shape)

variable {I : Type} {B : OracleBundle} {σ : Type} {E : OracleBundle}

/-- A certificate depends on a rest only through its evaluation at the data it starts from. -/
private theorem checked_of_eval {O O' : OracleBundle} {p : OracleProtocolSpec}
    {_ : Choreo.HasUniformChallenges p} {s : Choreo .oracle (.base O) .empty Unit Unit Unit p}
    {s' : Choreo .oracle (.base O') .empty Unit Unit Unit p} {d : O.Data} {d' : O'.Data}
    {state : Prop} {fin : Unit → OracleBundle.empty.Data → Prop} {err : Router.Slots.Errors p}
    (h : ∀ tr, s'.eval d' tr = s.eval d tr) (cert : Checked s d state fin err) :
    Checked s' d' state fin err := by
  unfold Checked at cert ⊢
  simp only [h]
  exact cert

/-- **A step certificate transports to every lift.** If `t` is sound from `pre` to `post` at the
rows `rows`, at the instance `i` and the host's data `d`, then a lift `t'` of `t` is sound from
`pre` to `post` at the same rows, at `i` and `(d, e)`, for every payload data `e`. The rest of the
lifted step may read the payload; the step itself does not.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem Step.CheckedAt.liftAux {t : Step I B σ} {t' : Step I (B.sum E) σ} (h : t.AuxLift t')
    {rows : List Ledger.Full.Event} {i : I} {d : B.Data} {pre post : σ → Prop}
    (cert : t.CheckedAt rows i d pre post) (e : E.Data) : t'.CheckedAt rows i (d, e) pre post := by
  obtain ⟨t'r, c'⟩ := t'
  obtain ⟨run', rfl, law⟩ := RawStep.AuxLift.normal h
  intro q hq rest k' fin x hk'
  have agree := fun y => restAgree_auxFix E e (k' y)
  exact checked_of_eval (law e i x q k' _ agree d) (cert q hq rest _ fin x fun y =>
    checked_of_eval (fun tr => (agree y d tr).symm) (hk' y))

/-- **A span certificate transports to every lift**, at the same rows and segments: a lift has
the stage's wire, and its run at `(d, e)` evaluates as the stage's run at `d`.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem Step.SpanCheckedAt.liftAux {t : Step I B σ} {t' : Step I (B.sum E) σ} (h : t.AuxLift t')
    {rows : List Ledger.Full.Event} {segs : List (Σ p : OracleProtocolSpec, SpanMap p)} {i : I}
    {d : B.Data} {pre post : σ → Prop} (cert : t.SpanCheckedAt rows segs i d pre post)
    (e : E.Data) : t'.SpanCheckedAt rows segs i (d, e) pre post := by
  obtain ⟨t'r, c'⟩ := t'
  obtain ⟨run', rfl, law⟩ := RawStep.AuxLift.normal h
  refine ⟨cert.wire, fun q hq rest w k' fin x hk' w' hw' => ?_⟩
  have agree := fun y => restAgree_auxFix E e (k' y)
  exact checked_of_eval (law e i x q k' _ agree d) (cert.sound q hq rest w _ fin x (fun y =>
    checked_of_eval (fun tr => (agree y d tr).symm) (hk' y)) w' hw')

/-- **A step followed by a rest, transported to a lift.** Let the rests `k'` over `B.sum E` and
`k` over `B` agree at `e`. A certificate of `t` before `k` at `d` is one of the lift `t'` before
`k'` at `(d, e)`, at the same ledger rows. -/
theorem Step.AuxLift.checked_run {t : Step I B σ} {t' : Step I (B.sum E) σ} (h : t.AuxLift t')
    (e : E.Data) (i : I) (x : σ) {q : OracleProtocolSpec} (hq : Choreo.HasUniformChallenges q)
    {k' : σ → Rest (B.sum E) q} {k : σ → Rest B q} (hk : ∀ y, RestAgree E e (k' y) (k y))
    {d : B.Data} {state : Prop} {fin : Unit → OracleBundle.empty.Data → Prop}
    {rows : List Ledger.Full.Event}
    (cert : haveI := t.uniform q hq
      Checked (t.run i x q k) d state fin (ledgerError rows (t.wire q))) :
    haveI := t'.uniform q hq
    Checked (t'.run i x q k') (d, e) state fin (ledgerError rows (t'.wire q)) := by
  obtain ⟨t'r, c'⟩ := t'
  obtain ⟨run', rfl, law⟩ := RawStep.AuxLift.normal h
  exact checked_of_eval (law e i x q k' k hk d) cert

variable (E)

/-- **The host's stages run beside the added oracle.** Each stage is its lift, the start value is
the same, and the closing script reads the left part of the data. The stage `memory.bytecode`
becomes the lift of its step: the lift keeps its certificate, not the port batch's form. -/
def HostBatches.liftAux (host : HostBatches I B σ) : HostBatches I (B.sum E) σ where
  start := host.start
  bytecode := .plain (host.bytecode.toStep.liftAux E)
  step st := (host.step st).liftAux E
  closeWire := host.closeWire
  closeUniform := host.closeUniform
  close i x := (host.close i x).mapBundle (c' := .base (B.sum E)) (OracleMap.fst B E)

/-- **The extensions run beside the added oracle**, each stage its lift. -/
def Extensions.liftAux (ext : Extensions I B σ) : Extensions I (B.sum E) σ :=
  fun st => (ext st).liftAux E

variable {E}

/-- Each host stage of the lifted host is a lift of the host stage. -/
theorem HostBatches.hostStep_auxLift (host : HostBatches I B σ) (st : Stage) :
    (host.hostStep st).AuxLift ((host.liftAux E).hostStep st) := by
  cases st <;> exact Step.auxLift_liftAux _

variable (facts : DerivedFacts) (s : Shape) (host : HostBatches I B σ) (ext : Extensions I B σ)

/-- **The body of the lifted verifier is a lift of the body.** Each stage keeps its condition,
and an extension stage stays an extension stage. -/
theorem fullStep_auxLift :
    (fullStep facts s host ext).AuxLift (fullStep facts s (host.liftAux E) (ext.liftAux E)) := by
  refine Step.AuxLift.chain _ _ ?_
  rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
  refine List.forall₂_same.2 fun st _ => Step.AuxLift.when _ ?_
  unfold stageStep
  cases st.isExtension
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact host.hostStep_auxLift st
  · simp only [↓reduceIte]
    exact Step.auxLift_liftAux _

/-- **A certificate of the full verifier transports beside the added oracle.** If the full
verifier on the host's bundle is sound at the data `d` from `state`, at the errors of the rows
`rows` on its wire, then the full verifier of the lifted host and extensions is sound at
`(d, e)` from `state`, at the errors of the same rows on its own wire. With
`fullRemaining_checked` at `B`, the stages' certificates at `B` give the lifted verifier's.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem fullRemaining_liftAux_checked {i : I} {d : B.Data} {state : Prop}
    {fin : Unit → OracleBundle.empty.Data → Prop} {rows : List Ledger.Full.Event}
    (cert : Checked (fullRemaining facts s host ext i) d state fin
      (ledgerError rows (fullWire facts s host ext))) (e : E.Data) :
    Checked (fullRemaining facts s (host.liftAux E) (ext.liftAux E) i) (d, e) state fin
      (ledgerError rows (fullWire facts s (host.liftAux E) (ext.liftAux E))) :=
  Step.AuxLift.checked_run (fullStep_auxLift facts s host ext) e i (host.start i)
    host.closeUniform (fun y => restAgree_mapBundle E e (host.close i y)) cert

end BinaryJoltQed.Piop.Composition.Full.Schedule
