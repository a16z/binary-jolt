import BinaryJoltQed.Piop.Composition.Full.Instances.Plain.Path
import BinaryJoltQed.Piop.Composition.Epoch1.Proofs.Sound

/-!
# Knowledge soundness of today's protocol as full protocol parts

At a plain shape the parts `plainParts` send the witness message and then run the epoch-1
verifier after the sheet message at `toEpoch1 x` (`plainParts_remainingAt`), on the epoch-1 wire
(`plainParts_wire`). Their error at each challenge after the message is the full ledger's error
at the joint span map. It is at least the epoch-1 error of the same challenge
(`plainParts_atNode_le`): equal except at the joint draw of the cycle reduction, where it adds the
family rows. So the epoch-1 theorem gives round-by-round knowledge soundness of the parts'
verifier (`plainParts_rbrKnowledgeSoundAt`).

## Main definitions

* `plainPrice`: the parts' error at each challenge of the epoch-1 wire after the sheet message.

## Main results

* `plainParts_nodeError`: the parts' node errors are `plainPrice` behind the witness message.
* `plainParts_atNode_le`: each epoch-1 error is at most `plainPrice`.
* `plainParts_rbrKnowledgeSoundAt`, `plainParts_fullRbrKnowledgeSound`: knowledge soundness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open scoped ENNReal
open Spec.Full.Epoch1 (Shape slotSpanLogBits)
open Spec.Epoch1 (HaltingSailRun)
open Schedule
open BinaryJoltQed.Piop.Composition.Epoch1

variable (toEpoch1 : ∀ s : Shape, PublicStatement s → Spec.Epoch1.Instance s.core)
  (cursor : Integer.LaneCursor) {s : Shape}

/-- **The parts' error at a challenge of the epoch-1 wire after the sheet message.** It is the
error of the challenge's run of full ledger rows at the joint span map: one row per priced draw,
and the native row with the family rows at the joint draw of the cycle reduction.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def plainPrice (s : Shape) :
    ChallengeNode oracleRoles (PublicVerifier.rest s.core) → ℝ≥0∞ :=
  spanLedgerError ((plainParts toEpoch1 cursor).ledger s).schedule (PublicVerifier.rest s.core)
    (jointSpanFrom 0
      (ledgerNodes (PlainLedger.fullBeforeReduction ((plainParts toEpoch1 cursor).ledger s))).length
      (ledgerNodes (reductionLeadEvents ((plainParts toEpoch1 cursor).ledger s))).length _)

/-- The parts' node errors on a wire equal to the epoch-1 wire. -/
private theorem nodeError_of_wire {W : OracleProtocolSpec} (hW : W = PublicVerifier.rest s.core)
    (J k : ℕ) :
    HEq (withMessageError s (spanLedgerError ((plainParts toEpoch1 cursor).ledger s).schedule W
        (jointSpanFrom 0 J k W)))
      (withMessageError s (spanLedgerError ((plainParts toEpoch1 cursor).ledger s).schedule
        (PublicVerifier.rest s.core) (jointSpanFrom 0 J k _))) := by
  subst hW
  rfl

/-- **At a plain shape the parts' node errors are `plainPrice` behind the witness message.** The
wires are equal as a theorem, so the agreement is an `HEq`. -/
theorem plainParts_nodeError (plain : PlainShape s) :
    HEq ((plainParts toEpoch1 cursor).nodeError s) (withMessageError s
      (plainPrice toEpoch1 cursor s)) :=
  nodeError_of_wire toEpoch1 cursor (plainParts_wire toEpoch1 cursor plain) _ _

/-- **At a plain shape each epoch-1 error is at most the parts' error.** At every challenge of
the epoch-1 wire after the sheet message, the epoch-1 error `PathBudget.atNode` of the compressed
ledger is at most `plainPrice`. The two agree except at the joint draw of the cycle reduction,
where `plainPrice` adds one family row per family group with a claim.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:168` (the family draws),
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem plainParts_atNode_le (plain : PlainShape s)
    (c : ChallengeNode oracleRoles (PublicVerifier.rest s.core)) :
    PathBudget.atNode (PublicVerifier.restUniform s.core).uniform (compressedNodes s.core) c ≤
      plainPrice toEpoch1 cursor s c := by
  by_cases h : Nonempty (Spec.Epoch1.Instance s.core)
  · obtain ⟨i⟩ := h
    obtain ⟨pre, family, post, before, lead, nodes, compressed, -⟩ :=
      PlainLedger.jointRows plain i (s.ledgerInputs plainLedgerParts)
    rw [compressed]
    exact atNode_le_spanPrice _ ((congrArg List.length before).trans (List.length_map _))
      ((congrArg List.length lead).trans (List.length_map _)) nodes c
  · exact (ChallengeNode.elim_done (PublicVerifier.rest_empty h) c).elim

/-- An empty body draws as the closing script does. -/
private theorem uniform_of_pass {I : Type} {B : OracleBundle} {X : Step I B Unit}
    (h : X = Step.pass) {W : OracleProtocolSpec} (u : Choreo.HasUniformChallenges W) :
    HEq (X.uniform W u) u := by
  subst h
  rfl

/-- **At a plain shape the parts draw every challenge as the epoch-1 verifier does.** The body
of the parts' verifier is the empty step, so the draws are those of the closing script, the
epoch-1 verifier after the sheet message. -/
theorem plainParts_uniform (plain : PlainShape s) :
    HEq (fullWireUniform s.derivedFacts s ((plainParts toEpoch1 cursor).batches s)
        ((plainParts toEpoch1 cursor).extensions s))
      (PublicVerifier.restUniform s.core) := by
  let g : Unit × PublicStatement s → Spec.Epoch1.Instance s.core := fun x => toEpoch1 s x.2
  have pass : fullStep s.derivedFacts s
      ((todayBatches s cursor (fun _ => 0) UnreservedVerifier.zeroRoute).comap g)
      (Extensions.comap g fun _ => Step.pass) = Step.pass := by
    rw [fullStep_comap, fullStep_today plain]
    rfl
  exact uniform_of_pass pass _

/-- Knowledge soundness of the parts' verifier on a wire equal to the epoch-1 wire. -/
private theorem knowledgeSound_of_wire (plain : PlainShape s)
    (epoch1 : Composition.Epoch1.BinaryJoltRbrKnowledgeSoundAt s.core)
    (rel : ∀ x (w : Spec.Full.Epoch1.Witness s), HaltingSailRun (toEpoch1 s x.1) w.1 →
      FullRelation fullTyping s x w)
    {W : OracleProtocolSpec} [uW : Choreo.HasUniformChallenges W]
    (hW : W = PublicVerifier.rest s.core) (hu : HEq uW (PublicVerifier.restUniform s.core))
    (r : AfterMessage (PublicStatement s) (programBundle s) s W)
    (hr : HEq r (plainRemaining (toEpoch1 s) cursor (fun _ => 0) UnreservedVerifier.zeroRoute))
    {e : ChallengeNode oracleRoles (withMessageSpec s W) → ℝ≥0∞}
    (he : HEq e (withMessageError s (plainPrice toEpoch1 cursor s))) :
    (Choreo.oracleVerifier (withMessage r)).rbrKnowledgeSoundness (FullRelation fullTyping s)
      (fun _ _ _ (_ : Unit) => True) e := by
  subst hW
  obtain rfl := eq_of_heq hu
  obtain rfl := eq_of_heq hr
  obtain rfl := eq_of_heq he
  have advice : Spec.Full.Epoch1.AdviceBytes s.adviceRegion := by
    change Spec.Full.Epoch1.AdviceBytes s.advice
    rw [plain.noAdvice]
    exact ()
  have h := plain_knowledgeSound_of_epoch1 (toEpoch1 s) cursor advice epoch1
    (plainParts_atNode_le toEpoch1 cursor plain)
  rw [Choreo.rbrKnowledgeSoundness_iff_uniformDraw] at h ⊢
  exact Transport.knowledgeSound_of_rel h rel fun _ _ _ _ valid => valid

/-- **Round-by-round knowledge soundness of the plain parts at a plain shape.** Take a plain shape
`s` at which the epoch-1 verifier is round-by-round knowledge sound (`epoch1`, the epoch-1
statement at `s.core`, which `Epoch1.Soundness.rbrKnowledgeSound` proves from
`Integer.PublishedPrimeCountBound`). Suppose a halting Sail run of the epoch-1 instance
`toEpoch1 s x` with the witness's step count is a witness of the full relation at `x` (`rel`, a
fact about the statement map). Then the parts' verifier is round-by-round knowledge sound for
`FullRelation` at the parts' node errors.

The parts run the epoch-1 verifier at the public defaults, the zero record pointers and the zero
crossing route, which is the verifier the epoch-1 theorem covers. The parts' errors are at least
the epoch-1 errors (`plainParts_atNode_le`).
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem plainParts_rbrKnowledgeSoundAt (plain : PlainShape s)
    (epoch1 : Composition.Epoch1.BinaryJoltRbrKnowledgeSoundAt s.core)
    (rel : ∀ x (w : Spec.Full.Epoch1.Witness s), HaltingSailRun (toEpoch1 s x.1) w.1 →
      FullRelation fullTyping s x w) :
    (plainParts toEpoch1 cursor).RbrKnowledgeSoundAt s :=
  knowledgeSound_of_wire toEpoch1 cursor plain epoch1 rel (plainParts_wire toEpoch1 cursor plain)
    (plainParts_uniform toEpoch1 cursor plain) ((plainParts toEpoch1 cursor).remainingAt s ())
    (plainParts_remainingAt toEpoch1 cursor plain) (plainParts_nodeError toEpoch1 cursor plain)

/-- **Knowledge soundness of the plain parts at the plain flags.** A supported shape at the plain
flags that passes the plan checks is plain (`plainShape_of_planLayoutAdmitted`). Under the
published prime count bound the epoch-1 verifier is knowledge sound at every shape, so the plain
parts satisfy `FullRbrKnowledgeSound` at `SupportFlags.plain` when the statement map sends a
halting run of its epoch-1 instance to a witness of the full relation at every plain shape (`rel`).
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`) -/
theorem plainParts_fullRbrKnowledgeSound (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
    (primeCount : Integer.PublishedPrimeCountBound)
    (rel : ∀ s : Shape, PlainShape s → ∀ x (w : Spec.Full.Epoch1.Witness s),
      HaltingSailRun (toEpoch1 s x.1) w.1 → FullRelation fullTyping s x w) :
    FullRbrKnowledgeSound (plainParts toEpoch1 cursor) mirrors SupportFlags.plain :=
  fun s supported checked =>
    have plain := plainShape_of_planLayoutAdmitted supported checked
    plainParts_rbrKnowledgeSoundAt toEpoch1 cursor plain
      (Soundness.rbrKnowledgeSound primeCount s.core)
      (rel s plain)

end BinaryJoltQed.Piop.Composition.Full
