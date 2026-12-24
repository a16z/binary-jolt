import BinaryJoltQed.Piop.Composition.Epoch1.Statements
import BinaryJoltQed.Piop.Composition.Full.PlainVerifier
import BinaryJoltQed.Piop.Composition.Full.Sound.FirstMessage

/-!
# Knowledge soundness of today's script behind the full witness message

The full verifier at a plain shape whose batches are today's script, `todayBatches` read along a
statement map `toEpoch1`, runs after the witness message the epoch-1 script at `toEpoch1 x`, reading
the sheets through `sheetMap` (`fullRemaining_today`, `fullRemaining_comap`). This file moves the
epoch-1 theorem to the verifier that sends the full witness message and then runs that script.

`sheetMap` sends the committed data `(program, (sheets, advice))` to the epoch-1 data
`((), sheets)`: the script after the message factors through the projection of the message onto
the sheets, and the program input oracle is not read. `knowledgeSound_attachWitness_uniform` then
applies with the message map `Prod.fst`.

## Main definitions

* `plainRemaining`: the epoch-1 script after the sheet message, read at `toEpoch1 x` through
  `sheetMap`.

## Main results

* `remainingAt_eq_plainRemaining`: parts whose batches are `todayBatches` read along `toEpoch1`
  run `plainRemaining` after the witness message, at a plain shape.
* `plain_knowledgeSound`: the full witness message followed by `plainRemaining` is round-by-round
  knowledge sound for the epoch-1 relation pulled back along `toEpoch1`, at errors that dominate
  the epoch-1 errors after the first message.
* `plain_knowledgeSound_of_epoch1`: the same from the epoch-1 statement
  `Epoch1.BinaryJoltRbrKnowledgeSoundAt`, with the full error `withMessageError s price`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction
open scoped ENNReal
open Spec.Full.Epoch1 (Shape)
open Spec.Epoch1 (HaltingSailRun)
open Schedule
open BinaryJoltQed.Piop.Composition.Epoch1
open Transport (afterFirst)

variable {s : Shape} (toEpoch1 : PublicStatement s → Spec.Epoch1.Instance s.core) (π : ℕ → ℕ)
  (ρ : UnreservedVerifier.Route)

/-- **Today's script after the witness message.** On the public statement `x` it runs the epoch-1
script after the sheet message at the instance `toEpoch1 x`, and answers its sheet queries from
the sheets of the witness message (`sheetMap`). It reads neither the program input oracle nor the
advice table.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:81` (`read_body`) -/
def plainRemaining :
    AfterMessage (PublicStatement s) (programBundle s) s (PublicVerifier.rest s.core) :=
  fun x => (PublicVerifier.remaining π ρ (toEpoch1 x)).mapBundle
    (c' := .base (committedBundle s)) (sheetMap s)

/-- **Batches equal to today's script read along `toEpoch1` run `plainRemaining`.** On a plain
shape no stage of the body runs anything, whatever the extensions are, so the full verifier of
these batches hands the start value to the closing script, which is `plainRemaining`. The wires
are equal as a theorem, so the agreement is an `HEq`.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem fullRemaining_today_comap (plain : PlainShape s) (facts : DerivedFacts) {σ : Type}
    (hσ : σ = Unit) (host : HostBatches (PublicStatement s) (committedBundle s) σ)
    (ext : Extensions (PublicStatement s) (committedBundle s) σ)
    (pull : HEq host ((todayBatches s π ρ).comap toEpoch1)) :
    HEq (fullRemaining facts s host ext) (plainRemaining toEpoch1 π ρ) := by
  subst hσ
  rw [eq_of_heq pull]
  have step : fullStep facts s ((todayBatches s π ρ).comap toEpoch1) ext = Step.pass := by
    apply Step.chain_eq_pass
    intro a mem
    obtain ⟨st, -, rfl⟩ := List.mem_map.1 mem
    rw [guardedStep, stageStep]
    cases h : st.isExtension
    · have empty : (todayBatches s π ρ).hostStep st = Step.pass := by
        cases st <;> rfl
      simp only [Bool.false_eq_true, ↓reduceIte, HostBatches.hostStep_comap, empty,
        Step.comap_pass]
      exact Step.when_pass _
    · simp only [↓reduceIte]
      rw [Stage.runs_of_plain plain facts st ((Stage.isExtension_iff st).1 h)]
      rfl
  have run_pass : ∀ {X : Step (PublicStatement s) (committedBundle s) Unit}, X = Step.pass →
      ∀ {W : OracleProtocolSpec} (close : PublicStatement s → Unit → Rest (committedBundle s) W),
      HEq (fun i => X.run i () W (close i)) (fun i => close i ()) := by
    intro X h W close
    subst h
    rfl
  exact run_pass step _

/-- **Parts that run today's script after the message run `plainRemaining`.** Take parts whose
carried value at the plain shape `s` is `Unit`, and a route `r`. Suppose the parts' batches, read
along `x ↦ (r, x)`, are today's script read along `toEpoch1` (`pull`). Then the parts' verifier
after the witness message at `r` is `plainRemaining`. At `r = P.defaultRoute s` it is the verifier
inside `P.verifier s`.
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem remainingAt_eq_plainRemaining (plain : PlainShape s) (P : FullProtocolParts)
    (hσ : P.Carried s = Unit) (r : P.Route s)
    (pull : HEq ((P.batches s).comap fun x => (r, x)) ((todayBatches s π ρ).comap toEpoch1)) :
    HEq (P.remainingAt s r) (plainRemaining toEpoch1 π ρ) :=
  (fullRemaining_comap (fun x => (r, x)) s.derivedFacts s (P.batches s) (P.extensions s)).trans
    (fullRemaining_today_comap toEpoch1 π ρ plain s.derivedFacts hσ _ _ pull)

/-- **Knowledge soundness of today's script behind the full witness message.** Suppose the
epoch-1 verifier `PublicVerifier.run π ρ` is round-by-round knowledge sound for halting Sail runs
at the node errors `e`. Then the verifier that sends the full witness message (the sheets and the
advice table) and runs `plainRemaining` is round-by-round knowledge sound for the relation that
asks for a halting Sail run of `toEpoch1 x` with the witness's step count, at any node errors `e'`
that dominate `e` at every challenge after the first message. The extracted witness is the epoch-1
step count with the advice bytes `advice`; at a plain shape these are `()`.

The script after the message reads only the sheets, so the transport is
`Transport.knowledgeSound_attachWitness_uniform` with the message map `Prod.fst`.
`crates/binary-jolt-verifier/src/verifier/commitments.rs:79` (`bind_trace`) -/
theorem plain_knowledgeSound (advice : Spec.Full.Epoch1.AdviceBytes s.adviceRegion)
    {e : ChallengeNode oracleRoles (PublicVerifier.spec s.core) → ℝ≥0∞}
    {e' : ChallengeNode oracleRoles (withMessageSpec s (PublicVerifier.rest s.core)) → ℝ≥0∞}
    (h : (Choreo.oracleVerifier (PublicVerifier.run (s := s.core) π ρ)).rbrKnowledgeSoundness
      (fun input => HaltingSailRun input.1) (fun _ _ _ (_ : Unit) => True) e)
    (he : ∀ c, e (afterFirst _ _ c) ≤ e' (afterFirst _ _ c)) :
    (Choreo.oracleVerifier (withMessage (plainRemaining toEpoch1 π ρ))).rbrKnowledgeSoundness
      (WitIn := fun _ => Spec.Full.Epoch1.Witness s) (W := fun _ _ => Unit)
      (fun x w => HaltingSailRun (toEpoch1 x.1) w.1) (fun _ _ _ (_ : Unit) => True) e' :=
  Transport.knowledgeSound_attachWitness_uniform Prod.fst (PublicVerifier.remaining π ρ) toEpoch1
    (sheetMap s) (fun _ => ()) (fun _ _ => rfl) (fun _ n => (n, advice)) h (fun _ _ => id)
    (fun _ _ _ _ => id) he

/-- **The same from the epoch-1 statement.** At the public defaults (`π = 0` and the zero
crossing route) the epoch-1 statement `Epoch1.BinaryJoltRbrKnowledgeSoundAt s.core`, which
`Epoch1.Soundness.rbrKnowledgeSound` proves, gives knowledge soundness of the full witness message
followed by `plainRemaining`, at the errors `withMessageError s price` for any `price` that is at
least the epoch-1 price `PathBudget.atNode` of the compressed ledger at every challenge after the
message.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
theorem plain_knowledgeSound_of_epoch1 (advice : Spec.Full.Epoch1.AdviceBytes s.adviceRegion)
    (epoch1 : Composition.Epoch1.BinaryJoltRbrKnowledgeSoundAt s.core)
    {price : ChallengeNode oracleRoles (PublicVerifier.rest s.core) → ℝ≥0∞}
    (hprice : ∀ c, PathBudget.atNode (PublicVerifier.restUniform s.core).uniform
      (compressedNodes s.core) c ≤ price c) :
    (Choreo.oracleVerifier
      (withMessage (plainRemaining toEpoch1 (fun _ => 0) UnreservedVerifier.zeroRoute))
      ).rbrKnowledgeSoundness
      (WitIn := fun _ => Spec.Full.Epoch1.Witness s) (W := fun _ _ => Unit)
      (fun x w => HaltingSailRun (toEpoch1 x.1) w.1) (fun _ _ _ (_ : Unit) => True)
      (withMessageError s price) :=
  plain_knowledgeSound toEpoch1 (fun _ => 0) UnreservedVerifier.zeroRoute advice epoch1 hprice

end BinaryJoltQed.Piop.Composition.Full
