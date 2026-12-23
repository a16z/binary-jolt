import BinaryJoltQed.Piop.Composition.Full.MemoryStream.Steps

/-!
# The memory stream's certificate, proved

This module proves `MemoryStreamChecked`: one certificate for the image batch, the advice batch
and `memory.value`, run in Rust's order. The error is the image batch's, then the advice
batch's, then the value stage's (`streamErrors`).

The proof has three parts.

1. The image and advice steps reach a forged image claim or a wrong advice evaluation only
   after a bad challenge (`prefix_checked`). The advice step carries the image step's bad event
   unchanged (`Router.Slots.Checked.carry`).
2. Outside both bad events, with true partials, the genesis term is the evaluation of the true
   starting RAM $X \oplus A \oplus I$ (`termAt_eq_startingWords`). The stream's wiring gives the
   points; no wiring premise is needed.
3. So a wrong start makes the value stage start outside its input language. Its round-by-round
   soundness bounds the rest (`valueStep_checked`).

## Main definitions

* `Wired`: what the image and advice steps leave in the record.

## Main statements

* `prefix_checked`: the image and advice steps' certificate.
* `termAt_eq_startingWords`: the genesis term outside the bad events.
* `valueStep_checked`: the value stage's certificate after the two steps.
* `memoryStreamChecked`: the stream's certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.MemoryStream

open scoped ENNReal
open Interactive Interaction PFunctor
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Image (imagePartialOutput)
open BinaryJoltQed.Piop.Memory.Advice (truePartials)
open BinaryJoltQed.Piop.Memory.Value (ImageEncodes UpstreamView projectInput genesisView
  genesisInputLanguage recordOutputLanguage genesis_round_by_round_sound
  record_evaluation_keeps_record
  imageClaimValue_eq_mleAt genesisTerm_eq_mleAt valueEvaluationRoundError)

variable {s : StreamConfig} {R : Type}

/-- **What the first two steps leave in the record.** An image output exactly when the image
batch is on, at the read point. An advice output exactly when the advice batch is on, whose
input is the read point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:54` (`verify`) -/
def Wired (view : UpstreamView s.value R) (hasImage hasAdvice : Bool) (record : StreamRecord s R) :
    Prop :=
  record.image.isSome = hasImage ∧
    (∀ image, record.image = some image → image.point = readPoint view record.read) ∧
    record.advice.isSome = hasAdvice ∧
    ∀ a, record.advice = some a → a.input = adviceInput view record.read

/-- **What the first two steps return.** They keep the oracle data and the read record, and the
record is `Wired`.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45` (`verify`) -/
theorem prefix_eval_facts (view : UpstreamView s.value R) (hasImage hasAdvice : Bool) (record : R)
    (d : s.value.Oracle.Data)
    (tr : OracleTranscript (FreeM.append (imageSpec s hasImage) fun _ => adviceSpec s hasAdvice)) :
    let out := ((imageStep view hasImage record).bind (adviceStep view hasAdvice)).eval d tr
    out.2.2 = d ∧ out.2.1.read = record ∧ Wired view hasImage hasAdvice out.2.1 := by
  obtain ⟨first, rest, rfl⟩ : ∃ first rest,
      tr = Generic.Transcript.append _ (fun _ => adviceSpec s hasAdvice) first rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ tr).symm⟩
  obtain ⟨d1, read1, fresh, someImage, point⟩ := imageStep_eval_facts view hasImage record d first
  obtain ⟨d2, read2, image2, someAdvice, input⟩ :=
    adviceStep_eval_facts view hasAdvice _ fresh _ rest
  dsimp only
  erw [Choreo.eval_bind]
  rw [read1] at input
  refine ⟨d2.trans d1, read2.trans read1, ?_, ?_, someAdvice, ?_⟩
  · rw [image2]
    exact someImage
  · rw [image2, read2, read1]
    exact point
  · rw [read2, read1]
    exact input

/-- **The image and advice steps' certificate.** They end with a forged image claim or a wrong
initial advice evaluation only after a bad challenge. The errors are the image step's, then the
advice step's.

Why it holds: the image step's certificate bounds its bad event (`imageStep_checked`). The
advice step leaves that event unchanged and bounds its own (`adviceStep_checked`), so
`Router.Slots.Checked.carry` joins them.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45` (`verify`) -/
theorem prefix_checked (view : UpstreamView s.value R) (hasImage hasAdvice : Bool)
    (advice : ℕ → BitVec 64) (record : R) (d : s.value.Oracle.Data) :
    Router.Slots.Checked ((imageStep view hasImage record).bind (adviceStep view hasAdvice)) d
      False (fun r data => ImageForged r data ∨ AdviceWrong advice r data)
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (imageSpec s hasImage)
        (fun _ => adviceSpec s hasAdvice) (imageErrors s hasImage) fun _ =>
          adviceErrors s hasAdvice) := by
  refine Router.Slots.Checked.bind_of_accepts (imageStep_checked view hasImage record d)
    fun tr _ => ?_
  obtain ⟨_, _, fresh, _, _⟩ := imageStep_eval_facts view hasImage record d tr
  refine Router.Slots.Checked.carry (adviceStep_checked view hasAdvice advice _ fresh _)
    fun tr' ⟨out, some_eq, forged⟩ => ?_
  obtain ⟨data, _, image, _, _⟩ := adviceStep_eval_facts view hasAdvice _ fresh _ tr'
  rw [image] at some_eq
  rw [data] at forged
  exact ⟨out, some_eq, forged⟩

/-- The table evaluation of the zero word is zero. -/
private theorem mleAt_lift_zero {n : ℕ} (aRam : Fin n → F128) (p : Fin 6 → F128) :
    (mleAt aRam fun _ => lift (0 : BitVec 64) p) = 0 := by
  have zero : ∀ i : ℕ, (0 : BitVec 64).getLsbD i = false := fun _ => BitVec.getLsbD_zero
  simp only [mleAt, lift, zero, Bool.false_eq_true, ↓reduceIte, mul_zero, Finset.sum_const_zero]

/-- **The image part outside a forged claim.** With the image batch, the claim is the image
RAM's evaluation at the read point. Without it, the part is the public image's evaluation. -/
theorem imageValue_eq_mleAt (view : UpstreamView s.value R) {hasImage hasAdvice : Bool}
    {imageWords : ℕ → BitVec 64} {record : StreamRecord s R} {data : s.value.Oracle.Data}
    (wired : Wired view hasImage hasAdvice record) (right : ¬ ImageForged record data)
    (partials : ∀ image, record.image = some image → (image, data) ∈ imagePartialOutput s.imageView)
    (encodes : hasImage = true → ImageEncodes s.imageView data imageWords) :
    (streamSource.image record).valueAt (projectInput view record.read).aRam
        (projectInput view record.read).p =
      mleAt (projectInput view record.read).aRam fun k =>
        lift (if hasImage then imageWords k.val else s.publicImage k)
          (projectInput view record.read).p := by
  obtain ⟨read, image, adv⟩ := record
  obtain ⟨someImage, point, _, _⟩ := wired
  cases image with
  | none =>
    subst someImage
    rfl
  | some out =>
    subst someImage
    have claim : out.claim = Memory.Image.imageClaimValue s.imageView out.point data :=
      Classical.byContradiction fun wrong => right ⟨out, rfl, wrong, partials out rfl⟩
    rw [point out rfl] at claim
    show out.claim = _
    rw [claim, imageClaimValue_eq_mleAt s.imageView data imageWords (encodes rfl)]
    rfl

/-- **The advice part outside a wrong evaluation.** With the advice batch, the evaluation is the
advice RAM's at the read point. Without it, the part is zero. -/
theorem adviceValue_eq_mleAt (view : UpstreamView s.value R) {hasImage hasAdvice : Bool}
    {advice : ℕ → BitVec 64} {record : StreamRecord s R} {data : s.value.Oracle.Data}
    (wired : Wired view hasImage hasAdvice record) (right : ¬ AdviceWrong advice record data)
    (partials : ∀ a, record.advice = some a →
      a.partials = truePartials s.checked.toConfig data a.rowPoint (a.columnPoint 7))
    (encodes : hasAdvice = true → s.checked.toConfig.Encodes data advice) :
    (streamSource.advice record).getD 0 =
      mleAt (projectInput view record.read).aRam fun k =>
        lift (if hasAdvice then advice k.val else 0) (projectInput view record.read).p := by
  obtain ⟨read, image, adv⟩ := record
  obtain ⟨_, _, someAdvice, input⟩ := wired
  cases adv with
  | none =>
    subst someAdvice
    exact (mleAt_lift_zero _ _).symm
  | some out =>
    subst someAdvice
    have evaluation : out.evaluation =
        mleAt out.input.aRam fun k => lift (advice k.val) out.input.p :=
      Classical.byContradiction fun wrong =>
        right ⟨out, rfl, encodes rfl, partials out rfl, wrong⟩
    rw [input out rfl] at evaluation
    exact evaluation

/-- **The genesis term outside the two bad events.** Let the record be wired, with true partials,
no forged image claim and no wrong advice evaluation. Then the genesis term is the evaluation of
$X \oplus A \oplus I$ at the read point.
`crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs:285` (`with_advice_eval`) -/
theorem termAt_eq_startingWords (view : UpstreamView s.value R) {hasImage hasAdvice : Bool}
    {advice imageWords : ℕ → BitVec 64} {record : StreamRecord s R}
    (imageRight : (streamSource.image record).valueAt (projectInput view record.read).aRam
        (projectInput view record.read).p =
      mleAt (projectInput view record.read).aRam fun k =>
        lift (if hasImage then imageWords k.val else s.publicImage k)
          (projectInput view record.read).p)
    (adviceRight : (streamSource.advice record).getD 0 =
      mleAt (projectInput view record.read).aRam fun k =>
        lift (if hasAdvice then advice k.val else 0) (projectInput view record.read).p) :
    streamSource.termAt (streamView view) record =
      mleAt (projectInput view record.read).aRam fun k =>
        lift (startingWords s hasImage hasAdvice advice imageWords k)
          (projectInput view record.read).p :=
  genesisTerm_eq_mleAt s.inputWords _ _ _ _ _ _ adviceRight imageRight

/-- **The value stage's certificate after the two steps.** Let the record be wired, and let the
read claims be wrong for the true starting RAM. Outside a forged image claim and a wrong advice
evaluation, the stream accepts with true outputs only after a bad value-stage challenge.

Why it holds: when the partials are false, the stream's output test fails, since the value stage
keeps the record (`record_evaluation_keeps_record`). When they are true, the genesis term is the
starting RAM's (`termAt_eq_startingWords`). Then the value stage starts outside its input
language, and `genesis_round_by_round_sound` bounds the rest.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:67` (`verify`) -/
theorem valueStep_checked (view : UpstreamView s.value R) {hasImage hasAdvice : Bool}
    {advice imageWords : ℕ → BitVec 64} (record : StreamRecord s R) (d : s.value.Oracle.Data)
    (wired : Wired view hasImage hasAdvice record)
    (encodesAdvice : hasAdvice = true → s.checked.toConfig.Encodes d advice)
    (encodesImage : hasImage = true → ImageEncodes s.imageView d imageWords)
    (wrongStart : ¬ StartsRight view (startingWords s hasImage hasAdvice advice imageWords)
      record.read d) :
    Router.Slots.Checked (valueStep view record) d
      (ImageForged record d ∨ AdviceWrong advice record d) (StreamAccepts view)
      (valueEvaluationRoundError s.value.logT s.value.portCount) := by
  by_cases bad : ImageForged record d ∨ AdviceWrong advice record d
  · exact Router.Slots.Checked.of_state bad
  by_cases partials :
      (∀ image, record.image = some image → (image, d) ∈ imagePartialOutput s.imageView) ∧
        ∀ a, record.advice = some a →
          a.partials = truePartials s.checked.toConfig d a.rowPoint (a.columnPoint 7)
  · have term := termAt_eq_startingWords view
      (imageValue_eq_mleAt view wired (fun h => bad (.inl h)) partials.1 encodesImage)
      (adviceValue_eq_mleAt view wired (fun h => bad (.inr h)) partials.2 encodesAdvice)
    refine (Router.Slots.Checked.of_sound
      (post := fun out data => (out, data) ∈ recordOutputLanguage s.value (streamView view)
        fun _ _ => True)
      ((Choreo.rbrSoundness_iff_uniformDraw _ _ _ _).1
        (genesis_round_by_round_sound s.value (streamView view)
          (streamSource.termAt (streamView view)) fun _ _ => True))
      (fun inside => (wrongStart ?_).elim) fun _ accepts => by
        rwa [Prod.mk.eta] at accepts).weaken id fun _ _ accepts => accepts.1
    obtain ⟨⟨register, value, final⟩, _⟩ := inside
    refine ⟨⟨register, ?_, ?_⟩, trivial⟩
    · change Memory.Value.RamValueIdentityWith s.value
        (streamSource.termAt (streamView view) record) _ d at value
      rw [term] at value
      exact value
    · change Memory.Value.RamFinalIdentityWith s.value
        (streamSource.termAt (streamView view) record) _ d at final
      rw [term] at final
      exact final
  · refine Router.Slots.Checked.impossible fun tr accepts => partials ?_
    obtain ⟨_, kept, data, _⟩ := record_evaluation_keeps_record s.value (StreamRecord s R)
      (genesisView s.value (streamView view) (streamSource.termAt (streamView view))) record d tr
    obtain ⟨_, image, adv⟩ := accepts
    have keptRecord : ((valueStep view record).eval d tr).2.1.1 = record := congrArg Prod.fst kept
    have keptData : ((valueStep view record).eval d tr).2.2 = d := data
    rw [keptRecord, keptData] at image
    rw [keptRecord, keptData] at adv
    exact ⟨image, adv⟩

/-- **The memory stream's certificate holds.** See `MemoryStreamChecked`: from wrong read claims
for the true starting RAM, the stream accepts with true outputs only after a bad challenge. The
error is the image batch's, then the advice batch's, then the value stage's.

Why it holds: the image and advice steps reach their bad events only after a bad challenge
(`prefix_checked`). Outside them, the value stage starts outside its input language
(`valueStep_checked`). `Router.Slots.Checked.bind_of_accepts` composes the two.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:21` (`verify`) -/
theorem memoryStreamChecked (s : StreamConfig) : MemoryStreamChecked s := by
  intro R view hasImage hasAdvice advice imageWords record data encodesAdvice encodesImage
  by_cases start : StartsRight view (startingWords s hasImage hasAdvice advice imageWords) record data
  · exact Router.Slots.Checked.of_state start
  refine Router.Slots.Checked.bind_of_accepts
    ((prefix_checked view hasImage hasAdvice advice record data).weaken False.elim
      fun _ _ bad => bad) fun tr _ => ?_
  obtain ⟨kept, read, wired⟩ := prefix_eval_facts view hasImage hasAdvice record data tr
  rw [kept]
  refine valueStep_checked view _ data wired encodesAdvice encodesImage ?_
  rw [read]
  exact start

end BinaryJoltQed.Piop.Composition.Full.MemoryStream
