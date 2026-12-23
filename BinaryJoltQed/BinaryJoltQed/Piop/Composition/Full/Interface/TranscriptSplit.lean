import BinaryJoltQed.Piop.Composition.Full.Interface.RunProjection
import BinaryJoltQed.Piop.Composition.Full.Interface.Offsets
import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.Host

/-!
# Splitting a transcript of the scheduled verifier at its stages

The scheduled verifier runs its stages one after another. When its wire is the stages' own
wires appended in order, a transcript of it splits into one transcript per stage. ArkLib splits
one append (`Generic.Transcript.split`). This file iterates that split along a list of segments
(`splitAll`) and shows that it loses nothing (`splitAll_injective`).

A reading of the host (`HostReading`) then takes the split as its log. Its laws hold once the
cuts are ordered and the decoder starts at the host's start transcript
(`HostReading.ofChain_laws`).

## What this file assumes

The wire of the scheduled host is the stages' wires appended in order, then the closing script
(`FullWireChains`). Each stage calls the rest on every branch (`RawStep.Continues`), so each
stage's wire is its own wire followed by the rest. The proof of that equation is separate.

## Main definitions

* `splitAll`: the moves of each segment of a transcript of segments appended in order.
* `stageWires`: the wire of each stage of the body, alone.
* `FullWireChains`: the full wire is the stages' wires appended in order.
* `HostReading.ofChain`: the reading whose log is the split at the stages.

## Main results

* `splitAll_specs`, `splitAll_injective`: the split has one entry per segment and loses nothing.
* `HostReading.ofChain_laws`: the reading obeys its laws.
* `scheduledReading_laws`: the same for the scheduled host.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape)
open Schedule

/-- **Split a transcript of segments run one after another.** The result lists the moves of
each segment in order, with the transcript of the rest. Each step is ArkLib's split of one
append. -/
def splitAll : (ps : List OracleProtocolSpec) → (rest : OracleProtocolSpec) →
    OracleTranscript (appendAll ps rest) → List StageMoves × OracleTranscript rest
  | [], _, tr => ([], tr)
  | p :: ps, rest, tr =>
    let st := Generic.Transcript.split p (fun _ => appendAll ps rest) tr
    (⟨p, st.1⟩ :: (splitAll ps rest st.2).1, (splitAll ps rest st.2).2)

/-- **The split has one entry per segment**, with the segment's protocol spec. -/
theorem splitAll_specs : ∀ (ps : List OracleProtocolSpec) (rest : OracleProtocolSpec)
    (tr : OracleTranscript (appendAll ps rest)), (splitAll ps rest tr).1.map Sigma.fst = ps
  | [], _, _ => rfl
  | p :: ps, rest, tr => by
    simp only [splitAll, List.map_cons, splitAll_specs ps rest]

/-- **The split loses nothing.** Two transcripts with the same split are equal. -/
theorem splitAll_injective : ∀ (ps : List OracleProtocolSpec) (rest : OracleProtocolSpec),
    Function.Injective (splitAll ps rest)
  | [], _, _, _, h => congrArg Prod.snd h
  | p :: ps, rest, tr, tr', h => by
    simp only [splitAll, Prod.mk.injEq, List.cons.injEq, Sigma.mk.inj_iff, heq_eq_eq,
      true_and] at h
    obtain ⟨⟨h₁, h₂⟩, h₃⟩ := h
    have h₄ := splitAll_injective ps rest (Prod.ext h₂ h₃)
    have e : Generic.Transcript.split p (fun _ => appendAll ps rest) tr =
        Generic.Transcript.split p (fun _ => appendAll ps rest) tr' :=
      Sigma.ext h₁ (heq_of_eq h₄)
    exact (Generic.Transcript.append_split p _ tr).symm.trans
      ((congrArg (fun st => Generic.Transcript.append p (fun _ => appendAll ps rest) st.1 st.2)
        e).trans (Generic.Transcript.append_split p _ tr'))

/-- **The length of the split** is the number of segments. -/
theorem splitAll_length (ps : List OracleProtocolSpec) (rest : OracleProtocolSpec)
    (tr : OracleTranscript (appendAll ps rest)) : (splitAll ps rest tr).1.length = ps.length := by
  simpa using congrArg List.length (splitAll_specs ps rest tr)

namespace HostReading

/-- **The reading whose log splits the wire at its stages.** The wire of the host `H` at the
shape `s` is the segments `ws s` appended in order, then the closing script `close s`. The log
of a transcript is the moves of each segment, then the moves of the closing script. The cuts,
the decoder and the exposed values are given. -/
def ofChain (H : Host) (ws : Shape → List OracleProtocolSpec)
    (close : Shape → OracleProtocolSpec)
    (chains : ∀ s, H.wire s = appendAll (ws s) (close s)) (cut : HostPosition → ℕ × ℕ)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p) :
    HostReading H where
  log s tr :=
    (splitAll (ws s) (close s) (cast (congrArg OracleTranscript (chains s)) tr)).1 ++
      [⟨close s,
        (splitAll (ws s) (close s) (cast (congrArg OracleTranscript (chains s)) tr)).2⟩]
  cut := cut
  decode := decode
  expose := expose

variable {H : Host} {ws : Shape → List OracleProtocolSpec}
  {close : Shape → OracleProtocolSpec}
  {chains : ∀ s, H.wire s = appendAll (ws s) (close s)} {cut : HostPosition → ℕ × ℕ}
  {decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s}
  {expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p}

/-- **The log lists the segments, then the closing script.** -/
theorem ofChain_specs (s : Shape) (tr : OracleTranscript (H.wire s)) :
    ((ofChain H ws close chains cut decode expose).log s tr).map Sigma.fst =
      ws s ++ [close s] := by
  simp only [ofChain, List.map_append, splitAll_specs, List.map_cons, List.map_nil]

/-- **The log of the reading loses nothing.** -/
theorem ofChain_log_injective (s : Shape) :
    Function.Injective ((ofChain H ws close chains cut decode expose).log s) := by
  intro tr tr' h
  simp only [ofChain] at h
  obtain ⟨h₁, h₂⟩ := List.append_inj' h rfl
  simp only [List.cons.injEq, Sigma.mk.inj_iff, heq_eq_eq, true_and, and_true] at h₂
  exact (cast_inj _).1 (splitAll_injective _ _ (Prod.ext h₁ h₂))

/-- **The reading obeys its laws** when its cuts do and its decoder starts right.

* `cut_le` keeps every step inside the segments and the closing script.
* `cut_mono` and `chain` order the steps as `HostReading.Laws` asks.
* `start` says that every transcript of the segments before the first step decodes to the
  host's start transcript. -/
theorem ofChain_laws
    (cut_le : ∀ s p, (cut p).2 ≤ (ws s).length + 1)
    (cut_mono : ∀ p, (cut p).1 ≤ (cut p).2)
    (chain : ∀ p q, p.next? = some q → (cut p).2 ≤ (cut q).1)
    (start : ∀ s i (l : List StageMoves),
      l.map Sigma.fst = (ws s ++ [close s]).take (cut .beforeOuter).1 →
        decode s i l = H.start s i) :
    (ofChain H ws close chains cut decode expose).Laws where
  log_injective := ofChain_log_injective
  cut_le_length s tr p := by
    have := congrArg List.length (ofChain_specs (chains := chains) (cut := cut)
      (decode := decode) (expose := expose) s tr)
    simp only [List.length_map, List.length_append, List.length_singleton] at this
    exact this ▸ cut_le s p
  start s i tr := start s i _ (by rw [List.map_take, ofChain_specs]; rfl)
  cut_mono := cut_mono
  chain := chain

end HostReading

/-! ### The scheduled host -/

variable {I : Type} {B : OracleBundle} {τ : Type}

/-- **The wire of each stage of the body, alone**, at the shape `s`, in table order. A stage
whose condition fails has the empty wire. -/
def stageWires (facts : DerivedFacts) (s : Shape) (host : HostBatches I B τ)
    (ext : Extensions I B τ) : List OracleProtocolSpec :=
  Stage.body.map fun st => (guardedStep facts s host ext st).wire OracleProtocolSpec.done

/-- **The full wire is its stages run one after another**, then the closing script. Each
stage calls the rest on every branch (`RawStep.Continues`), so its wire is its own wire followed
by the rest. This equation is the premise of the split at the stages. -/
def FullWireChains (facts : DerivedFacts) (s : Shape) (host : HostBatches I B τ)
    (ext : Extensions I B τ) : Prop :=
  fullWire facts s host ext = appendAll (stageWires facts s host ext) host.closeWire

variable (H : Host) (σ : Shape → Type) (facts : Shape → DerivedFacts)
  (batches : ∀ s, HostBatches (H.Route s × H.Instance s) (H.Bundle s) (σ s))
  (ext : ∀ s, Extensions (H.Route s × H.Instance s) (H.Bundle s) (σ s))
  (priced : ∀ s, PricedBy (H.schedule s) (fullWire (facts s) s (batches s) (ext s)))
  (hostFree : ∀ s, (batches s).RouteFree) (extFree : ∀ s st, (ext s st).RouteFree)

/-- **The reading of the scheduled host at its stages.** The log of a transcript is the moves
of each stage of the body, then of the closing script. The cuts, the decoder and the exposed
values are given. `chains` is the premise that the full wire is its stages run in order. -/
def scheduledReading (chains : ∀ s, FullWireChains (facts s) s (batches s) (ext s))
    (cut : HostPosition → ℕ × ℕ)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p) :
    HostReading (H.scheduled σ facts batches ext priced hostFree extFree) :=
  HostReading.ofChain _ (fun s => stageWires (facts s) s (batches s) (ext s))
    (fun s => (batches s).closeWire) chains cut decode expose

/-- **The reading of the scheduled host obeys its laws** when its cuts are ordered inside the
stage table and every transcript of the stages before the first step decodes to the start
transcript. The stage table has one entry per stage of the body, then the closing script. -/
theorem scheduledReading_laws (chains : ∀ s, FullWireChains (facts s) s (batches s) (ext s))
    (cut : HostPosition → ℕ × ℕ)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p)
    (cut_le : ∀ p, (cut p).2 ≤ Stage.body.length + 1)
    (cut_mono : ∀ p, (cut p).1 ≤ (cut p).2)
    (chain : ∀ p q, p.next? = some q → (cut p).2 ≤ (cut q).1)
    (start : ∀ s i (l : List StageMoves),
      l.map Sigma.fst =
          (stageWires (facts s) s (batches s) (ext s) ++ [(batches s).closeWire]).take
            (cut .beforeOuter).1 →
        decode s i l = H.start s i) :
    (scheduledReading H σ facts batches ext priced hostFree extFree chains cut decode
      expose).Laws :=
  HostReading.ofChain_laws (fun s p => by simpa [stageWires] using cut_le p) cut_mono chain start

end BinaryJoltQed.Piop.Composition.Full
