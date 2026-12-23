import BinaryJoltQed.Piop.Composition.Full.Program.DecodedReplay
import BinaryJoltQed.Spec.Full.Proofs.Registration

/-!
# The placed widths of an admitted instance

The committed replay reads the frame at the widths of the placed header `placedAt s placed frame`.
`familyReplayedOnAccept_of_identities` takes five facts about those widths.

* `ram`, `bytecode`: the frame's RAM and program-table exponents are the sums of the widths.
* `checked`, `admissible`: the widths pass the per-width checks and the layout check.
* `dims`: the trace, RAM and program-table exponents are in range.

This module derives all five from the instance and the placement `placed : s.core.Placed`. It
restates the base family's replay premise with them (`familyReplayedOnAccept_of_instance`).

## The frame's own widths

The frame carries widths of its own, `frame.widths`. The replay never needs them to equal the
placed widths. It reads only their sum, the RAM exponent. Rust agrees: every statement check
takes the exponent `log_K_ram` alone, never a split into chunks. The frame's sum is the shape's
RAM exponent (`Instance.ramExponent`). The placed widths sum to it as well (`LayoutFacts`).

## The placement

`s.core.Placed` is the epoch-1 placement check of the shape's projection `s.core`. Rust checks
the full placement instead: it selects it from the records (`with_retained_layout`). Nothing in
`Instance` or `Shape.Admitted` gives the epoch-1 check of the projection. So `placed` stays a
premise. Under a configuration with an add-on, the projection need not pass it.

## Main statements

* `placedAt_layoutFacts`: the placed widths pass the layout facts at the shape's exponents.
* `frame_logKRam_placedAt`, `frame_logKBytecode_placedAt`: the frame's exponents are the sums of
  the placed widths.
* `admitted_trace`: an admitted shape has a trace exponent from 1 to 31.
* `placedAt_exponentRange`: the placed widths are in the exponent range.
* `familyReplayedOnAccept_of_instance`: the base family's replay premise at an instance.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Program

open BinaryJoltQed.Full (fullSet BaseConfiguration InstructionSet)
open BinaryJoltQed.Full.InstructionSet (CodeAt)
open BinaryJoltQed.Protocol.Tables (logKRam logKBytecode)
open BinaryJoltQed.Piop.Memory.Image (ImagePoint)
open BinaryJoltQed.Spec.Full.Epoch1 (Frame ValidMetadata Shape CommittedSource AdviceBytes
  memoryOf Instance CommittedOracle)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {s : Shape}

/-! ### The widths -/

/-- **The placed widths pass the layout facts.** The widths of the placed header pass Rust's
per-width checks and the layout check. They sum to the shape's RAM and program-table exponents.

The placement check `s.core.Placed` holds at every final PC. Its layout clause is this fact.
`crates/binary-jolt-verifier/src/statement.rs:603` (`check_header_geometry`) -/
theorem placedAt_layoutFacts (placed : s.core.Placed) (frame : Frame) :
    Verifier.LayoutFacts s.logKBytecode s.logKRam.toNat (placedAt s placed frame).widths :=
  (placed.2 frame.finalPc).2.1

/-- **The frame's RAM exponent is the sum of the placed widths.** The instance fixes the frame's
RAM exponent to the shape's, and the placed widths sum to the shape's.

Rust's statement checks read the RAM exponent alone, so the frame's split into chunks is free.
`crates/binary-jolt-verifier/src/statement.rs:496` (`check_layout`) -/
theorem frame_logKRam_placedAt {I : InstructionSet} {oracle : CommittedOracle I}
    (inst : Instance I oracle s) (placed : s.core.Placed) :
    inst.frame.logKRam = logKRam (placedAt s placed inst.frame).widths :=
  inst.ramExponent.trans (placedAt_layoutFacts placed inst.frame).2.2.1.symm

/-- **The frame's program-table exponent is the sum of the placed widths.** The instance fixes
it to the shape's, and the placed widths sum to the shape's.
`crates/binary-jolt-verifier/src/statement.rs:496` (`check_layout`) -/
theorem frame_logKBytecode_placedAt {I : InstructionSet} {oracle : CommittedOracle I}
    (inst : Instance I oracle s) (placed : s.core.Placed) :
    inst.frame.logKBytecode = logKBytecode (placedAt s placed inst.frame).widths :=
  inst.bytecodeExponent.trans (placedAt_layoutFacts placed inst.frame).2.2.2.symm

/-- **An admitted shape has a trace exponent from 1 to 31.** The registration admits the trace
exponent. A valid registration's trace mask lies within the exponents from 1 to 31.
`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:140`
(`RegistrationDescriptor::validate_dimensions`) -/
theorem admitted_trace (admitted : s.Admitted) :
    1 ≤ s.logT ∧ s.logT ≤ _root_.BinaryJoltQed.Full.logTMax := by
  have trace := admitted.dimensions.1
  simp only [_root_.BinaryJoltQed.Full.Epoch1.Registration.traceAdmitted, Bool.and_eq_true,
    decide_eq_true_eq] at trace
  obtain ⟨high, contains⟩ := trace
  have valid := admitted.registration
  simp only [_root_.BinaryJoltQed.Full.Epoch1.Registration.Valid,
    _root_.BinaryJoltQed.Full.Epoch1.Registration.valid, Bool.and_eq_true] at valid
  have sizes := valid.1.1.1.1.2
  simp only [_root_.BinaryJoltQed.Full.SizeMasks.valid, _root_.BinaryJoltQed.Full.maskWithin,
    Bool.and_eq_true, beq_iff_eq] at sizes
  rw [← sizes.1.1.1.1.1.2] at contains
  simp only [_root_.BinaryJoltQed.Full.maskContains, Bool.and_eq_true, decide_eq_true_eq,
    Nat.testBit_land] at contains
  have allowed : _root_.BinaryJoltQed.Full.maskContains
      (_root_.BinaryJoltQed.Full.exponentMask 1 _root_.BinaryJoltQed.Full.logTMax) s.logT =
        true := by
    simp only [_root_.BinaryJoltQed.Full.maskContains, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨contains.1, contains.2.2⟩
  rw [_root_.BinaryJoltQed.Full.maskContains_exponentMask
    (by simp [_root_.BinaryJoltQed.Full.logTMax])] at allowed
  exact ⟨allowed.1, high⟩

/-- **The placed widths are in the exponent range.** The trace exponent is from 1 to 32, the RAM
exponent from 5 to 32, and the program-table exponent from 1 to 28.

The trace bound is `admitted_trace`. The other two read the shape's exponents, which the placed
widths sum to (`placedAt_layoutFacts`).
`crates/binary-jolt-verifier/src/statement.rs:496` (`check_layout`) -/
theorem placedAt_exponentRange (admitted : s.Admitted) (placed : s.core.Placed) (frame : Frame) :
    Protocol.ExponentRange s.logT (placedAt s placed frame).widths := by
  obtain ⟨-, -, ram, bytecode⟩ := placedAt_layoutFacts placed frame
  have trace := admitted_trace admitted
  obtain ⟨low, exponents⟩ := admitted.layout
  simp only [_root_.BinaryJoltQed.Full.layoutExponentsAdmitted, Bool.and_eq_true,
    decide_eq_true_eq] at exponents
  simp only [_root_.BinaryJoltQed.Full.minLogRam, _root_.BinaryJoltQed.Full.maxLogBytecode,
    _root_.BinaryJoltQed.Full.maxLogKRam, _root_.BinaryJoltQed.Full.logTMax] at low exponents trace
  refine ⟨⟨trace.1, by omega⟩, ⟨?_, ?_⟩, ⟨?_, ?_⟩⟩ <;> omega

/-! ### The base family at an instance -/

/-- **The base family's replay premise at an admitted instance.** This is
`familyReplayedOnAccept_of_identities` at the instance's frame. The widths facts come from the
instance and the placement. The key's names and extent come from `Instance.keyMatches`.

Why each premise is there:
* `placed`: the epoch-1 placement check of the shape's projection. No field of `Instance` gives
  it, so it stays.
* `committed`: the instance's program is the committed table of `key`.
* `base`, `scope`, `codeBytes`, `sheets`, `onAccept`: as in `familyReplayedOnAccept_of_identities`.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
theorem familyReplayedOnAccept_of_instance {I : InstructionSet} {oracle : CommittedOracle I}
    (inst : Instance I oracle s) (base : BaseConfiguration s.configuration)
    (scope : s.configuration.InScope = true) (placed : s.core.Placed)
    {bytes : AdviceBytes s.adviceRegion} {run : RunView s} {key : ValidMetadata s.configuration}
    (committed : s.index = .committed key)
    {ramExponent : ℕ} {fits : key.imageStart.toNat + 2 ^ key.logImageWords ≤ 2 ^ ramExponent}
    {table : CommittedTable (StaticShape.ofKey key)} {Accepts : Prop}
    {imageInput : ImagePoint (committedImageShape key ramExponent fits) × F128}
    (codeBytes : ∀ source : CommittedSource (fullSet s.configuration),
      EncodesSource key table source → ∀ pc i, source.code pc = some i →
        CodeAt (inst.frame.ramImage (memoryOf s.adviceRegion source.imageWord bytes)) pc i)
    (sheets : (placedAt s placed inst.frame).Sheets)
    (onAccept : IdentitiesOnAccept placed inst.frame bytes run key
      (inst.keyMatches key committed).1 (frame_logKRam_placedAt inst placed)
      (frame_logKBytecode_placedAt inst placed) table Accepts sheets) :
    FamilyReplayedOnAccept ⟨.base, rfl⟩ inst.frame run key ramExponent fits table Accepts
      imageInput :=
  familyReplayedOnAccept_of_identities base scope placed (inst.keyMatches key committed).1
    (inst.keyMatches key committed).2 (frame_logKRam_placedAt inst placed)
    (frame_logKBytecode_placedAt inst placed) (placedAt_exponentRange inst.admitted placed _)
    (placedAt_layoutFacts placed inst.frame).1 (placedAt_layoutFacts placed inst.frame).2.1
    codeBytes sheets onAccept

end BinaryJoltQed.Piop.Composition.Full.Program
