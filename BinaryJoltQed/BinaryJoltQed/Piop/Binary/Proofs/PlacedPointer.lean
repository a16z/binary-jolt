import BinaryJoltQed.Piop.Binary.Defs.PlacedPointer
import BinaryJoltQed.Piop.Binary.Proofs.PointerCapacity

/-!
# The committed pointer of a placed family sits on its placement

`CommittedPointer.ofPlacement` reads its family and rectangles from `binaryRectsOf`. So the
premise `hPlaced` of the stored segments holds for it, and its family carries the requested GF
flag.

## Main statements

* `Full.Epoch1.find?_eq_some_of_binaryRectsOf`: a placed family is the family that
  `binaryRectsOf` looks up.
* `Full.Epoch1.gf_of_binaryRectsOf`: a placed family carries the requested GF flag.
* `CommittedPointer.binaryRectsOf_ofPlacement`: the placed pointer's family and rectangles are
  the placement's.
* `CommittedPointer.ofPlacement_gf`: the placed pointer's family carries the requested GF flag.
-/

noncomputable section

namespace BinaryJoltQed.Full.Epoch1

/-- **A placed family is the family that `binaryRectsOf` looks up**: the first present family
with the requested GF flag.
`crates/binary-jolt-verifier/src/stages/link/binary/descriptor.rs:617` (`RetainedShape::place`) -/
theorem find?_eq_some_of_binaryRectsOf {placement : Placement} {logT logKRam logKBytecode : ℕ}
    {entries : RecordEntries} {gf : Bool} {family : BinaryFamily} {rects : List Rect}
    (h : binaryRectsOf placement logT logKRam logKBytecode entries gf = some (family, rects)) :
    (binaryFamilies entries).find? (·.gf == gf) = some family := by
  cases hfind : (binaryFamilies entries).find? (·.gf == gf) with
  | none => simp [binaryRectsOf, hfind] at h
  | some found =>
    simp only [binaryRectsOf, hfind] at h
    revert h
    cases keccakSegmentsOn logT (placement.widths logKBytecode logKRam) entries <;> simp_all
    intro h
    obtain ⟨_, -, hsome⟩ := Option.bind_eq_some_iff.mp h
    exact (Prod.mk.inj (Option.some.inj hsome)).1

/-- **A placed family carries the requested GF flag.** -/
theorem gf_of_binaryRectsOf {placement : Placement} {logT logKRam logKBytecode : ℕ}
    {entries : RecordEntries} {gf : Bool} {family : BinaryFamily} {rects : List Rect}
    (h : binaryRectsOf placement logT logKRam logKBytecode entries gf = some (family, rects)) :
    family.gf = gf := by
  simpa using List.find?_some (find?_eq_some_of_binaryRectsOf h)

end BinaryJoltQed.Full.Epoch1

namespace BinaryJoltQed.Piop.Binary.CommittedPointer

open Interactive Verifier.Transcript

variable {O : OracleBundle} {logT : ℕ} (layout : DigitLayout logT) (placement : Full.Placement)
  (logKRam logKBytecode : ℕ) (entries : Full.Epoch1.RecordEntries) (gf : Bool)
  (hPresent : (Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf).isSome)
  (cell : O.Data → ℕ × ℕ → Bool)

/-- **The placed pointer sits on its placement**: its family and rectangles are those that the
placement gives for `gf`. This is the premise `hPlaced` of the stored segments. -/
theorem binaryRectsOf_ofPlacement :
    Full.Epoch1.binaryRectsOf placement logT logKRam logKBytecode entries gf =
      some ((ofPlacement layout placement logKRam logKBytecode entries gf hPresent cell).family,
        (ofPlacement layout placement logKRam logKBytecode entries gf hPresent cell).rects) :=
  (Option.some_get hPresent).symm

/-- **The placed pointer's family carries the requested GF flag.** -/
theorem ofPlacement_gf :
    (ofPlacement layout placement logKRam logKBytecode entries gf hPresent cell).family.gf = gf :=
  Full.Epoch1.gf_of_binaryRectsOf
    (binaryRectsOf_ofPlacement layout placement logKRam logKBytecode entries gf hPresent cell)

/-- **The placed pointer has a positive capacity.** -/
theorem ofPlacement_capacity_pos :
    0 < (ofPlacement layout placement logKRam logKBytecode entries gf hPresent
      cell).family.capacity :=
  Full.Epoch1.capacity_pos_of_binaryRectsOf
    (binaryRectsOf_ofPlacement layout placement logKRam logKBytecode entries gf hPresent cell)

end BinaryJoltQed.Piop.Binary.CommittedPointer
