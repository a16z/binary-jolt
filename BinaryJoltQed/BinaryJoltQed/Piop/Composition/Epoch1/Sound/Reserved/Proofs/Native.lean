import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Native.Proofs.Blocks

/-!
# The native certificate of the reserved reader

The five integer certificates of `Sound/Reserved/Proofs/Blocks.lean` give the integer clause
of `SheetExtraction.identitiesRelation`. The native certificate gives the other conjuncts on
the same wire. `ReservedExtraction.identities_of_blocks` needs all six. The proof assembles the
five batch blocks of `Sound/Reserved/Native/` with `ReservedNative.nativeBlock_of_blocks`.

## Main results

* `native_block` gives the native certificate at the public defaults.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction

open Spec.Epoch1 (Shape)

variable {s : Shape} (on : s.placement.integer ≠ none)

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
-- runs the outer batch, registration, the routers, memory, cycle reduction and the opening
-- after the BitZ front, with the M records in the joint batches.
/-- **The native batches of the reserved reader test the other identities.** Take a shape with
an M reservation. At the zero record pointer and the zero crossing route of
`PublicVerifier.defaultRun`, the reserved reader certifies the native identities.

Read `NativeBlock` as a round-by-round soundness tree for every instance and sheet datum. Its
initial test says that the integer clause implies the whole relation. Its node errors are
`reservedRate on`. A bad challenge has at most that probability.

The certificate is the reserved analogue of `CrossingObligations.localIdentities`.
`ReservedNative.nativeBlock_of_blocks` assembles it from five reserved blocks, as
`Obligations.localIdentities_of_blocks` does.
The integer clause supplies the M records that the slot prefix and the cycle join read
through the M provider. The fit `PathBound.reserved_fits` gives each charged challenge its row.
The premise `on` selects the reserved branch, where the reader is defined. -/
theorem native_block : NativeBlock on (fun _ => 0) UnreservedVerifier.zeroRoute :=
  ReservedNative.nativeBlock_of_blocks (ReservedNative.outerBlock on)
    (ReservedNative.reductionBlock on) (ReservedNative.bytecodeBlock on)
    (ReservedNative.slotCycleBlock on) (ReservedNative.memoryBlock on)

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction
