import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.KeccakNative
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.WholeFront
import BinaryJoltQed.Piop.Composition.Full.Interface.Host.OuterPricing
import BinaryJoltQed.Piop.Integer.Records.Defs.ProtocolSpec

/-!
# The wires of the stages before the slot registrations

Rust's `read_body` runs the stages from `commit` to `spartan.outer` in one call. This file gives
the wire of each of them at the host layout, from the library's scripts.

* `commit` reads the trace commitment. In the full protocol that is the witness message, sent
  before the wire, so the stage has no segment.
* `m.front` and `bigint.front` run the BitZ front (`frontWire`). Rust runs the same
  `verify_arithmetic_stream` at both, at the M or the Xbigint version. Without a front the stage
  runs the empty-front check or nothing, and draws nothing.
* `bigint.registration`, `keccak.native` and `keccak.ram` run the registration of the Xbigint
  class points, the native Keccak GKR and the Keccak RAM gathers.
* `spartan.outer` runs the sparse prologue of the front, the F2 point and the hosted outer batch
  (`outerWire`).

The front and the outer batch read dimensions that the shape does not list: the prime source,
the integer system, the exponent schedule and the shared ticks of the front, and the sparse
prologue's draw count and the outer members. The layout takes them as inputs (`FrontInputs`,
`OuterInputs`), as it takes M's bridge view.

## Main definitions

* `FrontInputs`, `frontWire`: the BitZ front.
* `registrationWire`, `keccakNativeWire`, `keccakRamWire`: the Xbigint registration and the two
  Keccak exchanges before Spartan.
* `OuterInputs`, `outerWire`: Spartan's outer stage.

## Main results

* `registrationWire_exactlyPricedBy`, `keccakNativeWire_exactlyPricedBy`,
  `keccakRamWire_exactlyPricedBy`: these three stages draw exactly their ledger rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor Hosted
open Verifier.Transcript (F128)
open Ledger.Epoch1 (coordinates)
open Ledger.Full (FullShape)
open Integer (PrimeSource IntegerSystem ExponentSchedule LeafSources)
open Integer.Records (sparseDrawProtocolSpec)

/-- **The inputs of the BitZ front that the shape does not list.**
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`) -/
structure FrontInputs where
  /-- The protocol of each shared tick of the forest and the Keccak GKR. -/
  shared : ℕ → ℕ → OracleProtocolSpec
  /-- The prime source of the prime phase. -/
  source : PrimeSource
  /-- The integer system of the argument modulo $q$. -/
  system : IntegerSystem
  /-- The leaf sources of the exponent forest. -/
  sources : LeafSources
  /-- The split values that the prover sends when the plan has no forest. -/
  splits : ℕ
  /-- The exponent schedule, when the plan has a forest. -/
  schedule : Option (ExponentSchedule system.logBits)

/-- **The wire of the BitZ front**, at `m.front` and `bigint.front`. With a front, the prime
phase, the argument modulo $q$, then the auxiliary payload and the forest, the forest in shared
ticks with the Keccak GKR when both exist (`wholeFrontProtocolSpec`), or the split values when
the plan has no forest (`optionalForestFrontProtocolSpec`). Without a front, nothing.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:126-149` (`read_body`),
`crates/binary-jolt-verifier/src/bitz/front.rs:430` (`verify_exponent`) -/
def frontWire (full : FullShape) (front : FrontInputs) : OracleProtocolSpec :=
  if full.front.isSome then
    match front.schedule with
    | some schedule => wholeFrontProtocolSpec Piop.Keccak.Concrete.ghashParams front.shared
      full.keccak front.source front.system schedule front.sources
    | none =>
      optionalForestFrontProtocolSpec front.source front.system front.sources front.splits none
  else OracleProtocolSpec.done

/-- **The wire of `bigint.registration`**: the class points, then the gather coefficients, when
an Xbigint class is occupied.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:153-173` (`read_body`) -/
def registrationWire (full : FullShape) : OracleProtocolSpec :=
  match full.bigint with
  | some records => bigintRegistrationProtocolSpec (coordinates (bigintPointGroups records))
    (records.endpoints + 2 * records.classes.length)
  | none => OracleProtocolSpec.done

/-- **The wire of `keccak.native`**: the native Keccak GKR exchange, when Keccak is occupied and
the GKR does not run in the front's shared ticks.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:174-177` (`read_body`) -/
def keccakNativeWire (full : FullShape) : OracleProtocolSpec :=
  match full.keccak with
  | some keccak => if full.sharedTicks then OracleProtocolSpec.done
    else keccakNativeProtocolSpec Piop.Keccak.Concrete.ghashParams keccak
  | none => OracleProtocolSpec.done

/-- **The wire of `keccak.ram`**: the RAM gather coefficients, when Keccak is occupied.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:178` (`read_body`) -/
def keccakRamWire (full : FullShape) : OracleProtocolSpec :=
  match full.keccak with
  | some keccak => keccakRamProtocolSpec (2 + keccak.partitions.length)
  | none => OracleProtocolSpec.done

/-- **The inputs of Spartan's outer stage that the shape does not list.**
`crates/binary-jolt-verifier/src/verifier/outer.rs:63` (`verify_batch`) -/
structure OuterInputs where
  /-- The coefficients of the front's sparse prologue. -/
  sparseDraws : ℕ
  /-- The members of the hosted outer batch. -/
  members : List MemberShape

/-- **The wire of `spartan.outer`**: the front's sparse prologue when a front exists, the F2
point, then the hosted outer batch.
`crates/binary-jolt-verifier/src/verifier/outer.rs:53` (`verify_outer_with_products`) -/
def outerWire (full : FullShape) (outer : OuterInputs) : OracleProtocolSpec :=
  (if full.front.isSome then sparseDrawProtocolSpec outer.sparseDraws
    else OracleProtocolSpec.done).append fun _ =>
    OracleProtocolSpec.challenge (Fin (coordinates full.base.f2Groups) → F128)
      (hostProtocolSpec (outerShape full.base.logT) outer.members)

/-- **The Xbigint registration draws exactly its ledger rows.** -/
theorem registrationWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy full.registrationEvents (registrationWire full) := by
  unfold FullShape.registrationEvents registrationWire
  cases full.bigint with
  | none => exact exactlyPricedBy_done
  | some records => exact bigintRegistration_exactlyPricedBy records

/-- **The native Keccak exchange draws exactly its ledger rows**, none in shared ticks. -/
theorem keccakNativeWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy ((full.keccak.map fun shape =>
      if full.sharedTicks then [] else shape.nativeEvents).getD []) (keccakNativeWire full) := by
  unfold keccakNativeWire
  cases full.keccak with
  | none => exact exactlyPricedBy_done
  | some keccak =>
    cases full.sharedTicks
    · exact keccakNative_exactlyPricedBy_ghash keccak
    · exact exactlyPricedBy_done

/-- **The Keccak RAM gathers draw exactly their ledger rows.** -/
theorem keccakRamWire_exactlyPricedBy (full : FullShape) :
    ExactlyPricedBy ((full.keccak.map Ledger.Full.KeccakShape.ramEvents).getD [])
      (keccakRamWire full) := by
  unfold keccakRamWire
  cases full.keccak with
  | none => exact exactlyPricedBy_done
  | some keccak => exact keccakRam_exactlyPricedBy keccak

end BinaryJoltQed.Piop.Composition.Full
