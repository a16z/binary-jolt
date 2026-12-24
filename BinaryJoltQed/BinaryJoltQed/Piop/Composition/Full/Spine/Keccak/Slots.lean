import BinaryJoltQed.Piop.Composition.Full.Spine.Gated
import BinaryJoltQed.Piop.Composition.Full.Spine.KeccakDraws

/-!
# Xkeccak in the add-on slots

Xkeccak has two exchanges, and the slots place its parts around them.

* Before `spartan.outer` (stages `keccakNative` and `keccakRam`): the native chain, with the
  Keccak GKR, then the draw of one coefficient per RAM endpoint
  (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:176`,
  `verify_native_stream` and `register_ram`). Its result is the `KeccakRamDraw`.
* `spartan.outer`: no member. Rust passes no Keccak claim to the outer batch
  (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:183`,
  `verify_outer_with_products`).
* `router.slots`: the two RAM gathers of the draw, pre-state first, which no provider of
  `router.cycles` reads (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:178`,
  `register_ram`). So Xkeccak has no provider, and source agreement holds with no premise.
* Before `memory.bytecode` (stage `keccakRecords`): each occupied partition's record link draw
  and the address the prover sends after it
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:119`, `draw_records`).
* `memory.bytecode` and `reduce.cycles`: the partitions' early members and their tensor claims.
* Nothing runs at the other two positions, and Xkeccak exports no value after `router.cycles`.

`gatedContents` empties all of it where the Xkeccak flag is off or the Keccak family has no
records: Rust builds the Keccak chain only when the header has Keccak port tables
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:114`).

## What the slots cannot compute

The host objects leave the transcript, the draws and the committed data abstract. So
`KeccakParts` takes as fields the parts that no module defines over them: the two exchanges as
scripts, the early members and their tensor claims, the advice term, the port ids, the ledger
rows and the component's relation.

## Main definitions

* `ramRegistrations`: the RAM gathers of a draw, each read by no provider.
* `KeccakParts`: what the slots read from the host and the parts no module defines.
* `KeccakParts.contents`, `KeccakParts.semantics`, `KeccakParts.slots`: the Xkeccak contents,
  its identities, and Xkeccak as an `ExtensionSlots` value.

## Main statements

* `KeccakParts.slots_cycleProviders`: Xkeccak gives `router.cycles` no provider.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape)
open Schedule (Addon familyOccupied)
open Verifier.Transcript (F128)
open Router.Slots.Virtual (RamSources)
open Reduce.Ports (HostedClaim)

/-- **The Keccak RAM gathers of `router.slots`**, pre-state first, each read by no provider.
Without RAM endpoints there is no gather.

`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:178` (`register_ram`) -/
def ramRegistrations {O : OracleBundle} {logT : ℕ} (sources : RamSources O) :
    Option KeccakRamDraw → GatherRegistrations O logT
  | none => .nil
  | some d => ⟨(d.gathers sources).map (⟨·, false⟩), [], by simp [List.filter_map]⟩

/-- **No provider reads a Keccak RAM gather.** -/
theorem ramRegistrations_providers {O : OracleBundle} {logT : ℕ} (sources : RamSources O)
    (d : Option KeccakRamDraw) : (ramRegistrations (logT := logT) sources d).providers = [] := by
  cases d <;> rfl

/-- **What the Xkeccak slots read from the host, and the parts no module defines.**

Read the fields in four groups.
* The committed RAM sources that the RAM gathers read: `ramSources`.
* The exchange before `spartan.outer`: `native`, with its spec. It runs the native chain, the
  Keccak GKR and the routing finish, then draws the RAM coefficients. No module writes it as a
  script over the host's transcript.
* The exchange before `memory.bytecode`: `links`, with its spec and its result `Recorded`. It
  draws each partition's record link and receives the address. `portAddresses` reads the
  addresses from it, `earlyMembers` the members of `memory.bytecode` and `cycleClaims` their
  tensor claims.
* The advice term, the port ids, the ledger rows and the component's relation `Relation`. -/
structure KeccakParts (H : HostObjects) where
  /-- The RAM sources of the committed data that the RAM gathers read. -/
  ramSources : (s : Shape) → RamSources (H.Bundle s)
  /-- The protocol spec of the native chain and the RAM draw. -/
  nativeSpec : Shape → OracleProtocolSpec
  /-- Every challenge of the native chain is a uniform draw. -/
  nativeUniform : ∀ s, Choreo.HasUniformChallenges (nativeSpec s)
  /-- **The exchange before `spartan.outer`**: the native chain, the Keccak GKR, the routing
  finish and the RAM coefficients, with the RAM draw as result. `nativeChain` (`Chain.lean`)
  is this chain as a script, with result the draw only. The field stays because the exchange
  also returns the host's transcript after the chain, and `HostObjects.Transcript` has no
  update that a script could compute.
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:176` -/
  native : (s : Shape) → H.Instance s → H.Transcript s → H.Draws s .beforeOuter →
    StageExchange (H.Bundle s) (H.Route s) (Option KeccakRamDraw × H.Transcript s) (nativeSpec s)
  /-- The result of the record link exchange. -/
  Recorded : Shape → Type
  /-- The protocol spec of the record link exchange. -/
  linkSpec : Shape → OracleProtocolSpec
  /-- Every challenge of the record link exchange is a uniform draw. -/
  linkUniform : ∀ s, Choreo.HasUniformChallenges (linkSpec s)
  /-- **The exchange before `memory.bytecode`**: each partition's record link draw, then its
  address.
  `crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:194` (`draw_records`) -/
  links : (s : Shape) → H.Instance s → H.Transcript s → H.Draws s .bytecode →
    StageExchange (H.Bundle s) (H.Route s) (Recorded s × H.Transcript s) (linkSpec s)
  /-- The early port addresses, one per partition, from the record link exchange. -/
  portAddresses : (s : Shape) → Recorded s → List (H.PortAddress s)
  /-- **The partitions' early members of `memory.bytecode`.**
  `crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:368` (`early_members`) -/
  earlyMembers : (s : Shape) → H.Instance s → Option KeccakRamDraw → Recorded s →
    H.Draws s .bytecode → List (HostedClaim (H.Bundle s))
  /-- The early members' tensor claims over the table of `reduce.cycles`. -/
  cycleClaims : (s : Shape) → (i : H.Instance s) → Option KeccakRamDraw → Recorded s →
    H.Draws s .reduce → List (Reduce.Cycles.TensorClaim (H.table s))
  /-- **The Keccak term of the advice coverage equation** at a cycle point: the partitions'
  flag link counts.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:19`
  (`check_port_advice_coverage`) -/
  adviceCount : (s : Shape) → H.Instance s → (H.Bundle s).Data → (Fin s.core.logT → F128) → F128
  /-- The Keccak port families. -/
  portIds : Shape → List Ports.PortId
  /-- The ledger rows of the native chain and the RAM draw. -/
  nativeEvents : Shape → List Ledger.Full.Event
  /-- The ledger rows of the record link draws. -/
  linkEvents : Shape → List Ledger.Full.Event
  /-- The relation of the Keccak component on the committed data: each record's post-state is
  the Keccak-f permutation of its pre-state, and the RAM reads and writes are the records'. -/
  Relation : (s : Shape) → H.Instance s → (H.Bundle s).Data → Prop

namespace KeccakParts

variable {H : HostObjects} (C : KeccakParts H)

/-- **The Xkeccak slot contents where its flag is on and the Keccak family has records.** -/
def contents : SlotContents H where
  spec s
    | .beforeOuter => C.nativeSpec s
    | .beforeSlots => OracleProtocolSpec.done
    | .afterCycles => OracleProtocolSpec.done
    | .beforeBytecode => C.linkSpec s
  specUniform s
    | .beforeOuter => C.nativeUniform s
    | .beforeSlots => inferInstance
    | .afterCycles => inferInstance
    | .beforeBytecode => C.linkUniform s
  Early _ := Option KeccakRamDraw
  beforeOuter s i t v := C.native s i t v
  outerMembers _ _ _ _ := []
  Registered _ := Unit
  beforeSlots _ _ _ t _ := .skip ((), t)
  closingDraw _ _ := none
  registrations s _ e _ := ramRegistrations (C.ramSources s) e
  adviceCount := C.adviceCount
  portIds := C.portIds
  Certified _ := Unit
  afterCycles _ _ _ _ t _ := .skip ((), t)
  cycleExports _ _ := []
  Recorded := C.Recorded
  beforeBytecode s i _ _ _ t v := C.links s i t v
  portAddresses := C.portAddresses
  bytecodeMembers s i e _ _ r v := C.earlyMembers s i e r v
  cycleClaims s i e _ _ r v := C.cycleClaims s i e r v
  events s
    | .beforeOuter => C.nativeEvents s
    | .beforeSlots => []
    | .afterCycles => []
    | .beforeBytecode => C.linkEvents s

/-- **Replay of Xkeccak (unproved).** Where Xkeccak is on, the core identities and the relation of
the Keccak component make the Keccak steps valid on the decoded run. No module proves it, as for
the other add-ons (`CarrylessParts.semantics`). -/
def Replay : Prop :=
  ∀ s, Addon.xkeccak.enabled s.configuration = true → ∀ i d, H.CoreIdentities s i d →
    C.Relation s i d → AddonStepValid H.sup .xkeccak (H.semantic s i d) (H.decodeRun s i d)

/-- **The identities of Xkeccak**: where Xkeccak is on, the relation of the Keccak component
holds on the committed data. `replay` is the unproved `Replay`. -/
def semantics
    (replay : C.Replay) :
    ExtensionSemantics H where
  addon := .xkeccak
  Identities s i d := Addon.xkeccak.enabled s.configuration = true → C.Relation s i d
  identities_of_disabled _ _ _ off on := absurd (off.symm.trans on) Bool.false_ne_true
  replay s on i d core ids := replay s on i d core (ids on)

/-- **Where the Xkeccak slots run**: Xkeccak is on and the Keccak family has records. The stages
`keccakNative`, `keccakRam` and `keccakRecords` run only there.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:114` -/
def runs (s : Shape) : Bool :=
  Addon.xkeccak.enabled s.configuration && familyOccupied s .keccak

/-- **Xkeccak as add-on slots.** Its contents are `contents` where the slots run (`runs`) and
nothing elsewhere. -/
def slots
    (replay : C.Replay) :
    ExtensionSlots H where
  semantics := C.semantics replay
  contents := gatedContents runs C.contents
  disabled_empty s off := gatedContents_empty _ C.contents s <| by
    rw [runs, show Addon.xkeccak.enabled s.configuration = false from off, Bool.false_and]

/-- **Xkeccak gives `router.cycles` no provider.** Its RAM gathers are read by `router.slots`
only, so the cycle join reads nothing of Xkeccak. -/
theorem slots_cycleProviders
    (replay : C.Replay)
    (s : Shape) (i : H.Instance s) (e : (C.slots replay).contents.Early s)
    (r : (C.slots replay).contents.Registered s) :
    (C.slots replay).contents.cycleProviders s i e r = [] := by
  simp only [slots, SlotContents.cycleProviders, registeredProviders, gatedContents]
  split
  · exact ramRegistrations_providers _ _
  · rfl

end KeccakParts

end BinaryJoltQed.Piop.Composition.Full.Spine
