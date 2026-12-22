import BinaryJoltQed.Piop.Composition.Full.Interface.Exchange
import BinaryJoltQed.Piop.Composition.Full.Interface.Semantics
import BinaryJoltQed.Piop.Ports.Defs.Id
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Family
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Members
import BinaryJoltQed.Piop.Router.Cycles.Defs.Join

/-!
# What an add-on puts into the verifier

An add-on acts at fixed places of the verifier. At some places it runs a short exchange of its
own. At others it puts members, gathers, providers or claims into a shared batch. This file
lists those places as the fields of `SlotContents`. `ExtensionSlots` adds the add-on's meaning
and the rule that a disabled add-on fills nothing.

The exchanges run in this order. Each returns a value that later fields read, together with
the transcript after it. The host's next view continues from that transcript, so all values of
one honest run come from one execution.

1. `beforeOuter` returns `Early`: Xbigint's registration and Keccak's GKR stream.
2. `beforeSlots` returns `Registered`: the gather registrations of M, Zbc, Xgf128 and Zicclsm.
3. `afterCycles` returns `Certified`: the pointer certificate, the Xbigint record phase, and the
   binary product counts and column claims.
4. `beforeBytecode` returns `Recorded`: the record phases of Keccak, Zbc and Xgf128.

Each exchange runs over the spec `spec s p`, fixed by the shape and the position. Three typed
projections hand values to the host: `closingDraw` from `Registered`, `cycleExports` from
`Certified` and `portAddresses` from `Recorded`.

## Which add-on fills which field

The table lists the fields each add-on fills. A dash means the field stays empty or zero. The
citations below the table give the Rust place of every filled entry.

| field | M | Zicclsm | Zbc | Xgf128 | Xkeccak | Xbigint |
|---|---|---|---|---|---|---|
| `beforeOuter` | - | - | - | - | (a) | (b) |
| `outerMembers` | (c) | - | (d) | (d) | - | (c) |
| `beforeSlots` | (e) | (f) | (g) | (g) | - | - |
| `gathers` | - | (h) | - | - | (i) | (j) |
| `cycleProviders` | (k) | (k) | (k) | (k) | - | (l) |
| `adviceCount` | (m) | - | (m) | (m) | (m) | (m) |
| `portIds` | - | (n) | - | - | (o) | (p) |
| `closingDraw` | (w) | (w) | (w) | (w) | - | - |
| `afterCycles` | (q) | - | (x) | (x) | - | (q) |
| `cycleExports` | - | - | (x) | (x) | - | (q) |
| `portAddresses` | - | - | - | - | (y) | - |
| `beforeBytecode` | - | - | (r) | (r) | (s) | - |
| `bytecodeMembers` | (t) | - | (t) | (t) | (t) | (t) |
| `cycleClaims` | (u) | - | (u) | (u) | (u) | (u) |
| `events` | (v) | (v) | (v) | (v) | (v) | (v) |

* (a) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:159`
  (`verify_native_stream`) and `:161` (`register_ram`).
* (b) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:150`
  (`RegisteredBigint::register`).
* (c) `crates/binary-jolt-verifier/src/verifier/outer.rs:74` (`SparsePrologue::verify`). The
  front of M, or of Xbigint when it is on, adds the sparse prologue members.
* (d) `crates/binary-jolt-verifier/src/verifier/outer.rs:53` (`gf::rounds`).
* (e) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:183` (`register_integer`).
* (f) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:212` (`ValuePoint::draw`)
  and `:216` (`register`).
* (g) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:191`
  (`RegisteredProduct::register`).
* (h) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:219` (`prefix_claim`).
* (i) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:202`
  (`OffsetGather::prefix_claim`).
* (j) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:199` (`prefix_claims`).
* (k) `crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`).
* (l) `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:431`
  (`RegisteredBigint::cycle_member`).
* (m) `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:19`
  (`check_port_advice_coverage`).
* (n) `crates/binary-jolt-verifier/src/statement.rs:844` (`port_families`).
* (o) `crates/binary-jolt-verifier/src/statement/keccak.rs:92` (`keccak_ports`).
* (p) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:224` (`bigint_placement`).
* (q) `crates/binary-jolt-verifier/src/grinding.rs:463` (`PhaseTable::from_statement_schedule`).
  M draws the pointer certificate, and Xbigint draws its record phase.
* (r) `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:127` (`prepare`).
* (s) `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106` (`draw_records`).
* (t) `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:171` (`verify`). The host
  members come in the order Keccak, M, binary products, Xbigint, then the ports.
* (u) `crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs:225`
  (`FamilyTerminalPlan::compile`).
* (v) `crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`).
* (w) `crates/binary-jolt-verifier/src/grinding.rs:125` (`PlanEntry::binary_gathers`) and
  `crates/binary-jolt-verifier/src/grinding/phase.rs:130` (`straddle_gather`). The last
  registering add-on draws the lane pair and slot multipliers. The shape decides which it is.
* (x) `crates/binary-jolt-verifier/src/verifier/lanes.rs:476` (`RouterSession::cycle_batch`)
  and `:483` (`column_claim`). Each product reads its count and reduces its columns.
* (y) `crates/binary-jolt-verifier/src/verifier/memory/stream.rs:141` (`LateInputs`). The
  Keccak addresses feed the shared port preparation.

Zicclsm's members in `memory.bytecode` and `reduce.ports` come from the shared port families,
so it reaches them through `portIds` only.

## Main definitions

* `SlotContents`: the exchanges, members, gathers, providers and claims of an add-on.
* `EmptySlots`: an add-on fills nothing at a shape.
* `ExtensionSlots`: the add-on's meaning, its contents, and the rule for a disabled add-on.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Spec.Full.Epoch1 (Shape)
open Reduce.Ports (HostedClaim)
open Router.Slots.Virtual (RoutedGather)
open Router.Cycles.Join (Provider)
open Verifier.Transcript (F128)


/-- **What an add-on puts into the verifier, relative to the host `H`.** Every field reads the
shape `s` and the public instance. Later fields also read the results of earlier exchanges and
the values the host exposes at their position.

Read the exchanges as functions of the transcript `t` and the host view before them. Each
returns its result with the transcript after it. The spec of each exchange is `spec s p`, so it
depends only on the shape and the position. A route steers the honest prover of each exchange.
The contents read only the host's objects, so a host whose verifier is built from them is not
defined in terms of itself.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:71` (`read_body`) -/
structure SlotContents (H : HostObjects) where
  /-- The protocol spec of the exchange at each position. -/
  spec : Shape → ExchangePosition → OracleProtocolSpec
  /-- **Every challenge of each spec is a uniform draw.** Each exchange value also carries this
  fact, but the schedule needs it before any instance exists. It builds the wire from the spec
  alone. -/
  specUniform : ∀ s p, Choreo.HasUniformChallenges (spec s p)
  /-- The result of the exchange before `spartan.outer`. -/
  Early : Shape → Type
  /-- The exchange before `spartan.outer`. -/
  beforeOuter : (s : Shape) → H.Instance s → H.Transcript s → H.Draws s .beforeOuter →
    StageExchange (H.Bundle s) (H.Route s) (Early s × H.Transcript s) (spec s .beforeOuter)
  /-- The members of `spartan.outer`. -/
  outerMembers : (s : Shape) → H.Instance s → Early s → H.Draws s .outer →
    List (HostedClaim (H.Bundle s))
  /-- The result of the exchange before `router.slots`. -/
  Registered : Shape → Type
  /-- The exchange before `router.slots`. -/
  beforeSlots : (s : Shape) → H.Instance s → Early s → H.Transcript s →
    H.Draws s .beforeSlots →
    StageExchange (H.Bundle s) (H.Route s) (Registered s × H.Transcript s)
      (spec s .beforeSlots)
  /-- The lane pair and slot multipliers, when this add-on closes the gather. -/
  closingDraw : (s : Shape) → Registered s → Option (H.ClosingDraw s)
  /-- The gathers of `router.slots` that no provider owns. -/
  gathers : (s : Shape) → H.Instance s → Early s → Registered s →
    List (RoutedGather (H.Bundle s))
  /-- The providers of `router.cycles`. -/
  cycleProviders : (s : Shape) → H.Instance s → Early s → Registered s →
    List (Provider (H.Bundle s) s.core.logT)
  /-- The add-on's term of the advice coverage equation at a cycle point. -/
  adviceCount : (s : Shape) → H.Instance s → (H.Bundle s).Data → (Fin s.core.logT → F128) → F128
  /-- The port families of the add-on. -/
  portIds : Shape → List Ports.PortId
  /-- The result of the exchange after `router.cycles`. -/
  Certified : Shape → Type
  /-- The exchange after `router.cycles`. -/
  afterCycles : (s : Shape) → H.Instance s → Early s → Registered s → H.Transcript s →
    H.Draws s .afterCycles →
    StageExchange (H.Bundle s) (H.Route s) (Certified s × H.Transcript s)
      (spec s .afterCycles)
  /-- The post-cycle values that the host reads from the add-on. -/
  cycleExports : (s : Shape) → Certified s → List (H.CycleExport s)
  /-- The result of the exchange before `memory.bytecode`. -/
  Recorded : Shape → Type
  /-- The exchange before the batch of `memory.bytecode`. -/
  beforeBytecode : (s : Shape) → H.Instance s → Early s → Registered s → Certified s →
    H.Transcript s → H.Draws s .bytecode →
    StageExchange (H.Bundle s) (H.Route s) (Recorded s × H.Transcript s)
      (spec s .beforeBytecode)
  /-- The early port addresses that the shared port preparation reads. -/
  portAddresses : (s : Shape) → Recorded s → List (H.PortAddress s)
  /-- The members of `memory.bytecode`. -/
  bytecodeMembers : (s : Shape) → H.Instance s → Early s → Registered s → Certified s →
    Recorded s → H.Draws s .bytecode → List (HostedClaim (H.Bundle s))
  /-- The tensor claims of `reduce.cycles`. -/
  cycleClaims : (s : Shape) → (i : H.Instance s) → Early s → Registered s → Certified s →
    Recorded s → H.Draws s .reduce → List (Reduce.Cycles.TensorClaim (H.table s i))
  /-- The ledger rows of the exchange at each position, in transcript order. -/
  events : Shape → ExchangePosition → List Ledger.Full.Event

/-- **The add-on fills nothing at the shape `s`.** Every exchange has the empty spec and is the
empty one. Every list is empty, nothing closes the gather, and the advice term is zero. -/
structure EmptySlots {H : HostObjects} (c : SlotContents H) (s : Shape) : Prop where
  spec : ∀ p, c.spec s p = OracleProtocolSpec.done
  beforeOuter : ∀ i t v, (c.beforeOuter s i t v).Skips
  outerMembers : ∀ i e v, c.outerMembers s i e v = []
  beforeSlots : ∀ i e t v, (c.beforeSlots s i e t v).Skips
  closingDraw : ∀ r, c.closingDraw s r = none
  gathers : ∀ i e r, c.gathers s i e r = []
  cycleProviders : ∀ i e r, c.cycleProviders s i e r = []
  adviceCount : ∀ i d r, c.adviceCount s i d r = 0
  portIds : c.portIds s = []
  afterCycles : ∀ i e r t v, (c.afterCycles s i e r t v).Skips
  cycleExports : ∀ x, c.cycleExports s x = []
  beforeBytecode : ∀ i e r x t v, (c.beforeBytecode s i e r x t v).Skips
  portAddresses : ∀ x, c.portAddresses s x = []
  bytecodeMembers : ∀ i e r x y v, c.bytecodeMembers s i e r x y v = []
  cycleClaims : ∀ i e r x y v, c.cycleClaims s i e r x y v = []
  events : ∀ p, c.events s p = []

/-- **An add-on, as the verifier sees it.** It has a meaning, the contents it puts into the
verifier, and the rule that it fills nothing where it is disabled. -/
structure ExtensionSlots (H : HostObjects) where
  /-- The add-on's meaning. -/
  semantics : ExtensionSemantics H
  /-- What the add-on puts into the verifier. -/
  contents : SlotContents H
  /-- A disabled add-on fills nothing. -/
  disabled_empty : ∀ s, semantics.enabled s.configuration = false → EmptySlots contents s

end BinaryJoltQed.Piop.Composition.Full
