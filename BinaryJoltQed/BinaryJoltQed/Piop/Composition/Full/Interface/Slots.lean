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
| `registrations` | (k) | (h) | (l) | (l) | (i) | (j) |
| `adviceCount` | (m) | - | (m) | (m) | (m) | (m) |
| `portIds` | - | (n) | - | - | (o) | (p) |
| `closingDraw` | (w) | (w) | (w) | (w) | - | - |
| `afterCycles` | (q) | - | (x) | (x) | - | (q) |
| `cycleExports` | (z) | - | (x) | (x) | - | (q) |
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
* (h) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:218` and `:219`
  (`prefix_claim`). Each straddle family registers a trace gather and a RAM gather. Its provider
  reads the trace gathers (`crates/binary-jolt-verifier/src/verifier/lanes.rs:354`,
  `CycleGather::new`). No provider reads the RAM gather.
* (i) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:202`
  (`OffsetGather::prefix_claim`). No provider reads these gathers.
* (j) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:199` (`prefix_claims`) and
  `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:431` (`RegisteredBigint::cycle_member`).
  One provider owns the gathers, and `cycle_member` reads the same list.
* (k) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:184` (coverage gathers)
  and `crates/binary-jolt-verifier/src/verifier/lanes.rs:317` (`CycleGather::new`). M's
  provider reads its coverage gathers.
* (l) `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:196`
  (`RegisteredProduct::gathers`) and `crates/binary-jolt-verifier/src/verifier/lanes.rs:338`
  (`CycleGather::with_reflected`). Each binary product's provider reads its gathers.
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
* (z) `crates/binary-jolt-verifier/src/verifier/lanes.rs:493` (`prepare`) and `:497`
  (`column_claim`). M's exchange after `router.cycles` draws the pointer certificate. It then
  reduces its read plan to a column claim.

## One registration, two views

Rust registers each gather once, in `router.slots`. A provider of `router.cycles` reads the
gathers it owns from that registration. So an add-on lists its gathers once, in
`registrations`. Each entry is a gather that no provider reads, or a provider with its gathers.
`router.slots` reads `SlotContents.slotGathers`, and `router.cycles` reads
`SlotContents.cycleProviders`. Both keep the add-on's registration order.

Across add-ons the two stages use different orders. `router.slots` reads M, the binary products,
Xbigint, Xkeccak, then Zicclsm (`stream.rs:184` to `:219`). `router.cycles` reads M, Xbigint,
the binary products, then Zicclsm (`lanes.rs:310` to `:354`). The assembly lists the add-ons in
each stage's order.

The host reads M's column claim from M's `cycleExports`, after M's exchange after
`router.cycles`. It merges that claim with the binary products' column claims, as Rust does.

Zicclsm's members in `memory.bytecode` and `reduce.ports` come from the shared port families,
so it reaches them through `portIds` only.

## Main definitions

* `GatherRegistration`: one gather registration, free or with its provider.
* `registeredGathers`, `registeredProviders`, `freeGathers`: the two stage views of one list.
* `SlotContents`: the exchanges, members, registrations and claims of an add-on.
* `EmptySlots`: an add-on fills nothing at a shape.
* `ExtensionSlots`: the add-on's meaning, its contents, and the rule for a disabled add-on.

## Main results

* `registeredGathers_perm`: `router.slots` reads each free gather and each provider's gathers
  once.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Spec.Full.Epoch1 (Shape)
open Reduce.Ports (HostedClaim)
open Router.Slots.Virtual (RoutedGather)
open Router.Cycles.Join (Provider)
open Verifier.Transcript (F128)


/-- **One gather registration of an add-on.** Rust registers each gather once, in
`router.slots`. A gather either has no provider, or comes with the provider of `router.cycles`
that reads it. Both stages read their lists off one list of registrations, so no gather is
counted twice.

* `free g` is a gather that no provider reads, such as a Keccak RAM gather.
* `provided p` is a provider with its own gathers, such as M's coverage gathers.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:184` (`read_body`) -/
inductive GatherRegistration (O : OracleBundle) (logT : ℕ)
  /-- A gather that no provider reads. -/
  | free (g : RoutedGather O)
  /-- A provider of `router.cycles` with the gathers it reads. -/
  | provided (p : Provider O logT)

namespace GatherRegistration

variable {O : OracleBundle} {logT : ℕ}

/-- The gathers that `router.slots` reads from one registration, in order. -/
def slotGathers : GatherRegistration O logT → List (RoutedGather O)
  | free g => [g]
  | provided p => p.gathers

/-- The provider that `router.cycles` reads from one registration, if any. -/
def provider? : GatherRegistration O logT → Option (Provider O logT)
  | free _ => none
  | provided p => some p

/-- The gather of one registration that no provider reads, if any. -/
def free? : GatherRegistration O logT → Option (RoutedGather O)
  | free g => some g
  | provided _ => none

end GatherRegistration

section Registrations

variable {O : OracleBundle} {logT : ℕ}

/-- **The gathers that `router.slots` reads**, in registration order. Each registration adds its
free gather or its provider's gathers. -/
def registeredGathers (l : List (GatherRegistration O logT)) : List (RoutedGather O) :=
  l.flatMap GatherRegistration.slotGathers

/-- **The providers that `router.cycles` reads**, in registration order. -/
def registeredProviders (l : List (GatherRegistration O logT)) : List (Provider O logT) :=
  l.filterMap GatherRegistration.provider?

/-- The gathers that no provider reads, in registration order. -/
def freeGathers (l : List (GatherRegistration O logT)) : List (RoutedGather O) :=
  l.filterMap GatherRegistration.free?

/-- **Each registered gather is read once.** The gathers of `router.slots` are the free gathers
and the providers' gathers, each once, up to order. -/
theorem registeredGathers_perm (l : List (GatherRegistration O logT)) :
    (registeredGathers l).Perm
      (freeGathers l ++ (registeredProviders l).flatMap (·.gathers)) := by
  induction l with
  | nil => simp [registeredGathers, freeGathers, registeredProviders]
  | cons x l ih =>
    cases x with
    | free g =>
      simp only [registeredGathers, freeGathers, registeredProviders, List.flatMap_cons,
        List.filterMap_cons, GatherRegistration.slotGathers, GatherRegistration.free?,
        GatherRegistration.provider?] at ih ⊢
      exact ih.cons g
    | provided p =>
      simp only [registeredGathers, freeGathers, registeredProviders, List.flatMap_cons,
        List.filterMap_cons, GatherRegistration.slotGathers, GatherRegistration.free?,
        GatherRegistration.provider?] at ih ⊢
      exact (ih.append_left p.gathers).trans (List.perm_append_comm_assoc _ _ _)

end Registrations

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
  /-- The gather registrations of `router.slots`, each once, in the add-on's order. A
  registration is a gather that no provider reads, or a provider of `router.cycles` with its
  gathers. -/
  registrations : (s : Shape) → H.Instance s → Early s → Registered s →
    List (GatherRegistration (H.Bundle s) s.core.logT)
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

namespace SlotContents

variable {H : HostObjects} (c : SlotContents H)

/-- **The gathers that `router.slots` reads from the add-on**, in registration order. -/
def slotGathers (s : Shape) (i : H.Instance s) (e : c.Early s) (r : c.Registered s) :
    List (RoutedGather (H.Bundle s)) :=
  registeredGathers (c.registrations s i e r)

/-- **The providers that `router.cycles` reads from the add-on**, in registration order. -/
def cycleProviders (s : Shape) (i : H.Instance s) (e : c.Early s) (r : c.Registered s) :
    List (Provider (H.Bundle s) s.core.logT) :=
  registeredProviders (c.registrations s i e r)

end SlotContents

/-- **The add-on fills nothing at the shape `s`.** Every exchange has the empty spec and is the
empty one. It returns the transcript it was given, so it cannot replace the transcript that
the next step reads. Every list is empty, nothing closes the gather, and the advice term is
zero. -/
structure EmptySlots {H : HostObjects} (c : SlotContents H) (s : Shape) : Prop where
  spec : ∀ p, c.spec s p = OracleProtocolSpec.done
  beforeOuter : ∀ i t v, (c.beforeOuter s i t v).SkipsAt t
  outerMembers : ∀ i e v, c.outerMembers s i e v = []
  beforeSlots : ∀ i e t v, (c.beforeSlots s i e t v).SkipsAt t
  closingDraw : ∀ r, c.closingDraw s r = none
  registrations : ∀ i e r, c.registrations s i e r = []
  adviceCount : ∀ i d r, c.adviceCount s i d r = 0
  portIds : c.portIds s = []
  afterCycles : ∀ i e r t v, (c.afterCycles s i e r t v).SkipsAt t
  cycleExports : ∀ x, c.cycleExports s x = []
  beforeBytecode : ∀ i e r x t v, (c.beforeBytecode s i e r x t v).SkipsAt t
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
