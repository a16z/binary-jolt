import BinaryJoltQed.Piop.Composition.Full.Interface.Slots
import BinaryJoltQed.Piop.Composition.Full.Interface.Support
import BinaryJoltQed.Piop.Integer.Defs.PrimePlan

/-!
# What an add-on must prove

An add-on proves five things against the host.

* **Soundness.** The verifier after the commitments certifies the add-on's identities, given a
  premise that other blocks certify. The certificate is one block of the soundness chain.
* **Completeness.** On an honest witness, the add-on's identities hold and its exchanges accept.
  Every member, gather and claim it adds is true.
* **Ledger fit.** The ledger prices every challenge of its exchanges by position, and its rows
  sit in the rows the host reserves for add-ons.
* **Contracts with the host.** The honest commitment encodes its records, its providers' source
  values agree with their tables, and its advice term is its live-record evaluation.

## Main definitions

* `HostedClaimHolds`, `GatherHolds`, `TensorClaimHolds`: a member, gather or tensor claim is
  true on committed data.
* `HonestAddonPasses`: the add-on's part of the honest run passes.
* `AddonPricesMatch`: the ledger prices the add-on's exchanges and holds its rows.
* `LowerTierIdentities`: the core identities and the identities of earlier add-ons.
* `ExtensionProof`: the proofs of one add-on.
* `ExtensionProof.block`: the add-on's soundness block.

## Main results

* `AddonPricesMatch.deterministic_of_nil`: an exchange without ledger rows draws nothing.
* `ExtensionProof.sound_of_checked`: a `Checked` certificate of the verifier gives the soundness
  field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive
open Schedule (Addon)
open Integer.Bridge (wordBits)
open Spec.Full.Epoch1 (Shape)
open Reduce.Ports (HostedClaim)
open Router.Slots.Virtual (RoutedGather)
open Verifier.Transcript (F128)

/-- **A hosted claim is true on the data `d`.** Its target is the sum of its summand over the
Boolean cube. The batch's Sum-check tests exactly this sum.
`crates/binary-jolt-verifier/src/stages/hosted.rs:41` (`HostedMember`) -/
def HostedClaimHolds {O : OracleBundle} (c : HostedClaim O) (d : O.Data) : Prop :=
  c.target = Hosted.cubeSum (c.member.summand d)

/-- **A gather is true on the data `d`.** Its registered share equals the sum of its routed
pairings, so its residual is zero. `logT` is the trace length exponent.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs:436` (`SourceGather`) -/
def GatherHolds {O : OracleBundle} (logT : ℕ) (g : RoutedGather O) (d : O.Data) : Prop :=
  g.residual logT d = 0

/-- **A tensor claim is true on the data `d`.** Its value is the weighted sum of the committed
cells, over every cycle `j` and committed column `z`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs:836` (`TensorClaim`) -/
def TensorClaimHolds {adm : Verifier.Admitted} {O : OracleBundle}
    {view : Reduce.Cycles.TableView adm O} (t : Reduce.Cycles.TensorClaim view) (d : O.Data) :
    Prop :=
  t.value = ∑ j, ∑ z, t.weight j z * view.cells d j z

/-- **The add-on's part of one honest run passes.** Take a witness `w` for the instance `i`, its
committed data `d` and its honest route `r`. Follow one honest execution from the host's start
transcript.

* The add-on's identities hold on `d`.
* At each position the host exposes an honest view and moves to a new transcript. The add-on's
  exchange at the next position starts from that transcript. It completes, and its result comes
  with the transcript after it.
* Every member, gather, provider gather and tensor claim built from those values is true.

Each host view is indexed by the transcript that the earlier exchanges produced. So a record
point and the terminal values of its tensor claim come from the same execution.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:71` (`read_body`) -/
def HonestAddonPasses (H : Host) (ext : ExtensionSlots H.toHostObjects) (s : Shape)
    (x : H.Input s) (w : H.Witness s) : Prop :=
  let i := x.1
  let c := ext.contents
  let d := H.commit s x w
  let r := H.honestRoute s x w
  let V := H.HonestView s x w
  ext.semantics.Identities s i d ∧
  ∀ v₀ t₀, V .beforeOuter (H.start s i) v₀ t₀ →
  (c.beforeOuter s i t₀ v₀).Completes d r fun early =>
  ∀ v₁ t₁, V .outer early.2 v₁ t₁ →
  (∀ m ∈ c.outerMembers s i early.1 v₁, HostedClaimHolds m d) ∧
  ∀ v₂ t₂, V .beforeSlots t₁ v₂ t₂ →
  (c.beforeSlots s i early.1 t₂ v₂).Completes d r fun reg =>
  (∀ g ∈ c.gathers s i early.1 reg.1, GatherHolds s.core.logT g d) ∧
  (∀ p ∈ c.cycleProviders s i early.1 reg.1, ∀ g ∈ p.gathers, GatherHolds s.core.logT g d) ∧
  ∀ v₃ t₃, V .afterCycles reg.2 v₃ t₃ →
  (c.afterCycles s i early.1 reg.1 t₃ v₃).Completes d r fun cert =>
  ∀ v₄ t₄, V .bytecode cert.2 v₄ t₄ →
  (c.beforeBytecode s i early.1 reg.1 cert.1 t₄ v₄).Completes d r fun rec =>
  (∀ m ∈ c.bytecodeMembers s i early.1 reg.1 cert.1 rec.1 v₄, HostedClaimHolds m d) ∧
  ∀ v₅ t₅, V .reduce rec.2 v₅ t₅ →
  ∀ t ∈ c.cycleClaims s i early.1 reg.1 cert.1 rec.1 v₅, TensorClaimHolds t d

/-- **The ledger prices the add-on's exchanges and holds its rows.** At every exchange position,
the add-on's rows price each challenge of its exchange by position. The rows sit inside the
rows that the host reserves for add-ons at that position.

An active exchange cannot pass with no rows (`AddonPricesMatch.deterministic_of_nil`).
`crates/binary-jolt-verifier/src/grinding.rs:379` (`PhaseTable::from_statement_schedule`) -/
def AddonPricesMatch (H : Host) (c : SlotContents H.toHostObjects) (s : Shape) : Prop :=
  ∀ p, PricedBy (c.events s p) (c.spec s p) ∧ c.events s p <:+: H.slotEvents s p

/-- **An exchange without ledger rows draws nothing.** Each of its challenges has a single
possible value. -/
theorem AddonPricesMatch.deterministic_of_nil {H : Host} {c : SlotContents H.toHostObjects}
    {s : Shape} (h : AddonPricesMatch H c s) (p : ExchangePosition) (nil : c.events s p = []) :
    ∀ n : ChallengeNode oracleRoles (c.spec s p),
      Subsingleton ((challengeSpec oracleRoles (c.spec s p)).Range n) :=
  (pricedBy_nil_iff _).1 (nil ▸ (h p).1)

/-- **The identities below an add-on.** These are the core identities and the identities of the
add-ons placed before it. A premise that follows from them is certified by earlier blocks. -/
def LowerTierIdentities (H : HostObjects) (earlier : List (ExtensionSlots H)) (s : Shape)
    (i : H.Instance s) (d : (H.Bundle s).Data) : Prop :=
  H.CoreIdentities s i d ∧ ∀ e ∈ earlier, e.semantics.Identities s i d

/-- **The proofs of one add-on**, for the shapes that `support` covers.

* `premise` is what the add-on assumes. Blocks before it in the soundness chain certify it.
* `sound` is the soundness block. The verifier after the commitments, at the default route,
  certifies `premise → Identities` at the ledger's error per challenge.
* `honest` is completeness: an honest witness passes the add-on's part of one honest run.
* `prices` says that the ledger prices the add-on's exchanges and holds its rows.
* `encodes` says that the honest commitment holds the add-on's records.
* `sources_agree` is the provider contract on source values, given true native openings.
* `advice` says that the add-on's advice term is its live-record evaluation.

The position in the chain replaces a fixed tier number. `sound` assumes the published prime
counts, as every proof with a sampled prime does. -/
structure ExtensionProof (H : Host) (ext : ExtensionSlots H.toHostObjects) (support : SupportFlags)
    where
  /-- What the add-on assumes on committed data. -/
  premise : (s : Shape) → H.Instance s → (H.Bundle s).Data → Prop
  /-- The verifier certifies the add-on's identities wherever the premise holds. -/
  sound : Integer.PublishedPrimeCountBound → ∀ s, SupportedShape support s →
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => premise s i d → ext.semantics.Identities s i d
  /-- An honest witness passes the add-on's part of one honest run. -/
  honest : ∀ s, SupportedShape support s → ∀ x w, H.Holds s x w →
    HonestAddonPasses H ext s x w
  /-- The ledger prices the add-on's exchanges and holds its rows. -/
  prices : ∀ s, SupportedShape support s → AddonPricesMatch H ext.contents s
  /-- The honest commitment holds the add-on's records. -/
  encodes : ∀ s, SupportedShape support s → ∀ x w, H.Holds s x w →
    H.EncodesRecords s x w ext.semantics.addon
  /-- **Source agreement.** With true native openings, every provider's source values are its
  source tables at the common points. Rust leaves this to each provider.
  `crates/binary-jolt-verifier/src/verifier/lanes.rs:213` (`RouterSession::cycle_batch`) -/
  sources_agree : ∀ s, SupportedShape support s → ∀ i e r (d : (H.Bundle s).Data)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin s.core.logT → F128) (native : List F128),
    H.NativeTrue s d bitPoint cyclePoint native →
    ∀ p ∈ ext.contents.cycleProviders s i e r, p.SourcesAgree d bitPoint cyclePoint native
  /-- **The advice term is the live-record evaluation** of the add-on's record classes.
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:19`
  (`check_port_advice_coverage`) -/
  advice : ∀ s, SupportedShape support s → ∀ i d r,
    ext.contents.adviceCount s i d r = H.coverageTerm s i d ext.semantics.addon r

namespace ExtensionProof

variable {H : Host} {ext : ExtensionSlots H.toHostObjects} {support : SupportFlags}

/-- **The add-on's soundness block** at a supported shape. Its premise is the add-on's premise,
and its claim is the add-on's identities. -/
def block (proof : ExtensionProof H ext support) (bound : Integer.PublishedPrimeCountBound)
    (s : Shape) (hs : SupportedShape support s) : H.Block s where
  premise := proof.premise s
  claim := ext.semantics.Identities s
  sound := proof.sound bound s hs

/-- **The soundness field from a `Checked` certificate.** An add-on component proves a `Checked`
certificate for the verifier at the default route, on every instance and data. Its start state
is the add-on's premise implying its identities. That certificate is the `sound` field.

The certificate must cover the whole verifier at the ledger's error. Lifting a certificate of one
segment to the whole verifier is the schedule's composition, through `Router.Slots.Checked.bind`.
-/
theorem sound_of_checked {s : Shape} {premise : H.Instance s → (H.Bundle s).Data → Prop}
    (cert : ∀ i d, Router.Slots.Checked (H.remaining s (H.defaultRoute s) i) d
      (premise i d → ext.semantics.Identities s i d) (fun _ _ => True) (H.error s)) :
    ClaimCertificate (fun i => H.remaining s (H.defaultRoute s) i) (H.error s)
      fun i d => premise i d → ext.semantics.Identities s i d :=
  cert

end ExtensionProof

end BinaryJoltQed.Piop.Composition.Full
