import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Rows
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Bigint
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.KeccakLayouts
import BinaryJoltQed.Spec.Full.Epoch1.Planner.PointerExtras

/-!
# The ledger parts that Rust computes from the header

The ledger reads `s.ledgerInputs parts`, where `parts : LedgerInputParts` holds the dimensions that
no other Lean layer computes from the shape. This file gives Rust's value of each part, from the
header's capacities, the trace exponent and the RAM address layout.

Each Keccak partition and each Xbigint class is a RAM port family. Its link draws one coefficient
per port plus three (Keccak) or one (Xbigint), then its record point. Its five port parameter
groups are the straddle cycle coefficients (none), the protection and residual weights, the record
point, one bound weight per port and the mirror weights of every port. Its bytecode members are
the access, write, bounds, one-hot and link-address relations, then the link weights for an
Xbigint class. Both kinds of family write RAM and read it through a virtual view.

## What stays a parameter

Four dimensions have no closed form here (`LedgerPartsParams`):

* the link-address member degrees of each family;
* the claims of the Keccak port families;
* the number of native Xbigint endpoints;
* the claims of the Xbigint family group.

## Main definitions

* `LedgerPartsParams`: the parameters.
* `boundsDegree`: the round degree of a family's bounds member.
* `rustLedgerParts`: the parts at every shape.

## Main results

* `hostedLayout_rustLedgerParts_ledger_eq`: the host layout lists the ledger's rows at
  `rustLedgerParts`, at a shape that passes header admission.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Ext.Bigint (Call)
open Ledger (GroupKind)
open Ledger.Full (PortFamily)
open Reduce.Ports.Ported (keccakPortCount keccakWords keccakKeyCalls keccakLaneBits
  keccakCycleWidths bigintPortCount bigintWords boundGenerators)
open Spec.Full.Epoch1 (Shape LedgerInputParts)
open Schedule (Stage)

/-- **The dimensions of the ledger parts with no closed form here.** A port family is
`.inl sponge` for a Keccak partition and `.inr call` for an Xbigint class. -/
structure LedgerPartsParams where
  /-- The per-round degrees of each family's link-address member. They depend on the lowest RAM
  address of the program key, which the shape does not carry.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/links.rs:189-240`
  (`plan_link_addr`) -/
  linkAddress : Shape → Bool ⊕ Call → List ℕ
  /-- The tensor claims and deferred claim values of the Keccak port families. They depend on
  how the port plan groups the endpoints, which no Lean layer computes.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:238-243`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:205-221`
  (`PortClaims::join`) -/
  keccakPortClaims : Shape → ℕ
  /-- The number of native Xbigint endpoints. It depends on the levels of the joint BitZ plan.
  `crates/binary-jolt-verifier/src/bitz/leaves.rs:499-514` (`planned_classes`) -/
  endpoints : Shape → ℕ
  /-- The claims of the Xbigint family group: the advice claims, each class's record claims and
  the port claims. They depend on the BitZ advice endpoints and the port plan's grouping.
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:205-221`
  (`PortClaims::join`) -/
  familyClaims : Shape → ℕ

section Dimensions

variable (s : Shape)

/-- The digit widths of the RAM read address, the bases of every port pointer.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/geometry.rs:51-58` (the base layouts) -/
def hostRamWidths : List ℕ :=
  (s.placement.native.widths s.logKBytecode s.logKRam.toNat).ram

/-- The digit widths of the Xbigint call pointer, at 64 advice bits and the record budget 128.
`crates/binary-jolt-verifier/src/bitz/bigint/pointer.rs:53-58` (`BigintPointer::geometry`) -/
def bigintCallWidths : List ℕ :=
  (Spec.Full.Epoch1.p7Pointer 64 s.logT 128).getD []

/-- **The five port parameter groups of a family** with `ports` ports and record exponent
`bits`: no straddle coefficient, the protection and residual weights, the record point, one bound
weight per port and the mirror weights of every port's RAM address.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs:105-122`
(`family_parameter_groups`) -/
def portParameterGroups (ports bits : ℕ) : List GroupKind :=
  [.linear 0, .linear 2, .point bits, .linear ports,
    .linear (ports * Ledger.mirrorDraws (hostRamWidths s))]

/-- **The access degrees of a Keccak partition**: one round per lane bit, then each record round
over the cycle pointer and the RAM address. A lane round's degree is one more than the largest,
over the active words of a port, of the mask factor (a port narrower than the lanes) and the lane
factor (a lane bit inside the port's width).
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:131-156` (`plan_access`) -/
def keccakAccessDegrees (sponge : Bool) : List ℕ :=
  let L := keccakLaneBits sponge keccakKeyCalls
  let lane (ℓ : ℕ) : ℕ := 1 + Finset.univ.sup fun x : Fin 2 × Fin (keccakPortCount sponge) =>
    let n := keccakWords sponge keccakKeyCalls x.1 x.2
    let ν := Nat.clog 2 (Finset.univ.sup fun f => keccakWords sponge keccakKeyCalls f x.2)
    if 0 < n then (if n < 2 ^ L then 1 else 0) + (if ℓ < ν then 1 else 0) else 0
  (List.range L).map lane ++ List.replicate (s.keccakLocalLog sponge)
    (2 + (keccakCycleWidths s.logT).length + (hostRamWidths s).length)

/-- **The round degree of a bounds member** over port bases with the digit widths `widths`, for
ports with the word counts `words`. Each port whose bound has a generating digit $g$ (a nonzero
digit of $n - 1$) adds one term per generator: the equality column, the flavour's selector, the
generate read of $g$ and the propagate read of each later digit. The term has $2 + k - g$
factors over $k$ digits. Without lane slots Rust bounds every record round by the largest factor
count, and by 1 without a term. The first generator gives the most factors.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:236-272` (`plan_bounds`),
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:207-219` (`carry_factors`),
`crates/binary-jolt-verifier/src/stages/link/record.rs:488-499` (`scoped_degrees`) -/
def boundsDegree (widths words : List ℕ) : ℕ :=
  words.foldr (fun n degree => match boundGenerators widths n with
    | [] => degree
    | g :: _ => max degree (2 + widths.length - g)) 1

/-- **A Keccak partition's bounds member**: one round per record bit, each of `boundsDegree` over
the RAM address digits and the words of every port of both flavours. A flavour that is not called
has no words and adds no term.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:713-755` (`Builder::finish`, no
lane slots) -/
def keccakBoundsDegrees (sponge : Bool) : List ℕ :=
  List.replicate (s.keccakLocalLog sponge) (boundsDegree (hostRamWidths s)
    ((List.finRange 2).flatMap fun f => (List.finRange (keccakPortCount sponge)).map fun π =>
      keccakWords sponge keccakKeyCalls f π))

/-- **An Xbigint class's bounds member**: one round per record bit, each of `boundsDegree` over
the RAM address digits and the class's four-word ports.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:713-755` (`Builder::finish`, no
lane slots) -/
def bigintBoundsDegrees (call : Call) : List ℕ :=
  let flavour := Piop.Ports.bigintFlavour call
  List.replicate (_root_.BinaryJoltQed.Full.clog2 (s.bigintCounts call))
    (boundsDegree (hostRamWidths s)
      ((List.finRange (bigintPortCount flavour)).map (bigintWords flavour 0)))

end Dimensions

/-- **Each Keccak partition's early members**: five members of `m_K` rounds each, the link
weights, link count, link table, one-hot and group flag relations, of degrees `2 + d_K`, `1 + d_K`,
2, 3 and 3. Here `m_K` is the local exponent and `d_K` the cycle pointer's chunk count.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:192-204` (`link_degrees`),
`crates/binary-jolt-verifier/src/hosting.rs:300-313` (`place_keccak_members`) -/
def keccakEarlyDegrees (s : Shape) (sponge : Bool) : List (List ℕ) :=
  let d := (keccakCycleWidths s.logT).length
  [2 + d, 1 + d, 2, 3, 3].map (List.replicate (s.keccakLocalLog sponge))

/-- **A Keccak partition's RAM port family.** Its link draws one coefficient per port plus three.
Its members are access, write (two per lane bit, then the access record rounds), bounds, one-hot
(degree 3) and link address.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs:161-172` (`push_groups`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:98-105` (`member_relations`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:183-214` (the write member),
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77-91` (the written port),
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:218-222` (`reads_virtually`) -/
def keccakPortFamily (p : LedgerPartsParams) (s : Shape) (sponge : Bool) : PortFamily where
  linkCoefficients := keccakPortCount sponge + 3
  recordBits := s.keccakLocalLog sponge
  parameters := portParameterGroups s (keccakPortCount sponge) (s.keccakLocalLog sponge)
  members :=
    [keccakAccessDegrees s sponge,
      List.replicate (keccakLaneBits sponge keccakKeyCalls) 2 ++
        List.replicate (s.keccakLocalLog sponge)
          (2 + (keccakCycleWidths s.logT).length + (hostRamWidths s).length),
      keccakBoundsDegrees s sponge, List.replicate (s.keccakLocalLog sponge) 3,
      p.linkAddress s (.inl sponge)]
  writes := true
  readsVirtually := true

/-- **An Xbigint class's RAM port family.** Its link draws its record point, then one coefficient
per register plus one. It has four words per port, so two lane bits. Its members are access and
write (each two lane rounds, then the record rounds over the call pointer and the RAM address),
bounds, one-hot, link address, then the link weights over the call pointer.
`crates/binary-jolt-verifier/src/stages/router/cycles/ports.rs:173-183` (`push_groups`),
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:174` (`place_bigint_ports`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/links.rs:137-157` (the link weights) -/
def bigintPortFamily (p : LedgerPartsParams) (s : Shape) (call : Call) : PortFamily :=
  let ports := bigintPortCount (Piop.Ports.bigintFlavour call)
  let m := _root_.BinaryJoltQed.Full.clog2 (s.bigintCounts call)
  let d := (bigintCallWidths s).length
  let record := List.replicate m (2 + d + (hostRamWidths s).length)
  { linkCoefficients := ports + 1
    recordBits := m
    parameters := portParameterGroups s ports m
    members := [[2, 2] ++ record, [2, 2] ++ record, bigintBoundsDegrees s call,
      List.replicate m 3, p.linkAddress s (.inr call), List.replicate m (2 + d)]
    writes := true
    readsVirtually := true }

/-- **The ledger parts that Rust computes**, at the parameters `p`.

* The Keccak early members and port families: `keccakEarlyDegrees`, `keccakPortFamily`.
* Each Xbigint class's certificate: its record point and the mirror weights of the call pointer.
  `crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:240-248` (`append_record_geometry`)
* Each Xbigint class's record member: `m_c` rounds of degree `max (d_B + 1) 3`, over the call
  pointer's `d_B` chunks.
  `crates/binary-jolt-verifier/src/hosting.rs:339-353` (`place_bigint_records`)
* The Keccak port claims, the Xbigint endpoints and the Xbigint family claims: the parameters. -/
def rustLedgerParts (p : LedgerPartsParams) (s : Shape) : LedgerInputParts where
  keccakEarlyMembers := keccakEarlyDegrees s
  keccakPort := keccakPortFamily p s
  keccakPortClaims := p.keccakPortClaims s
  bigint :=
    { certificate := fun call =>
        [.point (_root_.BinaryJoltQed.Full.clog2 (s.bigintCounts call)),
          .linear (Ledger.mirrorDraws (bigintCallWidths s))]
      recordMembers := fun call =>
        [List.replicate (_root_.BinaryJoltQed.Full.clog2 (s.bigintCounts call))
          (max ((bigintCallWidths s).length + 1) 3)]
      port := bigintPortFamily p s
      endpoints := p.endpoints s
      familyClaims := p.familyClaims s }

/-- **The host layout lists the ledger's rows at Rust's parts**, at a shape that passes header
admission and whose joint plan's levels are admitted. Header admission gives the valid record
entries and the M placement (`mPlacedWithM_of_headerAdmitted`).
`crates/binary-jolt-verifier/src/verifier.rs:78` (`verify_body`) -/
theorem hostedLayout_rustLedgerParts_ledger_eq (p : LedgerPartsParams) (red : ReductionInputs)
    (wires : ∀ s, StageWires s) {mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors} (s : Shape)
    (admitted : s.HeaderAdmitted mirrors) (shaped : s.PlanShaped) :
    (s.ledgerShape (s.ledgerInputs (rustLedgerParts p s))).schedule =
      (Stage.body.flatMap (reductionRowSegments
        ((hostedLayout (rustLedgerParts p) red wires).view s)
        ((hostedLayout (rustLedgerParts p) red wires).shape s)
        (s.ledgerShape (s.ledgerInputs (rustLedgerParts p s)))
        ((hostedLayout (rustLedgerParts p) red wires).segs s))).flatMap Prod.fst ++
      (hostedLayout (rustLedgerParts p) red wires).tail s :=
  hostedLayout_ledger_eq (rustLedgerParts p) red wires s admitted.records.1 shaped
    (mPlacedWithM_of_headerAdmitted admitted)

end BinaryJoltQed.Piop.Composition.Full
