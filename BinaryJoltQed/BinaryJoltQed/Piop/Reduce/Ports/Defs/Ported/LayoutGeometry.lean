import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Layouts

/-!
# The geometry of a ported family from its pointer layouts

This file joins the derivations of `Layouts.lean` into one `PortedGeometry`: the generic
constructor `PortedGeometry.ofLayouts`, which a Keccak partition and an Xbigint class both use.

The members read their columns at the family's endpoint. The first member sends one field per
distinct read, and every terminal looks its reads up in that block
(`PortFamily::endpoint_fields`, `crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs`).
A read is a `PortedField`: a selector, a masked increment, a cycle digit, a head factor, a carry
read, or a direct, mirrored or padding read of a base. Rust keys a carry read by its digit, kind
and addend, so flavours with the same addend digit share it. The order of the fields is an input
here, `order`: this file does not derive Rust's endpoint grouping.

The claims of the earlier stages and the round degrees are inputs too.

## Main definitions

* `PortedField`, `fieldAt`: an endpoint field and its value in the endpoint block.
* `PortedRecords`, `PortedClaims`, `PortedDegrees`: the honest pointers, the earlier claims and
  the round degrees.
* `PortedLayouts.paddingRead`, `weighedPadding`: a digit's padding read, and the weighed sum.
* `PortedLayouts.fieldTable`: the honest table of an endpoint field.
* `PortedGeometry.ofLayouts`: the geometry of a family from its layouts.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript

/-- **A read that the family's endpoint carries**, keyed by plain indices.

How to read it. `word f π` is the masked increment $[\ell < n_{f,\pi}]\,\Delta_\pi$. `head π u
cin cout` is the factor of digit `u` of the head of port `π` with carries `cin` and `cout`.
`carry π u generate addend` is a generate or propagate read of digit `u` with addend digit
`addend`.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:653` (`Functional`) -/
inductive PortedField where
  /-- The selector $s_f$. -/
  | selector (f : ℕ)
  /-- The masked increment of port `π` in flavour `f`. -/
  | word (f π : ℕ)
  /-- Digit `u` of the cycle pointer at an endpoint. -/
  | cycle (point : CycleEndpoint) (u : ℕ)
  /-- One factor of the head of port `π`. -/
  | head (π u : ℕ) (carryIn carryOut : Bool)
  /-- One carry read of the base of port `π`. -/
  | carry (π u : ℕ) (generate : Bool) (addend : ℕ)
  /-- The direct read of digit `u` of the base of port `π`. -/
  | direct (π u : ℕ)
  /-- The mirrored read of digit `u` of the base of port `π`. -/
  | mirror (π u : ℕ)
  /-- The padding read of the base of port `π`. -/
  | padding (π : ℕ)
  deriving DecidableEq

/-- **The value of a field in the endpoint block**: the entry at the field's place in `order`,
and zero for a field that `order` does not list.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs:470`
(`with_port_members`) -/
def fieldAt (order : List PortedField) (endpoint : PortedEnd) (key : PortedField) : F128 :=
  endpoint.fields.getD (order.idxOf key) 0

/-- The carry entering digit `k` of a head path: zero into the first digit. -/
def pathCarryIn (path : List Bool) : ℕ → Bool
  | 0 => false
  | k + 1 => path.getD k false

/-- **The honest pointers of a family's records**: the cycle $\sigma(g)$ and the base
$A_\pi(g)$ of each record, as numbers.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:485` (`PortFamily`) -/
structure PortedRecords (O : OracleBundle) (recordBits ports : ℕ) where
  /-- The cycle pointer of each record. -/
  cycle : O.Data → Vertex recordBits → ℕ
  /-- The base of port `π` of each record, a RAM word index. -/
  base : O.Data → Fin ports → Vertex recordBits → ℕ

/-- **The claims of the earlier stages** that the members' targets read.

`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:94` (`PortFamily::members`) -/
structure PortedClaims (S : Type) where
  /-- The fold $\gamma_{0,P}$ of the virtual read view. -/
  virtualFold : S → F128
  /-- The access target $RA_P(a_{\rm ram}, r_4)$. -/
  accessClaim : S → F128
  /-- The written share $WA_P(a_{\rm ram}, b, r_5)$. -/
  writtenShare : S → F128
  /-- The protected share $WA_P(a_{\rm ram}, b, r_4)$. -/
  protectedShare : S → F128
  /-- The increment claim $c_{\Delta,P}$ that the bridge sent. -/
  residualClaim : S → F128

/-- **The round degrees of the four members**, derived elsewhere from the column scopes.

`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:76` (`MemberPlan::degrees_for`) -/
structure PortedDegrees (laneBits recordBits : ℕ) where
  /-- The access member's degrees. -/
  access : Fin (laneBits + recordBits) → ℕ
  /-- The write member's degrees. -/
  write : Fin (laneBits + recordBits) → ℕ
  /-- The bounds member's degrees. -/
  bounds : Fin recordBits → ℕ
  /-- The one-hot member's degrees. -/
  oneHot : Fin recordBits → ℕ

namespace PortedLayouts

variable {O : OracleBundle} {laneBits recordBits flavours ports : ℕ}
  (layouts : PortedLayouts ports)

/-- The carry paths of the head of port `π`. -/
def paths (π : Fin ports) : List (List Bool) :=
  headPaths (layouts.portLaneBits π) (layouts.baseWidths π)

/-- The generating digits of the bound on port `π` with `words` words. -/
def generators (π : Fin ports) (words : ℕ) : List ℕ :=
  boundGenerators (layouts.baseWidths π) words

/-- **The unweighted padding read of digit `u` of a base value**: $1 + e_u(0)$, which is one
when the digit is nonzero and zero otherwise. Rust weighs it by the digit's padding draw.

`crates/binary-jolt-verifier/src/stages/link/pointer.rs:125` (`AuxRead::add_padding`) -/
def paddingRead (widths : List ℕ) (base u : ℕ) : F128 :=
  if digitOf widths base u = 0 then 0 else 1

/-- **The padding read $G_\pi$ of a base value**: $\sum_u \beta''_u\,(1 + e_u(0))$, each digit's
padding read weighed by its padding draw among the family's mirror draws `draws`.

`crates/binary-jolt-verifier/src/stages/link/pointer.rs:125` (`AuxRead::add_padding`),
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:514` (in
`MirrorCertificate::new_with_tables`) -/
def weighedPadding (draws : Fin layouts.mirrorDraws → F128) (π : Fin ports) (base : ℕ) :
    F128 :=
  ∑ u, draws (layouts.paddingSlotOf π u) * paddingRead (layouts.baseWidths π) base u

/-- **The honest table of an endpoint field** on the lane-and-record grid. A record column is
the same on every lane. A field with an index out of range reads zero.

`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:406` (`PortReads::read`) -/
def fieldTable (points : PortedPoints) (records : PortedRecords O recordBits ports)
    (words : Fin flavours → Fin ports → ℕ)
    (selector : O.Data → Fin flavours → Vertex recordBits → F128)
    (increment : O.Data → Fin ports → Vertex laneBits → Vertex recordBits → F128)
    (data : O.Data) (draws : Fin layouts.mirrorDraws → F128) :
    PortedField → Vertex laneBits → Vertex recordBits → F128
  | .selector f => fun _ g => if h : f < flavours then selector data ⟨f, h⟩ g else 0
  | .word f π =>
    if h : f < flavours ∧ π < ports then
      laneMask (words ⟨f, h.1⟩ ⟨π, h.2⟩) (increment data ⟨π, h.2⟩)
    else fun _ _ => 0
  | .cycle e u => fun _ g => digitRead layouts.cycleWidths (points.cycle e) (records.cycle data g) u
  | .head π u cin cout => fun lane g =>
    if h : π < ports then
      headEntry (layouts.baseWidths ⟨π, h⟩) (layouts.portLaneBits ⟨π, h⟩) points.address
        (records.base data ⟨π, h⟩ g) (vertexIndex lane) u cin cout
    else 0
  | .carry π u generate addend => fun _ g =>
    if h : π < ports then
      carryRead (layouts.baseWidths ⟨π, h⟩) (records.base data ⟨π, h⟩ g) u addend generate
    else 0
  | .direct π u => fun _ g =>
    if h : π < ports then
      digitRead (layouts.baseWidths ⟨π, h⟩) points.address (records.base data ⟨π, h⟩ g) u
    else 0
  | .mirror π u => fun _ g =>
    if h : π < ports then
      let widths := layouts.baseWidths ⟨π, h⟩
      mirroredWeight points.address (digitStart widths u) (digitWidth widths u)
        (digitOf widths (records.base data ⟨π, h⟩ g) u)
    else 0
  | .padding π => fun _ g =>
    if h : π < ports then
      layouts.weighedPadding draws ⟨π, h⟩ (records.base data ⟨π, h⟩ g)
    else 0

end PortedLayouts

/-- **The geometry of a ported family from its pointer layouts.**

How to read it. `layouts` is what `PortFamily::new` takes, and `points` the points drawn before
the reduction. `records` gives the honest pointers. `words`, `selector` and `increment` are the
lowering's, which the endpoint also carries. `order` lists the endpoint fields in Rust's order,
and `pointBits` the trailing host coordinates. `claims` and `degrees` come from elsewhere. Every
other field follows from the layouts as `Layouts.lean` states.

`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:500` (`PortFamily::new`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:78` (`ReadPlan::new`) -/
def PortedGeometry.ofLayouts {O : OracleBundle} {S : Type}
    {laneBits recordBits flavours ports : ℕ} (layouts : PortedLayouts ports)
    (points : PortedPoints) (records : PortedRecords O recordBits ports)
    (words : Fin flavours → Fin ports → ℕ)
    (selector : O.Data → Fin flavours → Vertex recordBits → F128)
    (increment : O.Data → Fin ports → Vertex laneBits → Vertex recordBits → F128)
    (order : List PortedField) (pointBits : ℕ) (claims : PortedClaims S)
    (degrees : PortedDegrees laneBits recordBits) :
    PortedGeometry O S laneBits recordBits flavours ports where
  protects := layouts.protects
  mirrorDraws := layouts.mirrorDraws
  pointBits := pointBits
  fieldCount := order.length
  fieldValues data draws point i := MvPolynomial.eval point
    (gridColumn (layouts.fieldTable points records words selector increment data draws
      (order.get i)))
  virtualFold := claims.virtualFold
  accessClaim := claims.accessClaim
  writtenShare := claims.writtenShare
  protectedShare := claims.protectedShare
  residualClaim := claims.residualClaim
  cycleChunks := layouts.cycleWidths.length
  cycle data e u g := digitRead layouts.cycleWidths (points.cycle e) (records.cycle data g) u
  headTerms π := (layouts.paths π).length
  headFactors π _ := (layouts.baseWidths π).length
  head data π t k lane g :=
    let path := (layouts.paths π).get t
    headEntry (layouts.baseWidths π) (layouts.portLaneBits π) points.address
      (records.base data π g) (vertexIndex lane) k (pathCarryIn path k) (path.getD k false)
  boundProducts f π := (layouts.generators π (words f π)).length
  boundFactors f π j := (layouts.baseWidths π).length - (layouts.generators π (words f π)).get j
  carry data f π j k g :=
    let u := (layouts.generators π (words f π)).get j + k
    carryRead (layouts.baseWidths π) (records.base data π g) u
      (boundAddend (layouts.baseWidths π) (words f π) u) (k.val == 0)
  baseChunks π := (layouts.baseWidths π).length
  baseMirrored π u := (layouts.baseWidths π).get u != 1
  baseDirect data π u g := digitRead (layouts.baseWidths π) points.address (records.base data π g) u
  baseMirror data π u g :=
    mirroredWeight points.address (digitStart (layouts.baseWidths π) u)
      (digitWidth (layouts.baseWidths π) u) (digitOf (layouts.baseWidths π) (records.base data π g) u)
  basePadded π := decide (0 < (layouts.baseWidths π).length)
  basePadding data π u g :=
    PortedLayouts.paddingRead (layouts.baseWidths π) (records.base data π g) u
  mirrorSlot := layouts.mirrorSlotOf
  paddingSlot := layouts.paddingSlotOf
  mirrorTarget _ π u := Protocol.mirrorTarget fun i : Fin (digitWidth (layouts.baseWidths π) u) =>
    points.address (digitStart (layouts.baseWidths π) u + i)
  paddingFlavours π := Finset.univ.filter fun f => 0 < words f π
  selectorValue e f := fieldAt order e (.selector f)
  wordValue e f π := fieldAt order e (.word f π)
  cycleValue e p u := fieldAt order e (.cycle p u)
  headValue e π t k :=
    let path := (layouts.paths π).get t
    fieldAt order e (.head π k (pathCarryIn path k) (path.getD k false))
  carryValue e f π j k :=
    let u := (layouts.generators π (words f π)).get j + k
    fieldAt order e (.carry π u (k.val == 0) (boundAddend (layouts.baseWidths π) (words f π) u))
  directValue e π u := fieldAt order e (.direct π u)
  mirrorValue e π u := fieldAt order e (.mirror π u)
  paddingValue e π := fieldAt order e (.padding π)
  accessDegrees := degrees.access
  writeDegrees := degrees.write
  boundsDegrees := degrees.bounds
  oneHotDegrees := degrees.oneHot

end BinaryJoltQed.Piop.Reduce.Ports.Ported
