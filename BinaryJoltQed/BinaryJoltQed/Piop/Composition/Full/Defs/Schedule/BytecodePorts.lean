import BinaryJoltQed.Piop.Composition.Full.Defs.Schedule.BytecodeBatch
import BinaryJoltQed.Piop.Reduce.Ports.Defs.General

/-!
# The scheduled `memory.bytecode` batch as a port reduction

Rust runs `memory.bytecode` inside the port reduction. It first draws the late port parameters.
Then one host runs the native bytecode claim, the add-ons' record claims, then the port claims.
This file writes that batch as a Lean script. It is the general port protocol
`Reduce.Ports.General.portProtocol`, with the add-ons' claims as the earlier claims.

The batch starts from the values the binary segment hands it: the outer output, the gather
draw $(\sigma, \lambda)$, the join's output and the record draw. These form the statement
`BytecodeStatement`. The binary record member is built from them, with the record reduction's
input claim as its target. It sits at a fixed position among the claims of its add-on.

The port protocol's shapes depend on the earlier claims. Here they are fixed by the add-ons'
shapes, so the script casts the protocol to those fixed shapes. The batch outputs its
statement next to the port output and the host output, so later stages can read it back.

## Main definitions

* `BytecodeStatement`: the values the batch starts from.
* `BytecodeStatement.recordClaim`: the binary record member and its target.
* `AddonClaims`, `AddonClaims.memberOf`, `AddonClaims.preceding`: the add-ons' claims in Rust's
  order, with the record member placed among the claims of its add-on.
* `portBatchScript`, `portBatchUniform`: the batch as a script, with uniform draws.
* `portBatchInput`, `portBatchOutput`: its input and output languages.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Schedule

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor FreeM Verifier.Transcript
open BinaryJoltQed.Piop.Binary (BinaryView DigitPointer BinaryHost RecordReduction)
open BinaryJoltQed.Piop.Hosted (NativeShape MemberShape NativePart HostOutput hostOutputLanguage)
open BinaryJoltQed.Piop.Reduce.Ports (HostedClaim claimShapes claimMembers)
open BinaryJoltQed.Piop.Reduce.Ports.General (PortFamilyContract PortOutput portShapes
  portClaims portProtocol portProtocolSpec Draws drawOf familyDraws firstMember)
open BinaryJoltQed.Piop.Ports (PortId)

variable {O : OracleBundle} {view : BinaryView O} {outerSpec joinSpec spec : OracleProtocolSpec}
  {digits : DigitPointer O view.logT} {writes : Bool}

/-- **The values the bytecode batch starts from.** The binary segment hands the batch the outer
output, the gather draw $(\sigma, \lambda)$, the join's output and the record draw.

The host `host` names the types of the outer output and the join's output.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:127` (`verify`, the `prepare` call) -/
structure BytecodeStatement
    (host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec) where
  /-- The outer batch's output. -/
  outer : host.Outer
  /-- The gather draw $\sigma$. -/
  sigma : Fin view.logRecords → F128
  /-- The gather draw $\lambda$. -/
  lambdas : Fin 5 → F128
  /-- The join's output. -/
  joined : host.Joined
  /-- The record draw. -/
  draws : Fin (view.recordDrawCount digits writes) → F128

namespace BytecodeStatement

variable {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec}

/-- **The record reduction at the statement**: at the outer endpoint and the gather draw. -/
abbrev records (st : BytecodeStatement host) : RecordReduction O :=
  view.records digits writes (host.endpoint st.outer) st.sigma st.lambdas

/-- **The binary record member and its target.** The member is built at the join's points and
the record draw. Its target is the record reduction's input claim from the join's reduced
claims.

Rust registers the member with `HostInput::derived` of the record's input claim.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:179` (the record inputs),
`crates/binary-jolt-verifier/src/stages/link/binary/gf.rs:292` (`RecordCheck`) -/
def recordClaim (st : BytecodeStatement host) : HostedClaim O where
  shape := st.records.shape
  member := st.records.member (host.bitPoint st.joined) (host.cyclePoint st.joined)
    (host.writePoint st.joined) st.draws
  target := st.records.inputClaim st.draws (host.recordInput st.joined)

end BytecodeStatement

/-- **The shape of the binary record member.** It does not depend on the gather draw. -/
abbrev recordShape (view : BinaryView O) (digits : DigitPointer O view.logT) (writes : Bool) :
    MemberShape :=
  (view.records digits writes 0 0 0).shape

/-- **The record member's shape reads no source weight.** -/
theorem shape_weight (R : RecordReduction O) (w) :
    ({ R with weight := w } : RecordReduction O).shape = R.shape :=
  rfl

/-- **The record reductions at two gather draws differ only in their source weights.** -/
theorem records_eq_weight (rho sigma rho' sigma' : Fin view.logRecords → F128)
    (lambdas lambdas' : Fin 5 → F128) :
    view.records digits writes rho sigma lambdas =
      { view.records digits writes rho' sigma' lambdas' with
        weight := view.gatherWeight rho sigma lambdas } :=
  rfl

/-- **The record member's shape does not depend on the gather draw.** Only the source weights
read the gather draw, and the shape reads no weight. -/
theorem records_shape (rho sigma rho' sigma' : Fin view.logRecords → F128)
    (lambdas lambdas' : Fin 5 → F128) :
    (view.records digits writes rho sigma lambdas).shape =
      (view.records digits writes rho' sigma' lambdas').shape :=
  (congrArg RecordReduction.shape (records_eq_weight rho sigma rho' sigma' lambdas lambdas')).trans
    (shape_weight _ _)

/-- **The record claim has the fixed record shape.** -/
theorem BytecodeStatement.recordClaim_shape
    {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec}
    (st : BytecodeStatement host) : st.recordClaim.shape = recordShape view digits writes :=
  records_shape _ _ _ _ _ _

/-- **The add-ons' claims other than the binary record member**, and where that member goes.

How to read it: `claims st a` are the claims of an add-on `a` other than `product`, at the
statement `st`. The add-on `product` hosts `before st`, then the record member, then
`after st`.

Why each field is there.
* `shapes`, `beforeShapes`, `afterShapes` and their laws: the shapes depend on the add-on only,
  as in Rust. So the transcript's shape is fixed before any draw.
* `off`: a disabled add-on hosts no claim (`ExtensionSlots.disabled_empty`).
* `binary`, `product_on`: the record member belongs to an enabled binary product add-on.

`crates/binary-jolt-verifier/src/verifier/memory.rs:46` (`BytecodeHosts::members`) -/
structure AddonClaims (cfg : Bytecode.Configuration) (S : Type) where
  /-- The shapes of each add-on's claims. -/
  shapes : Addon → List MemberShape
  /-- The claims of each add-on at each statement. -/
  claims : S → Addon → List (HostedClaim O)
  /-- Each add-on's claims have its fixed shapes. -/
  claims_shapes : ∀ st a, claimShapes (claims st a) = shapes a
  /-- A disabled add-on hosts no claim. -/
  off : ∀ st a, a.enabled cfg = false → claims st a = []
  /-- The add-on whose claims hold the record member. -/
  product : Addon
  /-- The record member's add-on is a binary product add-on. -/
  binary : product = .zbc ∨ product = .xgf128
  /-- The record member's add-on is enabled. -/
  product_on : product.enabled cfg = true
  /-- The shapes of the claims of `product` before the record member. -/
  beforeShapes : List MemberShape
  /-- The shapes of the claims of `product` after the record member. -/
  afterShapes : List MemberShape
  /-- The claims of `product` before the record member. -/
  before : S → List (HostedClaim O)
  /-- The claims of `product` after the record member. -/
  after : S → List (HostedClaim O)
  /-- The claims before the record member have their fixed shapes. -/
  before_shapes : ∀ st, claimShapes (before st) = beforeShapes
  /-- The claims after the record member have their fixed shapes. -/
  after_shapes : ∀ st, claimShapes (after st) = afterShapes

namespace AddonClaims

variable {cfg : Bytecode.Configuration}
  {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec}
  (A : AddonClaims (O := O) cfg (BytecodeStatement host))

/-- **The claims of each add-on**: for `product`, the record member between `before` and
`after`. -/
def memberOf (st : BytecodeStatement host) (a : Addon) : List (HostedClaim O) :=
  if a = A.product then A.before st ++ st.recordClaim :: A.after st else A.claims st a

/-- **The shapes of each add-on's claims**: for `product`, the record shape between the shapes
before and after it. -/
def addonShapes (a : Addon) : List MemberShape :=
  if a = A.product then A.beforeShapes ++ recordShape view digits writes :: A.afterShapes
  else A.shapes a

/-- **Each add-on's claims have its fixed shapes.** The record member's shape does not depend on
the gather draw. -/
theorem memberOf_shapes (st : BytecodeStatement host) (a : Addon) :
    claimShapes (A.memberOf st a) = A.addonShapes a := by
  unfold memberOf addonShapes
  by_cases h : a = A.product
  · rw [ite_eq_left h, ite_eq_left h]
    have hb := A.before_shapes st
    have ha := A.after_shapes st
    unfold claimShapes at hb ha ⊢
    rw [List.map_append, List.map_cons, hb, ha, BytecodeStatement.recordClaim_shape]
  · rw [ite_eq_right h, ite_eq_right h]
    exact A.claims_shapes st a

/-- **The earlier claims of the port reduction**: every add-on's claims in Rust's order.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:169` (the hosts before the ports) -/
def preceding (st : BytecodeStatement host) : List (HostedClaim O) :=
  bytecodeAddons.flatMap (A.memberOf st)

/-- **The fixed shapes of the earlier claims.** -/
def precedingShapes : List MemberShape :=
  bytecodeAddons.flatMap A.addonShapes

/-- **The earlier claims have the fixed shapes.** -/
theorem preceding_shapes (st : BytecodeStatement host) :
    claimShapes (A.preceding st) = A.precedingShapes := by
  unfold preceding precedingShapes claimShapes
  rw [List.map_flatMap]
  exact congrArg (fun f => bytecodeAddons.flatMap f) (funext fun a => A.memberOf_shapes st a)

end AddonClaims

section Script

variable {cfg : Bytecode.Configuration}
  {host : BinaryHost view (view.recordDrawCount digits writes) outerSpec joinSpec spec}
  (A : AddonClaims (O := O) cfg (BytecodeStatement host))
  (contracts : PortId → PortFamilyContract O (BytecodeStatement host)) (ids : List PortId)
  {shape : NativeShape}

/-- **The port reduction at other earlier shapes, cast to fixed ones.** The script is unchanged.
Only its type moves along the equality `h` of the earlier shapes. -/
def castPortScript {before fixed : List MemberShape} (h : before = fixed)
    (s : Choreo .oracle (.base O) O Unit Unit
      (PortOutput contracts ids × HostOutput shape (before ++ portShapes contracts ids))
      (portProtocolSpec contracts ids shape before)) :
    Choreo .oracle (.base O) O Unit Unit
      (PortOutput contracts ids × HostOutput shape (fixed ++ portShapes contracts ids))
      (portProtocolSpec contracts ids shape fixed) := by
  subst h
  exact s

/-- The output of the batch: its statement, the port output and the host output. -/
abbrev PortBatchOutput : Type :=
  BytecodeStatement host × PortOutput contracts ids ×
    HostOutput shape (A.precedingShapes ++ portShapes contracts ids)

/-- The protocol spec of the batch: the port reduction, then the output. -/
abbrev portBatchSpec : OracleProtocolSpec :=
  FreeM.append (portProtocolSpec contracts ids shape A.precedingShapes)
    fun _ => OracleProtocolSpec.done

/-- **The batch draws every challenge uniformly**: the port draw, the host's challenges, and
nothing after them. -/
instance portBatchUniform :
    Choreo.HasUniformChallenges (portBatchSpec A contracts ids (shape := shape)) :=
  @Choreo.HasUniformChallenges.append _ _
    (@Choreo.HasUniformChallenges.append _ _ inferInstance fun _ =>
      @Choreo.HasUniformChallenges.append _ _ inferInstance fun _ => inferInstance)
    fun _ => inferInstance

/-- **The scheduled `memory.bytecode` batch.** At the statement `st` it runs the port reduction
with the native claims `native st`, then every add-on's claims in Rust's order, then the port
claims. It outputs its statement, the port output and the host output.

How to read it: `A.preceding_shapes st` says the earlier claims have the fixed shapes. The
script casts the port reduction along it. The cast changes no move or check.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:160` (the call of
`prepare_ports_stream`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs:184`
(`prepare_ports_stream`) -/
def portBatchScript (native : BytecodeStatement host → NativePart O shape)
    (nativeTargets : BytecodeStatement host → Fin shape.claimCount → F128) :
    Choreo.OracleScript (BytecodeStatement host) O
      (PortBatchOutput A contracts ids (shape := shape)) O
      (portBatchSpec A contracts ids (shape := shape)) Unit Unit :=
  protocol
    input st
    run result, oracles data : O ← fun _ =>
      castPortScript contracts ids (A.preceding_shapes st)
        (portProtocol contracts ids (native st) (A.preceding st) (nativeTargets st) st)
    output (st, result), oracles data

/-- **The port claims at a statement and the port draws**, in key order. -/
def portFamilyClaims (st : BytecodeStatement host) (draws : Draws contracts ids) :
    List (HostedClaim O) :=
  ids.flatMap fun id =>
    (contracts id).claims st (familyDraws contracts ids (drawOf contracts ids draws) id)
      (firstMember contracts ids (A.preceding st).length id)

/-- **The batch's true inputs.** The native claims are true. At every value of the port draws,
every hosted claim's target is the sum of its summand over the Boolean cube. -/
def portBatchInput (native : BytecodeStatement host → NativePart O shape)
    (nativeTargets : BytecodeStatement host → Fin shape.claimCount → F128) :
    Set (BytecodeStatement host × O.Data) :=
  {input |
    (∀ i, nativeTargets input.1 i = Hosted.cubeSum ((native input.1).summand i input.2)) ∧
    ∀ draws, ∀ c ∈ portClaims contracts ids input.1 (drawOf contracts ids draws)
      (A.preceding input.1), c.target = Hosted.cubeSum (c.member.summand input.2)}

/-- **The port claims have the fixed port shapes**, at every statement and port draw. -/
theorem portFamilyClaims_shapes (st : BytecodeStatement host) (draws : Draws contracts ids) :
    claimShapes (portFamilyClaims A contracts ids st draws) = portShapes contracts ids := by
  simp only [portFamilyClaims, claimShapes, List.map_flatMap,
    BinaryJoltQed.Piop.Reduce.Ports.General.claims_map_shape, portShapes]

/-- **The batch's true outputs**: the host output is true for the members that the port
reduction hosts at the reported statement and port draws. They are the scheduled members: every
add-on's claims in Rust's order, then the port claims. -/
def portBatchOutput (native : BytecodeStatement host → NativePart O shape) :
    Set (PortBatchOutput A contracts ids (shape := shape) × O.Data) :=
  {output | (output.1.2.2, output.2) ∈ hostOutputLanguage (native output.1.1)
    (scheduledMembers (memberOf := A.memberOf output.1.1)
      (ports := portFamilyClaims A contracts ids output.1.1 output.1.2.1.draws)
      (A.memberOf_shapes output.1.1) (portFamilyClaims_shapes A contracts ids _ _))}

end Script

end BinaryJoltQed.Piop.Composition.Full.Schedule
