import BinaryJoltQed.Piop.Stages.M.Front.Cert
import BinaryJoltQed.Piop.Stages.M.Bridge.HostedSeam
import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Reserved
import BinaryJoltQed.Piop.Stages.M.Tail.BytecodeDefs

/-!
# The middle of the reserved RV64IM verifier

With reserved M ranks the verifier runs the integer front, then the hosted `spartan.outer`,
M registration, `router.slots` in prefix mode, `router.cycles` and the M checks after it, then
the tail (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149` for the front,
lines 203-205 for registration after the outer stage). This file states the two seams that meet
the front and the M checks, and composes the middle stage.

**The front's output claims are split.** Registration reads the front's native endpoints
(`stream.rs:335-342`, `register_integer`), the hosted members of `spartan.outer` read the decoder
pieces and the auxiliary claims, and the advice claims built from the front's leaves
(`front::advice_claims`, lines 332-334) go to `reduce.cycles` in the tail
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). So the hosted stage's input claims
do not give back the front's advice claims: a false advice claim of the front survives
`spartan.outer` and the bridge, and only `reduce.cycles` tests it. The hosted stage therefore
carries the advice claims and the earlier stages' carried claims in its claims `Rest`
(`Rv64imContext.frontTailClaims`, in `Rv64imContext.frontCarry`), and the tail must give them
back.

**Registration also reads the hosted stage's sparse endpoints.** Rust registers the front's
native endpoints followed by the zero claims of the sign extensions, the sparse members' native
endpoints and their digit positions (`stream.rs:324-342`, `append_sparse`), so registration tests
the hosted groups' output claims (`M.SparseEndpointsAgree`). What it does not test, the sparse
members' advice claims and the auxiliary member's output (`Left`), passes beside the M checks to
the tail.

**The trace facts pass beside the whole middle.** The M checks need, for completeness, facts of
an honest trace that no stage tests: the pointer identities, one-hot pointer digits and the
coverage identity at every cycle (`M.ReservedTraceFacts`). They ride in the same carried claims.

**The router's claims pass into the M checks.** The M checks after `router.cycles` read the
cycle point $r_3$, the gather's output and the `Advice(r₃)` cell. Their input claims say that the
gather's weights and column reads are true; the rest of the output claims of `router.cycles`, the
native cells and the gather's other cells, they keep in their own carried claims
(`M.CyclesCarried`), so the M checks' input claims give back those of `router.cycles`
(`M.cyclesPost_iff_carried`), and the hosted claims that the M checks do not read pass beside
them (`Stage.seqCarry`). The weights and column reads are not carried into the tail, which reads
them only through the record claim and the folded column claim.

## Main definitions

* `M.ReservedTraceFacts`: the facts of an honest trace that the M checks need.
* `M.AdviceCellTrue`: the `Advice(r₃)` output claim of `router.cycles` is the advice selector's
  extension.
* `M.CyclesCarried`: the claims of `router.cycles` that the M checks carry into the tail.
* `Rv64imContext.frontTailClaims`: the front's output claims that the tail tests.
* `Rv64imContext.frontCarry`: those claims and the trace facts.
* `Rv64imContext.reservedMiddle`: the hosted `spartan.outer`, the bridge and the M checks.

## Main statements

* `M.cyclesPost_iff_carried`: the output claims of `router.cycles` are the carried claims with
  true weights and column reads.
* `Rv64imContext.reservedMiddle_cert`: the middle is certified under `M.AdviceCellTrue`.
* `Rv64imContext.reservedMiddle_errBound`: its error is the hosted stage's, the bridge's and the
  M checks'.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open Integer.Bridge (BridgeView PointerCertificateView PointerIdentities liveCountTable)
open scoped ENNReal

namespace M

variable {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)

/-- **The facts of an honest trace that the M checks and the tail need**: the pointer
identities hold, the pointer digits of the live records are one-hot with zero padding, at every
cycle the live count plus the other families' count is the advice selector, no store changes a
protected word, the final RAM agrees with the public outputs, the final configured row is the
claimed halt, and the first cycle fetches the entry PC. No stage of the middle tests them; the
first three make the M checks' input claims true (`M.bridgeRecordView_coveragePre`), and the last
four give the claims of `memory.read` and `memory.bytecode` that no stage of the middle leaves.
In RV64I the deferred side families of `router.slots` bind the protected-write, output and entry
claims (`DeferredSlotInvariants`); no output claim of the reserved RV64IM middle states them, so
completeness takes them from the honest trace. Rust checks the coverage identity at $r_3$
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:262-280`, `check_coverage`) and draws the
pointer certificate from these digits (lines 159-170, `prepare`).
`Integer.Bridge.pointerIdentities_holds` proves the identities from the trace outside this
layer. -/
structure ReservedTraceFacts (d : O.Data) : Prop where
  /-- The pointer certificate identities. -/
  identities : PointerIdentities view certificate d
  /-- The live pointer digits are one-hot, with zero padding. -/
  hot : view.pointer.OneHot view.live d
  /-- The coverage identity at every cycle. -/
  coverage : ∀ cycle, liveCountTable view d cycle + view.otherCountTable d cycle =
    view.adviceTable d cycle
  /-- No store changes a protected word: the protected-write residual on the configured rows
  extends to zero at every point, the claim `P(p, r₃) = 0` of `memory.read`
  (`ProtectedStoresKeep` for RV64I). -/
  protectedWrites : ∀ (p : Fin 6 → F128) (r : Fin view.admitted.logT → F128),
    twoPartValue p r (protectedResidual (view.trace d) · · view.bytecode.pub) = 0
  /-- The final RAM agrees with the public outputs under the I/O mask on the configured rows,
  the claim `outputs` of `memory.read` at every bit point (`OutputsAgree` for RV64I). -/
  outputs : ∀ (p : Fin 6 → F128) k, outputResidual (view.trace d) p k view.bytecode.pub = 0
  /-- The final configured row is the halt that the statement's panic bit claims, the claim of
  the halt check of `memory.bytecode`. -/
  halts : ConfiguredFinalRowHalts view.bytecode
  /-- The first cycle fetches the entry PC on the configured rows: $\mathrm{PC}[i, 0]$ is bit
  $i$ of the entry PC, the claim of the entry term of `memory.bytecode` (`EntryPc` for RV64I,
  which the deferred side family of `router.slots` binds there).
  `crates/binary-jolt-verifier/src/claims/bytecode_read.rs:646-648` -/
  entry : EntryPc view.admitted.widths (fieldTable (view.trace d)) view.bytecode.pub

/-- The native output claims of `router.cycles` for RV64IM. -/
abbrev CyclesNativeOut : Type :=
  CycleRoutersOutput view.admitted.logT
    (rv64imCycleRouters view.admitted view.bytecode view.trace).Cell

/-- The output claims of `router.cycles` for RV64IM: the native claims and the gather's. -/
abbrev CyclesOut : Type := CyclesNativeOut view × (bridgeCycleSources view).gather.Out

/-- **The `Advice(r₃)` claim of `router.cycles` is the advice selector's extension**: on the
output claims of `router.cycles`, the native cell `advice z` is the advice selector
`view.adviceTable` at the gather's cycle point $r_3$, which the M checks read. This is unproved
here. The native value that gives it is the wire cell `M.adviceWire`: its output claim is the
fetched `ADVICE` row indicator (`rv64imAdviceTable`), the table that `BridgeView.adviceTable`
fetches, read at the native batch's cycle point (`M.adviceWire_eq`); Rust reads the one wire
value for both (`crates/binary-jolt-verifier/src/claims/router_cycle.rs:72-76`). What is missing
is that the native cycle point and the gather's are the same: both are the point of the one
hosted batch in every run, and Rust rejects a proof whose gather point is not the native branch's
point (`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`), but the output claims of
`router.cycles` do not say so. Without that,
output claims whose two points differ, with different advice extensions at them, satisfy the
stage's output claims and not this one. -/
def AdviceCellTrue (advice : CyclesNativeOut view → F128) : Prop :=
  ∀ z d, (rv64imCyclesConcreteStage view).Post z d →
    advice z.1 = multilinearAt z.2.r₃ (view.adviceTable d)

/-- **The output of `router.cycles` with the gather's weights and column reads made true**: the
sent weights $W_j(r_3)$ and the sent column reads are replaced by their true values at $r_3$, and
the native cells and the gather's other cells are kept. -/
def withTrueGather (z : CyclesOut view) (d : O.Data) : CyclesOut view :=
  (z.1, { z.2 with
    weights := (bridgeCycleSources view).gather.honestWeights z.2.state z.2.r₃ d
    words := (bridgeCycleSources view).gather.honestWords z.2.state z.2.r₃ d })

/-- **The claims of `router.cycles` that the M checks carry into the tail**: the output claims of
`router.cycles` once the gather's weights and column reads are made true (`withTrueGather`), that
is the native cells, the mirror side and the gather's other cells. The weights and the column
reads are not carried: the M checks' input claims give them back (`RecordView.PushedHold`,
`RecordView.ReadsHold`), and the tail reads them only through the record claim
$\sum_j c_j W_j + \beta\,\mathrm{count}_M$ and the folded column claim
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:176-187`). -/
def CyclesCarried (z : CyclesOut view) (d : O.Data) : Prop :=
  (rv64imCyclesConcreteStage view).Post (withTrueGather view z d) d

/-- With true weights and column reads, making them true changes nothing. -/
theorem withTrueGather_eq {z : CyclesOut view} {d : O.Data}
    (pushed : z.2.weights = (bridgeCycleSources view).gather.honestWeights z.2.state z.2.r₃ d)
    (reads : z.2.words = (bridgeCycleSources view).gather.honestWords z.2.state z.2.r₃ d) :
    withTrueGather view z d = z := by
  obtain ⟨n, s, r, w, c⟩ := z
  dsimp only at pushed reads
  simp only [withTrueGather, ← pushed, ← reads]

/-- **The output claims of `router.cycles` are the carried claims with true weights and column
reads**: the gather's output claim says that the sent weights and cells are the true ones, and
the carried claims keep every part except the weights and the column reads. -/
theorem cyclesPost_iff_carried (advice : CyclesNativeOut view → F128) (z : CyclesOut view)
    (d : O.Data) :
    (rv64imCyclesConcreteStage view).Post z d ↔
      CyclesCarried view z d ∧
        (bridgeRecordView view certificate (bridgeCycleSources view) advice).PushedHold z d ∧
        (bridgeRecordView view certificate (bridgeCycleSources view) advice).ReadsHold z d := by
  constructor
  · intro post
    have pushed := post.1.2.1
    have reads := post.1.2.2
    refine ⟨?_, pushed, reads⟩
    rw [CyclesCarried, withTrueGather_eq view pushed reads]
    exact post
  · rintro ⟨carried, pushed, reads⟩
    rw [CyclesCarried, withTrueGather_eq view pushed reads] at carried
    exact carried

end M

namespace Rv64imContext

variable (ctx : Rv64imContext) (view : BridgeView ctx.front.extended)
  (certificate : PointerCertificateView view)

/-- The output claims of the integer front: the carried claims beside the leaf split. -/
abbrev FrontOut : Type := ctx.front.Stage × ctx.front.Split

/-- **The front's output claims that the tail tests**: the carried claims of the earlier stages
and the front's advice claims on the record bits. Rust builds tensor claims from the advice leaves
(`front::advice_claims`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`)
and hands them to `reduce.cycles` (`crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`,
`extend_integer_advice`). The front's other output claims are tested in the middle: the native
claims by registration (`stream.rs:335-342`), the decoder pieces and the auxiliary claims by the
hosted members of `spartan.outer`. -/
def frontTailClaims (y : ctx.FrontOut) (e : ctx.front.extended.Data) : Prop :=
  (y.1, e.1) ∈ ctx.front.carried ∧
    ∀ claim ∈ (ctx.front.claims y.2).normalized.advice, claim.Holds (ctx.front.bits e.1)

/-- **The claims that the hosted stage carries for the front**: the front's output claims that
the tail tests (`frontTailClaims`), and the trace facts. -/
def frontCarry (y : ctx.FrontOut) (e : ctx.front.extended.Data) : Prop :=
  ctx.frontTailClaims y e ∧ M.ReservedTraceFacts view certificate e

variable {n : ℕ} (routes : Routes.Context)
  (steps : Fin n → DrawStep ctx.front.extended ctx.FrontOut)
  {frontCount sparseCount : ℕ}
  (split : frontCount + sparseCount = view.registration.endpointCount)
  (endpointsOf : ctx.FrontOut → Fin frontCount → F128)
  (sparseOf : M.HostedOuterOutput view steps → Fin sparseCount → F128)
  (Left : M.HostedOuterOutput view steps → ctx.front.extended.Data → Prop)

variable (advice : M.CyclesNativeOut view → F128)

/-- The record view of the M checks on the bridge, at the RV64IM cycle gather. -/
abbrev reservedRecordView :=
  M.bridgeRecordView view certificate (M.bridgeCycleSources view) advice

/-- **The middle of the reserved RV64IM verifier**: the hosted `spartan.outer` carrying the
front's claims, then the bridge, which registers the front's endpoints `endpointsOf` followed by
the hosted stage's sparse endpoints `sparseOf`, then the M checks after `router.cycles` on the
router's output. The M checks carry the claims of `router.cycles` they do not test
(`M.CyclesCarried`), and the hosted claims that registration does not test (`Left`) and the
carried front claims pass beside them.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:203-205` -/
def reservedMiddle :=
  (M.hostedOuterThenBridge view routes steps split endpointsOf sparseOf
      (ctx.frontCarry view certificate) Left).seqCarry
    (M.postCyclesMStage (ctx.reservedRecordView view certificate advice)
      (M.CyclesCarried view)) Prod.snd
    fun y e => M.hostedBridgeKept view steps (ctx.frontCarry view certificate) Left y.1 e

/-- The carried front claims and trace facts in the hosted claims that the bridge leaves. -/
theorem frontCarry_of_kept {y : M.HostedOuterOutput view steps} {e : ctx.front.extended.Data}
    (kept : M.hostedBridgeKept view steps (ctx.frontCarry view certificate) Left y e) :
    ctx.frontCarry view certificate y.2.1.1 e :=
  kept.2

/-- **The middle is certified** under `M.SparseEndpointsAgree` and `M.AdviceCellTrue`. The
sparse endpoints that registration tests are the hosted claims it does not carry; the output
claims of `router.cycles`, the carried trace facts and the advice cell give the M checks' input
claims (`M.bridgeRecordView_coveragePre`); the M checks' input claims carry the router's output
claims back. -/
theorem reservedMiddle_cert (sparse : M.SparseEndpointsAgree view steps split sparseOf Left)
    (adviceTrue : M.AdviceCellTrue view advice) (none : ∀ d, M.NoStraddleRecords view d) :
    (ctx.reservedMiddle view certificate routes steps split endpointsOf sparseOf Left
      advice).Cert := by
  refine (M.hostedOuterThenBridge_cert view routes steps split endpointsOf sparseOf _ Left
      sparse none).seqCarry
    (M.RecordView.postCyclesMStage_cert _ _) (fun y e post => ⟨?_, post.1⟩)
    fun y e pre kept => ⟨kept, (M.cyclesPost_iff_carried view certificate advice y.2 e).mpr
      ⟨pre.1.1, pre.2.2.1, pre.2.1⟩⟩
  have facts := (ctx.frontCarry_of_kept view certificate steps Left post.1).2
  exact M.bridgeRecordView_coveragePre _ view certificate _ advice _ y.2 e
    (M.rv64imCyclesConcreteStage_post_routed view post.2)
    ⟨((M.cyclesPost_iff_carried view certificate advice y.2 e).mp post.2).1,
      adviceTrue y.2 e post.2⟩ facts.identities facts.hot facts.coverage

/-- **The error of the middle**: the hosted `spartan.outer`'s, the bridge's (registration,
prefix `router.slots`, `router.cycles`) and the M checks' $(m + 2 + [r > 0])/|F|$. -/
theorem reservedMiddle_errBound :
    (ctx.reservedMiddle view certificate routes steps split endpointsOf sparseOf Left
        advice).errBound =
      (hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors routes) steps
          (M.hostedBridgeRest view split endpointsOf
            (ctx.frontCarry view certificate))).errBound +
        (M.registerThenCycles view routes (M.bridgeTrueValues view routes)).errBound +
        ((view.logRecords + 2 +
          if (M.bridgeCycleSources view).readCount = 0 then 0 else 1 : ℕ) : ℝ≥0∞) /
          Fintype.card F128 := by
  change _ + _ + (M.postCyclesMStage (ctx.reservedRecordView view certificate advice) _).errBound =
    _
  rw [M.bridgeRecordView_errBound]

end Rv64imContext

end BinaryJoltQed.Piop.Stages
