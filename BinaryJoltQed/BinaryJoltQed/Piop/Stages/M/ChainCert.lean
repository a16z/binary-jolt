import BinaryJoltQed.Piop.Stages.M.Chain.TailAux
import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles.Header
import BinaryJoltQed.Piop.Stages.M.Front.Published
import BinaryJoltQed.Piop.Stages.M.Tail.PointerFamily

/-!
# The certificate of the reserved RV64IM verifier

With reserved M ranks the verifier runs, after the trace commitment, the integer front, the hosted
`spartan.outer`, M registration, prefix `router.slots`, `router.cycles`, the M checks after it,
and the tail (`memory.read` to the auxiliary opening)
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:140-149` and lines 203-205;
`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). This file composes the three
oracle stages

```
bitzFrontOStage   (prime choice, auxiliary commitment, exponent checks)
reservedMiddle    (hosted spartan.outer, bridge, M checks after router.cycles)
rv64imTailOStage  (memory.read, memory.value, memory.bytecode, reduce.cycles, open.columns,
                   auxiliary opening)
```

at the hosted steps of RV64IM (`Rv64imContext.hostedSteps`), with the front beside the honest
trace for completeness (`Rv64imContext.HonestTrace`) and the tail beside the trace facts
`M.ReservedTraceFacts`, which no stage tests.

**Registration tests the hosted stage's sparse endpoints.** As in Rust, registration reads the
front's native endpoints followed by the zero claims of the sign extensions, the sparse members'
native endpoints and their digit positions
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:340-358`), so the hosted groups'
output claims and the sign-extension claims are tested there (`M.SparseEndpointsAgree`) and do
not reach the tail.

**The seam into the tail is a premise.** The middle leaves the claims that registration and the
M checks do not reduce: the front's advice claims and the earlier stages' carried claims
(`Rv64imContext.frontTailClaims`), the sparse members' advice claims and the auxiliary member's
output (`Rv64imContext.hostedTailClaims`), the output claims of `router.cycles` and the folded
claims of the M checks. The tail's input claims must give them back
(`Rv64imContext.TailChecksMiddle`), and the middle's output claims must give the tail's
(`Rv64imContext.MiddleReadiesTail`). Both depend on the map `toTail` from the middle's output to
the tail's input. The auxiliary part is proved in both directions
(`Rv64imContext.auxPost_iff_auxOpeningHolds`). For soundness the rest splits into three
premises: the front carries no earlier claim (`Rv64imContext.FrontCarriesNothing`, which no
stage tests, so `TailChecksMiddle` is false without it), and the tail's input claims give back
the advice claims (`Rv64imContext.TailChecksAdvice`) and the M checks' output claims
(`Rv64imContext.TailChecksCycles`). `MiddleReadiesTail` stays one premise.

**The verifier checks that the two cycle points agree before the tail.** The middle's output
claims say that the native and gather cycle points of `router.cycles` agree, and no stage of the
tail tests that. Rust rejects a proof whose gather point is not the native branch's point in
`router.cycles` (`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`); the reserved
verifier makes the same check between the middle and the tail
(`Rv64imContext.cyclePointCheck`), so the tail's seam premises may assume the agreement.

## Main definitions

* `Rv64imContext.ReservedPointsAgree`: the two cycle points of the middle's output agree.
* `Rv64imContext.cyclePointCheck`: the check of that agreement between the middle and the tail.
* `Rv64imContext.rv64imReservedOStage`: the reserved RV64IM verifier after the trace commitment.

## Main statements

* `Rv64imContext.reservedPointsAgree_of_post`: the points agree on the middle's output claims.
* `Rv64imContext.cyclePointCheck_cert`: the check is certified.
* `Rv64imContext.tailChecksMiddle_of_parts`: the tail's input claims give back the middle's
  output claims, from the parts of the seam.
* `Rv64imContext.rv64imReserved_cert`: it is certified at the planner's prime source, under the
  premises of its pieces and the seams that are not proved.
* `Rv64imContext.rv64imReservedStage_errBound`, `Rv64imContext.rv64imReservedStage_cErrBound`:
  its soundness error is the sum of the pieces' errors, and its completeness error is the
  probability that the prime sampler aborts.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer.Bridge (BridgeView PointerCertificateView wordBits)
open scoped ENNReal

namespace Rv64imContext

variable (ctx : Rv64imContext) (view : BridgeView ctx.front.extended)
  (certificate : PointerCertificateView view) (routes : Routes.Context)
  {frontCount sparseCount : ℕ}
  (split : frontCount + sparseCount = view.registration.endpointCount)
  (endpointsOf : ctx.FrontOut → Fin frontCount → F128)
  (sparseOf : M.HostedOuterOutput view ctx.hostedSteps → Fin sparseCount → F128)
  (sparseAdvice : M.HostedOuterOutput view ctx.hostedSteps →
    List (Integer.LogicalClaim ctx.front.plan.system.logBits))
  (advice : M.CyclesNativeOut view → F128)
  (tview : TableView view.admitted ctx.front.extended) (shape : CycleBatchShape view.admitted)
  (otherCount : ℕ) (sheets : tview.logCommittedSheets = view.pointer.committedSheetsLog)
  (size : familySize shape = certificate.readCount + otherCount)
  (oracle : TraceOracle tview) (aux : AuxClaimOracle ctx.front.levels ctx.front.extended)

/-- The output claims of the middle: the hosted claims, the router's and the M checks'. -/
abbrev ReservedMiddleOut : Type :=
  (M.HostedOuterOutput view ctx.hostedSteps × M.CyclesOut view) ×
    (ctx.reservedRecordView view certificate advice).Folded

/-- **The two cycle points of the middle's output agree**: the cycle point $r_3$ of the native
batch of `router.cycles` that the M checks carry is the gather member's. -/
def ReservedPointsAgree (w : ctx.ReservedMiddleOut view certificate advice) : Prop :=
  w.2.claims.claims.claims.claims.claims.1.r₃ = w.2.claims.claims.claims.claims.claims.2.r₃

/-- The tail at the RV64IM tensor claims (`M.pointerFamily`), on the bridge's trace. -/
abbrev reservedTail :=
  rv64imTailOStage view certificate tview shape ctx.front.levels otherCount
    (M.pointerFamily view certificate tview sheets size) view.trace oracle aux

variable (toTail : ctx.ReservedMiddleOut view certificate advice →
  MTailInput view certificate tview shape ctx.front.levels otherCount)

/-- **The middle's output claims give the tail's input claims** at `toTail`. This is unproved
here; completeness alone uses it. The tail reads the slot and cycle points, the claims of
`router.cycles`, the record claim of the M checks (`M.mRecordClaimHolds_of_bridgeCoverage`), the
front's advice claims as tensor claims and the auxiliary member's partials
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`). -/
def MiddleReadiesTail : Prop :=
  ∀ w e,
    (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e →
    MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux (toTail w) e

/-- **The tail's input claims give back the middle's output claims** at `toTail`, beside the
trace facts: every claim that the middle leaves is one that the tail tests. This is unproved
here; soundness uses it. The middle leaves the front's advice claims and the sparse members'
advice claims, which `reduce.cycles` tests as tensor claims
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`;
`crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`), the auxiliary member's output,
which the auxiliary opening tests, the earlier stages' carried claims (`frontTailClaims`), the
output claims of `router.cycles` and the M checks' folded claims.

It is false for a general context: no stage of the tail tests the carried claims, so with
`ctx.front.carried = ∅` an honest run satisfies the tail's input claims and not the middle's
output claims. `tailChecksMiddle_of_parts` proves it from `FrontCarriesNothing` and the parts
that the tail tests. -/
def TailChecksMiddle : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux (toTail w) e →
    M.ReservedTraceFacts view certificate e → ctx.ReservedPointsAgree view certificate advice w →
    (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e

/-- **The middle's output claims, unfolded**: the sparse members' advice claims and the
auxiliary member's output (`hostedTailClaims`), the front's claims that the tail tests and the
trace facts (`frontCarry`), and the output claims of the M checks, which carry the claims of
`router.cycles` that they do not test (`M.CyclesCarried`). -/
theorem reservedMiddle_post_iff (w : ctx.ReservedMiddleOut view certificate advice)
    (e : ctx.front.extended.Data) :
    (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e ↔
      (ctx.hostedTailClaims view sparseAdvice w.1.1 e ∧
        ctx.frontCarry view certificate w.1.1.2.1.1 e) ∧
      (M.postCyclesMStage (ctx.reservedRecordView view certificate advice)
        (M.CyclesCarried view)).Post w.2 e :=
  Iff.rfl

/-- **The front carries no claim of an earlier stage**: every pair of stage data and committed
data is in the front's carried set. This is unproved for a general context, which leaves the set
abstract. In the reserved RV64IM verifier the front runs right after the trace commitment and
reads no earlier claim, and the composition's front context carries none (`carried := Set.univ`
in `Piop/Composition/Full/Spine/Bigint/Front.lean`, `bundleContext`); no Rust check corresponds
to it. -/
def FrontCarriesNothing : Prop :=
  ∀ x, x ∈ ctx.front.carried

/-- **The tail's input claims give back the advice claims**: on true input claims of the tail at
`toTail w`, the front's advice claims and the sparse members' advice claims hold on the record
bits. This is unproved here; it is a fact of the map from the advice leaves to the tensor claims
of `reduce.cycles` (`front::advice_claims`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:348-350`;
`extend_integer_advice`, `crates/binary-jolt-verifier/src/verifier/reduce.rs:100-104`). -/
def TailChecksAdvice : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux (toTail w) e →
    (∀ claim ∈ (ctx.front.claims w.1.1.2.1.1.2).normalized.advice,
      claim.Holds (ctx.front.bits e.1)) ∧
    ∀ claim ∈ sparseAdvice w.1.1, claim.Holds (ctx.front.bits e.1)

/-- **The tail's input claims give back the M checks' output claims**: on true input claims of
the tail at `toTail w` and the trace facts, the folded claims of the M checks and the claims of
`router.cycles` that they carry (`M.CyclesCarried`) hold. This is unproved for a general
`toTail`: `memory.read`, `memory.bytecode` and `reduce.cycles` read the claims of
`router.cycles`, and `memory.bytecode` reads the record claim of the M checks
(`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`).
`Rv64imContext.tailChecksCycles_reservedTailInput` proves the record part at the tail input
built from the middle's output. -/
def TailChecksCycles : Prop :=
  ∀ w e, MTailInputHolds view certificate tview shape ctx.front.levels otherCount
      (M.pointerFamily view certificate tview sheets size) view.trace aux (toTail w) e →
    M.ReservedTraceFacts view certificate e → ctx.ReservedPointsAgree view certificate advice w →
    (M.postCyclesMStage (ctx.reservedRecordView view certificate advice)
      (M.CyclesCarried view)).Post w.2 e

/-- **The tail's input claims give back the middle's output claims** when the front carries no
earlier claim, the tail's input claims give back the advice claims and the M checks' output
claims, `toTail` passes the auxiliary member's output to the auxiliary opening (`toAux`), and the
opening reads the committed payload (`reads`). The auxiliary part is proved
(`auxPost_iff_auxOpeningHolds`). -/
theorem tailChecksMiddle_of_parts (carried : ctx.FrontCarriesNothing)
    (checksAdvice : ctx.TailChecksAdvice view certificate sparseAdvice advice tview shape
      otherCount sheets size aux toTail)
    (checksCycles : ctx.TailChecksCycles view certificate advice tview shape otherCount sheets
      size aux toTail)
    (toAux : ∀ w, (toTail w).aux = ctx.hostedAuxClaim view w.1.1)
    (reads : ∀ e, aux.f e = e.2) :
    ctx.TailChecksMiddle view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount sheets size aux toTail := by
  intro w e tail facts agree
  have holds := tail.aux
  rw [toAux w] at holds
  exact (ctx.reservedMiddle_post_iff view certificate routes split endpointsOf sparseOf
    sparseAdvice advice w e).mpr
    ⟨⟨⟨(checksAdvice w e tail).2,
        (ctx.auxPost_iff_auxOpeningHolds view aux reads w.1.1 e).mpr holds⟩,
      ⟨carried _, (checksAdvice w e tail).1⟩, facts⟩, checksCycles w e tail facts agree⟩

/-- **The check that the two cycle points agree**, between the middle and the tail: the verifier
checks `ReservedPointsAgree` and passes the middle's output on. Rust makes this check in
`router.cycles`: it rejects a proof whose gather endpoint point is not the native branch's point
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:680-687`). The check reads only the two
points, which the M checks do not change, so making it after them rejects the same runs. For
completeness its output claims are the middle's. For soundness they are the middle's output
claims for outputs whose points agree: the check tests the agreement, and the tail tests the
rest (`TailChecksMiddle`). -/
def cyclePointCheck :
    OStage ctx.front.extended ctx.front.extended (ctx.ReservedMiddleOut view certificate advice)
      (ctx.ReservedMiddleOut view certificate advice) :=
  open Classical in
  { OStage.ofStage (checkStage "cycle points"
      (fun w => decide (ctx.ReservedPointsAgree view certificate advice w)) id
      (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post
      fun w e => ctx.ReservedPointsAgree view certificate advice w →
        (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
          (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) with
    CompletePost := (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf
      sparseOf (ctx.hostedTailClaims view sparseAdvice) advice).Post }

/-- **The points agree on the middle's output claims**: the M checks carry the output claims of
`router.cycles`, which record it (`M.rv64imCyclesConcreteStage_pointsAgree`). -/
theorem reservedPointsAgree_of_post {w : ctx.ReservedMiddleOut view certificate advice}
    {e : ctx.front.extended.Data}
    (post : (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e) :
    ctx.ReservedPointsAgree view certificate advice w :=
  M.rv64imCyclesConcreteStage_pointsAgree view
    (z := M.withTrueGather view w.2.claims.claims.claims.claims.claims e) post.2.1.1

/-- **The check of the cycle points is certified**: the middle's output claims pass it and stay
true, and a passed check with the soundness claims gives the middle's output claims. -/
theorem cyclePointCheck_cert :
    (ctx.cyclePointCheck view certificate routes split endpointsOf sparseOf sparseAdvice
      advice).Cert := by
  classical
  have keep := checkStage_cert (name := "cycle points")
    (test := fun w => decide (ctx.ReservedPointsAgree view certificate advice w)) (next := id)
    (Pre := (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post)
    (Post := (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post)
    (fun w e post => ⟨decide_eq_true (ctx.reservedPointsAgree_of_post view certificate routes
      split endpointsOf sparseOf sparseAdvice advice post), post⟩) fun _ _ _ post => post
  have test := checkStage_cert (name := "cycle points")
    (test := fun w => decide (ctx.ReservedPointsAgree view certificate advice w)) (next := id)
    (Pre := (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
      (ctx.hostedTailClaims view sparseAdvice) advice).Post)
    (Post := fun w e => ctx.ReservedPointsAgree view certificate advice w →
      (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).Post w e)
    (fun w e post => ⟨decide_eq_true (ctx.reservedPointsAgree_of_post view certificate routes
      split endpointsOf sparseOf sparseAdvice advice post), fun _ => post⟩)
    fun _ _ passed post => post (of_decide_eq_true passed)
  exact ⟨keep.toOStage.keeps, keep.toOStage.complete, test.toOStage.sound, keep.toOStage.bound⟩

/-- **The reserved RV64IM verifier after the trace commitment**: the integer front beside the
honest trace for completeness, then the middle at the hosted steps of RV64IM from the start of the
hosted prologue, the check that its two cycle points agree, then the tail at `toTail` beside the
trace facts. -/
def rv64imReservedOStage :=
  (((ctx.bitzFrontOStage.besideHonest (ctx.HonestTrace view certificate routes)).seq
      (OStage.ofStage
        (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice))
      (prologueStart ctx.hostedSteps)).seq
    (ctx.cyclePointCheck view certificate routes split endpointsOf sparseOf sparseAdvice advice)
      id).seq
    ((ctx.reservedTail view certificate tview shape otherCount sheets size oracle
      aux).beside (M.ReservedTraceFacts view certificate)) toTail

/-- **The reserved RV64IM verifier is certified**, at the hosted steps of RV64IM. Its premises
are those of the pieces: the context's prime source is the one the planner chooses (`planned`,
of the front; the planner's fixed prime is above the residual bound, so there is no premise on
the prime), the front's endpoint values are its native claims (`agree`, of the bridge), the
sparse endpoints are the hosted claims that registration tests (`sparse`, of the bridge),
the `Advice(r₃)` cell is the advice selector (`adviceTrue`, of the M checks), and the tail's
`cells`; and the seam into the tail (`ready` for completeness; for soundness the front carries
no earlier claim, `carried`, and the tail's input claims give back the advice claims,
`checksAdvice`, and the M checks' output claims, `checksCycles`, at a map `toTail` that passes
the auxiliary member's output to an opening of the committed payload, `toAux` and `reads`).
The seam from the front into the hosted stage is proved: for soundness the hosted stage's input
claims give back the front's output claims beside the claims it carries to the tail
(`front_post_of_hostedOuter_pre`), and for completeness the front's output and the honest trace
give the hosted stage's input claims (`hostedOuter_pre_of_front`). -/
theorem rv64imReserved_cert {hProth : Integer.ProthPrimesPrime}
    {hCount : Integer.PublishedPrimeCountBound} (planned : ctx.PlannedSource hProth hCount)
    (agree : ctx.FrontEndpointsAgree view split endpointsOf)
    (sparse : M.SparseEndpointsAgree view ctx.hostedSteps split sparseOf
      (ctx.hostedTailClaims view sparseAdvice))
    (adviceTrue : M.AdviceCellTrue view advice) {rows : Spec.Shape} (inst : Spec.Instance rows)
    (read : ctx.front.extended.Data → Spec.Instance.Sheets rows)
    (decoded : view.straddles = inst.decodeStraddle ∘ read)
    (noZicclsm : rows.configuration.zicclsm = false)
    (cells : PointerCellsAgree view tview)
    (ready : ctx.MiddleReadiesTail view certificate routes split endpointsOf sparseOf
      sparseAdvice advice tview shape otherCount cells.sheets size aux toTail)
    (carried : ctx.FrontCarriesNothing)
    (checksAdvice : ctx.TailChecksAdvice view certificate sparseAdvice advice tview shape
      otherCount cells.sheets size aux toTail)
    (checksCycles : ctx.TailChecksCycles view certificate advice tview shape otherCount
      cells.sheets size aux toTail)
    (toAux : ∀ w, (toTail w).aux = ctx.hostedAuxClaim view w.1.1)
    (reads : ∀ e, aux.f e = e.2) :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount cells.sheets size oracle aux toTail).Cert := by
  refine (((((ctx.bitzFrontOStage_cert_planned planned).besideHonest
      (ctx.HonestTrace view certificate routes)).seq
      (ctx.reservedMiddle_cert view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice
        sparse adviceTrue
        (M.noStraddleRecords_of_rv64im view inst read decoded noZicclsm)).toOStage
      (fun y e post => ctx.hostedOuter_pre_of_front view certificate routes split endpointsOf agree
        post.1 (post.2 e rfl))
      fun y e pre => ctx.front_post_of_hostedOuter_pre view certificate routes split endpointsOf
        agree pre).seq
      (ctx.cyclePointCheck_cert view certificate routes split endpointsOf sparseOf sparseAdvice
        advice) (fun _ _ post => post) fun _ _ pre => pre).seq
    ((M.rv64imTailOStage_cert_pointerFamily (oracle := oracle) (aux := aux)
      (agrees := cells.tableAgrees) (cells := cells) (size := size)).beside _)
    (fun w e post => ⟨ready w e post,
      (ctx.frontCarry_of_kept view certificate ctx.hostedSteps _ post.1).2⟩)
    fun w e pre => ctx.tailChecksMiddle_of_parts view certificate routes split endpointsOf
      sparseOf sparseAdvice advice tview shape otherCount cells.sheets size aux toTail
      carried checksAdvice checksCycles toAux reads w e pre.1 pre.2)

/-- **The soundness error of the reserved RV64IM verifier** is the sum of the pieces' errors:
the front's prefix and exponent checks, the hosted `spartan.outer` (in closed form by
`hostedOuterStage_errBound`), the bridge (`M.registerThenCycles_errBound`), the M checks
$(m + 2 + [r > 0])/|F|$, and the tail (`rv64imTailErrBound_eq`). -/
theorem rv64imReservedStage_errBound :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount sheets size oracle aux toTail).errBound =
      ctx.prefixErrorBound + ctx.exponentErrorBound +
        ((hostedOuterStage view.trace view.bytecode.pub (rv64imRouteTensors routes) ctx.hostedSteps
            (M.hostedBridgeRest view split endpointsOf
              (ctx.frontCarry view certificate))).errBound +
          (M.registerThenCycles view routes (M.bridgeTrueValues view routes)).errBound +
          ((view.logRecords + 2 +
            if (M.bridgeCycleSources view).readCount = 0 then 0 else 1 : ℕ) : ℝ≥0∞) /
            Fintype.card F128) +
        rv64imTailErrBound view certificate tview shape ctx.front.levels view.trace
          oracle aux := by
  change ctx.bitzFrontOStage.errBound +
      (ctx.reservedMiddle view certificate routes ctx.hostedSteps split endpointsOf sparseOf
        (ctx.hostedTailClaims view sparseAdvice) advice).errBound + 0 +
      rv64imTailErrBound view certificate tview shape ctx.front.levels view.trace
        oracle aux = _
  rw [add_zero, bitzFrontOStage_errBound, reservedMiddle_errBound]

/-- **The completeness error of the reserved RV64IM verifier** is the probability that the
prime sampler aborts: the middle and the tail are perfectly complete. -/
theorem rv64imReservedStage_cErrBound :
    (ctx.rv64imReservedOStage view certificate routes split endpointsOf sparseOf sparseAdvice advice
      tview shape otherCount sheets size oracle aux toTail).cErrBound =
      Integer.primeAbortProbability ctx.source := by
  change ctx.bitzFrontOStage.cErrBound + 0 + 0 + 0 = _
  rw [add_zero, add_zero, add_zero, bitzFrontOStage_cErrBound]

end Rv64imContext

end BinaryJoltQed.Piop.Stages
