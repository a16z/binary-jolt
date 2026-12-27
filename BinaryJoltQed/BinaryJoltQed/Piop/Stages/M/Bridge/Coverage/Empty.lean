import BinaryJoltQed.Piop.Stages.M.Bridge.CoverageCert
import BinaryJoltQed.Piop.Stages.OpeningsCert
import BinaryJoltQed.Piop.Stages.ScopeBlock

/-!
# The M checks after `router.cycles` for a kept coverage with no pointer

The verifier chooses the M checks after `router.cycles` by whether it keeps the registered M
coverage. It registers the coverage whenever the configuration has M
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:333-335`), but keeps it only
when the statement has integer records, that is when the M placement has a pointer
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:368-373`,
`crates/binary-jolt-verifier/src/statement/integer.rs:22-26`). The pointer exists exactly when
some opcode has a positive capacity
(`crates/binary-jolt-arith/src/integer/advice.rs:51-78`,
`crates/binary-jolt-arith/src/integer/placement.rs:368-371`).

This file models a path that Rust does not take: the coverage is kept, but the placement has no
pointer. On this path the verifier would run the block `M.emptyPostCyclesM`:

```
protocol
  input x
  run y ← fun _ => (emptyCoverageCheckStage V Rest).script x
  run u, oracles o ← fun _ => (emptyReadPlanStage V Rest).script y
  output u, oracles o
```

The two `run` lines:

1. `emptyCoverageCheckStage` reads no coverage contribution: `read_coverage` reads a vector of
   length zero and binds no event
   (`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:136-156`), and `check_coverage`
   takes $\mathrm{count}_M = 0$, checks the advice coverage equation $0 + a = 0$, where $a$ is
   the rest of the advice residual, and absorbs nothing
   (`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:262-280`). Without a pointer
   `router.cycles` sends $\mathrm{Advice}(r_3)$ only for another family
   (`crates/binary-jolt-verifier/src/proof/router_cycle.rs:100-110`, `mul` is false). The
   verifier draws no pointer certificate vector and returns no record reduction, so
   `memory.bytecode` hosts no M record member
   (`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:172-174`).
2. `emptyReadPlanStage` draws one coefficient $\gamma_k$ per read of the read plan and hands
   $\sum_k \gamma_k\,\mathrm{read}_k$ to `reduce.cycles`
   (`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim`,
   lines 137-169). Without reads it draws nothing.

Rust instead drops the coverage of such a statement and runs only the advice coverage check with
$\mathrm{count}_M = 0$ (`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782`), which is
`M.absentPostCyclesStage` (`Coverage/Absent.lean`). The two paths make the same check, and at
read count zero the path here costs what the absent check costs
(`M.EmptyView.emptyPostCyclesMStage_errBound_zero`). A reserved table with no live record has a
pointer and runs the pointer checks (`reservedEmpty_coveragePre`, `Coverage/Reserved.lean`).

## Main definitions

* `M.EmptyView`: the column reads and the rest of the advice residual, and their true values.
* `M.emptyCoverageCheckStage`: the coverage check $0 + a = 0$, with no message.
* `M.emptyReadPlanStage`: the draw of the read coefficients $\gamma$.
* `M.emptyPostCyclesM`, `M.emptyPostCyclesMTranscript`: the block of the two, and its transcript.
* `M.emptyPostCyclesMStage`: the block as a stage, from `M.EmptyView.CoveragePre` to
  `M.EmptyView.FoldedPost`.

## Main statements

* `M.emptyPostCyclesM_eq_bind`: the block is its two `run` lines, by `rfl`.
* `M.eval_emptyPostCyclesM`: the verifier checks $0 + a = 0$ and outputs the input claims
  beside $\gamma$.
* `M.EmptyView.emptyCoverageCheckStage_cert`: the coverage check is certified with error zero.
* `M.EmptyView.emptyReadPlanStage_cert`: the read coefficients are certified with error
  $[r > 0]/|F|$.
* `M.EmptyView.emptyPostCyclesMStage_cert`, `M.EmptyView.emptyPostCyclesMStage_errBound`: the
  checks are certified with error $[r > 0]/|F|$, against $(m + 2 + [r > 0])/|F|$ for the
  pointer checks of a reserved table (`M.RecordView.postCyclesMStage_errBound`).
* `M.EmptyView.emptyPostCyclesMStage_errBound_zero`: at read count zero the error is zero.

## Implementation notes

The read count $r$ is a parameter: this file does not derive it from the read plan of an
unreserved table, and `router.cycles` registers no M gather without a pointer
(`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp CoreDefinitions
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal ProbabilityTheory Interactive.Choreo.ProtocolNotation

namespace M

/-- **The values the M checks after `router.cycles` read for an unreserved M table**, for `r`
column reads, from input claims of type `I`: the column reads and the rest of the advice residual
(the port flag counts plus $\mathrm{Advice}(r_3)$ when sent) that the input carries, and their
true values.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:142-152` -/
structure EmptyView (O : OracleBundle) (I : Type) (r : ℕ) where
  /-- The column reads $\mathrm{read}_k$ that `router.cycles` sent, in read-plan order. -/
  reads : I → Fin r → F128
  /-- The rest $a$ of the advice residual: the port flag counts plus $\mathrm{Advice}(r_3)$
  when sent. -/
  advice : I → F128
  /-- The true column reads $\overline{\mathrm{read}}_k$ on the committed data. -/
  trueReads : I → O.Data → Fin r → F128
  /-- The true rest $\bar a$ of the advice residual on the committed data. -/
  trueAdvice : I → O.Data → F128

namespace EmptyView

variable {O : OracleBundle} {I : Type} {r : ℕ} (V : EmptyView O I r)
  (Rest : I → O.Data → Prop)

/-- **The claims every stage passes on**: the claims `Rest` of other components and a true
rest $a = \bar a$ of the advice residual.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:142-152` -/
def Keep (x : I) (d : O.Data) : Prop := Rest x d ∧ V.advice x = V.trueAdvice x d

/-- **The column reads are true**: each read $\mathrm{read}_k$ of the read plan is the value of
its column at the cycle point.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
def ReadsHold (x : I) (d : O.Data) : Prop := V.reads x = V.trueReads x d

/-- **The input claims**: the carried claims, true column reads and the coverage identity
$0 + \bar a = 0$ with no M contribution.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:262-280` -/
def CoveragePre (x : I) (d : O.Data) : Prop :=
  V.Keep Rest x d ∧ V.ReadsHold x d ∧ 0 + V.trueAdvice x d = 0

/-- **The claims after the coverage check**: the carried claims and true column reads; the
coverage identity is checked and dropped.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:262-280` -/
def CheckedPost (x : I) (d : O.Data) : Prop := V.Keep Rest x d ∧ V.ReadsHold x d

/-- **The output claims**: the carried claims and the folded column claim
$\sum_k \gamma_k\,\mathrm{read}_k = \sum_k \gamma_k\,\overline{\mathrm{read}}_k$ that
`reduce.cycles` reduces.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
def FoldedPost (u : WithValue I (Fin r → F128)) (d : O.Data) : Prop :=
  V.Keep Rest u.claims d ∧
    ∑ k, u.value k * V.reads u.claims k = ∑ k, u.value k * V.trueReads u.claims d k

end EmptyView

open EmptyView

variable {O : OracleBundle} {I : Type} {r : ℕ} (V : EmptyView O I r)
  (Rest : I → O.Data → Prop)

/-- **The coverage check of an unreserved M table.** The prover sends nothing; the verifier checks
$0 + a = 0$ and passes the input claims on. It draws nothing.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`
(lines 136-156) and `check_coverage` (lines 262-280) -/
def emptyCoverageCheckStage : Stage O I I :=
  checkStage "advice coverage" (fun x => decide (0 + V.advice x = 0)) id (V.CoveragePre Rest)
    (V.CheckedPost Rest)

/-- **The draw of the read coefficients** $\gamma_k$ of an unreserved M table, which fold the column
reads into one claim for `reduce.cycles`.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
def emptyReadPlanStage : Stage O I (WithValue I (Fin r → F128)) :=
  drawStage (Fin r → F128) (V.CheckedPost Rest) (V.FoldedPost Rest) (readPlanError r)

/-- **The messages and challenges of the M checks after `router.cycles` for a kept coverage with
no pointer**: those of the coverage check (none), then the read coefficients $\gamma$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
abbrev emptyPostCyclesMSpec : OracleProtocolSpec :=
  (emptyCoverageCheckStage V Rest).spec.append fun _ => (emptyReadPlanStage V Rest).specThenOutput

/-- **The M checks after `router.cycles` for a kept coverage with no pointer, as a block**: the
coverage check $0 + a = 0$ on the input claims `x`, then the draw of the read coefficients
$\gamma$ on the claims it passes on; the output is the input claims beside $\gamma$.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
def emptyPostCyclesM : Choreo.OracleScript I O (WithValue I (Fin r → F128)) O
    (emptyPostCyclesMSpec V Rest) Unit Unit :=
  protocol
    input x
    run y ← fun _ => (emptyCoverageCheckStage V Rest).script x
    run u, oracles o ← fun _ => (emptyReadPlanStage V Rest).script y
    output u, oracles o

/-- **The block is the coverage check, then the read coefficients, then the output line**, by
definition.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
theorem emptyPostCyclesM_eq_bind (x : I) :
    emptyPostCyclesM V Rest x =
      ((emptyCoverageCheckStage V Rest).script x).bind fun y =>
        ((emptyReadPlanStage V Rest).script y).bind fun u => outputLine u :=
  rfl

/-- **The M checks after `router.cycles` for a kept coverage with no pointer, as a stage**: the
block `M.emptyPostCyclesM`, from the input claims of the coverage check to the folded column
claim. Each challenge is charged by the stage that draws it.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
def emptyPostCyclesMStage : Stage O I (WithValue I (Fin r → F128)) where
  spec := emptyPostCyclesMSpec V Rest
  script := emptyPostCyclesM V Rest
  Pre := V.CoveragePre Rest
  Post := V.FoldedPost Rest
  err := (emptyCoverageCheckStage V Rest).errThen (emptyReadPlanStage V Rest).errThenOutput
  errBound := (emptyCoverageCheckStage V Rest).errBound + (emptyReadPlanStage V Rest).errBound

/-- **The transcript of the M checks after `router.cycles` for a kept coverage with no pointer**:
the read coefficients $\gamma$; the coverage check has no message. -/
def emptyPostCyclesMTranscript (γ : Fin r → F128) :
    OracleTranscript (emptyPostCyclesMSpec V Rest) :=
  Generic.Transcript.append _ (fun _ => _) ⟨⟩
    (Generic.Transcript.append _ (fun _ => _) ⟨γ, ⟨⟩⟩ ⟨⟩)

/-- **The verifier's checks after `router.cycles` for a kept coverage with no pointer.** On the
input claims `x` and the read coefficients $\gamma$, the verifier makes one check,
$$0 + a = 0,$$
the advice coverage equation with $\mathrm{count}_M = 0$, where $a$ is the rest of the advice
residual that `x` carries. It outputs `x` beside $\gamma$ and keeps the committed data. The
folded column claim $\sum_k \gamma_k\,\mathrm{read}_k$ is not checked here: `reduce.cycles`
reduces it.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` (lines 262-280) and
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
theorem eval_emptyPostCyclesM (x : I) (d : O.Data) (γ : Fin r → F128) :
    (emptyPostCyclesM V Rest x).eval d (emptyPostCyclesMTranscript V Rest γ) =
      ([⟨"advice coverage", decide (0 + V.advice x = 0)⟩], ⟨x, γ⟩, d) := by
  rw [emptyPostCyclesM_eq_bind, emptyPostCyclesMTranscript]
  refine eval_run_of (c := [⟨"advice coverage", decide (0 + V.advice x = 0)⟩]) (c' := [])
    (y := x) ?_ ?_
  · rfl
  · exact eval_output_of rfl

namespace EmptyView

/-- **The coverage check of an unreserved M table is certified** with error zero: a true
rest $a$ passes it from the coverage identity, and a passed check with a true rest $a$
gives the coverage identity.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:262-280` -/
theorem emptyCoverageCheckStage_cert : (emptyCoverageCheckStage V Rest).Cert :=
  checkStage_cert
    (fun _ _ pre => ⟨decide_eq_true (by rw [pre.1.2]; exact pre.2.2), pre.1, pre.2.1⟩)
    fun _ _ accept post =>
      ⟨post.1, post.2, (congrArg (0 + ·) post.1.2).symm.trans (of_decide_eq_true accept)⟩

/-- **The read coefficients of an unreserved M table are certified** with error $[r > 0]/|F|$: false
reads survive the uniform coefficients with probability at most $1/|F|$, and without reads there
is none.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
theorem emptyReadPlanStage_cert : (emptyReadPlanStage V Rest).Cert := by
  refine drawStage_cert (fun x d γ pre => ⟨pre.1, by rw [pre.2]⟩) fun x d bad => ?_
  by_cases keep : V.Keep Rest x d
  · have hreads : ¬ V.ReadsHold x d := fun h => bad ⟨keep, h⟩
    have hr : r ≠ 0 := by
      rintro rfl
      exact hreads (funext fun i => i.elim0)
    simp only [readPlanError, hr, ↓reduceIte]
    have hprob := prob_dotProduct_independentGenerator_eq_zero _ (sub_ne_zero.mpr hreads)
    rw [one_div] at hprob
    refine (prEvent_mono _ _ _ fun γ post => ?_).trans hprob.le
    simp only [independentGenerator, dotProduct, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib]
    exact sub_eq_zero.mpr post.2
  · exact (prEvent_eq_zero_of_forall_not _ _ fun γ post => keep post.1).trans_le bot_le

/-- **The M checks after `router.cycles` for an unreserved M table are certified**: the coverage
check passes the true column reads on to the draw of the read coefficients.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
theorem emptyPostCyclesMStage_cert : (emptyPostCyclesMStage V Rest).Cert :=
  (V.emptyCoverageCheckStage_cert Rest).seq (input := id) (V.emptyReadPlanStage_cert Rest)
    fun _ _ => Iff.rfl

/-- **The error of the M checks after `router.cycles` for an unreserved M table** is
$[r > 0]/|F|$: zero for the coverage check and $[r > 0]/|F|$ for the read coefficients.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-777` -/
theorem emptyPostCyclesMStage_errBound :
    (emptyPostCyclesMStage V Rest).errBound = readPlanError r := by
  change 0 + readPlanError r = _
  rw [zero_add]

/-- **At read count zero the checks cost what the absent check costs**: with no column read the
read-plan draw has error zero, so the checks of `M.emptyPostCyclesMStage` have error zero, as
`M.absentPostCyclesStage` has.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
theorem emptyPostCyclesMStage_errBound_zero (V : EmptyView O I 0) :
    (emptyPostCyclesMStage V Rest).errBound = 0 := by
  rw [emptyPostCyclesMStage_errBound]
  simp only [readPlanError, ↓reduceIte]

end EmptyView

end M

end BinaryJoltQed.Piop.Stages
