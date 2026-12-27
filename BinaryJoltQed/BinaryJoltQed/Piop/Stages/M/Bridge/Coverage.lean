import BinaryJoltQed.Piop.Stages.M.Bridge.Cycles
import BinaryJoltQed.Piop.Stages.Seq

/-!
# The M checks after `router.cycles`

With reserved M ranks, the gather member of `router.cycles` leaves, at the cycle point $r_3$,
one pushed weight $W_j(r_{\mathrm{bit}}, r_3)$ per registered source and the column reads of the
read plan; the native routers leave $\mathrm{Advice}(r_3)$. The verifier then
(`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`, lines 772-780)

1. reads the M table's coverage contribution $\mathrm{count}_M$ and checks the advice coverage
   equation $\mathrm{count}_M + \mathrm{Advice}(r_3) = 0$ (`m.read_coverage`;
   `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`, lines 262-280).
   Without port flags or Xbigint classes the residual of `advice_residual` is this sum
   (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::advice_residual`,
   lines 142-152);
2. draws, in the phase `PhaseSite::PointerCertificate`, one coefficient $c_j$ per gather, the
   coverage coefficient $\beta$, the certificate point $\tau \in \mathbb{F}^m$ and the affine
   mirror coefficients $\mu$ (`m.prepare`;
   `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
   lines 159-191). The input claim of the record member that `memory.bytecode` hosts is
   $\sum_j c_j W_j + \beta\,\mathrm{count}_M$;
3. draws one $\gamma_k$ per column read and hands $\sum_k \gamma_k\,\mathrm{read}_k$ to
   `reduce.cycles` (`plan.column_claim`;
   `crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim`,
   lines 137-169). Without reads it draws nothing.

`RecordView` holds the values the stages read and their true values. The record member proves
$\sum_j c_j \bar W_j + \beta\,\overline{\mathrm{count}} + \sum_i \mathrm{eq}(\tau, i)\,
\mathrm{res}_\mu(i)$ (`RecordView.recordTotal`), where $\bar W_j$ and
$\overline{\mathrm{count}}$ are the true pushed weights and the true count, and
$\mathrm{res}_\mu(i)$ is the pointer certificate's residual of record $i$, which vanishes for every
$\mu$ on a certified pointer.

## Main definitions

* `M.RecordView`: the claimed and true values, and the pointer residual.
* `M.mCoverageCheckStage`: the coverage contribution and the coverage check.
* `M.pointerCertDrawStage`: the draws of $(c, \beta)$, $\tau$ and $\mu$.
* `M.readPlanClaimStage`: the draw of the $\gamma_k$.
* `M.postCyclesMStage`: the three in sequence.
* `M.cyclesRecordView`: the view on the output of `M.rv64imRouterCyclesStage`.

`M/Bridge/CoverageCert.lean` certifies the stages and computes their error.

## Implementation notes

Rust draws $(c, \beta, \tau, \mu)$ in one phase with no message between them, so the three draws
here are consecutive challenges. The claims between them say what the remaining draws need: after
$(c, \beta)$ the discrepancy of the record claim must equal the residual sum at every $(\tau, \mu)$,
and after $\tau$ at every $\mu$. Only the M table with reserved ranks is modelled: its placement
always has a pointer
(`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::pointer`, lines 368-371),
so the verifier always reads one contribution.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (multilinearAt)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

namespace M

/-- **The values the M checks after `router.cycles` read**, for `n` gathers and `r` column reads,
from input claims of type `I`: the pushed weights, the column reads and $\mathrm{Advice}(r_3)$ that
the input carries, their true values, the true coverage contribution
$\overline{\mathrm{count}} = \sum_{i < \mathit{live}} \prod_u D_u(i)$ at $r_3$, and the pointer
certificate's residual $\mathrm{res}_\mu(i)$ of each of the $2^m$ record slots at the mirror
coefficients $\mu$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction` (lines 282-295) -/
structure RecordView (O : OracleBundle) (I : Type) (n r : ℕ) where
  /-- The number $m$ of record variables. -/
  logRecords : ℕ
  /-- The number of mirror coefficients. -/
  mirrors : ℕ
  /-- The pushed weights $W_j(r_{\mathrm{bit}}, r_3)$. -/
  pushed : I → Fin n → F128
  /-- The column reads, in read-plan order. -/
  reads : I → Fin r → F128
  /-- The cell $\mathrm{Advice}(r_3)$. -/
  advice : I → F128
  /-- The true pushed weights. -/
  truePushed : I → O.Data → Fin n → F128
  /-- The true column reads. -/
  trueReads : I → O.Data → Fin r → F128
  /-- The true $\mathrm{Advice}(r_3)$. -/
  trueAdvice : I → O.Data → F128
  /-- The true coverage contribution of the M table at $r_3$. -/
  trueCount : I → O.Data → F128
  /-- The pointer certificate's residual $\mathrm{res}_\mu(i)$ of record `i`. -/
  residual : I → O.Data → (Fin mirrors → F128) → Fin (2 ^ logRecords) → F128
  /-- **The residual is affine in the mirror coefficients** at every record. The pointer
  certificate is built so: each mirror and padding coefficient multiplies a term that reads no
  coefficient (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:618`,
  `MirrorCertificate::residual`, and `MirrorCoefficients::affine_draws`, lines 256-264, which
  sizes the coefficient vector); the mirror draw relies on it. -/
  mirror_affine : ∀ x d i, ∃ (a : F128) (b : Fin mirrors → F128), ∀ μ,
    residual x d μ i = a + ∑ k, b k * μ k

namespace RecordView

variable {O : OracleBundle} {I : Type} {n r : ℕ} (V : RecordView O I n r)
  (Rest : I → O.Data → Prop)

/-- **The pushed weights are true.** -/
def PushedHold (x : I) (d : O.Data) : Prop := V.pushed x = V.truePushed x d

/-- **The column reads are true.** -/
def ReadsHold (x : I) (d : O.Data) : Prop := V.reads x = V.trueReads x d

/-- **The pointer is certified**: its residual vanishes on every record at every $\mu$. -/
def Certified (x : I) (d : O.Data) : Prop := ∀ μ i, V.residual x d μ i = 0

/-- **The coverage identity at $r_3$**: the true count plus the true $\mathrm{Advice}(r_3)$ is
zero. -/
def Covered (x : I) (d : O.Data) : Prop := V.trueCount x d + V.trueAdvice x d = 0

/-- **The claims every stage passes on**: the claims `Rest` of other components and a true
$\mathrm{Advice}(r_3)$. -/
def Keep (x : I) (d : O.Data) : Prop := Rest x d ∧ V.advice x = V.trueAdvice x d

/-- The input claims with the coverage contribution $\mathrm{count}_M$. -/
abbrev Counted (I : Type) := WithValue I F128

/-- The claims after the draw of $(c, \beta)$: $c_j$ at `j.castSucc`, $\beta$ at `Fin.last n`. -/
abbrev Combined (I : Type) (n : ℕ) := WithValue (Counted I) (Fin (n + 1) → F128)

/-- The claims after the draw of $\tau$. -/
abbrev Pointed := WithValue (Combined I n) (Fin V.logRecords → F128)

/-- The claims after the draw of $\mu$. -/
abbrev Mirrored := WithValue V.Pointed (Fin V.mirrors → F128)

/-- The claims after the draw of the read coefficients $\gamma_k$. -/
abbrev Folded := WithValue V.Mirrored (Fin r → F128)

/-- **The discrepancy of the record claim** at $(c, \beta)$:
$\sum_j c_j (W_j - \bar W_j) + \beta (\mathrm{count}_M - \overline{\mathrm{count}})$. -/
def gap (y : Combined I n) (d : O.Data) : F128 :=
  ∑ j, y.value j.castSucc * (V.pushed y.claims.claims j - V.truePushed y.claims.claims d j) +
    y.value (Fin.last n) * (y.claims.value - V.trueCount y.claims.claims d)

/-- **The residual sum** $\sum_i \mathrm{eq}(\tau, i)\,\mathrm{res}_\mu(i)$. -/
def mirrorSum (x : I) (d : O.Data) (τ : Fin V.logRecords → F128) (μ : Fin V.mirrors → F128) :
    F128 :=
  multilinearAt τ (V.residual x d μ)

/-- **The input claim of the record member**, $\sum_j c_j W_j + \beta\,\mathrm{count}_M$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:176-187` -/
def recordClaim (w : V.Mirrored) : F128 :=
  ∑ j, w.claims.claims.value j.castSucc * V.pushed w.claims.claims.claims.claims j +
    w.claims.claims.value (Fin.last n) * w.claims.claims.claims.value

/-- The true part of the record member's sum, $\sum_j c_j \bar W_j + \beta\,
\overline{\mathrm{count}}$. -/
def recordBase (w : V.Mirrored) (d : O.Data) : F128 :=
  ∑ j, w.claims.claims.value j.castSucc * V.truePushed w.claims.claims.claims.claims d j +
    w.claims.claims.value (Fin.last n) * V.trueCount w.claims.claims.claims.claims d

/-- **The sum the record member proves**: the true part plus the residual sum. -/
def recordTotal (w : V.Mirrored) (d : O.Data) : F128 :=
  V.recordBase w d + V.mirrorSum w.claims.claims.claims.claims d w.claims.value w.value

/-- **The input claims of the M checks**: the carried claims, true column reads, true pushed
weights, a certified pointer and the coverage identity at $r_3$. -/
def CoveragePre (x : I) (d : O.Data) : Prop :=
  V.Keep Rest x d ∧ V.ReadsHold x d ∧ V.PushedHold x d ∧ V.Certified x d ∧ V.Covered x d

/-- **The claims after the coverage check**: the coverage identity is replaced by a true
contribution. -/
def CountedPost (y : Counted I) (d : O.Data) : Prop :=
  V.Keep Rest y.claims d ∧ V.ReadsHold y.claims d ∧ V.PushedHold y.claims d ∧
    V.Certified y.claims d ∧ y.value = V.trueCount y.claims d

/-- **The claims after $(c, \beta)$**: the discrepancy is the residual sum at every
$(\tau, \mu)$. -/
def CombinedPost (y : Combined I n) (d : O.Data) : Prop :=
  V.Keep Rest y.claims.claims d ∧ V.ReadsHold y.claims.claims d ∧
    ∀ τ μ, V.gap y d = V.mirrorSum y.claims.claims d τ μ

/-- **The claims after $\tau$**: the discrepancy is the residual sum at every $\mu$. -/
def PointedPost (z : V.Pointed) (d : O.Data) : Prop :=
  V.Keep Rest z.claims.claims.claims d ∧ V.ReadsHold z.claims.claims.claims d ∧
    ∀ μ, V.gap z.claims d = V.mirrorSum z.claims.claims.claims d z.value μ

/-- **The claims after $\mu$**: the record member's input claim is the sum it proves. -/
def MirroredPost (w : V.Mirrored) (d : O.Data) : Prop :=
  V.Keep Rest w.claims.claims.claims.claims d ∧ V.ReadsHold w.claims.claims.claims.claims d ∧
    V.recordClaim w = V.recordTotal w d

/-- **The output claims of the M checks**: the carried claims, the record claim, and the folded
column claim $\sum_k \gamma_k\,\mathrm{read}_k = \sum_k \gamma_k\,\overline{\mathrm{read}}_k$
that `reduce.cycles` reduces. -/
def FoldedPost (u : V.Folded) (d : O.Data) : Prop :=
  V.Keep Rest u.claims.claims.claims.claims.claims d ∧
    V.recordClaim u.claims = V.recordTotal u.claims d ∧
    ∑ k, u.value k * V.reads u.claims.claims.claims.claims.claims k =
      ∑ k, u.value k * V.trueReads u.claims.claims.claims.claims.claims d k

end RecordView

open RecordView

variable {O : OracleBundle} {I : Type} {n r : ℕ} (V : RecordView O I n r)
  (Rest : I → O.Data → Prop)

/-- **The coverage check.** The prover sends the M table's coverage contribution
$\mathrm{count}_M$, honestly the true count, and the verifier checks
$\mathrm{count}_M + \mathrm{Advice}(r_3) = 0$ and outputs it beside the input claims. It draws
nothing.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::read_coverage`
(lines 136-156) and `check_coverage` (lines 262-280) -/
def mCoverageCheckStage : Stage O I (Counted I) where
  spec := OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done
  script :=
    protocol
      input x, oracles o
      prover sends v : F128 := V.trueCount x o
      verifier checks "advice coverage" : v + V.advice x = 0
      output ⟨x, v⟩, oracles o
  Pre := V.CoveragePre Rest
  Post := V.CountedPost Rest
  err _ := 0
  errBound := 0

/-- **The draw of the gather and coverage coefficients** $(c, \beta)$, one linear form.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:179-186` -/
def combineDrawStage : Stage O (Counted I) (Combined I n) :=
  drawStage (Fin (n + 1) → F128) (V.CountedPost Rest) (V.CombinedPost Rest)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The draw of the certificate point** $\tau \in \mathbb{F}^m$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:188` -/
def pointDrawStage : Stage O (Combined I n) V.Pointed :=
  drawStage (Fin V.logRecords → F128) (V.CombinedPost Rest) (V.PointedPost Rest)
    ((V.logRecords : ℝ≥0∞) / Fintype.card F128)

/-- **The draw of the mirror coefficients** $\mu$.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:189-190` -/
def mirrorDrawStage : Stage O V.Pointed V.Mirrored :=
  drawStage (Fin V.mirrors → F128) (V.PointedPost Rest) (V.MirroredPost Rest)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The pointer certificate draws** of `PhaseSite::PointerCertificate`: $(c, \beta)$, then
$\tau$, then $\mu$. Its output claim is the input claim of the record member of
`memory.bytecode`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`
(lines 159-191) and `pointer_groups` (lines 54-67) -/
def pointerCertDrawStage : Stage O (Counted I) V.Mirrored :=
  ((combineDrawStage V Rest).seq (pointDrawStage V Rest) id).seq (mirrorDrawStage V Rest) id

/-- The error of the read coefficients: $1/|F|$ with a column read, zero without. -/
def readPlanError (r : ℕ) : ℝ≥0∞ :=
  if r = 0 then 0 else (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The draw of the read coefficients** $\gamma_k$, which fold the column reads into one claim
for `reduce.cycles`.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` (lines 137-169) -/
def readPlanClaimStage : Stage O V.Mirrored V.Folded :=
  drawStage (Fin r → F128) (V.MirroredPost Rest) (V.FoldedPost Rest) (readPlanError r)

/-- **The M checks after `router.cycles`**: the coverage check, the pointer certificate draws and
the read coefficients.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`
(lines 772-780) -/
def postCyclesMStage : Stage O I V.Folded :=
  ((mCoverageCheckStage V Rest).seq (pointerCertDrawStage V Rest) id).seq
    (readPlanClaimStage V Rest) id

/-- **The view on the output of `router.cycles`** for RV64IM: the pushed weights and the column
reads are the gather member's sent values, $\mathrm{Advice}(r_3)$ is the native cell `advice`,
and the true pushed weights and reads are the gather member's honest values at $r_3$. -/
def cyclesRecordView {NOut : Type} {Γ : Type} {t : ℕ} (T : CycleSources O Γ t n)
    (advice : NOut → F128) (logRecords mirrors : ℕ)
    (trueAdvice trueCount : NOut × T.gather.Out → O.Data → F128)
    (residual : NOut × T.gather.Out → O.Data → (Fin mirrors → F128) →
      Fin (2 ^ logRecords) → F128)
    (mirror_affine : ∀ z d i, ∃ (a : F128) (b : Fin mirrors → F128), ∀ μ,
      residual z d μ i = a + ∑ k, b k * μ k) :
    RecordView O (NOut × T.gather.Out) n T.readCount where
  logRecords := logRecords
  mirrors := mirrors
  pushed z := z.2.weights
  reads z := z.2.words.2
  advice z := advice z.1
  truePushed z d := T.gather.honestWeights z.2.state z.2.r₃ d
  trueReads z d := (T.gather.honestWords z.2.state z.2.r₃ d).2
  trueAdvice := trueAdvice
  trueCount := trueCount
  residual := residual
  mirror_affine := mirror_affine

end M

end BinaryJoltQed.Piop.Stages
