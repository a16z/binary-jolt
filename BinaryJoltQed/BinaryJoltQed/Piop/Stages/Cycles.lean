import BinaryJoltQed.Piop.Stages.Sumcheck
import BinaryJoltQed.Piop.Stages.CycleBatch
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction

/-!
# The final cycle reduction as a stage

The final cycle reduction receives the claims that the earlier stages leave about single trace
columns at their own points, and reduces all of them to the values of the trace columns at one
cycle point `r₆`. This file names those claims, one field per claim, states the verifier's
checks, and certifies the stage from the theorems of `Reduce.Cycles`. The notation (the
parameters `admitted`, `view` and `shape`, the tables `Trace`, `Cells`, `Bits₀` and those read
from `Bits₀`, the points, folds and claimed values of the input record `x`, and the five members
of the batch) is that of `Stages/CycleBatch.lean`.

**The batch.** The stage runs one Sum-check over the `logT` cycle variables, the host batch of the
five members (`CycleBatchMember`). Its rounds have degree `D = max(3, 1 + m_bc, 1 + m_ram)`
(`cycleDegree`): the summand of the bytecode read member multiplies one factor per bytecode chunk
with a cycle weight, that of the RAM address member one factor per RAM chunk with a cycle weight,
and the other members have degree at most three. The terminal terms are computed from the column
values `C = Trace(r₆, ·)` that the prover sends after the rounds. The family member batches the
tensor claims `t_i = ∑_j ∑_z ω_i(j, z) Cells(j, z)` that the families, the port straddles, Keccak
and the big-integer records leave over the committed table. When the table grows, the verifier
cannot compute the family's terminal term from `C`, which holds only the trace columns: the family
member *defers*, and the part of the final value that it carries, the residual, becomes the
family endpoint, an output claim that the opening stage proves. After `C` the prover sends `M`,
the output claims of the hosted members; the only hosted member here, the deferring family
member, sends none.

**The verifier.** It draws the member coefficients `θ = (δ, κ, γ, μ, γ_F)` (`CycleCoefficients`),
which combine the input claims into one claim per member, then the batching coefficients `β`, one
per member present. It runs the Sum-check from the combined claim `σ = ∑_m β_m · claim_m` for `logT`
rounds of degree `D`, to the point `r₆` and the final value `s`, and reads `C` and `M`. Unless the
family member defers, it checks `s = e` for `e = ∑_m β_m · term_m(r₆, C)`, the sum over the
members that do not defer. When the family member defers, the verifier skips this check and
outputs the residual `s - e` as the family endpoint.

## Main definitions

* `cycleDegree`: the degree `D` of the rounds of the batch.
* `bytecodeAddressSum`, `mirrorSum`: the sums that the bytecode address claim and the mirror
  claims state, written out.
* `CycleInputClaims`, `CycleOutputClaims`: the input and output claims, one field per claim.
* `hostTranscript`, `cycleTranscript`: the transcripts of a host batch and of the stage.
* `cycleRounds`: the decoded rounds of the batch's Sum-check.
* `cycleReduction`: the final cycle reduction as a stage.
* `cycleCombinedClaim`, `cycleExpectedValue`: the combined claim `σ` and the value `e` that the
  terminal check expects.
* `cycleReductionChecks`, `cycleReductionOutput`: the verifier's checks and its output claims.

## Main statements

* `cycleDegree_eq`, `hostDegreeBound_eq`: `D` is the degree of the final Sum-check in the
  verifier's model, and the degree bound of the host batch.
* `bytecodeAddressSum_eq`, `mirrorSum_eq_iff`: the two sums in the form of `Reduce.Cycles`.
* `cycleInputClaims_iff`, `cycleOutputClaims_iff`: the claims are the stage's input and output
  languages (`Reduce.Cycles.InputClaimsHold`, `Reduce.Cycles.outputLanguage`).
* `eval_hostProtocol`: the checks of a host batch: its Sum-check rounds, at most one deferral,
  and the terminal check.
* `eval_cycleReduction`: the verifier's checks of the stage, in transcript order, are
  `cycleReductionChecks`, and its output is `cycleReductionOutput`.
* `cycleReductionChecks_holds_iff`: on every transcript the checks pass exactly when the
  terminal check does.
* `cycleReduction_cert`: the stage is perfectly complete and round-by-round sound, with total
  error at most `(2 + logT · D) / 2¹²⁸`.

## Implementation notes

The stage's script is `Reduce.Cycles.reduceCycles`: the member coefficients, then the host batch
of `Hosted` with the family context attached to the oracles. `eval_cycleReduction` reads the
host's checks through `eval_hostProtocol`, and reads the batch's placement of the members back
as sums over the named members (`combinedClaim_eq`, `expectedFinalValue_eq`).

The claims form a `Prop` structure over the input record `Reduce.Cycles.ConfiguredInput`, one
field per claim, so that each claim has a name and a formula. `Reduce.Cycles` states the
bytecode address claim through the weighted tables of `Protocol.Tables`, and the mirror claim as
a batched residual that vanishes at a point, the form in which it proves the reduction;
`bytecodeAddressSum_eq` and `mirrorSum_eq_iff` relate the two forms.

`Reduce.Cycles` states the input claims of a record that an earlier stage produced, read through
an upstream map. `cycleInputClaims_iff` reads the stage's own input record as that upstream
record, through the identity map.

## References

* Binary Jolt book, chapter "Layout", section "Stage order" (`reduce.cycles`).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Reduce.Cycles Hosted
open Sumcheck (sumcheckChallenges sumcheckTarget)
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted)

/-- **The degree `D` of the rounds of the batch**: `D = max(3, 1 + m_bc, 1 + m_ram)`, for the
`m_bc` chunks of a program-table index and the `m_ram` chunks of a RAM address. A product over
the chunks of one address with a cycle weight has one factor per chunk and one for the weight. -/
abbrev cycleDegree (admitted : Admitted) : ℕ :=
  max 3 (max (1 + admitted.widths.bytecode.length) (1 + admitted.widths.ram.length))

/-- `cycleDegree` is the degree of the final Sum-check in the verifier's model. -/
theorem cycleDegree_eq (admitted : Admitted) :
    cycleDegree admitted = Verifier.Stages.Reduce.Cycles.degree admitted :=
  rfl

variable {view shape} in
/-- **The rounds of the batch have degree `D`**: the degree bound of the host batch is
`cycleDegree`. Every round has degree `D` from the native members, and the deferring family
member, when the batch hosts it, has degree two on the same `logT` rounds.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new` -/
theorem hostDegreeBound_eq :
    hostDegreeBound (nativeShape view shape) (familyShapes view shape) = cycleDegree admitted := by
  have pad (c k : ℕ) (hk : k < admitted.logT) :
      paddedDegree admitted.logT admitted.logT (fun _ => c) k = c := by
    simp [paddedDegree, hk]
  have each (round : Fin (hostRounds (nativeShape view shape) (familyShapes view shape))) :
      degreeSchedule (nativeShape view shape) (familyShapes view shape) round =
        cycleDegree admitted := by
    have hr : (round : ℕ) < admitted.logT := round.isLt.trans_eq hostRounds_eq
    unfold degreeSchedule
    generalize (round : ℕ) = k at hr ⊢
    rw [hostRounds_eq]
    unfold familyShapes
    split
    · change max (paddedDegree admitted.logT admitted.logT (fun _ => 2) k)
        (paddedDegree admitted.logT admitted.logT (fun _ => cycleDegree admitted) k) = _
      rw [pad _ _ hr, pad _ _ hr]
      exact max_eq_right (le_max_of_le_left (by decide))
    · exact pad _ _ hr
  have nonempty : (Finset.univ :
      Finset (Fin (hostRounds (nativeShape view shape) (familyShapes view shape)))).Nonempty :=
    ⟨⟨0, by rw [hostRounds_eq]; exact (nativeShape view shape).rounds_pos⟩, Finset.mem_univ _⟩
  unfold hostDegreeBound
  exact (Finset.sup_congr rfl fun round _ => each round).trans (Finset.sup_const nonempty _)

/-- **The bytecode address sum** of the committed data `d`, the value that the bytecode address
claim states, over the bytecode addresses `q` and the cycles `j`:
`∑_q eq(a_bc, q) ∑_j (h₀ eq(r₃, j) + h₁ eq(r₄, j) + h₂ eq(r₅, j) + h₃ eq(0, j) + h₄ next(r₃, j))
BcRa(q, j)`, that is `∑_q eq(a_bc, q) ∑_ℓ h_ℓ ∑_j E_ℓ(j) BcRa(q, j)`.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleInputClaims` -/
def bytecodeAddressSum (x : ConfiguredInput view shape) (d : O.Data) : F128 :=
  ∑ q, Protocol.eq (pointOf x.base.aBc) (Protocol.bits q) * ∑ j,
    (x.base.folds[0] * Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) +
      x.base.folds[1] * Protocol.eq (pointOf x.base.r₄) (Protocol.bits j) +
      x.base.folds[2] * Protocol.eq (pointOf x.base.r₅) (Protocol.bits j) +
      x.base.folds[3] * Protocol.eq (fun _ => (0 : F128)) (Protocol.bits j) +
      x.base.folds[4] * Protocol.next (pointOf x.base.r₃) (Protocol.bits j)) *
    Tables.bcRa admitted.widths (tableBits view d) q j

/-- **The bytecode address sum in the form of `Reduce.Cycles`**: the extension at `a_bc` of the
weighted table `∑_ℓ h_ℓ R_ℓ(q)`, `R_ℓ(q) = ∑_j E_ℓ(j) BcRa(q, j)`
(`Tables.bytecodeAddressClaim`). -/
theorem bytecodeAddressSum_eq (x : ConfiguredInput view shape) (d : O.Data) :
    bytecodeAddressSum view shape x d =
      ∑ q, Protocol.eq (pointOf x.base.aBc) (Protocol.bits q) *
        Tables.bytecodeAddressClaim admitted.widths (tableBits view d) (foldOf x.base)
          (Tables.bytecodeCycleWeight (pointOf x.base.r₃) (pointOf x.base.r₄)
            (pointOf x.base.r₅)) q := by
  have groups (g : Tables.BytecodeGroup → F128) :
      ∑ ℓ, g ℓ = g .router + g .read + g .value + g .entry + g .next := by
    change ∑ ℓ ∈ {.router, .read, .value, .entry, .next}, g ℓ = _
    simp only [Finset.mem_insert, Finset.mem_singleton, reduceCtorEq, or_self,
      not_false_eq_true, Finset.sum_insert, Finset.sum_singleton, add_assoc]
  unfold bytecodeAddressSum
  refine Finset.sum_congr rfl fun q _ =>
    congrArg (Protocol.eq (pointOf x.base.aBc) (Protocol.bits q) * ·) ?_
  rw [Tables.bytecodeAddressClaim, groups]
  simp only [Tables.bytecodeWeighted, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [foldOf, Tables.bytecodeCycleWeight]
  ring

/-- **The mirror sum** of the `k`-th chunk `c` of the mirror set, at its digit point `u = u_c`:
`∑_j eq(r₃, j) Chunk_c(u, j) Flip_c(u, j)`. The mirror claim of `c` states that it is
`∏_p u_p (1 + u_p)`, the value that a one-hot digit vector gives at every cycle.
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` -/
def mirrorSum (x : ConfiguredInput view shape) (d : O.Data) (k : Fin shape.mirror.chunks.card) :
    F128 :=
  ∑ j, Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) *
    chunkValueAt admitted.widths (tableBits view d j) (mirrorIndex shape.mirror k)
      (digitPoint x.base (mirrorIndex shape.mirror k)) *
    flippedChunkValueAt admitted.widths (tableBits view d j) (mirrorIndex shape.mirror k)
      (digitPoint x.base (mirrorIndex shape.mirror k))

/-- **The mirror claim in the form of `Reduce.Cycles`**: the `k`-th mirror claim holds exactly
when the batched mirror residual of its chunk `c`,
`∑_j eq(X, j) (Chunk_c(Y, j) Chunk_c(1 + Y, j) - ∏_p Y_p (1 + Y_p))`, vanishes at
`(X, Y) = (r₃, u_c)` (`Reduce.Cycles.mirrorClaim_iff_residualEval`). -/
theorem mirrorSum_eq_iff (x : ConfiguredInput view shape) (d : O.Data)
    (k : Fin shape.mirror.chunks.card) :
    (mirrorSum view shape x d k = ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
        (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)) ↔
      MvPolynomial.eval
        (Sum.elim (pointOf x.base.r₃) (digitPoint x.base (mirrorIndex shape.mirror k)))
        (OneHotMirror.batchedResidual (Protocol.mirrorFamily admitted.widths (tableBits view d)
          (mirrorIndex shape.mirror k))) = 0 := by
  have terms : termsSum (tableBits view d) (chunkMirrorTerms shape.mirror x.base (Pi.single k 1)) =
      mirrorSum view shape x d k := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [chunkMirrorTerms, List.map_map, ← Fin.sum_univ_def, Finset.sum_eq_single k]
    · have row : sheetZero (tableBits view d j) = tableBits view d j :=
        funext fun y => by simp [sheetZero, y.isLt]
      simp only [Function.comp_apply, Pi.single_eq_same, one_mul, List.map_cons, List.map_nil,
        List.prod_cons, List.prod_nil, mul_one, CycleFactor.table, row, mul_assoc]
    · intro l _ hl
      simp [Pi.single_eq_of_ne hl]
    · simp
  rw [← terms]
  exact mirrorClaim_iff_residualEval admitted shape.mirror x.base (tableBits view d) k

/-- **The input claims of the final cycle reduction** about the committed data `d`. The input `x`
carries the claimed values, the slot point `x_s`, the cycle points `r₃, r₄, r₅`, the RAM address
point `a_ram`, the bytecode address point `a_bc` and the five bytecode folds `h₀, …, h₄`
(`Stages/CycleBatch.lean`). Each field is one claim at the points where an earlier stage left it:
the openings and the mirror identities read tables built from `Bits₀`, the added column claims
read `Trace`, and the tensor claims `Cells`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
structure CycleInputClaims (x : ConfiguredInput view shape) (d : O.Data) : Prop where
  /-- The bytecode address claim of the bytecode read stage,
  `z_bc = ∑_q eq(a_bc, q) ∑_ℓ h_ℓ ∑_j E_ℓ(j) BcRa(q, j)` (`bytecodeAddressSum`). -/
  address : x.base.claims.addressClaim = bytecodeAddressSum view shape x d
  /-- The RAM read-address claim of the RAM read stage: `RamRa(a_ram, r₄)`. -/
  ramRaRead : x.base.claims.ramRaRead =
    tableAt (pointOf x.base.aRam) (pointOf x.base.r₄) (Tables.ramRa admitted.widths
      (tableBits view d))
  /-- The RAM value-address claim of the RAM value stage: `RamRa(a_ram, r₅)`. -/
  ramRaVal : x.base.claims.ramRaVal =
    tableAt (pointOf x.base.aRam) (pointOf x.base.r₅) (Tables.ramRa admitted.widths
      (tableBits view d))
  /-- The instruction-variant claim of the router: `VariantBits(x_{s,0:10}, r₃)`. -/
  variantBits : x.base.claims.variantBits =
    tableAt (EvalContext.slice (pointOf x.base.x) 0 10) (pointOf x.base.r₃)
      (Tables.variantBits admitted.widths (tableBits view d))
  /-- The first position claim of the router: `Pos₀(x_{s,6:9}, r₃)`, the extension of the position
  table `Pos₀(q, j)` at the slot coordinates `6, 7, 8` and at `r₃`. The table reads each digit
  `q ≥ 1` from a column of `Bits₀`, and restores digit zero as `Pos₀(0, j) = 1 + ∑_{q ≥ 1}
  Pos₀(q, j)`, so that the digits of a one-hot chunk sum to one. -/
  pos₀ : x.base.claims.posRa0 =
    tableAt (EvalContext.slice (pointOf x.base.x) 6 3) (pointOf x.base.r₃)
      (Tables.posTable (tableBits view d) 0)
  /-- The second position claim of the router: `Pos₁(x_{s,9:12}, r₃)`, at the slot coordinates
  `9, 10, 11`, with digit zero restored as for `pos₀`. -/
  pos₁ : x.base.claims.posRa1 =
    tableAt (EvalContext.slice (pointOf x.base.x) 9 3) (pointOf x.base.r₃)
      (Tables.posTable (tableBits view d) 1)
  /-- The branch claim of the router: `ShouldBranch(r₃) = ∑_j eq(r₃, j) ShouldBranch(j)`. -/
  shouldBranch : x.base.claims.shouldBranch =
    ∑ j, Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) * Tables.sbTable (tableBits view d) j
  /-- The register increment claim of the register value stage: `Inc(x_{s,0:6}, r₅)`. -/
  inc : x.base.claims.inc =
    tableAt (EvalContext.slice (pointOf x.base.x) 0 6) (pointOf x.base.r₅)
      (Tables.incTable (tableBits view d))
  /-- Each added column claim: `v_i = ∑_j eq(r₃, j) ∑_y w_{i,y} Trace(j, y)` over all trace
  columns `y`. -/
  added : ∀ i, (x.added i).value = ∑ j, Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) *
    ∑ y, (x.added i).columnWeight y * view.traceRow d j y
  /-- Each tensor claim of the joint family member: `t_i = ∑_j ∑_z ω_i(j, z) Cells(j, z)` over
  all committed columns `z`, growth sheets included. -/
  family : ∀ i, (x.family i).value = ∑ j, ∑ z, (x.family i).weight j z * view.cells d j z
  /-- The mirror identity of the `k`-th chunk `c` of the mirror set, at its digit point `u_c`:
  `∑_j eq(r₃, j) Chunk_c(u_c, j) Flip_c(u_c, j) = ∏_p u_{c,p} (1 + u_{c,p})` (`mirrorSum`).
  Equivalently, the batched mirror residual of `c` vanishes at `(r₃, u_c)` (`mirrorSum_eq_iff`).
  The earlier stages read the one-hot chunks as if they were well formed; this claim tests it.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs:147-151` -/
  mirror : ∀ k, mirrorSum view shape x d k =
    ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
      (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)

/-- **The output claims of the final cycle reduction** about the committed data `d`, for the
output `out`: the final cycle point `r₆`, the column values `C` and the family endpoint.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
structure CycleOutputClaims (out : CyclesOutput view shape) (d : O.Data) : Prop where
  /-- Each column value is the trace column at `r₆`: `C_y = Trace(r₆, y)`. -/
  columns : ∀ y, out.columns y = columnValuesAt view out.point d y
  /-- The family endpoint is present exactly when the family member defers: a family record is
  live and the table grows. -/
  deferred : out.endpoint.isSome = familyDeferred view shape
  /-- The family endpoint's residual is the family's batching coefficient `β_F` times the
  member's value at `r₆`: `β_F · ∑_i γ_{F,i} ∑_z ω̂_i(r₆, z) Cells(r₆, z)` over all committed
  columns `z`, growth sheets included, where `ω̂_i(r₆, z) = ∑_j eq(r₆, j) ω_i(j, z)` is the weight
  of tensor claim `t_i` extended in the cycle. The opening stage proves it. -/
  endpoint : ∀ ep ∈ out.endpoint,
    ep.residual = ep.weight * familyGrowthValue view ep.claims ep.gammas out.point d

/-- The stage's input record read as an upstream record, through the identity map. -/
private def selfUpstream : Upstream (ConfiguredInput view shape) view shape where
  values x :=
    { x := x.base.x, r₃ := x.base.r₃, variantBits := x.base.claims.variantBits,
      posRa0 := x.base.claims.posRa0, posRa1 := x.base.claims.posRa1,
      shouldBranch := x.base.claims.shouldBranch, r₄ := x.base.r₄, aRam := x.base.aRam,
      ramRaRead := x.base.claims.ramRaRead, r₅ := x.base.r₅, ramRaVal := x.base.claims.ramRaVal,
      inc := x.base.claims.inc, aBc := x.base.aBc, addressClaim := x.base.claims.addressClaim }
  folds x := x.base.folds
  added x := x.added
  family x := x.family

/-- **The named input claims are the stage's input claims** (`Reduce.Cycles.InputClaimsHold`),
by `Reduce.Cycles.reduceCycles_input_claims_iff`. -/
theorem cycleInputClaims_iff (x : ConfiguredInput view shape) (d : O.Data) :
    CycleInputClaims view shape x d ↔ InputClaimsHold view shape x d := by
  have opening : InputClaimsHold view shape x d ↔ _ :=
    reduceCycles_input_claims_iff view shape (selfUpstream view shape) x d
  refine Iff.trans ?_ opening.symm
  have address := bytecodeAddressSum_eq view shape x d
  have mirror := mirrorSum_eq_iff view shape x d
  exact ⟨fun h => ⟨⟨h.address.trans address, h.ramRaRead, h.ramRaVal, h.variantBits, h.pos₀,
      h.pos₁, h.shouldBranch, h.inc⟩, h.added, h.family, fun k => (mirror k).1 (h.mirror k)⟩,
    fun ⟨⟨a, b, c, e, f, g, k, l⟩, m, n, p⟩ =>
      ⟨a.trans address.symm, b, c, e, f, g, k, l, m, n, fun k => (mirror k).2 (p k)⟩⟩

/-- **The named output claims are the stage's output language**
(`Reduce.Cycles.outputLanguage`). -/
theorem cycleOutputClaims_iff (out : CyclesOutput view shape) (d : O.Data) :
    CycleOutputClaims view shape out d ↔ (out, d) ∈ outputLanguage view shape :=
  ⟨fun h => ⟨funext h.columns, h.deferred, h.endpoint⟩,
    fun h => ⟨congrFun h.1, h.2.1, h.2.2⟩⟩

/-- **The final cycle reduction** over the committed table `view`, for the batch shape `shape`.

1. The verifier draws the member coefficients `θ = (δ, κ, γ, μ, γ_F)` (`CycleCoefficients`). They
   combine the input claims into one claim per member (`CycleBatchMember.claim`): `δ` the five
   router and register column claims, `κ` the added column claims, `γ` the two RAM address
   claims, `μ` the mirror claims, `γ_F` the tensor claims.
2. The host batch draws the batching coefficients `β`, one per member present, and runs `logT`
   rounds of Sum-check of degree `D` (`cycleDegree`) from the combined claim
   `σ = ∑_m β_m · claim_m`, to the point `r₆` and the final value `s`. In each round the prover
   sends the round polynomial and the verifier checks it against the running claim.
3. The prover sends the column values `C` and the members' output claims `M`, which are empty.
   Unless the family member defers, the verifier checks the terminal value
   `s = ∑_m β_m · term_m(r₆, C)` (`CycleBatchMember.term`) over the members that do not defer.

The output claims (`CycleOutputClaims`) are the column values `C_y = Trace(r₆, y)` and, when the
family member defers, the family endpoint with the residual `s - e`, where `e` is that sum; the
verifier then makes no terminal check. The stage keeps the committed table. It charges `1 / 2¹²⁸`
at each of the two coefficient draws and `D / 2¹²⁸` at each round (`reduceCyclesRoundError`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def cycleReduction : Stage O (ConfiguredInput view shape) (CyclesOutput view shape) where
  spec := reduceCyclesProtocolSpec view shape
  script := reduceCycles view shape
  Pre := CycleInputClaims view shape
  Post := CycleOutputClaims view shape
  err := reduceCyclesRoundError view shape
  errBound := (2 + (admitted.logT : ℝ≥0∞) * (cycleDegree admitted : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-! ## The verifier's checks -/

section Host

variable {hostShape : NativeShape} {memberShapes : List MemberShape}

/-- **The transcript of a host batch**: the batching coefficients `β`, the compressed rounds
`tr`, the native values `C` and the members' output claims `M`. -/
def hostTranscript (β : Fin (hostShape.claimCount + memberShapes.length) → F128)
    (tr : OracleTranscript (hostRoundsProtocolSpec hostShape memberShapes))
    (C : Fin hostShape.valueCount → F128)
    (M : (member : Fin memberShapes.length) → Fin (memberShapes.get member).outputCount → F128) :
    OracleTranscript (hostProtocolSpec hostShape memberShapes) :=
  Generic.Transcript.append _ (fun _ => _) ⟨β, ⟨⟩⟩ (Generic.Transcript.append _ (fun _ => _) tr
    ⟨C, M, ⟨⟩⟩)

/-- **The checks of a host batch.** On the coefficients `β`, the rounds `tr`, the native values
`C` and the member outputs `M`, the host batch combines the input claims into `σ = β ⬝ᵥ claims`
and makes the round checks of its Sum-check from `σ` (`roundChecks`), to the point `r` and the
final value `s`. It then checks that at most one member defers, and, when none does, that
`s = e` for the value `e` that the terminal expects from `C` and `M` (`expectedFinalValue`). It
outputs `r`, `β`, `C`, `M` and, when a member defers, the residual `s - e`. -/
theorem eval_hostProtocol (native : NativePart O hostShape)
    (members : HostedMembers O memberShapes)
    (claims β : Fin (hostShape.claimCount + memberShapes.length) → F128) (d : O.Data)
    (tr : OracleTranscript (hostRoundsProtocolSpec hostShape memberShapes))
    (C : Fin hostShape.valueCount → F128)
    (M : (member : Fin memberShapes.length) → Fin (memberShapes.get member).outputCount → F128) :
    (hostProtocol native members claims).eval d (hostTranscript β tr C M) =
      let σ := β ⬝ᵥ claims
      let rounds := decodeRounds (hostDegreeBound hostShape memberShapes)
        (degreeLeftOf (degreeSchedule hostShape memberShapes)) (hostRounds hostShape memberShapes)
        σ tr
      let r := sumcheckChallenges F128 _ _ rounds
      let s := sumcheckTarget F128 _ _ σ rounds
      let e := expectedFinalValue native members β r C M
      (roundChecks _ _ σ rounds ++
          [⟨"at most one deferral", decide (deferralCount memberShapes ≤ 1)⟩,
            ⟨"hosted terminal", decide ((deferredMember memberShapes).isSome ∨ s = e)⟩],
        (r, β, C, M, (deferredMember memberShapes).map fun _ => s - e), d) := by
  obtain ⟨checks, value, point, keeps⟩ := eval_recordedLoop (O := O)
    (hostDegreeBound hostShape memberShapes) (degreeLeftOf (degreeSchedule hostShape memberShapes))
    (hostRounds hostShape memberShapes) (β ⬝ᵥ claims)
    (fun data => boundedInput _ (hostPolynomial native members β data)) d tr
  obtain ⟨statement, challenges, run, point⟩ : ∃ statement challenges,
      (scheduledSumcheck (hostSummand O hostShape memberShapes)
        (degreeLeftOf (degreeSchedule hostShape memberShapes)) (hostRounds hostShape memberShapes)
        Unit (β ⬝ᵥ claims, hostInitialStatement native members β)).eval d tr =
        (roundChecks _ _ (β ⬝ᵥ claims) _, (sumcheckTarget F128 _ _ (β ⬝ᵥ claims) _, statement,
          challenges), d) ∧
      pointOfChallenges (hostRounds hostShape memberShapes) challenges =
        sumcheckChallenges F128 _ _ _ :=
    ⟨_, _, Prod.ext checks (Prod.ext (Prod.ext value rfl) keeps), point⟩
  dsimp only [hostProtocol, hostTranscript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  erw [Choreo.eval_bind, run]
  dsimp only
  rw [point]
  rfl

end Host

/-- **The transcript of the final cycle reduction**: the member coefficients `δ, κ, γ, μ, γ_F`,
then the host batch with the batching coefficients `β`, the compressed rounds `tr`, the column
values `C` and the members' output claims `M`. -/
def cycleTranscript (θ : CycleCoefficients shape) (β : CycleBatchingCoeffs view shape)
    (tr : CycleRoundsTranscript view shape) (C : Fin view.traceColumns → F128)
    (M : CycleMemberOutputs view shape) : OracleTranscript (cycleReduction view shape).spec :=
  ⟨θ.toChallenge, Generic.Transcript.append _ (fun _ => OracleProtocolSpec.done)
    (hostTranscript β tr C M) ⟨⟩⟩

variable {view shape}

/-- **The combined claim** `σ = ∑_m β_m · claim_m` of the batch. -/
def cycleCombinedClaim (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) : F128 :=
  ∑ m : CycleBatchMember, m.weight β * m.claim x θ

variable (view shape) in
/-- **The decoded rounds of the batch's Sum-check** from the combined claim `σ`: `logT` rounds
(`hostRounds_eq`) of degree at most `D` (`hostDegreeBound_eq`), as a transcript of the plain
Sum-check (`decodeRounds`). -/
def cycleRounds (σ : F128) (tr : CycleRoundsTranscript view shape) :
    OracleTranscript (Sumcheck.sumcheckProtocolSpec F128
      (hostDegreeBound (nativeShape view shape) (familyShapes view shape))
      (hostRounds (nativeShape view shape) (familyShapes view shape))) :=
  decodeRounds (hostDegreeBound (nativeShape view shape) (familyShapes view shape))
    (degreeLeftOf (degreeSchedule (nativeShape view shape) (familyShapes view shape)))
    (hostRounds (nativeShape view shape) (familyShapes view shape)) σ tr

/-- **The value that the terminal check expects** at the final point `r₆` from the column values
`C`: `e = ∑_m β_m · term_m(r₆, C)` over the members that do not defer. -/
def cycleExpectedValue (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) (r₆ : Fin admitted.logT → F128)
    (C : Fin view.traceColumns → F128) : F128 :=
  ∑ m : CycleBatchMember, if m.defers view shape then 0 else m.weight β * m.term x θ r₆ C

/-- **The checks of the final cycle reduction**, in transcript order, on the member coefficients
`θ`, the batching coefficients `β`, the rounds `tr` and the column values `C`. Let `σ` be the
combined claim, `s` the final value of the decoded rounds, `r₆` their point (`finalCyclePoint`,
which is all of it), and `e` the value that the terminal check expects.
1. The round checks of the Sum-check from `σ` (`roundChecks`). Each holds on every transcript
   (`cycleReductionChecks_holds_iff`), since the verifier recovers the coefficient of `X` from
   the target; the Sum-check's test is the terminal check.
2. At most one member defers. This holds on every transcript: the family is the only member that
   can defer.
3. The terminal check: the family member defers, or `s = e`. -/
def cycleReductionChecks (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) (tr : CycleRoundsTranscript view shape)
    (C : Fin view.traceColumns → F128) : List Choreo.VerifierCheck :=
  let σ := cycleCombinedClaim x θ β
  let rounds := cycleRounds view shape σ tr
  let r₆ := finalCyclePoint (sumcheckChallenges F128 _ _ rounds)
  let s := sumcheckTarget F128 _ _ σ rounds
  roundChecks _ _ σ rounds ++
    [⟨"at most one deferral", true⟩,
      ⟨"hosted terminal", decide (familyDeferred view shape = true ∨
        s = cycleExpectedValue x θ β r₆ C)⟩]

/-- **The output claims of the final cycle reduction**: the final point `r₆`, the column values
`C` and, when the family member defers, the family endpoint: the tensor claims, their
coefficients `γ_F`, the family's batching coefficient `β_F` and the residual `s - e`. -/
def cycleReductionOutput (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) (tr : CycleRoundsTranscript view shape)
    (C : Fin view.traceColumns → F128) : CyclesOutput view shape :=
  let σ := cycleCombinedClaim x θ β
  let rounds := cycleRounds view shape σ tr
  let r₆ := finalCyclePoint (sumcheckChallenges F128 _ _ rounds)
  let s := sumcheckTarget F128 _ _ σ rounds
  ⟨r₆, C, if familyDeferred view shape then
      some ⟨x.family, θ.γF, CycleBatchMember.family.weight β, s - cycleExpectedValue x θ β r₆ C⟩
    else none⟩

/-- **The checks pass exactly when the terminal check does.** On every transcript, the round
checks of the batch's Sum-check pass, since its rounds have degree `D ≥ 3`
(`roundChecks_decodeRounds`, `hostDegreeBound_eq`), and so does the deferral check. What remains
is the terminal check: the family member defers, or the final value `s` of the rounds is the
value `e` that the terminal check expects at `r₆`. -/
theorem cycleReductionChecks_holds_iff (x : ConfiguredInput view shape)
    (θ : CycleCoefficients shape) (β : CycleBatchingCoeffs view shape)
    (tr : CycleRoundsTranscript view shape) (C : Fin view.traceColumns → F128) :
    let σ := cycleCombinedClaim x θ β
    let rounds := cycleRounds view shape σ tr
    (∀ chk ∈ cycleReductionChecks x θ β tr C, chk.holds = true) ↔
      (familyDeferred view shape = true ∨ sumcheckTarget F128 _ _ σ rounds =
        cycleExpectedValue x θ β (finalCyclePoint (sumcheckChallenges F128 _ _ rounds)) C) := by
  intro σ rounds
  have pos : 1 ≤ hostDegreeBound (nativeShape view shape) (familyShapes view shape) := by
    rw [hostDegreeBound_eq]
    exact le_trans (by decide) (le_max_left _ _)
  have rounds_hold : ∀ chk ∈ roundChecks _ _ σ rounds, chk.holds = true :=
    roundChecks_decodeRounds pos _ _ σ tr
  unfold cycleReductionChecks
  simp only [List.forall_mem_append, List.forall_mem_cons, List.not_mem_nil, IsEmpty.forall_iff,
    implies_true, and_true, decide_eq_true_eq]
  exact ⟨fun h => h.2.2, fun h => ⟨rounds_hold, trivial, h⟩⟩

variable (view shape)

/-- **The verifier's checks.** On the member coefficients `θ`, the batching coefficients `β`, the
rounds `tr`, the column values `C` and the members' output claims `M`, the verifier makes the
checks `cycleReductionChecks` and outputs `cycleReductionOutput`; `M` does not enter. It keeps the
committed data. -/
theorem eval_cycleReduction (x : ConfiguredInput view shape) (d : O.Data)
    (θ : CycleCoefficients shape) (β : CycleBatchingCoeffs view shape)
    (tr : CycleRoundsTranscript view shape) (C : Fin view.traceColumns → F128)
    (M : CycleMemberOutputs view shape) :
    ((cycleReduction view shape).script x).eval d (cycleTranscript view shape θ β tr C M) =
      (cycleReductionChecks x θ β tr C, cycleReductionOutput x θ β tr C, d) := by
  have host := eval_hostProtocol (nativePart view shape x θ.toChallenge) (familyMembers view shape)
    (hostClaims view shape x θ.toChallenge) β (d, x.family, θ.γF) tr C M
  simp only [combinedClaim_eq, expectedFinalValue_eq, decide_eq_true (deferralCount_le view shape),
    deferredMember_isSome] at host
  erw [Choreo.eval_bind (p₂ := OracleProtocolSpec.done) (Out := O) (R := Unit)
    (StmtOut := CyclesOutput view shape)
    ((hostedBatch view shape x θ.toChallenge (hostClaims view shape x θ.toChallenge)).mapBundle
      (OracleMap.weaken (c₀ := .base O) (c := .base O)
        ((attachContext O (x.family, θ.γF)).comp (OracleMap.id O))))]
  rw [Choreo.eval_mapBundle]
  erw [host]
  dsimp only
  rw [familyEndpointOf_eq]
  exact Prod.ext (List.append_nil _) rfl

/-- **The final cycle reduction is certified**: from true input claims every honest run accepts
with true output claims (`Reduce.Cycles.reduceCycles_honest_run`); from false input claims a run
ends with true output claims only through a bad challenge
(`Reduce.Cycles.reduceCycles_round_by_round_sound`); and the errors along a run sum to at most
`(2 + logT · D) / 2¹²⁸` (`Reduce.Cycles.reduceCycles_path_error_le`). -/
theorem cycleReduction_cert : (cycleReduction view shape).Cert where
  keeps := Composition.Configured.reduceCycles_keeps_data
  complete d := by
    rintro ⟨x, e⟩ ⟨⟩ ⟨same, pre⟩ o ho
    subst same
    obtain ⟨accept, out, keep⟩ :=
      reduceCycles_honest_run x e ((cycleInputClaims_iff view shape x e).1 pre) o ho
    refine ⟨accept, keep, (cycleOutputClaims_iff view shape _ _).2 ?_⟩
    rw [← keep]
    exact out
  sound := by
    have input : {z : ConfiguredInput view shape × O.Data |
        CycleInputClaims view shape z.1 z.2} = inputLanguage view shape :=
      Set.ext fun z => cycleInputClaims_iff view shape z.1 z.2
    have output : {z : CyclesOutput view shape × O.Data |
        CycleOutputClaims view shape z.1 z.2} = outputLanguage view shape :=
      Set.ext fun z => cycleOutputClaims_iff view shape z.1 z.2
    change (Choreo.oracleVerifier (reduceCycles view shape)).rbrSoundness
      {z | CycleInputClaims view shape z.1 z.2} {z | CycleOutputClaims view shape z.1 z.2} _
    rw [input, output]
    exact reduceCycles_round_by_round_sound view shape
  bound := reduceCycles_path_error_le view shape

end BinaryJoltQed.Piop.Stages
