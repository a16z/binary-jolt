import BinaryJoltQed.Piop.Stages.Stage
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction

/-!
# The final cycle reduction as a stage

The final cycle reduction (batch 5b of the paper) receives the claims that the earlier stages
leave about single trace columns at their own points, and reduces all of them to the values of
the trace columns at one cycle point `r₆`. This file names those claims, one field per claim, and
certifies the stage from the theorems of `Reduce.Cycles`.

Write `t` for the number of cycle variables and `Bits(j, ·)` for the row of cycle `j` of the
committed trace table. The input claims are eight openings of tables that the earlier stages
read (`CycleInputClaims`), the added column claims, the tensor claims of the joint family
member and the mirror claims of the chunks. The output claims are the column values
`C_y = Bits(y, r₆)` and, when the table grows, the family endpoint (`CycleOutputClaims`).

## Main definitions

* `CycleInputClaims`, `CycleOutputClaims`: the input and output claims, one field per claim.
* `cycleReduction`: the final cycle reduction as a stage.

## Main statements

* `cycleInputClaims_iff`, `cycleOutputClaims_iff`: the claims are the stage's input and output
  languages (`Reduce.Cycles.InputClaimsHold`, `Reduce.Cycles.outputLanguage`).
* `cycleReduction_cert`: the stage is perfectly complete and round-by-round sound, with total
  error at most `(2 + t · D) / 2¹²⁸`.

## References

* `sections/04_piop.tex`, "one row of Bits" (`figures/piop_stages`, batch 5b).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open Reduce.Cycles
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open scoped ENNReal

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted)

/-- The committed trace table `Bits`: row `j` is the first sheet of the trace at cycle `j`. -/
def tableBits (d : O.Data) : Fin (2 ^ admitted.logT) → Fin 256 → F128 :=
  fun j => sheetZero (view.traceRow d j)

/-- **The input claims of the final cycle reduction** about the committed data `d`. The input `x`
carries the claimed values, the slot point `x_s`, the cycle points `r₃, r₄, r₅`, the RAM address
point `a_ram`, the bytecode address point `a_bc` and the five bytecode folds. Each field is one
claim, an opening of a table built from `Bits` at the points where an earlier stage left it.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
structure CycleInputClaims (x : ConfiguredInput view shape) (d : O.Data) : Prop where
  /-- The bytecode address claim of the bytecode read stage, at `a_bc`: the bytecode address
  table, with the five folds and the cycle weights at `r₃, r₄, r₅`. -/
  address : x.base.claims.addressClaim = ∑ k, Protocol.eq (pointOf x.base.aBc) (Protocol.bits k) *
    Tables.bytecodeAddressClaim admitted.widths (tableBits view d) (foldOf x.base)
      (Tables.bytecodeCycleWeight (pointOf x.base.r₃) (pointOf x.base.r₄) (pointOf x.base.r₅)) k
  /-- The RAM read-address claim of the RAM read stage: `ramRa(a_ram, r₄)`. -/
  ramRaRead : x.base.claims.ramRaRead =
    tableAt (pointOf x.base.aRam) (pointOf x.base.r₄) (Tables.ramRa admitted.widths
      (tableBits view d))
  /-- The RAM value-address claim of the RAM value stage: `ramRa(a_ram, r₅)`. -/
  ramRaVal : x.base.claims.ramRaVal =
    tableAt (pointOf x.base.aRam) (pointOf x.base.r₅) (Tables.ramRa admitted.widths
      (tableBits view d))
  /-- The instruction-variant claim of the router: `VariantBits(x_{s,0:10}, r₃)`. -/
  variantBits : x.base.claims.variantBits =
    tableAt (EvalContext.slice (pointOf x.base.x) 0 10) (pointOf x.base.r₃)
      (Tables.variantBits admitted.widths (tableBits view d))
  /-- The first position claim of the router: `Pos₀(x_{s,6:9}, r₃)`, with the digit zero
  restored. -/
  pos₀ : x.base.claims.posRa0 =
    tableAt (EvalContext.slice (pointOf x.base.x) 6 3) (pointOf x.base.r₃)
      (Tables.posTable (tableBits view d) 0)
  /-- The second position claim of the router: `Pos₁(x_{s,9:12}, r₃)`, with the digit zero
  restored. -/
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
  /-- Each added column claim: `v_i = ∑_j eq(r₃, j) ∑_y w_{i,y} Bits(y, j)`. -/
  added : ∀ i, (x.added i).value = ∑ j, Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) *
    ∑ y, (x.added i).columnWeight y * view.traceRow d j y
  /-- Each tensor claim of the joint family member: `v_i = ∑_j ∑_z ω̂_i(j, z) Bits(j, z)` over the
  committed table, growth sheets included. -/
  family : ∀ i, (x.family i).value = ∑ j, ∑ z, (x.family i).weight j z * view.cells d j z
  /-- The mirror claim of each chunk `c_k` of the mirror set,
  `∑_j eq(r₃, j) Chunk_{c_k}(u_{c_k}, j) Flip_{c_k}(u_{c_k}, j) = ∏_h u_{c_k,h}(1 + u_{c_k,h})`,
  stated as: the chunk's batched mirror residual vanishes at `(r₃, u_{c_k})`. -/
  mirror : ∀ k, MvPolynomial.eval
    (Sum.elim (pointOf x.base.r₃) (digitPoint x.base (mirrorIndex shape.mirror k)))
    (OneHotMirror.batchedResidual (Protocol.mirrorFamily admitted.widths (tableBits view d)
      (mirrorIndex shape.mirror k))) = 0

/-- **The output claims of the final cycle reduction** about the committed data `d`, at the
final cycle point `r₆ = y.point`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
structure CycleOutputClaims (y : CyclesOutput view shape) (d : O.Data) : Prop where
  /-- Each trace column `C_c` is the column at `r₆`: `C_c = ∑_j eq(r₆, j) Bits(c, j)`. -/
  columns : ∀ c, y.columns c = columnValuesAt view y.point d c
  /-- The family endpoint is present exactly when the joint family member defers, which is
  when the table grows. -/
  deferred : y.endpoint.isSome = familyDeferred view shape
  /-- The family endpoint's residual is its weight times the member's value at `r₆` over all
  committed columns; the opening stage proves it. -/
  endpoint : ∀ e ∈ y.endpoint,
    e.residual = e.weight * familyGrowthValue view e.claims e.gammas y.point d

/-- The record of each input read back as an upstream record: the projection of the identity. -/
def selfUpstream : Upstream (ConfiguredInput view shape) view shape where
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
  exact ⟨fun h => ⟨⟨h.address, h.ramRaRead, h.ramRaVal, h.variantBits, h.pos₀, h.pos₁,
      h.shouldBranch, h.inc⟩, h.added, h.family, h.mirror⟩,
    fun ⟨⟨a, b, c, e, f, g, k, l⟩, m, n, p⟩ => ⟨a, b, c, e, f, g, k, l, m, n, p⟩⟩

/-- **The named output claims are the stage's output language**
(`Reduce.Cycles.outputLanguage`). -/
theorem cycleOutputClaims_iff (y : CyclesOutput view shape) (d : O.Data) :
    CycleOutputClaims view shape y d ↔ (y, d) ∈ outputLanguage view shape :=
  ⟨fun h => ⟨funext h.columns, h.deferred, h.endpoint⟩,
    fun h => ⟨congrFun h.1, h.2.1, h.2.2⟩⟩

/-- **The final cycle reduction** over the committed table `view`, for the batch shape `shape`.

1. The verifier draws the member coefficients `δ, κ, γ, μ, γ_F`. They combine the input claims
   into one claim per member: `δ` the five router and register column claims, `κ` the added
   column claims, `γ` the two RAM address claims, `μ` the mirror claims, `γ_F` the tensor
   claims.
2. The host batch draws the batching coefficients `β` and runs `t` rounds of Sum-check of
   degree `D`, to the point `r₆`. In each round the prover sends the round polynomial and the
   verifier checks it against the running claim.
3. The prover sends the column values `C`. The verifier checks the terminal value
   `s = ∑ β · term(C)` over the checked members. Under growth the family member defers, and its
   residual becomes the family endpoint.

The stage keeps the committed table. It charges `1 / 2¹²⁸` at each of the two coefficient draws
and `D / 2¹²⁸` at each round.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def cycleReduction : Stage O (ConfiguredInput view shape) (CyclesOutput view shape) where
  spec := reduceCyclesProtocolSpec view shape
  script := reduceCycles view shape
  Pre := CycleInputClaims view shape
  Post := CycleOutputClaims view shape
  err := reduceCyclesRoundError view shape
  errBound := (2 + (admitted.logT : ℝ≥0∞) *
    (Verifier.Stages.Reduce.Cycles.degree admitted : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

/-- **The final cycle reduction is certified**: from true input claims every honest run accepts
with true output claims (`Reduce.Cycles.reduceCycles_honest_run`); from false input claims a run
ends with true output claims only through a bad challenge
(`Reduce.Cycles.reduceCycles_round_by_round_sound`); and the errors along a run sum to at most
`(2 + t · D) / 2¹²⁸` (`Reduce.Cycles.reduceCycles_path_error_le`). -/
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
