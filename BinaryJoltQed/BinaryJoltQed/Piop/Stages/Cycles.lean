import BinaryJoltQed.Piop.Stages.Sumcheck
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Refinement
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction

/-!
# The final cycle reduction as a stage

The final cycle reduction receives the claims that the earlier stages leave about single trace
columns at their own points, and reduces all of them to the values of the trace columns at one
cycle point `r₆`. This file names those claims, one field per claim, states the verifier's
checks, and certifies the stage from the theorems of `Reduce.Cycles`.

Write `t` for the number of cycle variables and `Bits(j, y)` for the entry of the committed trace
table at cycle `j` and column `y`, and `Bits(r, y) = ∑_j eq(r, j) Bits(j, y)` for its extension
at a cycle point `r`. The input claims are eight openings of tables that the earlier stages read,
the added column claims, the tensor claims of the joint family member and the mirror identities
of the chunks (`CycleInputClaims`). The output claims are the column values `C_y = Bits(r₆, y)`
and, when the table grows, the family endpoint (`CycleOutputClaims`).

## Main definitions

* `tableBits`: the committed trace table `Bits`.
* `CycleInputClaims`, `CycleOutputClaims`: the input and output claims, one field per claim.
* `hostTranscript`, `cycleTranscript`: the transcripts of a host batch and of the stage.
* `cycleReduction`: the final cycle reduction as a stage.

## Main statements

* `cycleInputClaims_iff`, `cycleOutputClaims_iff`: the claims are the stage's input and output
  languages (`Reduce.Cycles.InputClaimsHold`, `Reduce.Cycles.outputLanguage`).
* `eval_hostProtocol`: the checks of a host batch: its Sum-check rounds, at most one deferral,
  and the terminal check.
* `eval_cycleReduction`: the verifier's checks of the stage, in transcript order.
* `cycleReduction_cert`: the stage is perfectly complete and round-by-round sound, with total
  error at most `(2 + t · D) / 2¹²⁸`.

## Implementation notes

The stage's script is `Reduce.Cycles.reduceCycles`: the member coefficients, then the host batch
of `Hosted` with the family context attached to the oracles. `eval_cycleReduction` reads the
host's checks through `eval_hostProtocol`, which reads the rounds through `eval_recordedLoop`.

The claims form a `Prop` structure over the input record `Reduce.Cycles.ConfiguredInput`, one
field per claim, so that each claim has a name and a formula. The mirror claim is stated as a
residual that vanishes at a point, the form in which `Reduce.Cycles` proves the reduction; its
docstring gives the equivalent identity.

`Reduce.Cycles` states the input claims of a record that an earlier stage produced, read through
an upstream map. `cycleInputClaims_iff` reads the stage's own input record as that upstream
record, through the identity map.

## References

* `sections/04_piop.tex`, "one row of Bits" (`figures/piop_stages`).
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

/-- The committed trace table: `Bits(j, y)` is column `y` of the first sheet of the trace at
cycle `j`. -/
def tableBits (d : O.Data) : Fin (2 ^ admitted.logT) → Fin 256 → F128 :=
  fun j => sheetZero (view.traceRow d j)

/-- **The input claims of the final cycle reduction** about the committed data `d`. The input `x`
carries the claimed values, the slot point `x_s`, the cycle points `r₃, r₄, r₅`, the RAM address
point `a_ram`, the bytecode address point `a_bc` and the five bytecode folds. Each field is one
claim, an opening of a table built from `Bits` at the points where an earlier stage left it.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
structure CycleInputClaims (x : ConfiguredInput view shape) (d : O.Data) : Prop where
  /-- The bytecode address claim of the bytecode read stage,
  `z_bc = ∑_k eq(a_bc, k) ∑_e h_e ∑_j E_e(j) BcRa(k, j)`, over the bytecode addresses `k` and the
  five bytecode groups `e`, with the folds `h_e` and the cycle weights `E_router = eq(r₃, ·)`,
  `E_read = eq(r₄, ·)`, `E_value = eq(r₅, ·)`, `E_entry = eq(0, ·)` and
  `E_next = next(r₃, ·)`. -/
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
  /-- The first position claim of the router: `Pos₀(x_{s,6:9}, r₃)`, the extension of the position
  table `Pos₀[v, j]` at the slot coordinates `6, 7, 8` and at `r₃`. The table reads each digit
  `v ≥ 1` from a column of `Bits`, and restores digit zero as `Pos₀[0, j] = 1 + ∑_{v ≥ 1}
  Pos₀[v, j]`, so that the digits of a one-hot chunk sum to one. -/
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
  /-- Each added column claim: `v_i = ∑_j eq(r₃, j) ∑_y w_{i,y} Bits(j, y)`. -/
  added : ∀ i, (x.added i).value = ∑ j, Protocol.eq (pointOf x.base.r₃) (Protocol.bits j) *
    ∑ y, (x.added i).columnWeight y * view.traceRow d j y
  /-- Each tensor claim of the joint family member: `v_i = ∑_j ∑_y ω_i(j, y) Bits(j, y)` over all
  committed columns `y`, growth sheets included. -/
  family : ∀ i, (x.family i).value = ∑ j, ∑ z, (x.family i).weight j z * view.cells d j z
  /-- The mirror identity of each chunk `c` of the mirror set: the batched mirror residual
  `∑_j eq(X, j) (Chunk_c(Y, j) Chunk_c(1 + Y, j) - ∏_h Y_h (1 + Y_h))` vanishes at
  `(X, Y) = (r₃, u_c)`. Here `Chunk_c[v, j]` is chunk `c` at cycle `j` with digit zero restored,
  `Chunk_c(1 + Y, j)` reads its digits complemented, and the digit point `u_c` is the coordinates
  of `a_bc`, `a_ram` or `x_s` that index the digits of `c` (`Reduce.Cycles.digitPoint`). Since
  `∑_j eq(r₃, j) = 1`, this is the claim
  `∑_j eq(r₃, j) Chunk_c(u_c, j) Chunk_c(1 + u_c, j) = ∏_h u_{c,h} (1 + u_{c,h})` that the
  verifier checks (`Reduce.Cycles.mirrorClaim_iff_residualEval`).
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs:147-151` -/
  mirror : ∀ k, MvPolynomial.eval
    (Sum.elim (pointOf x.base.r₃) (digitPoint x.base (mirrorIndex shape.mirror k)))
    (OneHotMirror.batchedResidual (Protocol.mirrorFamily admitted.widths (tableBits view d)
      (mirrorIndex shape.mirror k))) = 0

/-- **The output claims of the final cycle reduction** about the committed data `d`, at the
final cycle point `r₆ = y.point`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
structure CycleOutputClaims (y : CyclesOutput view shape) (d : O.Data) : Prop where
  /-- Each column value is the trace column at `r₆`: `C_y = Bits(r₆, y)`. -/
  columns : ∀ c, y.columns c = columnValuesAt view y.point d c
  /-- The family endpoint is present exactly when the joint family member defers, which is
  when the table grows. -/
  deferred : y.endpoint.isSome = familyDeferred view shape
  /-- The family endpoint's residual is its weight `w` times the member's value at `r₆`:
  `u = w · ∑_i γ_i ∑_y ω̂_i(r₆, y) Bits(r₆, y)` over all committed columns `y`, growth sheets
  included, where `ω̂_i(r₆, y)` is the weight of tensor claim `i` extended in the cycle. The
  opening stage proves it. -/
  endpoint : ∀ e ∈ y.endpoint,
    e.residual = e.weight * familyGrowthValue view e.claims e.gammas y.point d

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

The output claims (`CycleOutputClaims`) are the column values `C_y = Bits(r₆, y)` and, when the
family member defers, the family endpoint with the residual `s - e`. The stage keeps the
committed table. It charges `1 / 2¹²⁸` at each of the two coefficient draws and `D / 2¹²⁸` at
each round.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def cycleReduction : Stage O (ConfiguredInput view shape) (CyclesOutput view shape) where
  spec := reduceCyclesProtocolSpec view shape
  script := reduceCycles view shape
  Pre := CycleInputClaims view shape
  Post := CycleOutputClaims view shape
  err := reduceCyclesRoundError view shape
  errBound := (2 + (admitted.logT : ℝ≥0∞) *
    (Verifier.Stages.Reduce.Cycles.degree admitted : ℝ≥0∞)) / (2 : ℝ≥0∞) ^ 128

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
`C` and the member outputs `M`, the host batch combines the input claims into `t = β ⬝ᵥ claims`
and makes the round checks of its Sum-check from `t` (`sumChecks`), to the point `r` and the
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
      let t := β ⬝ᵥ claims
      let rounds := decodeRounds (hostDegreeBound hostShape memberShapes)
        (degreeLeftOf (degreeSchedule hostShape memberShapes)) (hostRounds hostShape memberShapes)
        t tr
      let r := sumcheckChallenges F128 _ _ rounds
      let s := sumcheckTarget F128 _ _ t rounds
      let e := expectedFinalValue native members β r C M
      (sumChecks _ _ t rounds ++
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
        (sumChecks _ _ (β ⬝ᵥ claims) _, (sumcheckTarget F128 _ _ (β ⬝ᵥ claims) _, statement,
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

/-- **The transcript of the final cycle reduction**: the member coefficients `κ`, then the host
batch with the batching coefficients `β`, the compressed rounds `tr`, the column values `C` and
the family member's output claims `M`. -/
def cycleTranscript (κ : MemberCoefficients shape)
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128)
    (tr : OracleTranscript (hostRoundsProtocolSpec (nativeShape view shape)
      (familyShapes view shape)))
    (C : Fin (nativeShape view shape).valueCount → F128)
    (M : (member : Fin (familyShapes view shape).length) →
      Fin ((familyShapes view shape).get member).outputCount → F128) :
    OracleTranscript (cycleReduction view shape).spec :=
  ⟨κ, Generic.Transcript.append _ (fun _ => OracleProtocolSpec.done) (hostTranscript β tr C M)
    ⟨⟩⟩

/-- **The verifier's checks.** On the member coefficients `κ`, the batching coefficients `β`, the
rounds `tr`, the column values `C` and the family outputs `M`, the verifier combines the input
claims into one claim per member with `κ` (`hostClaims`) and those into `t` with `β`. It makes
the round checks of the host's Sum-check from `t` (`sumChecks`), to the point `r` and the final
value `s`, then checks that at most one member defers and, when none does, the terminal
`s = e`, where `e` sums `weight · term(C, M)` over the native claims and the members that do not
defer (`expectedFinalValue`). It outputs `r₆`, the last `t` coordinates of `r`, with `C` and,
when the family member defers, the family endpoint with the residual `s - e`. It keeps the
committed data. -/
theorem eval_cycleReduction (x : ConfiguredInput view shape) (d : O.Data)
    (κ : MemberCoefficients shape)
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128)
    (tr : OracleTranscript (hostRoundsProtocolSpec (nativeShape view shape)
      (familyShapes view shape)))
    (C : Fin (nativeShape view shape).valueCount → F128)
    (M : (member : Fin (familyShapes view shape).length) →
      Fin ((familyShapes view shape).get member).outputCount → F128) :
    ((cycleReduction view shape).script x).eval d (cycleTranscript view shape κ β tr C M) =
      let t := β ⬝ᵥ hostClaims view shape x κ
      let rounds := decodeRounds (hostDegreeBound (nativeShape view shape)
        (familyShapes view shape)) (degreeLeftOf (degreeSchedule (nativeShape view shape)
          (familyShapes view shape))) (hostRounds (nativeShape view shape)
            (familyShapes view shape)) t tr
      let r := sumcheckChallenges F128 _ _ rounds
      let s := sumcheckTarget F128 _ _ t rounds
      let e := expectedFinalValue (nativePart view shape x κ) (familyMembers view shape) β r C M
      (sumChecks _ _ t rounds ++
          [⟨"at most one deferral", decide (deferralCount (familyShapes view shape) ≤ 1)⟩,
            ⟨"hosted terminal",
              decide ((deferredMember (familyShapes view shape)).isSome ∨ s = e)⟩],
        ⟨tailPoint admitted.logT r, C, familyEndpointOf (x.family, κ.2.2.2.2) β r
          ((deferredMember (familyShapes view shape)).map fun _ => s - e)⟩, d) := by
  have host := eval_hostProtocol (nativePart view shape x κ) (familyMembers view shape)
    (hostClaims view shape x κ) β (d, x.family, κ.2.2.2.2) tr C M
  erw [Choreo.eval_bind (p₂ := OracleProtocolSpec.done) (Out := O) (R := Unit)
    (StmtOut := CyclesOutput view shape)
    ((hostedBatch view shape x κ (hostClaims view shape x κ)).mapBundle (OracleMap.weaken
      (c₀ := .base O) (c := .base O)
      ((attachContext O (x.family, κ.2.2.2.2)).comp (OracleMap.id O))))]
  rw [Choreo.eval_mapBundle]
  erw [host]
  dsimp only
  exact Prod.ext (List.append_nil _) rfl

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
