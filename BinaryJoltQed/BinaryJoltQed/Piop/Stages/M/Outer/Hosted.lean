import BinaryJoltQed.Piop.Stages.M.Outer.Cert
import BinaryJoltQed.Piop.Stages.M.Outer.Sparse

/-!
# The hosted `spartan.outer` of RV64IM, after its draws

On RV64IM with a reserved M table the verifier runs `spartan.outer` in three parts
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-465`):

1. the sparse prologue (`sparsePrologueStage`): for each reserved M block in opcode order the
   comparison draws `τ, ξ, α, β`, the decoder coefficients `c_Q, c_G` and the sign-extension
   draws `τ, ξ`;
2. the auxiliary coefficients `γ` (`auxDrawStage`), when the front committed the auxiliary
   payload;
3. this stage, `spartanOuterHostedStage`: the draw of the native point `τ ∈ F^{6+t}`
   (`crates/binary-jolt-verifier/src/verifier/outer.rs:133`), then the batch of the native member
   with the hosted members, in Rust's order: the comparison and decoder members of the blocks,
   then the auxiliary member (`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241`).
   Rust then hosts one product member per field-family record table (`outer.rs:232-239`); the
   stage models a configuration with no such table.

The input of the third part (`HostedOuterInput`) is the front's claims `x` with the draws of the
first two parts. Its input claims are the lane residual's vanishing, the hosted members' input
claims at the draws (`SparseHosted`) and the combined auxiliary claim at `γ`. Its output
(`HostedOuterOutput`) is the native claims `(ρ₁, r₁, az, bz, cz)`, the sparse endpoint values at
their members' points and the auxiliary partials at the auxiliary member's point. The claims of
the prologue that no member reads, the zero claims of the sign extensions (`SparseUnhosted`),
are not claims of this stage: they pass beside it in the block that runs it.

## Main definitions

* `HostedOuterInput`, `hostedOuterInputOf`, `HostedOuterOutput`: the stage's input and output.
* `hostedOuterGroup`, `spartanOuterHostedBatch`: the hosted members and the merged batch.
* `HostedOuterPre`, `HostedOuterPost`: the stage's input and output claims.
* `spartanOuterHostedStage`, `spartanOuterHostedTranscript`: the stage and its transcript.
* `outerLaneTerm`, `outerSparseTerm`, `outerAuxTerm`: the native, sparse and auxiliary terms of
  the terminal check, each named after the Rust check it models.

## Main statements

* `BatchSpec.roundChecks_decode`: the round checks of a batch pass on every transcript.
* `eval_spartanOuterHosted`: the verifier draws `τ`, makes the batch's round checks and its
  terminal check, with the native, comparison, decoder and auxiliary terms written out, and
  outputs the claims at the batch point.
* `sum_hostedOuterGroup_term`: the hosted members' terms are the comparison and decoder terms
  of the blocks plus the auxiliary terms.
* `hostedOuterPre_iff`, `hostedOuterPost_iff`: its input and output claims are those of the
  draw of `τ` and of the batch.
* `spartanOuterHostedStage_cert`, `spartanOuterHostedStage_errBound`: it is certified, at
  `(6 + t) / |F|` for `τ` plus the batch's error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle} {X : Type}

/-! ## The stage -/

variable (steps : List (SparseDraw O X)) {logBits : ℕ} (levels : ExponentSchedule logBits)

/-- **The input of the hosted `spartan.outer`**: the front's claims, the draws of the sparse
prologue and the auxiliary coefficients `γ`. -/
structure HostedOuterInput where
  /-- The front's claims. -/
  claims : X
  /-- The draws of the sparse prologue, one per step. -/
  sparseDraws : SparseDraws steps
  /-- The auxiliary coefficients `γ`, one per nonterminal level. -/
  auxDraws : Fin levels.nonterminalCount → F128

/-- **The input of the hosted `spartan.outer`** from the output of the draw of `γ`, run on the
output of the sparse prologue. -/
def hostedOuterInputOf
    (y : WithValue (WithValue X (SparseDraws steps)) (Fin levels.nonterminalCount → F128)) :
    HostedOuterInput steps levels :=
  ⟨y.claims.claims, y.claims.value, y.value⟩

variable (admitted : Admitted) in
/-- **The output of the hosted `spartan.outer`**: the native claims, the sparse endpoint values,
and the auxiliary point and partials. -/
structure HostedOuterOutput where
  /-- The native output claims `(ρ₁, r₁, az, bz, cz)`. -/
  lane : SpartanOuterOutput admitted
  /-- The output claims of the comparison and decoder members, block by block. -/
  sparseEndpoints : SparseOut steps
  /-- The auxiliary member's point and partials. -/
  auxEndpoint : AuxOpeningClaim levels

variable (claims : X → AuxClaims levels) (payloadOf : O.Data → levels.Payload)

/-- **The hosted members**: the steps' groups in order, then the auxiliary member at `γ`. -/
def hostedOuterGroup :
    HostedGroup O (HostedOuterInput steps levels) (SparseOut steps × AuxOpeningClaim levels) :=
  ((hostExtend ((sparseGroup steps).comap fun i : HostedOuterInput steps levels =>
      ⟨i.claims, i.sparseDraws⟩).toBatch
    (auxHostGroup levels (fun i : HostedOuterInput steps levels => claims i.claims) payloadOf
      HostedOuterInput.auxDraws)).toGroup).comap fun i => (i, i)

/-- **The hosted members of `spartan.outer` satisfy the member facts and defer nothing**: the
sparse group and the auxiliary member do, and so does their tail-aligned extension. -/
theorem hostedOuterGroup_facts : (hostedOuterGroup steps levels claims payloadOf).MemberFacts ∧
    (hostedOuterGroup steps levels claims payloadOf).deferred = none := by
  obtain ⟨facts, none⟩ := sparseGroup_facts steps
  exact ⟨((hostExtend_memberFacts
    (facts.comap fun i : HostedOuterInput steps levels => ⟨i.claims, i.sparseDraws⟩)
    (auxHostMemberFacts levels (fun i : HostedOuterInput steps levels => claims i.claims)
      payloadOf HostedOuterInput.auxDraws) (.inl none)).toGroup).comap fun i => (i, i),
    (hostExtend_deferred_eq_none _ _).mpr ⟨none, rfl⟩⟩

/-- The combined auxiliary claim at `γ` is the auxiliary member's input claim: with one level
both hold, the claim by `auxCombined_eq_of_single`. -/
theorem auxHostGroup_pre_iff {In : Type} (cl : In → AuxClaims levels)
    (gammas : In → Fin levels.nonterminalCount → F128) (x : In) (d : O.Data) :
    auxCombined levels (cl x) (gammas x) = auxTrueSum levels (cl x) (gammas x) (payloadOf d) ↔
      (auxHostGroup levels cl payloadOf gammas).Pre x d :=
  ⟨fun h _ => h, fun h => if single : levels.nonterminalCount = 0 then
    auxCombined_eq_of_single levels single _ _ _ else h single⟩

variable {admitted : Admitted} (bitsOf : O.Data → BitTable admitted)
  (rows : Tables.PublicRows admitted.logKRam admitted.logKBytecode) (route : Tables.RouteTensor)

/-- **The batch of the hosted `spartan.outer`**: the native batch of `6 + t` rounds extended by
the hosted members, tail-aligned in `max (6 + t) n_h` rounds
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule`, lines 156-169). -/
abbrev spartanOuterHostedBatch :=
  hostExtend (outerBatch admitted bitsOf rows route)
    (hostedOuterGroup steps levels claims payloadOf)

/-- **The input claims of the hosted `spartan.outer`**: the lane residual vanishes, the hosted
members' input claims hold at the sparse draws, and the combined auxiliary claim holds at `γ`. -/
def HostedOuterPre (i : HostedOuterInput steps levels) (d : O.Data) : Prop :=
  OuterResidualVanishes (bitsOf d) rows route ∧ SparseHosted steps i.claims i.sparseDraws d ∧
    auxCombined levels (claims i.claims) i.auxDraws =
      auxTrueSum levels (claims i.claims) i.auxDraws (payloadOf d)

/-- **The output claims of the hosted `spartan.outer`**: the native values are `A`, `B′`, `C″` at
`(ρ₁, r₁)`, the sparse endpoint values are the honest ones at their members' points, and the
auxiliary partials are the honest ones at the auxiliary point. -/
def HostedOuterPost (y : HostedOuterOutput steps levels admitted) (d : O.Data) : Prop :=
  y.lane.values = outerTrueValues (bitsOf d) y.lane.ρ₁ y.lane.r₁ rows route ∧
    SparseEndpoints steps y.sparseEndpoints d ∧
    ∀ m, y.auxEndpoint.partials m = auxPartial levels (payloadOf d) y.auxEndpoint.point

/-- **The hosted `spartan.outer` of RV64IM, after its draws.** The verifier draws `τ ∈ F^{6+t}`
and then one batching coefficient `β_m` per member. The members are the native claim
`∑_{i,j} eq(τ, (i, j)) (A B′ + C″)[i, j] = 0` and the hosted members: the comparison and decoder
members of the blocks at the sparse draws, then the auxiliary member at `γ`. The prover sends
the round polynomials `gᵢ` of the batched Sum-check over `N = max (6 + t) n_h` rounds, then at the
batch point the native values `az, bz, cz` and the members' endpoint values. The verifier checks
`gᵢ(0) + gᵢ(1)` against each round's target and the terminal check
(`eval_spartanOuterHosted`).

The input claim (`HostedOuterPre`) is the vanishing of the lane residual, the hosted members'
input claims at the sparse draws and the combined auxiliary claim at `γ`; the output claim
(`HostedOuterPost`) is that the native values are those of `A, B′, C″` at `(ρ₁, r₁)` and the
sparse endpoint values and auxiliary partials are the honest ones at their points.
`crates/binary-jolt-verifier/src/verifier/outer.rs:126-136`,
`crates/binary-jolt-verifier/src/verifier/outer.rs:222-241` -/
def spartanOuterHostedStage :
    Stage O (HostedOuterInput steps levels) (HostedOuterOutput steps levels admitted) :=
  ((outerTauStage bitsOf rows route (hostedOuterGroup steps levels claims payloadOf).Pre).seq
      (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).stage
      fun y => (⟨⟨⟩, y.value⟩, y.claims)).mapOut
    (fun z => { lane := z.1, sparseEndpoints := z.2.1, auxEndpoint := z.2.2 })
    (HostedOuterPre steps levels claims payloadOf bitsOf rows route)
    (HostedOuterPost steps levels payloadOf bitsOf rows route)

/-- **The input claims of the hosted `spartan.outer` are those of the draw of `τ`**: the
vanishing residual beside the hosted members' input claims. -/
theorem hostedOuterPre_iff (i : HostedOuterInput steps levels) (d : O.Data) :
    HostedOuterPre steps levels claims payloadOf bitsOf rows route i d ↔
      OuterResidualVanishes (bitsOf d) rows route ∧
        (hostedOuterGroup steps levels claims payloadOf).Pre i d :=
  and_congr Iff.rfl (and_congr (sparseGroup_pre steps ⟨i.claims, i.sparseDraws⟩ d).symm
    (auxHostGroup_pre_iff levels payloadOf (fun i : HostedOuterInput steps levels =>
      claims i.claims) HostedOuterInput.auxDraws i d))

/-- **The output claims of the batch are those of the hosted `spartan.outer`**, read as one
record. -/
theorem hostedOuterPost_iff
    (y : SpartanOuterOutput admitted × (SparseOut steps × AuxOpeningClaim levels)) (d : O.Data) :
    (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).Post y d ↔
      HostedOuterPost steps levels payloadOf bitsOf rows route
        { lane := y.1, sparseEndpoints := y.2.1, auxEndpoint := y.2.2 } d :=
  and_congr Iff.rfl (and_congr (sparseGroup_post steps y.2.1 d) Iff.rfl)

/-- The draw of `τ` then the batch is certified: the claim after the draw is the batch's input
claim. -/
theorem outerTauThenHosted_cert :
    ((outerTauStage bitsOf rows route (hostedOuterGroup steps levels claims payloadOf).Pre).seq
      (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).stage
      fun y => (⟨⟨⟩, y.value⟩, y.claims)).Cert :=
  (outerTauStage_cert bitsOf rows route _).seq
    ((spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).stage_cert
      (hostExtend_memberFacts (outerBatch_memberFacts admitted bitsOf rows route)
        (hostedOuterGroup_facts steps levels claims payloadOf).1 (.inl rfl)))
    fun _ _ => Iff.rfl

/-- **The hosted `spartan.outer` is certified.** The draw of `τ` is certified from the vanishing
residual, and the batch from the member facts of the native member and the hosted members. -/
theorem spartanOuterHostedStage_cert :
    (spartanOuterHostedStage steps levels claims payloadOf bitsOf rows route).Cert :=
  (outerTauThenHosted_cert steps levels claims payloadOf bitsOf rows route).mapOut
    (hostedOuterPre_iff steps levels claims payloadOf bitsOf rows route)
    (hostedOuterPost_iff steps levels claims payloadOf bitsOf rows route)

/-- **The error of the hosted `spartan.outer`**: `(6 + t) / |F|` at `τ`, and the batch's
`(1 + ∑_j deg_j) / |F|` over its `N = max (6 + t) n_h` rounds, where `deg_j` is the larger of
the native degree (`3` on the last `6 + t` rounds, `1` before) and the hosted members' padded
degree. -/
theorem spartanOuterHostedStage_errBound :
    (spartanOuterHostedStage steps levels claims payloadOf bitsOf rows route).errBound =
      ((6 + admitted.logT : ℕ) : ℝ≥0∞) / Fintype.card F128 +
        (1 + ∑ j : Fin (max (6 + admitted.logT) (hostedOuterGroup steps levels claims
            payloadOf).rounds),
          ((max (paddedDegree _ (outerBatch admitted bitsOf rows route).degree j)
            (paddedDegree _ (hostedOuterGroup steps levels claims payloadOf).degree j) : ℕ) :
              ℝ≥0∞)) / Fintype.card F128 := by
  change _ + (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).errBound = _
  rw [hostExtend_errBound]
  rfl

/-! ## The checks of the batch, named -/

/-- **The round checks of a batch pass on every transcript**: the prover sends each round
polynomial `gᵢ` without its coefficient of `X`, and the verifier recovers that coefficient from
the round's target, so each of the `N` checks `gᵢ(0) + gᵢ(1) = targetᵢ` holds by construction
(`roundChecks_decodeRounds`). The terminal check is the test.
`crates/binary-jolt-verifier/src/stages/engine.rs:748-753` -/
theorem BatchSpec.roundChecks_decode {In Out : Type} (B : BatchSpec In Out) (claim : F128)
    (rounds : OracleTranscript B.roundsSpec) :
    B.roundChecks claim (B.decode claim rounds) =
      List.replicate B.rounds (⟨"sum", true⟩ : Choreo.VerifierCheck) := by
  refine List.eq_replicate_iff.mpr ⟨List.length_ofFn, fun chk mem => ?_⟩
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp mem
  have pos : 1 ≤ B.degreeBound := (B.degree_pos i).trans (Finset.le_sup (Finset.mem_univ i))
  exact congrArg _ (roundChecks_decodeRounds pos (degreeLeft B.degree) B.rounds claim rounds _ mem)

/-- **The native term of `spartan.outer`** at the native point `r₀` from the sent values
`v = (az, bz, cz)`: `eq(τ, r₀) · (az · bz + cz)`, the lane relation `A B′ + C″` at the claimed
values, weighted by `eq(τ, ·)`. Rust's native member reads `eq(τ, r₀)` as its derived term
`EQ_TAU` (`crates/binary-jolt-verifier/src/stages/spartan/lane/spartan_outer.rs:133-145`). -/
abbrev outerLaneTerm (τ r₀ : Fin (6 + admitted.logT) → F128)
    (v : SpartanOuterValues) : F128 :=
  eq τ r₀ * (v.az * v.bz + v.cz)

/-- **The term of a comparison or decoder member of `spartan.outer`** at the last coordinates
`r_s` of the hosted point, from the endpoint values that the prover sent: Rust's
`SparseMember::terminal_in` (`crates/binary-jolt-verifier/src/bitz/sparse.rs:579-646`, called by
`SparseHost::terminal` at lines 558-569). The member of a comparison block evaluates the
comparison summand's terminal at the block's draws `τ, ξ, α, β` (`ComparisonBlock.terminal`); the
member of a decoder block evaluates `K(r) · W̄ · D₀ · D₁`, with the public kernel `K` of the pieces
weighted by `c_Q, c_G` (`DecoderBlock.terminal`). Each block's member reads the last coordinates of
`r_s` that its rounds cover, as the joined groups align them at the tail (`sparseGroup`). -/
abbrev outerSparseTerm (y : WithValue X (SparseDraws steps))
    (rₛ : Fin (sparseGroup steps).rounds → F128) (sent : (sparseGroup steps).SentOut)
    (m : (sparseGroup steps).Member) : F128 :=
  (sparseGroup steps).term y rₛ sent m

/-- **The term of the auxiliary member of `spartan.outer`** at the last coordinates `r_a` of the
hosted point, from the partial table `P` that the prover sent: `W̃_γ(r_a) · P̃(r_a,low)`, where
`W̃_γ` is the multilinear extension of the claim weights combined by `γ` (`auxWeight`) and
`P̃(r_a,low)` the partial table read at the low seven coordinates of `r_a`. Rust's
`AuxDraw::terminal_in` (`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:192-206`):
the weight `∑_ℓ γ_ℓ ∑_term w(r_a)` scales the bits read from the partials. -/
abbrev outerAuxTerm (cl : AuxClaims levels) (γ : Fin levels.nonterminalCount → F128)
    (rₐ : Fin (auxRounds levels) → F128) (partials : Fin (2 ^ 7) → F128) : F128 :=
  mleAt rₐ (fun s => auxWeight levels cl γ s.val) * mleAt (auxLow rₐ) partials

/-- **The transcript of the hosted `spartan.outer`**: the point `τ`, then the batch's
coefficients `β`, rounds and sent values. -/
def spartanOuterHostedTranscript (τ : Fin (6 + admitted.logT) → F128)
    (β : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).Member → F128)
    (rounds : OracleTranscript
      (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).roundsSpec)
    (sent : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).SentOut) :
    OracleTranscript
      (spartanOuterHostedStage steps levels claims payloadOf bitsOf rows route).spec :=
  Stage.mapOutTranscript _ (Stage.seqTranscript _ _ ⟨τ, ⟨⟩⟩
    ((spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).transcript
      β rounds sent))

/-- The verifier of the hosted `spartan.outer`, with the hosted terms read through the group. -/
private theorem eval_spartanOuterHosted_joined (i : HostedOuterInput steps levels) (d : O.Data)
    (τ : Fin (6 + admitted.logT) → F128)
    (β : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).Member → F128)
    (rounds : OracleTranscript
      (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).roundsSpec)
    (sent : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).SentOut) :
    ((spartanOuterHostedStage steps levels claims payloadOf bitsOf rows route).script i).eval d
        (spartanOuterHostedTranscript steps levels claims payloadOf bitsOf rows route τ β rounds
          sent) =
      let B := spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route
      let G := hostedOuterGroup steps levels claims payloadOf
      let x : WithValue SpartanOuterInput _ × _ := (⟨⟨⟩, τ⟩, i)
      let claim := B.combinedClaim x β
      let tr := B.decode claim rounds
      let r := B.point tr
      let r₀ := (MemberWindow.last _ (le_max_left (6 + admitted.logT) G.rounds)).point r
      let r₁ := (MemberWindow.last _ (le_max_right (6 + admitted.logT) G.rounds)).point r
      let z := B.makeOutput x (B.points x r) β sent none
      (B.roundChecks claim tr ++ [⟨"terminal", decide (B.finalValue claim tr =
          (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
              ∑ m, β (.inl m) *
                (MemberWindow.full : MemberWindow (6 + admitted.logT)).idleScale r₀ *
                  (eq τ r₀ * (sent.1.az * sent.1.bz + sent.1.cz)) +
            (MemberWindow.last _ (le_max_right _ G.rounds)).idleScale r *
              ∑ m, β (.inr m) * (G.window m).idleScale r₁ * G.term i r₁ sent.2 m)⟩],
        { lane := z.1, sparseEndpoints := z.2.1, auxEndpoint := z.2.2 }, d) := by
  refine (Stage.eval_mapOut _ _ _ _ i d _).trans ?_
  dsimp only
  erw [Stage.eval_seq]
  dsimp only
  erw [eval_outerTau]
  dsimp only
  erw [eval_hostExtend _ _ rfl (hostedOuterGroup_facts steps levels claims payloadOf).2]
  rfl

/-- **The hosted members' terms, block by block.** A weighted sum `∑ m, w_m t_m(r₁)` of the
hosted members' terms at the hosted point `r₁` is the sum over the comparison and decoder members
of the blocks (`sparseGroup`), at the last coordinates `r_s` of `r₁` and their sent values, plus
the sum over the auxiliary member's partials, `eq`-weighted at the last coordinates `r_a` of `r₁`:
`t_m(r_a) = W̃_γ(r_a) · P̃_m(r_a,low)`, with `W̃_γ` the table of the claim weights at `γ` and
`P̃_m` the member's sent partial table.
`crates/binary-jolt-verifier/src/stages/engine.rs:748-753` -/
theorem sum_hostedOuterGroup_term (i : HostedOuterInput steps levels)
    (r₁ : Fin (hostedOuterGroup steps levels claims payloadOf).rounds → F128)
    (sent : (hostedOuterGroup steps levels claims payloadOf).SentOut)
    (w : (hostedOuterGroup steps levels claims payloadOf).Member → F128) :
    ∑ m, w m * (hostedOuterGroup steps levels claims payloadOf).term i r₁ sent m =
      let rₛ := (MemberWindow.last _
        (le_max_left (sparseGroup steps).rounds (auxRounds levels))).point r₁
      let rₐ := (MemberWindow.last _
        (le_max_right (sparseGroup steps).rounds (auxRounds levels))).point r₁
      ∑ m, w (.inl m) * (sparseGroup steps).term ⟨i.claims, i.sparseDraws⟩ rₛ sent.1 m +
        ∑ m, w (.inr m) * (mleAt rₐ (fun s => auxWeight levels (claims i.claims) i.auxDraws s.val) *
          mleAt (auxLow rₐ) (sent.2 m)) :=
  Fintype.sum_sum_type _

/-- **The verifier of the hosted `spartan.outer`.** On the point `τ` and the batch's coefficients
`β`, rounds and sent values, let `gᵢ, rᵢ` be the rounds decoded from the combined claim
`∑_m β_m v_m`, `r` the batch point over `N = max (6 + t) n_h` rounds, `r₀` its last `6 + t`
coordinates (the native point), `r₁` its last `n_h` (the hosted members' point), `r_s` and `r_a`
the last coordinates of `r₁` that the comparison and decoder members and the auxiliary member
read, and `v' = g_{N−1}(r_{N−1})`. The verifier makes, in order:

1. the `N` round checks `gᵢ(0) + gᵢ(1) = targetᵢ`, which pass on every transcript
   (`BatchSpec.roundChecks_decode`);
2. the terminal check
   `v' = s₀(r) · β_lane eq(τ, r₀) (az bz + cz)
     + s₁(r) · (∑_{m sparse} β_m s_m(r₁) t_m(r_s) + ∑_{m aux} β_m s_m(r₁) W̃_γ(r_a) P̃_m(r_a,low))`.

Here `s₀`, `s₁` are the idle factors `∏_{j < N − n}(1 − r_j)` of the native block and of the
hosted block, and `s_m` the idle factor of member `m` inside the hosted block. The native term
(`outerLaneTerm`) is summed over the one native member, which covers all `6 + t` rounds and so has
idle factor `1`. `t_m` is the term of a comparison or decoder member at its sent endpoint values
(`outerSparseTerm`), and `W̃_γ(r_a) P̃_m(r_a,low)` the auxiliary member's term at its sent partial
table (`outerAuxTerm`). None of the members defers. It outputs the native claims, the sparse
endpoints and the auxiliary point and partials at `r`, and keeps the committed data.
Rust: `crates/binary-jolt-verifier/src/verifier/outer.rs:126-136` for the draw of `τ` and
`crates/binary-jolt-verifier/src/stages/engine.rs:748-753` for the terminal sum. -/
theorem eval_spartanOuterHosted (i : HostedOuterInput steps levels) (d : O.Data)
    (τ : Fin (6 + admitted.logT) → F128)
    (β : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).Member → F128)
    (rounds : OracleTranscript
      (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).roundsSpec)
    (sent : (spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route).SentOut) :
    ((spartanOuterHostedStage steps levels claims payloadOf bitsOf rows route).script i).eval d
        (spartanOuterHostedTranscript steps levels claims payloadOf bitsOf rows route τ β rounds
          sent) =
      let B := spartanOuterHostedBatch steps levels claims payloadOf bitsOf rows route
      let G := hostedOuterGroup steps levels claims payloadOf
      let x : WithValue SpartanOuterInput _ × _ := (⟨⟨⟩, τ⟩, i)
      let claim := B.combinedClaim x β
      let tr := B.decode claim rounds
      let r := B.point tr
      let r₀ := (MemberWindow.last _ (le_max_left (6 + admitted.logT) G.rounds)).point r
      let r₁ := (MemberWindow.last _ (le_max_right (6 + admitted.logT) G.rounds)).point r
      let rₛ := (MemberWindow.last _
        (le_max_left (sparseGroup steps).rounds (auxRounds levels))).point r₁
      let rₐ := (MemberWindow.last _
        (le_max_right (sparseGroup steps).rounds (auxRounds levels))).point r₁
      let z := B.makeOutput x (B.points x r) β sent none
      (List.replicate B.rounds ⟨"sum", true⟩ ++ [⟨"terminal", decide (B.finalValue claim tr =
          (MemberWindow.last _ (le_max_left _ G.rounds)).idleScale r *
              ∑ m, β (.inl m) * outerLaneTerm τ r₀ sent.1 +
            (MemberWindow.last _ (le_max_right _ G.rounds)).idleScale r *
              (∑ m, β (.inr (.inl m)) * (G.window (.inl m)).idleScale r₁ *
                  outerSparseTerm steps ⟨i.claims, i.sparseDraws⟩ rₛ sent.2.1 m +
                ∑ m, β (.inr (.inr m)) * (G.window (.inr m)).idleScale r₁ *
                  outerAuxTerm levels (claims i.claims) i.auxDraws rₐ (sent.2.2 m)))⟩],
        { lane := z.1, sparseEndpoints := z.2.1, auxEndpoint := z.2.2 }, d) := by
  rw [eval_spartanOuterHosted_joined]
  dsimp only
  erw [sum_hostedOuterGroup_term, BatchSpec.roundChecks_decode, MemberWindow.idleScale_full]
  simp only [mul_one]
  rfl

end BinaryJoltQed.Piop.Stages
