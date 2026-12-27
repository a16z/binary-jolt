import BinaryJoltQed.Piop.Stages.M.Outer.AuxHost
import BinaryJoltQed.Piop.Stages.Beside
import BinaryJoltQed.Piop.Stages.Keeps
import BinaryJoltQed.Piop.Stages.M.Outer.Batch
import BinaryJoltQed.Piop.Stages.M.Outer.ComparisonCert
import BinaryJoltQed.Piop.Stages.M.Outer.DecoderCert
import BinaryJoltQed.Piop.Stages.OracleStage
import BinaryJoltQed.Piop.Stages.Spartan.OuterCert

/-!
# The draws of the prologue and of `τ` in `spartan.outer` of RV64IM

On RV64IM with a reserved M table `spartan.outer` is, in Rust's order
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-465`):

1. the sparse prologue: for each reserved M block in opcode order, the comparison draws
   `τ, ξ, α, β`, the decoder coefficients and the sign-extension draws `τ, ξ`
   (`crates/binary-jolt-verifier/src/bitz/sparse.rs:703-823`);
2. the auxiliary coefficients `γ`, when the front committed the auxiliary payload
   (`stream.rs:414-425`);
3. the draw of the native point `τ ∈ F^{6+t}` (`Outer::draw`,
   `crates/binary-jolt-verifier/src/verifier/outer.rs:133`);
4. the batch with the native member and the hosted members;
5. the sparse endpoints and the pending auxiliary claim, which the verifier registers from the
   batch's output (`stream.rs:435-457`).

This file gives the draws of steps 1 and 2 as `DrawStep`s (`comparisonStep`, `decoderStep`,
`signExtStep`, `auxStep`), with the claims before and after the draw of `γ`, and the draw of `τ`
of step 3 beside carried claims (`outerTauStage`). The stage of steps 3 to 5 is
`spartanOuterHostedStage` (`Hosted.lean`).

## Main definitions

* `comparisonStep`, `decoderStep`, `signExtStep`, `auxStep`: the draws of the prologue.
* `outerTauStage`: the draw of `τ` beside carried claims.

## Main statements

* `eval_outerTau`, `outerTauStage_cert`: the verifier of the draw of `τ` outputs `τ` and checks
  nothing, and the draw is certified with error `(6 + t) / |F|`.
* `auxDrawStage_pre`, `auxDrawStage_post`: the claims before and after the draw of `γ`.
* `auxCombined_eq_of_single`: with one level the combined auxiliary claim holds.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Integer
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable {O : OracleBundle} {X : Type}

/-! ## The draws of the prologue -/

/-- **The comparison draw of a division block** as a step of the prologue: `τ, ξ, α, β`, from
records that pass the comparison to the comparison claim at the draws, with error `(m + 7)/|F|`
(`comparisonDrawStage_cert`). Its group is the comparison member, whose input claim is the whole
claim after the draw, so nothing is left unhosted.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:738-768` -/
def comparisonStep (block : M.ComparisonBlock O) : DrawStep O X where
  Challenge := block.Draws
  initial := 0
  Before _ d := block.Passes d
  After _ c d := block.ClaimHolds d c
  loss := ((block.logCapacity + 7 : ℕ) : ℝ≥0∞) / Fintype.card F128
  stage _ Carry := M.comparisonDrawStage block Carry
  pre _ _ _ _ := Iff.rfl
  post _ _ _ _ := Iff.rfl
  cert _ Carry := M.comparisonDrawStage_cert block Carry
  errBound _ _ := rfl
  Out := block.Output
  group := block.comparisonGroup.comap Prod.snd
  facts := block.comparisonMemberFacts.comap _
  undeferred := rfl
  Unhosted _ _ _ := True
  after_iff _ _ _ := ⟨fun h => ⟨h, trivial⟩, And.left⟩

/-- **The decoder draw of a `REM` or `REMW` block** as a step of the prologue: the coefficients
`c_Q, c_G`, from true pieces `proj x` to the true input claim of the decoder member, with error
`1 / |F|` (`decoderDrawStage_cert`). Its group is the decoder member, whose input claim is the
combined claim at the coefficients, so nothing is left unhosted.
`crates/binary-jolt-verifier/src/bitz/sparse.rs:771-800` -/
def decoderStep (B : DecoderBlock O) (proj : X → DecoderInput) : DrawStep O X where
  Challenge := Fin 2 → F128
  initial := 0
  Before x d := (proj x).Holds B d
  After x c d := B.SumHolds ⟨proj x, c⟩ d
  loss := (Fintype.card F128 : ℝ≥0∞)⁻¹
  stage f Carry := decoderDrawStage B (proj ∘ f) Carry
  pre _ _ _ _ := Iff.rfl
  post _ _ _ _ := Iff.rfl
  cert _ _ := decoderDrawStage_cert B _ _
  errBound _ _ := rfl
  Out := DecoderOutput B
  group := (decoderGroup B).comap fun p => ⟨proj p.1, p.2⟩
  facts := (decoderMemberFacts B).comap _
  undeferred := rfl
  Unhosted _ _ _ := True
  after_iff _ _ _ := ⟨fun h => ⟨h, trivial⟩, And.left⟩

/-- **The sign-extension draw of a W block** as a step of the prologue: `τ, ξ`, from
sign-extended destination words to the zero claim on `RdOut`, with error `(m + 6)/|F|`
(`signExtDrawStage_cert`). No member hosts the claim: its group is empty and the zero claim is
unhosted. Rust registers it as a native endpoint beside the members' endpoints
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-841`).
`crates/binary-jolt-verifier/src/bitz/sparse.rs:804-814` -/
def signExtStep (block : M.SignExtBlock O) : DrawStep O X where
  Challenge := block.Draws
  initial := 0
  Before _ d := block.Extended d
  After _ c d := block.claim d c = 0
  loss := ((block.logCapacity + 6 : ℕ) : ℝ≥0∞) / Fintype.card F128
  stage _ Carry := M.signExtDrawStage block Carry
  pre _ _ _ _ := Iff.rfl
  post _ _ _ _ := Iff.rfl
  cert _ Carry := M.signExtDrawStage_cert block Carry
  errBound _ _ := rfl
  Out := Unit
  group := HostedGroup.empty
  facts := HostedGroup.empty_memberFacts
  undeferred := rfl
  Unhosted _ c d := block.claim d c = 0
  after_iff _ _ _ := ⟨fun h => ⟨trivial, h⟩, And.right⟩

section Aux

variable {logBits : ℕ} (levels : ExponentSchedule logBits) (claims : X → AuxClaims levels)
  (payloadOf : O.Data → levels.Payload)

/-- **The input claims of the draw of `γ`**: the auxiliary claims hold beside `Carry`. -/
theorem auxDrawStage_pre {S : Type} (cl : S → AuxClaims levels) (Carry : S → O.Data → Prop)
    (s : S) (d : O.Data) : (auxDrawStage levels cl payloadOf Carry).Pre s d ↔
      AuxClaimsHold levels (cl s) (payloadOf d) ∧ Carry s d := by
  unfold auxDrawStage
  split <;> exact Iff.rfl

/-- **The output claims of the draw of `γ`**: the combined claim at `γ` is true beside `Carry`.
-/
theorem auxDrawStage_post {S : Type} (cl : S → AuxClaims levels) (Carry : S → O.Data → Prop)
    (y : WithValue S (Fin levels.nonterminalCount → F128)) (d : O.Data) :
    (auxDrawStage levels cl payloadOf Carry).Post y d ↔
      auxCombined levels (cl y.claims) y.value =
        auxTrueSum levels (cl y.claims) y.value (payloadOf d) ∧ Carry y.claims d := by
  unfold auxDrawStage
  split <;> exact Iff.rfl

/-- With one level the combined claim is true at every `γ`: both sides are empty sums. -/
theorem auxCombined_eq_of_single (single : levels.nonterminalCount = 0) (cl : AuxClaims levels)
    (γ : Fin levels.nonterminalCount → F128) (payload : levels.Payload) :
    auxCombined levels cl γ = auxTrueSum levels cl γ payload := by
  have : IsEmpty (Fin levels.nonterminalCount) := by rw [single]; infer_instance
  simp only [auxCombined, auxTrueSum, Finset.univ_eq_empty, Finset.sum_empty]

/-- **The draw of the auxiliary coefficients `γ`** as a step of the prologue, from true claims on
the auxiliary tables to the true combined claim, with error `1 / |F|`, and none with one level
(`auxDrawStage_cert`). Its group is the auxiliary member, whose input claim is the combined claim;
with one level it has no member and the combined claim holds at every `γ`
(`auxCombined_eq_of_single`), so nothing is left unhosted.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs:167-190` -/
def auxStep : DrawStep O X where
  Challenge := Fin levels.nonterminalCount → F128
  initial := 0
  Before x d := AuxClaimsHold levels (claims x) (payloadOf d)
  After x γ d := auxCombined levels (claims x) γ = auxTrueSum levels (claims x) γ (payloadOf d)
  loss := if levels.nonterminalCount = 0 then 0 else (Fintype.card F128 : ℝ≥0∞)⁻¹
  stage f Carry := auxDrawStage levels (claims ∘ f) payloadOf Carry
  pre f Carry s d := auxDrawStage_pre levels payloadOf (claims ∘ f) Carry s d
  post f Carry y d := auxDrawStage_post levels payloadOf (claims ∘ f) Carry y d
  cert _ _ := auxDrawStage_cert levels _ _ _
  errBound _ _ := auxDrawStage_errBound levels _ _ _
  Out := AuxOpeningClaim levels
  group := auxHostGroup levels (claims ∘ Prod.fst) payloadOf Prod.snd
  facts := auxHostMemberFacts levels _ _ _
  undeferred := rfl
  Unhosted _ _ _ := True
  after_iff _ γ _ := ⟨fun h => ⟨fun _ => h, trivial⟩, fun ⟨h, _⟩ =>
    if single : levels.nonterminalCount = 0 then auxCombined_eq_of_single levels single _ γ _
    else h single⟩

end Aux

/-! ## The draw of `τ` -/

variable {admitted : Admitted} (bitsOf : O.Data → BitTable admitted)
  (rows : Tables.PublicRows admitted.logKRam admitted.logKBytecode) (route : Tables.RouteTensor)

/-- **The draw of `τ` beside carried claims `Carry`**: from a vanishing lane residual to the
Sum-check claim at `τ`, with error `(6 + t) / |F|`, as `outerDraw`.
`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::draw_outer` (lines 69-86) -/
def outerTauStage {S : Type} (Carry : S → O.Data → Prop) :
    Stage O S (WithValue S (Fin (6 + admitted.logT) → F128)) :=
  drawStage (Fin (6 + admitted.logT) → F128)
    (fun s d => OuterResidualVanishes (bitsOf d) rows route ∧ Carry s d)
    (fun y d => OuterSumcheckClaim y.value (bitsOf d) rows route ∧ Carry y.claims d)
    (((6 + admitted.logT : ℕ) : ℝ≥0∞) / Fintype.card F128)

/-- **The draw of `τ` is certified**: a vanishing residual gives a zero Sum-check claim at every
`τ`, and a nonzero residual sums to zero at a uniform `τ` with probability at most
`(6 + t) / |F|` (`prob_outerSumcheckClaim_le`); a false `Carry` stays false. -/
theorem outerTauStage_cert {S : Type} (Carry : S → O.Data → Prop) :
    (outerTauStage bitsOf rows route Carry).Cert := by
  refine drawStage_cert (fun x d τ h => ⟨?_, h.2⟩) fun x d bad => ?_
  · change twoPartValue _ _ _ = 0
    simp only [twoPartValue,
      show outerResidual (bitsOf d) rows route = fun _ _ => 0 from funext₂ h.1, mul_zero,
      Finset.sum_const_zero]
  · by_cases carry : Carry x d
    · exact (prEvent_mono _ _ _ fun _ h => h.1).trans
        (prob_outerSumcheckClaim_le (bitsOf d) fun h => bad ⟨h, carry⟩)
    · exact (prEvent_mono _ _ (fun _ => False) fun _ h => carry h.2).trans (by simp)

/-- **The verifier of the draw of `τ`**: it draws `τ ∈ F^{6 + t}`, checks nothing, and outputs
the claims with `τ`; the committed data does not change.
`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::draw_outer` -/
theorem eval_outerTau {S : Type} (Carry : S → O.Data → Prop) (x : S) (d : O.Data)
    (τ : Fin (6 + admitted.logT) → F128) :
    ((outerTauStage bitsOf rows route Carry).script x).eval d ⟨τ, ⟨⟩⟩ = ([], ⟨x, τ⟩, d) :=
  rfl

end BinaryJoltQed.Piop.Stages
