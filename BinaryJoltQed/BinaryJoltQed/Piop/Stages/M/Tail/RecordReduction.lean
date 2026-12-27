import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Cube
import BinaryJoltQed.Piop.Stages.HostedBatchCert

/-!
# The M record reduction hosted in `memory.bytecode`

When the M table has reserved ranks, `router.cycles` leaves one pushed weight
`W_j(r_bit, r₃)` per gather source and the coverage contribution `count_M`. The pointer
certificate phase after `router.cycles` draws one coefficient `c_j` per source, the coverage
coefficient `β`, the certificate point `τ ∈ F^m` and the mirror coefficients, and sets the claim
`c_rec = ∑_j c_j W_j(r_bit, r₃) + β count_M`
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`, lines
158-221). `memory.bytecode` proves this claim with one hosted Sum-check member over the
`m = log_records` record variables:

`c_rec = ∑_{i ∈ {0,1}^m} (Ω̃_c(i, r_bit) + β live(i)) ∏_{u < d} D̃_u(i) + eq(τ, i) res(i)`,

where `Ω_c = ∑_j c_j Ω_j` is the batched record weight, `live` the indicator of the first
`live` records, `D_u` the `d` pointer digits read at `r₃`, and `res` the mirror and padding
residual of the pointer certificate. The live mask is folded into the weight, so each record
round has degree `max(3, d + 1)`: `d + 1` for the weighted digit product, `3` for `eq` times the
quadratic residual (`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation`,
`masked_degree`, lines 57-61; `RecordReduction::planned_degrees`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:301-309`).

After the rounds the prover sends the `planned_read_count = d + |mirrored| + 1` certificate
reads at the record point `ρ`, the digits first
(`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate`,
`planned_read_count` and `reads_for_pointer`, lines 138-144). The verifier's terminal is
`(Ω̃_c(ρ, r_bit) + β prefixMass(ρ)) ∏_u v_u + eq(τ, ρ) res(v, prefixMass(ρ))`
(`RecordReduction::terminal`, `coverage.rs:347-368`), and the reads become the pointer
`TensorClaim`s on `O_trace` that `reduce.cycles` checks (`RecordReduction::verifier_claims`,
`coverage.rs:370-377`; called at
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:224-227`).
Here the output claims say that each read is the multilinear extension of its certificate read
table at `ρ` (`MRecordPointerClaims`); the linear functional on committed cells that Rust builds
from it is `reduce.cycles`' business.

The member is a `HostedGroup` of one member (`mRecordReductionGroup`) for the hosted
`memory.bytecode`; `RecordReductionCert.lean` hosts it.

## Main definitions

* `MRecordInput`, `MRecordOutput`: the member's input claim with its public challenges, and its
  output claims.
* `mRecordReductionSummand`, `mRecordReductionDegree`, `mRecordTerminal`: the summand, the round
  degree `max(d + 1, 3)` and the verifier's terminal.
* `MRecordClaimHolds`, `MRecordPointerClaims`: the input and output claims hold.
* `mRecordReductionGroup`: the member as a hosted group of `log_records` rounds.

## Main statements

* `degreeOf_mRecordReductionSummand_le`: the summand has degree at most `max(d + 1, 3)` in each
  record variable.
* `eval_mRecordReductionSummand`: at `ρ` the summand is the verifier's terminal at the true reads.
* `mRecordReductionMemberFacts`: the member satisfies `MemberFacts`.

## Implementation notes

The summand is `recordSummand` of the integer bridge, not the degree-capped polynomial of
`recordMember`, so the member's polynomial is the paper's and its degree bound is a theorem.
The degree and evaluation lemmas of `Integer/Bridge/Proofs/Record.lean` are proved again here
(privately) because that file imports the bridge statements, which reach the memory stage
definitions that this layer does not import. For the same reason the output claims are the read
values at `ρ` and not the `TensorClaim`s of `pointerClaims`; the two say the same thing, since
`pointerClaims` writes `multilinearAt ρ` of a read table as a linear functional on the committed
cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Piop.Hosted
open BinaryJoltQed.Piop.Integer (cubeWeight multilinearAt)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Verifier.Transcript (F128)

variable {n : ℕ}

/-- The live mask evaluates to the live mass: `livẽ(p) = ∑_{i < live} eq(p, i)`. -/
private theorem eval_liveMask_eq (p : Fin n → F128) (live : ℕ) :
    eval p (liveMask n live) = liveMass p live := by
  simp only [liveMask, map_sum, eval_cubeWeightPolynomial, liveMass]

/-- The live mask has degree at most one in each variable when every live record is in the
cube. -/
private theorem degreeOf_liveMask_le {live : ℕ} (h : live ≤ 2 ^ n) (i : Fin n) :
    (liveMask n live).degreeOf i ≤ 1 := by
  refine (degreeOf_sum_le i _ _).trans (Finset.sup_le fun j hj => ?_)
  have hindex : j < 2 ^ n := (Finset.mem_range.mp hj).trans_le h
  rw [cubeWeightPolynomial_eq (n := n) ⟨j, hindex⟩]
  exact eqPolynomial_degreeOf _ _

/-- The multilinear extension of `i ↦ eq(x, i)` at `y` is `eq(x, y)`. -/
private theorem eval_tableExtension_cubeWeight (x y : Fin n → F128) :
    eval y (tableExtension (fun i => cubeWeight x i)) = Integer.Records.pointEq x y := by
  rw [tableExtension_eq_MLE, Integer.Records.pointEq, ← eqTilde_eq_prod x y, eqTilde]
  apply congrArg (eval y)
  symm
  refine eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _ (eqPolynomial_degreeOf _) ?_
  intro v
  rw [Function.comp_apply, cubeWeight_eq_eval, Equiv.symm_apply_apply, eqPolynomial_symm]

/-- A substituted polynomial evaluates by evaluating each replacement first. -/
private theorem eval_aeval_eq {σ : Type} (p : Fin n → F128)
    (g : σ → MvPolynomial (Fin n) F128) (f : MvPolynomial σ F128) :
    eval p (aeval g f) = eval (fun i => eval p (g i)) f := by
  rw [aeval_eq_bind₁]
  exact eval₂Hom_bind₁ (RingHom.id F128) p g f

variable {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)

/-- The certificate residual, with each read and the live mask replaced by a polynomial of
degree at most one, has degree at most two in each record variable. -/
private theorem degreeOf_aeval_residual_le (cycles : Fin view.logT → F128)
    (mirror : Fin certificate.mirrorCount → F128)
    (g : Option (Fin certificate.readCount) → MvPolynomial (Fin view.logRecords) F128)
    (i : Fin view.logRecords) (hg : ∀ j, (g j).degreeOf i ≤ 1) :
    (aeval g (certificate.residual cycles mirror)).degreeOf i ≤ 2 := by
  simp only [PointerCertificateView.residual_eq, map_add, map_mul, map_one, map_sum,
    aeval_C, algebraMap_eq, aeval_X]
  refine (degreeOf_add_le i _ _).trans (max_le ?_ ?_)
  · exact (degreeOf_mul_le i _ _).trans (Nat.add_le_add
      ((degreeOf_add_le i _ _).trans (max_le (by simp) (hg _))) (hg _))
  · refine (degreeOf_sum_le i _ _).trans (Finset.sup_le fun j _ => ?_)
    refine (degreeOf_C_mul_le _ _ _).trans ((degreeOf_add_le i _ _).trans (max_le ?_ ?_))
    · simp
    · exact (degreeOf_mul_le i _ _).trans (Nat.add_le_add (hg _) (hg _))

/-- **The input claim of the M record reduction** with the public challenges it reads: the
word-bit point `r_bit`, the cycle point `r₃`, the pointer certificate vector (gather
coefficients `c_j`, coverage coefficient `β`, certificate point `τ`, mirror coefficients) and
the claim `c_rec = ∑_j c_j W_j(r_bit, r₃) + β count_M`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction` (lines 289-298) -/
structure MRecordInput where
  /-- The word-bit point `r_bit` of `spartan.outer`. -/
  bitPoint : Fin wordBits → F128
  /-- The cycle point `r₃` of `router.cycles`. -/
  cyclePoint : Fin view.logT → F128
  /-- The pointer certificate vector drawn after `router.cycles`. -/
  draws : Fin (pointerDrawCount view certificate) → F128
  /-- The claim `c_rec`. -/
  claim : F128

/-- **The output claims of the M record reduction**: the input, the record point `ρ` (the last
`log_records` challenges of `memory.bytecode`) and the certificate reads the prover sends at it,
the digits first. -/
structure MRecordOutput where
  /-- The input claim and its challenges. -/
  input : MRecordInput view certificate
  /-- The record point `ρ`. -/
  point : Fin view.logRecords → F128
  /-- The `planned_read_count` certificate reads at `ρ`. -/
  reads : Fin certificate.readCount → F128

variable
  (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)

/-- **The summand of the M record reduction** in the record variables `X`:
`(Ω̃_c(X, r_bit) + β livẽ(X)) ∏_u D̃_u(X) + eq(τ, X) res(X)` (`recordSummand`), at the
challenges of the input. `weights` are the gather weight tables `Ω_j`, public data of the
placement. -/
def mRecordReductionSummand (x : MRecordInput view certificate) (d : O.Data) :
    MvPolynomial (Fin view.logRecords) F128 :=
  recordSummand view certificate weights x.bitPoint x.cyclePoint x.draws d

/-- **The degree of each record round**, `max(d + 1, 3)` for `d` pointer digits.
`crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordRelation::masked_degree`
(lines 57-61) -/
def mRecordReductionDegree : ℕ :=
  max (certificate.digitCount + 1) 3

/-- **The verifier's terminal** at the record point `ρ` from the sent reads `v`:
`(Ω̃_c(ρ, r_bit) + β prefixMass(ρ)) ∏_u v_{digit u} + eq(τ, ρ) res(v, prefixMass(ρ))`.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::terminal`
(lines 347-368) -/
def mRecordTerminal (x : MRecordInput view certificate) (ρ : Fin view.logRecords → F128)
    (v : Fin certificate.readCount → F128) : F128 :=
  (multilinearAt ρ (recordWeightTable weights x.bitPoint (gatherCoefficients x.draws)) +
      coverageCoefficient x.draws * liveMass ρ view.live) * ∏ u, v (certificate.digit u) +
    Integer.Records.pointEq (certificatePoint x.draws) ρ *
      eval (fun read : Option (Fin certificate.readCount) => read.elim (liveMass ρ view.live) v)
        (certificate.residual x.cyclePoint (mirrorCoefficients x.draws))

/-- **The true certificate reads** at `ρ`: read `k` is the multilinear extension at `ρ` of its
certificate read table over the record slots. -/
def mRecordTrueReads (x : MRecordInput view certificate) (d : O.Data)
    (ρ : Fin view.logRecords → F128) : Fin certificate.readCount → F128 :=
  fun k => multilinearAt ρ (certificate.readTable d x.cyclePoint (mirrorCoefficients x.draws) k)

/-- **The input claim holds**: `c_rec` is the sum of the summand over the record cube. -/
def MRecordClaimHolds (x : MRecordInput view certificate) (d : O.Data) : Prop :=
  x.claim = Hosted.cubeSum (mRecordReductionSummand view certificate weights x d)

/-- **The pointer output claims hold**: every sent read is the true certificate read at `ρ`.
These are the claims that `RecordReduction::verifier_claims` turns into pointer `TensorClaim`s
on `O_trace` for `reduce.cycles`
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:370-377`). -/
def MRecordPointerClaims (y : MRecordOutput view certificate) (d : O.Data) : Prop :=
  ∀ k, y.reads k = mRecordTrueReads view certificate y.input d y.point k

/-- **The M record reduction as a hosted group** of one member over the `log_records` record
rounds, each of degree `max(d + 1, 3)`, that does not defer its terminal. Its input claim is
`c_rec`, its term the verifier's terminal at the sent reads, and its output claims the pointer
claims. `memory.bytecode` runs it among its hosted senders, after the Keccak partitions (none
under RV64IM) and before the binary products, Xbigint records and Zicclsm port families
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:187-196`). -/
def mRecordReductionGroup :
    HostedGroup O (MRecordInput view certificate) (MRecordOutput view certificate) where
  Member := Unit
  rounds := view.logRecords
  window _ := MemberWindow.full
  degree _ := mRecordReductionDegree view certificate
  degree_pos _ := le_trans (by decide) (le_max_right _ _)
  deferred := none
  SentOut := Fin certificate.readCount → F128
  claim x _ := x.claim
  term x ρ v _ := mRecordTerminal view certificate weights x ρ v
  makeOutput x ρ _ v _ := ⟨x, ρ, v⟩
  summand x d _ := mRecordReductionSummand view certificate weights x d
  honestSent x ρ d := mRecordTrueReads view certificate x d ρ
  Pre := MRecordClaimHolds view certificate weights
  Post := MRecordPointerClaims view certificate

/-- **The summand has degree at most `max(d + 1, 3)`** in each record variable: the weight and
the live mask are multilinear, each digit adds one, and `eq(τ, X)` times the quadratic residual
has degree three. -/
theorem degreeOf_mRecordReductionSummand_le (x : MRecordInput view certificate) (d : O.Data)
    (i : Fin view.logRecords) :
    (mRecordReductionSummand view certificate weights x d).degreeOf i ≤
      mRecordReductionDegree view certificate := by
  unfold mRecordReductionSummand recordSummand mRecordReductionDegree
  refine (degreeOf_add_le i _ _).trans (max_le_max ?_ ?_)
  · rw [Nat.add_comm]
    refine (degreeOf_mul_le i _ _).trans (Nat.add_le_add ?_ ?_)
    · exact (degreeOf_add_le i _ _).trans (max_le (degreeOf_tableExtension _ _)
        ((degreeOf_C_mul_le _ _ _).trans (degreeOf_liveMask_le view.live_le i)))
    · refine (degreeOf_prod_le i _ _).trans ?_
      simpa using Finset.sum_le_sum (s := Finset.univ) (fun u _ =>
        degreeOf_tableExtension (certificate.readTable d x.cyclePoint
          (mirrorCoefficients x.draws) (certificate.digit u)) i)
  · refine (degreeOf_mul_le i _ _).trans
      (Nat.add_le_add (degreeOf_tableExtension _ _) (show _ ≤ 2 from ?_))
    refine degreeOf_aeval_residual_le view certificate x.cyclePoint _ _ i ?_
    rintro (_ | j)
    · exact degreeOf_liveMask_le view.live_le i
    · exact degreeOf_tableExtension _ _

/-- **At the record point the summand is the verifier's terminal at the true reads.** -/
theorem eval_mRecordReductionSummand (x : MRecordInput view certificate) (d : O.Data)
    (ρ : Fin view.logRecords → F128) :
    eval ρ (mRecordReductionSummand view certificate weights x d) =
      mRecordTerminal view certificate weights x ρ (mRecordTrueReads view certificate x d ρ) := by
  simp only [mRecordReductionSummand, recordSummand, mRecordTerminal, mRecordTrueReads, map_add,
    map_mul, map_prod, eval_C, eval_tableExtension_cubeWeight, eval_liveMask_eq, eval_aeval_eq]
  simp only [eval_tableExtension]
  refine congrArg₂ (· + ·) rfl (congrArg₂ (· * ·) rfl ?_)
  apply congrArg (fun g => eval g (certificate.residual x.cyclePoint (mirrorCoefficients x.draws)))
  funext j
  cases j
  · exact eval_liveMask_eq ρ view.live
  · exact eval_tableExtension ρ _

/-- **The M record reduction satisfies `MemberFacts`.** It does not defer; its input claim holds
exactly when `c_rec` is the sum of the summand over the record cube; its output claims hold
exactly when the sent reads are the true ones; its summand has at most the round degree in each
variable (`degreeOf_mRecordReductionSummand_le`); and at the true reads its term is the summand
at `ρ` (`eval_mRecordReductionSummand`). No premise is needed. -/
theorem mRecordReductionMemberFacts :
    (mRecordReductionGroup view certificate weights).MemberFacts :=
  Batch.MemberFacts.ofHonest _ rfl (fun _ _ => ⟨fun h _ => h, fun h => h ()⟩)
    (fun _ _ _ _ _ _ => funext_iff)
    (fun x d _ k => degreeOf_mRecordReductionSummand_le view certificate weights x d k)
    (fun x d r _ => (eval_mRecordReductionSummand view certificate weights x d r).symm)

end BinaryJoltQed.Piop.Stages
