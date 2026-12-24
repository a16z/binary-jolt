import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Protocol
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Native

/-!
# The members of the final cycle reduction's batch

The final cycle reduction runs one Sum-check over the `logT` cycle variables, the *host batch*.
The batch combines several *members*. Each member has an input claim, a sum over the cycles `j`
of a summand built from the trace, and a *terminal term*, the value of its summand at the final
cycle point `r₆` as the verifier computes it from the column values `C` that the prover sends.
The verifier draws the member coefficients `δ, κ, γ, μ, γ_F` (`CycleCoefficients`) before the
batch, and the batching coefficients `β`, one per member, at its start.

Write `Bits₀(C)` for the 256 columns of sheet 0 among the column values `C`, `u_c` for the digit
point of chunk `c` and `Chunk_c(u, C)`, `Flip_c(u, C)` for the extension of the restored digit
vector of chunk `c`, and of its complement, at `u`, read from `Bits₀(C)`. The members, in the
order of their batching coefficients (`CycleBatchMember`):

* bytecode read: input `z_bc`, term `(∑_e h_e E_e(r₆)) ∏_c Chunk_c(u_c, C)` over the bytecode
  chunks;
* RAM address: input `γ₀ ramRa_read + γ₁ ramRa_val`, term
  `(γ₀ eq(r₄, r₆) + γ₁ eq(r₅, r₆)) ∏_c Chunk_c(u_c, C)` over the RAM chunks;
* bits reduction: input `∑_i δ_i v_i` over the five column claims, with two digit-zero
  corrections, plus `∑_i κ_i v'_i` over the added column claims; term
  `∑_y (A_y eq(r₃, r₆) + B_y eq(r₅, r₆)) C_y + ∑_i κ_i ∑_y w_{i,y} eq(r₃, r₆) C_y`;
* chunk mirror: input `∑_k μ_k ∏_h u_{k,h} (1 + u_{k,h})`, term
  `eq(r₃, r₆) ∑_k μ_k Chunk_{c_k}(u_k, C) Flip_{c_k}(u_k, C)`;
* family: input `∑_i γ_{F,i} v_i`, term `∑_i γ_{F,i} ∑_y ω̂_i(r₆, y) C_y`.

The family member is present when a family record is live. When the committed table has growth
sheets, the verifier cannot compute the family's terminal term from `C`, which holds only the
trace columns: the member *defers*, and the batch hands its part of the final value to the
opening stage as a residual.

## Main definitions

* `CycleCoefficients`: the member coefficients `δ, κ, γ, μ, γ_F`, with `toChallenge`, the one
  challenge of `Reduce.Cycles` that carries them.
* `CycleBatchMember`: the members of the batch, with their input claims (`claim`), terminal
  terms (`term`), batching coefficients (`weight`) and deferral (`defers`).

## Main statements

* `combinedClaim_eq`: the batch's combined claim is `∑_m β_m · claim_m`.
* `expectedFinalValue_eq`: the value that the terminal check expects is
  `∑_m β_m · term_m(r₆, C)` over the members that do not defer.
* `familyEndpointOf_eq`, `deferredMember_isSome`, `deferralCount_le`: the family endpoint, the
  deferral and the deferral check, in these terms.

## Implementation notes

`Reduce.Cycles` places the members as a vector of native claims followed by the hosted members
(`hostClaims`, `expectedFinalValue`). The theorems of this file read that placement back as one
sum over the named members, so that no statement of this layer indexes it.

## References

* Binary Jolt book, chapter "Layout", section "Stage order" (`reduce.cycles`).
* `crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Reduce.Cycles Hosted
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : BatchShape admitted)

/-- **The member coefficients** that the verifier draws before the batch, in Rust's order.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs:90-107` (`draw_challenges`),
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:121` (`draw_admitted`) -/
structure CycleCoefficients (shape : BatchShape admitted) where
  /-- `δ`, for the five column claims of the bits reduction. -/
  δ : Fin 5 → F128
  /-- `κ`, for the added column claims. -/
  κ : Fin shape.addedCount → F128
  /-- `γ`, for the two RAM address claims. -/
  γ : Fin 2 → F128
  /-- `μ`, for the chunks of the mirror set. -/
  μ : Fin shape.mirror.chunks.card → F128
  /-- `γ_F`, for the tensor claims of the family member. -/
  γF : Fin (familySize shape) → F128

/-- The member coefficients as the one challenge of `Reduce.Cycles` that carries them. -/
def CycleCoefficients.toChallenge (a : CycleCoefficients shape) : MemberCoefficients shape :=
  (a.δ, a.κ, a.γ, a.μ, a.γF)

/-- **The members of the batch**, in the order of their batching coefficients.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
inductive CycleBatchMember
  /-- The bytecode read-cycle member, for the bytecode address claim. -/
  | bytecodeRead
  /-- The RAM address-product member, for the two RAM address claims. -/
  | ramAddress
  /-- The bits-reduction member, for the column claims. -/
  | bitsReduction
  /-- The chunk-mirror member, for the mirror identities. -/
  | chunkMirror
  /-- The joint family member, for the tensor claims. -/
  | family
  deriving DecidableEq

namespace CycleBatchMember

instance : Fintype CycleBatchMember where
  elems := {bytecodeRead, ramAddress, bitsReduction, chunkMirror, family}
  complete m := by cases m <;> simp

/-- The place of a member among the batching coefficients. -/
def position : CycleBatchMember → ℕ
  | bytecodeRead => 0
  | ramAddress => 1
  | bitsReduction => 2
  | chunkMirror => 3
  | family => 4

/-- **The batching coefficient `β_m` of member `m`.** The coefficients `β` have one coordinate
per member present, in member order, so the family's coordinate exists only when a family
record is live; a member that is not present has weight zero. -/
def weight {k : ℕ} (β : Fin k → F128) (m : CycleBatchMember) : F128 :=
  if h : m.position < k then β ⟨m.position, h⟩ else 0

variable {view shape}

/-- **The input claim of each member**, from the input `x` and the member coefficients `a`.
* bytecode read: the bytecode address claim `z_bc`;
* RAM address: `γ₀ ramRa_read + γ₁ ramRa_val`;
* bits reduction: `δ₀ VariantBits + δ₁ Pos₀ + δ₂ Pos₁ + δ₃ ShouldBranch + δ₄ Inc`, plus the
  digit-zero corrections `δ₁ eq(x_{s,6:9}, 0) + δ₂ eq(x_{s,9:12}, 0)` of the two position
  chunks, plus `∑_i κ_i v_i` over the added column claims;
* chunk mirror: `∑_k μ_k ∏_h u_{k,h} (1 + u_{k,h})`, with `u_k` the digit point of the `k`-th
  chunk of the mirror set;
* family: `∑_i γ_{F,i} v_i` over the tensor claims, zero when no family record is live.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks` -/
def claim (x : ConfiguredInput view shape) (a : CycleCoefficients shape) :
    CycleBatchMember → F128
  | bytecodeRead => x.base.claims.addressClaim
  | ramAddress => a.γ 0 * x.base.claims.ramRaRead + a.γ 1 * x.base.claims.ramRaVal
  | bitsReduction =>
    a.δ 0 * x.base.claims.variantBits + a.δ 1 * x.base.claims.posRa0 +
      a.δ 2 * x.base.claims.posRa1 + a.δ 3 * x.base.claims.shouldBranch +
      a.δ 4 * x.base.claims.inc + a.δ 1 * Exec.eqIndex (Exec.slicePt x.base.x.toArray 6 3) 0 +
      a.δ 2 * Exec.eqIndex (Exec.slicePt x.base.x.toArray 9 3) 0 +
      ∑ i, a.κ i * (x.added i).value
  | chunkMirror => ∑ k, a.μ k *
      ∏ h, digitPoint x.base (mirrorIndex shape.mirror k) h *
        (1 + digitPoint x.base (mirrorIndex shape.mirror k) h)
  | family => ∑ i, a.γF i * (x.family i).value

/-- **The terminal term of each member** at the final cycle point `r₆` from the column values
`C`, as the verifier computes it. `Chunk_c(u, C)` and `Flip_c(u, C)` read chunk `c` at the digit
point `u` from sheet 0 of `C` (`chunkValueAt`, `flippedChunkValueAt`).
* bytecode read: `(h₀ eq(r₃, r₆) + h₁ eq(r₄, r₆) + h₂ eq(r₅, r₆) + h₃ eq(0, r₆) +
  h₄ next(r₃, r₆)) ∏_c Chunk_c(u_c, C)` over the bytecode chunks, with the folds `h_e`;
* RAM address: `(γ₀ eq(r₄, r₆) + γ₁ eq(r₅, r₆)) ∏_c Chunk_c(u_c, C)` over the RAM chunks;
* bits reduction: `∑_y (A_y eq(r₃, r₆) + B_y eq(r₅, r₆)) C_y + ∑_i κ_i ∑_y w_{i,y} eq(r₃, r₆) C_y`
  over the trace columns `y`, where `A_y` and `B_y` are the weights of column `y` in the five
  column claims at `r₃` and at `r₅` (`bitsColumnWeight`) and `w_i` is the weight of the added
  column claim `i`;
* chunk mirror: `eq(r₃, r₆) ∑_k μ_k Chunk_{c_k}(u_k, C) Flip_{c_k}(u_k, C)` over the chunks
  `c_k` of the mirror set;
* family: `∑_i γ_{F,i} ∑_y ω̂_i(r₆, y) C_y` over the trace columns, where
  `ω̂_i(r₆, y) = ∑_j eq(r₆, j) ω_i(j, y)` is the weight of tensor claim `i` extended in the cycle.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def term (x : ConfiguredInput view shape) (a : CycleCoefficients shape)
    (r₆ : Fin admitted.logT → F128) (C : Fin view.traceColumns → F128) :
    CycleBatchMember → F128
  | bytecodeRead =>
    (x.base.folds[0] * Protocol.eq (pointOf x.base.r₃) r₆ +
        x.base.folds[1] * Protocol.eq (pointOf x.base.r₄) r₆ +
        x.base.folds[2] * Protocol.eq (pointOf x.base.r₅) r₆ +
        x.base.folds[3] * Protocol.eq (fun _ => 0) r₆ +
        x.base.folds[4] * Protocol.next (pointOf x.base.r₃) r₆) *
      ∏ c, chunkValueAt admitted.widths (sheetZero C) (bytecodeChunk admitted.widths c)
        (digitPoint x.base (bytecodeChunk admitted.widths c))
  | ramAddress =>
    (a.γ 0 * Protocol.eq (pointOf x.base.r₄) r₆ + a.γ 1 * Protocol.eq (pointOf x.base.r₅) r₆) *
      ∏ c, chunkValueAt admitted.widths (sheetZero C) (ramChunk admitted.widths c)
        (digitPoint x.base (ramChunk admitted.widths c))
  | bitsReduction =>
    ∑ y : Fin view.traceColumns,
      (bitsColumnWeight x.base a.δ 1 0 y * Protocol.eq (pointOf x.base.r₃) r₆ +
        bitsColumnWeight x.base a.δ 0 1 y * Protocol.eq (pointOf x.base.r₅) r₆) * C y +
      ∑ i, a.κ i * ∑ y, (x.added i).columnWeight y * Protocol.eq (pointOf x.base.r₃) r₆ * C y
  | chunkMirror =>
    Protocol.eq (pointOf x.base.r₃) r₆ * ∑ k, a.μ k *
      chunkValueAt admitted.widths (sheetZero C) (mirrorIndex shape.mirror k)
        (digitPoint x.base (mirrorIndex shape.mirror k)) *
      flippedChunkValueAt admitted.widths (sheetZero C) (mirrorIndex shape.mirror k)
        (digitPoint x.base (mirrorIndex shape.mirror k))
  | family => ∑ i, a.γF i * ∑ y,
      EvalContext.mleAt r₆ (fun j => (x.family i).weight j (view.traceColumn y)) * C y

variable (view shape) in
/-- **The member defers**: it is the family member and the table grows, so that the verifier
cannot compute its terminal term from `C`. -/
def defers : CycleBatchMember → Bool
  | family => familyDeferred view shape
  | _ => false

end CycleBatchMember

/-! ## The batch's placement of the members -/

open CycleBatchMember

/-- A sum over the members is the sum of its five terms. -/
theorem sum_cycleBatchMember (g : CycleBatchMember → F128) :
    ∑ m, g m = g bytecodeRead + g ramAddress + g bitsReduction + g chunkMirror + g family := by
  change ∑ m ∈ {bytecodeRead, ramAddress, bitsReduction, chunkMirror, family}, g m = _
  simp only [Finset.mem_insert, Finset.mem_singleton, reduceCtorEq, or_self, not_false_eq_true,
    Finset.sum_insert, Finset.sum_singleton, add_assoc]

/-- The coordinate of the family among `4 + b + c` batching coefficients, where at most one of
the checked slot `b` and the hosted slot `c` is present. -/
private theorem family_slots {b c : ℕ} (β : Fin (4 + b + c) → F128) (u : F128)
    (present grows : Bool) (hb : b = if present && !grows then 1 else 0)
    (hc : c = if present && grows then 1 else 0) :
    (∑ j : Fin b, β (Fin.castAdd c (Fin.natAdd 4 j)) * u =
        if present && grows then 0 else family.weight β * u) ∧
      ∑ j : Fin b, β (Fin.castAdd c (Fin.natAdd 4 j)) * u +
          ∑ j : Fin c, β (Fin.natAdd (4 + b) j) * u = family.weight β * u := by
  cases present <;> cases grows <;> simp only [Bool.false_and, Bool.true_and, Bool.not_true,
    Bool.not_false, Bool.false_eq_true, ite_true, ite_false] at hb hc ⊢ <;> subst hb hc <;>
    simp [weight, position]

/-- The native and hosted slots of the batch hold the family at most once. -/
private theorem slot_counts :
    checkedCount view shape = (if shape.familyCount.isSome && !view.grows then 1 else 0) ∧
      (familyShapes view shape).length =
        (if shape.familyCount.isSome && view.grows then 1 else 0) := by
  refine ⟨rfl, ?_⟩
  unfold familyShapes familyDeferred
  split <;> simp_all

/-- The weight of a native member is its coordinate among the batching coefficients. -/
private theorem native_weight {b c : ℕ} (β : Fin (4 + b + c) → F128) (m : CycleBatchMember)
    (h : m.position < 4) : m.weight β = β (Fin.castAdd c (Fin.castAdd b ⟨m.position, h⟩)) := by
  simp only [weight, show m.position < 4 + b + c from by omega, ↓reduceDIte]
  rfl

/-- The combination of four native claims and one family claim, placed as `Reduce.Cycles` places
them. -/
private theorem combined_slots {b c : ℕ} (β : Fin (4 + b + c) → F128) (v : Fin 4 → F128)
    (u : F128) (slots : ∑ j : Fin b, β (Fin.castAdd c (Fin.natAdd 4 j)) * u +
      ∑ j : Fin c, β (Fin.natAdd (4 + b) j) * u = family.weight β * u) :
    β ⬝ᵥ Fin.append (Fin.append v fun _ : Fin b => u) (fun _ : Fin c => u) =
      bytecodeRead.weight β * v 0 + ramAddress.weight β * v 1 + bitsReduction.weight β * v 2 +
        chunkMirror.weight β * v 3 + family.weight β * u := by
  rw [dotProduct, Fin.sum_univ_add, Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right]
  rw [Fin.sum_univ_four, ← slots, ← add_assoc, native_weight β bytecodeRead (by decide),
    native_weight β ramAddress (by decide), native_weight β bitsReduction (by decide),
    native_weight β chunkMirror (by decide)]
  rfl

/-- The terminal value of four native terms and one checked family term, placed as
`Reduce.Cycles` places them. -/
private theorem terminal_slots {b c : ℕ} (β : Fin (4 + b + c) → F128) (t : Fin 4 → F128)
    (u F : F128) (slot : ∑ j : Fin b, β (Fin.castAdd c (Fin.natAdd 4 j)) * u = F) :
    ∑ claim : Fin (4 + b),
        β (Fin.castAdd c claim) * 1 * Fin.addCases (motive := fun _ => F128) t (fun _ => u) claim =
      bytecodeRead.weight β * t 0 + ramAddress.weight β * t 1 + bitsReduction.weight β * t 2 +
        chunkMirror.weight β * t 3 + F := by
  rw [Fin.sum_univ_add]
  simp only [Fin.addCases_left, Fin.addCases_right, mul_one]
  rw [Fin.sum_univ_four, slot, native_weight β bytecodeRead (by decide),
    native_weight β ramAddress (by decide), native_weight β bitsReduction (by decide),
    native_weight β chunkMirror (by decide)]
  rfl

/-- **The combined claim of the batch** is `∑_m β_m · claim_m`: `Reduce.Cycles` combines the
four native claims, then the family's claim when the family is checked with them, then the
family's claim when it defers, and the family appears in at most one of these places.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
theorem combinedClaim_eq (x : ConfiguredInput view shape) (a : CycleCoefficients shape)
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128) :
    β ⬝ᵥ hostClaims view shape x a.toChallenge =
      ∑ m : CycleBatchMember, m.weight β * m.claim x a := by
  rw [sum_cycleBatchMember]
  exact combined_slots β (nativeInputs x a.toChallenge) _
    (family_slots β _ _ _ (slot_counts view shape).1 (slot_counts view shape).2).2

/-! ## The terminal terms -/

section Terms

variable {view shape} (x : ConfiguredInput view shape) (a : CycleCoefficients shape)
  (r₆ : Fin admitted.logT → F128) (C : Fin view.traceColumns → F128)

/-- A product of factors over a range of chunks is a product over the chunks. -/
private theorem factors_prod {n : ℕ} (f : Fin n → CycleFactor admitted view.traceColumns) :
    (((List.finRange n).map f).map (CycleFactor.valueAt r₆ C)).prod =
      ∏ c, (f c).valueAt r₆ C := by
  rw [List.map_map, Fin.prod_univ_def]
  rfl

/-- A sum of terms over a range is a sum over the range. -/
private theorem terms_sum {n : ℕ} (f : Fin n → FactorTerm admitted view.traceColumns) :
    termsValueAt r₆ C ((List.finRange n).map f) = ∑ i, (f i).valueAt r₆ C := by
  rw [termsValueAt, List.map_map, Fin.sum_univ_def]
  rfl

private theorem bytecode_term :
    termsValueAt r₆ C (bytecodeReadCycleTerms x.base) = term x a r₆ C bytecodeRead := by
  simp only [termsValueAt, bytecodeReadCycleTerms, bytecodeChunkFactors, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons,
    factors_prod, CycleFactor.valueAt, term]
  ring

private theorem ram_term :
    termsValueAt r₆ C (ramRaProductTerms x.base a.γ) = term x a r₆ C ramAddress := by
  simp only [termsValueAt, ramRaProductTerms, ramChunkFactors, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons, factors_prod,
    CycleFactor.valueAt, term]
  ring

private theorem bits_term :
    termsValueAt r₆ C (bitsReductionTerms x.base a.δ ++ addedClaimTerms x.base x.added a.κ) =
      term x a r₆ C bitsReduction := by
  simp only [termsValueAt, List.map_append, List.sum_append, bitsReductionTerms,
    addedClaimTerms, List.map_flatMap, sum_flatMap_fin, List.map_map, ← Fin.sum_univ_def,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Function.comp_def,
    FactorTerm.valueAt, List.prod_cons, List.prod_nil, CycleFactor.valueAt, term,
    Finset.mul_sum]
  exact congrArg₂ (· + ·) (Finset.sum_congr rfl fun _ _ => by ring)
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring)

private theorem mirror_term :
    termsValueAt r₆ C (chunkMirrorTerms shape.mirror x.base a.μ) = term x a r₆ C chunkMirror := by
  rw [chunkMirrorTerms, terms_sum, term, Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => ?_
  simp only [FactorTerm.valueAt, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
    CycleFactor.valueAt]
  ring

end Terms

variable {view shape} in
/-- The host of the final cycle reduction has the `logT` rounds of the cycle variables: the
family's window, when the batch hosts it, is all of them. -/
theorem hostRounds_eq :
    hostRounds (nativeShape view shape) (familyShapes view shape) = admitted.logT := by
  unfold familyShapes
  split <;> simp [hostRounds, familyShape, nativeShape]

/-- The only member that the batch hosts is the deferring family member. -/
private theorem hosted_shape : ∀ s ∈ familyShapes view shape, s = familyShape admitted := by
  unfold familyShapes
  split <;> simp

/-- **The value that the terminal check expects** is `∑_m β_m · term_m(r₆, C)` over the members
that do not defer, at the final cycle point `r₆`, the host's point read in the `logT` cycle
variables. The members' output claims `M` do not enter: the only hosted member, the deferring
family member, sends none and is not read.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:64-67` -/
theorem expectedFinalValue_eq (x : ConfiguredInput view shape) (a : CycleCoefficients shape)
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128)
    (r : Fin (hostRounds (nativeShape view shape) (familyShapes view shape)) → F128)
    (C : Fin view.traceColumns → F128)
    (M : (member : Fin (familyShapes view shape).length) →
      Fin ((familyShapes view shape).get member).outputCount → F128) :
    expectedFinalValue (nativePart view shape x a.toChallenge) (familyMembers view shape) β r C M =
      ∑ m : CycleBatchMember, if m.defers view shape then 0 else
        m.weight β * m.term x a (tailPoint admitted.logT r) C := by
  have hosted : ∀ member : Fin (familyShapes view shape).length,
      ((familyShapes view shape).get member).defers = true := fun member => by
    rw [hosted_shape view shape _ (List.get_mem _ _)]
    rfl
  have offset : hostRounds (nativeShape view shape) (familyShapes view shape) -
      (nativeShape view shape).rounds = 0 := by
    rw [hostRounds_eq]
    exact Nat.sub_self _
  have idle : idleScale 0 r = 1 := by
    simp only [idleScale, Nat.not_lt_zero, Finset.filter_false, Finset.prod_empty]
  unfold expectedFinalValue
  refine (add_eq_left.mpr (Finset.sum_eq_zero fun member _ => ?_)).trans ?_
  · simp only [hosted member, ite_true]
  rw [offset, idle, sum_cycleBatchMember]
  simp only [defers, Bool.false_eq_true, ite_false]
  rw [← bytecode_term, ← ram_term, ← bits_term, ← mirror_term]
  exact terminal_slots β _ _ _
    (family_slots β _ _ _ (slot_counts view shape).1 (slot_counts view shape).2).1

/-! ## The deferral and the family endpoint -/

/-- The batch hosts at most the family member, so at most one member defers. -/
theorem deferralCount_le : deferralCount (familyShapes view shape) ≤ 1 := by
  unfold familyShapes
  split <;> simp [deferralCount, familyShape]

/-- A host whose members all defer has a deferring member exactly when it has a member. -/
private theorem deferredMember_isSome_of {L : List MemberShape} (h : ∀ s ∈ L, s.defers = true) :
    (deferredMember L).isSome = !L.isEmpty := by
  cases L with
  | nil => rfl
  | cons s L =>
    simp only [List.isEmpty_cons, Bool.not_false]
    exact List.find?_isSome.mpr ⟨⟨0, by simp⟩, List.mem_finRange _, h s List.mem_cons_self⟩

/-- **Some member defers exactly when the family member defers.** -/
theorem deferredMember_isSome :
    (deferredMember (familyShapes view shape)).isSome = familyDeferred view shape := by
  rw [deferredMember_isSome_of fun s hs => by rw [hosted_shape view shape s hs]; rfl]
  unfold familyShapes
  split <;> simp_all

/-- **The family endpoint**: when the family member defers, the tensor claims and their
coefficients `γ_F` of the family context, the family's batching coefficient `β_F` and the
residual `u`; otherwise none.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
theorem familyEndpointOf_eq (context : FamilyContext view (familySize shape))
    (β : Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128)
    (r : Fin (hostRounds (nativeShape view shape) (familyShapes view shape)) → F128) (u : F128) :
    familyEndpointOf context β r ((deferredMember (familyShapes view shape)).map fun _ => u) =
      if familyDeferred view shape then some ⟨context.1, context.2, family.weight β, u⟩
      else none := by
  unfold familyEndpointOf
  cases hd : familyDeferred view shape
  · have none : deferredMember (familyShapes view shape) = none := by
      rw [← Option.not_isSome_iff_eq_none, deferredMember_isSome, hd]
      exact Bool.false_ne_true
    rw [none]
    rfl
  · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp ((deferredMember_isSome view shape).trans hd)
    obtain ⟨live, grows⟩ : shape.familyCount.isSome = true ∧ view.grows = true := by
      simpa [familyDeferred] using hd
    have hlen : (familyShapes view shape).length = 1 := by
      rw [(slot_counts view shape).2, live, grows]
      rfl
    have hchecked : checkedCount view shape = 0 := by
      simp [checkedCount, familyChecked, live, grows]
    have offset : hostRounds (nativeShape view shape) (familyShapes view shape) -
        ((familyShapes view shape).get m).windowLength = 0 := by
      rw [hosted_shape view shape _ (List.get_mem _ _), hostRounds_eq]
      exact Nat.sub_self _
    have h4 : 4 < (nativeShape view shape).claimCount + (familyShapes view shape).length := by
      change 4 < 4 + checkedCount view shape + _
      omega
    have hw : memberWeight β m * idleScale (hostRounds (nativeShape view shape)
        (familyShapes view shape) - ((familyShapes view shape).get m).windowLength) r =
        family.weight β := by
      rw [offset]
      simp only [idleScale, Nat.not_lt_zero, Finset.filter_false, Finset.prod_empty, mul_one,
        memberWeight, weight, position, h4, ↓reduceDIte]
      refine congrArg β (Fin.ext ?_)
      have hm0 : m.val = 0 := by
        have := m.isLt
        omega
      rw [Fin.val_natAdd, hm0, add_zero]
      change 4 + checkedCount view shape = 4
      rw [hchecked]
    rw [hm, Option.map_some, Option.map_some, Option.getD_some, hw]
    rfl

end BinaryJoltQed.Piop.Stages
