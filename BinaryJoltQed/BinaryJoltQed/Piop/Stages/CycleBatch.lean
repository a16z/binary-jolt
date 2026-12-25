import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Protocol
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Native

/-!
# The members of the final cycle reduction's batch

The final cycle reduction receives the claims that the earlier stages leave about single trace
columns, each at its own point, and reduces all of them to the values of the trace columns at one
cycle point `r₆`. It does so with one Sum-check over the `logT` cycle variables, the *host batch*,
which combines several *members*. This file fixes the notation of the stage, names the members,
and states the batch's combined claim and the value of its terminal check as sums over the named
members. The stage itself is `cycleReduction` (`Stages/Cycles.lean`).

## Notation

**The setting.** Three parameters fix the shape of the stage.
* `admitted : Admitted` is the admitted statement. The stage reads its trace length exponent
  `logT` and its chunk widths, which split a program-table index into `m_bc` one-hot chunks and a
  RAM address into `m_ram` one-hot chunks.
* `view : TableView admitted O` is the committed table, read from the data of the oracle bundle
  `O`: its `W_T` trace columns, its committed columns and its cells.
* `shape : BatchShape admitted` is the shape of the batch: the *mirror set*, the chunks whose
  one-hot form the batch tests; the number of added column claims; and the number of tensor
  claims, when a family record is live.

**Tables.** The trace has `2^logT` cycles `j`, and each table is read cycle first. The committed
columns come in *sheets*, blocks of 256 columns: committed column `z` is column `z mod 256` of
sheet `⌊z / 256⌋`. The table has `P_C` sheets, of which the first `P_T` hold the trace, so it has
`W_T = 256 P_T` trace columns, and trace column `y` is committed column `y` (`traceColumn`). The
sheets after the trace sheets are the *growth sheets*.
* `Trace(j, y)`: the `W_T` trace columns `y` at cycle `j`.
* `Cells(j, z)`: the `256 P_C` committed columns `z` at cycle `j`, the trace columns and then the
  growth sheets. The table *grows* when it has growth sheets.
* `Bits₀(j, y)`: the 256 columns of sheet 0 at cycle `j`, the first 256 trace columns
  (`tableBits`).
* The tables read from `Bits₀`: the one-hot bytecode address table `BcRa(q, j)`, the one-hot RAM
  address table `RamRa(q, j)`, the router's tables `VariantBits(q, j)`, `Pos₀(q, j)`, `Pos₁(q, j)`
  and `ShouldBranch(j)`, the register increment table `Inc(q, j)`, and for each one-hot chunk `c`
  its digit vector `Chunk_c(q, j)`, whose digit zero is restored as one plus the sum of the others.
  The first index `q` is an address, an index read at a slice of the slot point, or a digit.

Here `eq(u, q) = ∏_p (1 + u_p + q_p)`, which over a field of characteristic two is one exactly
when the Boolean vectors `u` and `q` agree, and `next(r, j)` is the successor weight, `[j = r + 1]`
on Boolean `r`. For a table `T`, `T(u, r) = ∑_q ∑_j eq(u, q) eq(r, j) T(q, j)` is its extension
(`tableAt`) and `T(r, y) = ∑_j eq(r, j) T(j, y)` its extension in the cycle. `Chunk_c(u, j)` is
the extension of the digit vector of chunk `c` at the digit point `u`, and `Flip_c(u, j)` that of
its complement, `Chunk_c(1 + u, j)`. `Chunk_c(u, C)` and `Flip_c(u, C)` read them from sheet 0 of a
row `C` of column values instead of a cycle (`chunkValueAt`, `flippedChunkValueAt`). `pointOf`
reads a vector as a point, coordinate 0 first, and `x_{s,l:l+w}` is the slice of the `w`
coordinates of the slot point `x_s` from coordinate `l` on (`EvalContext.slice`).

**The input record.** The input `x` of the stage holds
* the points at which the earlier stages left their claims: the slot point `x_s`, the cycle points
  `r₃`, `r₄`, `r₅` of the router and of the memory read and memory value stages, the RAM address
  point `a_ram` and the bytecode address point `a_bc`;
* the five bytecode folds `h₀, …, h₄`, one per bytecode group `ℓ`, whose cycle weights are
  `E₀ = eq(r₃, ·)`, `E₁ = eq(r₄, ·)`, `E₂ = eq(r₅, ·)`, `E₃ = eq(0, ·)` and `E₄ = next(r₃, ·)`;
* the claimed values: the bytecode address claim `z_bc`, the RAM address claims `ramRa_read` and
  `ramRa_val`, the five column claims `VariantBits`, `Pos₀`, `Pos₁`, `ShouldBranch` and `Inc`, the
  added column claims `v_i` with their column weights `w_{i,y}`, and the tensor claims `t_i` with
  their weights `ω_i(j, z)`.

The digit point `u_c` of chunk `c` is made of the coordinates of `a_bc`, `a_ram` or `x_s` that
index its digits (`digitPoint`). `CycleInputClaims` (`Stages/Cycles.lean`) states what each claim
says about the tables.

## The members

Each member has an input claim, a sum over the cycles `j` of a summand built from the tables, and
a *terminal term*, the value of its summand at the final cycle point `r₆` as the verifier
computes it from the column values `C` that the prover sends. The verifier draws the member
coefficients `θ = (δ, κ, γ, μ, γ_F)` (`CycleCoefficients`) before the batch, and the batching
coefficients `β`, one per member present, at its start. The members, in the order of their
batching coefficients (`CycleBatchMember`):

* bytecode read: input `z_bc`, term `(∑_ℓ h_ℓ E_ℓ(r₆)) ∏_c Chunk_c(u_c, C)` over the `m_bc`
  bytecode chunks;
* RAM address: input `γ₀ ramRa_read + γ₁ ramRa_val`, term
  `(γ₀ eq(r₄, r₆) + γ₁ eq(r₅, r₆)) ∏_c Chunk_c(u_c, C)` over the `m_ram` RAM chunks;
* bits reduction: input `δ₀ VariantBits + δ₁ Pos₀ + δ₂ Pos₁ + δ₃ ShouldBranch + δ₄ Inc`, plus two
  digit-zero corrections (`CycleBatchMember.claim` says why), plus `∑_i κ_i v_i` over the added
  column claims; term
  `∑_y (A_y eq(r₃, r₆) + B_y eq(r₅, r₆)) C_y + ∑_i κ_i ∑_y w_{i,y} eq(r₃, r₆) C_y`;
* chunk mirror: input `∑_k μ_k ∏_p u_{c_k,p} (1 + u_{c_k,p})` over the chunks `c_k` of the mirror
  set, term `eq(r₃, r₆) ∑_k μ_k Chunk_{c_k}(u_{c_k}, C) Flip_{c_k}(u_{c_k}, C)`;
* family: input `∑_i γ_{F,i} t_i`, term `∑_i γ_{F,i} ∑_y ω̂_i(r₆, y) C_y`, where
  `ω̂_i(r₆, y) = ∑_j eq(r₆, j) ω_i(j, y)` is the weight of tensor claim `i` on trace column `y`,
  read as a committed column, extended in the cycle.

The family member is present when a family record is live; when it is not, `β` has no coordinate
for it. When the committed table also grows,
the verifier cannot compute the family's terminal term from `C`, which holds only the trace
columns: the member *defers*, and the batch hands its part of the final value to the opening
stage as a residual.

## Main definitions

* `tableBits`: the table `Bits₀`.
* `CycleCoefficients`: the member coefficients `θ = (δ, κ, γ, μ, γ_F)`, with `toChallenge`, the
  one challenge of `Reduce.Cycles` that carries them.
* `CycleBatchMember`: the members of the batch, with their input claims (`claim`), terminal
  terms (`term`), batching coefficients (`weight`) and deferral (`defers`).
* `CycleBatchingCoeffs`, `CycleRoundsTranscript`, `CycleHostPoint`, `CycleMemberOutputs`: the
  batching coefficients `β`, the rounds of the batch's Sum-check, its point, and the members'
  output claims `M`.
* `finalCyclePoint`: the final cycle point `r₆`, the batch's point in the `logT` cycle variables.

## Main statements

* `sum_cycleBatchMember`: a sum over the members is the sum of its five terms.
* `combinedClaim_eq`: the batch's combined claim is `∑_m β_m · claim_m`.
* `hostRounds_eq`: the batch has the `logT` rounds of the cycle variables.
* `expectedFinalValue_eq`: the value that the terminal check expects is
  `∑_m β_m · term_m(r₆, C)` over the members that do not defer.
* `familyEndpointOf_eq`, `deferredMember_isSome`, `deferralCount_le`: the family endpoint, the
  deferral and the deferral check, in these terms.

## Implementation notes

`Reduce.Cycles` places the members as a vector of native claims followed by the hosted members
(`hostClaims`, `expectedFinalValue`). The theorems of this file read that placement back as one
sum over the named members, so that no statement of this layer indexes it. The types of the
batching coefficients and of the batch's point are sized by that placement;
`CycleBatchingCoeffs` and `CycleHostPoint` name them.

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

/-- The table `Bits₀`: `Bits₀(j, y)` is column `y` of sheet 0 of the trace at cycle `j`. -/
def tableBits (d : O.Data) : Fin (2 ^ admitted.logT) → Fin 256 → F128 :=
  fun j => sheetZero (view.traceRow d j)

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
def CycleCoefficients.toChallenge (θ : CycleCoefficients shape) : MemberCoefficients shape :=
  (θ.δ, θ.κ, θ.γ, θ.μ, θ.γF)

/-- **The batching coefficients** `β` of the batch, one per member present, in member order
(`CycleBatchMember.weight`). -/
abbrev CycleBatchingCoeffs : Type :=
  Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128

/-- **The rounds of the batch's Sum-check**: its compressed round messages and its challenges. -/
abbrev CycleRoundsTranscript : Type :=
  OracleTranscript (hostRoundsProtocolSpec (nativeShape view shape) (familyShapes view shape))

/-- **The point of the batch's Sum-check**, one coordinate per round. -/
abbrev CycleHostPoint : Type :=
  Fin (hostRounds (nativeShape view shape) (familyShapes view shape)) → F128

/-- **The output claims `M` of the hosted members.** The only member that the batch hosts is the
deferring family member, which sends none. -/
abbrev CycleMemberOutputs : Type :=
  (member : Fin (familyShapes view shape).length) →
    Fin ((familyShapes view shape).get member).outputCount → F128

variable {view shape} in
/-- **The final cycle point `r₆`** of the batch's point `r`: its last `logT` coordinates. The
batch has exactly `logT` rounds (`hostRounds_eq`), so `r₆` is all of `r`. -/
def finalCyclePoint (r : CycleHostPoint view shape) : Fin admitted.logT → F128 :=
  tailPoint admitted.logT r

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

/-- The five members form a finite type. -/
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

/-- **The input claim of each member**, from the input `x` and the member coefficients `θ`.
* bytecode read: the bytecode address claim `z_bc`;
* RAM address: `γ₀ ramRa_read + γ₁ ramRa_val`;
* bits reduction: `δ₀ VariantBits + δ₁ Pos₀ + δ₂ Pos₁ + δ₃ ShouldBranch + δ₄ Inc`, plus the
  digit-zero corrections `δ₁ eq(x_{s,6:9}, 0) + δ₂ eq(x_{s,9:12}, 0)` of the two position
  chunks, plus `∑_i κ_i v_i` over the added column claims;
* chunk mirror: `∑_k μ_k ∏_p u_{c_k,p} (1 + u_{c_k,p})` over the chunks `c_k` of the mirror set;
* family: `∑_i γ_{F,i} t_i` over the tensor claims, zero when no family record is live.

The digit-zero corrections make the position claims linear in the committed columns. The table
`Pos₀` restores digit zero as `Pos₀(0, j) = 1 + ∑_{q ≥ 1} Pos₀(q, j)`, and `∑_j eq(r₃, j) = 1`,
so at `u = x_{s,6:9}` the claim `Pos₀(u, r₃)` is `eq(u, 0)` plus the linear form
`∑_j eq(r₃, j) ∑_{q ≥ 1} (eq(u, q) + eq(u, 0)) Pos₀(q, j)` in the stored digits. Adding `eq(u, 0)`
to the claim leaves that linear form, since adding and subtracting agree in characteristic two,
and likewise for `Pos₁` at `x_{s,9:12}`. The verifier computes `eq(u, 0)` (`pos_zero`) and the
digit weights at `crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs:105-140`,
and adds the corrections to the input claim at
`crates/binary-jolt-verifier/src/claims/bits_reduction.rs:252-256`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks` -/
def claim (x : ConfiguredInput view shape) (θ : CycleCoefficients shape) :
    CycleBatchMember → F128
  | bytecodeRead => x.base.claims.addressClaim
  | ramAddress => θ.γ 0 * x.base.claims.ramRaRead + θ.γ 1 * x.base.claims.ramRaVal
  | bitsReduction =>
    θ.δ 0 * x.base.claims.variantBits + θ.δ 1 * x.base.claims.posRa0 +
      θ.δ 2 * x.base.claims.posRa1 + θ.δ 3 * x.base.claims.shouldBranch +
      θ.δ 4 * x.base.claims.inc +
      θ.δ 1 * Protocol.eq (EvalContext.slice (pointOf x.base.x) 6 3) (fun _ => 0) +
      θ.δ 2 * Protocol.eq (EvalContext.slice (pointOf x.base.x) 9 3) (fun _ => 0) +
      ∑ i, θ.κ i * (x.added i).value
  | chunkMirror => ∑ k, θ.μ k *
      ∏ p, digitPoint x.base (mirrorIndex shape.mirror k) p *
        (1 + digitPoint x.base (mirrorIndex shape.mirror k) p)
  | family => ∑ i, θ.γF i * (x.family i).value

/-- **The terminal term of each member** at the final cycle point `r₆` from the column values
`C`, as the verifier computes it. `Chunk_c(u, C)` and `Flip_c(u, C)` read chunk `c` at the digit
point `u` from sheet 0 of `C` (`chunkValueAt`, `flippedChunkValueAt`).
* bytecode read: `(h₀ eq(r₃, r₆) + h₁ eq(r₄, r₆) + h₂ eq(r₅, r₆) + h₃ eq(0, r₆) +
  h₄ next(r₃, r₆)) ∏_c Chunk_c(u_c, C)` over the bytecode chunks, that is
  `(∑_ℓ h_ℓ E_ℓ(r₆)) ∏_c Chunk_c(u_c, C)`;
* RAM address: `(γ₀ eq(r₄, r₆) + γ₁ eq(r₅, r₆)) ∏_c Chunk_c(u_c, C)` over the RAM chunks;
* bits reduction: `∑_y (A_y eq(r₃, r₆) + B_y eq(r₅, r₆)) C_y + ∑_i κ_i ∑_y w_{i,y} eq(r₃, r₆) C_y`
  over the trace columns `y`, where `A_y = bitsColumnWeight x δ 1 0 y` and
  `B_y = bitsColumnWeight x δ 0 1 y` are the weights of column `y` in the five column claims at
  the cycle factors `(e₃, e₅) = (1, 0)` and `(0, 1)`: `A_y` collects the claims read at `r₃`
  (`VariantBits`, `Pos₀`, `Pos₁` and `ShouldBranch`) and `B_y` the claim read at `r₅` (`Inc`);
  `w_{i,y}` is the weight of column `y` in the added column claim `v_i`;
* chunk mirror: `eq(r₃, r₆) ∑_k μ_k Chunk_{c_k}(u_k, C) Flip_{c_k}(u_k, C)` over the chunks
  `c_k` of the mirror set;
* family: `∑_i γ_{F,i} ∑_y ω̂_i(r₆, y) C_y` over the trace columns, where
  `ω̂_i(r₆, y) = ∑_j eq(r₆, j) ω_i(j, y)` is the weight of tensor claim `i` on trace column `y`,
  read as the committed column `y` (`traceColumn`), extended in the cycle.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def term (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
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
    (θ.γ 0 * Protocol.eq (pointOf x.base.r₄) r₆ + θ.γ 1 * Protocol.eq (pointOf x.base.r₅) r₆) *
      ∏ c, chunkValueAt admitted.widths (sheetZero C) (ramChunk admitted.widths c)
        (digitPoint x.base (ramChunk admitted.widths c))
  | bitsReduction =>
    ∑ y : Fin view.traceColumns,
      (bitsColumnWeight x.base θ.δ 1 0 y * Protocol.eq (pointOf x.base.r₃) r₆ +
        bitsColumnWeight x.base θ.δ 0 1 y * Protocol.eq (pointOf x.base.r₅) r₆) * C y +
      ∑ i, θ.κ i * ∑ y, (x.added i).columnWeight y * Protocol.eq (pointOf x.base.r₃) r₆ * C y
  | chunkMirror =>
    Protocol.eq (pointOf x.base.r₃) r₆ * ∑ k, θ.μ k *
      chunkValueAt admitted.widths (sheetZero C) (mirrorIndex shape.mirror k)
        (digitPoint x.base (mirrorIndex shape.mirror k)) *
      flippedChunkValueAt admitted.widths (sheetZero C) (mirrorIndex shape.mirror k)
        (digitPoint x.base (mirrorIndex shape.mirror k))
  | family => ∑ i, θ.γF i * ∑ y,
      EvalContext.mleAt r₆ (fun j => (x.family i).weight j (view.traceColumn y)) * C y

variable (view shape) in
/-- **The member defers**: it is the family member, a family record is live, and the table grows.
The verifier then cannot compute its terminal term from `C`. -/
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

/-- The digit-zero correction of a position chunk: the executable `eq(x_{s,l:l+w}, 0)` of
`Reduce.Cycles` is `eq` at the slice of the slot point and the zero point. -/
private theorem eqIndex_slice {n : ℕ} (v : Vector F128 n) (l w : ℕ) :
    Exec.eqIndex (Exec.slicePt v.toArray l w) 0 =
      Protocol.eq (EvalContext.slice (pointOf v) l w) (fun _ => 0) := by
  have hv : v.toArray = Array.ofFn (pointOf v) :=
    Array.ext (by simp) fun i _ _ => by simp [pointOf]
  rw [hv, Exec.slicePt_ofFn, Exec.eqIndex_ofFn, EvalContext.eqAt]
  congr 1
  funext i
  simp [Protocol.bits]

/-- **The combined claim of the batch** is `∑_m β_m · claim_m`: `Reduce.Cycles` combines the
four native claims, then the family's claim when the family is checked with them, then the
family's claim when it defers, and the family appears in at most one of these places.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream` -/
theorem combinedClaim_eq (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) :
    β ⬝ᵥ hostClaims view shape x θ.toChallenge =
      ∑ m : CycleBatchMember, m.weight β * m.claim x θ := by
  have bits : nativeInputs x θ.toChallenge 2 = bitsReduction.claim x θ := by
    change bitsReductionInput x.base θ.δ + ∑ i, θ.κ i * (x.added i).value = _
    simp only [bitsReductionInput, eqIndex_slice]
    rfl
  rw [sum_cycleBatchMember, ← bits]
  exact combined_slots β (nativeInputs x θ.toChallenge) _
    (family_slots β _ _ _ (slot_counts view shape).1 (slot_counts view shape).2).2

/-! ## The terminal terms -/

section Terms

variable {view shape} (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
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
    termsValueAt r₆ C (bytecodeReadCycleTerms x.base) = term x θ r₆ C bytecodeRead := by
  simp only [termsValueAt, bytecodeReadCycleTerms, bytecodeChunkFactors, List.map_cons,
    List.map_nil, List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons,
    factors_prod, CycleFactor.valueAt, term]
  ring

private theorem ram_term :
    termsValueAt r₆ C (ramRaProductTerms x.base θ.γ) = term x θ r₆ C ramAddress := by
  simp only [termsValueAt, ramRaProductTerms, ramChunkFactors, List.map_cons, List.map_nil,
    List.sum_cons, List.sum_nil, FactorTerm.valueAt, List.prod_cons, factors_prod,
    CycleFactor.valueAt, term]
  ring

private theorem bits_term :
    termsValueAt r₆ C (bitsReductionTerms x.base θ.δ ++ addedClaimTerms x.base x.added θ.κ) =
      term x θ r₆ C bitsReduction := by
  simp only [termsValueAt, List.map_append, List.sum_append, bitsReductionTerms,
    addedClaimTerms, List.map_flatMap, sum_flatMap_fin, List.map_map, ← Fin.sum_univ_def,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Function.comp_def,
    FactorTerm.valueAt, List.prod_cons, List.prod_nil, CycleFactor.valueAt, term,
    Finset.mul_sum]
  exact congrArg₂ (· + ·) (Finset.sum_congr rfl fun _ _ => by ring)
    (Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring)

private theorem mirror_term :
    termsValueAt r₆ C (chunkMirrorTerms shape.mirror x.base θ.μ) = term x θ r₆ C chunkMirror := by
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
that do not defer, at the final cycle point `r₆ = finalCyclePoint r` of the batch's point `r`,
which is all of `r`. The members' output claims `M` do not enter: the only hosted member, the
deferring family member, sends none and is not read.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs:64-67` -/
theorem expectedFinalValue_eq (x : ConfiguredInput view shape) (θ : CycleCoefficients shape)
    (β : CycleBatchingCoeffs view shape) (r : CycleHostPoint view shape)
    (C : Fin view.traceColumns → F128) (M : CycleMemberOutputs view shape) :
    expectedFinalValue (nativePart view shape x θ.toChallenge) (familyMembers view shape) β r C M =
      ∑ m : CycleBatchMember, if m.defers view shape then 0 else
        m.weight β * m.term x θ (finalCyclePoint r) C := by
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
residual; otherwise none. The endpoint does not depend on the batch's point `r`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
theorem familyEndpointOf_eq (context : FamilyContext view (familySize shape))
    (β : CycleBatchingCoeffs view shape) (r : CycleHostPoint view shape) (residual : F128) :
    familyEndpointOf context β r
        ((deferredMember (familyShapes view shape)).map fun _ => residual) =
      if familyDeferred view shape then some ⟨context.1, context.2, family.weight β, residual⟩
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
