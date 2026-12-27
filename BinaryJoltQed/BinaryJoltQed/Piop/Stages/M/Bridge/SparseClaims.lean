import BinaryJoltQed.Piop.Stages.M.Bridge.ClaimEndpoints

/-!
# The registered claims that the endpoint compiler builds from the hosted output

After the hosted `spartan.outer`, the endpoint compiler turns each step of the sparse prologue
into registered claims (`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-857`, `register`). A
sign-extension step gives one claim, the zero claim on the bits of `rd` above the sign bit, with
a weight built from the points $\tau, \xi$ that the step drew
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:804-814`;
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:246-267`, `sign_extension`). A sparse
member gives its native endpoints, each with a weight built from the member's points and with the
value the member's output claims name
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:187-243`, `register`). Rust lists the
sign-extension claims first and the members' claims after them, in member order
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:839-855`).

`SparseClaimsAgree` ranges over every map from the hosted output to sparse claims, and it is
false for most of them: a claim with weight zero and value one is never true, while the honest
hosted claims are. This file states it for the compiler's map, `compiledSparse`: each step `i`
gives `count i` claims from its own challenge and its own group's output (`claimsOf`), and a
bijection `slot` places them at the sparse registration slots, as Rust's order does. Then, at a
committed data `d`, `SparseClaimsAgreeAt` follows from one fact per step at `d`,
`StepClaimsAgree`: the step's hosted and unhosted claims hold exactly when its registered claims
hold at their slots and the claims of the step that registration does not read hold
(`sparseClaimsAgreeAt_of_steps`). The per-step fact holds only at data where the blocks' records
are the bridge's records, so it is stated at one data; `sparseClaimsAgree_of_steps` gives
`SparseClaimsAgree` when it holds at every data.

## Main definitions

* `M.recordTensorWeight`: the weight $\mathrm{eq}(\rho, i)\,t(b)$ of one record tensor.
* `M.signExtensionTable`, `M.signExtensionRegistered`: the bit table and the zero claim of a sign
  extension.
* `M.stepClaim`, `M.compiledSparse`: one step's claim, and the sparse claims at the slots
  `slot` gives.
* `M.StepClaimsAgree`: each step's claims are its registered claims beside the rest, at one
  data.

## Main statements

* `M.claimsHoldAt_compiledSparse`: the compiled claims hold exactly when every step's do.
* `M.sparseClaimsAgreeAt_of_steps`, `M.sparseClaimsAgree_of_steps`: `SparseClaimsAgreeAt` and
  `SparseClaimsAgree` for the compiler's map.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Integer (cubeWeight)
open Integer.Bridge (BridgeView wordBits)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The weight of one record tensor** at the record point $\rho \in \mathbb{F}^m$ with the bit
table $t$: $\mathrm{eq}(\rho, i)\,t(b)$ on the first $2^m$ records of the opcode, zero after them.
Rust's `weight` builds it as one `OmegaTensor` at offset zero
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:15-21`). -/
def recordTensorWeight {m : ℕ} (record : Fin m → F128) (table : Fin (2 ^ wordBits) → F128) :
    ℕ → Fin (2 ^ wordBits) → F128 :=
  fun i b => if i < 2 ^ m then cubeWeight record i * table b else 0

/-- **The bit table of a sign extension** with sign bit `sign` at the bit point $\xi$: zero below
the sign bit, $\sum_{b > s} \mathrm{eq}(\xi, b)$ at the sign bit, and $\mathrm{eq}(\xi, b)$ above
it. On the bits of `rd` the claim reads $\sum_{b > s} \mathrm{eq}(\xi, b)\,(\mathrm{rd}_b +
\mathrm{rd}_s)$, which over the binary field vanishes at a random $\xi$ only when every bit above
the sign bit equals the sign bit.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:252-258` -/
def signExtensionTable (sign : ℕ) (bit : Fin wordBits → F128) : Fin (2 ^ wordBits) → F128 :=
  fun b => if b.val < sign then 0
    else if b.val = sign then ∑ c : Fin (2 ^ wordBits), if sign < c.val then cubeWeight bit c else 0
    else cubeWeight bit b

/-- **The registered claim of a sign extension**: value zero, at the record tensor of the drawn
record point $\tau$ and the sign-extension table at the drawn bit point $\xi$. Rust registers it
on the source `RdOut`, before the members' endpoints
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:246-267`, `sign_extension`;
`crates/binary-jolt-verifier/src/bitz/sparse.rs:839-841`). -/
def signExtensionRegistered {m : ℕ} (sign : ℕ) (τ : Fin m → F128) (ξ : Fin wordBits → F128) :
    RegisteredClaim where
  weight := recordTensorWeight τ (signExtensionTable sign ξ)
  value := 0

variable {O : OracleBundle} (view : BridgeView O)
variable {X : Type} {n : ℕ} (steps : Fin n → DrawStep O X) (count : Fin n → ℕ)
  {front : ℕ} (split : front + ∑ i, count i = view.registration.endpointCount)
  (slot : ((i : Fin n) × Fin (count i)) ≃ Fin (∑ i, count i))
  (claimsOf : ∀ i, (steps i).Challenge → (steps i).Out → Fin (count i) → RegisteredClaim)

/-- Claim `q.2` of step `q.1`, from the step's challenge and its group's output claims in the
hosted output `y`. -/
def stepClaim (y : HostedOuterOutput view steps) (q : (i : Fin n) × Fin (count i)) :
    RegisteredClaim :=
  claimsOf q.1 (y.2.1.2 q.1) (y.2.2.get q.1) q.2

/-- **The sparse claims that the endpoint compiler builds from the hosted output** `y`: the
claim at sparse slot `k` is claim `j` of step `i`, where `slot` places claim `j` of step `i` at
`k`, built from the step's challenge and its group's output claims. Rust's order, the
sign-extension claims first and then the members' claims in member order, is one such `slot`
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:839-855`). -/
def compiledSparse (y : HostedOuterOutput view steps) : Fin (∑ i, count i) → RegisteredClaim :=
  fun k => stepClaim view steps count claimsOf y (slot.symm k)

/-- The registration slot of claim `j` of step `i`. -/
def stepIndex (i : Fin n) (j : Fin (count i)) : Fin view.registration.endpointCount :=
  sparseIndex view split (slot ⟨i, j⟩)

/-- **The compiled claims hold exactly when every step's claims hold at their slots.** -/
theorem claimsHoldAt_compiledSparse (y : HostedOuterOutput view steps) (d : O.Data) :
    ClaimsHoldAt view (compiledSparse view steps count slot claimsOf y) (sparseIndex view split)
        d ↔
      ∀ i, ClaimsHoldAt view (claimsOf i (y.2.1.2 i) (y.2.2.get i))
        (stepIndex view count split slot i) d := by
  refine ⟨fun h i j => ?_, fun h k => ?_⟩
  · have := h (slot ⟨i, j⟩)
    rw [compiledSparse, Equiv.symm_apply_apply] at this
    exact this
  · obtain ⟨⟨i, j⟩, rfl⟩ := slot.surjective k
    rw [compiledSparse, Equiv.symm_apply_apply]
    exact h i j

/-- **Each step's claims are its registered claims beside the rest, at the data `d`**: for every
step `i`, its group's output claims and its unhosted claim hold on `d` exactly when its registered
claims `claimsOf i c o` hold at their slots and its claims `Left i x c o d` that registration does
not read hold. For a sign extension the group is empty, the unhosted claim is the zero claim on
`RdOut`, and its registered claim is `signExtensionRegistered`; for a sparse member the registered
claims are its native endpoints at the weights the compiler builds from its points.

This is the endpoint compiler's contract for one step at one data
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:187-267`, `register` and
`sign_extension`). It is stated at the data in hand because it holds only where the blocks'
records are the bridge's records: for a sign-extension step at each data where
`M.SignExtBlock.ReadsView` holds (`M.signExtStep_claimsAgree`), and for a member step where
registration accepts exactly the honest endpoint values (`M.comparisonStep_claimsAgree`,
`M.decoderStep_claimsAgree`). -/
def StepClaimsAgree (Left : ∀ i, X → (steps i).Challenge → (steps i).Out → O.Data → Prop)
    (d : O.Data) : Prop :=
  ∀ i x c o, ((steps i).group.Post o d ∧ (steps i).Unhosted x c d) ↔
    ClaimsHoldAt view (claimsOf i c o) (stepIndex view count split slot i) d ∧ Left i x c o d

/-- **`SparseClaimsAgreeAt` for the endpoint compiler's map at the data `d`.** If each step's
claims are its registered claims beside the rest at `d` (`StepClaimsAgree`), then at `d` the
hosted claims that registration tests are the compiled sparse claims `compiledSparse`, and the
claims left beside the bridge are every step's `Left`. -/
theorem sparseClaimsAgreeAt_of_steps
    {Left : ∀ i, X → (steps i).Challenge → (steps i).Out → O.Data → Prop} {d : O.Data}
    (agree : StepClaimsAgree view steps count split slot claimsOf Left d) :
    SparseClaimsAgreeAt view split steps (compiledSparse view steps count slot claimsOf)
      (fun y d => ∀ i, Left i y.2.1.1 (y.2.1.2 i) (y.2.2.get i) d) d := by
  intro y
  rw [claimsHoldAt_compiledSparse, ← forall_and, ← forall_and]
  exact forall_congr' fun i => agree i _ _ _

/-- **`SparseClaimsAgree` for the endpoint compiler's map**, when each step's contract holds at
every data. -/
theorem sparseClaimsAgree_of_steps
    {Left : ∀ i, X → (steps i).Challenge → (steps i).Out → O.Data → Prop}
    (agree : ∀ d, StepClaimsAgree view steps count split slot claimsOf Left d) :
    SparseClaimsAgree view split steps (compiledSparse view steps count slot claimsOf)
      (fun y d => ∀ i, Left i y.2.1.1 (y.2.1.2 i) (y.2.2.get i) d) :=
  fun y d => sparseClaimsAgreeAt_of_steps view steps count split slot claimsOf (agree d) y

end BinaryJoltQed.Piop.Stages.M
