import BinaryJoltQed.Piop.Stages.M.Bridge.SparseClaims
import BinaryJoltQed.Piop.Stages.M.Outer.Cert

/-!
# The registered claim of a sign extension, read on the bridge's virtual source

A W block draws $\tau, \xi$ and checks that the zero claim on `RdOut` holds
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:804-814`). The endpoint compiler registers that
claim as one native endpoint on `RdOut`, with value zero and the weight $\mathrm{eq}(\tau, i)
\,t_s(\xi, b)$ (`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:246-267`,
`sign_extension`). This file shows that registration tests exactly the block's claim: when the
block's records are the records that the bridge places at the endpoint's slots
(`SignExtBlock.ReadsView`), the registered claim, read on the virtual source of the endpoint, is
the block's claim (`SignExtBlock.virtualClaim_registered`). So the sign-extension step meets the
contract `StepClaimsAgree` at every committed data on which its records are the view's
(`signExtStep_claimsAgree`).

## Main definitions

* `M.SignExtBlock.registered`: the registered claim of a sign extension at its draws.
* `M.SignExtBlock.ReadsView`: the block's records are the records placed at the endpoint's slots.

## Main statements

* `M.sum_signExtensionTable_mul`: the sign-extension table read on a word is the sum of
  $\mathrm{eq}(\xi, b)(x_b + x_s)$ over the bits above the sign bit.
* `M.SignExtBlock.virtualClaim_registered`: the registered claim read on the virtual source is the
  block's claim.
* `M.signExtStep_claimsAgree`: the sign-extension step's claim is its registered claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Integer (cubeWeight)
open Integer.Bridge (BridgeView virtualClaim wordBits)
open Integer.Records (boolField signExtensionClaim)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The sign-extension table read on a word** `x`: the weight $\sum_{b > s}
\mathrm{eq}(\xi, b)$ at the sign bit and $\mathrm{eq}(\xi, b)$ above it give
$\sum_{b > s} \mathrm{eq}(\xi, b)\,(x_b + x_s)$, the form of `signExtensionClaim`.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:252-258` -/
theorem sum_signExtensionTable_mul {s : ℕ} (hs : s < 64) (ξ : Fin wordBits → F128)
    (x : ℕ → F128) :
    ∑ b : Fin (2 ^ wordBits), signExtensionTable s ξ b * x b =
      ∑ b ∈ (Finset.range 64).filter (s < ·), cubeWeight ξ b * (x b + x s) := by
  have split (b : Fin (2 ^ wordBits)) : signExtensionTable s ξ b * x b =
      (if b.val = s then
        (∑ c : Fin (2 ^ wordBits), if s < c.val then cubeWeight ξ c else 0) * x s else 0) +
      (if s < b.val then cubeWeight ξ b * x b else 0) := by
    rcases lt_trichotomy b.val s with h | h | h
    · simp [signExtensionTable, h, h.ne, not_lt_of_gt h]
    · simp [signExtensionTable, h]
    · simp [signExtensionTable, h, h.ne', not_lt_of_gt h]
  have range (f : ℕ → F128) : (∑ c : Fin (2 ^ wordBits), if s < c.val then f c else 0) =
      ∑ c ∈ (Finset.range 64).filter (s < ·), f c := by
    rw [Fin.sum_univ_eq_sum_range (fun c => if s < c then f c else 0), Finset.sum_filter]
    rfl
  rw [Finset.sum_congr rfl fun b _ => split b, Finset.sum_add_distrib,
    Finset.sum_eq_single (⟨s, hs⟩ : Fin (2 ^ wordBits)), ite_eq_left rfl, range,
    range fun c => cubeWeight ξ c * x c, Finset.sum_mul, add_comm]
  · simp only [mul_add, Finset.sum_add_distrib]
  · exact fun b _ hb => ite_eq_right fun h => hb (Fin.ext h)
  · simp

variable {O : OracleBundle} (view : BridgeView O)

namespace SignExtBlock

variable (block : SignExtBlock O)

/-- **The registered claim of a sign extension** at the draws `c`: value zero, at the record
tensor of $\tau$ and the sign-extension table at $\xi$.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:246-267` (`sign_extension`) -/
def registered (c : block.Draws) : RegisteredClaim :=
  signExtensionRegistered block.signBit (block.tau c) (block.xi c)

/-- **The block's records are the records that the bridge places at the endpoint's slots**, on
the committed data `d`, for the registration slot `k` and the number `count` of live records of
the block's opcode: the live records fit the block's $2^m$ slots; every padding record is
sign-extended (Rust pads with the dummy record, whose destination is zero or all ones); and every
claim registered at `k` reads, on the endpoint's virtual source, the destination bits of the
live records, each at its own weight.

This is the tie between the block, whose records are abstract, and the view. It holds when the
block's records are the bridge's records at the placed slots and the endpoint at `k` is the
block's `RdOut` endpoint: `Integer.Bridge.MachineProofs.endpoint_iff` reindexes the slots by
class-local index from the pointer's one-hot digits and the selected positions.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles`,
`crates/binary-jolt-verifier/src/bitz/sparse.rs:839-841` -/
def ReadsView (k : Fin view.registration.endpointCount) (count : ℕ) (d : O.Data) : Prop :=
  count ≤ 2 ^ block.logCapacity ∧
    (∀ i, count ≤ i → ∀ b < 64, block.signBit < b →
      (block.records d i).rd.getLsbD b = (block.records d i).rd.getLsbD block.signBit) ∧
    ∀ R : RegisteredClaim,
      virtualClaim (endpointClaimWeight view k R)
          (view.virtualSource (view.registration.endpointSource k) d) =
        ∑ i ∈ Finset.range count, ∑ b : Fin (2 ^ wordBits),
          R.weight i b * boolField ((block.records d i).rd.getLsbD b)

variable {view block}

/-- **The registered claim of a sign extension, read on the virtual source, is the block's
claim**: when the block's records are the view's (`ReadsView`), the weighted sum of the
destination bits at the registered weight is
$\sum_i \mathrm{eq}(\tau, i) \sum_{b > s} \mathrm{eq}(\xi, b)\,(\mathrm{rd}_b(i) +
\mathrm{rd}_s(i))$; the padding records add nothing, being sign-extended. -/
theorem virtualClaim_registered {k : Fin view.registration.endpointCount} {count : ℕ}
    {d : O.Data} (h : block.ReadsView view k count d) (c : block.Draws) :
    virtualClaim (endpointClaimWeight view k (block.registered c))
        (view.virtualSource (view.registration.endpointSource k) d) = block.claim d c := by
  rw [h.2.2, claim, signExtensionClaim, Fin.sum_univ_eq_sum_range
    (fun i => cubeWeight (block.tau c) i * ∑ b ∈ (Finset.range 64).filter (block.signBit < ·),
      cubeWeight (block.xi c) b * (boolField ((block.records d i).rd.getLsbD b) +
        boolField ((block.records d i).rd.getLsbD block.signBit))),
    ← Finset.sum_range_add_sum_Ico _ h.1]
  rw [Finset.sum_eq_zero (s := Finset.Ico _ _) fun i hi => ?_, add_zero]
  · refine Finset.sum_congr rfl fun i hi => ?_
    have hi : i < 2 ^ block.logCapacity := (Finset.mem_range.mp hi).trans_le h.1
    simp only [registered, signExtensionRegistered, recordTensorWeight, ite_eq_left hi, mul_assoc,
      ← Finset.mul_sum]
    exact congrArg (cubeWeight (block.tau c) i * ·)
      (sum_signExtensionTable_mul block.signBit_lt (block.xi c)
        fun b => boolField ((block.records d i).rd.getLsbD b))
  · refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun b hb => ?_)
    obtain ⟨hb, hsb⟩ := Finset.mem_filter.mp hb
    rw [h.2.1 i (Finset.mem_Ico.mp hi).1 b (Finset.mem_range.mp hb) hsb,
      CharTwo.add_self_eq_zero, mul_zero]

end SignExtBlock

/-- **The sign-extension step's claim is its registered claim**: on committed data `d` on which
the block's records are the view's (`SignExtBlock.ReadsView`), the claims of the step
`signExtStep`, an empty group and the zero claim on `RdOut`, hold exactly when its one
registered claim `SignExtBlock.registered` holds at slot `k`, with nothing left beside it. This
is `StepClaimsAgree` for one sign-extension step at `d`.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:246-267` (`sign_extension`),
`crates/binary-jolt-verifier/src/bitz/sparse.rs:839-841` -/
theorem signExtStep_claimsAgree {X : Type} (block : SignExtBlock O)
    {k : Fin view.registration.endpointCount} {count : ℕ} {d : O.Data}
    (h : block.ReadsView view k count d) (x : X) (c : block.Draws) (o : Unit) :
    ((signExtStep (X := X) block).group.Post o d ∧ (signExtStep (X := X) block).Unhosted x c d) ↔
      ClaimsHoldAt view (fun _ : Fin 1 => block.registered c) (fun _ => k) d ∧ True := by
  have read := SignExtBlock.virtualClaim_registered h c
  refine ⟨fun hc => ⟨fun _ => ?_, trivial⟩, fun hc => ⟨trivial, ?_⟩⟩
  · exact (read.trans hc.2).symm
  · exact read.symm.trans (hc.1 0).symm
