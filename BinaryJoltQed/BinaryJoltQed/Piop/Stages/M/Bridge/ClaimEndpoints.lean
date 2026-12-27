import BinaryJoltQed.Piop.Stages.M.Bridge.HostedSeam

/-!
# Registered endpoint claims from the front and the hosted `spartan.outer`

Rust registers the front's normalized native leaves first, then the sparse members' endpoints
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:351-358`), and reads the weight
of each from the claim it registers
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:93-101`).
The front builds each weight from the points it drew; the endpoint compiler builds the sparse
weights from the hosted members' points (`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-857`,
`register`, which calls `member.points(point)` before it registers each endpoint). So the claims
that registration reads, weights included, are functions of the transcript.

This module states, in that model, which claims registration tests: endpoint claims at chosen
registration slots, each true at its own weight (`ClaimsHoldAt`), and the registered claims of
the front followed by the sparse ones (`appendClaims`), which are true exactly when both groups
are (`claimsTrue_appendClaims`). `SparseClaimsAgree` is the form of the endpoint compiler's
contract in which the sparse weights follow the hosted output. Over an arbitrary map it is false
(a claim with weight zero and value one is never true); `M/Bridge/SparseClaims.lean` proves it
for the compiler's map from one fact per step (`M.sparseClaimsAgree_of_steps`).

## Main definitions

* `endpointClaimWeight`: the weight on the record slots of a claim registered at a slot.
* `ClaimsHoldAt`: endpoint claims at chosen slots are true at their own weights.
* `appendClaims`: the front's claims, then the sparse ones, in registration order.
* `SparseClaimsAgree`, `SparseClaimsAgreeAt`: the hosted claims that registration tests are
  the sparse claims, at every data and at one data.

## Main statements

* `RegisterView.ofBridge_claimsTrue_iff`: the registered claims are true exactly when each is
  true at its own weight.
* `claimsTrue_appendClaims`: the registered claims are true exactly when the front's and the
  sparse ones are.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Integer.Bridge (BridgeView virtualClaim wordBits)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} (view : BridgeView O)

/-- **The weight of a claim registered at slot `i`**, on the record slots: at a slot of the
endpoint's opcode it is the claim's weight at the slot's index within the opcode, and zero
elsewhere (`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles`). -/
def endpointClaimWeight (i : Fin view.registration.endpointCount) (claim : RegisteredClaim) :
    Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128 :=
  fun slot bit => match view.registration.placement.recordAt slot with
    | some (opcode, localIndex) =>
      if opcode = (view.registration.endpoint i).opcode then claim.weight localIndex bit else 0
    | none => 0

/-- **The registered claims are true exactly when each is true at its own weight** on the
virtual source of its endpoint. -/
theorem RegisterView.ofBridge_claimsTrue_iff
    (claims : Fin view.registration.endpointCount → RegisteredClaim) (d : O.Data) :
    (RegisterView.ofBridge view).ClaimsTrue claims d ↔
      ∀ i, (claims i).value = virtualClaim (endpointClaimWeight view i (claims i))
        (view.virtualSource (view.registration.endpointSource i) d) :=
  Iff.rfl

/-- **Endpoint claims at chosen registration slots are true**: the claim `claims j`, registered
at slot `index j`, is true at its own weight on the virtual source of that slot's endpoint. -/
def ClaimsHoldAt {k : ℕ} (claims : Fin k → RegisteredClaim)
    (index : Fin k → Fin view.registration.endpointCount) (d : O.Data) : Prop :=
  ∀ j, (claims j).value = virtualClaim (endpointClaimWeight view (index j) (claims j))
    (view.virtualSource (view.registration.endpointSource (index j)) d)

variable {front sparse : ℕ} (split : front + sparse = view.registration.endpointCount)

/-- **The registered claims in Rust's order**: the front's claims `frontClaims`, then the sparse
claims `sparseClaims` (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:340-358`;
`crates/binary-jolt-verifier/src/bitz/leaves.rs:358-372`, `append_sparse`). -/
def appendClaims (frontClaims : Fin front → RegisteredClaim)
    (sparseClaims : Fin sparse → RegisteredClaim) :
    Fin view.registration.endpointCount → RegisteredClaim :=
  fun i => Fin.append frontClaims sparseClaims (Fin.cast split.symm i)

/-- **The registered claims are true exactly when the front's and the sparse ones are**, each
at its own weight and its registration slot. -/
theorem claimsTrue_appendClaims (frontClaims : Fin front → RegisteredClaim)
    (sparseClaims : Fin sparse → RegisteredClaim) (d : O.Data) :
    (RegisterView.ofBridge view).ClaimsTrue (appendClaims view split frontClaims sparseClaims) d ↔
      ClaimsHoldAt view frontClaims (frontIndex view split) d ∧
        ClaimsHoldAt view sparseClaims (sparseIndex view split) d := by
  rw [RegisterView.ofBridge_claimsTrue_iff]
  refine ⟨fun h => ⟨fun i => ?_, fun j => ?_⟩, fun ⟨hf, hs⟩ i => ?_⟩
  · have := h (frontIndex view split i)
    simp only [appendClaims, frontIndex, Fin.cast_cast, Fin.cast_eq_self,
      Fin.append_left] at this
    exact this
  · have := h (sparseIndex view split j)
    simp only [appendClaims, sparseIndex, Fin.cast_cast, Fin.cast_eq_self,
      Fin.append_right] at this
    exact this
  · obtain ⟨k, rfl⟩ : ∃ k, Fin.cast split k = i := ⟨Fin.cast split.symm i, Fin.ext rfl⟩
    induction k using Fin.addCases with
    | left i =>
      simp only [appendClaims, Fin.cast_cast, Fin.cast_eq_self, Fin.append_left]
      exact hf i
    | right j =>
      simp only [appendClaims, Fin.cast_cast, Fin.cast_eq_self, Fin.append_right]
      exact hs j

variable {X : Type} {n : ℕ} (steps : Fin n → DrawStep O X)
  (sparseOf : HostedOuterOutput view steps → Fin sparse → RegisteredClaim)
  (Left : HostedOuterOutput view steps → O.Data → Prop)

/-- **The sparse claims are the hosted claims that registration tests**: the output claims of
every hosted group and the unhosted claim of every step (the zero claim of each sign extension)
hold exactly when the sparse claims `sparseOf y`, with the weights the endpoint compiler builds
from the hosted output `y`, are true at their registration slots, and the claims `Left y` that
registration does not read hold. It replaces `SparseEndpointsAgree`, whose weights are fixed by
the view before any draw. It is false for most maps `sparseOf`; for the endpoint compiler's map
(`crates/binary-jolt-verifier/src/bitz/sparse.rs:830-857`, `register`),
`M.sparseClaimsAgree_of_steps` derives it from the compiler's contract for each step. -/
def SparseClaimsAgree : Prop :=
  ∀ y d, ((∀ i, (steps i).group.Post (y.2.2.get i) d) ∧
      ∀ i, (steps i).Unhosted y.2.1.1 (y.2.1.2 i) d) ↔
    ClaimsHoldAt view (sparseOf y) (sparseIndex view split) d ∧ Left y d

/-- **The sparse claims are the hosted claims that registration tests, at the data `d`**: the
form of `SparseClaimsAgree` at one committed data. The block facts that it rests on, such as the
blocks' records being the bridge's records (`M.SignExtBlock.ReadsView`), hold at the data in hand,
not at every data; `M.sparseClaimsAgreeAt_of_steps` derives it from each step's contract at
`d`. -/
def SparseClaimsAgreeAt (d : O.Data) : Prop :=
  ∀ y, ((∀ i, (steps i).group.Post (y.2.2.get i) d) ∧
      ∀ i, (steps i).Unhosted y.2.1.1 (y.2.1.2 i) d) ↔
    ClaimsHoldAt view (sparseOf y) (sparseIndex view split) d ∧ Left y d

/-- `SparseClaimsAgree` is its form at every data. -/
theorem sparseClaimsAgree_iff_forall_at :
    SparseClaimsAgree view split steps sparseOf Left ↔
      ∀ d, SparseClaimsAgreeAt view split steps sparseOf Left d :=
  forall_comm

end BinaryJoltQed.Piop.Stages.M
