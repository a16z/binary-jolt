import BinaryJoltQed.Piop.Stages.M.Bridge.SignExtClaims

/-!
# The registered claims of the comparison and decoder members

After the hosted `spartan.outer`, the endpoint compiler turns the endpoint values that a sparse
member reports into pending claims
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:187-243`, `register`;
`Integer.Records.registerComparison`, `Integer.Records.registerDecoder`). A claim
on a native source (a register word, a flag or a position digit) becomes a native endpoint
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:89-98`); a claim on the advice word
becomes an advice endpoint, which its own reduction checks
(`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:99-105`,
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:234-238`). Only the native
endpoints reach the registration slots that the bridge reads.

This file states the member steps' part of the contract `StepClaimsAgree`. For each member, the
group's output claim (the endpoint values are honest) holds exactly when the native claims hold
at their slots and the advice claims hold (`comparisonStep_claimsAgree`,
`decoderStep_claimsAgree`). Two facts carry it: registration at the record level accepts exactly
the honest endpoint values (`ComparisonBlock.RegistersHonestly`,
`DecoderBlock.RegistersHonestly`), and each native claim, read on the bridge's virtual source,
is the same weighted sum of live record bits that the record level reads (`linear_holds_iff`,
from `EndpointReadsLive`).

## Main definitions

* `M.nativeClaim`: the registered claim of a pending claim on a native source.
* `M.RegisteredClaim.HoldsAt`: a registered claim is true at its slot.
* `M.NativeClaimsHold`, `M.OffSlotHold`: the native claims hold at their slots, and the others
  hold on the record oracle.
* `M.ComparisonBlock.pending`, `DecoderBlock.pending`: the pending claims of a member.

## Main statements

* `M.linear_holds_iff`: a native pending claim holds on the record oracle exactly when its
  registered claim holds at a slot that reads the same records.
* `M.forall_pending_iff`: the pending claims hold exactly when the native ones hold at their
  slots and the others hold.
* `M.comparisonStep_claimsAgree`, `M.decoderStep_claimsAgree`: the member steps' claims are their
  registered claims beside the advice claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Integer.Bridge (BridgeView virtualClaim wordBits)
open Integer.Records (MRecord SparseColumn SparseOracle SparsePending comparisonOf
  decoderBitVariables registerComparison registerDecoder)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The registered claim of a pending claim on a native source**: a linear claim on a register
word, a flag or a position digit is registered with its weight and value; a claim on the advice
word and the auxiliary opening are not native endpoints.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:89-105` (`word`) -/
def nativeClaim : SparsePending → Option RegisteredClaim
  | .linear _ (.word .advice) _ _ _ => none
  | .linear _ _ _ weight value => some ⟨weight, value⟩
  | .auxiliary .. => none

variable {O : OracleBundle} (view : BridgeView O)

/-- **A registered claim is true at slot `k`**: its value is its weighted sum on the virtual source
of the endpoint at `k` (one entry of `ClaimsHoldAt`). -/
def RegisteredClaim.HoldsAt (R : RegisteredClaim) (k : Fin view.registration.endpointCount)
    (d : O.Data) : Prop :=
  R.value = virtualClaim (endpointClaimWeight view k R)
    (view.virtualSource (view.registration.endpointSource k) d)

/-- **The native claims of a pending list hold at their slots**: entry `j`, when native, is true at
the slot `slot j`. -/
def NativeClaimsHold (pending : List SparsePending)
    (slot : Fin pending.length → Fin view.registration.endpointCount) (d : O.Data) : Prop :=
  ∀ j R, nativeClaim (pending.get j) = some R → R.HoldsAt view (slot j) d

/-- **The claims of a pending list that are not native hold** on the record oracle: the advice
claims, which the advice reduction checks. -/
def OffSlotHold (pending : List SparsePending) (oracle : SparseOracle) : Prop :=
  ∀ j, nativeClaim (pending.get j) = none → (pending.get j).Holds oracle

variable {view}

/-- **A native pending claim reads the same records as its slot**: if the claim at slot `k` reads
the first `n` records `live i` through `bitOf` (`EndpointReadsLive`) and the record oracle's bits
of the claim's column are those bits on the first `n` records, then the pending claim holds on the
oracle exactly when its registered claim holds at `k`. -/
theorem linear_holds_iff {op : Integer.Records.MOpcode} {column : SparseColumn} {n : ℕ}
    {weight : ℕ → Fin 64 → F128} {value : F128} {oracle : SparseOracle}
    {k : Fin view.registration.endpointCount} {bitOf : MRecord → Fin (2 ^ wordBits) → F128}
    {live : ℕ → MRecord} {d : O.Data} (reads : EndpointReadsLive view k bitOf live n d)
    (agree : ∀ i < n, ∀ b, oracle.bit op i b column = bitOf (live i) b) :
    (SparsePending.linear op column n weight value).Holds oracle ↔
      (⟨weight, value⟩ : RegisteredClaim).HoldsAt view k d := by
  unfold SparsePending.Holds RegisteredClaim.HoldsAt
  rw [reads]
  refine Eq.congr_right (Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun b _ => ?_)
  rw [agree i (Finset.mem_range.mp hi) b]

/-- **The pending claims hold exactly when the native ones hold at their slots and the others
hold**, given that each native entry holds on the oracle exactly when its registered claim holds
at its slot (`reads`, an instance of `linear_holds_iff`). -/
theorem forall_pending_iff {pending : List SparsePending} {oracle : SparseOracle}
    {slot : Fin pending.length → Fin view.registration.endpointCount} {d : O.Data}
    (reads : ∀ j R, nativeClaim (pending.get j) = some R →
      ((pending.get j).Holds oracle ↔ R.HoldsAt view (slot j) d)) :
    (∀ p ∈ pending, p.Holds oracle) ↔
      NativeClaimsHold view pending slot d ∧ OffSlotHold pending oracle := by
  have get : (∀ p ∈ pending, p.Holds oracle) ↔ ∀ j, (pending.get j).Holds oracle :=
    ⟨fun h j => h _ (List.get_mem pending j), fun h p hp => by
      obtain ⟨j, rfl⟩ := List.mem_iff_get.mp hp
      exact h j⟩
  rw [get]
  refine ⟨fun h => ⟨fun j R hR => (reads j R hR).mp (h j), fun j _ => h j⟩, fun h j => ?_⟩
  cases hn : nativeClaim (pending.get j) with
  | none => exact h.2 j hn
  | some R => exact (reads j R hn).mpr (h.1 j R hn)

namespace ComparisonBlock

variable (block : ComparisonBlock O)

/-- **The pending claims of a comparison** from its output `o`: the two keys at the bit point, the
right key at the position point, the two flags, the divisor sign for a signed target, and the two
position digits, each a claim on the live records after the dummy suffix is removed.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:199-223` -/
def pending (o : block.Output) : List SparsePending :=
  registerComparison block.opcode block.live (comparisonOf block.opcode) o.point o.endpoints

/-- **Registration of the comparison accepts exactly the honest endpoint values** on the record
oracle `oracle`: at every output, the pending claims hold on `oracle` exactly when the endpoint
values are the block's source values at the member point. At the record level this is
`Integer.Records.SparseProof.comparison_report`, for an oracle that reads the block's records
(`BlockRead`); that lemma is private to its module and its module lies outside the stage layer,
so here it is a premise. `crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:187-223` -/
def RegistersHonestly (oracle : SparseOracle) (d : O.Data) : Prop :=
  ∀ o : block.Output,
    (∀ p ∈ block.pending o, p.Holds oracle) ↔ o.endpoints = block.honestEndpoints d o.point

end ComparisonBlock

/-- **The comparison step's claims are its registered claims beside the advice claims**: on data
`d` at which registration accepts exactly the honest endpoint values (`honest`) and each native
claim reads the oracle's records at its slot `slot o j` (`reads`), the step's output claim holds
exactly when the native claims hold at their slots and the advice claims hold on the oracle.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:199-223` -/
theorem comparisonStep_claimsAgree {X : Type} (block : ComparisonBlock O)
    {oracle : SparseOracle} {d : O.Data} (honest : block.RegistersHonestly oracle d)
    (slot : ∀ o : block.Output, Fin (block.pending o).length → Fin view.registration.endpointCount)
    (reads : ∀ o j R, nativeClaim ((block.pending o).get j) = some R →
      (((block.pending o).get j).Holds oracle ↔ R.HoldsAt view (slot o j) d))
    (x : X) (c : block.Draws) (o : block.Output) :
    ((comparisonStep (X := X) block).group.Post o d ∧
        (comparisonStep (X := X) block).Unhosted x c d) ↔
      NativeClaimsHold view (block.pending o) (slot o) d ∧ OffSlotHold (block.pending o) oracle :=
  (and_iff_left trivial).trans ((honest o).symm.trans (forall_pending_iff (reads o)))

/-- **The pending claims of a decoder** from its output `y`: the advice bits at the bit point,
masked to the live records, then the two position digits.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
def _root_.BinaryJoltQed.Piop.Stages.DecoderBlock.pending (B : DecoderBlock O)
    (y : DecoderOutput B) : List SparsePending :=
  registerDecoder (logCapacity := B.logCapacity) (bitVariables := decoderBitVariables B.op) B.op
    B.live y.point y.values

/-- **Registration of the decoder accepts exactly the honest endpoint values** on the record oracle
`oracle`: at every output, the pending claims hold on `oracle` exactly when the endpoint values are
the member's values at its point (`EndpointsHold`). At the record level this is
`Integer.Records.SparseProof.decoder_report`, for an oracle that reads the block's records; as for
the comparison it is a premise here.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
def _root_.BinaryJoltQed.Piop.Stages.DecoderBlock.RegistersHonestly (B : DecoderBlock O)
    (oracle : SparseOracle) (d : O.Data) : Prop :=
  ∀ y : DecoderOutput B, (∀ p ∈ B.pending y, p.Holds oracle) ↔ B.EndpointsHold y d

/-- **The decoder step's claims are its registered claims beside the advice claim**: on data `d`
at which registration accepts exactly the honest endpoint values (`honest`) and each native
claim, a position digit, reads the oracle's records at its slot (`reads`), the step's output
claim holds exactly when the native claims hold at their slots and the masked advice claim holds.
`crates/binary-jolt-verifier/src/bitz/sparse/endpoints.rs:224-240` -/
theorem decoderStep_claimsAgree {X : Type} (B : DecoderBlock O) (proj : X → DecoderInput)
    {oracle : SparseOracle} {d : O.Data} (honest : B.RegistersHonestly oracle d)
    (slot : ∀ y : DecoderOutput B, Fin (B.pending y).length → Fin view.registration.endpointCount)
    (reads : ∀ y j R, nativeClaim ((B.pending y).get j) = some R →
      (((B.pending y).get j).Holds oracle ↔ R.HoldsAt view (slot y j) d))
    (x : X) (c : Fin 2 → F128) (y : DecoderOutput B) :
    ((decoderStep B proj).group.Post y d ∧ (decoderStep B proj).Unhosted x c d) ↔
      NativeClaimsHold view (B.pending y) (slot y) d ∧ OffSlotHold (B.pending y) oracle :=
  (and_iff_left trivial).trans ((honest y).symm.trans (forall_pending_iff (reads y)))

end BinaryJoltQed.Piop.Stages.M
