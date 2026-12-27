import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
import BinaryJoltQed.Piop.Stages.M.Bridge.SignExtClaims

/-!
# Registered claims read the bridge's live records

A claim registered at an endpoint slot is a weighted sum over the global record slots of the
pointer table, read on the endpoint's virtual source
(`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles`). With one-hot pointers
and selected positions, the tile bijection reindexes that sum by class-local index, onto the live
records that the arithmetic witness reads at each record's own pointer
(`MachineProofs.endpoint_iff`). This file states that reindexing as an equation for every
registered claim (`endpointReadsLive_of_witness`), and derives from it the premise
`M.SignExtBlock.ReadsView` of the sign-extension step's agreement
(`M.signExtStep_claimsAgree`) when the block's records are the witness's live records
(`signExtReadsView_of_witness`).

## Main statements

* `MachineProofs.endpointReadsLive_of_witness`: a claim registered at a slot reads the witness's
  live records of the endpoint's opcode.
* `MachineProofs.signExtReadsView_of_witness`: a sign-extension block whose records are the
  witness's records reads the view at its `RdOut` slot.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.MachineProofs

open Interactive Verifier.Transcript Records Protocol Protocol.Tables
open Stages.M (EndpointReadsLive RegisteredClaim SignExtBlock endpointClaimWeight)

variable {O : OracleBundle} {view : BridgeView O} {data : O.Data}

/-- **A claim registered at slot `k` reads the witness's live records**: with one-hot pointers
(`hot`) and selected positions (`positions`), and a native source at `k` (`allowed`), every
claim registered at `k`, read on the endpoint's virtual source, is its weighted sum of the source
bits of the first `counts op` live records `witness.live data op` of the endpoint's opcode `op`.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::Omega::on_tiles`,
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource` -/
theorem endpointReadsLive_of_witness (witness : ArithmeticWitness view)
    (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    (k : Fin view.registration.endpointCount)
    (allowed : native (view.registration.endpoint k).source) :
    EndpointReadsLive view k (fun r b => sourceBit r (view.registration.endpoint k).source b)
      (witness.live data (view.registration.endpoint k).opcode)
      (witness.layout.counts (view.registration.endpoint k).opcode) data := by
  intro R
  let e : PrimitiveEndpoint := ⟨(view.registration.endpoint k).opcode,
    (view.registration.endpoint k).source, R.weight,
    virtualClaim (endpointClaimWeight view k R)
      (view.virtualSource (view.registration.endpointSource k) data)⟩
  refine (endpoint_iff witness hot positions e allowed).mp ?_
  show virtualClaim (endpointClaimWeight view k R)
      (view.virtualSource (view.registration.endpointSource k) data) =
    ∑ slot, ∑ bit, (match view.registration.placement.recordAt slot with
      | some (op, i) => if op = (view.registration.endpoint k).opcode then R.weight i bit else 0
      | none => 0) * view.recordBit (view.registration.endpoint k).source data slot bit
  unfold virtualClaim BridgeView.virtualSource
  rw [view.registration.endpoint_eq]
  rfl

/-- **A sign-extension block whose records are the witness's reads the view** at the slot `k` of
its `RdOut` endpoint: with one-hot pointers and selected positions, when the endpoint at `k` is on
`RdOut` for the block's opcode, the block's records are the witness's live records padded with
the dummy (`records_eq`), and their count fits the block's $2^m$ slots (`fits`; Rust rejects a
block whose live count exceeds its capacity,
`crates/binary-jolt-verifier/src/bitz/sparse.rs:307-315`), the premise `ReadsView` of
`M.signExtStep_claimsAgree` holds at that count. -/
theorem signExtReadsView_of_witness (block : SignExtBlock O) (witness : ArithmeticWitness view)
    (hot : view.pointer.OneHot view.live data)
    (positions : PositionSelected (fieldTable (view.trace data)))
    {k : Fin view.registration.endpointCount}
    (opcode_eq : (view.registration.endpoint k).opcode = block.opcode)
    (source_eq : (view.registration.endpoint k).source = .rdOut)
    (records_eq : ∀ i, block.records data i =
      recordAt witness.layout.counts (witness.live data) block.opcode i)
    (fits : witness.layout.counts block.opcode ≤ 2 ^ block.logCapacity) :
    block.ReadsView view k (witness.layout.counts block.opcode) data := by
  have reads := endpointReadsLive_of_witness witness hot positions k (by rw [source_eq]; trivial)
  rw [opcode_eq, source_eq] at reads
  exact block.readsView_of_live records_eq fits reads

end BinaryJoltQed.Piop.Integer.Bridge.MachineProofs
