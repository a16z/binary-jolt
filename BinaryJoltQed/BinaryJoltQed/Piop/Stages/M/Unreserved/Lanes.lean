import BinaryJoltQed.Piop.Stages.M.Unreserved.Registers
import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Protocol.Constraints.Encoding

/-!
# Lane rows and routing identity of the RV64IM verifier with no M record

The input claims of the chain (`M.UnreservedChainPre`) say that the lane residual vanishes on the
routed witness of the verifier: the public routes `rv64imRouteTensors ctx` applied to the sources
`Tables.source`. The whole-run entries `Constraints.Run.ConstraintEquations` read the configured
routed witness `Constraints.Run.routedWitness`, whose Memory router reads the source words by
index and whose Variant router adds the straddle record counts. This file shows that the two
witnesses agree under RV64IM with no record, and derives the two lane entries:

* with no Zicclsm and no record, the configured routed witness on the configured lane routes
  without the load family is the routed witness of the verifier
  (`M.routedWitness_rv64im_nil`). The record counts vanish, and the Memory source index $s < 128$
  reads `RamReadValue` at bit $s \bmod 64$ when $\lfloor s/64 \rfloor = 0$ and `RdPreValue`
  otherwise, which is the selection $(1 + x) \cdot \mathrm{RamRead} + x \cdot \mathrm{RdPre}$ with
  $x$ bit 6 of $s$;
* RV64IM is mask 1, so the canonical lane tensor realizes the lane witness
  (`Constraints.Run.canonical_lane_routes_correct`) on one-hot chunks with a stored fetched row
  at every cycle (`M.unreservedPre_rowsStored`): this is the routing identity
  (`M.unreservedPre_routedWitnessIdentity`);
* with no record the crossing term is zero, so a vanishing residual is the lane relation at
  every cycle (`M.unreservedPre_laneRowsHold`).

## Main statements

* `M.routedWitness_rv64im_nil`: the configured routed witness with no record is the verifier's.
* `M.unreservedPre_routedWitnessIdentity`: the routing identity with no record.
* `M.unreservedPre_laneRowsHold`: the configured lane rows hold with no record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

namespace M

/-- With no record the configured RAM read is the native RAM read. -/
private theorem ramRead_nil {T : ℕ} (widths : Layout.ChunkWidths)
    (bits : Fin T → Fin 256 → F128)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)) (i : Fin 64)
    (j : Fin T) :
    Constraints.Run.ramRead widths bits [] pub i j = Tables.ramRead widths bits pub i j := by
  simp [Constraints.Run.ramRead, Constraints.Run.ramVal, Constraints.Run.recordIncrement,
    Rv64i.StraddleRecord.recordsAt, Tables.ramRead]

/-- The Memory source of index `s` with no Zicclsm and no record is the RV64I Memory source. -/
private theorem memorySource_nil {T : ℕ} (widths : Layout.ChunkWidths)
    (bits : Fin T → Fin 256 → F128)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
    (s : Fin (2 ^ 7)) (j : Fin T) :
    Constraints.Run.source widths bits [] pub false false .memory s j =
      Tables.source widths bits pub .memory s j := by
  have low : Tables.slice s.val 0 6 = ⟨s.val % 64, Nat.mod_lt _ (by norm_num)⟩ :=
    Fin.ext (by simp [Tables.slice])
  have high : (Tables.slice s.val 6 1).val = s.val / 64 := by
    simp only [Tables.slice]
    have := s.isLt
    omega
  simp only [Constraints.Run.source, Tables.source, ramRead_nil, low, high]
  rcases (by have := s.isLt; omega : s.val / 64 = 0 ∨ s.val / 64 = 1) with h | h <;>
    simp [h, Tables.ofBool, CharTwo.add_self_eq_zero]

/-- Without the load family the configured lane routes are the canonical route list. -/
private theorem laneRoute_nil_route (widths : Layout.ChunkWidths) (low : Rv64i.Word)
    (r : Tables.LaneRouter) (c : Fin 448)
    (s : Fin (2 ^ Constraints.Run.sourceBits rv64imConfiguration.zicclsm r))
    (h : Fin (2 ^ r.selectBits)) :
    (Constraints.Run.laneRoute rv64imConfiguration widths low false).route r c s h =
      (Routes.Configured.canonical rv64imConfiguration ⟨widths, low.toNat⟩ r).contains
        ⟨c.val, s.val, h.val⟩ := by
  simp [Constraints.Run.laneRoute]

/-- **With no Zicclsm and no record, the configured routed witness is the verifier's**: under
RV64IM, the configured routed witness on the configured lane routes without the load family
(`Constraints.Run.laneRoute`) is the routed witness `Tables.routedWitness` on the RV64IM lane route
tensor at the same widths and lowest address. Both route lists are the canonical list of RV64IM;
the record counts of the Variant router vanish, and the Memory source reads the same word.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` (lines 461-473),
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::source_words_for` -/
theorem routedWitness_rv64im_nil {T : ℕ} (widths : Layout.ChunkWidths)
    (bits : Fin T → Fin 256 → F128)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
    (low : Rv64i.Word) (c : Fin 448) (j : Fin T) :
    Constraints.Run.routedWitness widths bits [] pub
        (Constraints.Run.laneRoute rv64imConfiguration widths low false) c j =
      Tables.routedWitness widths bits pub (rv64imRouteTensors ⟨widths, low.toNat⟩) c j := by
  unfold Constraints.Run.routedWitness Tables.routedWitness
  refine congrArg₂ (· + ·) (Fintype.sum_congr _ _ fun r => ?_) rfl
  cases r <;> refine Fintype.sum_congr _ _ fun s => Fintype.sum_congr _ _ fun h => ?_ <;>
    rw [laneRoute_nil_route]
  · simp only [Constraints.Run.source, Constraints.Run.familyCount,
      Rv64i.StraddleRecord.recordsAt, List.filter_nil, List.length_nil, Nat.cast_zero,
      ite_self, add_zero]
    rfl
  · rfl
  · rw [show Constraints.Run.source widths bits [] pub rv64imConfiguration.zicclsm
        (Constraints.Run.laneRoute rv64imConfiguration widths low false).straddleLoad .memory s j =
        Tables.source widths bits pub .memory s j from memorySource_nil widths bits pub s j]
    rfl
  · rfl
  · rfl

variable {admitted : Admitted} {native : Memory.Bytecode.NativeConfiguration admitted}
  {O : OracleBundle} {bitsOf : O.Data → BitTable admitted} {ctx : Routes.Context} {d : O.Data}

/-- **The routing identity with no record**: under RV64IM, the configured routed witness of the
committed table with no record, on the configured lane routes without the load family, is the
configured lane witness. The admitted layout is admissible, the chunks are one-hot
(`unreservedPre_hot`) and every cycle fetches a stored row (`unreservedPre_rowsStored`), so the
canonical lane tensor of mask 1 realizes the lane witness
(`Constraints.Run.canonical_lane_routes_correct`); without Zicclsm the crossing term is zero and no
access crosses a word.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` (lines 461-473) -/
theorem unreservedPre_routedWitnessIdentity (codec : native.configuration = rv64imConfiguration)
    (pre : UnreservedChainPre admitted native bitsOf ctx d) :
    Constraints.Run.RoutedWitnessIdentity rv64imConfiguration admitted.widths
      (bitsField (bitsOf d)) [] native.pub admitted.lowestAddress.toBitVec
      (Constraints.Run.laneRoute rv64imConfiguration admitted.widths
        admitted.lowestAddress.toBitVec false) :=
  (Constraints.Run.canonical_lane_routes_correct rv64imConfiguration (by decide) admitted.widths
    native.pub admitted.lowestAddress.toBitVec admitted.admissible false).2 F128 _ (bitsOf d) []
    (unreservedPre_hot pre) (fun j => codec ▸ unreservedPre_rowsStored pre j)
    (fun _ j cross => absurd cross (by
      simp [Constraints.Run.crossingBit, Bytecode.BytecodeRow.crossesWord]
      split <;> simp [show rv64imConfiguration.zicclsm = false from rfl]))

/-- **The configured lane rows hold with no record**: under RV64IM, when the route context names
the admitted widths and lowest address, the configured lane witness satisfies the lane relation
at every cycle. The routing identity (`unreservedPre_routedWitnessIdentity`) with no crossing
term makes the routed witness the lane witness on every routed column; that routed witness is
the verifier's (`routedWitness_rv64im_nil`), whose lane residual vanishes by the input claims.
`crates/binary-jolt-verifier/src/stages/spartan/outer.rs::SpartanOuter` -/
theorem unreservedPre_laneRowsHold (codec : native.configuration = rv64imConfiguration)
    (ctxEq : ctx = ⟨admitted.widths, admitted.lowestAddress.toBitVec.toNat⟩)
    (pre : UnreservedChainPre admitted native bitsOf ctx d) :
    Constraints.Run.LaneRowsHold rv64imConfiguration admitted.widths (bitsField (bitsOf d)) []
      native.pub admitted.lowestAddress.toBitVec := by
  obtain ⟨B, embed, columns⟩ := Constraints.Run.routedWitnessMatches_of_identity F128 _ _ _ _ _
    _ _ (unreservedPre_routedWitnessIdentity codec pre)
    (straddleRecordsHold_nil rfl admitted.widths (bitsOf d) native.pub)
  have same : ∀ c t, Constraints.Run.routedWitness admitted.widths (bitsField (bitsOf d)) []
      native.pub (Constraints.Run.laneRoute rv64imConfiguration admitted.widths
        admitted.lowestAddress.toBitVec false) c t =
      Tables.routedWitness admitted.widths (bitsField (bitsOf d)) native.pub
        (rv64imRouteTensors ctx) c t := by
    subst ctxEq
    exact routedWitness_rv64im_nil _ _ _ _
  refine ⟨B, embed, fun j i => ?_⟩
  refine (laneResidual_eq_residual _ _ j (fun c hc => columns c hc j) i).symm.trans ?_
  exact (congrArg (fun Z => Tables.laneResidual Encoding.theta Z i j)
    (funext fun c => funext fun t => same c t)).trans (pre.residual i j)

end M

end BinaryJoltQed.Piop.Stages
