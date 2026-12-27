import BinaryJoltQed.Piop.Stages.M.Unreserved.Sail
import BinaryJoltQed.Constraints.Run.Defs.Equations
import BinaryJoltQed.Protocol.Constraints.Lemmas
import BinaryJoltQed.Run.Sound.Transfer

/-!
# Whole-run entries of the RV64IM verifier with no M record

The whole-run entries `Constraints.Run.ConstraintEquations` of a configured proof read the live
straddle records. A proof under RV64IM has none: RV64IM requires aligned accesses, so no access
crosses a word, and the placement reserves no straddle family. This file proves the entries that
the empty record list settles, from the input claims of the chain (`M.UnreservedChainPre`):

* every committed chunk is one-hot as a Boolean table (`M.unreservedPre_hot`);
* with no record and no Zicclsm, the straddle obligations hold (`M.straddleRecordsHold_nil`): the
  parity asks for an even number of records naming each cycle, and the crossing bit is clear;
* the RAM access entry holds on one-hot chunks for any record list (`M.ramAccess_of_hot`);
* with no record, the outputs entry is the output claim of `router.slots`
  (`M.unreservedPre_outputsAgree`).

## Why the configured extractor does not apply

The configured extractor of the machine (`Machine.Run.extract_trace`,
`Machine.Run.configured_sail_extract_sound`) takes `Configuration.ZicclsmLines`, which asks for
Zicclsm. RV64IM has no Zicclsm (`M.rv64imConfiguration_not_zicclsmLines`), so the entries proved
here do not reach a Sail run through that extractor. The replay that covers every configuration
without expansion rows, Zicclsm or not, lies under `Piop/Ports`, which the stage layer does not
import.

## Main statements

* `M.rv64imConfiguration_not_zicclsmLines`: RV64IM does not have the Zicclsm lines.
* `M.straddleRecordsHold_nil`, `M.ramAccess_of_hot`, `M.unreservedPre_outputsAgree`: three
  whole-run entries with no record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Rv64i (StraddleRecord)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open Interactive (OracleBundle)

namespace M

/-- **RV64IM does not have the Zicclsm lines**: its configuration has no Zicclsm, so the
configured extractor (`Machine.Run.extract_trace`), which takes `Configuration.ZicclsmLines`,
does not apply to it. M and Zicclsm are separate addon bits of a configuration.
`crates/binary-jolt-arith/src/configuration.rs:69-74` -/
theorem rv64imConfiguration_not_zicclsmLines : ¬ rv64imConfiguration.ZicclsmLines :=
  fun lines => absurd lines.1 (by decide)

/-- **With no record and no Zicclsm the straddle obligations hold**: no record names a cycle, and
without Zicclsm no row crosses a word (`Bytecode.BytecodeRow.crossesWord`), so the parity of the
empty count matches the clear crossing bit at every cycle.
`crates/binary-jolt-arith/src/decode.rs::CrossingControl` -/
theorem straddleRecordsHold_nil {cfg : Bytecode.Configuration} (aligned : cfg.zicclsm = false)
    {T : ℕ} (widths : Layout.ChunkWidths) (B : Fin T → Fin 256 → Bool)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)) :
    Constraints.Run.StraddleRecordsHold cfg widths (fun j c => (Tables.ofBool (B j c) : F128))
      [] pub := by
  refine ⟨fun _ h => absurd h List.not_mem_nil, B, fun _ _ => rfl, fun j => ⟨?_, ?_⟩⟩
  · unfold Bytecode.BytecodeRow.crossesWord
    split <;> simp [aligned, Rv64i.StraddleRecord.recordsAt]
  · intro _ h
    simp [Rv64i.StraddleRecord.recordsAt] at h

/-- **RAM access on one-hot chunks**: when the RAM chunks are one-hot at every cycle, they select
one word $k_j$, the read word is that word's history, and the next history adds the native store
increment at $k_j$ and the record update of every word. This holds for any record list.
`crates/binary-jolt-arith/src/layout.rs::ram_index` -/
theorem ramAccess_of_hot {T : ℕ} (widths : Layout.ChunkWidths) (B : Fin T → Fin 256 → Bool)
    (pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths))
    (hot : ∀ j, ∀ c ∈ Layout.constraintChunks widths, Tables.OneHot (B j) c.1 c.2)
    (records : List StraddleRecord) :
    Constraints.Run.RamAccess widths (fun j c => (Tables.ofBool (B j c) : F128)) records pub := by
  intro j
  obtain ⟨lt, selected⟩ := ramWordSelected_ramIndex (R := F128) widths B j
    (fun c hc => hot j c (by simp [Layout.constraintChunks, hc]))
  refine ⟨_, selected, fun i => ⟨?_, fun h k' => ?_⟩⟩
  · simp only [Constraints.Run.ramRead, selected, ite_mul, one_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  · unfold Constraints.Run.ramVal
    rw [Run.Sound.ramVal_eq_ramAt, Run.Sound.ramVal_eq_ramAt, Run.Sound.ramAt_succ (h := j.isLt)]
    have split := Run.Sound.sum_prefix_succ (T := T)
      (fun l => Constraints.Run.recordIncrement (R := F128) widths records k' i l) j.val
    simp only [Fin.lt_def] at split ⊢
    rw [split, dite_eq_left j.isLt]
    simp only [Fin.eta, selected k']
    split_ifs <;> ring

variable {admitted : Admitted} {native : Memory.Bytecode.NativeConfiguration admitted}
  {O : OracleBundle} {bitsOf : O.Data → BitTable admitted} {ctx : Routes.Context} {d : O.Data}

/-- **The input claims make every chunk one-hot as a Boolean table**: at every cycle each RAM and
bytecode chunk of the committed bits selects exactly one value, from the one-hot claim on the
mirrored chunks.
`crates/binary-jolt-arith/src/layout.rs::ram_index` -/
theorem unreservedPre_hot (pre : UnreservedChainPre admitted native bitsOf ctx d)
    (j : Fin (2 ^ admitted.logT)) :
    ∀ c ∈ Layout.constraintChunks admitted.widths, Tables.OneHot (bitsOf d j) c.1 c.2 := by
  refine Run.Sound.oneHot_of_chunksOneHot admitted.widths (bitsOf d) (fun c j => ?_) j
  obtain ⟨v, hv⟩ := pre.oneHot c j
  refine ⟨v, fun w => Run.Sound.bitHom_injective (F := F128) ?_⟩
  rw [← Tables.mirrorChunk_map, ← Tables.embed_eq_mapTable (bitsOf d)]
  exact (hv w).trans (Tables.map_indicator _ _).symm

/-- **With no record the outputs entry is the output claim**: the final RAM with record updates is
the native final RAM when no record is live, so the output claim of `router.slots` on the
configured rows gives `Constraints.Run.OutputsAgree`.
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::RamOutputCheck` -/
theorem unreservedPre_outputsAgree (pre : UnreservedChainPre admitted native bitsOf ctx d) :
    Constraints.Run.OutputsAgree admitted.widths (bitsField (bitsOf d)) [] native.pub := by
  intro k i
  have none : Constraints.Run.ramFinal admitted.widths (bitsField (bitsOf d)) [] native.pub k i =
      Tables.ramFinal admitted.widths (bitsField (bitsOf d)) native.pub k i := by
    simp [Constraints.Run.ramFinal, Constraints.Run.recordIncrement,
      Rv64i.StraddleRecord.recordsAt]
  rw [none]
  exact pre.slots.outputsAgree k i

end M

end BinaryJoltQed.Piop.Stages
