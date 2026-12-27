import BinaryJoltQed.Constraints.Run.Proofs.Fetch
import BinaryJoltQed.Constraints.Run.Proofs.ZeroRegister
import BinaryJoltQed.Run.Complete.History
import BinaryJoltQed.Run.Sound.Cycle

/-!
# The registers of an extracted cycle

The register file of the extracted state before cycle $j$ of an epoch-1 trace is the register
history of the committed table, and the base words of cycle $j$ read it. The proof needs only the
fetched rows and the lane relation under the Zicclsm lines, not the crossing checks: a cycle's
records change RAM words, never a register.

* **Selectors.** Each cycle fetches a row whose register fields are the one-hot register
  selectors of the cycle, so the table's register reads are reads of the register history
  (`registerReads_of_fetch`).
* **`x0`.** A write to `x0` on a non-store row is zero, so the history of `x0` stays zero
  (`regAt_zero_of_lanes`).
* **History.** By induction on the cycle, register `r` of the extracted state is the history of
  `r` before the cycle (`extracted_read`).

## Main statements

* `laneBase_rs2Value_eq_read`: the `rs2` word of cycle $j$ is the register of the extracted state
  that the fetched row names in its `rs2` field.

## References

* `crates/binary-jolt-prover/src/plane/replay.rs:182-210` (`ReplayEffects::apply`): the native
  write of a cycle is the only register update.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (BytecodeRow Configuration stores)
open BinaryJoltQed.Protocol (boolTable laneParts wordOf)
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool)
open BinaryJoltQed.Run.Sound (pcAt nextPc_eq ofNat_reg_eq_zero ofNat_reg_inj post_read regAt
  regAt_succ regAt_zero regVal_eq_regAt setWidth_ofNat_reg wordOf_add wordOf_zero)
open BinaryJoltQed.Rv64i hiding ofBool

variable {logT : ℕ} {B : Fin (2 ^ logT) → Fin 256 → Bool} {widths : ChunkWidths}
  {pub : PublicRows (logKRam widths) (logKBytecode widths)} {rows : List CrossingRow}
  {cfg : Configuration} {low : Word}

/-- The selection of each cycle's fetched row: the bytecode chunks of cycle `j` select a row `k`
whose stored fields are a configured lowering (the first part of `replayFetch`). -/
abbrev FetchesRows (cfg : Configuration) (low : Word) (widths : ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → Bool)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) : Prop :=
  ∀ j, ∃ k i row, Protocol.Layout.bytecodeIndex widths (B j) = k.val ∧
    Configured.lower cfg low (pub.pc k) i = some row ∧ StoresRow cfg pub k row

/-- **The register reads of each cycle are reads of the register history**: the fetched row's
register fields are one-hot selectors of one register each. -/
theorem registerReads_of_fetch (hot : Machine.Run.Hot widths B)
    (fetched : FetchesRows cfg low widths B pub) :
    Protocol.RegisterReads widths (boolTable B) pub := by
  rw [Protocol.registerReads_iff_oneHot]
  intro j
  obtain ⟨k, _, row, addr, _, stored⟩ := fetched j
  obtain ⟨_, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun c hc => hot j c (by simp [constraintChunks, hc]))
  have read (f : Fin (2 ^ logKBytecode widths) → ZMod 2) :
      Protocol.Tables.fetch widths (boolTable B) f j = f k :=
    (fetch f).trans (congrArg f (Fin.ext addr))
  refine ⟨⟨_, stored.rs1_lt⟩, ⟨_, stored.rs2_lt⟩, ⟨_, stored.rd_lt⟩, ?_, ?_, ?_⟩ <;> intro u
  · rw [Protocol.Tables.rs1Ra, read, stored.rs1]
    simp [Fin.ext_iff, ofBool]
  · rw [Protocol.Tables.rs2Ra, read, stored.rs2]
    simp [Fin.ext_iff, ofBool]
  · rw [Protocol.Tables.rdWa, read, stored.rd]
    simp [Fin.ext_iff, ofBool]

/-- **The history of `x0` stays zero** under the Zicclsm lines: each write to `x0` is gated off
by a store or has a zero write word, which the lane relation forces. -/
theorem regAt_zero_of_lanes (lines : cfg.ZicclsmLines) (hot : Machine.Run.Hot widths B)
    (fetched : FetchesRows cfg low widths B pub)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg low j))
    (b : Fin 64) (n : ℕ) (hn : n ≤ 2 ^ logT) :
    regAt widths (boolTable B) pub 0 b n = 0 := by
  induction n with
  | zero => exact regAt_zero ..
  | succ n ih =>
    have lt : n < 2 ^ logT := hn
    let j : Fin (2 ^ logT) := ⟨n, lt⟩
    obtain ⟨k, i, row, addr, lower, stored⟩ := fetched j
    obtain ⟨_, read⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
      (fun c hc => hot j c (by simp [constraintChunks, hc]))
    have fetch (f : Fin (2 ^ logKBytecode widths) → ZMod 2) :
        Protocol.Tables.fetch widths (boolTable B) f j = f k :=
      (read f).trans (congrArg f (Fin.ext addr))
    have rd (u : Fin 32) : Protocol.Tables.rdWa widths (boolTable B) pub u j =
        if u.val = row.rd.toNat then 1 else 0 := by
      rw [Protocol.Tables.rdWa, fetch, stored.rd]
      simp [ofBool]
    rw [regAt_succ _ _ _ _ _ _ lt, rd]
    by_cases dest : (0 : Fin 32).val = row.rd.toNat
    · rw [ite_eq_left dest, one_mul]
      cases store : stores row with
      | true =>
        have gate : Protocol.Tables.store widths (boolTable B) pub j = 1 := by
          rw [Protocol.Tables.store, fetch, stored.store, store_digit, store]
          rfl
        rw [gate, CharTwo.add_self_eq_zero, zero_mul, add_zero, ih lt.le]
      | false =>
        have lane := (Lane.holds_witness_iff _).mp (lanes j)
        rw [laneRow_of_storesRow _ _ _ _ _ _ _ _ _ lower stored fetch] at lane
        have value : (laneBase rows B widths pub j).rdWriteValue = 0 :=
          rdWriteValue_eq_zero_of_lowered lines lower (Protocol.laneParts_pos_lt B widths j) lane
            ((Run.regOf_eq stored.rd_lt 0).mp dest).symm store
        have bits := congrArg (fun x : Word => x.getLsbD b) value
        change (wordOf (fun t => Protocol.Tables.rdPre widths (boolTable B) pub t j +
          (1 + Protocol.Tables.store widths (boolTable B) pub j) *
            Protocol.Tables.incTable (boolTable B) t j)).getLsbD b = (0 : Word).getLsbD b at bits
        have pre : Protocol.Tables.rdPre widths (boolTable B) pub b j =
            regAt widths (boolTable B) pub 0 b n := by
          simp only [Protocol.Tables.rdPre, rd, ← dest, ← Fin.ext_iff]
          simp [regVal_eq_regAt, j]
        rw [Run.Sound.getLsbD_wordOf, pre] at bits
        exact (by decide : ∀ x : ZMod 2, decide (x = 1) = false → x = 0) _
          (bits.trans (by simp [BitVec.getLsbD]))
    · rw [ite_eq_right dest, zero_mul, zero_mul, add_zero, ih lt.le]

/-- **Register `r` of the extracted state is its history**: before cycle `n`, a nonzero register
`r` of the extracted state holds the history of `r` in the committed table. The records of a
cycle change only RAM words. -/
theorem extracted_read (reads : Protocol.RegisterReads widths (boolTable B) pub)
    (zero : ∀ j i, Protocol.Tables.regVal widths (boolTable B) pub 0 i j = 0)
    (storeAt : ∀ j, Protocol.Tables.store widths (boolTable B) pub j =
      ofBool (stores (laneRow cfg B widths pub j)))
    (n : ℕ) (bound : n ≤ 2 ^ logT) :
    ∀ r : Fin 32, r ≠ 0 → (stateAt B widths pub rows cfg n).read (BitVec.ofNat 5 r.val) =
      wordOf (fun i => regAt widths (boolTable B) pub r i n) := by
  induction n with
  | zero =>
    intro r _
    simp only [regAt_zero, wordOf_zero, stateAt, State.read, Run.initialState, ite_self]
  | succ n ih =>
    have lt : n < 2 ^ logT := bound
    let j : Fin (2 ^ logT) := ⟨n, lt⟩
    let σ := stateAt B widths pub rows cfg n
    let row := laneRow cfg B widths pub j
    let parts := laneParts B widths j
    let base := Run.stateBase σ row parts (pcAt widths B pub (j.val + 1))
    have idx := Protocol.laneParts_ramIndex_lt B widths j
    have native : (stateAt B widths pub rows cfg (n + 1)).read =
        (Run.postTotal σ row base parts).read := by
      rw [stateAt, dite_eq_left lt]
      unfold base
      rw [← nextPc_eq]
      rfl
    obtain ⟨_, _, rd, h₁, h₂, h₃, _⟩ := reads j
    have dest : row.rd = BitVec.ofNat 8 rd.val :=
      (Protocol.laneRow_registers B widths pub j _ _ _ h₁ h₂ h₃).2.2
    have read (r : Fin 32) :
        σ.read (BitVec.ofNat 5 r.val) = wordOf fun i => regAt widths (boolTable B) pub r i n := by
      by_cases hr : r = 0
      · subst r
        have zero (i : Fin 64) : regAt widths (boolTable B) pub 0 i n = 0 :=
          (regVal_eq_regAt widths (boolTable B) pub 0 i j).symm.trans (zero j i)
        simp [zero, wordOf_zero]
      · exact ih lt.le r hr
    have postEq : Run.postTotal σ row base parts = post σ row base parts idx := by
      rw [Run.postTotal, dite_eq_left idx]
    rw [native]
    intro r hr
    have update (i : Fin 64) : regAt widths (boolTable B) pub r i (n + 1) =
        regAt widths (boolTable B) pub r i n +
          (if r = rd then 1 else 0) * (1 + ofBool (stores row)) *
            Protocol.Tables.incTable (boolTable B) i j := by
      rw [regAt_succ _ _ _ _ _ _ lt, h₃, storeAt j]
    rw [postEq, post_read, ite_eq_right (fun e => hr (ofNat_reg_eq_zero e)), dest,
      setWidth_ofNat_reg]
    simp only [update]
    by_cases e : r = rd
    · subst r
      rw [ite_eq_left rfl]
      change σ.read (row.rd.setWidth 5) ^^^ (if stores row then 0 else parts.inc) = _
      rw [dest, setWidth_ofNat_reg, read, wordOf_add]
      cases hs : stores row <;>
        simp [ofBool, CharTwo.add_self_eq_zero, wordOf_zero, Run.Sound.incWord (widths := widths),
          parts]
    · rw [ite_eq_right (fun eq => e (ofNat_reg_inj eq)), read]
      simp [e]

/-- **The `rs2` word of each cycle is the extracted register.** On a valid instance with one-hot
chunks and the lane relation at every cycle under the Zicclsm lines, the `rs2` word of the base
words of cycle `j` is the register of the extracted state before cycle `j` that the fetched row
names in its `rs2` field. A load or store reads its base register there. -/
theorem laneBase_rs2Value_eq_read {prog : Program} (lines : cfg.ZicclsmLines)
    (inst : ValidInstance cfg logT widths pub low prog) (hot : Machine.Run.Hot widths B)
    (lanes : ∀ j, Lane.Holds (laneWitness rows B widths pub cfg low j)) (j : Fin (2 ^ logT)) :
    (laneBase rows B widths pub j).rs2Value =
      (stateAt B widths pub rows cfg j.val).read ((laneRow cfg B widths pub j).rs2.setWidth 5) := by
  have fetch := replayFetch inst hot lanes
  have fetched : FetchesRows cfg low widths B pub := fun t => (fetch t).1
  have reads := registerReads_of_fetch hot fetched
  have zero (t : Fin (2 ^ logT)) (i : Fin 64) :
      Protocol.Tables.regVal widths (boolTable B) pub 0 i t = 0 := by
    rw [regVal_eq_regAt]
    exact regAt_zero_of_lanes lines hot fetched lanes i t.val t.isLt.le
  obtain ⟨r₁, r₂, rd, h₁, h₂, h₃, values⟩ := reads j
  have e₂ : (laneRow cfg B widths pub j).rs2 = BitVec.ofNat 8 r₂.val :=
    (Protocol.laneRow_registers B widths pub j r₁ r₂ rd h₁ h₂ h₃).2.1
  rw [e₂, setWidth_ofNat_reg]
  have read : (stateAt B widths pub rows cfg j.val).read (BitVec.ofNat 5 r₂.val) =
      wordOf (fun i => Protocol.Tables.regVal widths (boolTable B) pub r₂ i j) := by
    by_cases hr : r₂ = 0
    · subst hr
      simp only [zero j, wordOf_zero]
      exact read_zero _
    rw [extracted_read reads zero (fun t => (fetch t).2.choose_spec.2.2) j.val j.isLt.le r₂ hr]
    simp only [regVal_eq_regAt]
  rw [read]
  exact congrArg wordOf (funext fun i => (values i).2.1)

end BinaryJoltQed.Constraints.Run.Epoch1
