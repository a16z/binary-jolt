import BinaryJoltQed.Machine.Run.Statements
import BinaryJoltQed.Machine.Run.Proofs.Sound

/-!
# The Sail lift of configured soundness under the base lines

`Machine.Run.configured_sail_extract_sound` lifts a configured proof to an admissible Sail run
for the configurations with the Zicclsm lines. This file proves the same lift for the
configurations with the base lines (`Configuration.BaseLines`: no Zicclsm and no aperture, masks
0, 1, 4 and 5), with no straddle record. Mask 1 is RV64IM. The extracted states form a run by
`extract_trace_baseLines`; the protected code stays in memory along it (`extract_keeps`), and the
generic lift `lift_trace` turns that run into Sail steps.

## Main statements

* `configured_sail_extract_sound_baseLines`: the Sail lift for the base lines.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Machine.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Constraints.Run (ConfiguredRoutes ProtectionPremises SoundPremises extract
  windowOf)
open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- **The Sail lift of configured soundness under the base lines.** For every configuration with
the base lines (`Configuration.BaseLines`, which include RV64I and RV64IM), under the configured
premises of soundness and of protection with no straddle record, for every Sail state `s₀` that
represents the extracted initial state, there are a first halt `n` of the extracted trace and
Sail states `s 0 = s₀` to `s n` that form an admissible Sail run (`AdmissibleSailRun`): each step
retires successfully, fetches a listed non-halting instruction whose access stays inside the
window and keeps the protected words, and the last state is at the declared final PC `pub.final`
with the public outputs. Each `s m` represents extracted state `m`, and the extracted states
before `n` do not halt. This is the conclusion of `ConfiguredSailExtractSound` with the base lines
in place of the Zicclsm lines; an M instruction is covered through its integer record
(`Configured.cycle_sound_rv64im`). -/
theorem configured_sail_extract_sound_baseLines {F : Type} [Field F] [CharP F 2] [DecidableEq F]
    {cfg : Configuration} (lines : cfg.BaseLines) {logT : ℕ} {widths : ChunkWidths}
    {bits : Fin (2 ^ logT) → Fin 256 → F}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {lowestAddress : Word}
    {routes : ConfiguredRoutes cfg} {panic : Bool} {prog : Program}
    (haligned : lowestAddress.toNat % 8 = 0)
    (hfits : lowestAddress.toNat + 8 * 2 ^ logKRam widths ≤ 2 ^ 64)
    {ws : List (ℕ × ℕ)} {image : ℕ → Option (BitVec 8)} {s₀ : SailState}
    (sound : SoundPremises cfg widths bits [] pub lowestAddress routes panic prog)
    (protect : ProtectionPremises cfg widths bits [] pub lowestAddress prog ws) :
    let w := windowOf cfg _ lowestAddress haligned hfits
    let σ := extract cfg widths bits [] pub
    Represents prog image w (σ 0) s₀ →
      ∃ (n : ℕ) (hn : n ≤ 2 ^ logT) (s : Fin (n + 1) → SailState), s 0 = s₀ ∧
        AdmissibleSailRun prog image w pub panic (ProtectedWord ws) n s ∧
        (∀ m : Fin (n + 1),
          Represents prog image w (σ (Fin.castLE (Nat.succ_le_succ hn) m)) (s m)) ∧
        ∀ m : Fin (n + 1), m.val < n →
          ¬ Halted prog (σ (Fin.castLE (Nat.succ_le_succ hn) m)) := by
  intro w σ rep
  obtain ⟨trace, last⟩ := extract_trace_baseLines (w := w) lines sound
  exact lift_trace trace (Nat.two_pow_pos _) last (covers_code (w := w) protect.rows protect.code)
    (extract_keeps trace sound protect.keep) rep

end BinaryJoltQed.Machine.Run
