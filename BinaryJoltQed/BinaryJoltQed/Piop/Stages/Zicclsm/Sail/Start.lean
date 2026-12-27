import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.InstanceLink
import BinaryJoltQed.Constraints.Run.Proofs.Statements

/-!
# The program and start facts of a mask-2 instance

The Sail lift of a configured proof (`Machine.Run.ConfiguredSailExtractSound`) consumes two sets
of premises about the public instance besides the constraint entries: the soundness premises
(`Constraints.Run.SoundPremises`: admitted exponents, encoded rows, an aligned source program
without M instructions that lists every valid row) and the protection premises
(`Constraints.Run.ProtectionPremises`: the protected words cover every code byte, and every
listed instruction has its lowered row). It also needs a Sail start that represents the initial
machine state over the RAM window of the configuration. This file derives all of them for a
mask-2 admitted context that matches an epoch-1 instance (`ZicclsmAdmittedMatchesInstance`), as
`Stages/Sail/InstanceLink.lean` does for the plain RV64I context.

The RAM window of the context is the window of configuration `RV64I_Zicclsm` at the lowest
address (`ZicclsmAdmittedMatchesInstance.window`), which allows misaligned accesses; it is the
instance's window `Spec.ramWindow` (`ZicclsmAdmittedMatchesInstance.transport`).

## Main statements

* `ZicclsmAdmittedMatchesInstance.transport`: facts about the window and the public rows move
  between the context and the instance.
* `ZicclsmAdmittedMatchesInstance.sourceFacts`, `validInstance`: the program facts.
* `ZicclsmAdmittedMatchesInstance.soundPremises`, `protectionPremises`: the premises of the
  Sail lift, from the constraint entries and the protection entry.
* `ZicclsmAdmittedMatchesInstance.startFacts`: the Sail start and the protection of the code.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Bytecode (Configuration)
open BinaryJoltQed.Protocol (ProtectedWord)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Rv64i (CodeWord Program Represents StraddleRecord Window)
open BinaryJoltQed.Spec (ramImage ramWindow)
open BinaryJoltQed.Spec.Epoch1 (Instance Shape)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## Facts of a checked base -/

section Base

variable {cfg : Configuration} (base : Spec.BaseAdmitted cfg) {src : Program}

/-- The PCs of the public rows of a base do not wrap: the program's PC range is checked. -/
theorem BaseAdmitted.pcRangeFits : base.pub.PcRangeFits :=
  ⟨base.statement.program.pcRange.aligned, base.statement.program.pcRange.fits⟩

/-- **The source facts of a checked base**, at any name `cfg'` of its configuration: the source
listing is aligned, every listed instruction has its lowered row, and every valid row lowers a
listed instruction. The listing puts every instruction on the PC grid and the code bytes fix the
low bit of each PC-relative offset.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
theorem SourceProgram.facts (listed : Spec.SourceProgram cfg base src) {cfg' : Configuration}
    (h : cfg = cfg') :
    src.Aligned ∧ Constraints.Run.ProgramRows cfg' src base.lowestAddress.toBitVec base.pub ∧
      Constraints.Run.ListsProgram cfg' src base.lowestAddress.toBitVec base.pub := by
  subst h
  refine ⟨fun pc i hi => ?_, fun pc i hi => ?_, fun k hv => ?_⟩
  · obtain ⟨_, _, hk, _⟩ := listed.lowers pc i hi
    refine ⟨Run.rowIndex_aligned hk, ?_⟩
    obtain ⟨_, _, _, _, _, _, _, _, _, hd, _⟩ := listed.decodes pc i hi
    have he := Run.evenOffset_of_sourceDecodes hd
    cases i <;> first | trivial | exact (Bool.not_eq_true' _).mp he
  · obtain ⟨k, row, hk, lower, stored⟩ := listed.lowers pc i hi
    exact ⟨k, row, Run.pc_of_rowIndex (BaseAdmitted.pcRangeFits base) hk, lower, stored⟩
  · have hk := Run.rowIndex_pc (BaseAdmitted.pcRangeFits base) k
    obtain ⟨i, hi⟩ := Option.isSome_iff_exists.mp (listed.listed _ k hk hv)
    obtain ⟨j, row, hj, lower, stored⟩ := listed.lowers _ i hi
    obtain rfl := Option.some.inj (hj.symm.trans hk)
    exact ⟨i, row, hi, lower, stored⟩

/-- The memory check equates the program's lowest address with the memory layout's. -/
private theorem lowestAddress_of_memory
    (memory : Spec.checkMemoryBounds base.statement base.logKRam = .ok ()) :
    base.lowestAddress.toNat = base.statement.memoryLayout.lowestAddress := by
  unfold Spec.checkMemoryBounds at memory
  cases hc : base.statement.memoryLayout.canonical <;>
    simp only [hc, Except.mapError, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]
      at memory
  · cases memory
  split at memory
  · cases memory
  split at memory
  · cases memory
  exact not_not.mp (by assumption)

/-- **The protected words cover every byte of every valid row** of a checked base: the code
extent bounds every valid PC, and the memory check makes the program's lowest address the origin
at which the protected intervals are clipped.
`common/src/protected_words.rs::ProtectedWords::new` -/
theorem BaseAdmitted.codeProtected
    (memory : Spec.checkMemoryBounds base.statement base.logKRam = .ok ()) :
    Run.CodeProtected base.lowestAddress.toBitVec base.pub base.protectedWords := by
  intro k b word hv hb hw
  let program := base.statement.program
  have size : program.rows.flags.size = 2 ^ base.logKBytecode :=
    program.sized.2.2.2.2.2.2.2.2.2
  have he := validRow_lt_extent program.rows k.val (by rw [size]; exact k.isLt) hv
  have hfit := (BaseAdmitted.pcRangeFits base).fits
  have hpc : (base.pub.pc k).toNat = program.pcBase.toNat + 4 * k.val := by
    rw [PublicRows.pc, BitVec.toNat_add, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)]
    rfl
  refine codeByte_protectedWord _ _ _ _ base.protectedOf word
    ((base.pub.pc k).toNat + b) ?_ ?_ ?_
  · change program.pcBase.toNat ≤ _
    omega
  · change _ < program.pcBase.toNat + 4 * program.rows.extent
    omega
  · rw [← lowestAddress_of_memory base memory]
    exact hw

end Base

/-! ## Facts at a matching context -/

namespace ZicclsmAdmittedMatchesInstance

variable {s : Shape} {i : Instance s} {adm : ZicclsmAdmitted}
  (m : ZicclsmAdmittedMatchesInstance i adm)
include m

/-- The RAM words of a matching context end by $2^{64}$, as the base's do. -/
theorem ramFits : adm.lowestAddress.toNat + 8 * 2 ^ adm.layout.logKRam ≤ 2 ^ 64 := by
  rw [m.lowestAddress_eq, m.logKRam_eq]
  exact i.base.ramFits

omit m in
/-- **The RAM window of a matching context**: $2^{\log K_{ram}}$ words at the lowest address,
with misaligned accesses allowed, as configuration `RV64I_Zicclsm` has them. -/
abbrev window (m : ZicclsmAdmittedMatchesInstance i adm) : Window (2 ^ adm.layout.logKRam) :=
  Constraints.Run.windowOf zicclsmConfiguration _ adm.lowestAddress.toBitVec adm.ramAligned
    m.ramFits

/-- **Transport to the instance.** Any statement about the RAM window and the public rows holds
at a matching context exactly when it holds at the instance's window `Spec.ramWindow` and the
base's public rows. -/
theorem transport (P : (a b : ℕ) → Window (2 ^ a) → PublicRows a b → Prop) :
    P _ _ m.window adm.pub ↔ P _ _ (ramWindow s.configuration i.base) i.base.pub := by
  have hpub : HEq adm.pub i.base.pub :=
    (m.pub_transport fun _ _ pub => HEq pub i.base.pub).mpr HEq.rfl
  have key : ∀ a b, a = i.base.logKRam → b = i.base.logKBytecode →
      ∀ (w : Window (2 ^ a)) (pub : PublicRows a b),
      w.lowestAddress = i.base.lowestAddress.toBitVec → w.zicclsm = s.configuration.zicclsm →
      HEq pub i.base.pub →
        (P a b w pub ↔ P _ _ (ramWindow s.configuration i.base) i.base.pub) := by
    rintro _ _ rfl rfl ⟨lo, al, fi, z⟩ pub hw hz hp
    cases eq_of_heq hp
    dsimp only at hw hz
    subst hw hz
    exact Iff.rfl
  exact key _ _ m.logKRam_eq m.logKBytecode_eq _ _
    (show adm.lowestAddress.toBitVec = _ by rw [m.lowestAddress_eq])
    (show zicclsmConfiguration.zicclsm = _ by rw [m.configuration]) hpub

/-- **The source facts at a matching context.** The instance's source program is aligned, lists
no M instruction, lists every valid row of the admitted public rows, has the lowered row of every
listed instruction, and the protected words cover every byte of every valid row. -/
theorem sourceFacts :
    i.source.Aligned ∧ i.source.Admits false ∧
      Constraints.Run.ListsProgram zicclsmConfiguration i.source adm.lowestAddress.toBitVec
        adm.pub ∧
      Constraints.Run.ProgramRows zicclsmConfiguration i.source adm.lowestAddress.toBitVec
        adm.pub ∧
      Run.CodeProtected adm.lowestAddress.toBitVec adm.pub adm.protectedWords := by
  obtain ⟨aligned, rows, lists⟩ := SourceProgram.facts i.base i.sourceProgram m.configuration
  obtain ⟨-, -, -, hram, memory, -⟩ := admitBase_fields i.checked
  rw [← hram] at memory
  have code := BaseAdmitted.codeProtected i.base memory
  rw [m.lowestAddress_eq, m.protectedWords_eq]
  refine ⟨aligned, ?_, (m.pub_transport fun _ _ pub => Constraints.Run.ListsProgram _ _ _ pub).mpr
    lists, (m.pub_transport fun _ _ pub => Constraints.Run.ProgramRows _ _ _ pub).mpr rows,
    (m.pub_transport fun _ _ pub => Run.CodeProtected _ pub _).mpr code⟩
  exact rows.admitted

/-- **A matching context is a valid public instance** of configuration `RV64I_Zicclsm` over the
instance's source program: the exponents and widths the base admitted, the encoded rows, the PC
range, the window and the program facts of `sourceFacts`. -/
theorem validInstance :
    Constraints.Run.ValidInstance zicclsmConfiguration adm.layout.logT adm.widths adm.pub
      adm.lowestAddress.toBitVec i.source := by
  obtain ⟨aligned, -, lists, rows, -⟩ := m.sourceFacts
  have range := (m.pub_transport fun _ _ pub => pub.PcRangeFits).mpr
    (BaseAdmitted.pcRangeFits i.base)
  have layout := i.base.layout
  rw [(admitBase_fields i.checked).2.1, ← m.logT, ← m.widths] at layout
  exact ⟨layout.1, layout.2.1, adm.admissible, adm.encoded, range, adm.ramAligned, m.ramFits,
    aligned, lists, rows⟩

variable {bits : Fin (2 ^ adm.layout.logT) → Fin 256 → F128} {records : List StraddleRecord}

/-- **The soundness premises of the Sail lift** at a matching context: the valid instance
(`validInstance`) and the configured constraint entries at some terminal point and claimed row. -/
theorem soundPremises
    (equations : ∃ (r₆ : Fin adm.layout.logT → F128)
      (claimed : Fin Protocol.Layout.width → F128),
      Constraints.Run.ConstraintEquations zicclsmConfiguration adm.widths bits records adm.pub
        adm.lowestAddress.toBitVec (zicclsmRoutes adm) adm.statement.panic r₆ claimed) :
    Constraints.Run.SoundPremises zicclsmConfiguration adm.widths bits records adm.pub
      adm.lowestAddress.toBitVec (zicclsmRoutes adm) adm.statement.panic i.source :=
  Constraints.Run.soundPremises_of_validInstance F128 _ _ _ _ _ _ _ _ _ _ m.validInstance
    equations

/-- **The protection premises of the Sail lift** at a matching context: the protection entry with
the record updates, and the code facts of `sourceFacts`.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw` -/
theorem protectionPremises
    (keep : Constraints.Run.ProtectionHolds adm.widths bits records adm.pub adm.protectedWords) :
    Constraints.Run.ProtectionPremises zicclsmConfiguration adm.widths bits records adm.pub
      adm.lowestAddress.toBitVec i.source adm.protectedWords :=
  ⟨keep, m.sourceFacts.2.2.2.2, m.sourceFacts.2.2.2.1⟩

/-- **The Sail start at a matching context.** The Sail start `Spec.Epoch1.initial i.base`
represents the initial machine state of the admitted public rows over the context's window, and
every RAM word of that window that holds a byte of a listed instruction is protected.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish` -/
theorem startFacts :
    Represents i.source (ramImage i.base) m.window (Run.initialState adm.pub)
        (Spec.Epoch1.initial i.base) ∧
      ∀ k, CodeWord i.source m.window k → ProtectedWord adm.protectedWords k := by
  obtain ⟨-, -, -, hram, memory, -⟩ := admitBase_fields i.checked
  rw [← hram] at memory
  obtain ⟨rep, cover⟩ := startAndCodeOfBase i.base i.source i.sourceProgram memory
  rw [m.protectedWords_eq]
  exact (m.transport fun _ _ w pub =>
    Represents i.source (ramImage i.base) w (Run.initialState pub) (Spec.Epoch1.initial i.base) ∧
      ∀ k, CodeWord i.source w k → ProtectedWord i.base.protectedWords k).mpr ⟨rep, cover⟩

end ZicclsmAdmittedMatchesInstance

end BinaryJoltQed.Piop.Stages
