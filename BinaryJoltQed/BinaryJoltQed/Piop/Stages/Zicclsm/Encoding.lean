import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted

/-!
# The mask-2 encoding of the statement's rows

The admitted program (`Verifier.TrustedProgram`) records that its packed rows are encoded under
mask 0 (`TrustedProgram.encoded`). The mask-2 tables read the same rows almost the same way: the
variants, shift, key, branch and store digits, the access test and the target test agree for
every variant, and the access digit agrees for every variant but the three destination-zero loads
`LOAD2_X0`, `LOAD4_X0` and `LOAD8_X0`. Mask 0 gives those three lines no access kind; mask 2 gives
them their own kinds, because a discarded misaligned load still reads two words.

So the mask-2 encoding of the public rows does not follow from the statement alone. The smallest
counterexample is a program whose one valid row is `ld x0, 0(x1)`, lowered to `LOAD8_X0`: it is
encoded under mask 0, with no access-kind bit set, and mask 2 requires the bit of `LOAD8_X0`.
What does follow is that, given the mask-0 encoding, the mask-2 encoding holds exactly when no
valid row selects one of the three (`rowsEncoded_zicclsm_iff`).

## Main definitions

* `WideZeroLoad`, `NoWideZeroLoads`: the three variants, and the rows that avoid them.

## Main results

* `rowsEncoded_zicclsm_iff`: under the mask-0 encoding, the mask-2 encoding holds iff no valid
  row selects a wide destination-zero load.
* `statementPublicRows_encoded_iff`: the same for the public rows of a statement.
* `ZicclsmAdmitted.noWideZeroLoads`: an admitted instance has no such row.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Protocol
open BinaryJoltQed.Bytecode (Configuration Variant)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Verifier (PublicIo Statement)

/-- **A destination-zero load of two, four or eight bytes.** Rust's mask-2 lines give it the
access kind of its width, and the mask-0 lines give it none.
`crates/binary-jolt-arith/src/configuration.rs::Configuration::access_kinds` -/
def WideZeroLoad (v : Variant) : Prop := v = .LOAD2_X0 ∨ v = .LOAD4_X0 ∨ v = .LOAD8_X0

/-- **No valid row selects a wide destination-zero load.** -/
def NoWideZeroLoads {a b : ℕ} (pub : PublicRows a b) : Prop :=
  ∀ k q, pub.valid k = true → pub.variant k q = true →
    ∀ v, Configured.variantAt .rv64i q.val = some v → ¬WideZeroLoad v

/-- Masks 0 and 2 have the same variants. -/
theorem variantAt_zicclsm (q : ℕ) :
    Configured.variantAt zicclsmConfiguration q = Configured.variantAt .rv64i q := by
  rw [Configured.variantAt, Configured.variantAt,
    Configuration.variants_congr (c := zicclsmConfiguration) (d := .rv64i) rfl]

/-- Masks 0 and 2 read the same shift, key, branch and store digits, access test and target test
off every variant. -/
theorem lineReads_zicclsm (v : Variant) :
    Configured.shiftDigit zicclsmConfiguration v = Configured.shiftDigit .rv64i v ∧
      Configured.keyDigit zicclsmConfiguration v = Configured.keyDigit .rv64i v ∧
      Configured.isBranch zicclsmConfiguration v = Configured.isBranch .rv64i v ∧
      Configured.isStore zicclsmConfiguration v = Configured.isStore .rv64i v ∧
      Configured.hasAccess zicclsmConfiguration v = Configured.hasAccess .rv64i v ∧
      Configured.readsTarget zicclsmConfiguration v = Configured.readsTarget .rv64i v := by
  cases v <;> exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- Masks 0 and 2 read the same access digit off every variant but the wide destination-zero
loads. -/
theorem accessDigit_zicclsm {v : Variant} (hv : ¬WideZeroLoad v) :
    Configured.accessDigit zicclsmConfiguration v = Configured.accessDigit .rv64i v := by
  cases v <;>
    first
      | exact absurd (Or.inl rfl) hv
      | exact absurd (Or.inr (Or.inl rfl)) hv
      | exact absurd (Or.inr (Or.inr rfl)) hv
      | rfl

/-- A wide destination-zero load has no access digit under mask 0 and one under mask 2. -/
theorem accessDigit_wideZeroLoad {v : Variant} (hv : WideZeroLoad v) :
    Configured.accessDigit .rv64i v = none ∧
      ∃ s : Fin (2 ^ 4), Configured.accessDigit zicclsmConfiguration v = some s.val := by
  rcases hv with rfl | rfl | rfl
  · exact ⟨rfl, ⟨11, by decide⟩, rfl⟩
  · exact ⟨rfl, ⟨12, by decide⟩, rfl⟩
  · exact ⟨rfl, ⟨13, by decide⟩, rfl⟩

variable {a b : ℕ} {lowestAddress : BitVec 64} {pub : PublicRows a b}

/-- **Under the mask-0 encoding, the mask-2 encoding holds exactly when no valid row selects a
wide destination-zero load.** -/
theorem rowsEncoded_zicclsm_iff (h : Configured.RowsEncoded .rv64i lowestAddress pub) :
    Configured.RowsEncoded zicclsmConfiguration lowestAddress pub ↔ NoWideZeroLoads pub := by
  constructor
  · intro hz k q hk hq v hv hw
    obtain ⟨q₀, v₀, hv₀, hvar, -, hacc, -⟩ := h.kinds k hk
    obtain ⟨q₁, v₁, hv₁, hvar₁, -, hacc₁, -⟩ := hz.kinds k hk
    have e₀ : q = q₀ := of_decide_eq_true ((hvar q).symm.trans hq)
    have e₁ : q = q₁ := of_decide_eq_true ((hvar₁ q).symm.trans hq)
    subst e₀ e₁
    rw [variantAt_zicclsm, hv] at hv₁
    rw [hv] at hv₀
    cases Option.some.inj hv₀
    cases Option.some.inj hv₁
    obtain ⟨hnone, s, hs⟩ := accessDigit_wideZeroLoad hw
    have h₀ := hacc s
    have h₁ := hacc₁ s
    rw [hnone] at h₀
    rw [hs] at h₁
    simp only [reduceCtorEq, decide_false, decide_true] at h₀ h₁
    exact Bool.false_ne_true (h₀.symm.trans h₁)
  · intro hno
    refine ⟨h.invalid, fun k hk => ?_, h.registers, fun k q hk hq => ?_, h.window⟩
    · obtain ⟨q, v, hv, hvar, hsh, hacc, hkey, hbr, hst, hin, hout⟩ := h.kinds k hk
      have hw := hno k q hk ((hvar q).trans (decide_eq_true rfl)) v hv
      obtain ⟨esh, ekey, ebr, est, eacc, -⟩ := lineReads_zicclsm v
      refine ⟨q, v, (variantAt_zicclsm _).trans hv, hvar, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
      · simpa only [esh] using hsh
      · simpa only [accessDigit_zicclsm hw] using hacc
      · simpa only [ekey] using hkey
      · rw [ebr]; exact hbr
      · rw [est]; exact hst
      · rw [eacc]; exact hin
      · rw [eacc]; exact hout
    · have ht : (Configured.variantAt zicclsmConfiguration q.val).any
          (Configured.readsTarget zicclsmConfiguration) =
          (Configured.variantAt .rv64i q.val).any (Configured.readsTarget .rv64i) := by
        rw [variantAt_zicclsm]
        congr 1
        funext v
        exact (lineReads_zicclsm v).2.2.2.2.2
      rw [ht]
      exact h.target k q hk hq

/-- **The public rows of a statement are encoded under mask 2 exactly when no valid row selects a
wide destination-zero load**: the statement's program is encoded under mask 0
(`TrustedProgram.encoded`), and the public rows read its rows. -/
theorem statementPublicRows_encoded_iff (statement : Statement) (io : PublicIo)
    (finalPc : UInt64) (a : ℕ) :
    Configured.RowsEncoded zicclsmConfiguration statement.program.lowestAddress.toBitVec
        (statementPublicRows statement io finalPc a statement.program.logKBytecode) ↔
      NoWideZeroLoads (statementPublicRows statement io finalPc a statement.program.logKBytecode) :=
  have h := statement.program.encoded
  rowsEncoded_zicclsm_iff ⟨h.invalid, h.kinds, h.registers, h.target, h.window⟩

/-- **An admitted Zicclsm instance has no wide destination-zero load**: its rows are encoded
under mask 2 and are the statement's, which are encoded under mask 0. -/
theorem ZicclsmAdmitted.noWideZeroLoads (adm : ZicclsmAdmitted) : NoWideZeroLoads adm.pub := by
  have key : ∀ b' (e : b' = adm.statement.program.logKBytecode)
      (pub : PublicRows adm.layout.logKRam b'),
      pub = statementPublicRows adm.statement adm.io adm.header.finalPc _ b' →
      Configured.RowsEncoded zicclsmConfiguration adm.lowestAddress.toBitVec pub →
      NoWideZeroLoads pub := by
    rintro _ rfl pub rfl hz
    exact (statementPublicRows_encoded_iff _ _ _ _).mp hz
  exact key _ adm.logKBytecode_eq adm.pub adm.pub_eq adm.encoded

end BinaryJoltQed.Piop.Stages
