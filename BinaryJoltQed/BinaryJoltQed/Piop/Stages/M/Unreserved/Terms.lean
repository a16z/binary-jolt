import BinaryJoltQed.Piop.Stages.M.Unreserved.Sides
import BinaryJoltQed.Piop.Stages.M.Unreserved.Tail

/-!
# The terms of the configured `memory.bytecode` that no stage of the tail leaves

The configured `memory.bytecode` checks one claim for each native term and each added term
(`ConfiguredInputHolds`). On the configured rows of a native configuration the native terms read
the rows `native.pub` in place of the admitted RV64I rows. This file reads each native term
outside the read and value groups, at the input `M.unreservedBytecodeInputOf x y z` that the tail
builds, as a fact about `router.cycles`, about the witness or about the configured program, as
`bytecodeTerms_iff` does on the admitted rows:

* the nine fetched terms (`Imm`, `FallThroughPC`, `PCPlusImm`, `PC`, `Variant`, `ShiftKind`,
  `AccessKind`, `KeyKind`, `Branch`): the true value `∑_k ρ_t(k) ∑_j eq(r₃, j) BcRa[k, j]` is the
  opening of the same name at `(x, r₃)` with the row and cycle sums swapped;
* the next term: the true value `∑_j next(r₃, j) PC(p, j)` is `NextPC(p, r₃)` plus the final-PC
  term `(∏_i r₃ᵢ) lift(final, p)`, which the claimed value cancels for every witness;
* the entry term: the true value is `PC(p, 0)`, so the term is `EntryPc` read at `p`;
* the membership term: the true value is the configured lane sum of the final row, one exactly
  when the final row is valid.

The first three hold for any row table `pub` (`BytecodeView.nativeRow_router`,
`BytecodeView.nativeRow_next`, `BytecodeView.nativeRow_entry`): the row table enters only through
the row functions, and the admitted forms of `Router/BytecodeSeam.lean` are their instances at
the admitted rows.

## Main definitions

* `BytecodeView.rowOpenings`: the openings that `router.cycles` sends, read on a row table.
* `M.ConfiguredFinalRowValid`: the final row of the configured rows is valid.

## Main statements

* `BytecodeView.nativeRow_router`, `BytecodeView.nativeRow_next`,
  `BytecodeView.nativeRow_entry`: the true values of the fetched, next and entry terms.
* `BytecodeView.trueValue_kappa`: the true membership term is the validity of the final row.
* `M.unreservedBytecodeTerms_iff`: the native terms of the tail hold iff the fetched claims are
  the openings, `EntryPc` holds at `p` and the final row is valid, on the configured rows.

## References

* `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:49-74`
  (`BytecodeReadAddress::new`): the entry claim `lift(entry, p)` (line 66) and the final-PC term
  (lines 68-69).
* `crates/binary-jolt-verifier/src/claims/bytecode_read.rs:513-526` (`membership`): the
  membership term sums the configured variant lanes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

namespace BytecodeView

variable {L : StageLayout} (pub : PublicRows L.logKRam L.logKBytecode)

/-- **The openings that `router.cycles` sends, read on the row table `pub`**: `routerOpenings`
with `pub` in place of the admitted RV64I rows, for the field table `w`.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::sent` (line 127) -/
def rowOpenings (w : Fin (2 ^ L.logT) → Fin 256 → F128) (x : Fin 17 → F128)
    (r₃ : Fin L.logT → F128) : Values :=
  let word := fun (T : Fin 64 → Fin (2 ^ L.logT) → F128) => twoPartValue (slice x 0 6) r₃ T
  { rs1 := word (Tables.rs1 L.widths w pub)
    rs2 := word (Tables.rs2 L.widths w pub)
    rdPre := word (Tables.rdPre L.widths w pub)
    imm := word (Tables.imm L.widths w pub)
    fallThroughPC := word (Tables.ft L.widths w pub)
    pcPlusImm := word (Tables.pcImm L.widths w pub)
    pc := word (Tables.pc L.widths w pub)
    nextPC := word (Tables.nextPC L.widths w pub)
    variantBits := twoPartValue (slice x 0 10) r₃ (Tables.variantBits L.widths w)
    variant := twoPartValue (slice x 10 6) r₃ (Tables.variant L.widths w pub)
    shiftKind := twoPartValue (slice x 12 3) r₃ (Tables.shiftKind L.widths w pub)
    pos0 := twoPartValue (slice x 6 3) r₃ (Tables.posTable w 0)
    pos1 := twoPartValue (slice x 9 3) r₃ (Tables.posTable w 1)
    ramRead := word (Tables.ramRead L.widths w pub)
    accessKind := twoPartValue (slice x 11 4) r₃ (Tables.accessKind L.widths w pub)
    keyKind := twoPartValue (slice x 14 3) r₃ (Tables.keyKind L.widths w pub)
    branch := mleAt r₃ (Tables.branch L.widths w pub)
    shouldBranch := mleAt r₃ (Tables.sbTable w) }

variable (x : Points L) (bits : L.BitTable)

/-- **The true value of each fetched term is the opening of the same name** at `(x, r₃)`, on any
row table `pub`: `∑_k ρ_t(k) ∑_j eq(r₃, j) BcRa[k, j]` with the two sums swapped.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressInputClaims` (lines
150-170, the fetched claims from `router.cycles`) -/
theorem nativeRow_router :
    let v := rowOpenings pub (bitsField bits) x.x x.r₃
    let R := readTable x bits .router
    ∑ k, nativeRow pub x .imm k * R k = v.imm ∧
      ∑ k, nativeRow pub x .fallThroughPC k * R k = v.fallThroughPC ∧
      ∑ k, nativeRow pub x .pcPlusImm k * R k = v.pcPlusImm ∧
      ∑ k, nativeRow pub x .pc k * R k = v.pc ∧
      ∑ k, nativeRow pub x .variant k * R k = v.variant ∧
      ∑ k, nativeRow pub x .shiftKind k * R k = v.shiftKind ∧
      ∑ k, nativeRow pub x .accessKind k * R k = v.accessKind ∧
      ∑ k, nativeRow pub x .keyKind k * R k = v.keyKind ∧
      ∑ k, nativeRow pub x .branch k * R k = v.branch :=
  let B := fun k j => Tables.bcRa L.widths (bitsField bits) k j
  let p := slice x.x 0 6
  ⟨sum_mle_mul_weighted p x.r₃ (fun k i => Tables.wordBit (pub.imm k) i) B,
    sum_mle_mul_weighted p x.r₃ (fun k i => Tables.wordBit (pub.ft k) i) B,
    sum_mle_mul_weighted p x.r₃ (fun k i => Tables.wordBit (pub.pcImm k) i) B,
    sum_mle_mul_weighted p x.r₃ (fun k i => Tables.wordBit (pub.pc k) i) B,
    sum_mle_mul_weighted (slice x.x 10 6) x.r₃ (fun k q => Tables.ofBool (pub.variant k q)) B,
    sum_mle_mul_weighted (slice x.x 12 3) x.r₃ (fun k q => Tables.ofBool (pub.shiftKind k q)) B,
    sum_mle_mul_weighted (slice x.x 11 4) x.r₃ (fun k q => Tables.ofBool (pub.accessKind k q))
      B,
    sum_mle_mul_weighted (slice x.x 14 3) x.r₃ (fun k q => Tables.ofBool (pub.keyKind k q)) B,
    sum_mul_weighted x.r₃ (fun k => Tables.ofBool (pub.branch k)) B⟩

/-- One successor step of the PC table: the PC at cycle `j + 1`, and past the last cycle zero,
is `NextPC` at `j` plus the final PC at the last cycle.
No Rust counterpart: one step of the PC table. -/
private theorem pc_succ_eq (p : Fin 6 → F128) (j : Fin (2 ^ L.logT)) :
    (∑ l : Fin (2 ^ L.logT), (if l.val = j.val + 1 then (1 : F128) else 0) *
      mleAt p (fun i => Tables.pc L.widths (bitsField bits) pub i l)) =
    mleAt p (fun i => Tables.nextPC L.widths (bitsField bits) pub i j) +
      if j.val + 1 = 2 ^ L.logT then lift pub.final p else 0 := by
  by_cases h : j.val + 1 < 2 ^ L.logT
  · rw [Finset.sum_eq_single ⟨j.val + 1, h⟩ (fun l _ hl => by
        rw [ite_eq_right fun e => hl (Fin.ext e), zero_mul])
      (fun h' => absurd (Finset.mem_univ _) h'),
      ite_eq_left rfl, one_mul, ite_eq_right (Nat.ne_of_lt h), add_zero]
    simp only [Tables.nextPC, dite_eq_left h]
  · rw [Finset.sum_eq_zero (fun l _ => by
        rw [ite_eq_right (by have := l.isLt; omega), zero_mul]),
      ite_eq_left (by have := j.isLt; omega)]
    simp only [Tables.nextPC, dite_eq_right h]
    exact (CharTwo.add_self_eq_zero _).symm

/-- **The true next term is `NextPC(p, r₃)` plus the final-PC term** `(∏_i r₃ᵢ) lift(final, p)`,
on any row table `pub` and for every witness: `∑_j next(r₃, j) PC(p, j)` misses the last cycle of
`NextPC`, whose value is the final PC and whose weight is `∏_i r₃ᵢ`.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressInputClaims` (lines
150-170, `next_pc`) -/
theorem nativeRow_next :
    ∑ k, nativeRow pub x .next k * readTable x bits .next k =
      (rowOpenings pub (bitsField bits) x.x x.r₃).nextPC +
        (∏ i, x.r₃ i) * lift pub.final (slice x.x 0 6) := by
  let p := slice x.x 0 6
  calc ∑ k, nativeRow pub x .next k * readTable x bits .next k
      = ∑ j, Protocol.next x.r₃ (Protocol.bits j) *
          mleAt p (fun i => Tables.pc L.widths (bitsField bits) pub i j) :=
        sum_mle_mul_fetch p (fun j => Protocol.next x.r₃ (Protocol.bits j))
          (fun k i => Tables.wordBit (pub.pc k) i)
          (fun k j => Tables.bcRa L.widths (bitsField bits) k j)
    _ = mleAt x.r₃ (fun j =>
          mleAt p (fun i => Tables.nextPC L.widths (bitsField bits) pub i j) +
            if j.val + 1 = 2 ^ L.logT then lift pub.final p else 0) := by
        rw [sum_next_mul]
        simp only [pc_succ_eq]
    _ = _ := by
        rw [← mleAt_last, show (rowOpenings pub (bitsField bits) x.x x.r₃).nextPC =
          mleAt x.r₃ fun j => mleAt p fun i => Tables.nextPC L.widths (bitsField bits) pub i j
          from (mleAt_mleAt_eq_twoPartValue _ _ _).symm]
        exact (Finset.sum_congr rfl fun _ _ => mul_add _ _ _).trans Finset.sum_add_distrib

/-- **The true entry term is `PC(p, 0)`** on any row table `pub`, the PC fetched at cycle zero
read at `p`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:66` (the claim
`lift(entry, p)`) -/
theorem nativeRow_entry :
    ∑ k, nativeRow pub x .entry k * readTable x bits .entry k =
      mleAt (slice x.x 0 6) fun i =>
        Tables.pc L.widths (bitsField bits) pub i ⟨0, Nat.two_pow_pos _⟩ :=
  (sum_mle_mul_weighted (slice x.x 0 6) (fun _ => 0) (fun k i => Tables.wordBit (pub.pc k) i)
    (fun k j => Tables.bcRa L.widths (bitsField bits) k j)).trans
    ((mleAt_mleAt_eq_twoPartValue _ _ _).symm.trans (mleAt_zero _))

variable (V : BytecodeView)

/-- **The configured lane sum of a row is its validity**: the configured variant lanes of a
packed row sum to one at a valid row and to zero at an invalid one, since the configured rows
are encoded (`Configured.sheetReading_valid`).
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:513-526` (`membership`, the sum of the
variant lanes) -/
theorem laneSum_eq_ofBool (k : Fin (2 ^ V.layout.logKBytecode)) :
    V.laneSum k = Tables.ofBool (V.pub.valid k) := by
  refine Eq.trans ?_ (Configured.sheetReading_valid (R := F128) _ _ _ V.encoded k)
  unfold laneSum SheetReading.Configured.valid
  exact Finset.sum_congr rfl fun q _ => (Configured.sheetRow_lane _ _ _ k q.val _).symm

/-- **The true membership term is the validity of the final row**, and zero when the final PC
has no row.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:500-532` (`membership` and
`final_pc_membership`) -/
theorem trueValue_kappa {A : Type} [Fintype A]
    (addedRow : A → Fin (2 ^ V.layout.logKBytecode) → F128) (x : Points V.layout)
    (bits : V.layout.BitTable) :
    V.trueValue addedRow x bits (.inl .kappa) =
      match V.pub.finalRow with
      | some f => Tables.ofBool (V.pub.valid f)
      | none => 0 := by
  unfold trueValue row table nativeRow eqFinal
  dsimp only [group, Sum.elim_inl, BytecodeTerm.group]
  cases V.pub.finalRow with
  | none => simp only [zero_mul, Finset.sum_const_zero]
  | some f =>
    dsimp only
    rw [Finset.sum_eq_single f
        (fun k _ hk => by rw [eq_bits, ite_eq_right (Ne.symm hk), zero_mul])
      (fun h => absurd (Finset.mem_univ _) h), eq_bits, ite_eq_left rfl, one_mul]
    exact V.laneSum_eq_ofBool f

end BytecodeView

namespace M

variable {admitted : Admitted} (native : NativeConfiguration admitted)

/-- **The final row of the configured rows is valid**: the final PC indexes a row `f` of
`native.pub`, and `f` selects one configured variant. The membership claim of the configured
`memory.bytecode` checks it.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:513-526` (`membership`) -/
def ConfiguredFinalRowValid : Prop :=
  ∃ f, native.pub.finalRow = some f ∧ native.pub.valid f = true

/-- **The claimed halt implies that the final configured row is valid**: `ConfiguredFinalRowHalts`
names the final row and asks that it be valid.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` (lines
325-349) -/
theorem configuredFinalRowValid_of_halts (halts : ConfiguredFinalRowHalts native) :
    ConfiguredFinalRowValid native :=
  let ⟨_, f, final, valid, _⟩ := halts
  ⟨f, final, valid⟩

variable {O : OracleBundle} {view : TableView admitted O} {shape : CycleBatchShape admitted}

/-- **The native terms of the configured `memory.bytecode` that no stage of the tail leaves**, in
the form of `M.UnreservedTailHolds.bytecode` at outputs `y`, `z` of the memory stages: every
native term outside the read and value groups holds iff the ten fetched claims of
`router.cycles` are its openings on the configured rows, the first cycle fetches the configured
entry PC at `p` (`M.UnreservedEntryAt`), and the final configured row is valid. This is
`bytecodeTerms_iff` with `native.pub` in place of the admitted rows.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:192-203` -/
theorem unreservedBytecodeTerms_iff (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (bits : BitTable admitted) :
    (∀ t : BytecodeTerm, t.group ≠ some .read → t.group ≠ some .value →
        configuredClaimedValue native (unreservedBytecodeInputOf x y z) (.inl t) =
          configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y z)
            bits (.inl t)) ↔
      FetchedAgree x.fetched (BytecodeView.rowOpenings (L := admitted.layout) native.pub
          (fieldTable bits) x.x x.r₃) ∧
        UnreservedEntryAt native x.x bits ∧ ConfiguredFinalRowValid native := by
  let b := (bytecodeInputOf x y z).points
  obtain ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇, h₈, h₉⟩ := BytecodeView.nativeRow_router native.pub b bits
  have hn := BytecodeView.nativeRow_next native.pub b bits
  have he := BytecodeView.nativeRow_entry native.pub b bits
  have hk := native.view.trueValue_kappa (rv64imAdvice native) b bits
  have kappa : (1 : F128) = native.view.trueValue (rv64imAdvice native) b bits (.inl .kappa) ↔
      ConfiguredFinalRowValid native := by
    rw [hk]
    unfold ConfiguredFinalRowValid
    cases native.pub.finalRow with
    | none => simp only [one_ne_zero, reduceCtorEq, false_and, exists_false]
    | some f =>
      simp only [Option.some.injEq, exists_eq_left']
      cases native.pub.valid f <;> simp [Tables.ofBool]
  refine ⟨fun h => ⟨⟨(h .imm nofun nofun).trans h₁, (h .fallThroughPC nofun nofun).trans h₂,
      (h .pcPlusImm nofun nofun).trans h₃, (h .pc nofun nofun).trans h₄,
      add_right_cancel ((h .next nofun nofun).trans hn), (h .variant nofun nofun).trans h₅,
      (h .shiftKind nofun nofun).trans h₆, (h .accessKind nofun nofun).trans h₇,
      (h .keyKind nofun nofun).trans h₈, (h .branch nofun nofun).trans h₉⟩,
      (h .entry nofun nofun).trans he, kappa.mp (h .kappa nofun nofun)⟩,
    fun ⟨f, e, v⟩ t hr hv => ?_⟩
  cases t
  case imm => exact f.imm.trans h₁.symm
  case fallThroughPC => exact f.fallThroughPC.trans h₂.symm
  case pcPlusImm => exact f.pcPlusImm.trans h₃.symm
  case pc => exact f.pc.trans h₄.symm
  case variant => exact f.variant.trans h₅.symm
  case shiftKind => exact f.shiftKind.trans h₆.symm
  case accessKind => exact f.accessKind.trans h₇.symm
  case keyKind => exact f.keyKind.trans h₈.symm
  case branch => exact f.branch.trans h₉.symm
  case next => exact (congrArg (· + _) f.nextPC).trans hn.symm
  case entry => exact e.trans he.symm
  case kappa => exact kappa.mpr v
  all_goals first | exact absurd rfl hr | exact absurd rfl hv

end M

end BinaryJoltQed.Piop.Stages
