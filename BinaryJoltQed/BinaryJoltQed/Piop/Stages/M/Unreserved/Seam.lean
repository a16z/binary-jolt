import BinaryJoltQed.Piop.Stages.M.Unreserved.Terms

/-!
# The seam from `router.cycles` to the tail when RV64IM reserves no M record

The output claims of `router.cycles` with no M record, with `EntryPc` and the outputs read at the
slot point and the claimed halt, are exactly the claims before the tail (`M.UnreservedTailHolds`)
at the tail input built from the cells of `router.cycles`. Most of the seam is the plain RV64I
one on the configured rows: the sent cells are the openings of the same name. The piece with no
counterpart on plain RV64I is the `Advice` term of the configured `memory.bytecode`, whose claim
is zero: it holds exactly when the `ADVICE` side output claim of `router.cycles` holds, that is,
when the extension of the `ADVICE` lane vanishes at the cycle point `r₃`. With no M record
`router.cycles` sends no `Advice(r₃)` cell
(`crates/binary-jolt-verifier/src/proof/router_cycle.rs:107-110`), so the side family
`M.unreservedAdviceSide` charges the claim to `router.cycles`, where `r₃` is drawn.

## Main definitions

* `M.unreservedSentValues`: the cells that `router.cycles` sends, as the value record of RV64I.

## Main statements

* `M.adviceVanishes_iff_eval`: the true `Advice` term is the extension of the `ADVICE` lane at
  `r₃`.
* `M.unreservedAdviceTerm_iff`: the `Advice` term of the tail holds iff the side output claim
  holds.
* `M.sent_eq_honest_iff`: the sent cells are the cell tables at `r₃` iff their value record is
  the openings on the configured rows.
* `M.unreservedCyclesFeedTail_iff`: the seam, when the trace view and the bit table read the same
  committed data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration adviceRowTable)
open MvPolynomial (MLE')
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

namespace M

variable {admitted : Admitted} (native : NativeConfiguration admitted)

/-- **The true `Advice` term is the extension of the `ADVICE` lane at `r₃`**:
`∑_k [row k is ADVICE] R_router[k] = ∑_j eq(r₃, j) ∑_k [row k is ADVICE] Ra_bc[k, j]`, since the
router weight is `eq(r₃, ·)` and the row and cycle sums swap. So `AdviceVanishes`, which
`memory.bytecode` tests against the claim zero, is the side output claim of `router.cycles`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:226-231` (the `Advice`
term at `r₃`) -/
theorem adviceVanishes_iff_eval (b : BytecodeInput admitted) (w : BitTable admitted) :
    AdviceVanishes native b w ↔
      MvPolynomial.eval b.r₃ (MLE' (unreservedAdviceCycle admitted native w)) = 0 := by
  have e : ∑ k, adviceRowTable native k * bytecodeReadTable b w .router k =
      MvPolynomial.eval b.r₃ (MLE' (unreservedAdviceCycle admitted native w)) := by
    rw [show MLE' (unreservedAdviceCycle admitted native w) =
        MvPolynomial.MLE (onePart (unreservedAdviceCycle admitted native w)) from rfl,
      eval_MLE_onePart]
    refine (sum_mul_weighted b.r₃ (adviceRowTable native)
      (fun k j => Tables.bcRa admitted.widths (fieldTable w) k j)).trans ?_
    exact congrArg (mleAt b.r₃) (funext fun _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _)
  unfold AdviceVanishes
  rw [e]

variable {O : OracleBundle} {view : TableView admitted O} {shape : CycleBatchShape admitted}

/-- **The `Advice` term of the tail holds iff the `ADVICE` side output claim of `router.cycles`
holds**, at the input of `memory.bytecode` that the tail builds from `x` and any outputs `y`, `z`
of the memory stages: the claim is zero, and the true value is the extension of the `ADVICE` lane
at `r₃` (`M.adviceVanishes_iff_eval`).
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:92-97` -/
theorem unreservedAdviceTerm_iff (x : TailInput view shape) (y : ReadStageOutput admitted)
    (z : ValueOutput admitted) (w : BitTable admitted) :
    configuredClaimedValue native (unreservedBytecodeInputOf x y z) (.inr ()) =
        configuredTrueValue native (rv64imAdvice native) (unreservedBytecodeInputOf x y z) w
          (.inr ()) ↔
      MvPolynomial.eval x.r₃ (MLE' (unreservedAdviceCycle admitted native w)) = 0 :=
  eq_comm.trans (adviceVanishes_iff_eval native (bytecodeInputOf x y z) w)

/-! ## The seam -/

/-- **The values that `router.cycles` sends with no M record**, as the value record of RV64I: the
eight Variant words, then the other ten cells, by name.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues` (lines 13-41), with
`advice`, `inc`, `exit`, the port links and the straddle cells absent -/
def unreservedSentValues (v : rv64imCycleConfig.Cell → F128) : Values where
  rs1 := v (.inl (.word 0))
  rs2 := v (.inl (.word 1))
  rdPre := v (.inl (.word 2))
  imm := v (.inl (.word 3))
  fallThroughPC := v (.inl (.word 4))
  pcPlusImm := v (.inl (.word 5))
  pc := v (.inl (.word 6))
  nextPC := v (.inl (.word 7))
  variantBits := v (.inl .variantBits)
  variant := v (.inl .variant)
  shiftKind := v (.inl .shiftKind)
  pos0 := v (.inl (.pos 0))
  pos1 := v (.inl (.pos 1))
  ramRead := v (.inl .ramRead)
  accessKind := v (.inl .accessKind)
  keyKind := v (.inl .keyKind)
  branch := v (.inl .branch)
  shouldBranch := v (.inl .shouldBranch)

variable {bitsOf : O.Data → BitTable admitted}

/-- The `VariantBits` opening on the configured rows is the table read at `(x_{0:10}, r₃)`.
No Rust counterpart: it unfolds the opening of `VariantBits` on the configured rows. -/
private theorem rowOpenings_variantBits (w : Fin (2 ^ admitted.logT) → Fin 256 → F128)
    (x : Fin 17 → F128) (r : Fin admitted.logT → F128) :
    (BytecodeView.rowOpenings (L := admitted.layout) native.pub w x r).variantBits =
      twoPartValue (slice x 0 10) r (Tables.variantBits admitted.widths w) := by
  simp only [BytecodeView.rowOpenings, Admitted.layout_widths]

/-- Two value records are equal when their 18 cells are.
No Rust counterpart: extensionality of the value record. -/
private theorem values_ext {a b : Values} (h₁ : a.rs1 = b.rs1) (h₂ : a.rs2 = b.rs2)
    (h₃ : a.rdPre = b.rdPre) (h₄ : a.imm = b.imm) (h₅ : a.fallThroughPC = b.fallThroughPC)
    (h₆ : a.pcPlusImm = b.pcPlusImm) (h₇ : a.pc = b.pc) (h₈ : a.nextPC = b.nextPC)
    (h₉ : a.variantBits = b.variantBits) (h₁₀ : a.variant = b.variant)
    (h₁₁ : a.shiftKind = b.shiftKind) (h₁₂ : a.pos0 = b.pos0) (h₁₃ : a.pos1 = b.pos1)
    (h₁₄ : a.ramRead = b.ramRead) (h₁₅ : a.accessKind = b.accessKind)
    (h₁₆ : a.keyKind = b.keyKind) (h₁₇ : a.branch = b.branch)
    (h₁₈ : a.shouldBranch = b.shouldBranch) : a = b := by
  cases a
  cases b
  subst_vars
  rfl

/-- The sent `VariantBits` cell of the honest prover is the opening of the same name: the cell
table read at `r₃` is `VariantBits(x_{0:10}, r₃)`.
No Rust counterpart: it reads the honest `variant_bits` cell of
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues` (lines 13-41). -/
private theorem sent_variantBits (d : O.Data) (x : Fin 17 → F128)
    (r : Fin admitted.logT → F128) :
    (unreservedSentValues
        ((unreservedCycleRouters admitted native bitsOf).honest d x r)).variantBits =
      (BytecodeView.rowOpenings (L := admitted.layout) native.pub (fieldTable (bitsOf d))
        x r).variantBits := by
  rw [rowOpenings_variantBits]
  simp only [unreservedSentValues, CycleRouters.honest, unreservedCycleRouters,
    CycleRouterConfig.routers, rv64imCellTable]
  exact mleAt_mleAt_eq_twoPartValue _ _ _

/-- **The sent cells are the cell tables at `r₃` iff their value record is the openings on the
configured rows**: each cell table read at `r₃` is the opening of the same name at `(x, r₃)`, and
the configuration has no count cell and no `Inc` cell.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs::RouterCycleValues` (lines 13-41) -/
theorem sent_eq_honest_iff (y : CycleRoutersOutput admitted.logT rv64imCycleConfig.Cell)
    (d : O.Data) :
    y.values = (unreservedCycleRouters admitted native bitsOf).honest d y.input.x y.r₃ ↔
      unreservedSentValues y.values =
        BytecodeView.rowOpenings (L := admitted.layout) native.pub (fieldTable (bitsOf d))
          y.input.x y.r₃ := by
  have hh : unreservedSentValues
      ((unreservedCycleRouters admitted native bitsOf).honest d y.input.x y.r₃) =
      BytecodeView.rowOpenings (L := admitted.layout) native.pub (fieldTable (bitsOf d))
        y.input.x y.r₃ := by
    let w := fieldTable (bitsOf d)
    let x := y.input.x
    let r := y.r₃
    exact values_ext
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.rs1 admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.rs2 admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.rdPre admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.imm admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.ft admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.pcImm admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.pc admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.nextPC admitted.widths w native.pub))
      (sent_variantBits native d x r)
      (mleAt_mleAt_eq_twoPartValue r (slice x 10 6) (Tables.variant admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 12 3)
        (Tables.shiftKind admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 6 3) (Tables.posTable w 0))
      (mleAt_mleAt_eq_twoPartValue r (slice x 9 3) (Tables.posTable w 1))
      (mleAt_mleAt_eq_twoPartValue r (slice x 0 6) (Tables.ramRead admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 11 4)
        (Tables.accessKind admitted.widths w native.pub))
      (mleAt_mleAt_eq_twoPartValue r (slice x 14 3) (Tables.keyKind admitted.widths w native.pub))
      rfl rfl
  refine ⟨fun h => h ▸ hh, fun h => funext fun k => ?_⟩
  rw [← hh] at h
  rcases k with k | f | ⟨_, hk⟩
  · cases k with
    | word n =>
      fin_cases n
      exacts [congrArg Values.rs1 h, congrArg Values.rs2 h, congrArg Values.rdPre h,
        congrArg Values.imm h, congrArg Values.fallThroughPC h, congrArg Values.pcPlusImm h,
        congrArg Values.pc h, congrArg Values.nextPC h]
    | variantBits => exact congrArg Values.variantBits h
    | variant => exact congrArg Values.variant h
    | shiftKind => exact congrArg Values.shiftKind h
    | pos δ =>
      fin_cases δ
      exacts [congrArg Values.pos0 h, congrArg Values.pos1 h]
    | ramRead => exact congrArg Values.ramRead h
    | accessKind => exact congrArg Values.accessKind h
    | keyKind => exact congrArg Values.keyKind h
    | branch => exact congrArg Values.branch h
    | shouldBranch => exact congrArg Values.shouldBranch h
  · exact f.elim
  · exact absurd hk Bool.false_ne_true

/-- The protected-write polynomial on the configured rows at `r` is `P(x_{0:6}, r)`.
No Rust counterpart: it evaluates the side polynomial, whose claim `memory.read` folds in
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`, lines
155-216). -/
theorem eval_unreservedProtectedCyclePoly (x : Fin 17 → F128) (w : BitTable admitted)
    (r : Fin admitted.logT → F128) :
    MvPolynomial.eval r (unreservedProtectedCyclePoly admitted native x w) =
      twoPartValue (slice x 0 6) r (fun i j => protectedResidual w i j native.pub) := by
  rw [unreservedProtectedCyclePoly, eval_MLE]
  simp only [Equiv.apply_symm_apply]
  exact mleAt_mleAt_eq_twoPartValue r _ _

/-- **The output claims of `router.cycles` with no M record**: the sent cells are the cell tables
at `(x, r₃)`, the restricted RAM and bytecode mirror claims and the `ADVICE` claim hold at `r₃`,
the protected-write residual vanishes at `(x_{0:6}, r₃)`, and `PosMirrorAtCycle` holds.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
theorem unreservedPostCycles_post (y : CycleRoutersOutput admitted.logT rv64imCycleConfig.Cell)
    (d : O.Data) :
    (unreservedPostCycles admitted native bitsOf).Post y d ↔
      y.values = (unreservedCycleRouters admitted native bitsOf).honest d y.input.x y.r₃ ∧
        ((RamMirrorRestricted admitted y.r₃ (bitsOf d) ∧
            BytecodeMirrorRestricted admitted y.r₃ (bitsOf d)) ∧
          MvPolynomial.eval y.r₃ (MLE' (unreservedAdviceCycle admitted native (bitsOf d))) = 0) ∧
        MvPolynomial.eval y.r₃
            (unreservedProtectedCyclePoly admitted native y.input.x (bitsOf d)) = 0 ∧
          PosMirrorAtCycle admitted y.input.x y.r₃ (bitsOf d) :=
  unreservedPostCycles_post_iff admitted native bitsOf y d

variable (view bitsOf) in
/-- **The seam from `router.cycles` to the tail with no M record.** The output claims of
`router.cycles` with no M record, with `EntryPc` and the outputs read at the slot point and the
claimed halt of the configured rows, are exactly the claims before the tail at
`M.unreservedTailInputOf mirror y`, when the trace view and the bit table read the same
committed data:

* the read claims of `memory.read`, its protected-write and output claims, and its restricted
  RAM mirror claim are sent cells and output claims of `router.cycles`;
* the native terms of the configured `memory.bytecode` are the fetched cells, `EntryPc` at
  `x_{0:6}` and the validity of the final row, which the claimed halt implies
  (`M.unreservedBytecodeTerms_iff`), and its `Advice` term is the `ADVICE` side output claim
  (`M.unreservedAdviceTerm_iff`);
* the router claims of `reduce.cycles` are sent cells, the mirror identity of `Pos_δ` is
  `PosMirrorAtCycle` (`mirrorSum_positionChunk_iff`), and the other untested chunks have one-bit
  digits, whose identities hold on every bit table (`mirrorSum_oneBit`).

Rust builds the tail input from the cells of `router.cycles` in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:192-203`. -/
theorem unreservedCyclesFeedTail_iff (agree : TableAgrees view bitsOf)
    (mirror : MirrorSet admitted.widths)
    (y : CycleRoutersOutput admitted.logT rv64imCycleConfig.Cell) (d : O.Data) :
    (unreservedPostCycles admitted native bitsOf).Post y d ∧
        UnreservedEntryAt native y.input.x (bitsOf d) ∧
        (∀ k, outputResidual (bitsOf d) (slice y.input.x 0 6) k native.pub = 0) ∧
        ConfiguredFinalRowHalts native ↔
      UnreservedTailHolds native view (plainRv64iShape mirror) bitsOf
        (unreservedTailInputOf mirror y) d := by
  have px (r z b) : pointOf (unreservedCycleInputOf native
      (unreservedTailInputOf (view := view) mirror y) r z b).base.x = y.input.x := pointOf_ofFn _
  have pr (r z b) : pointOf (unreservedCycleInputOf native
      (unreservedTailInputOf (view := view) mirror y) r z b).base.r₃ = y.r₃ := pointOf_ofFn _
  rw [unreservedPostCycles_post, sent_eq_honest_iff]
  constructor
  · rintro ⟨⟨h, ⟨⟨ram, bc⟩, adv⟩, prot, pos⟩, entry, outputs, halts⟩
    refine ⟨⟨⟨congrArg Values.rs1 h, congrArg Values.rs2 h, congrArg Values.rdPre h,
        congrArg Values.ramRead h,
        (eval_unreservedProtectedCyclePoly native _ _ _).symm.trans prot,
        outputs⟩, ram⟩, fun r z s hr hv => ?_, bc, halts,
      fun r z b => ⟨?_, ?_, ?_, ?_, fun i => i.elim0, fun i => i.elim0, fun k h₁ h₂ => ?_⟩⟩
    · rcases s with t | ⟨⟩
      · exact (unreservedBytecodeTerms_iff native
          (unreservedTailInputOf (view := view) mirror y) r z (bitsOf d)).2
          ⟨⟨congrArg Values.imm h, congrArg Values.fallThroughPC h, congrArg Values.pcPlusImm h,
            congrArg Values.pc h, congrArg Values.nextPC h, congrArg Values.variant h,
            congrArg Values.shiftKind h, congrArg Values.accessKind h,
            congrArg Values.keyKind h, congrArg Values.branch h⟩, entry,
            configuredFinalRowValid_of_halts native halts⟩ t hr hv
      · exact (unreservedAdviceTerm_iff native (unreservedTailInputOf (view := view) mirror y) r z
          (bitsOf d)).2 adv
    · rw [px, pr, agree d]
      exact (congrArg Values.variantBits h).trans (rowOpenings_variantBits native _ _ _)
    · rw [px, pr, agree d]
      exact congrArg Values.pos0 h
    · rw [px, pr, agree d]
      exact congrArg Values.pos1 h
    · rw [pr, agree d]
      exact congrArg Values.shouldBranch h
    · by_cases hc : (mirrorIndex mirror k).val <
          admitted.widths.bytecode.length + admitted.widths.ram.length
      · exact mirrorSum_oneBit agree _ d k (digitWidth_eq_one_of_untested _ hc h₁ h₂)
      · obtain ⟨δ, hδ⟩ := eq_positionChunk_of_not_lt _ hc
        exact (mirrorSum_positionChunk_iff bitsOf agree _ (px r z b) (pr r z b) d k δ hδ).2
          (pos δ)
  · rintro ⟨⟨⟨rs1, rs2, rdPre, ramRead, prot, outputs⟩, ram⟩, bytecode, bc, halts, cycles⟩
    let r : ReadStageOutput admitted := ⟨⟨0, 0, 0, 0, ⟨0, 0, 0, 0, 0, 0, 0⟩⟩, 0⟩
    let z : ValueOutput admitted := ⟨0, 0, 0, ⟨0, 0, 0, 0⟩⟩
    let b : ConfiguredBytecodeOutput admitted Unit :=
      ⟨unreservedBytecodeInputOf (unreservedTailInputOf (view := view) mirror y) r z, 0, 0, 0⟩
    obtain ⟨f, entry, -⟩ := (unreservedBytecodeTerms_iff native
        (unreservedTailInputOf (view := view) mirror y) r z (bitsOf d)).1
      fun t hr hv => bytecode r z (.inl t) hr hv
    have adv := (unreservedAdviceTerm_iff native (unreservedTailInputOf (view := view) mirror y) r z
          (bitsOf d)).1
      (bytecode r z (.inr ()) nofun nofun)
    obtain ⟨variantBits, pos₀, pos₁, shouldBranch, -, -, mirrorClaims⟩ := cycles r z b
    rw [px, pr, agree d] at variantBits pos₀ pos₁
    rw [pr, agree d] at shouldBranch
    refine ⟨⟨?_, ⟨⟨ram, bc⟩, adv⟩, (eval_unreservedProtectedCyclePoly native _ _ _).trans prot,
      fun δ => ?_⟩, entry, outputs, halts⟩
    · exact values_ext rs1 rs2 rdPre f.imm f.fallThroughPC f.pcPlusImm f.pc f.nextPC
        (variantBits.trans (rowOpenings_variantBits native _ _ _).symm)
        f.variant f.shiftKind pos₀ pos₁ ramRead f.accessKind f.keyKind f.branch shouldBranch
    · obtain ⟨k, hk⟩ := exists_mirrorIndex_positionChunk mirror δ
      obtain ⟨n₁, n₂⟩ := positionChunk_untested (admitted := admitted) δ
      exact (mirrorSum_positionChunk_iff bitsOf agree _ (px r z b) (pr r z b) d k δ hk).1
        (mirrorClaims k (hk ▸ n₁) (hk ▸ n₂))

end M

end BinaryJoltQed.Piop.Stages
