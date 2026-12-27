import BinaryJoltQed.Piop.Stages.Rv64i.Cert

/-!
# The verifier's checks of the plain RV64I PIOP as formulas

(draft)
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode (haltCheck)
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)
open BinaryJoltQed.Verifier.Transcript (F128)

section Lines

variable {O : OracleBundle} {In Out B : Type} {q : OracleProtocolSpec}

/-- **A `run` line whose stage evaluates to `(c, y, d)`**: the checks `c`, then those of the rest
`k` at `y`. This is `eval_stage_bind` with the stage's checks and output already written out. -/
theorem eval_run_of {s : Stage O In Out} {k : Out → Choreo .oracle (.base O) O Unit Unit B q}
    {x : In} {d : O.Data} {tr₁ : OracleTranscript s.spec} {c} {y : Out}
    (h : (s.script x).eval d tr₁ = (c, y, d)) (tr : OracleTranscript q) :
    ((s.script x).bind k).eval d (Generic.Transcript.append _ (fun _ => _) tr₁ tr) =
      (c ++ ((k y).eval d tr).1, ((k y).eval d tr).2) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]

/-- **The last `run` line and the `output` line, when the stage evaluates to `(c, y, d)`**. -/
theorem eval_output_of {s : Stage O In Out} {x : In} {d : O.Data} {tr₁ : OracleTranscript s.spec}
    {c} {y : Out} (h : (s.script x).eval d tr₁ = (c, y, d)) :
    ((s.script x).bind fun u => outputLine u).eval d
        (Generic.Transcript.append _ (fun _ => _) tr₁ ⟨⟩) = (c, y, d) := by
  erw [Choreo.eval_bind]
  dsimp only
  rw [h]
  exact Prod.ext (List.append_nil c) rfl

end Lines

/-- A sum whose terms test `none = some m` is the sum of the other branches. -/
theorem sum_ite_none {α M : Type} [Fintype α] [DecidableEq α] [AddCommMonoid M] (f : α → M) :
    ∑ m, (if (none : Option α) = some m then 0 else f m) = ∑ m, f m :=
  Finset.sum_congr rfl fun m _ => if_neg (Option.some_ne_none m).symm

/-- `none ≠ none ∨ P` is decided as `P`. -/
theorem decide_none_ne_or {α : Type} [DecidableEq α] (P : Prop) [Decidable P] :
    decide ((none : Option α) ≠ none ∨ P) = decide P :=
  decide_eq_decide.mpr ⟨fun h => h.resolve_left fun n => n rfl, Or.inr⟩

variable (admitted : Admitted) {O : OracleBundle} (view : TableView admitted O)
  (mirror : MirrorSet admitted.widths) (bitsOf : O.Data → BitTable admitted)
  (oracle : TraceOracle view)

/-- On the plain RV64I shape no member of `reduce.cycles` defers: the shape has no family. -/
theorem cycleDeferred_plainRv64iShape : cycleDeferred view (plainRv64iShape mirror) = none :=
  rfl

/-- (draft) -/
theorem eval_rv64i_formulas (x : SpartanOuterInput) (d : O.Data)
    (τOuter : Fin (6 + admitted.logT) → F128) (βOuter : Unit → F128)
    (roundsOuter : OracleTranscript (outerBatch admitted bitsOf).roundsSpec)
    (sentOuter : SpartanOuterValues)
    (cSlots : Fin 2 → F128) (βSlots : Unit → F128)
    (roundsSlots : OracleTranscript (slotsBatch admitted bitsOf).roundsSpec)
    (folds : RouterSlotsFolds)
    (βCycles : LaneRouter → F128)
    (roundsCycles : OracleTranscript (routerCyclesBatch admitted bitsOf).roundsSpec) (v : Values)
    (τRead : Fin (admitted : MemoryView).logKRam → F128) (γRead : Fin 3 → F128) (γp : F128)
    (βRead : ReadMember → F128)
    (roundsRead : OracleTranscript (readBatch admitted bitsOf).roundsSpec) (sentRead : ReadValues)
    (γValue : Fin 2 → F128) (βValue : ValueMember → F128)
    (roundsValue : OracleTranscript (valueBatch admitted bitsOf).roundsSpec)
    (rdWa store inc ramRa : F128)
    (γBc : BytecodeTerm → F128) (βBc : Unit → F128)
    (roundsBc : OracleTranscript (bytecodeBatch admitted bitsOf).roundsSpec) (zBc : F128)
    (θ : CycleCoefficients (plainRv64iShape mirror))
    (βReduce : CycleBatchMember (plainRv64iShape mirror).familyCount.isSome → F128)
    (roundsReduce : OracleTranscript (cycleBatch view (plainRv64iShape mirror)).roundsSpec)
    (C : Fin view.traceColumns → F128)
    (π : Fin view.logTraceSheets → F128) (ρ : Fin 8 → F128) :
    (rv64i admitted view mirror bitsOf oracle x).eval d
        (rv64iTranscript admitted view mirror bitsOf oracle
          (outerTranscript admitted bitsOf (τ := τOuter) (β := βOuter) (rounds := roundsOuter)
            (sent := sentOuter))
          (routerSlotsTranscript admitted bitsOf cSlots βSlots roundsSlots folds)
          (routerCyclesTranscript admitted bitsOf βCycles roundsCycles v)
          (readTranscript admitted bitsOf τRead γRead γp βRead roundsRead sentRead)
          (memoryValueTranscript admitted bitsOf γValue βValue roundsValue
            ⟨rdWa, store, inc, ramRa⟩)
          (bytecodeTranscript admitted bitsOf γBc βBc roundsBc zBc)
          (cycleTranscript view (plainRv64iShape mirror) θ βReduce roundsReduce C)
          (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits π ρ)) =
      let mem : MemoryView := admitted
      -- `spartan.outer`: rounds from the claim 0, then `az`, `bz`, `cz` at `r = (ρ₁, r₁)`
      let B_outer := outerBatch admitted bitsOf
      let tr_outer := B_outer.decode 0 roundsOuter
      let r := B_outer.point tr_outer
      let ρ₁ := fun i => r (Fin.castAdd admitted.logT i)
      let r₁ := fun i => r (Fin.natAdd 6 i)
      -- `router.slots`: rounds to the slot point `x`, then the five folds
      let B_slots := slotsBatch admitted bitsOf
      let claim_slots := βSlots () * (cSlots 0 * sentOuter.az + cSlots 1 * sentOuter.bz +
        sentOuter.cz + Encoding.theta ^ 4 * eq ρ₁ (bits (1 : Fin (2 ^ 6))))
      let tr_slots := B_slots.decode claim_slots roundsSlots
      let xs := B_slots.point tr_slots
      -- `router.cycles`: rounds to the cycle point `r₃`, then the 18 values `v`
      let B_cycles := routerCyclesBatch admitted bitsOf
      let claim_cycles := βCycles .variant * folds.variant + βCycles .shift * folds.shift +
        βCycles .memory * folds.memory + βCycles .compare * folds.compare +
        βCycles .branch * folds.branch
      let tr_cycles := B_cycles.decode claim_cycles roundsCycles
      let r₃ := B_cycles.point tr_cycles
      let e₃ := eq r₁ r₃
      -- `memory.read`: rounds to `(a_ram, r₄)` at the bit point `p = x_{0:6}`
      let p := slice xs 0 6
      let B_read := readBatch admitted bitsOf
      let claim_read := βRead .registers * (γRead 0 * v.rs1 + γRead 1 * v.rs2 +
        γRead 2 * v.rdPre) + βRead .ram * v.ramRead
      let tr_read := B_read.decode claim_read roundsRead
      let r_read := B_read.point tr_read
      let aRam : Fin mem.logKRam → F128 := fun i => r_read (Fin.castAdd mem.logT i)
      let r₄ := fun i => r_read (Fin.natAdd mem.logKRam i)
      let e₄ := eq r₃ r₄
      let s_R := ∏ j : Fin mem.logKRam with j.val < mem.logKRam - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      -- `memory.value`: rounds to `r₅`
      let ι := mem.initialMemoryAt aRam p
      let claim_value := βValue .registers * sentRead.registersVal +
        βValue .ram * (γValue 0 * (sentRead.ramVal + ι) + γValue 1 * (sentRead.ramFinal + ι))
      let B_value := valueBatch admitted bitsOf
      let tr_value := B_value.decode claim_value roundsValue
      let r₅ := B_value.point tr_value
      let ℓ := lt r₅ r₄
      let w_p := mem.protectionWeightAt γp aRam
      -- `memory.bytecode`: the fetched claims of `v`, `rs1Ra`, `rs2Ra`, `rdWa` at `r₄` and
      -- `rdWa`, `store` at `r₅`; rounds to the address point `a_bc`
      let bc : BytecodeInput admitted :=
        { x := xs, aRam := aRam, r₃ := r₃, r₄ := r₄, r₅ := r₅
          claims := { imm := v.imm, fallThroughPC := v.fallThroughPC, pcPlusImm := v.pcPlusImm,
            pc := v.pc, nextPC := v.nextPC, variant := v.variant, shiftKind := v.shiftKind,
            accessKind := v.accessKind, keyKind := v.keyKind, branch := v.branch,
            rs1Ra := sentRead.rs1Ra, rs2Ra := sentRead.rs2Ra, rdWaRead := sentRead.rdWa,
            rdWaWrite := rdWa, store := store } }
      let B_bc := bytecodeBatch admitted bitsOf
      let claim_bc := βBc () * inputClaim bc γBc
      let tr_bc := B_bc.decode claim_bc roundsBc
      let aBc := B_bc.point tr_bc
      let h := bytecodeFold bc γBc aBc
      -- `reduce.cycles`: rounds to `r₆`, then the column values `C`
      let cyc : CycleInput view (plainRv64iShape mirror) :=
        ⟨{ claims := { addressClaim := zBc, ramRaRead := sentRead.ramRa, ramRaVal := ramRa,
              variantBits := v.variantBits, posRa0 := v.pos0, posRa1 := v.pos1,
              shouldBranch := v.shouldBranch, inc := inc }
            x := Vector.ofFn xs, r₃ := Vector.ofFn r₃, r₄ := Vector.ofFn r₄,
            r₅ := Vector.ofFn r₅, aRam := Vector.ofFn aRam, aBc := Vector.ofFn aBc,
            folds := #v[h .router, h .read, h .value, h .entry, h .next] },
          Fin.elim0, Fin.elim0⟩
      let B_reduce := cycleBatch view (plainRv64iShape mirror)
      let σ := ∑ m, βReduce m * m.claim cyc θ
      let tr_reduce := B_reduce.decode σ roundsReduce
      let r₆ := B_reduce.point tr_reduce
      ((B_outer.roundChecks 0 tr_outer ++
          [⟨"terminal", decide (B_outer.finalValue 0 tr_outer =
            βOuter () * (eq τOuter r * (sentOuter.az * sentOuter.bz + sentOuter.cz)))⟩]) ++
        ((B_slots.roundChecks claim_slots tr_slots ++
          [⟨"terminal", decide (B_slots.finalValue claim_slots tr_slots =
            βSlots () * ∑ ρ', slotWeight admitted ρ₁ cSlots xs ρ' * folds.get ρ')⟩]) ++
        ((B_cycles.roundChecks claim_cycles tr_cycles ++
          [⟨"terminal", decide (B_cycles.finalValue claim_cycles tr_cycles =
            βCycles .variant * (e₃ * routerSource xs v .variant * v.variant) +
            βCycles .shift * (e₃ * v.rs2 * v.pos0 * v.pos1 * v.shiftKind) +
            βCycles .memory * (e₃ * routerSource xs v .memory * v.pos0 * v.accessKind) +
            βCycles .compare * (e₃ * routerSource xs v .compare * v.pos0 * v.pos1 * v.keyKind) +
            βCycles .branch * (e₃ * routerSource xs v .branch * v.branch * v.shouldBranch))⟩]) ++
        ((B_read.roundChecks claim_read tr_read ++
          [⟨"terminal", decide (B_read.finalValue claim_read tr_read =
            βRead .registers * s_R * (e₄ * (γRead 0 * sentRead.rs1Ra + γRead 1 * sentRead.rs2Ra +
              γRead 2 * sentRead.rdWa) * sentRead.registersVal) +
            βRead .ram * (e₄ * sentRead.ramRa * sentRead.ramVal) +
            βRead .output * s_O * (eq τRead aRam *
              mleAt aRam (Tables.ioMask mem.widths mem.pub) * (sentRead.ramFinal +
                twoPartValue aRam p (Tables.valIo mem.widths mem.pub))))⟩]) ++
        ((B_value.roundChecks claim_value tr_value ++
          [⟨"terminal", decide (B_value.finalValue claim_value tr_value =
            βValue .registers * (ℓ * rdWa * inc + ℓ * rdWa * store * inc) +
            βValue .ram * (γValue 0 * ℓ * ramRa * store * inc + γValue 1 * ramRa * store * inc +
              γValue 0 * w_p * eq r₄ r₅ * store * inc))⟩]) ++
        ((⟨"public halt", haltCheck admitted⟩ :: (B_bc.roundChecks claim_bc tr_bc ++
          [⟨"terminal", decide (B_bc.finalValue claim_bc tr_bc =
            βBc () * (zBc + γBc .kappa * eqFinalAt aBc * variantColumnSum aBc))⟩])) ++
        ((B_reduce.roundChecks σ tr_reduce ++
          [⟨"terminal", decide (B_reduce.finalValue σ tr_reduce =
            ∑ m, βReduce m * m.term cyc θ r₆ C)⟩]) ++
        [⟨"no family endpoint", true⟩,
          ⟨"trace opening", decide (∀ i, columnPartials
            (foldedTrueColumns view (Fin.append r₆ (π ∘ Fin.rev)) d) (ρ 7) i =
            columnPartials (foldColumns π fun j => C (Fin.cast (sheetCube_card view) j))
              (ρ 7) i)⟩])))))), (), d) := by
  have outer : ((spartanOuterStage admitted bitsOf).script x).eval d
      (outerTranscript admitted bitsOf (τ := τOuter) (β := βOuter) (rounds := roundsOuter)
        (sent := sentOuter)) = _ :=
    eval_spartanOuter admitted bitsOf (x := x) (d := d) (τ := τOuter) (β := βOuter)
      (rounds := roundsOuter) (sent := sentOuter)
  have slots (y) : ((routerSlotsDeferredStage admitted bitsOf).script y).eval d
      (routerSlotsTranscript admitted bitsOf cSlots βSlots roundsSlots folds) = _ :=
    eval_routerSlots (admitted := admitted) (bitsOf := bitsOf) (y := y) (d := d) (c := cSlots)
      (β := βSlots) (rounds := roundsSlots) (folds := folds)
  have cycles (c) : ((routerCyclesDeferredStage admitted bitsOf).script c).eval d
      (routerCyclesTranscript admitted bitsOf βCycles roundsCycles v) = _ :=
    eval_routerCycles (admitted := admitted) (bitsOf := bitsOf) (c := c) (d := d) (β := βCycles)
      (rounds := roundsCycles) (v := v)
  have read (y) : ((memoryReadStage admitted bitsOf).script y).eval d
      (readTranscript admitted bitsOf τRead γRead γp βRead roundsRead sentRead) = _ :=
    eval_memoryRead (mem := admitted) (bitsOf := bitsOf) (x := y) (d := d) (τ := τRead)
      (γ := γRead) (γp := γp) (β := βRead) (rounds := roundsRead) (sent := sentRead)
  have value (y) : ((memoryValueStage admitted bitsOf).script y).eval d
      (memoryValueTranscript admitted bitsOf γValue βValue roundsValue
        ⟨rdWa, store, inc, ramRa⟩) = _ :=
    eval_memoryValue (mem := admitted) (bitsOf := bitsOf) (x := y) (d := d) (γ := γValue)
      (β := βValue) (rounds := roundsValue) (rdWa := rdWa) (store := store) (inc := inc)
      (ramRa := ramRa)
  have bytecode (y) : ((memoryBytecodeStage admitted bitsOf).script y).eval d
      (bytecodeTranscript admitted bitsOf γBc βBc roundsBc zBc) = _ :=
    eval_memoryBytecode (admitted := admitted) (bitsOf := bitsOf) (x := y) (d := d) (γ := γBc)
      (β := βBc) (rounds := roundsBc) (z := zBc)
  have reduce (y) : ((cycleReductionStage view (plainRv64iShape mirror)).script y).eval d
      (cycleTranscript view (plainRv64iShape mirror) θ βReduce roundsReduce C) = _ :=
    eval_cycleReduction (view := view) (shape := plainRv64iShape mirror) (x := y) (d := d) (θ := θ)
      (β := βReduce) (rounds := roundsReduce) (C := C)
  have opening (y) : ((columnOpeningStage view (plainRv64iShape mirror) oracle).script y).eval d
      (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits π ρ) = _ :=
    eval_directOpening (view := view) (shape := plainRv64iShape mirror) (oracle := oracle.bits)
      (x := y) (d := d) (π := π) (ρ := ρ)
  rw [rv64i_eq_bind, rv64iTranscript, eval_run_of outer, eval_run_of (slots _),
    eval_run_of (cycles _), eval_run_of (read _), eval_run_of (value _),
    eval_run_of (bytecode _), eval_run_of (reduce _), eval_output_of (opening _)]
  dsimp only [RouterSlotsOutput.cyclesInput, tailInputOf, readInputOf, valueInputOfRead,
    bytecodeInputOf, cycleInputOf, cycleRecordOf, sheetFoldStart, SheetFoldInput.start,
    cycleDeferred_plainRv64iShape, Option.map_none', Option.isNone_none]
  rw [sum_ite_none, decide_none_ne_or]

end BinaryJoltQed.Piop.Stages
