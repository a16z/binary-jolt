import BinaryJoltQed.Piop.Stages.M.Unreserved.Messages

/-!
# The RV64IM verifier when it reserves no M record

With no reserved M rank the verifier runs `spartan.outer` on the configured rows and the RV64IM
routes, `router.slots` with no gather, `router.cycles` with no gather followed by the advice
coverage check with $\mathrm{count}_M = 0$, and the tail (`M/Unreserved/Path.lean`, steps 2 to 9).
This file writes that verifier as one block (`M.unreservedChain`, `M.unreservedChain_eq_bind`),
one `run` line per stage in transcript order:

```
protocol
  input x
  run v ← fun _ =>
    (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).script x
  run s ← fun _ =>
    (unreservedSlotsStage admitted native bitsOf ctx).script (unreservedSlotsInputOf admitted v)
  run c ← fun _ => (unreservedPostCycles admitted native bitsOf).script s.cyclesInput
  run u, oracles o ← fun _ =>
    (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).script
      (unreservedTailInputOf mirror c)
  output u, oracles o
```

## The data passed between lines

Each line names the earlier output it reads, through a named builder: `unreservedSlotsInputOf`
builds the input of `router.slots`, `s.cyclesInput` that of `router.cycles`, and
`unreservedTailInputOf mirror c` that of the tail. Here `x` is the slot point and "the cells"
are the eighteen RV64I cells that `router.cycles` sends.

| line                       | reads from earlier outputs                                    |
|----------------------------|---------------------------------------------------------------|
| `spartan.outer`            | nothing                                                       |
| `router.slots`             | `v`: ρ₁, r₁, az, bz, cz                                       |
| `router.cycles`, coverage  | `s`: r₁, x, the five folds f_ρ                                |
| the tail                   | `c`: x, r₃, the cells                                         |

## The verifier's checks

`M.eval_unreservedChain` writes the verifier's checks as formulas, in this order. Each line
sends, draws and checks what the line of the same name of plain RV64I does (`Rv64i/Cert.lean`),
on the configured rows `native.pub` in place of the admitted RV64I rows. Each stage first makes
the round checks of its decoded rounds, which pass on every transcript, then:

* `spartan.outer` (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`): the
  verifier draws `τ ∈ F^{6+t}` and `β`, runs `6 + t` rounds of degree three to `(ρ₁, r₁)` and the
  value `v'`, receives `az`, `bz`, `cz` and checks `v' = β · eq(τ, (ρ₁, r₁)) · (az · bz + cz)`
  (`eval_spartanOuter`). The lane relation reads the RV64IM routes (`rv64imRouteTensors`).
* `router.slots` (`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`): the
  shape has no gather, so the verifier runs the ordinary batch: it draws the router coefficients
  and `β`, runs 17 rounds of degree two to the slot point `x`, receives the five folds `f_ρ` and
  checks `v' = β ∑_ρ W_ρ(x) · f_ρ` (`M.eval_unreservedSlots`). The batch carries the claims
  `EntryPc`, `OutputsAgree`, `ProtectedStoresKeep` and the one-hot claim of the position chunks
  to `x` (`M/Unreserved/Sides.lean`).
* `router.cycles` and the check after it
  (`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`): the verifier draws `β_ρ`, runs
  `t` rounds of degree five to the cycle point `r₃`, receives the cells `v`, with no `Advice`
  cell and no gather, and checks `v' = eq(r₁, r₃) · ∑_ρ β_ρ Source_ρ(v) ∏_ℓ v(Select_{ρ,ℓ})`
  (`M.eval_unreservedPostCycles`). Its side families carry the one-hot claim of the tested
  address chunks, the absence of `ADVICE` rows, the protected-write claim and the position mirror
  claim to `r₃` (`M/Unreserved/Middle.lean`). The advice coverage check then checks
  $0 + \mathrm{advice} = 0$ with $\mathrm{count}_M = 0$ and $\mathrm{advice} = 0$
  (`eval_checkStage`): it reads nothing, draws nothing and passes on every transcript.
* the tail (`M/Unreserved/Tail.lean`): `memory.read`, `memory.value`, the configured
  `memory.bytecode` with a zero `Advice` claim, `reduce.cycles` and `open.columns`, at the tail
  input `w = M.unreservedTailInputOf mirror c`, with the checks that `M.eval_unreservedTail`
  writes out (`M/Unreserved/Checks.lean`).

The file also proves the two seams between the stages before the tail: the values that
`spartan.outer` claims are those that `router.slots` reads, and the folds that `router.slots`
sends are those that `router.cycles` reads. The seam into the tail is
`M.unreservedCyclesFeedTail_iff` (`Seam.lean`).

## Main definitions

* `M.unreservedSlotsInputOf`: the input of `router.slots` from the output of `spartan.outer`.
* `M.unreservedChain`: the block of four `run` lines, with its messages and challenges
  `M.unreservedChainSpec`.
* `M.UnreservedChainMessages.transcript`: the transcript of the block, built from the challenges
  and messages of each stage (`M.UnreservedChainMessages`, `M/Unreserved/Messages.lean`).

## Main statements

* `M.unreservedChain_eq_bind`: the block is the four stage scripts bound in order.
* `M.eval_unreservedChain`: the verifier's checks as formulas, in transcript order.
* `M.outerTrueValues_unreserved`, `M.spartanOuter_post_iff_unreservedSlots_pre`: the first seam.
* `M.unreservedFoldsHold_iff`, `M.unreservedSlots_post_iff_cycles_folds`: the second seam.
* `M.unreservedPostCycles_keeps`: `router.cycles` and the check after it pass on their input.

## References

* `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` runs `router.slots`.
* `crates/binary-jolt-verifier/src/verifier/openings.rs:92-101` runs `reduce.cycles` and lines
  119-125 `open.columns`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (BytecodeGroup LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

namespace M

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted) (ctx : Routes.Context)

/-- **The input of `router.slots` from the output of `spartan.outer`**: the point `(ρ₁, r₁)` and
the claimed values `az`, `bz`, `cz`, with no gather.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
def unreservedSlotsInputOf (y : SpartanOuterOutput admitted) :
    SlotsPrefixInput admitted.logT Unit :=
  ⟨y.ρ₁, y.r₁, y.values, ()⟩

/-! ## The seams before the tail -/

/-- **The values that `spartan.outer` claims are those that `router.slots` reads**: on the
configured rows and the RV64IM routes, the outer stage's true values at `(ρ₁, r₁)` are the true
lane values of `router.slots` with no M record, by definition.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
theorem outerTrueValues_unreserved (d : O.Data) (ρ₁ : Fin 6 → F128)
    (r₁ : Fin admitted.logT → F128) :
    outerTrueValues (bitsOf d) ρ₁ r₁ native.pub (rv64imRouteTensors ctx) =
      unreservedTrueValues admitted native bitsOf ctx d ρ₁ r₁ :=
  rfl

/-- **The output claims of `spartan.outer` and the four claims of `router.slots` are its input
claims**, at the input built from the outer output.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
theorem spartanOuter_post_iff_unreservedSlots_pre (y : SpartanOuterOutput admitted)
    (d : O.Data) :
    (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).Post y d ∧
        UnreservedSlotInvariants native (bitsOf d) ↔
      (unreservedSlotsStage admitted native bitsOf ctx).Pre (unreservedSlotsInputOf admitted y)
        d :=
  (unreservedSlotsStage_pre_iff admitted native bitsOf ctx (unreservedSlotsInputOf admitted y)
    d).symm

/-- **The fold claims of `router.cycles` at the sent folds are the claim that the sent folds are
the folds** of the cycle routers with no M record, as `M.bridgeFoldsHold_iff`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
theorem unreservedFoldsHold_iff (d : O.Data) (r₁ : Fin admitted.logT → F128)
    (x : Fin 17 → F128) (folds : RouterSlotsFolds) :
    (unreservedCycleRouters admitted native bitsOf).FoldsHold ⟨r₁, x, folds.get⟩ d ↔
      folds = RouterSlotsFolds.ofFn (unreservedCycleFold admitted native bitsOf d r₁ x) := by
  obtain ⟨v, s, m, c, b⟩ := folds
  simp only [RouterSlotsFolds.ofFn, RouterSlotsFolds.mk.injEq]
  constructor
  · intro h
    exact ⟨h .variant, h .shift, h .memory, h .compare, h .branch⟩
  · rintro ⟨hv, hs, hm, hc, hb⟩ ρ
    cases ρ
    exacts [hv, hs, hm, hc, hb]

/-- **The output claims of `router.slots` are the fold claims of `router.cycles` and the four
claims at the slot point**, at the input `SlotsOrdinaryOutput.cyclesInput` that `router.cycles`
reads.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
theorem unreservedSlots_post_iff_cycles_folds (y : SlotsOrdinaryOutput admitted.logT Unit)
    (d : O.Data) :
    (unreservedSlotsStage admitted native bitsOf ctx).Post y d ↔
      (unreservedCycleRouters admitted native bitsOf).FoldsHold y.cyclesInput d ∧
        UnreservedSlotsAt native y.x (bitsOf d) :=
  (unreservedSlotsStage_post_iff admitted native bitsOf ctx y d).trans
    (and_congr (unreservedFoldsHold_iff admitted native bitsOf d _ _ _).symm Iff.rfl)

/-- **`router.cycles` and the check after it pass on their input**: the batch outputs the input
it was given, and the check outputs its input.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783` -/
theorem unreservedPostCycles_keeps :
    (unreservedPostCycles admitted native bitsOf).Keeps id fun c => c.input :=
  Stage.Keeps.seq (g₁ := fun c => c.input) (f₂ := fun c => c.input)
    (Batch.stageWithSide_keeps _ _ fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl) fun _ => rfl

/-! ## The block -/

variable (view : TableView admitted O) (mirror : MirrorSet admitted.widths)
  (oracle : TraceOracle view)

/-- **The messages and challenges of the verifier with no M record**: those of the four stages,
then the output line.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:92-125` -/
abbrev unreservedChainSpec : OracleProtocolSpec :=
  (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).spec.append fun _ =>
    (unreservedSlotsStage admitted native bitsOf ctx).spec.append fun _ =>
      (unreservedPostCycles admitted native bitsOf).spec.append fun _ =>
        (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).specThenOutput

/-- **The RV64IM verifier with no M record as a block**: `spartan.outer` on the configured rows
and the RV64IM routes, `router.slots` on its output, `router.cycles` and the advice coverage
check on the input `SlotsOrdinaryOutput.cyclesInput` built from that, and the tail on the input
`M.unreservedTailInputOf mirror c` built from the output `c` of `router.cycles`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
def unreservedChain : Choreo.OracleScript SpartanOuterInput O Unit O
    (unreservedChainSpec admitted native bitsOf ctx view mirror oracle) Unit Unit :=
  protocol
    input x
    run v ← fun _ =>
      (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).script x
    run s ← fun _ =>
      (unreservedSlotsStage admitted native bitsOf ctx).script (unreservedSlotsInputOf admitted v)
    run c ← fun _ => (unreservedPostCycles admitted native bitsOf).script s.cyclesInput
    run u, oracles o ← fun _ =>
      (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).script
        (unreservedTailInputOf mirror c)
    output u, oracles o

/-- **The block is four `run` lines and the output line**, by definition.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:92-125` -/
theorem unreservedChain_eq_bind (x : SpartanOuterInput) :
    unreservedChain admitted native bitsOf ctx view mirror oracle x =
      ((spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).script x).bind
        fun v => ((unreservedSlotsStage admitted native bitsOf ctx).script
          (unreservedSlotsInputOf admitted v)).bind fun s =>
            ((unreservedPostCycles admitted native bitsOf).script s.cyclesInput).bind fun c =>
              ((unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).script
                (unreservedTailInputOf mirror c)).bind fun u => outputLine u :=
  rfl

variable {admitted native bitsOf ctx view mirror} in
/-- **The transcript of the verifier with no M record** from the challenges and messages `m` of
its stages: each stage's transcript in order, with nothing for the coverage check and the halt
check.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:92-125` -/
def UnreservedChainMessages.transcript
    (m : UnreservedChainMessages admitted native bitsOf ctx view mirror) :
    OracleTranscript (unreservedChainSpec admitted native bitsOf ctx view mirror oracle) :=
  Generic.Transcript.append _ (fun _ => _)
    (outerTranscript admitted bitsOf native.pub (rv64imRouteTensors ctx) m.outer.τ m.outer.β
      m.outer.rounds m.outer.sent) <|
  Generic.Transcript.append _ (fun _ => _)
    (unreservedSlotsTranscript admitted native bitsOf ctx m.slots.c m.slots.β m.slots.rounds
      m.slots.folds) <|
  Generic.Transcript.append _ (fun _ => _)
    (unreservedPostCyclesTranscript admitted native bitsOf m.cycles.β m.cycles.rounds
      m.cycles.cells) <|
  Generic.Transcript.append _ (fun _ => _)
    (unreservedTailTranscript native bitsOf view oracle
      (readTranscriptOn admitted bitsOf native.pub m.read.τ m.read.γ m.read.γp m.read.β
        m.read.rounds m.read.sent)
      (memoryValueTranscriptOn admitted bitsOf native.pub m.value.γ m.value.β m.value.rounds
        ⟨m.value.rdWa, m.value.store, m.value.inc, m.value.ramRa⟩)
      (configuredBytecodeEmptyTranscript native bitsOf m.bytecode.γ m.bytecode.β
        m.bytecode.rounds m.bytecode.z)
      (cycleTranscript view (plainRv64iShape mirror) m.reduce.θ m.reduce.β m.reduce.rounds
        m.reduce.columns)
      (directOpeningTranscript view (plainRv64iShape mirror) oracle.bits m.opening.π
        m.opening.ρ)) ⟨⟩

/-- **The verifier's checks with no M record**, as formulas in transcript order, on the
transcript of the challenges and messages `m` (`M.UnreservedChainMessages`: `m.outer` holds those
of `spartan.outer`, `m.slots` those of `router.slots`, and so on, one field per stage). Each stage
first makes the round checks of its decoded rounds, then:

* `spartan.outer`: `v' = β · eq(τ, (ρ₁, r₁)) · (az · bz + cz)` at the point `(ρ₁, r₁)`;
* `router.slots`: `v' = β ∑_ρ W_ρ(x) · f_ρ` at the slot point `x`, with the RV64IM route weights;
* `router.cycles`: `v' = ∑_ρ β_ρ eq(r₁, r₃) Source_ρ(x, v) ∏_ℓ v(Select_{ρ,ℓ})` at the cycle point
  `r₃`, then the advice coverage check `0 + 0 = 0`;
* the tail, at the input `w` that `unreservedTailInputOf` builds from `x`, `r₃` and the cells `v`:
  the checks of `memory.read`, `memory.value`, the configured `memory.bytecode` after its halt
  check, `reduce.cycles` and `open.columns`, as `eval_unreservedTail` writes them. The fold of
  `open.columns` reads the column values `C`, indexed by the trace columns, through the
  `2^{8+s}` cells of the sheet cube, of which there are exactly as many (`sheetCube_card`).

The block outputs nothing and keeps the committed data.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:92-125` -/
theorem eval_unreservedChain (x₀ : SpartanOuterInput) (d : O.Data)
    (m : UnreservedChainMessages admitted native bitsOf ctx view mirror) :
    (unreservedChain admitted native bitsOf ctx view mirror oracle x₀).eval d
        (m.transcript oracle) =
      -- `spartan.outer`: rounds to `(ρ₁, r₁)` from the claim `0`
      let B_outer := outerBatch admitted bitsOf native.pub (rv64imRouteTensors ctx)
      let tr_outer := B_outer.decode 0 m.outer.rounds
      let r_outer := B_outer.point tr_outer
      let ρ₁ : Fin 6 → F128 := fun i => r_outer (Fin.castAdd admitted.logT i)
      let r₁ : Fin admitted.logT → F128 := fun i => r_outer (Fin.natAdd 6 i)
      -- `router.slots`: rounds to the slot point `x`
      let B_slots :=
        zicclsmSlotsBatch (Γ := Unit) (unreservedSlotsNative admitted native bitsOf ctx)
      let claim_slots := m.slots.β () * (m.slots.c 0 * m.outer.sent.az +
        m.slots.c 1 * m.outer.sent.bz + m.outer.sent.cz +
        Encoding.theta ^ 4 * eq ρ₁ (bits (1 : Fin (2 ^ 6))))
      let tr_slots := B_slots.decode claim_slots m.slots.rounds
      let xS := B_slots.point tr_slots
      -- `router.cycles`: rounds to the cycle point `r₃`
      let R := unreservedCycleRouters admitted native bitsOf
      let B_cycles := unreservedCycleBatch admitted native bitsOf
      let claim_cycles := ∑ ρ, m.cycles.β ρ * m.slots.folds.get ρ
      let tr_cycles := B_cycles.decode claim_cycles m.cycles.rounds
      let r₃ := B_cycles.point tr_cycles
      -- the tail input
      let w := unreservedTailInputOf (view := view) mirror
        (⟨⟨r₁, xS, m.slots.folds.get⟩, r₃, m.cycles.cells⟩ :
          CycleRoutersOutput admitted.logT R.Cell)
      let mem : MemoryView := admitted
      -- `memory.read`: rounds to `(a_ram, r₄)` at the bit point `p = x_{0:6}`
      let p := slice w.x 0 6
      let B_read := readBatch admitted bitsOf native.pub
      let claim_read := m.read.β .registers * (m.read.γ 0 * w.rs1Value +
        m.read.γ 1 * w.rs2Value + m.read.γ 2 * w.rdPreValue) + m.read.β .ram * w.ramReadValue
      let tr_read := B_read.decode claim_read m.read.rounds
      let r_read := B_read.point tr_read
      let aRam : Fin mem.logKRam → F128 := fun i => r_read (Fin.castAdd mem.logT i)
      let r₄ := fun i => r_read (Fin.natAdd mem.logKRam i)
      let e₄ := eq w.r₃ r₄
      let s_R := ∏ j : Fin mem.logKRam with j.val < mem.logKRam - 5, (1 - aRam j)
      let s_O := ∏ i, (1 - r₄ i)
      -- `memory.value`: rounds to `r₅`
      let ι := mem.initialMemoryAt aRam p native.pub
      let claim_value := m.value.β .registers * m.read.sent.registersVal +
        m.value.β .ram * (m.value.γ 0 * (m.read.sent.ramVal + ι) +
          m.value.γ 1 * (m.read.sent.ramFinal + ι))
      let B_value := valueBatch admitted bitsOf native.pub
      let tr_value := B_value.decode claim_value m.value.rounds
      let r₅ := B_value.point tr_value
      let ℓ := lt r₅ r₄
      let w_p := mem.protectionWeightAt m.read.γp aRam
      -- `memory.bytecode`: the fetched claims of `x`, `rs1Ra`, `rs2Ra`, `rdWa` at `r₄` and
      -- `rdWa`, `store` at `r₅`, a zero `Advice` claim; rounds to the address point `a_bc`
      let bc : ConfiguredBytecodeInput admitted Unit :=
        ⟨{ x := w.x, aRam := aRam, r₃ := w.r₃, r₄ := r₄, r₅ := r₅,
            claims := { w.fetched with
              rs1Ra := m.read.sent.rs1Ra, rs2Ra := m.read.sent.rs2Ra,
              rdWaRead := m.read.sent.rdWa, rdWaWrite := m.value.rdWa,
              store := m.value.store } }, fun _ => 0⟩
      let B_bc := configuredBytecodeBatch native (rv64imAdvice native) bitsOf
      let claim_bc := m.bytecode.β () * configuredInputClaim native bc m.bytecode.γ
      let tr_bc := B_bc.decode claim_bc m.bytecode.rounds
      let aBc := B_bc.point tr_bc
      -- `reduce.cycles`: rounds to `r₆`, then the column values `C`
      let cyc : CycleInput view (plainRv64iShape mirror) :=
        ⟨{ claims :=
              { addressClaim := m.bytecode.z, ramRaRead := m.read.sent.ramRa,
                ramRaVal := m.value.ramRa,
                variantBits := w.variantBits, posRa0 := w.posRa0, posRa1 := w.posRa1,
                shouldBranch := w.shouldBranch, inc := m.value.inc },
            x := Vector.ofFn w.x, r₃ := Vector.ofFn w.r₃, r₄ := Vector.ofFn r₄,
            r₅ := Vector.ofFn r₅, aRam := Vector.ofFn aRam, aBc := Vector.ofFn aBc,
            folds := Vector.ofFn fun i : Fin 5 =>
              configuredFold native (rv64imAdvice native) bc m.bytecode.γ aBc
                (#v[.router, .read, .value, .entry, .next] : Vector BytecodeGroup 5)[i] },
          w.added, w.family⟩
      let B_reduce := cycleBatch view (plainRv64iShape mirror)
      let σ := ∑ k, m.reduce.β k * k.claim cyc m.reduce.θ
      let tr_reduce := B_reduce.decode σ m.reduce.rounds
      let r₆ := B_reduce.point tr_reduce
      ((B_outer.roundChecks 0 tr_outer ++ [⟨"terminal", decide (B_outer.finalValue 0 tr_outer =
          m.outer.β () * (eq m.outer.τ r_outer *
            (m.outer.sent.az * m.outer.sent.bz + m.outer.sent.cz)))⟩]) ++
        ((B_slots.roundChecks claim_slots tr_slots ++ [⟨"terminal", decide
          (B_slots.finalValue claim_slots tr_slots = m.slots.β () *
            ∑ ρ, routeSlotWeight (rv64imRouteTensors ctx) ρ₁ m.slots.c xS ρ *
              m.slots.folds.get ρ)⟩]) ++
        (((B_cycles.roundChecks claim_cycles tr_cycles ++ [⟨"terminal", decide
          (B_cycles.finalValue claim_cycles tr_cycles = ∑ ρ, m.cycles.β ρ *
            (eq r₁ r₃ * R.sourceValue xS ρ m.cycles.cells *
              ((R.selectors ρ).map m.cycles.cells).prod))⟩]) ++
          [⟨"advice coverage", decide ((0 : F128) + 0 = 0)⟩]) ++
        ((B_read.roundChecks claim_read tr_read ++
          [⟨"terminal", decide (B_read.finalValue claim_read tr_read =
            m.read.β .registers * s_R * (e₄ * (m.read.γ 0 * m.read.sent.rs1Ra +
              m.read.γ 1 * m.read.sent.rs2Ra + m.read.γ 2 * m.read.sent.rdWa) *
                m.read.sent.registersVal) +
            m.read.β .ram * (e₄ * m.read.sent.ramRa * m.read.sent.ramVal) +
            m.read.β .output * s_O * (eq m.read.τ aRam *
              mleAt aRam (Tables.ioMask mem.widths native.pub) * (m.read.sent.ramFinal +
                twoPartValue aRam p (Tables.valIo mem.widths native.pub))))⟩]) ++
        ((B_value.roundChecks claim_value tr_value ++
          [⟨"terminal", decide (B_value.finalValue claim_value tr_value =
            m.value.β .registers * (ℓ * m.value.rdWa * m.value.inc +
              ℓ * m.value.rdWa * m.value.store * m.value.inc) +
            m.value.β .ram * (m.value.γ 0 * ℓ * m.value.ramRa * m.value.store * m.value.inc +
              m.value.γ 1 * m.value.ramRa * m.value.store * m.value.inc +
              m.value.γ 0 * w_p * eq r₄ r₅ * m.value.store * m.value.inc))⟩]) ++
        ((⟨"public halt", nativeHaltCheck native⟩ :: (B_bc.roundChecks claim_bc tr_bc ++
          [⟨"terminal", decide (B_bc.finalValue claim_bc tr_bc = m.bytecode.β () *
            (m.bytecode.z + m.bytecode.γ (.inl .kappa) * eqFinalOn native.pub aBc *
              native.view.columnSum aBc))⟩])) ++
        ((B_reduce.roundChecks σ tr_reduce ++
          [⟨"terminal", decide (B_reduce.finalValue σ tr_reduce =
            ∑ k, m.reduce.β k * k.term cyc m.reduce.θ r₆ m.reduce.columns)⟩]) ++
        [⟨"no family endpoint", true⟩,
          ⟨"trace opening", decide (∀ i, columnPartials
            (foldedTrueColumns view (Fin.append r₆ (m.opening.π ∘ Fin.rev)) d) (m.opening.ρ 7) i =
            columnPartials (foldColumns m.opening.π
              fun j => m.reduce.columns (Fin.cast (sheetCube_card view) j))
              (m.opening.ρ 7) i)⟩])))))), (), d) := by
  have outer (y) : ((spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).script
      y).eval d (outerTranscript admitted bitsOf native.pub (rv64imRouteTensors ctx) m.outer.τ
        m.outer.β m.outer.rounds m.outer.sent) = _ :=
    eval_spartanOuter admitted bitsOf native.pub (rv64imRouteTensors ctx) y d m.outer.τ m.outer.β
      m.outer.rounds m.outer.sent
  have slots (y) := eval_unreservedSlots admitted native bitsOf ctx y d m.slots.c m.slots.β
    m.slots.rounds m.slots.folds
  have cycles (y) := eval_unreservedPostCycles admitted native bitsOf y d m.cycles.β
    m.cycles.rounds m.cycles.cells
  have tail (y) : ((unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).script
      y).eval d _ = _ :=
    eval_unreservedTail native bitsOf view mirror oracle y d m.read.τ m.read.γ m.read.γp m.read.β
      m.read.rounds m.read.sent m.value.γ m.value.β m.value.rounds m.value.rdWa m.value.store
      m.value.inc m.value.ramRa m.bytecode.γ m.bytecode.β m.bytecode.rounds m.bytecode.z
      m.reduce.θ m.reduce.β m.reduce.rounds m.reduce.columns m.opening.π m.opening.ρ
  rw [unreservedChain_eq_bind, UnreservedChainMessages.transcript]
  refine (eval_run_of (outer _) (eval_run_of (slots _) (eval_run_of (cycles _)
    (eval_output_of (tail _))))).trans ?_
  dsimp only [unreservedSlotsInputOf, SlotsOrdinaryOutput.cyclesInput]
  exact Prod.ext (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·)
    (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ ++ ·) (congrArg (_ :: ·)
      (List.cons_eq_cons.mpr ⟨congrArg _ (decide_eq_decide.mpr Iff.rfl), rfl⟩))))))))) rfl

end M

end BinaryJoltQed.Piop.Stages
