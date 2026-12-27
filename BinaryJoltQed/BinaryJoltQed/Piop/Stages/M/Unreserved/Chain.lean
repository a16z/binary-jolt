import BinaryJoltQed.Piop.Stages.M.Unreserved.TailCert
import BinaryJoltQed.Piop.Stages.M.Unreserved.Slots
import BinaryJoltQed.Piop.Stages.Zicclsm.FrontChain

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

The verifier's checks are those of the stages in this order (`M.eval_unreservedChain`). Each line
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
  checks `v' = β ∑_ρ W_ρ(x) · f_ρ` (`Batch.eval_stage`). The batch carries the claims `EntryPc`,
  `OutputsAgree`, `ProtectedStoresKeep` and the one-hot claim of the position chunks to `x`
  (`M/Unreserved/Sides.lean`).
* `router.cycles` and the check after it
  (`crates/binary-jolt-verifier/src/verifier/lanes.rs:768-783`): the verifier draws `β_ρ`, runs
  `t` rounds of degree five to the cycle point `r₃`, receives the cells `v`, with no `Advice`
  cell and no gather, and checks `v' = eq(r₁, r₃) · ∑_ρ β_ρ Source_ρ(v) ∏_ℓ v(Select_{ρ,ℓ})`
  (`Batch.eval_stage`). Its side families carry the one-hot claim of the tested address chunks,
  the absence of `ADVICE` rows, the protected-write claim and the position mirror claim to `r₃`
  (`M/Unreserved/Middle.lean`). The advice coverage check then checks
  $0 + \mathrm{advice} = 0$ with $\mathrm{count}_M = 0$ and $\mathrm{advice} = 0$
  (`eval_checkStage`): it reads nothing, draws nothing and passes on every transcript.
* the tail (`M/Unreserved/Tail.lean`): `memory.read`, `memory.value`, the configured
  `memory.bytecode` with a zero `Advice` claim, `reduce.cycles` and `open.columns`, at the tail
  input `w = M.unreservedTailInputOf mirror c`, with the checks listed in that file.

The file also proves the two seams between the stages before the tail: the values that
`spartan.outer` claims are those that `router.slots` reads, and the folds that `router.slots`
sends are those that `router.cycles` reads. The seam into the tail is
`M.unreservedCyclesFeedTail_iff` (`Seam.lean`).

## Main definitions

* `M.unreservedSlotsInputOf`: the input of `router.slots` from the output of `spartan.outer`.
* `M.unreservedChain`: the block of four `run` lines, with its messages and challenges
  `M.unreservedChainSpec` and its transcript `M.unreservedChainTranscript`.

## Main statements

* `M.unreservedChain_eq_bind`: the block is the four stage scripts bound in order.
* `M.eval_unreservedChain`: the verifier's checks, those of the four stages in transcript order.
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
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

namespace M

variable {O : OracleBundle} (admitted : Admitted) (native : NativeConfiguration admitted)
  (bitsOf : O.Data → BitTable admitted) (ctx : Routes.Context)

/-- **The input of `router.slots` from the output of `spartan.outer`**: the point `(ρ₁, r₁)` and
the claimed values `az`, `bz`, `cz`, with no gather. -/
def unreservedSlotsInputOf (y : SpartanOuterOutput admitted) :
    SlotsPrefixInput admitted.logT Unit :=
  ⟨y.ρ₁, y.r₁, y.values, ()⟩

/-! ## The seams before the tail -/

/-- **The values that `spartan.outer` claims are those that `router.slots` reads**: on the
configured rows and the RV64IM routes, the outer stage's true values at `(ρ₁, r₁)` are the true
lane values of `router.slots` with no M record, by definition. -/
theorem outerTrueValues_unreserved (d : O.Data) (ρ₁ : Fin 6 → F128)
    (r₁ : Fin admitted.logT → F128) :
    outerTrueValues (bitsOf d) ρ₁ r₁ native.pub (rv64imRouteTensors ctx) =
      unreservedTrueValues admitted native bitsOf ctx d ρ₁ r₁ :=
  rfl

/-- **The output claims of `spartan.outer` and the four claims of `router.slots` are its input
claims**, at the input built from the outer output. -/
theorem spartanOuter_post_iff_unreservedSlots_pre (y : SpartanOuterOutput admitted)
    (d : O.Data) :
    (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).Post y d ∧
        UnreservedSlotInvariants native (bitsOf d) ↔
      (unreservedSlotsStage admitted native bitsOf ctx).Pre (unreservedSlotsInputOf admitted y)
        d :=
  (unreservedSlotsStage_pre_iff admitted native bitsOf ctx (unreservedSlotsInputOf admitted y)
    d).symm

/-- **The fold claims of `router.cycles` at the sent folds are the claim that the sent folds are
the folds** of the cycle routers with no M record, as `M.bridgeFoldsHold_iff`. -/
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
reads. -/
theorem unreservedSlots_post_iff_cycles_folds (y : SlotsOrdinaryOutput admitted.logT Unit)
    (d : O.Data) :
    (unreservedSlotsStage admitted native bitsOf ctx).Post y d ↔
      (unreservedCycleRouters admitted native bitsOf).FoldsHold y.cyclesInput d ∧
        UnreservedSlotsAt native y.x (bitsOf d) :=
  (unreservedSlotsStage_post_iff admitted native bitsOf ctx y d).trans
    (and_congr (unreservedFoldsHold_iff admitted native bitsOf d _ _ _).symm Iff.rfl)

/-- **`router.cycles` and the check after it pass on their input**: the batch outputs the input
it was given, and the check outputs its input. -/
theorem unreservedPostCycles_keeps :
    (unreservedPostCycles admitted native bitsOf).Keeps id fun c => c.input :=
  Stage.Keeps.seq (g₁ := fun c => c.input) (f₂ := fun c => c.input)
    (Batch.stageWithSide_keeps _ _ fun _ _ _ _ _ => rfl) (fun _ _ _ => rfl) fun _ => rfl

/-! ## The block -/

variable (view : TableView admitted O) (mirror : MirrorSet admitted.widths)
  (oracle : TraceOracle view)

/-- **The messages and challenges of the verifier with no M record**: those of the four stages,
then the output line. -/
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

/-- **The block is four `run` lines and the output line**, by definition. -/
theorem unreservedChain_eq_bind (x : SpartanOuterInput) :
    unreservedChain admitted native bitsOf ctx view mirror oracle x =
      ((spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).script x).bind
        fun v => ((unreservedSlotsStage admitted native bitsOf ctx).script
          (unreservedSlotsInputOf admitted v)).bind fun s =>
            ((unreservedPostCycles admitted native bitsOf).script s.cyclesInput).bind fun c =>
              ((unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).script
                (unreservedTailInputOf mirror c)).bind fun u => outputLine u :=
  rfl

/-- **The transcript of the verifier with no M record**: the transcripts of `spartan.outer`
(`trOuter`), `router.slots` (`trSlots`), `router.cycles` with the check after it (`trCycles`)
and the tail (`trTail`), in order. -/
def unreservedChainTranscript
    (trOuter : OracleTranscript
      (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).spec)
    (trSlots : OracleTranscript (unreservedSlotsStage admitted native bitsOf ctx).spec)
    (trCycles : OracleTranscript (unreservedPostCycles admitted native bitsOf).spec)
    (trTail : OracleTranscript
      (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).spec) :
    OracleTranscript (unreservedChainSpec admitted native bitsOf ctx view mirror oracle) :=
  Generic.Transcript.append _ (fun _ => _) trOuter <|
    Generic.Transcript.append _ (fun _ => _) trSlots <|
      Generic.Transcript.append _ (fun _ => _) trCycles <|
        Generic.Transcript.append _ (fun _ => _) trTail ⟨⟩

/-- **The verifier's checks with no M record as the stages' check lists**, one `run` line at a
time in transcript order, each stage on the input built from the earlier output: the round checks
and the terminal check of `spartan.outer` (`v' = β · eq(τ, (ρ₁, r₁)) · (az · bz + cz)`), of
`router.slots` (`v' = β ∑_ρ W_ρ(x) · f_ρ`) and of `router.cycles`
(`v' = eq(r₁, r₃) · ∑_ρ β_ρ Source_ρ(v) ∏_ℓ v(Select_{ρ,ℓ})`), then the advice coverage check
`0 + 0 = 0`; then, at the tail input `w`, the checks of `memory.read`, `memory.value`, the
configured `memory.bytecode` (after its halt check), `reduce.cycles` and `open.columns`. The
block outputs nothing and keeps the committed data. Each stage's list is written out by the
lemma that the module docstring cites for it. -/
theorem eval_unreservedChain (x : SpartanOuterInput) (d : O.Data)
    (trOuter : OracleTranscript
      (spartanOuterStage admitted bitsOf native.pub (rv64imRouteTensors ctx)).spec)
    (trSlots : OracleTranscript (unreservedSlotsStage admitted native bitsOf ctx).spec)
    (trCycles : OracleTranscript (unreservedPostCycles admitted native bitsOf).spec)
    (trTail : OracleTranscript
      (unreservedTailStage native view (plainRv64iShape mirror) bitsOf oracle).spec)
    (agrees : TableAgrees view bitsOf) :
    (unreservedChain admitted native bitsOf ctx view mirror oracle x).eval d
        (unreservedChainTranscript admitted native bitsOf ctx view mirror oracle trOuter trSlots
          trCycles trTail) =
      let outer := ((spartanOuterStage admitted bitsOf native.pub
        (rv64imRouteTensors ctx)).script x).eval d trOuter
      let slots := ((unreservedSlotsStage admitted native bitsOf ctx).script
        (unreservedSlotsInputOf admitted outer.2.1)).eval d trSlots
      let cycles := ((unreservedPostCycles admitted native bitsOf).script
        slots.2.1.cyclesInput).eval d trCycles
      let w := unreservedTailInputOf (view := view) mirror cycles.2.1
      let tail := ((unreservedTailStage native view (plainRv64iShape mirror) bitsOf
        oracle).script w).eval d trTail
      (outer.1 ++ (slots.1 ++ (cycles.1 ++ tail.1)), (), d) := by
  rw [unreservedChain_eq_bind, unreservedChainTranscript,
    Stage.Cert.eval_bind
      (spartanOuterStage_cert admitted bitsOf native.pub (rv64imRouteTensors ctx)),
    Stage.Cert.eval_bind (unreservedSlotsStage_cert admitted native bitsOf ctx),
    Stage.Cert.eval_bind (unreservedPostCycles_cert admitted native bitsOf),
    Stage.Cert.eval_bind (unreservedTailStage_cert native bitsOf oracle agrees)]
  refine Prod.ext ?_ (Prod.ext (Subsingleton.elim _ _) rfl)
  show _ ++ (_ ++ (_ ++ (_ ++ []))) = _
  rw [List.append_nil]

end M

end BinaryJoltQed.Piop.Stages
