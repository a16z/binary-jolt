import BinaryJoltQed.Piop.Stages.M.Unreserved.Slots
import BinaryJoltQed.Piop.Stages.M.Unreserved.TailCert

/-!
# The transcript of the RV64IM verifier when it reserves no M record

A full transcript of the verifier with no M record (`M.unreservedChain`, `M/Unreserved/Chain.lean`)
is, stage by stage in transcript order, what the verifier draws and what the prover sends. This
file names those values: one structure per stage, `M.UnreservedTailMessages` with one field per
stage of the tail, and `M.UnreservedChainMessages` with one field per front stage and one for the
tail. The check theorems `M.eval_unreservedTail` and `M.eval_unreservedChain` take one value of
these structures and write the verifier's checks in terms of its fields, so that a reader finds
every challenge and message of the statements here, under the name of its stage.

Each stage structure lists its values in the order the transcript carries them: first the
challenges drawn before the rounds, then the batching coefficients `β`, then the rounds of the
Sum-check, then the values the prover sends after the rounds. The rounds are the decoded round
polynomials of the stage's batch; the verifier draws the round challenges from them, so they
carry both the prover's messages and the verifier's challenges of the Sum-check.

## Main definitions

* `M.UnreservedTailMessages`: the challenges and messages of the tail with no M record, one
  field per stage; it is `M.UnreservedTailMessagesOn`, the same structure over any round
  specifications, at those of the RV64IM batches.
* `M.UnreservedChainMessages`: the challenges and messages of the whole verifier with no M
  record, one field per front stage and the tail's; it is `M.UnreservedChainMessagesOn` at the
  round specifications of the RV64IM batches.
* `M.UnreservedChainMessages.Outer`, `.Slots`, `.Cycles`, `.Read`, `.Value`, `.Bytecode`,
  `.Reduce`, `.Opening`: those of `spartan.outer`, `router.slots`, `router.cycles`,
  `memory.read`, `memory.value`, the configured `memory.bytecode`, `reduce.cycles` and
  `open.columns`.

## Implementation notes

The coverage check after `router.cycles` and the halt check before `memory.bytecode` draw and
receive nothing, so they have no field.

Each structure takes the round specifications of the batches (and the cycle routers `R`) as
parameters, and `M.UnreservedTailMessages` and `M.UnreservedChainMessages` pass the concrete
ones. Declared with fields typed by
the rounds of the concrete RV64IM batches, the structure exhausts the recursion depth, as the
concrete stages do when evaluated (`M/Unreserved/FrontChecks.lean`); over variable
specifications it builds at once.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

variable (admitted : Admitted) {O : OracleBundle} (spec : OracleProtocolSpec)

/-- **The transcript of `spartan.outer`**, whose rounds follow the specification `spec`; the
verifier runs it on the configured rows and the RV64IM routes.
`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::draw_outer` -/
structure UnreservedChainMessages.Outer where
  /-- The lane point `τ ∈ F^{6+t}`: six row coordinates, then the cycle coordinates. -/
  τ : Fin (6 + admitted.logT) → F128
  /-- The batching coefficient `β` of the one member. -/
  β : Unit → F128
  /-- The `6 + t` rounds of degree three, which end at `(ρ₁, r₁)`. -/
  rounds : OracleTranscript spec
  /-- The lane values `az`, `bz`, `cz` at `(ρ₁, r₁)`. -/
  sent : SpartanOuterValues

/-- **The transcript of `router.slots`** with no gather.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223` -/
structure UnreservedChainMessages.Slots where
  /-- The lane coefficients `c = (c_A, c_B)` of the router batch. -/
  c : Fin 2 → F128
  /-- The batching coefficient `β`. -/
  β : Unit → F128
  /-- The 17 rounds of degree two, which end at the slot point `x`. -/
  rounds : OracleTranscript spec
  /-- The folds `f_ρ` of the five lane routers at `x`. -/
  folds : RouterSlotsFolds

/-- **The transcript of `router.cycles`** with no gather and no `Advice` cell.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:692-708` -/
structure UnreservedChainMessages.Cycles {t : ℕ} (R : CycleRouters O t) where
  /-- The coefficients `β_ρ` of the five lane routers. -/
  β : LaneRouter → F128
  /-- The `t` rounds of degree five, which end at the cycle point `r₃`. -/
  rounds : OracleTranscript spec
  /-- The cells `v` at `r₃`, among them the eighteen RV64I cells the tail reads. -/
  cells : R.Cell → F128

/-- **The transcript of `memory.read`** on the configured rows.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` -/
structure UnreservedChainMessages.Read where
  /-- The output point `τ` over the RAM address bits. -/
  τ : Fin admitted.logKRam → F128
  /-- The register coefficients `γ = (γ₀, γ₁, γ₂)` of `rs1`, `rs2` and `rd`. -/
  γ : Fin 3 → F128
  /-- The protection coefficient `γ_p`. -/
  γp : F128
  /-- The coefficients `β_R`, `β_M`, `β_O` of the register, RAM and output members. -/
  β : ReadMember → F128
  /-- The rounds, which end at `(a_ram, r₄)`. -/
  rounds : OracleTranscript spec
  /-- The seven read values at `(a_ram, r₄)`. -/
  sent : ReadValues

/-- **The transcript of `memory.value`** on the configured rows.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:305-307` -/
structure UnreservedChainMessages.Value where
  /-- The coefficients `γ = (γ_v, γ_f)` of the RAM value and the final RAM. -/
  γ : Fin 2 → F128
  /-- The coefficients `β_reg`, `β_ram` of the register and RAM members. -/
  β : ValueMember → F128
  /-- The rounds, which end at `r₅`. -/
  rounds : OracleTranscript spec
  /-- The write address `rd_wa` of the destination register at `r₅`. -/
  rdWa : F128
  /-- The store flag at `r₅`. -/
  store : F128
  /-- The increment `inc` at `r₅`. -/
  inc : F128
  /-- The RAM address `ram_ra` at `r₅`. -/
  ramRa : F128

/-- **The transcript of the configured `memory.bytecode`** with a zero `Advice` claim, after the
halt check.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:106-117` -/
structure UnreservedChainMessages.Bytecode where
  /-- The term coefficients `γ_s`: 17 for the native terms, one for `Advice`. -/
  γ : BytecodeTerm ⊕ Unit → F128
  /-- The batching coefficient `β`. -/
  β : Unit → F128
  /-- The rounds, which end at the address point `a_bc`. -/
  rounds : OracleTranscript spec
  /-- The address claim `z_bc` at `a_bc`. -/
  z : F128

/-- **The transcript of `reduce.cycles`** on the plain RV64I cycle shape.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-109` -/
structure UnreservedChainMessages.Reduce (view : TableView admitted O)
    (mirror : MirrorSet admitted.widths) where
  /-- The coefficients `θ` of the reduced claims. -/
  θ : CycleCoefficients (plainRv64iShape mirror)
  /-- The coefficients `β_m` of the members. -/
  β : CycleBatchMember (plainRv64iShape mirror).familyCount.isSome → F128
  /-- The rounds, which end at the final cycle point `r₆`. -/
  rounds : OracleTranscript spec
  /-- The claimed values `C` of the trace columns at `r₆`. -/
  columns : Fin view.traceColumns → F128

/-- **The challenges of `open.columns`** on the path with no deferred family.
`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs:40-42` (one `π` per sheet bit),
`crates/binary-jolt-verifier/src/verifier/openings.rs:138-147` -/
structure UnreservedChainMessages.Opening (view : TableView admitted O) where
  /-- The sheet point `π`, one challenge per sheet bit, which folds the columns. -/
  π : Fin view.logTraceSheets → F128
  /-- The column point `ρ = (ρ₀, …, ρ₇)` over the 256 columns of a sheet. -/
  ρ : Fin 8 → F128

/-- **A full transcript of the tail with no M record, over any round specifications**: what
`memory.read`, `memory.value`, the configured `memory.bytecode`, `reduce.cycles` and
`open.columns` draw and receive, one field per stage in transcript order, with the rounds of each
stage following the given specification. `M.UnreservedTailMessages` fixes the specifications of
the RV64IM batches. The halt check before `memory.bytecode` draws and receives nothing.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-117` (the memory stages),
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-147` (`reduce.cycles`, `open.columns`) -/
structure UnreservedTailMessagesOn (readSpec valueSpec bytecodeSpec reduceSpec : OracleProtocolSpec)
    (view : TableView admitted O) (mirror : MirrorSet admitted.widths) where
  /-- `memory.read`: `τ`, `γ`, `γ_p`, `β`, the rounds and the read values
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`). -/
  read : UnreservedChainMessages.Read admitted readSpec
  /-- `memory.value`: the draws of `draw_ordered_challenges`, the rounds and the four values
  (`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs:305-307`). -/
  value : UnreservedChainMessages.Value valueSpec
  /-- The configured `memory.bytecode`: the draws of `draw_host_challenges`, the rounds and
  `z_bc`
  (`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::draw_host_challenges`). -/
  bytecode : UnreservedChainMessages.Bytecode bytecodeSpec
  /-- `reduce.cycles`: `θ`, `β_m`, the rounds and the column values
  (`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`). -/
  reduce : UnreservedChainMessages.Reduce admitted reduceSpec view mirror
  /-- `open.columns`: the sheet point drawn in `SheetFold::fold` and the column point
  (`crates/binary-jolt-verifier/src/verifier/openings.rs:138-147`). -/
  opening : UnreservedChainMessages.Opening admitted view

/-- **A full transcript of the verifier with no M record, over any round specifications**: what
the three front stages draw and receive, then the tail's (`M.UnreservedTailMessagesOn`), in
transcript order, with the rounds of each stage following the given specification and the cells
of `router.cycles` indexed by the routers `R`. `M.UnreservedChainMessages` fixes the
specifications of the RV64IM batches. The coverage check after `router.cycles` draws and receives
nothing.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189` (`spartan.outer`),
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-117` (the memory stages),
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-147` (`reduce.cycles`, `open.columns`) -/
structure UnreservedChainMessagesOn
    (outerSpec slotsSpec cyclesSpec readSpec valueSpec bytecodeSpec reduceSpec : OracleProtocolSpec)
    {t : ℕ} (R : CycleRouters O t) (view : TableView admitted O)
    (mirror : MirrorSet admitted.widths) where
  /-- `spartan.outer`: the draws of `draw_outer`, the rounds and `az`, `bz`, `cz`
  (`crates/binary-jolt-verifier/src/stages/spartan/lane/verify.rs::draw_outer`). -/
  outer : UnreservedChainMessages.Outer admitted outerSpec
  /-- `router.slots`: the draws of `draw_challenges`, the rounds and the five folds
  (`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:192-223`). -/
  slots : UnreservedChainMessages.Slots slotsSpec
  /-- `router.cycles`: the draws of `cycle_batch`, the rounds and the cells
  (`crates/binary-jolt-verifier/src/verifier/lanes.rs:692-708`). -/
  cycles : UnreservedChainMessages.Cycles cyclesSpec R
  /-- The tail: `memory.read`, `memory.value`, the configured `memory.bytecode`,
  `reduce.cycles` and `open.columns`
  (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-117`,
  `crates/binary-jolt-verifier/src/verifier/openings.rs:100-147`). -/
  tail : UnreservedTailMessagesOn admitted readSpec valueSpec bytecodeSpec reduceSpec view mirror

variable (native : NativeConfiguration admitted) (bitsOf : O.Data → BitTable admitted)
  (ctx : Routes.Context) (view : TableView admitted O) (mirror : MirrorSet admitted.widths)

/-- **A full transcript of the RV64IM tail with no M record**: `M.UnreservedTailMessagesOn` at
the round specifications of the RV64IM batches on the configured rows. The field `m.read` holds
what `memory.read` draws and receives, `m.value` what `memory.value` does, and so on, one field
per stage in transcript order.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:40-117`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-147` -/
abbrev UnreservedTailMessages : Type :=
  UnreservedTailMessagesOn admitted
    (readBatch admitted bitsOf native.pub).roundsSpec
    (valueBatch admitted bitsOf native.pub).roundsSpec
    (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec
    (cycleBatch view (plainRv64iShape mirror)).roundsSpec view mirror

/-- **A full transcript of the RV64IM verifier with no M record**: `M.UnreservedChainMessagesOn`
at the round specifications of the RV64IM batches on the configured rows, and the RV64IM cycle
routers. The field `m.outer` holds what `spartan.outer` draws and receives, `m.slots` and
`m.cycles` what `router.slots` and `router.cycles` do, and `m.tail` what the five stages of the
tail do (`M.UnreservedTailMessages`).
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185-189`,
`crates/binary-jolt-verifier/src/verifier/openings.rs:100-147` -/
abbrev UnreservedChainMessages : Type :=
  UnreservedChainMessagesOn admitted
    (outerBatch admitted bitsOf native.pub (rv64imRouteTensors ctx)).roundsSpec
    (zicclsmSlotsBatch (Γ := Unit) (unreservedSlotsNative admitted native bitsOf ctx)).roundsSpec
    (unreservedCycleBatch admitted native bitsOf).roundsSpec
    (readBatch admitted bitsOf native.pub).roundsSpec
    (valueBatch admitted bitsOf native.pub).roundsSpec
    (configuredBytecodeBatch native (rv64imAdvice native) bitsOf).roundsSpec
    (cycleBatch view (plainRv64iShape mirror)).roundsSpec
    (unreservedCycleRouters admitted native bitsOf) view mirror

end M

end BinaryJoltQed.Piop.Stages
