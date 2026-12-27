import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Absent

/-!
# What the verifier runs when RV64IM reserves no M record

A configuration with M whose opcode capacities are all zero has an M placement without a record
pointer: the pointer is present exactly when M has reserved ranks
(`crates/binary-jolt-arith/src/integer/placement.rs:368-371`). The statement then reports no
integer records (`crates/binary-jolt-verifier/src/statement/integer.rs:22-26`,
`has_integer_records`). This file records, step by step from the front to the openings, what the
verifier runs in that case, and compares it with the plain RV64I verifier (`Rv64i/Cert.lean`).

## The steps

1. **Integer front: nothing.** The prepared M statement has an arithmetic shape exactly when the
   placement has a pointer (`crates/binary-jolt-verifier/src/bitz/prepared.rs:365-370`). Without
   one, `verify_prepared_stream` returns the empty front
   (`crates/binary-jolt-verifier/src/bitz/front.rs:295-308`): no prime choice, no auxiliary
   commitment, no exponent check, no decoder piece, no auxiliary claim and no native endpoint
   (`front.rs:281-293`, `empty_front`). The front reads nothing and draws nothing.
2. **`spartan.outer`: the plain outer stage.** With no arithmetic shape the outer stream has no
   sparse prologue and no grinding nonce, and with an empty front it has no auxiliary member
   (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:396-425`). The remaining
   hosted members are the product rounds of the record entries, as on RV64I
   (`stream.rs:410-415`, `OuterShape`). It is the RV64I outer stage on the RV64IM lane relation:
   the configured public rows and the RV64IM routes.
3. **M registration: no gather.** `register_integer` still runs, since the configuration has M
   (`stream.rs:316-338`), and registers the coverage from the empty front's endpoints
   (`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:86-125`,
   `RegisteredCoverage::register`). The registered coverage is then dropped: the verifier keeps
   it only when the statement has integer records (`stream.rs:351-357`). So `router.slots` gets
   no M gather (`stream.rs:221-225`).
4. **`router.slots`**: the RV64I slot batch over the configured rows, with the gathers of the
   other families (products, Xbigint, Keccak, straddles) as on RV64I (`stream.rs:226-273`).
5. **`router.cycles`: the native batch alone.** The cycle shape registers the M reads only when
   the statement has integer records
   (`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs:265-273`), so no gather member
   is hosted. `router.cycles` sends `Advice(r₃)` only when a binary family, an M record, a port
   or a flag family is present (`crates/binary-jolt-verifier/src/proof/router_cycle.rs:100-110`,
   `LinkPresence::advice`); RV64IM with no record has none of them, so the cells are the
   eighteen RV64I cells on the configured rows.
6. **After `router.cycles`: the advice coverage with $\mathrm{count}_M = 0$.** The verifier
   prepares the M read plan only when it kept the coverage
   (`crates/binary-jolt-verifier/src/verifier/lanes.rs:701-705`). Without it the verifier reads
   no coverage contribution, draws no pointer certificate and no read coefficient, hands no M
   column claim on, and checks the advice coverage equation once with $\mathrm{count}_M = 0$
   (`lanes.rs:772-787`). With no `Advice(r₃)` and no port flag the residual is the constant
   zero, so the check always passes. This is `M.absentPostCyclesStage` at the zero residual
   (`M/Bridge/Coverage/Absent.lean`).
7. **`memory.read`, `memory.value`**: the RV64I stages on the configured rows.
8. **`memory.bytecode`: no advice consumer.** The bytecode stage connects the advice consumer
   only when `router.cycles` sent `Advice(r₃)`
   (`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:183-187`;
   `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:228-231`); without
   it every family lane claim is the constant zero
   (`crates/binary-jolt-verifier/src/claims/bytecode_read.rs:46-53`, `FamilyOccupancy::EMPTY`).
   There is no M record reduction to host.
9. **`reduce.cycles` and `open.columns`**: no M column claim (step 6), and the integer claims
   join the family claims only when they are nonempty
   (`crates/binary-jolt-verifier/src/verifier/reduce.rs:91-104`); the empty front leaves none.
   The auxiliary opening is absent, since the front committed no auxiliary oracle (step 1).

## Every stage before the openings

The block `M.unreservedChain` (`M/Unreserved/Chain.lean`) runs every stage that Rust runs before
the openings when the census reserves no M record. Rust's `verify_body`
(`crates/binary-jolt-verifier/src/verifier.rs:87-100`) reads the execution, which runs
`spartan.outer` (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:185`), the
integer registration whose coverage it then drops (`stream.rs:368-374`) and `router.slots`
(`stream.rs:248`). `verify_stages` (`verifier.rs:136-144`) then runs `router.cycles` and the
memory stages. In `router.cycles` no coverage is kept, so the verifier takes the branch that
checks the advice coverage equation with a zero M count and returns no reduction
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-783`). The memory stream runs
`memory.value` and `memory.bytecode`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:81`, `stream.rs:106`), and
`reduce.cycles` and the opening follow (`crates/binary-jolt-verifier/src/verifier/openings.rs:92`,
`openings.rs:108`). These are the
four `run` lines of the block, the tail holding the five stages from `memory.read`. The steps
that read no message and draw nothing (steps 1 and 3, and the product, Xbigint, Keccak and
straddle registrations, all empty here) have no `run` line. The opening of the trace commitment
is the oracle of `open.columns`, so the soundness of the WHIR opening is not in the block.

## Comparison with RV64I

The verifier is the RV64I stage sequence, `spartan.outer` to `open.columns`, with the checks
after `router.cycles` reduced to a check that always passes. It is not literally the RV64I chain
of `Rv64i/Cert.lean`, for two reasons visible in the Lean model:
* the stages read the configured RV64IM public rows (`NativeConfiguration.pub`, with `ADVICE` and
  `SUCCESS` rows) and the RV64IM routes, while `rv64iStage` reads `admitted.pub` and the RV64I
  routes, and its router stages (`routerSlotsDeferredStage`, `routerCyclesDeferredStage`) take
  no row parameter;
* `memory.bytecode` is the configured stage with a zero advice claim, not `memoryBytecodeStage`.

So the unreserved verifier is the RV64I verifier run on the configured rows and routes. In the
Lean model `M/Unreserved/Middle.lean` builds the middle from the RV64IM routers without the
`Advice` cell, and the implementation notes below list the configured form of each other stage.

## Implementation notes

**Registration draws nothing.** With every capacity zero, `AdviceLayout::new` returns no layout
(`crates/binary-jolt-arith/src/integer/advice.rs:76-78`), so the placement has neither advice
ranks nor a pointer (`crates/binary-jolt-arith/src/integer/placement.rs:138-155`) and
`RecordPlacement::log_records` is `None` (`placement.rs:373-377`). `RegisteredCoverage::register`
then takes the branch for no record exponent; with the empty front's empty endpoint list it builds
no gather and draws no membership challenge
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs:93-111`). The Lean transcript of step 3
is therefore empty, as Rust's is.

**The configured rows are not `admitted.pub`.** Under RV64IM the `SUCCESS` variant has selector
45, one above its selector 44 under RV64I, because `ADVICE` takes 44 whenever M is configured,
whatever the capacities (`crates/binary-jolt-arith/src/configuration.rs:122-129`,
`crates/binary-jolt-arith/src/configuration/port.rs:49-51`; `M.rv64imConfiguration_success`). The
smallest example is a program that does not panic: its final row is the `SUCCESS` halt
(`haltVariant false`), which sets selector 45 in the configured rows `NativeConfiguration.pub`
and selector 44 in `admitted.pub`. The model therefore cannot reuse the
RV64I stages that fix `admitted.pub`. No new row argument is needed: `router.cycles` is
`M.unreservedCyclesStage` on the configured rows, `memory.read` and `memory.value` take the rows,
and `memory.bytecode` is `configuredBytecodeEmpty`, the configured stage with a zero `Advice`
claim. `router.slots` is the one stage that needs more. With no arithmetic shape and no pointer the
M source list is empty (`crates/binary-jolt-verifier/src/bitz/prepared.rs:469-491`), so the slot
shape has no gather (`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs:60-102`) and Rust runs
the ordinary 17-round batch, not the prefix batch
(`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:90-99`), with the RV64IM route
tensors (`stream.rs:204-208`). A trailing row argument on `routerSlotsDeferredStage` cannot give
this, since its rows and routes come from `slotsDraw` and `slotsBatch` in `Router/Slots.lean`. The
configured form is `routerSlotsOrdinaryStage` over `M.rv64imSlotsNative`
(`Zicclsm/RouterSlots.lean`); `M/Unreserved/Slots.lean` builds it (`M.unreservedSlotsStage`) and
proves its route facts with no premise.

The path of `M/Bridge/Coverage/Empty.lean` (coverage kept, no pointer, a read-plan draw) is not
taken by this verifier: `stream.rs:351-357` keeps the coverage only with integer records, and
`lanes.rs:701-705` builds the read plan only from a kept coverage. Its read count `r` therefore
never arises; the path taken is the absent one, which is the empty path at $r = 0$ without the
draw (`M.EmptyView.emptyPostCyclesMStage_errBound_zero`).
-/
