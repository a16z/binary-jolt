# Spec: One declaration per sum-check batch

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-23                     |
| Status | proposed |
| PR          |                                |

## Summary

Binary Jolt proves eight core sum-check batches. Upstream Jolt's `#[derive(SumcheckBatch)]` declares each batch's native members once, but three facts about a batch sit outside that declaration and are written by hand in several places: the members that families add to the batch, the claims the proof carries for the batch and how they are grouped into transcript events, and the values the batch hands to later batches. The prover spells them as run-time queues and index ranges, the verifier as `dyn` member slices and sequences of wire reads, and the CUDA backend as a third copy. The copies drift in ways the golden proof bytes cannot show. Three such drifts have been observed, and each left the clear bytes unchanged: the prover and the verifier gave the `memory.read` port vectors different event identities, a send list lost the skip of an aliased `memory.value` cell, and the cycle router read its cells outside the verifier's value domain.

This spec completes each batch's declaration in the verifier crate. A batch implements one trait, `Batch`, on its prepared public data. The trait gives the batch's plan (the widths of its decoder reads and the actions and widths of its transcript events), its hosted members, an input hook, an output hook and its native terminal. Hosted members implement a second trait, `Hosted`. One engine runs every batch in the same order over any value domain and over either a proof stream or a decoded structured proof, and returns what the batch checked; the stage then finishes as it does today. Transcript bindings between batches get one shared identity function each. The prover's recorder takes its steps from the same plan, and the CUDA backend translates the plan into its device slots. Proof bytes, transcript calls, draws and first errors do not change.

## Intent

### Goal

Make the verifier crate's declaration of each core batch complete, and drive the verifier's reads, the prover's sends and the CUDA backend's writes from it through one engine and one recorder.

Terms used throughout:

- **Batch**: one sum-check over members that share its rounds and point. The core batches are `spartan.outer`, `router.slots`, `router.cycles`, `memory.read`, `memory.image`, `memory.value`, `memory.bytecode` and `reduce.cycles`.
- **Native member**: a field of the batch's `#[derive(SumcheckBatch)]` struct, with a symbolic relation. The native members' rounds form the **native block**.
- **Hosted member**: a member that a family adds to a core batch, with per-round degrees, an input claim and a terminal, but no symbolic relation. A batch with hosted members is a **host batch**. Hosted members of one kind form a **group**.
- **Shape**: the public facts that decide which groups are present, their member counts and widths. It comes from the admitted family descriptor and the checked statement only.
- **Plan**: for one batch and shape, the widths of the decoder reads and the actions and widths of the transcript events of the batch's input and output messages, with its round widths and exit, fixed before the batch's first read.
- **Event**: one `crates/binary-jolt-transcript/src/event.rs::EventId` with its action: `Send` (written and bound), `Absorb` (bound, not written) or `Skip` (neither).
- **Read**: one decoder read of consecutive proof fields. A truncated proof reports the absolute offset where the failing read starts.
- **Value domain**: an implementation of `crates/binary-jolt-verifier/src/domain.rs::StageDomain`. `ClearDomain` computes on field values.
- **Sink**: an implementation of `crates/binary-jolt-transcript/src/event.rs::Sends`. `ClearSends` returns each field unchanged and the recorder writes the returned fields.
- **Evidence**: where the engine takes rounds and fields from: a proof stream, or the decoded rounds and fields of a structured proof.
- **Weight** of a member: its coefficient times `BatchPrelude::member_output_scales` for that member at the batch point. The output scale already includes the factor `1 − r` of every coordinate outside the member's window.
- **Adjacent binding**: a transcript binding of proof values that sits between two batches, outside any plan (listed in [Bindings outside the batches](#bindings-outside-the-batches)).

### Invariants

| Invariant | Enforced by |
|---|---|
| Proof, key and transcript bytes do not change. | `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes` (13 frozen rows) and the rest of `proof_golden`. No fixture is regenerated. |
| A malformed proof fails with the same error, the same error chain and the same absolute offset as on `main`. | Reads follow today's decoder reads one for one; each batch keeps its error mapping; see [Validation and binding order](#validation-and-binding-order). The `tamper` suite, `crates/binary-jolt-prover/tests/tamper.rs::every_trace_and_static_wire_value_is_bound`, the named truncation tests and the new rejection cases. |
| Each batch's reads, event order, widths and actions have one owner: its plan. Each adjacent binding's identity has one owner: its identity function. | Type: the engine reads only through `Wire`, which follows the plan; the recorder walks the plan's steps; CUDA derives its slots from the plan; both sides call the same identity function at each adjacent binding. Test: the agreement test. |
| Event identities of the existing batch events reproduce what the prover emits today, except the four changes listed in [Event identities](#event-identities). | The agreement test's fixed expectations. |
| A plan depends on public data only. | Type: `Batch::parts` and `Batch::hosted` take only the prepared batch, which the stage builds from the shape and checked statement before any read; `Instance::new` attaches the stage, merged rounds and exit. |
| Group presence and member counts depend only on the shape, and no configuration moves a member to another batch. | Each host batch builds its member list from its shape in `Batch::hosted`; no public constructor takes another list. The prover checks its member list against the same shape before the batch writes. |
| The verifier checks one weighted sum of member terminals and never divides by a coefficient or output scale. | `domain.rs::Sum` in the engine; the deferral test moved to the engine. |
| For well-formed proofs of one shape, the verifier does the same domain work. Rejection may stop early. | The agreement test compares operation logs of two programs per shape. |
| The clear verifier's hot path makes a constant number of dynamic calls per hosted member, and none per field: the field loop neither dispatches nor allocates. | Static evidence dispatch, one field buffer per message, and the paired timing. |
| Admission is unchanged: the same rows are admitted, with the same limits and pinned geometry. | `Hosting` keeps its projection (see [Admission](#admission)); the pinned-geometry tests listed per slice. |
| The verifier lint set and guest closure hold; `binary-jolt-transcript` does not depend on the verifier and its `Sends` trait does not change; no existing crate depends on a ZK crate. | Clippy; `bash crates/binary-jolt-keccak/rv-census/check-guest.sh`; Cargo; `scripts/ci/check_zk_dependency_direction.py`. |

### Non-Goals

- Any zero-knowledge implementation (pads, a recording domain, a padding sink, hidden shape) or any assessment of the security of one.
- Changes to proof bytes, transcript bytes, the format epoch, admitted rows or the Lean proofs. Lean changes are limited to citation text, generator strings and regenerated tables.
- The Keccak GKR internals, the BitZ prime-field checks, the shared tick and the WHIR opening: they keep their own framing (see [Paths that keep their own framing](#paths-that-keep-their-own-framing)).
- Observing or transforming sends on a CUDA device run. Device routes take the clear sink only (see [CUDA](#cuda)).
- Upstream changes. This spec lists proposals; the local version lands first.
- A general expression language for derived cells. Each batch's hooks are ordinary Rust over the domain.
- CUDA kernels. Only the host-side translation of plans changes.

## Evaluation

### Acceptance Criteria

Each slice meets these for the batches and bindings it converts; the whole refactor meets them for all eight batches and the bindings of [Bindings outside the batches](#bindings-outside-the-batches).

- [ ] `proof_golden` passes with no fixture change on CPU. Slices that touch CUDA routes pass `mock-cuda` and the device tests the slice names, on a CUDA host.
- [ ] The `tamper` suite passes, and the truncation and offset tests named in the slice pass unchanged in their expected error and offset.
- [ ] The agreement test passes for every configuration in [Testing Strategy](#testing-strategy) that exercises the slice's batches.
- [ ] The slice's deletions are gone, and each converted batch has exactly one checking path: no `F128` path beside a domain path, no `_in` or `_with` twin, no `verify_hosted*` expansion for the batch, and no wrapper kept so an old name resolves.
- [ ] The paired timing of [Performance](#performance) passes on all four workloads.
- [ ] The pinned-geometry and admission tests listed in [Admission](#admission) pass unchanged.
- [ ] The Lean drift checks of `.github/workflows/binary-jolt-qed.yml` pass, the citation ratchet reports no new failure, and `crates/binary-jolt-keccak/rv-census/test/sites_test.py` passes with the slice's edits.
- [ ] `python3 -B scripts/check_doc_citations.py specs/zk-pads-and-residual.md` passes with the slice's edits.
- [ ] The guest audit (`bash crates/binary-jolt-keccak/rv-census/check-guest.sh <trusted-context.bin> <audit-directory>`) passes; any trap-baseline change is reviewed site by site.
- [ ] Clippy with the CI feature sets, `typos .`, the style, layout and spec checks, and `scripts/ci/check_zk_dependency_direction.py` pass.
- [ ] The slice's added test lines stay below its added production lines, both measured from the diff, support code included.

### Testing Strategy

**The agreement test** (keep class (c), ground-truth invariant) lives in `crates/binary-jolt-prover/src/prover/tests/plan_agreement.rs`, beside the existing send tests, so that it can call the private `prove_typed`. Slice 1b adds it with the `memory.image` row, and every later slice must pass it and adds rows for its batches and bindings. During the migration the test selects the converted stages on both sides: the prover's sink checks only the selected stages' events and passes every other effect through unchanged, and the verifier's logging domain does the same. For each configuration and each chunk it:

1. Proves with the prover's sink wrapped in a fresh `event.rs::Checked` per chunk over the expected list of the selected batches (each plan's events: inputs, rounds, exit, outputs) and adjacent bindings, in transcript order, and calls `Checked::finish` so that a missing tail or an unused event fails. A fresh `Checked` per chunk is needed because `Checked::new` rejects a duplicate identity and stages recur across chunks.
2. Verifies the same bytes with a logging domain over `ClearDomain`, with a fresh receive cursor per chunk. For each `receive` in a selected stage, the log compares the received identity with the next expected `Send` identity, then checks that exactly `width` private fields follow before the next receive. At the end of the chunk it checks that the expected `Send` list is used up.
3. Checks fixed expectations at boundaries where a common omission would be silent, with the actual field values and positions, not only the identities: the router-cycle input events `Skip` 5 then `Skip` 1 and the nine output events of a Zbc program (listed under [`router.cycles`](#routercycles)); the first-Inc-owner cases (native, flag link, class link) and the flag counts; both straddle families and store alone; the slot input `Skip` widths 1 then 5; the reduction input `Skip` widths 4 then 1; the `memory.value` reuse event and port event; separate `memory.read` RA and WA events; and the `spartan.outer` work counts (24 reads, 1 product, 1 check) of the fixture behind `verifier/outer.rs::outer_work_depends_only_on_shape`, which stays beside the engine with its transcript equality and returned `az`. An identity comparison alone cannot catch a wrong source cell that all three implementations share; the field values can.

   Reuse checks (slices 2 and 4) compare the typed projection that the output hook builds with independently named source fields. Every private input of the test domain carries a distinct value, or a unique ordinal that clones keep, and the test compares those values or ordinals at every reused position: Store against Inc, the register pair, every Inc owner and the second straddle family's pair. Equal values in two source cells, or a fresh handle with the same value, would otherwise pass, and a sink cannot see a reused value, because `Sends::skip` receives only the identity. The conflicting structured-copy rejection stays. A synthetic stress builder is not a model for these rows: one that coalesces adjacent skips turns a link-free Zbc input into one skip of six where the plan has five then one, and one that gives Inc to the first link when both straddle families are present contradicts the Inc owner rule. Slice 4 builds its rows from the production shape cases (the joined gather rule, the Inc owner rule and the `router.cycles` parts).
4. Proves again with the offset sink, which adds the existing deterministic, distinct, nonzero per-lane offset (`crates/binary-jolt-prover/src/prover/tests/sends.rs::offset`) to every field it sends in the selected stages, and verifies with the inverse domain. The proof must verify only through the inverse domain, and clear replay must fail when the selected stages sent at least one field. Distinct offsets catch two swapped fields, which a uniform offset cannot.
5. Compares the operation logs (operation kinds, public dimensions and positions; no values or challenges) of two programs with the same checked dimensions, partition occupancy, continuation role and schedule.
6. From slice 8, runs one configuration end to end with an opaque value: a test domain whose `Value` is a newtype with no extraction, arithmetic or equality outside the domain (see [Values carried between batches](#values-carried-between-batches)). Before slice 8, each converted stage entry must compile with that domain.

Configurations, each at the smallest `log_T` that reaches the stated shape (the test asserts that the shape was reached): public and committed RV64I; RV64IM; Xkeccak alone (hash gathers in `router.slots`, no joined gather in `router.cycles`); Zicclsm straddles with no port provider (exit of width 2); load straddles only; store straddles only; Xgf128 with pair reads; Zbc; Xbigint; mask 63 (`Configuration::ALL_ON.with(Addon::Xbigint)`); a hosted member over zero variables; final RAM present and absent; a growth row (deferral); advice; and a continuation with first, middle and last chunks (snapshots).

**New rejection cases** (keep class (e)), each a variant of an existing fixture, added with the batch it exercises:

- *Structured refused draw* (slice 1b). A structured `memory.image` proof whose transcript refuses the coefficient draw fails with `TranscriptRejected`, through `VerifierError`'s conversion, as today.
- *Structured replay failure* (slice 1b). A structured `memory.image` proof whose rounds pass admission but fail replay (a correctly sized, wrong nonce where grinding applies) reports the reduction failure under the label `MemoryImageBatch`, as upstream `verify_clear_with` does today.
- *Structured double fault* (slice 2). A structured `memory.value` proof with a wrong port length and a malformed round reports the port-length error, which today's eager check raises first; a second variant with a conflicting alias copy and a malformed round reports the round error, because aliases are checked after the rounds.
- *Split-read truncation* (slice 4). A router-cycle proof cut inside `access_kind` reports the offset where the five-field read starting at `shift_kind` begins, although those five fields belong to two events.
- *Second straddle cut* (slice 4). A proof with both straddle scalars, cut inside the second, fails before any cycle input is bound: the transcript state equals the state before the batch's inputs.

**CUDA.** Each converted route gets a `mock-cuda` unit check, which needs no GPU: the route's translated input and output ranges and its replay predicate must equal what the plan's steps give, including the device-only straddle Inc slot of `router.cycles`. The existing CPU byte-parity tests of each route stay the device evidence. Device tests are listed in three kinds: device tests, which must show a positive device work counter; emulation tests; and intended-fallback tests, which must show the expected fallback. For example, `backend/router/tests.rs::device_carryless_host_gather_matches_cpu_router_bytes` expects zero device cycle work, and the host reduce tests are not device evidence.

**Admission boundary.** No admitted row has 144 front-end members. `admission/descriptor/continuation/advice/tests.rs::fully_occupied_frontend` checks the role-adjusted count of 140 (`MAX_FRONTEND_MEMBERS − 4`) and stays. Slice 4 adds synthetic checks of `proof/resources.rs::frontend_wire_bound` at 144 members (accepted) and 145 (rejected), without claiming an admitted row.

**Existing tests that stay unchanged in content**: `proof_golden`, `tamper` and the PR suites `verifier`, `wire` and `tamper` (`scripts/ci/run_binary_proof_tests.py`), `mock-cuda`, the verifier library tests with `test-utils`, the transcript `event.rs` tests, `binary-jolt-lean-gen`, and the tests each slice names as kept. `a_member_over_zero_variables_has_no_rounds`, which tests `HostSchedule`, moves to the engine tests (`crates/binary-jolt-verifier/src/stages/engine/tests.rs::a_member_over_zero_variables_has_no_rounds`) in slice 7.

**Moved tests**: `invalid_native_window_leaves_channel_unchanged` gets an engine copy in slice 1b for a native window that overflows (unchanged stream position and transcript); slice 3 adds the hosted case, a two-round hosted member beside a one-round native batch. The old copy goes in slice 4 with `HostInput::new`, which it calls, because the two engine copies carry its assertion. `standalone_prelude_checks_member_rounds` moves its round-bound checks to the engine's hosted-only branch in slice 7 and goes there with `standalone_prelude`, which it calls. `stages/reduce/cycles/family/tests.rs::the_closure_follows_the_branch_and_its_residual` moves with `FamilyMember::closure` to the new closure in slice 7 and keeps its wrong-branch, missing-residual and short-point failures. `a_deferring_member_receives_its_weighted_share_as_residual` and `zero_degrees_and_empty_native_batches_are_refused` move to the engine in slice 7. `standalone_rejects_bad_schedules_before_absorbing_claims` becomes an engine test with the same assertions in slice 6, before `verify_merged` goes.

**The four tests in `crates/binary-jolt-prover/src/prover/tests/sends.rs`**:

| Test | Today | Slice and new form |
|---|---|---|
| `offset_sends_verify_only_with_the_offsets_removed` | `zbc_tape`, `Unpad` domain, `TapeBackend` overrides | Slice 1b proves through the CPU sink backend with its sink and deletes the overrides; slice 5 replaces it with the agreement test's Zbc row, keeping the fixed expectations of step 3 and the `offset` schedule, and deletes `zbc_tape`. |
| `offset_prefix_exit_is_written_and_bound_once` | `with_sends(..).send_inputs(1..2).derived_outputs(0..1)` and `HostedRecorder::stream` on a synthetic batch | Slice 1a rewrites it over a hand-written step list (one `Absorb`, one `Send`) with the same expected lane cursors `[0, 0, 1, 1, 3, 6, 7, 7]`. |
| `failed_exit_share_leaves_no_exit` | `StreamRecorder::new`, expects `ZeroDegreeBound` | Slice 1a rewrites it over a step list; it still expects no partial exit. |
| `offset_cycle_links_straddle_a_gather` | `cycle_layout`, `alias_outputs([1, 3])`, `sends_inc` | Slice 1a uses the cycle step builder; slice 4 uses the `router.cycles` plan. |

Proof and key bytes do not change, and no wire fixture is regenerated.

### Performance

No regression beyond these bounds, measured for each slice against its base commit and once at the end against the base taken before slice 1a (small regressions compound):

- **Build.** Build base and head with `cargo bench --locked -p binary-jolt-bench-prod --features test-utils --bench real_programs --no-run`, and again without `--features test-utils` for `rv64i-public` (the feature changes that workload's admission tier). Use the same compiler, features and profile for both arms (the release profile applies: fat LTO, debug 1). On x86_64, set `RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"` for both arms. The paired runner refuses arms whose build settings differ.
- **Workloads.** `all-features-fixture` at `--log-t 20`, `22` and `24`, and `rv64i-public` at `--log-t 20`, each with `--threads 8`.
- **Warm-up.** Run one pair per workload first and discard it. Each sample is a fresh process.
- **Run.** From the head checkout: `cargo bench --locked -p binary-jolt-bench-prod [--features test-utils] --bench real_programs -- --profile <workload> --log-t <n> --threads 8 --samples 24 --against "$base_exe" --base-commit "$base_sha" --json <out>.json` (12 samples at `--log-t 24`). The runner alternates which arm goes first.
- **Ratios.** The proving ratio is the geometric mean over `sample_index` of head `prove_ns` over base `prove_ns`, which the runner prints. Compute the verification ratio the same way from `samples[].metrics.verify_ns` in the JSON.
- **Thresholds.** Proving ratio at most 1.015 and verification ratio at most 1.02 on every workload, with `verified` true and `proof_sha256` equal between the arms in every sample. A workload that fails is rerun once with the same sample count, and the bound applies to the geometric mean over the pooled pairs of both runs.

Two risks are known. In the shared fat-LTO benchmark binary, prover edits have changed LLVM's inlining of verifier helpers (`PhaseCursor::draw`, `LaneKeccak::absorb` and `squeeze`), costing about 2% of verification with equal proof bytes; `#[inline]` at those helpers fixed it. Measure that first when verification moves. A plan is a few small vectors per batch per proof, built once before the batch; the prover's sink type adds monomorphized copies of the CPU drivers only for the sinks a build uses.

## Design

### Architecture

Every name in this section without a file path is proposed. Every item cited with its file path exists on `main`.

#### Where the declaration lives

**Decision: in `binary-jolt-verifier`, in two new modules, `stages/wire.rs` (the plan) and `stages/engine.rs` (traits and engine).** The prover already expands its stage drivers from the verifier's `<batch>_members!` callbacks (`crates/binary-jolt-prover/src/stages/mod.rs::impl_binary_stage_prover`), and CUDA depends on both. The prover and CUDA read the plan through public exports of these modules; an item is public only where the prover, CUDA or an integration test uses it. `binary-jolt-transcript` keeps only the event types it has today and does not depend on the verifier, and the ZK common crate can still name events through `EventId` and `Action`.

#### Plans

A plan describes each message twice: as the widths of its decoder reads in proof order, and as the actions and widths of its transcript events in transcript order. The two lists are independent: one read may supply several events, and one event may take fields from several reads. The `Send` events take the read fields in order; a `Skip` writes and binds nothing and reads nothing.

```rust
pub struct Part {
    /// Widths of the decoder reads, in proof order.
    pub reads: Vec<usize>,
    /// (action, width) of each event, in transcript order.
    pub events: Vec<(Action, usize)>,
}

pub struct Plan {
    stage: &'static str,
    inputs: Part,
    rounds: Vec<usize>,
    outputs: Part,
}

impl Plan {
    pub(crate) fn new(stage: &'static str, inputs: Part, rounds: Vec<usize>,
                      outputs: Part) -> Result<Self, VerifierError>;
    pub fn inputs(&self) -> &Part;
    pub fn outputs(&self) -> &Part;
    /// Every event of the batch with its action, in transcript order.
    pub fn events(&self) -> impl Iterator<Item = (Action, EventId<'static>)> + '_;
}
```

Slice 5 adds the exit, `exit: Option<(usize, usize)>` (the number of rounds before it, and its width), as a field of `Plan`, set by `Plan::with_exit` on a plan that `Plan::new` built, so that the six plans without an exit keep their call.

`Plan::new` rejects, with `StageClaimSumcheckFailed { stage, reason: "invalid batch plan: …" }`: a round of width zero; an empty read or event; an `Absorb` event outside a hosted-only plan (see [Standalone family checks](#standalone-family-checks)); and sent widths that do not cover the reads exactly. `Plan::with_exit` rejects, with the same error, an exit of width zero, before the first round or after the last. An event of width zero is not declared: an empty optional run is omitted.

`Plan::events` yields the input events, then one event per round with the exit inserted before the round that follows it, then the output events. The batch gives only its two parts (`Batch::parts`); `Instance::new` attaches the stage label, the merged round widths and the exit. A batch therefore cannot pair its parts with another schedule.

A reused cell (an alias of a cell elsewhere in the batch) is a `Skip` in the events and has no read. The plan does not record its source: the output hook that builds the batch's typed outputs places the reused value once, from the source cell it already holds. The agreement test checks the reused values field by field (step 3), and no other code needs the source.

#### Event identities

For a batch claims event, `stage` is the batch label, `message` is `Input`, `Output` or `Exit`, `member` is the number of cells before the event in its message (skipped cells included), `occurrence` is 0, `encoding` is `Encoding::Claims` and `width` is the event's cell count. Round events keep `(Round, member 0, occurrence = round index, ScheduledRound, width = round width)`, and round indices stay continuous across the prefix exit. This is how `crates/binary-jolt-prover/src/recorder.rs::Sender` computes identities today, with one grouping rule that each plan follows: native inputs form one event, adjacent hosted inputs with the same action form one event, and the output message (native and hosted cells together) is cut into maximal runs of one action. A skip run may therefore cover cells of several members, as in the Zbc router-cycle run at position 18 that covers a Memory cell and three Compare cells.

Four batch events are new, three sends and one skip, and each is intended. Each of the three sends gives the sink a vector that today reaches the transcript outside it. The skip gives the sink only its identity, because `Sends::skip` receives no fields. None changes a byte:

- `memory.read`: `(Send, Output, 6 + 4p + o, a)` for the RA port vector and `(Send, Output, 6 + 4p + o + a, w)` for the WA port vector. Today the prover writes and binds both outside the recorder. These two are an exception to maximal runs: they stay separate from each other and from the native run before them, one event per supplier vector.
- `memory.value`: `(Skip, Output, 4 + 2p, 2)` for the RAM member's Store and Inc cells, which reuse the register member's and carry no fields, and `(Send, Output, 6 + 2p, w)` for the WA port vector. Today the reuse is filtered out before the recorder and the port vector is written outside it.

Every other existing batch event keeps its identity, and the agreement test pins the boundaries where an omission would be silent. The adjacent bindings gain identities as well; [Bindings outside the batches](#bindings-outside-the-batches) lists them.

#### The engine

The engine is one function, `verify`, generic in the batch, the value domain and the evidence. It returns what the batch checked; the stage entry then finishes the stage (later draws, registrations, hand-offs) exactly where it does today. A batch implements `Batch` on its prepared public data:

```rust
pub trait Batch<D: StageDomain>: Sized {
    const STAGE: &'static str;
    type Inputs;
    type Points;
    type Outputs;

    /// The native members' degree schedule and windows, relative to the native block.
    fn prelude(&self) -> Read<BatchPrelude<F128>>;
    /// The input and output parts of the plan.
    fn parts(&self) -> Read<(Part, Part)>;
    /// The hosted members in member order, built from the batch's shape.
    fn hosted(&self) -> Read<Members<'_, Self, D>> { Ok(Vec::new()) }
    /// Reads, validates and decodes the whole input message; returns the
    /// typed inputs and the native input claims in member order.
    fn inputs<E: Evidence<D>>(&self, wire: &mut Wire<'_, D, E>)
        -> Read<(Self::Inputs, Vec<D::Value>)>;
    /// The opening points at the native point, before any output is read.
    fn points(&self, native_point: &[F128]) -> Read<Self::Points>;
    /// Reads, validates and decodes the whole output message.
    fn outputs<E: Evidence<D>>(&self, wire: &mut Wire<'_, D, E>,
                               inputs: &Self::Inputs, points: &Self::Points) -> Read<Self::Outputs>;
    /// The native members' final claims in member order, without weights.
    fn native_terminal(&self, outputs: &Self::Outputs, points: &Self::Points,
                       domain: &mut D) -> Read<Vec<Sum<D::Value>>>;
    /// The error of a failed batch equation.
    fn mismatch(&self) -> BinaryJoltVerifierError { TerminalMismatch { batch: Self::STAGE } }
}

/// One hosted member. Members are listed in member order.
pub trait Hosted<D: StageDomain, I, O> {
    fn degrees(&self) -> &[usize];
    /// The member's input claim, from the batch's checked inputs.
    fn input(&self, inputs: &I, domain: &mut D) -> Read<D::Value>;
    /// The member's final claim at `point`.
    fn terminal(&self, outputs: &O, point: &[F128], domain: &mut D) -> Read<Sum<D::Value>>;
}

pub type Members<'b, B, D> =
    Vec<Box<dyn Hosted<D, <B as Batch<D>>::Inputs, <B as Batch<D>>::Outputs> + 'b>>;

pub struct Endpoint { pub point: Vec<F128>, pub weight: F128 }

pub struct Checked<I, O, P> {
    pub inputs: I,
    pub outputs: O,
    pub points: P,
    pub batch_point: Vec<F128>,
    pub native_offset: usize,
    pub endpoints: Vec<Endpoint>,
}

pub struct Instance<'b, B: Batch<D>, D: StageDomain> { /* batch, hosted, prelude, schedule, plan */ }
impl<'b, B: Batch<D>, D: StageDomain> Instance<'b, B, D> {
    pub fn new(batch: &'b B) -> Read<Self>;
    pub fn plan(&self) -> &Plan;
}

pub fn verify<B: Batch<D>, D: StageDomain, E: Evidence<D>>(
    instance: Instance<'_, B, D>, evidence: &mut E, domain: &mut D)
    -> Read<Checked<B::Inputs, B::Outputs, B::Points>>;
```

`Read<T>` is `Result<T, BinaryJoltVerifierError>`. The prefix mode (slice 5), deferral (slice 7) and hosted-only batches (slice 3) extend these items in the slice that first uses them, and the plan's exit arrives with the prefix mode; [Prefix mode](#prefix-mode), [Growth deferral](#growth-deferral) and [Standalone family checks](#standalone-family-checks) give the additions.

**The checked constructor.** `Instance::new` is the only way to pair a batch with its hosted members and its plan, and it takes only the batch. It takes the native prelude from `Batch::prelude` and the members from `Batch::hosted`, builds `HostSchedule::new` from the native rounds and the hosted degrees, shifts each native window by the schedule's native offset (with overflow and bound checks), places each hosted member at the tail of the batch, and builds the plan from `Batch::parts` with the merged round widths. Errors raised here are `StageClaimSumcheckFailed { stage }`, or the error of `HostSchedule` unchanged, and come before any read or bind.

**The evidence.**

```rust
pub trait Evidence<D: StageDomain> {
    type Transcript: FieldTranscript<F128>;
    fn transcript(&mut self) -> &mut Self::Transcript;
    /// Appends the next `width` sent fields to `fields`.
    fn fields(&mut self, width: usize, fields: &mut Vec<F128>) -> Read<()>;
    /// Checks the round evidence against the batch before any input is bound.
    fn admit(&self, _batch: &BatchPrelude<F128>) -> Read<()> { Ok(()) }
    /// Binds the input message's sent fields.
    fn bind_inputs(&mut self, fields: &[F128]) { append_output_values(self.transcript(), fields) }
    /// One coefficient draw.
    fn draw(&mut self, stage: &str) -> Read<F128>;
    fn rounds(&mut self, stage: &'static str, schedule: &DegreeSchedule,
              claim: D::Value, domain: &mut D) -> Read<(Vec<F128>, D::Value)>;
    /// Rejects unused rounds or fields.
    fn exhausted(&self) -> Read<()> { Ok(()) }
}
```

- `Channel<'a, S, T>` implements `Evidence<D>` for every source `S`, transcript and domain: the memory stream, chunk replay and the proof body share one implementation. `fields` decodes one span into the caller's buffer and reports the read's own start offset (a proposed `Stream::fields_into` beside `Stream::vector`, which reserves without a second allocation); `rounds` is `Channel::reduce_rounds_in`; a refused draw is `StageClaimSumcheckFailed { stage }`, as today's stream paths map it. `admit` and `exhausted` do nothing: the stream stays lazy, and a truncated proof fails at the read that runs out.
- `Decoded<'p, T>` holds a framing, a transcript, one structured round proof and the sent fields in plan order, and implements `Evidence<ClearDomain>` only, because structured proofs are clear. It compiles under `test-utils` and, from slice 2, under the verifier's `prover` feature too, because the CUDA self-checks are production callers; the image structured entry and its admission helper stay `test-utils` only. The caller chooses the framing when it constructs `Decoded`, and each framing keeps today's structured conventions and errors for its callers:
  - *Upstream framing* (`memory.image`): `admit` runs the one structured round admission, `stages/mod.rs::admit_rounds`, with its `binary-round-admission` label, which is exact because the image schedule is uniform; `bind_inputs` appends each field as a singleton `append_values`, as upstream `ClearSumcheckRecorder::absorb_input_claims` does; a refused draw converts through `VerifierError`'s `From` to `TranscriptRejected`; `rounds` runs `RoundEvidence::reduce` once and labels a failure with the upstream batch label (`MemoryImageBatch` for `memory.image`, which the derive forms by stripping `Sumchecks`).
  - *Hosted framing* (the structured callers of today's `verify_hosted*` expansion, from slice 2): `admit` validates the rounds with `RoundEvidence::validate` against the batch's own merged degree schedule, never a uniform one, as `crates/binary-jolt-verifier/src/stages/engine.rs::Decoded` does; `bind_inputs` appends each input with a scalar `append`; admission, a refused draw and a replay failure report `StageClaimSumcheckFailed { stage }`, as the old `stages/hosted.rs` driver did. Hosted schedules are not uniform from slice 3: `tests/e2e/outer_schedule/hosted.rs` proves a schedule with a width-one round and a round wider than the native maximum, which `admit_rounds` would reject. Where today's path prepares the native input claims (`native_claims`, which can fail) before admission, the caller prepares them before it calls the engine and the `inputs` hook returns them, so that the first error does not change. A caller that has already admitted the rounds marks the framing as admitted, and `admit` then does nothing (structured `router.slots`, slice 5).
  - Both framings: `exhausted` fails with `ProofDecodeError::ProofShape` if the rounds were not taken or a field was left. The stream labels do not change.

Each structured caller keeps its eager checks on its typed claims, at today's point and with today's error mapping, before it flattens the sent fields into `Decoded`. A structured caller that supplies two copies of an aliased cell keeps both originals in its prepared batch and passes a separate flattened view to `Decoded`; the output hook compares the copies at the point where today's `proof.rs::batch_geometry` expansion calls `validate_aliases`, after the rounds. For example, the conflicting copies in `tests/e2e/memory/value.rs::value_batch_rejects_inconsistent_points_aliases_and_initial_ram` are still rejected by the typed alias check, and a malformed round in the same proof is reported first, as today.

**The wire.** A hook reads through `Wire`, which the engine lends it for one message:

```rust
impl<'w, D: StageDomain, E: Evidence<D>> Wire<'w, D, E> {
    pub fn domain(&mut self) -> &mut D;
    /// Reads the next span, which must have `width` fields, without decoding it.
    pub fn read(&mut self, width: usize) -> Read<&[F128]>;
    /// Decodes the next `width` read fields. The domain receives each sent
    /// event's identity before the first of its fields.
    pub fn decode(&mut self, width: usize) -> Read<Vec<D::Value>>;
    pub fn decode_array<const N: usize>(&mut self) -> Read<[D::Value; N]>;
}
```

Raw reads, domain decoding and transcript appends are three separate steps. `Wire` keeps one buffer per message, sized from the plan, into which every read appends; `read` returns a slice of it. Where the plan's read widths depend on the shape, the reservation uses a checked sum of the widths and a fallible reservation that reports `ProofDecodeError::Length`, never an infallible `with_capacity`. `decode` and `decode_array` share one per-field decoding step, and `decode_array` decodes into the array without a heap temporary. A hook reads raw fields, validates them as today's code does, then decodes them; the domain sees `receive` once per `Send` event, before that event's first field (an advancing event cursor, never a rescan), and one `private` per field. After the hook returns, the engine checks that every read was made and decoded, and binds the buffer at the point given below. A read whose width differs from the plan's next read, a decode past the reads, and a message whose reads are not all made and decoded fail with `StageClaimSumcheckFailed`. These checks cannot catch two reads of equal width taken in swapped order, or a hook that swaps fields of equal width; the field values of the agreement test (step 3) catch those.

**The order.** `verify` runs these steps, which the per-batch tables refer to by number:

1. **Admit**: `Evidence::admit` with the merged prelude.
2. **Inputs**: `Batch::inputs` reads, validates and decodes the whole input message, and returns the typed inputs and the native input claims.
3. **Bind inputs**: `Evidence::bind_inputs` over the input buffer.
4. **Hosted input claims**: each hosted member's `input`; the claim count must equal the prelude's members.
5. **Coefficients**: one draw per member, native members first in canonical order, then hosted members in member order, each after the diagnostic record of its input claim (`claim.input`). The running claim is the coefficient-weighted sum of the input claims.
6. **Rounds**: the diagnostic round marker, `Evidence::rounds`, then the diagnostic record of the reduction.
7. **Points**: `Batch::points` at the native point.
8. **Outputs**: `Batch::outputs` reads, validates and decodes the whole output message.
9. **Terminal**: inside the `RowPhase::Terminal` span of the node-row profile, which ends after the check and before step 10, the engine computes each member's weight; `Batch::native_terminal` gives the native terms; before it pairs any term with a weight, the engine checks that the native terms plus the hosted members equal the weights (`terms.len().checked_add(hosted.len()) == Some(weights.len())`, failing with `StageClaimSumcheckFailed`), so that a hook returning too many native terms cannot shift the weights and skip a hosted terminal; each hosted member's `terminal` at its own tail point, with the weights after the native ones, gives the hosted terms; the engine sums the terms with their weights, records `claim.expected`, and checks the sum against the final claim. A failure maps through `StageDomain::error` to `Batch::mismatch`.
10. **Bind outputs**: the output buffer, per field. No draw falls between step 9 and this bind.
11. **Exhausted**: `Evidence::exhausted`.
12. **Return** `Checked`: the inputs, outputs and points, the batch point and native offset, and every hosted endpoint (point and weight).

The stage does everything before step 1 (its upstream checks, its draws before the batch, and `Instance::new`) and everything after step 12 (later draws such as `static_columns`, registrations and hand-offs), at today's points. The diagnostic records are today's `test_utils::dump` and node-row profile calls of `stages/hosted.rs`, at the same steps.

#### Windows and weights

Only hosted members are tail-aligned. Native windows come from the batch's prelude, relative to the native block, and the engine shifts the block as a unit. So the short final-RAM member of `memory.read` keeps the first address coordinates (`stages/memory/read/ram_output_check.rs::point_offset` is zero), as `proof.rs::native_prelude` and `crates/binary-jolt-verifier/src/stages/engine.rs::Instance::new` arrange.

A member's weight is `ρ_j · s_j`, where `ρ_j` is its coefficient and `s_j` is `BatchPrelude::member_output_scales` for that member at the batch point. Under zero extension the output scale already multiplies `1 − r` over every coordinate outside the member's window; there is no second idle factor. The engine computes the weights once, in step 9, and the batch's `native_terminal` returns unweighted terms: no batch handles weights.

#### Validation and binding order

The engine keeps today's validation and binding times:

- **Inputs before any bind.** A batch's whole input message is read before any input is bound (step 2 before step 3). This is today's order in `router.cycles` (`CycleInputs::read` reads the link vector and both straddle scalars before `begin_in` binds), and it holds for every batch.
- **Native validation and hosted reads keep today's order per batch.** `spartan.outer` validates the native triple before the sparse reads, and `memory.bytecode` validates native shape and aliases (and evaluates public columns or reads committed ones) before the hosted outputs, as `AddressInputs::reduce_in` does. `router.cycles` reads the ports, the gather fields and the straddles and builds their views before native shape and alias validation, as `verifier/lanes.rs::cycle_batch` does today. `router.slots` validates aliases on the raw fields before it decodes them.
- **Structured callers stay eager where they are eager today; the stream stays lazy.** Structured callers keep their eager checks (port lengths, cycle presence, image output shape) before the stage's draws; alias checks run in the output hook, after the rounds, as today; `Decoded` admits rounds in step 1, except where the caller admitted them before its draws (structured `router.slots`); the stream reports truncation at the read that runs out.
- **The error chain.** A malformed round can be a wire error; `verifier/reduce.rs::in_batch` keeps passing those through unwrapped, and `verifier/commitments/stream.rs::read_body` keeps passing Integer errors from outer preparation through unwrapped. Offsets are absolute and unchanged, because the reads are today's reads.

#### Prefix mode

Seven batches, and `router.slots` without gathers, use the engine as above. A slot batch without gathers uses ordinary native rounds and rejects a memory exit, as today. Slice 5 adds the prefix mode for `router.slots` when any gather is present:

- **Interface.** `Batch::mode` (default ordinary) returns `Mode::Prefix { shape: ExitShape, members, degrees }`; `Instance::new` then requires exactly `members` gathers from the shape and no hosted member, builds `PrefixExit::new` from the native schedule and the gather degrees (its errors pass through unchanged), attaches the exit to the plan, checks that the plan's exit width equals `ExitShape::width`, and admits with `PrefixExit`'s merged degrees. `Evidence` gains `prefix` (`Channel::reduce_prefix_in`, which reads head, exit and tail in one call; `Decoded` rejects it, since no structured slot proof has gathers). `Checked` gains the prefix result: α, the exit claim, the port exit and the residual. `PortExit`, `ExitShape` and `PrefixExit` are today's types in `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs` and `stages/hosted.rs`.
- **Mix.** The engine draws the native coefficient, then one α shared by all gathers (today `crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`). Gathers have no coefficient of their own; the batch's gather hook gives the gather claims in shape order, and α times each is added to the claim.
- **Head.** Six head rounds at degree 2 (`GATHER_DEGREES = [2; WORD_BITS]`), in which the native member and every gather take part.
- **Exit.** One exit event after the head, `(Send, Exit, 0)`, whose width `ExitShape::width` gives: 1 (`c_native`), or `2 + increments` (`c_native`, `c_mem`, then one delta per ported Xbigint class and Keccak partition) when memory is set. Memory is set when a port provider exists or any straddle is present. A straddle-only program therefore sends `[c_native, c_mem]`. The exit is read and bound per field inside `reduce_prefix_in`.
- **Tail.** The remaining native rounds carry the native member only.
- **Terminal.** Only the native terminal is checked. Gathers have no terminal and no output.

After the engine returns, the slot stage checks `x[..6] == r_bit` and packages the prefix result into a typed continuation (proposed `PrefixContinuation<V>`, replacing `crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending`), which `router.cycles` consumes. The continuation keeps `Pending`'s rules, and its arithmetic stays where it runs today. The trace share is the prefix residual plus `c_mem` plus all deltas. The α shares split into integer, binary, Xbigint, hash and straddle-scalar parts; for straddles the constructor validates one trace/RAM pair per family and keeps only the trace entry for the scalar gather (today `Pending::split` takes `step_by(2)`), while the RAM entry belongs to the port path. The trace share goes to Xbigint if present, else the last binary product, else integer, else the straddle scalar; the hash share is zero. The adjusted residual arithmetic and the no-source check (with no trace source and a nonzero adjusted residual, `ProofDecodeError::ProofShape`) stay at the start of `RouterSession::read_cycles`, outside `in_batch` and before the cycle plan, where a failure is not attributed to `router.slots`; the size and missing-gather checks of `Pending::check_gathers` run inside the cycle call, as today.

The joined cycle gather of `router.cycles` is present exactly when an M, binary product, Xbigint or straddle-scalar source is present. Keccak hash gathers alone give none: an Xkeccak-only program has two hash gathers in `router.slots` and no joined gather in `router.cycles`.

#### Hosted members and shapes

**Decision: the engine takes hosted members as one list of `Box<dyn Hosted<D, I, O>>` in member order, which the batch builds from its shape in `Batch::hosted`.** The batch walks the shape's groups in order, equal-degree peers included; no public constructor accepts another list. The prover's proof state holds the prover members per group, filled at shape indices, and checks them against the same listing before the batch writes. The verifier's coefficient draws cannot repair a permutation inside a group; this check is what keeps member order. A member reads its cells from the batch's typed inputs and outputs, including cells other members own (`I` and `O` are the batch's `Inputs` and `Outputs`): the router-cycle port links read native cells and the single Inc owner, the second straddle family reads the first's `[code, address]`, the five Keccak link checks of a partition read the flag member's outputs at one shared point, the port family checks read their family's end values, and the growth family reads the native trace columns.

| Host batch and shape | Groups in member order | Present when |
|---|---|---|
| `spartan.outer`: `OuterShape` | sparse (`bitz/sparse.rs` members), auxiliary (`bitz/auxiliary/reduce.rs`), products (`stages/hosted/gf.rs`; GfMultiply then CarrylessMultiply, `bit_width(capacity - 1)` rounds at degree 3, zero rounds at capacity one) | sparse: the prepared sparse geometry has members (placed M may have none); auxiliary: an auxiliary commitment exists; products: a product family has records |
| `router.slots`: `SlotsShape` (prefix mode; gathers, not hosted members) | integer (one M gather per composition source), products (9 GF or 5 Zbc gathers per family), bigint (two RAM, two membership), hash (two), straddle (trace then RAM, per family) | M coverage; product families; Xbigint records; Keccak ports; each straddle family |
| `router.cycles`: `CyclesShape` | ports (Keccak flag links, then Xbigint class links), the joined gather (M, products, Xbigint, straddle scalar; one coefficient and one endpoint), straddles (load, then store) | ports: a port family is occupied; gather: the rule above; straddles: Zicclsm load or store records |
| `memory.bytecode`: `Shape` (`stages/memory/bytecode/verify.rs::Shape`) | Keccak (five link checks per partition), M (record check), binary (per family), bigint (per occupied class), ports (per port family: its `plan.members`, then its `plan.link_members`, as `stages/reduce/ports/batch/carrier.rs::with_port_members` builds them) | Keccak ports; M placement with pointer and record height; each binary family; each occupied class; each port family |
| `reduce.cycles`: `ReductionShape` | family | `FamilyDescriptor::has_live_records`, the gate today; slice 7 checks it agrees with `Hosting::before_bigint_records` |

`memory.read`, `memory.image` and `memory.value` host nothing. Pair reads change `memory.read`'s challenges and widths, not its members. Which cells a member sends, reuses or derives is public and lives in the plan. Today's `absorbs_input`, `absorbs_outputs`, `wire_outputs` and `output_claims` member methods go.

#### Standalone family checks

A standalone check verifies one or more hosted members with no native member: tests, prover self-checks and the linked-port batch use it. It has its own input contract, which differs from the production host's and stays as it is today (`crates/binary-jolt-verifier/src/stages/engine/standalone.rs::HostedOnly`):

- **Schedule first.** The caller's schedule check runs before any bind: the verifier requires the members' exact degrees, and the prover accepts an adequate upper bound, as `standalone_batch` does today. The schedule is `HostSchedule::standalone`, also when every member is a scalar.
- **Every input absorbed.** A hosted-only plan absorbs every supplied input claim, per field in member order, before any coefficient. Its input part is one `Absorb` event per member and no read; its outputs follow the existing standalone output rules.
- **Interface.** Slice 3 adds the hosted-only branch to `Instance::new` (no native member: `HostSchedule::standalone`, and `Absorb` input events allowed), and a hosted-only batch type whose `parts`, `hosted` and `inputs` give that contract. Its `inputs` hook reads nothing: it returns the supplied clear claims from the prepared inputs. The engine binds them in step 3 through `Evidence::bind_inputs`, then reuses the same claims for the coefficients in step 5. Because an `Absorb` takes no read and no `private`, the engine never binds an empty read buffer before it asks for the hosted inputs.
- **Prover.** The standalone proving helper, `crates/binary-jolt-prover/tests/support/hosted.rs::prove_standalone`, moves onto the step cursor in slice 3, when its shared prelude moves, takes its steps from the hosted-only plan and keeps its proving logic. Its callers pass the members as today.
- **Callers.** Each caller moves in the slice that converts its family's production host, and the old verification helper (`verify_standalone` and `standalone_prelude` in `crates/binary-jolt-verifier/tests/support/hosted.rs`) goes with its last caller in slice 7. The lists per slice are in [Execution](#execution): 28 `prove_standalone` calls in 22 files and 20 `verify_standalone` calls in 15 files.

The same contract covers the linked-port verifier (`stages/reduce/ports/batch/carrier.rs::verify_linked_batch`, slice 6) and its prover (`stages/link/ports/batch.rs::prove_ports`, slice 7).

#### The eight batches

Notation: `p` is 1 with pair reads and 0 otherwise; `o` is 1 when final RAM is present; `a` and `w` are the accessor and writer counts of the RAM port plan (`fields(true)`); `h` is the number of hosted members. In each table, "stage" means before the engine and "after" means after the engine returns, in the stage entry; numbers are the engine steps of [The engine](#the-engine). Every batch uses the hooks in the order of those steps; the text below says what each hook reads, validates and returns.

##### `memory.image`

Parts. Inputs: read 1, `Send` 1. Outputs: read 256, `Send` 256. Hooks: `prelude` is `geometry_for_image(log_image_words)`; `inputs` reads the image, decodes it, and returns it as the native claim; `points` derives the opening points; `outputs` reads the columns, validates them (`validate_output_claims`, `validate_aliases`) on the raw fields, then decodes them; `native_terminal` is the cached output expression with the shift and the word-weight table computed once per terminal (as `ImageInitEval::expected_output` does), not once per lane; `mismatch` is `StageClaimOutputMismatch { stage: 5 }`. After the engine, one stage function (shared by the stream and structured entries and by the prover and CUDA callers, which pass the columns) appends nothing more, draws the static columns and returns the output with the image.

| Today | Engine |
|---|---|
| `from_upstream` | stage |
| `draw_challenges` (draws nothing) | removed |
| read the image (one field) | 2 |
| bind the image | 3 |
| one coefficient | 5 |
| rounds | 6 |
| opening points | 7 |
| read 256 columns; `validate_output_claims`, `validate_aliases` | 8 (raw fields, before decoding) |
| terminal, `StageClaimOutputMismatch { stage: 5 }` | 9, `mismatch` |
| bind 256 fields | 10 |
| `static_columns(Face::Image)` | after |

The structured caller runs `validate_output_claims` before the engine, as today, then passes `[ram_initial_image] ++ columns` to `Decoded` with the upstream framing under the label `MemoryImageBatch`; `Decoded::admit` runs its one round admission.

##### `memory.read`

Parts. Inputs: `Skip` of `2 + o` derived cells. Outputs: reads `4` (`rs1_ra`, `rs2_ra`, `rd_wa`, `registers_val`), `4p` (`pair`, `rs1_reflected`, `rs2_reflected`, `rd_reflected`), `2` (`ram_ra`, `ram_val`), `o` (final RAM), `a` (RA) and `w` (WA), each omitted when empty; events `(Send, 6 + 4p + o)`, `(Send, a)` and `(Send, w)`, the last two omitted when empty. Four reads make up the first event, and a cut inside `ram_val` reports the start of the `ram_val` read. Hooks: `inputs` reads nothing and evaluates the input expressions with `affine_with`, where `PortTargets` takes `c_mem` as `Factor::Private`; `outputs` reads the six spans, validates aliases on the raw fields, then decodes; the stage returns the claims, including RA and WA, and the output point.

| Today | Engine |
|---|---|
| `from_upstream` checks (`StageClaimSumcheckFailed { stage: "memory.read" }`) | stage |
| `τ_out` draw when `o = 1` | stage |
| `capture_public_input`; `finish_read` (register scalars, 3 or 6) | stage |
| `RamProtection::draw`: γ, or the RAM-protect phase (`q` when a writer exists, γ, a fold when virtual); `read_memory` installs `c_mem` from `router.slots` without a read | stage |
| `2 + o` coefficients | 5 |
| rounds | 6 |
| points (final RAM at the first address coordinates) | 7 |
| reads `4`, `4p`, `2`, `o`, `a`, `w` | 8 (same reads) |
| `check_outputs`: aliases, then the terminal (`TerminalMismatch { batch: "memory.read" }`) | 8 (aliases), 9 |
| bind natives, then RA, then WA | 10 |

The structured caller keeps its eager port-length check (`ports.fits(fields(true))`) before the stage's draws and uses the hosted framing; the rounds are admitted in step 1, after the draws, as today.

##### `memory.value`

Parts. Inputs: `Skip` of 2 derived cells (the register and RAM inputs; the RAM input's genesis and snapshot leaves are `Factor::Private` when advice or snapshots supply them). Outputs: reads `3` (`rd_wa`, `store`, `inc`), `2p` (`rd_reflected`, `inc_hi`), `1` (`ram_ra`), `w` (WA); events `(Send, 4 + 2p)`, then `(Skip, 2)` for the RAM member's Store and Inc, which the output hook takes from the register cells at offsets 1 and 2, then `(Send, w)` when there are writers. The port vector follows the derive's outputs. Hooks: `outputs` reads the four spans, validates aliases on the raw fields, decodes; the stage returns the outputs and the inputs, which the next stages use.

| Today | Engine |
|---|---|
| advice `verify_stream`; each snapshot (256 fields, one absorb, 8 draws) | stage (adjacent bindings, slice 8) |
| `from_upstream_with_evaluators` (`StageClaimSumcheckFailed { stage: "memory.value" }`) | stage |
| `draw_ordered_challenges`: RAM 2, then registers 2 when `r_out` exists | stage |
| 2 coefficients | 5 |
| rounds | 6 |
| points | 7 |
| reads `3`, `2p`, `1`, `w` (Store and Inc of RAM are not read) | 8 |
| `check_outputs` (`TerminalMismatch { batch: "memory.value" }`) | 8 (aliases), 9 |
| bind `rd_wa`, `store`, `inc`, the pair cells, `ram_ra`, then WA | 10 |

The structured caller runs the port-length check of the deleted `check_port_values` (`ValuePortValues::fits`) before the draws and uses the hosted framing.

##### `spartan.outer`

Parts. Inputs: `Skip` of 1 native cell, then `Skip` of `h` hosted cells. Outputs: reads `3` (`az`, `bz`, `cz`), then one read per sparse member (Comparison 7, Signed 8, Decoder 3), the auxiliary partials (128) when present, and 4 per product; one `Send` event covers them all, because today the hosted outputs follow the native triple in one run. The native point is a strict suffix of the batch point whenever a hosted member has more rounds than the native block, and equal when none has. Hooks: `outputs` reads the native triple, validates it, decodes it, and only then reads the hosted spans, keeping the checked sparse, auxiliary and product fields in the typed outputs; after the engine, `read_body` registers the native point and each hosted endpoint with those fields, as today (`prologue.register` and `append_sparse`, the auxiliary `into_pending`, `RegisteredProduct::register`).

| Today | Engine |
|---|---|
| sparse prologue nonce (arithmetic shape) | stage |
| `SparsePrologue::verify_in` (binds the prologue tag, draws τ, ξ, α, β and decoder coefficients) | stage |
| `AuxDraw` γ; the `draw_outer` phase; the batch `draw_challenges` (draws nothing: `claims/spartan_outer.rs` uses `NoChallenges`) | stage |
| `1 + h` coefficients | 5 |
| rounds (`StageClaimSumcheckFailed { stage: "spartan.outer" }`) | 6 |
| points | 7 |
| read `az`, `bz`, `cz`; `validate_aliases`; native term | 8 (read, validate), 9 (term) |
| sparse, auxiliary and product reads | 8, after the native boundary |
| terminal (`TerminalMismatch { batch: "spartan.outer" }`) | 9 |
| bind `az`, `bz`, `cz`, then the hosted fields | 10 |
| endpoint registration | after, in `read_body` |

Because the native term's arithmetic cannot fail in the clear domain, computing it in step 9 instead of before the sparse reads changes no error.

##### `router.slots`

Parts. Inputs: today's derived `Skip` events (width 1 for the native input, then the gather inputs as a second `Skip` when gathers are present). Rounds: six head rounds, the exit, then the native tail, in prefix mode; ordinary rounds without gathers. Outputs: read 5, one `Send` 5. Hooks: `mode` is `Prefix` with the gather count from the shape and `GATHER_DEGREES` when the shape has gathers; the gather hook returns the gather claims in shape order; `outputs` reads the five fields, runs `validate_output_claims` and `validate_aliases` on them, then decodes; alias validation therefore precedes the receive. After the engine, the stage checks `x[..6] == r_bit` and returns the output point with the continuation.

| Today | Engine |
|---|---|
| `ExitShape { memory: providers ≠ 0 or a straddle, increments: providers }`; empty gathers with memory fail with `ProofShape` | stage |
| `draw_challenges` (two lanes) | stage |
| `draw_mix`: the native coefficient, then α only when gathers exist | 5 |
| head rounds, exit (`c_native`, then `c_mem` and the deltas when memory), tail | 6 (`Evidence::prefix`) |
| points | 7 |
| read 5; validate; receive and decode | 8 |
| terminal (`StageClaimOutputMismatch { stage: 3 }` without a prefix, `StageClaimSumcheckFailed { stage: "router.slots" }` with one) | 9 |
| bind | 10 |
| `x[..6] == r_bit`; the continuation | after |
| the adjusted residual and the no-source check | start of `read_cycles`, unchanged |

The structured slot caller keeps its preflight: it runs `admit_rounds` with the `binary-round-admission` label before its two challenge lanes and its shape check, as `stages/router/slots/verify.rs` does today, then constructs `Decoded` with the hosted framing marked as admitted, so that the engine does not admit a second time; draws and replay then report the hosted stage errors. The stream has no such preflight.

##### `router.cycles`

Parts, inputs. `Skip` of the 5 native inputs; then the hosted inputs: the link vector (one read: Keccak flag links, then Xbigint class links), the joined gather's derived input when present, and one read per occupied straddle scalar (load, then store). Adjacent sends form one event: with a joined gather, `Send` links, `Skip` 1, `Send` straddles; without one, a single `Send` of links and straddles. Empty runs are omitted. For a Zbc program the input events are `(Skip, Input, 0, 5)` and `(Skip, Input, 5, 1)`.

Parts, outputs. The native cells in canonical member order (Variant, Shift, Memory, Compare, Branch), with each member's aliased cells as `Skip` cells. The Variant includes the advice cell when present and the straddle counts. Memory is built with the occupied-load flag before its output expression is cached; today `RouterCycleMemory::set_straddle_load` sets the flag and recomputes the expression after construction. Then the hosted outputs, in the order of their real slot lists:

- each flag link, in `claims/router_cycle/ports.rs::FlagLink::output_slots` order: its weights (sent), its Inc (sent only when this link is the first Inc owner, otherwise a `Skip` at the same position), its sorted distinct register cells (`Skip`), its Advice and Imm cells (`Skip`), and its count (sent);
- each class link, in `ClassLink::output_slots` order: its weight (sent), its Inc (sent only for the first owner, otherwise `Skip`), and its register cells (`Skip`);
- the joined gather: M weights and reads, then each product's weight vector and read vector (plus three reflected values for GF), the Xbigint vector, then the combined straddle-scalar weights and reads;
- the straddles: with both families, at the tail start `code`, `address`, the load weight and the store weight, all sent, where the store terminal borrows the load family's pair (`stages/router/cycles/straddle.rs::LinkDraws::output_slots` without the first pair gives only the weight); a store-only program sends the store family's own pair and weight.

The Inc owner is one shape method: the native Inc when the straddle load is occupied (`LinkPresence::of_families`), otherwise the first flag link, otherwise the first class link (`PortLinks::inc_owner`). Moving a fresh Inc across a `Skip` would keep the compact bytes but change the event; the plan keeps each Inc at its slot position. Reads follow `read_native`, `read_ports`, the gather reads and `read_straddle` one for one: `Variant` 10, the optional advice, the optional straddle counts, `Shift` 5 (`shift_kind`, `pos_ra_0`, `pos_ra_1`, `ram_read_value`, `access_kind`), the optional Inc, `KeyBranch` 3, the optional exit, then the hosted reads. One read may supply two events: for Zbc the `Shift` read supplies the events at positions 12 and 17. The Zbc output events, which the plan reproduces and the agreement test pins, are:

| Action | Position | Width | Cells |
|---|---|---|---|
| Send | 0 | 11 | Variant 10, advice |
| Skip | 11 | 1 | Shift's `rs2`, reusing Variant at 1 |
| Send | 12 | 4 | Shift 0..4 |
| Skip | 16 | 1 | Memory's `rd_pre`, reusing Variant at 2 |
| Send | 17 | 1 | Shift 4 |
| Skip | 18 | 4 | Memory's `pos_ra_0` (Shift at 1), Compare's `rs1`, `rs2` (Variant at 0) and `imm` (Variant at 3) |
| Send | 22 | 1 | KeyBranch 0 |
| Skip | 23 | 4 | Compare's `pos_ra_0`, `pos_ra_1` (Shift at 1), Branch's `fall_through_pc`, `pc_plus_imm` (Variant at 4) |
| Send | 27 | 8 | KeyBranch 1..3, then the gather's 6 |

Hooks: `inputs` reads the link vector and both straddle scalars and decodes them, with nothing bound until step 3, and returns the five native folds from `router.slots`; `outputs` reads the native cells, then the port, gather and straddle cells, builds the typed view (link inputs, counts, the shared Inc and the shared pair), and only then runs native shape and alias validation, as `cycle_batch` does today. After the engine, the stage checks that the gather endpoint at the port-count index equals `r_3` and passes on the values that `straddles.bind`, the Xbigint preparation and the coverage reads use.

| Today | Engine |
|---|---|
| `check_gathers`; `from_upstream` | stage |
| `draw_links` phase; `draw_challenges` | stage |
| `CycleInputs::read`: link vector, optional load, optional store | 2 |
| bind links and straddle scalars | 3 |
| 5 native coefficients, then ports, gather, straddles | 5 |
| rounds | 6 |
| points | 7 |
| `read_native`, `read_ports`, gather reads, `read_straddle`; then `validate_output_claims`, `validate_aliases` | 8 |
| `check_outputs` (`TerminalMismatch { batch: "router.cycles" }`) | 9 |
| bind native, then member fields | 10 |
| gather endpoint equals `r_3` | after |
| `straddles.bind` (β from values already read), Xbigint, product counts, column draws, integer coverage | after, in `read_cycles` |

The structured cycle path builds its member subset from the same group listing and does not require a joined gather that its fixture lacks.

##### `memory.bytecode`

Parts. Inputs: `Skip` 1 native, then the hosted input runs (`Skip` `h` today). Outputs for a committed program: one `Send` of `257 + Σ` (the address, the 256 columns, then the hosted outputs in group order). For a public program: `Send` 1 (the address), `Skip` 256 (the columns, derived from the public bytecode by `public/bytecode.rs::packed_bytecode_columns`), then `Send` Σ. Hooks: `outputs` reads the address, evaluates or reads the columns, validates native shape and aliases, and only then reads the Keccak, integer, binary, Xbigint and port outputs. After the engine, the stage draws the static columns for a committed program, then runs the bytecode fold (`Reduced::finish_in`'s `folds_in`) on the operands the engine returned, and completes the port and record checks from the endpoints.

| Today | Engine |
|---|---|
| `from_upstream`; `check_public_halt` (`FinalPcNotHalt`) | stage |
| 17 native draws, plus one per present consumer and one more with a straddle (`BytecodeReadAddress::draw_challenges`) | stage |
| per Keccak partition: phase, read the address, append it (`KeccakChain::draw_records`) | stage (an adjacent binding) |
| `BinaryRecords` phases; `prepare_ports_stream` (the `Ports` phase) | stage |
| `1 + h` coefficients | 5 |
| rounds | 6 |
| points | 7 |
| read the address; evaluate or read the columns; `validate_output_claims`, `validate_aliases` | 8, before the hosted reads |
| Keccak, integer, binary, bigint and port reads | 8 |
| `finish_in`, `check_in` (`TerminalMismatch { batch: "memory.bytecode" }`) | 9 |
| bind the address, the columns when committed, the member fields | 10 |
| `static_columns(Face::Bytecode)` when committed; then the fold | after |

`prepare_ports_stream` is inverted: the port members are built from the shape in `Batch::hosted`, and the port endpoints are taken from `Checked` after the engine returns.

##### `reduce.cycles`

Parts. Inputs: `Skip` of the 4 native inputs, then `Skip` 1 for the family's input when present, as `HostedRecorder::absorb_input_claims` emits them today. Outputs: read the trace column count, one `Send`. Hooks: `inputs` evaluates the native input expressions, in which the straddle value enters `BitsReduction`'s input (the third native member) as a private factor (`StraddleColumns`, from `derive_input_term`, as `Factor::Private`), before the first round as today; `outputs` reads the column vector, decodes it, and builds the projected views (`ReduceCyclesBatchSumchecks::expand_columns`: members 0 and 1 project chunks from member 2's columns, member 3 uses the chunk mirror); the family's terminal defers when the row grows (see [Growth deferral](#growth-deferral)). After the engine, the stage builds the deferred closure from the deferring endpoint and returns it with the family data that the column phase needs.

| Today | Engine |
|---|---|
| `from_upstream` (straddle from the Address cell, `with_inc_link`, `with_bridge`) | stage |
| `draw_family`; native `draw_challenges`; family γ | stage |
| 4 native coefficients, then the family's | 5 |
| rounds | 6 |
| points | 7 |
| read the columns; `expand_columns` | 8 |
| `check_terminal`; the family defers with residual = value − expected | 9 (`Sum::close`) |
| bind the columns | 10 |
| `finish`: `Closure::Columns { point, weight, residual }` | after |

The non-growth `SheetFold` branch keeps its own path.

#### Errors and offsets

Every error variant, batch name and offset stays. Each batch's `mismatch` and stage code keep its mapping: `memory.image` maps a terminal mismatch to `VerifierError::StageClaimOutputMismatch { stage: 5 }`; `router.slots` to `StageClaimOutputMismatch { stage: 3 }` without a prefix and `StageClaimSumcheckFailed { stage: "router.slots", .. }` with one, and its structured callers, over the pre-admitted hosted framing, to `TerminalMismatch { batch: "router.slots" }` (`Evidence::mismatch`; a hosted framing that `admit` checks keeps the batch's error); `spartan.outer` to `StageClaimSumcheckFailed { stage: "spartan.outer", .. }` for malformed rounds and `TerminalMismatch { batch }` for the terminal; the hosted batches, `memory.read` and `memory.value` to `TerminalMismatch { batch }`. Plan and instance errors are `StageClaimSumcheckFailed { stage }`, or the unchanged error of `HostSchedule` or `PrefixExit`, and occur before any read. Structured proofs keep their upstream labels and conversions through `Decoded`.

#### Values carried between batches

The carriers that hold a private value of one batch for a later batch become generic over the value in the slice where their consumer moves: the image output `ram_initial_image` (slice 1b); `RamReadPorts::memory` (`c_mem`), `RamValEvaluation`'s `ram_initial_input`, `snapshot_input` and `snapshot_output` with `AdvisedRam::genesis` and `SnapshotEvaluations`, and the read output's claims (slice 2); the outer outputs (slice 3); the prefix continuation (slice 5); `BytecodeReadCycle`'s `bytecode_folds` (slice 6); `BitsReduction`'s straddle values, `TensorClaim::value` and `FamilyMember::input_claim` (slice 7). `BitsReduction::draw_challenges` mixes the straddle values with `challenge_vector` and public weights today; slice 7 keeps that call, computes the weighted private value with the domain's `scale` and `add`, and supplies it to the input evaluation as `Factor::Private`, with identical clear arithmetic.

One domain is threaded through all stages from slice 1b. The paths outside the engine (the WHIR requests, `verifier/openings.rs`, `ColumnsClaim::opening`) need field values. **Decision: the only clear extraction is one boundary function, called at those named consumers.** It is a method of a proposed trait `ClearBoundary: StageDomain` (`fn field(&self, value: &Self::Value) -> Read<F128>`), which `ClearDomain` and the opaque test domain implement. Only the outside consumers name `ClearBoundary`; the engine and the converted carriers stay generic over `D::Value` with no such bound, and a converted stage cannot call it. Each slice also compiles its converted stage entries against a test handle that implements `StageDomain` but not `ClearBoundary`, with a value that has no extraction, arithmetic or equality.

#### Growth deferral

When the descriptor grows, the `reduce.cycles` family member defers its terminal to the `open.columns` phase. Let `c` be the running claim after the last round, and for each member `j` let `w_j = ρ_j · s_j` be its weight and `t_j` its terminal at its point. With deferring member `d`, the residual is

`u = c − Σ_{j ≠ d} w_j · t_j`,

computed without division, also when a weight is zero. At most one member defers; a second is rejected.

**Interface, added in slice 7.** `Hosted::terminal` returns `Option<Sum<D::Value>>`, `None` when the member defers. The deferring member still counts in the terminal's weight split (native terms plus hosted members equal the weights, step 9), although it contributes no term. `Sum::close(self, domain, target) -> Result<V, D::Error>` (a new method beside `Sum::check` in `domain.rs`) folds the whole sum, pending products included, against the target and returns the residual as one domain value. The clear implementation is today's subtraction. Another domain sees every pending product through `ClaimDomain::product` inside `close`, records its own constraints, and returns one value that `Channel::reduce_rounds_in` accepts as a claim. `Endpoint` gains `residual: Option<V>`; the engine puts the residual on the deferring member's endpoint, which keeps its point and weight even when the residual is zero. The stage keeps the checks of the old `finish` and `FamilyMember::closure` (now `reduce/cycles/family/hosted.rs::FamilyMember::defer`) (member count, point length, and agreement between growth and the presence of a residual), borrowing the family while it checks, then moves the family once with the residual, weight and point into the closure (`Deferred<V> { member, point, weight, residual }`, without `Clone`; the column phase reads the family from `member`).

The column phase then draws one δ per trace column, then `b` (`ColumnMix::draw`), takes `b · (u + Σ_y δ_y · C_y)` as its input claim, reduces it with the existing round driver, reads the 128 partials, binds them per field, and only then checks `b · Ψ(q) · bits_at` with the family weight `w_d` inside Ψ. Neither `u` nor the input is sent. This runs after `phases.finish()`, as today. The column reader and its consumer in `verifier/openings.rs` move in the same slice as the closure.

#### The prover recorder

The upstream-shaped stage drivers stay (`impl_binary_stage_prover`). The recorder (`StreamRecorder`, and `ClaimRecorder` for structured proofs) walks the plan's steps, `Plan::events`, through a step cursor.

**Ownership.** The stage owns the cursor and lends it to the recorder for the batch. Upstream `SumcheckRecorder::absorb_input_claims` returns unit, and the cursor cannot report an error from inside that call; a mismatch there is stored in the cursor, and the stage returns it at its next fallible point. Upstream `finish` takes the recorder by value and returns a `Result`, through which it reports its own errors; the cursor is borrowed so that it outlives the recorder for the steps after `finish`.

**Validation before effects.** The stage validates the complete input shape and lengths against the plan before upstream `begin_batch`. It validates each later supplied segment (hosted inputs, the exit, the native outputs, the hosted outputs, the port vectors) before that segment's first effect, and checks the end of the plan after the tails. A failed proof is discarded: earlier rounds cannot be unwritten, and atomicity is per segment, never per proof.

**What each supplier passes.** One rule: a supplier passes one value per logical cell of its segment, in plan order, reused and derived cells included; the cursor writes and binds `Send` cells, binds `Absorb` cells, and drops `Skip` cells.

| Supplier | Passes |
|---|---|
| upstream `absorb_input_claims` | every native input claim (all derived today, except the sent image input of `memory.image`) |
| `HostedRecorder` hosted inputs | one value per hosted member; zero for a member whose input is skipped, as today |
| `HostedRecorder` exit | `exit_fields`: `c_native`, then `c_mem` and the deltas when memory is set |
| `curate` (native outputs) | the native cells in plan order, alias cells included. For `memory.read` and `memory.value` it also passes the port vectors after the native cells, and they go through the same cursor; `read.rs::prove_stream` keeps its own copy of RA and WA for later stages. |
| `HostedRecorder::finish_hosted` | the native cells, then each hosted member's cells in member order, as one vector |

The all-cell rule holds from slice 1a. Today the native router-cycle supplier omits its alias cells (the `output_aliases` hook, and `RouterCyclesBatchSumchecks::opening_values` omits them too) while `cycle_layout` skips supplied port values at the link positions. A flat `Skip` could therefore not tell the cursor how many supplier values to consume. Slice 1a therefore makes the native supplier pass its alias cells through the `curate` closure, deletes the `output_aliases` and `native_inc` arms of `impl_binary_stage_prover`, and keeps the compact verifier reads until slice 4. The `curate` closures stay as the supplier hook. Without them `impl_binary_stage_prover` would fall back to the derive's `opening_values`, which puts the read port vectors before `ram_final` and would bind them twice. Each converted output claims struct gives its cells per plan slot, and the plan's event order flattens them. The flattening rule has one owner.

Adjacent bindings do not go through the cursor: both sides call the binding's identity function at the existing site (see [Bindings outside the batches](#bindings-outside-the-batches)).

**Hosted state.** `HostedRecorder` keeps its round combination and exit vector. The prover's proof state holds the hosted members per group, restored on CPU fallback and checked after device completion as `PublishHosted::from_device` does today.

#### CUDA

**Decision: device routes take the clear sink only, and the backend's sink type decides it at the proof entry.** No code inspects or probes a sink. Slice 1b gives `ProvingBackend` an associated type, `type Sink: Sends<F128>`, and every stream method takes `sends: &mut Self::Sink`. `CpuBackend` and the CUDA backends set `type Sink = ClearSends`. One zero-sized CPU backend that is generic in its sink (proposed `SinkBackend<E>`, holding `PhantomData<fn() -> E>` so that it is `Copy`, `Send` and `Sync` for every sink) sets `type Sink = E` and overrides no stream method. It therefore runs the trait's default stream methods, which are the CPU drivers.

- **General sinks.** A proof entry that takes a general sink `E` is bounded by `B: ProvingBackend<Sink = E>`. For a sink other than `ClearSends`, only `SinkBackend<E>` satisfies the bound, and a CUDA backend therefore fails to compile there; a caller holding a CUDA prover proves through `SinkBackend<E>` for any other sink.
- **Clear entries.** A clear entry is bounded by `B: ProvingBackend<Sink = ClearSends>` and passes `&mut ClearSends`. Every existing backend satisfies that bound, and existing clear callers therefore do not change.
- **Everything else.** Generic helpers that never touch a stream keep `B: ProvingBackend` with no new parameter. A concrete `CpuBackend` call stays unambiguous, because `CpuBackend` implements the trait once.

The device routes therefore never see a sink other than `ClearSends`, and their CPU fallbacks call the CPU drivers with their own `&mut ClearSends`. The transcript `Sends` trait does not change, and nothing observes a device run.

**What the trait allows.** `ProvingBackend` (`crates/binary-jolt-prover/src/prover/backend.rs`) has four required items: the associated types `Oracle` and `Resident` and the associated functions `from_host_state` and `host_state`. Every other method, the 17 stream methods included, has a default body that runs the CPU driver, and `CpuBackend` implements only the four required items. `SinkBackend<E>` therefore sets `Oracle` and `Resident` to `CpuBackend`'s and forwards `from_host_state` and `host_state` to `CpuBackend`'s, as the test backend `crates/binary-jolt-prover/src/prover/tests/sends.rs::TapeBackend` does today. Stable Rust has no associated type defaults. Each of the 39 `ProvingBackend` implementations on `main`, most of them test probes, therefore states `type Sink = ClearSends`; each overriding stream method also takes the sink parameter, as it would under any mechanism that passes the sink as an argument.

**Fallback.** Only if the associated type fails to compile may slice 1b instead give `ProvingBackend` a sink type parameter (`ProvingBackend<E: Sends<F128> = ClearSends>`, implemented by `CpuBackend` for every `E` and by the CUDA backends for `ClearSends` only), and its pull request then says why the associated type failed. Because a default type parameter does not apply to method resolution, under the fallback every concrete `CpuBackend` call that does not name the sink is ambiguous and must be qualified, for example `<CpuBackend as ProvingBackend<ClearSends>>::commit_advice(&CpuBackend, …)` in CUDA `backend/continuation/advice.rs` and the `outer` call in `backend/advised_whir.rs`; the CPU fallbacks, the examples and chunk proving are then checked under both feature sets, and the clear bound stays only on the entries that are clear.

The CUDA backend implements `ProvingBackend` with its own drivers. It extracts a schedule from a dry run (`crates/binary-jolt-transcript/src/schedule/extract.rs::extract`), runs it on the device sponge, and replays it on the host with `schedule/execute.rs::replay_filtered`. `binary-jolt-transcript` does not learn about plans.

- **Extraction.** Extraction stays an all-slot scratch run with `ClaimRecorder::default()`, as `backend/memory/composite.rs::capture`, `backend/router/cycles.rs::schedule` and `backend/reduce/layout.rs::extract_schedule` do today. `Layout::record` checks that the dry run absorbed every declared slot in order; applying the proof's skips there would fail before the device runs.
- **Translation.** Before the device run, each route translates the plan's steps once into its device ranges and replay decisions. The translation distinguishes four kinds of cell: aggregate slots (all prefix gathers of `prove_router_slots` share one input slot); aliases with no slot; device-only checked slots (the straddle Inc slot of `backend/router/cycles/prove.rs`, which keeps its consistency check); and host tails (the read and value port vectors, written by the host after the device result, each with one owner per route). From the translation come both the ranges passed to `Values::mark_derived` (disjoint and increasing) and the boolean write predicate passed to `replay_filtered`.
- **Agreement.** Each route's `mock-cuda` unit check compares its translation with the plan without a GPU, and the existing byte-parity tests compare its bytes with the CPU's.
- **Self-checks.** The CUDA self-checks that call `verify_hosted` today call the engine over `Decoded` with the hosted framing, which is why `Decoded` compiles under the `prover` feature. `Endpoint::weight` is the coefficient times the output scale. A self-check that needs the bare coefficient (`backend/outer/sparse/joint.rs` and `device/schedule/bytecode/hosted.rs`, whose device completion in prover `stages/hosted/device.rs` applies the scale itself) reads it from the replayed `Values` at the member's `batch_claim().coefficients` slot, as `backend/reduce/layout.rs` does, and never from the engine's weight, which would apply the scale twice. It checks the point and the weight against the engine's `Endpoint`. The structured replay test keeps the independent scale and coefficient assertions: it captures the existing draws and checks the idle-coordinate product, including a zero product. None of this needs a division, a fresh draw or another `Endpoint` field.
- **The reduce inverse.** `backend/reduce/layout.rs::CyclesSchedule::finish` keeps its guarded coefficient inverse with its three cases: a nonzero coefficient divides the residual, a zero coefficient with a zero residual gives zero, and a zero coefficient with a nonzero residual is a relation error. The device completion interface takes an unweighted final claim and `HostedOutcome::residual` reapplies the coefficient. This prover-side inverse is what turns the weighted residual back into that claim. The verifier never divides.

Routes, by batch: image `backend/memory/image.rs`; read `backend/memory/read.rs` and `read/fold.rs`, through `backend/memory/composite.rs`; value `backend/memory/value.rs`; outer `backend/outer.rs`, `outer/hosted.rs` and `outer/sparse/joint.rs`; cycles `backend/router/cycles.rs`, `cycles/prove.rs` and `device/schedule/router_cycles/bridge.rs`; slots and cycles `backend/router/schedule.rs::hosted_schedule` (counts, fields and window mode); bytecode `backend/memory/bytecode.rs`, `bytecode/records.rs`, `bytecode/records/peers.rs`, `device/schedule/bytecode/hosted.rs`, `device/schedule/bytecode/projection.rs`, `device/schedule/hosted_records/projection.rs` and `device/schedule/bigint/bytecode.rs`; reduce `backend/reduce.rs` and `reduce/layout.rs`; advice `backend/continuation/advice.rs` and `device/advice.rs`.

#### Bindings outside the batches

Plans are for batches only. Each transcript binding between batches is one shared function of the public shape and an ordinal (proposed names in the table) that returns one `(Action, EventId)`. The prover and the verifier call it at the existing site, with today's framing, validation, phase draws and nonce positions; nothing is added to the batch hooks. At each site:

- the prover passes the original vector to the sink with that identity and appends the vector the sink returns, once, with today's encoding; it uses the original vector for its arithmetic;
- the verifier has its domain receive the identity before the first field, decodes the fields as private values, uses the decoded values for its arithmetic and appends the raw fields it read, once, with today's encoding;
- an empty case (no pointer, no family, no snapshot) calls nothing and stays silent.

The stage labels below are new, except `open.columns` and `advice.reduction`, which are the labels of the rounds next to those bindings today; all of them appear only in event identities and never in the transcript. A vector bound as one `Fields128` message uses the `Encoding` variant `Encoding::Vector`, added in slice 8, whose first half lands before slice 4 and whose snapshot vectors first need it.

| Binding and function | Stage | Message | Member | Occurrence | Encoding | Width | Action | Today's site | Slice |
|---|---|---|---|---|---|---|---|---|---|
| Binary coverage, `binary_coverage_event(product)` | `cycles.binary_coverage` | Output | 0 | product index | Vector | 1 | Send | `prover/batches/gf.rs`; one `[count]` per product read after the cycle batch, one `Fields128` append | 4 |
| Integer coverage, `integer_coverage_event()` | `cycles.integer_coverage` | Output | 0 | 0 | Vector | 1, only when a pointer is placed | Send | `bitz/bridge/coverage.rs::check_coverage` (one `Fields128` append, after `read_coverage`); without a pointer, `check_port_advice_coverage` with no transcript call | 4 |
| Straddle value, `straddle_value_event(slot)` | `cycles.straddle_value` | Output | 0 | 0 load, 1 store | Vector | `3 + slot` | Send | `verifier/commitments/stream.rs`, before `router.slots`: per present family, its value phase, then `bitz/bridge/straddle.rs::ValuePoint::register` reads 3 (load) or 4 (store) fields, checks the sum and appends one vector, then the same family's gather phase (`StraddleGather(slot)`) runs; the prover's writer shares the check | 5 |
| Keccak partition address, `keccak_address_event(partition)` | `bytecode.keccak_address` | Input | 0 | partition index | Claims | 1 | Send | `KeccakChain::draw_records` (phase, read, append) and `stages/link/keccak/port_link.rs::open_link_stream`, which calls `stages/link/keccak_port/link.rs::open_link` (phase, then a scalar append) | 6 |
| Column partials, `column_partials_event()` | `open.columns` | Output | 0 | 0 | Claims | 128 | Send | `prove_column_values_stream`; the existing round driver, then 128 partials bound per field before the check | 7 |
| Advice evaluation, `advice_evaluation_event()` | `advice.reduction` | Input | 0 | 0 | Claims | 1 | Send | `advice/reduction.rs::verify_stream` appends the evaluation, then runs the existing round driver | 8 |
| Advice columns, `advice_columns_event()` | `advice.reduction` | Output | 0 | 0 | Claims | 256 | Send | 256 columns read, checked, and bound per field before the column-point draw; CUDA `backend/continuation/advice.rs::reduce_session_advice_stream` and `device/advice.rs::AdviceLayout::reduce_with_factors` | 8 |
| Snapshot, `snapshot_event(side)` | `memory.snapshot` | Input | 0 | 0 input, 1 output | Vector | 256 | Send | `prover/batches.rs` (`snapshot.in`, `snapshot.out`); one `Fields128` absorb each, then 8 draws | 8 |

`Straddles::bind` draws β from values already read; it is not a proof read.

The rows are grouped by slice, and they cannot be concatenated to give a proof's event order. Each row stays at its call site, with the phases and draws between its events, and a row that is absent contributes no sink call, no receive and no append. Each row's site, in the slice that converts it:

- **Binary coverage** (`verifier/lanes.rs` and `bitz/bridge/coverage/gf.rs`; prover `prover/batches/gf.rs`). Per product in order: read one count, bind one `Fields128([count])` before updating the residual, then make that product's column claim before the next count. Zero products give no events.
- **Integer coverage** (`bitz/bridge/coverage.rs::check_coverage`). After the products, check the coverage equation, then bind one width-one vector if a pointer is placed. Without a pointer, slice 4 keeps the zero-contribution port and advice check (`check_port_advice_coverage`) and any empty read it makes today: a silent binding still validates.
- **Straddle value** (`verifier/commitments/stream.rs`, before `router.slots`). For each present family: draw its value phase, with the phase nonce before the payload; read its 3 or 4 fields; check the sum; append one vector; then run that same family's `StraddleGather(slot)` phase before the next family.
- **Keccak partition address** (`KeccakChain::draw_records`; prover `open_link_stream` and `open_link`). Each partition has its phase, its address read and one scalar append. Slice 6 keeps the nonce write ahead of the address and builds the early members with the arithmetic address. No partition gives no address.
- **Column partials** (`stages/reduce/cycles/columns.rs`; prover `prove_column_values_stream`). The verifier binds the 128 partials as scalars after the column rounds and before the final check, on the column branch only. The prover sends them today through `StreamRecorder::new(wire, "open.columns")` in `stages/reduce/cycles/family.rs`, whose `finish` `family/columns.rs` calls. Slice 7 threads the sink into `prove_column_values_stream` and replaces that output send with exactly one send under `column_partials_event()`, keeping the label `open.columns` of the rounds.
- **Advice evaluation** (`advice/reduction.rs::verify_stream`; prover `stages/memory/advice.rs`). One scalar before the advice rounds, when the reduction runs. The verifier's rounds run through `reduce_rounds_in("advice.reduction", …)`, which emits round events, but the prover's `AdviceChannel::send_round` ignores its round index and writes and appends each round directly, with no sink. Slice 8 makes it use that index to build `(Send, Round, "advice.reduction", member 0, occurrence = round, ScheduledRound, width = round width)`, pass the round through the sink once, and write and append the returned fields before grinding. The round driver stays.
- **Advice columns** (`advice/reduction.rs`). The verifier checks the terminal, appends the 256 columns as scalars, then draws the column point. The prover writes the columns before it calls the shared finish; slice 8 uses the fields the sink returns for the wire and for those appends, and keeps the original fields for the check and the folding. Both advice rows are absent without the reduction.
- **Snapshots** (`continuation.rs`; prover `prover/batches.rs`). The input snapshot, then the output snapshot, each if present: one width-256 `Fields128` and immediately its own `challenge_vector(8)`. An absent side has no exchange and no draw.

The column rounds keep the existing round driver and its round events.

**Fixed ordinals.** The occurrence of an adjacent binding is a fixed public ordinal, not a count of emitted peers: a store-only straddle value has occurrence 1, and so does an output-only snapshot, with no event of occurrence 0 before it. `event.rs::Checked` accepts that, but the rustdoc of `event.rs::EventId` says that occurrences number the emitted peers from zero. Slice 8, whose first half adds the first identity functions, documents the exception in that rustdoc, with no change to the type. Slice 5 tests the store-only straddle and slice 8 the output-only snapshot.

Slice 1b threads the sink through the `ProvingBackend` stream methods, `prove_from_outer` and chunk proving, and one domain through `verify_body`, `read_body`, the memory stream and chunk replay (`replay_chunk_bytes` and `run_stream_in` take the caller's domain). The promise that a new domain or sink needs no per-stage code covers the eight batches and these bindings.

#### Admission

`crates/binary-jolt-verifier/src/hosting.rs::Hosting` keeps the projection that admission and pinned geometry compare today: which windows count (its cycle list holds straddle windows only), the member limits (`MAX_FRONTEND_MEMBERS = 144` through `proof/resources.rs::frontend_wire_bound`, which counts native and projected hosted members, member-round slots and maximum lengths separately), and `round_geometry`. Each host slice derives `Hosting`'s fields for its host from the complete shape, and keeps the joined gather and port links out of the cycle list. The checks: `statement/registration/pinned.rs` (the `round_geometry` comparison against `Hosting::from_integer_schedule`), `proof/tests/envelope.rs`, `admission/descriptor/continuation/advice/tests/headers.rs::pinned_m_first_accepts_the_bound_recipe`, `fully_occupied_frontend`, the hosting fixtures `tests/fixtures/hosting-first.in` and `hosting-feat.golden`, and the synthetic 144 and 145 checks of [Testing Strategy](#testing-strategy). No fixture is regenerated.

#### Paths that keep their own framing

Four paths stay outside the engine and are not changed: the Keccak GKR and its wrapper framing, with the Keccak link stream that serves it (`stages/link/keccak/stream.rs`); the BitZ prime-field checks; the shared tick (`crates/binary-jolt-verifier/src/chains.rs::Chains::ticks`, written by `crates/binary-jolt-prover/src/bitz/exponent/wire.rs::TickRecorder`, which binds through the upstream recorder before it writes); and the WHIR opening. The Keccak partition address of `memory.bytecode` preparation is not part of the GKR path and gets its identity in slice 6.

#### Public items

The top-level entry points (`verify(VerifyRequest)`, `prove`, `ProverPreprocessing`, `VerifierPreprocessing`, `Statement`, `FORMAT_EPOCH`) do not change.

| Crate and item | Change |
|---|---|
| transcript `event::{EventId, Sends, ClearSends, Checked, Action, Message, EventError}` | unchanged, except the rustdoc of `EventId` on fixed ordinals (slice 8) |
| transcript `event::Encoding` | gains a vector variant in slice 8 |
| verifier `<batch>_members!` callbacks and the `*BatchSumchecks` structs | unchanged |
| verifier `stages::wire::{Part, Plan}` and `stages::engine::{Evidence, Decoded, Wire, Endpoint, Hosted, Members, Checked, Batch, Instance, verify}` | new; public where the prover, CUDA or an integration test uses them (`Decoded` under `test-utils`, and from slice 2 also under the `prover` feature) |
| verifier `Mode` and the prefix result | new in slice 5 |
| verifier the adjacent-binding identity functions | new, each in its binding's slice |
| verifier per-host shapes | new |
| verifier `stages::hosted::{HostedMember, HostedEndpoint, in_member_order, reduce, reduce_stream, begin, append_outputs, verify_merged, idle_selector}` and `proof.rs`'s `verify_hosted*` | removed with their last caller (slices 3 to 8; `HostedMember` and the standalone `verify_clear` in slice 8) |
| verifier `stages::hosted::{HostSchedule, PrefixExit, boolean_rounds}`, `hosting::Hosting` | kept |
| verifier `StageDomain::defer_wire` and `append_deferred` | removed in slice 3, with their clear overrides |
| verifier `verifier::verify_outer_in` re-export | removed in slice 3; `verify_outer_stream` stays as the single generic entry |
| prover `recorder::{ClaimLayout, ClaimBinding}` and the `StreamRecorder` builders | removed (slice 1a) |
| prover `prove_standalone` (test support) | kept; moved onto the step cursor (slice 3) |
| prover `prover::backend` re-exports `HostMembers`, `MemberGroup`, `PublishHosted`, `RestoreHosted`, `TakeHosted` | removed (slice 7); `HostSchedule` and `PrefixExit` stay |
| prover `ProvingBackend` | gains the associated type `Sink: Sends<F128>`, and its stream methods take `&mut Self::Sink` (slice 1b); a public trait change, noted in the pull request |
| prover `SinkBackend<E>` (proposed name) | new in slice 1b: the zero-sized CPU backend for a general sink |
| prover `ProvingBackend::{memory_image, memory_read, memory_value}` | removed (image in slice 1b, read and value in slice 2); a public trait change, noted in each pull request |

### Alternatives Considered

- **Continue converting stage by stage by hand.** Each conversion re-spells sends, hosts and hand-offs on three sides, and each observed drift passed the golden table. It also leaves an `F128` path beside each domain path.
- **One list of events with reads inside them.** A read and an event are not nested: a Zbc router-cycle read supplies two events, and one memory-read event takes four reads. Nesting either way changes a truncation offset or an event identity.
- **Typed destinations and reuse sources in the plan.** A per-batch destination enum, read slots and reuse records would let the plan name each cell's source. Nothing at run time consumes them: the engine binds the read buffer, the recorder and CUDA need only actions and widths, and the output hook already holds the source cell it copies. They cost a destination enum per batch and every reuse spelled twice. The agreement test checks the reused values instead.
- **A finish hook in the trait.** The stage already has its transcript and domain after the engine returns, and the finish draws and hand-offs differ per stage; returning `Checked` keeps them where they are and drops a forwarding method per batch.
- **One view builder after all reads.** The input claims are needed before the rounds and the outputs only after them, and a single builder cannot run in time; the engine has an input hook and an output hook.
- **Typed hosted structs with one type parameter per group and a field-list macro.** The engine needs only an ordered list. It makes three dynamic calls per hosted member (`degrees`, `input` and `terminal`) and none per field, which is the hot-path bound of [Invariants](#invariants), and the paired timing measures the cost. The group order still has one owner in the shape.
- **A separate protocol crate.** It adds no dependency edge the verifier crate lacks, and moving relations, claims and declarations would break every Lean citation of a moved item, because citations resolve by file and item name.
- **A second proc macro** for hosted groups or plans. Ordinary trait impls are enough, and the native part already comes from upstream's derive; the right home for hosted groups in the derive is upstream (proposal P3).
- **Upstream's `verify_zk`.** At the pinned revision it rejects zero extension and returns `ProtocolAxisUnimplemented` in characteristic 2, and it lowers to a different masking scheme.
- **Prefix gathers as hosted members with dummy terminals.** It needs fake terminals and per-gather coefficients, which change the first round's draws.
- **Merging port vectors into the native output event.** Maximal runs would merge them; separate events keep one event per supplier vector, which the fixed expectations of the agreement test pin.
- **One transcript message per output vector** (upstream's `append_output_claims`). `stages/mod.rs::append_output_values` documents that a vector and separate fields give the same unframed Keccak state but different recorded messages; the plan keeps the exact message sequence.
- **Plans for the adjacent bindings.** A plan binds per field and restarts its positions per message; a snapshot or a straddle value needs one `Fields128` message, ordinals across families and phase draws between sends. One identity function per binding keeps today's framing at the site.
- **A sink type parameter on `ProvingBackend`** (`ProvingBackend<E = ClearSends>`, with the CPU backend implementing it for every sink). It gives the same compile-time exclusion. But because a default type parameter does not apply to method resolution, every concrete `CpuBackend` call that does not name the sink becomes ambiguous and needs a qualified path, and `<E>` spreads over generic helpers that never touch a stream. It remains the fallback of slice 1b (see [CUDA](#cuda)).
- **A clear-only `ProvingBackend` with a `RefCell` sink hook** (a default `with_sends` method, and a CPU backend that holds the caller's sink in a `RefCell`). It is the fewest lines: no backend other than the CPU one changes. It is not taken because the prover then borrows the sink at run time on every event, and no signature shows which sink a proof uses.
- **CUDA support for general sinks, by probing the sink or by observing a device run.** `Sends` has no capability query, a probe would consume an event, and a sink can transform only the last round, whose values do not exist before launch. Deciding by type needs no new trait method.
- **Removing the CUDA reduce inverse.** The device completion interface would need a weighted final claim, which changes every completion caller for no byte change.

### Open points

None. The clear boundary is decided in [Values carried between batches](#values-carried-between-batches), the CUDA sink in [CUDA](#cuda), the adjacent bindings in [Bindings outside the batches](#bindings-outside-the-batches), the standalone contract in [Standalone family checks](#standalone-family-checks), and the unused `ProvingBackend` defaults in [Public items](#public-items).

## Documentation

- `docs/book/src/05-layout.md`, "Batching and hosting": each core batch has a fixed list of hosted groups whose presence the public configuration decides; ordinary and prefix modes; add the groups to the stage table.
- `docs/book/src/implementation/prover.md`, "Layers": one paragraph on the declaration, the plan, the engine, the adjacent-binding identities and the recorder; its "In the code" paragraph names `stages::wire` and `stages::engine`.
- `docs/book/src/implementation/crates.md`, "Layering rules": the verifier crate defines batches and plans; the transcript crate defines events only.
- `docs/book/src/decisions.md`: the rationale of [Alternatives Considered](#alternatives-considered).

Each slice also fixes rustdoc and comments that describe what it removes (for example, the `stages/mod.rs` comment that names `hosted::append_outputs`, the slot rustdoc that lists only M, Xbigint and Keccak gathers, and the `state/hosted.rs` description of host groups). Slice 8 folds this spec into the book and deletes it with its index row.

## Execution

Each slice is one pull request that merges on its own with green CI. It moves its batches' verifier readers, prover producers, proof state, CUDA routes, structured callers and tests, and deletes what they supersede. No batch has an old and a new checking path at once: `proof.rs::batch_geometry` is split so that geometry generation stays for every batch while each converted batch loses its `verify_hosted*` expansion and that expansion's callers. No adapter or old-signature wrapper lives across pull requests, and nothing is added before the slice that uses it. Each support item goes with its last real caller, as the slices below list.

### Slices

Production lines count nonblank lines in non-test code, `test-utils` code included; test lines count nonblank lines in test files, in-module tests and test support. Slice 1b's verifier figures are measured from a compiling implementation of the engine, the plan and `memory.image` (all verifier tests, `proof_golden`, `tamper` and Clippy pass on it): `stages/engine.rs` 510 lines (428 always compiled, 82 for `Decoded` and its imports), `stages/wire.rs` 128, `Stream::fields_into` 12 and the image declaration +144 / −111 in `stages/memory/image/`, for +794 / −111. Slice 1b as implemented adds 1,396 and removes 493 production lines in all: the sink threading took about 560 lines across the prover, CUDA and recursion, against the estimate of 200 below. Every other figure is an estimate scaled from those measurements and from the nonblank production sizes on `main` of the files the slices shrink: prover `recorder.rs` 440, prover `stages/hosted.rs` 753, prover `state/hosted.rs` 202, verifier `stages/hosted.rs` 705, `verifier/outer.rs` 319, `proof/router_cycle/stream.rs` 148, `verifier/lanes.rs` 506, `bitz/bridge/slots/stream.rs` 242, `stages/memory/bytecode/verify.rs` 624, `read/verify.rs` 625, `value/verify.rs` 369, `image/verify.rs` 236, `reduce/cycles/verify.rs` 337, `reduce/cycles/family/hosted.rs` 325, `router/cycles/mod.rs` 196, `router/cycles/verify.rs` 376, `reduce/ports/check.rs` 168, CUDA `device/schedule/router_cycles/bridge.rs` 820, and the `batch_geometry` macro 262 (7,653 in all).

| Slice | Content | Prod. added | Prod. removed | Test added | Lean citations |
|---|---|---|---|---|---|
| 1a | Recorder step cursor with every existing supplier converted, native cycle alias cells included | ~250 | ~300 | ~60 | 0 |
| 1b | Plan, engine, `memory.image`, the backend sink type and proof-wide domain, first agreement row | ~970 (771 measured) | ~300 (109 measured) | ~280 | 0 |
| 2 | `memory.read` and `memory.value` | ~300 | ~600 | ~100 | 9 |
| 3 | `spartan.outer`; hosted members and hosted-only batches in the engine | ~350 | ~400 | ~80 | 19 |
| 4 | `router.cycles` with its post-batch reads; the coverage identities | ~450 | ~850 | ~150 | 50 |
| 5 | `router.slots` in prefix mode; the straddle value identity | ~300 | ~500 | ~100 | 88 |
| 6 | `memory.bytecode`; the Keccak address identity | ~400 | ~750 | ~100 | 54 |
| 7 | `reduce.cycles`, deferral, the column phase, the old standalone verifier, the rest of the old engine | ~350 | ~1,450 | ~120 | 128 |
| 8 | Advice, snapshots, the clear boundary, book | ~200 | ~100 | ~80 | 7 |
| **Total** | | **~3,570** | **~5,250** | **~1,070** | **355** |

The net is about −1,680 production lines, short of −2,000 by about 320. The remaining additions, and why each is needed:

- **The engine and plan, about 550 lines always compiled, plus 73 for `Decoded`.** One copy of the batch order, the read cursor, the schedule merge and the weighted check replaces the per-batch copies that slices 2 to 7 delete; `Decoded` keeps the structured proofs' framing and errors without a second checking path.
- **Per-batch declarations, about 100 to 250 lines each.** Each batch keeps its own validation, typed outputs, error mapping and terminal expression in its hooks, because those are the batch's facts. For `memory.image` the declaration (+130 lines) replaced 102 lines of hand reading and validation; the larger batches delete more than they add, because their hand readers also carry the duplicated member order, send ranges and `F128` twins.
- **Five host shapes and the prefix mode (slices 3 to 7), about 400 lines in all.** The shapes are the one owner of group order that the prover and admission also read.
- **The prover step cursor (slice 1a), about 250 lines.** It replaces `ClaimLayout`, `ClaimBinding` and the hosted send dispatch, about 300 lines.
- **The backend sink type and domain threading (slice 1b), about 200 production lines, an estimate.** The associated type adds the sink parameter to the 17 trait stream methods and the 22 production overrides (16 in `CudaSession`, 6 in `AdvisedWhirSession`), `type Sink` to the five production implementations, `SinkBackend<E>` (about 25 lines), the sink at each stream call and on the proof entries, `prove_from_outer` and chunk proving, and the domain on the verifier side (about 50 lines). It also deletes the four `_with` twins. The test probes add about 80 test lines (`type Sink` and the sink parameter on overriding methods). The fallback type parameter would add about 30 more lines of qualified calls and helper parameters.
- **CUDA translations, about 40 to 80 lines per route,** replacing the restated slot orders of each route.
- **The adjacent-binding identity functions, about 10 lines each.**

What stays: the schedule code (`HostSchedule`, `PrefixExit`, `boolean_rounds`), the standalone proving helper, the CUDA device-only checks and the reduce inverse, and the CUDA extraction defaults.

### Slice 1a: the recorder step cursor

- **Prover.** The recorder walks steps through a cursor the stage owns (see [The prover recorder](#the-prover-recorder)). Every supplier builds its steps directly with today's identities: the 21 `ClaimRecorder::derived_inputs()` callers in 17 files (one `Skip` step), `memory.image`'s sent input, `memory.bytecode`'s skipped columns, `cycle_layout` (becomes a step builder, deleted in slice 4), the hosted input bindings, the slot exit and `alias_outputs` (reuse steps). The native router-cycle `curate` passes all its cells, alias cells included, which deletes the alias callback and the `output_aliases` and `native_inc` arms of `impl_binary_stage_prover`; the compact verifier reads stay until slice 4. With the `native_inc` arm, `HostedRecorder::finish_hosted` loses its `native_inc` parameter, and its prover and CUDA callers change with the macro arms. `HostedProver::append_output_claims` only extends the output vector (its one override, in `tests/support/forged.rs`, forwards). `finish_hosted` therefore inlines the extension, and the method goes. The verifier's `RouterCyclesBatchSumchecks::output_aliases` and `append_member_aliases!` (`stages/router/cycles/mod.rs`) have no caller left once the `output_aliases` arm goes. They therefore go in this slice too, unless the cycle step builder calls them, in which case they go with the builder in slice 4. The `input_binding`, `runs`, `HostedSend` and `HostedNote` dispatch in prover `stages/hosted.rs` is replaced by the cursor; the upstream `absorb_input_claims` method stays. `HostedRecorder::stream`, the only user of the seven `StreamRecorder` hosted methods, moves onto the cursor in the same change. `ClaimRecorder::default()` stays for the 16 CUDA extraction callers. The dead `derived_outputs(after_ram_ra..after_ram_ra + 2)` range goes from `stages/memory/value.rs`, CUDA `backend/memory/value.rs` and `tests/support/forged.rs`.
- **CUDA.** The routes switch mechanically to steps.
- **Delete.** Prover `stages/hosted.rs`: `HostedSend`, `HostedNote` and `HostedProver::append_output_claims`. `recorder.rs`: `ClaimLayout`, `ClaimBinding`, `runs`, the `ClaimRecorder` builders (`derived_inputs`, `with_layout`, `skip_outputs`) and the `StreamRecorder` builders (`with_sends`, `with_layout`, `derived_inputs`, `send_inputs`, `derived_outputs`, `skip_outputs`, `hosted_binding`, `send_inputs_at`, `absorb_inputs_at`, `alias_inputs_at`, `send_exit`, `alias_outputs`, `send_at`); `PreparedRouterCycles::layout`.
- **Tests.** The three `sends.rs` rewrites above; the existing send, fallback and offset cases run against the cursor. CUDA: the full device list, because every route switches to steps.
- **Specs.** `specs/zk-pads-and-residual.md`: `ClaimLayout`.
- **Lean and census.** No cited item is deleted.

### Slice 1b: the plan, the engine and `memory.image`

- **Verifier.** `stages/wire.rs` and `stages/engine.rs` as in [The engine](#the-engine), with no prefix, deferral or hosted-only support; `Evidence` for `Channel<'a, S, T>` and `Decoded` with the upstream framing only (the hosted framing comes in slice 2); `Stream::fields_into`; the diagnostic records and the node-row profile span at their steps, the terminal span ending before step 10. The engine checks the weight split before it pairs any term with a weight (step 9). The `Wire` reservation uses a checked capacity wherever the plan's widths depend on the shape, and `decode_array` and `Plan::events` build no intermediate vectors. `Instance` keeps only the member offsets and the degree schedule of `HostSchedule`, without cloning its vectors. `Plan` has no exit in this slice: the exit and its checks come with the prefix mode in slice 5, their first user. `memory.image` implements `Batch` (see [`memory.image`](#memoryimage)) with the cached weight table; its `verify_stream` keeps its name and calls the engine; its output is generic over the value; one stage function draws the static columns for both entries, the prover (`stages/memory/image.rs`) and CUDA (`backend/memory/image.rs`), which pass the columns. The structured `verify` (`test-utils`) keeps its eager output check and runs one admission inside `Decoded::admit`. One domain replaces the `slots` domain parameter of `verify_body` and `read_body` and reaches the memory stream and chunk replay.
- **Prover and CUDA.** `ProvingBackend` gains the associated type `Sink`, every stream method takes `&mut Self::Sink`, `CpuBackend` and the CUDA backends set `type Sink = ClearSends`, and `SinkBackend<E>` runs the default CPU stream methods for a general sink (see [CUDA](#cuda)). Every `ProvingBackend` implementation, test probes included, states its `Sink`. The general-sink entry is bounded by `B: ProvingBackend<Sink = E>` and the clear entries by `B: ProvingBackend<Sink = ClearSends>`. Only if the associated type fails to compile does the slice use the type parameter of the CUDA fallback, with every sink-independent concrete `CpuBackend` call qualified, and its pull request says why. The sink parameter replaces the four `_with` twins: `StageProver::prove_stream_with`, `stages/router/slots.rs::prove_stream_with`, `stages/router/cycles.rs::prove_with_ports_stream_with` and `PreparedRouterCycles::prove_host_stream_with`. All eight `replay_chunk_bytes` invocations take the caller's domain, including `tests/proof_golden/compatibility.rs` and the scoped advice and continuation callers. The image steps come from the plan; the image route translates the image plan.
- **Structured callers.** The image structured callers in `tests/e2e/zicclsm/records/ram.rs` and `tests/keccak_port_records/link/chain.rs` are unchanged.
- **Delete.** The image hand reads in `stages/memory/image/verify.rs` and its forwarding `finish`; `ProvingBackend::memory_image`; the `TapeBackend` overrides in `sends.rs`.
- **Tests.** The agreement test with the image row and the offset sink; the engine copy of `invalid_native_window_leaves_channel_unchanged` (native overflow); the structured refused-draw and replay-failure cases; a hook that returns one native term too many fails the weight split before any hosted terminal runs. The image input's test replay record changes from `Kind::Values` to `Kind::Vector` (`proof/stream/replay.rs`); both give the same field span, and a decoder cost measurement replays into reusable storage on both arms. CUDA: `backend/memory/tests.rs::emulated_image_batch_matches_cpu_bytes` (emulation), `memory/image/tests.rs::warm_memory_image_large` and `memory/tests/device.rs::staged_sessions_match_cpu_bytes` (device), and the image `mock-cuda` translation check.
- **Lean.** The two citations of the image `verify_stream` keep resolving.
- **Census.** `sites_test.py::test_outer_inside_arithmetic_front`'s literal `read_body(checked, body, common, &geometry, slots)?;` line changes with the parameter name.

### Slice 2: `memory.read` and `memory.value`

- **Verifier.** Both batches implement `Batch` with the parts above, and their checking expansions leave `batch_geometry` at once. Carriers become generic (see [Values carried between batches](#values-carried-between-batches)); `PortTargets` takes `c_mem` as `Factor::Private`. Each stage's `verify_stream` keeps its name.
- **Prover and CUDA.** `curate` passes the plan's output cells, port vectors included, through the cursor. The CUDA read and value routes translate their plans with the port vectors as host tails, one owner per route; their self-checks (`ReadLayout::fold` and `ValueLayout::fold`, in `backend/memory/read/fold.rs` and `backend/memory/value.rs`) call the engine over `Decoded` with the hosted framing. `Decoded`, its hosted framing and the imports they need compile under the verifier's `prover` feature from this slice, which the prover already enables for CUDA; the image structured entry and its admission helper stay `test-utils` only. The CUDA comparisons against `native_values` in `backend/memory/read/fold.rs` and `backend/memory/value.rs` move to the plan's output cells before `native_values` goes; the independently computed device value comparison stays.
- **Structured callers.** `MemoryReadBatchSumchecks::verify` (the `converted` module of `read/verify.rs`, `test-utils`), the free `read/verify.rs::verify`, `converted::verify_inputs` and `value/verify.rs::verify_with_advice` go; their callers keep their eager checks and both copies of aliased cells, and use the engine over `Decoded` with the hosted framing (the prover tests through the shared helpers in `tests/support/memory_verify.rs`), which validates against the batch's own degree schedule and keeps today's stage errors, a refused draw included; where today's path prepares the native input claims before admission, the caller prepares them before it calls the engine: `tests/e2e/zicclsm/records/ram.rs`, `tests/keccak_port_records/link/chain.rs`, `tests/e2e/continuations/ports/memory.rs`, `tests/e2e/memory/value.rs`, `tests/e2e/memory/read.rs`, prover `tests/support/forged.rs` and `forged/standalone.rs`, and CUDA `memory/read/audit.rs` and `memory/tests.rs::memory_value_translation_follows_the_plan`. The two CUDA checks have no proof to decode: they check the translation against the device schedule, and the second replays a host run of that schedule through it. The structured callers pass their typed checks to the output hook, which runs them before it reads. Until slices 4 and 5 make the router carriers generic, the read entry takes its input cells (`ReadInputs`) from its caller. The host tails and the prover recorder label output fields with the stage name; the labels appear only in test logs.
- **Delete.** `MemoryReadBatchOutputClaims::native_values` and its value twin; the hand reads in `read/verify.rs` and `value/verify.rs`; `check_port_values` (its eager check moves to the structured caller); the prover port loops; CUDA `wire_values` (read and value), the restated self-checks and the late fallback tails; `ProvingBackend::memory_read` and `memory_value`.
- **Tests.** Agreement rows for read and value, whose reuse checks compare the `memory.value` Store and Inc projections with independently named register cells (see [Testing Strategy](#testing-strategy)); the structured double fault and its alias variant. The CUDA library target builds without `test-utils` or any other dev feature. CUDA: `memory/tests.rs::native_memory_batches_match_cpu_bytes`, the `memory/read/tests.rs` tests (`call_only_refuses_missing_and_short_deltas`, `mixed_ports_refuse_missing_and_short_deltas`, `straddle_occurrence_prefix`, `straddle_prefix_expands_past_default_tape`, `straddle_writes_across_scan_stripes`, `native_straddle_occurrence_prefix`, `straddle_targets_and_openings`, `native_straddle_read_value_transcript`), `release/tests.rs::strict_release_straddle_ports_both_suites`, and the read and value `mock-cuda` checks.
- **Lean.** `value/verify.rs::verify_with_advice` (7) and `native_values` in `read/mod.rs` and `value/mod.rs` (1 each): 9.

### Slice 3: `spartan.outer`

- **Verifier.** Hosted members in the engine through `Batch::hosted`; the hosted-only branch of `Instance::new` and the hosted-only batch (see [Standalone family checks](#standalone-family-checks)); `OuterShape` with the sparse, auxiliary and product members, whose domain terminals exist (`bitz/sparse.rs`, `bitz/auxiliary/reduce.rs`, `stages/hosted/gf.rs`). `verify_outer_stream` keeps its name and becomes the single generic entry; `read_body` calls it and keeps its registrations, with the checked sparse, auxiliary and product fields from the typed outputs.
- **Prover and CUDA.** The outer queues of `host_queues!` become the per-group state, checked against `OuterShape`. CUDA `finish_and_replay`, `outer/hosted.rs` and `JointBatch::prove` translate the plan; the joint self-check in `backend/outer/sparse/joint.rs` calls the engine with the hosted framing, reads the bare coefficient from the replayed `Values` and checks point and weight against the engine's `Endpoint` (see [CUDA](#cuda)). `prove_standalone` moves onto the step cursor with the hosted-only plan and keeps its proving logic.
- **Structured callers.** `stages/spartan/lane/verify.rs::verify` (`test-utils`) goes; prover `tests/rest/spartan_lane.rs`, `tests/e2e/outer_schedule/hosted.rs` and CUDA `backend/outer/tests.rs` use the engine with the hosted framing. The nonuniform schedule of `tests/e2e/outer_schedule/hosted.rs` (a width-one round and a round wider than the native maximum) still verifies, and the standalone schedule check still runs before any bind.
- **Standalone callers** (sparse, auxiliary, product and BitZ native members; 15 `prove_standalone` calls in 11 files, 6 `verify_standalone` calls in 5 files): prover `bitz/sparse/tests.rs` (`prove_sparse` with `verify_sparse`), `tests/e2e/outer_schedule/hosted.rs`, `tests/e2e/bitz/auxiliary.rs`, `stages/link/binary/gf_tests.rs`, `prover/bridged/adversarial_tests.rs` (two calls), `tests/e2e/integer_proof/codec.rs`; CUDA `backend/outer/sparse/joint/tests.rs`, `bitz/aux_reduce/folded.rs`, `backend/bitz/native.rs`, `backend/bitz/native/writer/tests.rs` and `backend/bitz/strict/tests.rs` (two calls each in the last three); verifier `tests/round_transcript/vectors.rs` (two calls, including `ordinary_final_relation_rejects_changed_terminal_claim`, which absorbs its input before the draw). Callers that build a schedule with `degree_schedule` switch to `HostSchedule::standalone`. The hosted-only batch supplies their clear input claims from the prepared inputs, with no read; the engine absorbs them in step 3 and reuses them for the coefficients.
- **Delete.** In `verifier/outer.rs`: `verify_outer_in` and its re-export, `verify_batch`, `verify_outer_with_products` and `Verified`, and the restated native equation; `SparseCheck` with `SparseCheck::input_claim`; the `F128` parts of `AuxMember`; prover `OuterProduct::check` and its `ProductCheck`; the verifier's `cfg(test)` `ProductCheck`, after `stages/link/binary.rs::balanced_zbc_split_fails_the_committed_reduction` moves to the engine; `StageDomain::defer_wire` and `append_deferred` with their clear overrides, after the last uses in `verifier/outer.rs`; the outer `verify_hosted*` expansion.
- **Tests.** The hosted copy of `invalid_native_window_leaves_channel_unchanged`; a host batch whose hook returns two native terms for one native member fails the weight split instead of skipping the hosted terminal; the structured replay test captures the existing draws and checks the idle-coordinate product, including zero; `outer_stream_replays_zero_relation` stays (truncation at `len + 1`); the outer work fixture stays. CUDA: `backend/outer/tests.rs::resident_outer_matches_cpu_bytes`, `release/tests.rs::strict_release_mul_only_auxiliary_matches_cpu` and `strict_release_mask63_cuda_matches_cpu_both_suites`, and the outer `mock-cuda` check.
- **Admission.** `Hosting`'s outer fields come from the shape; run the pinned checks.
- **Lean.** `verify_batch` (17), `verify_outer_with_products` (1) and `SparseCheck::input_claim` (1): 19.
- **Census.** In `ledger-sites.py`, the anchor `let (outer, auxiliary, product) = verify_outer_with_products(` becomes the new call line; in `sites_test.py::test_outer_inside_arithmetic_front`, the literal lines for `hosted::reduce_derived(` and that call change to the engine call in `verifier/outer.rs` and the new call line, with the same expected stage.

### Slice 4: `router.cycles`

- **Verifier.** `CyclesShape` with the typed joined gather and the parts above, following `FlagLink::output_slots`, `ClassLink::output_slots` and `LinkDraws::output_slots`; the Inc owner as one shape method; Memory built with the occupied-load flag; the outputs hook in `cycle_batch`'s order (hosted reads before native validation); the post-batch reads of `read_cycles`; the binary and integer coverage identity functions at their sites (see [Bindings outside the batches](#bindings-outside-the-batches)): one count read and bound per product before its residual update and column claim, and the integer equation checked before its vector, with the zero-contribution check kept when no pointer is placed; the `Encoding` vector variant; the rustdoc of `event.rs::EventId` on fixed ordinals. The rustdoc of `Batch::outputs` does not promise native validation before the first hosted read, because `router.cycles` reads its hosted cells first. The prefix producer that feeds `router.cycles` stays until slice 5. The native, port and straddle cells are decoded by `stages/router/cycles/shape.rs::read_links` and `read_straddle` over a `Cells` reader, which the outputs hook, the prover's `finish_stream` and the port tests share. `shape.rs::output_claims` builds the native output claims from the sent cells, copying each alias from the opening it reuses; it replaces `expand`, and `CyclesShape::sent` replaces `values`.
- **Prover and CUDA.** The cycle step builder goes. The optimized prover's `optimized/routers/cycle.rs::RouterCycleMemoryPrepare` reads the occupied-load flag from the Memory relation's wire openings, as `CyclesShape` does, instead of `RouterCycleMemory::sends_inc`, because it controls the `SourceWord::Inc` extraction and the kernel has no shape. CUDA `cycle_slots` becomes the translation, keeping the device-only Inc slot and its check; `hosted_schedule` takes counts from the shape; the CUDA uses of `sends_inc` and `output_claim_count` in `backend/router/cycles.rs` and `backend/router/cycles/tests.rs` move to the shape and the plan's native sent count. `tests/e2e/schedule.rs` (its `output_claim_count` assertions, keeping the expected 18 and 806) and verifier `stages/router/cycles/ports/tests.rs` move to the plan's native sent count too.
- **Structured callers.** `stages/router/cycles/verify.rs`'s `verify`, `verify_converted`, `verify_drawn` and `port_shape` (`test-utils`) go; `PreparedRouterCycles::prove_host` builds its steps from the plan; `tests/e2e/router_batches.rs` (through the test-utils `verifier/lanes.rs::verify_cycles` with the hosted framing), the cycle-port tests, verifier `bitz/bridge/bigint.rs`, prover `stages/router/cycles/ports.rs` and `router_cycle/ports/tests.rs::single_flag_terminal_rejects_a_changed_inc_cell` use the engine, building the member subset from the group listing.
- **Outer schedule.** `tests/e2e/outer_schedule/hosted.rs` stops hosting synthetic members in `router.cycles`, because the engine hosts only the members of the shape; its nonuniform schedules stay checked on `spartan.outer` and `router.slots`.
- **Standalone callers** (port links and the Xbigint cycle member; 1 `prove_standalone` call in 1 file, 5 `verify_standalone` calls in 3 files): prover `stages/link/cycle_ports/tests.rs`; verifier `proof/router_cycle/ports/tests.rs` and `bitz/bridge/bigint/tests.rs` (three calls, which verify `router.cycles` with `bridge.cycle_member`). `cycle_rejects_parent_values_with_one_or_two_endpoints_per_triple` keeps its specific rejection: the same error variant, stage and reason. `bitz/bridge/bigint/link/tests.rs::class_link_outputs_put_inc_link_after_w_c`, which reads the member's `output_claims`, moves to the typed projection before the member wire methods go.
- **Delete.** `HostInput::new`, whose last production users are in `verifier/lanes.rs`, with the old copy of `invalid_native_window_leaves_channel_unchanged`, its one test caller. `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs` (`CycleInputs::read`, `read_native`, `CycleOutputs::read_ports`, `read_straddle`, the accessors and module exports); the order spellings in `stages/router/cycles/mod.rs` (`output_aliases` and `append_member_aliases` if slice 1a kept them for the step builder, `append_member_openings`, `append_routers`, `opening_values`, `output_claim_count`, `append_output_claims`, `validate_output_claims`); `expand`, `expand_for_batch` and `values` in `cycles/verify.rs`; `StraddleCycleMember::wire_outputs` and the other member wire methods of the cycle members; most of `verifier/lanes.rs::cycle_batch` (the name stays) and `CycleBatch`; the inner `dyn` list of `JoinedCycle`; `RouterCycleMemory::sends_inc` and `set_straddle_load`; `RouterCycleValues::inc_link` with the `common_inc_link` field, its twelve `None` writers and its absence assertion in `tests/e2e/known_answers.rs`; `PortLinkValues::inc_cell`; the cycle queue and `TakeStraddleFields`; CUDA `router_member_order!`, the schedule count check, the `CycleProducer::terminal` splice, and `HostedMemberKind`, `check_member_order`, `ResidentCycleBridge` and `ResidentLinkBridge` with their assertions in `device/schedule/router_cycles/bridge/tests.rs::l2_pricing_handoff_and_quadratic_link_programs` (the rest of that test stays); the cycles `verify_hosted*` expansion.
- **Tests.** The split-read truncation and the second straddle cut; the synthetic 144 and 145 admission checks; agreement rows with the three Inc owners, both straddle families and store alone, with field values, built from the production shape cases; their reuse checks compare the typed projections with independently named source fields for the register pair, every Inc owner and the second straddle family's pair (see [Testing Strategy](#testing-strategy)). `cycle_stream_sends_link_cells_once` goes only after the agreement rows check its distinct-field assertion; `mixed_cycle_links_share_increment_and_counts` moves its decoding assertions to the port tests; `offset_cycle_links_straddle_a_gather` uses the plan. CUDA: device `backend/router/tests.rs::device_sessions_match_cpu_router_bytes` and `device_straddle_and_m_scalar_match_cpu_router_bytes`; intended fallback `device_carryless_host_gather_matches_cpu_router_bytes` and `host_sessions_match_cpu_router_bytes`; `backend/router/cycles/tests.rs`; `l2_pricing_handoff_and_quadratic_link_programs`; the cycles `mock-cuda` check.
- **Admission.** `Hosting`'s cycle list stays the straddle windows, now from `CyclesShape`; run all the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `cycle_layout`, `CycleOutputs::read_ports` and `RouterCyclesBatchSumchecks::opening_values`.
- **Lean.** `CycleInputs::read` (10), `read_native` (15), `read_ports` (3), `read_straddle` (5), `cycles/verify.rs::expand` (5), `verify_drawn` (4) and `verify` (1), `PortLinks::inc_owner` (1), `PortLinkValues::inc_cell` (1), `RouterCyclesBatchSumchecks::opening_values` (3), `StraddleCycleMember::wire_outputs` (2, in `Piop/Integer/Bridge/Defs/Configured/Straddle.lean` and `docs/executable-layer/mask3-events.md`): 50. `RouterCyclesBatchSumchecks` and `cycle_batch` keep their names.
- **Census.** The anchor `fn cycle_batch<` stays.

### Slice 5: `router.slots` in prefix mode

- **Verifier.** Prefix mode in the engine (see [Prefix mode](#prefix-mode)): the gather count from the shape checked exactly, `PrefixExit`'s merged degrees for admission, the exit width checked against the plan, and the existing `PrefixExit` errors passed through. `SlotsShape`; `PrefixContinuation` replacing `Pending`, consumed by `router.cycles`, with the adjusted residual and the no-source check kept at the start of `read_cycles`. The slot `verify_stream` keeps its name and becomes the single generic entry; its result stays generic over the value, and the clear caller builds the slot `Output` from it (`slots::clear`). Before any draw it checks the gathers' count and their sources, in order, against the shape's (`SlotsShape::admits`). `Plan` gains its exit through `Plan::with_exit`, which checks it. The straddle value gets its identity function, with separate arithmetic and appended values, at its site in `verifier/commitments/stream.rs` before `router.slots`: each present family's value phase, read, sum check and append, then that same family's `StraddleGather(slot)` phase.
- **Prover and CUDA.** The slot queues (including the binary products kept in the integer-prefix queue) become per-group state, and all three routes check each queued member's gather source (`HostedProver::gather_source`), group by group and in order, against `SlotsShape::groups` and `SlotsShape::sources` before the challenge draw; `HostedRecorder::schedule`'s prefix branch reads the shape through the batch's `Mode`, and checks the members against its gather count and degrees; `hosted_schedule`'s prefix window comes from the shape (`SlotsShape::exit`); before its challenge draw, the slot route translates the plan once against the device job: the native cells and one aggregate gather slot take the input events' actions, and the job's rounds, exit fields and terminals must follow the plan's rounds, exit and outputs one for one, so the exit sits at the plan's round with its width. The skipped slots are the ranges passed to `Values::mark_derived`, and replay writes exactly the sent slots.
- **Structured callers.** The slot `verify` and `verify_converted` (`test-utils`, ordinary mode) go; their callers use the engine over `Decoded`. The caller keeps the `binary-round-admission` preflight before its two challenge lanes and its shape check, and constructs `Decoded` with the hosted framing marked as admitted (see [`router.slots`](#routerslots)). `bitz/bridge/ports/prefix/tests.rs` moves off `read_exit`, `PortExit::check` and `port_exit_fields` before they go.
- **Delete.** `Mix` and `draw_mix`; `verify_inputs`, `verify_stream_in`, `verify_stream_with`, `SlotOutput` and `Prefix` in `bitz/bridge/slots/stream.rs`; `slots/lane.rs`'s `input_in` and `output_in`; `Pending` with `split`, `claim` and `check_gathers`; `Channel::reduce_prefix`, the private `reduce_prefix_with` and the free `reduce_prefix`; `read_exit`, `PortExit::check` and `port_exit_fields` in `bitz/bridge/ports/prefix.rs`; `zbc_tape`; the slots `verify_hosted*` expansion, since the batch's member macro takes `proof.rs::batch_prelude` instead of `batch_geometry`, as `spartan.outer` does.
- **Tests.** The `reduce_prefix` tests move to `reduce_prefix_in`, keeping the truncated-exit case of `prefix_stream_binds_exit_before_the_tail` (the cut at the exit's offset; `reduce_prefix_in` takes the `ExitShape` itself, so no conversion is left to observe) and continuous round indices; `missing_cycle_gather_claim_fails_closed` targets the continuation constructor; `router_slots_stream_binds_gathers_and_port_exit_once`, `exit_fields_absorb_native_then_memory_then_class_deltas` and `admitted_bridge_proofs_send_no_port_exit_fields` stay; the empty-gather memory rejection stays; agreement rows for a straddle-only memory exit with zero deltas and a hash-only prefix with no joined cycle member; the store-only straddle value, with occurrence 1 and no event of occurrence 0. CUDA: `device_rv64i_and_rv64im_strict_prefix_parity`, `release/tests.rs::strict_release_multi_provider_prefix_matches_cpu`, and the slots `mock-cuda` check.
- **Admission.** `Hosting` holds no slot windows; run the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `Channel::reduce_prefix` and `draw_mix`.
- **Lean.** `verify_inputs` (22), `Prefix` (1), `Pending` (2), `Pending::split` (18), `Pending::claim` (2), `check_gathers` (5), `draw_mix` (16), `Channel::reduce_prefix` (21) and `port_exit_fields` (1): 88.
- **Census.** The anchor `fn split<` moves to the continuation constructor, before `pub(crate) fn port_prefix<`; the anchor `let (slots, prefix) = slots::verify_stream_with(` becomes the `verify_stream` call line; `sites_test.py::test_slots_prefix_inside_slots` replaces its `reduce_prefix_in` and `verify_stream_with` lines with the engine call in `bitz/bridge/slots/stream.rs` and the new call line.

### Slice 6: `memory.bytecode`

- **Verifier.** `Shape` with one shared view per Keccak partition and per port family; the parts above; `prepare_ports_stream` builds the port family checks before the engine runs, so their public consistency checks precede the rounds; the port family group lists each family's `plan.members`, then its `plan.link_members`, each with a coefficient and degrees. `prepare_ports_stream` is inverted. The 17 native draws plus one per present consumer and one with a straddle stay in `BytecodeReadAddress::draw_challenges`. The bytecode fold runs right after the engine returns, after the optional static draw; `bytecode_folds` leaves the batch as a domain value. The Keccak partition address gets its identity function, at today's phase-then-address site per partition, with the nonce written ahead of the address and the early members built with the arithmetic address. `verify_linked_batch`, which calls `verify_merged` today, uses a hosted-only batch with the standalone contract.
- **Prover and CUDA.** The bytecode skip ranges and producers use the plan; `open_link_stream` sends the address through the sink, with its identity, before `open_link` appends it. The prover reads its steps from the verifier's plan for the public groups (`verify::events` over `Group::for_checked`); after the hosted prelude, which draws and queues the members after the batch's own draw, it lists the queued members with `state::QueuedMembers` and compares their identities (`HostedProver::bytecode_member`: family, relation and degrees) in order with the groups, refusing a mismatch before the batch absorbs anything. The structured entries `prove_hosting` and `prove_hosting_with_bigint` take the groups from their caller, as `verify_batch` takes its shape, so that a test can host a partition its statement does not declare. CUDA `fold`, the record routes, the projections and `RecordSchedule::terminals` take order from the plan and shape: each proof builds the plan once (`device/schedule/bytecode.rs::Translation`), and both routes translate its input and output cells into the derived slots before the device run and the replay predicate after it, and send every event of the plan, `Skip` included, through the sink before the replay writes or binds; a send that returns other fields fails the route. The parity probes check this translation against the plan with a `Checked` sink, without a GPU; the hosted probe replays through the records route's replay and mask, for a committed and a public program. The self-check in `device/schedule/bytecode/hosted.rs` calls the engine with the hosted framing, reads the bare coefficient from the replayed `Values` and checks point and weight against the engine's `Endpoint` (see [CUDA](#cuda)).
- **Structured callers.** `verify_hosting_with_rounds` and `transcript_outputs` (`test-utils`) go; `tests/e2e/bytecode/mod.rs`, `witness_fixtures/final_pc/forgery.rs`, `EarlyMembers::inputs`, `KeccakChain::read_records`, CUDA `hosted_bytecode.rs::CheckPorts`, `parity.rs`, the hosted-record ports projection, the bytecode record tests and the bigint projections use the engine. The `verify_merged` test at the end of `stages/hosted.rs` and `standalone_rejects_bad_schedules_before_absorbing_claims` move to the engine with `verify_linked_batch`, and `verify_merged` goes.
- **Standalone callers** (Keccak records, M coverage, port families and Xbigint classes; 10 `prove_standalone` calls in 8 files, 8 `verify_standalone` calls in 6 files): prover `bitz/bridge/coverage/tests.rs` (two of each), `bitz/bridge/coverage/equation_tests.rs`, `stages/link/ports/tests.rs`, `stages/link/ports/tests/resident/admission.rs`, `stages/link/ports/tests/resident/sender.rs`, `tests/keccak_port_records/link.rs`; CUDA `device/schedule/hosted_records/tests.rs` (two calls) and `keccak_gkr/records/tests/verify.rs`; verifier the two in the `stages/hosted.rs` tests. `tests/port_batch/columns.rs` moves in slice 7, because it verifies the deferring `reduce.cycles` family and closes it with `FamilyMember::closure`. The comment in CUDA `device/schedule/hosted_records.rs` that names `standalone_prelude` is updated.
- **Delete.** `verifier/memory.rs`: `BytecodeHosts` and `BytecodeEndpoints`; the split closures in `verifier/memory/stream.rs`; in `bytecode/verify.rs`: `AddressMember`, `AddressInputs::reduce_in`, `Reduced::finish_in`, `AddressOutput` and `Inputs::verify_native_stream`, `reduce_stream` and `finish_stream`; `PortCheck` in `stages/reduce/ports/check.rs` (used only by prover tests); `reduce_derived` and `HostedRounds::check_in` in verifier `stages/hosted.rs`, whose last production user after slice 3 is this stage (`begin_in` stays while `begin` uses it); CUDA `CheckVisitor`, `verify_port_suffix`, `PortChecks`, `Group::for_descriptor`'s duplicate order, the `with_checks` helpers and the peer senders; the bytecode `verify_hosted*` expansion.
- **Carrier.** The port carrier's `output_claims` stays until slice 7, because `HostedMember` and the standalone `verify_clear` read it; CUDA `RecordSchedule::terminals` reads the decoded spans.
- **Tests.** The port tests `port_members_match_direct_boolean_sums`, `port_bounds_reject_a_last_word_past_the_ram_domain` and `changed_crossing_records_and_counts_fail` move from `PortCheck` to the engine's hosted-only batch, with a test-local member over `port_terminal`: they check single members against chosen targets, which the family check of the linked batch does not take. CUDA: device `device/schedule/bytecode/tests/parity.rs` (`folded_memory_bytecode_proofs_match_cpu_bytes`, `hosted_memory_bytecode_proof_matches_cpu_bytes`) and `memory/tests/hosted_bytecode.rs::hosted_bytecode_ports_cuda_matches_cpu_bytes`, and the bytecode `mock-cuda` check.
- **Admission.** `Hosting`'s bytecode lists come from the shape; `hosting-first.in` lists Bytecode and Reduction and must give the same golden output.
- **Lean.** `Inputs::reduce_stream` (18), `finish_stream` (22), `verify_native_stream` (2), `transcript_outputs` (8), `BytecodeHosts::members` (3), `KeccakChain::read_records` (1) and the verifier carrier's `host_inputs` (1): 55, including the generator strings in `crates/binary-jolt-lean-gen/src/protocol/bytecode_tests.rs`, `succinct_uses.rs` (`STEPS`) and `bytecode_tables.rs`; regenerate `BinaryJoltQed/BinaryJoltQed/Tests/Protocol/Bytecode.lean` and `CATALOGUE.md` and run the drift checks.
- **Census.** `sites_test.py::test_bytecode_rounds_inside_memory_bytecode` replaces its `prepared.reduce_stream(` line with the engine call in `verifier/memory/stream.rs`; the anchors `let bytecode_error =` and `pub(crate) fn port_prefix<` are rechecked.

### Slice 7: `reduce.cycles`, deferral, the column phase and the rest of the old engine

- **Verifier.** `ReductionShape`; the projected views; the deferral interface (see [Growth deferral](#growth-deferral)) with the closure checks of today's `finish` and `FamilyMember::closure`, and the deferring member counted in the weight split of step 9; `Deferred` with the family data; the column reader over domain values; the consumer in `verifier/openings.rs`; the straddle value as `Factor::Private` in `BitsReduction`'s input. The reduce `verify_stream` keeps its name. `SheetFold` and `HostSchedule::domains` stay, because the prover still uses them.
- **Prover and CUDA.** The batch prover `stages/reduce/cycles.rs::prove_stream` is converted in place onto the plan, and its two callers, `prover/backend.rs`'s `reduce_cycles_stream` and `witness_fixtures/final_pc/forgery.rs`, keep calling it; the sink reaches `prove_column_values_stream`, which replaces its `StreamRecorder::new(wire, "open.columns")` output send with exactly one send of the partials under `column_partials_event()` (stage `open.columns`, the label of its rounds); CUDA `backend/reduce.rs` and `reduce/layout.rs` translate the plan and keep the guarded inverse; upstream `absorb_input_claims` stays as the required trait method, with its old dispatch replaced by the cursor. The linked-port prover `stages/link/ports/batch.rs::prove_ports` (one `prove_standalone` call) uses the hosted-only plan.
- **Standalone callers** (one `prove_standalone` call and one `verify_standalone` call): prover `tests/port_batch/columns.rs`. Then `verify_standalone` and `standalone_prelude` go from `crates/binary-jolt-verifier/tests/support/hosted.rs`, and with them `standalone_prelude_checks_member_rounds`, which calls `standalone_prelude`: its round-bound checks move to the engine's hosted-only branch.
- **Structured callers.** `reduce/cycles/verify.rs`'s `verify` and `converted::verify_inputs` (`test-utils`) go; `tests/tamper.rs::columns_must_be_absorbed_before_drawing_the_opening_point`, the two `tests/tamper/whir.rs` callers and `tests/e2e/segments/mod.rs` use the engine.
- **Delete.** In `reduce/cycles/verify.rs`: the hand path of `verify_stream`, `finish` and `FamilyClosure`; `HostedFamily`, `FamilyMember::closure` and `Closure`; `append_output_claims` in `reduce/cycles/mod.rs`; `verify` in `columns.rs` (tests only) and the `F128` residual argument. The port carrier's `output_claims`. The remaining old engine in `stages/hosted.rs`: `HostedMember`, `member_refs`, `in_member_order`, `HostedEndpoint`, `HostedRounds` (its `check_in` went in slice 6), `reduce`, `HostInput`, `derived_native_inputs`, `reduce_stream`, `Start`, `begin`, `begin_in`, `TerminalError`, `check_terminal`, `idle_selector` (its only caller is `check_terminal`) and `append_outputs`; the rest of `proof.rs::batch_geometry`'s `verify_hosted`, `verify_hosted_with_rounds`, `verify_hosted_deriving_with_rounds`, `native_claims` and `check_outputs`; the backend re-exports. Each item goes when its last user does; those of `router.cycles` go after slice 4. The prover's `state/hosted.rs` queues (`host_queues!`, `distribute`, `HostMembers`, `TakeHosted`, `RestoreHosted`, `PublishHosted`, `TakeHostedOutcomes`) and `HostedProver::absorbs_input` stay: every prover host still queues its members through them, including the BitZ bridges, the Keccak framework and the Spartan lane, and `QueuedMembers` reads the same queues.
- **Tests.** The deferral and zero-degree tests move to the engine; `the_closure_follows_the_branch_and_its_residual` moves with `FamilyMember::closure` and keeps its wrong-branch, missing-residual and short-point failures on the new closure; a deferring member's weight still counts in the split. CUDA: device `backend/reduce/tests.rs::device_reduce_cycles_session_matches_cpu_bytes`; host `host_reduce_cycles_session_matches_cpu_bytes` and `host_zero_m_uses_native_schedule` (not device evidence); the reduce `mock-cuda` check.
- **Admission.** The Reduction entry of `hosting-first.in`; run the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `in_member_order`.
- **Lean.** `check_terminal` (43), `append_outputs` (20), `begin` (17), `reduce` (13), `reduce_stream` (12), `HostedMember` (4), `HostedEndpoint` (1), `in_member_order` (1), `TerminalError::into_batch_error` (1), `HostedFamily` (3), `FamilyMember::closure` (6), `Closure` (3), `verify` in `columns.rs` (3) and `idle_selector` (1, in `Piop/Hosted/Defs/Summand.lean`, retargeted to the engine's weight): 128. The citation of `HostedMember::output_claims` in `docs/executable-layer/mask3-events.md` is edited with `HostedMember`. The reduce `verify_stream` keeps its name.
- **Census.** The `verifier/openings.rs` anchor `let trace = match closure` moves to the new closure match.

### Slice 8: advice, snapshots, the clear boundary, book

- **Verifier and prover.** The advice evaluation and columns and the snapshot vectors get their identity functions, the sink and the domain, with today's framing: the advice evaluation before its rounds (the existing round driver), the accepted columns before the column-point draw, then each present snapshot vector with its own eight draws. The prover's `AdviceChannel::send_round` emits the advice round events from its round index and passes each round through the sink before it writes, appends and grinds; the advice columns go to the wire and the transcript as the sink returns them, while the check and the folding keep the original fields (see [Bindings outside the batches](#bindings-outside-the-batches)). CUDA `reduce_session_advice_stream` and `AdviceLayout::reduce_with_factors` send through the clear sink with the same identities. `Channel::reduce_rounds` goes with its last callers, and its two tests (`sumcheck.rs::equal_length_with_different_round_widths`, `stream/tests.rs::ordinary_stream_checks_inline_nonce_at_its_own_offset`) move to `reduce_rounds_in`. `ClearBoundary` replaces the `Value = F128` bound at the outside consumers.
- **Tests.** The agreement test's advice and snapshot rows, scoped per chunk, including the advice round events (the advice row runs the reduction's prover and verifier alone, because the advised entries take only the clear sink) and an output-only snapshot with occurrence 1 and no event of occurrence 0, and the opaque-value run. CUDA: `backend/continuation/tests.rs::device_resident_snapshot_stream_advised_matches_cpu` and the advice `mock-cuda` check.
- **Lean.** `Channel::reduce_rounds`: 7. `Channel::reduce_window` (21) stays.
- **Book.** Fold this spec into the chapters under [Documentation](#documentation); delete it and its index row.

### Checks for every slice

Each pull request records: `proof_golden`, `tamper` and the PR suites; the verifier library tests with `test-utils`; the agreement test (from slice 1b); `mock-cuda` and the slice's CUDA tests on a CUDA host, by kind; workspace Clippy; the guest audit (`check-guest.sh`, which builds the profiling and maintained guests, runs `crates/binary-jolt-keccak/rv-census/check-closure.py` and compares the trap baselines); `sites_test.py`; the Lean drift checks (`cargo nextest run --locked -p binary-jolt-lean-gen`, the generated-index check, the citation self-test and ratchet, `binary-jolt-lean-gen -- check-routes`); `python3 -B scripts/check_doc_citations.py specs/zk-pads-and-residual.md`, because `scripts/check_doc_citations.py::is_active_doc` does not select that file; the Fiat-Shamir inventory (`JOLT_FS_BLESS=1 cargo nextest run -p binary-jolt-transcript --test fs_obligations --features fs-audit` only if the diff shows a moved site, reviewed site by site; event metadata adds none); the measured production and test line counts from the diff; and the paired timing.

**Lean citations.** A Lean citation names a Rust file and an item in it, and resolves by item name in that file; a signature change keeps it valid, while a rename, move or deletion breaks it. Each slice edits the text of every citation of an item it deletes and rewrites the surrounding explanation where it described the deleted mechanism. The counts above come from `BinaryJoltQed/scripts/citations/check_citations.py` over `BinaryJoltQed/` (Lean and Markdown) and `crates/binary-jolt-lean-gen/src/`: 355 occurrences of the deleted items (1a 0, 1b 0, 2 9, 3 19, 4 50, 5 88, 6 54, 7 128, 8 7), plus the two citations of `output_claims` methods named in slices 6 and 7: at least 355 citations change. These items keep their names and their citations stay valid, though the text around some of them changes: `verifier/outer.rs::verify_outer_stream` (66), the slot `verify_stream` (82), the `verify_stream` of `memory.image` (2), `memory.read` (20), `memory.value` (14) and `reduce.cycles` (28), `RouterSession::read_cycles` (116), `cycle_batch` (50), `verifier/memory/stream.rs::verify` (98), `draw_links` (21), `Channel::reduce_window` (21), `HostSchedule` (13) and `PrefixExit` (6).

### Upstream proposals

After slice 7, propose to the `extension-points` branch:

| # | Proposal | Upstream item |
|---|---|---|
| P1 | A domain-generic generated verifier beside `verify_clear_with`, and a private read on `ClaimDomain` | [`verify_clear_with`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L780-L800), [`ClaimDomain`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-transcript/src/claim_domain.rs#L25-L94) |
| P2 | Hosted members in the fold, including one deferring member | [`begin_batch`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L659-L700), [`expected_final_claim`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1171-L1190) |
| P3 | Hosted groups in the derive (`Vec` members and a `#[hosted]` field kind) | [`plan_field`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1665-L1679), [`option_inner`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1714-L1729) |
| P4 | An emitted plan per batch, and per-field output binding | [`append_output_claims`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1358-L1370), [`SumcheckRecorder`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/recorder.rs#L55-L70) |
| P5 | `impl_stage_prover` taking a recorder built from that plan, with a fallible input step | [`impl_stage_prover`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-prover/src/driver.rs#L682-L700) |

Adopted as they are: the relation traits ([relations.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier/src/stages/relations.rs#L122-L130)), the cell-generic claim derives ([claims.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-protocol-traits/src/claims.rs#L112-L125)), `#[derive(SumcheckBatch)]` with its member callback, `BatchPrelude` with zero extension and `member_output_scales` ([batch.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/batch.rs#L242-L260)), `RoundEncoding::ScheduledWidth`, `grind_round`, and `ClaimDomain` with `ClearDomain`.

## References

- Binary Jolt book: `docs/book/src/05-layout.md` (batching and hosting), `docs/book/src/implementation/prover.md`, `docs/book/src/implementation/crates.md`, `docs/book/src/decisions.md`.
- Paired benchmark runs: `crates/binary-jolt-bench-prod/README.md`.
- Test keep classes: `.claude/skills/test-policy/SKILL.md`.
- Upstream Jolt at [`853ab6046d25`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1-L40), branch `extension-points`, as pinned in `Cargo.lock`.
