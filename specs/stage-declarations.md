# Spec: One declaration per sum-check batch

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-23                     |
| Status | proposed |
| PR          |                                |

## Summary

Binary Jolt proves eight core sum-check batches. Upstream Jolt's `#[derive(SumcheckBatch)]` declares each batch's native members once, but three facts about a batch sit outside that declaration and are written by hand in several places: the members that families add to the batch, the claims the proof carries for the batch and how they are grouped into transcript events, and the values the batch hands to later batches. The prover spells them as run-time queues and index ranges, the verifier as `dyn` member slices and sequences of wire reads, and the CUDA backend as a third copy. The copies drift in ways the golden proof bytes cannot show. Three such drifts have been observed, and each left the clear bytes unchanged: the prover and the verifier gave the `memory.read` port vectors different event identities, a send list lost the skip of an aliased `memory.value` cell, and the cycle router read its cells outside the verifier's value domain.

This spec completes each batch's declaration in the verifier crate. A batch implements one trait, `Batch`, on its prepared public data. The trait gives the batch's plan (its decoder reads and its transcript events), its input and output hooks, its native terminal and its finish. Hosted members implement a second trait, `Hosted`. One engine runs every batch in the same order over any value domain and over either a proof stream or a decoded structured proof. The prover's recorder takes its steps from the same plan, and the CUDA backend translates the plan into its device slots. Proof bytes, transcript calls, draws and first errors do not change.

## Intent

### Goal

Make the verifier crate's declaration of each core batch complete, and drive the verifier's reads, the prover's sends and the CUDA backend's writes from it through one engine and one recorder.

Terms used throughout:

- **Batch**: one sum-check over members that share its rounds and point. The core batches are `spartan.outer`, `router.slots`, `router.cycles`, `memory.read`, `memory.image`, `memory.value`, `memory.bytecode` and `reduce.cycles`.
- **Native member**: a field of the batch's `#[derive(SumcheckBatch)]` struct, with a symbolic relation. The native members' rounds form the **native block**.
- **Hosted member**: a member that a family adds to a core batch, with per-round degrees, an input claim and a terminal, but no symbolic relation. A batch with hosted members is a **host batch**. Hosted members of one kind form a **group**.
- **Shape**: the public facts that decide which groups are present, their member counts and widths. It comes from the admitted family descriptor and the checked statement only.
- **Plan**: for one batch and shape, the ordered decoder reads and the ordered transcript events of the batch's input and output messages, with its round widths and exit, fixed before the batch's first read.
- **Event**: one `crates/binary-jolt-transcript/src/event.rs::EventId` with its action: `Send` (written and bound), `Absorb` (bound, not written) or `Skip` (neither).
- **Read**: one decoder read of consecutive proof fields. A truncated proof reports the absolute offset where the failing read starts.
- **Value domain**: an implementation of `crates/binary-jolt-verifier/src/domain.rs::StageDomain`. `ClearDomain` computes on field values.
- **Sink**: an implementation of `crates/binary-jolt-transcript/src/event.rs::Sends`. `ClearSends` returns each field unchanged and the recorder writes the returned fields.
- **Evidence**: where the engine takes rounds and fields from: a proof stream, or the decoded rounds and fields of a structured proof.
- **Weight** of a member: its coefficient times `BatchPrelude::member_output_scales` for that member at the batch point. The output scale already includes the factor `1 − r` of every coordinate outside the member's window.

### Invariants

| Invariant | Enforced by |
|---|---|
| Proof, key and transcript bytes do not change. | `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes` (13 frozen rows) and the rest of `proof_golden`. No fixture is regenerated. |
| A malformed proof fails with the same error, the same error chain and the same absolute offset as on `main`. | Reads follow today's decoder reads one for one; each batch keeps its error mapping; see [Validation and binding order](#validation-and-binding-order). The `tamper` suite, `crates/binary-jolt-prover/tests/tamper.rs::every_trace_and_static_wire_value_is_bound`, the named truncation tests and the three new rejection cases. |
| Each batch's reads, event order, widths, actions and reuses have one owner: its plan. | Type: the engine reads only through `Wire`, which follows the plan; the recorder walks the plan's steps; CUDA derives its slots from the plan. Test: the agreement test. |
| Event identities reproduce what the prover emits today, except the changes listed in [Event identities](#event-identities). | The agreement test's fixed expectations. |
| A plan depends on public data only. | Type: `Batch::plan` takes the merged round widths and the exit, and the batch is built from the shape and checked statement before any read. |
| Group presence and member counts depend only on the shape, and no configuration moves a member to another batch. | Each host batch's shape lists its groups once; the verifier builds its member list from it and the prover checks its member list against it before the batch writes. |
| The verifier checks one weighted sum of member terminals and never divides by a coefficient or output scale. | `domain.rs::Sum` in the engine; the deferral test moved to the engine. |
| For well-formed proofs of one shape, the verifier does the same domain work. Rejection may stop early. | The agreement test compares operation logs of two programs per shape. |
| The clear verifier's hot path makes one dynamic call per hosted member, not per cell, and allocates nothing per cell. | Review and the paired timing. |
| Admission is unchanged: the same rows are admitted, with the same limits and pinned geometry. | `Hosting` keeps its projection (see [Admission](#admission)); the pinned-geometry tests listed per slice. |
| The verifier lint set and guest closure hold; `binary-jolt-transcript` does not depend on the verifier; no existing crate depends on a ZK crate. | Clippy; `bash crates/binary-jolt-keccak/rv-census/check-guest.sh`; Cargo; `scripts/ci/check_zk_dependency_direction.py`. |

### Non-Goals

- Any zero-knowledge implementation (pads, a recording domain, a padding sink, hidden shape) or any assessment of the security of one.
- Changes to proof bytes, transcript bytes, the format epoch, admitted rows or the Lean proofs. Lean changes are limited to citation text, generator strings and regenerated tables.
- The Keccak GKR internals, the BitZ prime-field checks, the shared tick and the WHIR opening: they keep their own framing (see [Paths that keep their own framing](#paths-that-keep-their-own-framing)).
- Upstream changes. This spec lists proposals; the local version lands first.
- A general expression language for derived cells. Each batch's hooks are ordinary Rust over the domain.
- CUDA kernels. Only the host-side translation of plans changes.

## Evaluation

### Acceptance Criteria

Each slice meets these for the batches and sends it converts; the whole refactor meets them for all eight batches and the outside bindings of [Bindings outside the batches](#bindings-outside-the-batches).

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
- [ ] The slice's added test lines stay below its added production lines, both measured from the diff.

### Testing Strategy

**The agreement test** (keep class (c), ground-truth invariant) lives in `crates/binary-jolt-prover/src/prover/tests/plan_agreement.rs`, beside the existing send tests, so that it can call the private `prove_typed`. Slice 1b adds it with the `memory.image` row; each later slice adds rows for its batches. During the migration the test selects the converted stages on both sides: the prover's sink checks only the selected stages' events and passes every other effect through unchanged, and the verifier's logging domain does the same. For each configuration it:

1. Proves with the prover's sink wrapped in `event.rs::Checked` over the concatenated plan events of the selected batches (inputs, rounds, exit, outputs), and calls `Checked::finish` so that a missing tail or an unused event fails.
2. Verifies the same bytes with a logging domain over `ClearDomain`. For each `receive` in a selected stage, the log compares the received identity with the next expected `Send` identity of the plan, then checks that exactly `width` private fields follow before the next receive. At the end it checks that the plan's `Send` list is used up.
3. Checks fixed expectations at boundaries where a common omission would be silent: the router-cycle input events `Skip` 5 then `Skip` 1 and the nine output events of a Zbc program (listed under [`router.cycles`](#routercycles)); the slot input `Skip` widths 1 then 5; the `memory.value` reuse event and port event; separate `memory.read` RA and WA events; one shared Inc and the flag counts in `router.cycles`; and the `spartan.outer` work counts (24 reads, 1 product, 1 check) of the fixture behind `verifier/outer.rs::outer_work_depends_only_on_shape`, which stays beside the engine with its transcript equality and returned `az`.
4. Proves again with the offset sink (it adds a fixed nonzero offset to every field it sends in the selected stages) and verifies with the inverse domain. The proof must verify only through the inverse domain, and clear replay must fail when the selected stages sent at least one field. This checks the values each `Send` writes and binds, not only their count.
5. Compares the operation logs (operation kinds, public dimensions and positions; no values or challenges) of two programs with the same checked dimensions, partition occupancy, continuation role and schedule.
6. From slice 8, runs one configuration end to end with an opaque value: a test domain whose `Value` is a newtype with no extraction, arithmetic or equality outside the domain (see [Values carried between batches](#values-carried-between-batches)). Before slice 8, each converted stage entry must compile with that domain.

Configurations, each at the smallest `log_T` that reaches the stated shape (the test asserts that the shape was reached): public and committed RV64I; RV64IM; Xkeccak alone (hash gathers in `router.slots`, no joined gather in `router.cycles`); Zicclsm straddles with no port provider (exit of width 2); load straddles only; store straddles only; Xgf128 with pair reads; Zbc; Xbigint; mask 63 (`Configuration::ALL_ON.with(Addon::Xbigint)`); a hosted member over zero variables; final RAM present and absent; a growth row (deferral); advice; and a continuation with first, middle and last chunks (snapshots).

**Three new rejection cases** (keep class (e)), added with the batch they exercise:

- *Split-read truncation* (slice 4). A router-cycle proof cut inside `access_kind` reports the offset where the five-field read starting at `shift_kind` begins, although those five fields belong to two events.
- *Second straddle cut* (slice 4). A proof with both straddle scalars, cut inside the second, fails before any cycle input is bound: the transcript state equals the state before the batch's inputs.
- *Structured double fault* (slice 2). A structured `memory.value` proof with a wrong port length and a malformed round reports the port-length error, which today's eager check raises first.

**CUDA.** Each converted route gets a `mock-cuda` unit check, which needs no GPU: the route's translated input and output ranges and its replay predicate must equal what the plan's steps give, including the device-only straddle Inc slot of `router.cycles`. Where a parity fixture already exists, the route's logical event trace is checked against the plan as well as its bytes. Device tests are listed in three kinds: device tests, which must show a positive device work counter; emulation tests; and intended-fallback tests, which must show the expected fallback. For example, `backend/router/tests.rs::device_carryless_host_gather_matches_cpu_router_bytes` expects zero device cycle work, and the host reduce tests are not device evidence.

**Admission boundary.** No admitted row has 144 front-end members. `admission/descriptor/continuation/advice/tests.rs::fully_occupied_frontend` checks the role-adjusted count of 140 (`MAX_FRONTEND_MEMBERS − 4`) and stays. Slice 4 adds synthetic checks of `proof/resources.rs::frontend_wire_bound` at 144 members (accepted) and 145 (rejected), without claiming an admitted row.

**Existing tests that stay unchanged in content**: `proof_golden`, `tamper` and the PR suites `verifier`, `wire` and `tamper` (`scripts/ci/run_binary_proof_tests.py`), `mock-cuda`, the verifier library tests with `test-utils`, the transcript `event.rs` tests, `binary-jolt-lean-gen`, and the tests each slice names as kept. `stages/hosted.rs::a_member_over_zero_variables_has_no_rounds` stays beside `HostSchedule`, which it tests.

**Moved tests**: `invalid_native_window_leaves_channel_unchanged` gets an engine copy in slice 1b for a native window that overflows (unchanged stream position and transcript); slice 3 adds the hosted case, a two-round hosted member beside a one-round native batch. The old copy goes with the old engine in slice 7. `a_deferring_member_receives_its_weighted_share_as_residual` and `zero_degrees_and_empty_native_batches_are_refused` move to the engine in slice 7. `standalone_rejects_bad_schedules_before_absorbing_claims` becomes an engine test with the same assertions in slice 6, before `verify_merged` goes.

**The four tests in `crates/binary-jolt-prover/src/prover/tests/sends.rs`**:

| Test | Today | Slice and new form |
|---|---|---|
| `offset_sends_verify_only_with_the_offsets_removed` | `zbc_tape`, `Unpad` domain, `TapeBackend` overrides | Slice 1b passes its sink through the new sink parameter and deletes the overrides; slice 5 replaces it with the agreement test's Zbc row, keeping the fixed expectations of step 3, and deletes `zbc_tape`. |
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

Two risks are known. In the shared fat-LTO benchmark binary, prover edits have changed LLVM's inlining of verifier helpers (`PhaseCursor::draw`, `LaneKeccak::absorb` and `squeeze`), costing about 2% of verification with equal proof bytes; `#[inline]` at those helpers fixed it. Measure that first when verification moves. A plan is a few small vectors per batch per proof, built once before the batch.

## Design

### Architecture

Every name in this section without a file path is proposed. Every item cited with its file path exists on `main`.

#### Where the declaration lives

**Decision: in `binary-jolt-verifier`, in two new modules, `stages/wire.rs` (plan types) and `stages/engine.rs` (traits and engine).** The prover already expands its stage drivers from the verifier's `<batch>_members!` callbacks (`crates/binary-jolt-prover/src/stages/mod.rs::impl_binary_stage_prover`), and CUDA depends on both. The prover and CUDA read the plan types through public exports of these modules; `pub(crate)` cannot reach them. `binary-jolt-transcript` keeps only the event types it has today and does not depend on the verifier, and the ZK common crate can still name events through `EventId` and `Action`.

#### Plans

A plan describes each message twice, in one declaration: as decoder reads over wire offsets, and as transcript events over logical positions. The two lists are independent: one read may supply several events, one event may take fields from several reads, and one skip run may name several sources.

```rust
/// One decoder read: `width` consecutive proof fields for destination `slot`.
pub struct Span<K> { pub slot: K, pub width: usize }

/// Cells of a skip run, which are neither written nor bound.
pub enum Cells<K> {
    /// Values the batch computes, from earlier batches or public data.
    Derived { slot: K, width: usize },
    /// Cells that repeat `width` cells of `source` from offset `at`.
    Reuse { slot: K, source: K, at: usize, width: usize },
}

/// One event of a message, in transcript order.
pub enum Event<K> {
    /// The next `width` sent fields, taken from the reads in order.
    Send(usize),
    /// `width` values the batch computes and binds; nothing is written.
    Absorb(usize),
    /// One skip run; it may name several sources.
    Skip(Vec<Cells<K>>),
}

pub struct Part<K> { pub reads: Vec<Span<K>>, pub events: Vec<Event<K>> }

pub struct Plan<K> {
    stage: &'static str,
    inputs: Part<K>,
    rounds: Vec<usize>,
    /// The exit message: the number of rounds before it, and its width.
    exit: Option<(usize, usize)>,
    outputs: Part<K>,
}

impl<K: Copy + Eq + Debug> Plan<K> {
    pub fn new(stage: &'static str, inputs: Part<K>, rounds: Vec<usize>,
               exit: Option<(usize, usize)>, outputs: Part<K>) -> Result<Self, VerifierError>;
    /// Every event of the batch with its action, in transcript order.
    pub fn events(&self) -> Vec<(Action, EventId<'static>)>;
}
```

`K` is a per-batch enum of destinations. `Plan::new` rejects, with `StageClaimSumcheckFailed { stage, reason: "invalid batch plan: …" }`: a round or an exit of width zero, an exit outside the rounds; an empty read, event or skip cell; sent widths that do not cover the reads exactly; a destination declared twice across reads and skip cells of both messages; and a reuse that lies outside its source. An event of width zero is not declared: an empty optional run is omitted.

`Plan::events` yields the input events, then one event per round with the exit inserted before the round that follows it, then the output events. It needs the round widths and the exit, which is why the plan stores them; the batch builds its plan from the merged schedule that `Instance::new` passes it.

#### Event identities

For a claims event, `stage` is the batch label, `message` is `Input`, `Output` or `Exit`, `member` is the number of cells before the event in its message (skipped cells included), `occurrence` is 0, `encoding` is `Encoding::Claims` and `width` is the event's cell count. Round events keep `(Round, member 0, occurrence = round index, ScheduledRound, width = round width)`, and round indices stay continuous across the prefix exit. This is how `crates/binary-jolt-prover/src/recorder.rs::Sender` computes identities today, with one grouping rule that each plan follows: native inputs form one event, adjacent hosted inputs with the same action form one event, and the output message (native and hosted cells together) is cut into maximal runs of one action. A skip run may therefore cover cells of several sources, as in the Zbc router-cycle run at position 18 that covers a Memory cell and three Compare cells.

Three events are new, and each is intended. Each makes a value visible to the sink that today reaches the transcript outside it; none changes a byte:

- `memory.read`: `(Send, Output, 6 + 4p + o, a)` for the RA port vector and `(Send, Output, 6 + 4p + o + a, w)` for the WA port vector. Today the prover writes and binds both outside the recorder.
- `memory.value`: `(Skip, Output, 4 + 2p, 2)` for the RAM member's Store and Inc cells, which reuse the register member's, and `(Send, Output, 6 + 2p, w)` for the WA port vector. Today the reuse is filtered out before the recorder and the port vector is written outside it.

Every other identity is reproduced, and the agreement test pins the boundaries where an omission would be silent.

#### The engine

The engine is one function, `verify`, generic in the batch, the value domain and the evidence. A batch implements `Batch` on its prepared public data:

```rust
pub trait Batch<D: StageDomain>: Sized {
    const STAGE: &'static str;
    type Slot: Copy + Eq + Debug;
    type Inputs;
    type Points;
    type Outputs;
    type Verified;

    /// The native members' degree schedule and windows, relative to the native block.
    fn prelude(&self) -> Read<BatchPrelude<F128>>;
    fn mode(&self) -> Mode { Mode::Ordinary }
    /// The plan for the merged round widths and the exit (rounds before it, width).
    fn plan(&self, rounds: &[usize], exit: Option<(usize, usize)>) -> Read<Plan<Self::Slot>>;
    /// Reads, validates and decodes the whole input message.
    fn inputs(&self, wire: &mut Wire<'_, Self::Slot>, domain: &mut D) -> Read<Self::Inputs>;
    /// The native input claims in member order.
    fn native_inputs(&self, inputs: &Self::Inputs, domain: &mut D) -> Read<Vec<D::Value>>;
    /// Prefix mode: the gather claims that share one mixing draw.
    fn gathers(&self, _inputs: &Self::Inputs, _domain: &mut D) -> Read<Vec<D::Value>> { Ok(Vec::new()) }
    /// The opening points at the native point, before any output is read.
    fn points(&self, native_point: &[F128]) -> Read<Self::Points>;
    /// Reads, validates and decodes the whole output message. Native outputs
    /// are validated here, before the first hosted read.
    fn outputs(&self, wire: &mut Wire<'_, Self::Slot>, inputs: &Self::Inputs,
               points: &Self::Points, domain: &mut D) -> Read<Self::Outputs>;
    /// The native members' final claims, each already multiplied by its weight.
    fn native_terminal(&self, outputs: &Self::Outputs, points: &Self::Points,
                       weights: &[F128], domain: &mut D) -> Read<Sum<D::Value>>;
    /// Runs after the outputs are bound: later draws, registrations, the hand-off.
    fn finish<T: FieldTranscript<F128>>(self,
        checked: Checked<Self::Inputs, Self::Outputs, Self::Points, D::Value>,
        transcript: &mut T) -> Read<Self::Verified>;
    /// The error of a failed batch equation.
    fn mismatch(&self) -> BinaryJoltVerifierError;
}

/// One hosted member. Members are listed in member order.
pub trait Hosted<D: StageDomain, I, O> {
    fn degrees(&self) -> &[usize];
    /// The member's input claim, from the batch's checked inputs.
    fn input(&self, inputs: &I, domain: &mut D) -> Read<D::Value>;
    /// The member's final claim at `point`, or `None` when it defers its
    /// claim to a later batch through `Endpoint::residual`.
    fn terminal(&self, outputs: &O, point: &[F128], domain: &mut D) -> Read<Option<Sum<D::Value>>>;
}

pub enum Mode {
    Ordinary,
    /// `members` gathers of round degrees `degrees` share one mixing draw and
    /// leave after their own rounds through one exit of `shape`.
    Prefix { shape: ExitShape, members: usize, degrees: &'static [usize] },
}

pub enum Ending<V> {
    Ordinary,
    Prefix { alpha: F128, exit: V, port_exit: PortExit<V>, residual: V },
}

pub struct Endpoint<V> { pub point: Vec<F128>, pub weight: F128, pub residual: Option<V> }

pub struct Checked<I, O, P, V> {
    pub inputs: I,
    pub outputs: O,
    pub points: P,
    pub batch_point: Vec<F128>,
    pub native_offset: usize,
    pub endpoints: Vec<Endpoint<V>>,
    pub ending: Ending<V>,
}
// `Checked::native_point()` is `batch_point[native_offset..]`.

pub struct Instance<'h, B: Batch<D>, D: StageDomain> { /* batch, hosted, prelude, schedule, exit, plan */ }
impl<'h, B: Batch<D>, D: StageDomain> Instance<'h, B, D> {
    pub fn new(batch: B, hosted: Vec<Box<dyn Hosted<D, B::Inputs, B::Outputs> + 'h>>) -> Read<Self>;
}

pub fn verify<B: Batch<D>, D: StageDomain, E: Evidence<D>>(
    instance: Instance<'_, B, D>, evidence: &mut E, domain: &mut D) -> Read<B::Verified>;
```

`Read<T>` is `Result<T, BinaryJoltVerifierError>`. `PortExit`, `ExitShape` and `PrefixExit` are today's types in `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs` and `stages/hosted.rs`.

**The checked constructor.** `Instance::new` is the only way to pair a batch with its hosted members and its plan. It takes the native prelude from `Batch::prelude`, and:

- in ordinary mode, builds `HostSchedule::new` from the native rounds and the hosted degrees, shifts each native window by the schedule's native offset (with overflow and bound checks), and places each hosted member at the tail of the batch;
- with no native member (standalone family checks in tests and prover self-checks), uses the hosted-only schedule of `HostSchedule::standalone`, and the plan declares the members' inputs as their production host declares them, and a value the host skips stays skipped;
- in prefix mode, requires at least one gather and no hosted member, and builds `PrefixExit::new` from the native schedule and the gather degrees;
- then builds the plan from the merged round widths and exit, and rejects a plan whose rounds or stage differ from the schedule's.

Errors raised here are `StageClaimSumcheckFailed { stage }` and come before any read or bind. Because the stage builds the batch and the hosted list from one shape, the plan and the members cannot come from different shapes.

**The evidence.**

```rust
pub trait Fields { fn fields(&mut self, width: usize) -> Read<Vec<F128>>; }

pub trait Evidence<D: StageDomain>: Fields {
    type Transcript: FieldTranscript<F128>;
    fn transcript(&mut self) -> &mut Self::Transcript;
    /// Checks the round evidence against the schedule before any input is bound.
    fn admit(&self, stage: &'static str, schedule: &DegreeSchedule) -> Read<()>;
    fn rounds(&mut self, stage: &'static str, schedule: &DegreeSchedule,
              claim: D::Value, domain: &mut D) -> Read<(Vec<F128>, D::Value)>;
    fn prefix(&mut self, stage: &'static str, schedule: &PrefixExit, claim: D::Value,
              shape: ExitShape, domain: &mut D) -> Read<SlotReduction<D::Value>>;
    /// Rejects unused rounds, nonces or fields.
    fn exhausted(&self) -> Read<()>;
}
```

- `ProofChannel` implements `Evidence<D>` for every domain. `fields` is `Stream::vector`, which reports each read's own start offset; `rounds` is `Channel::reduce_rounds_in` and `prefix` is `Channel::reduce_prefix_in`, which reads head, exit and tail in one call. `admit` and `exhausted` do nothing: the stream stays lazy, and a truncated proof fails at the read that runs out.
- `Decoded<'p, T>` holds a transcript, one structured round proof and the sent fields in plan order, and implements `Evidence<ClearDomain>` only, because structured proofs are clear. `admit` validates the complete round inventory with `RoundEvidence::validate` (the schedule, the nonces and any extra entry); `rounds` runs `RoundEvidence::reduce` once and makes the transcript calls of today's structured path; `exhausted` fails with `ProofDecodeError::ProofShape` if the rounds were not taken or a field was left. Structured slot proofs have no gathers, and `prefix` returns an error.

Each structured caller keeps its eager checks on its typed claims, at today's point and with today's error mapping, before it flattens the sent fields into `Decoded`. Duplicate cells, dimensions and points are therefore compared before flattening. For example, the conflicting copies in `tests/e2e/memory/value.rs::value_batch_rejects_inconsistent_points_aliases_and_initial_ram` are still rejected by the typed alias check.

**The wire.** A hook reads through `Wire`, which the engine lends it for one message:

```rust
impl<K: Copy + Eq + Debug> Wire<'_, K> {
    /// Reads the next span, which must be `slot`'s, without decoding it.
    pub fn read(&mut self, slot: K) -> Read<Vec<F128>>;
    pub fn read_array<const N: usize>(&mut self, slot: K) -> Read<[F128; N]>;
    /// Decodes the next `width` read fields. The domain receives each sent
    /// event's identity before the first of its fields.
    pub fn decode<D: StageDomain>(&mut self, width: usize, domain: &mut D) -> Read<Vec<D::Value>>;
    pub fn decode_array<const N: usize, D: StageDomain>(&mut self, domain: &mut D) -> Read<[D::Value; N]>;
    /// Supplies the values of the message's `Absorb` events, in event order.
    pub fn absorb(&mut self, values: &[F128]);
}
```

Raw reads, domain decoding and transcript appends are three separate steps. A hook reads raw fields, validates them as today's code does, then decodes them; the domain sees `receive` once per `Send` event, before that event's first field, and one `private` per field. After the hook returns, the engine checks that every read was made and decoded and that the absorbed count matches, and it binds the message's `Send` and `Absorb` fields in event order at the point given below. A read out of plan order fails with `StageClaimSumcheckFailed`.

**The order.** `verify` runs these steps, which the per-batch tables refer to by number:

1. **Admit**: `Evidence::admit`.
2. **Inputs**: `Batch::inputs` reads, validates and decodes the whole input message.
3. **Bind inputs**: the engine appends the input message's `Send` and `Absorb` fields.
4. **Input claims**: `Batch::native_inputs`, then each hosted member's `input`; their count must equal the prelude's members.
5. **Coefficients**: one draw per member, native members first in canonical order, then hosted members in member order. The running claim is the coefficient-weighted sum of the input claims.
6. **Prefix mix** (prefix mode): `Batch::gathers`, then one α draw, and α times each gather is added to the claim.
7. **Rounds**: `Evidence::rounds`, or `Evidence::prefix` in prefix mode.
8. **Points**: `Batch::points` at the native point.
9. **Outputs**: `Batch::outputs` reads, validates and decodes the whole output message.
10. **Terminal**: the engine computes each member's weight; `Batch::native_terminal` receives the native weights; each hosted member's terminal at its own tail point is added with its weight. At most one hosted member may defer; a second is an error. With a deferring member the engine closes the sum against the final claim to get that member's residual (see [Growth deferral](#growth-deferral)); otherwise it checks the sum. A failure maps through `StageDomain::error` to `Batch::mismatch`.
11. **Bind outputs**: the engine appends the output message's `Send` and `Absorb` fields. No draw falls between step 10 and this bind.
12. **Exhausted**: `Evidence::exhausted`.
13. **Finish**: `Batch::finish` receives `Checked`: the inputs, outputs and points, the batch point and native offset, every hosted endpoint (point, weight, optional residual) and the mode's ending. It makes later draws (for example `static_columns`), and returns the batch's result, which may be a typed continuation.

The stage does everything before step 1: its upstream checks, its draws before the batch, and `Instance::new`.

#### Windows and weights

Only hosted members are tail-aligned. Native windows come from the batch's prelude, relative to the native block, and the engine shifts the block as a unit. So the short final-RAM member of `memory.read` keeps the first address coordinates (`stages/memory/read/ram_output_check.rs::point_offset` is zero), as `proof.rs::native_prelude` and `stages/hosted.rs::begin_in` arrange today.

A member's weight is `ρ_j · s_j`, where `ρ_j` is its coefficient and `s_j` is `BatchPrelude::member_output_scales` for that member at the batch point. Under zero extension the output scale already multiplies `1 − r` over every coordinate outside the member's window; there is no second idle factor. The engine computes the weights once, in step 10, and uses them in the terminal and in the deferred endpoint.

#### Validation and binding order

The engine keeps today's validation and binding times:

- **Inputs before any bind.** A batch's whole input message is read before any input is bound (step 2 before step 3). This is today's order in `router.cycles` (`CycleInputs::read` reads the link vector and both straddle scalars before `begin_in` binds), and it holds for every batch.
- **Native validation before hosted reads.** Where today's code validates native outputs before reading hosted ones, the batch's `outputs` hook does the same: `spartan.outer` validates the native triple before the sparse reads, `memory.bytecode` validates native shape and aliases (and evaluates public columns or reads committed ones) before the hosted outputs, as `AddressInputs::reduce_in` does, and `router.slots` validates aliases on the raw fields before it decodes them.
- **Structured callers stay eager; the stream stays lazy.** Structured callers keep their checks before the stage's draws; `Decoded` admits rounds in step 1; the stream reports truncation at the read that runs out.
- **The error chain.** A malformed round can be a wire error; `verifier/reduce.rs::in_batch` keeps passing those through unwrapped, and `verifier/commitments/stream.rs::read_body` keeps passing Integer errors from outer preparation through unwrapped. Offsets are absolute and unchanged, because the reads are today's reads.

#### Modes

**Ordinary mode** covers seven batches, and `router.slots` without gathers. A slot batch without gathers uses ordinary native rounds and rejects a memory exit, as today.

**Prefix mode** covers `router.slots` when any gather is present:

- **Mix.** The engine draws the native coefficient, then one α shared by all gathers (today `crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`). Gathers have no coefficient of their own.
- **Head.** Six head rounds at degree 2 (`GATHER_DEGREES = [2; WORD_BITS]`), in which the native member and every gather take part.
- **Exit.** One exit event after the head, `(Send, Exit, 0)`, whose width `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::ExitShape::width` gives: 1 (`c_native`), or `2 + increments` (`c_native`, `c_mem`, then one delta per ported Xbigint class and Keccak partition) when memory is set. Memory is set when a port provider exists or any straddle is present. A straddle-only program therefore sends `[c_native, c_mem]`. The exit is read and bound per field inside `reduce_prefix_in`.
- **Tail.** The remaining native rounds carry the native member only.
- **Terminal.** Only the native terminal is checked. Gathers have no terminal and no output.
- **Ending.** `Ending::Prefix` carries α, the exit claim, the port exit and the residual. The slot batch's `finish` turns it into a typed continuation (proposed `PrefixContinuation<V>`, replacing `crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending`), which `router.cycles` consumes.

The continuation keeps `Pending`'s rules. The trace share is the prefix residual plus `c_mem` plus all deltas. The α shares split into integer, binary, Xbigint, hash and straddle-scalar parts; for straddles the constructor validates one trace/RAM pair per family and keeps only the trace entry for the scalar gather (today `Pending::split` takes `step_by(2)`), while the RAM entry belongs to the port path. The trace share goes to Xbigint if present, else the last binary product, else integer, else the straddle scalar; the hash share is zero. With no trace source and a nonzero adjusted residual it fails with `ProofDecodeError::ProofShape` before any cycle draw, at today's point in `read_cycles`. Its constructor keeps the size and missing-gather checks of `Pending::check_gathers`.

The joined cycle gather of `router.cycles` is present exactly when an M, binary product, Xbigint or straddle-scalar source is present. Keccak hash gathers alone give none: an Xkeccak-only program has two hash gathers in `router.slots` and no joined gather in `router.cycles`.

#### Hosted members and shapes

**Decision: the engine takes hosted members as one list of `Box<dyn Hosted<D, I, O>>` in member order, and each host batch's shape lists its groups once.** The verifier builds its list by walking the shape's groups in order; the prover's proof state holds the prover members per group, filled at shape indices, and checks them against the same listing before the batch writes. The verifier's coefficient draws cannot repair a permutation inside a group; this check is what keeps member order. A member reads its cells from the batch's typed inputs and outputs, including cells other members own (`I` and `O` are the batch's `Inputs` and `Outputs`): the router-cycle port links read native cells and the single Inc owner, the second straddle family reads the first's `[code, address]`, the five Keccak link checks of a partition read the flag member's outputs at one shared point, the port family checks read their family's end values, and the growth family reads the native trace columns.

| Host batch and shape | Groups in member order | Present when |
|---|---|---|
| `spartan.outer`: `OuterShape` | sparse (`bitz/sparse.rs` members), auxiliary (`bitz/auxiliary/reduce.rs`), products (`stages/hosted/gf.rs`; GfMultiply then CarrylessMultiply, `bit_width(capacity - 1)` rounds at degree 3, zero rounds at capacity one) | sparse: the prepared sparse geometry has members (placed M may have none); auxiliary: an auxiliary commitment exists; products: a product family has records |
| `router.slots`: `SlotsShape` (prefix mode; gathers, not hosted members) | integer (one M gather per composition source), products (9 GF or 5 Zbc gathers per family), bigint (two RAM, two membership), hash (two), straddle (trace then RAM, per family) | M coverage; product families; Xbigint records; Keccak ports; each straddle family |
| `router.cycles`: `CyclesShape` | ports (Keccak flag links, then Xbigint class links), the joined gather (M, products, Xbigint, straddle scalar), straddles (load, then store) | ports: a port family is occupied; gather: the rule above; straddles: Zicclsm load or store records |
| `memory.bytecode`: `BytecodeShape` | Keccak (five link checks per partition), M (record check), binary (per family), bigint (per occupied class), ports (per port family: its `plan.members`, then its `plan.link_members`, as `stages/reduce/ports/batch/carrier.rs::host_inputs` iterates them) | Keccak ports; M placement with pointer and record height; each binary family; each occupied class; each port family |
| `reduce.cycles`: `ReductionShape` | family | `FamilyDescriptor::has_live_records`, the gate today; slice 7 checks it agrees with `Hosting::before_bigint_records` |

`memory.read`, `memory.image` and `memory.value` host nothing. Pair reads change `memory.read`'s challenges and widths, not its members. Which cells a member sends, reuses or derives is public and lives in the plan. Today's `absorbs_input`, `absorbs_outputs`, `wire_outputs` and `output_claims` member methods go.

#### The eight batches

Notation: `p` is 1 with pair reads and 0 otherwise; `o` is 1 when final RAM is present; `a` and `w` are the accessor and writer counts of the RAM port plan (`fields(true)`); `h` is the number of hosted members. In each table, "stage" means before the engine, and numbers are the engine steps of [The engine](#the-engine). Every batch uses the hooks in the order of those steps; the text below says what each hook reads, validates and returns.

##### `memory.image`

Plan. Inputs: read `Image` (1), `Send` 1. Outputs: read `Columns` (256), `Send` 256. Hooks: `prelude` is `geometry_for_image(log_image_words)`; `inputs` reads and decodes the image; `native_inputs` returns it; `points` derives the opening points; `outputs` reads the columns, validates them (`validate_output_claims`, `validate_aliases`) on the raw fields, then decodes them; `native_terminal` is the weight times the cached output expression with image leaves `ShiftEq` and `WordWeight(lane)` computed once; `finish` draws the static columns and returns the output with the image.

| Today | Engine |
|---|---|
| `from_upstream` | stage |
| `draw_challenges` (draws nothing) | removed |
| read the image (one field) | 2 |
| bind the image | 3 |
| input claim (the image) | 4 |
| one coefficient | 5 |
| rounds | 7 |
| opening points | 8 |
| read 256 columns; `validate_output_claims`, `validate_aliases` | 9 (raw fields, before decoding) |
| terminal, `StageClaimOutputMismatch { stage: 5 }` | 10, `mismatch` |
| bind 256 fields | 11 |
| `static_columns(Face::Image)` | 13 |

The structured caller runs `validate_output_claims` and `admit_rounds` before the engine, as today, then passes `[ram_initial_image] ++ columns` to `Decoded`.

##### `memory.read`

Plan. Inputs: `Skip` of `2 + o` derived cells. Outputs: reads `Registers` (4: `rs1_ra`, `rs2_ra`, `rd_wa`, `registers_val`), `Pair` (`4p`: `pair`, `rs1_reflected`, `rs2_reflected`, `rd_reflected`), `Ram` (2: `ram_ra`, `ram_val`), `Final` (`o`), `PortRa` (`a`), `PortWa` (`w`); events `(Send, Output, 0, 6 + 4p + o)`, `(Send, Output, 6 + 4p + o, a)` and `(Send, Output, 6 + 4p + o + a, w)`, the last two omitted when empty. Four reads make up the first event, and a cut inside `ram_val` reports the start of the `Ram` read. Hooks: `inputs` reads nothing; `native_inputs` evaluates the input expressions with `affine_with`, where `PortTargets` takes `c_mem` as `Factor::Private`; `outputs` reads the six spans, validates aliases on the raw fields, then decodes; `finish` returns the claims, including RA and WA, and the output point.

| Today | Engine |
|---|---|
| `from_upstream` checks (`StageClaimSumcheckFailed { stage: "memory.read" }`) | stage |
| `τ_out` draw when `o = 1` | stage |
| `capture_public_input`; `finish_read` (register scalars, 3 or 6) | stage |
| `RamProtection::draw`: γ, or the RAM-protect phase (`q` when a writer exists, γ, a fold when virtual); `read_memory` installs `c_mem` from `router.slots` without a read | stage |
| `2 + o` coefficients | 5 |
| rounds | 7 |
| points (final RAM at the first address coordinates) | 8 |
| reads `4`, `4p`, `2`, `o`, `a`, `w` | 9 (same reads) |
| `check_outputs`: aliases, then the terminal (`TerminalMismatch { batch: "memory.read" }`) | 9 (aliases), 10 |
| bind natives, then RA, then WA | 11 |

The structured caller keeps its eager port-length check (`ports.fits(fields(true))`) before the stage's draws; the rounds are admitted in step 1, after the draws, as today.

##### `memory.value`

Plan. Inputs: `Skip` of 2 derived cells (the register and RAM inputs; the RAM input's genesis and snapshot leaves are `Factor::Private` when advice or snapshots supply them). Outputs: reads `Registers` (3: `rd_wa`, `store`, `inc`), `Pair` (`2p`: `rd_reflected`, `inc_hi`), `RamRa` (1), `PortWa` (`w`); events `(Send, Output, 0, 4 + 2p)`, then `(Skip, Output, 4 + 2p, 2)` whose cells reuse `Registers` from offset 1 (the RAM member's Store and Inc), then `(Send, Output, 6 + 2p, w)` when there are writers. The port vector follows the derive's outputs. Hooks: `outputs` reads the four spans, validates aliases on the raw fields, decodes; `finish` returns the outputs and the inputs, which the next stages use.

| Today | Engine |
|---|---|
| advice `verify_stream`; each snapshot (256 fields, one absorb, 8 draws) | stage (outside bindings, slice 8) |
| `from_upstream_with_evaluators` (`StageClaimSumcheckFailed { stage: "memory.value" }`) | stage |
| `draw_ordered_challenges`: RAM 2, then registers 2 when `r_out` exists | stage |
| 2 coefficients | 5 |
| rounds | 7 |
| points | 8 |
| reads `3`, `2p`, `1`, `w` (Store and Inc of RAM are not read) | 9 |
| `check_outputs` (`TerminalMismatch { batch: "memory.value" }`) | 9 (aliases), 10 |
| bind `rd_wa`, `store`, `inc`, the pair cells, `ram_ra`, then WA | 11 |

The structured caller keeps `check_port_values` before the draws.

##### `spartan.outer`

Plan. Inputs: `Skip` of 1 native cell, then `Skip` of `h` hosted cells. Outputs: reads `Native` (3: `az`, `bz`, `cz`), then one read per sparse member (Comparison 7, Signed 8, Decoder 3), the auxiliary partials (128) when present, and 4 per product; one `Send` event covers them all, because today the hosted outputs follow the native triple in one run. The native point is a strict suffix of the batch point whenever a hosted member has more rounds than the native block. Hooks: `outputs` reads the native triple, validates it, decodes it, and only then reads the hosted spans; `finish` returns the native point and each hosted endpoint, which `read_body` registers as today (`prologue.register` and `append_sparse`, the auxiliary `into_pending`, `RegisteredProduct::register`).

| Today | Engine |
|---|---|
| sparse prologue nonce (arithmetic shape) | stage |
| `SparsePrologue::verify_in` (binds the prologue tag, draws τ, ξ, α, β and decoder coefficients) | stage |
| `AuxDraw` γ; the `draw_outer` phase; the batch `draw_challenges` | stage |
| `1 + h` coefficients | 5 |
| rounds (`StageClaimSumcheckFailed { stage: "spartan.outer" }`) | 7 |
| points | 8 |
| read `az`, `bz`, `cz`; `validate_aliases`; native term | 9 (read, validate), 10 (term) |
| sparse, auxiliary and product reads | 9, after the native boundary |
| terminal (`TerminalMismatch { batch: "spartan.outer" }`) | 10 |
| bind `az`, `bz`, `cz`, then the hosted fields | 11 |
| endpoint registration | after `finish`, in `read_body` |

Because the native term's arithmetic cannot fail in the clear domain, computing it in step 10 instead of before the sparse reads changes no error.

##### `router.slots`

Plan. Inputs: today's derived `Skip` events (widths 1 then 5 at the fixed boundary). Rounds: six head rounds, the exit, then the native tail, in prefix mode; ordinary rounds without gathers. Outputs: read 5, one `Send` 5. Hooks: `mode` is `Prefix` with the gather count and `GATHER_DEGREES` when the shape has gathers; `gathers` returns the gather claims in shape order; `outputs` reads the five fields, runs `validate_output_claims` and `validate_aliases` on them, then decodes; alias validation therefore precedes the receive; `finish` checks `x[..6] == r_bit` and returns the output point with the continuation.

| Today | Engine |
|---|---|
| `ExitShape { memory: providers ≠ 0 or a straddle, increments: providers }`; empty gathers with memory fail with `ProofShape` | stage |
| `draw_challenges` (two lanes) | stage |
| `draw_mix`: the native coefficient, then α only when gathers exist | 5, 6 |
| head rounds, exit (`c_native`, then `c_mem` and the deltas when memory), tail | 7 (`Evidence::prefix`) |
| points | 8 |
| read 5; validate; receive and decode | 9 |
| terminal (`StageClaimOutputMismatch { stage: 3 }` without a prefix, `StageClaimSumcheckFailed { stage: "router.slots" }` with one) | 10 |
| bind | 11 |
| `x[..6] == r_bit`; the continuation (`Pending::split`) | 13 |

##### `router.cycles`

Plan, inputs. `Skip` of the 5 native inputs; then the hosted inputs: the link vector (one read: Keccak flag links, then Xbigint class links), the joined gather's derived input when present, and one read per occupied straddle scalar (load, then store). Adjacent sends form one event: with a joined gather, `Send` links, `Skip` 1, `Send` straddles; without one, a single `Send` of links and straddles. Empty runs are omitted. For a Zbc program the input events are `(Skip, Input, 0, 5)` and `(Skip, Input, 5, 1)`.

Plan, outputs. The native cells in canonical member order (Variant, Shift, Memory, Compare, Branch), with each member's aliased cells as reuses. The Variant includes the advice cell when present and the straddle counts. Memory is built with the occupied-load flag before its output expression is cached; today `RouterCycleMemory::set_straddle_load` sets the flag and recomputes the expression after construction. Then the hosted outputs:

- each flag link, in `PortLinkMember::output_slots` order: its weights (sent), its native source cells as reuses, its Inc sent only when this is the first Inc owner, and its count (sent);
- each class link: its weight (sent), its source cells as reuses, and its Inc sent only when it is the first Inc owner;
- the joined gather: M weights and reads, each product's weights and reads (plus three reflected values for GF), Xbigint fields, then the straddle-scalar weights and reads;
- the straddles: `[code, address]` once for the first occupied family, then one weight per occupied family; a store-only program sends the store family's own cells and reuses nothing.

The Inc owner is one shape method: the native Inc when the straddle load is occupied (`LinkPresence::of_families`), otherwise the first flag link, otherwise the first class link (`PortLinks::inc_owner`). Reads follow `read_native`, `read_ports`, the gather reads and `read_straddle` one for one: `Variant` 10, the optional advice, the optional straddle counts, `Shift` 5 (`shift_kind`, `pos_ra_0`, `pos_ra_1`, `ram_read_value`, `access_kind`), the optional Inc, `KeyBranch` 3, the optional exit, then the hosted reads. One read may supply two events: for Zbc the `Shift` read supplies the events at positions 12 and 17. The Zbc output events, which the plan reproduces and the agreement test pins, are:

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

Hooks: `inputs` reads the link vector and both straddle scalars and decodes them, with nothing bound until step 3; `native_inputs` returns the five folds from `router.slots`; `outputs` reads the native cells, validates them, then reads the port, gather and straddle cells; `finish` checks that the gather endpoint equals `r_3` and returns the values that `straddles.bind`, the Xbigint preparation and the coverage reads use.

| Today | Engine |
|---|---|
| `check_gathers`; `from_upstream` | stage |
| `draw_links` phase; `draw_challenges` | stage |
| `CycleInputs::read`: link vector, optional load, optional store | 2 |
| bind links and straddle scalars | 3 |
| 5 native coefficients, then ports, gather, straddles | 5 |
| rounds | 7 |
| points | 8 |
| `read_native`, `read_ports`, gather reads, `read_straddle`; `validate_output_claims`, `validate_aliases` | 9 |
| `check_outputs` (`TerminalMismatch { batch: "router.cycles" }`) | 10 |
| bind native, then member fields | 11 |
| gather endpoint equals `r_3` | 13 |
| `straddles.bind` (β from values already read), Xbigint, product counts, column draws, integer coverage | after `finish`, in `read_cycles` |

##### `memory.bytecode`

Plan. Inputs: `Skip` 1 native, then the hosted input runs (`Skip` `h` today). Outputs for a committed program: one `Send` of `257 + Σ` (the address, the 256 columns, then the hosted outputs in group order). For a public program: `Send` 1 (the address), `Skip` 256 (the columns, derived from the public bytecode by `public/bytecode.rs::packed_bytecode_columns`), then `Send` Σ. Hooks: `outputs` reads the address, evaluates or reads the columns, validates native shape and aliases, and only then reads the Keccak, integer, binary, Xbigint and port outputs; `finish` draws the static columns for a committed program and returns the endpoints from which the port and record checks are completed.

| Today | Engine |
|---|---|
| `from_upstream`; `check_public_halt` (`FinalPcNotHalt`) | stage |
| 17 draws, one per consumer, one more with a straddle | stage |
| per Keccak partition: phase, read the address, append it (`KeccakChain::draw_records`) | stage (an outside binding) |
| `BinaryRecords` phases; `prepare_ports_stream` (the `Ports` phase) | stage |
| `1 + h` coefficients | 5 |
| rounds | 7 |
| points | 8 |
| read the address; evaluate or read the columns; `validate_output_claims`, `validate_aliases` | 9, before the hosted reads |
| Keccak, integer, binary, bigint and port reads | 9 |
| `finish_in`, `check_in` (`TerminalMismatch { batch: "memory.bytecode" }`) | 10 |
| bind the address, the columns when committed, the member fields | 11 |
| `static_columns(Face::Bytecode)` when committed | 13 |

`prepare_ports_stream` is inverted: the port members are built before `Instance::new`, and the port endpoints are taken from `Checked` after the engine returns.

##### `reduce.cycles`

Plan. Inputs: `Skip` of the native inputs, then the family's input when present. Outputs: read `Columns` (the trace column count), one `Send`. Hooks: `native_inputs` evaluates the input expression, in which the straddle value is a private factor (`StraddleColumns`, from `derive_input_term`, as `Factor::Private`), and it enters the claim before the first round as today; `outputs` reads the column vector, decodes it, and builds the projected views (`ReduceCyclesBatchSumchecks::expand_columns`: members 0 and 1 project chunks from member 2's columns, member 3 uses the chunk mirror); the family's `terminal` returns `None` when it defers; `finish` builds the deferred closure from the deferring endpoint and returns it with the family data that the column phase needs.

| Today | Engine |
|---|---|
| `from_upstream` (straddle from the Address cell, `with_inc_link`, `with_bridge`) | stage |
| `draw_family`; native `draw_challenges`; family γ | stage |
| 4 native coefficients, then the family's | 5 |
| rounds | 7 |
| points | 8 |
| read the columns; `expand_columns` | 9 |
| `check_terminal`; the family defers with residual = value − expected | 10 (`Sum::close`) |
| bind the columns | 11 |
| `finish`: `Closure::Columns { point, weight, residual }` | 13 |

The non-growth `SheetFold` branch keeps its own path.

#### Errors and offsets

Every error variant, batch name and offset stays. Each batch's `mismatch` and stage code keep its mapping: `memory.image` maps a terminal mismatch to `VerifierError::StageClaimOutputMismatch { stage: 5 }`; `router.slots` to `StageClaimOutputMismatch { stage: 3 }` without a prefix and `StageClaimSumcheckFailed { stage: "router.slots", .. }` with one; `spartan.outer` to `StageClaimSumcheckFailed { stage: "spartan.outer", .. }` for malformed rounds and `TerminalMismatch { batch }` for the terminal; the hosted batches, `memory.read` and `memory.value` to `TerminalMismatch { batch }`. Plan and instance errors are `StageClaimSumcheckFailed { stage }` and occur before any read.

#### Values carried between batches

The carriers that hold a private value of one batch for a later batch become generic over the value in the slice where their consumer moves: the image output `ram_initial_image` (slice 1b); `RamReadPorts::memory` (`c_mem`), `RamValEvaluation`'s `ram_initial_input`, `snapshot_input` and `snapshot_output` with `AdvisedRam::genesis` and `SnapshotEvaluations`, and the read output's claims (slice 2); the outer outputs (slice 3); the prefix continuation (slice 5); `BytecodeReadCycle`'s `bytecode_folds` (slice 6); `BitsReduction`'s straddle values, `TensorClaim::value` and `FamilyMember::input_claim` (slice 7). `BitsReduction::draw_challenges` mixes the straddle values with `challenge_vector` and public weights today; slice 7 keeps that call, computes the weighted private value with the domain's `scale` and `add`, and supplies it to the input evaluation as `Factor::Private`, with identical clear arithmetic.

One domain is threaded through all stages from slice 1b. The paths outside the engine (the WHIR requests, `verifier/openings.rs`, `ColumnsClaim::opening`) need field values. **Decision: the only clear extraction is one boundary function, called at those named consumers.** It is a method of a proposed trait `ClearBoundary: StageDomain` (`fn field(&self, value: &Self::Value) -> Read<F128>`), which `ClearDomain` and the opaque test domain implement. Only the outside consumers name `ClearBoundary`; the engine and the converted carriers stay generic over `D::Value` with no such bound, and a converted stage cannot call it. Each slice also compiles its converted stage entries against a test handle that implements `StageDomain` but not `ClearBoundary`, with a value that has no extraction, arithmetic or equality.

#### Growth deferral

When the descriptor grows, the `reduce.cycles` family member defers its terminal to the `open.columns` phase. Let `c` be the running claim after the last round, and for each member `j` let `w_j = ρ_j · s_j` be its weight and `t_j` its terminal at its point. With deferring member `d`, the residual is

`u = c − Σ_{j ≠ d} w_j · t_j`,

computed without division, also when a weight is zero. At most one member defers; a second is rejected.

**Interface.** `Sum::close(self, domain, target) -> Result<V, D::Error>` (a new method beside `Sum::check` in `domain.rs`) folds the whole sum, pending products included, against the target and returns the residual as one domain value. The clear implementation is today's subtraction. Another domain sees every pending product through `ClaimDomain::product` inside `close`, records its own constraints, and returns one value that `Channel::reduce_rounds_in` accepts as a claim. The engine puts the residual on the deferring member's `Endpoint`, which keeps its point and weight even when the residual is zero. The batch's `finish` moves it into the closure (proposed `Deferred<V> { point, weight, residual }`, without `Clone`), together with the family data that Ψ needs.

The column phase then draws one δ per trace column, then `b` (`ColumnMix::draw`), takes `b · (u + Σ_y δ_y · C_y)` as its input claim, reduces it, reads the 128 partials, binds them per field, and only then checks `b · Ψ(q) · bits_at` with the family weight `w_d` inside Ψ. Neither `u` nor the input is sent. This runs after `phases.finish()`, as today. The column reader and its consumer in `verifier/openings.rs` move in the same slice as the closure.

#### The prover recorder

The upstream-shaped stage drivers stay (`impl_binary_stage_prover`). The recorder (`StreamRecorder`, and `ClaimRecorder` for structured proofs) walks the plan's steps, `Plan::events` with reuses mapped to `Skip`, through a step cursor.

**Ownership.** The stage owns the cursor and lends it to the recorder for the batch. Upstream `SumcheckRecorder::absorb_input_claims` returns unit and upstream `finish` takes the recorder by value. The cursor therefore cannot report an error from inside those calls, and it must outlive the recorder for the steps after `finish`. A mismatch inside a unit-returning call is stored in the cursor, and the stage returns it at its next fallible point.

**Validation before effects.** The stage validates the complete input shape and lengths against the plan before upstream `begin_batch`. It validates each later supplied segment (hosted inputs, the exit, the native outputs, the hosted outputs, the port vectors) before that segment's first effect, and checks the end of the plan after the tails. A failed proof is discarded: earlier rounds cannot be unwritten, and atomicity is per segment, never per proof.

**What each supplier passes.** One rule: a supplier passes one value per logical cell of its segment, in plan order, reuse and derived cells included; the cursor writes and binds `Send` cells, binds `Absorb` cells, and drops `Skip` cells.

| Supplier | Passes |
|---|---|
| upstream `absorb_input_claims` | every native input claim (all derived today) |
| `HostedRecorder` hosted inputs | one value per hosted member; zero for a member whose input is skipped, as today |
| `HostedRecorder` exit | `exit_fields`: `c_native`, then `c_mem` and the deltas when memory is set |
| `curate` (native outputs) | the native cells in plan order, alias cells included. For `memory.read` and `memory.value` it also passes the port vectors after the native cells, and they go through the same cursor; `read.rs::prove_stream` keeps its own copy of RA and WA for later stages. |
| `HostedRecorder::finish_hosted` | the native cells, then each hosted member's cells in member order, as one vector |
| adjacent sends | the vector named in [Bindings outside the batches](#bindings-outside-the-batches) |

Today the native router-cycle supplier omits its alias cells (the `output_aliases` hook) while the port members' source cells occupy positions that `cycle_layout` skips. Slice 4 makes the native supplier pass its alias cells too, which deletes the `output_aliases` and `native_inc` arms of `impl_binary_stage_prover`. The `curate` closures stay as the supplier hook. Without them `impl_binary_stage_prover` would fall back to the derive's `opening_values`, which puts the read port vectors before `ram_final` and would bind them twice. Each converted output claims struct gives its cells per plan slot, and the plan's event order flattens them. The flattening rule has one owner.

**Hosted state.** `HostedRecorder` keeps its round combination and exit vector. The prover's proof state holds the hosted members per group, restored on CPU fallback and checked after device completion as `PublishHosted::from_device` does today.

#### CUDA

The CUDA backend implements `ProvingBackend` with its own drivers. It extracts a schedule from a dry run (`crates/binary-jolt-transcript/src/schedule/extract.rs::extract`), runs it on the device sponge, and replays it on the host with `schedule/execute.rs::replay_filtered`. `binary-jolt-transcript` does not learn about plans.

- **Extraction.** Extraction stays an all-slot scratch run with `ClaimRecorder::default()`, without the caller's sink, as `backend/memory/composite.rs::capture`, `backend/router/cycles.rs::schedule` and `backend/reduce/layout.rs::extract_schedule` do today. `Layout::record` checks that the dry run absorbed every declared slot in order; applying the proof's skips there would fail before the device runs.
- **Translation.** Before the device run, each route translates the plan's steps once into its device ranges and replay decisions. The translation distinguishes four kinds of cell: aggregate slots (all prefix gathers of `prove_router_slots` share one input slot); aliases with no slot; device-only checked slots (the straddle Inc slot of `backend/router/cycles/prove.rs`, which keeps its consistency check); and host tails (the read and value port vectors, written by the host after the device result). From the translation come both the ranges passed to `Values::mark_derived` (disjoint and increasing) and the boolean write predicate passed to `replay_filtered`.
- **The sink.** Device replay supports clear output and observation only. Before launch, a route given a sink that transforms values either selects the CPU route or returns a typed unsupported-mode error; it never ignores the sink.
- **Self-checks.** The CUDA self-checks that call `verify_hosted` today call the engine over `Decoded`.
- **The reduce inverse.** `backend/reduce/layout.rs::CyclesSchedule::finish` keeps its guarded coefficient inverse with its three cases: a nonzero coefficient divides the residual, a zero coefficient with a zero residual gives zero, and a zero coefficient with a nonzero residual is a relation error. The device completion interface takes an unweighted final claim and `HostedOutcome::residual` reapplies the coefficient. This prover-side inverse is what turns the weighted residual back into that claim. The verifier never divides.

Routes, by batch: image `backend/memory/image.rs`; read `backend/memory/read.rs` and `read/fold.rs`, through `backend/memory/composite.rs`; value `backend/memory/value.rs`; outer `backend/outer.rs`, `outer/hosted.rs` and `outer/sparse/joint.rs`; cycles `backend/router/cycles.rs`, `cycles/prove.rs` and `device/schedule/router_cycles/bridge.rs`; slots and cycles `backend/router/schedule.rs::hosted_schedule` (counts, fields and window mode); bytecode `backend/memory/bytecode.rs`, `bytecode/records.rs`, `bytecode/records/peers.rs`, `device/schedule/bytecode/hosted.rs`, `device/schedule/bytecode/projection.rs`, `device/schedule/hosted_records/projection.rs` and `device/schedule/bigint/bytecode.rs`; reduce `backend/reduce.rs` and `reduce/layout.rs`; advice `backend/continuation/advice.rs` and `device/advice.rs`.

#### Bindings outside the batches

These transcript bindings sit between batches. Each moves onto a plan, the sink and the domain in the slice named, with today's framing, validation and nonce positions. For each, the values used in arithmetic are separate from the values appended, and the table says when the sink runs relative to the existing bind.

| Binding | Today | Event identity | Sink timing | Slice |
|---|---|---|---|---|
| Keccak partition address | `stages/link/keccak/port_link.rs::open_link_stream` calls `shape.open_link`, which appends the address and then writes it; `KeccakChain::draw_records` draws a block, then reads and appends the address per partition | one `Send` per partition, `member` = partition index | the sink returns the field before the append; the verifier receives before the read | 6 |
| Binary coverage | `prover/batches/gf.rs`; one `[count]` per product read after the cycle batch, one `Fields128` append | one vector event per product, `member` = product index | before the append | 4 |
| Integer coverage | `bitz/bridge/committed.rs`; `read_coverage`, then `check_coverage` with one `Fields128` append; without M, `check_port_advice_coverage` with no transcript call | one vector event; none in the empty case | `write_coverage` calls `check_coverage`, which binds before the emit callback; the sink runs before that bind | 4 |
| Straddle value | `bitz/bridge/straddle.rs` writes outside the sink; `read_body` reads `vector(3 + point.slot)`; the writer and `ValuePoint::register` share one function that checks the clear sum and appends the same fields | one vector event per straddle family, `member` = family index | the shared function takes the arithmetic values and the appended values separately; the sink transforms only the appended ones | 5 |
| Column phase | `prove_column_values_stream`; rounds, then 128 partials bound per field before the check | the column plan's events | as in a batch | 7 |
| Advice | `stages/memory/advice.rs`; CUDA `backend/continuation/advice.rs::reduce_session_advice_stream` and `device/advice.rs::AdviceLayout::reduce_with_factors`; the evaluation appended before the rounds, 256 columns read, checked, bound per field before the column-point draw | the advice plan's events | as in a batch | 8 |
| Snapshots | `prover/batches.rs` (`snapshot.in`, `snapshot.out`); 256 fields each, one `Fields128` absorb each, then 8 draws | input `member = 0`, output `member = 1` | before the absorb | 8 |

`Straddles::bind` draws β from values already read; it is not a proof read. Vector events use a new `Encoding` variant for a vector bound as one message (proposed `Encoding::Vector`), added in slice 4 where the coverage vectors first need it.

Slice 1b threads one borrowed sink (`sends: &mut dyn Sends<F128>`, one dynamic call per event) through the `ProvingBackend` stream methods, `prove_from_outer` and chunk proving, and one domain through `verify_body`, `read_body`, the memory stream and chunk replay (`replay_chunk_bytes` and `run_stream_in` take the caller's domain). The promise that a new domain or sink needs no per-stage code covers the eight batches and these bindings.

#### Admission

`crates/binary-jolt-verifier/src/hosting.rs::Hosting` keeps the projection that admission and pinned geometry compare today: which windows count (its cycle list holds straddle windows only), the member limits (`MAX_FRONTEND_MEMBERS = 144` through `proof/resources.rs::frontend_wire_bound`, which counts native and projected hosted members, member-round slots and maximum lengths separately), and `round_geometry`. Each host slice derives `Hosting`'s fields for its host from the complete shape, and keeps the joined gather and port links out of the cycle list. The checks: `statement/registration/pinned.rs` (the `round_geometry` comparison against `Hosting::from_integer_schedule`), `proof/tests/envelope.rs`, `admission/descriptor/continuation/advice/tests/headers.rs::pinned_m_first_accepts_the_bound_recipe`, `fully_occupied_frontend`, the hosting fixtures `tests/fixtures/hosting-first.in` and `hosting-feat.golden`, and the synthetic 144 and 145 checks of [Testing Strategy](#testing-strategy). No fixture is regenerated.

#### Paths that keep their own framing

Four paths stay outside the engine and are not changed: the Keccak GKR and its wrapper framing, with the Keccak link stream that serves it (`stages/link/keccak/stream.rs`); the BitZ prime-field checks; the shared tick (`crates/binary-jolt-verifier/src/chains.rs::Chains::ticks`, written by `crates/binary-jolt-prover/src/bitz/exponent/wire.rs::TickRecorder`, which binds through the upstream recorder before it writes); and the WHIR opening. The Keccak partition address of `memory.bytecode` preparation is not part of the GKR path and moves in slice 6.

#### Public items

The top-level entry points (`verify(VerifyRequest)`, `prove`, `ProverPreprocessing`, `VerifierPreprocessing`, `Statement`, `FORMAT_EPOCH`) do not change.

| Crate and item | Change |
|---|---|
| transcript `event::{EventId, Sends, ClearSends, Checked, Action, Message, EventError}` | unchanged |
| transcript `event::Encoding` | gains a vector variant in slice 4 |
| verifier `<batch>_members!` callbacks and the `*BatchSumchecks` structs | unchanged |
| verifier `stages::wire::{Span, Cells, Event, Part, Plan}` and `stages::engine::{Fields, Evidence, Decoded, Wire, Mode, Ending, Endpoint, Hosted, Checked, Batch, Instance, verify}` | new and public, because the prover and CUDA use them |
| verifier per-host shapes | new |
| verifier `stages::hosted::{HostedMember, HostedEndpoint, in_member_order, reduce, reduce_stream, begin, append_outputs, verify_merged}` and `proof.rs`'s `verify_hosted*` | removed with their last caller (slices 3 to 7) |
| verifier `stages::hosted::{HostSchedule, PrefixExit, boolean_rounds, idle_selector}`, `hosting::Hosting` | kept |
| verifier `verifier::verify_outer_in` re-export | removed in slice 3; `verify_outer_stream` stays as the single generic entry |
| prover `recorder::{ClaimLayout, ClaimBinding}` and the `StreamRecorder` builders | removed (slice 1a) |
| prover `prover::backend` re-exports `HostMembers`, `MemberGroup`, `PublishHosted`, `RestoreHosted`, `TakeHosted` | removed (slice 7); `HostSchedule` and `PrefixExit` stay |
| prover `ProvingBackend` stream methods | take the sink (slice 1b) |
| prover `ProvingBackend::{memory_image, memory_read, memory_value}` | removed (image in slice 1b, read and value in slice 2); a public trait change, noted in each pull request |

### Alternatives Considered

- **Continue converting stage by stage by hand.** Each conversion re-spells sends, hosts and hand-offs on three sides, and each observed drift passed the golden table. It also leaves an `F128` path beside each domain path.
- **One list of events with spans inside them.** A read and an event are not nested: a Zbc router-cycle read supplies two events, and one memory-read event takes four reads. Nesting either way changes a truncation offset or an event identity.
- **One view builder after all reads.** The input claims are needed before the rounds and the outputs only after them, and a single builder cannot run in time; the engine has an input hook and an output hook.
- **Typed hosted structs with one type parameter per group and a field-list macro.** The engine needs only an ordered list with one call per member; a dynamic call per member costs nothing measurable, and the group order still has one owner in the shape.
- **A separate protocol crate.** It adds no dependency edge the verifier crate lacks, and moving relations, claims and declarations would break every Lean citation of a moved item, because citations resolve by file and item name.
- **A second proc macro** for hosted groups or plans. Ordinary trait impls are enough, and the native part already comes from upstream's derive; the right home for hosted groups in the derive is upstream (proposal P3).
- **Upstream's `verify_zk`.** At the pinned revision it rejects zero extension and returns `ProtocolAxisUnimplemented` in characteristic 2, and it lowers to a different masking scheme.
- **Prefix gathers as hosted members with dummy terminals.** It needs fake terminals and per-gather coefficients, which change the first round's draws.
- **Merging port vectors into the native output event.** Maximal runs would merge them; separate events keep one event per supplier vector, which the fixed expectations of the agreement test pin.
- **One transcript message per output vector** (upstream's `append_output_claims`). `stages/mod.rs::append_output_values` documents that a vector and separate fields give the same unframed Keccak state but different recorded messages; the plan keeps the exact message sequence.
- **Removing the CUDA reduce inverse.** The device completion interface would need a weighted final claim, which changes every completion caller for no byte change.

### Open points

None. The clear boundary is decided in [Values carried between batches](#values-carried-between-batches), the unused `ProvingBackend` defaults in [Public items](#public-items), and the CUDA reduce inverse in [CUDA](#cuda).

## Documentation

- `docs/book/src/05-layout.md`, "Batching and hosting": each core batch has a fixed list of hosted groups whose presence the public configuration decides; ordinary and prefix modes; add the groups to the stage table.
- `docs/book/src/implementation/prover.md`, "Layers": one paragraph on the declaration, the plan, the engine and the recorder; its "In the code" paragraph names `stages::wire` and `stages::engine`.
- `docs/book/src/implementation/crates.md`, "Layering rules": the verifier crate defines batches and plans; the transcript crate defines events only.
- `docs/book/src/decisions.md`: the rationale of [Alternatives Considered](#alternatives-considered).

Each slice also fixes rustdoc and comments that describe what it removes (for example, the `stages/mod.rs` comment that names `hosted::append_outputs`, the slot rustdoc that lists only M, Xbigint and Keccak gathers, and the `state/hosted.rs` description of host groups). Slice 8 folds this spec into the book and deletes it with its index row.

## Execution

Each slice is one pull request that merges on its own with green CI. It moves its batches' verifier readers, prover producers, proof state, CUDA routes, structured callers and tests, and deletes what they supersede. No batch has an old and a new checking path at once: `proof.rs::batch_geometry` is split so that geometry generation stays for every batch while each converted batch loses its `verify_hosted*` expansion and that expansion's callers. No adapter lives across pull requests, and nothing is added before the slice that uses it. Each support item goes with its last real caller, as the slices below list.

### Slices

Added production lines are estimates scaled from the measured size of the engine and plan types (about 900 nonblank lines with both modes) and of the `memory.image` declaration (about 150). Removed lines estimate the deleted parts of these files, whose nonblank production sizes on `main` are: prover `recorder.rs` 440, prover `stages/hosted.rs` 753, prover `state/hosted.rs` 202, verifier `stages/hosted.rs` 705, `verifier/outer.rs` 319, `proof/router_cycle/stream.rs` 148, `verifier/lanes.rs` 506, `bitz/bridge/slots/stream.rs` 242, `stages/memory/bytecode/verify.rs` 624, `read/verify.rs` 625, `value/verify.rs` 369, `image/verify.rs` 236, `reduce/cycles/verify.rs` 337, `reduce/cycles/family/hosted.rs` 325, `router/cycles/mod.rs` 196, `router/cycles/verify.rs` 376, CUDA `device/schedule/router_cycles/bridge.rs` 820, and the `batch_geometry` macro 262. Test lines count added lines in test files, in-module tests and test support, measured from each pull request's diff.

| Slice | Content | Prod. added | Prod. removed | Test added | Lean citations |
|---|---|---|---|---|---|
| 1a | Recorder step cursor with every existing supplier converted | ~250 | ~300 | ~60 | 0 |
| 1b | Plan, ordinary engine, `memory.image`, proof-wide sink and domain, first agreement row | ~1,150 | ~170 | ~300 | 0 |
| 2 | `memory.read` and `memory.value` | ~400 | ~600 | ~120 | 9 |
| 3 | `spartan.outer`; hosted members in the engine | ~400 | ~330 | ~80 | 19 |
| 4 | `router.cycles` with its post-batch reads and coverage | ~550 | ~850 | ~150 | 48 |
| 5 | `router.slots` in prefix mode; the straddle value | ~350 | ~500 | ~100 | 88 |
| 6 | `memory.bytecode`; the Keccak partition address | ~450 | ~700 | ~100 | 54 |
| 7 | `reduce.cycles`, deferral, the column phase, the rest of the old engine | ~400 | ~1,500 | ~150 | 127 |
| 8 | Advice, snapshots, the clear boundary, book | ~200 | ~100 | ~80 | 7 |
| **Total** | | **~4,150** | **~5,050** | **~1,140** | **352** |

The net is about −900 production lines, well short of −2,000. Each batch gains a declaration of 100 to 300 lines while losing its hand-written reader, and the schedule, exit and round code of the old engine survives. Slice 1b is about twice the 600-line aim, because the plan types and the engine (about 800 lines without prefix mode) cannot merge without their first user and the sink threading.

### Slice 1a: the recorder step cursor

- **Prover.** The recorder walks steps through a cursor the stage owns (see [The prover recorder](#the-prover-recorder)). Every supplier builds its steps directly with today's identities: the 21 `ClaimRecorder::derived_inputs()` callers in 17 files (one `Skip` step), `memory.image`'s sent input, `memory.bytecode`'s skipped columns, `cycle_layout` (becomes a step builder, deleted in slice 4), the hosted input bindings, the slot exit and `alias_outputs` (reuse steps). `HostedRecorder::stream`, the only user of the seven `StreamRecorder` hosted methods, moves onto the cursor in the same change. `ClaimRecorder::default()` stays for the 16 CUDA extraction callers. The dead `derived_outputs(after_ram_ra..after_ram_ra + 2)` range goes from `stages/memory/value.rs`, CUDA `backend/memory/value.rs` and `tests/support/forged.rs`.
- **CUDA.** The routes switch mechanically to steps.
- **Delete.** `recorder.rs`: `ClaimLayout`, `ClaimBinding`, `runs`, the `ClaimRecorder` builders (`derived_inputs`, `with_layout`, `skip_outputs`) and the `StreamRecorder` builders (`with_sends`, `with_layout`, `derived_inputs`, `send_inputs`, `derived_outputs`, `skip_outputs`, `hosted_binding`, `send_inputs_at`, `absorb_inputs_at`, `alias_inputs_at`, `send_exit`, `alias_outputs`, `send_at`); `PreparedRouterCycles::layout`.
- **Tests.** The three `sends.rs` rewrites above; the existing send, fallback and offset cases run against the cursor. CUDA: the full device list, because every route switches to steps.
- **Specs.** `specs/zk-pads-and-residual.md`: `ClaimLayout`.
- **Lean and census.** No cited item is deleted.

### Slice 1b: the plan, the engine and `memory.image`

- **Verifier.** `stages/wire.rs` and `stages/engine.rs` with ordinary mode, `Evidence` for `ProofChannel` and `Decoded`, and the native evaluators (`affine_with` over the input expression; a lookup table from canonical order to plan positions built once per batch; derived leaves memoized as `Factor::Public` or `Factor::Private`; terminal products left pending with `Sum::add_product`). `memory.image` implements `Batch` (see [`memory.image`](#memoryimage)); its `verify_stream` keeps its name and calls the engine; its output is generic over the value. One domain replaces the `slots` domain parameter of `verify_body` and `read_body` and reaches the memory stream and chunk replay.
- **Prover and CUDA.** The image steps come from the plan; the sink parameter replaces the `_with` twins (`StageProver::prove_stream_with`, `stages/router/slots.rs::prove_stream_with`); the image route translates the image plan.
- **Structured callers.** The image structured `verify` (`test-utils`) keeps its eager checks and runs the engine over `Decoded`; its callers in `tests/e2e/zicclsm/records/ram.rs` and `tests/keccak_port_records/link/chain.rs` are unchanged.
- **Delete.** The image hand reads in `stages/memory/image/verify.rs`; `ProvingBackend::memory_image`; the `TapeBackend` overrides in `sends.rs`.
- **Tests.** The agreement test with the image row and the offset sink; the engine copy of `invalid_native_window_leaves_channel_unchanged` (native overflow). CUDA: `backend/memory/tests.rs::emulated_image_batch_matches_cpu_bytes` (emulation), `memory/image/tests.rs::warm_memory_image_large` and `memory/tests/device.rs::staged_sessions_match_cpu_bytes` (device), and the image `mock-cuda` translation check.
- **Census.** `sites_test.py::test_outer_inside_arithmetic_front`'s literal `read_body(checked, body, common, &geometry, slots)?;` line changes with the parameter name.

### Slice 2: `memory.read` and `memory.value`

- **Verifier.** Both batches implement `Batch` with the plans above. Carriers become generic (see [Values carried between batches](#values-carried-between-batches)); `PortTargets` takes `c_mem` as `Factor::Private`. Each stage's `verify_stream` keeps its name.
- **Prover and CUDA.** `curate` passes the plan's output cells, port vectors included, through the cursor. The CUDA read and value routes translate their plans with the port vectors as host tails; their self-checks (`ReadLayout::fold`, `ValueLayout::fold`) call the engine over `Decoded`.
- **Structured callers.** `MemoryReadBatchSumchecks::verify` (the `converted` module of `read/verify.rs`, `test-utils`), the free `read/verify.rs::verify`, `converted::verify_inputs` and `value/verify.rs::verify_with_advice` go; their callers keep their eager checks and use the engine over `Decoded`: `tests/e2e/zicclsm/records/ram.rs`, `tests/keccak_port_records/link/chain.rs`, `tests/e2e/continuations/ports/memory.rs`, `tests/e2e/memory/value.rs`, `tests/e2e/memory/read.rs`, prover `tests/support/forged.rs` and `forged/standalone.rs`, and CUDA `memory/read/audit.rs` and `memory/tests.rs::memory_value_terminal_matches_verifier_order`.
- **Delete.** `MemoryReadBatchOutputClaims::native_values` and its value twin; the hand reads in `read/verify.rs` and `value/verify.rs`; `check_port_values` (its eager check moves to the structured caller); the prover port loops; CUDA `wire_values` (read and value), the restated self-checks and the late fallback tails; `ProvingBackend::memory_read` and `memory_value`.
- **Tests.** Agreement rows for read and value; the structured double fault. CUDA: `memory/tests.rs::native_memory_batches_match_cpu_bytes`, the `memory/read/tests.rs` tests (`call_only_refuses_missing_and_short_deltas`, `mixed_ports_refuse_missing_and_short_deltas`, `straddle_occurrence_prefix`, `straddle_prefix_expands_past_default_tape`, `straddle_writes_across_scan_stripes`, `native_straddle_occurrence_prefix`, `straddle_targets_and_openings`, `native_straddle_read_value_transcript`), `release/tests.rs::strict_release_straddle_ports_both_suites`, and the read and value `mock-cuda` checks.
- **Lean.** `value/verify.rs::verify_with_advice` (7) and `native_values` in `read/mod.rs` and `value/mod.rs` (1 each): 9.

### Slice 3: `spartan.outer`

- **Verifier.** Hosted members in the engine, the hosted-only schedule for standalone checks, and `OuterShape` with the sparse, auxiliary and product members, whose domain terminals exist (`bitz/sparse.rs`, `bitz/auxiliary/reduce.rs`, `stages/hosted/gf.rs`). `verify_outer_stream` keeps its name and becomes the single generic entry; `read_body` calls it and keeps its registrations.
- **Prover and CUDA.** The outer queues of `host_queues!` become the per-group state, checked against `OuterShape`. CUDA `finish_and_replay`, `outer/hosted.rs` and `JointBatch::prove` translate the plan; the joint self-check calls the engine.
- **Structured callers.** `stages/spartan/lane/verify.rs::verify` (`test-utils`) goes; prover `tests/rest/spartan_lane.rs`, `tests/e2e/outer_schedule/hosted.rs` and CUDA `backend/outer/tests.rs` use the engine. The prover tests that call `verify_standalone` for sparse, auxiliary and product members use the engine with a hosted-only batch.
- **Delete.** In `verifier/outer.rs`: `verify_outer_in` and its re-export, `verify_batch`, `verify_outer_with_products` and `Verified`, and the restated native equation; `SparseCheck` with `SparseCheck::input_claim`; the `F128` parts of `AuxMember`; prover `OuterProduct::check` and its `ProductCheck`; the verifier's `cfg(test)` `ProductCheck`, after `stages/link/binary.rs::balanced_zbc_split_fails_the_committed_reduction` moves to the engine; the outer `verify_hosted*` expansion.
- **Tests.** The hosted copy of `invalid_native_window_leaves_channel_unchanged`; `outer_stream_replays_zero_relation` stays (truncation at `len + 1`). CUDA: `backend/outer/tests.rs::resident_outer_matches_cpu_bytes`, `release/tests.rs::strict_release_mul_only_auxiliary_matches_cpu` and `strict_release_mask63_cuda_matches_cpu_both_suites`, and the outer `mock-cuda` check.
- **Admission.** `Hosting`'s outer fields come from the shape; run the pinned checks.
- **Lean.** `verify_batch` (17), `verify_outer_with_products` (1) and `SparseCheck::input_claim` (1): 19.
- **Census.** In `ledger-sites.py`, the anchor `let (outer, auxiliary, product) = verify_outer_with_products(` becomes the new call line; in `sites_test.py::test_outer_inside_arithmetic_front`, the literal lines for `hosted::reduce_derived(` and that call change to the engine call in `verifier/outer.rs` and the new call line, with the same expected stage.

### Slice 4: `router.cycles`

- **Verifier.** `CyclesShape` with the typed joined gather and the plan above; the Inc owner as one shape method; Memory built with the occupied-load flag; the post-batch reads of `read_cycles` and both coverage sends on plans; the `Encoding` vector variant. The prefix producer that feeds `router.cycles` stays until slice 5.
- **Prover and CUDA.** The cycle step builder goes; the native supplier passes its alias cells, which deletes the `output_aliases` and `native_inc` arms of `impl_binary_stage_prover`. CUDA `cycle_slots` becomes the translation, keeping the device-only Inc slot and its check; `hosted_schedule` takes counts from the shape.
- **Structured callers.** `stages/router/cycles/verify.rs`'s `verify`, `verify_converted`, `verify_drawn` and `port_shape` (`test-utils`) go; `PreparedRouterCycles::prove_host` builds its steps from the plan; `tests/e2e/router_batches.rs`, the cycle-port tests, verifier `bitz/bridge/bigint.rs`, prover `stages/router/cycles/ports.rs` and `router_cycle/ports/tests.rs::single_flag_terminal_rejects_a_changed_inc_cell` use the engine.
- **Delete.** `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs` (`CycleInputs::read`, `read_native`, `CycleOutputs::read_ports`, `read_straddle`, the accessors and module exports); the order spellings in `stages/router/cycles/mod.rs` (`output_aliases`, `append_member_aliases`, `append_member_openings`, `append_routers`, `opening_values`, `output_claim_count`, `append_output_claims`, `validate_output_claims`); `expand`, `expand_for_batch` and `values` in `cycles/verify.rs`; most of `verifier/lanes.rs::cycle_batch` (the name stays) and `CycleBatch`; the inner `dyn` list of `JoinedCycle`; `RouterCycleMemory::sends_inc` and `set_straddle_load`; `RouterCycleValues::inc_link` with the `common_inc_link` field, its twelve `None` writers and its absence assertion in `tests/e2e/known_answers.rs`; `PortLinkValues::inc_cell`; the cycle queue and `TakeStraddleFields`; CUDA `router_member_order!`, the schedule count check, the `CycleProducer::terminal` splice, and `HostedMemberKind`, `check_member_order`, `ResidentCycleBridge` and `ResidentLinkBridge` with their assertions in `device/schedule/router_cycles/bridge/tests.rs::l2_pricing_handoff_and_quadratic_link_programs` (the rest of that test stays); the cycles `verify_hosted*` expansion.
- **Tests.** The split-read truncation and the second straddle cut; the synthetic 144 and 145 admission checks. `cycle_stream_sends_link_cells_once` goes (its link and Inc expectations are in the agreement test); `mixed_cycle_links_share_increment_and_counts` moves its decoding assertions to the port tests; `offset_cycle_links_straddle_a_gather` uses the plan. CUDA: device `backend/router/tests.rs::device_sessions_match_cpu_router_bytes` and `device_straddle_and_m_scalar_match_cpu_router_bytes`; intended fallback `device_carryless_host_gather_matches_cpu_router_bytes` and `host_sessions_match_cpu_router_bytes`; `backend/router/cycles/tests.rs`; `l2_pricing_handoff_and_quadratic_link_programs`; the cycles `mock-cuda` check and the logical event trace on an existing parity fixture.
- **Admission.** `Hosting`'s cycle list stays the straddle windows, now from `CyclesShape`; run all the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `cycle_layout`, `CycleOutputs::read_ports` and `RouterCyclesBatchSumchecks::opening_values`.
- **Lean.** `CycleInputs::read` (10), `read_native` (15), `read_ports` (3), `read_straddle` (5), `cycles/verify.rs::expand` (5), `verify_drawn` (4) and `verify` (1), `PortLinks::inc_owner` (1), `PortLinkValues::inc_cell` (1), `RouterCyclesBatchSumchecks::opening_values` (3): 48. `RouterCyclesBatchSumchecks` and `cycle_batch` keep their names.
- **Census.** The anchor `fn cycle_batch<` stays.

### Slice 5: `router.slots` in prefix mode

- **Verifier.** Prefix mode in the engine; `SlotsShape`; `PrefixContinuation` replacing `Pending`, consumed by `router.cycles`. The slot `verify_stream` keeps its name and becomes the single generic entry. The straddle value moves onto a plan with separate arithmetic and appended values.
- **Prover and CUDA.** The slot queues (including the binary products kept in the integer-prefix queue) become per-group state; `HostedRecorder::schedule`'s prefix branch reads the shape; `hosted_schedule`'s prefix window comes from the shape; the slot route translates the aggregate gather slot.
- **Structured callers.** The slot `verify` and `verify_converted` (`test-utils`, ordinary mode) go; their callers use the engine over `Decoded`. `bitz/bridge/ports/prefix/tests.rs` moves off `read_exit`, `PortExit::check` and `port_exit_fields` before they go.
- **Delete.** `Mix` and `draw_mix`; `verify_inputs`, `verify_stream_in`, `verify_stream_with`, `SlotOutput` and `Prefix` in `bitz/bridge/slots/stream.rs`; `slots/lane.rs`'s `input_in` and `output_in`; `Pending` with `split`, `claim` and `check_gathers`; `Channel::reduce_prefix`, the private `reduce_prefix_with` and the free `reduce_prefix`; `read_exit`, `PortExit::check` and `port_exit_fields` in `bitz/bridge/ports/prefix.rs`; `zbc_tape`; the slots `verify_hosted*` expansion.
- **Tests.** The `reduce_prefix` tests move to `reduce_prefix_in`, keeping the truncated-exit case of `prefix_stream_binds_exit_before_the_tail` (the cut at the exit's offset, with the shape conversion not run); `missing_cycle_gather_claim_fails_closed` targets the continuation constructor; `router_slots_stream_binds_gathers_and_port_exit_once`, `exit_fields_absorb_native_then_memory_then_class_deltas` and `admitted_bridge_proofs_send_no_port_exit_fields` stay. CUDA: `device_rv64i_and_rv64im_strict_prefix_parity`, `release/tests.rs::strict_release_multi_provider_prefix_matches_cpu`, and the slots `mock-cuda` check.
- **Admission.** `Hosting` holds no slot windows; run the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `Channel::reduce_prefix` and `draw_mix`.
- **Lean.** `verify_inputs` (22), `Prefix` (1), `Pending` (2), `Pending::split` (18), `Pending::claim` (2), `check_gathers` (5), `draw_mix` (16), `Channel::reduce_prefix` (21) and `port_exit_fields` (1): 88.
- **Census.** The anchor `fn split<` moves to the continuation constructor, before `pub(crate) fn port_prefix<`; the anchor `let (slots, prefix) = slots::verify_stream_with(` becomes the `verify_stream` call line; `sites_test.py::test_slots_prefix_inside_slots` replaces its `reduce_prefix_in` and `verify_stream_with` lines with the engine call in `bitz/bridge/slots/stream.rs` and the new call line.

### Slice 6: `memory.bytecode`

- **Verifier.** `BytecodeShape` with one shared view per Keccak partition and per port family; the plan above; the port family group lists each family's `plan.members`, then its `plan.link_members`, each with a coefficient and degrees. `prepare_ports_stream` is inverted. `bytecode_folds` leaves the batch as a domain value. The Keccak partition address moves onto a plan with one event per partition.
- **Prover and CUDA.** The bytecode skip ranges and producers use the plan; `open_link_stream` sends the address through the sink before `shape.open_link` appends it. CUDA `fold`, the record routes, the projections and `RecordSchedule::terminals` take order from the plan and shape.
- **Structured callers.** `verify_hosting_with_rounds` and `transcript_outputs` (`test-utils`) go; `tests/e2e/bytecode/mod.rs`, `witness_fixtures/final_pc/forgery.rs`, `EarlyMembers::inputs`, `KeccakChain::read_records`, CUDA `hosted_bytecode.rs::CheckPorts`, `parity.rs`, the hosted-record ports projection, the bytecode record tests and the bigint projections use the engine; `stages/reduce/ports/batch/carrier.rs::verify_linked_batch` uses the engine. The `verify_merged` test at the end of `stages/hosted.rs` and `standalone_rejects_bad_schedules_before_absorbing_claims` move to the engine, and `verify_merged` goes.
- **Delete.** `verifier/memory.rs`: `BytecodeHosts` and `BytecodeEndpoints`; the split closures in `verifier/memory/stream.rs`; in `bytecode/verify.rs`: `AddressMember`, `AddressInputs::reduce_in`, `Reduced::finish_in`, `AddressOutput` and `Inputs::verify_native_stream`, `reduce_stream` and `finish_stream`; `stages/reduce/ports/check.rs::PortCheck` (used only by prover tests); CUDA `CheckVisitor`, `verify_port_suffix`, `PortChecks`, `Group::for_descriptor`'s duplicate order, the `with_checks` helpers and the peer senders; the bytecode `verify_hosted*` expansion.
- **Tests.** The port tests `port_members_match_direct_boolean_sums`, `port_bounds_reject_a_last_word_past_the_ram_domain` and `changed_crossing_records_and_counts_fail` move from `PortCheck` to the family check through the engine. CUDA: device `device/schedule/bytecode/tests/parity.rs` (`folded_memory_bytecode_proofs_match_cpu_bytes`, `hosted_memory_bytecode_proof_matches_cpu_bytes`) and `memory/tests/hosted_bytecode.rs::hosted_bytecode_ports_cuda_matches_cpu_bytes`, and the bytecode `mock-cuda` check.
- **Admission.** `Hosting`'s bytecode lists come from the shape; `hosting-first.in` lists Bytecode and Reduction and must give the same golden output.
- **Lean.** `Inputs::reduce_stream` (18), `finish_stream` (22), `verify_native_stream` (2), `transcript_outputs` (8), `BytecodeHosts::members` (3) and `KeccakChain::read_records` (1): 54, including the generator strings in `crates/binary-jolt-lean-gen/src/protocol/bytecode_tests.rs`, `succinct_uses.rs` (`STEPS`) and `bytecode_tables.rs`; regenerate `BinaryJoltQed/BinaryJoltQed/Tests/Protocol/Bytecode.lean` and `CATALOGUE.md` and run the drift checks.
- **Census.** `sites_test.py::test_bytecode_rounds_inside_memory_bytecode` replaces its `prepared.reduce_stream(` line with the engine call in `verifier/memory/stream.rs`; the anchors `let bytecode_error =` and `pub(crate) fn port_prefix<` are rechecked.

### Slice 7: `reduce.cycles`, deferral, the column phase and the rest of the old engine

- **Verifier.** `ReductionShape`; the projected views; `Sum::close`; `Deferred` with the family data; the column reader over domain values; the consumer in `verifier/openings.rs`; the straddle value as `Factor::Private` in the input evaluation. The reduce `verify_stream` keeps its name.
- **Prover and CUDA.** `prove_column_values_stream` takes its steps from the column plan; CUDA `backend/reduce.rs` and `reduce/layout.rs` translate the plan and keep the guarded inverse; upstream `absorb_input_claims` stays as the required trait method, with its old dispatch replaced by the cursor.
- **Structured callers.** `reduce/cycles/verify.rs`'s `verify` and `converted::verify_inputs` (`test-utils`) go; `tests/tamper.rs::columns_must_be_absorbed_before_drawing_the_opening_point`, the two `tests/tamper/whir.rs` callers and `tests/e2e/segments/mod.rs` use the engine. The standalone callers move to hosted-only engine batches: verifier `tests/round_transcript/vectors.rs` and `bitz/bridge/bigint/tests.rs`; prover `stages/link/ports/batch.rs::prove_ports` and `tests/support/hosted.rs`; CUDA `bitz/aux_reduce/folded.rs`, `keccak_gkr/records/tests/verify.rs` and `device/schedule/hosted_records/tests.rs`.
- **Delete.** In `reduce/cycles/verify.rs`: the hand path of `verify_stream`, `finish` and `FamilyClosure`; `HostedFamily`, `FamilyMember::closure` and `Closure`; `append_output_claims` in `reduce/cycles/mod.rs`; `columns.rs::verify` (tests only) and the `F128` residual argument; prover `prove_stream` for the batch. The remaining old engine in `stages/hosted.rs`: `HostedMember`, `member_refs`, `in_member_order`, `HostedEndpoint`, `HostedRounds`, `reduce`, `HostInput`, `derived_native_inputs`, `reduce_derived`, `reduce_stream`, `Start`, `begin`, `begin_in`, `TerminalError`, `check_terminal` and `append_outputs`; the rest of `proof.rs::batch_geometry`'s `verify_hosted`, `verify_hosted_with_rounds`, `verify_hosted_deriving_with_rounds`, `native_claims` and `check_outputs`; `crates/binary-jolt-verifier/tests/support/hosted.rs`; the prover's `prove_standalone`; `state/hosted.rs` (`host_queues!`, `distribute`, `HostMembers`, `TakeHosted`, `RestoreHosted`, `PublishHosted`, `TakeHostedOutcomes`); `HostedProver::absorbs_input` and `append_output_claims`, `HostedSend` and `HostedNote`; the backend re-exports.
- **Tests.** The deferral and zero-degree tests move to the engine; the old `invalid_native_window_leaves_channel_unchanged` and `standalone_prelude_checks_member_rounds` go with the old engine. CUDA: device `backend/reduce/tests.rs::device_reduce_cycles_session_matches_cpu_bytes`; host `host_reduce_cycles_session_matches_cpu_bytes` and `host_zero_m_uses_native_schedule` (not device evidence); the reduce `mock-cuda` check.
- **Admission.** The Reduction entry of `hosting-first.in`; run the pinned checks.
- **Specs.** `specs/zk-pads-and-residual.md`: `in_member_order`.
- **Lean.** `check_terminal` (43), `append_outputs` (20), `begin` (17), `reduce` (13), `reduce_stream` (12), `HostedMember` (4), `HostedEndpoint` (1), `in_member_order` (1), `TerminalError::into_batch_error` (1), `HostedFamily` (3), `FamilyMember::closure` (6), `Closure` (3) and `columns.rs::verify` (3): 127. `idle_selector` and the reduce `verify_stream` keep their names.
- **Census.** The `verifier/openings.rs` anchor `let trace = match closure` moves to the new closure match.

### Slice 8: advice, snapshots, the clear boundary, book

- **Verifier and prover.** The advice reduction and the snapshot vectors use plans, the sink and the domain, with today's framing: the advice evaluation before its rounds, the accepted columns before the column-point draw, then each present snapshot vector with its own eight draws. CUDA `reduce_session_advice_stream` and `AdviceLayout::reduce_with_factors` translate the advice plan. `Channel::reduce_rounds` goes with its last callers, and its two tests (`sumcheck.rs::equal_length_with_different_round_widths`, `stream/tests.rs::ordinary_stream_checks_inline_nonce_at_its_own_offset`) move to `reduce_rounds_in`. `ClearBoundary` replaces the `Value = F128` bound at the outside consumers.
- **Tests.** The agreement test's advice and snapshot rows and the opaque-value run. CUDA: `backend/continuation/tests.rs::device_resident_snapshot_stream_advised_matches_cpu` and the advice `mock-cuda` check.
- **Lean.** `Channel::reduce_rounds`: 7. `Channel::reduce_window` (21) stays.
- **Book.** Fold this spec into the chapters under [Documentation](#documentation); delete it and its index row.

### Checks for every slice

Each pull request records: `proof_golden`, `tamper` and the PR suites; the verifier library tests with `test-utils`; the agreement test; `mock-cuda` and the slice's CUDA tests on a CUDA host, by kind; workspace Clippy; the guest audit (`check-guest.sh`, which builds the profiling and maintained guests, runs `crates/binary-jolt-keccak/rv-census/check-closure.py` and compares the trap baselines); `sites_test.py`; the Lean drift checks (`cargo nextest run --locked -p binary-jolt-lean-gen`, the generated-index check, the citation self-test and ratchet, `binary-jolt-lean-gen -- check-routes`); `python3 -B scripts/check_doc_citations.py specs/zk-pads-and-residual.md`, because `scripts/check_doc_citations.py::is_active_doc` does not select that file; the Fiat-Shamir inventory (`JOLT_FS_BLESS=1 cargo nextest run -p binary-jolt-transcript --test fs_obligations --features fs-audit` only if the diff shows a moved site, reviewed site by site; event metadata adds none); the measured production and test line counts; and the paired timing.

**Lean citations.** A Lean citation names a Rust file and an item in it, and resolves by item name in that file; a signature change keeps it valid, while a rename, move or deletion breaks it. Each slice edits the text of every citation of an item it deletes and rewrites the surrounding explanation where it described the deleted mechanism. The counts above come from `BinaryJoltQed/scripts/citations/check_citations.py` over `BinaryJoltQed/` (Lean and Markdown) and `crates/binary-jolt-lean-gen/src/`: 352 occurrences of the deleted items. These items keep their names and their citations stay valid, though the text around some of them changes: `verifier/outer.rs::verify_outer_stream` (66), the slot `verify_stream` (82), the `verify_stream` of `memory.image` (2), `memory.read` (20), `memory.value` (14) and `reduce.cycles` (28), `RouterSession::read_cycles` (116), `cycle_batch` (50), `verifier/memory/stream.rs::verify` (98), `draw_links` (21), `Channel::reduce_window` (21), `HostSchedule` (13), `PrefixExit` (6) and `idle_selector` (1).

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
