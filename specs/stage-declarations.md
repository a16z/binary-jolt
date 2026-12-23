# Spec: One declaration per sum-check batch

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-23                     |
| Status | proposed |
| PR          |                                |

## Summary

Binary Jolt proves eight core sum-check batches. Upstream Jolt's `#[derive(SumcheckBatch)]` declares each batch's native members once, but three facts about a batch sit outside that declaration and are written by hand in several places: the members that families add to the batch, which claims the proof carries for the batch and how they are grouped, and the values the batch hands to later batches. The prover spells them as run-time queues and index ranges, the verifier as `dyn` member slices and sequences of wire reads, and the CUDA backend as a third copy. The copies drift in ways the golden proof bytes cannot show. Three drifts have been observed while converting stages to a non-clear value domain: the prover and the verifier gave the `memory.read` port vectors different event identities; a send list lost the skip of an aliased `memory.value` cell; and the cycle router read its cells outside the verifier's value domain, so a non-clear domain never saw them. Each left the clear bytes unchanged. This spec completes each batch's declaration in the verifier crate: native members (the derive), hosted members (one typed struct per host batch), a batch mode, and a plan of the batch's input and output events with typed destinations, fixed from public geometry before any read. One verification engine over a value domain reads a proof stream or decoded rounds through the plan, one prover recorder emits the plan's events, and the CUDA backend translates the plan into its device slots. Proof bytes, transcript calls, draws and first errors do not change. After the last slice, a new value domain or send sink needs no per-stage code in the batches and adjacent sends that the slices convert.

## Intent

### Goal

Make the verifier crate's declaration of each core batch complete, and drive the verifier's reads, the prover's sends and the CUDA backend's writes from it through one verification engine and one recorder.

Terms used throughout:

- **Batch**: one sum-check over members that share its rounds and point. The core batches are `spartan.outer`, `router.slots`, `router.cycles`, `memory.read`, `memory.image`, `memory.value`, `memory.bytecode` and `reduce.cycles`.
- **Native member**: a field of the batch's `#[derive(SumcheckBatch)]` struct, with a symbolic relation.
- **Hosted member**: a member a family adds to a core batch, with a window, per-round degrees and a check, but no symbolic relation. Members of one kind form a **group**; a batch with groups is a **host batch**.
- **Mode**: *ordinary* (every member is tail-aligned and has its own coefficient and terminal) or *prefix* (`router.slots` with gathers; see [Batch modes](#batch-modes)).
- **Shape**: the public facts that decide which groups are present, their member counts, windows and widths. It comes from the admitted family descriptor and the checked statement only.
- **Plan**: for one batch and shape, the ordered input and output events, each with its effect and typed destinations, fixed before the batch's rounds.
- **Event**: one `crates/binary-jolt-transcript/src/event.rs::EventId` with its action: `Send` (written and bound), `Absorb` (bound, not written) or `Skip` (neither).
- **Decoder span**: one read of consecutive fields from the proof. A truncated proof reports the offset where the failing span starts.
- **View**: a typed value the engine builds from read cells after all of the batch's reads.
- **Value domain**: an implementation of `crates/binary-jolt-verifier/src/domain.rs::StageDomain`. `ClearDomain` computes on field values.
- **Sink**: an implementation of `crates/binary-jolt-transcript/src/event.rs::Sends`. `ClearSends` writes each field unchanged.
- **Evidence**: where the engine takes rounds and fields from: a proof stream, or decoded rounds and fields from a structured proof.

### Invariants

| Invariant | Enforced by |
|---|---|
| Proof, key and transcript bytes do not change. | `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes` (13 frozen rows) and the rest of `proof_golden`. No fixture is regenerated. |
| A malformed proof fails with the same error variant, batch name and absolute offset as on `main`. | Each batch keeps its own error mapping; the engine reads one decoder span per span listed in the plan. The `tamper` suite, `crates/binary-jolt-prover/tests/tamper.rs::every_trace_and_static_wire_value_is_bound`, and the named truncation tests per slice. |
| Each batch's event order, widths, effects and reuses have one owner: the plan its declaration builds. | Type: the recorder takes steps from the plan; the engine reads only through the plan; CUDA derives its slots from the plan. Test: `plan_agreement`. |
| Event identities are unique within a batch, and the verifier makes exactly `width` private reads after receiving a `Send` event. | Plan construction rejects a repeated identity. `plan_agreement` checks reads between receives. |
| A plan depends on public data only. | Type: plan builders take the shape and checked statement, never evidence. |
| Group presence and member counts depend only on the shape, and no configuration moves a member to another batch. | Type: one hosted struct per host batch; the prover's struct is checked against the shape before the batch writes. |
| The verifier checks one weighted sum of member terminals and never divides by a coefficient or output scale. | The engine and `domain.rs::Sum`. Test: the deferral test moved to the engine. |
| For well-formed proofs of one shape, the verifier does the same domain work. Rejection may stop early. | `plan_agreement` compares operation logs (operation kinds, public dimensions and positions; no values or challenges) of two programs per shape. |
| The clear verifier's hot path uses static dispatch and allocates nothing per cell. | Review and the paired timing. |
| Admission is unchanged: the same rows are admitted, with the same limits and pinned geometry. | `Hosting` keeps its projection (see [Admission](#admission)); the pinned-geometry tests listed per slice. |
| The verifier lint set and guest closure hold; `binary-jolt-transcript` does not depend on the verifier; no existing crate depends on a ZK crate. | Clippy; `bash crates/binary-jolt-keccak/rv-census/check-guest.sh`; Cargo; `scripts/ci/check_zk_dependency_direction.py`. |

### Non-Goals

- Any zero-knowledge implementation (pads, a recording domain, a padding sink, hidden shape) or any assessment of the security of one.
- Changes to proof bytes, transcript bytes, the format epoch, admitted rows or the Lean proofs. Lean changes are limited to citation text, generator strings and regenerated tables.
- The Keccak GKR internals, the BitZ prime-field checks, the shared tick and the WHIR opening: they keep their own framing (see [Paths that keep their own framing](#paths-that-keep-their-own-framing)).
- Upstream changes. This spec lists proposals; the local version lands first.
- A general expression language for derived cells. Each batch's views are ordinary Rust over the domain.
- CUDA kernels. Only the host-side translation of plans changes.

## Evaluation

### Acceptance Criteria

Each slice meets these for the batches and sends it converts; the whole refactor meets them for all eight batches and the adjacent sends of slices 4, 5, 7 and 8.

- [ ] `proof_golden` passes with no fixture change on CPU; for slices that touch CUDA routes, the CUDA device tests named in the slice pass on a CUDA host, and `mock-cuda` passes.
- [ ] The `tamper` suite passes, and the truncation and offset tests named in the slice pass unchanged in their expected error and offset.
- [ ] `plan_agreement` passes for every configuration listed in [Testing Strategy](#testing-strategy) that exercises the slice's batches.
- [ ] The slice's items in the [deletion checklist](#execution) are gone, and each converted batch has one verification path: no `F128` path beside a domain path, no `_in` or `_with` twin, and no wrapper kept so an old name resolves.
- [ ] The paired timing of [Performance](#performance) passes on all four workloads.
- [ ] The pinned-geometry and admission tests listed in [Admission](#admission) pass unchanged.
- [ ] The Lean drift checks of `.github/workflows/binary-jolt-qed.yml` pass, the citation ratchet reports no new failure, and `crates/binary-jolt-keccak/rv-census/test/sites_test.py` passes with the slice's edits.
- [ ] The guest audit (`bash crates/binary-jolt-keccak/rv-census/check-guest.sh <trusted-context.bin> <audit-directory>`) passes; any trap-baseline change is reviewed site by site.
- [ ] Clippy with the CI feature sets, `typos .`, the style, layout and spec checks, and `scripts/ci/check_zk_dependency_direction.py` pass.
- [ ] Added test lines stay below added production lines.

### Testing Strategy

**One new test, `plan_agreement`** (keep class (c), ground-truth invariant), in `crates/binary-jolt-prover/src/prover/tests/plan_agreement.rs` beside the existing send tests so that it can call the private `prove_typed`. Slice 1 adds it for `memory.image` and the recorder; each later slice adds its batches. For each configuration it:

1. Proves with the prover's sink wrapped in `event.rs::Checked` over the concatenation of every converted batch's plan events (inputs, rounds, exit, outputs), and calls `Checked::finish` so that a missing tail or an unused event fails.
2. Verifies the same bytes with a logging domain over `ClearDomain`. The log holds each `receive`, the count of logical fields read between receives (`private`, `private_array`, `coefficients` and `private_vector` count their fields), and each domain operation's kind and public dimensions. It requires exactly `width` reads after each `Send` receive and no read outside a receive.
3. Checks fixed external expectations at the boundaries where a common omission would be silent: the `Skip` widths 1 then 5 in `router.slots` and 5 then 1 in `router.cycles` for a Zbc program; the `memory.value` Store and Inc reuse events; separate `memory.read` RA and WA events; link sends on both sides of the joined gather and one shared Inc and count in `router.cycles`; and `(24, 1, 1)` reads, products and checks for `spartan.outer` at `log_T = 1` for two programs (`a = 0` and `a = 17`), from `verifier/outer.rs::outer_work_depends_only_on_shape`.
4. Proves again with the existing offset sink (it adds a fixed nonzero offset to every sent field) and verifies with its inverse domain: the proof must verify only through the inverse domain and fail clear replay. This checks the values that each `Send` writes and binds, not just their count.
5. Compares the operation logs of two programs with the same checked dimensions, partition occupancy, continuation role and schedule.
6. From slice 8, runs one configuration end to end with an opaque value: a test domain whose `Value` is a newtype with no arithmetic or equality outside the domain (see [Values carried between batches](#values-carried-between-batches)). Before slice 8 each converted stage entry must compile with that domain.

Configurations, each at the smallest `log_T` that reaches the stated shape (the test asserts that the shape was reached): public and committed RV64I; RV64IM; Xkeccak alone (hash gathers in `router.slots`, no joined gather in `router.cycles`); Zicclsm straddles with no port provider (exit of width 2); load straddles only; store straddles only; Xgf128 with pair reads; Zbc; Xbigint; mask 63 (`Configuration::ALL_ON` with Xbigint); a hosted member over zero variables; final RAM present and absent; a growth row (deferral); advice; and a continuation with first, middle and last chunks (snapshots).

What it catches that the golden table cannot: an event with a changed identity, action or width; a dropped or merged skip at the fixed boundaries; a read that bypasses the domain; a sent value that the recorder transforms but does not bind, or binds without transforming; and data-dependent work.

**Existing tests that stay unchanged in content**: `proof_golden`, `tamper` and the PR suites `verifier`, `wire` and `tamper` (`scripts/ci/run_binary_proof_tests.py`), `mock-cuda`, the verifier library tests with `test-utils`, the transcript `event.rs` tests, `binary-jolt-lean-gen`, and the tests each slice names as kept. `stages/hosted.rs::a_member_over_zero_variables_has_no_rounds` stays beside `HostSchedule`, which it tests.

**Moved tests**: `invalid_native_window_leaves_channel_unchanged` gets an engine copy in slice 1 (unchanged stream position and transcript after a `usize::MAX` window); the old copy goes with the old engine in slice 7. `a_deferring_member_receives_its_weighted_share_as_residual` and `zero_degrees_and_empty_native_batches_are_refused` move to the engine in slice 7. `standalone_rejects_bad_schedules_before_absorbing_claims` becomes an engine test in slice 7 with the same assertions.

**The four tests in `crates/binary-jolt-prover/src/prover/tests/sends.rs`**:

| Test | Today | Slice and new form |
|---|---|---|
| `offset_sends_verify_only_with_the_offsets_removed` | `zbc_tape`, `Unpad` domain, `TapeBackend` overrides | Slice 1 passes its sink through the new sink parameter; slice 5 replaces it with `plan_agreement`'s Zbc row, keeping the fixed expectations of step 3, and deletes `zbc_tape`. |
| `offset_prefix_exit_is_written_and_bound_once` | `with_sends(..).send_inputs(1..2).derived_outputs(0..1)` and `HostedRecorder::stream` on a synthetic batch | Slice 1 rewrites it over a hand-written two-input step list (one `Absorb`, one `Send`) with the same expected lane cursors `[0, 0, 1, 1, 3, 6, 7, 7]`. |
| `failed_exit_share_leaves_no_exit` | `StreamRecorder::new`, expects `ZeroDegreeBound` | Slice 1 rewrites it over a step list; it still expects no partial exit. |
| `offset_cycle_links_straddle_a_gather` | `cycle_layout`, `with_layout`, `alias_outputs([1, 3])`, `sends_inc` | Slice 1 uses the cycle step builder; slice 4 uses the `router.cycles` plan. |

Proof and key bytes do not change, so no wire fixture is regenerated. Every slice that touches a CUDA route runs the device tests the slice names, with evidence that the device path ran without falling back to the CPU.

### Performance

No regression beyond these bounds, measured for each slice against its base commit and once at the end against the base taken before slice 1 (small regressions compound):

- **Build.** Build base and head with `cargo bench --locked -p binary-jolt-bench-prod --features test-utils --bench real_programs --no-run`, and again without `--features test-utils` for `rv64i-public` (the feature changes that workload's admission tier). Use the same compiler, features and profile for both arms (the release profile applies: fat LTO, debug 1). On x86_64, set `RUSTFLAGS="-C target-feature=+avx2,+pclmulqdq"` for both arms. The paired runner refuses arms whose build settings differ.
- **Workloads.** `all-features-fixture` at `--log-t 20`, `22` and `24`, and `rv64i-public` at `--log-t 20`, each with `--threads 8`.
- **Warm-up.** Run one pair per workload first and discard it. Each sample is a fresh process.
- **Run.** From the head checkout: `cargo bench --locked -p binary-jolt-bench-prod [--features test-utils] --bench real_programs -- --profile <workload> --log-t <n> --threads 8 --samples 24 --against "$base_exe" --base-commit "$base_sha" --json <out>.json` (12 samples at `--log-t 24`). The runner alternates which arm goes first.
- **Ratios.** The proving ratio is the geometric mean over `sample_index` of head `prove_ns` over base `prove_ns`, which the runner prints. Compute the verification ratio the same way from `samples[].metrics.verify_ns` in the JSON.
- **Thresholds.** Proving ratio at most 1.015 and verification ratio at most 1.02 on every workload, with `verified` true and `proof_sha256` equal between the arms in every sample. A workload that fails is rerun once with the same sample count, and the bound applies to the geometric mean over the pooled pairs of both runs.

Two risks are known. In the shared fat-LTO benchmark binary, prover edits have changed LLVM's inlining of verifier helpers (`PhaseCursor::draw`, `LaneKeccak::absorb` and `squeeze`), costing about 2% of verification with equal proof bytes; `#[inline]` at those helpers fixed it. Treat that as the first thing to measure when verification moves. And a plan is a few small vectors per batch per proof, built once before the batch.

## Design

### Architecture

Every new name in this section is proposed: the code blocks, the hosted struct and shape names (`OuterHosted`, `SlotsShape`, `CyclesHosted`, `CyclesShape`, `BytecodeHosted`, `ReductionHosted`), `hosted_batch!`, the `<host>_fields!` callbacks, `Mode`, `Received` and `Failure`. Every item cited with its file path exists on `main`.

#### Where the declaration lives

**Decision: in `binary-jolt-verifier`.** The prover already expands its stage drivers from the verifier's `<batch>_members!` callbacks (`crates/binary-jolt-prover/src/stages/mod.rs::impl_binary_stage_prover`), and CUDA depends on both. The plan types live in the verifier; the prover and CUDA read them. `binary-jolt-transcript` keeps only the event types it has today, so it does not depend on the verifier, and the ZK common crate can still name events through `EventId` and `Action`.

#### Batch modes

**Ordinary mode** covers seven batches, and `router.slots` without gathers. Every member's window is the batch's last `degrees().len()` rounds; the engine draws one coefficient per present member, native members first in canonical order, then hosted members in field order; every member contributes a terminal to one weighted sum.

**Prefix mode** covers `router.slots` when any gather is present. It is not forced through the hosted-member trait:

- **Mix.** The engine draws one native coefficient, then one shared α for all gathers, and only if a gather is present (today `crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix`).
- **Head.** Six head rounds at degree 2 (`GATHER_DEGREES = [2; WORD_BITS]`), in which the native member and all gathers take part.
- **Exit.** One exit event after the head, `(Send, Exit, 0)`, whose width `crates/binary-jolt-verifier/src/bitz/bridge/ports/prefix.rs::ExitShape::width` gives: 1 (`c_native`), or `2 + increments` (`c_native`, `c_mem`, one delta per ported Xbigint class and Keccak partition) when memory is set. Memory is set when a port provider exists (`keccak_ports().len()` plus ported Xbigint classes) or any straddle is present, so a straddle-only program sends `[c_native, c_mem]`. The exit is read as today: `c_native`, `c_mem`, then the deltas vector, each bound per field.
- **Tail.** The remaining native rounds carry the native member only.
- **Terminal.** Only the native member's terminal is checked. Gathers have no terminal and no output.
- **Continuation.** A typed value (proposed `PrefixContinuation<V>`) carries the exit values and the gathers' shares to `router.cycles`. It replaces `crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending` and keeps its rules: the trace share is the prefix residual plus `c_mem` plus all deltas; α shares split into integer, binary, Xbigint, hash and straddle-scalar parts, the scalar taking two per straddle; the trace share goes to Xbigint if present, else the last binary product, else integer, else the straddle scalar; the hash share is zero; with no trace source and a nonzero residual it fails with `ProofDecodeError::ProofShape` before any cycle draw. Its constructor keeps the size and missing-gather checks of `Pending::check_gathers`.

The joined cycle gather of `router.cycles` is present exactly when an M, binary product, Xbigint or straddle-scalar source is present. Keccak hash gathers alone give none: an Xkeccak-only program has two hash gathers in `router.slots` and no joined gather in `router.cycles`.

#### Hosted groups

**Decision: one hosted struct per host batch, with one type parameter per group and fields in transcript order, declared by a local `hosted_batch!` macro that also emits a field-list callback macro (`<host>_fields!`).** A group with several members is a collection (`Vec<T>`, `[T; N]` or `Option<[T; N]>`). The verifier instantiates each parameter with a concrete member type, so the clear hot path is statically dispatched. The prover instantiates every parameter with `Box<dyn HostedProver>`, because the CPU and CUDA backends supply different members. Both sides walk the groups through the callback, so field order has one owner. Within a group, producers place members at shape indices, and the struct is checked complete against the shape before the batch writes; the verifier's coefficient draws cannot repair a permutation inside a group.

| Host batch and struct | Groups in transcript order | Present when |
|---|---|---|
| `spartan.outer`: `OuterHosted` | `sparse: Vec` (`bitz/sparse.rs` members), `auxiliary: Option` (`bitz/auxiliary/reduce.rs`), `products: Vec` (`stages/hosted/gf.rs`; GfMultiply then CarrylessMultiply, `bit_width(capacity - 1)` rounds at degree 3, zero rounds at capacity one) | sparse: the prepared sparse geometry has members (placed M may have none); auxiliary: an auxiliary commitment exists; products: a product family has records |
| `router.slots`: `SlotsShape` (prefix mode; no hosted checks) | `integer: Vec` (one M gather per composition source), `products: Vec` (9 GF or 5 Zbc gathers per family), `bigint: Option<[_; 4]>` (two RAM, two membership), `hash: Option<[_; 2]>`, `straddle: Vec<[_; 2]>` (trace then RAM, per family) | M coverage; product families; Xbigint records; Keccak ports; each straddle family |
| `router.cycles`: `CyclesHosted` | `ports: Vec` (Keccak flag links, then Xbigint class links), `gather: Option` (the joined gather, itself typed by source: M, products, Xbigint, straddle scalar), `straddles: Vec` (load, then store) | ports: a port family is occupied; gather: the rule above; straddles: Zicclsm load or store records |
| `memory.bytecode`: `BytecodeHosted` | `keccak: Vec<[_; 5]>` (link checks per partition), `m: Option` (M record check), `binary: Vec` (per binary family), `bigint: Vec` (per occupied Xbigint class), `ports: Vec` (per port family) | Keccak ports; M placement with pointer and record height; each binary family; each occupied class; each port family (window: slot plus record coordinates, `MemberPlan::degrees_for`) |
| `reduce.cycles`: `ReductionHosted` | `family: Option` | `FamilyDescriptor::has_live_records`, the gate `stages/reduce/cycles/verify.rs` uses today; slice 7 checks it agrees with `Hosting::before_bigint_records` |

`memory.read`, `memory.image` and `memory.value` host nothing. Pair reads change `memory.read`'s challenges and widths, not its members.

**The hosted check (proposed `HostedCheck<D, I, O>`, ordinary mode only):**

```rust
pub trait HostedCheck<D: StageDomain, I, O> {
    /// The member's degrees; its window is the batch's last `degrees().len()` rounds.
    fn degrees(&self) -> &[usize];
    /// The input claim, from the batch's input view and earlier values.
    fn input(&self, inputs: &I, domain: &mut D) -> Read<D::Value>;
    /// Adds `weight` times the member's terminal at `point` to `sum`, reading the batch's output views.
    fn terminal(&self, outputs: &O, point: &[F128], weight: F128,
                sum: &mut Sum<D::Value>, domain: &mut D) -> Read<()>;
    /// Whether a later stage closes this member's terminal (growth deferral).
    fn defers(&self) -> bool { false }
}
```

`I` and `O` are the batch's typed input and output views. A member reads its cells from them, including cells other members own: the router-cycle port links read native cells and the single Inc owner, the second straddle member reads the first's `[code, address]`, the Keccak link checks of a partition read the flag member's outputs at one shared point, the port family checks read their family's end values, and the growth family reads the native trace columns. Which cells a member sends, reuses or derives is public and lives in the plan, so today's `absorbs_input`, `absorbs_outputs`, `wire_outputs` and `output_claims` methods go.

#### Plans and views

**Decision: each batch declares, once and before its rounds, every vector the proof carries for it, with a typed destination, a public width and the cells that reuse it. Inputs and outputs are described separately. Views are built after all reads.** The proposed types, in a new module `stages/wire.rs` of the verifier:

```rust
/// One decoder span: `width` cells for destination `slot`.
pub struct Span<K> { pub slot: K, pub width: usize }

/// One event of an input or output message, in transcript order.
pub enum Event<K> {
    /// Read and bound; each span is one decoder read.
    Send(Vec<Span<K>>),
    /// Public values the engine computes for the slots and binds.
    Absorb(Vec<Span<K>>),
    /// Values the engine computes for the slots after the reads; neither written nor bound.
    Skip(Vec<Span<K>>),
    /// Cells of `slot` that repeat `width` cells of `source` from offset `at`; neither written nor bound.
    Reuse { slot: K, source: K, at: usize, width: usize },
}

pub struct Plan<K> { stage: &'static str, inputs: Vec<Event<K>>, outputs: Vec<Event<K>> }
```

`K` is a per-batch enum of destinations, for example `Registers`, `Pair`, `Ram`, `Final`, `PortRa` and `PortWa` for `memory.read`. `Plan::new` rejects an empty event (an empty send is omitted, not declared), a span of width zero, a `Reuse` whose source is not declared, and a repeated event identity. A plan is built from the shape and checked statement before the batch's rounds.

After all reads, each batch builds its views with ordinary Rust over the domain:

- `reduce.cycles`: members 0 and 1 project chunks from member 2's transmitted columns (`points::chunk`), and member 3 uses `ChunkMirror::project_with` with `ChunkWeights::evaluate` and `evaluate_complement`. These are forward references, so they run after the column vector is read.
- `memory.bytecode` with a public program: the 256 columns are a `Skip` span that the view fills by evaluating the public bytecode at the opening point (`public/bytecode.rs::packed_bytecode_columns`).
- `memory.read`: the RA and WA port vectors are placed into `RamReadCheckingOutputClaims`, although they follow `ram_final` on the wire.
- Shared group views: one view per Keccak partition (the flag member's outputs and point, used by all five link checks) and one per port family (built once from the family's end values, today `FamilyEnd::at`).

Derived input leaves that depend on a private value from an earlier batch use the existing `domain.rs::affine_with` with `Factor::Private`: `PortTargets` (`c_mem` from `router.slots`), `RamInitialInput` (advice genesis), the snapshot leaves of `memory.value`, `StraddleFold` in `memory.bytecode`, `bytecode_folds` and `StraddleColumns` in `reduce.cycles`.

#### Events

**Identities.** `stage` is the batch label. For claims events, `message` is `Input` or `Output`, `member` is the number of cells before the event in its message (reused and skipped cells included), `occurrence` is 0, `encoding` is `Encoding::Claims` and `width` is the event's cell count. This reproduces every identity the prover emits today (`crates/binary-jolt-prover/src/recorder.rs::Sender` computes `member` the same way). Round events keep `(Round, member 0, occurrence = round index, ScheduledRound, width = round width)` and the exit keeps `(Exit, 0, 0, Claims)`. Three kinds of event are new, and none changes a byte: the `memory.read` RA and WA events and the `memory.value` WA event (written outside the recorder today), and the `memory.value` Store and Inc reuse events (filtered out before the recorder today).

**Steps.** The recorder consumes the flat list a plan yields (proposed `Step { effect: Effect, id: EventId<'static> }` with `Effect { Send, Absorb, Skip, Reuse }`), so action and identity are stored once. `Plan::events` yields the `(Action, EventId)` pairs that `event.rs::Checked::new` takes, with `Reuse` mapped to `Skip`. Every step except a reuse consumes `width` values from the claim values the stage driver passes, exactly as `Sender` treats aliases today.

**Vector framing.** `Encoding` gains a variant for a vector bound as one message (proposed `Encoding::Vector`) in slice 4, where the coverage vectors first need it.

#### Worked example: `memory.read` with final RAM and ports

`p` is 1 with pair reads and 0 otherwise; `o` is 1 when `ram_final` is present; `a` is the accessor count and `w` the writer count of the RAM port plan (`fields(true)`).

| Step | Owner and destination | Wire span | Event | Transcript calls |
|---|---|---|---|---|
| Before the batch | `from_upstream`, `capture_public_input`, `finish_read`, `RamProtection::draw` (stage) | none | none | `τ_out` draw when `o = 1`; register scalars (3, or 6 with pair reads); RAM protection draws (γ, or the RAM-protect phase: `q` when a writer exists, γ, the `c_mem` read, a fold when virtual) |
| Inputs | native input claims (engine, derived) | none | `(Skip, Input, 0, n)` | none |
| Coefficients | engine | none | none | 2 draws, 3 when `o = 1` |
| Rounds | engine | one span per round, then the nonce when grinding | `(Send, Round, 0, k, ScheduledRound, d_k)` | append the round vector, optional nonce check, one draw |
| Points | engine (public) | none | none | none |
| Outputs | `Registers`: `rs1_ra, rs2_ra, rd_wa, registers_val` | 4 | `(Send, Output, 0, 6 + 4p + o)` | none until the check |
| | `Pair`: `pair, rs1_reflected, rs2_reflected, rd_reflected` | `4p` | same event | |
| | `Ram`: `ram_ra, ram_val` | 2 | same event | |
| | `Final`: `ram_final` | `o` | same event | |
| | `PortRa` into `RamReadCheckingOutputClaims::port_ra` | `a` | `(Send, Output, 6 + 4p + o, a)` | |
| | `PortWa` into `RamReadCheckingOutputClaims::port_wa` | `w` | `(Send, Output, 6 + 4p + o + a, w)` | |
| Terminal | engine: aliases checked, then the weighted sum | none | none | none |
| Bind | engine | none | none | one append per field: natives, then RA, then WA |

Four decoder spans make up the first output event, so a cut inside `ram_val` still reports the start of the `Ram` span. An event of width zero (no ports) is not declared.

#### The engine

**Decision: one engine function per mode, generic in the evidence and the domain, called by each stage's entry.** Proposed, in a new module `stages/engine.rs` of the verifier:

```rust
pub trait Batch {
    const STAGE: &'static str;
    type Slot: Copy + Eq + Debug;
    /// Public points and challenges the stage drew, and private values from earlier batches.
    type Prepared<V>;
    type Hosted<D: StageDomain>;          // `()` for a batch with no groups
    type Inputs<V>;
    type Outputs<V>;
    type Verified<V>;
    /// Native windows and widths; `memory.image` supplies its image dimension `m` here.
    fn geometry(&self) -> Result<BatchPrelude<F128>, VerifierError>;
    fn mode(&self) -> Mode;               // Ordinary, or Prefix(ExitShape)
    fn native_inputs<D: StageDomain>(&self, inputs: &Self::Inputs<D::Value>,
        prepared: &Self::Prepared<D::Value>, domain: &mut D) -> Read<Vec<D::Value>>;
    fn views<D: StageDomain>(&self, read: Received<Self::Slot, D::Value>,
        prepared: &Self::Prepared<D::Value>, point: &[F128], domain: &mut D)
        -> Read<(Self::Inputs<D::Value>, Self::Outputs<D::Value>)>;
    fn native_terminal<D: StageDomain>(&self, outputs: &Self::Outputs<D::Value>,
        prepared: &Self::Prepared<D::Value>, point: &[F128], coefficients: &[F128],
        sum: &mut Sum<D::Value>, domain: &mut D) -> Read<()>;
    fn finish<V>(outputs: Self::Outputs<V>, point: Vec<F128>, deferred: Option<Deferred<V>>)
        -> Self::Verified<V>;
    /// Maps an engine failure to the batch's error, as on `main`.
    fn error(failure: Failure) -> BinaryJoltVerifierError;
}

pub fn verify<'a, B: Batch, E: Evidence<'a>, D: StageDomain>(
    batch: &B,
    plan: &Plan<B::Slot>,
    prepared: B::Prepared<D::Value>,
    hosted: &B::Hosted<D>,
    evidence: &mut E,
    domain: &mut D,
) -> Result<B::Verified<D::Value>, BinaryJoltVerifierError>;
```

`Evidence` (proposed) reads one decoder span, one scheduled round with its nonce, and exposes the transcript. `crates/binary-jolt-verifier/src/proof/stream.rs::Channel` implements it over any `Source<'a>` (`impl<'a, S: Source<'a>, T: FieldTranscript<F128>> Evidence<'a> for Channel<'a, S, T>`), using the existing `Stream::span` and `Channel::reduce_window`, so offsets are unchanged. A proposed `Decoded<'p, T>` implements it over the rounds, nonces and per-message fields of a structured proof, and checks each requested width against what it holds, failing with `ProofDecodeError::ProofShape`. The plan is built by the stage for its batch and shape, so `hosted`, `plan` and `prepared` cannot come from different shapes without the stage's own check failing first.

The ordinary-mode order is the order of `main`:

1. Preflight: schedule and window arithmetic are validated before any read or bind (as `stages/hosted.rs::begin_in` does, with the same errors).
2. Inputs: for each input event, `receive`, then read and bind (`Send`), compute and bind (`Absorb`), or nothing (`Skip`, `Reuse`). Sent inputs are bound before any coefficient draw.
3. Coefficients: one draw per present member, native then hosted.
4. Rounds: through `Channel::reduce_window` per round, with `receive` per round as today.
5. Points: derived from the native window before any output read.
6. Outputs: for each output event, `receive`, then one decoder read per span, in plan order.
7. Views, then alias and shape validation in the batch's current order (for example, `proof.rs::batch_geometry`'s `check_outputs` validates aliases before native terms).
8. Terminal: native terms and hosted terms are added to one `Sum` with weight coefficient times output scale times idle factor; `Sum::check` against the running claim. A deferring member adds nothing (see [Growth deferral](#growth-deferral)).
9. Bind: every sent output field, once, in wire order, after acceptance (`StageDomain::defer_wire` and `append_deferred` already exist for this). No draw falls between the check and the bind.

Prefix mode runs steps 1 to 3 with the prefix mix, the head rounds through `Channel::reduce_prefix_in`, the exit read, the tail rounds, then steps 5 to 9 with the native terminal only, and returns the continuation.

**Native evaluators** (specified here; nothing is taken from an unmerged branch):

- *Input*: `affine_with` over the member's symbolic input expression, with derived leaves supplied as `Factor`; a leaf that depends on an earlier private value is `Factor::Private`, never `Factor::Public`.
- *Cell lookup*: the engine builds one table per batch from the derive's canonical order to view positions, once, and resolves each `OpeningId` through it, instead of scanning the canonical order per lookup.
- *Expected*: derived leaves are evaluated once per batch and memoized as `Factor::Public` or `Factor::Private`.
- *Terminal*: for each term of a member's output expression, public factors multiply the weight; private factors multiply left to right with `ClaimDomain::product`, except that the last pair is left pending with `Sum::add_product`; a term with one private factor uses `Sum::add_scaled`; a term with none goes to the affine part.
- *Image leaves*: `memory.image` precomputes `shift_eq(a_ram, start, u)` and `word_weights(u[..2], r_bit)` once and maps them to its derived leaves `ShiftEq` and `WordWeight(lane)`.

#### Preparation and draws per batch

Each stage keeps its preparation and the draws before its batch; the engine starts at the batch's inputs.

| Batch | Before the engine (owner keeps) | In the engine | After the engine (owner keeps) |
|---|---|---|---|
| `memory.image` | points from upstream | input `Send` 1, coefficient draws as today, rounds, 256 outputs | `static_columns(Face::Image)` draw |
| `memory.read` | see the worked example | coefficients 2 or 3 | output point to later stages |
| `memory.value` | `draw_ordered_challenges`: RAM `c_Val`, `c_Final`, then registers when `final_state` (constants 1, 0 otherwise) | 2 coefficients, degree 4 | none |
| `spartan.outer` | sparse prologue nonce and `SparsePrologue::verify`; `AuxDraw::new`; `draw_outer` (τ and product points); `draw_challenges` | coefficients: native, sparse, auxiliary, products | none |
| `router.cycles` | `draw_links` (the link phase), then `draw_challenges` | link inputs read and bound, coefficients | post-batch reads of `RouterSession::read_cycles` (slice 4 puts them on the plan) |
| `router.slots` | shape check, `draw_challenges` | native input, prefix mix, head, exit, tail, outputs | `output_point`, the `r_bit` check |
| `memory.bytecode` | `draw_host_challenges` (`check_public_halt` first); `KeccakChain::draw_records` per partition (one draw, one address read and appended); `RegisteredProduct::prepare`; port `draw_parameters` | coefficients | `static_columns(Face::Bytecode)` draw for a committed program |
| `reduce.cycles` | `families`; `draw_challenges` (Bits, RAM, mirror, bytecode); family `draw_admitted` and `bind` | coefficients | the column phase (slice 7) |

#### Errors and offsets

Every error variant, batch name and offset stays. Each batch's `Batch::error` keeps its mapping: `memory.image` maps a terminal mismatch to `VerifierError::StageClaimOutputMismatch { stage: 5 }`; `router.slots` to `StageClaimOutputMismatch { stage: 3 }` without a prefix and `StageClaimSumcheckFailed { stage: "router.slots", .. }` with one; `spartan.outer` to `StageClaimSumcheckFailed { stage: "spartan.outer", .. }` for malformed rounds and `TerminalMismatch { batch }` for the terminal; the hosted batches and `memory.value` to `TerminalMismatch { batch }`. `verifier/reduce.rs::in_batch` keeps passing wire errors through unwrapped. Event grouping is separate from decoder spans, so truncation offsets do not move.

#### Values carried between batches

The carriers that hold a private value of one batch for a later batch become generic over the value in the slice where their consumer moves: `RamReadPorts::memory` (`c_mem`), `RamValEvaluation`'s `ram_initial_input`, `snapshot_input` and `snapshot_output` with `AdvisedRam::genesis` and `SnapshotEvaluations` (slice 2); the image output `ram_initial_image` (slice 1); the read output's claims (slice 2); the outer outputs (slice 3); the prefix continuation (slice 5); `BytecodeReadCycle`'s `bytecode_folds`, `BitsReduction`'s straddle values, `TensorClaim::value` and `FamilyMember::input_claim` (slice 7). `BitsReduction::draw_challenges` mixes private straddle values into its challenges today; slice 7 moves that product into the terminal as a `Factor::Private` leaf, with identical clear arithmetic.

One domain is threaded through all stages from slice 1. Until slice 8, `verify_body` and `read_body` require `Value = F128`, because the paths outside the engine consume converted values as fields. Slice 8 replaces that bound with a proposed trait `ClearValue` (`fn clear(&self) -> F128`) at those consumers only. `F128` and the opaque test value implement it; a domain that cannot implement it cannot yet run the outside paths, which is true today.

#### Growth deferral

When the descriptor grows, the `reduce.cycles` family member defers its terminal to the `open.columns` phase. Let `c` be the running claim after the last round, and for each member `j`, `ρ_j` its coefficient, `s_j` its output scale times its idle factor (the product over every inactive coordinate of its window) and `t_j` its terminal at the batch point. With deferring member `d`, the residual is

`u = c − Σ_{j ≠ d} ρ_j · s_j · t_j`,

computed without division, also when a weight is zero. At most one member defers; a second is rejected. The column phase then draws one δ per trace column, then `b` (`ColumnMix::draw`), takes `b · (u + Σ_y δ_y · C_y)` as its input claim, reduces it, reads 128 partials, binds them per field, and only then checks `b · Ψ(q) · bits_at` with the family weight `ρ_d · s_d` inside Ψ. Neither `u` nor the input is sent.

**Interface.** The domain gets one operation (proposed `StageDomain::close(&mut self, residual: Sum<Self::Value>) -> Read<Self::Value>`) that turns the complete weighted sum, pending products included, into the value the column reader consumes. The clear implementation returns the affine part, because `ClearDomain::accumulate` folds products eagerly; that is today's subtraction. The interface must let another domain see every pending product, record its own constraints or auxiliary values (it has `ClaimDomain::define_auxiliary`, `product` and `products_into`), return one value that `Channel::reduce_rounds_in` accepts as a claim, and fail with its own error. The closure is a proposed `Deferred<V> { point: Vec<F128>, weight: F128, residual: V }`, without `Clone`, moved once into the column reader. It keeps the point and weight even when the residual is zero. The column reader and its consumer in `verifier/openings.rs` move in the same slice as the closure.

#### The prover

The upstream-shaped stage drivers stay (`impl_binary_stage_prover`). The recorder (`StreamRecorder`, and `ClaimRecorder` for structured proofs) is built from a sink and the batch's steps, and walks them in order: input steps through `absorb_input_claims` and the hosted input calls, output steps through `finish`, and the steps after the derive's outputs (the RAM port vectors) through the same step cursor, which outlives the upstream `finish` call. A call that does not match the next step is an internal error before anything is written. `HostedRecorder` keeps its round combination and exit vector (`exit_fields`), and walks the typed hosted struct through the field-list callback. The prover's proof state holds one typed hosted struct per host, filled at shape indices, restored on CPU fallback, and checked after device completion as `PublishHosted::from_device` does today.

#### CUDA

The CUDA backend implements `ProvingBackend` with its own drivers: it extracts a schedule from a dry run (`crates/binary-jolt-transcript/src/schedule/extract.rs::extract`), runs it on the device sponge, and replays it on the host with `schedule/execute.rs::replay_filtered`. The replay callback stays, and `binary-jolt-transcript` does not learn about plans. Before the device run, each CUDA route translates the plan's steps into physical input and output slots, and derives from that one translation both the ranges it passes to `Values::mark_derived` (disjoint and increasing) and the write predicate it passes to `replay_filtered`: `Send` slots are written and bound, `Absorb` slots are bound only, `Skip` and `Reuse` slots neither. The device-only straddle Inc slot of `backend/router/cycles/prove.rs` stays as a skipped slot of the translation with its consistency check, and the receipt checks stay. CUDA self-checks that call `verify_hosted` today call the engine over `Decoded`.

Routes, by batch: image `backend/memory/image.rs` (`replay_stream`, then `run_host_transcript_stream` for the columns); read `backend/memory/read.rs` (CPU fallback and tail) and `read/fold.rs` (`ReadLayout::fold`), through `backend/memory/composite.rs` (`run_batch`, `replay_filtered`); value `backend/memory/value.rs`; outer `backend/outer.rs` (`finish_and_replay`), `outer/hosted.rs` and `outer/sparse/joint.rs` (`JointBatch::prove`); cycles `backend/router/cycles.rs` (`cycle_slots`, `declare`, `router_member_order!`), `cycles/prove.rs`, and the dead items of `device/schedule/router_cycles/bridge.rs`; slots and cycles `backend/router/schedule.rs::hosted_schedule` (counts, fields and window mode only); bytecode `backend/memory/bytecode.rs` (`fold`), `bytecode/records.rs`, `bytecode/records/peers.rs`, `device/schedule/bytecode/hosted.rs`, `device/schedule/bytecode/projection.rs`, `device/schedule/hosted_records/projection.rs` and `device/schedule/bigint/bytecode.rs`; reduce `backend/reduce.rs` and `reduce/layout.rs`.

#### Admission

`crates/binary-jolt-verifier/src/hosting.rs::Hosting` keeps the projection that admission and pinned geometry compare today: which windows count (its cycle list holds straddle windows only), the member limits (`MAX_FRONTEND_MEMBERS = 144` through `proof/resources.rs::frontend_wire_bound`), and `round_geometry`. Each host slice derives `Hosting`'s fields for its host from the complete shape, and keeps the joined gather and port links out of the cycle list. The checks: `statement/registration/pinned.rs` (the `round_geometry` comparison against `Hosting::from_integer_schedule`), `proof/tests/envelope.rs`, `admission/descriptor/continuation/advice/tests/headers.rs::pinned_m_first_accepts_the_bound_recipe`, the hosting fixtures `tests/fixtures/hosting-first.in` and `hosting-feat.golden`, and a boundary row at the 144-member limit. No fixture is regenerated.

#### Sink and domain reach, adjacent sends

Slice 1 threads one borrowed sink (`sends: &mut dyn Sends<F128>`, one dynamic call per event) through the `ProvingBackend` stream methods, `prove_from_outer` and chunk proving, and one domain through `verify_body`, `read_body`, the memory stream and chunk replay (`replay_chunk_bytes` and `run_stream_in` take the caller's domain). The `_with` twins and the `TapeBackend` overrides go.

| Adjacent send | Writer today | Reader and framing today | Slice |
|---|---|---|---|
| Binary coverage | `prover/batches/gf.rs` (`binary.coverage`) | per product, `[count]` read after the cycle batch, one `Fields128` append | 4 |
| Integer coverage | `bitz/bridge/committed.rs` (`integer.coverage`) | `read_coverage`, then `check_coverage` with one `Fields128` append; without M, `check_port_advice_coverage` with no transcript call | 4 |
| Other post-batch reads of `read_cycles` | the router-cycle prover | `straddles.bind`, Xbigint preparation | 4 |
| Straddle value | `bitz/bridge/straddle.rs` (`straddle.value`, outside the sink) | `read_body` reads `vector(3 + point.slot)`; `ValuePoint::register` makes one `Fields128` append | 5 |
| Column phase | `prove_column_values_stream` | rounds, 128 partials bound per field before the check | 7 |
| Advice | `stages/memory/advice.rs` | evaluation appended before the rounds; 256 columns read, checked in `finish`, bound per field before the column-point draw | 8 |
| Snapshots | `prover/batches.rs` (`snapshot.in`, `snapshot.out`) | 256 fields each, one `Fields128` absorb each followed by 8 draws | 8 |

Vector events use `Encoding::Vector`. Repeated vectors get distinct identities: the coverage event of product `i` has `member = i`; the snapshot input has `member = 0` and the output `member = 1`. The promise that a new domain or sink needs no per-stage code covers the eight batches and these sends.

#### Paths that keep their own framing

Four paths stay outside the engine and are not changed: the Keccak GKR and its wrapper framing, with the Keccak link stream that serves it (`stages/link/keccak/stream.rs`); the BitZ prime-field checks; the shared tick (`crates/binary-jolt-verifier/src/chains.rs::Chains::ticks`, written by `crates/binary-jolt-prover/src/bitz/exponent/wire.rs::TickRecorder`, which binds through the upstream recorder before it writes); and the WHIR opening.

#### Public items

The top-level entry points (`verify(VerifyRequest)`, `prove`, `ProverPreprocessing`, `VerifierPreprocessing`, `Statement`, `FORMAT_EPOCH`) do not change.

| Crate and item | Change |
|---|---|
| transcript `event::{EventId, Sends, ClearSends, Checked, Action, Message, EventError}` | unchanged |
| transcript `event::Encoding` | gains a vector variant in slice 4 |
| verifier `<batch>_members!` callbacks and the `*BatchSumchecks` structs | unchanged |
| verifier `stages::wire` and `stages::engine` (`Plan`, `Event`, `Span`, `Step`, `Batch`, `Evidence`, `Decoded`, `verify`) | new, crate-public where the prover and CUDA need them |
| verifier hosted structs, `HostedCheck`, `hosted_batch!` and the `<host>_fields!` callbacks | new |
| verifier `stages::hosted::{HostedMember, HostedEndpoint, in_member_order, reduce, reduce_stream, begin, append_outputs, verify_merged}` and `proof.rs`'s `verify_hosted*` | removed when their last consumer moves (slices 3 to 7) |
| verifier `stages::hosted::{HostSchedule, PrefixExit, boolean_rounds, idle_selector}`, `hosting::Hosting` | kept |
| verifier `verifier::{verify_outer_in, verify_outer_stream}` re-exports | `verify_outer_in` removed; `verify_outer_stream` becomes the single generic entry (slice 3) |
| prover `recorder::{ClaimLayout, ClaimBinding}` and the `StreamRecorder` builders | removed (slice 1) |
| prover `prover::backend` re-exports `HostMembers`, `MemberGroup`, `PublishHosted`, `RestoreHosted`, `TakeHosted` | removed (slice 7); `HostSchedule` and `PrefixExit` stay |
| prover `ProvingBackend` stream methods | take the sink (slice 1) |

### Alternatives Considered

- **Continue converting stage by stage by hand.** Each conversion re-spells sends, hosts and hand-offs on three sides, and each drift above passed the golden table. It also leaves an `F128` path beside each domain path.
- **A separate protocol crate.** It adds no dependency edge the verifier crate lacks, and moving relations, claims and declarations would break every Lean citation of a moved item, because citations resolve by file and item name.
- **A second proc macro** for hosted groups or plans. A `macro_rules!` field list is enough, and the native part already comes from upstream's derive; the right home for hosted groups in the derive is upstream (proposal P3).
- **Upstream's `verify_zk`.** At the pinned revision it rejects zero extension and returns `ProtocolAxisUnimplemented` in characteristic 2, and it lowers to a different masking scheme.
- **One generic hosted struct over a side type with generic associated types.** It would name prover and verifier member types in one struct, at the cost of a trait hierarchy each side implements for marker types. The field-list callback gives one order with ordinary types.
- **A single enum per host batch instead of one type parameter per group.** A field could then hold a member of the wrong group, and every visit would need a match.
- **Keeping `dyn HostedMember<V>`.** It is generic in the value but keeps a dynamic call per term on the clear path and the counting re-splits.
- **Prefix gathers as hosted members with dummy terminals.** It needs fake terminals and per-gather coefficients, which change the first round's draws.
- **Merging port vectors into the native output event.** Maximal runs would merge them; separate events keep one event per supplier step, which the fixed expectations of `plan_agreement` pin.
- **One transcript message per output vector** (upstream's `append_output_claims`). `stages/mod.rs::append_output_values` documents that a vector and separate fields give the same unframed Keccak state but different recorded messages; the plan keeps the exact message sequence.

### Open points

1. **`ClearValue` at the outside consumers (slice 8).** Recommendation: adopt it as specified; the alternative, keeping `Value = F128` on the orchestration, means the opaque-value run of `plan_agreement` can only cover stage entries, not a whole proof.
2. **`ProvingBackend::memory_read`, `memory_image` and `memory_value`.** They look unused outside their implementations. Recommendation: confirm with `rg` in slices 1 and 2 and delete them there if no caller remains.
3. **CUDA reduce finish.** `backend/reduce/layout.rs::CyclesSchedule::finish` divides the residual by the deferring member's coefficient to form the prover's final claim. The verifier never divides, so the bytes are unaffected. Recommendation: keep it in slice 7 and add a comment stating why a prover-side inverse is safe there, or rewrite it without the inverse if the slice's review prefers.

## Documentation

- `docs/book/src/05-layout.md`, "Batching and hosting": each core batch has a fixed list of hosted groups whose presence the public configuration decides; ordinary and prefix modes; add the groups to the stage table.
- `docs/book/src/implementation/prover.md`, "Layers": one paragraph on the declaration, the plan, the engine and the recorder; its "In the code" paragraph names `stages::wire`, `stages::engine` and the hosted structs.
- `docs/book/src/implementation/crates.md`, "Layering rules": the verifier crate defines batches and plans; the transcript crate defines events only.
- `docs/book/src/decisions.md`: the rationale of [Alternatives Considered](#alternatives-considered).

Each slice also fixes rustdoc and comments that describe what it removes (for example, the `stages/mod.rs` comment that names `hosted::append_outputs`, the slot rustdoc that lists only M, Xbigint and Keccak gathers, and the `state/hosted.rs` description of host groups). Slice 8 folds this spec into the book and deletes it with its index row.

## Execution

Each slice is one pull request that merges on its own. It moves its batches' verifier readers, prover producers, proof state, CUDA routes, structured callers and tests, and deletes what they supersede. No batch has an old and a new path at once, no adapter lives across pull requests, and nothing is added before the slice that uses it.

### Slices

Added lines are estimates; removed lines are measured spans on `main` (non-test lines, item boundaries; lines behind `test-utils` are counted and marked). Test lines are listed per slice.

| Slice | Content | Prod. added | Prod. removed |
|---|---|---|---|
| 1 | Recorder steps from existing suppliers; sink and domain threading; `memory.image` on the engine, CPU and CUDA; `plan_agreement` | ~620 | ~370 |
| 2 | `memory.read` and `memory.value` | ~290 | ~470 |
| 3 | `spartan.outer`; hosted structs and `HostedCheck` | ~330 | ~390 |
| 4 | `router.cycles` with its post-batch reads | ~450 | ~980 |
| 5 | `router.slots` in prefix mode; straddle value | ~250 | ~490 |
| 6 | `memory.bytecode` | ~380 | ~790 |
| 7 | `reduce.cycles` with deferral and the column phase; the rest of the old engine, queues and recorder hooks | ~300 | ~1,270 |
| 8 | Advice and snapshots; `ClearValue`; book; spec deleted | ~200 | ~50 |
| **Total** | | **~2,820** | **~4,810** |

The net is about −2,000 production lines, smaller than the −2,500 the first draft of this spec claimed: that draft counted whole files, and the measured spans leave schedule, exit and round code that survives. Slice 1 is slightly over the 600-line aim because the engine core, the plan types and the sink threading must land together with their first user.

### Slice 1: recorder steps, sink and domain, `memory.image`

- **Verifier.** `stages/wire.rs` and `stages/engine.rs` with ordinary mode and no hosted groups; `Evidence` for `Channel` and `Decoded`; the native evaluators. `memory.image` implements `Batch`, its geometry hook supplies `m = metadata.geometry.log_image_words()` through `geometry_for_image`, and its `verify_stream` calls the engine; its output is generic over the value. One domain replaces the `slots` domain parameter of `verify_body` and `read_body` and reaches the memory stream and chunk replay.
- **Prover.** The recorder switches to steps in one mechanical change: every supplier builds its steps directly with today's identities: `derived_inputs` callers (one `Skip` step), `memory.image`'s sent input, `memory.bytecode`'s skipped columns, `cycle_layout` (becomes a step builder, deleted in slice 4), the hosted input bindings, the slot exit, and `alias_outputs` (reuse steps). The dead `derived_outputs(after_ram_ra..after_ram_ra + 2)` range goes from `stages/memory/value.rs`, CUDA `backend/memory/value.rs` and `tests/support/forged.rs`. The sink parameter replaces the `_with` twins.
- **CUDA.** The image route translates the image plan; the other routes switch mechanically to steps.
- **Delete.** `recorder.rs`: `ClaimLayout`, `ClaimBinding`, `runs`, the `ClaimRecorder` builders (`derived_inputs`, `with_layout`, `skip_outputs`) and the `StreamRecorder` builders (`with_sends`, `with_layout`, `derived_inputs`, `send_inputs`, `derived_outputs`, `skip_outputs`, `hosted_binding`, `send_inputs_at`, `absorb_inputs_at`, `alias_inputs_at`, `send_exit`, `alias_outputs`, `send_at`), replaced by the step cursor; `StageProver::prove_stream_with` and `stages/router/slots.rs::prove_stream_with`; `PreparedRouterCycles::layout`; the hand reads in `stages/memory/image/verify.rs` and its structured `verify` (`test-utils`; its callers in `tests/e2e/zicclsm/records/ram.rs` and `tests/keccak_port_records/link/chain.rs` use the engine over `Decoded`); the `TapeBackend` overrides in `sends.rs`.
- **Tests.** `plan_agreement` (image, and the offset sink over the whole proof); the engine copy of `invalid_native_window_leaves_channel_unchanged`; the `sends.rs` rewrites above. CUDA: because every route switches to steps, run the full device list: `backend/memory/tests.rs::emulated_image_batch_matches_cpu_bytes`, `memory/image/tests.rs::warm_memory_image_large`, `memory/tests/device.rs::staged_sessions_match_cpu_bytes`, and the lists of slices 2 to 7.
- **Admission.** No `Hosting` change; the pinned checks run in the suites.
- **Lean and census.** No cited item is deleted (image `verify_stream` and `read_body` keep their names). `sites_test.py::test_outer_inside_arithmetic_front`'s literal `read_body(checked, body, common, &geometry, slots)?;` line changes with the parameter name.

### Slice 2: `memory.read` and `memory.value`

- **Verifier.** Both batches implement `Batch` with the plans of the worked example and of `memory.value`: inputs `(Skip, Input, 0, 2)`; outputs `rd_wa`, Store and Inc as `Reuse` of the cells `aliased_output_openings` names today, the pair cells when present, `ram_ra`, then the WA port vector. Carriers become generic (see [Values carried between batches](#values-carried-between-batches)); `PortTargets` takes `c_mem` as `Factor::Private`.
- **Prover and CUDA.** Port vectors are written through the step cursor. The CUDA read and value routes translate their plans; their self-checks (`ReadLayout::fold`, `ValueLayout::fold`) call the engine over `Decoded`.
- **Structured callers.** `MemoryReadBatchSumchecks::verify` (the inherent method in `read/verify.rs`'s `converted` module, `test-utils`) and `converted::verify_inputs` go; `value/verify.rs::verify_with_advice` goes; their callers use the engine over `Decoded`: `tests/e2e/zicclsm/records/ram.rs`, `tests/keccak_port_records/link/chain.rs`, `tests/e2e/continuations/ports/memory.rs`, `tests/e2e/memory/value.rs` and `tests/e2e/memory/read.rs`.
- **Delete.** `MemoryReadBatchOutputClaims::native_values` and its value twin; the hand reads in `read/verify.rs` and `value/verify.rs`; `check_port_values`; the prover port loops and the curate closures; CUDA `wire_values` (read and value), the restated self-checks, and the late fallback tails.
- **Tests.** `plan_agreement` rows for read and value. CUDA: `memory/tests.rs::native_memory_batches_match_cpu_bytes`, the `memory/read/tests.rs` tests (`call_only_refuses_missing_and_short_deltas`, `mixed_ports_refuse_missing_and_short_deltas`, `straddle_occurrence_prefix`, `straddle_prefix_expands_past_default_tape`, `straddle_writes_across_scan_stripes`, `native_straddle_occurrence_prefix`, `straddle_targets_and_openings`, `native_straddle_read_value_transcript`), and `release/tests.rs::strict_release_straddle_ports_both_suites`.
- **Lean.** `value/verify.rs::verify_with_advice`: 7 occurrences in 6 files.
- **Census.** No anchor changes.

### Slice 3: `spartan.outer`

- **Verifier.** `hosted_batch!`, `HostedCheck` and ordinary hosted support in the engine, including batches with no native member (the old standalone path). `OuterHosted` with the sparse, auxiliary and product members, whose domain terminals exist (`bitz/sparse.rs`, `bitz/auxiliary/reduce.rs`, `stages/hosted/gf.rs`). `verify_outer_stream` keeps its name and becomes the single generic entry; `read_body` calls it.
- **Prover and CUDA.** The outer queues of `host_queues!` become the typed struct in the proof state. CUDA `finish_and_replay`, `outer/hosted.rs` and `JointBatch::prove` translate the plan; the joint self-check calls the engine.
- **Structured callers.** `stages/spartan/lane/verify.rs::verify` (`test-utils`) goes; `backend/outer/tests.rs` and `tests/e2e/outer_schedule/hosted.rs` use the engine. The prover tests that call `verify_standalone` for sparse, auxiliary and product members use the engine.
- **Delete.** In `verifier/outer.rs`: `verify_outer_in`, `verify_batch`, `verify_outer_with_products` and `Verified`, and the restated native equation; `SparseCheck`; the `F128` parts of `AuxMember`; prover `OuterProduct::check` and its `ProductCheck`; the verifier's `cfg(test)` `ProductCheck`, after `stages/link/binary.rs::balanced_zbc_split_fails_the_committed_reduction` moves to the engine.
- **Tests.** `outer_work_depends_only_on_shape` folds into `plan_agreement` with its `(24, 1, 1)` expectation; `outer_stream_replays_zero_relation` stays (truncation at `len + 1`). CUDA: `backend/outer/tests.rs::resident_outer_matches_cpu_bytes`, `release/tests.rs::strict_release_mul_only_auxiliary_matches_cpu` and `strict_release_mask63_cuda_matches_cpu_both_suites`.
- **Admission.** `Hosting`'s outer fields come from the shape; run the pinned checks.
- **Lean.** `verify_batch` (17) and `verify_outer_with_products` (1): 18 occurrences.
- **Census.** In `ledger-sites.py`, the anchor `let (outer, auxiliary, product) = verify_outer_with_products(` becomes the new call line; in `sites_test.py::test_outer_inside_arithmetic_front`, the literal lines for `hosted::reduce_derived(` and that call change to the engine call in `verifier/outer.rs` and the new call line, with the same expected stage.

### Slice 4: `router.cycles`

- **Verifier.** `CyclesHosted` with a typed joined gather. Plan inputs: 5 native `Skip`; one `Send` per link `z_link`, flags then classes; the gather `Skip`; straddle load then store `Send`. Plan outputs: native cells (the variant includes straddle counts); per port link its weights, its Inc only for the first owner (others reuse it) and its count, with its native cells (`rs1`, `rs2`, `rd_pre`, advice, `imm`, Inc) as reuses; the joined gather (M weights and reads, each product's weights and reads plus three reflected values for GF, Xbigint fields, scalar weights and reads); straddles `[code, address]` once, then one weight per family, with the store member's `[code, address]` reusing the load member's. The Inc rule becomes one shape method: native Inc when straddle load is occupied (`LinkPresence::of_families`), otherwise the first flag link, otherwise the first class link (`PortLinks::inc_owner`). The post-batch reads of `read_cycles` and both coverage sends move onto plans; `Encoding` gains its vector variant.
- **Prover and CUDA.** The cycle step builder from slice 1 goes; the `native_inc` closure goes. CUDA `cycle_slots` becomes the translation, keeping the device-only Inc slot and its check; `hosted_schedule` takes counts from the shape.
- **Structured callers.** `stages/router/cycles/verify.rs`'s `verify`, `verify_converted`, `verify_drawn` and `port_shape` (`test-utils`) go; `PreparedRouterCycles::prove_host` builds its steps from the plan; `tests/e2e/router_batches.rs`, the cycle-port tests and `router_cycle/ports/tests.rs::single_flag_terminal_rejects_a_changed_inc_cell` use the engine.
- **Delete.** `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs` (`CycleInputs::read`, `read_native`, `CycleOutputs::read_ports`, `read_straddle`, the accessors and module exports); the order spellings in `stages/router/cycles/mod.rs` (`output_aliases`, `append_member_aliases`, `append_member_openings`, `append_routers`, `opening_values`, `output_claim_count`, `append_output_claims`, `validate_output_claims`); `expand`, `expand_for_batch` and `values` in `cycles/verify.rs`; most of `verifier/lanes.rs::cycle_batch` and `CycleBatch`; the inner `dyn` list of `JoinedCycle`; `RouterCycleMemory::sends_inc` and `set_straddle_load`, `RouterCycleValues::inc_link` and the dead `common_inc_link`, `PortLinkValues::inc_cell`; the cycle queue and `TakeStraddleFields`; CUDA `router_member_order!`, the schedule count check, the `CycleProducer::terminal` splice, and the dead `HostedMemberKind`, `check_member_order`, `ResidentCycleBridge` and `ResidentLinkBridge`.
- **Tests.** `cycle_stream_sends_link_cells_once` goes (its link and Inc expectations are in `plan_agreement`); `mixed_cycle_links_share_increment_and_counts` moves its decoding assertions to the port tests; `offset_cycle_links_straddle_a_gather` uses the plan. CUDA: `backend/router/tests.rs` (`device_sessions_match_cpu_router_bytes`, `device_straddle_and_m_scalar_match_cpu_router_bytes`, `device_carryless_host_gather_matches_cpu_router_bytes`, `host_sessions_match_cpu_router_bytes`), `backend/router/cycles/tests.rs`, and `router_cycles/bridge/tests.rs::l2_pricing_handoff_and_quadratic_link_programs`.
- **Admission.** `Hosting`'s cycle list stays the straddle windows, now from `CyclesShape`; run all the pinned checks and the 144-member boundary row.
- **Lean.** The four cycle stream items (33 occurrences in 18 files, 3 of them in `BinaryJoltQed/docs/executable-layer/mask3-events.md`), `PortLinks::inc_owner` (1), `PortLinkValues::inc_cell` (1) and `RouterCyclesBatchSumchecks::opening_values` (3): 38 occurrences.
- **Census.** The anchor `fn cycle_batch<` stays if the name stays; otherwise it moves to the new first line.

### Slice 5: `router.slots` in prefix mode

- **Verifier.** Prefix mode in the engine; `SlotsShape`; `PrefixContinuation` replacing `Pending`; `router.cycles` consumes it. The slot `verify_stream` keeps its name and becomes the single generic entry. The straddle value send moves onto a plan.
- **Prover and CUDA.** The slot queues (including the binary products kept in the integer-prefix queue) become typed; `HostedRecorder::schedule`'s prefix branch reads the shape; `hosted_schedule`'s prefix window comes from the shape.
- **Structured callers.** The slot `verify` and `verify_converted` (`test-utils`) go; their callers use the engine over `Decoded`.
- **Delete.** `Mix` and `draw_mix`; `verify_inputs`, `verify_stream_in`, `verify_stream_with`, `SlotOutput` and `Prefix` in `slots/stream.rs`; `slots/lane.rs`'s `input_in` and `output_in`; `Pending`; `Channel::reduce_prefix`, the private `reduce_prefix_with` and the free `reduce_prefix`; the test-only helpers in `bitz/bridge/ports/prefix.rs`; `zbc_tape`.
- **Tests.** The `reduce_prefix` tests move to `reduce_prefix_in`, keeping `truncated_exit_skips_the_shape_conversion`'s cut at byte 16; `missing_cycle_gather_claim_fails_closed` targets the continuation constructor; `router_slots_stream_binds_gathers_and_port_exit_once`, `prefix_stream_binds_exit_before_the_tail`, `exit_fields_absorb_native_then_memory_then_class_deltas` and `admitted_bridge_proofs_send_no_port_exit_fields` stay. CUDA: `device_rv64i_and_rv64im_strict_prefix_parity`, `release/tests.rs::strict_release_multi_provider_prefix_matches_cpu`.
- **Admission.** `Hosting` holds no slot windows; run the pinned checks.
- **Lean.** `verify_inputs` (22), `Prefix` (1), `Pending` and its methods (27), `draw_mix` (16), `Channel::reduce_prefix` (18) and `reduce_prefix` (3): 87 occurrences.
- **Census.** The anchor `fn split<` moves to the continuation constructor, before `pub(crate) fn port_prefix<`; the anchor `let (slots, prefix) = slots::verify_stream_with(` becomes the `verify_stream` call line; `sites_test.py::test_slots_prefix_inside_slots` replaces its `reduce_prefix_in` and `verify_stream_with` lines with the engine call in `slots/stream.rs` and the new call line.

### Slice 6: `memory.bytecode`

- **Verifier.** `BytecodeHosted` with the partition and port-family views. The plan's outputs: the address (`Send` 1); the 256 columns (`Send` for a committed program, `Skip` with the public evaluation for a public one); then the Keccak link outputs, the M read count, the binary record reads, the Xbigint read counts and the port vectors. `prepare_ports_stream` is inverted: the port members are built before the engine call and the port endpoints are taken from the verified views after it; `with_port_members`' `dyn` slice becomes a typed visit in its module. `bytecode_folds` leaves the batch as a domain value.
- **Prover and CUDA.** The bytecode skip ranges and producers use the plan; CUDA `fold`, the record routes, the projection and `RecordSchedule::terminals` take order from the plan and shape.
- **Structured callers.** `verify_hosting_with_rounds` and `transcript_outputs` (`test-utils`) go; `tests/e2e/bytecode/mod.rs`, `witness_fixtures/final_pc/forgery.rs`, CUDA `hosted_bytecode.rs::CheckPorts` and `parity.rs` use the engine; `stages/reduce/ports/batch/carrier.rs::verify_linked_batch` uses the engine, so `verify_merged` goes.
- **Delete.** `verifier/memory.rs`: `BytecodeHosts` and `BytecodeEndpoints`; the split closures in `verifier/memory/stream.rs`; in `bytecode/verify.rs`: `AddressMember`, `AddressInputs::reduce_in`, `Reduced::finish_in`, `AddressOutput` and `Inputs::verify_native_stream`, `reduce_stream` and `finish_stream`; `stages/reduce/ports/check.rs::PortCheck` (used only by prover tests); CUDA `CheckVisitor`, `verify_port_suffix`, `PortChecks`, `Group::for_descriptor`'s duplicate order, the `with_checks` helpers and the peer senders.
- **Tests.** The port tests `port_members_match_direct_boolean_sums`, `port_bounds_reject_a_last_word_past_the_ram_domain` and `changed_crossing_records_and_counts_fail` move from `PortCheck` to the family check through the engine. CUDA: `device/schedule/bytecode/tests/parity.rs` (`folded_memory_bytecode_proofs_match_cpu_bytes`, `hosted_memory_bytecode_proof_matches_cpu_bytes`) and `memory/tests/hosted_bytecode.rs::hosted_bytecode_ports_cuda_matches_cpu_bytes`.
- **Admission.** `Hosting`'s bytecode lists come from the shape; `hosting-first.in` lists Bytecode and Reduction and must give the same golden output.
- **Lean.** `Inputs::reduce_stream` (18), `finish_stream` (22), `verify_native_stream` (2), `transcript_outputs` (8) and `BytecodeHosts::members` (3): 53 occurrences, including the generator strings in `crates/binary-jolt-lean-gen/src/protocol/bytecode_tests.rs`, `succinct_uses.rs` (`STEPS`) and `bytecode_tables.rs`; regenerate `BinaryJoltQed/BinaryJoltQed/Tests/Protocol/Bytecode.lean` and `CATALOGUE.md` and run the drift checks.
- **Census.** `sites_test.py::test_bytecode_rounds_inside_memory_bytecode` replaces its `prepared.reduce_stream(` line with the engine call in `verifier/memory/stream.rs`; the anchors `let bytecode_error =` and `pub(crate) fn port_prefix<` are rechecked.

### Slice 7: `reduce.cycles`, deferral, column phase, and the rest of the old engine

- **Verifier.** `ReductionHosted`; the projected views; `StageDomain::close`; `Deferred`; the column reader over domain values; the consumer in `verifier/openings.rs`; the straddle product moved out of `BitsReduction::draw_challenges`.
- **Prover and CUDA.** `prove_column_values_stream` takes its steps from the column plan; CUDA `backend/reduce.rs` and `reduce/layout.rs` translate the plan.
- **Structured callers.** `reduce/cycles/verify.rs`'s `verify` and `converted::verify_inputs` (`test-utils`) go; `tests/tamper.rs::columns_must_be_absorbed_before_drawing_the_opening_point`, the two `tests/tamper/whir.rs` callers and `tests/e2e/segments/mod.rs` use the engine.
- **Delete.** `reduce/cycles/verify.rs`: `verify_stream`'s hand path, `finish`, `FamilyClosure`; `HostedFamily`, `FamilyMember::closure` and `Closure`; `append_output_claims` in `reduce/cycles/mod.rs`; `columns.rs::verify` (tests only) and the `F128` residual argument; prover `prove_stream` for the batch. The remaining old engine in `stages/hosted.rs`: `HostedMember`, `member_refs`, `in_member_order`, `HostedEndpoint`, `HostedRounds`, `reduce`, `HostInput`, `derived_native_inputs`, `reduce_derived`, `reduce_stream`, `Start`, `begin`, `begin_in`, `TerminalError`, `check_terminal` and `append_outputs`; `proof.rs::batch_geometry`'s `verify_hosted`, `verify_hosted_with_rounds`, `verify_hosted_deriving_with_rounds`, `native_claims` and `check_outputs`; `crates/binary-jolt-verifier/tests/support/hosted.rs`; the prover's `prove_standalone`; `state/hosted.rs` (`host_queues!`, `distribute`, `HostMembers`, `TakeHosted`, `RestoreHosted`, `PublishHosted`, `TakeHostedOutcomes`); `HostedProver::absorbs_input` and `append_output_claims`, `HostedSend`, `HostedNote` and `absorb_input_claims`; the `output_aliases` and `native_inc` hooks of `impl_binary_stage_prover`; the backend re-exports.
- **Tests.** The deferral, zero-degree and bad-schedule tests move to the engine; the old `invalid_native_window_leaves_channel_unchanged`, `standalone_prelude_checks_member_rounds` and `standalone_rejects_bad_schedules_before_absorbing_claims` go with the old engine. CUDA: `backend/reduce/tests.rs` (`host_reduce_cycles_session_matches_cpu_bytes`, `host_zero_m_uses_native_schedule`, `device_reduce_cycles_session_matches_cpu_bytes`).
- **Admission.** The Reduction entry of `hosting-first.in`; run the pinned checks.
- **Lean.** The old engine items (`check_terminal` 43, `append_outputs` 20, `begin` 17, `reduce` 13, `reduce_stream` 12, `HostedMember` 4, `HostedEndpoint` 1, `in_member_order` 1, `TerminalError::into_batch_error` 1) and `columns.rs::verify` (3): 115 occurrences.
- **Census.** The `verifier/openings.rs` anchor `let trace = match closure` moves to the new closure match.

### Slice 8: advice, snapshots, book

- **Verifier and prover.** The advice reduction and the snapshot vectors use plans, the sink and the domain, with today's framing; `Channel::reduce_rounds` goes with its last callers, and its two tests (`sumcheck.rs::equal_length_with_different_round_widths`, `stream/tests.rs::ordinary_stream_checks_inline_nonce_at_its_own_offset`) move to `reduce_rounds_in`. `ClearValue` replaces the `Value = F128` bound at the outside consumers.
- **Tests.** `plan_agreement`'s advice and snapshot rows and the opaque-value run.
- **Lean.** `Channel::reduce_rounds`: 7 occurrences.
- **Book.** Fold this spec into the chapters under [Documentation](#documentation); delete it and its index row.

### Checks for every slice

Each pull request records: `proof_golden`, `tamper` and the PR suites; the verifier library tests with `test-utils`; `plan_agreement`; `mock-cuda` and the slice's CUDA device tests on a CUDA host; workspace Clippy; the guest audit (`check-guest.sh`, which builds the profiling and maintained guests, runs `crates/binary-jolt-keccak/rv-census/check-closure.py` and compares the trap baselines); `sites_test.py`; the Lean drift checks (`cargo nextest run --locked -p binary-jolt-lean-gen`, the generated-index check, the citation self-test and ratchet, `binary-jolt-lean-gen -- check-routes`); the Fiat-Shamir inventory (`JOLT_FS_BLESS=1 cargo nextest run -p binary-jolt-transcript --test fs_obligations --features fs-audit` only if the diff shows a moved site, reviewed site by site; event metadata adds none); and the paired timing.

**Lean citations.** A Lean citation names a Rust file and an item in it, and resolves by item name in that file; a signature change keeps it valid, a rename, move or deletion breaks it. Each slice edits the text of every citation of an item it deletes and rewrites the surrounding explanation where it described the deleted mechanism. The counts above are occurrences from the citation scanner over `BinaryJoltQed/` (Lean and Markdown) and `crates/binary-jolt-lean-gen/src/`, 325 in all. These entry points keep their names, so their citations stay: `verifier/outer.rs::verify_outer_stream` (66), the slot `verify_stream` (82), `RouterSession::read_cycles` (116) and `cycle_batch` (50), `verifier/memory/stream.rs::verify` (98), each memory stage's `verify_stream`, `HostSchedule` (13), `PrefixExit` (6) and `draw_links` (21).

### Upstream proposals

After slice 7, propose to the `extension-points` branch:

| # | Proposal | Upstream item |
|---|---|---|
| P1 | A domain-generic generated verifier beside `verify_clear_with`, and a private read on `ClaimDomain` | [`verify_clear_with`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L780-L800), [`ClaimDomain`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-transcript/src/claim_domain.rs#L25-L94) |
| P2 | Hosted members in the fold, including one deferring member | [`begin_batch`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L659-L700), [`expected_final_claim`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1171-L1190) |
| P3 | Hosted groups in the derive (`Vec` members and a `#[hosted]` field kind) | [`plan_field`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1665-L1679), [`option_inner`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1714-L1729) |
| P4 | An emitted plan per batch, and per-field output binding | [`append_output_claims`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1358-L1370), [`SumcheckRecorder`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/recorder.rs#L55-L70) |
| P5 | `impl_stage_prover` taking a recorder built from that plan | [`impl_stage_prover`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-prover/src/driver.rs#L682-L700) |

Adopted as they are: the relation traits ([relations.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier/src/stages/relations.rs#L122-L130)), the cell-generic claim derives ([claims.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-protocol-traits/src/claims.rs#L112-L125)), `#[derive(SumcheckBatch)]` with its member callback, `BatchPrelude` with zero extension and `member_output_scales` ([batch.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/batch.rs#L242-L260)), `RoundEncoding::ScheduledWidth`, `grind_round`, and `ClaimDomain` with `ClearDomain`.

## References

- Binary Jolt book: `docs/book/src/05-layout.md` (batching and hosting), `docs/book/src/implementation/prover.md`, `docs/book/src/implementation/crates.md`, `docs/book/src/decisions.md`.
- Paired benchmark runs: `crates/binary-jolt-bench-prod/README.md`.
- Test keep classes: `.claude/skills/test-policy/SKILL.md`.
- Upstream Jolt at [`853ab6046d25`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1-L40), branch `extension-points`, as pinned in `Cargo.lock`.
