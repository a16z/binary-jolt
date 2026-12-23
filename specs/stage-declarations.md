# Spec: Declare each sum-check batch once

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-23                     |
| Status | proposed |
| PR          |                                |

## Summary

Binary Jolt proves eight core sum-check batches. Each batch is declared once for its native members, through upstream Jolt's `#[derive(SumcheckBatch)]`, but three things sit outside that declaration and are written by hand on each side: the hosted members that families add to a batch, the order in which claims are sent, absorbed or skipped, and the values handed from one stage to the next. The prover spells them as run-time queues and index arithmetic, the verifier as `dyn` slices, counting re-splits and a sequence of wire reads, and the CUDA backend as a third copy. Every hand conversion toward zero knowledge so far (M2-1, M2-2a, M2-2b, M2-7a, M2-7b) had to re-spell them, and every one failed its first review on drift between the copies: the prover and verifier disagreed on the port events (M2-7a R2), an alias skip was dropped (M2-2b F1), and the cycle router bypassed the value domain (M2-7a R1). This spec makes each batch's declaration complete: its native members, its hosted members as one typed struct, and its send plan. One generic verifier driver, one prover recorder and the CUDA replay all read that declaration. The clear verifier is the driver at the clear domain. Adding zero knowledge then means implementing a domain and a send sink, with no code per stage.

## Intent

### Goal

Make `binary-jolt-verifier` the one definition of every core batch (native members, hosted groups, send plan, typed outputs), and derive from it the verifier's reads, the prover's sends and the CUDA backend's sends, with one code path and no per-stage spelling.

Terms used throughout:

- **Batch**: one sum-check over several members that share the batch's rounds and point. The eight core batches are `spartan.outer`, `router.slots`, `router.cycles`, `memory.read`, `memory.image`, `memory.value`, `memory.bytecode` and `reduce.cycles`.
- **Native member**: a member declared by a field of the batch's `#[derive(SumcheckBatch)]` struct, with a symbolic relation (`ConcreteSumcheck`).
- **Hosted member**: a member a family adds to a core batch. It has a window, per-round degrees, an input claim and a terminal check, but no symbolic relation. Members of one kind form a **group** (for example the Keccak links of `memory.bytecode`). A **host batch** is a batch with hosted groups.
- **Shape**: the public facts that decide which groups are present, their member counts, windows and widths. It is computed from the admitted family descriptor and the checked statement only.
- **Cell**: one claim position of a batch, in transcript order: native claims in the canonical order of the derive, then hosted claims in field order.
- **Run**: a maximal stretch of cells with one action, one message and one supplier step. Its **action** is `Send` (written to the proof and bound), `Absorb` (a public value bound without a write) or `Skip` (an alias or locally derived value, neither written nor bound).
- **Send plan**: the ordered list of a batch's runs, rounds and exit included. Each run is one event of `crates/binary-jolt-transcript/src/event.rs::EventId`.
- **Value domain**: an implementation of `crates/binary-jolt-verifier/src/domain.rs::StageDomain`. The clear domain computes on field values; a counting or recording domain computes on symbolic handles.

### Invariants

| Invariant | Enforced by |
|---|---|
| Clear proof, key and transcript bytes do not change. | `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes` (13 frozen rows) and the rest of `proof_golden`; `tamper` for first errors and offsets. |
| Each batch's run order, widths, actions and aliases have one owner: the declaration in the verifier crate. The prover, the verifier and CUDA interpret the plan and never restate it. | Type: `StreamRecorder` has one constructor, from a plan; the verifier driver reads only through the plan. Test: `plan_agreement` (below). |
| Event identities are unique within a batch, and every `Send` run of width `w` is decoded by exactly `w` private reads. | `SendPlan::new` rejects a repeated identity with `EventError::Duplicate`, through the same check as `event.rs::Checked::new`. Test: `plan_agreement` counts reads per event. |
| A plan depends on public data only. | Type: plan builders take the shape and the checked statement, never a proof stream. |
| Presence and counts of hosted groups depend only on the public shape; no configuration moves a member to another batch. | Type: one struct per host batch with fixed fields; the shape constructs it. A prover struct that disagrees with the shape is a typed internal error before any byte is written. |
| The host checks one weighted sum of all member terminals against the running claim, multiplies by each member's output scale and never divides by it. | `stages/batch.rs` (new) and the existing domain `Sum`; `a_deferring_member_receives_its_weighted_share_as_residual` (moved, see Testing). |
| The verifier's control flow branches only on public data, so a counting domain sees the same work for two programs of one shape. | `plan_agreement` compares the operation logs of two programs per configuration. |
| Clear verification uses static dispatch: no `dyn` call and no allocation per element. | Review, and the paired timing below. |
| Verifier crates keep their lint set and the guest closure; no existing crate depends on a ZK crate. | Clippy; `crates/binary-jolt-keccak/rv-census/guest/check-closure.py`; `scripts/ci/check_zk_dependency_direction.py`. |

### Non-Goals

- Any zero-knowledge implementation: pads, recording domain, residual, hidden shape. The section [What remains for zero knowledge](#what-remains-for-zero-knowledge) lists them as later pull requests.
- Any change to proof bytes, transcript bytes, the format epoch, the admitted rows or the Lean proofs. Lean changes are limited to the text of Rust citations.
- BitZ prime-field checks, the Keccak GKR internals and the WHIR opening, beyond what [Paths outside the driver](#paths-outside-the-driver) says.
- Upstream changes. This spec lists proposals; the local version lands first.
- The structured (non-stream) proof path of `recorder.rs::ClaimRecorder` changes only where it shares the plan.

## Evaluation

### Acceptance Criteria

The whole refactor is done when all of these hold; each slice meets the subset its section names.

- [ ] The golden table and all `proof_golden` tests pass with no fixture change, on CPU and (for slices that touch CUDA) on a CUDA host and under `mock-cuda`.
- [ ] Paired timing, each slice against its base on the four workloads of the M2-0 baseline (`all-features-fixture` at `log_T` 20, 22 and 24, and `rv64i-public` at 20), 24 pairs each (12 at 24), warm-up first, under the bench lock: proving geometric mean at most 1.015 and verification at most 1.02 on every workload. A failing workload is rerun once. Proof bytes equal in every sample.
- [ ] Every core batch's events on the prover, the events and private reads of the verifier, and the batch's plan agree in `plan_agreement` for every configuration it lists.
- [ ] Nothing in the [deletion inventory](#deletion-inventory) remains. There is one verification path per batch: no `F128` path beside a domain path, no `_in`/`_with` twin of a stage function, and no wrapper kept only so an old name resolves.
- [ ] `python3 BinaryJoltQed/scripts/citations/check_citations.py --require-lines` reports zero failing citations, and the BinaryJoltQed ratchet reports no new failure, after each slice.
- [ ] `crates/binary-jolt-keccak/rv-census/test/sites_test.py` passes, and the guest check (`cargo -Zbuild-std=std,panic_abort check -p binary-jolt-verifier --no-default-features --features xgf128,keccak-precompile --target crates/binary-jolt-keccak/rv-census/guest/rv64im-census.json`) passes with the maintained trap baseline re-blessed where monomorphised names change.
- [ ] `check_zk_dependency_direction.py`, Clippy with the CI feature sets, `typos .` and the style, layout and spec checks pass.
- [ ] The production lines of the eight batches' drivers, recorders and CUDA adapters shrink in total (budgets per slice in [Execution](#execution)).

### Testing Strategy

Two tests carry the refactor; everything else is an existing suite.

**New: `plan_agreement`** (`crates/binary-jolt-prover/tests/plan_agreement.rs`, keep class (c), ground-truth invariant). For each configuration below it builds every core batch's plan from the verifier's declarations, proves a small program with the prover's sink wrapped in `event.rs::Checked` over the concatenated plan events, then replays the proof bytes through the verifier with a test domain that logs each `receive` and counts private reads and domain operations. It fails if the prover emits an event the plan lacks, in another order, width or action; if the verifier receives an event the plan lacks or reads a different number of fields after it; or if two programs of the same shape give different verifier operation logs. Configurations: public RV64I, committed RV64I, RV64IM, Zicclsm (straddles), Xkeccak with ports, Xgf128 and Zbc (pair reads, binary records), Xbigint, mask 63 (all families), a growth-sheet row (deferral), and a continuation chunk with snapshots. It runs at the smallest `log_T` each row admits, under the experimental policy, and starts in slice 1 with `router.cycles`; each later slice adds its batches.

What it catches that nothing else does: the golden table sees bytes only, so it cannot see a `Skip` or `Absorb` that a sink would transform differently, or a changed event identity; M2-7a R2 (port events under different identities), M2-2b F1 (a dropped alias skip) and a data-dependent branch in a driver all pass the golden table and fail this test. It replaces the hand-written tapes `prover/tests/sends.rs::zbc_tape`, `stages/router/cycles.rs::cycle_stream_sends_link_cells_once`, `verifier/outer.rs::outer_work_depends_only_on_shape`, and the unmerged `tests/downstream/counts.rs::memory_work_depends_only_on_shape`.

**Existing, unchanged in content**: `proof_golden` (bytes), `tamper` (first error and offsets on altered native cells, image input, columns, rounds and truncation), the PR suites `verifier`, `wire` and `tamper` (`scripts/ci/run_binary_proof_tests.py`), `mock-cuda` when CUDA paths change, the verifier library tests with `test-utils`, the transcript tests (`event.rs` tape tests), `binary-jolt-lean-gen`, the census site test, and the four offset tests in `crates/binary-jolt-prover/src/prover/tests/sends.rs`, which take their tape from the plan from slice 4 on.

**Moved, not new**: `stages/hosted.rs::a_deferring_member_receives_its_weighted_share_as_residual` and `zero_degrees_and_empty_native_batches_are_refused` move to `stages/batch.rs` with the engine they test (slice 5). Each slice lists the tests it deletes in the [deletion inventory](#deletion-inventory). No test restates an implementation: a plan is never compared with a hand-written copy of itself.

Proof and key bytes do not change, so no wire fixture is regenerated. Slices 1 to 5 touch CUDA adapters and need `mock-cuda` plus one golden run on a CUDA host each.

### Performance

No regression beyond the bounds above, measured per slice. Two risks are known:

- **Inlining in the fat-LTO bench build.** M2-2a's second fix round found that prover edits changed LLVM's inlining of verifier helpers in the shared benchmark binary (`PhaseCursor::draw`, `LaneKeccak::absorb` and `squeeze`), costing 1.85% of verification with equal proof bytes; `#[inline]` at the owners fixed it. The plan builder runs once per batch and is shared by prover and verifier. Mark it `#[inline(never)]` if a slice's paired run moves verification, and check `nm -U` symbol counts of the hot helpers against the base as that fix round did.
- **Plan size.** A plan is one small `Vec` per batch per proof (tens of runs; a few hundred rounds for the largest), built once before the batch. The clear driver allocates no `Vec` per element.

## Design

### Architecture

#### Where the declaration lives

**Decision: `binary-jolt-verifier` is the protocol crate.** The generic plan type goes to `binary-jolt-transcript`, beside `event.rs::EventId`, because the ZK common crate must name events and may not depend on the verifier (`scripts/ci/check_zk_dependency_direction.py` allows `binary-jolt-zk-common` only `arith`, `transcript`, `jolt-field` and `jolt-zk`).

The dependency graph already has this shape: `binary-jolt-prover` depends on the verifier and expands its drivers from the verifier's `<batch>_members!` callbacks (`crates/binary-jolt-prover/src/stages/mod.rs::impl_binary_stage_prover`, invoked for all eight batches); CUDA depends on both; `binary-jolt-zk-verifier` depends on the verifier. A separate protocol crate between `binary-jolt-transcript` and the verifier would add no edge that is missing today. It would move the relations, claim structs, batch declarations and hosting, which hold 317 Lean-cited items in the files this refactor touches (counted with `check_citations.py`'s own scanner), and every whole-file citation of a stage file (`BinaryJoltQed/scripts/citations/whole_files.list`, and the generated `Protocol/Constraints/Entries.lean` through `crates/binary-jolt-lean-gen/src/protocol/lean_names.rs`). A citation resolves by file and item name, so each moved item breaks. The cost buys nothing the verifier crate cannot provide.

#### What a batch declares

**Decision: a batch declaration has three parts in the batch's `mod.rs`: the existing derive struct, a hosted struct, and a plan builder generated from both.**

1. **Native members**: the existing `#[derive(SumcheckBatch)]` struct, unchanged (for example `stages/memory/value/mod.rs::MemoryValueBatchSumchecks`). The derive accepts a plain field (required) and `Option<Instance>` (optional) only; a `Vec` field is treated as a required instance and fails to type-check (upstream [`plan_field`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1665-L1712) and [`option_inner`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1714-L1730)). No core batch needs a `Vec` of native members, and hosted groups do not go through the derive.
2. **Hosted groups**: one struct per host batch, fields in transcript order (next section), declared with a local `macro_rules! hosted_batch` that emits the struct and an exported field-list callback `<host>_fields!`, as upstream's `<batch>_members!` exports native members. Batches without hosted members use the empty struct `NoHosted`.
3. **Send plan**: `batch_geometry` (`crates/binary-jolt-verifier/src/proof.rs::batch_geometry`, extended) emits `plan(&self, hosted shape, statement) -> BatchPlan` from the derive's canonical order and `aliased_output_openings`, the hosted struct's output shapes, and two declared inputs per batch: the native input action (`Skip` for all batches except `memory.image`, whose one input is `Send`) and the batch's extra steps (the port vectors of `memory.read` and `memory.value`, and the committed-program columns of `memory.bytecode`, which are `Skip` for a public program). These replace the string match in `stages/hosted.rs::derived_native_inputs` and every index computation listed below. `memory.image` moves from its hand-written `impl MemoryImageBatchSumchecks<F128>` onto `batch_geometry`.

Option B, rejected for now: teach the derive a `#[hosted]` field so that native and hosted members share one struct. That needs an upstream proc-macro change (proposal P3); if upstream accepts it, the two structs merge with no change to plans or bytes.

#### Fixed hosted members

**Decision: five hosted structs, each with one type parameter per group and fields in transcript order.** Presence is `Option` for a group with at most one member and `Vec` otherwise, always decided by the shape. The verifier instantiates each parameter with a concrete member type (static dispatch). The prover instantiates every parameter with `Box<dyn HostedProver>`, because CPU and CUDA supply different member implementations and the call is once per round per member, not per element. Both sides visit members through the field-list callback, so field order has one owner. The shapes become fields of `crates/binary-jolt-verifier/src/hosting.rs::Hosting`, which stays the public owner of per-round degree lists and phase groups and derives them from the shapes, so `Hosting` and the structs cannot disagree. Today `Hosting`'s cycle list holds only straddle members and omits port links and the joined gather; deriving it from `CyclesShape` fixes that, and slice 1 checks that round widths stay equal.

The study's table (its section 4.1) needed four corrections. The table below is read from code: verifier member types from `HostedMember` implementors and callers, prover groups from `crates/binary-jolt-prover/src/state/hosted.rs::host_queues`, presence from `hosting.rs::Hosting::of_descriptor`, `Hosting::before_bigint_records` and the descriptor accessors.

| Host batch and struct | Groups in transcript order | Present when | Varies |
|---|---|---|---|
| `spartan.outer`, `OuterHosted` | `sparse: Vec` (`bitz/sparse.rs` members), `auxiliary: Option` (`bitz/auxiliary/reduce.rs::AuxMember`), `products: Vec` (`stages/hosted/gf.rs`) | sparse: M or Xbigint arithmetic; auxiliary: the BitZ front has an auxiliary reduction; products: one per GfMultiply or CarrylessMultiply family with records | count per arithmetic shape and family; product rounds `bit_width(capacity − 1)` at degree 3; tail windows |
| `router.slots`, `SlotsHosted` (prefix exit) | `integer: Option` (M gather), `products: Vec` (binary product gathers), `bigint: Option`, `hash: Option`, `straddle: Vec` (two gathers per straddle family) | M coverage; product families; Xbigint records; Keccak ports; each straddle family | count; every member exits at `WORD_BITS` at degree 2 |
| `router.cycles`, `CyclesHosted` | `ports: Vec` (`stages/router/cycles/ports/members.rs::PortLinkMember`, Keccak flag links then Xbigint class links), `gather: Option` (`verifier/bigint.rs::JoinedCycle` over the M, product, Xbigint and straddle-scalar gathers), `straddles: Vec` (`stages/router/cycles/straddle.rs::StraddleCycleMember`) | ports: a Keccak or Xbigint port family is occupied; gather: any slot gather is present; straddles: Zicclsm straddle records | count; all `log_T` rounds at degree 2; port links and straddles alias native cells; the gather takes the prefix residual |
| `memory.bytecode`, `BytecodeHosted` | `keccak: Vec` (`stages/link/keccak_port/link/members.rs::LinkCheck`, five per partition), `m: Option` (`bitz/bridge/coverage.rs::RecordCheck`), `binary: Vec` (`stages/link/binary/gf.rs::RecordCheck`), `bigint: Vec` (`bitz/bridge/bigint_record.rs::BigintRecordCheck`), `ports: Vec` (`stages/reduce/ports/batch/carrier.rs::FamilyCheck`) | Keccak ports; M integer placement; each binary family; each occupied Xbigint class; each port family | count per partition, family or class; tail window of record height |
| `reduce.cycles`, `ReductionHosted` | `family: Option` (`stages/reduce/cycles/family/hosted.rs::HostedFamily`) | any cycle or bytecode host is present, or an Xbigint class is occupied (`Hosting::before_bigint_records`) | `log_T` rounds at degree 2; defers its terminal to `open.columns` when the descriptor grows |

Corrections to the study: `router.slots` also hosts the binary product gathers (the prover keeps them in its `IntegerPrefix` queue); the `router.cycles` gather is one joined member over four sources, not a group per family; the straddle-scalar gather sits inside it; and `Hosting` is not a complete member list today. `memory.read`, `memory.image` and `memory.value` host nothing; `memory.read`'s pair reads change its width, not its members. No configuration moves a member to another batch and nothing schedules members dynamically; the prover fills its queues concurrently, but the verifier draws every coefficient, so fill order never reaches the transcript.

Fixed rules that today live in conditional code become shape methods with one owner: the prefix residual goes to the last present source of the joined gather (Xbigint, then the last product, then M, then the straddle scalar; today `verifier/lanes.rs::Pending::claim`), and the Inc link rule (next section).

**The hosted-member surface.** `stages/hosted.rs::HostedMember` becomes generic in the domain and loses its `F128` and output-binding methods, which move to the plan:

```rust
pub trait HostedMember<D: StageDomain> {
    /// The member's degree in each round of its window, which is the last `degrees().len()` rounds.
    fn degrees(&self) -> &[usize];
    /// The input claim as a domain value: a received cell, or an expression of earlier handles.
    fn input(&self, domain: &mut D) -> Read<D::Value>;
    /// Adds `weight` times the member's terminal at its point to `sum`, over its output cells.
    fn terminal(&self, domain: &mut D, cells: &[D::Value], point: &[F128], weight: F128,
                sum: &mut Sum<D::Value>) -> Read<()>;
    /// Whether a later stage closes the terminal; the batch then hands over the residual.
    fn defers(&self) -> bool { false }
}
```

Which outputs a member sends and which it aliases is public and belongs to the member's shape, which the plan builder reads; `absorbs_input`, `absorbs_outputs`, `wire_outputs` and `output_claims` are deleted. Router-slot gathers are not `HostedMember`s today (`bitz/bridge/claims.rs::SourceGather` through `stages/hosted/prefix.rs::PrefixExit`); they implement the same trait with `PrefixExit` supplying the exit round.

#### The send plan

**Decision: one `SendPlan` per batch, built by the verifier's declaration and read by every interpreter.**

```rust
// crates/binary-jolt-transcript/src/event.rs
pub struct Run { pub action: Action, pub message: Message, pub member: usize,
                 pub occurrence: usize, pub encoding: Encoding, pub width: usize }
pub struct SendPlan<'a> { stage: &'a str, runs: Vec<Run> }   // new() rejects duplicate identities

// crates/binary-jolt-verifier/src/stages/plan.rs (new)
pub struct BatchPlan { pub sends: SendPlan<'static>, cells: Vec<Cell> }
pub enum Cell { Read, Alias(usize), Public }
```

The plan lists, in transcript order: input runs, one `Round` run per round (`occurrence` the round index, width the scheduled round width, encoding `ScheduledRound`), the `Exit` run of a prefix-exit batch at its round, and output runs. `BatchPlan::cells` gives, for each claim position, whether the verifier reads it, reuses another position's handle (`Alias`) or computes it publicly. `SendPlan::events` yields the `(Action, EventId)` list that `Checked` takes.

**Identities.** `stage` is the batch label. `member` is the position of the run's first cell, counting aliased cells in their canonical places, and zero for rounds and exits. `occurrence` is the round index for rounds and zero otherwise. Runs split at every change of action and at every declared supplier step, so the port vectors of `memory.read` (RA, then WA) and of `memory.value` (WA) are runs of their own batch at the positions after the native outputs, never merged with the native run before them. This follows S7's rule that one supplier step is one vector and successive steps never combine; it replaces both M2-2b's separate labels (`memory.read.ra`, `memory.read.wa`, `memory.value.wa`) and M2-7a's merged event, neither of which has landed. These identities are the ones `event.rs::Sender::claims` produces today for every batch except the port vectors, which today bypass the recorder.

**Bytes.** The interpreters keep today's transcript calls exactly:

| Run | Prover (`recorder.rs`) | Verifier | Transcript messages |
|---|---|---|---|
| `Send` claims | write each field, then `append` it (`Sender::claims`) | read `width` fields, `receive`, `private` each; bind after the terminal check with `stages/mod.rs::append_output_values` | one per field |
| `Absorb` | `append` each clear value | `append` each public value | one per field |
| `Skip` | nothing | reuse the handle (`Cell::Alias`) or compute it | none |
| `Round` | `StreamRecorder::absorb_round_with_encoding` | `sumcheck/stream.rs::Channel::reduce_window` | one vector, then nonce and draw |
| `Exit` | `HostedRecorder` exit vector `[c_native, shares]` | `Channel::reduce_prefix_in` | one per field |

Upstream's `append_output_claims` binds a batch's outputs as one message ([source](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1358-L1370)); Binary Jolt binds one message per field, and the plan keeps that. Verifier output binding happens after the terminal check and prover binding at the end of the batch, with no draw between, so the transcript order is the same.

**What the plan replaces.** `recorder.rs::ClaimLayout`, `ClaimBinding` and `runs`, and every caller's layout code: `stages/router/cycles.rs::cycle_layout` (`5..links_end`, `native + index` per `LinkOutput::Source`, the Inc rule), `stages/memory/value.rs::prove_stream` (`after_ram_ra = 4 + 2 · has_pair_writes()`), `stages/memory/image.rs` (`send_inputs(0..1)`), `stages/memory/bytecode.rs` (`skip_outputs(1..1 + SHEET_COLUMNS)`), the `derived_inputs` calls of the other batches, the input bindings in `stages/hosted.rs::HostedRecorder`, the `output_aliases` and `native_inc` hooks of `impl_binary_stage_prover`, `stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::output_aliases` with its macro `append_member_aliases`, and the CUDA copies listed in the deletion inventory. On the verifier it replaces the read sequences of `proof/router_cycle/stream.rs::{CycleInputs::read, read_native, CycleOutputs::read_ports, read_straddle}` and the hand-built `EventId`s. The Inc rule has two conditions today, `router_cycle.rs::sends_inc` on the prover and `ports/values.rs::PortLinks::inc_owner` on the verifier; it becomes one method of `CyclesShape`: native Inc if the native batch sends it, otherwise the first linked Inc is sent and later copies alias it.

#### The verifier driver

**Decision: one generic batch engine in a new `stages/batch.rs`, called by a per-batch `verify` that `batch_geometry` generates, with the clear verifier as its `ClearDomain` instantiation.**

```rust
// generated per batch by proof.rs::batch_geometry
pub fn verify<'a, S: Source<'a>, T: FieldTranscript<F128>, D: StageDomain, H: Hosted<D>>(
    &self, hosted: &H, plan: &BatchPlan, inputs: &Self::Inputs<D::Value>,
    channel: &mut ProofChannel<'_, T>, domain: &mut D,
) -> Result<Verified<Self::Cells<D::Value>, H::Cells<D::Value>>, BinaryJoltVerifierError>
```

It runs, in order: input runs (read, alias or absorb); native input claims through the symbolic input expressions (`domain.rs::input`, from the unmerged M2-7a branch, without its per-lookup scan of the canonical order) and hosted `input`; coefficient draws in member order; rounds through `Channel::reduce_rounds_in`, or `reduce_prefix_in` when the declaration has a prefix exit; output runs; alias validation and opening points (public, `F128`); one weighted terminal sum through `domain.rs::Sum`; deferral; output binding. `Verified` carries the cell-generic claims of each member at `D::Value` (the member's own `OutputClaims<C>` struct, such as `claims/val_evaluation.rs::RamValEvaluationOutputClaims<C>`), points as `F128`, and an optional deferred residual. The generated batch aggregates (`MemoryValueBatchOutputClaims<F>`) cannot hold a non-field value because they project through `ConcreteSumcheck<F: JoltField>`, so the hand-off uses member structs; `map_cells` is turned on in their `#[claims(..)]` attributes where a later public computation maps them. Each stage's `verify_stream` keeps its role as the stage's entry and becomes generic in `D`; the clear verifier calls it with `ClearDomain`. One mutable domain is passed through all stages in turn, as S2's "One verifier and three domains" requires; M2-7a's `(slots, stages)` pair does not land.

#### The prover driver

**Decision: `impl_binary_stage_prover` stays and takes the batch's hosted struct and plan.** It builds `StreamRecorder::new(output, &plan, sends)` (the only constructor), passes the full canonical claim vector, aliases included, and lets the recorder walk the runs. `HostedRecorder` keeps its job of adding each hosted member's weighted round message and forming the exit vector, and iterates the typed struct through the field-list callback instead of `Vec<Box<dyn HostedProver>>` queues. `state/hosted.rs::host_queues` and its `HostMembers`, `TakeHosted`, `RestoreHosted`, `PublishHosted` and `TakeHostedOutcomes` give way to one typed struct per host in the proof state, filled by the producers and checked against the shape. Each stage's `prove_stream` becomes generic in its sink `E: Sends<F128>`; the delegating `_with` wrappers go.

**CUDA.** The CUDA backend does not use `impl_binary_stage_prover`. It implements `crates/binary-jolt-prover/src/prover/backend.rs::ProvingBackend` with its own stage drivers, and writes proof bytes and transcript itself: it extracts a schedule by dry-running a batch head (`crates/binary-jolt-transcript/src/schedule/extract.rs::extract`), runs the schedule on the device sponge, and replays it on the host with `schedule/execute.rs::replay_filtered`, whose `send` predicate chooses the written fields. It restates layouts in `backend/router/cycles/prove.rs`, `backend/memory/value.rs`, `backend/memory/read.rs`, `backend/reduce.rs`, `backend/outer/hosted.rs` and `backend/router/schedule.rs::hosted_schedule`. Decision: `replay_filtered` takes the batch's `BatchPlan` and derives its `send` predicate from the runs, and each CUDA adapter builds its recorder and hosted schedule from the plan and the typed struct. Each slice converts the CUDA adapter of its batches in the same pull request, so no layout copy survives a slice. Transforming sent fields before the device sponge absorbs them is a ZK change (list item Z8).

#### Paths outside the driver

**Decision: six paths keep their own code. Each uses `SendPlan` for its events and the domain for its reads when it is converted; none restates a batch.**

| Path | Why outside | How it meets the contract |
|---|---|---|
| Slot prefix exit | Not outside: the driver handles it as a declared mode of `router.slots`, through the existing `Channel::reduce_prefix_in` and `HostedRecorder` exit vector, both already under the send contract. | The `Exit` run is in the plan. |
| Growth deferral | Not outside: resolved below. | |
| Shared tick (BitZ exponent with Keccak GKR rounds on the same draws, `crates/binary-jolt-verifier/src/chains.rs::Chains::ticks`) | Not a core batch; its recorder (`crates/binary-jolt-prover/src/bitz/exponent/wire.rs::TickRecorder`) and reader (`bitz/exponent/gkr.rs`) are outside the send contract today. | ZK pull request Z4 gives it a `SendPlan` from `Chains::ticks` and transforms the joint vector in `TickRecorder` before the inner bind. |
| BitZ prime-field checks | Prime-field residues are outside the binary pad census (S2, "Send inventory"); its `F128` splits and the auxiliary partials are sends. | The auxiliary partials are already a hosted member of `spartan.outer`. Z4 converts the rest. |
| Keccak GKR | Own transcript framing (`crates/binary-jolt-keccak-gkr/src/transcript.rs`) and S7's preserved wrapper frames. | Z5. |
| WHIR opening | S3 hides opening data by its own mechanism. | Z6. |

`open.columns`, the advice reduction, the snapshot columns and the Keccak link stream (`stages/link/keccak/{stream,framework}.rs`) are stage sends next to the batches that read the wire by hand; slice 6 puts them on `SendPlan` and the domain, so that the clear twin `Channel::reduce_rounds` goes with its last caller.

**Growth deferral, resolved: deferral moves into the engine, and the residual travels as a domain `Sum`.** Today `HostedRounds::check_terminal` (clear only) lets at most one member defer and returns its residual as the running claim minus the other members' weighted terms, with no division (`HostedEndpoint::residual`); `reduce.cycles` passes it in `stages/reduce/cycles/family/hosted.rs::Closure::Columns`, and `stages/reduce/cycles/columns.rs::verify_stream` folds it into the `open.columns` input through `ColumnMix::draw`, which adds challenge-weighted columns to it and binds nothing of it. The domain path (`HostedRounds::check_in`) has no deferral. In the engine, the deferring member contributes no terminal, and the residual is the running claim minus the `Sum` of the other terms, kept as a `Sum<D::Value>` with its pending products; `Closure::Columns` and `ColumnMix` carry `D::Value`, and `open.columns` checks the residual inside its own terminal sum. In the clear domain this is the same subtraction as today, so bytes do not change. It matches S2's growth-sheet row: the new input is `Skip`, computed from the residual.

#### Public items

Downstream users build on these items. The top-level entry points (`verify(VerifyRequest)`, `prove`, `ProverPreprocessing`, `VerifierPreprocessing`, `Statement`, `FORMAT_EPOCH`) do not change.

| Crate and item | Change |
|---|---|
| `binary-jolt-transcript`: `event::{EventId, Sends, ClearSends, Checked, Action, Message, Encoding, EventError}` | unchanged |
| `binary-jolt-transcript`: `event::{Run, SendPlan}` | new: the event list of a batch, nameable by ZK crates |
| `binary-jolt-verifier`: `<batch>_members!` callbacks and the `*BatchSumchecks` structs | unchanged |
| `binary-jolt-verifier`: `stages::hosted::HostedMember` | now generic in the domain; output-binding methods removed |
| `binary-jolt-verifier`: `stages::hosted::{OuterHosted, SlotsHosted, CyclesHosted, BytecodeHosted, ReductionHosted, NoHosted}` and `<host>_fields!` | new: the hosted declaration |
| `binary-jolt-verifier`: `stages::plan::{BatchPlan, Cell}`, per-batch `plan` and `verify` | new |
| `binary-jolt-verifier`: `stages::hosted::{in_member_order, HostedEndpoint}`, `HostedRounds::check_terminal`, the free functions `reduce`, `reduce_stream`, `append_outputs` | removed; the engine in `stages::batch` replaces them |
| `binary-jolt-verifier`: `stages::hosted::{HostSchedule, PrefixExit, boolean_rounds}`, `hosting::Hosting` | kept; `Hosting` holds the shapes |
| `binary-jolt-verifier`: `domain::{StageDomain, Bound, Sum}` | kept; `input`, `expected` and `terminal` added from M2-7a |
| `binary-jolt-verifier`: `verifier::outer::verify_outer_in`, `bitz::bridge::slots::stream::verify_stream_in` | renamed to the stage's single generic entry; the clear `_stream` twins removed |
| `binary-jolt-prover`: `recorder::{ClaimLayout, ClaimBinding}` | removed |
| `binary-jolt-prover`: `recorder::StreamRecorder` | one constructor `new(output, &BatchPlan, sends)`; layout builders removed |
| `binary-jolt-prover`: `stages::hosted::{HostedProver, HostedRecorder}` | kept; `HostedProver` loses `absorbs_input` and `append_output_claims` (plan) |
| `binary-jolt-prover`: `prover::backend::ProvingBackend` | unchanged method set; stage methods lose `ClaimLayout` arguments where they had them |

### Alternatives Considered

- **Continue converting stage by stage.** Six to eight more slices would each re-spell sends, hosts and hand-off twice, and each first review so far found that drift (estimate from the M2 slices: 5,000 to 9,000 changed lines). It also leaves an `F128` path beside each domain path. It loses on the owner's goal and on cost.
- **A new protocol crate.** Adds no dependency edge and moves 317 cited items and the whole-file citations (see [Where the declaration lives](#where-the-declaration-lives)).
- **A new proc macro** (a Binary Jolt derive for hosted groups or plans). A local `macro_rules!` callback is enough for a field list, and the native part already comes from upstream's derive. A second proc macro duplicates parsing that upstream owns; the upstream extension (P3) is the right home.
- **Adopting upstream's `verify_zk`.** At the pinned revision the generated ZK verifier returns `ProtocolAxisUnimplemented` in characteristic 2, and it lowers to BlindFold over curve commitments, not to pads over `F_2^128`. Upstream's stage code also chooses between the clear and ZK paths by hand in each stage, which is the per-stage work this spec removes.
- **One generic hosted struct over a side type with generic associated types.** It would let one struct name prover and verifier member types, but the prover would have to implement verifier traits for its own types through extra marker traits to satisfy the orphan rule. The field-list callback gives the same single order with ordinary types.
- **Keeping `dyn HostedMember<V>`.** Generic in the value, but a `dyn` call per member term on the clear path, and it keeps counting re-splits. Rejected for static dispatch.
- **Maximal runs without declared steps** (today's `Sender::claims` grouping alone). It would merge the port vectors into the native output event, against S7's one-step rule.
- **One transcript message per output vector** (upstream's `append_output_claims`). Changes transcript bytes.

### Open points

1. **Exact encoding of the hosted struct** (field-list callback versus a single type parameter with an enum). The pilot decides on line count and compile time; both give one field order.
2. **Hosting widths.** Deriving `Hosting`'s cycle list from `CyclesShape` adds the port links and the joined gather, which are missing today. They have degree 2 like straddles, so widths should not change; slice 1's golden run confirms it.
3. **ZK spec citations.** S2 cites `stages/router/cycles.rs::cycle_layout`, `proof/router_cycle/stream.rs::CycleOutputs::read_ports` and `stages/hosted.rs::in_member_order`, which slices 1 and 5 delete. The ZK specs re-point them when next edited.
4. **Lean citations that need more than text.** None found: every citation of an item this spec deletes is in a Lean comment or docstring (`check_citations.py` scans comments and docstrings), and no deleted file is listed in `lean_names.rs`. A slice that finds a citation inside generated Lean or a proof stops and reports it by name.

## Documentation

- `docs/book/src/05-layout.md`, "Batching and hosting": state that each core batch has a fixed list of hosted groups whose presence the public configuration decides, and add the groups to the stage table's "Hosts" column.
- `docs/book/src/implementation/prover.md`, "Layers": one paragraph on the declaration, the send plan and the two interpreters; its "In the code" paragraph names `stages::batch`, `stages::plan` and `event::SendPlan`.
- `docs/book/src/implementation/crates.md`, "Layering rules": the verifier crate is the protocol definition; the plan type lives in the transcript crate.
- `docs/book/src/decisions.md`: the rationale of [Alternatives Considered](#alternatives-considered).

This spec is folded into those chapters by the last slice and then deleted with its index row.

## Execution

### Slices

Each slice is one pull request that merges on its own: golden bytes equal, the timing bounds met, Lean citations and census anchors updated, CUDA adapters of its batches converted, and everything it replaces deleted in the same pull request. Line budgets are estimates of production lines (tests separate) and are a ceiling to justify, not a target.

| Slice | Content | Prod. lines added / removed (estimate) | Done when |
|---|---|---|---|
| 1. Engine, plan and `router.cycles` | `event.rs::{Run, SendPlan}`; `stages/plan.rs`; `stages/batch.rs`; `batch_geometry` emits `plan` and `verify`; `domain.rs::{input, expected, terminal}` from M2-7a; `hosted_batch!` and `CyclesHosted`; `StreamRecorder::new` from a plan (other batches build a plan from today's layout calls through a temporary private adapter in `recorder.rs`, deleted by slice 5); `router.cycles` on all of it, CPU and CUDA; `plan_agreement` for `router.cycles` | +1,100 / −1,000 | `router.cycles` has no hand read, layout or alias code; M2-7a R1 closed; the agreement test passes for every listed configuration |
| 2. `memory.read`, `memory.image`, `memory.value` | plans with port steps; ports enter the recorder; `memory.image` on `batch_geometry`; CUDA read and value adapters | +250 / −650 | M2-7a R2 and M2-2b F1 closed; ports are events; no index arithmetic in memory stages |
| 3. `memory.bytecode` | `BytecodeHosted`; committed-column step | +150 / −450 | `verifier/memory.rs::BytecodeHosts` and its re-split gone |
| 4. `spartan.outer` and `router.slots` | `OuterHosted`, `SlotsHosted` with prefix mode; the offset tests take their tape from plans | +300 / −900 | no index split in `verifier/outer.rs`; `verifier/lanes.rs::Pending::split` gone |
| 5. `reduce.cycles`, deferral, cleanup | `ReductionHosted`; deferral in the engine; `Closure::Columns` and `ColumnMix` carry domain values; the old engine, `ClaimLayout`, the temporary adapter and `host_queues` deleted | +250 / −1,400 | the deletion inventory is empty except slice 6's rows |
| 6. Sends next to the batches | `open.columns`, advice reduction, snapshot columns and Keccak link stream on `SendPlan` and the domain; book update; spec deleted | +250 / −400 | `Channel::reduce_rounds` (clear twin) gone; spec folded into the book |
| **Total** | | **+2,300 / −4,800, net about −2,500** | |

Slice 1 lands first because the engine and plan are what every later slice uses; to land it early, its first review should cover the engine and one batch, and nothing else.

**Per-slice checks** (each pull request records them): the golden table and `proof_golden`, `tamper`, the PR suites, the verifier library tests, `plan_agreement`, `mock-cuda` and one CUDA-host golden run, workspace Clippy, the guest check and trap baseline (`crates/binary-jolt-trace/tests/gf128/inventory-runtime.py --write-baseline` after a guest build where monomorphised names change), `sites_test.py`, `check_citations.py --require-lines`, `check_zk_dependency_direction.py`, and the paired timing on the four workloads. Test lines added stay below production lines added.

**Census anchors.** `crates/binary-jolt-keccak/rv-census/ledger-sites.py::STREAM_BOUNDARIES` matches unique source-line prefixes in stage order and is edited by hand. Slice 1 updates `fn cycle_batch<` if its first line changes; slice 2 updates `let value = memory_value::verify::verify_stream(` and the image anchor; slice 4 updates `fn split<`, `pub(crate) fn port_prefix<` and `pub fn verify_outer_stream<`.

**Fiat-Shamir inventory.** `crates/binary-jolt-transcript/tests/fs_obligations.rs` scans only the transcript crate's dependency closure and keys sites by context, not line. `Run` and `SendPlan` add no absorb or challenge, so the inventory does not change; any slice that adds one blesses it with `JOLT_FS_BLESS=1`.

**Lean citations.** A citation names `path.rs::Item` and resolves by item name in that file; `--require-lines` only rejects whole-file citations that `whole_files.list` does not allow. A signature change with the same name and file passes; a move to another file, a rename or a deletion fails. Each slice therefore edits, in the same pull request, the text of every citation of an item it deletes, pointing it at the item that now does that step, and rewrites the surrounding comment where it described the deleted mechanism; `check_citations.py --require-lines` confirms each new citation resolves, and the PR ratchet confirms no new failure. No proof changes. Occurrences to edit, counted in `BinaryJoltQed/` and `crates/binary-jolt-lean-gen/` (estimate of files in parentheses):

| Slice | Deleted cited items | Occurrences |
|---|---|---|
| 1 | `proof/router_cycle/stream.rs` items (4) | 33 (18 files) |
| 3 | `verifier/memory.rs::BytecodeHosts::members` | 3 (3) |
| 4 | `verifier/lanes.rs::Pending`, `Pending::{split, claim, check_gathers}` | 27 (18) |
| 5 | `stages/hosted.rs::{HostedMember (text only), reduce, reduce_stream, begin, append_outputs, in_member_order, HostedEndpoint}`, `HostedRounds::check_terminal` | about 150 (about 50) |

Stage entries keep their names, signatures aside, and their citations stay: `verifier/lanes.rs::RouterSession::{read_cycles, cycle_batch}` (166 occurrences), `verifier/memory/stream.rs::verify` (98), `verifier/outer.rs` items (84), `hosting.rs::Hosting` (53), `stages/hosted.rs::HostSchedule` (13) and `PrefixExit` (6). In all, the files this refactor touches hold 317 cited items; about 102 sit in driver code rather than relations, and the table above lists the ones that go.

### Deletion inventory

Every item below is gone when its slice merges. "Branch" items never land.

| Item | Slice |
|---|---|
| `crates/binary-jolt-prover/src/stages/router/cycles.rs::cycle_layout`, `PreparedRouterCycles::layout`, `prove_with_ports_stream_with` and `prove_host_stream_with` delegations | 1 |
| `crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::{CycleInputs::read, read_native, CycleOutputs::read_ports, read_straddle}`; the hand read and bind sequence in `verifier/lanes.rs::RouterSession::cycle_batch` | 1 |
| `stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::output_aliases`, macro `append_member_aliases`; the `output_aliases` and `native_inc` arms of `impl_binary_stage_prover` | 1 |
| `router_cycle.rs::sends_inc` and `ports/values.rs::PortLinks::inc_owner` as separate rules (one shape method remains) | 1 |
| CUDA `backend/router/cycles/prove.rs` alias range and `backend/router/cycles.rs` layout argument | 1 |
| Test `stages/router/cycles.rs::cycle_stream_sends_link_cells_once` (pins `cycle_layout`) | 1 |
| Branch `zk/m2-7b-router-cycles`: `stages/router/cycles/cells.rs` and the WIP `lanes.rs` conversion; its `counts.rs` rewrite | never lands (slice 1 replaces it) |
| `stages/memory/value.rs` `after_ram_ra` range and `port_wa` loop; `stages/memory/read.rs` port loops; `stages/memory/image.rs` `send_inputs(0..1)`; the hand-written `impl MemoryImageBatchSumchecks<F128>` | 2 |
| The hand reads and binds in `stages/memory/{read,image,value}/verify.rs`; CUDA `backend/memory/{read,value}.rs` layout and port copies | 2 |
| Branch `zk/m2-7a-memory-verifiers`: `verify_stream_in`, `verify_stream_with`, `native_inputs`, `receive_cells`, `native_terms`, `hosted.rs::reduce_sent`, `HostedRounds::check_with`, the `(slots, stages)` domain pair, `replay_bytes_with`, test `memory_work_depends_only_on_shape`. Lands only as `domain.rs::{input, expected, terminal}`, `StageDomain::{cell, input_cell}` and `ImageInitEval::{expected_in, leaves}`, taken into slice 1 and 2 with review fixes R3 and R4 | 1, 2 |
| Branch `zk/m2-2b-memory-sends`: `recorder.rs::send_outputs`, the port labels, the memory `prove_stream_with` delegations and `zbc_tape` memory rows. Its advice and snapshot sends, `Encoding::Vector` and the `&mut S` forwarding of `Sends` are re-done on `SendPlan` in slice 6 if still needed | 2, 6 |
| `verifier/memory.rs::BytecodeHosts` with `members` and `split`; `stages/memory/bytecode.rs` `skip_outputs` range; `stages/memory/bytecode/verify.rs::{AddressInputs::reduce_in, Reduced::finish_in}` and their clear twins | 3 |
| `stages/reduce/ports/check.rs::PortCheck`'s `HostedMember` implementation (used only by prover tests) and the test code that needs it | 3 |
| `verifier/lanes.rs::Pending` with `split`, `claim`, `check_gathers`; the index split in `verifier/outer.rs::verify_outer_in`; the hand `receive` in `bitz/bridge/slots/stream.rs::verify_inputs`; `stages/router/slots/lane.rs::{input_in, output_in}`; `stages/hosted/gf.rs::ProductCheck` (test only); the clear `verify_outer_stream` and slot `verify_stream` twins | 4 |
| CUDA `backend/outer/hosted.rs` layout code and `backend/router/schedule.rs::hosted_schedule`'s hand member order | 4 |
| Tests `prover/tests/sends.rs::zbc_tape` (the four offset tests stay, on plan tapes), `verifier/outer.rs::outer_work_depends_only_on_shape` (subsumed by `plan_agreement`), `verifier/lanes.rs::missing_cycle_gather_claim_fails_closed` (the shape makes a missing gather unconstructible; the check moves to the shape's constructor) | 4 |
| `stages/hosted.rs`: `reduce`, `reduce_stream`, `reduce_derived`, `begin`, `begin_in`, `append_outputs`, `in_member_order`, `member_refs`, `derived_native_inputs`, `HostedEndpoint`, `HostedRounds` with `check_terminal` and `check_in`, the `F128` `HostedMember` methods; `proof.rs::batch_geometry`'s `verify_hosted*`, `native_claims` and `check_outputs` | 5 |
| `crates/binary-jolt-verifier/tests/support/hosted.rs` (`verify_standalone`, `standalone_prelude`) and the `stages/hosted.rs` tests of the old engine (`invalid_native_window_leaves_channel_unchanged`, `standalone_prelude_checks_member_rounds`, `standalone_rejects_bad_schedules_before_absorbing_claims`, `a_member_over_zero_variables_has_no_rounds`); the two tests named under Testing move | 5 |
| `crates/binary-jolt-prover/src/recorder.rs::{ClaimLayout, ClaimBinding, runs}`, the `StreamRecorder` layout builders, `with_sends`, the temporary adapter of slice 1; `ClaimRecorder::with_layout` | 5 |
| `crates/binary-jolt-prover/src/state/hosted.rs::{host_queues, HostMembers, TakeHosted, RestoreHosted, PublishHosted, TakeHostedOutcomes, MemberGroup, TakeStraddleFields}`; `HostedProver::{absorbs_input, append_output_claims}`; `HostedRecorder`'s input binding code; CUDA `backend/reduce.rs` layout copy | 5 |
| `stages/reduce/cycles/columns.rs::verify_stream`'s `F128` residual argument (domain value); `sumcheck/stream.rs::Channel::{reduce_rounds, reduce_prefix}` clear twins; the hand reads of `advice/reduction.rs`, `continuation.rs` snapshot columns and `stages/link/keccak/{stream,framework}.rs` | 5, 6 |
| This spec and its `specs/INDEX.md` row | 6 |

What stays from the hand work on the integration branch: the send contract (`event.rs`), `StageDomain` and `ClearDomain` use, the round reader (`Channel::{reduce_rounds_in, reduce_window, reduce_prefix_in}`) and its `receive` calls, `HostedRecorder`'s round combination and exit vector, the domain terminals of the outer members (`bitz/sparse.rs`, `bitz/auxiliary/reduce.rs`, `stages/hosted/gf.rs::terminal`), which become `HostedMember` implementations, and `public/bytecode.rs::BytecodeWeights::fold_columns_in` (public weights).

### Upstream

**Adopt as is:** `SymbolicSumcheck` and `ConcreteSumcheck` ([relations.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier/src/stages/relations.rs#L122-L130)); the claim derives with one generic cell and `MapCells` ([claims.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-protocol-traits/src/claims.rs#L112-L125)); `#[derive(SumcheckBatch)]` with its member callback; `BatchPrelude` with zero extension and `member_output_scales` ([batch.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/batch.rs#L242-L260)); `RoundEncoding::ScheduledWidth`; `grind_round`; `ClaimDomain` and `ClearDomain` ([claim_domain.rs](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-transcript/src/claim_domain.rs#L25-L94)); the structure of `impl_stage_prover`.

**Proposals for `extension-points`**, after slice 5 has run on all eight batches:

| # | Proposal | Upstream item it changes |
|---|---|---|
| P1 | A domain-generic generated driver: `verify_with<D: ClaimDomain<F>>` returning domain values, beside `verify_clear_with`; and a private-read operation on `ClaimDomain` that turns a received field into a handle (M2-1 found none) | [`verify_clear_with`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L780-L800), [`expected_final_claim`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1171-L1190), [`ClaimDomain`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-transcript/src/claim_domain.rs#L25-L94) |
| P2 | Extra members in the fold: a hook by which a batch adds members with windows, degrees, an input and a terminal but no `ConcreteSumcheck`, including one deferring member | [`begin_batch`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L659-L700) and `expected_final_claim` |
| P3 | Hosted groups in the derive: `Vec<Instance>` members and a `#[hosted]` field kind, exported through the member callback | [`plan_field`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1665-L1712) |
| P4 | An emitted send plan per batch (actions from aliases, declared steps), and a per-field option for output binding | [`append_output_claims`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1358-L1370), [`SumcheckRecorder`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/recorder.rs#L55-L70) |
| P5 | `impl_stage_prover` taking a recorder built from that plan | [`impl_stage_prover`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-prover/src/driver.rs#L682-L700) |
| P6 | A masked batch lowering valid under zero extension (ZK plan item G17) | [`lower_factored`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/lowering.rs#L628-L640) |

P1 also gives upstream one driver for its masking front end, whose `lower_factored` has no caller outside `jolt-zk` at the pinned revision.

### What remains for zero knowledge

Once slice 6 has landed, zero knowledge is a set of small pull requests that implement traits and add events; none touches a stage. Each deletes what it supersedes.

| PR | Content | Deletes |
|---|---|---|
| Z1 | Counting and recording domains (`binary-jolt-zk-verifier`) and the padding sink (`binary-jolt-zk-prover`) over the existing `StageDomain` and `Sends` | the test-only `Unpad` domain and offset sink in `prover/tests/sends.rs` |
| Z2 | Pad layout and session tape from the concatenated `SendPlan`s (`binary-jolt-zk-common`) | |
| Z3 | Intermediate products and the binary residual zero-check (S2) | |
| Z4 | BitZ exponent, shared tick and prime-field events on `SendPlan` (S5) | `TickRecorder`'s direct bind |
| Z5 | Keccak GKR wrapper events (S2, S7) | |
| Z6 | Hiding WHIR opening (S3) | |
| Z7 | Hidden shape: its new host rounds and exits as hosted groups in the existing structs (S4) | |
| Z8 | CUDA: transform sent fields before the device sponge absorbs them | |
| Z9 | ZK formats and admission (S7); continuations (S6) | |

## References

- Design study: `bj-zk-investigation/docs/reports/m2/stage-driver-design.md` (verified and corrected here).
- Reviews showing the defect class: M2-2a send contract and its review, M2-2b memory sends review (F1), M2-7a memory verifiers review (R1 to R6), M2 wave 2 final review.
- ZK specs: `zk-overview.md`, `zk-pads-and-residual.md` ("Send inventory", "Order of events", "One verifier and three domains"), `zk-formats.md` ("Events, randomness and grinding").
- Timing baseline: M2-0 A/A report (tolerances 1.015 and 1.02); inlining regression: M2-2a fix round 2.
- Earlier specs relied on: `binary-protocol-family-seams.md` (its five seams are upstream at the pinned revision), `prover-stage-drivers.md` (the prover expands from the verifier's member list), `self-contained-sumcheck-relations.md` (motivation: order and count drift between two copies), `sumcheck-instance-data-model.md` (cell-generic claim structs as the hand-off).
- Upstream Jolt at [`853ab6046d25`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-verifier-derive/src/lib.rs#L1-L40), branch `extension-points`, as pinned in `Cargo.lock`.
