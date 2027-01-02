# Spec: Zero knowledge as a mode of each component

| Field | Value |
|---|---|
| Author(s) | An engineering reviewer (draft for the project owner) |
| Created | 2026-12-31 |
| Status | proposed |
| PR | [#317](https://github.com/a16z/binary-jolt/pull/317) |

## Summary

Today, Binary Jolt's zero-knowledge (ZK) code looks like an add-on. Four ZK crates sit above the clear crates and drive them through hooks that exist only so the ZK crates can reach in:
- on the verifier side, the `shape-replay` feature and the `replay_*_in` wrappers;
- on the prover side, `prove_with_front`, `SinkBackend`, `BitsCommitmentDriver` and the `IntegerMask::batch` hook.

Four more pieces add to that impression:
- The hiding WHIR commitment has its own commit, open and verify code beside the clear code.
- 23 calls of the two `is_zero_knowledge()` methods (on `CheckedInputs` and `RegistrationDescriptor`) choose stage behaviour and key handling at run time.
- The carry of each ZK schedule row has two owners: the generated schedule table and the hand formulas that re-derive it.
- Two kind-8 choices for each family are predicates outside the family catalogue `crates/binary-jolt-arith/src/family/catalogue.rs::FamilySpec`: whether the records host checks a class (`crates/binary-jolt-verifier/src/stages/memory/records.rs::hosted`), and whether the prover refuses a partly filled class (the `filled` predicate of `crates/binary-jolt-zk-prover/src/body.rs::prove_changed`). Each matches only the families it names, so a new family that skips them still compiles, and kind 8 then neither hosts nor refuses its classes.

This spec adopts the structure of the Whiteout branches of Akita and Jolt. A crate that owns a step owns both its clear and its hidden mode. The ZK crates keep only the sub-protocols that exist only under ZK, and they call the clear crates through ordinary public API. **No step changes a byte.** Every step is a structural move that keeps all clear and kind-8 proofs, keys, transcripts and generated tables byte for byte.

## Intent

### Goal

Make ZK a typed mode of the existing components. The test is a fresh single-commit port: a reader of that port should conclude that ZK was designed in from the start.

The code follows one placement rule:

1. **A hidden mode of a clear step lives in the crate that owns the step, beside the clear mode.** This covers:
   - the stage replay over padded values, with the stage types it records;
   - the padded stage prover;
   - the prime-field residual of BitZ, which stays inline in the BitZ PIOP of the verifier and the prover, because the verifier uses its result in the logical bit query that follows the integer value;
   - backend 3 and the hiding mode of the WHIR commitment;
   - the public or hidden fields of the execution shape;
   - the stages that only a hidden shape needs: halt-stall, lookup, records, cut and prefix. They are stages of the same stage graph, so the stage graph includes them when the shape asks for them.
2. **A sub-protocol with no clear counterpart lives in a ZK crate**, one module per sub-protocol, under the same module name in common, verifier and prover: the binary-field residual zero-check, the joint opening with its bit-packing bridge, the seed and its pad streams, and the kind-8 frame and run binding.
3. **A ZK crate calls a clear crate only through that crate's ordinary public API.** No clear crate has an item, a feature or a type parameter that only a ZK crate uses.

The rule introduces or changes these abstractions:

- **`Shape`**, in `binary-jolt-verifier`'s statement, has two parts.
  - The **row policy** is what admission fixes from the row: configuration, program mode, backend, the record domains with their size masks, bounds and `allow_absent`, and which execution fields are hidden. It does not fix the reservations, because the proof declares the actual capacities. At `t = 16` one Zicclsm row and statement admit both an empty front and a front with a crossing load and store, and only the second runs the records host.
  - The **checked values** come from the statement and the header. The verifier checks `log_T`, `log_K_ram` and the declared reservations against the policy before it chooses a stage or indexes the pad layout cache. It derives the role from the statement (`Single` without a continuation, otherwise the continuation's role). The values have explicit variants:
    - `Halt::Padded { final_pc }` for every clear role, since every clear header carries `final_pc` (a First chunk cut before `2^log_T` carries the pad PC there); `Halt::Hidden` for kind 8, whose stall and lookup stages prove the halt;
    - the cut is the optional cut of `Continuation`: a chunk with `t_c < 2^log_T` passes `final_pc`, `t_c` and `pc_out` to the bytecode read's `with_cut`, a Last chunk has none, and `crates/binary-jolt-verifier/src/continuation.rs::Continuation` keeps its final-state check 6;
    - per declared class, `Activity::Counted(live)` when the clear entry carries a live count, `Activity::Committed` for a clear Keccak class, whose activity is in the committed operation bits and whose entry has no count, and `Activity::Hidden` for a kind-8 class;
    - `Advice::Public(length)` for a clear advised header, which keeps its advice length, checked as `0 < length ≤ capacity` and used for geometry, as today; `Advice::Hidden` for kind 8, whose header carries only a copy of the advice capacity, which the verifier checks against the statement's memory layout.

  The header reader reads exactly the fields that the policy's variants name, so it never reads an absent field. `Shape` replaces all 23 `is_zero_knowledge()` calls, including the key selection that runs before execution.
- **The masked stage domains** (`Counting`, `Recording` and the prime-field recording) move into `binary-jolt-verifier`, next to `ClearDomain` and `PrimeDomain`, with the stage types they use: the events, obligation IDs, pad indices and pad layout, and the affine and product rows they record. Residual sizing stays in `binary-jolt-zk-common`, so the recording domain returns rows and the residual sizes them. One public function runs the stages over any `StageDomain`, and the clear `verify` calls it with `ClearDomain`. Over `Counting` it returns an unfinished result that cannot become an acceptance, because the shape transcript accepts every grind. Counting runs on a synthetic commitment (zero root, zero answers, zero nonce) and takes the row policy and the declared reservations, not a proof header, so the prover can count before it writes one. On that commitment the binding code checks only lengths and the schedule; the session, root and grinding checks run only in the recording pass, on proof bytes. The clear result keeps the opening obligations that `Stages::into_parts` drops today.
- **The stage pad layout** is computed once by counting and cached in `VerifierPreprocessing`. The cache key is the full [S2](zk-pads-and-residual.md#public-layout-and-private-coordinates) key: configuration, program mode, role, `log_T`, `log_K_ram`, the checked declared reservations, advice capacity, BitZ geometry, and the protocol and encoding versions. For example, one descriptor admits `t = 1` and `t = 2` with identical hidden fields and no reservations, and the second stall stage takes one more round. The cache is bounded, and the entry checks the proof length against the row's ceiling before it counts. The prover and the verifier read the same layout.
- **The stage recorder** is the prover's mode. A clear recorder writes each send. A padded recorder adds the next pad to each private send, as Jolt's `ModeRecorder` does. The caller supplies only the pad stream, and the prover entry selects its internal recorder from the shape. The entry takes no driver or sink type parameter. Under `test-utils` the prover keeps a recorder capture that reports each send's value before and after padding with the prover sponge, and that lets a test change a send before the prover binds it.
- **Scheme identity.** The verifier's `WhirBits` serves backends 1 and 3, and the verifier selects the backend from the admitted row before it decodes a key. Backend 3 keeps its 35-byte static slot (convention, marker, set and root) with its convention rule, the `W(128)` static binding at the private trace's width, and its separate wire accounting, in which the entry adds the private trace's bytes and the scheme bound is zero. Backend 1 keeps its bytes and the first error it returns for each malformed input. The release policy still rejects backend 3.
- **Kind-8 fields of the family catalogue.** Each `FamilySpec` entry states two kind-8 facts as required fields: where kind 8 reads the activity of the family's classes (nowhere, the records host, or a range of the family's own, as [PR 338](https://github.com/a16z/binary-jolt/pull/338) specifies for M), and whether kind 8 accepts dead ranks in its classes. The records host's membership test and the prover's refusal read these fields. The rest of a family's kind-8 code stays out of `FamilySpec`: its pointer cells, its cycle-to-class decoding, its neutral records, its hidden sends and their wire allowances. Most of it uses the verifier's placement types, which `binary-jolt-arith` cannot see, and all of it differs in shape from family to family.
- **`HidingMode::{Clear, Hiding}`** selects the mode of the one WHIR commit and open in `binary-jolt-pcs` and of the one verify path in the verifier's `whir` module.
- **The ZK crates by sub-protocol:**

| Module | `binary-jolt-zk-common` | `binary-jolt-zk-verifier` | `binary-jolt-zk-prover` |
|---|---|---|---|
| `residual` | Equation template format, residual sizing, and the transcript operations that both sides run (`bind`, `conclude`, `cover`) | Verifies the binary-field residual zero-check | Proves it |
| `joint` | Packing layout, the coordinates of private cells, and the one implementation of the joint finalizer and packing operations that both sides call (today `opening::submit`, `Joint::pack`, `Packing::bind` and `Packed::claim` in `binary-jolt-zk-verifier`) | Checks the packing bridge, then calls WHIR verify in hiding mode | Computes the bridge messages, then calls the hiding open |
| `seed` | Seed interface codes | (none) | Seed, labelled streams and pad sampling; `Tag(x)` stays in the verifier's transcript module |
| `entry` | Frame and run-binding layout, front construction and header binding (today `Front::new`, `write_header`, `execution_digest` and `session` in `binary-jolt-zk-verifier`), one copy each | Kind-8 verification: header, sessions, stage replay, residual, joint opening | Kind-8 proving |

### Crates and dependencies

| Crate | Owns | Project dependencies |
|---|---|---|
| `binary-jolt-verifier` | Both stage modes and their stage types, `Shape`, the pad layout cache, the hidden-shape stages, the BitZ prime residual, scheme identity for backends 1 and 3, WHIR verify in both modes, admission of every row | Its current dependencies, plus `jolt-zk` without prover features |
| `binary-jolt-pcs` | WHIR commit and open in both modes | Unchanged |
| `binary-jolt-arith` | The family catalogue, with each family's two kind-8 fields | Unchanged |
| `binary-jolt-prover` | The stage prover with both recorders, the hidden-shape batches, the BitZ prime residual | Unchanged |
| `binary-jolt-zk-common` | The table above | `binary-jolt-verifier`, `binary-jolt-arith` (for the entry code's reservation types), `binary-jolt-transcript`, `jolt-field`, `jolt-zk` |
| `binary-jolt-zk-verifier` | The table above | `binary-jolt-zk-common`, `binary-jolt-verifier`, `binary-jolt-arith`, `binary-jolt-integer` |
| `binary-jolt-zk-prover` | The table above | `binary-jolt-zk-common`, `binary-jolt-prover`, `binary-jolt-pcs`, `binary-jolt-verifier`, `binary-jolt-arith`, `binary-jolt-integer`, `jolt-field` |
| `binary-jolt-zk-tests` | The cross-mode integration tests, unchanged | Dev edges only: all three ZK crates, as today |

The table lists normal edges. The dependency check keeps today's dev edges (such as `binary-jolt-zk-verifier` to `common` and `binary-jolt-zk-tests` to `tracer`) and the S1 exception for `binary-jolt-bench-prod`, whose optional `zk` feature enables both ZK crates.

### Invariants

| Invariant | Enforcement |
|---|---|
| No proof, key, transcript or generated-table byte changes, clear or kind 8, at any step. | The clear goldens and the compatibility baseline `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes`, run by the `wire` suite. Each pull request records kind-8 proof digests over the ZK test corpus before and after and requires them equal. Step 6 also runs the comparisons of [S7, Compatibility](zk-formats.md#compatibility) on descriptors, planner tables and Lean outputs. |
| No clear crate depends on a ZK crate. The graph of `binary-jolt-zk-verifier` has no prover, PCS, kernel or CUDA crate. `binary-jolt-zk-prover` does not depend on `binary-jolt-zk-verifier`. | `scripts/ci/check_zk_dependency_direction.py`, which checks normal, build and dev edges. Step 1 allows the `binary-jolt-zk-common` to `binary-jolt-verifier` edge in the same pull request as the move, and step 7 adds the last rule. `binary-jolt-zk-tests` stays the one crate that depends on both, apart from the S1 exception for `binary-jolt-bench-prod`'s optional `zk` feature. |
| The verifier keeps its lint set, builds for the zkVM guest, and grows neither in size nor in guest cycles. | Clippy with the verifier lint set and the guest build. The recursion corpus compares receipts and only prints cycles, so each step also compares base and head guest ELF size and the corpus's cycle counts and reports them. Extended CI runs before merge. |
| The clear verifier and the masked replay run the same stage code, and a count never stands for an acceptance. | One `StageDomain`-generic stage function. No entry point exists only for replay. The result over `Counting` has no path to acceptance. |
| Each formula has one owner. | Counting computes each pad layout once per cache key. The prover computes the stall column once per proof. The planner's generator owns each ZK row's carry and schedule, and the verifier reads it without re-deriving it. |
| No stage asks whether the proof is ZK. A stage reads the one `Shape` field it depends on. | Neither `is_zero_knowledge` method exists, so a stage cannot call one. |

### Non-Goals

- **Byte changes of any kind.** This spec changes no protocol, transcript, proof, key or table, and `FORMAT_EPOCH` stays 1.
- **A smaller carry.** A separate spec, "a carry computed from the declared front" ([PR 318](https://github.com/a16z/binary-jolt/pull/318)), would have the verifier take the carry from the entry's exact count of the declared front and select the level-0 schedule from a carry bucket per `log_T`, which removes the search and its lower-bound gap. It changes kind-8 bytes only, so it must also settle the set or version and the certification that [S7](zk-formats.md) requires.
- **One proof kind for clear and ZK.** Kind 8 stays a separate kind. Merging the kinds would change clear bytes, so it waits for epoch 2.
- **A cargo feature that selects the mode.** One verifier build checks both kinds.
- **Separate performance work.** Three changes proceed in their own pull requests: the precomputed equation template, the opening speed work, and the clear level-0 width spec ([PR 314](https://github.com/a16z/binary-jolt/pull/314)). This spec decides where their code lives.
- **CUDA hiding.** The CUDA backend keeps rejecting hidden shapes. The `HidingMode` seam lets it add the hiding mode later without a new hook.
- **Upstreaming.** This spec does not move code into upstream `jolt-zk`.

## Evaluation

### Acceptance Criteria

- [ ] These items are gone from the tree:
  - the `shape-replay` feature of `binary-jolt-verifier` and `binary-jolt-transcript`;
  - `crates/binary-jolt-verifier/src/verifier/entry.rs::replay_shape_in`, `crates/binary-jolt-verifier/src/verifier/entry.rs::replay_stages_in` and `crates/binary-jolt-verifier/src/verifier.rs::replay_bound_stages_in`;
  - `crates/binary-jolt-prover/src/prover/entry.rs::prove_with_front`, `crates/binary-jolt-prover/src/prover/backend.rs::SinkBackend`, `crates/binary-jolt-prover/src/commitment/driver.rs::BitsCommitmentDriver` and the `_with_driver` forwarding twins of `derive_program_key`, `from_descriptor_key` and `from_advice_key`;
  - `crates/binary-jolt-zk-prover/src/body.rs::ZkDriver`, `crates/binary-jolt-zk-verifier/src/scheme.rs::ZkBits` and the replay that `crates/binary-jolt-zk-prover/src/hiding.rs::Hiding` runs over the prover's own proof bytes;
  - both `is_zero_knowledge` methods, `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs` and `crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor`;
  - the separate hiding paths: `crates/binary-jolt-pcs/src/commit.rs::commit_private_level`, `crates/binary-jolt-pcs/src/commit.rs::commit_private_lanes`, `crates/binary-jolt-pcs/src/commit.rs::encode_private_on_host`, `crates/binary-jolt-pcs/src/open/private.rs::open_private`, `crates/binary-jolt-pcs/src/entry.rs::PrivateEntry`, `crates/binary-jolt-verifier/src/whir/verify.rs::verify_private_opening`, and the private walks beside the clear ones in the verifier's `whir/verify/body` module (`OpeningBody::run_private` and the private close);
  - the hand carry formulas that duplicate the generated table: `crates/binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry` and the pad formulas only it uses;
  - the downstream driver test `crates/binary-jolt-prover/tests/downstream/main.rs::downstream_rv64i`, whose cases move to `binary-jolt-zk-tests`.
- [ ] Every `FamilySpec` entry states its activity source and whether kind 8 accepts dead ranks in its classes. The records host's membership test and the prover's refusal read these fields and match no family.
- [ ] `StageSink` is the prover's internal recorder trait. The clear and padded recorders implement it, no public entry takes it as a type parameter, and only the `test-utils` capture exposes sends to tests.
- [ ] The ZK crates have the modules in the table under [Goal](#goal), and the dependency check enforces the edges in [Crates and dependencies](#crates-and-dependencies).
- [ ] Clear and kind-8 bytes and every generated table are identical at every step.
- [ ] Each step deletes more production lines than it adds, with two exceptions. The two catalogue fields of step 7 add about 20 lines, because they turn two predicates that fail open into fields that every family must fill.
  Steps 1 and 2 (PRs 324 and 323) add 179 and 186 net production lines against their bases, which the maintainer accepted once: step 1 adds the session and instance functions over checked inputs and the pad-layout cache,
  and step 2 adds the `Shape` type and its policy mapping.
- [ ] Base and head benchmarks of each mode show no clear regression and no slower ZK proving or verification at any step.
- [ ] The recursion corpus verdicts and the trap counts do not change; the guest ELF grows at most 0.05% over the base and the accepted corpus case takes at most 0.1% more cycles, with the cause of any growth measured and named in the pull request, and no stage function is compiled for both entry types.
- [ ] A build with the `cuda` feature passes on a CUDA host, and a focused test checks that a hidden `Shape` returns `CudaError::ZeroKnowledge`.

### Testing Strategy

The existing suites cover the moves: the `verifier`, `wire` and `tamper` proof suites, the ZK differential and rejection tests in `binary-jolt-zk-tests`, and the guest build. No in-tree `mock-cuda` suite reaches `CudaError::ZeroKnowledge`, and a build without the `cuda` feature omits that code, so step 2 adds the focused CUDA rejection test above.

Three more test changes:
- Step 1 adds one `(c)` test: it plans the `t = 1` and `t = 2` shapes of one descriptor through the cache in both orders and compares each with a cold plan, then asserts a cache hit when the first shape repeats.
- Step 1 moves the receive observers of `replay_stages_in` to the public stage function. Step 4 moves the send observers of `prove_with_sends`, in `binary-jolt-zk-tests/tests/differential.rs` and the prover's writer tests, to the `test-utils` recorder capture, which also serves the Keccak offset test that changes a send before the prover binds it.
- Step 4 retires the downstream driver test with `BitsCommitmentDriver`. Its public and committed acceptance and its truncation rejection move to `binary-jolt-zk-tests`, where the rejection tests already cover truncated stage and residual vectors and both program modes.

### Performance

This spec keeps the carry. At `log_T = 22`, record-free public RV64I still needs 79,873 shape cells of today's 82,139-cell level-0 carry, so the structure brings no carry saving. The cost floor of hiding that an operation count gives (+32 to 55 ms prove over the 281 ms clear prover, +0.28 to 0.44 ms verify over 1.15 ms) assumes a Classes range scoped to the reserved classes, which only the follow-up carry spec provides.

The kind-8 proof measured 613 ms prove and 4.36 ms verify, medians for a committed RV64I program at `log_T = 22` on `857c55ffeb` with PR 303 applied. The targets are the budget in [S1, Performance](zk-overview.md#performance). Each step reports `binary-jolt-bench-prod` runs of both modes on the base and the head, names the revision and workload, and compares each mode with its own base, because a clear-to-ZK ratio on one commit misses an equal slowdown of both.

Three steps bring measurable gains at that point:
- **Step 1** moves the pad layout cache into `VerifierPreprocessing`. Verification then stops recounting the pads on every proof, which costs about 0.9 ms of the 4.36 ms.
- **Step 4** computes the stall column once. Today the column is computed twice, and the two runs measured about 47 ms together.
- **Step 5** gives the hiding commitment the clear commitment's streamed level-0 commit and pruned Merkle layers. The private opening path has the largest measured prover gap.

## Design

### Architecture

Dependency graph after the change, restricted to the crates this spec moves code between (an arrow points from a crate to a dependency):

```text
binary-jolt-zk-tests (tests only) --> all three ZK crates

binary-jolt-zk-prover ----> binary-jolt-prover ----> binary-jolt-pcs
  |  |  |  |                       |                       |
  |  |  |  +--> binary-jolt-pcs    v                       v
  |  |  +-----------------> binary-jolt-verifier <---------+
  |  +--> arith, integer           ^    ^    |
  v                                |    |    +--> jolt-zk (no prover features)
binary-jolt-zk-common -------------+    |
  ^                                     |
binary-jolt-zk-verifier ----------------+--> arith, integer
```

`binary-jolt-zk-common` also depends on `binary-jolt-arith`, `binary-jolt-transcript`, `jolt-field` and `jolt-zk`. The crate table under [Crates and dependencies](#crates-and-dependencies) lists every project edge.

**Kind-8 verification.** `binary-jolt-zk-verifier` verifies a kind-8 proof in five steps:
1. It inspects the header, checks the proof length against the row's ceiling, and takes the cached pad layout of the admitted shape, in today's order, before it binds advice or reads the trace frame. An oversized proof is rejected on length whatever its frame holds.
2. It binds the sessions through two checked verifier functions that replace the gated `Session::zk` and `TraceCommitment::new`. Each takes a session role and the checked program context: the program digest `K` from preprocessing, the admitted row and the statement. The first creates a session from that context and a nonce before any commitment exists. For the execution session the context also holds the dimensions, the declared reservations and, for an advised Single, the completed advice identity and the checked execution digest `E`. The second binds the frame to that session after the commitment, checks each session ID and returns the bound trace state. No ZK crate builds a session or a bound commitment from raw parts.
3. It runs the verifier's stage function over the recording domain, which returns the recorded rows and obligations.
4. It verifies the residual zero-check on those rows (`residual`).
5. It checks the joint opening, which calls the verifier's WHIR verify in hiding mode (`joint`).

The clear `verify` keeps rejecting kind 8 with a typed decode error, as it does today.

**Kind-8 proving.** `binary-jolt-zk-prover` proves a kind-8 execution in four steps:
1. It samples the seed and the pads (`seed`). For an advised Single it creates the advice session from the checked context and the advice nonce, commits the advice, then computes `E`. It builds the execution session from the checked header and only then commits the trace.
2. It calls the prover entry with the pad stream and `WhirBits` in hiding mode, and the entry selects its padded recorder. The BitZ PIOP sends the prime residual immediately after the integer value, as today.
3. It evaluates the compiled equation template with the prover's own challenges and pads, then proves the residual (`residual`).
4. It proves the joint opening (`joint`).

Step 3 replaces the replay that `Hiding` runs today over the prover's own proof bytes. The BitZ batched target still comes from a replay of the PIOP body, but the prover runs it through the verifier's prime-field recording directly, so the `IntegerMask::batch` hook and `crates/binary-jolt-zk-verifier/src/prime.rs::batch` go.

**Shape.** Admission builds the row policy once. The stage graph follows from the policy and the checked declared values:
- `Halt::Hidden` adds the stall and lookup stages.
- One records host covers the hidden hosted classes with a positive declared capacity, which are Keccak, the Zicclsm crossings and Xbigint, in increasing ID order, Keccak first. A front that declares none has no host, and there is no host per class. A hidden MUL class needs no host: BitZ covers it.
- A hidden advice length adds the prefix stage, and a hidden chunk cut adds the cut stage.

A clear row has no hidden field, so its graph is today's clear graph. The `Group::for_checked` widths, the straddle activity field and the split bigint reads depend on the field they need. They no longer depend on three separate predicates (`hides_crossings()`, `PUBLIC_DIGIT` and `is_zero_knowledge()`).

**Hiding commitment.** The hiding mode differs from the clear mode in five places: the shifted coset domain, the carry lanes and the affine fold, the tagged leaves, the padded samples and the base close. The two modes share everything else: the streamed level-0 commit, the pruned Merkle layers, leaf hashing and the query loop, and in the opening the streamed bridge, the round-0 fold over the four-word rows and the weight construction. The tagged leaves are a leaf identity of the clear encoder: it hashes each leaf's tree tag and position before the leaf's lanes inside the same fused encode and subtree pass. The level-0 carry and schedule of a hiding row come from the row's generated table entry.

### Alternatives Considered

- **Fold the ZK crates into the clear crates.** An earlier audit proposed this. It deletes the crate boundary but puts ZK-only sub-protocols, such as the residual zero-check and the packing bridge, into the trust-critical verifier crate. The Whiteout layout keeps those sub-protocols separate and deletes the same hooks.
- **One leaf crate `binary-jolt-zk` that the clear crates depend on, as Jolt's `jolt-zk`.** `jolt-zk` holds generic masking machinery with no protocol knowledge, and Binary Jolt already depends on it for that role. Our ZK-only sub-protocols need the stage layout and the WHIR geometry, so a leaf crate would need them pushed down into it.
- **Keep `BitsCommitmentDriver` as a public seam.** Only `ZkDriver` and the downstream test implement it directly. Every other bound type, including the benchmark wrappers, implements `BitsCommitmentProver` and gets the driver through the blanket impl, so no clear user needs the seam once `WhirBits` serves backend 3.
- **Select the mode with a cargo feature, as Jolt does.** Jolt's `zk` feature accounts for about 110 `cfg` sites on its main branch and 159 on Whiteout. It also stops one verifier build from checking both kinds.
- **Declare a family's whole kind-8 mode in the catalogue.** This would turn most of the family checklist in `CONTRIBUTING.md` ([PR 339](https://github.com/a16z/binary-jolt/pull/339)) into data, but four facts rule it out in epoch 1:
  - the pointer cells, the wire allowances and the carry use verifier and Keccak types that `binary-jolt-arith` cannot see;
  - the records host orders classes by `RecordType::id`, which interleaves families, so an order by family would change kind-8 bytes;
  - neutral records and hidden sends differ from class to class and run at different transcript sites;
  - the fields would add more lines than the matches they replace.

  One pointer-cell descriptor for every family and a records host for each family need the record order and placement of the epoch 2 ISA spec ([PR 203](https://github.com/a16z/binary-jolt/pull/203)), which changes bytes.
- **Keep runtime `is_zero_knowledge()` branches.** They scatter the mode across stages and leave the correlated choices (halt, activity, widths) as separate predicates.

## Documentation

Update the "In the code" paragraph of `docs/book/src/future/zero-knowledge.md` to name the components that own each mode. When this spec lands, fold its placement rule into the ZK chapter of the book, then delete this spec and its index row. This spec amends four sections, and this pull request adds a pointer to each, rewrites their driver requirements and marks their older driver checks in the execution sections as checks from before the retirement:
- [S1, Crates and dependencies](zk-overview.md#crates-and-dependencies), and S1's downstream driver check;
- [S2, Architecture](zk-pads-and-residual.md#architecture), and S2's build-boundary criterion;
- [S3, Architecture](zk-whir.md#architecture), and S3's downstream driver criterion;
- [S7, Identifiers and ownership](zk-formats.md#identifiers-and-ownership).

## Execution

Each step is one pull request. Each keeps every byte, deletes what it supersedes, and records clear and kind-8 digests before and after.

1. **Stage replay in the verifier.** Land this step after the precomputed equation template, which edits the same files.
   - Move `Counting`, `Recording` (from `crates/binary-jolt-zk-verifier/src/rows.rs`) and `PrimeRecording` (from `crates/binary-jolt-zk-verifier/src/prime.rs`) into `binary-jolt-verifier`'s domain module, with the stage types of `binary-jolt-zk-common`'s `rows` module. Leave residual sizing in `binary-jolt-zk-common`.
   - Make the stage function public with the unfinished counting result, and cache the pad layout in `VerifierPreprocessing` under the full key.
   - Replace `Session::zk` and `TraceCommitment::new` with the two checked session functions above. They run after the header inspection, the length check and the planning, as today.
   - Allow the `binary-jolt-zk-common` to `binary-jolt-verifier` edge in the dependency check, since `binary-jolt-zk-common`'s residual still uses the moved `Counter` and `RowError`.
   - Delete `shape-replay` and the `replay_*_in` wrappers, and move their receive observers.
2. **`Shape`.** Add the row policy and checked values to `CheckedInputs`, then replace the 23 `is_zero_knowledge()` calls in the verifier, prover and CUDA crates, including the key selection in `crates/binary-jolt-verifier/src/key/staged.rs`, with matches on its fields. Land this step after Xbigint under ZK, which adds a branch in `Group::for_checked` that this step removes.
3. **Scheme identity.** Make `WhirBits` serve backends 1 and 3 as described above, with the prover's `WhirBits` calling today's private PCS paths for backend 3. Delete `ZkBits`. This step lands before step 4, because the prover can drop the driver only once one clear scheme type covers backend 3.
4. **One prover entry.** This step depends on steps 1 and 3.
   - Make the recorder the mode, and have the prover call `BitsCommitmentProver` directly.
   - Compute the stall column once.
   - Add the `test-utils` recorder capture and move the send observers to it. Keep a `test-utils` way to run the internal padded recorder on a clear fixture and conclude the residual at the stage boundary, which the first public RV64I differential case needs. Production still selects the recorder from the shape.
   - Delete `prove_with_front`, `SinkBackend`, `BitsCommitmentDriver`, `ZkDriver`, the self-replay in `Hiding`, `IntegerMask::batch` and the downstream driver test, and fold the `_with_driver` forwarding twins into their clear names.
5. **One WHIR path.** Merge the hiding commit, open and verify into the clear paths under `HidingMode`, including the parallel private walks, then delete the separate hiding paths. If the opening speed work is ready, it lands first, and this step carries its changes into the merged path. The step lands in two pull requests:
   - 5a, the prover side of the commit. The hiding commits use the clear encoder with tagged leaves, including its fused subtree pass on the padded level-0 path, which deletes `encode_private_on_host` and `commit_private_lanes`. A hiding commit still keeps its full codeword and tree in `Option<PrivateTree>`, even above the clear streaming threshold, because the private opening reads both.
   - 5b, the opening loop and the verify walks. `HidingMode` enters the clear level loop, which takes over the deferred queries and the pruning above the clear streaming threshold for hiding commits. The private opening runs in that loop, which streams the bridge and the round-0 fold from the four-word rows without a dense weight, and deletes `open_private`, `commit_private_level`, `PrivateEntry` and `packed_rows`. `verify_private_opening` and `OpeningBody::run_private` merge into the clear walks.
6. **One owner for the carry and schedule tables.** Skip this step if PR 318 is adopted, and keep its kind-8 byte changes outside this plan. This step depends on steps 2 and 5. Today the hand formulas in `crates/binary-jolt-verifier/src/whir/lanes.rs` give each set-128 row's carry: the planner's `crates/binary-jolt-planner/src/search.rs::search_private_row` takes it as input, and `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::follows` re-derives it to check the table. The open PR 285 replaces them with counted carries, which are lower bounds found by a search.
   - Make the planner's generator the one owner of whichever carries are current, and have the verifier read the table without re-deriving them. Delete the hand formulas that the table replaces.
   - Keep per-level geometry, queries, grinds and linkage, `ZK_AUXILIARY_ROWS`, the offline projection and the auxiliary search.
   - If the clear level-0 width search of PR 314 has landed, share its algorithm with distinct candidate sets per mode: clear `t = 1` has `μ = 2` and `k = 0`, while the private range `3..=μ−1` is empty there.
   - Run the [S7](zk-formats.md#compatibility) table comparisons and require identical tables.
7. **ZK crates by sub-protocol.**
   - Regroup the ZK crates into `residual`, `joint`, `seed` and `entry`.
   - Move the layouts, the residual transcript operations, the joint finalizer and packing operations, front construction and header binding that `binary-jolt-zk-prover` takes from `binary-jolt-zk-verifier` into `binary-jolt-zk-common`, one copy each, move the prover unit tests that import `binary-jolt-zk-verifier` to `binary-jolt-zk-tests`, then drop that dependency.
   - Add the new rule to the dependency check.
   - Add the two kind-8 fields to `FamilySpec`, with a value for every entry of `crates/binary-jolt-arith/src/family/catalogue.rs::FAMILIES`. The reserved entries `Rmw` and `Trap`, which have no record types in epoch 1, declare no activity and refuse dead ranks. Make the records host's membership test and the prover's refusal read the fields, and update the matching items of the family checklist in `CONTRIBUTING.md` ([PR 339](https://github.com/a16z/binary-jolt/pull/339)). Until M's dead ranks are proved, `IntegerM` declares no activity and refuses dead ranks; it then declares its own range and accepts them. This part lands after [PR 338](https://github.com/a16z/binary-jolt/pull/338), which makes dead-rank acceptance a property of the whole family.

Steps 1, 2 and 3 are independent and can run in parallel.

## References

- Akita Whiteout branch at [`5658dae25`](https://github.com/LayerZero-Labs/akita/tree/5658dae258a29b1d407a54559b15ae7ae068dc04). It is tracked by LayerZero-Labs/akita#525 and split into #533, #534 and #535. The main references:
  - the masked prefix in the clear verifier: [`akita-verifier/src/masked.rs`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-verifier/src/masked.rs#L620);
  - the same in the clear prover: [`akita-prover/src/protocol/prove/masked.rs`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-prover/src/protocol/prove/masked.rs#L205);
  - the ZK-only sub-protocol modules of [`akita-zk-verifier`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-zk-verifier/src/lib.rs#L5).
- Jolt Whiteout branch at [`a065660bb`](https://github.com/a16z/jolt/tree/a065660bbb3780b71292a04c9d8520a0dbac2303). It is tracked by a16z/jolt#2603 and split into #2655, #2656 and #2657. The main references:
  - the shared stage construction: [`jolt-prover/src/akita/stages.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-prover/src/akita/stages.rs#L55);
  - the mode recorder: [`jolt-prover/src/akita/zk/recorder.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-prover/src/akita/zk/recorder.rs#L49-L65);
  - the masked replay: [`jolt-verifier/src/stages/zk/akita_zk/replay.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-verifier/src/stages/zk/akita_zk/replay.rs#L82);
  - the opening seam: [`jolt-zk/src/masking/opening.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-zk/src/masking/opening.rs#L71).
- The other ZK specs: [S1](zk-overview.md), [S2](zk-pads-and-residual.md), [S3](zk-whir.md), [S4](zk-hidden-shape.md), [S5](zk-bitz.md), [S6](zk-continuations.md) and [S7](zk-formats.md).
