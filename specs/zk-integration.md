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
- on the prover side, `prove_with_front`, `SinkBackend` and `BitsCommitmentDriver`.

Three more pieces add to that impression:
- The hiding WHIR commitment has its own commit, open and verify code beside the clear code.
- Twenty-two `is_zero_knowledge()` calls choose stage behaviour at run time.
- Twenty static schedule tables fix the ZK carry.

This spec adopts the structure of the Whiteout branches of Akita and Jolt. A crate that owns a step owns both its clear and its hidden mode. The ZK crates keep only the sub-protocols that exist only under ZK, and they call the clear crates through ordinary public API. The protocol, the transcript and clear proof bytes stay the same. Only the carry step changes kind-8 bytes, and the release policy does not admit kind 8 yet.

## Intent

### Goal

Make ZK a typed mode of the existing components. The test is a fresh single-commit port: a reader of that port should conclude that ZK was designed in from the start.

The code follows one placement rule:

1. **A hidden mode of a clear step lives in the crate that owns the step, beside the clear mode.** This covers:
   - the stage replay over padded values;
   - the padded stage prover;
   - the hiding mode of the WHIR commitment;
   - the public or hidden fields of the execution shape;
   - the stages that only a hidden shape needs: halt-stall, lookup, records, cut and prefix. They are stages of the same stage graph, so the stage graph includes them when the shape asks for them.
2. **A sub-protocol with no clear counterpart lives in a ZK crate**, one module per sub-protocol, under the same module name in common, verifier and prover. These sub-protocols are:
   - the residual zero-check, in both its binary-field and prime-field forms;
   - the joint opening with its bit-packing bridge;
   - the seed and its pad streams;
   - the kind-8 frame and run binding.
3. **A ZK crate calls a clear crate only through that crate's ordinary public API.** No clear crate has an item, a feature or a type parameter that only a ZK crate uses.

The rule introduces or changes these abstractions:

- **`Shape`**, in `binary-jolt-verifier`'s statement. It is the admitted shape of an execution, and each of its fields is typed as public or hidden:
  - `Halt::{Public { final_pc, t_halt }, Hidden }`;
  - `Activity::{Public(live), Hidden }` for each record class;
  - the same choice for the advice length and the chunk cut.

  Admission builds it from the row. It replaces `is_zero_knowledge()`, and clear and ZK rows share it together with one placement law.
- **The masked stage domains** (`Counting`, `Recording` and the prime-field recording) move into `binary-jolt-verifier`, next to `ClearDomain` and `PrimeDomain`. One public function runs the stages over any `StageDomain`, and the clear `verify` calls it with `ClearDomain`.
- **The stage pad layout** is computed once by counting, for each admitted row and shape, and cached in `VerifierPreprocessing`. The prover and the verifier read the same layout.
- **The stage recorder** is the prover's mode. A clear recorder writes each send. A padded recorder adds the next pad to each private send, as Jolt's `ModeRecorder` does. The prover entry selects the recorder from the shape. It takes no driver or sink type parameter.
- **`HidingMode::{Clear, Hiding}`** selects the mode of the one WHIR commit in `binary-jolt-pcs` and of the one open and verify path in the verifier's `whir` module.
- **The ZK crates by sub-protocol:**

| Module | `binary-jolt-zk-common` | `binary-jolt-zk-verifier` | `binary-jolt-zk-prover` |
|---|---|---|---|
| `residual` | Equation template format and residual geometry, for both fields | Verifies the residual zero-check | Proves it |
| `joint` | Packing layout and the coordinates of private cells | Checks the packing bridge, then calls WHIR verify in hiding mode | Computes the bridge messages, then calls the hiding open |
| `seed` | Seed interface codes and the tag framing `Tag(x)` | (none) | Seed, labelled streams and pad sampling |
| `entry` | Frame and run-binding layout | Kind-8 verification: header, sessions, stage replay, residual, joint opening | Kind-8 proving |

### Crates and dependencies

| Crate | Owns | Project dependencies |
|---|---|---|
| `binary-jolt-verifier` | Both stage modes, `Shape`, the pad layout cache, the hidden-shape stages, WHIR verify in both modes, admission of every row | Its current dependencies, plus `jolt-zk` without prover features |
| `binary-jolt-pcs` | WHIR commit and open in both modes | Unchanged |
| `binary-jolt-prover` | The stage prover with both recorders, the hidden-shape batches | Its current dependencies, plus `jolt-zk` with `masking-prover` |
| `binary-jolt-zk-common` | The table above | `binary-jolt-arith`, `binary-jolt-transcript`, `jolt-field`, `jolt-zk` |
| `binary-jolt-zk-verifier` | The table above | `binary-jolt-zk-common`, `binary-jolt-verifier`, `binary-jolt-arith`, `binary-jolt-integer` |
| `binary-jolt-zk-prover` | The table above, and the cross-mode integration tests | `binary-jolt-zk-common`, `binary-jolt-prover`, `binary-jolt-pcs`, `binary-jolt-verifier`, `jolt-field` |

`binary-jolt-zk-tests` is removed. Its tests move to `binary-jolt-zk-prover/tests/`.

### Invariants

| Invariant | Enforcement |
|---|---|
| Clear proof and key bytes do not change. | The clear goldens and the compatibility baseline `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes`, run by the `wire` suite. |
| Steps 1 to 4 and 6 move code without changing kind-8 bytes. Step 5 changes kind-8 parameter rows and bytes on purpose. | Each pull request records kind-8 proof digests over the ZK test corpus before and after, and reports them. Step 5 regenerates the kind-8 rows and fixtures in the same pull request. |
| No clear crate depends on a ZK crate. The graph of `binary-jolt-zk-verifier` has no prover, PCS, kernel or CUDA crate. `binary-jolt-zk-prover` does not depend on `binary-jolt-zk-verifier`. | `scripts/ci/check_zk_dependency_direction.py`, with the last rule added. |
| The verifier keeps its lint set, builds for the zkVM guest, and runs no more guest cycles. | Clippy with the verifier lint set, the guest build, and the recursion corpus and trap baseline. These run in extended CI, which the branch dispatches before merge. |
| The clear verifier and the masked replay run the same stage code. | One `StageDomain`-generic stage function. No entry point exists only for replay. |
| Each formula has one owner. Counting computes the pad layout once. The prover computes the stall column once per proof. One function of the row and the shape computes the carry. | The deleted duplicates (see [Acceptance criteria](#acceptance-criteria)). The ZK differential tests check that the prover and the verifier agree. |
| No stage asks whether the proof is ZK. A stage reads the one `Shape` field it depends on. | `is_zero_knowledge` no longer exists, so a stage cannot call it. |

### Non-Goals

- **Protocol changes.** This spec changes no protocol, transcript or security argument, and `FORMAT_EPOCH` stays 1.
- **One proof kind for clear and ZK.** Kind 8 stays a separate kind. Merging the kinds would change clear bytes, so it waits for epoch 2.
- **A cargo feature that selects the mode.** One verifier build checks both kinds.
- **Separate performance work.** Three changes proceed in their own pull requests: the precomputed equation template, the opening speed work, and the clear level-0 width spec. This spec decides where their code lives.
- **CUDA hiding.** The CUDA backend keeps rejecting hidden shapes. The `HidingMode` seam lets it add the hiding mode later without a new hook.
- **Upstreaming.** This spec does not move code into upstream `jolt-zk`.

## Evaluation

### Acceptance Criteria

- [ ] These items are gone from the tree:
  - the `shape-replay` feature of `binary-jolt-verifier` and `binary-jolt-transcript`;
  - `crates/binary-jolt-verifier/src/verifier/entry.rs::replay_shape_in` and `crates/binary-jolt-verifier/src/verifier.rs::replay_bound_stages_in`;
  - `crates/binary-jolt-prover/src/prover/entry.rs::prove_with_front`, `crates/binary-jolt-prover/src/prover/backend.rs::SinkBackend` and `crates/binary-jolt-prover/src/commitment/driver.rs::BitsCommitmentDriver`;
  - `crates/binary-jolt-zk-prover/src/body.rs::ZkDriver`, `crates/binary-jolt-zk-verifier/src/scheme.rs::ZkBits` and the replay that `crates/binary-jolt-zk-prover/src/hiding.rs::Hiding` runs over the prover's own proof bytes;
  - `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::is_zero_knowledge`;
  - the separate hiding paths: `crates/binary-jolt-pcs/src/commit.rs::commit_private_level`, `crates/binary-jolt-pcs/src/commit.rs::encode_private_on_host`, `crates/binary-jolt-pcs/src/open/private.rs::open_private`, `crates/binary-jolt-pcs/src/entry.rs::PrivateEntry` and `OpeningBody::run_private` in `crates/binary-jolt-verifier/src/whir/verify/body/close.rs`;
  - the static tables in `crates/binary-jolt-verifier/src/admission/descriptor/zk_schedule_generated.rs` and `crates/binary-jolt-planner/src/search.rs::search_private`;
  - the crate `binary-jolt-zk-tests`.
- [ ] `StageSink` is the prover's internal recorder trait. The clear and padded recorders implement it, and no public entry takes it as a type parameter.
- [ ] The ZK crates have the modules in the table under [Goal](#goal). `binary-jolt-zk-prover` does not depend on `binary-jolt-zk-verifier`.
- [ ] Clear bytes are identical, and kind-8 digests are identical across every step except step 5.
- [ ] Each step deletes more production lines than it adds.
- [ ] Paired benchmarks show no clear regression and no slower ZK proving or verification at any step.
- [ ] The recursion corpus and the trap baseline do not change.

### Testing Strategy

The existing suites cover the moves:
- the `verifier`, `wire` and `tamper` proof suites;
- the ZK differential and rejection tests, which move to `binary-jolt-zk-prover/tests/`;
- the guest build;
- `mock-cuda`, for the CUDA rejection site that moves to a `Shape` check.

Two tests change:
- The downstream driver test in `crates/binary-jolt-prover/tests/downstream/` checks the `BitsCommitmentDriver` seam, so it goes with the seam.
- Step 5 adds one `(c)` ground-truth test, which checks the derived carry against the carry that the prover places on the ZK test corpus.

No other new test is expected. Clear bytes do not change. Kind-8 bytes change only at step 5, and that step regenerates the kind-8 rows and fixtures. CUDA needs only the mock suite.

### Performance

The structure must allow the cost floor of hiding. At `log_T = 22` on RV64I, an operation count puts that floor at:
- +32 to 55 ms prove over the 281 ms clear prover;
- +0.28 to 0.44 ms verify over 1.15 ms;
- +10 to 12 KB.

The kind-8 proof currently measures 613 ms prove and 4.36 ms verify. The targets are the budget in [S1, Performance](zk-overview.md#performance).

Four steps bring measurable gains:
- **Step 1** moves the pad layout cache into `VerifierPreprocessing`. Verification then stops recounting the pads on every proof, which costs about 0.9 ms of the 4.36 ms.
- **Step 3** computes the stall column once. Today the column is computed twice, and the two runs measured about 47 ms together.
- **Step 4** gives the hiding commitment the clear commitment's streamed level-0 commit and pruned Merkle layers. The private opening path has the largest measured prover gap.
- **Step 5** reserves record-class carry only for the classes a row hosts. On RV64I this cuts the level-0 carry from 82,139 cells to about 35,000.

`binary-jolt-bench-prod` provides the paired runs, clear against ZK on the same commit.

## Design

### Architecture

Dependency graph after the change (an arrow points from a crate to a dependency):

```text
binary-jolt-zk-prover --> binary-jolt-prover --> binary-jolt-pcs
        |       \               |                     |
        |        \              v                     v
        |         +-----> binary-jolt-verifier --> jolt-zk (masking)
        v                       ^                     ^
binary-jolt-zk-common ----------|---------------------+
        ^                       |
binary-jolt-zk-verifier --------+
```

**Kind-8 verification.** `binary-jolt-zk-verifier` verifies a kind-8 proof in five steps:
1. It reads the frame and the sessions (`entry`).
2. It asks the verifier for the cached pad layout of the admitted row and shape.
3. It runs the verifier's stage function over the recording domain, which returns the recorded rows and obligations.
4. It verifies the residual zero-check on those rows (`residual`).
5. It checks the joint opening, which calls the verifier's WHIR verify in hiding mode (`joint`).

The clear `verify` keeps rejecting kind 8 with a typed decode error, as it does today.

**Kind-8 proving.** `binary-jolt-zk-prover` proves a kind-8 execution in four steps:
1. It samples the seed and the pads (`seed`).
2. It calls the prover entry with the padded recorder and `HidingMode::Hiding`.
3. It evaluates the compiled equation template with the prover's own challenges and pads, then proves the residual (`residual`).
4. It proves the joint opening (`joint`).

Step 3 replaces the replay that `Hiding` runs today over the prover's own proof bytes.

**Shape.** Admission builds the `Shape` once, and the stage graph follows from it:
- `Halt::Hidden` adds the stall and lookup stages.
- `Activity::Hidden` for a class adds that class's records host.
- A hidden advice length or chunk cut adds the prefix or cut stage.

A clear row has every field public, so its graph is today's clear graph. The `Group::for_checked` widths, the straddle activity field and the split bigint reads depend on the field they need. They no longer depend on three separate predicates (`hides_crossings()`, `PUBLIC_DIGIT` and `is_zero_knowledge()`).

**Hiding commitment.** The hiding mode differs from the clear mode in five places:
- the shifted coset domain;
- the carry lanes and the affine fold;
- the tagged leaves;
- the padded samples;
- the base close.

The two modes share everything else: the streamed level-0 commit, the pruned Merkle layers, leaf hashing and the query loop. The verifier's `WhirBits` handles both modes, so the separate `ZkBits` scheme goes. The level-0 carry is one function of the admitted row and the shape. One level-0 width search serves both modes, and it is the search that the clear level-0 width spec introduces.

### Alternatives Considered

- **Fold the ZK crates into the clear crates.** An earlier audit proposed this. It deletes the crate boundary but puts ZK-only sub-protocols, such as the residual zero-check and the packing bridge, into the trust-critical verifier crate. The Whiteout layout keeps those sub-protocols separate and deletes the same hooks.
- **One leaf crate `binary-jolt-zk` that the clear crates depend on, as Jolt's `jolt-zk`.** `jolt-zk` holds generic masking machinery with no protocol knowledge. Binary Jolt already depends on it for that role. Our ZK-only sub-protocols need the stage layout and the WHIR geometry, so a leaf crate would need them pushed down into it.
- **Select the mode with a cargo feature, as Jolt does.** Jolt's `zk` feature accounts for about 110 `cfg` sites on its main branch and 159 on Whiteout. It also stops one verifier build from checking both kinds.
- **Keep runtime `is_zero_knowledge()` branches.** They scatter the mode across stages and leave the correlated choices (halt, activity, widths) as separate predicates.

## Documentation

Update the "In the code" paragraph of `docs/book/src/future/zero-knowledge.md` to name the components that own each mode. When this spec lands, fold its placement rule into the ZK chapter of the book, then delete this spec and its index row. This spec amends three sections, and this pull request adds a pointer to each of them:
- [S1, Crates and dependencies](zk-overview.md#crates-and-dependencies);
- the crate table in [S2, Architecture](zk-pads-and-residual.md#architecture);
- the crate list in [S3, Architecture](zk-whir.md#architecture).

## Execution

Each step is one pull request. Each deletes what it supersedes and records kind-8 digests before and after.

1. **Stage replay in the verifier.**
   - Move `Counting`, `Recording` (from `crates/binary-jolt-zk-verifier/src/rows.rs`) and `PrimeRecording` (from `crates/binary-jolt-zk-verifier/src/prime.rs`) into `binary-jolt-verifier`'s domain module.
   - Make the stage function public, and cache the pad layout in `VerifierPreprocessing`.
   - Delete `shape-replay` and the `replay_*_in` wrappers.
   - Land this step after the precomputed equation template, which edits the same files.
2. **`Shape`.** Add the typed shape to `CheckedInputs`, then replace the 22 `is_zero_knowledge()` calls in the verifier, prover and CUDA crates with matches on its fields. Land this step after Xbigint under ZK, which adds a branch in `Group::for_checked` that this step removes.
3. **One prover entry.**
   - Make the recorder the mode, and have the prover call `BitsCommitmentProver` directly.
   - Compute the stall column once.
   - Move the layouts and `Tag(x)` that `binary-jolt-zk-prover` takes from `binary-jolt-zk-verifier` into `binary-jolt-zk-common`, then drop that dependency.
   - Delete `prove_with_front`, `SinkBackend`, `BitsCommitmentDriver`, `ZkDriver`, the self-replay in `Hiding`, and the downstream driver test.

   This step depends on step 1.
4. **One WHIR path.** Merge the hiding commit, open and verify into the clear paths under `HidingMode`, then delete the separate hiding paths and `ZkBits`. If the opening speed work is ready, it lands first, and this step carries its changes into the merged path.
5. **Derived carry.** Compute the carry from the row and the shape, reserving record-class carry only for hosted classes. Share the level-0 width search with clear rows. Delete the static tables and `search_private`, and regenerate the kind-8 rows. This step supersedes the empirical carry counter, whose closed form, if found, becomes the derived function. It depends on step 4.
6. **ZK crates by sub-protocol.**
   - Regroup the ZK crates into `residual`, `joint`, `seed` and `entry`.
   - Move the prime-field residual (`crates/binary-jolt-verifier/src/bitz/piop/residual.rs`) into the `residual` modules.
   - Move the `binary-jolt-zk-tests` tests into `binary-jolt-zk-prover/tests/`.
   - Add the new rule to the dependency check.

Steps 1, 2 and 4 are independent and can run in parallel.

## References

- Akita Whiteout branch at [`5658dae25`](https://github.com/LayerZero-Labs/akita/tree/5658dae258a29b1d407a54559b15ae7ae068dc04). It is tracked by LayerZero-Labs/akita#525 and split into #533, #534 and #535. The main references:
  - the masked prefix in the clear verifier: [`akita-verifier/src/masked.rs`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-verifier/src/masked.rs#L620);
  - the same in the clear prover: [`akita-prover/src/protocol/prove/masked.rs`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-prover/src/protocol/prove/masked.rs#L205);
  - the ZK-only sub-protocol modules of [`akita-zk-verifier`](https://github.com/LayerZero-Labs/akita/blob/5658dae258a29b1d407a54559b15ae7ae068dc04/crates/akita-zk-verifier/src/lib.rs#L5).
- Jolt Whiteout branch at [`a065660bb`](https://github.com/a16z/jolt/tree/a065660bbb3780b71292a04c9d8520a0dbac2303). It is tracked by a16z/jolt#2603 and split into #2655, #2656 and #2657. The main references:
  - the shared stage construction: [`jolt-prover/src/akita/stages.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-prover/src/akita/stages.rs#L55);
  - the mode recorder: [`jolt-prover/src/recorder.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-prover/src/recorder.rs#L49);
  - the masked replay: [`jolt-verifier/src/stages/zk/akita_zk/replay.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-verifier/src/stages/zk/akita_zk/replay.rs#L82);
  - the opening seam: [`jolt-zk/src/masking/opening.rs`](https://github.com/a16z/jolt/blob/a065660bbb3780b71292a04c9d8520a0dbac2303/crates/jolt-zk/src/masking/opening.rs#L71).
- The other ZK specs: [S1](zk-overview.md), [S2](zk-pads-and-residual.md), [S3](zk-whir.md), [S4](zk-hidden-shape.md), [S5](zk-bitz.md), [S6](zk-continuations.md) and [S7](zk-formats.md).
