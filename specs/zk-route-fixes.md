# Spec: Fixes on the experimental ZK route that the proof referees confirmed

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | An engineering reviewer (draft for the project owner) |
| Created     | 2026-12-31                     |
| Status | proposed |
| PR          | [#326](https://github.com/a16z/binary-jolt/pull/326) |

## Summary

The independent referees of the security proofs P1 and P4 read the code at `f6f0828c70` and confirmed four defects on the experimental kind-8 route, beyond the release pieces that are known to be missing. Each must be fixed before any ZK row can be admitted for release.
1. The joint opening draws the padding points of a BitZ auxiliary source with no grind.
2. The prover's prime sampler meters Xbigint work against 131,072 units, while the verifier replays against the ZK cap of 160,000.
3. The auxiliary read weighs the whole logical rectangle, so it overlaps the padding runs that start at the live bits, and the padding equations carry no reserved ID.
4. The obligation registry identifies an obligation by the last tape event and drops it silently on an empty tape.

I checked each finding against main at `f5a807f7c0` and again at `7217e7839f`, after PR 315 rewrote parts of `crates/binary-jolt-zk-verifier/src/rows.rs` and `crates/binary-jolt-zk-verifier/src/opening.rs`, and all four still hold. This spec fixes them inside epoch 1, as PR 290 did for its transcript repair. Fixes 1 to 3 change kind-8 proof bytes or the kind-8 transcript. Fix 4 changes no bytes. Clear proofs, clear goldens and release admission keep every byte.

## Intent

### Goal

Every draw group of the kind-8 joint opening is priced and ground at its loss, both sides of an Xbigint ZK proof read one work cap, no read reaches a padding run and no two padding runs overlap, and every opening obligation has a producer that the registry checks. Several reads may weigh the same live bits.

### Evidence and fixes

The referees cite lines of `f6f0828c70`. This spec cites the same code by symbol on main, which is `7217e7839f` after PR 325. PR 325 touches none of the cited code. P1-check5 confirms fix 3's two overlaps as its F2 and fix 4's empty-tape drop as its F9.

#### Fix 1. Grind the auxiliary padding runs

**Defect.** The referees found it as P4-check7 "F1, auxiliary padding" and P1-check4 "Finding 2".
- `crates/binary-jolt-zk-verifier/src/opening.rs::Coordinates::padding` lists the trace runs, then the advice runs, then the runs that `crates/binary-jolt-verifier/src/whir/lanes.rs::source_padding_runs` gives for the auxiliary source's live bits. It gives the advice and the auxiliary runs the advice sites, through `crates/binary-jolt-verifier/src/whir/lanes.rs::FinalizerSites::padding` with `advice = true`.
- `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::RegistrationDescriptor::private_trace_schedule` fills the finalizer sites from `crates/binary-jolt-verifier/src/whir/lanes.rs::priced_padding_runs`. For `CarryMode::BitzPublic` and `CarryMode::BitzCommitted` that function prices no advice runs, so `advice_cells` and `advice_bits` stay `None`. The joined source schedule of `crates/binary-jolt-verifier/src/whir/synthetic_schedule.rs::Schedule::private_source` has default finalizer sites too.
- `crates/binary-jolt-zk-verifier/src/opening.rs::submit` therefore skips the grind (`grind` returns at once on `None`) and draws each auxiliary run's `h = ceil(log2 m)` points right after the trace runs' draws. No nonce and no phase separator comes between those draw groups.

The planner prices auxiliary runs only for a standalone auxiliary row (`crates/binary-jolt-planner/src/phases.rs::private_entry` through `crates/binary-jolt-verifier/src/whir/lanes.rs::priced_auxiliary_runs`). The joined opening never reads that row's sites. [S5, Reduction to one column](zk-bitz.md#reduction-to-one-column) records the gap: "Its padding draws use the advice grinding sites, which have zero difficulty on BitZ rows." P4-check7 gives an example: 2,825 live bits on `μ = 9` (`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::ADVICE_MU`) leave a bit run of 119 and a cell run of 489, which draw 7 and 9 points. A shared three-bit grind covers loss at most 8, so it cannot cover the cell run.

The route is live under the experimental policy: `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::hiding` (feature `test-utils`) builds the hiding source, and `crates/binary-jolt-zk-verifier/src/entry.rs::Front::coordinates` joins it.

**Fix.** Price each realized auxiliary run at its loss `h` and grind at `phase_bits(h)`, as PR 288 priced the opening's column draw with `crates/binary-jolt-verifier/src/grinding.rs::private_column_loss` and `crates/binary-jolt-verifier/src/grinding.rs::phase_bits`.
- `crates/binary-jolt-verifier/src/whir/lanes.rs` gets one owner for the rule: the difficulty of a joined source run is `phase_bits(run.draws())`. The realized runs follow from the live bits and `μ` of the auxiliary source. Both come from public capacities, so the difficulty reveals nothing.
- `Coordinates::padding` gives auxiliary runs this difficulty and stops reading the advice sites for them. An advised row keeps its advice sites, which the advised trace rows price at `crates/binary-jolt-verifier/src/whir/lanes.rs::LEAST_ADVICE_BYTES`. Advice and auxiliary sources never meet in one join today, because `crates/binary-jolt-verifier/src/admission/descriptor/route.rs` admits no advice on a BitZ row.
- Each auxiliary run with `h > 0` is its own phase. Before a run with `h = 1`, whose difficulty `phase_bits(1)` is zero, `submit` absorbs `crates/binary-jolt-transcript/src/sumcheck.rs::separate_phase`. Before a run with `h ≥ 2`, whose difficulty is positive, the absorbed nonce separates the phase. A singleton run (`m = 1`, `h = 0`) also has zero difficulty, but it draws nothing and S3 gives it no site, so it gets no separator.
- **Experimental exception to S3.** [S3, Opening event order](zk-whir.md#opening-event-order) says that every site of the submission and packing steps takes the difficulty that the generated schedule gives it. The joined auxiliary runs are the one exception: they take the runtime difficulty `phase_bits(h)` while kind 8 is experimental. When P6's sampled rows give certified auxiliary schedules, those rows generate the difficulties and the exception ends.
- **S7 record of the separator.** [S7, Opening sites](zk-formats.md#opening-sites) gains one row, "Phase separator before an auxiliary padding run with `h = 1`": no wire bytes, an absorb of the raw `LE64` value of `PHASE_SEPARATOR`, and no squeeze. Its S3 site is that run's padding point, so no other row implies it. The row does not apply to a singleton run, which has no S3 site.
- The length bound counts one 8-byte nonce for each auxiliary run with a positive difficulty. Today `crates/binary-jolt-verifier/src/admission/wire_bound.rs::BackendWireBound::private` counts only the trace's and advice's padding nonces.

**Grinding sites.** The fix adds at most two sites, both on kind-8 proofs with a hiding auxiliary source:
- **The bit run.** It has `1 ≤ m ≤ 127` bits, so `h ≤ 7` and the difficulty is at most 3 bits.
- **The cell run.** It has `m ≤ 2^μ − 1` cells, so `h ≤ μ` and the difficulty is at most `ceil(log2 μ)` bits. That is 4 bits for `9 ≤ μ ≤ 16` and grows with `μ`: a run of 65,537 cells draws 17 points and takes 5 bits.

In P4-check7's example the two sites take 3 and 4 bits.

**Bytes and transcript.** Only kind-8 proofs with a hiding auxiliary source change. Their transcript absorbs up to two nonces and any phase separator before the joint weights, so every later draw differs. WHIR then samples different query positions, and merged Merkle paths need different numbers of siblings: at equal depth, positions `{0, 2}` need one more 32-byte sibling than `{0, 1}`. The actual proof length can therefore differ by more than the nonce bytes, in either direction. The wire ceiling, the bound that the verifier checks the proof length against, grows by at most two 8-byte nonces. The planner tables do not change, because each new site is priced at its own loss and no table records it. [S7's comparisons](zk-formats.md#compatibility) confirm this for the clear tables. For the generated ZK tables, each fix's PR compares `crates/binary-jolt-verifier/src/admission/descriptor/zk_schedule_generated.rs`, `crates/binary-jolt-verifier/src/admission/descriptor/zk_generated.rs` and `crates/binary-jolt-planner/data/zk-schedule-records.json` with main and keeps their SHA-256 pins in `scripts/binary-jolt-epoch-artifacts.json`.

**Rejection test, keep (e).** In `crates/binary-jolt-zk-tests/tests/rejection.rs`, a kind-8 BitZ proof with a hiding auxiliary source has its positive auxiliary cell-run nonce lowered by clearing its lowest set bit (`nonce & (nonce − 1)`), as the existing nonce cases in that file do. The prover took the least passing nonce, so the lowered nonce is known to fail, and the proof is refused with `OpeningError::Grind`.

#### Fix 2. One owner for the ZK work cap

**Defect.** The referees found it as P4-check7 "Missed budget mismatch".
- On the Xbigint path, `crates/binary-jolt-prover/src/bitz/front/arithmetic.rs::IntegerRun::prove_bigint_logical` passes the literal `BitzVersion::XBIGINT` to `crates/binary-jolt-prover/src/bitz/front/arithmetic.rs::IntegerRun::prove_arithmetic`. That calls `crates/binary-jolt-verifier/src/bitz/prime/retry.rs::prove_planned` with a work budget of 131,072 (`crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzConfiguration::parameters`).
- The verifier's `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` replays under `crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::version`. That method replaces the budget with the shape's ZK cap, which `crates/binary-jolt-verifier/src/statement/integer.rs::CheckedInputs::with_zk_schedule` sets from the selected schedule.
- The selected schedule's cap comes from `crates/binary-jolt-verifier/src/bitz/plan/schedule/zk.rs::ZkInputs::provisional`, which reads `crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::zk_work_cap`: 160,000 with Xbigint. [S5, Planner and admission](zk-bitz.md#planner-and-admission) fixes that cap for the planner and for replay.

The native path already reads `PreparedInteger::version`, whose budget equals the default ZK cap. It agrees only because the two numbers happen to be equal.

The mismatch harms completeness and simulation. It does not cause a false acceptance. `crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new` refuses a schedule whose fixed work exceeds the prover's 131,072 with `PrimeError::WorkReservation`, although the verifier would accept it. The prover's retry loop also discards trials whose work falls between 131,072 and 160,000, so the honest distribution of the prime nonce is not the one that P4 simulates.

**Fix.** `ArithmeticShape::version` becomes the one place that applies the cap, and `BitzVersion::zk_work_cap` stays the one owner of the value.
- `ArithmeticShape::version` becomes public.
- `IntegerRun::prove_arithmetic` takes the shape and applies `ArithmeticShape::version` on both the native and the Xbigint path. The literal `&BitzVersion::XBIGINT` in `prove_bigint_logical` goes away.

The verifier needs no change: `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` and `verify_arithmetic_stream` already apply `ArithmeticShape::version`.

A clear shape has no ZK cap, so both sides keep 131,072 on clear Xbigint.

**Grinding sites.** None.

**Bytes and transcript.** The verifier and the transcript rules do not change. A kind-8 Xbigint proof from the honest prover can now take an earlier prime nonce, which changes the absorbed nonce bytes and every later draw: one whose trial needs between 131,072 and 160,000 units, which the prover discards today. A ZK Xbigint schedule with fixed work in that range now proves instead of failing. Kind-8 Xbigint fixtures whose trial lands in that range change. Clear Xbigint proofs keep every byte.

**Regression test, keep (b).** The test must run the crate-private Xbigint caller, because that caller holds the defect. A verifier unit test that passes `shape.version(...)` to `prove_planned` already passes on main. The test therefore goes in the tests module of `crates/binary-jolt-prover/src/bitz/front/arithmetic.rs`, or in a ZK integration test in `binary-jolt-zk-tests` that proves an Xbigint program under kind 8. It takes a ZK Xbigint shape whose schedule reserves fixed work between 131,073 and 160,000 units. It requires `IntegerRun::prove_bigint_logical` to prove and the verifier to accept. On main the prover refuses the same shape with `PrimeError::WorkReservation`. A case at 160,001 cannot detect the mismatch: both budgets refuse it, and normal schedule selection drops it before replay (`crates/binary-jolt-verifier/src/bitz/plan/schedule/zk.rs::fit`).

#### Fix 3. Truncate the source reads and reserve the padding IDs

**Defect.** The referees found it as P1-check4 "Finding 3, auxiliary and IDs".
- `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` gives the auxiliary source the logical geometry of `2^capacity_log` bits.
- The `TraceRead::Auxiliary` arm of `crates/binary-jolt-zk-verifier/src/opening.rs::Coordinates::read` weighs every bit of the `2^|row_point|` rows of 256 columns through `crates/binary-jolt-zk-verifier/src/opening.rs::tensor`.
- `Coordinates::padding` starts the auxiliary padding at `crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::AuxLayout::live_bits`.

When the live bits fall short of the rectangle, the read and the padding runs both weigh the bits between them. The same holds for advice below 256 bytes, which P1-check4 lists as "Finding 3, advice" and P1-check5 as F2: the `TraceRead::Advice` arm spans `max(A, 8 · 2^MIN_LOG_WORDS)` bytes (`crates/binary-jolt-verifier/src/advice/mod.rs::MIN_LOG_WORDS`), while `crates/binary-jolt-verifier/src/whir/lanes.rs::advice_padding_runs` starts at `8A` bits. `submit` also appends each padding equation as an anonymous `Form`, without an ID.

[S3, Checked equations and packing](zk-whir.md#checked-equations-and-packing) requires a reserved verifier ID `Padding(source ordinal, unit, start, m)` per run. It also says that "a user term or ID cannot name these spans, even with zero weight", and requires the verifier to reject overlap. The referees found no unsound acceptance, because the padding equations still force the overlapped bits to zero. The defect is that the code does not implement the system that P1 and P3 analyse.

**Scope.** Repeated live reads are in scope. Several reads may weigh the same live bits: at `A = 8`, `TraceRead::Advice` and `TraceRead::AdviceBytes` both read bits `[0, 64)`, the verifier registers both (in `crates/binary-jolt-verifier/src/verifier/openings.rs` and `crates/binary-jolt-verifier/src/stages/memory/prefix.rs`), and the advice cases in `crates/binary-jolt-zk-tests/tests/rejection.rs` require such proofs to verify. S3's prohibition stays as written for padding: no read and no user term may name a padding span, even with zero weight.

**Fix.** I chose to change the code and keep S3, as the referee recommends first.
- **Declared spans.** Each read declares the bit span of each source that it weighs. The declared span is the read's logical extent, not the support of its nonzero weights. At `A = 8`, `AdviceBytes` is one cell term whose upper 64 weights are zero, and its declared span is bits `[0, 64)`.
- **Truncated reads.** The auxiliary read declares and weighs bits `[0, b)` only, with `b` the live bits. The advice read declares and weighs bits `[0, 8A)`. Each read becomes a tensor term over the first `floor(b / 128)` cells, which `Term` already supports through `len`, plus single-bit weights on the `b mod 128` live bits of the last cell. Those weights are the same values `eq(c_7 ‖ v, x) · eq(c[0:7], j)` restricted to that cell.
- **Unchanged claims.** In an honest layout the bits past `b` are zero, so the reduction's claim value does not change. Against a cheating prover, S3's sampled padding checks, which already cover `[b, 128 · 2^μ)`, force those bits to zero except with S3's soundness error of `h/q_F` per run. Truncation does not change that argument.
- **Reserved IDs.** The joint list becomes typed. Each entry carries an `OpeningId`: a stage obligation (`ObligationId`), a residual equation (`Equation`) or a reserved `Padding { source, unit, start, len }`. Only `submit` constructs the padding variant, so no stage can name a padding span.
- **Disjointness check.** Before any draw, `submit` checks the declared spans within each source. Each read's span must be disjoint from every padding run, and the padding runs must be disjoint from each other. Reads may overlap each other. The check runs on the declared spans before the terms drop zero weights, so a read cannot reach into padding by giving those bits zero weight. An overlap is refused with a new typed `OpeningError::Overlap`. Truncation makes every current read pass.
- **S3 text.** The spec amends S3's "Physical padding" in one place: for the auxiliary source, the "imported logical bit extent" `b_main` is its live bits.

**Grinding sites.** None.

**Bytes and transcript.** Two kinds of kind-8 proofs change: those with a hiding auxiliary source whose live bits fall short of its rectangle, and advised proofs with `A < 256` bytes. Truncation drops only weights on bits that are zero in an honest witness. The joint draws stay the same, because the targets and their order do not change. S3's packing multiplies each weight `Q[i,k]` by the whole cell `X_i`, so what happens next depends on the cell:
- **Whole zero cells.** At `A = 16`, truncation drops 15 whole cells whose value is zero. Their contributions to `U_k` were already zero, so with the same inputs and seed `U_k`, `δ` and `A` stay the same.
- **Partially filled nonzero cells.** A dropped weight in a cell that also holds live nonzero bits changes `U_k`. At `A = 8` with the single advice byte `[1]`, cell 0 is `X = 1` and its bits 64 to 127 are zero. If the advice read gives bit 64 (row 0, column 64) joint weight 1, that term adds `α_64 · X = α_64` to `U_0` before truncation and nothing after it. The prover binds `U` before it draws `δ` and computes `A`, so `δ` and `A` can change too. A nonzero final auxiliary cell behaves the same way, for example cell 22 at 2,825 live bits.

So under fix 3 alone the joint draws stay the same, and the first bytes that may differ are those of `U`. The derived opening weights (`crates/binary-jolt-zk-verifier/src/opening.rs::Packed::claim`) and the WHIR opening messages after packing change as well. From there the transcript diverges, WHIR may sample different paths, and the proof length can change, as under fix 1. The wire ceiling does not change, because fix 3 adds no fields. The IDs are not absorbed.

**Rejection test, keep (e).** On main the padding equations already reject a nonzero bit at `b`, so a tampered-witness test would pass even if a read still reached into padding. The test therefore checks the spans directly, in `crates/binary-jolt-zk-verifier/src/opening/tests.rs`, on an auxiliary source of 2,825 live bits at `μ = 9`:
- the truncated auxiliary read weighs bit 2,824 and gives bit 2,825 no weight;
- the padding IDs come out in order, `Padding(source, Bit, 2825, 119)` then `Padding(source, Cell, 23, 489)`;
- an auxiliary read declared one bit too long, over `[0, 2826)`, that gives bit 2,825 an explicit zero weight, makes `submit` return `OpeningError::Overlap` before any draw, with the transcript in its state on entry. A check on nonzero weights alone would accept this read, so the test passes only if the check runs on declared spans.

#### Fix 4. Refuse an empty registration and name the producer

**Defect.** The referees found it as P1-check4 "Finding 9".
- Both `oblige_trace` implementations in `crates/binary-jolt-zk-verifier/src/rows.rs` (which PR 324 moves to `binary-jolt-verifier`'s `domain/masked.rs`) register an obligation under the last event on the tape. `Counting` does so only when the tape has a last event. `Recording` returns `Ok(())` when it has none.
- An obligation registered on an empty tape is therefore dropped from both the plan and the recording, with no error.
- `crates/binary-jolt-zk-common/src/rows.rs::ObligationId::next` numbers obligations by their position among those with the same last event. Two producers that register after one event are told apart only by their registration order.

The referees (P1-check4 and P1-check5) found no live empty-tape call among the 15 `oblige_trace` calls. The calls are in `crates/binary-jolt-verifier/src/verifier/openings.rs`, `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs`, `crates/binary-jolt-verifier/src/stages/memory/prefix.rs`, `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs`, `crates/binary-jolt-verifier/src/stages/memory/bytecode/stall.rs`, `crates/binary-jolt-verifier/src/stages/memory/bytecode/lookup.rs`, `crates/binary-jolt-verifier/src/stages/memory/records.rs`, `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs` and `crates/binary-jolt-verifier/src/bitz/bridge/bigint_record.rs`. So this is a defensive gap.

**Fix.**
- **Typed origin.** `crates/binary-jolt-verifier/src/domain.rs::StageDomain::oblige_trace` takes a typed `Origin`, one variant per kind of call site: trace columns, static face, advice columns, integer pads, auxiliary, stall lanes, halt endpoint, halt stall, halt face, advice prefix, advice bytes, record lanes and activity.
- **ID.** `ObligationId` becomes `(origin, event, ordinal)`. The ordinal counts earlier obligations with the same origin and event.
- **Empty tape.** Both domains refuse a registration on an empty tape with a new `RowError::EmptyTape`.
- **Clear domain.** It keeps its no-op.

[S2, Opening contract](zk-pads-and-residual.md#opening-contract) and the sentence of [S3, Checked equations and packing](zk-whir.md#checked-equations-and-packing) that says the trace read is "produced by the last tape event" then name the origin with the event.

**Grinding sites.** None.

**Bytes and transcript.** None. IDs are not serialized or absorbed, and the order of the list does not change.

**Rejection tests, keep (e).** These go in `domain/masked/tests.rs` of `binary-jolt-verifier`, where PR 324 moves today's `crates/binary-jolt-zk-verifier/src/rows/tests.rs`:
- Each domain refuses `oblige_trace` on an empty tape with `RowError::EmptyTape`.
- A recording that registers two origins after one event in the opposite order to the plan is refused with `RowError::Missing`.

### Invariants

| Invariant | Enforcement |
|---|---|
| Every padding draw group of the joint opening is its own phase, with a grind that covers its loss. | Fix 1's site rule and separator in `submit`, and its keep (e) test. |
| The prover and the verifier meter prime work under one version. | `ArithmeticShape::version` on both sides, and fix 2's keep (b) test. |
| No read's declared span meets a padding run, padding runs are pairwise disjoint, and no stage can name a padding span. Reads may share live bits. | `OpeningId`, the disjointness check on declared spans with `OpeningError::Overlap`, and fix 3's keep (e) test. |
| Every registered obligation reaches the plan with its producer. | `Origin`, `RowError::EmptyTape`, and fix 4's tests. |
| Clear proofs, keys, descriptors, sessions, clear goldens and release admission keep every byte. | `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes`, the clear wire fixtures and the [S7 comparisons](zk-formats.md#compatibility). |
| Epoch 1 stays, with `FORMAT_EPOCH = 1` and no new parameter row. | Kind 8 stays under `DescriptorPolicy::experimental()`. |

### Non-Goals

- The release pieces that the referees list as missing: certified auxiliary and join schedules, release admission of kind 8, the ZK grind audit, neutral filling of partial records and the joint certificate.
- A planner price for the auxiliary sites inside a certified trace row. P6's sampled rows will own those sites once release schedules exist.
- Any change to the clear Xbigint budget of 131,072 or to the ZK cap of 160,000.
- The S5 honest composite allowance and the sampler's product count (P4-check7 F4 and F5).

## Evaluation

### Acceptance Criteria

- [ ] Every auxiliary padding run with `h ≥ 2` grinds at `phase_bits(h)` and the length bound counts its nonce, every run with `h = 1` follows a phase separator, and a singleton run has neither.
- [ ] No prover path passes a literal `BitzVersion` to the prime sampler, and the prover applies `ArithmeticShape::version` as the verifier already does.
- [ ] The auxiliary and advice reads stop at the live bits, the joint list carries `OpeningId`, `submit` refuses a read that meets padding or overlapping padding runs before any draw, and repeated live reads such as `Advice` and `AdviceBytes` at `A = 8` still verify.
- [ ] `oblige_trace` takes an `Origin`, and an empty tape is refused in both domains.
- [ ] The new keep (b) and keep (e) tests pass. The `verifier`, `wire` and `tamper` suites and the ZK differential and rejection tests pass, with kind-8 fixtures regenerated where fixes 1 to 3 change them.
- [ ] Clear goldens, `registered_bytes` and the S7 table comparisons are unchanged, and the generated ZK tables keep their bytes and SHA-256 pins.

### Testing Strategy

Each fix section above names its new tests and their keep classes. Fixes 1 and 3 change kind-8 bytes, so their PRs regenerate the kind-8 differential fixtures. Fix 2 may change kind-8 Xbigint fixtures. CUDA needs no new coverage, because it still refuses hidden shapes. Fix 4 changes the `StageDomain` signature, so the 15 call sites must build. No CUDA crate implements `StageDomain` on main.

### Performance

- **Fix 1.** It adds at most two grinds to the prover, of at most 3 bits and `ceil(log2 μ)` bits (4 bits for `μ ≤ 16`), which is negligible. It raises the wire ceiling by at most 16 bytes. The actual proof length can move by more, because WHIR samples different paths.
- **Fix 2.** It can only shorten the prover's prime search.
- **Fix 3.** It splits two reads into one term and at most 127 single-bit weights, so verifier cost moves by well under 1%.
- **Fix 4.** No effect.

`binary-jolt-bench-prod` runs of a kind-8 BitZ program with `--zk` on both main and the fix's head should confirm no regression. A paired `--against … --zk` run proves the base arm in clear, so it cannot compare the two ZK provers: run each revision's executable with `--zk` on its own and compare the two results.

## Design

### Architecture

The fixes stay inside the files listed in each fix. Two fixes cross crates. Fix 2 makes `crates/binary-jolt-verifier/src/bitz/prepared.rs::ArithmeticShape::version` public for the prover's `crates/binary-jolt-prover/src/bitz/front/arithmetic.rs::IntegerRun::prove_arithmetic`. Fix 4 changes `StageDomain`, which the verifier defines and the ZK verifier implements. No new crate edge is needed, and the ZK dependency direction (`scripts/ci/check_zk_dependency_direction.py`) holds.

The proof obligations of [S1](zk-overview.md) move as follows:
- **P1:** fixes 1, 3 and 4.
- **P3:** fix 3, through the packing over spans that keep reads off the padding.
- **P4:** fixes 1 and 2.

Each obligation's statement is unchanged.

### Alternatives Considered

- **Fix 1 with priced auxiliary sites in the trace tables.** This would regenerate every BitZ trace table and still miss the realized run, which depends on the live bits. The runtime price is exact and follows PR 288.
- **Fix 1 with a shared trace grind.** P4-check7 shows that a three-bit grind cannot cover a cell run of loss 9.
- **Fix 2 with the verifier lowered to 131,072.** This would change the verifier, the priced schedules and the instance payload that `crates/binary-jolt-zk-verifier/src/entry/instance.rs::Inputs` binds. Raising the prover changes only the prover.
- **Fix 3 by revising S3 to allow overlap.** P1 and P3 would then need a priced proof of the overlap rule. Truncation costs fewer lines and keeps the analysed system.

## Documentation

When the fixes land, fold the auxiliary site rule into the book's zero-knowledge chapter (`docs/book/src/future/zero-knowledge.md`). Fold the reserved padding IDs and obligation origins in at design level. This spec amends:
- [S3, Checked equations and packing](zk-whir.md#checked-equations-and-packing): the auxiliary `b_main` and the origin of the trace read;
- [S3, Opening event order](zk-whir.md#opening-event-order): the phase separator before a zero-difficulty auxiliary run;
- [S2, Opening contract](zk-pads-and-residual.md#opening-contract): the origin in each obligation ID;
- [S3, Opening event order](zk-whir.md#opening-event-order), again: the experimental exception for the joined auxiliary difficulties;
- [S7, Opening sites](zk-formats.md#opening-sites): the phase separator row;
- [S5, Reduction to one column](zk-bitz.md#reduction-to-one-column): the auxiliary padding sites.

## Execution

Each fix is one PR. Each waits for the open integration PRs whose files it touches, so that those PRs need no rebase over byte changes.
1. **Fix 4: refuse empty registration and name producers.** It changes no bytes, so it lands first. Land it after PR 324 (stage replay), which moves `Counting` and `Recording` from `crates/binary-jolt-zk-verifier/src/rows.rs` to `binary-jolt-verifier`'s `domain/masked.rs`, their tests to `domain/masked/tests.rs`, and `ObligationId` to `domain/rows.rs`. Also land it after PR 323 (typed `Shape`), which edits five of the files with `oblige_trace` calls: `openings.rs`, `prefix.rs`, `bytecode/verify.rs`, `bytecode/stall.rs` and `records.rs`.
2. **Fix 2: one owner for the work cap.** It does not depend on fix 4. Land it after PR 323, which reworks `CheckedInputs` (`crates/binary-jolt-verifier/src/statement/integer.rs`) and so may move `with_zk_schedule`.
3. **Fix 1: grind the auxiliary padding runs.** Land it after PR 324, which rewrites `crates/binary-jolt-zk-verifier/src/entry.rs`, and after PR 321 (hiding WHIR prover). PR 321 changes `crates/binary-jolt-zk-prover/src/body.rs`, the prover side of `submit`, whose kind-8 bytes this fix changes.
4. **Fix 3: truncate reads and reserve the padding IDs.** It edits the same `Coordinates::padding` and `submit` as fix 1, so it lands after fix 1 and after PR 321.

PR 324's file moves above are from its head `e877663440`. PR 323 still has no file diff, so its files come from step 2 of [the integration spec](zk-integration.md#execution).

## References

- The referee reports P4-check7 ("Code findings": "F1, auxiliary padding", "Missed budget mismatch"), P1-check4 ("Code findings": "Finding 2", "Finding 3", "Finding 9") and P1-check5 (F2 and F9), against `f6f0828c70`.
- [S2](zk-pads-and-residual.md), [S3](zk-whir.md), [S5](zk-bitz.md), [S7](zk-formats.md) and [the integration spec](zk-integration.md).
- PR 288 (the kind-8 column grind) and PR 290 (separate phases within epoch 1).
