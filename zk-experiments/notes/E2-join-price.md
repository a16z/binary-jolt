# E2. Cost of joining a native mask table to the trace

> Planner comparison of native mask openings. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `8d6120c0b9a`, separate from this branch.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

The offline planner prices the cheapest tested native joins at **56,573 extra bytes for 4,096 cells and 57,827 for 8,192 cells** at `log_T = 22`, far above the earlier estimate of 3–6 KiB in [report 07](07-consult-end-state.md).
Opening those masks independently costs 27,671 and 29,957 bytes under auxiliary set 10.
The selector prefers two recursions in all six set-10 comparisons, and even the cheapest forced joins open every leaf of the tail.
With salts, the joined openings add 63,292 and 64,546 bytes over the unsalted trace at 22, excluding the initial mask commitment.
These are expected opening costs computed by running the current planner. I measured no serialized ZK proof.

## Expected bytes

### Release trace alone and joined with an auxiliary set-10 mask

All prices and differences below come from the test run on `dcd01151f8`. I rounded each result to the nearest byte after computing it. The sizes and set IDs are inputs. “Join” always means the cheapest slice join, even when the selector chose two recursions. The first delta compares unsalted openings. The last two compare the salted join to the salted and unsalted trace, respectively.

| `log_T` | Trace alone | Salts | With salts |
| ---: | ---: | ---: | ---: |
| 20 | 241,663 | 5,290 | 246,953 |
| 22 | 264,917 | 5,071 | 269,988 |
| 24 | 292,514 | 5,487 | 298,002 |

| `log_T` | Cells | Join | Δ vs trace | Salts | With salts | Δ vs salted trace | Δ vs clear trace |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 4,096 | 292,377 | 50,714 | 6,569 | 298,947 | 51,994 | 57,284 |
| 20 | 8,192 | 293,921 | 52,258 | 6,570 | 300,491 | 53,538 | 58,828 |
| 22 | 4,096 | 321,491 | 56,573 | 6,718 | 328,209 | 58,221 | 63,292 |
| 22 | 8,192 | 322,745 | 57,827 | 6,719 | 329,463 | 59,475 | 64,546 |
| 24 | 4,096 | 324,751 | 32,237 | 6,255 | 331,007 | 33,005 | 38,492 |
| 24 | 8,192 | 332,806 | 40,292 | 6,479 | 339,286 | 41,284 | 46,771 |

### Standalone mask openings

All six opening prices reproduce [report 09](09-plan-eng-review.md), section 8. Add the standalone opening to the trace price for two independent openings. The last column gives the separate mask commitment, which both strategies need.

| Mask set | Cells | Opening | Salts | With salts | Root + samples |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4,096 | 42,915 | 993 | 43,908 | 64 |
| 4 | 8,192 | 45,959 | 969 | 46,928 | 64 |
| 5 | 4,096 | 133,525 | 4,096 | 137,621 | 32 |
| 5 | 8,192 | 118,586 | 3,360 | 121,945 | 64 |
| 10 | 4,096 | 27,671 | 496 | 28,166 | 64 |
| 10 | 8,192 | 29,957 | 480 | 30,437 | 64 |

### Other second tables with the same set-5 trace

For set 5, both sources use the release parameter set. The static control uses the existing trusted program table at the same size. It has no private mask commitment. The selector preferred two recursions in every case except the set-5 join at `log_T = 24` with 4,096 cells. That mask opens all 256 leaves.

| Second table | Cells | `log_T` | Join | Δ vs trace | Salts | With salts |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Set 4 | 4,096 | 20 | 298,306 | 56,643 | 7,002 | 305,308 |
| Set 4 | 4,096 | 22 | 329,174 | 64,257 | 6,429 | 335,604 |
| Set 4 | 4,096 | 24 | 355,494 | 62,980 | 7,264 | 362,758 |
| Set 4 | 8,192 | 20 | 299,577 | 57,914 | 6,977 | 306,555 |
| Set 4 | 8,192 | 22 | 328,473 | 63,556 | 6,373 | 334,846 |
| Set 4 | 8,192 | 24 | 357,452 | 64,938 | 6,936 | 364,388 |
| Set 5 | 4,096 | 20 | 379,199 | 137,536 | 9,212 | 388,412 |
| Set 5 | 4,096 | 22 | 403,192 | 138,275 | 9,023 | 412,216 |
| Set 5 | 4,096 | 24 | 425,668 | 133,154 | 9,392 | 435,060 |
| Set 5 | 8,192 | 20 | 384,903 | 143,240 | 8,949 | 393,852 |
| Set 5 | 8,192 | 22 | 409,659 | 144,741 | 8,713 | 418,371 |
| Set 5 | 8,192 | 24 | 433,170 | 140,656 | 9,042 | 442,213 |
| Static | 4,096 | 20 | 281,456 | 39,793 | 6,459 | 287,915 |
| Static | 4,096 | 22 | 312,586 | 47,669 | 6,644 | 319,231 |
| Static | 4,096 | 24 | 324,776 | 32,261 | 6,406 | 331,181 |
| Static | 8,192 | 20 | 283,093 | 41,430 | 6,467 | 289,560 |
| Static | 8,192 | 22 | 313,902 | 48,985 | 6,650 | 320,552 |
| Static | 8,192 | 24 | 334,406 | 41,891 | 6,666 | 341,072 |

### Cost of the set-10 joins

The trace entrance is numbered from one. Every mask enters at its first level. Prefixes include both sources through their entrance folds, with earlier queries, overflow and count words. The two query columns include the entrance leaves and their Merkle paths. The tail includes its own nonces. The remaining nonces cover the bridge, prefixes and join.

| `log_T` | Cells | Trace entrance | Draws | Prefixes | Trace queries | Mask queries | Join root + samples | Tail | Other nonces |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 4,096 | 3 | 48 | 221,492 | 16,186 | 37,680 | 32 | 16,945 | 42 |
| 20 | 8,192 | 3 | 48 | 221,492 | 16,186 | 39,223 | 32 | 16,945 | 43 |
| 22 | 4,096 | 3 | 39 | 235,782 | 21,017 | 30,995 | 32 | 33,618 | 47 |
| 22 | 8,192 | 3 | 39 | 235,782 | 21,017 | 32,248 | 32 | 33,618 | 48 |
| 24 | 4,096 | 4 | 31 | 274,058 | 17,040 | 24,972 | 32 | 8,592 | 57 |
| 24 | 8,192 | 4 | 30 | 274,058 | 16,537 | 25,176 | 32 | 16,945 | 58 |

At 22 the common draw requires 39 positions on each side. The standalone masks need only 31 and 30 draws. Each distinct mask leaf contains 32 field elements, or 512 bytes. For 4,096 cells the expected leaf payload is 19,956 bytes, leaving about 11,039 bytes for paths within the rounded query cost. The set-1 tail opens all 64 leaves and sends a final message. Sharing that tail does not offset the extra queries and closing cost.

## Method and assumptions

- **Geometry.** I assumed one sheet and used planner `t = log_T`. For more sheets, `crates/binary-jolt-verifier/src/statement.rs::check_row_exponent` adds `log_sheets`. Each native GF(2^128) cell occupies one 16-byte coefficient. Since `crates/binary-jolt-planner/src/row.rs::RowId::mu` gives `mu = t + 1`, the two masks use `t = 11, 12`. I assumed no other roots, extra padding or bridge messages.
- **Schedules.** In `crates/binary-jolt-planner/src/`, `search.rs::search_row` minimizes expected bytes, then grinding bits. The test in `join/e2.rs::mask_join_prices` rebuilds the checked-in choices from `scripts/binary_jolt_johnson_schedules.json` through `certificate.rs::check_trace` and `certificate.rs::check_static`. It checks the six reference prices and reconciles every join with its components. It does not rerun the geometry search.
- **Second commitment.** The verifier currently joins the trace with a trusted static program table. I substituted a prover-made row in memory, keeping its own folds, overflow and sampling rules. I assumed one shared bridge, checked that the trace bridge bits cover the second row’s individual requirement, and used `join.rs::tail_body` for the second recursion after that bridge. This preserves its terminal closing site. The selector’s two recursions share a bridge, whereas two independent openings each include a bridge. The test assumes no extra price for the general linear weight. Set 10 is only a hypothetical second source.
- **Selection.** `join.rs::committed_openings` normally enumerates trace and static pairs. I called its inner `join.rs::select` on the requested pairs. It keeps set 5 as the sole trace source through `join.rs::trace_sources`, tries every entrance pair and trace-role tail, and compares candidates that pass its phase checks. It adds 5 framing bytes for a join or 9 for two recursions when ranking them, then breaks ties by grinding bits. I used the selected join or the best forced join and priced it with `join.rs::join`. Neither the reported opening prices nor the review’s standalone figures include external framing or initial commitments. Add 64 bytes for the trace root and its two samples if counting commitments, plus the mask commitment shown above, following `crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::canonical_length`. I excluded parameter prefixes.
- **Join.** In `crates/binary-jolt-verifier/src/whir/verify/`, `join.rs::WhirBits::committed_with_selection` checks the schedules and shared bridge. In `join.rs::WhirBits::joined` the verifier folds both sources up to their entrances, reads the new 32-byte root and any out-of-domain answers, then projects a common draw onto both trees. Each tree needs its own leaves and authentication paths. The verifier batches both residual claims and the query answers into one tail on `max(c_trace, c_mask) + 1` variables. A Johnson root adds two 16-byte samples. An exact root adds none.
- **Salts.** I added 16 bytes per distinct opened leaf in every tree, including the prefixes, both entrances and the tail, without reselecting. For `q` uniform draws with replacement from `n` leaves the expected count is `n × (1 − (1 − 1/n)^q)`. A full opening counts all `n`. The entrance uses the common draw count only for sampled levels. This follows `crates/binary-jolt-planner/src/cost.rs::query_bytes`, which rounds up each level’s combined expected payload and sibling digests. I counted no salt for a sibling digest, a sample answer or a final message. The static control applies the same hypothetical charge to both trees.

### Reproduction and checks

I ran these commands from the repository root. The full suite output contains the final prices, with comparisons printed to three decimal places. The focused run produced the same prices before I added the `tail_all` output field. I corrected digit separators after the first Clippy run and reran it.

```sh
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate mask_join_prices
rustfmt --edition 2021 --check crates/binary-jolt-planner/src/join.rs
cargo clippy --locked -q -p binary-jolt-planner --all-targets -- -D warnings
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate
git diff --quiet HEAD -- scripts crates/binary-jolt-verifier/src/whir crates/binary-jolt-planner/data
cargo check --locked -q -p binary-jolt-planner --all-targets
git diff --check HEAD
git status --short --untracked-files=all
```

Nextest reported 43 passes and no skips, including all 42 existing tests. In particular, `crates/binary-jolt-planner/src/rust_table.rs::tests::committed_table_is_current` recomputed the original selections and compared their text with the checked-in table. The default-source test also passed. The formatting, Clippy, all-targets and shell checks passed. I ran the shell checks and Git status in the terminal. Git showed only the test module declaration, its new file and this report, with no generated changes.

## Limits

I did not build a native-mask verifier, certify the joint bridge or second commit phase, or measure a whole proof, timing, variance or worst-case bytes. The planner uses expected variable-length nonces and per-level count words (`crates/binary-jolt-planner/src/cost.rs::nonce_bytes`, `crates/binary-jolt-planner/src/phases.rs::fixed_part`). The execution stream reads an 8-byte word per positive site and derives leaf and sibling counts from positions (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`, `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints`). The tables preserve the planner’s convention for comparison with the review.

I omitted seed coefficients, masked rounds and the base-case mask. Extra coefficients increase the degree bound. At fixed domain and grinding budget, a higher agreement bound can increase query counts, leaf bytes and salts. A larger domain can lengthen paths. These effects can raise trace, standalone and joined prices, including the tail. New schedules can change the number of folds, samples and distinct leaves in either direction. The sign of the change in the join delta is unknown. Excluding full openings alone can only increase or preserve the minimum on this fixed grid, or leave no candidate.

## Changes for the plan and S3

Remove the 3–6 KiB estimate and make mask placement a decision before M5-4. Keep independent set-10 openings as a cost comparison. At 22, adding the trace salts, an independently salted mask and its commitment gives computed increments of 33,301 and 35,571 bytes. For scale, the [10% cap](../../specs/zk-overview.md#performance) would allow 33,501 whole bytes on the 335,016-byte production example in [report 09](09-plan-eng-review.md). That example uses a different configuration and cannot establish a pass or failure for the first public row.

Require S3 to price a design that avoids opening every leaf on private levels. At M5, rerun selection with seed-aware degrees, compare alternative placements on matched clear and ZK fixtures, and reconcile the full serialized sizes before claiming the budget.

RESULT: changes-plan, set-10 joins cost more than independent openings and their cheapest tails open every leaf.
