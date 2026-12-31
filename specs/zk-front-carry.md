# Spec: A ZK trace carry computed from the declared front

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | An engineering reviewer (draft for the project owner) |
| Created     | 2026-12-31                     |
| Status | proposed |
| PR          | [#318](https://github.com/a16z/binary-jolt/pull/318) |

## Summary

Each kind-8 private trace row stores one level-0 carry per carry mode, sheet count, Keccak flag and `log_T`. The hand formulas in `crates/binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry` set it, and `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::follows` derives it again to check the table. The formulas price a worst front: a Classes range of `(1+t) A_t` bits whatever the front reserves, the RV64I pads at the largest bytecode and RAM exponents, and an assumed allowance of 70 residual cells. They are not an upper bound. The search of the closed PR 285 found admitted fronts that need up to 232 more fields on public rows and about 6,100 more on BitZ rows, and the entry refuses those fronts. They are not tight either: plain RV64I at `log_T = 22` carries 82,139 fields, and 47,104 of them hold a Classes range that it does not use. This spec has the verifier compute the carry of each kind-8 proof as the exact need of the declared front. It scopes the Classes range to the declared hosted classes and selects the level-0 schedule from a short table of carry bounds per `log_T`.

## Intent

### Goal

Both sides compute the level-0 carry of a kind-8 Single from public inputs alone, and take the level-0 schedule from the first entry of the row's table whose bound holds that carry.

The carry of a front at `t = log_T` is

```text
carry_0 = ceil((W + A + J_bits) / 128) + G + I + R + 129
W       = 64 + n_bc + 2^t + (1 + t) · B
B       = pow2ceil(Σ_c B_c) over the reserved Keccak, crossing and Xbigint classes, or 0 if none
```

The terms are these:
- `A` is the advice capacity in bytes of an advised genesis (the prefix column `z` of `A` bits), and 0 otherwise.
- `J_bits` is the integer pad bits of a BitZ front.
- `G + I + R` is the count that the counting pass (`crates/binary-jolt-zk-verifier/src/entry.rs::Front::plan`, through `Plan::private`) returns for the declared front: send pads, intermediate slots and residual cells.
- 129 is the bridge.

The shape cells and the bridge are formulas. The rest is the count, which is exact for the declared front. Two parts of the count have closed forms. A committed program adds `515 + 2m + 4 [d_bc ≥ 2]` pads, where `m` is the key's image exponent and `d_bc` its bytecode chunk count; the formula is exact for `n_bc ≥ 2`. An advised genesis adds `3a + 3 + 257 + 2 max(5, a − 3)` pads with `a = log₂ A`, besides its `A/128` shape cells (346 cells at 4 KiB). These closed forms are checks on the count, not a second owner.

### Invariants

| Invariant | Enforcement |
|---|---|
| **Hiding.** The carry, the selected entry, the lane layout, every later level's carry and the proof length ceiling are functions of the admitted row, the statement, the shape `(log_T, log_K_ram)` and the declared reservations. No live count, halt PC, advice length, proof byte or challenge reaches them. | `W`, `A` and `J_bits` read only public capacities and exponents ([S4](zk-hidden-shape.md), [S5](zk-bitz.md)). The counting pass runs over an all-zero body after a zero commitment, with a replay transcript that draws no challenge. Each send's length follows from degrees and round counts that the shape fixes. A test counts empty, sparse and full live activity at fixed capacities and requires equal carries (keep (c)). |
| The count does not depend on the entry it selects. | The counting pass reads only the level-0 kind from the trace schedule (all entries are Johnson), and `Front::new` reads only the row's set and suite before it selects an entry. The type that `Front::new` holds before selection has no carry. A test counts one front under two entries of different bounds (keep (c)). |
| Each formula has one owner. The counting pass owns `G + I + R`. The planner's generator owns the bounds and schedules. The verifier reads the table without deriving a carry for it. | The deletions below, and `follows` without a carry clause. |
| A front whose carry exceeds the row's last bound is refused before any draw or proof allocation. | A typed `EntryError` on both sides; a keep (e) test one cell above the last bound. |
| `Σ_c B_c > A_t` is refused with `EntryError::Classes`, with `A_t = max(2^(t−4), 64)`. | Unchanged, in `Front::new`. |
| Clear proofs, keys, descriptors, sessions, release admission and the clear planner tables keep every byte. | The [S7 comparisons](zk-formats.md#compatibility) and `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes`. |

### Non-Goals

- A closed form for the record-dependent pads. The record host, crossing, Keccak, Zbc, Xgf128 and BitZ terms stay a count.
- A larger Classes allowance, a new sheet rule or a new `μ`. "Committed sheets" in [S3](zk-whir.md#sizing-and-schedule-selection) is unchanged.
- Release admission of kind 8, CUDA hiding, and any change to the auxiliary rows `ZK_AUXILIARY_ROWS`.

## Evaluation

### Acceptance Criteria

- [ ] `Front::new` computes `carry_0` as above, selects the first entry whose bound holds it, and refuses above the last bound with a typed error.
- [ ] The Classes range has `(1 + t) B` bits, and a front without hosted classes has none.
- [ ] At `t = 22` the record-free public RV64I front at `n_bc = 24` and `log_K_ram = 31` carries 34,263 fields (see Performance), down from 82,139.
- [ ] The kind-8 tables in `zk_schedule_generated.rs` have six keys (general, committed and advised, each on one or two sheets) instead of 20, and every entry passes `check_zk`.
- [ ] Everything listed under Deletions is gone, with no caller left.
- [ ] The S7 comparisons hold for every clear table, descriptor, session and Lean output.

### Testing Strategy

- **Kept.** The `verifier`, `wire` and `tamper` suites and the ZK differential and rejection tests in `binary-jolt-zk-tests` stay, with kind-8 fixtures regenerated.
- **Count equalities, keep (c).** For a record-free front, the count's pads equal the closed form `G + I` of S3's "Ordinary layout", which moves into that test as its expected value. The committed and advised differences equal the closed forms above for `n_bc ≥ 2`.
- **New tests.** The two hiding tests of the table above (keep (c)), and the overrun refusal (keep (e)).
- **Planner, keep (c).** At `log_T ≤ 16` the planner evaluates each entry's certificate at every distinct lane length below its bound.
- **Bytes.** Only kind-8 bytes change: the shape stream, weights, schedules and fixtures. CUDA needs no new coverage, because it still refuses hidden shapes.

### Performance

These are estimates. At `t = 22` the record-free public RV64I front has 32,769 shape cells (for any `n_bc ≤ 64`). At `n_bc = 24` and `log_K_ram = 31` the counting pass gives 1,326 pads and 39 residual cells, so the front carries 34,263 fields, 42% of today's 82,139 (at `n_bc = 2` and `log_K_ram = 5` it carries 33,852). Plain RV64I and Zicclsm give the same counts, and the pads equal the closed form `G + I`. At both carries the planner's opening model keeps every level's geometry, with `(k, c, d) = (3, 20, 21)` at level 0. Level 0 takes 222 queries instead of 224, and the opening bytes fall from 223,093 to 222,142 (0.4%). The planner's prover model does not price private lanes, so the prove change follows from the lane length: the 47,876 fewer carried fields are 0.6% of the `2^23` level-0 cells. At `log_T = 22` I therefore expect at most a 1% prove gain over the 613 ms kind-8 median, from the carry walks of the private opening. The verify gain should be about 0.5 ms of 4.36 ms, which is the share of the measured 0.9 to 1.0 ms opening excess that the unused Classes cells cause. Paired `binary-jolt-bench-prod` runs, ZK against clear on the same commit, must confirm these numbers.

## Design

### Architecture

**Scoped Classes range.** The columns `a, b_1, …, b_t` of the Classes range hold `B` bits each, and the records host runs `log₂ B` rounds over them. The reserved classes fill the first `Σ_c B_c` bits of each column in increasing global ID, and the rest is zero, as today. When no hosted class is reserved, `B = 0` and the front has no Classes range; it already runs no records host. The host's pads now depend on `B`. This is harmless because `B` is public, and the carry is per front, so no row has to price the largest `B`. The refusal `Σ_c B_c > A_t` keeps `A_t` as the bound on records. At `t = 22`, scoping removes `23 · 2^18` bits, which is 47,104 cells, from a front without hosted classes. The 82,139 that the integration audit and [the integration spec](https://github.com/a16z/binary-jolt/pull/317) cite is today's table carry of every public row outside BitZ and Xkeccak, at any configuration. The audit's 35,035 is that carry minus the 47,104 cells, with the hand pads kept. The exact count of the record-free front above gives 34,263. PR 285's search found 82,347 as the largest need of an admitted public front under the unscoped range.

**Schedule selection.** A row's table lists, for each `log_T`, entries `(C_i, schedule_i)` with increasing bounds `C_i`. The verifier takes the first entry with `C_i ≥ carry_0`. The planner builds the entries as follows:
1. It starts at `C_min`, the carry of the smallest admitted front of the key at that `log_T`.
2. It searches the winning schedule at each bound of the ladder `C_min · 2^j`, up to the fit limit of level 0 at `μ`. That limit is the largest carry with `max_extra ≥ 0` in the D-limit test of [S3](zk-whir.md#sizing-and-schedule-selection).
3. It merges consecutive ladder bounds that have the same winner into one entry.

Each front therefore takes a schedule certified at a bound less than twice its carry. A key needs at most `log₂(limit / C_min)` searches per `log_T`, and the generator reports the entry count. Merging compares the whole schedule, not only the geometry: at `t = 22` the planner keeps `(k, c, d)` from 33,852 to 82,347 carried fields but changes the level-0 queries and fold grinding bits between 34,263 and 35,035.

**Certification.** The planner certifies each entry at its bound. At fixed `(k, c, d, q)`, a smaller carry gives a lane length `D` no larger than the bound's. Every error term that the certificate reads (the Johnson list size, the fold and query errors, and the grinding targets) is non-decreasing in `D`, and the fit `D + k < n` holds below the bound if it holds at the bound. So the certificate at `C_i` covers every carry of the entry. The planner test above checks this claim exhaustively where it is cheap. Padding-run sites are certified at the most draws that any front of the entry gives, as BitZ rows are today. The S7 comparisons keep every clear table identical. The kind-8 tables change, and `check_zk` certifies them.

**Tables, descriptor and registration.** The five carry modes and the Keccak flag exist only to price different carries. Only two of them change anything else: the static join (committed rows need `k_0 = PRIVATE_STATIC_K`) and the advice padding run (advised rows). The 20 `ZK_*_ROWS` and `ZK_*_SITES` tables in `crates/binary-jolt-verifier/src/admission/descriptor/zk_schedule_generated.rs` become six tables of entries:
- `ZkTraceRow` loses `carry` and gains the bound.
- Sites are keyed by `(log_T, entry, level)`.
- A record ID becomes `(set, role, mode, t, entry, level)`.

`ZK_SCHEDULE_VERSION` goes from 1 to 2 in the planner and the verifier. Neither the descriptor nor the registration gains a field. Statement and reservations already bind every input of the carry, and the set stays 128, so the registration fixtures and `canonical_catalogue` stay green.

**Deletions.**
- The hand carry formulas: `crates/binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry`, `crates/binary-jolt-verifier/src/whir/lanes.rs::private_carry`, `crates/binary-jolt-verifier/src/whir/lanes.rs::front_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::committed_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::crossing_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::ACTIVITY_PADS`, `crates/binary-jolt-verifier/src/whir/lanes.rs::keccak_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::bitz_pad_bits`, `crates/binary-jolt-verifier/src/whir/lanes.rs::advice_cells`, `crates/binary-jolt-verifier/src/whir/lanes.rs::PRICED_BYTECODE_EXPONENT`.
- `crates/binary-jolt-verifier/src/whir/lanes.rs::CarryMode`, which the three-key enum replaces. `crates/binary-jolt-verifier/src/whir/lanes.rs::single_shape_bits` stays and takes the scoped width.
- The carry clause of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::follows`, the carry-only arms of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::carry_mode` and the `carry` field of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::ZkTraceRow`.
- `crates/binary-jolt-planner/src/search.rs::search_private_row`, which the entry search replaces, and the carry modes and Keccak keys of `crates/binary-jolt-planner/src/search.rs::jobs`.
- The carry-law text of `crates/binary-jolt-planner/src/report.rs::private_report` and of `zk-johnson-schedules.md`.
- The tests that serve only the hand formulas: `crates/binary-jolt-zk-tests/tests/differential.rs::private_trace_carry_covers_the_front`, `crates/binary-jolt-verifier/src/admission/descriptor/tests.rs::front_pads_peak_at_the_admitted_maxima`, and `crates/binary-jolt-zk-tests/tests/differential.rs::binary_fronts_overrunning_the_carry_are_refused`, which the overrun test replaces.
- 14 of the 20 kind-8 table pairs in `zk_schedule_generated.rs`.
- The counter `count_carries` and `zk-carries.json` never reached main (PR 285 is closed), so nothing of them remains to delete.

**Bytes and approval.** Only kind-8 bytes change: the shape stream (its Classes width), the joint weights over the new layout, the schedules and the kind-8 fixtures. Clear proofs, keys, descriptors, sessions and release admission keep every byte. Kind 8 stays under `DescriptorPolicy::experimental()`, so the change stays in epoch 1 with `FORMAT_EPOCH = 1`, under the project owner's standing decision. The change touches these proof obligations of [S1](zk-overview.md):
- **P1:** the records host's rounds follow `B` instead of `A_t`, so the admitted tapes change. The statement is unchanged.
- **P2:** the simulator takes the carry and entry from public inputs, and the certified phase errors are per entry.
- **P3:** the bridge cells start after the scoped shape cells. The statement is unchanged.
- **P5:** the carry and entry join the deterministic metadata that must be equal at equal public inputs, which is the hiding invariant above.
- **P6:** the certified domains range over entries.

P4 and P7 to P9 are unaffected.

### Alternatives Considered

- **A search for the largest front (PR 285).** It gives a lower bound only, at four hours per regeneration, and keeps the 47,104 unused cells.
- **A closed form for every pad.** The BitZ, Keccak and family terms show no simple law. The PR 285 data drop at several exponents, and the hand formulas missed by up to about 6,100 fields.
- **One schedule certified at the fit limit.** It needs no table, but it prices every front at the largest carry level 0 can hold, which costs bytes and grinding on small fronts.

## Documentation

When this spec lands, fold the carry and the scoped Classes range into the book's ZK commitment chapter at design level, and the version change into [Formats and epochs](../docs/book/src/08-formats.md). This spec amends three sections of [S3](zk-whir.md): [Public layout and one offset function](zk-whir.md#public-layout-and-one-offset-function), [Sizing and schedule selection](zk-whir.md#sizing-and-schedule-selection) and [Catalogue and certification](zk-whir.md#catalogue-and-certification). It also amends two sections of [S7](zk-formats.md): [Catalogue and generators](zk-formats.md#catalogue-and-generators) and [Compatibility](zk-formats.md#compatibility).

## Execution

This spec follows step 2 (the typed `Shape`) of [the integration spec](https://github.com/a16z/binary-jolt/pull/317) and replaces that spec's step 6 (one owner for the carry and schedule tables). Step 6 would make the generator own the hand carries, and this spec deletes them instead. Step 5 (one WHIR path) can land before or after it. The steps of this spec:

1. **Carry at entry.** Split `Front::new` into a carry-free part and the entry selection. Compute `carry_0` from the count, and pass the count to `Coordinates::new` unchanged. While the old tables remain, select their single entry and require that `carry_0` is at most its carry. Bytes are unchanged at this step.
2. **Scoped Classes range.** Size the records host and the Classes range by `B`. This changes kind-8 bytes.
3. **Entry tables.** Add the planner's entry search and the six keys, bump `ZK_SCHEDULE_VERSION`, regenerate `zk_schedule_generated.rs` and refresh its pin in `scripts/binary-jolt-epoch-artifacts.json`. Delete everything under Deletions, then run the S7 comparisons.

## References

- [S3, Hiding commitments and joint openings with ZkWhir](zk-whir.md), [S4](zk-hidden-shape.md), [S5](zk-bitz.md) and [S7](zk-formats.md).
- The integration spec, [PR 317](https://github.com/a16z/binary-jolt/pull/317), and the closed counter, [PR 285](https://github.com/a16z/binary-jolt/pull/285).
