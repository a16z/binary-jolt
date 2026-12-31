# Spec: A ZK trace carry computed from the declared front

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | An engineering reviewer (draft for the project owner) |
| Created     | 2026-12-31                     |
| Status | proposed |
| PR          | [#318](https://github.com/a16z/binary-jolt/pull/318) |

## Summary

Each kind-8 private trace row stores one level-0 carry per carry mode, sheet count, Keccak flag and `log_T`. The hand formulas in `crates/binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry` set it, and `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::follows` derives it again to check the table. The formulas price a worst front: a Classes range of `(1+t) A_t` bits whatever the front reserves, the RV64I pads at the largest bytecode and RAM exponents, and an assumed allowance of 70 residual cells. They are not an upper bound. The search of the closed PR 285 found admitted fronts that need up to 232 more fields on public rows and up to 6,104 more on BitZ rows, and the entry refuses those fronts. They are not tight either: plain RV64I at `log_T = 22` carries 82,139 fields, and 47,104 of them hold a Classes range that it does not use. This spec scopes the Classes range to the declared hosted classes. It has the verifier count the exact need of the declared front and use it to select an entry of a table of fixed level-0 layouts per `log_T`. Every front of an entry carries exactly the entry's bound.

## Intent

### Goal

Both sides compute the need `carry_0` of a kind-8 Single from public inputs alone, take the first entry of the row's table whose bound `C_i` holds it, and lay out level 0 with exactly `C_i` carried fields. The unused cells are zero.

```text
carry_0 = ceil((W + A + J_bits) / 128) + G + I + R + 129
W       = 64 + n_bc + 2^t + (1 + t) · B
B       = max(2, pow2ceil(Σ_c B_c)) over the reserved Keccak, crossing and Xbigint classes, or 0 if none
```

The terms are these:
- `A` is the advice capacity in bytes of an advised genesis (the prefix column `z` of `A` bits), and 0 otherwise.
- `J_bits` is the integer pad bits of a BitZ front.
- `G + I + R` is the count of `crates/binary-jolt-zk-verifier/src/entry.rs::Front::plan` (through `Plan::private`): send pads, intermediate slots and residual cells.
- 129 is the bridge.

The shape cells and the bridge are formulas, and the rest is the count, which is exact for the declared front. Two parts of the count have closed forms that tests check:
- A committed program adds `515 + 2m + 4 [d_bc ≥ 2]` pads, where `m` is the key's image exponent and `d_bc` its bytecode chunk count; the formula is exact for `n_bc ≥ 2`.
- An advised genesis adds `3a + 3 + 257 + 2 max(5, a − 3)` pads with `a = log₂ A`, and the difference of the shape-cell ceilings with and without `A` (346 cells in all at 4 KiB).

### Invariants

| Invariant | Enforcement |
|---|---|
| **Hiding.** `carry_0`, the selected entry, the lane layout, every later level's carry, the joins and the length ceilings depend only on public inputs:<br>(a) the admitted row;<br>(b) the bound program or key, with its bytecode and image exponents and static geometry;<br>(c) the statement;<br>(d) the validated public header fields: `log_T`, `log_K_ram`, the reservations and an advised genesis's advice fields.<br>No live count, halt PC, advice length, proof byte or challenge reaches them. | `W`, `A` and `J_bits` read only public capacities and exponents ([S4](zk-hidden-shape.md), [S5](zk-bitz.md)). The counting pass runs over an all-zero body after a zero commitment, with a replay transcript that draws no challenge. Each send's length follows from degrees and round counts that the shape fixes. A test counts empty, sparse and full live activity at fixed capacities and requires equal carries (keep (c)). |
| **Fixed layout.** Every front of entry `i` carries `C_i` fields, so its layout, schedule and joins are the entry's. | One entry type that holds `C_i` and the schedule; `Coordinates::new` takes `C_i`. A test lays out a front at `C_(i−1) + 1` and one at `C_i` and requires the same lanes (keep (c)). |
| The count does not depend on the entry. | The counting pass frames each commitment with its Johnson samples only (every trace entry and every auxiliary source has a Johnson level 0) and binds no tree tags. Schedules, tags and joins are built after selection. |
| Each formula has one owner. The counting pass owns `G + I + R`, and the planner's generator owns the bounds and schedules. | The deletions below, and `follows` without a carry clause. |
| A need above the last bound is refused before any draw or proof allocation. | A typed `EntryError` on both sides, and a keep (e) test one cell above the last bound. |
| `Σ_c B_c > A_t` is refused with `EntryError::Classes`, with `A_t = max(2^(t−4), 64)`. | Unchanged in `Front::new`, and a keep (e) test at `A_t + 1` records. |
| Clear proofs, keys, descriptors, sessions, release admission and the clear planner tables keep every byte. | The [S7 comparisons](zk-formats.md#compatibility) and `crates/binary-jolt-prover/tests/proof_golden/compatibility.rs::registered_bytes`. |

### Non-Goals

- A closed form for the record-dependent pads. The record host, crossing, Keccak, Zbc, Xgf128 and BitZ terms stay a count.
- A larger Classes allowance, a new sheet rule or a new `μ`. "Committed sheets" in [S3](zk-whir.md#sizing-and-schedule-selection) is unchanged.
- Release admission of kind 8, CUDA hiding, and any change to `ZK_AUXILIARY_ROWS`.

## Evaluation

### Acceptance Criteria

- [ ] `Front::new` counts, selects the first entry with `C_i ≥ carry_0`, lays out level 0 at `C_i`, and refuses above the last bound with a typed error.
- [ ] The Classes range has `(1 + t) B` bits, and a front without hosted classes has none.
- [ ] At `t = 22` the record-free public RV64I front at `n_bc = 24` and `log_K_ram = 31` selects the entry of bound 35,889, down from today's 82,139.
- [ ] The kind-8 tables in `zk_schedule_generated.rs` have six keys (general, committed and advised, each on one or two sheets) instead of 20. Every entry passes `check_zk` at its fixed layout.
- [ ] Everything listed under Deletions is gone, with no caller left, and the S7 comparisons hold for every clear table, descriptor, session and Lean output.

### Testing Strategy

- **Kept.** The `verifier`, `wire` and `tamper` suites and the ZK differential and rejection tests in `binary-jolt-zk-tests` stay, with kind-8 fixtures regenerated.
- **Count equalities, keep (c).** For a record-free front the count's pads equal the closed form `G + I` of S3's "Ordinary layout", which moves into that test. The committed and advised differences equal the closed forms above for `n_bc ≥ 2`.
- **New tests.** The hiding and fixed-layout tests of the table (keep (c)), and the two refusals (keep (e)).
- **Bytes.** Only kind-8 bytes change. CUDA needs no new coverage, because it still refuses hidden shapes.

### Performance

These are estimates.
- **The record-free front at `t = 22`.** It has 32,769 shape cells for any `n_bc ≤ 64`. At `n_bc = 24` and `log_K_ram = 31` the count is 1,326 pads and 39 residual cells, a need of 34,263 (33,852 at `n_bc = 2`, `log_K_ram = 5`). It selects the rung 35,889 and carries 44% of today's 82,139. Plain RV64I and Zicclsm give the same counts.
- **Opening bytes.** At carry 35,889 the planner's opening model keeps every level's geometry (`(k, c, d) = (3, 20, 21)` at level 0). Level 0 takes 223 queries instead of 224, and the opening bytes fall from 223,094 to 222,618 (0.2%).
- **Prove and verify time.** The planner's prover model does not price private lanes. The 46,250 fewer carried fields are 0.55% of the `2^23` level-0 cells, so I expect at most a 1% prove gain over the 613 ms kind-8 median. The verify gain should be about 0.5 ms of 4.36 ms, the share of the measured 0.9 to 1.0 ms opening excess that the unused Classes cells cause. Paired `binary-jolt-bench-prod` runs, ZK against clear on the same commit, must confirm these numbers.
- **Cost of fixed layouts.** A front in entry `i` carries `C_i − carry_0 < C_i − C_(i−1)` unused fields. The largest needs that PR 285 counted, without scoping, take 8.5% of the `2^(t+1)` level-0 cells at `t = 16` (BitZ with Keccak), 1.9% at 19 and 1.03% to 1.17% from 22 to 31. A factor-2 ladder could therefore waste up to 8.5% at `t = 16` and above 1% at every `t ≥ 16`. The ladder below grows by `1/11` per rung, which bounds the waste at 0.77% at `t = 16`, 0.43% at 17 and 0.11% from 22.

## Design

### Architecture

**Scoped Classes range.** The columns `a, b_1, …, b_t` of the Classes range hold `B` bits each. The reserved classes fill the first `Σ_c B_c` bits of each column in increasing global ID, and the rest is zero, as today. A nonempty records host runs `log₂ B` rounds, and without a Keccak class its initial group has loss `log₂ B + 1`. The floor `B ≥ 2` keeps at least one round. Without a hosted class, `B = 0`, the front has no Classes range, and the records host already does not run. `B` reveals nothing beyond the header, because the capacities `B_c` are public. The refusal `Σ_c B_c > A_t` keeps `A_t` as the bound on records. At `t = 22`, scoping removes `23 · 2^18` bits, which is 47,104 cells, from a front without hosted classes. The 82,139 that the integration audit and [the integration spec](https://github.com/a16z/binary-jolt/pull/317) cite is today's table carry of every public row outside BitZ and Xkeccak. The audit's 35,035 is that carry minus the 47,104 cells, with the hand pads kept.

**Ladder.** The bounds of key `κ` at `t` need no admission and no front counter. They start at `C_0 = ceil((65 + 2^t)/128) + 129`, the shape cells and bridge of the smallest front of any key, and grow as `C_(j+1) = C_j + ceil(C_j / 11)`. At rung `j` the planner lays out level 0 at exactly `C_j` carried fields for each candidate geometry. It keeps a candidate only if the layout's actual extra rows `D − K` are within the `max_extra` of the D-limit test of [S3](zk-whir.md#sizing-and-schedule-selection) for that geometry and `A0`. It then certifies the cheapest kept candidate at that layout. The ladder ends at the first rung where no candidate fits, and the rung before it is the last entry. The verifier refuses a need above the last bound with a typed error. A layout in the next `ceil(C_last / 11)` fields might fit, but no rung certifies one. A key with no admitted front still gets its table. Each entry is its own layout, so entries are not merged.

**Order inside the entry.** These steps keep the length check before counting, as the integration spec requires:
1. Read and validate the public header fields.
2. Prepare the shape: the checked inputs, the BitZ arithmetic shape without its auxiliary schedule, and `B`.
3. Check the proof length against the row's pre-count ceiling. This is the largest ceiling over the entries of the key at `log_T`, from each entry's residual ceiling at `C_i`, its opening section and the stage allowance, which depends on no entry.
4. Count over the all-zero body of that allowance, with Johnson framing only.
5. Select the entry from `carry_0`, or refuse.
6. Build the trace schedule, the advice and auxiliary source schedules (the auxiliary takes the selected level-0 `k` and queries), the tree tags and the joins from the selected entry. Then check the selected entry's exact ceiling.
7. Record the stages against the counted plan, without counting again.

**Certification.** The planner certifies each entry at exactly the layout that every proof of the entry uses, so no claim about other carries is needed. The joins derived from an entry (`crates/binary-jolt-verifier/src/whir/synthetic_schedule.rs::Schedule::private_source` and the joined tail) are certified at the entry's trace layout, together with each static and source geometry that the key admits. Until the joint certificate generates join records, the experimental policy derives them as [S3, Joint entrance for several sources](zk-whir.md#joint-entrance-for-several-sources) states. The padding-bit run of a BitZ stream is certified at the most draws at which the integer pad bits may end, as today.

**Tables, descriptor and registration.** The five carry modes and the Keccak flag exist only to price different carries. Only two of them change anything else: the static join (committed rows need `k_0 = PRIVATE_STATIC_K`) and the advice padding run (advised rows). The 20 `ZK_*_ROWS` and `ZK_*_SITES` tables in `crates/binary-jolt-verifier/src/admission/descriptor/zk_schedule_generated.rs` become six tables of entries:
- `ZkTraceRow` loses `carry` and gains the bound.
- A record ID becomes `(set, role, mode, sheets, t, entry, level)`, and links name their neighbours by these IDs, so the one-sheet and two-sheet entries at one `t` stay distinct.

`ZK_SCHEDULE_VERSION` goes from 1 to 2 in the planner and the verifier. Neither the descriptor nor the registration gains a field. The bound program or key, the statement and the header bind every input of the carry, and the set stays 128, so the registration fixtures and `canonical_catalogue` stay green.

**Deletions.**
- The hand carry formulas: `crates/binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry`, `crates/binary-jolt-verifier/src/whir/lanes.rs::private_carry`, `crates/binary-jolt-verifier/src/whir/lanes.rs::front_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::committed_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::crossing_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::ACTIVITY_PADS`, `crates/binary-jolt-verifier/src/whir/lanes.rs::keccak_pads`, `crates/binary-jolt-verifier/src/whir/lanes.rs::bitz_pad_bits`, `crates/binary-jolt-verifier/src/whir/lanes.rs::advice_cells`, `crates/binary-jolt-verifier/src/whir/lanes.rs::PRICED_BYTECODE_EXPONENT`, and the host price `crates/binary-jolt-verifier/src/stages/memory/records.rs::pads`, which only they use.
- `crates/binary-jolt-verifier/src/whir/lanes.rs::CarryMode`, which the three-key enum replaces. `crates/binary-jolt-verifier/src/whir/lanes.rs::single_shape_bits` stays and takes `B`.
- The carry clause of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::follows`, the carry-only arms of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::carry_mode`, `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::keccak_rows` and the `carry` field of `crates/binary-jolt-verifier/src/admission/descriptor/component_map.rs::ZkTraceRow`.
- `crates/binary-jolt-planner/src/search.rs::search_private_row`, which the ladder search replaces, the carry modes and Keccak keys of `crates/binary-jolt-planner/src/search.rs::jobs`, and the carry-law text of `crates/binary-jolt-planner/src/report.rs::private_report` and `zk-johnson-schedules.md`.
- These tests serve only the hand formulas:
  - `crates/binary-jolt-zk-tests/tests/differential.rs::private_trace_carry_covers_the_front`, whose `A_t + 1` refusal check moves into its own test;
  - `crates/binary-jolt-verifier/src/admission/descriptor/tests.rs::front_pads_peak_at_the_admitted_maxima`;
  - `crates/binary-jolt-zk-tests/tests/differential.rs::binary_fronts_overrunning_the_carry_are_refused`, which the overrun test replaces.
- These tests change to read entries: `crates/binary-jolt-planner/src/search.rs::the_priced_shape_stream_covers_every_bytecode_size`, `crates/binary-jolt-verifier/src/admission/descriptor/tests.rs::the_admitted_zk_row_reads_its_private_schedule` and `crates/binary-jolt-verifier/src/admission/descriptor/tests.rs::experimental_routes_a_bitz_zk_row_to_its_selected_schedule`.
- The counter `count_carries` and `zk-carries.json` never reached main (PR 285 is closed), so nothing of them remains to delete.

**Bytes and approval.** Only kind-8 bytes change: the shape stream (its Classes width), the records host's rounds, the joint weights over the new layout, the schedules and the kind-8 fixtures. Clear proofs, keys, descriptors, sessions and release admission keep every byte. Kind 8 stays under `DescriptorPolicy::experimental()`, so the change stays in epoch 1 with `FORMAT_EPOCH = 1`, under the project owner's standing decision. It touches these proof obligations of [S1](zk-overview.md):
- **P1:** the records host's rounds and loss follow `B` instead of `A_t`, so the admitted tapes change. The statement is unchanged.
- **P2:** the simulator takes the entry and its fixed layout from public inputs, and the certified phase errors are those of the entry, including its derived joins.
- **P3:** the bridge cells start after the scoped shape cells. The statement is unchanged.
- **P5:** the selected entry joins the deterministic metadata that must be equal at equal public inputs, which is the hiding invariant above.
- **P6:** the certified domains range over entries.

P4 and P7 to P9 are unaffected.

### Alternatives Considered

- **A search for the largest front (PR 285).** It gives a lower bound only, at four hours per regeneration, and keeps the 47,104 unused cells.
- **A layout at each front's exact carry.** It wastes nothing, but the certificate is not monotone in the lane length. In the PR 318 review's `t = 25` example, one fewer carried field raises the fold error, so a certificate at the bound does not cover the carries below it.
- **A factor-2 ladder.** It halves the table, but it wastes up to 8.5% of level-0 cells at `t = 16` (see Performance).

## Documentation

When this spec lands, fold the carry, the fixed layouts per entry and the scoped Classes range into the book's ZK commitment chapter at design level, and the version change into [Formats and epochs](../docs/book/src/08-formats.md). This spec amends these sections:
- [S3, Public layout and one offset function](zk-whir.md#public-layout-and-one-offset-function), [S3, Sizing and schedule selection](zk-whir.md#sizing-and-schedule-selection) and [S3, Catalogue and certification](zk-whir.md#catalogue-and-certification), and it supersedes the fixed prices of S3's "Ordinary layout";
- [S4, Shape columns and check order](zk-hidden-shape.md#shape-columns-and-check-order);
- [S7, Catalogue and generators](zk-formats.md#catalogue-and-generators) and [S7, Compatibility](zk-formats.md#compatibility).

## Execution

This spec follows step 2 (the typed `Shape`) of [the integration spec](https://github.com/a16z/binary-jolt/pull/317). Step 5 (one WHIR path) can land before or after it. It is byte-changing work, kept separate from that spec's byte-preserving step 6, and it replaces step 6: there is no hand carry left for the generator to own.
1. **Count before selection.** Reorder `Front::new` as above with the old tables, each of which has one entry per `log_T`, and require that the old carry holds `carry_0`. Bytes are unchanged at this step.
2. **Scoped Classes range.** Size the Classes range and the records host by `B`. This changes kind-8 bytes.
3. **Entry tables.** Add the ladder search and the six keys, and bump `ZK_SCHEDULE_VERSION`. Regenerate `zk-johnson-schedules.json`, `zk-schedule-records.json`, the verifier data manifest and `zk_schedule_generated.rs`, and refresh the three catalogue pins in `scripts/binary-jolt-epoch-artifacts.json`. Delete everything under Deletions, then run the S7 comparisons.

## References

- [S3, Hiding commitments and joint openings with ZkWhir](zk-whir.md), [S4](zk-hidden-shape.md), [S5](zk-bitz.md) and [S7](zk-formats.md).
- The integration spec, [PR 317](https://github.com/a16z/binary-jolt/pull/317), and the closed counter, [PR 285](https://github.com/a16z/binary-jolt/pull/285).
