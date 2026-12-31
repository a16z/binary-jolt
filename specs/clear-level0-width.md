# Spec: Narrower level-0 leaves in clear trace openings

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Z161 investigation (draft for review) |
| Created     | 2026-12-31                     |
| Status | proposed |
| PR          | [#314](https://github.com/a16z/binary-jolt/pull/314) |

## Summary

Every clear trace opening uses the widest level-0 leaf the format allows. The planner's clear search
(`crates/binary-jolt-planner/src/search.rs::search_row`) starts from the single root
`crates/binary-jolt-planner/src/geometry.rs::level0_layout`, which takes
the largest `k_0 <= min(LEAF_WIDTH_MAX, mu - 2)` that leaves room for a Johnson fold round, which is
5 for every set-5 trace with `t >= 7`. Here `t` is the physical trace size, log T plus log sheets
(`verifier/commitments.rs::commitment_geometry`), and `mu = t + 1`. A level-0 leaf then
holds 32 fields (512 bytes), and the sampled level-0 leaves dominate the opening: at t = 22 on the
default set 5, the 221 level-0 leaves alone take 113 KB of a 265 KB opening. The private search
(`search.rs::search_private`) already tries `k_0` in 3, 4 and 5 and keeps the cheapest, and its rows
are smaller. This spec lets the clear trace search do the same. Under the planner's byte model the
set-5 opening at t = 22 falls from 264,918 to 215,439 bytes (−18.7%), and the measured RV64I
proof falls from 280,240 to 229,968 bytes (−17.9%). Proving takes 4–30% longer, verification
0.7–4.6% longer, and the recursion guest's verifier runs 1.2% more rows.

## Intent

### Goal

The clear trace search tries every level-0 width `k_0` from `min(3, k_wide)` to `k_wide`, where
`k_wide` is today's `level0_layout` width, and keeps the row with the fewest bytes, then the fewest
total difficulty bits. This is the rule `search_private` already applies to private rows. It
applies to all six trace sets (`SetRole::Trace`, sets 1–6) and replaces their rows within epoch 1
(see Format decision). The Architecture table lists every place the change touches.

### Invariants

- **The verifier's leaf cap holds.** Every level 0 has at most 32 lanes
  (`whir/params.rs::Level::initial_lanes`, a typed `WhirError::Shape`). Narrower leaves stay under it.
- **Every row is certified.** Every regenerated row passes `certificate.rs::check`: each phase error is
  at most 2^-128 and each Theorem 4.10 hypothesis holds. `gen_whir_schedules --check` re-runs the search
  and requires the manifest's exact text; it is the comparison of the regenerated data with the
  manifest.
- **The certificate relaxes only the level-0 width of trace sets.** `certificate.rs::verify_row`
  accepts a level-0 width `k` with `min(3, k_wide) <= k <= k_wide` only for a clear trace row whose set
  has `SetRole::Trace`. Static, snapshot and auxiliary-set rows keep the exact `level0_layout`. The
  certificate checks the rate against the set's record on its own, so that a row cannot pass with a
  narrower width and a different rate. At t = 3, `k_wide = 2` and the only admissible width is 2.
  The width-independent checks (phase errors, Johnson hypotheses, domains) apply unchanged.
- **Static keys do not change.** The static table width stays fixed by
  `whir/params.rs::Schedule::static_table` (`min(5, mu - 2)`), so committed program keys, key
  digests and registration descriptors keep their bytes. A clear join needs no common width: the
  join projects one set of position words into each entrance's domain (`whir/join.rs`), and
  `CommittedRecord::join` checks only `m = max(c_T, c_S)`.
- **Bytes first.** No row grows. The sweep confirms this for every clear trace row of sets 1–6 at
  physical t 1–32 (see the appendix).
- **No admission horizon moves unnoticed.** Every regenerated horizon is compared with the old one:
  release coverage of log T 1–28, and each `CERTIFIED_PROFILES` entry's `n_cap`. A check of log T
  coverage alone misses a change at `n_max = n_cap + 1`, where
  `continuation/profile.rs::ContinuationProfile::admits` flips.
- **No admission cap changes.** This spec changes no `n_cap`: all 896 current caps are 2^20 and stay
  2^20. Quang decided on 2026-12-31 that if the implementation finds that any admitted cap would
  change, it stops and reports, because a change to admission needs its own decision.
- **Zero-knowledge rows do not change.** The private search already covers these widths. A ZK trace
  still folds `PRIVATE_STATIC_K = 3` at level 0 when it joins a ZK static key
  (`zk-verifier/src/entry.rs::private_join`).

### Non-Goals

- Changing the static table width or snapshot rows. Both change program keys or continuation
  bytes, and neither is a trace opening.
- Widths below 3. The private search stops at 3, and this spec measures only 3 to 5.
- Tuning the prover for narrow leaves. This spec records the cost; a follow-up specializes the
  8- and 16-lane paths (see Performance).

## Evaluation

### Acceptance Criteria

- [ ] `gen_whir_schedules --check` passes on the regenerated manifest and tables.
- [ ] Every clear trace row's bytes are at most today's, and set 5 at t = 22 is at most 215,439
  bytes under `Row::bytes`.
- [ ] A new `(e)` planner test rejects a clear trace row whose level-0 width is below
  `min(3, k_wide)`, a trace row whose rate differs from its set's, and a narrowed level 0 on a
  static or auxiliary-set row.
- [ ] The CPU proof goldens, wire fixtures and digest vectors are regenerated, and their epoch
  artifact pins in `scripts/binary-jolt-epoch-artifacts.json` and
  `crates/binary-jolt-planner/data/binary-jolt-verifier-data-manifest.json` are refreshed.
- [ ] The frozen compatibility gate is refreshed as the Format decision describes, and every column
  of `compatibility.golden` is compared old against new.
- [ ] The soundness export (`family-level-inputs.json`, `soundness_generated.rs`) and
  `CERTIFIED_PROFILES` are regenerated, release admission still covers log T 1–28, and every
  `n_cap` is unchanged at 2^20 (Invariants).
- [ ] The BitZ outputs are regenerated in the order of Execution, and the pull request lists every
  BitZ planner choice that switches set.
- [ ] The Lean tables (`Verifier/Commitment/Whir/Defs/Tables.lean`, generated by
  `binary-jolt-lean-gen`) are regenerated and `ScheduleCases.lean` passes.
- [ ] A CUDA proof at k_0 = 3 and 4 verifies on the device backend.
- [ ] Paired benches stay within the budget in Performance.

### Testing Strategy

`gen_whir_schedules --check`, the planner suite
(`cargo nextest run -p binary-jolt-planner --features test-utils`), the proof suites and the Lean
drift checks cover the generated data once it is regenerated. The certificate change needs the
`(e)` test in Acceptance Criteria. The change alters the bytes of clear trace proofs whose trace
row changes (from t = 5–10, depending on the set), so the wire fixtures and the compatibility
golden's proof and draws columns of the affected rows are regenerated. Key, binding and descriptor
columns must not change, and the Public golden row, at set 5 and t = 7, keeps all its columns.

Regeneration does not fix these handwritten cases, which assume a root-only or wide row. The new
values below come from the sweep's geometry. The lists name the tests known to change; the
implementation also updates any other test that the regenerated tables break and reports each one.

- **Verifier wire tests.** In `whir/wire/tests.rs`,
  `commitment_decoding_follows_the_opening_schedule_for_every_parameter_set` and
  `root_only_commitments_reject_legacy_samples_and_wrong_parameter_prefixes` require an exact root
  at set 3, t = 6, which now samples 102 positions. Move them to a row that stays exact.
  `admitted_commitment_set_rejects_a_recognized_alternate_before_its_schedule` builds empty-sample
  commitments at t = 6 for all six sets; sets 3 and 4 now sample there, so `read_for` returns `None`
  where the test expects `Some`. Use t = 4 for all six sets, or supply the scheduled samples.
- **Verifier transcript order.** `whir/verify/tests.rs::transcript_literal_call_order_small_and_numeric_levels`
  pins the exact call order for set 5 at t = 6, 10 and 11. At t = 10 the root is now followed by two
  sample draws before the bridge, and three affine folds and eight closing rounds replace five scalar
  folds and six closing rounds. Pin the sampled call order at t = 10 and 11; t = 6 does not change.
- **PCS count offsets.** `pcs/open/tests.rs::reject_wire_field_classes`, run at t = 6 and 11 by
  `rejections_each_honest_wire_field_class`, computes both count offsets with 32 bytes per round and
  no overflow fields. At t = 11, three 64-byte affine rounds and three overflow fields put both
  counts 144 bytes later, so the test can pass while it mutates other fields. Count the actual round
  and overflow fields, and check each offset against the encoded count before mutating it.
- **Verifier Merkle test.** `whir/merkle/tests.rs::join_reserves_for_exhaustive_entrance` uses an
  exhaustive set-1 entrance at t = 11, which is now sampled.
- **Lean fixture generator.** `BinaryJoltQed/scripts/fixtures/generator/src/whir/wire_vectors.rs::commitments`
  unwraps a root-only set-5 commitment at t = 11, now sampled, and its negative `unexpected_samples`
  case expects set 5 at t = 11 to reject samples, which it now accepts. Move both cases to a row that
  stays root-only before regenerating the Lean wire fixtures.
- **Lean schedule cases.** `BinaryJoltQed/BinaryJoltQed/Tests/Verifier/Whir/ScheduleCases.lean`
  pins the queries and grind sites of set 5 at t = 12 and set 1 at t = 15. Set 5 goes from 270
  queries and five 5-bit folds to 244 queries and three 6-bit folds. Set 1 goes from Q = (241, 82)
  to Q = (238, 80), with two groups of three 7-bit folds. Both cases close in 10 rounds.
- **CUDA level test.** `device/whir/tests/levels.rs::device_kept_levels_open_like_cpu_large` expects
  three levels at log T 20 with four sheets; the new row has four. Update the count and keep its
  device-against-CPU parity check under both hash suites.
- **PCS closing tail.** `pcs/open/tail_tests.rs::closing_tail_matches_certified_shapes_and_preserves_final_values`
  pins `(t, residual, len, bytes)` for set 5. The residual `mu - sum(k)` moves at t = 14 to
  `(8, 256, 8,192)`, at t = 15 to `(9, 512, 16,384)`, at t = 16 to `(10, 1,024, 32,768)` (folds
  3 and 4), at t = 17 to `(8, 256, 8,192)` and at t = 22 to `(8, 256, 8,192)`. The t = 7 case keeps
  `(3, 8, 256)`.
- **Source compatibility.** `whir/params/tests.rs::source_compatibility_checks_each_commitment_field`
  expects set 1 at t = 20 to have `(k, c, d, coefficients) = (5, 16, 17, 2^16)`. Sets 1 and 5 now
  start at k = 3, so it becomes `(3, 18, 19, 2^18)`. Keep its compatibility and field-mutation checks.
- **Commit fingerprints.** `pcs/commit_tests.rs::exact_and_sampled_commit_bytes` and
  `pcs/backend_tests.rs::a_backend_oracle_commit_opens_to_the_host_proof` pin inline SHA3-256
  fingerprints at t = 12. Refresh those; the t = 6 and t = 7 pins do not change.
- **Committed join anchors.** `whir/committed_record.rs::committed_selection_anchors` pins three
  joins of set 1 and `every_committed_record_decodes` pins 1,234 joins of 5,376 records. Recompute
  both from the regenerated table; the latter decodes and counts records and does not compare them
  with the manifest.

### Performance

Measured on macpro (Apple M4 Max), `real_programs --threads 8 --samples 6`, paired runs under the
bench lock, `test-utils` build for both arms (no descriptor), clear arm only. Prove and verify are
medians with min–max; the ratio is the paired geometric mean of head over base prove time. Rows
name log T.

| Row | Proof bytes before → after | Prove ms before → after | Paired prove ratio | Verify ms before → after | Peak RSS MB before → after |
|---|---|---|---|---|---|
| public 16 | 201,168 → 142,992 (−28.9%) | 18.2 (17.7–22.7) → 19.1 (18.4–23.5) | 1.043 (1.006–1.071) | 0.718 → 0.736 | 72 → 71 |
| public 20 | 256,224 → 201,264 (−21.5%) | 80.9 (78.3–83.7) → 90.6 (87.3–93.9) | 1.115 (1.043–1.156) | 0.953 → 0.960 | 445 → 437 |
| public 22 | 280,240 → 229,968 (−17.9%) | 262.6 (260.1–269.4) → 295.9 (294.5–298.7) | 1.124 (1.098–1.144) | 1.041 → 1.089 | 1,429 → 1,423 |
| committed 16 | 231,744 → 174,144 (−24.9%) | 21.6 (21.4–22.0) → 28.0 (27.8–28.2) | 1.295 (1.268–1.310) | 0.795 → 0.808 | 72 → 72 |
| committed 20 | 287,248 → 232,096 (−19.2%) | 95.2 (93.9–96.2) → 99.1 (98.4–99.6) | 1.041 (1.023–1.053) | 1.031 → 1.041 | 442 → 436 |
| committed 22 | 311,200 → 262,496 (−15.7%) | 271.9 (270.1–276.7) → 295.1 (293.5–298.4) | 1.085 (1.069–1.098) | 1.130 → 1.170 | 1,431 → 1,425 |

The recursion guest's verifier (`keccak_native_verifier_census ledger-recursion`, RV64IM committed
modular multiplication, log T 20, SHA3-256) runs 5,350,543 rows before and 5,414,868 after (+1.20%),
for a request of 368,465 → 305,409 bytes. The verification phase alone goes from 4,971,252 to
5,035,573 rows (+1.29%): the guest absorbs fewer long leaves (`keccak_f_xor` 1,603 → 864) and hashes
more Merkle nodes (`sha3_256_64` 4,015 → 4,877).

Budget for the implementing pull request: guest verifier rows at most +3% and native verify time at
most +5% at log T 16–22. Prove time is reported, not gated. A follow-up pull request specializes the
8- and 16-lane encode, hash and opening paths and measures again.

Prover phase traces (`--features trace-timing`, `--phases`, three samples per arm, log T 22)
put the extra prove time in Reed–Solomon encoding. On the public row, prove grows by 33.5 ms;
`ntt.local_layers` grows by 28.2 ms. The level-0 encode in the commitment grows by 14.7 ms
(40.5 → 55.1 ms): it encodes the same number of fields, as 8 lanes of 2^21 positions instead of 32
lanes of 2^19, and the CPU paths are tuned for 32 lanes. The later-level encodes in the opening grow
by 15.7 ms (8.8 → 24.5 ms), and this part is inherent: a level 0 that folds 3 variables instead of 5
leaves a 4× larger message for level 1 (set 5 at t = 22: level 1 goes from `k = 5, c = 13` to
`k = 4, c = 16`). The committed row shows the same split (+14.6 ms commit, +15.0 ms later encodes),
offset by 9.4 ms less grinding. The measured committed slowdown peaks at log T 16 (+30%), which was
not profiled. The planner's prover model (`prover_time.rs`) leaves out the initial encoding but
includes commit sampling. It predicts the trend: on set 5 the modelled opening grows 15% at t = 16,
47% at 20, 49% at 22 and 76% at 28, against a measured +56% for the opening at log T 22
(33.9 → 53.0 ms). The prover cost therefore grows with t.

## Design

### Architecture

Only the planner chooses the width. The search, the certificate and the generated tables change; the
verifier, the prover and the PCS read `k` from the schedule. The audit found these dependencies on
the wide leaf:

| Area | Depends on k_0 = 5? | Change |
|---|---|---|
| Verifier leaf format, packing, Merkle, wire (`whir/params.rs`, `whir/lanes.rs`, `whir/merkle.rs`, `whir/wire.rs`, `whir/join_wire.rs`) | No. `Level::initial_lanes` is a cap of 32 lanes, and `leaf_bytes = 16 · 2^k` comes from the row | None in code; handwritten tests in Testing Strategy |
| Verifier tables (`whir/trace_johnson.rs`, `whir/committed_johnson.rs`) | Data only | Regenerate with `gen_whir_schedules --generate` and `--write-johnson` |
| Planner search and certificate (`geometry.rs::level0_layout`, `search.rs::search_row`, `certificate.rs::verify_row`, `search.rs::has_row`) | Yes: the search has one root and the certificate requires the exact wide layout | `search_row` passes every admissible root `(k, mu - k, mu - k + r0)` to `Search::best` for a trace-set row: its domain fits `MAX_DOMAIN_VARIABLES` and a Johnson fold round fits (`2^(mu-k) + k < 2^(mu-k+r0)`). The certificate accepts that range (Invariants). `has_row` keeps the widest root, whose domain is the smallest |
| Python reference (`scripts/f128_johnson_committed.py`) | Yes: `level0_lanes` starts at `min(5, mu - 2)` and lowers `k` until a Johnson fold round fits (at `mu = 6`, `r0 = 1` it returns 3), and its `verify_row` requires that width. `binary_jolt_grinding_ledger.py --check` checks only the front end, but `binary_jolt_bitz_aux_schedules.py` calls `verify_row` on three trace examples | Mirror the planner |
| CPU prover and PCS (`pcs/backend/commit.rs::CommitPlan::new`, `pcs/ntt.rs::check_leaf_width`, `pcs/merkle.rs`) | No, only a 512-byte cap | None for correctness |
| CPU fast paths (`pcs/open/deferred.rs::FAST_LANES = 32`; the leaf hash in `pcs/arch/` specializes 64, 384 and 512 bytes) | Speed only: 8 and 16 lanes take the generic path | Follow-up specialization |
| CUDA (`device/whir/arena.rs::WhirArena::with_rows`, `device/whir.rs::LANES = 32`) | Yes: a trace commitment must have exactly 32 lanes | Accept 8 and 16 lanes, as for auxiliary commitments; the kernels (`merkle.cu`, `ntt.cu` with `lanes_log` 3–5, `levels.rs::fused_forward_passes`) already handle them |
| Static key and join (`Schedule::static_table`, `whir/join.rs`, `committed_record.rs`) | The static width is fixed by formula; the join needs no common width | None. Cross-set trace sources must share a level-0 descriptor (`CommitmentDescriptor::compatible_with`), and the planner re-selects them |
| Zero-knowledge join (`PRIVATE_STATIC_K = 3`, `zk-verifier/src/entry.rs::private_join`) | Not a clear row | None |
| Continuations and `CERTIFIED_PROFILES` (`admission/descriptor/continuation/profiles_generated.rs`) | No schedule bytes, but the certificate export that the profiles check hashes the trace records | Regenerate `family-level-inputs.json`, `soundness_generated.rs`, then `grinding_policy --continuation-write`; compare each `n_cap` with the old one |
| Soundness certificate (`admission/descriptor/soundness.rs::Certificate::covers`) | No per-row geometry; `export_sha256` changes | Regenerate |
| Advice (`advice/mod.rs::RATE_ONE_EIGHTH`, `AdviceIdentity::new`) | Advice opens on set 3, and its identity holds the commitment parameters and sample count | Regenerate fixtures; callers recompute identities (Format decision) |
| BitZ (`bitz/auxiliary/mod.rs::AUXILIARY_SETS` uses sets 1–4; `bitz/plan/tables.rs`; `binary_jolt_bitz_aux_schedules.json` with its `manifest_sha256`; `binary_jolt_bitz_planner_vectors.json`; `scripts/binary_jolt_bitz_table_pins.json`; `crates/binary-jolt-verifier/tests/fixtures/bitz_budget.json`) | Prices trace rows, so cheaper rows change the planner's choices. The reviews of this spec (`Z167-review-314.md`, `Z174-review-314b.md`, not rerun here) find that the first committed MUL at log N 22 switches from r8-s1 to r4-s1, and that vector 160 (65,536 REMW, log T 20) switches from r5-s1 to r4-s1, which changes the pinned WHIR events (`bitz_inventory/tests.rs::inventory_matches_the_independent_integer_and_real_whir_ledger`). Vector 6 stays at r6-s1 | Regenerate in the order of Execution |
| BitZ schedule frontier (`bitz/plan/schedule/frontier.rs`, generated by `schedule/generate.rs::render_frontier`) | Xbigint sorts tails by bytes before pruning, so new prices reorder the frontier. In the Xbigint bucket at log N 18, `r_max` 10, today's frontier puts tail [8,9,10] before [8,10]; at the new prices for t = 10 and 9 these cost 399 · 16 + 25,007 = 31,391 and 472 · 16 + 21,143 = 28,695 bytes, so the old order fails `frontier_is_generated` | Recompile with the new tables and regenerate (Execution) |
| ZK report (`crates/binary-jolt-planner/data/zk-johnson-schedules.md`) | Compares private rows with clear rows | Regenerate |
| Lean (`Verifier/Commitment/Whir/Defs/Tables.lean`, `traceRows`; `Defs/Schedule.lean` allows `level.k ≤ 5`) | Data, plus the handwritten cases in Testing Strategy | Regenerate |
| Recursion guest and trap baselines (`rv-census/guest/*-traps.json`) | Data only; the tables compile into the guest | Re-run the trap regeneration after the tables change |
| Book (`docs/book/src/02-commitment.md`, `08-formats.md`) | No statement of 32 lanes or k_0 = 5; the epoch rule forbids the change | Describe the width choice and the epoch-1 exception (Documentation) |
| Specs (`specs/zk-whir.md`: "Level 0 keeps the clear initial leaf's cap `k ≤ 5`"; `specs/zk-formats.md`) | `zk-whir.md` states a cap, which still holds; `zk-formats.md` pins the gate | Keep `zk-whir.md`; reconcile `zk-formats.md` (Format decision) |

### Format decision

**Quang decided on 2026-12-31 to replace the rows of sets 1–6 within epoch 1, as an explicit
exception to the epoch rule, as for the transcript repairs.** The parameter set ids, descriptors,
program keys and registration digests stay the same; only proof bytes, advice identities and the
generated tables change. Set 5 stays the release set, so `DescriptorPolicy::release`,
`Certificate::covers` (`REGISTERED_SET`) and `CERTIFIED_PROFILES` keep their set. Proofs made before
the change no longer verify if their trace row changed; proofs on unchanged rows, such as set 5 at
t = 7, keep their bytes. Epoch 1 has no deployed proofs that must keep verifying.

The rule this overrides is explicit. The book (`docs/book/src/08-formats.md`, "Versions and the
epoch rule") says that any change to proof bytes increments the epoch. `specs/zk-formats.md` (its
"Epoch rule and decoding order") permits small, reviewed edits to existing encodings only with a
separate list of affected pins and a coordinated update, and requires a new epoch for incompatible
replacements. This change replaces existing encodings: set 5 at t = 10 changes from an exact root
to a sampled commitment, so an old root-only commitment lacks the two fields that the new row
reads. The implementing pull request states the exception in its description and reconciles:

- **The book's epoch rule.** It records that the epoch-1 trace rows were replaced by decision, next
  to the transcript repairs.
- **`specs/zk-formats.md`.** The baseline SHA-256 in its compatibility check script and in its
  baseline-test section, and the epoch-rule paragraph, which says the proposal uses no exception.
- **The frozen compatibility gate.** `scripts/ci/run_binary_proof_tests.py` checks the SHA-256 of
  `compatibility.golden` (`BASELINE_SHA256`) before nextest, and
  `scripts/tests/test_binary_proof_tests.py` expects its prefix ("expected 7abb29d8"). A change to
  one digest in the golden fails the wire job even after both artifact manifests are refreshed. The
  implementing pull request updates the gate as the transcript repair PR 290 does: it regenerates
  the golden and replaces the SHA-256 in the script, its test and `specs/zk-formats.md` in the same
  commit.
- **Every column of `compatibility.golden`.** The pull request compares each column old against
  new (`proof_golden/compatibility.rs::registered_bytes`): proof and draws change on rows whose
  trace row changes, and key, binding, descriptor and registration columns must not. The Public row
  uses set 5 at t = 7, which is unchanged, so all its columns stay. The pre-squeeze prefix changes
  too when the first absorbed root changes.
- **Advice identities.** `AdviceIdentity::new` binds the commitment parameters and sample count, so
  callers must recompute the identities of affected advice. With 2,048 advice bytes, set 3 uses
  t = 6 and gains two samples. A new proof checked against an old expected identity fails with
  `AdviceError::Identity` (`join/bytes.rs`).

### Alternatives Considered

- **Bytes first (chosen).** The proof shrinks 16–29% at log T 16–22 and the verifier pays at
  most 4.6% native time and 1.2% guest rows. The prover pays 4–12% on public rows and 4–30% on
  committed rows, and more at larger t.
- **Bytes first with `k_0 ≥ 4` (considered, declined by Quang).** The best row per width
  (prototype `z161_sweep --per-width`) shows that on set 5 a cap at 4 keeps 79–95% of the byte
  saving (t = 22: 224,570 bytes, −15.2%, against 215,439, −18.7%) for 60–78% of the modelled opening
  growth (t = 22: +38% against +49%; t = 28: +47% against +76%), and keeps the leaf at 16 lanes. It
  was not measured end to end.
- **Bytes first within a modelled prove-time budget.** A rule that keeps the fewest bytes among
  widths whose modelled opening time is at most 1.25× the widest width's is erratic: on set 5 it
  keeps `k_0 = 5` at t = 20, 22 and 24 and takes `k_0 = 3` at t = 12 and 16. The model also
  leaves out the initial encoding, where half of the measured cost is.
- **Register a new trace set** with set 5's rate and shrink and the narrow-leaf rule. The book's
  epoch rule allows a fresh parameter set within an epoch, and old proofs would keep verifying. But a
  set id is a record of rate, shrink and role (`whir/params.rs::ParameterSetRecord`), so the record
  would need a new level-0 rule field. Release admission, `REGISTERED_SET`, every
  `CERTIFIED_PROFILES` entry and every registered descriptor name set 5, so moving release proofs to
  the new set changes descriptor bytes and every registration digest. Keeping set 5 as the release
  set instead would leave release proofs at the wide leaf and add a seventh trace table, a Lean
  `traceRows` entry and a `supported_set` arm that no release row uses.
- **Change the static width too.** Committed keys would change, and the clear join does not need a
  common width; the ZK static already uses k = 3 for its own reasons.

## Documentation

`docs/book/src/02-commitment.md` absorbs this spec when it lands. Its parameter section says how the
planner chooses each level's width; it gains one sentence that level 0 of a trace opening takes the
width from `min(3, k_wide)` to `k_wide` that gives the fewest bytes (so a small row keeps its only
width, such as k = 2 at t = 3), with the reason: the sampled level-0 leaves dominate the
opening, and a narrower leaf trades a shorter leaf for a deeper tree (5 → 4 adds one tree level and
5 → 3 adds two, with authentication paths shared across queries). `docs/book/src/08-formats.md`
records the epoch-1 exception. `specs/zk-whir.md` keeps its statement of the clear leaf's cap
`k ≤ 5`, which still holds.

## Execution

The prototype (`Z161-proto.patch` in the Z161 investigation reports, outside this repository) changes
`search.rs::search_row` and `certificate.rs::verify_row`, adds a sweep binary, and holds the
regenerated manifest and tables. The implementing pull request takes the two planner changes without
the `Z161_BASELINE` switch and the sweep, restricts the certificate relaxation to trace sets, adds
the `(e)` test, updates the Python reference and the CUDA lane check, fixes the handwritten tests in
Testing Strategy, and regenerates every artifact in the Architecture table in this order:

1. Planner manifest and verifier tables (`gen_whir_schedules --generate`, `--write-johnson`).
2. BitZ auxiliary schedules (`binary_jolt_bitz_aux_schedules.json`), which the vectors and tables
   hash; then `binary_jolt_bitz_planner_vectors.py --write`, which writes both outputs, the planner
   tables (`bitz/plan/tables.rs`) and the vectors.
3. Recompile with the new tables, then let the planner catalogue (`gen_verifier_data`) refresh
   `bitz/plan/schedule/frontier.rs` and the vectors; it renders the frontier before it writes the
   vectors. `frontier_is_generated` checks the frontier.
4. `binary_jolt_bitz_tables.py --write` for `scripts/binary_jolt_bitz_table_pins.json`, then
   `binary_jolt_bitz_budget.py --write` for `bitz_budget.json`.
5. Soundness export, `soundness_generated.rs` and continuation profiles, with the horizon
   comparison of Invariants. Stop and report if any `n_cap` would change.
6. Proof goldens, the compatibility gate, wire fixtures and digest vectors (Format decision).
7. Lean tables and the Lean wire fixtures, after moving the root-only case.
8. ZK report, trap baselines, then epoch-artifact pins.

## Appendix: planner sweep

The sweep (prototype `z161_sweep`) computes opening bytes from `Row::bytes` for every clear trace
set at physical t 1–32, before (single root `level0_layout`) and after (roots `k_0` in 3..=5). No row
grows. All byte counts here are `Row::bytes` rounded up to a whole byte. The full tables are in the
Z161 investigation's raw output, outside this repository: `runs/z161/out/sweep.md` for t 1–28, with
geometry, committed bytes and the modelled opening time, and `runs/z161/out/sweep-29-32.md` for
t 29–32.

Rows change from the first t below, the first where a narrower root admits a sampled level 0:

| Set | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| First changed t | 10 | 8 | 6 | 5 | 10 | 8 |

Representative rows follow. Geometry lists each level's `k` and query count after the change.
Committed bytes are the selected committed opening (`join.rs::committed_openings`), and the last
column is the least and greatest change over static sizes `b_s` 2–29.

| Set | t | Public bytes before → after | After geometry (k; Q) | Committed change over b_s 2–29 |
|---|---:|---|---|---|
| 1 | 10 | 66,933 → 37,279 (−44.3%) | 3; 263 | −25,788 to −29,654 |
| 1 | 16 | 183,422 → 126,582 (−31.0%) | 3,3,3; 237,79,49 | −56,839 to −71,077 |
| 1 | 22 | 254,471 → 213,735 (−16.0%) | 4,4,4,4; 221,57,33,24 | −40,736 to −52,908 |
| 1 | 28 | 331,277 → 296,755 (−10.4%) | 4,4,4,4,4; 217,57,33,24,19 | −34,450 to −45,352 |
| 2 | 10 | 61,227 → 28,989 (−52.7%) | 3; 125 | −32,237 to −32,238 |
| 2 | 16 | 111,689 → 89,322 (−20.0%) | 3,3,3; 117,59,40 | −22,367 to −35,386 |
| 2 | 22 | 162,521 → 145,027 (−10.8%) | 4,4,4,4; 111,45,29,22 | −17,493 to −32,132 |
| 2 | 28 | 216,604 → 203,911 (−5.9%) | 4,4,4,4,4; 109,45,29,22,17 | −12,693 to −26,748 |
| 3 | 10 | 48,885 → 24,930 (−49.0%) | 3; 82 | −23,954 to −23,955 |
| 3 | 16 | 85,574 → 73,241 (−14.4%) | 4,4; 79,40 | −12,333 to −27,838 |
| 3 | 22 | 128,955 → 118,542 (−8.1%) | 4,4,4,4; 74,38,26,20 | −10,413 to −32,537 |
| 3 | 28 | 174,435 → 168,516 (−3.4%) | 4,4,4,4,4; 73,38,26,20,16 | −5,919 to −30,065 |
| 4 | 10 | 40,539 → 22,543 (−44.4%) | 3; 61 | −17,995 to −17,996 |
| 4 | 16 | 71,863 → 63,296 (−11.9%) | 4,4; 59,34 | −8,566 to −21,163 |
| 4 | 22 | 110,233 → 104,148 (−5.5%) | 4,4,4,4; 56,33,23,19 | −6,085 to −28,197 |
| 4 | 28 | 151,652 → 147,673 (−2.6%) | 4,4,4,4,4; 55,33,23,18,15 | −3,979 to −21,684 |
| 5 | 10 | 66,933 → 37,279 (−44.3%) | 3; 263 | −25,788 to −29,654 |
| 5 | 16 | 188,349 → 130,144 (−30.9%) | 3,4; 237,80 | −58,204 to −68,168 |
| 5 | 22 | 264,918 → 215,439 (−18.7%) | 3,4,4,4; 221,75,46,35 | −49,479 to −76,509 |
| 5 | 28 | 349,443 → 306,157 (−12.4%) | 3,4,5,5,4; 217,75,39,26,22 | −43,286 to −60,641 |
| 6 | 10 | 61,227 → 28,989 (−52.7%) | 3; 125 | −32,237 to −32,238 |
| 6 | 16 | 114,638 → 92,414 (−19.4%) | 3,4; 117,60 | −22,367 to −35,386 |
| 6 | 22 | 170,656 → 152,002 (−10.9%) | 3,4,4,4; 111,57,39,30 | −10,519 to −25,370 |
| 6 | 28 | 230,166 → 212,605 (−7.6%) | 4,5,5,4,4; 109,45,29,24,20 | −12,693 to −26,748 |

At t = 29–32 the public opening shrinks on every set: by 7.0–8.9% on set 1, 2.4–4.1% on set 2,
up to 1.5% on set 3 (unchanged at t = 32), up to 0.5% on set 4 (unchanged at t = 31 and 32),
9.5–11.6% on set 5 (363,910 → 321,717 bytes at t = 29) and 6.2–7.7% on set 6.

## References

- `crates/binary-jolt-planner/src/search.rs::search_private`, the private search this spec mirrors.
- `specs/zk-whir.md`, private leaf widths and the ZK static width.
- `specs/zk-formats.md`, the compatibility baseline and its epoch rule.
- `docs/book/src/08-formats.md`, the epoch rule.
- `Z167-review-314.md`, `Z174-review-314b.md` and `Z178-review-314c.md` (investigation reports,
  outside this repository), the reviews of this spec.
