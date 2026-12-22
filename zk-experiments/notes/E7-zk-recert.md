# E7. Zero-knowledge WHIR parameters and opening size

> Planner check of the parameters in [report 12](12-%6E%65%6F%6E-affine-fold-hiding.md). 2026-12-22. Binary Jolt at `0fa4e94c402`.
> The experiment used additional code at `a9cfae49091`, separate from this branch.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

**The planner reproduces every cell in the memo’s §5.3 (P, A). The construction does not fit the current domains at `log_T` 12–15 (A).** At 22, the expected trace opening grows by **3,674 bytes (A)**, or **3.59 KiB (A)**. That exceeds the 3 KiB budget by 602 bytes (A). At 8,192 pads (M), two query counts in §3.2 differ (P).

I checked one public trace opening on set 5 (`r1-s2`) at the recorded geometry. I measured **no real proof**. The prices below are schedule estimates. This experiment checks the numbers only. It makes no judgment about hiding.

**P** means the planner’s schedule or a result from its bound or cost functions. **A** means arithmetic in the probe or my independent calculations, including wire totals derived from the verifier. **M** means a claim or formula from report 12, the memo on affine-fold hiding. Table captions assign sources to whole columns. Trace exponents, level indices, set identity and clear schedule inputs are P throughout. Section references refer to the memo.

## Expected proof bytes

The verifier reads the opening from the execution stream. The table excludes the common initial commitment and all other proof sections. The ordinary rows cover both 829 and 4,830 pads and the memo’s public counts (M). The 8,192-pad case (M) changes the price only at 20.

| log_T | Pads M | Clear fixed A | Clear queries P | Clear total A | ZK fixed A | ZK queries P | ZK total A | Increase A |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 20 | Ordinary | 5,736 | 236,078 | 241,814 | 7,824 | 240,722 | 248,546 | 6,732 |
| 20 | 8,192 | 5,736 | 236,078 | 241,814 | 7,824 | 242,181 | 250,005 | 8,191 |
| 22 | All | 9,960 | 255,119 | 265,079 | 11,856 | 256,897 | 268,753 | 3,674 |
| 24 | All | 4,168 | 288,523 | 292,691 | 5,952 | 290,527 | 296,479 | 3,788 |

### Fixed increase

All component sizes are A, in bytes. The memo’s §3.3 figures (M) cover only these fixed additions.

| log_T | Mask claims | Base scalars | Base nonce | Final vector tail | Fixed increase A | Memo M |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 48 | 48 | 8 | 1,984 | 2,088 | 2,088 |
| 22 | 48 | 48 | 8 | 1,792 | 1,896 | 1,896 |
| 24 | 64 | 48 | 8 | 1,664 | 1,784 | 1,784 |

The probe gets the clear fixed size from [the verifier’s stream bound](../../crates/binary-jolt-verifier/src/admission/wire_bound.rs) by subtracting the maximum leaf and sibling bytes. Each existing positive site still sends an 8-byte nonce (A), even when the difficulty changes. The planner uses expected variable-length nonce sizes for ranking. The standalone codec also writes 8 bytes of counts per level (A). Add 24, 24 or 32 bytes (A) respectively to both stream totals for standalone openings.

I charged one field per level and three base fields (μ★, e★, h★), one new nonce and the last E extra fields at 16 bytes each (A). Under §1.3 (M), the verifier reconstructs g at each opened position. Bundling g into the final leaf hash adds no transmitted leaf field or root.

### Query increase

The two middle columns split the **unrounded** expected increase into distinct leaves and missing sibling digests (A). The last column subtracts the planner’s separately rounded prices. Only level zero at 20 needs separate rows for the two prices.

| log_T | Level | Depth P | Bytes per leaf A | Extra leaf bytes A | Extra path bytes A | Query bytes, clear → ZK P | Increase A |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 20 | 0, ordinary | 17 | 512 | 1,022.23 | 438.14 | 175,607 → 177,067 | 1,460 |
| 20 | 0, 8,192 | 17 | 512 | 2,044.45 | 875.47 | 175,607 → 178,526 | 2,919 |
| 20 | 1 | 15 | 512 | 1,022.20 | 436.13 | 44,285 → 45,743 | 1,458 |
| 20 | 2 | 13 | 128 | 763.28 | 962.70 | 16,186 → 17,912 | 1,726 |
| 22 | 0 | 19 | 512 | 511.78 | 284.08 | 186,154 → 186,950 | 796 |
| 22 | 1 | 17 | 512 | 0 | 0 | 47,948 → 47,948 | 0 |
| 22 | 2 | 15 | 256 | 511.38 | 470.34 | 21,017 → 21,999 | 982 |
| 24 | 0 | 21 | 512 | 0 | 0 | 196,870 → 196,870 | 0 |
| 24 | 1 | 19 | 512 | 0 | 0 | 51,600 → 51,600 | 0 |
| 24 | 2 | 17 | 256 | 0 | 0 | 23,516 → 23,516 | 0 |
| 24 | 3 | 15 | 256 | 1,023.02 | 981.88 | 16,537 → 18,541 | 2,004 |

[The planner’s query_bytes](../../crates/binary-jolt-planner/src/cost.rs) counts a repeated leaf once and shares authentication paths. I checked each ceiling independently (A). For Q draws with replacement among n leaves, let `u(h) = (1 − 2^h/n)^Q`. Expected leaf bytes are `16 × 2^k × n × (1 − u(0))`. Expected sibling bytes are `32 × Σ (n/2^h) × (u(h) − u(h+1))` over heights from zero through depth minus one. Round the sum up per level before subtracting. At 22 the extra draws add 1,778 bytes (A) on top of the fixed 1,896 (A, M).

## Level parameters against §5.3

Every comparable entry below matches M at the displayed precision for the ordinary pad counts. Arrows run from clear to ZK. Degree means the bound after folding, `K + k − 1 → D + k − 1` (P → A). The old agreement column shows the recorded A₀ followed by the Johnson list size at the **new** degree, or “fails” when A₀² ≤ n times that degree. The remaining columns are P.

| log_T | Level | Degree | Old A₀ and test | New A₀ | List size | Draws Q |
|---:|---:|---:|:---|---:|---:|---:|
| 20 | 0 | 65,540 → 66,036 | 92,931 fails | 93,240 | 78 → 93 | 226 → 228 |
| 20 | 1 | 2,052 → 2,244 | 8,365 fails | 8,740 | 75 → 74 | 57 → 59 |
| 20 | 2 | 258 → 382 | 1,538 fails | 1,853 | 41 → 39 | 48 → 54 |
| 22 | 0 | 262,148 → 262,636 | 371,223 passes (519) | 371,568 | 156 → 156 | 221 → 222 |
| 22 | 1 | 8,196 → 8,388 | 33,433 passes (179) | 33,487 | 76 → 149 | 57 → 57 |
| 22 | 2 | 515 → 627 | 4,275 fails | 4,700 | 87 → 86 | 39 → 41 |
| 24 | 0 | 1,048,580 → 1,049,060 | 1,484,880 passes (189) | 1,485,220 | 156 → 156 | 217 → 217 |
| 24 | 1 | 32,772 → 32,964 | 133,703 passes (88) | 134,087 | 76 → 76 | 57 → 57 |
| 24 | 2 | 2,051 → 2,159 | 17,055 passes (247) | 17,113 | 89 → 198 | 39 → 39 |
| 24 | 3 | 131 → 235 | 2,243 fails | 3,026 | 93 → 62 | 30 → 34 |

Grinding bits are P. In the fold column, `8×5` means five successive 8-bit sites. Positions show the selected bits (unchanged) and the release cap. The last column is the base-two logarithm of the ZK out-of-domain (OOD) separation error (A using P). Each OOD site uses zero grinding bits (P).

| log_T | Level | Folds | Base | Entry | Positions / cap | log₂ OOD error |
|---:|---:|:---|---:|---:|---:|---:|
| 20 | 0 | 8×5 → 9×5 | n/a | 9 → 9 | 16 / 16 | −201.9 |
| 20 | 1 | 8×5 → 8×5 | n/a | 9 → 9 | 16 / 16 | −212.6 |
| 20 | 2 | 7×3 → 7×3 | 7 | 8 → 8 | 13 / 14 | −224.2 |
| 22 | 0 | 9×5 → 9×5 | n/a | 9 → 9 | 18 / 18 | −196.4 |
| 22 | 1 | 8×5 → 9×5 | n/a | 9 → 10 | 16 / 16 | −206.6 |
| 22 | 2 | 9×4 → 9×3, 8 | 8 | 8 → 8 | 14 / 14 | −218.1 |
| 24 | 0 | 9×5 → 9×5 | n/a | 9 → 9 | 20 / 20 | −192.4 |
| 24 | 1 | 8×5 → 8×5 | n/a | 9 → 9 | 16 / 16 | −204.5 |
| 24 | 2 | 9×4 → 10×4 | n/a | 8 → 9 | 14 / 14 | −211.7 |
| 24 | 3 | 9×4 → 8×4 | 8 | 8 → 8 | 12 / 12 | −223.0 |

Closing sites stay at 1 bit except for the terminal 4-bit site (P). The clear schedules have 8, 9 and 7 closing rounds respectively (P).

## Coordinate counts against §3.2

The probe used 829, 4,830 and 8,192 pads at every exponent. I also ran the memo’s public inputs of 793, 829 and 865 at 20, 22 and 24 (M). The first table gives the public / Full pair in §3.2. Lanes and K are P. The probe computed all other entries (A) from §3.1 (M) and the converged Q above (P). The seed column gives the aligned total followed by low + high before rounding. M and B in this table are mask and seed offsets.

| log_T | Level | Lanes | K | A_used | p | r (low + high) | M | B | D |
|---:|---:|---:|---:|:---|---:|:---|:---|---:|---:|
| 20 | 0 | 32 | 65,536 | 25 / 151 | 16 | 240 (228 + 5) | 65,568 / 65,696 | 65,792 | 66,032 |
| 20 | 1 | 32 | 2,048 | 16 | 16 | 64 (59 + 5) | 2,080 | 2,176 | 2,240 |
| 20 | 2 | 8 | 256 | 25 | 32 | 60 (55 + 3) | 288 | 320 | 380 |
| 22 | 0 | 32 | 262,144 | 26 / 151 | 16 | 232 (222 + 5) | 262,176 / 262,304 | 262,400 | 262,632 |
| 22 | 1 | 32 | 8,192 | 16 | 16 | 64 (57 + 5) | 8,224 | 8,320 | 8,384 |
| 22 | 2 | 16 | 512 | 13 | 32 | 48 (42 + 4) | 544 | 576 | 624 |
| 24 | 0 | 32 | 1,048,576 | 28 / 151 | 16 | 224 (217 + 5) | 1,048,608 / 1,048,736 | 1,048,832 | 1,049,056 |
| 24 | 1 | 32 | 32,768 | 16 | 16 | 64 (57 + 5) | 32,800 | 32,896 | 32,960 |
| 24 | 2 | 16 | 2,048 | 13 | 16 | 44 (39 + 4) | 2,080 | 2,112 | 2,156 |
| 24 | 3 | 16 | 128 | 7 | 32 | 40 (35 + 4) | 160 | 192 | 232 |

With 829 pads, level zero uses 26 auxiliary rows at every size (A). This differs from the public column by +1 at 20 and −2 at 24 (A) because the inputs differ. Both cases keep the public mask offset. The first seed offset remains K + 256 through 7,166 pads (A, M). There is room for 224 auxiliary rows before the aligned mask, or `32 × 224 − 2` pads (A).

The counts below are A. E is D − K. Fresh fields total `lanes × (p + r) + 2`, plus D at the last level for the base mask. I recomputed the memo’s [E2b](E2b-mask-placement.md) comparison as clear Q + 1 at level zero, with the public / Full totals including A_used in parentheses. Every ordinary count, percentage, query change and total in §3.2 matches M.

| log_T | Level | E (% of K) | Fresh per lane | Fresh total | E2b per lane |
|---:|---:|---:|---:|---:|:---|
| 20 | 0 | 496 (0.76%) | 256 | 8,194 | 227 (252 / 378) |
| 20 | 1 | 192 (9.38%) | 80 | 2,562 | 0 |
| 20 | 2 | 124 (48.44%) | 92 | 1,118 | 0 |
| 22 | 0 | 488 (0.19%) | 248 | 7,938 | 222 (248 / 373) |
| 22 | 1 | 192 (2.34%) | 80 | 2,562 | 0 |
| 22 | 2 | 112 (21.88%) | 80 | 1,906 | 0 |
| 24 | 0 | 480 (0.05%) | 240 | 7,682 | 218 (246 / 369) |
| 24 | 1 | 192 (0.59%) | 80 | 2,562 | 0 |
| 24 | 2 | 108 (5.27%) | 60 | 962 | 0 |
| 24 | 3 | 104 (81.25%) | 72 | 1,386 | 0 |

| log_T | Extra draws A | Extended cells A | Random fields A | E2b seeds A |
|---:|---:|---:|---:|---:|
| 20 | 10 | 23,008 | 11,874 | 7,264 |
| 22 | 3 | 23,552 | 12,406 | 7,104 |
| 24 | 4 | 24,896 | 12,592 | 6,976 |

### Differences at 8,192 pads

Level zero uses 257 auxiliary rows, M = K + 288 and B = K + 512 (A). The memo gives only the synthetic layout and draw counts. The table adds the planner’s results at the same inputs. The base site stays on the last level.

| log_T | E / D / fold degree A | Q memo M | Q probe P | Old A₀ test P | New A₀ P | List P | Folds / entry / positions P | log₂ OOD error A |
|---:|:---|---:|---:|:---|---:|---:|:---|---:|
| 20 | 752 / 66,288 / 66,292 | 229 | **230** | fails | 93,461 | 77 | 8×5 / 9 / 16 | −202.5 |
| 22 | 744 / 262,888 / 262,892 | 222 | 222 | fails | 371,748 | 156 | 9×5 / 9 / 18 | −196.4 |
| 24 | 736 / 1,049,312 / 1,049,316 | 218 | **217** | passes (212) | 1,484,745 | 234 | 10×5 / 10 / 20 | −191.3 |

- At 20 the only grid values giving 229 draws are 93,256, 93,297, 93,338 and 93,379 (P). The planner’s `affine_mca` search returns no witness for their folds. This rules them out of this search. At 24 the planner finds witnesses at 1,484,745 for 217 draws. The next point, 1,485,401, takes 218 draws with 9-bit folds (P).
- At 22 and 24 the memo calls the later levels unchanged. At both sizes level 1 uses **24 auxiliary rows instead of 16** (A), as the memo explicitly notes for 20. Its OOD error changes below the displayed precision. The aligned offsets, lengths, draw counts and site bits at later levels stay the same.
- All three synthetic E values match M. The low seed counts follow the revised Q, while aligned r and total fresh fields remain unchanged. The extra draws total 12, 3 and 4, and the extended cells total 31,200, 31,744 and 33,088 (A). I found no other differences.

## Domain fit from 12 through 28

The first failure in ascending order is **12**. All three pad counts fail at level zero through 15. Every level fits from **16 through 28** (A). In that range no larger domain or change to the set’s domain schedule is necessary. The effective lane rate does increase from K/n to D/n at every level. At 12–15 the same layout would require a larger domain or a different schedule. I did not search for replacement geometries.

The test requires `D + k < n` (§4, M). Below, Q sequences start at release Q and end at the first oversized layout (P). The next column shows the resulting D + k (A). The final column is an independent lower bound on D + k (A using P). Pad counts in a triple are always in order 829 / 4,830 / 8,192.

| log_T | n P | Q for 829 and 4,830 | Q for 8,192 | D + k at failure | Lower bound from one draw |
|---:|---:|:---|:---|:---|:---|
| 12 | 512 | 270 | 270 | 1,309 / 1,309 / 1,309 | 1,437 / 3,981 / 557 |
| 13 | 1,024 | 255 | 255 | 1,293 / 1,293 / 1,805 | 1,333 / 1,509 / 2,789 |
| 14 | 2,048 | 246 → 1,404 | 246 | 5,517 / 5,517 / 2,309 | 5,493 / 5,965 / 2,437 |
| 15 | 4,096 | 241 → 358 → 504 → 1,350 | 241 → 453 → 559 → 1,543 | 5,461 / 5,461 / 5,653 | 5,389 / 5,437 / 5,437 |

To rule out a smaller fixed point, I started with one draw and used the smallest integer A₀ strictly above the Johnson radius, even if it was off the grid or lacked a witness. I then asked the planner for the minimum Q at the positions cap. Larger Q cannot reduce D, and increasing D cannot lower this minimum agreement. Repeating this lower-bound calculation alone exceeds the domain in each failed case. Across the successful runs the smallest margin `n − D − k` was 1,372 at 16 (A).

## Method and limits

The test-only probe (`crates/binary-jolt-planner/src/levels/e7.rs`) reads the [checked-in manifest](../../scripts/binary_jolt_johnson_schedules.json) and runs `check_trace`. As a control it reruns the search with clear lengths and no base round. It asserts that the agreements, draws, positions, fold bits and entry bits match the recorded rows at 20, 22 and 24.

1. **Layout (A from M).** Start each level at clear Q. Carry the stage pads initially and the previous level’s E thereafter. Recompute A_used, p, r, M, B and D using §3.1, then search again until Q is unchanged. At 20 the final level takes 48 → 53 → 54 draws (P). Using only the first update would miss the fixed point.
2. **Search (P with A for the new degree).** I kept k and n fixed. For each η in [levels.rs](../../crates/binary-jolt-planner/src/levels.rs), the probe tries `floor(sqrt(n(D+k))) + ceil(nη)`. It calls [johnson and affine_mca](../../crates/binary-jolt-planner/src/bounds.rs) at degree D + k − 1, using agreement A₀ + j + 1 for zero-based round j. It adds the planner’s `1 + 2 × parent list size` field-error units before `bits_for`. The probe uses [level_caps](../../crates/binary-jolt-planner/src/search.rs), `query_count` and [positions_error](../../crates/binary-jolt-planner/src/phases.rs) to find the minimum Q and least grinding at that Q. It ranks feasible ties by the planner’s expected bytes, then total bits. It checks that another draw alone would cost more than all the selected nonce bytes. This is a per-level search at the recorded geometry.
3. **Base (M with P bounds).** At the final level I applied the same round calculation to the pair in §5.2 at degree D and A★ = A₀ + k + 1. I raised the positions threshold from A₀ + k − 1 to A₀ + k. The probe checks the conditioned error against the same bit budget using exact dyadic arithmetic. For the three tabulated sizes it reserves the memo’s excluded fraction of 2⁻¹¹² (M). For larger final domains it uses the larger of that and `(n + next_power_of_two(D) + 10)/2^128` (A), allowing for the excluded ratios and two scalar restrictions. The conditioning changes no selected bit count.
4. **Entry and OOD (P and A).** I used `sample_batching_units` with the bridge degree 127 or the preceding ZK draw count, two samples and the new list size (P). I assumed the memo’s zero extra batching units (M). The planner’s `separation_error` accepts a power-of-two message length. Calling it at length two isolates the pair count divided by the squared field size. I multiplied by `(2^k K + carry − 1)²` (A) for the exact message in §1.3. Only the displayed logarithm uses floating point for this error.

The planner represents K as `1 << c`. Its ordinary fold and entry helpers derive degrees from c, and its phase list has no separate affine base site. The probe therefore assembles these calls outside the production schedule. The successful cases pass the per-site 128-bit target (P under the stated arithmetic). This does not certify an encoded ZK row or recompute whole-run Fiat–Shamir composition.

## Reproduction

I ran these commands from the repository root at `0fa4e94c40233f53b2cf4948ffeab7a3a1904192` with the test module added. The focused run prints the tables and the domain checks. The full planner run passed all 43 tests with zero skipped (observed test output). Clippy passed with warnings denied.

```sh
cargo nextest run --locked -p binary-jolt-planner --cargo-quiet --no-capture e7_zk_recert
cargo nextest run --locked -p binary-jolt-planner --cargo-quiet
cargo clippy --locked -p binary-jolt-planner --tests --quiet -- -D warnings
```

RESULT: blocks-plan Level zero exceeds its domain at log_T 12–15 (A). The ordinary parameters match §5.3 (P, A), but the opening at 22 costs 3,674 extra bytes (A).
