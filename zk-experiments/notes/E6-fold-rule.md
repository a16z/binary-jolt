# E6. Cost of plain folding in the trace opening

> Cost comparison of affine and plain folding. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `4ef9c6503f8`, separate from this branch.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

Keep the affine combiner as the starting point for D15. At `log_T = 22`, it adds **42 field elements (672 bytes)** to the current trace opening, computed from the verifier's schedule. The planner has **no certified price for sampled plain folding** on an untrusted trace in either the Johnson or the unique-decoding regime. Removing those fields alone leaves 264,245 expected bytes, but the repository gives no basis for keeping today's queries and grinding. The planner reproduced all three [E2](E2-join-price.md) prices for the affine opening.

## Opening prices for set 5 (`r1-s2`)

The inputs are the one-sheet public trace exponents from E2. The planner computed the expected opening bytes. I computed the two deductions from the field counts and subtracted them with everything else fixed. The remainder is an accounting comparison only. I measured no proof sizes.

| `log_T` | Affine opening (B) | Round fields removed (B) | Overflow removed (B) | Total removed (B) | Fixed remainder (B) | Plain Johnson | Plain unique decoding |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 20 | 241,663 | 416 | 208 | 624 | 241,039 | Unpriced | Unpriced |
| 22 | 264,917 | 448 | 224 | 672 | 264,245 | Unpriced | Unpriced |
| 24 | 292,514 | 576 | 288 | 864 | 291,650 | Unpriced | Unpriced |

### Current levels and affine fields

The next table and the closing lines below reproduce the pricing test's output. All values are computed from source. Rates are per lane, `k` counts folded variables and `Q` counts draws with replacement. Entry, folds and positions give grinding bits at the bridge or batching step, each round and the query step. Column `e` counts both extra round fields and `h` counts overflow coefficients. Level bytes include the extra bytes.

| `log_T` | Level | Rate | k | Q | Entry | Folds | Positions | Level bytes | e | h | Extra bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 20 | 0 | 1/2 | 5 | 226 | 9 | [8, 8, 8, 8, 8] | 16 | 176028 | 10 | 5 | 240 |
| 20 | 1 | 1/16 | 5 | 57 | 9 | [8, 8, 8, 8, 8] | 16 | 44770 | 10 | 5 | 240 |
| 20 | 2 | 1/32 | 3 | 48 | 8 | [7, 7, 7] | 13 | 16506 | 6 | 3 | 144 |
| 22 | 0 | 1/2 | 5 | 221 | 9 | [9, 9, 9, 9, 9] | 18 | 186576 | 10 | 5 | 240 |
| 22 | 1 | 1/16 | 5 | 57 | 9 | [8, 8, 8, 8, 8] | 16 | 48433 | 10 | 5 | 240 |
| 22 | 2 | 1/64 | 4 | 39 | 8 | [9, 9, 9, 9] | 14 | 21420 | 8 | 4 | 192 |
| 24 | 0 | 1/2 | 5 | 217 | 9 | [9, 9, 9, 9, 9] | 20 | 197292 | 10 | 5 | 240 |
| 24 | 1 | 1/16 | 5 | 57 | 9 | [8, 8, 8, 8, 8] | 16 | 52085 | 10 | 5 | 240 |
| 24 | 2 | 1/64 | 4 | 39 | 8 | [9, 9, 9, 9] | 14 | 23919 | 8 | 4 | 192 |
| 24 | 3 | 1/256 | 4 | 30 | 8 | [9, 9, 9, 9] | 12 | 16940 | 8 | 4 | 192 |

At 22, levels 0, 1 and 2 add **15, 15 and 12 elements**. Across the 14 affine rounds, the prover sends 14 values of `e_0`, 14 of `e_1` and 14 overflow coefficients. The nine closing rounds already use scalar folding. The 42 extra values are observations for a hiding proof to cover. Their count alone does not determine the number of independent pads.

The tail includes the final message, scalar closing rounds and their nonces. The test sums costs before rounding. Adding the rounded levels and tail gives one byte more than the rounded opening in each row.

```text
t=20 closing=[1, 1, 1, 1, 1, 1, 1, 4] tail=4360 opening=241663 e=26 h=13 fields=39 removed=624 fixed_remainder=241039
t=22 closing=[1, 1, 1, 1, 1, 1, 1, 1, 4] tail=8489 opening=264917 e=28 h=14 fields=42 removed=672 fixed_remainder=264245
t=24 closing=[1, 1, 1, 1, 1, 1, 4] tail=2279 opening=292514 e=36 h=18 fields=54 removed=864 fixed_remainder=291650
```

## Method

I used commit `dcd01151f8`. Planner citations below start in `crates/binary-jolt-planner/src/`, and verifier citations start in `crates/binary-jolt-verifier/src/`. The formulas, thresholds and field widths below come from the cited sources.

### Affine fold messages

For a lane with `K = 2^c` coefficients on `n = 2^d` positions, `N` multiplies by the polynomial variable and projects onto the first `K` basis elements. With independent challenges `a,b`, the prover folds adjacent even and odd messages to `(1+a)m_e + a m_o + b N(m_o)`. At position `x`, the verifier uses `a + b β(x)` as the odd multiplier before correcting for projection. See `whir/code.rs::DomainTable`, `whir/projection.rs::Projection` and `whir/fold.rs::fold_leaf`.

Both forms send the constant and quadratic coefficients `u_0,u_2`. For even and odd weights `w_e,w_o`, the extra fields are `e_0 = ⟨N(m_o),w_e⟩` and `e_1 = ⟨N(m_o),w_o⟩`. The verifier adds `b((1+a)e_0 + a e_1)` to the scalar claim update. Only `a` enters the weight's evaluation point. See `whir/fold.rs::RoundRecord` and `whir/fold.rs::FoldChallenges::next_claim`.

Each multiplication can raise the degree by one. After `k` folds the prover sends the high coefficients `h_K,…,h_{K+k−1}` once, after the next root or the final message. The verifier adds their evaluation to each folded query to recover the projected value in characteristic two. See `whir/wire.rs::WhirOpeningProof::write_body`, `whir/projection.rs::overflow_correction` and `whir/fold.rs::LeafFold::folded_leaf_view`. Plain folding uses `(1+a)m_e + a m_o` and omits both corrections. The size difference is `16 × (2k + k) = 48k` bytes.

### Limits of certification

The book gives the reason for the affine fold in [Commitment, The opening](../../docs/book/src/02-commitment.md#the-opening). Its mutual correlated agreement (MCA) theorem applies up to the Johnson bound, where several codewords may agree with a received word. [WHIR schedule search](../../docs/book/src/implementation/planners.md#whir-schedule-search) identifies the affine-combiner paper as ePrint 2026/2863. A Johnson list bound limits the number of candidates. MCA relates a candidate after folding to its parents.

**Johnson.** Write `q = 2^128`, `D = K+k−1` and `A = A₀+j+1` in zero-based round `j`. The planner charges
`ε_affine_MCA(n,D,A) + (1 + 2 L(n,D,A−1))/q`.
Here `L` is the Johnson list bound. The first term uses Theorem 4.10 with the recorded interpolation witness. The extra `1/q` covers the exceptional line `1+a=0` in the affine change of variables, and each parent contributes a degree-two claim residual. The theorem averages over the pair `(a,b)`. The planner has no bound for the conditional distribution with `b=0`. See `bounds.rs::affine_mca_at`, `bounds.rs::johnson`, `levels.rs::fold_rows` and `certificate.rs::verify_level`.

**Required scalar bound.** For arbitrary interleaved even and odd words, bound the probability over uniform `a` that their scalar fold agrees with a tuple of codewords of degree below `K` on a set of at least `A` positions, yet at least one input has no matching codeword tuple on that same set. The bound must specify the parent threshold, any agreement loss across rounds and the error at each width. In the Johnson regime it must cover all candidate tuples at the chosen list thresholds. The planner must combine the scalar MCA error with the claim residuals. It also needs the largest agreement `F` that the position check must reject, since the error for `Q` draws is `(F/n)^Q`. Today's `F = A₀+k−1` follows the affine thresholds. See `levels.rs::far_agreement` and `phases.rs::positions_error`.

**Unique decoding.** For degree below `K`, two distinct codewords coincide on at most `K−1` positions. Thus `2A > n+K−1` gives at most one candidate. A sampled trace still needs the scalar bound above for that candidate, including when a parent is far. Neither the book nor the planner supplies a scalar MCA bound for release in either regime.

**Paper scope.** ZOOK (ePrint 2026/391, Definition 3.19 and Lemma A.1) does give a scalar MCA bound of `(r+1)/q` for `r` allowed disagreements when `3r` is strictly below the code's minimum distance. That narrower condition is absent from the repository's certificate. Construction 11.1, step 3 sends two coefficients per round and step 1 separately sends a mask sum. The comparison here removes only Binary Jolt's affine fields.

**Existing scalar cases.** `row.rs::Role::kinds0` and `search.rs::Search::at_shape` offer trace levels only as Johnson or Exact. Exact opens all positions. Static0 can sample because trusted preprocessing supplied a codeword, with far agreement bounded by `K−1`. Neither case justifies applying its `2/q` fold error to a sampled prover commitment. See [Level kinds](../../docs/book/src/02-commitment.md#level-kinds), `levels.rs::Level::well_formed`, `certificate.rs::verify_row` and `whir/params.rs::Schedule::validate_records`.

[Soundness parameters](../../docs/book/src/07-soundness.md#security-target) requires `ε · 2^(−g) ≤ 2^(−128)` per phase and at least 127.133 bits on average after composition. `search.rs::level_caps` limits grinding by level. Without the missing fold error, neither more position queries nor a lower rate establishes that the phase fits its cap. I stopped before searching either plain regime.

### Reproducing the prices

The test `certificate.rs::tests::e6_fold_rule` uses `certificate.rs::check_trace` to rebuild the three rows in `scripts/binary_jolt_johnson_schedules.json`. As in E2, `t = log_T` and `row.rs::RowId::mu` gives `t+1` variables. I used the clear trace without salts, joins, added mask coordinates, initial commitment or external framing. I checked each level against `whir/params.rs::TraceContext::new` and counted the extra fields with `whir/fold.rs::FoldForm::slots` and `whir/params.rs::Level::overflow_len`.

I charged each level for its own entry, folds, overflow, queries, nonces and 8 bytes of counts. Later levels include their incoming 32-byte root and two 16-byte out-of-domain answers. The initial root and its two answers belong to the commitment. The test reconciles field costs to `levels.rs::body_from_rows` and the full sum to `phases.rs::evaluate`. The planner counts repeated leaves and shared authentication paths once, rounds the expected query bytes up per level and prices variable-length nonces. The wire uses 8 bytes per positive grinding site. See `cost.rs::query_bytes`, `cost.rs::expected_nonce_bytes` and `crates/binary-jolt-keccak/src/nonce.rs::write`.

I ran these commands from the repository root. Clippy initially rejected the test's printed output. I scoped the lint expectation to this test and reran all four Cargo commands.

```sh
export CARGO_BUILD_JOBS=5
cargo clippy --locked -p binary-jolt-planner --all-targets -- -D warnings
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner --success-output immediate e6_fold_rule
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner
cargo check --locked -p binary-jolt-planner --all-targets
rustfmt --edition 2021 --check crates/binary-jolt-planner/src/certificate.rs
git diff --check
git status --short
```

The full suite reported 43 passes and zero skips, including the new test. Clippy and the all-target check passed. Git showed only the test in `certificate.rs` and the new report directory. No checked-in generated file changed.

## Limits

I did not verify the review's security claims, prove hiding, certify a new schedule or measure runtime. No certified plain schedule establishes a rate change, so the commitment and NTT size changes remain unknown. The fixed remainder excludes any change in queries, grinding, sampling, masking and the final message. It cannot establish the [whole-proof byte budget](../../specs/zk-overview.md#performance).

## Changes for D15 and S3

Record the affine fold as the working choice and require S3 to account jointly for the extra round fields, overflow, opened leaves and commit-time answers. Keep the hiding argument open. Revisit plain folding once a scalar bound has an exact planner check, then rerun the schedule search and compare matched ZK rows before budgeting any savings.

RESULT: changes-plan Keep affine folding for pricing until the planner can certify sampled scalar folds on untrusted traces.
