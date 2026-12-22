# E2b. Mask placement options

> Planner estimates for mask placement options. 2026-12-22. Binary Jolt at `8d6120c0b9a`.
> The experiment used additional code at `4a0170ffcab`, separate from this branch.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

**Test A0 first.** Encoding the masks and seeds in the trace codeword adds **0–1 expected opening byte** for either mask size if the query count stays fixed, with or without salts. At `log_T` 20 and 22 that estimate requires one more bit of position grinding than the release cap permits. Keeping the caps instead adds up to **1,461 bytes unsalted or 1,493 salted** at 20, **796 or 812** at 22 and **zero** at 24 and 26. These are planner estimates of the first degree change alone, and today's WHIR cannot open those private coordinates. If the new encoding fails, doubling a one-sheet trace keeps one tree for **11,700–14,818** extra unsalted opening bytes, less than the cheapest independent openings I found.

## Added bytes

Each entry gives **unsalted / salted** bytes relative to the matching baseline. “Both” means either 4,096 or 8,192 cells. P means computed by the planner, S computed from source, E estimated by changing the degree in the planner's first level. All salts are expectations computed from the planner's draws. I rounded each difference after subtraction. B and D include the new 64-byte commitment. No row includes a new proof header, extra claim messages or the rest of a ZK protocol.

| Option | Cells | 20 | 22 | 24 | 26 | Other costs or limits |
|---|---:|---:|---:|---:|---:|---|
| A0 fixed queries E | 4,096 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | New encoder, private folding and certification. Higher grinding caps at 20 and 22 |
| A0 fixed queries E | 8,192 | 1 / 1 | 0 / 0 | 0 / 0 | 0 / 0 | Same |
| A0 release caps E | 4,096 | 1,460 / 1,492 | 796 / 812 | 0 / 0 | 0 / 0 | Same tree, 2 or 1 extra draws at 20 or 22 |
| A0 release caps E | 8,192 | 1,461 / 1,493 | 796 / 812 | 0 / 0 | 0 / 0 | Same |
| A1 unread trace cells S | Both | unavailable | unavailable | unavailable | unavailable | The bridge covers every half. Isolating existing padding would cost 0 / 0 in opening geometry where enough exists |
| A2 double one sheet P | Both | 11,700 / 11,544 | 14,648 / 14,537 | 13,061 / 13,061 | 14,818 / 14,818 | Double trace storage and encoding, change admission and weights |
| A2 double two sheets P | Both | 11,554 / 11,491 | 12,949 / 13,477 | 14,053 / 13,910 | 14,996 / 14,949 | From two sheets to four if slack cannot be isolated |
| B independent set 10 P | 4,096 | 27,735 / 28,230 | 27,735 / 28,230 | 27,735 / 28,230 | 27,735 / 28,230 | 16 MiB codeword, new native opening |
| B independent set 10 P | 8,192 | 30,021 / 30,501 | 30,021 / 30,501 | 30,021 / 30,501 | 30,021 / 30,501 | 32 MiB |
| B stock pricing rate 2^-10 P | 4,096 | 23,092 / 23,460 | 23,092 / 23,460 | 23,092 / 23,460 | 23,092 / 23,460 | 64 MiB, needs a registered set |
| B stock pricing rate 2^-10 P | 8,192 | 25,909 / 26,277 | 25,909 / 26,277 | 25,909 / 26,277 | 25,909 / 26,277 | 128 MiB |
| B lowest found P | 4,096 | 16,748 / 16,924 | 16,748 / 16,924 | 16,748 / 16,924 | 16,748 / 16,924 | 128 GiB, per-row check only |
| B lowest found P | 8,192 | 18,884 / 19,044 | 18,884 / 19,044 | 18,884 / 19,044 | 18,884 / 19,044 | 2 TiB, per-row check only |
| C advice padding S | Both | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | Only with sufficient public slack, a fresh root and changed advice weights |
| C full 64 KiB advice P | 4,096 | 3,790 / 3,771 | 3,790 / 3,771 | 3,790 / 3,771 | 3,790 / 3,771 | Double advice table, separate logical length from PCS size |
| C full 64 KiB advice P | 8,192 | 10,265 / 10,243 | 10,265 / 10,243 | 10,265 / 10,243 | 10,265 / 10,243 | Quadruple advice table |
| C full 128 KiB advice P | Both | 6,475 / 6,472 | 6,475 / 6,472 | 6,475 / 6,472 | 6,475 / 6,472 | Double advice table |
| C static or BitZ S | Both | unavailable | unavailable | unavailable | unavailable | Static key is reused. BitZ root comes too late |
| D join with lowest B P | 4,096 | 67,870 / 69,086 | 71,217 / 72,833 | 41,847 / 42,551 | 44,508 / 45,420 | Two trees, new joint bridge, fully opened tail |
| D join with lowest B P | 8,192 | 72,180 / 73,365 | 74,294 / 75,878 | 52,098 / 53,026 | 45,949 / 46,829 | Same |

## Method

I used the public trace opening on set 5, rate 1/2, shrink 2. The default comparison has one sheet, `T = 2^log_T` rows and two field cells per row. The two-sheet comparison starts one exponent higher. A committed program can choose a different joint opening with its static table. C holds that opening fixed. The sizes, configurations and 16-byte salt are inputs. All layout, degree, storage and framing counts below come from source unless marked as assumptions. All expected byte prices come from the planner, except A0 estimates.

### A0. One extended codeword

Here are the absolute trace opening prices, unsalted / salted. The last two columns keep the release caps. The third column keeps the release query count. The common trace commitment cancels.

| log_T | Trace P | Fixed Q, 4,096 and 8,192 E | 4,096 E | 8,192 E |
|---:|---:|---|---:|---:|
| 20 | 241,663 / 246,953 | 241,663 / 246,953 and 241,664 / 246,954 | 243,123 / 248,445 | 243,124 / 248,446 |
| 22 | 264,917 / 269,988 | 264,917 / 269,988 each | 265,713 / 270,800 | 265,713 / 270,800 |
| 24 | 292,514 / 298,002 | 292,514 / 298,002 each | 292,514 / 298,002 | 292,514 / 298,002 |
| 26 | 319,629 / 324,972 | 319,629 / 324,972 each | 319,629 / 324,972 | 319,629 / 324,972 |

ZOOK §1.2 and Definition 3.25 in ePrint 2026/391 require the encoding to hide the augmented message including the masks using the remaining seed. The mask and seed enter the same encoding before the first challenge. MORPS also commits pads with the witness. [Report 08](08-morps-zk-layer.md)'s 6,480 and 8,640 bytes are differences between pinned Ligero proofs, not measurements of this WHIR.

I assumed the seed allowance in [report 02](02-bj-pcs-surface.md) §3.4, **Q + 1 per lane** for Q level-zero queries. This is a sensitivity input. Neither the definition nor this planner establishes that it suffices for the two commitment samples, affine responses, overflow and other observations. I split M masks evenly across 32 lanes. Each has K = 2^(log_T−4) message coefficients and 2K positions. With e = M/32 + Q + 1 extra coefficients, the input degree bound becomes K+e−1 and the Johnson bound after five folds becomes K+e+4. The leaf stays 512 bytes. No second tree, new sample, mask payload or extra public overflow is charged.

| log_T | Release Q | Fixed-Q seeds per lane | Fixed-Q degrees, 4,096 / 8,192 | Position bits, cap → fixed | Q at cap | Degrees at cap, 4,096 / 8,192 |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 226 | 227 | 65,895 / 66,023 | 16 → 17 | 228 | 65,897 / 66,025 |
| 22 | 221 | 222 | 262,498 / 262,626 | 18 → 19 | 222 | 262,499 / 262,627 |
| 24 | 217 | 218 | 1,048,926 / 1,049,054 | 20 → 20 | 217 | 1,048,926 / 1,049,054 |
| 26 | 217 | 218 | 4,194,654 / 4,194,782 | 20 → 20 | 217 | 4,194,654 / 4,194,782 |

`crates/binary-jolt-planner/src/levels/e2b.rs::placement_degree` first reproduces each original first-level price and Q at e = 0. It shifts the agreement grid in `levels.rs::level_options`, recomputes lists and fold errors with `bounds.rs::johnson` and `bounds.rs::affine_mca`, and uses `levels.rs::body_from_rows` for queries, paths and nonces. Only the commit separation test rounds the augmented length up to a power of two. I recomputed the sampled bridge and next entry batching cost with the original claim count and left the rest of the schedule fixed.

For fixed Q I required the planner's minimum query count to equal Q, kept at least the original fold and bridge bits and minimized position bits up to 20, then bytes. The two over-cap trace sizes would need a policy change. The fixed-Q changes in expected nonce lengths are 0.105 and 0.968 bytes at 20, 0.048 each at 22 and zero elsewhere. At 20 the larger mask also raises fold grinding from 8 to 9 bits. The extra position bit doubles expected grinding work at that site. For the cap run I held position bits at the release cap, chose the cheapest grid point and repeated until the seed count agreed with Q. With seeds alone the corresponding estimates are +730 / 746, +795 / 811, 0 / 0 and 0 / 0. The comparison isolates the first degree increase. It does not certify a recursion over longer messages.

**Opening requirements for A0.** In the paths below, PCS means `crates/binary-jolt-pcs/src`, V means `crates/binary-jolt-verifier/src`, and prover and arith denote the matching crate source directories.

* PCS `commit.rs::commit_through`, `ntt.rs::Encoder::check_packed_rows` and `sample.rs::row_answers` encode and sample exactly the packed rows. Even `ntt.rs::Encoder::encode_extension` uses the prescribed message length. There is no private suffix input. V `whir/params.rs::Schedule::validate_records` requires k+c to equal the remaining variable count, then recurses on c. `whir/verify.rs::check_levels` checks the ordinary K+k bound.
* PCS `affine.rs::AffineLevel::fold_overflow` propagates the carries produced by affine multiplication above the projected K coefficients. V `whir/params.rs::Level::overflow_len` permits exactly k such fields at Johnson levels and zero at scalar levels. PCS `open/schedule.rs::Program::walk` sends them publicly. V `whir/verify/body.rs::Walk::message` absorbs them with the next root or the clear final vector. `whir/fold.rs::LeafFold::folded_leaf_view` removes their contribution before checking the projected word. Simply sending e more high fields would disclose folded information and cost 16e extra bytes at that level. It would also exceed the 64-field scratch bound in `whir/projection.rs::OverflowScratch`.
* The basis itself matters. V `whir/projection.rs::overflow_correction` uses X_(K+i) = Ŵ_c X_i. By `whir/code.rs::DomainTable::w_hat`, every such term vanishes at positions 0 through K−1. Appending random high coefficients this way would leave half the initial domain unchanged. A shifted evaluation domain or a different hiding basis needs consistent encoder, query, sample and projection rules.
* For a public constraint ⟨w,s⟩ = y, bind the extended input in the root and include it in the commitment samples. Batch y into the initial target after binding the claims. Apply the corresponding weight on the mask coordinates and zero on message and seed for this term. The verifier must evaluate that same weight under folding, including the part outside the cube. The current cube evaluator in V `whir/sample.rs::sample_weight` cannot express that suffix. Carry the folded private coordinates into the next encoding with fresh randomness and a hiding final check. Rework affine projection, the public carry boundary, code switching, sample separation, and the degree and hiding accounts. ZOOK's description of the folded mask and seed in the next oracle explains why a price with the old tail held fixed is incomplete.

### A1 and A2. Cells inside the cube

**No whole cell lies outside all opening claims.** V `verifier/openings.rs::verify_stream` uses a sheet fold and a column challenge or the growth path in `stages/reduce/cycles/columns.rs::finish`. V `whir/bridge.rs::slice_claims` combines both halves into 128 partials. Both paths cover the packed table, including padding. A cell can lack a logical assignment and still have a nonzero weight.

These counts come from running the layout code in `join/e2/placement.rs::placement_layouts`. I used RV64I and full mask 63, including Xbigint. The inputs b and r are the bytecode and RAM logarithms. Rows are zero-based and intervals exclude the end.

| Whole cells S | 20 | 22 | 24 | 26 | Location |
|---|---:|---:|---:|---:|---|
| Unread, RV64I | 0 | 0 | 0 | 0 | Neither half |
| Unread, full | 0 | 0 | 0 | 0 | No sheet |
| Unassigned, either, b=4 r=5, no records | 1,048,576 | 4,194,304 | 16,777,216 | 67,108,864 | Sheet 0, high half in [0,T) |
| Unassigned, either, b=r=20, no records | 0 | 0 | 0 | 0 | 231 columns used |
| Unassigned, full, b=r=20, MUL capacity T only | 0 | 0 | 0 | 0 | One sheet, 161, 156, 156, 146 native columns respectively |
| Unassigned, full, b=r=20, GF multiply capacity T only | 524,288 | 2,097,152 | 8,388,608 | 33,554,432 | Sheet 1, both halves in local rows [3T/4,T) |

Arith `layout.rs::Layout::new_with_configuration` and `layout.rs::Layout::from_widths` use 81 fixed columns plus 2^k−1 per address chunk of width k. Of 756 base shapes for each configuration (b from 1 to 28, r from 5 to 31), 29 leave the high half free. The small example uses 127 columns. For reservations I excluded every half touched by a direct column or a rectangle and merged the occupied row intervals. The full examples use V `statement.rs::FamilyDescriptor::new` and arith `integer/placement.rs::RecordPlacement::with_native_layout`. Placement can change the widths. These are geometry examples, not registered executions. Configuration and T alone do not fix logical slack.

V `admission/descriptor/rows.rs::general_sizes` bounds log_T at 28 and the committed row exponent at 32. V `admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` checks type limits and the integer budget. Arith `family/capacity.rs::capacity_charge` bounds the sum of declared capacities by T. Unused live slots remain reserved. V `admission/descriptor/mod.rs::NativePolicy::implementation_limit` limits M to one native sheet. Arith `family/segments.rs::Placement::allocate_until` can grow the committed table in powers of two. V `verifier/commitments.rs::commitment_geometry` derives the row exponent from the resulting sheet count.

For P sheets, A2 increases t = log_T + log₂(P) by one, subject to t < 32. It adds P sheets, 2PT cells or 32PT raw bytes. For P = 1 that adds 32, 128, 512 and 2,048 MiB respectively, plus the same proportional increase in encoded symbols and tree work. Use both halves of global rows [PT,PT+M/2). This requires a new placement rule. I subtracted the set-5 opening at t from that at t+1, assuming a selector gates the old trace claims. If adding the first growth sheet also triggers `open.columns`, budget separately for nine quadratic rounds and 128 partials, 9×40 + 128×16 = 2,408 stream bytes with positive grinding at every round (V `hosting.rs::Hosting::before_bigint_records`, `stages/reduce/cycles/columns.rs::round_count`, `proof/stream.rs::Stream::round_size`).

**Native weights.** V `whir/field.rs::pack` already makes cell 2i+h a field element for row i and half h. A native inner product needs no second bit bridge. Today's V `whir/verify.rs::WhirBits::opening_body` fixes the target to tau and the evaluator to BridgeWeight. Pass the combined target and evaluator to `whir/verify/body.rs::OpeningBody::run` and extend `whir/verify/join.rs::WhirBits::committed_with_selection` as well. Zero the old weights on the reserved region, then add the batched native weight there and its target to the claim. Preserve the sample terms. PCS `open.rs::trace_source`, `open/body.rs::Body::bridge`, `bridge.rs::BridgeTables::dense` and `open/body/affine_bridge.rs::FirstAffine::from_bridge` need matching inputs before the first fold, including backend paths. The prover must also preserve those cells when clearing padding in `plane/trace_ref.rs::clear_spare_columns`.

### B. Independent commitment

I set μ = log₂(cells), t = μ−1. The stock planner supports auxiliary pricing at inverse-rate exponents 9 and 10. I called `search.rs::search_row` for both and for set 10 (exponent 8). For lower rates a test-only adapter `search.rs::mask_row` calls the same `search.rs::Search::best` through d = 32. It keeps shrink 1, the agreement grid, the mandated first fold k = 5 and every legal successor in `geometry.rs::successors` (2–8 bits where available). I checked each returned row with `certificate.rs::verify_row`, including witnesses, minimum Q, phase target 2^-128 and byte totals. The policy fixes the first fold. Arbitrarily changing it would fail that check.

All four minima on this grid use one Johnson level with c = μ−5, d = c+r, five 13-bit fold grinding sites and rate 2^-r. The table gives planner opening bytes **before** the 64-byte commitment. Paths include query rounding. Fixed excludes the final message and nonces.

| Cells | r, d | Agreement | Q | Position / bridge bits | Leaves | Paths | Final | Fixed | Nonces | Opening / salted | Codeword S |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 21, 26 | 70,801 | 11 | 20 / 12 | 5,632 | 7,645 | 512 | 568 | 20.71 | 14,378 / 14,554 | 32 GiB |
| 2,048 | 21, 27 | 138,178 | 11 | 19 / 12 | 5,632 | 7,997 | 1,024 | 600 | 21.57 | 15,275 / 15,451 | 64 GiB |
| 4,096 | 21, 28 | 272,836 | 11 | 19 / 12 | 5,632 | 8,349 | 2,048 | 632 | 22.57 | 16,684 / 16,860 | 128 GiB |
| 8,192 | 24, 32 | 2,400,944 | 10 | 20 / 13 | 5,120 | 8,916 | 4,096 | 664 | 23.84 | 18,820 / 18,980 | 2 TiB |

The fixed part is 32μ + 48×5 + 8 bytes for rounds, affine extras including overflow, and counts (`phases.rs::fixed_part`, `levels.rs::body_from_rows`). Each initial commitment adds a 32-byte digest and two 16-byte answers. Encoding produces 2^(μ+r) field symbols, 2^d leaf hashes and 2^d−1 internal hashes. These sizes describe work, not peak RAM. PCS `commit.rs::encode_tree_only_on_host` can avoid retaining a full codeword. The planner's `prover_time.rs::commit_ps` covers only sample work, 152×2×2^μ model picoseconds. I did not time the initial NTT or tree.

Set 10 reproduced **27,671 and 29,957** opening bytes. Stock auxiliary pricing at r=9 gave 24,694 and 26,778, and r=10 gave **23,028 and 25,845**. The extended search uses the auxiliary 20-bit maximum. With the smaller trace rows' 12-bit cap instead, r=22 won for both at **18,286 and 20,751** bytes, plus 192 salt bytes each. Rates above r=10 pass individual row arithmetic only. `emit.rs::parse_row` excludes them, and neither auxiliary pricing series supplies a registered mask parameter set. These are minima among the tested schedules, not a universal lower bound. Even the cheapest rows reveal the final message under the existing protocol.

### C. Other commitments

For a single execution, prover `prover.rs::prove_in_execution_with` and `prover/batches.rs::prove_from_outer` give the following inventory. The static table is included to show where it enters even though preprocessing makes it. Family records occupy trace rectangles. Later roots inside WHIR depend on opening challenges.

| Configuration | Other roots and sizes from source | Eligible before challenges |
|---|---|---|
| Public RV64I | None | None |
| Committed program | Static bytecode and image in one key root, Static0 rate 1/8, no set ID. 2^(b_s+1) cells with b_s = 1+max(b, log_image_words−2) | None. A fresh mask would change the key |
| With advice | Static plus one genesis advice root, set 3, rate 1/8, 2^(w−1) cells | Advice only if freshly committed for this proof |
| With BitZ | Static if committed, plus at most one auxiliary root for the integer run, absent for a one-level plan. Shrink 1, sets 1–4 or 7–10, 2^(1+max(1,B−8)) cells | None without advice. Arithmetic challenges precede that root |
| Full | Same static, advice and BitZ roots when enabled. No separate per-family tree | Only fresh advice if present |

Prover `key.rs::commit_static_rows` uses V `commitment.rs::StaticGeometry::log_rows`. Prover `bitz/front/arithmetic.rs::IntegerRun::prove_arithmetic` commits after the prime and arithmetic protocol have started. V `bitz/plan/geometry.rs::Level::partial_log` assigns n−r+7 bits of exponent to each nonterminal partial table. B is the first such exponent plus one if there are more tables. V `bitz/plan/aux.rs::choose_rate` uses the symbol budget and closing costs. `bitz/auxiliary/mod.rs::AuxSource::new` derives the geometry and set. T alone fixes neither that plan nor program or advice length.

For L public advice bytes, w = max(5, ceil(log₂(ceil(L/8)))) ≤ 22. V `advice/mod.rs::AdviceRegion::new` derives the table from L, not the memory limit. The potential suffix is 2^(w−1)−ceil(L/16) cells. Prover `prover/advice.rs::CommittedAdvice::new_using` zero-pads them. V `advice/reduction.rs::full_weight` restricts the logical prefix, but `advice/reduction.rs::finish` still uses the column opening. Isolate the suffix, bind fresh randomness before any challenge and keep the logical reduction unchanged. Never reuse proof masks with an advice identity.

For any size use the set-3 HOST costs from the run at t = w−2 and t′ = max(t, ceil(log₂(ceil(L/16)+M))−1). Subtract old opening, commitment and applicable salts from new. If t′ > 20 the advice law would need to expand. For example, the source corpus `admission/descriptor/continuation_corpus.jsonl` includes L = 70,504 (3,785 spare cells, both sizes cost 6,475 / 6,472) and L = 676,296 (23,267 spare, both 0 / 0). These illustrate lengths only. A private table cannot rely on the current all-position openings at t ≤ 7. Growing the logical advice reduction too would add rounds beyond these prices.

### D. Forced join

I reused `join.rs::trace_sources`, `join.rs::select` and `join.rs::join` with the auxiliary row in place of the static source. I raised the shared bridge in the test copy to cover the larger of the two individual errors, then checked the planner's phase test and reconciled every byte component in `join/e2.rs::compare`. A join keeps both prefixes, authenticates both entrances at a common draw count, sends a new root and its scheduled samples, then opens a shared tail. The mask entrance alone costs 31,980–59,954 query bytes for the lowest B rows. The shared draws number 25–46 instead of 10–11 on the independent mask.

The selector chose two recursions in all eight comparisons and all eight r=10 controls. The two-recursion candidate shares a bridge, while B prices independent openings. Even against B with its own bridge, the forced joins lose with and without salts. Every selected forced tail opens all positions. This rules out a saving on this grid, not on every future schedule. The production verifier expects a static second source and does not admit these replacements.

### Accounting and reproduction

Planner `cost.rs::query_bytes` charges distinct leaf payloads and missing 32-byte Merkle siblings. For Q draws with replacement from n leaves I added 16n(1−(1−1/n)^Q) bytes per tree, or 16n for an exhaustive opening. Equal positions in separate trees need separate salts. I applied salts to the unsalted winners without reoptimizing. To compare against a clear trace instead, add the baseline trace salts of 5,289.92, 5,070.70, 5,487.47 and 5,343.88 bytes respectively for one sheet, plus any baseline advice salts when applicable. A2 can reduce salt cost when the new schedule draws fewer leaves.

I ran these commands from the worktree root at `8d6120c0b9a`. The prices come from the full test run. Search for `A0`, `HOST`, `B mu=`, `BEST`, `winner=`, `FREE` and `GF`. Other checks printed to the terminal.

```sh
rustfmt --edition 2021 --check crates/binary-jolt-planner/src/{levels.rs,levels/e2b.rs,search.rs,join/e2.rs,join/e2/placement.rs}
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate placement_prices
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate placement_
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate placement_degree
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo nextest run --cargo-quiet --locked -p binary-jolt-planner --success-output immediate
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo clippy --locked -q -p binary-jolt-planner --all-targets -- -D warnings
git diff --quiet HEAD -- scripts crates/binary-jolt-planner/data
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo check --locked -q -p binary-jolt-planner --all-targets
git diff --check HEAD
git status --short --untracked-files=all
```

Nextest ran 46 planner tests with 46 passes and no skips. These include `rust_table.rs::tests::committed_table_is_current` and `rust_table.rs::tests::default_committed_openings_use_r1_s2`. Only test code and this report changed. No generated file or selection changed.

## Limits

I measured no serialized proof, whole-program overhead, latency or memory use. The planner models variable-length nonces and count words. The execution stream uses 8-byte positive nonces and infers counts (V `proof/stream.rs::Stream::nonce`, `whir/verify/body/ordered.rs::Messages::hints`). The fractional A0 nonce differences therefore do not predict a change in stream length.

I did not implement A0, prove hiding, certify a combined ZK schedule, count actual seed observations, or price new batching, masked rounds, private carry handling, a hiding base case, continuation snapshots or the interaction with static joins. I did not test every admitted capacity vector. Beyond A0's first level, I omitted extra encoding coefficients. At fixed domain and grinding, higher degrees can require more queries and salts. Expanding a domain can lengthen paths. A new schedule can change either side of a delta, so its net change is unknown.

For S3, specify how the first fold preserves private mask and seed coordinates and how the verifier checks their linear constraints before relying on the A0 estimate. Reprice the whole recursion with that rule and a counted seed budget. Keep A2 as the one-tree fallback and B as the independent control.

RESULT: changes-plan, prioritize A0 and price private folding before committing to a second tree.
