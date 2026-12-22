# End-State Architecture and Route for Zero Knowledge in Binary Jolt

> 2026-12-22. Architecture proposal by an outside model reviewer. The investigation used Binary Jolt `dcd01151f8` as its baseline.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

Here “the spec” means the earlier ZK draft. HEAD refers to the investigation baseline. Upstream references use `a16z/jolt` at `853ab6046` for extension-points and `58ef3054b` for Whiteout, and `idealgroup/MORPS` at `d0f48a960`.

## Executive Recommendation and End-State Picture

**Recommended route (Question 1):** Adopt a **Compiled-Residual Hybrid** rather than the spec's pure white-box cover scheme, a VEIL-style generic compiler, or pure MORPS. Mask every prover-sent $\mathbb{F}_{2^{128}}$ message (round coefficients and evaluations) with one-time pads from a dedicated 64–128 KiB `PadTable` commitment using upstream Jolt's `jolt-zk::masking` (`ClaimDomain`, `PadLayout`, `ResidualRelation`), already pinned in `Cargo.lock` on `extension-points` (`853ab6046`). Batch all ~600 affine verifier checks into one deferred linear constraint and discharge all ~150–250 quadratic (`ProductRow`) terminal checks with **one standalone 8–9 round ZOOK-masked residual zerocheck** (< 0.1 ms CPU, ~2.0–2.9 KiB). Keep **trace-based ZK packing from *Sumcheck bit packing* (ePrint 2026/2770)** at the bit-packed bridge, **BitZ integer pads and 1-column committed quotient** over $\mathbb{F}_q$ (with one-time integer-pad masking plus a 4-round $\mathbb{F}_q$ zerocheck), and **coset-shifted Lin–Chung–Han (LCH) ZOOK ZK WHIR** with domain-separated salted leaves (16 bytes per leaf in v1) and `k_i >= 2` on every private level.

**Recommended continuations design (Question 2):** Adopt **Option (c), a two-tier continuation architecture**:

1. **Tier 1 (primary release-certified mode):** **Flat multi-chunk ZK continuations with a private hand-off.** Hide cut positions `t_c` and `final_pc` with a monotone `is_pad`/`cut_edge` bit column, commit boundary `(pc, r[0..32])` in a tiny ZK WHIR `Seam` commitment alongside a fixed-exponent ZK WHIR RAM snapshot `S_c`, retain each chunk's 64 KiB `PadTable` across one cut boundary, and open `(S_c, Seam_c, P_c, P_{c+1})` jointly in a ZK `SnapshotCertificate`. This hand-off preserves Binary Jolt's 127-bit provable ROM soundness certificate up to $2^{20}$ chunks at roughly +6–9% proof size and +5–10% prove time.
2. **Tier 2 (succinct opt-in mode):** **ZK recursion root over non-ZK child proofs.** Plug four boundary leaks in `binary-jolt-recursion` (`GroupContext`, `NodePublicInput`, `IntervalReceipt`, `RootVerification`) and prove only the root Node with the single-chunk ZK prover when constant (~380 KiB) proof size outweighs heuristic recursive Fiat–Shamir and +35–60% tree proving cost.

### End-State System Picture

At full production coverage (`RV64IM_ALL_XBIGINT`, all six add-ons, Keccak GKR, BitZ integer and all 10 Xbigint flavours, untrusted genesis advice, committed-program mode, SHA3-256 and Keccak-256 suites):

- **Non-ZK proofs and `ProgramKey` values remain byte-identical.** Clear proofs keep `ProofKind::RegisteredNative = 2` and existing static commitments; ZK proofs enter through dedicated `binary-jolt-zk-common`, `binary-jolt-zk-verifier`, and `binary-jolt-zk-prover` crates under a distinct proof kind, session tag, and certified ZK admission rows.
- **Zero edits to the ~30 CPU or CUDA sum-check kernels.** Every existing clear kernel in `binary-jolt-kernels` and `binary-jolt-cuda` computes the exact same clear round polynomials at unchanged degrees. Masking occurs exclusively at the `SumcheckRecorder` / wire boundary.
- **Single-source verifier formulas.** All 18 native `ConcreteSumcheck` relations, 13 `HostedMember` types, Keccak GKR, and BitZ Exponent GKR execute their terminal checks through `jolt_transcript::ClaimDomain<F128>` (`ClearDomain` in non-ZK; `OperandShapeDomain`, `RowsDomain`, and `ValuesDomain` in ZK). Prover and verifier derive `PadSchedule` from the exact same cached verifier counting replay.
- **Estimated single-chunk overhead at `log_T = 22..26` (base ~335–389 KiB):** **+12–23 KiB (+3.5–6.5%)** in proof bytes with 16-byte salted leaves (dropping to +7–18 KiB if unsalted `F128` leaf hiding is later proved), **+2–8%** prover time, and **< 10%** verifier time (~0.2–0.4 ms).

---

## 1. Route Selection and Required Changes to the Spec

### Comparison of Routes

| Criterion | Spec (pure white-box covers) | VEIL (`2026/683`) | Pure MORPS | **Compiled-Residual Hybrid (Recommended)** |
|---|---|---|---|---|
| **New security proof work** | High: chain HVZK across ~30 covered stages, fixes for 0-round and cross-stage checks, LCH/affine ZK WHIR, unsalted `F128` leaves, BitZ, duplicate calls, grinding | Very high: must extend VEIL from unique decoding (Remark 1.3 leaves list decoding open) to Johnson-regime WHIR, two fields (`F128` + dynamic `F_q`), and bit transpose | High: requires building a static 2-field verifier tape IR, porting orbit-form ring switch, and replacing Ligero with Johnson WHIR | **Lowest:** reuses proved Whiteout/MORPS pad-masking theorem + single ZOOK Lemma 6.2 zerocheck + ePrint 2026/2770 Thm 4.3 + salted LCH ZK WHIR + BitZ |
| **Invasiveness to ~30 sum-check stages** | **High:** injects `xi * (X_j^2 - X_j)` into every CPU and CUDA kernel, raises round degrees on 100–200 rounds, fails where `num_vars < factors` or checks cross stages | Medium-High: black-box only for single-field `F128` MIOP checks; still bespoke for `F_q` BitZ and bridge | Low on prover; high on verifier (needs tape IR rewrite of streaming verifier) | **Lowest:** zero modifications to any CPU or CUDA sum-check kernel; verifier terminal checks parameterized over `ClaimDomain<F128>` |
| **Proof size overhead (`log_T = 22..26`)** | +12–22 KiB (+3.5–6.0%) when honestly costed (see below) | +45–125+ KiB (+12–35% in BaseFold unique decoding; worse with unique-decoding WHIR) | ~+10–20 KiB if ported to WHIR | **+12–23 KiB (+3.5–6.5%)** with salted leaves; **+7–18 KiB** if unsalted proof later lands |
| **Prover time overhead** | +3–10% with separate mask commitment (+100% trace commit if `P_C` doubles `1 -> 2`) | +15–30% (higher if forced out of Johnson regime) | +3–10% | **+2–8%** (no degree bumps on trace sum-checks; `PadTable` commit < 0.2 ms; residual zerocheck < 0.1 ms) |
| **Extending to new precompile families** | **Hard:** author must assign distinct cover variables, enforce `log_cap >= factors`, ban cross-stage products, and patch CPU and CUDA kernels | Medium for `F128` checks; hard for `F_q` or non-algebraic checks | Easy once tape IR exists | **Easiest:** write the verifier check once over `ClaimDomain<F128>`, derive layout from capacities, add activity bit; CPU and CUDA kernels stay unchanged |

### Advantages of the Compiled-Residual Hybrid

1. **Covers are the actual source of invasiveness and hard failures, not ZOOK's back end.** Adding ZOOK's mask polynomial `U(X)` to a sum-check does not alter inner kernels, whereas per-evaluation covers `P'(gamma) = P(gamma) + xi * (gamma_j^2 - gamma_j)` mutate the witness polynomial `P -> P'` inside every sum-check kernel, bump round degrees, and require distinct variables `j` for every multiplied factor. Code inspection at HEAD reveals concrete cases where covers fail outright:
   - **BitZ Exponent GKR (`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify`):** Each arity-4 layer multiplies 4 child values `V_0 * V_1 * V_2 * V_3` over `parent_vars = column_log + slot_log + 2 * index`. Under ZK's mandatory 1-column terminal (`column_log = 0`), a 1-level BitZ plan has `parent_vars = 0` at layer 0 (the verifier skips the sum-check and checks `claim == V_0 * V_1 * V_2 * V_3` directly) and `parent_vars = 2` at layer 1; even a 2-level plan can have `parent_vars = 3` at layer 0. Assigning 4 distinct cover variables is impossible when `parent_vars < 4`.
   - **BitZ `piop.outer` (`crates/binary-jolt-verifier/src/bitz/piop/verify.rs`):** Has `log_slots` rounds (0 when 1 slot, 1 when 2 slots), where covering `A_e` and `B_e` on 2 distinct variables is impossible without padding `log_slots >= 2`.
   - **Cross-stage Xbigint product (`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with`):** Already violates spec Rule 2 at HEAD by multiplying prover-sent `digits[i]` from `memory.bytecode` into the linear `TensorClaim` weights for committed `mirror_i` columns opened in `reduce.cycles` and `open.columns`.
   - **Same-slice mirror products and high-arity products:** `ChunkMirror` (`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs`) and pointer mirror certificates (`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs`, `crates/binary-jolt-verifier/src/stages/link/binary/gf.rs`, `crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs`, `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs`) multiply two linear projections of the same committed column slice, while `RouterCycleShift`/`Compare` (4 factors), `RamRaProduct`/`BytecodeReadCycle` (up to 5–12 chunks), `SparseCheck` (4 factors), and `PointerCertificate`/`FamilyCheck` (up to 8 factors) would require cover-variable management across ~30 kernels and fail whenever `log_cap < factors`.

2. **One-time-pad masking plus a tiny residual zerocheck solves every one of these failures at essentially zero extra byte cost.**
   - Across a full production Binary Jolt proof (all 8 core batches, 13 hosted member types, `open.columns`, `advice.reduction`, 12-layer Keccak GKR + 2 tail sum-checks, BitZ Exponent GKR), the prover sends roughly 2,700–3,200 `F128` elements.
   - Masking every sent `F128` element as `\hat v = v + p_k` uses **fewer** pad cells than ZOOK masked sum-checks (`k * d` vs `(k + 1) * d` plus bumped covered rounds), eliminates `\tilde{\mu}` messages, eliminates extra `\epsilon` batching challenges per sum-check, keeps exact non-ZK `round_pow_bits(d)` grinding, and makes every round consistency check an `AffineRow` over the pads.
   - All ~600 `AffineRow`s batch via one verifier challenge `\chi` into **1 linear constraint** on `PadTable` (0 wire bytes).
   - Counting every non-linear `F128` verifier check across the entire production pipeline yields only **~150–250 `ProductRow`s** (`L_j(p) * R_j(p) = O_j(p)` over `PadTable`), requiring only ~100–150 intermediate auxiliary slots `\hat w_j` (1.6–2.4 KiB, because `ClaimDomain::products_into` omits slots for each check's final product).
   - One standalone `m`-round ZOOK-masked zerocheck (`m = ceil(log_2 max(M, 4))` in `{8, 9}`) over `eq(tau, X) * (A'(X) * B'(X) + C(X))` with two covers (`xi_A * (X_0^2 + X_0)`, `xi_B * (X_1^2 + X_1)`) and one pad (`pi_C`) proves all `M` `ProductRow`s in **< 0.1 ms on CPU**, adds **~0.5 KiB** on the wire, and emits **4 linear constraints** on `PadTable`. Every `ProductRow` involves only `PadTable` entries (never the gigabyte-scale witness `Bits`), because witness evaluations connect strictly linearly at the bridge via `v_c = \hat v_c + p_c`.

3. **Why VEIL and pure MORPS lose here.**
   - **VEIL (`2026/683`)** operates in the unique-decoding regime (`delta <= Delta / 2`, leaving list decoding open), assumes a single-field MIOP over a multiplicative-domain RS code, cannot black-box compile dynamic-prime BitZ over `F_q` or the characteristic-2 bit transpose, and adds +12–17% proof size (+125 KiB at `2^{25}`) and +22–28% verifier time even before leaving the Johnson regime.
   - **Pure MORPS (MORPS `docs/zk-pads.md`)** relies on a static pre-recorded verifier tape DAG (`MORPSA20`) over one field and a Ligero commitment. Binary Jolt has a dynamic streaming Rust verifier across two fields (`F128` and post-commitment `F_q`) and Johnson-regime WHIR. The Compiled-Residual Hybrid extracts the exact part of MORPS that works best here (one-time-pad front end + compiled quadratic residual) via upstream `jolt-zk::masking`, while keeping Binary Jolt's streaming architecture, WHIR, trace-based packing, and BitZ.

### Concrete Changes Required to the Current Spec

1. **Replace per-evaluation covers across the ~30 `F128` stages with Whiteout/MORPS one-time-pad masking + one 8–9 round ZOOK-masked residual zerocheck.** For BitZ over `F_q` (only two sum-checks, `piop.outer` and `piop.inner`), similarly mask rounds and `A, B, C` with `(b + 128)`-bit integer one-time pads and prove the `E <= 12` quadratic checks `A_e * B_e - C_e` with one tiny 4-round `F_q` masked zerocheck (leaving both CPU and CUDA BitZ kernels untouched and handling `log_slots < 2`). Fix `BigintRecordCheck` to send `d <= 8` masked `mirror_i(g*)` evaluations so `digits[i] * mirror_i(g*)` becomes `d` ordinary `ProductRow`s and `HostedFamily` batches with public challenges.
2. **Place `F128` pads in a dedicated small `PadTable` commitment (`2^{12}`–`2^{13}` `F128` symbols = 64–128 KiB), NOT in spare cells of `Bits`.** Code audit of `crates/binary-jolt-arith/src/layout.rs::Layout::chunk_counts` proves that native trace layouts use 216–249 of 256 columns by default (and at least 153 even at maximum chunk splitting `d = 12`). Every row in sheet 0 (`P_C = 1`) straddles both `[0..128)` and `[128..256)`, leaving **zero untouched packed `F128` symbols** when `P_C = 1`. Tight `P_C = 1` workloads also let `UnifiedPlan::select_full` consume spare bit columns; adding ~1–2 columns of masks risks tipping `P_C: 1 -> 2` (+14 KiB proof, 2x trace commitment cost). Furthermore, bit-packed masks in `Bits` sit behind the bit-transpose bridge and cannot serve post-`reduce.cycles` masks cleanly. A separate 64–128 KiB native-`F128` `PadTable` requires no bit-transpose bridge, commits in < 0.2 ms, and joins directly into the WHIR opening via `crates/binary-jolt-verifier/src/whir/verify/join.rs::Selection::Join` (+3–6 KiB).
3. **Fix three technical gaps in the ZK WHIR opening:**
   - **Coset-shifted LCH encoding:** The earlier ZK draft writes `f_hat(x) + x^M * r(x)` on a zero-avoiding domain, whereas Binary Jolt evaluates in the LCH novel basis `X_w` on the linear subspace `S_d`, which contains `0` (`x^M * r(0) = 0` leaks `f_hat(0)`). Shift the evaluation domain to a disjoint affine coset `S_d + eta` (as in Diamond `2025/1015`) and pad at the high end as `f_hat(x) + W_c(x) * r(x)`.
   - **Affine combiner and masked overflow:** Extend ZOOK's code-switching and folding proof from plain multilinear folding to Binary Jolt's Johnson-regime affine combiner `m' = (1 + a) * m_e + a * m_o + b * N(m_o)` (`crates/binary-jolt-verifier/src/whir/projection.rs`), masking both the `k_i` overflow coefficients per level and the `[u_0, u_2, e_0, e_1]` round records.
   - **Hiding Merkle leaves at 128-bit security over `F128`:** `crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf` hashes raw leaf bytes with no position prefix or level tag, violating ZOOK Lemma B.2's `H(x, f(x))` hypothesis. Worse, at `Q approx 2^{127.133}` RO queries over `F128`, any level with `k_i = 1` (`K = 2`) leaves only `2^{-128}` min-entropy per leaf before multiplying by query count, and `Exact` (`Queries::All`) levels open every leaf. Require `k_i >= 2` (banning `Exact` on private tables), add domain separation `H(suite, level, pos, salt, leaf)`, and use **16-byte per-leaf salts** (~5.3 KiB) in v1 as the provably safe default until an `F128` affine-combiner Appendix B proof retires salts.
4. **Update the BitZ planner and `levels == 1` quotient commitment:** `crates/binary-jolt-verifier/src/bitz/plan/schedule/frontier.rs` produces zero 1-column chains for `BitzVersion::DEFAULT` today, and under `BitzVersion::XBIGINT` at `n = 36` (`P1_LOG_N_LIMIT`), the minimum-work 1-column chain `[12, 9*12]` plus prime-sampler work totals ~144,008 > `work_budget = 131,072` (while `n <= 35` and all `RUN_PROFILES` at `log_N = 32..33` fit comfortably). Enforce `terminal_column_log == 0` under ZK rows, either cap ZK `P1_LOG_N_LIMIT = 35` or raise `XBIGINT.work_budget` to ~160,000, strictly commit `k` as `r` bits (`0 <= k < R`, ensuring `|T - k*q - lift(u_hat)| < R*q < 2^{128} < 2(2^{128} - 1)`), and commit a minimal post-`piop.inner` auxiliary table for `k` even when `levels == 1`.
5. **Eliminate all remaining live-count and advice-length leaks:** Besides M and Xbigint `prefix_mass`, replace live-count `class_tiles` and `TileTable` in `Zbc`, `Xgf128`, `Zicclsm` straddles, and port families with committed activity bits; remove the `tiles.live() == 0` branch and `!high.is_zero()` check in `crates/binary-jolt-verifier/src/stages/link/binary/gf.rs`; ban the legacy non-port live-count fallback in `crates/binary-jolt-verifier/src/hosting.rs::bigint_record_bits`; and remove exact `byte_length` from ZK `AdviceIdentity` (padding advice to its public `log_words` capacity).
6. **Keep trace-based packing in v1 and defer the MORPS orbit form.** *Sumcheck bit packing* (`2026/2770`, Fig. 2, Thm 4.3) already matches Binary Jolt's `beta_0 = 1` polynomial basis (`crates/binary-jolt-verifier/src/whir/field.rs`), reuses the existing 128 Frobenius-power `eq` evaluation pattern (`crates/binary-jolt-verifier/src/whir/bridge.rs::BridgeWeight`), absorbs `p_Y = sum_c lambda_c * p_c` directly via `X_N`, and batches multiple private commitments under one `(r, b)` and `A`. MORPS's orbit-form ring switch saves ~2 KiB per commitment but restructures `crates/binary-jolt-verifier/src/whir/bridge.rs` and `PhiTables`; treat it as an optional post-v1 optimization. (Static `ProgramKey` columns in committed-program mode depend only on public inputs and challenges and remain clear.)

---

## 2. Continuations: Best End State for Multi-Chunk ZK Executions

### Recommendation: Option (c), Two-Tier Continuations (Certified Private Flat Hand-Off + Optional ZK Recursion Root)

The spec rejects flat multi-chunk ZK proofs solely because a private hand-off did not exist when it was written, and delegates all multi-chunk ZK to a recursion root. Code audit at HEAD (`docs/book/src/07-soundness.md`, `crates/binary-jolt-verifier/src/admission/`, `crates/binary-jolt-recursion/`) shows why relying on recursion alone is an unsatisfactory end state:

- **Flat continuations** are Binary Jolt's **only** release-certified, 127.133-bit provably sound multi-chunk protocol (`896` entries in `CERTIFIED_PROFILES`, up to `2^{20}` chunks, all 32 Zicclsm configurations, both hash suites).
- **Recursion (`binary-jolt-recursion`)** is fully implemented end-to-end (including both `ChunkBackend::Cuda` and `GpuNodeProver`, fixing an outdated note in `docs/book/src/future/recursion.md`), yet it remains `RecursionPolicy::Experimental` with **no certified soundness level** (heuristic concrete Fiat–Shamir inside RV64I, `2N - 1` union-bound loss), is capped at `2 <= N <= 256` chunks, excludes public-program and unadvised runs, adds roughly **35–60% extra proving work** (~15–18M Node rows per `T26` ETH chunk, ~4 chunks per `2^{26}` leaf, fan-in 2–4 merges at ~15M rows/child), and currently leaks `AdviceIdentity`, `genesis_log_ram`, `chunk_count`, `advice_bytes`, and `final_pc` at the root.

A **two-tier end state** delivers both provable 127-bit security at low prover cost and `O(1)` proof size when needed:

### Tier 1 Construction: Certified Flat Chunks with Private Hand-Off

In Binary Jolt at HEAD, no Keccak, BitZ, Xbigint, Xgf128, Zbc, or straddle state crosses a cut. The entire boundary state across cut `c` is `(pc_c, r_c[0..32], RAM_c)`, plus local chunk fields `(t_c, final_pc, n_c)` and shared `AdviceIdentity`. Because `ChunkAssembler` commits outgoing cut state **before** proving chunk `c` (`crates/binary-jolt-prover/src/continuation/`), the private hand-off builds directly on the existing cut and seal architecture:

1. **Hide `t_c` and `final_pc` in characteristic 2 via a monotone `is_pad` bit column (1 bit/cycle in `Bits`):**
   - Enforce `is_pad(0) = 0` and `is_pad(j) * (1 + is_pad(j + 1)) = 0` for `j < T - 1`. Over `{0, 1}^T`, monotonicity guarantees `is_pad = 0^{t_c} 1^{T - t_c}` for a unique `t_c in [1, T]` without integer counting.
   - Define `cut_edge(j) = (1 + is_pad(j)) * is_pad(j + 1)` for `j < T - 1` and `cut_edge(T - 1) = 1 + is_pad(T - 1)`. Exactly one cycle `j = t_c - 1` has `cut_edge(j) = 1`.
   - Enforce `is_pad(j) = 1 => PC(j) = pad_pc` (already implied by PAD semantics), `(1 + cut_edge(j)) * (next_pc(j) + PC(j + 1)) = 0` for `j < T - 1`, and `cut_edge(j) * (next_pc(j) + pc_out) = 0`. Both `t_c` and `final_pc` disappear from the chunk header and from `BytecodeReadAddress::with_cut`.
2. **Commit boundary `(pc_c, r_c[0..32])` and RAM snapshot `S_c` in ZK WHIR before chunk `c` proves:**
   - **Fixed RAM extent:** Fix `n_c = log_K_ram` for every cut to hide per-chunk RAM high-water marks and `log_K_ram` variation. Commit `S_c` using coset-shifted salted ZK WHIR (hiding root and private OOD samples).
   - **Tiny `Seam_c` commitment:** Pack `pc_c` (1 word) and `r_c[0..32]` (32 words, enforcing `x0 = 0` and words `>= 32` zero via fixed-zero bit positions) into 16 256-bit rows (`32` `F128` symbols) committed with ZK WHIR (`Seam_c`). Bit-packing guarantees Booleanity of every register and PC bit automatically.
3. **Link chunk `c` and chunk `c + 1` via `P_c` (64 KiB) in a ZK `SnapshotCertificate_c`:**
   - Size each chunk's `PadTable` commitment `P_c` with ZOOK seed length `3 * Q_P + 1` (around 150 extra symbols out of 4,096) so `P_c` stays statistically hiding across up to 3 linear openings: once inside chunk `c`, once in `SnapshotCertificate_{c-1}` (incoming boundary), and once in `SnapshotCertificate_c` (outgoing boundary).
   - During chunk `c`, `RegistersValEvaluation` masks `R_in(a_reg, r_bit)` and `R_out(a_reg, r_bit)` with pads in `P_c`; `BytecodeReadAddress` masks `pc_in(r_bit)` and `pc_out(r_bit)` with pads in `P_c`; `RamValEvaluation` masks the 256 snapshot columns `C_in` and `C_out` with pads in `P_c`. Chunk `c` exports the masked claims, their `PadIndex` offsets, and the existing 32-byte post-terminal `seal_c` (which depends only on the public transcript and remains simulatable).
   - Retain `P_c` (only 64 KiB RAM, not `Bits_c`) across one cut. `SnapshotCertificate_c` binds `(key_digest, cut, N_ram, S_c, Seam_c, P_c, P_{c+1}, masked_requests, seal_c, seal_{c+1})`, runs batched trace-based ZK bit packing on `S_c` (sharing one `(r, b)` and `A` across `out` and `in` via Remark 4.4) and `Seam_c`, and verifies **one joined ZK WHIR opening** over `(S_c, Seam_c, P_c, P_{c+1})` proving `S_c(out) + p_{out,c} = \hat v_{out,c}`, `S_c(in) + p_{in,c+1} = \hat v_{in,c+1}`, and the matching `Seam_c` equations for `pc_c` and `r_c`.
4. **Shared advice and uniform profiles:** Commit genesis advice once with ZK WHIR (capacity `log_words`, hiding `byte_length`), open in chunk 0, and absorb the same hiding `AdviceIdentity` in chunks `1..N-1`. To prevent per-chunk capacity-profile side channels, use one uniform `RunProfile` across chunks; only total chunk count `N`, `log_T`, `log_K_ram`, and the uniform profile stay public.

**Cost of Tier 1:**
- **Proof size:** +12–23 KiB per chunk (+3.5–6.5%) and +10–18 KiB per `SnapshotCertificate` (batched trace-based packing ~4–6 KiB, ZK WHIR + salted leaves ~4–8 KiB, joined `P_c`/`P_{c+1}` ~2–4 KiB), totaling **+6–9%** over non-ZK flat continuations (`O(N)` total).
- **Prover time & RAM:** **+5–10%** prove time; +64 KiB retained per active cut (`P_c`); full CPU and future GPU compatibility.
- **Soundness:** Preserves Binary Jolt's 127-bit provable ROM security up to $2^{20}$ chunks.

**Changes needed from HEAD for Tier 1:**
- `binary-jolt-arith` & `binary-jolt-verifier`: add optional `is_pad` bit column to ZK continuation layouts; add the 3 monotone/cut-edge constraints in `spartan.outer` / `memory.bytecode` (`BytecodeReadAddress`); add `ZkContinuationHeader` omitting `t_c`, `final_pc`, `pc_in`/`pc_out`, `r_in`/`r_out`, and `n_c`; generalize `crates/binary-jolt-verifier/src/whir/verify/snapshot.rs::verify_snapshot_pair` to joined ZK WHIR over `(S_c, Seam_c, P_c, P_{c+1})`.
- `binary-jolt-prover`: populate `is_pad` in `crates/binary-jolt-prover/src/continuation.rs::ChunkAssembler`, commit `Seam_c` alongside ZK `S_c`, retain 64 KiB `P_c` in `crates/binary-jolt-prover/src/continuation/certificate.rs::CertificateWorker`.
- `binary-jolt-planner`: generate certified `ZK_CERTIFIED_PROFILES` rows covering multi-opening `P_c` and ZK snapshots.

### Tier 2 Construction: Optional ZK Recursion Root Over Non-ZK Children

When a caller wants `O(1)` proof size (~380 KiB) and accepts experimental recursive Fiat–Shamir:

- Run all base chunks, snapshot certificates, and non-root internal nodes in **non-ZK** mode (zero base-chunk ZK overhead; uses existing `ChunkBackend::Cuda` and `GpuNodeProver`).
- Prove **only the root Node** with Milestone 4's single-chunk ZK prover (note: the Node guest never executes `Xbigint`, though full-config single-chunk ZK already supports it).
- **Four required fixes at HEAD (`crates/binary-jolt-recursion/` and `crates/binary-jolt-verifier/src/join/`):**
  1. Remove `CheckedAdvisedExecution::canonical_bytes()` (`AdviceIdentity`) and `genesis_log_ram` from public `GroupContext::canonical_context` (`crates/binary-jolt-verifier/src/join/group/context.rs`); propagate `AdviceIdentity` privately across leaf `InteriorPort`s instead (optional: also hide `chunk_count` inside a public cap).
  2. Remove exact `advice_bytes` from public `NodePublicInput` (`crates/binary-jolt-verifier/src/join/union/input.rs`) by padding root advice to `NODE_ADVICE_BYTES` (or hiding advice length under `log_words`).
  3. Normalize or fix `Port::Completion { final_pc }` (`crates/binary-jolt-verifier/src/join/group/receipt.rs`) so the halt PC does not leak which exit branch terminated execution.
  4. Refactor `crates/binary-jolt-recursion/src/recursion_root.rs::RootVerification` so root verification takes only trusted program key, node key, descriptor, and public I/O (`JoltDevice`), never chunk 0's raw `chunk_context` or `chunk_request`.

---

## 3. Architecture, Crate Graph, Shared Representations, and Whiteout Comparison

### Proposed Crate Graph

```text
                       [upstream a16z/jolt @ extension-points (853ab6046)]
                       jolt-field, jolt-poly, jolt-sumcheck, jolt-transcript
                                        jolt-zk (default: verifier-only)
                                                      |
        +---------------------------------------------+------------------------------------+
        |                                             |                                    |
        v                                             v                                    v
binary-jolt-arith, integer,              binary-jolt-zk-common                    binary-jolt-verifier
isa, transcript, keccak-gkr          (strict verifier lints, zkvm-ok)            (unchanged non-ZK bytes)
        |                                  |                   |                   |             |
        +----------------+-----------------+                   +---------+---------+             |
                         |                                               |                       |
                         v                                               v                       |
              binary-jolt-zk-verifier                          binary-jolt-pcs                   |
         (strict verifier lints, zkvm-ok;                     (coset NTT, salted                 |
          ZERO prover/pcs/kernels/cuda deps)                   Merkle, multi-claim)              |
                         ^                                               |                       |
                         |                                               v                       |
                         +-------------------- binary-jolt-zk-prover <---+---- binary-jolt-prover
                                                (jolt-zk/masking-prover;       (ProvingBackend,
                                                 ZERO cuda deps)                SumcheckRecorder)
                                                        ^                              ^
                                                        | (later, Milestone 6)         |
                                                        +--------- binary-jolt-cuda ---+
                                                        |
                                            binary-jolt-recursion (optional ZK root driver)
```

**Crate responsibilities:**

- **`binary-jolt-zk-common`** (strict verifier-closure lints `#![forbid(unsafe_code)]`, `target_os = "zkvm"` compatible): defines `ProofKind::RegisteredZk = 3`, `ZkSession` domain tags, `MaskRegionLayout` (`PadSchedule` + `BitzPadLayout`), `DeferredLinearList`, `ZkWhirParams` (`CosetShift`, seed sizes, `k_i >= 2`, `LeafHidingMode`), `ResidualZerocheckShape`, and thin adapters over `jolt-zk::masking` (`PadLayout`, `MaskedMessages`, `ResidualRelation`, `ClaimDomain`). Depends on `jolt-zk` with **default features only** (pulls zero BlindFold, `jolt-crypto`, or `jolt-r1cs` dependencies).
- **`binary-jolt-zk-verifier`** (strict verifier-closure lints, `target_os = "zkvm"` compatible, zero prover/PCS/CUDA dependencies): exposes `verify_zk(ZkVerifyRequest)` and `verify_zk_flat(...)`, ZK admission policy/rows, cached counting replay (`PadSchedule::derive` via `ShapeTranscript` + `OperandShapeDomain`), masked stage replay over `RowsDomain`, trace-based packing bridge verifier, 8–9 round `F128` and 4-round `F_q` residual zerocheck verifiers, BitZ committed-quotient verifier, ZK WHIR opening verifier, and ZK `SnapshotCertificate` verifier.
- **`binary-jolt-zk-prover`** (depends on `jolt-zk/masking-prover`, `binary-jolt-prover`, `binary-jolt-pcs`, `binary-jolt-zk-verifier`, no CUDA dependency): exposes `prove_zk_in<B: ProvingBackend>(...)`, `ZkStreamRecorder` (implementing `jolt_sumcheck::SumcheckRecorder<F128>`), CSPRNG-seeded `PadTable` committer, `ValuesDomain` auxiliary filler + residual zerocheck provers, trace-based packing prover, ZK WHIR committer/opener, BitZ integer-pad/quotient prover, and private flat continuation prover.

### Stage Entry Seam: Compile-Time Generics (Not Runtime Flags)

1. **Prover seam (`R: SumcheckRecorder<F128>` + `MaskSink`):**
   - Generalize `binary-jolt-prover`'s 8 core batch drivers (`impl_binary_stage_prover!`, `HostedRecorder`), `advice::reduce_stream`, `open.columns`, and BitZ Exponent GKR from hardcoded `StreamRecorder` to generic `R: SumcheckRecorder<F128>`. Add a small `MaskSink` trait for the two non-`SumcheckRecorder` stages (`binary-jolt-keccak-gkr` and `bitz/piop`).
   - Clear proving instantiates `StreamRecorder` (byte-identical output, zero branches). ZK proving instantiates `ZkStreamRecorder`, which masks each outgoing round coefficient and terminal evaluation with the next pad from `CommittedPads`, absorbs into the transcript, and runs the exact same `PreparedPow::search` grinding.
2. **Verifier seam (`D: ClaimDomain<F128>`):**
   - Parameterize the terminal check methods of the 18 native `ConcreteSumcheck` relations, 13 `HostedMember`s, Keccak GKR (`layer_term`, `project_product`, `verify_tail_inner`), and BitZ Exponent GKR over `jolt_transcript::ClaimDomain<F128>`.
   - Clear verification monomorphizes with `ClearDomain` (direct `F128` arithmetic, zero heap allocation). ZK verification runs the exact same Rust functions with `OperandShapeDomain` (counting pass) and `RowsDomain` (verification pass), while the ZK prover runs them with `ValuesDomain` (auxiliary witness computation). No duplicate protocol equations can drift between clear and ZK.

### Shared Representation of the Mask Region and Deferred Linear Constraints

- **Mask region (`PadSchedule` + `PadTable` + `BitzPadLayout`):**
  - `PadSchedule::derive(checked_inputs)` runs the verifier's own masked replay once over `ShapeTranscript` + `CommittedPadsView::counting()` + `OperandShapeDomain` (using `OperandRule::Affine`) and caches the result by shape digest. Both prover and verifier call this single function.
  - `PadTable` is a flat `2^{\mu_P}`-element `F128` vector (`\mu_P in {12, 13}`, 64–128 KiB) laid out into deterministic contiguous slices: `[base_messages | aux_slots | residual_zook_masks_and_covers | bridge_trace_pads | seam_pads]`.
  - `BitzPadLayout` reserves a deterministic bit rectangle (`~160 * (b + 128)` bits, ~40 KiB) inside the BitZ bit vector before `q` is drawn, plus an `r`-bit quotient `k` slice in the post-`piop.inner` BitZ auxiliary commitment.
- **Deferred linear constraint list (`DeferredLinearList`):**
  - One shared accumulator collecting `DeferredConstraint { terms: Vec<LinearTerm>, target: F128 }` entries in transcript order, where `LinearTerm` is `PadSparse(Vec<(PadIndex, F128)>)`, `PackedBridge { table: TableId, weight: BridgeLinearWeight }`, or `TableEval { table: TableId, point: Vec<F128>, scale: F128 }`.
  - Every stage appends to this single list: (i) 1 batched `AffineRow` entry, (ii) 4 entries from the residual zerocheck (`A(r)`, `B(r)`, `C(r)`, `U(r)`), and (iii) 1 trace-based packing entry per private bit-packed commitment (`Bits`, optional `BitzAux`, optional `Advice`, optional `S_c`/`Seam_c`). Before WHIR opening, verifier challenges batch all entries per table into one `(sigma_T, CombinedLinearWeight_T)`.

### Layering ZK Opening on Existing WHIR Code

Reuse ~75% of `binary-jolt-pcs` and `binary-jolt-verifier::whir` directly (additive NTT SIMD kernels, Merkle multiproof layout and pruned-layer streaming, `Projection`, `OverflowScratch`, `LeafFold`, `ClaimBatch`, `FoldChallenges`, `JoinSchedule`, `binary-jolt-planner`) and layer four additive hooks without touching clear `WhirBits`:

1. **Coset-shifted LCH encoding:** Add a `CosetShift` offset `eta` to the additive NTT evaluation domain `S_d + eta` (disjoint from `S_c`) and append `(mask || seed)` under `W_c(x)`.
2. **Code-switching & masked affine combiner:** At each level `i -> i + 1`, commit `(folded_msg || folded_old_seed || ood_pad || new_mask || new_seed)`, mask the `k_i` overflow coefficients and `[u_0, u_2, e_0, e_1]` fold records, evaluate commit/OOD samples with private zero-evaders, and apply the base-case mask `g + gamma * f` on the final clear vector.
3. **Parameterized Merkle leaf hasher:** Keep clear `hash_leaf` unchanged; add `hash_zk_leaf(suite, level, pos, salt_16, leaf_bytes)` for ZK WHIR.
4. **Multi-claim `OpeningBody` + `Selection::Join`:** Generalize `crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::run`'s single `bridge` closure to `CombinedLinearWeight` driven by `DeferredLinearList`, and reuse `crates/binary-jolt-verifier/src/whir/verify/join.rs::Selection::Join` to open `(Bits, PadTable)` (plus `Static` in committed-program mode, or `(S_c, Seam_c, P_c, P_{c+1})` in flat ZK continuations) in one shared WHIR recursion tail.

### Keeping CUDA (`binary-jolt-cuda`) Ready for Future Adoption

In HEAD, `CudaSession` (`crates/binary-jolt-cuda/src/backend/proving.rs`) bypasses `BinaryJoltBackend` (`PrepareKernelWithPlane`) and plugs in at whole-batch granularity via `ProvingBackend` (`outer_stream`, `router_slots_stream`, …, `reduce_cycles_stream`). Each GPU batch already transfers its tiny round polynomials (3–5 `F128` elements = 48–80 bytes) to the host CPU for transcript absorption and grinding.

Because the Compiled-Residual Hybrid leaves **every sum-check polynomial and degree unchanged**:

- **Zero GPU sum-check kernels need rewriting.** `CudaSession` can adopt ZK later simply by routing host-side round/evaluation writes through `ZkStreamRecorder` (nanoseconds on CPU) while keeping `PadTable` (64 KiB) and the residual zerocheck (< 0.1 ms) on CPU.
- **Only three GPU additions are needed in Milestone 6:** (i) GPU ZK WHIR commit/open (coset NTT + salted Merkle), (ii) GPU trace-based packing `U_k` sweep over resident `Bits` rows (structurally identical to existing GPU `PhiTables` bridge), and (iii) activity-bit and `is_pad` columns in `ArenaPlan` / `ingress_compact` (already built around `rects: &[Rect]`).
- **Architectural rule to protect CUDA today:** Anchor ZK prover orchestration on `ProvingBackend` and `SumcheckRecorder`, never on `BinaryJoltBackend` CPU-only kernel traits, and keep `PadTable` outside `Bits` so `ArenaPlan` layout stays clean.

### Comparison with Upstream Jolt's Whiteout

| Concern | Whiteout (`a16z/jolt`, `58ef3054b`) | Binary Jolt ZK Decision |
|---|---|---|
| **Masking primitives (`jolt-zk::masking`, `jolt-sumcheck::masked`, `jolt-transcript::ClaimDomain`)** | Built in `jolt-zk`, `jolt-sumcheck`, `jolt-transcript` | **Reuse directly** from already-pinned `extension-points` (`853ab6046`); zero upstream merge wait |
| **Three-crate split & verifier isolation** | `akita-zk-common`, `akita-zk-verifier`, `akita-zk-prover` with strict verifier lints | **Copy:** `binary-jolt-zk-common`, `binary-jolt-zk-verifier`, `binary-jolt-zk-prover` |
| **Single-source pad layout via cached verifier counting replay** | `AkitaZkContext::pad_layout` using `ShapeTranscript` + `OperandShapeDomain` | **Copy:** eliminates pad-index drift by construction |
| **Separate proof type, entry point, session tag, bounded deser** | `AkitaZkJoltProof`, `verify_akita_zk`, `TAIL_DOMAIN`, `MaskedMessagesBounds` | **Copy:** guarantees clear byte-identity and DoS-safe decoding |
| **Operand rule (`OperandRule::MaskedSlot` vs `Affine`)** | `MaskedSlot` commits product operands separately (`operand_pads`) for lattice Σ-protocol | **Do NOT copy:** use `OperandRule::Affine` on one unified `PadTable`; our 8-round ZOOK zerocheck handles arbitrary affine operands directly |
| **Stage-entry seam (`ProofMode` with `Option<RefCell<State>>` + `#[cfg]` inside `jolt-prover`/`jolt-verifier`)** | Multiplexes Clear, BlindFold, and Akita ZK inside core prover/verifier crates | **Do NOT copy:** Binary Jolt has one ZK backend; keep ZK orchestration in `binary-jolt-zk-*` and enter core crates via compile-time generics (`SumcheckRecorder`, `ClaimDomain`, `ProvingBackend`) |
| **Lattice group traits & BlindFold (`MaskedGroupOpening`, `jolt-zk/blindfold`)** | Akita/Dory-specific opening abstractions | **Do NOT copy:** keep `jolt-zk` on default/`masking-prover` features only; use `DeferredLinearList` -> ZK WHIR + trace-based packing |

---

## 4. Order of Work and Milestones

| Milestone | Scope and Deliverables | Checkable Exit Condition | Security Proofs Required |
|---|---|---|---|
| **M0: Pre-ZK Hygiene & Seams** | Fix `BigintRecordCheck` cross-stage weighting (send masked `mirror_i(g*)`), remove `crates/binary-jolt-verifier/src/stages/link/binary/gf.rs` `live == 0` branch and `crates/binary-jolt-verifier/src/hosting.rs::bigint_record_bits` non-port fallback, parameterize 18 native + 13 hosted + Keccak/BitZ GKR terminal checks over `ClaimDomain<F128>`, generalize prover stages to `R: SumcheckRecorder<F128>`. | All existing non-ZK suites (`verifier`, `wire`, `tamper`, host tests) pass with **byte-identical proofs**; `check_style_invariants.py` and `just clippy` clean; zero measurable slowdown in clear mode. | None (behavior-preserving refactor). |
| **M1: ZK Core, Residual Zerocheck, Bridge, and ZK WHIR** | Create `binary-jolt-zk-{common,verifier,prover}` wiring pinned `jolt-zk::masking`. Implement `PadSchedule`, `DeferredLinearList`, 8–9 round ZOOK residual zerocheck, trace-based packing ZK bridge, coset-shifted LCH ZK WHIR (salted domain-separated leaves, masked affine combiner/overflow, private OOD evaders, base-case mask, `k_i >= 2`), and ZK `binary-jolt-planner` search for `r1-s2`. | Unit, property, and tamper suites pass on synthetic `ResidualRelation`s (512 `ProductRow`s), trace-based packing openings (rejecting bad `b != r^2` and `Tr(U_k) != 0`), and joined `(Bits, PadTable)` ZK WHIR openings; empirical indistinguishability tests pass on distinct secrets. | **P1:** Coset-LCH Johnson ZK WHIR soundness & HVZK with affine combiner, masked overflow, and salted domain-separated leaves + planner MCA certificate.<br>**P2:** ePrint 2026/2770 Thm 4.3 + Remark 4.4 on 2-half packed rows.<br>**P3:** Whiteout/MORPS pad-masking + ZOOK Lemma 6.2 residual zerocheck composition. |
| **M2: First Real-Program End-to-End ZK Proof (RV64I Public, Single Chunk)** | Wire all 8 core batches and `open.columns` through `ZkStreamRecorder` and `ClaimDomain` replay under `DescriptorPolicy::experimental()`. | End-to-end ZK prove + verify passes on real RV64I guests (`test_programs`, `software-sha2-chain`); simulator reproduces transcript view distributions (masked messages, nonces, positions); tamper tests reject single-bit mutations across all ZK sections; non-ZK bytes unchanged. | **P4:** Fiat–Shamir with deterministic grinding (`PreparedPow::search`) for the masked + hiding-WHIR protocol, including hiding-error accounting at `Q approx 2^{127}`. |
| **M3: Committed-Program, Genesis Advice, Keccak GKR, Binary Families** | Add committed-program mode (unchanged clear `ProgramKey`, joined `(Bits, Static, PadTable)` opening), ZK genesis advice (capacity-padded `log_words`, hidden `byte_length`, masked `advice.reduction`), masked Keccak GKR, and committed activity bits for `Zbc`, `Xgf128`, `Zicclsm` straddles, and port families. | End-to-end ZK prove + verify passes on committed-program advised `RV64I + Zicclsm + Xkeccak + Xgf128 + Zbc` guests (`software-sha3-chain`); two runs with identical capacities but different advice lengths and live counts produce identical proof shapes and indistinguishable views. | **P5:** Activity-bit soundness and duplicate-call resistance under char-2 parity coverage and port writes for Zbc/Xgf128/Zicclsm/Keccak; advice-length hiding. |
| **M4: Full Production Config (`RV64M` BitZ + `Xbigint`) & Release Certification** | Implement BitZ `BitzPadLayout`, masked `piop.outer`/`piop.inner` + 4-round `F_q` zerocheck, ZK BitZ planner (`terminal_column_log == 0`, `log_N <= 35` or raised `XBIGINT` budget, `levels == 1` quotient commitment), masked Exponent GKR (including 0-round layers), ZK `AuxLayout`, and activity bits for M and all 10 Xbigint flavours. Generate certified release ZK rows (`DescriptorPolicy::release()`). | End-to-end ZK prove + verify passes on `ecrecover` and `real_programs_bitz` (`RV64IM_ALL_XBIGINT`, SHA3-256 and Keccak-256) at `log_T = 20..26` under `DescriptorPolicy::release()`; benchmarks verify `< 7%` proof-size and `< 10%` prove-time overhead. | **P6:** Statistical `2^{-128}` uniformity of `(b + 128)`-bit integer pads mod `q`, `r`-bit quotient `k` exactness (`Rq < 2^{128} < 2M`), and per-class duplicate-call soundness for all M opcodes and Xbigint flavours. |
| **M5: ZK Continuations (Track 5A Certified Flat + Track 5B Optional ZK Root)** | **5A:** Add monotone `is_pad`/`cut_edge` column, `Seam_c` + fixed-`N_ram` ZK `S_c`, `3 Q_P + 1` seed on retained 64 KiB `P_c`, ZK `SnapshotCertificate`, and `ZK_CERTIFIED_PROFILES`.<br>**5B:** Plug the 4 leaks in `binary-jolt-recursion` (`GroupContext`, `NodePublicInput`, `Port::Completion`, `RootVerification`) and run M4 ZK prover on the root Node only. | Multi-chunk `continuation-guests` (`2..16+` chunks) prove and verify under `DescriptorPolicy::release()` (5A) and `RecursionPolicy::Experimental` (5B); runs with distinct `t_c`, boundary PCs, register files, and RAM extents yield identical wire shapes; cross-cut tamper tests fail. | **P7 (5A):** Flat multi-chunk ZK + knowledge soundness with seals and 3-opening `P_c` reuse at ~127-bit ROM security.<br>**P8 (5B):** Zero knowledge of a ZK recursion root over private non-ZK child witnesses. |
| **M6 (Deferred): CUDA ZK & Optional Shrink** | Add GPU ZK WHIR, GPU trace-based packing `U_k`, and GPU activity/`is_pad` ingress in `binary-jolt-cuda` (zero GPU sum-check kernel edits). Optionally retire 16-byte leaf salts (~5.3 KiB) once `F128` Appendix B proof closes, and benchmark MORPS orbit-form ring switch (~2 KiB/commitment). | GPU ZK proofs match CPU ZK verifier bit-for-bit on `STRICT_RELEASE_LADDER`; GPU ZK prove time within ~10% of non-ZK GPU prove time. | **P9 (optional):** `F128` affine-combiner Appendix B unsalted-leaf hiding proof at `Q approx 2^{127}` with `k_i >= 2`. |

---

## 5. Three Spec Decisions Most Likely to Be Wrong

### 1. Using Per-Evaluation Covers Across ~30 Stages Instead of One-Time-Pad Masking + a Compiled Residual Zerocheck

- **Why it is likely wrong:** Covers (`P' = P + xi * (X_j^2 - X_j)`) already fail mathematically on real structures in HEAD: BitZ Exponent GKR has `parent_vars = 0, 2, or 3` under a 1-column terminal (`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs`), where 4 distinct cover variables for `V_0 * V_1 * V_2 * V_3` do not exist; `piop.outer` fails when `log_slots < 2`; `BigintRecordCheck` (`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs`) multiplies `digits[i]` across stages into `reduce.cycles`; and `ChunkMirror` multiplies two projections of one column slice. Even where covers apply, they force invasive polynomial modifications and degree bumps into ~30 CPU and CUDA kernels and raise the maintenance burden for every future precompile family, while saving at most ~1 KiB over one-time-pad masking + an 8–9 round residual zerocheck.
- **Experiment that settles it:** Implement a head-to-head prototype covering `spartan.outer`, `memory.bytecode` (`BigintRecordCheck` + `PointerCertificate`), and 1-column `BitZ Exponent GKR` (`parent_vars in {0, 2}`). Measure (a) lines touched in `binary-jolt-kernels` and `binary-jolt-cuda`, (b) total proof bytes (`\tilde{\mu}` + degree-bumped covered rounds vs auxiliary slots + 8-round zerocheck), and (c) verifier replay time across all `RUN_PROFILES`.

### 2. Assuming Unsalted Merkle Leaves, Monomial `x^M r(x)` Encoding, and `Bits` Spare-Cell Placement Drop Into Binary Jolt's `F128` LCH/Affine-Combiner WHIR

- **Why it is likely wrong:** Three concrete mismatches break the spec's drop-in assumptions at HEAD:
  1. `crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf` hashes raw leaf bytes with no position index or level tag, violating ZOOK Appendix B Lemma B.2 (`H(x, f(x))`); over `F128` against `Q approx 2^{127.133}` queries (unlike ZOOK's `F_{2^256}` at 100-bit security), any `k_i = 1` or `Exact` level breaks hiding immediately.
  2. Binary Jolt evaluates in the LCH novel basis on `S_d`, which contains `0` (where `x^M * r(0) = 0` leaks `f_hat(0)`), and folds with an affine combiner plus `k_i` overflow coefficients absent from ZOOK Construction 11.1.
  3. `Bits` sheet 0 (`P_C = 1`) has zero untouched packed `F128` cells (native trace uses 153–249 of 256 columns straddling both halves), risking a `P_C: 1 -> 2` doubling (+14 KiB proof, 2x commitment work) and trapping post-bridge masks behind the bit transpose.
- **Proof and experiment that settle it:** (a) Attempt the formal min-entropy proof of ZOOK Lemmas B.1–B.2 for Binary Jolt's affine combiner over `F128` at `Q = 2^{127.133}` with domain-separated `H(level, pos, leaf)` and `k_i >= 2` to decide whether 16-byte salts (+5.3 KiB) can ever be retired; (b) run `binary-jolt-planner` on coset-shifted LCH ZK WHIR (with masked overflow and `t_i + 1` seeds) across `log_T = 20..28`, and benchmark a joined 64 KiB `PadTable` against packing masks into `Bits` across both `P_C = 1` and `P_C = 2` production profiles.

### 3. Refusing Flat Multi-Chunk ZK Continuations and Relying Solely on an Uncertified Recursion Root

- **Why it is likely wrong:** Flat continuations are Binary Jolt's only 127.133-bit certified release multi-chunk mechanism (`896` certified profiles, up to $2^{20}$ chunks), whereas recursion is experimental, uncertified (heuristic Fiat–Shamir, `2N - 1` loss), capped at 256 chunks, adds ~35–60% proving cost, excludes public-program and unadvised runs, and leaks `AdviceIdentity`, `genesis_log_ram`, `chunk_count`, `advice_bytes`, and `final_pc` at HEAD. Meanwhile, the flat private hand-off construction (`is_pad`/`cut_edge`, `Seam_c`, fixed-`N_ram` ZK `S_c`, and 64 KiB retained `P_c` joined in `SnapshotCertificate`) adds only ~6–9% bytes and ~5–10% prove time while keeping full provable ROM soundness.
- **Experiment and proof that settle it:** (a) Benchmark wall-clock prove time, peak RSS, and proof size on 4-chunk and 16-chunk `T25`/`T26` guests comparing Tier 1 (flat private hand-off) against Tier 2 (non-ZK chunks + `GpuNodeProver` tree + ZK root Node); (b) complete the ROM seal-composition proof for flat private hand-offs with 3-opening `PadTable` reuse and confirm whether the 127-bit security level holds without increasing grinding.

RECOMMENDATION: Q1 = Compiled-Residual Hybrid (Whiteout/MORPS one-time-pad F128 masking + standalone 8-9 round ZOOK residual zerocheck + trace-based packing bridge + coset-shifted salted ZOOK ZK WHIR + BitZ integer-pad/quotient); Q2 = (c) Two-tier continuations (certified flat chunks with private hand-off as the primary release mode, plus optional ZK recursion root over non-ZK children for O(1) proof size).
