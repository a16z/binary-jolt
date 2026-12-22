# Binary Jolt at dcd01151f8: commitment, bridge, opening, transcript, formats, admission, planners, recursion

> 2026-12-22. Source survey of commitments and openings in Binary Jolt `dcd01151f8`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

Read-only survey for the zero-knowledge (ZK) investigation. No build, test or prover run was made.

**Conventions.** Paths are relative to the Binary Jolt root at `dcd01151f8`. `V/` = `crates/binary-jolt-verifier/src/`, `P/` = `crates/binary-jolt-pcs/src/`, `A/` = `crates/binary-jolt-arith/src/`, `T/` = `crates/binary-jolt-transcript/src/`. “Spec” refers to the earlier ZK draft. Labels:

- **[V]** verified in code: I read the cited lines.
- **[D]** stated by the book, a README or the spec; I did not confirm it in code.
- **[I]** inferred: my derivation, arithmetic or judgement.

`t` is the row exponent of a commitment (one row = 256 bits = two field elements), so a table has `2^(t+1)` cells of F = GF(2^128).

## 0. Main conclusions

1. A trace sheet has no spare field cell. It has 8 to 40 spare *bit columns* on the base layout, always fewer than the 128 that one cell needs, and family records take those columns first. (Section 1.3)
2. A proof has up to four kinds of private commitment (trace, BitZ auxiliary, untrusted advice, RAM snapshots), each with its own WHIR opening. No opening batches them. The spec's single deferred-constraint list has no protocol that proves a constraint spanning two of them. (Sections 1.1, 3.3, 10)
3. The verifier's opening core already accepts an arbitrary linear weight as a closure. The scheme trait and the prover do not. (Section 3.2)
4. The code adds seed or overflow coefficients above the message through the factor `Ŵ_c(x)`, which is zero at all `2^c` positions of the first coset, not only at `x = 0`. Seeds placed there would leave those positions unmasked. Fixes exist (Section 3.5).
5. A separate mask commitment costs about 28 to 46 KB with today's schedules, 11% to 17% of the trace opening at `t` = 22. The spec prices the alternative (one more committed variable) at under 14 KB and gives no price for a separate commitment. (Section 1.5)
6. The recursion root exists but is disabled by default and uncertified. "Only a recursion root is ZK" cannot carry a first release. (Section 8)

## 1. Commitment and layout

### 1.1 Commitments in a proof

| Commitment | Private | When present | Rate | Opening | Evidence |
|---|---|---|---|---|---|
| Trace table `Bits` | yes | always | 1/2, shrink 2 (set 5, `r1-s2`) | main opening | [V] V/whir/params.rs:108,117; V/verifier/openings.rs:105 |
| Static program table | no | committed-program mode | 1/8 | shares the main opening: two recursions or a slice join | [V] V/whir/params.rs:428, 689-707; V/whir/verify/join.rs:260-326 |
| Join root `h_root` | yes, it mixes trace data | when the planner selects a slice join | per schedule | inside the main opening | [V] V/whir/verify/join.rs:260-326 |
| BitZ auxiliary root | yes | integer (M) or Xbigint work whose plan has nonterminal levels | 2^-1 to 2^-8, chosen by closing bytes | its own | [V] V/bitz/auxiliary/mod.rs:1-20; V/bitz/plan/aux.rs:125-168; V/verifier/openings.rs |
| Untrusted advice | yes | advised proofs | 1/8 (set 3) | its own | [V] V/advice/mod.rs:37-39; V/verifier/openings.rs |
| RAM snapshots | yes | continuations | per snapshot schedule | one proof per cut, covering two claims | [V] V/whir/verify/snapshot.rs:28-68 |

WHIR also commits one new root per level after the first [V] V/whir/verify/body.rs:385-413.

**Count.** A single proof has one to three private base commitments: trace, plus auxiliary, plus advice [V]. `V/verifier/openings.rs` runs the trace, auxiliary and advice openings one after another on one transcript, each as a complete WHIR recursion.

### 1.2 Table structure

- The trace table is a set of sheets of 256 bit columns by T rows; `P_C` committed sheets is a power of two (`A/family/segments.rs::committed_sheets`) and the row exponent is `log T + log P_C` (`::log_rows`) [V].
- Each 256-bit row packs into two field elements, low and high half [V] V/whir/bridge.rs:12-53.
- Columns, in order: 81 fixed columns, then one-hot RAM address chunks, then one-hot bytecode chunks, then spare [V] A/layout.rs:52-54, 368-369. `A/layout.rs:98-133` picks the chunking.
- Record segments (precompile families) go first into the trace sheets' spare columns. New "growth" sheets appear only when no free rectangle fits [V] A/family/segments.rs:234-246, 351-354, and `::spare` ("the trace sheets' spare columns `[used, 256·P_T)`").

### 1.3 Spare cells

**Trace.** I replayed the chunk rule of `A/layout.rs:98-133` in a script. Columns depend on RAM size `K` and bytecode size `B`, not on `log T`, so one table covers `log T` 20 to 26 [I, computed from verified rules; the family-aware candidates of `A/layout.rs:483-511` are not modeled].

| log K | log B: used/spare columns |
|--:|---|
| 16 | 14: 218/38; 20: 216/40 |
| 20 | 16: 216/40; 18: 248/8; 20: 231/25; 22: 230/26 |
| 22 | 16: 248/8; 18: 247/9; 20: 230/26; 22: 229/27 |
| 24 | 14: 248/8; 16: 231/25; 18: 230/26; 20: 246/10; 22: 245/11 |
| 26 | 16: 246/10; 18: 245/11; 20: 245/11; 22: 244/12 |
| 28 | 14: 230/26; 20: 244/12; 22: 243/13 |

Consequences:

- **Whole field cells unread by any claim: zero**, at every `log T` [I]. A cell needs 128 aligned columns; the spare run is at most 40.
- **As bits, the capacity is large** [I]: 8 columns hold `8·T` bits, which is `2^16` field elements at `T = 2^20`. A mask element could occupy 128 rows of one spare column. Three costs follow:
  - Mask claims become bit claims with weights that are not equality polynomials. The packing scheme in *Sumcheck bit packing* (ePrint 2026/2770) allows arbitrary weights, but the verifier then evaluates 128 Frobenius-twisted copies of the mask weight, about `128 × (mask cells)` products unless the weights have structure.
  - The placement code has to reserve a rectangle for masks before families use the space. `Rect` in `A/family/segments.rs` is a natural seam.
  - Rows with families enabled may have no spare column left. The amount depends on the capacities; I did not measure it.
- **The spec's cost line "0 if the table has spare cells" does not apply as written** [I]. Its Open Question 8 resolves to "no whole cells".

**Growth sheets** can hold unused whole-cell rectangles, but only when the row has growth [I].

**Advice.** Spare is the padding up to the next power of two in words (V/advice/mod.rs:94-130) [V]. It is zero for a full power-of-two length, and its size reveals the hidden length [I].

**Auxiliary.** Spare is `2^log_capacity − live_bits` (V/bitz/plan/aux.rs:48-62) [V]. It depends on the plan; not measured.

### 1.4 Size of the mask region

Spec rule: `(k+1)·d` cells per masked sum-check, one per covered evaluation, one per pad, 129 per bit-packed commitment.

| Item | Cells | Basis |
|---|--:|---|
| Core sum-checks | about 700 at log T 20, 840 at 28 | [I] rounds from book `05-layout.md` with log K = 22, log B = 18; degree after covers 3 to 4 |
| Covered column values and other terminals | 256 to 600 | [I] 256 per trace sheet, plus terminals |
| Trace packing | 129 per private bit-packed commitment, so 129 to 387 | [D] spec, Bridge; count from 1.1 |
| Keccak GKR (12 layers) | about 1,000 | [I] rough |
| Opening's own round masks | under 200 | [I] about 30 rounds, degree 2 to 3 |
| BitZ | separate integer bits in BitZ's own vector | [D] spec, Mask region |

Total: about `2^11` to `2^12` cells, with `2^13` as a safe allowance [I]. This excludes encoding seeds, which belong to the code and not to the region (Section 3.4).

### 1.5 Cost of a separate commitment

These sizes are the planner's own expected bytes, read from the `bytes` fields of `scripts/binary_jolt_johnson_schedules.json` [V]. They are non-ZK schedules. A ZK version adds seeds and a base-case mask.

| Cells | t | set 5 (1/2) | set 4 (1/16) | set 7 (1/32) | set 10 (1/256) |
|--:|--:|--:|--:|--:|--:|
| 2^10 | 9 | 33,619 (exact) | 39,043 | 33,439 | 24,758 |
| 2^11 | 10 | 66,932 (exact) | 40,538 | 34,760 | 25,616 |
| 2^12 | 11 | 133,525 (exact) | 42,915 | 36,943 | 27,671 |
| 2^13 | 12 | 118,586 | 45,959 | 40,015 | 29,957 |
| 2^14 | 13 | 136,508 | 51,471 | 45,038 | 35,047 |

Trace opening, set 5 (same source): t=20 241,663; 21 253,363; 22 264,917; 23 279,565; 24 292,514; 25 305,575; 26 319,629; 27 334,446; 28 349,443 bytes.

- **Separate root, own opening:** 28 to 46 KB for `2^12` to `2^13` cells [I]. Against the spec's measured 335,016-byte proof at log T 22, that is 8% to 14% of the proof, not 1.5% to 4%.
- **One more variable on the trace table** (the spec's fallback, "under 14 KB"): the planner's step between rows is 11.6 to 15.0 KB for t = 20 to 28, so 14 KB is slightly low at some rows (for example t = 22 to 23: 14,648) [V for the sizes]. It also doubles the committed table, and it uses one row of the domain budget.
- **Joining a small mask root into the trace recursion** would be cheaper: one extra root, its leaf openings and one cross-term. The slice join (V/whir/verify/join.rs) is a working precedent, but it joins a public static table. No code prices or implements a mask join [I].

### 1.6 Code, schedule and Merkle tree

- Reed–Solomon code on the linear subspace of dimension `d`, in the additive novel-polynomial basis; position `x` is the field element with integer value `x` [V] V/whir/code.rs:22-57, 210-214.
- Production schedule (set 5): initial interleaving 32 lanes, folding by up to 5 variables per level, rate falling per level. From the manifest [V]: t=20 `(k,c,d,queries)` = (5,16,17,226), (5,11,15,57), (3,8,13,48); t=26 = (5,22,23,217), (5,17,21,57), (5,12,19,33), (4,8,17,27); final message `2^8` elements in both.
- Leaves: `16·2^k` bytes, one row across all lanes, hashed without a salt with SHA3-256 or Keccak-256 [V] V/whir/merkle.rs:182-214. Advice and snapshots use SHA3-256 whatever the row's suite [V] V/hash_suite.rs:94; V/advice/mod.rs:327; V/whir/verify/snapshot.rs:83.
- **Exact levels.** Small tables skip the Johnson analysis and open every position. In the manifest, sets 1 and 5 have exact levels for t ≤ 11, sets 2 and 6 for t ≤ 9, set 3 (advice) for t ≤ 7, set 4 for t ≤ 6 [V]. No seed can hide an oracle that the proof opens completely, so ZK rows must exclude these [I]. Advice up to `2^9` words falls in this range (`log_rows = log_words − 2`).

## 2. Bridge

The spec's description matches the code for the common path:

- The proof sends column values; `slice_claims` forms 128 slices from the two halves (V/whir/bridge.rs:12-53); `tau` transposes their bits and applies Horner's rule in `α` (:58-86); `BridgeWeight` evaluates the matching weight (:115-191) [V].
- With several sheets, `SheetFold` first folds `256·P_T` column values to 256 with fresh challenges (V/verifier/sheet_fold.rs) [V].

The spec omits two paths:

1. **Growth sheets.** When the row has growth, an `open.columns` sum-check ends in 128 partial evaluations. They go straight to the bridge as slices, not as column values (V/verifier/openings.rs:58-71; V/commitment.rs:248-256) [V]. A ZK bridge needs a second claim form for them.
2. **Other bridges.** Auxiliary, advice, snapshot and committed-program openings each run a bridge (V/verifier/openings.rs; V/whir/verify/snapshot.rs:28-68; V/whir/verify/join.rs:260-326) [V]. Snapshot requests expose 256 clear column values in the statement (V/snapshot.rs:192-199) [V].

The transpose is F_2-linear only, so covered values cannot pass through it. The spec's reason for replacing it is correct [I].

## 3. Opening

### 3.1 Flow and every observation of a codeword

| Step | What the proof reveals | Evidence |
|---|---|---|
| Commit | root; two sample values at transcript points | [V] V/whir/verify.rs:604-627, 768-780; `OOD_SAMPLES` V/whir/params.rs:63 |
| Bridge | grinding nonce, then `α` | [V] V/whir/verify/snapshot.rs:48-56 |
| Fold rounds, per level | 4 field elements per affine round, 2 per scalar round | [V] V/whir/verify/body.rs:335-380, 574-598; V/whir/fold.rs:85-99 |
| Next level | new root, `k` overflow coefficients, two out-of-domain answers | [V] V/whir/verify/body.rs:385-413; V/whir/params.rs:349-354 |
| Queries | whole leaf rows (`2^k` symbols), sibling digests, nonce | [V] V/whir/challenge.rs:79-156; V/whir/verify/body.rs:485-505 |
| Final | `2^c` message values in the clear, plus overflow | [V] V/whir/verify/body.rs:405-409 |
| Closing | two field elements per round, then `σ = f(q)·ω` | [V] V/whir/verify/body.rs:226-243 |
| Join, if selected | entrance overflow, `h_root` and samples, openings of both sources | [V] V/whir/verify/join.rs:260-326 |

The affine round's two extra values and the overflow coefficients do not exist in plain WHIR or ZOOK. They are extra linear observations that the ZK proof has to count [I].

### 3.2 Linear constraints

**Verifier: ready.** `OpeningBody::run` takes a target `sigma` and a closure `bridge: FnOnce(&[F]) -> F` that returns the weight's evaluation at the folding point `q` (V/whir/verify/body.rs:167-174) [V]. The closing check multiplies by `bridge(q) + sample weights`. Any batched linear constraint with a verifier-computable weight fits. The snapshot pair already batches two claims with a drawn `λ`: `σ = τ(out) + λ·τ(in)` (V/whir/verify/snapshot.rs:52-66) [V].

**Trait: not ready.** `BitsOpening` and `OpeningRequest` carry only a row point, a column point and 256 column values (V/commitment.rs:206-247) [V]. A new field or request type is needed.

**Prover: not ready.** `P/open/body.rs:22-34` has a closed enum `Bridge::{Trace, Static, Snapshot}`, and each arm builds equality-structured tables with `BridgeTables::new(&point, alpha)` (:254, :735) fused into the first fold passes [V]. A sparse extra weight needs a new arm or a dense add-in, plus the same in the CUDA backend [I].

**Cost of one more weight** [I]:
- Proof bytes: zero, if it joins the same `σ`.
- Verifier: one weight evaluation at `q`. A mask region in one aligned block costs one block selector and a few products per mask cell.
- Prover: small if the region is small and contiguous, because the weight is sparse in the first pass.
- Soundness: the batching challenge adds a term that the bridge phase and certificate must price.

### 3.3 Batching across commitments

Only trace and static table share an opening. Trace, auxiliary and advice each run a full recursion (Section 1.1) [V]. A ZK design that puts all masks in one region but uses them in claims on auxiliary or advice creates linear constraints across commitments, which no current opening proves. Section 10, gap 1, gives the options.

### 3.4 ZOOK ingredient by ingredient

| Ingredient | Code change | Conflict |
|---|---|---|
| ZK encoding, `t+1` seed coordinates | Encoder input becomes message plus seed per lane; seeds kept for the folded level. At t=26, level 0 needs 32 lanes × at least 218 seeds, about 7,000 elements [I] | Encoder and verifier assume a message of exactly `2^c` (P/ntt.rs:115-141; V/whir/code.rs:324-342) [V] |
| Code switching | Each level commits folded message, folded seed and a pad | `validate_records` requires `k + c` to equal the remaining variables, so every message is a full cube (V/whir/params.rs:594-639) [V] |
| Private zero-evaders | Commit samples and both out-of-domain answers get a pad | `draw_samples` treats them as evaluations of the plain message (V/whir/verify.rs:768-780) [V] |
| Masked rounds | Every affine, scalar and closing round | Affine rounds carry four values and tie to overflow; ZOOK does not cover that form [I] |
| Base-case mask oracle | One more oracle, `g + γf` in place of the final message | Final message and overflow are clear (V/whir/verify/body.rs:405-409) [V] |

The rate penalty is small at level 0 (218 against `2^22`) and visible at the last level: 28 extra on 256 at t=26 (11%), 49 on 256 at t=20 (19%) [I].

### 3.5 Domain and seed placement in characteristic 2

`overflow_correction` states the placement rule: coefficient `2^c + i` has the basis function `Ŵ_c·X_i` (V/whir/projection.rs:72-82) [V]. `Ŵ_c` vanishes on the span of the first `c` basis elements, so it is zero at every position `0 ≤ x < 2^c`. `w_hat` confirms this: it reads only bits `x >> l` (V/whir/code.rs:113-128) [V].

- Seeds placed as ordinary high coefficients do not mask those `2^c` positions. At rate 1/2 that is **half the domain** at level 0 [I].
- They also collide with overflow coefficients, which use the same basis slots (`MAX_OVERFLOW` = 64, V/whir/projection.rs:84) [V for the slots].
- The spec's formula `f̂(x) + x^M·r(x)` is different: `x^M` vanishes only at `x = 0`, so "a domain that avoids zero" is right for that formula. The spec does not say that this encoding differs from the native high coefficients [I].

Two repairs [I, neither prototyped]:

1. **Coset domain** `β_d + S_d`. `Ŵ_c` is nonzero everywhere, and message and seed stay one additive NTT. It touches position-to-point mapping (`coordinates`, V/whir/code.rs:212), `final_code`, `QueryWeights`, overflow projection, the affine combiner, the CPU NTT (including the coset-copy shortcut at P/ntt.rs:266-332) and the CUDA NTT. It needs one more basis element within `MAX_DOMAIN_VARIABLES` = 32 (V/whir/params.rs:68).
2. **Explicit multiplier.** Compute `NTT(message) + x^M ⊙ NTT(seed)`. The NTTs stay as they are, but position 0 must be excluded from the domain or from the draw, and the degree interaction with affine combiners and overflow must be reworked.

Repair 1 looks cleaner for proofs. Repair 2 looks cheaper for kernels.

## 4. Schedules and certification

- `crates/binary-jolt-planner` searches each row, certifies it with exact arithmetic, and writes tables that the verifier looks up [D] its README. Its output includes the trace, static, snapshot and committed schedule files, the certificate `soundness_generated.rs` and `profiles_generated.rs`.
- The pipeline is `--generate`, `--write-johnson`, `--check --join --compose --families`, then `scripts/binary_jolt_family_level_inputs.sh --write` (records proof replays), then `grinding_policy --continuation-write`, then the BitZ tables [D] same README. CI repeats the check daily and on planner changes [D].
- Certified level: κ ≥ 127.133, limited by Merkle collisions [D] docs/book/src/07-soundness.md:43. The spec's "128-bit soundness certificate" (invariant 8) names the per-phase target, not the certified level.

**What ZK schedules cost** [I]:
1. A new cost model: message length `2^c + seeds`, seed count tied to the query count, extra oracle, extra constraint batching. Queries depend on rate, and rate depends on seeds, so the search has a fixed point to resolve.
2. New exact bounds for list size and mutual correlated agreement at rates that are not powers of two.
3. New tables, proof replays, certificate cells, continuation profiles and CUDA fixtures.
4. A hiding-error account. The planner has no field for one: its levels list only query, fold and grinding data [V manifest].

I found no recorded wall time for regeneration.

**Lean.** `BinaryJoltQed` proves the PIOP over ideal commitments and part of the WHIR verifier walk [D] docs/book/src/security/formal-verification.md; commit 4a25380020. It does not certify schedules, so it does not constrain ZK rows. It does check generated tables and wire order, so additive ZK tables must stay outside the generated set or extend it [I].

## 5. Admission, formats and epochs

**Today.**
- `DescriptorPolicy::admit` decodes a fixed-width descriptor, rejects trailing bytes, and classifies a route (V/admission/descriptor/policy.rs:114-170) [V].
- `Certificate::covers` requires `commitment_backend == 1`, `parameter_set == REGISTERED_SET`, the placement version and a domain keyed by configuration, hash suite, program mode and route (V/admission/descriptor/soundness.rs:110-125) [V].
- `Route` has four production values (V/admission/descriptor/route.rs:4-11) [V]. The continuation-scope byte uses 0, 2 and 3 (V/admission/descriptor/codec.rs) [V].
- The proof kind is one of `RegisteredNative`=2 to `Advised`=7 (V/format.rs:85-92) [V]. The epoch is 1 (V/format.rs:10) [V].

**The general admission rows spec has landed.** V/admission/descriptor/rows.rs:33-64 holds its size law: `TRACE_MAX` = 28 for every row but the node's, which stops at `NODE_TRACE_MAX_LOG` = 26 (:168) [V]. A ZK row can reuse `general_sizes`, provided the schedules exist for every t it admits [I].

**Extension seams, by name.**

| Seam | Location | Use |
|---|---|---|
| Append-only `PARAMETER_SETS` with a `SetRole` | V/whir/params.rs:74-131 | ZK schedule sets |
| `BitsCommitmentScheme::BACKEND_ID` | V/commitment.rs:380-382; `WhirBits` = 1 at V/whir/verify.rs:102 | A ZK scheme type with id 2 |
| `kinds!` proof kinds | V/format.rs:85-92 | A ZK proof kind |
| `Route` and certificate domains | route.rs:4; soundness.rs:110 | ZK cells |
| `Session` domains and `Identity` | V/transcript/session.rs:306-349 | Domain separation |
| `bind_derived_clear_hook`, a no-op whose comment mentions "a masked transport" | V/transcript.rs:27-30 | Marks where hidden claims would bind |

**Recommendation** [I]. Add a second scheme type with its own `BACKEND_ID`, new parameter-set ids and new proof kinds. Do not add a descriptor field: the encoding is fixed-width and hashed, so a new byte changes every existing digest. With this route non-ZK descriptors, keys and proofs keep their bytes.

**Where the flag threads** [I]. The commitment layer can use the generic `S: BitsCommitmentScheme`. The sum-check stages, BitZ and Keccak GKR are not behind `S`, so they need a second switch. A mode type parameter with an associated constant keeps non-ZK monomorphized and unchanged; a runtime enum is simpler but puts branches in every stage.

**Epoch conflict.** The book says any change to proof, key, descriptor or transcript bytes increments the epoch and replaces the reader (docs/book/src/08-formats.md:165-172), and the roadmap lists ZK as "Format change" (roadmap.md:78) [D]. The spec promises that non-ZK proofs keep every byte. Both hold only if the maintainers accept that adding a new kind within an epoch is not a format change. That is a policy decision to record.

## 6. Transcript and grinding

- The sponge is an overwrite-mode duplex on Keccak-f[1600], rate 128 bytes, capacity 72 (T/lane.rs:33-40) [V]. Five session domains separate proof, static key, snapshot certificate, snapshot and advice commitment (V/transcript/session.rs:306-310) [V].
- **Nonces.** `PreparedPow::search` returns the least passing nonce (T/lane.rs:255-279) [V]. The search input is the sponge state, a function of public messages. The nonce leaks nothing beyond the transcript, and a simulator can compute it [I]. This agrees with the spec.
- **CUDA.** The device search is also written to return the least passing nonce (crates/binary-jolt-cuda/src/device/whir/grind.rs:91, 137-147) [V for the host-side code and comments; I did not read the kernel].
- **No private randomness.** I found no random-number generator in the product code of the prover, PCS or verifier; the matches are tests, benches and an optional `rand` feature (crates/binary-jolt-prover/Cargo.toml:94) [V, by grep]. The commit entry points take rows and no randomness (P/commit.rs:182-240) [V]. Golden-proof tests rely on determinism, so ZK mode needs an injectable seed [I].

Hidden values absorbed or sent in the clear today:

| Value | Where |
|---|---|
| Live record counts | statement preamble, V/transcript.rs `push_records`; header block, V/format.rs:121-136 [V] |
| Advice length, inside the advice identity | V/advice/mod.rs:262-265, 307-313 [V] |
| 256 column values per snapshot request | V/snapshot.rs:192-199 [V] |
| Chunk registers and PCs | V/transcript.rs:174-183 [V] |

## 7. Statement and header fields that leak

| Field | Leaks | Evidence | Change |
|---|---|---|---|
| Record live counts | exact number of calls or operations per family | V/format.rs:121-136, 230-239; V/proof/execution_header.rs:160-172 [V] | Omit from ZK headers; prove activity by committed bits |
| `final_pc` | where execution ended | V/proof/execution_header.rs:42, 61, 126 [V] | Not in the spec's leak list. Fix to a public exit PC or hide it |
| Advice `byte_length` | exact advice length | V/advice/mod.rs:89, 267-270 [V] | Send a public capacity |
| Advice commitment and samples | a deterministic function of the advice, so guesses can be tested | V/advice/mod.rs:209-219 [V]; consequence [I] | ZK encoding with fresh randomness |
| `execution_digest`, `n_max` in advised proofs | not analysed | V/advice/mod.rs [V that they exist] | Check |
| `log_T` | trace length to a factor of two | V/proof/execution_header.rs:40 [V] | Public by design |
| Snapshot roots | equal tables give equal roots, by design | V/snapshot.rs:96-101 [V] | Continuations only |
| Panic flag and outputs | public statement | not checked | None |

**Live counts are used, not only printed.** `prefix_mass(point, live)` builds public weights (V/bitz/bridge/weights.rs:943) and is called at V/stages/reduce/ports/check.rs:139, V/stages/link/binary/gf.rs:307 and V/bitz/bridge/coverage.rs:260 [V]. Counts also index cached BitZ plans (V/bitz/prepared.rs:34-36) and set a domain size on the non-port placement (V/hosting.rs:67-74) [V]. Each use needs a committed activity bit or the capacity.

## 8. Continuations and recursion

**Continuations.** Chunk statements publish PCs, register files, cycle counts and snapshot roots (V/transcript.rs:174-198) [V]. Flat multi-chunk proofs therefore leak chunk boundaries even if every chunk proof is ZK. The spec's refusal is correct [I].

**Recursion.**
- `crates/binary-jolt-recursion` implements chunk and node levels. `verify_root_with_replay` returns `RootError::Disabled` unless the caller selects the experimental policy (src/recursion_root.rs:33-39, 86-97) [V].
- `CHUNK_CAP` = 256 (src/block_stream.rs:121) [V].
- The recursive bound loses a factor `2N − 1`, no level is certified, and the book lists the composition with ZK as open [D] docs/book/src/future/recursion.md.
- The Node row uses a committed program, SHA3-256, all six add-ons and advice, at most `2^26` rows [D] recursion.md:120; V/admission/descriptor/rows.rs:168 [V for the size].

A ZK root is thus the *hardest* single proof to make ZK: it needs the auxiliary and advice openings, the committed-program join, Keccak GKR and BitZ together [I]. Inner proofs do not need ZK if the root hides its advice [I]. The roadmap cannot rest on the root until recursion itself is certified.

**What a single-chunk first release excludes** [I]:
- Executions over `2^28` cycles (`TRACE_MAX`). A ZK row may stop lower: the spec's own measurement shows 15.6 GB peak memory at `2^25`.
- All continuation routes (`AdvisedChunks`), snapshots, and recursive aggregation of ZK chunks.
- It can still cover `Single`, `SingleAdvice` and `AdvisedSingle`. `Single` without advice in public-program mode is the smallest target.

## 9. Stale or wrong statements

| Statement | At HEAD |
|---|---|
| Spec cites `specs/binary-jolt-{commitment, johnson-opening, bitz-integer, continuations, keccak, precompiles}.md` | None of the six files exists [V]. Their content moved to the book |
| Spec refers to the "current Epoch 5 verifier" | `FORMAT_EPOCH` is 1 (V/format.rs:10) [V] |
| Spec: the prover sends each column's value and the verifier transposes | True without growth; with growth it receives 128 partials (Section 2) [V] |
| Spec and book: mask region may use "cells that no native claim reads" | No whole cell exists in a trace sheet (Section 1.3) [I] |
| Spec: total overhead "+1.6% to +3.7%" | Assumes spare cells; see Section 1.5 [I] |
| Spec: "128-bit soundness certificate" | Certified level is 127.133 [D] |
| Book `06-continuations.md:4`: production rows admit log T ≤ 26 | `TRACE_MAX` = 28 [V] |
| Spec: about 389,000 bytes at log T 26 (extrapolated) | `recursion.md:16` reports 683,304 for a chunk proof at 2^26 [D]. The profiles differ; do not mix the two |

The other code paths that the spec cites exist, and I found the cited symbols by grep.

## 10. Gaps that the spec does not address

Ranked by severity. All are [I] unless marked.

1. **Constraints across commitments.** The bit-packing constraint from ePrint 2026/2770 for advice combines advice cells with pad cells. If the pads sit in the trace's mask region or in a separate mask root, no single opening proves it. Options: (a) give every private commitment its own mask cells, and split any remaining cross-commitment sum with a one-time pad committed on both sides; (b) one joint opening of all private roots. Option (b) also shrinks proofs but is a new protocol with new certificates.
2. **Seed placement.** Section 3.5: high coefficients leave `2^c` positions unmasked. The encoding must be fixed before any schedule work.
3. **Where masks go.** Section 1.3 and 1.5: choose among bit-placed masks in spare columns, one more committed variable, a separate root, or a joined root. The choice moves the overhead between about 0 and 46 KB.
4. **Affine folding.** ZOOK treats plain WHIR. Four-element affine rounds, overflow coefficients and commit samples need their own simulator and seed count.
5. **Committed-program join.** The join builds one tail from a public static table and the private trace. ZK rows need a hiding `h_root` or must select the two-recursion route.
6. **Exact levels.** Small advice, auxiliary and mask tables open every position. ZK rows need a minimum size or a different small-table scheme.
7. **`final_pc`** is sent in the clear and does not appear in the spec's list.
8. **Data-dependent auxiliary plan.** Auxiliary rate, capacity and presence follow the plan, and plan caches are keyed by live counts (V/bitz/prepared.rs:34-36) [V]. The spec says plans must derive from capacities but does not list these places.
9. **Hiding budget.** Unsalted leaves, per-level seeds and simulator queries need one combined `2^-128` account; the planner has nowhere to put it.
10. **Randomness interface.** Source, seed derivation, zeroization, test injection, and one-time use across retries are unspecified. Reusing seeds across two proofs of the same trace breaks hiding.
11. **CUDA parity.** The device NTT, bridge and fold kernels need the same changes. The spec should say whether ZK ships CPU-only first.
12. **Epoch policy** (Section 5).

## 11. Suggested order

1. Decide gaps 1 to 3 on paper; they fix the commitment layout.
2. Prototype the encoding on the CPU with a coset domain, and measure NTT cost.
3. Extend the planner's model for `2^c + seeds`, and compute real overheads for two or three rows.
4. Only then build the stage-level masking, starting with public-program `Single` without advice.

## 12. Not checked

- Spare columns of real rows with all families enabled, and spare bits of the auxiliary table. Both need a planner run.
- Actual proof bytes. All opening sizes are planner expectations.
- CUDA internals: NTT, fold and the grinding kernel.
- Mask counts for Keccak GKR and BitZ; Section 1.4 is an estimate.
- ZOOK's proofs, including Appendix B, and how they adapt to interleaved rows.
- The recursion guest and join internals, `execution_digest`, and panic handling.
- Paper sections other than a keyword search and the conclusion.
- Wall time of schedule regeneration.
