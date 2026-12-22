# Security Review of the Binary Jolt Zero-Knowledge Plan

> 2026-12-22. An outside model reviewer assessed draft 3 of the ZK design.
> Draft 3 and the source surveys indicate a Binary Jolt baseline of `dcd01151f8`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

**Target:** Draft 3 of the ZK design against Binary Jolt, upstream `a16z/jolt` (extension points at `853ab6046` and Whiteout at `58ef3054b`), the MORPS notes on pads and linear checks, and primary papers (ePrint 2026/391, 2026/683, 2026/2770, 2026/2754, and 2025/1015).

**Verdict:** `sound-with-changes` (6 blockers). The planned architecture (one-time pads on stage messages, a small residual zero-check, ZK WHIR, integer pads for BitZ, a capacity-only header, and flat private continuations) can achieve provable non-interactive zero knowledge and near-127-bit knowledge soundness, **but the design as written does not achieve zero knowledge**. Six concrete cryptographic blockers require protocol changes in specs S1 through S7 before implementation begins.

## Executive Summary: The Three Findings That Matter Most

1. **Binary Jolt's WHIR affine combiner, LCH domain, and commit-time OOD samples break ZOOK's ZK WHIR proof and leak witness evaluations (Blockers B1 and B2, Obligation P2).**
   At every Johnson-regime level, Binary Jolt folds codewords with an affine combiner `(1 + a) v_e + (a + b * beta(x)) v_o`, sends four field elements `[u_0, u_2, e_0, e_1]` per sum-check round, and sends `k_i` clear overflow coefficients (`crates/binary-jolt-verifier/src/whir/fold.rs`, `crates/binary-jolt-verifier/src/whir/projection.rs`). ZOOK's ZK WHIR (checked against `2026/391`, §6 Lemma 6.2 and Construction 6.4, §11 Construction 11.1) masks only two elements `(u_0, u_2)` per round and requires plain scalar folding `Fold(s, a)`. Using ZOOK's `p = 2` mask polynomial leaves `(e_0, e_1)` completely unmasked (leaking `2 * k_i` linear evaluations of secret folded witness data at every level), breaks Lemma 6.2 under multiplication by `b * beta(x)`, and leaves Binary Jolt's two commit-time out-of-domain (OOD) samples on `f_0` unpadded. In addition, the plan shifts the evaluation domain merely to exclude `0`, whereas Binary Jolt's LCH novel basis vanishing polynomial `W_hat_c(x)` vanishes on the entire `2^c`-element subspace `S_c`.

2. **Sixteen-byte leaf salts without an extra seed coordinate fail at Binary Jolt's certified query bound `Q = 2^127.133`, and no ROM proof covers Fiat–Shamir with grinding (Blockers B3 and B5, Obligations P2 and P6).**
   Binary Jolt certifies soundness against `Q = 2^127.133` hash queries (`docs/book/src/07-soundness.md`). If unopened Merkle leaves rely on a 16-byte (128-bit) salt without at least 128 additional bits of conditional leaf min-entropy from an extra seed coordinate (`t_i + 1` seeds and `k_i >= 1`), a `Q`-query adversary guesses a salt with probability `Q * 2^-128 approx 0.55`. Independently, every ZK theorem cited in the plan proves only interactive honest-verifier zero knowledge (HVZK) in the interactive oracle proof (IOP) model. Binary Jolt compiles to a non-interactive proof using a Keccak duplex sponge with deterministic least-nonce proof-of-work grinding (`crates/binary-jolt-transcript/src/lane.rs::search_pow_with`), whose `Geom(2^-g)` nonce distribution and failing prefix `0..k-1` break naive random-oracle simulation.

3. **BitZ `F_q` pad checks have no opening path into `F_{2^128}` WHIR, Tier 1 continuations violate ZOOK's fresh-input hypothesis by opening `P_c` three times, and the mask join costs 12 to 25 KiB rather than 3 to 6 KiB (Blockers B4 and B6, Obligations P4 and P7, Claim 5).**
   The plan commits `(b + 128)`-bit integer pads and runs a 4-round `F_q` residual zero-check, but WHIR opens linear constraints only over `F_{2^128}`. Every `F_q` affine pad check and residual landing claim must be batched into the BitZ exponent GKR itself, which also requires resolving the current planner failure on one-column terminals (`BitzVersion::DEFAULT` and `XBIGINT` at `log_N = 36`). For continuations, opening one committed `PadTable` `P_c` three times reuses its single level-0 sum-check mask and commit OOD samples and exposes three correlated folds of the same rows, violating ZOOK Definition 4.3 and Theorem 10.2 (checked against `2026/391`, §§4 and 10). Finally, exact byte calculations from `scripts/binary_jolt_johnson_schedules.json` refute the consult's 3 to 6 KiB join estimate: joining a `2^12` to `2^13`-cell mask table costs 23.6 to 24.7 KiB under the existing `static` schedule and at least 12.1 to 13.8 KiB even at the Johnson Pareto optimum.

---

## Definitions Used in This Review

- **IOP / PIOP (Interactive Oracle Proof / Polynomial IOP):** An interactive proof in which the prover sends long codewords or polynomials as oracles that the verifier reads at a few queried positions.
- **HVZK (Honest-Verifier Zero Knowledge):** A simulator, given only the public statement and no witness, reproduces the transcript of an interaction with a verifier that draws uniform random challenges.
- **NIZK (Non-Interactive Zero Knowledge):** A simulator in an idealized oracle model reproduces non-interactive proofs (and answers oracle queries consistently) for an adaptive distinguisher that chooses statements and witnesses and queries the hash oracles freely.
- **ROM / IPM (Random Oracle Model / Ideal Permutation Model):** Security models where hash functions are uniformly random functions `S` and sponge permutations are uniformly random bijections `psi`. In the **FPROM** (fully programmable ROM), the simulator may set oracle outputs at unqueried inputs. In Binary Jolt's soundness model (`docs/book/src/07-soundness.md`), `psi` is a 1600-bit ideal permutation and `S` is an independent 256-bit random oracle.
- **Straight-line knowledge extractor:** An algorithm that extracts a valid witness from a convincing proof and the adversary's recorded oracle queries without rewinding the adversary.
- **Johnson regime:** Coding parameters where the list-decoding radius approaches `1 - sqrt(rho)` for rate `rho`, beyond the unique-decoding radius `(1 - rho)/2`.
- **Affine combiner:** Binary Jolt's Johnson-regime WHIR folding rule `m' = (1 + a) m_e + a m_o + b * N(m_o)`, where `N` applies the LCH shift-and-project operator (`crates/binary-jolt-verifier/src/whir/projection.rs`), adding two extra round messages `(e_0, e_1)` and `k_i` overflow coefficients per level.
- **LCH novel polynomial basis:** The Lin–Chung–Han basis `{X_t}` of `F_{2^128}[X]` built from subspace vanishing polynomials `W_hat_i(x)` over nested `F_2`-subspaces `S_i` (`crates/binary-jolt-verifier/src/whir/code.rs`).
- **OOD (Out-of-Domain) sample:** An evaluation of a committed polynomial at a random field point outside the Reed–Solomon evaluation domain, used to bind a codeword in the list-decoding regime.
- **Zero-evader:** A random polynomial or pad combined into a message or OOD answer so that the combined output is uniformly random regardless of the underlying witness (checked against `2026/391`, §9).
- **Cover:** A blinding polynomial `xi * (X_j^2 - X_j)` that vanishes on `{0, 1}` and hides a factor's evaluation at a sum-check endpoint when `r_j not in {0, 1}` (checked against `2026/391`, §12 Construction 12.3).
- **Residual zero-check:** The small sum-check over recorded `ProductRow`s (`L * R = O`) that verifies all nonlinear relations on padded stage messages (draft 3).
- **Bit-plucker and trace dual:** Over `GF(2^128)` with basis `{beta_j}` and trace-dual basis `{alpha_j}` satisfying `Tr(alpha_j * beta_l) = delta_{j,l}`, bit `j` of a packed element `X` equals `Tr(alpha_j * X)` (checked against `2026/2770`, §3 Lemma 3.2).
- **Grinding (PoW):** Searching for a 64-bit nonce absorbed before a Fiat–Shamir challenge until the squeezed check word has `g` zero bits, reducing per-query soundness error by `2^-g` (`docs/book/src/07-soundness.md`).
- **Min-entropy `H_inf(X | Y)`:** `-log_2(max_x Pr[X = x | Y])`, which bounds the probability that a single oracle guess hits `X` given side information `Y`.

---

## Summary Table of Findings

| ID | Obligation | Severity | Issue |
|---|---|---|---|
| **B1** | P2 | **blocker** | WHIR affine folding and overflow break ZOOK Lemma 6.2 and leak `(e_0, e_1)` at every Johnson level |
| **B2** | P2 | **blocker** | LCH high-end seeds vanish on all of `S_c` (not just `0`), and `f_0`'s two commit OOD samples lack zero-evader pads |
| **B3** | P2 / P6 | **blocker** | 16-byte leaf salts without a proved `(t_i + 1)`-seed / `k_i >= 1` entropy floor fail at `Q = 2^127.133` (`Q * 2^-128 approx 0.55`) |
| **B4** | P4 | **blocker** | BitZ `F_q` pad checks and residual zero-check have no opening path into `F_{2^128}` WHIR, and one-column terminal planning fails today |
| **B5** | P6 | **blocker** | No ROM/IPM NIZK proof covers Fiat–Shamir with deterministic grinding and duplex/Merkle programming |
| **B6** | P7 | **blocker** | Opening `P_c` three times in Tier 1 continuations violates ZOOK's fresh-input hypothesis and pushes root count `r > 3` |
| S1 | P1 | spec | Multi-pair `ProductRow`s in `a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/residual.rs` do not match single-pair `L * R = O` layout |
| S2 | P1 | spec | ZOOK-cover residual option (D14) omits excluding `{0, 1}` from covered challenges |
| S3 | P1 | spec | Faithfulness of recorded checks to clear verifier checks (MORPS Assumption C) is unproved |
| S4 | P1 | spec | Intermediate product timing, acyclicity, and pad commitment before stage 1 must be formalized |
| S5 | P2 | spec | `N`-way hiding join generalization (`crates/binary-jolt-verifier/src/whir/verify/join.rs` is hardcoded to 2 sources, unmasked `h_root`) and `Queries::All` removal |
| S6 | P3 | spec | ePrint `2026/2770` assumes public `Y`; hidden `Y_hat = Y + p_Y` requires the `alpha_k * p_Y` term, `d_0(1) = 1` check, 2-half extension, and grinding |
| S7 | P4 | spec | BitZ integer-pad statistical distance `L * 2^-128`, oddness/width of `q`, and `levels == 1` auxiliary commitment for `k` |
| S8 | P5 | spec | Neutral-record `active` booleanity and cycle-pointer injectivity against characteristic-2 parity cancellation in `check_advice_coverage` |
| S9 | P5 | spec | Hidden `final_pc` statement semantics and `AdviceRegion::byte_length` capacity padding |
| S10 | P7 | spec | `is_pad` / `cut_edge` monotone column soundness and `SnapshotCertificate` fixed-`N_ram` hiding |
| N1 | P1 | note | Whiteout `JoltResidual::push_batch` breaks in char 2 (`F::pow2`), whereas `jolt-sumcheck::BatchPrelude` is already char-2-safe |
| N2 | P8 | note | Recursion root leaks four public fields today and retains the uncertified `2N - 1` recursive Fiat–Shamir loss |
| N3 | P9 | note | Retiring salts requires a new `F_{2^128}` affine-combiner Appendix B proof covering overflow, OOD, and adaptive ROM queries |

---

## Part 1: Obligation-by-Obligation Audit (P1 to P9)

### P1: Pads and the Residual Zero-Check

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Interactive PIOP layer, before Fiat–Shamir):** Let `Pi_clear` be the Binary Jolt stage PIOP over `F = F_{2^128}` whose transcript consists of `L_msg` sent field elements `m_1, ..., m_{L_msg}` interleaved with uniform verifier challenges, followed by `R_aff` affine checks and `R_prod` quadratic checks on the sent elements and committed-table evaluations. Assume an ideal hiding linear commitment to the witness tables and to `PadTable` (containing uniform independent pads `p_1, ..., p_{L_msg}` plus residual mask cells). Then the padded PIOP plus residual zero-check is **perfect HVZK** (under ZOOK covers with covered challenges sampled from `F \ {0, 1}`, or under MORPS's two-step residual with mask columns) or **statistical HVZK** with error at most `2 * c_cov / 2^128` (under ZOOK covers with uniform challenges in `F` and `c_cov = 2` covered variables), with a simulator receiving only the public statement and declared capacities.
- **Knowledge-Soundness Theorem:** For any committed `PadTable` (extractable before the first stage challenge in the ROM) and committed witness tables, if the clear decoded messages `m_i = m_hat_i + p_i` fail any stage check, then the batched affine check and residual zero-check accept with probability at most:
  - `(R_aff - 1) / 2^128` (for powers of one challenge, or `1 / 2^128` for independent challenges) for the affine batching check, plus
  - `(log_2 R_prod) / 2^128 + d_res * (log_2 R_prod) / 2^128` (zero-check point `tau` plus `log_2 R_prod` sum-check rounds of degree `d_res = 3` or `4`),
  plus the soundness error of `Pi_clear` itself (each site ground to `<= 2^-128` per query).

#### 2. Source Proofs and Hypothesis Audit

**Source A: `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13 (checked against repository text).**
- *Hypothesis C1 (unique fresh pad per sent field element, committed before stage 1):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.1. **Met by plan** (draft 3), subject to enforcing the send-event contract across all bypass sites listed in [report 09](09-plan-eng-review.md) (`hosted` prefix exits, port addresses, advice columns, Keccak links, shared ticks).
- *Hypothesis C2 (uniformity and independence of pads from witness and from one another):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.1. **Met by plan** for freshly sampled `PadTable` cells, **except** in Tier 1 continuations where `P_c` is opened three times (see B6 under P7).
- *Hypothesis C3 (simulator samples every sent element uniformly without witness):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.2 (Lemma Z and Theorem Z). **Met by plan** for the stage messages, provided no clear check value is revealed outside the pad layer (specifically `final_pc` and BitZ terminal `T`).
- *Hypothesis C4 (auxiliary product slots acyclic and sent only after dependencies exist, with pads pre-committed):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §5.3 and §13.2, and Whiteout `a16z/jolt at 58ef3054b, specs/whiteout-masking.md` lines 185–188 (checked against repository text). **Underspecified in plan** (draft 3 defers auxiliary timing to S2 and experiment [E1](E1-intermediates.md); see S4).
- *Assumption C (compile equivalence: recorded affine and product rows equal the exact clear verifier checks):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.3–13.4 (Theorem S explicitly assumes Assumption C without proof). **Not met by proof in plan** (see S3).
- *Ideal hiding linear commitment (pre-challenge binding for Theorem S):* Checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.4. **Discharged only jointly with P2 and P6** (straight-line Merkle extraction before stage 1).

**Source B: Upstream Jolt `jolt-zk` (`a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/lowering.rs`, `a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/residual.rs`) and Whiteout (`a16z/jolt at 58ef3054b, specs/whiteout-masking.md`, `a16z/jolt at 58ef3054b, crates/jolt-verifier/src/stages/zk/akita_zk/residual.rs`) (checked against repository code).**
- *Generic `ClaimDomain` trait (`a16z/jolt at 853ab6046, crates/jolt-transcript/src/claim_domain.rs`):* Forces clear verification and symbolic recording to execute the same Rust function. **Partially applicable:** Binary Jolt's native stages can become generic over `ClaimDomain`, whereas custom modules (`bitz`, `keccak`, `crates/binary-jolt-verifier/src/whir/bridge.rs`) do not yet use it.
- *Sumcheck `RoundFormat::Compressed` in characteristic 2 (`a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/lowering.rs` line 840, `a16z/jolt at 853ab6046, crates/jolt-sumcheck/src/domain.rs` lines 116–143):* `BooleanHypercube::round_sum_coefficients` returns `[2, 1, 1, ..., 1]`, which in characteristic 2 equals `[0, 1, 1, ..., 1]`, and `omitted_coefficient` inverts `weights[1] = 1` (valid in char 2). `EqFactoredRound::round_sum_coefficients` returns `[1, tau, tau, ...]` and inverts `weights[0] = 1` or `weights[1] = tau` (which fails only if `tau = 0`, a `2^-128` event that must be rejected or handled). **Met for `BooleanHypercube`; requires a `tau != 0` guard for `EqFactoredRound` if `weights[1]` is omitted.**
- *Batch lowering (`a16z/jolt at 58ef3054b, crates/jolt-verifier/src/stages/zk/akita_zk/residual.rs` line 163, `a16z/jolt at 58ef3054b, crates/jolt-algebra/src/algebra.rs` lines 115–129):* Whiteout's `JoltResidual::push_batch` scales by `F::pow2(padding)` where `pow2` raises `1 + 1 = 0` to `padding`. **Fails in char 2**, though `jolt-sumcheck::BatchPrelude` already uses `PaddingRule::ZeroExtension` (see N1 and Part 3 Claim 7).

**Source C: ZOOK (checked against `2026/391`, §6 Lemma 6.2 and §12 Construction 12.3, pp. 54 and 82–87) (relevant when D14 selects ZOOK covers for the residual zero-check).**
- *Hypothesis of Construction 12.3 Step 5 (pp. 82–87):* Challenges for covered variables MUST be sampled from `C \ {0, 1}` so that `alpha_j^2 - alpha_j != 0` and `xi_M * (alpha_j^2 - alpha_j)` is uniform in `F`. **Not stated in plan or [report 07](07-consult-end-state.md)** (see S2).
- *Hypothesis of Lemma 6.2 (p. 54):* A uniform mask polynomial `U(X)` of degree `d` per variable hides every round polynomial of the residual zero-check, with `U(alpha)` opened linearly at the end. **Met** if `U`'s coefficients sit in `PadTable` as fresh uniform cells opened once linearly by WHIR, and if `C(alpha)` is padded by a fresh scalar `pi_C` moved into the same linear constraint (`U(alpha) + eps * eq(tau, alpha) * pi_C = rhs`).

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **Multi-pair `ProductRow`s vs single-pair `L * R = O`:** `a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/residual.rs` (lines 209–217) emits `ProductRow { first, rest, z }` representing `sum_k x_k * y_k = z`, whereas draft 3 and [report 07](07-consult-end-state.md) assume single-pair `L * R = O`.
2. **`EqFactoredRound` and characteristic-2 compressed round checks:** MORPS does not use `jolt-sumcheck`'s `EqFactoredRound`. Binary Jolt uses eq-factored rounds across Spartan, Twist/Shout, and Keccak GKR and must verify that `tau = 0` never triggers division by zero in `omitted_coefficient`.
3. **Pads reused across a batched affine constraint:** `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13 proves that reusing the same committed pad `p_i` in the sent message `m_hat_i = m_i + p_i` and in arbitrarily many affine constraints `sum_j a_{r,j} (m_hat_j + p_j) = c_r` reveals nothing beyond the validity of those affine checks, because the affine checks hold identically on the clear values `m_j` for every valid witness. That proof holds ONLY if no pad `p_i` is ever used in two *different* sent elements, and if the final linear opening of the batched affine row reveals only `0` (not the clear witness value).
4. **High-degree intermediate products:** Binary Jolt has up to 12-digit pointers and degree-9 `BigintRecordReduction` checks (`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs`). Intermediate products depend on challenges and cannot be committed before stage 1; their pads must be pre-committed, their masked values sent only after all base challenges they depend on, and their dependency graph proved acyclic.

#### 4. Findings for P1
- **S1 (`spec`):** Reconcile multi-pair `ProductRow`s from `a16z/jolt at 853ab6046, crates/jolt-zk/src/masking/residual.rs` with the residual zero-check layout in spec S2. Either decompose multi-pair rows into single-pair `L * R = O` rows using auxiliary partial-sum slots (increasing `R_prod` and auxiliary pads) or support fixed-width multi-pair inner products directly in the residual zero-check.
- **S2 (`spec`):** If D14 chooses ZOOK covers for the residual zero-check, spec S2 must either sample covered round challenges from `F \ {0, 1}` (perfect HVZK, matching ZOOK Construction 12.3 Step 5) or explicitly charge `2 / 2^128` statistical hiding error per covered variable. It must also prove that `C(alpha) + pi_C` moves `eps * eq(tau, alpha) * pi_C` cleanly into the linear `PadTable` opening without reusing `pi_C`.
- **S3 (`spec`):** Discharge MORPS Assumption C by making every stage verifier generic over a single `ClaimDomain` trait (including BitZ exponent GKR, Keccak GKR, and port links) with no direct clear-only branches, and document a compile-equivalence argument showing that `ClearDomain` and `RecordDomain` execute identical check trees.
- **S4 (`spec`):** Spec S2 must state the exact emission round, pre-committed pad slot, and acyclicity order for every intermediate product (especially Xbigint record reductions and 12-digit pointers), proving that no base-protocol challenge depends on any auxiliary slot.
- **N1 (`note`):** Do not import Whiteout's `JoltResidual::push_batch` (`a16z/jolt at 58ef3054b, crates/jolt-verifier/src/stages/zk/akita_zk/residual.rs` line 163), which multiplies by `F::pow2(padding) = 0` in characteristic 2. Use `jolt-sumcheck::BatchPrelude` with `PaddingRule::ZeroExtension`, which is already characteristic-2-safe.

---

### P2: ZK WHIR in the Johnson Regime with Affine Folding, Overflow, Bit-Packed Tables, and Joint Opening

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Interactive IOP layer, before Merkle/Fiat–Shamir):** Given committed private polynomials (such as `Bits`, `PadTable`, `BitzAux`, `Advice`) encoded with high-end random seeds and per-level mask data over a disjoint coset evaluation domain, and a public linear constraint `sum_j <f_j, w_j> = y_pub` (with `y_pub` public or already blinded), the joint ZK WHIR opening protocol is **statistical HVZK** with error `eps_WHIR_zk` (bounded by the probability that random OOD points collide with queried domain positions or produce a singular Vandermonde/zero-evader matrix) on **fresh inputs** (each committed oracle opened at most once), with a simulator receiving only `y_pub`, the public linear weight descriptions, and public tables (`Static`).
- **Soundness Theorem:** Under the Johnson-regime mutual correlated agreement (MCA) analysis used by Binary Jolt's planner (`docs/book/src/security/proofs.md`), every WHIR round, OOD draw, folding step, and join batching step maintains per-query soundness error at most `2^-128` after grinding, with the enlarged code dimension `K + s_i` accounted for in the rate `rho_i = (K + s_i) / N_i` and list-size / MCA parameters.

#### 2. Source Proofs and Hypothesis Audit

**Source: ZOOK (checked against `2026/391`, §§3.3, 4, 6, 9, 10, 11).**
- *Lemma 3.29 (p. 39, Reed–Solomon masking):* Places `t` uniform seeds at **low** degrees (`ev(r, X) + X^{t+2} ev(w, X)`). As a result, any `<= t` domain evaluations are uniform and independent of `w` even if `0 in L`. **Not met as planned:** Binary Jolt plans **high-end** seed placement in the LCH novel basis (`sum_{t<K} m_t X_t + W_hat_c(x) r(x)`), where `W_hat_c(x)` vanishes on the entire `2^c`-element subspace `S_c`, not just `0` (`crates/binary-jolt-verifier/src/whir/code.rs` lines 26–56, 113–128). See **B2**.
- *Lemma 6.2 & Construction 6.4 (pp. 54–59, ZK fold-and-sumcheck):* Requires (1) **plain scalar folding** `Fold(s, a)` on `p = 2` spare coordinates per row, and (2) **two** sent round coefficients `(u_0, u_2)` per sum-check round (total `2(k_i + 1)` degrees of freedom). **Violated by Binary Jolt:** Binary Jolt's Johnson levels (`crates/binary-jolt-verifier/src/whir/fold.rs` lines 29–34, 82–99, 146–152, 415–444; `crates/binary-jolt-verifier/src/whir/projection.rs` lines 20–76, 208–233, 254–285) use the **affine combiner** `m' = (1 + a) m_e + a m_o + b * N(m_o)`, send **four** elements `[u_0, u_2, e_0, e_1]` per round (`1 + 4 * k_i` elements per level), and send `k_i` clear **overflow coefficients** `h`. See **B1**.
- *Definition 4.3 & Theorem 10.2 (pp. 44, 76, fresh-input HVZK):* Requires every oracle to carry fresh uniform sum-check masks, OOD pads, and seeds used in a **single** opening. **Met** for single-chunk proofs once `f_0` OOD samples are padded; **violated** in Tier 1 continuations where `P_c` is opened three times (see **B6**).
- *Lemma 9.4 & Construction 11.1 (pp. 68–70, 79–81, OOD zero-evader):* Construction 11.1 has **no OOD samples on `f_1`** (the initial committed oracle) and pads intermediate OOD answers on `f_2, ..., f_n` using dedicated uniform pads `r_{ood, i}` mixed by a full-rank random matrix `M`. **Violated by Binary Jolt:** Binary Jolt draws **two commit-time OOD samples** immediately on `f_0` (`crates/binary-jolt-verifier/src/whir/verify.rs` lines 619–626; `crates/binary-jolt-verifier/src/whir/params.rs` line 63 `OOD_SAMPLES = 2`). Without private zero-evader padding on `f_0`, these two answers leak witness evaluations. See **B2**.
- *Lemma 3.29 condition `t < l` (never open every leaf):* **Violated by current schedules:** `scripts/binary_jolt_johnson_schedules.json` uses `Queries::All` (`LevelKind::Exact`) up to `mu = 12` in `r1-s2`/`r1-s1` and snapshots, `mu = 10` in `r2-s1`, and `mu = 7..8` in `r3`–`r8` (see S5).
- *Appendix B (Lemmas B.1–B.2, pp. 95–96, unsalted Merkle leaf hiding):* Assumes position-tagged leaf hashes `H(x, f(x))`, plain scalar folding, no overflow, and gives error `Q * |F|^{-(2^{k_i} - 1)}` for a single non-adaptive root. **Not met** by `crates/binary-jolt-verifier/src/whir/merkle.rs` (lines 181–211, no tags or salts) and not applicable off the shelf under affine folding. Furthermore, the plan's 16-byte salt fallback lacks sufficient min-entropy at `Q = 2^127.133` unless paired with an extra seed coordinate and `k_i >= 1` (see **B3**).

**Secondary Source Checked: VEIL (checked against `2026/683`, Remarks 1.2–1.3 and §2.1).**
- VEIL covers only the **unique-decoding regime** (Remark 1.3 explicitly defers list decoding / Johnson regime to future work). It does not close the Johnson-regime gap.

**Secondary Source Checked: Diamond (checked against `2025/1015`, Construction 4.1, Lemma 4.4, and §4.1).**
- Diamond confirms that high-end LCH/additive-NTT masking over `F_{2^128}` requires evaluating on a **disjoint affine coset** `S_d + eta` (`eta not in S_d`) so that `W_hat_c(x) != 0` on the entire domain, and documents the FPROM vs EPROM distinction for BCS Merkle openings (§4.1).

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **Affine folding `[u_0, u_2, e_0, e_1]` and overflow `h`:** ZOOK's `p = 2` mask polynomial does not mask `(e_0, e_1)`, and multiplication by `b * beta(x)` in `fold_leaf` breaks Lemma 6.2 item 1 by mixing codeword mask coordinates through `N = pi o Y`. Moreover, `OverflowScratch` (`crates/binary-jolt-verifier/src/whir/projection.rs` lines 254–285) uses the power-of-two identity `X_{K+t} = W_hat_c * X_t`, which fails when `K + s` is not a power of two (unless seeds occupy an aligned power-of-two LCH block or overflow is computed in the enlarged `2^{c+1}` basis).
2. **Commit-time OOD samples on `f_0`:** Must be masked before any folding step.
3. **Bit-packed table `Bits` and general linear weights on `PadTable`:** ZOOK Construction 11.1 opens evaluations `f(z)` at multilinear points, whereas Binary Jolt opens general linear functionals (`BridgeWeight` on `Bits`, dense linear weights on `PadTable`). Because WHIR's sum-check binds any linear weight `w` via `f_tilde(q) * w_tilde(q)`, ZOOK's linear-evaluation argument extends directly once the verifier computes `w_tilde(q)` from public inputs only (which holds for both `BridgeWeight` and the `PadTable` weight built from recorded rows).
4. **`N`-way joint opening of private and public tables:** Existing `crates/binary-jolt-verifier/src/whir/verify/join.rs` is hardcoded to **two** sources (`[(Source, Entry, OpeningElement); 2]`) with one selector bit and an unmasked join root `h_root`. Joining `Bits`, `PadTable`, and `Static` (plus `BitzAux` and `Advice`) requires an `N`-way hiding join where `h_root` itself carries hiding seeds, masks, and OOD pads. Because `h_root` mixes public (`Static`) and private (`Bits`, `PadTable`) tables with random batch weights, `h_root` must be committed and opened as a private hiding oracle.
5. **Rate shift from seeds and masks in the Johnson planner:** Adding `s_i` seeds and mask coordinates increases the effective polynomial degree from `2^c` to `2^c + s_i` (or `2^{c+1}` if power-of-two aligned), raising rate `rho_i` and requiring `binary-jolt-planner` to re-certify query counts `Q_i`, list sizes, and grinding bits at every level.

#### 4. Findings for P2
- **B1 (`blocker`: Affine folding and overflow break ZOOK Lemma 6.2 and leak `e_0, e_1`):**
  - *Problem:* Under `crates/binary-jolt-verifier/src/whir/fold.rs`, each Johnson round reveals `[u_0, u_2, e_0, e_1]` and `k_i` clear overflow coefficients `h`. ZOOK's `p = 2` mask polynomial does not mask `(e_0, e_1)` (leaking `2 * k_i` linear evaluations of `N(m_o)` per level), breaks Lemma 6.2 item 1 when `fold_leaf` multiplies mask coordinates by `b * beta(x)`, leaks top witness coefficients under low-degree seeds, and breaks `OverflowScratch` unless `K + s` is aligned.
  - *Concrete fix:* Adopt one of two sound replacements in spec S3 before coding:
    - *(Option A, decoupled affine-aware mask):* Keep the affine combiner on `f_i`, place `s_i >= Q_i + k_i + OOD + 1` seeds in an aligned high-end LCH block so `h` depends only on seeds (consuming `k_i` seed degrees of freedom), update `OverflowScratch` for the padded power-of-two basis, and move the sum-check round masks for `[u_0, u_2, e_0, e_1]` out of `f_i`'s codeword into a small per-level mask polynomial (avoiding `b * beta(x)` mixing of codeword mask coordinates), proving joint uniformity of `(u_0, u_2, e_0, e_1, h)` and the `Q_i` queries.
    - *(Option B, scalar folding on private levels):* Switch private WHIR levels from the affine combiner to plain scalar folding (`b = 0`, removing `e_0, e_1` and `h` completely). ZOOK Lemma 6.2 then applies directly, and `binary-jolt-planner` re-plans the scalar-folded Johnson/rate parameters.
- **B2 (`blocker`: Insufficient LCH domain shift and unpadded commit-time OOD samples on `f_0`):**
  - *Problem:* High-end LCH seeds `W_hat_c(x) * r(x)` vanish on all `2^c` points of `S_c`, not only at `0`. In addition, `f_0`'s two commit-time OOD answers (`OOD_SAMPLES = 2`) have no zero-evader padding in ZOOK Construction 11.1.
  - *Concrete fix:* Evaluate every private LCH codeword on a disjoint coset `S_d + eta` with `eta not in S_{d_0}` (e.g., `eta = beta_{d_0}`, matching Diamond `2025/1015` Construction 4.1, updating `beta(x) = x ^ eta` across `crates/binary-jolt-verifier/src/whir/code.rs`, `crates/binary-jolt-verifier/src/whir/fold.rs`, `crates/binary-jolt-verifier/src/whir/projection.rs`, and `QueryWeights`). For `f_0`'s two commit-time OOD samples, either add two private OOD zero-evader coordinates mixed via ZOOK Lemma 9.4's full-rank random matrix, or add two seed degrees and sample `z_1, z_2` distinct in `F \ L_0`, proving non-singularity of the `(Q_0 + 2) x (Q_0 + 2)` evaluation matrix.
- **B3 (`blocker`: 16-byte leaf salts without an extra seed coordinate fail at `Q = 2^127.133`):**
  - *Problem:* Draft 3 decision D13 mandates 16-byte (128-bit) per-leaf salts without mandating `t_i + 1` seeds or proving conditional leaf min-entropy. Against `Q = 2^127.133` ROM queries, guessing a 128-bit salt for an unopened leaf whose codeword value is determined by the `t_i` opened leaves succeeds with probability `Q * 2^-128 approx 0.55`.
  - *Concrete fix:* Either (i) use **32-byte (256-bit) per-leaf salts** with domain tags `S("bj-zk-leaf" || chunk || root_role || level || pos || salt_32 || leaf)` (unconditional hiding error `<= Q * 2^-256 approx 2^-128.87`, independent of seed count or `k_i`, costing ~5.5 KiB more than 16-byte salts), or (ii) keep **16-byte salts** AND mandate domain tags, `k_i >= 1`, and at least **one extra unused seed coordinate** beyond `Q_i + k_i_overflow + OOD` (giving `>= 128` bits of conditional leaf min-entropy from seeds plus `128` bits from the salt = `256` bits total, error `<= Q * 2^-256 approx 2^-128.87`), backed by a written min-entropy lemma under the chosen folding rule.
- **S5 (`spec`):** Generalize `crates/binary-jolt-verifier/src/whir/verify/join.rs` from 2 sources to `N` sources (`ceil(log_2 N)` selector bits), make the join root `h_root` hiding (with its own coset domain, seeds, OOD pads, and salts), forbid `Queries::All` (`LevelKind::Exact`) on every private level in the ZK planner, and re-certify all ZK schedules in `binary-jolt-planner` for the enlarged degree `K + s_i`.

---

### P3: Bit-Packing Bridge Over Two-Half Packed Rows

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Interactive PIOP layer):** Given a hiding linear commitment to the two-half bit-packed trace `Bits` (`M = 2^{t+1}` packed `F_{2^128}` elements, two 128-bit halves per row) and to `PadTable` (containing `p_Y` plus the `129` fresh bridge mask cells `(t_1, ..., t_{127}, r, b = r^2)` for ePrint `2026/2770`, or the `128` orbit-pad cells `(zeta, pi_1, ..., pi_{127})` for MORPS), and a padded stage evaluation `Y_hat = Y + p_Y` of `Bits` at `(r_col, r_row)`, the bridge protocol reduces `Y = <Bits_bits, eq(r_col) tensor eq(r_row)>` to one `F_{2^128}`-linear constraint on `(Bits, PadTable)` with a public right-hand side, achieving **perfect HVZK** (simulator outputs uniform `U_0, ..., U_{127} in ker(Tr)` and uniform `A in F_{2^128}`).
- **Soundness Theorem:** For any committed `(Bits, PadTable)` (without requiring the commitment to enforce `b = r^2`) and any adversarial `Y_hat` fixed before bridge challenges are drawn:
  - With `128` independent challenges `delta_0, ..., delta_{127} <- F` and `eta <- F` merging equations (8) and (9): soundness error is at most `2^-127` (checked against `2026/2770`, §4 Theorem 4.3).
  - If `delta_k = delta^k` (single challenge powers): soundness error is at most `128 / 2^128 = 2^-121` (because `sum delta^{2k} E_k = (sum delta^k E_k^{1/2})^2` has degree 127 in `delta`, plus `1 / 2^128` for `eta`), requiring at least 7 bits of grinding at the bridge site.

#### 2. Source Proofs and Hypothesis Audit

**Source A: ePrint `2026/2770` (checked against §§2–4, Lemmas 2.2, 2.3, 3.1–3.3, 4.1–4.2, Theorem 4.3, Figure 2).**
- *Basis hypothesis `d_0(1) = 1` (Lemma 4.2, p. 10):* Required for the bijection `Phi: F^{m-1} -> (ker Tr)^m` that eliminates committing to `t_0`. **Not yet checked in plan** against Binary Jolt's `F128` basis representation (holds if `beta_0 = 1`, which must be asserted in code and spec).
- *Public target `Y` (Figure 2, eq. 9, pp. 4 and 10):* The theorem in ePrint `2026/2770` assumes `Y` is sent in the clear so the verifier computes `d_k(Y)` on the public RHS of eq. (9). **Not met by naive application to Binary Jolt**, where `Y` is hidden as `Y_hat = Y + p_Y`. Sending `Y` in the clear would leak the trace evaluation; leaving `d_k(p_Y)` on the LHS without bit-plucking would not be `F_{2^128}`-linear in `p_Y`.
  - **Algebraic resolution:** Include `p_Y` inside the bit-plucker check via `Tr(alpha_k * p_Y) = d_k(p_Y)` (checked against `2026/2770`, §3 Lemma 3.2):
    `U_k = sum_i Q_{i,k} X_i + alpha_k * p_Y + rho * d_k(Y_hat) + t_k^2 + t_k`.
    Then `Tr(U_k) = d_k(Y) + d_k(p_Y) + d_k(Y_hat) = 0` iff `Y + p_Y = Y_hat`. The public RHS uses the **public** `Y_hat`, and the `p_Y` contribution to eq. (9) is `(sum_k gamma_k alpha_k) * p_Y`, which is purely `F_{2^128}`-linear in `p_Y in PadTable`.
- *Hiding linear commitment (Theorem 4.3, p. 10):* Discharged jointly by P2 (`Bits` and `PadTable` in one hiding joint WHIR opening).
- *Independent challenges `delta_0, ..., delta_{127}` (Lemma 2.3, Theorem 4.3):* Using 128 independent challenges costs 16 extra duplex squeezes (trivial for a CPU verifier) and gives error `2^-127` (1 grinding bit for `2^-128`); using powers `delta^k` gives error `2^-121` (7 to 8 grinding bits, matching Binary Jolt's current `g_J = 9`).

**Source B: `idealgroup/MORPS at d0f48a960, docs/zk-lincheck.md` §3 (orbit-form ring switch, checked against repository text) and ePrint `2026/2754` (checked against §§3–5, Lemma 1 and Theorem 2).**
- MORPS §3 achieves zero-knowledge ring switching with 128 pad cells `(zeta, pi_1, ..., pi_{127})` where `zeta = sum_{j>=1} pi_j^{2^{-j}}`, verifying the Frobenius orbit directly over an aligned `2^a x 2^{7-a}` sub-grid inside the committed cube (requiring no `b = r^2` squaring check). Theorem 2 of ePrint `2026/2754` achieves a similar result via Frobenius-orbit masking over a hiding PCS.
- Compared with MORPS §3, ePrint `2026/2770` with the `alpha_k * p_Y` term imposes no `2^a x 2^{7-a}` sub-grid alignment constraint on `PadTable` and produces a standard `F_{2^128}`-linear weight on `Bits` and `PadTable` that matches Binary Jolt's WHIR `OpeningBody` directly.

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **Hidden `Y_hat = Y + p_Y` coupling:** Spec S3 must incorporate `alpha_k * p_Y` into `U_k` and eq. (9) and verify Theorem 4.3 with `p_Y` committed in `PadTable` (here `p_Y` acts as one more packed element `X_M` with `R_{M, j} = beta_j`, giving `Q_{M, k} = alpha_k`).
2. **Two-half packed rows (`P_C = 1` or `2`):** Binary Jolt packs 256 bit columns per trace row into two `F_{2^128}` elements (`low`, `high`) (`crates/binary-jolt-verifier/src/whir/bridge.rs` lines 44–52). In the framework of ePrint `2026/2770`, `M = 2^{t+1}` packed elements (`low` and `high` halves) work directly because `R_{i, j}` factors as `(1 + r_last) * eq(r_row, r) * eq(r_col_low, j)` on `low` halves and `r_last * eq(r_row, r) * eq(r_col_low, j)` on `high` halves, preserving an `O(128)`-sized tensor weight for WHIR's verifier closure `w_tilde(q)`.
3. **Incompatibility with naive `FaceClaim` padding:** Binary Jolt's current `crates/binary-jolt-verifier/src/whir/bridge.rs::tau` (`transpose64` plus Horner) cannot accept padded `columns[0..256]` stored as `F_{2^128}` cells in `PadTable`, because `tau` is only `F_2`-linear (not `F_{2^128}`-linear) in the column pads. Replacing `FaceClaim` + `tau` with ePrint `2026/2770` (augmented with `alpha_k * p_Y`) or MORPS orbit-form is therefore mandatory.

#### 4. Findings for P3
- **S6 (`spec`):** Spec S3 must (a) include the `alpha_k * p_Y` term in `U_k` and eq. (9) of ePrint `2026/2770` so `Y` stays hidden behind `Y_hat = Y + p_Y`, (b) assert `d_0(1) = 1` for Binary Jolt's `F128` basis, (c) specify the two-half (`low`/`high`) tensor evaluation of `R'_i = sum_k gamma_k Q_{i,k}` at WHIR's folding point `q`, and (d) set the bridge grinding bits for `2^-127` (independent `delta_k`) or `2^-121` (powers `delta^k`).

---

### P4: BitZ Integer Arithmetic Over a Prime Field `F_q` Drawn After Commitment

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Interactive PIOP layer):** Let `q` be a prime of `b` bits (`b = 128 - r_max`, `b in [116, 121]` in `crates/binary-jolt-verifier/src/bitz/plan/prime.rs` lines 231–232) sampled after the witness bits `x` and `L_fq` independent integer pads `p_1, ..., p_{L_fq} <- [0, 2^{b + 128})` (committed as `L_fq * (b + 128)` bits) are committed. Then the padded BitZ `piop.outer`, 4-round `F_q` residual zero-check, `piop.inner`, committed quotient `k in [0, R - 1]`, and padded `F_{2^128}` exponent GKR are **statistical HVZK** with statistical distance at most:
  `eps_BitZ_zk <= L_fq * q / 2^{b + 128} < L_fq * 2^-128`
  (about `160 * 2^-128 approx 2^-120.7` per chunk, plus `2 / q` if the 4-round `F_q` residual uses ZOOK covers without excluding `{0, 1}`), given a hiding bit commitment and a hiding auxiliary commitment for `k` and intermediate GKR layers.
- **Soundness Theorem:** Under the prime sampler's soundness error `eps_prime` (`crates/binary-jolt-verifier/src/bitz/plan/prime.rs`, 70 Miller–Rabin bases + projection grind) and `F_q` grinding (`2^g * q >= 2^128 * c`, `exact_q_grind` line 164):
  1. Every `F_q` stage round, batching draw, and 4-round `F_q` residual round has per-query soundness error `<= 2^-128` after grinding.
  2. In the exponent GKR terminal check `T = k * q + lift(u_hat)` over `Z`, with `T in [0, R(q - 1)]`, `k in [0, R - 1]` (enforced by committing `k` as `r = log_2 R` bits), `lift(u_hat) in [0, q - 1]`, and `R * q < 2^128` (`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs` line 338), the signed difference `Delta = T - k * q - lift(u_hat)` satisfies `|Delta| < R * q < 2^128 < 2(2^128 - 1) = 2M`. By the Chinese Remainder Theorem, `Delta = 0 (mod M)` (checked in `F_{2^128}^*` via the exponent GKR) and `Delta = 0 (mod 2)` (checked in `F_2` parity) imply exact integer equality `T = k * q + lift(u_hat)`, hence `T = u_hat (mod q)`.

#### 2. Source Proofs and Hypothesis Audit

**Source: The earlier ZK draft (BitZ section, checked against text) and Binary Jolt `crates/binary-jolt-verifier/src/bitz/` code (`crates/binary-jolt-verifier/src/bitz/front.rs`, `crates/binary-jolt-verifier/src/bitz/piop/verify.rs`, `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs`, `crates/binary-jolt-verifier/src/bitz/plan/prime.rs`, `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs`, `crates/binary-jolt-verifier/src/bitz/plan/version.rs`, checked against code).**
- *Integer-pad statistical uniformity (`p mod q` for `p <- [0, 2^{b+128})`):* Write `2^{b+128} = Q_0 * q + rem` with `0 <= rem < q`. The total variation distance between `(p mod q)` and `Uniform(F_q)` is `(rem * (q - rem)) / (q * 2^{b+128}) <= q / (4 * 2^{b+128}) < 2^-130` per pad (bounded simply by `q / 2^{b+128} < 2^-128`). **Met by plan**, provided `b = ceil(log_2 q) = 128 - r_max` upper-bounds `q` (`q < 2^b`, verified in `crates/binary-jolt-verifier/src/bitz/plan/prime.rs` line 232: `high = 1 << (128 - r_max)`).
- *Integer equality bound `|T - k * q - lift(u_hat)| < 2M`:* **Met mathematically** if `p_u`'s `b + 128` bits are included in the level-0 bit sum (so the terminal level still sums at most `R` lifted terms in `[0, q - 1]`, giving `T in [0, R(q - 1)]`) and `k` is committed as `r = log_2 R` boolean bits in the post-`piop.inner` auxiliary commitment.
- *Post-`piop.inner` commitment for `k` (`crates/binary-jolt-verifier/src/bitz/front.rs` lines 342–352):* In `verify_arithmetic`, `auxiliary::commit_session` runs **after** `transcript.integer_query` (`piop.outer` and `piop.inner`) and **before** `verify_exponent`. Thus `k` (which depends on `q`, `piop.inner` challenges, and `u_hat`) can be committed in `aux` when `levels >= 2`. **Not met when `levels == 1`**, because `schedule.aux` is `None` today (`crates/binary-jolt-verifier/src/bitz/plan/schedule.rs` line 319).
- *One-column terminal schedule (`crates/binary-jolt-verifier/src/bitz/plan/version.rs` lines 90–96, 175–200, the one-column planner gap in draft 3):* **Not met today.** `BitzVersion::DEFAULT` has no one-column terminal chain in its frontier, and `BitzVersion::XBIGINT` exceeds `work_budget = 131_072` at `log_N = 36`.
- *Opening path for `F_q` pad checks and 4-round `F_q` residual zero-check:* **Missing in plan (see B4).**

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **No opening path from `F_q` pad constraints to `F_{2^128}` WHIR (Critical):** Draft 3 commits integer pads as bits before `q` is drawn and adds a 4-round `F_q` masked zero-check for the `<= 12` products `A_e * B_e = C_e` of `piop.outer`. However, WHIR commits and opens polynomials over `F_{2^128}`, not `F_q`. Neither the batched `F_q` affine constraint on the integer pads (from `piop.outer` and `piop.inner`) nor the `F_q` landing claims of the 4-round residual zero-check can be passed directly to WHIR.
   - **Required coupling:** Every `F_q` linear equation on committed integer-pad bits `p_i = sum_{j=0}^{b+127} p_{i,j} * 2^j` is itself a linear combination over `F_q` of committed bits (`sum_{i,j} (c_i * 2^j mod q) * p_{i,j} = rhs mod q`). Therefore:
     (i) The 4-round `F_q` residual zero-check must execute **before** the BitZ exponent GKR (specifically immediately after `piop.inner`, before `aux` is committed).
     (ii) One `F_q` batching challenge `theta` combines (a) the padded witness inner product `<a, x> + p_u = u_hat (mod q)`, (b) the batched `F_q` affine pad rows from `piop.outer` and `piop.inner`, and (c) the `F_q` linear landing claims of the 4-round residual zero-check into **one single `F_q` bit-linear target equation** `sum c'_m * bit_m = u_combined (mod q)`.
     (iii) The BitZ exponent GKR proves that single combined equation mod `M = 2^128 - 1` and mod `2` using the committed quotient `k`, reducing all bit claims (both witness bits and integer-pad bits) to `F_{2^128}` bit-table claims that WHIR opens.
2. **Checking `k`'s parity and bit decomposition:** The quotient `k = sum_{j=0}^{r-1} k_j * 2^j` must be committed as `r` individual bits (not as a packed field element) so that `k in [0, 2^r - 1]` is enforced without a separate range proof, and so that `k mod 2 = k_0` and `g^{k * q} = prod_j (g^{2^j q})^{k_j}` enter directly into the mod-2 and mod-`M` terminal checks.
3. **BitZ prime rejection sampling and ZK:** In `crates/binary-jolt-verifier/src/bitz/prime/sampler.rs`, `q` is drawn deterministically from the public transcript by rejection sampling (`MAX_PRIME_CANDIDATES = 4096`). Because the transcript prefix before `q` is already public (or simulated via hiding commitments), the simulator runs the exact same public prime sampler with zero witness dependence and zero abort bias.

#### 4. Findings for P4
- **B4 (`blocker`: Missing `F_q`-to-WHIR opening path and unplannable one-column terminal):**
  - *Problem:* The plan leaves the `F_q` batched affine pad rows and the 4-round `F_q` residual zero-check landing claims with no verification path into Binary Jolt's `F_{2^128}` WHIR opening. In addition, the forced one-column terminal cannot be planned for `BitzVersion::DEFAULT` or for `BitzVersion::XBIGINT` at `log_N = 36`, and `levels == 1` has no post-`piop.inner` auxiliary commitment for `k`.
  - *Concrete fix:* (1) Specify in S5 that the 4-round `F_q` residual zero-check runs immediately after `piop.inner` (before `aux` commitment), and batch all `F_q` affine pad constraints, residual landing claims, and `<a, x> + p_u = u_hat (mod q)` with one `F_q` challenge `theta` into the single bit-linear equation proved by the BitZ exponent GKR. (2) Ensure `aux` (or a small committed quotient slice) exists even when `levels == 1`, committing `k` as `r` bits. (3) Resolve one-column feasibility in S5 either by raising `work_budget` / adding a level for `DEFAULT` and `XBIGINT`, or by allowing a multi-column terminal (`C = 2^{column_log}` columns) where the terminal checks `sum_c T_c = lift(u_combined) + k * q` using a single `(r + column_log)`-bit quotient `k` when `C * R * q < 2^128` (or `C` small `r`-bit quotients `k_c` plus carry bits).
- **S7 (`spec`):** Spec S5 must bound the total `F_q` integer-pad statistical distance `L_fq * 2^-128` (and `N * L_fq * 2^-128` across `N` continuation chunks), assert `q < 2^b` with `b = 128 - r_max`, price the extra `theta` batching site (`exact_q_grind(1, q)`), and price the 4-round `F_q` residual grinding sites.

---

### P5: Hidden Execution Shape (Neutral Records, Activity, `final_pc`, Advice Length)

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Shape Hiding):** For any two valid executions `(x, w_1)` and `(x, w_2)` of the same public statement `x` (program/key, public inputs/outputs, declared capacities `RecordEntries`, declared `log_T`, `log_ram`, and `max_untrusted_advice_size`), the public header, descriptor, commitment shapes, transcript schedule, and proof byte length are **identical** (zero statistical distance on shape metadata).
- **Soundness Theorem:** Replacing exact live counts with declared capacities and filling inactive slots with neutral valid records preserves exact equivalence to the RV64I execution relation: every active record corresponds injectively to an executed cycle's instruction or port call, no inactive record alters registers, RAM, or `Advice(r_3)` coverage, and no two records can cancel modulo 2 in characteristic 2.

#### 2. Source Proofs and Hypothesis Audit
- **Source:** None cited (draft 3 marks P5 "New"). Audited directly against Binary Jolt code:
  - `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs` and `crates/binary-jolt-verifier/src/statement/records.rs` (checked against code): Today's header transmits exact live counts per record family; draft 3 replaces them with capacities (`RecordEntries`).
  - `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs` lines 209–221 and `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs` lines 19–28 (checked against code): Checks `count_M + sum_c count_c + sum_P count_P == Advice(r_3)` in `F_{2^128}` (characteristic 2).
  - `crates/binary-jolt-verifier/src/claims/bytecode_read.rs` (checked against code) and [report 09](09-plan-eng-review.md) finding 8: Today `final_pc` is public and indexes the bytecode halt successor directly.
  - `crates/binary-jolt-verifier/src/advice/mod.rs` lines 85–119, 191–207 (checked against code): `AdviceRegion::metadata()` currently serializes exact `byte_length` and derives `log_words` from `byte_length`, leaking exact advice size (decision D6 replaces this with `capacity_bytes` / `max_untrusted_advice_size`).

#### 3. Gaps Binary Jolt Must Prove
1. **Characteristic-2 duplicate-call cancellation in `check_advice_coverage`:** In `F_{2^128}`, `1 + 1 = 0`. In clear Binary Jolt, each family has a live prefix `[0, n_F)` with strictly increasing cycle indices (or bounded live count) preventing two records from claiming the same cycle. When inactive slots hold neutral records gated by an `active` bit, a cheating prover could set `active not in {0, 1}`, or point two active records at the same non-`ADVICE` cycle (whose counts cancel `1 + 1 = 0` in `Advice(r_3)` while corrupting RAM/registers or smuggling extra precompile calls). Spec S4 MUST prove:
   - `active_i in {0, 1}` is enforced by booleanity (`active_i * (active_i + 1) = 0`),
   - inactive records (`active_i = 0`) contribute `0` to `count_F` and perform no RAM/register write, AND
   - active records retain strict cycle-index injectivity (e.g., either `active_i` is monotone `1...1 0...0` with strictly increasing cycles on the `1`-prefix, or every active record's cycle timestamp is strictly increasing via the existing monotone-timestamp check gated by `active`).
2. **Per-class operation hiding (D7):** Keeping per-class capacities public while hiding which opcode inside a class ran (e.g., `MUL` vs `DIV` within `M`, or `Keccak` variants) requires that neutral records satisfy the union of constraints for every opcode in the class without revealing an opcode-specific sub-table size.
3. **`final_pc` hiding (D5):** Hiding `final_pc` requires replacing the public bytecode lookup at `final_pc` with a private (padded) `final_pc` checked inside the bytecode-read / halt-exit relation against the set of valid halt PCs (or proving `exit = 1` at the final active cycle), without weakening the public statement's guarantee that the program halted cleanly.

#### 4. Findings for P5
- **S8 (`spec`):** Spec S4 must formally prove that neutral records enforce `active in {0, 1}`, contribute `0` to `count_F` and memory/register effects when `active = 0`, and preserve cycle-index injectivity across all active records so no two records can cancel modulo 2 in `check_advice_coverage` (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs` line 214).
- **S9 (`spec`):** Spec S4 must define the exact private-`final_pc` halt constraint (ensuring a prover cannot pass off an unhalted prefix as a completed execution) and update `AdviceRegion::metadata()` (`crates/binary-jolt-verifier/src/advice/mod.rs` line 191) to bind `capacity_bytes` instead of `byte_length`, zero-padding unused advice words under the capacity.

---

### P6: Fiat–Shamir with Grinding and the Combined Hiding Account

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Non-Interactive NIZK in the ROM / IPM `(psi, S)`):** Let `Pi_IOP` be the interactive protocol composed from P1–P5 with interactive statistical HVZK error `eps_IOP_zk` and fresh-commitment leaf min-entropy `>= kappa_leaf` bits per unopened leaf. Consider the non-interactive proof compiled via Binary Jolt's duplex sponge `psi` (128-byte rate, 72-byte capacity), Merkle oracle `S` (256-bit output), and PoW grinding of `g_j` bits at site `j`. Then there exists a simulator `Sim` in the programmable ideal-permutation + random-oracle model `(psi, S)` such that any distinguisher making at most `Q` total queries to `(psi, psi^-1, S)` distinguishes real proofs from simulated proofs with advantage at most:
  `eps_NIZK(Q) <= eps_IOP_zk + Q * 2^-kappa_leaf + Q * N_prog * 2^-H_min_state + O(Q^2 / 2^576)`
  where:
  - Domain-separated leaf hashes `S(tag || chunk || root_role || level || pos || salt || leaf)` ensure each `S`-query tests at most ONE leaf (avoiding a factor of the number of leaves).
  - `H_min_state` is the minimum min-entropy of the duplex state before each programmed squeeze (`>= 256` bits once B3 provides 256-bit leaf/root entropy).
  - The `Q^2 / 2^576` term bounds capacity collisions of the 72-byte (576-bit) Keccak sponge capacity.
- **Knowledge-Soundness Theorem:** Retains Binary Jolt's certified straight-line knowledge soundness bound `B(Q) = eta * Q + F_V + c * (Q + v)^2` (`docs/book/src/07-soundness.md` lines 84–98), with `eta <= 2^-128` after grinding and `c = c_r / 2^256 + 1 / 2^504`, yielding `kappa_avg >= 127.133` bits provided `r <= 3` Merkle roots share any 128-byte rate block (or re-certified at `kappa_avg approx 127.10` bits if `r = 4`).

#### 2. Source Proofs and Hypothesis Audit
- **Source:** Draft 3 cites open question 6 of the earlier ZK draft (no proof exists yet).
- **Checked paper references:**
  - ZOOK (checked against `2026/391`, §10 Theorem 10.2 and Appendix B): Proves only **interactive HVZK** in the IOP model; Appendix B treats only non-adaptive hiding of one Merkle root without Fiat–Shamir or grinding.
  - Diamond (checked against `2025/1015`, §4.1): Notes that BCS compilation of a hiding IOP into NIZK works in the standard (explicitly programmable) ROM provided the simulator programs only on high-min-entropy transcripts and leaf commitments hide unopened leaves against `Q` ROM queries. Does **not** treat sponge permutations `psi` or PoW grinding.
  - Binary Jolt `crates/binary-jolt-transcript/src/lane.rs` (lines 196–265, checked against code): The honest prover searches deterministically `nonce = 0, 1, 2, ...` for the **least** nonce whose squeezed 8-byte `check_word` has `g` zero bits (`PreparedPow::search`). After absorbing `nonce` and permuting once, bytes `0..8` form `check_word`, and subsequent challenge bytes are squeezed from bytes `8..128` (and further permutations), which are independent of `check_word` under an ideal permutation `psi`.

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **Grinding nonce distribution breaks naive ROM simulation:** Because the honest prover outputs the *least* passing nonce `k ~ Geom(2^-g)` (with `g` up to `20`), every `j in {0, ..., k - 1}` fails the PoW check. A simulator that simply outputs `nonce = 0` (or a uniform nonce while leaving `0..k-1` unprogrammed) is distinguished in `O(2^g)` queries (`<= 2^20` queries). Two clean fixes exist:
   - *Fix 1 (Randomized grinding start, recommended):* Have the honest ZK prover pick a **uniform random 64-bit starting nonce** `nonce_0 <- {0, 1}^64` and test `nonce_0, nonce_0 + 1, ...` (identical prover work, zero extra proof bytes, identical soundness because the verifier checks only the winning nonce). The winning nonce is then uniformly random in `{0, 1}^64` and independent of any prefix. As a result, the simulator picks one uniform `nonce <- {0, 1}^64` and programs **one** `psi`-output `(valid check_word || simulated challenge || uniform capacity)` in `O(1)` time.
   - *Fix 2 (Keep deterministic least-nonce search):* The simulator runs the honest search on `psi` in expected `2^g` time (still polynomial for `g <= 20`) until finding the least passing `nonce = k`, and programs only bytes `8..127` of `psi`'s output at `k` to equal the simulated challenge (leaving the real `check_word` bytes `0..7` untouched). This requires sampling the IOP transcript first and confirming `k` was not queried earlier (probability `<= Q * 2^-H_min_state`).
2. **Pre-squeeze min-entropy before the first challenge:** Before stage 1's first challenge, the transcript absorbs the public statement, `Bits.root`, `PadTable.root`, and their commit OOD answers. Each hiding root has 256 bits of output entropy conditioned on `>= 256` bits of leaf-salt/seed entropy, giving `H_min_state >= 256` bits (`Q * 2^-256 approx 2^-128.87`), **provided** leaf-hiding Blocker **B3** is resolved. With only 128 bits of root min-entropy, `Q * 2^-128 approx 0.55` would also break Fiat–Shamir programming at `Q = 2^127.133`.
3. **Shared Keccak-f assumption:** Binary Jolt's soundness book (`docs/book/src/07-soundness.md` lines 269–271) notes that the certified bound assumes independent `psi` and `S` (the shared-permutation transfer `Delta` is uncertified). The NIZK theorem should adopt the same `(psi, S)` model and state shared-Keccak-f independence as a matching assumption.

#### 4. Findings for P6
- **B5 (`blocker`: Unproved IOP-to-NIZK compilation with grinding in `(psi, S)`):**
  - *Problem:* No cited proof covers Fiat–Shamir compilation with PoW grinding, sponge capacity collisions, or adaptive ROM programming at `Q = 2^127.133`. Deterministic least-nonce search also makes naive `O(1)` challenge programming distinguishable.
  - *Concrete fix:* Write a dedicated BCS-with-grinding NIZK reduction in spec S1/S3 in the `(psi, S)` model. Adopt **randomized starting nonces** `nonce_0 <- {0, 1}^64` for ZK provers (or prove the `O(2^g)` least-nonce simulator that programs only bytes `8..127` at the winning nonce), enforce `H_min_state >= 256` bits before every programmed squeeze (requiring **B3**'s 256-bit leaf/root entropy), and verify that the deterministic BitZ prime sampler never aborts witness-dependently.

---

### P7: Tier 1 Private Flat Continuations

#### 1. Required Theorem
- **Zero-Knowledge Theorem (Multi-Chunk NIZK in `(psi, S)`):** For an execution split into `N` chunks (`N <= 2^20`, `N` public or padded to a declared chunk-count cap) with fixed public `log_T` and `log_ram` per chunk, there exists a simulator receiving only the public program/key, public inputs/outputs, chunk count `N`, and per-chunk capacities that simulates all `N` chunk proofs, all `N - 1` `SnapshotCertificate` proofs, and all hiding boundary commitments `(S_c, Seam_c)` (hiding intermediate PCs, register files, RAM contents, active cycle counts `t_c`, and RAM extents) with total distinguishing advantage `<= N * eps_single_stat + eps_multi_rom(Q)`.
- **Knowledge-Soundness Theorem:** Retains Binary Jolt's sealed flat-continuation bound (`docs/book/src/07-soundness.md` lines 234–262): `(eta + r * e_c)(t_psi + t_S) + C + delta_exec`, achieving `~127.133` bits at `N = 2^20` (avoiding the `2N - 1` union-bound loss), with extracted chunk states linked consistently across every cut `c -> c + 1` (monotone `is_pad`, matching PC, registers, and RAM snapshot `S_c`).

#### 2. Source Proofs and Hypothesis Audit
- **Source:** the continuation design in draft 3, [report 07](07-consult-end-state.md) §2, `docs/book/src/06-continuations.md`, `docs/book/src/07-soundness.md` (lines 230–268, checked against repository text), and ZOOK (checked against `2026/391`, §4 Definition 4.3 and §10 Theorem 10.2).
- *ZOOK Fresh-Input Hypothesis (Definition 4.3, p. 44):* **Violated directly.** The plan opens chunk `c`'s single committed `PadTable` `P_c` **three times** (once in chunk `c`, once in outgoing `SnapshotCertificate(c)`, and once in incoming `SnapshotCertificate(c - 1)`), proposing only `3 * Q_P + 1` seeds. Opening one ZOOK-committed table three times:
  1. Reuses `P_c`'s single level-0 sum-check mask `sigma_1` across three independent sum-checks, immediately leaking linear relations between the three masked evaluations;
  2. Exposes **three independent linear folds** of the exact same `2^{k_0}` rows of `P_c` (at `k_0 = 2`, three folds reveal 3 of 4 row linear combinations; even at `k_0 = 5`, ZOOK's simulator does not handle multi-fold correlation on one oracle);
  3. Reuses `P_c`'s commit-time OOD samples or exposes `3x` OOD answers on the same polynomial.
- *Certified root-count hypothesis (`docs/book/src/07-soundness.md` lines 89–91, 258–262):* The 127.133-bit certified bound requires `r <= 3` Merkle roots whose final bytes fall inside one 128-byte duplex rate block (`c_r = 3/2`). Adding `PadTable` and `Seam_c` roots pushes `r >= 4` (`c_4 = 1.6`, dropping the bound to `~127.10` bits) unless roots are explicitly padded across rate-block boundaries or re-certified.

#### 3. Gaps Not Covered by Source Proofs That Binary Jolt Needs
1. **Eliminating 3-opening `P_c` and proving a 2-opening lemma for `(S_c, Seam_c)`:**
   - Chunk `c`'s `PadTable` `P_c` never needs to be opened outside chunk `c`: each `SnapshotCertificate(c)` should commit its own fresh small pad table `P_{cert, c}`, reducing `P_c` to a **single** opening.
   - By contrast, the boundary commitments `S_c` (RAM snapshot) and `Seam_c` (33 words holding `pc_c || regs_c`) are inherently opened in **two** sessions (`c` and `c + 1`) in flat continuations (`docs/book/src/06-continuations.md`). ZOOK's single-opening theorem does not cover 2-opening commitments.
   - *Required 2-opening ZK WHIR construction:* Decouple the level-0 sum-check mask `U^{(s)}` from the commitment of `S_c` and `Seam_c` (each opening session `s in {1, 2}` commits its own fresh mask oracle `U^{(s)}`), double the level-0 seed budget (`s_0 >= 2 * (Q_0 + OOD + k_0_overflow) + 1`), require `k_0 >= 2` (leaving at least `2^{k_0} - 2 >= 2` unrevealed row linear combinations per leaf across 2 folds) plus 32-byte salts, and prove a 2-opening ZK WHIR lemma in spec S6. (Alternatively, `Seam_c` can be handed off as a salted Keccak hash `H(salt_256 || pc_c || regs_c)` checked inside each chunk by Binary Jolt's existing Keccak GKR precompile, leaving only `S_c` needing the 2-opening lemma.)
2. **Monotone `is_pad` / `cut_edge` column soundness:** Hiding the active cycle count `t_c` inside a fixed-`log_T` chunk requires proving that `is_pad` is boolean and monotone (`0...0 1...1`), and that the boundary state `(pc_c, regs_c)` is extracted from the exact `cut_edge` row (`is_pad(t) = 0, is_pad(t + 1) = 1`, or the last row if `is_pad = 0` everywhere) without allowing a prover to skip instructions or forge a halt.

#### 4. Findings for P7
- **B6 (`blocker`: Opening `P_c` three times violates ZOOK's fresh-input hypothesis and pushes `r > 3`):**
  - *Problem:* Reusing one committed `PadTable` `P_c` across three openings reuses its level-0 sum-check mask and commit OOD samples and exposes three correlated folds of its rows, breaking ZOOK Definition 4.3 / Theorem 10.2. In addition, `S_c` and `Seam_c` are opened twice across adjacent chunks without a 2-opening ZK lemma, and extra roots push `r` above the certified `r <= 3` boundary in `docs/book/src/07-soundness.md`.
  - *Concrete fix:* (1) Never open `P_c` more than once: each `SnapshotCertificate` commits its own fresh small pad table `P_{cert, c}`. (2) For the 2-opening boundary commitments (`S_c` and `Seam_c`), decouple the per-opening sum-check mask `U^{(s)}` from the commitment, double the level-0 seed budget (`>= 2 * (Q_0 + OOD + k_0) + 1`), require `k_0 >= 2` and 32-byte salts, and prove an explicit 2-opening ZK WHIR lemma in spec S6 (optionally replacing `Seam_c` with a salted Keccak hash checked via Keccak GKR). (3) Pad Merkle root absorptions across 128-byte duplex rate blocks so `r <= 3` holds, or re-certify the soundness certificate at the new `r`.
- **S10 (`spec`):** Spec S6 must specify and prove soundness of the monotone `is_pad` / `cut_edge` transition constraint, fixed-`N_ram` hiding of `S_c`, and the sealed multi-chunk hiding composition bound across `N <= 2^20` chunks.

---

### P8 (Brief): ZK Recursion Root

- **Required Theorem:** A ZK proof of the root `Node` program (verifying non-ZK child proofs as private witness inputs inside the RV64I guest) is NIZK for the outer execution statement `(program_key, public_io, chunk_count_cap)` if and only if no child witness data leaks into the root's public statement, `IntervalReceipt`, or `GroupContext`.
- **Verified Code Leaks (`crates/binary-jolt-verifier/src/join/group/receipt.rs`, `crates/binary-jolt-verifier/src/join/union/output.rs`, `crates/binary-jolt-recursion/src/recursion_root.rs`, checked against code):**
  1. `RootVerification` (`crates/binary-jolt-recursion/src/recursion_root.rs` lines 59–65, 227–250) passes `chunk_context`, `chunk_request`, `genesis_log_T`, `genesis_log_ram`, and `chunk_count` as public inputs into `GroupContext`.
  2. `IntervalReceipt` (`crates/binary-jolt-verifier/src/join/group/receipt.rs` lines 29–45) exposes `start`, `end` (`chunk_count`), and `Port::Completion { final_pc }` in the public `NODE_OUTPUT_BYTES` frame (`crates/binary-jolt-verifier/src/join/union/output.rs` lines 15–25).
  3. `AdviceIdentity` (embedded in `chunk_context` via `CheckedAdvisedExecution`) exposes the advice commitment and exact `AdviceRegion::byte_length` (`crates/binary-jolt-verifier/src/advice/mod.rs` lines 191–207).
  4. Non-ZK child proofs remain hidden only if the root `Node` runs the full ZK prover (P1–P6) and hides all four public fields above (making `chunk_count` a padded upper bound or private inside the root, hiding `final_pc` per D5, hiding `genesis_log_ram` under a cap, and hiding `AdviceIdentity` when advice is private).
- **Soundness Caveat (`N2`, `note`):** As `docs/book/src/07-soundness.md` (lines 273–275) states, recursive aggregation relies on an unproved recursive Fiat–Shamir instantiation assumption and loses a factor of `2N - 1` (up to 21 bits at `N = 2^20`). Making the root ZK does not fix recursive soundness; Tier 2 remains experimental.

---

### P9 (Brief): Unsalted Merkle Leaves via `F_{2^128}` Affine-Combiner Appendix B

- **Required Theorem:** Prove that removing per-leaf salts while keeping domain-separated hashes `S(tag || chunk || root_role || level || pos || leaf)` still achieves hiding error `<= Q * 2^-kappa` with `kappa >= 256` (`Q * 2^-256 approx 2^-128.87`) at every private WHIR level under Binary Jolt's affine combiner, overflow coefficients, OOD samples, and adaptive Fiat–Shamir queries.
- **Why ZOOK Appendix B Does Not Apply Today (`N3`, `note`):** Checked against ZOOK (`2026/391`, Appendix B, Lemmas B.1–B.2, pp. 95–96). ZOOK bounds guessing an unopened leaf `f(x)` of `K = 2^{k_i}` field elements given one scalar-folded linear combination by `Q * |F|^{-(K - 1)}` (`K = 4` for `k_i = 2` gives `384` bits). That bound assumes (i) plain scalar folding (one linear combination per leaf, no `b * beta(x)` affine term), (ii) no leaked overflow coefficients `h` reducing codeword entropy, (iii) no unpadded commit-time OOD samples, (iv) `t_i + 1` seeds (at least one seed degree of freedom beyond opened queries), and (v) non-adaptive single-root hiding without Fiat–Shamir. Retiring salts later requires proving a new conditional min-entropy theorem covering all five conditions simultaneously (and still fails if any private level uses `k_i < 2`).

---

## Part 2: Cross-Layer Composition Analysis

### 2.1 Observation Budget of Every Committed Table

Every committed private table has a finite masking capacity (its level-0 seeds, per-level folding masks, OOD zero-evaders, and leaf salts). If the sum of observations across all stages and opening levels reaches or exceeds that budget, witness information leaks.

The table below accounts for every observation of every committed table in a single-chunk proof (using concrete `r1-s2` `t = 24` trace counts from `scripts/binary_jolt_johnson_schedules.json`, where `Q_0 = 217, Q_1 = 57, Q_2 = 39, Q_3 = 30`, and `OOD_SAMPLES = 2` per level).

| Committed Table | Public or Private | Stage / Bridge Observations | Commit OOD (`f_0`) | Level-`i` Leaf Queries (`Q_i`) | Level-`i` Fold Messages + Overflow | Joint Opening / Extra Observations | Required Masking Budget (per table) |
|---|---|---|---|---|---|---|---|
| **`Bits`** (packed trace, `mu = t + 1`, e.g. `t = 24`) | Private | 1 linear claim via P3 bridge (`Y_hat = Y + p_Y`, 0 clear leak once `p_Y` masks `Y`) | **2** on `f_0` (**currently unmasked: B2**) | `Q_0 = 217`, `Q_1 = 57`, `Q_2 = 39`, `Q_3 = 30` | `1 + 4 k_i` round elems + `k_i` overflow (`k_0=5`: 21 + 5 = 26 elems; **currently unmasked `e_0, e_1`: B1**) | Join entrance `cnt = 36..55` common queries (replaces tail level) | Level-0 seeds `s_0 >= Q_0 + 2 (OOD) + k_0 (overflow) + 1 (leaf entropy) = 225`; fresh affine-aware fold mask of `>= 1 + 4 k_i` per level; 32 B salts (or 16 B + `+1` seed + `k_i >= 1`). |
| **`PadTable`** (`mu = 12..13`, 4,096–8,192 cells) | Private | `L_msg` pads (`~3,200`), residual cells (`~200`), bridge `(t_1..t_{127}, r, b)` (`129`), `p_Y` (`1`). **Opened ONCE linearly** via batched affine + residual landing + bridge eq. (8)–(9) | **2** on `f_0` (**currently unmasked: B2**) | `Q_0 = 27..36` (joined) or `30..49` (standalone) | Same affine-folding issue (**B1**) | `h_root` joint batching (adds 1 random linear combination of `Bits` + `PadTable` + ...) | Level-0 seeds `s_0 >= Q_0 + 2 + k_0 + 1` (~`44`); fresh fold mask per level; 32 B salts (or 16 B + `+1` seed + `k_i >= 1`). **Must be opened at most once (B6).** |
| **`Static`** (committed bytecode/tables) | **Public** (program key) | None private | Public | `Q_0 = 36` | Public | Joined into `h_root` with private tables | **0 hiding masks needed on `Static` itself.** Because `h_root` mixes `Static` with private tables, `h_root` MUST be hidden as a private oracle. |
| **`BitzAux`** (intermediate GKR layers + quotient `k`) | Private | Exponent GKR linear claims (all padded by `PadTable`) | **2** on `f_0` (**B2**) | `Q_0 = 30..50` (aux sets `r5`–`r8`) | Same affine-folding issue (**B1**) | Joined into `h_root` or opened separately | Same formula: `s_0 >= Q_0 + 2 + k_0 + 1`, affine-aware fold mask, 32 B salts (or 16 B + `+1` seed + `k_i >= 1`). |
| **`Advice`** (untrusted genesis RAM) | Private | 1 linear reduction claim (padded by `PadTable`) | **2** on `f_0` (**B2**) | `r3` rate-1/8 schedule (`crates/binary-jolt-verifier/src/advice/mod.rs` line 37) | Same affine-folding issue (**B1**) | Terminal opening or joined into `h_root` | Same formula; **must also remove `Queries::All` on small `log_words`** (`MIN_LOG_WORDS = 5`). |
| **`S_c` and `Seam_c`** (Tier 1 continuation cut) | Private | Opened in **2** sessions (chunk `c` and chunk `c + 1` via `SnapshotCertificate`) | **2** per opening (**4 total** if separate, or 2 shared) | `Q_0^{(c)} + Q_0^{(c+1)} = 2 Q_0` | **2 independent folds** of level-0 rows (**B6**) | Two separate openings of same commitment | **Decoupled fresh sum-check mask `U^{(s)}` per session**, `s_0 >= 2 (Q_0 + OOD + k_0) + 1`, `k_0 >= 2`, 32 B salts, and an explicit 2-opening ZK lemma. |

**Key composition takeaway on the joint opening (`h_root`):**
When the verifier combines `m` committed tables `f_1, ..., f_m` into one joined polynomial `h_root` using random batching weights `gamma_1, ..., gamma_m` (or selector bits `X_{sel}`), `h_root` is evaluated only at `h_root`'s own queries and sum-check rounds. As long as `h_root` is freshly committed with its own fresh hiding seeds, OOD zero-evaders, fold masks, and leaf salts, and each input table `f_j` accounts for its entrance queries (`cnt`) inside its own seed budget `s_0`, the joint opening leaks nothing beyond the single batched linear claim `sum_j gamma_j <f_j, w_j> = y_pub`.

### 2.2 Pad and Mask-Cell Reuse and Differencing Audit

Every cell of `PadTable` and every integer pad bit must satisfy strict non-reuse rules so an adversary cannot difference two messages to cancel a pad:

1. **Stage messages plus batched affine rows (Safe, conditional on uniqueness):** Each sent element `m_hat_i = m_i + p_i` uses a distinct pad cell `p_i`. When `p_i` reappears inside an affine row `sum_j a_j (m_hat_j + p_j) = c`, the verifier combines all affine rows into one linear check on `PadTable` whose public right-hand side is `0` (after moving `m_hat_j` and `c` to the RHS). Because `sum_j a_j m_j = c` holds identically on every valid witness, checking `sum_j a_j p_j = sum_j a_j m_hat_j + c` reveals only that the affine relations hold, with zero additional leakage on `m_j` (checked against `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §13.2).
2. **Stage messages plus residual `ProductRow`s (Safe, conditional on hiding residual):** Each `ProductRow` `L * R = O` is affine in the pads `p_i` (with coefficients known from `m_hat_i` and challenges). Evaluating `A(alpha), B(alpha), C(alpha)` at the residual endpoint `alpha` would leak linear combinations of `p_i` (and hence of `m_i`) unless the residual zero-check hides its round polynomials and hides `A(alpha), B(alpha), C(alpha)` (via ZOOK covers with `alpha_j not in {0, 1}` and endpoint pad `pi_C`, or MORPS's two-step mask-column check). Under either hiding form, the residual zero-check reveals nothing beyond the truth of `L * R = O`.
3. **Bridge pads `(t_1..t_{127}, r, b)` and `p_Y` (Safe, conditional on single use):** In ePrint `2026/2770` (checked against §4 Theorem 4.3), `(U_0, ..., U_{127})` uniquely determines `(t_1, ..., t_{127})` via `Phi^{-1}`, which makes the independent mask `r` mandatory to blind `A = r + sum delta_k t_k`. Consequently, `(t_1..t_{127}, r, b)` must NEVER be reused across two bridge claims (if `Bits`, `Advice`, and `BitzAux` each need a bit-packing bridge, each needs its own fresh 129-cell block).
4. **BitZ integer pads `p_i in [0, 2^{b+128})` (Safe, conditional on single use):** Every `F_q` message in `piop.outer`, the 4-round `F_q` residual, and `piop.inner` must take a distinct `(b + 128)`-bit integer pad; reusing any integer pad across two `F_q` messages lets an observer subtract them modulo `q` to recover `v_1 - v_2 (mod q)`.
5. **Unsafe reuse found in the plan (B6):** Opening `P_c` three times in Tier 1 continuations reuses `P_c`'s level-0 sum-check mask `sigma_1`, commit OOD samples, and folded rows across three openings, allowing linear differencing of the masked evaluations. Fixing B6 eliminates this reuse.

### 2.3 Recorded Rows vs Clear Verifier Checks (Faithfulness)

A subtle soundness and ZK failure mode is **check drift**: the ZK verifier records a set of affine and product rows that omits, alters, or reorders a check performed by the clear verifier. If an omitted check fails, the ZK verifier accepts a false proof (soundness break); if an extra check does not hold on honest traces, completeness breaks.

- **Why drift can happen in Binary Jolt:** Binary Jolt has ~30 stage checks, custom BitZ/Keccak/port links, and send sites that today write outside any unified recorder ([report 09](09-plan-eng-review.md) finding 4 lists hosted prefix exits, port addresses, advice columns, Keccak links, BitZ messages, and shared ticks). Maintaining two separate verifier implementations (clear vs symbolic) will almost certainly drift.
- **What forces equality:**
  1. **Parametricity via a single generic `ClaimDomain` trait** (as in `a16z/jolt at 853ab6046, crates/jolt-transcript/src/claim_domain.rs`): Every stage verifier function is written **once**, generic over `D: ClaimDomain<F128>`. Instantiating `D = ClearDomain` runs today's clear verifier; instantiating `D = RecordDomain` runs the exact same control flow and arithmetic, emitting an `AffineRow` on every `assert_eq` and an auxiliary slot plus `ProductRow` on every `mul` of two symbolic values. By Rust parametricity (with no `TypeId` or downcasting escape hatches), the recorded row system is algebraically identical to the clear check equations.
  2. **Unified send/transcript event contract:** Every prover-to-verifier field element must enter the verifier through one typed `read_field` method on the `ClaimDomain`-coupled transcript adapter (adding the next deterministic pad slot in `RecordDomain`, passing raw bytes in `ClearDomain`), making it a compile error to inspect a clear witness value or bypass padding.
  3. **Concrete check for remaining non-generic glue:** For `F_q` BitZ checks (which operate in `F_q`, not `F_{2^128}`), define an analogous `FqClaimDomain` trait so `piop.outer` and `piop.inner` gain the same single-source guarantee. Differential testing (`ClearDomain` on decoded clear values vs `RecordDomain` residual checks on valid and tampered proofs) provides regression verification on top of parametricity, not a substitute for it.

### 2.4 Combining Hiding Errors Next to Certified Soundness Error

Binary Jolt's certified soundness target is `kappa_avg >= 127.133` bits (`docs/book/src/07-soundness.md` lines 41–44, 97–100): every `Q`-query adversary (`Q <= 2^127.133`) breaks knowledge soundness with probability at most `B(Q) = eta * Q + F_V + c * (Q + v)^2 <= Q / 2^127.133`.

How do the hiding errors across all layers add up against this same `Q`-query adversary (after fixing Blockers B1–B6)?

| Layer | Hiding Error Term (per single chunk) | Query Dependence | Value at `Q = 2^127.133` |
|---|---|---|---|
| **P1 (Pads + Residual)** | `0` (ZOOK covers excluding `{0,1}`, or MORPS two-step residual); or `4 / 2^128` (ZOOK covers without exclusion) | Independent of `Q` | `0` (or `2^-126`) |
| **P2 (WHIR OOD / zero-evader rank)** | `0` if `z_1, z_2` sampled distinct in `F \ L_i`; otherwise `<= sum_i (2 * \|L_i\| + 1) / 2^128` (`< 2^-100`) | Independent of `Q` | `0` (with `F \ L_i`), else `< 2^-100` |
| **P2 / P6 (Leaf hashing, with B3 fixed)** | `Q * 2^-256` (32 B salts, OR 16 B tagged salts + `t_i + 1` seeds + `k_i >= 1`) | Linear in `Q` | `approx 2^-128.87` |
| *(For comparison: B3 UNFIXED, 16 B salt alone)* | `Q * 2^-128` | Linear in `Q` | **`approx 0.55` (BROKEN)** |
| **P3 (Bit-packing bridge)** | `0` (ePrint `2026/2770` with `alpha_k * p_Y`, Theorem 4.3) | Independent of `Q` | `0` |
| **P4 (BitZ `F_q` integer pads)** | `<= L_fq * 2^-128` (`L_fq approx 160` per chunk) | Independent of `Q` | `approx 2^-120.7` |
| **P5 (Hidden shape)** | `0` (identical public metadata and wire length) | Independent of `Q` | `0` |
| **P6 (ROM programming + duplex capacity)** | `Q * N_prog * 2^-256 + O(Q^2 / 2^576)` (with 256-bit root entropy, `N_prog <= 2^8` sites) | Linear + quadratic in `Q` | `approx 2^-120.9` |
| **Total single-chunk hiding error `eps_single(Q)`** | Sum of above (by hybrid argument) | Bounded for all `Q <= 2^127.133` | **`< 2^-120`** (with `z in F \ L_i`) or `< 2^-100` (without) |
| **Tier 1 continuations (`N = 2^20` chunks, B6 fixed)** | `N * eps_stat + Q * (2^-256 + N_prog_total * 2^-256)` | Statistical terms scale by `N`; ROM guessing does NOT multiply by `N` if leaf/root hashes carry chunk index `c` | Statistical: `2^-100.7` (with `z in F \ L_i`, from BitZ); ROM: `2^127.133 * 2^28 * 2^-256 approx 2^-100.9`. |

**Two quantitative observations for the owner:**
1. **Sample OOD points strictly outside the evaluation domain `L_i` (`z_1, z_2 in F \ L_i`, distinct):** Doing so drops the OOD-collision hiding error from `2 * |L_0| / 2^128 approx 2^-102` to `0` (perfect), leaving BitZ's `L_fq * 2^-128 approx 2^-120.7` (`2^-100.7` across `2^20` chunks) as the largest statistical term.
2. **Domain-separate every leaf hash and transcript session by `(chunk_index, root_role, level, pos)`:** Because each `S`-query can then target at most one chunk and one leaf, the ROM leaf-guessing term stays `Q * 2^-256 approx 2^-128.87` even across `N = 2^20` chunks (instead of multiplying by `N * |L_i|`).

---

## Part 3: Verification of Report 07 Claims

1. **Claim 1:** *"Covers cannot be assigned in the BitZ exponent GKR layers with 0, 2 or 3 variables and four multiplied children, in `piop.outer` with 0 or 1 rounds, and in the cross-stage Xbigint record check."*
   - **Verdict: refuted** (confirmed for 0-variable layers and the cross-stage Xbigint check; **refuted** as a mathematical impossibility for 1-, 2-, or 3-variable layers).
   - **Evidence:**
     - *Confirmed parts:* In `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs` (lines 25–26, 42–57, 72–77) and `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs` (lines 129–131, 498), arity is `ARITY = 4` and `parent_vars = column_log + slot_log + 2 * index`, which equals `0` on layer 0 whenever `column_log = 0, slot_log = 0` (`levels == 1`), and `2` or `3` in small multi-level geometries. In `crates/binary-jolt-verifier/src/bitz/piop/verify.rs` (lines 203–233), `layout.zerocheck_rounds()` can be `None` (0 rounds when `log_slots == 0`) or `1` round. With **0 variables**, no cover variable exists at all. In `crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs` (lines 112–166, `bigint_claims_with`), `digits` sent in the record-reduction stage are multiplied as `factor = beta * digit` directly into the weights of a `TensorClaim` opened in a later stage, where single-stage covers cannot mask a cross-stage product.
     - *Refuted part:* Checked against ZOOK (`2026/391`, §12 Construction 12.3, pp. 82–87). ZOOK assigns covers to **all three** R1CS factors `F_A, F_B, F_C` on the **same single variable** `X_{log l + 1}` (incurring higher round degree `d = 6`). Distinct variables per factor are only an artifact of the earlier Binary Jolt spec's Invariant 3 to cap degree growth at `+1`. Thus 1-, 2-, or 3-variable layers can mathematically take covers on a shared variable (at round degree up to `2 * 4 + 1 = 9`), even though doing so violates the earlier spec's degree rule and inflates round work.

2. **Claim 2:** *"ZOOK's ZK WHIR needs an evaluation domain that excludes zero (a coset shift) for the seed placement the plan uses."*
   - **Verdict: refuted** (inaccurate on ZOOK and dangerously understated for Binary Jolt's LCH seed placement).
   - **Evidence:**
     - Checked against ZOOK (`2026/391`, §3.3 Lemma 3.29, p. 39, and §11, p. 80): ZOOK places seeds at **low** degrees (`ev(r, X) + X^{t+2} ev(w, X)`), whose Vandermonde evaluation matrix is nonsingular for any `t` distinct domain points **even when `0 in L`**. ZOOK itself does not require excluding `0`.
     - Checked against `crates/binary-jolt-verifier/src/whir/code.rs` (lines 26–56, 113–128), Diamond (checked against `2025/1015`, Construction 4.1 and Lemma 4.4), and MORPS (`idealgroup/MORPS at d0f48a960, docs/zk-lincheck.md` §4.3, checked against text): For the **high-end** seed placement Binary Jolt plans in the LCH novel basis (`sum_{t<K} m_t X_t + W_hat_c(x) r(x)`), the subspace vanishing polynomial `W_hat_c(x)` vanishes on the **entire `2^c`-point subspace `S_c`**, not merely at `x = 0`. A coset shift that excludes `0` (such as shifting by `eta in S_c \ {0}`) leaves all `2^c` points of `S_c` unmasked. Binary Jolt must use a disjoint coset `S_d + eta` with `eta not in S_{d_0}` (see Blocker **B2**).

3. **Claim 3:** *"Leaf hashes in the current commitment carry no position or level tag, and unsalted hiding leaves are not justified at the certified query bound without ZOOK's Appendix B argument, requiring salted leaves in version 1."*
   - **Verdict: confirmed** (and strengthened: 16-byte salts alone are still insufficient at `Q = 2^127.133` without an extra seed coordinate and `k_i >= 1`).
   - **Evidence:**
     - Checked against `crates/binary-jolt-verifier/src/whir/merkle.rs` (lines 181–211, 591–614): `hash_lanes` explicitly documents "with no prefix, key, or personalization," and `verify_multiproof_in` hashes raw leaf lanes with no position, level, or root tag.
     - Checked against ZOOK (`2026/391`, Appendix B, Lemmas B.1–B.2, pp. 95–96): Appendix B assumes position-tagged hashes `H(x, f(x))`, plain scalar folding, no overflow, and gives error `Q * |F|^{-(2^{k_i} - 1)}`. At `Q = 2^127.133`, `k_i = 1` fails (`Q * 2^-128 approx 0.55`), and affine folding plus overflow invalidate Appendix B off the shelf. Hence salted, domain-separated leaves are needed in v1, **with either 32-byte salts or 16-byte salts paired with `(t_i + 1)` seeds and `k_i >= 1`** (Blocker **B3**).

4. **Claim 4:** *"Every private level needs at least two folded variables, and no level may open every leaf."*
   - **Verdict: refuted** (the second half is confirmed; the first half is **false** as a requirement when leaves are salted).
   - **Evidence:**
     - *No level may open every leaf (`Queries::All`):* **Confirmed.** Opening all `2^d` positions reveals the entire codeword and message (violating ZOOK Lemma 3.29's `|S| <= t < l`, checked against `2026/391`, §3.3). In `scripts/binary_jolt_johnson_schedules.json`, `all = True` currently appears up to `mu = 12` in `r1-s2`/`r1-s1` and snapshots, `mu = 10` in `r2-s1`, and `mu = 7..8` in `r3`–`r8`; all such levels must be eliminated in ZK schedules.
     - *At least two folded variables (`k_i >= 2`) on every private level:* **Refuted for salted leaves.** The `k_i >= 2` floor (`2^{k_i} - 1 >= 3`, giving 384 bits of leaf min-entropy) is required **only** for **unsalted** leaves under ZOOK Appendix B (checked against `2026/391`, Appendix B, Lemmas B.1–B.2). With 32-byte salts, even `k_i = 0` achieves 256 bits of leaf min-entropy (`Q * 2^-256 approx 2^-128.87`); with 16-byte salts and `t_i + 1` seeds, `k_i >= 1` (`128 + 128 = 256` bits) already suffices (except for 2-opening continuation commitments `S_c`/`Seam_c`, which benefit from `k_0 >= 2`). Note that `r1-s2` schedules already choose `k_i in {4, 5}` for all `mu >= 13`.

5. **Claim 5:** *"The mask table can be joined into the trace opening by the existing join at about 3 to 6 KiB."*
   - **Verdict: refuted** (on code capability, schedule selection, and byte arithmetic).
   - **Evidence:**
     - *Code capability:* `crates/binary-jolt-verifier/src/whir/verify/join.rs` is hardcoded to **two** sources (`[(Source, Entry, OpeningElement); 2]` with one selector bit) and an unmasked join root `h_root`. It cannot join `PadTable` alongside `Bits` + `Static` (or `BitzAux`, `Advice`) without an `N`-way hiding generalization.
     - *Schedule selection:* Inspecting `crates/binary-jolt-verifier/src/whir/committed_johnson.rs` for `r1-s2` (parameter set 5) across `t in {20, 22, 24, 26, 28}` and `b_s in {11, 12, 13, 14}` (`mu in {12..15}`, matching `2^12` to `2^13` cells): **every single entry selects `CommittedChoice::TwoRecursions(Some(join))` (tag 1), never `CommittedChoice::Join` (tag 2)**, because two separate openings beat the forced join.
     - *Exact byte arithmetic from `scripts/binary_jolt_johnson_schedules.json`:*
       - Standalone `static b_s = 12` (`mu = 13`, 8,192 cells, `k = 5, d = 11, Q = 36`): **27.89 KiB** (standalone auxiliary `r8-s1, mu = 13`: **29.25 KiB**).
       - Forced join entrance using `static b_s = 12` (`k = 5`, 512 B/leaf, `d = 11, Q = 36`): `36 * 512 = 18,432` B leaves + `~179.5 * 32 = 5,744` B Merkle multiproof hashes = **23.61 KiB** unsalted (**24.17 KiB** with 16 B salts, **24.73 KiB** with 32 B salts), before counting the join root or extra trace queries.
       - Even at the **theoretical Johnson Pareto minimum** for a brand-new `PadTable` join entrance (`mu = 12` or `13`, `g = 20`, optimistic `sqrt(rho)^Q <= 2^-108`, sweeping rates `2^-1..2^-8` and `k = 2..5`): the minimum occurs at rate `2^-8, k = 2, Q = 27`, costing `1,728` B leaves + `10,698..11,562` B auth hashes = **12.13 to 12.98 KiB** unsalted (**12.56 to 13.40 KiB** with 16 B salts; **12.98 to 13.82 KiB** with 32 B salts).
       - A separate Merkle-committed `2^12`–`2^13` mask table cannot be opened at 3 to 6 KiB at 128-bit security.

6. **Claim 6:** *"The residual zero-check can skip MORPS's second sum-check because the WHIR opening accepts a general linear weight on a table of `2^12` to `2^13` cells."*
   - **Verdict: confirmed** (in the WHIR core engine, needing only a thin public API wrapper).
   - **Evidence:** Checked against `crates/binary-jolt-verifier/src/whir/verify/body.rs` (lines 167–174, 228–244) and `crates/binary-jolt-verifier/src/whir/verify/join.rs` (lines 497–546). `OpeningBody::run` takes an arbitrary closure `bridge: impl FnOnce(&[OpeningElement]) -> Result<OpeningElement, WhirError>` that evaluates the linear weight's multilinear extension `w_tilde(q)` at WHIR's final folding point `q`. On a table of `2^12` to `2^13` cells, building the dense weight vector from the recorded rows (`O(nnz)`) and evaluating `w_tilde(q)` via `fold_tree` takes `2^12 - 1` to `2^13 - 1` field multiplications (`< 0.1` ms on CPU). Existing public `WhirBits` wrappers expose only `BitsOpening` (`BridgeWeight`), which requires adding one companion general-weight entry point (plan M2-4). (Note: inside a Tier 2 RV64I recursion guest, `8,192` field multiplications is noticeable but still modest compared to Merkle hashing.)

7. **Claim 7:** *"A batch scale that is a power of two is zero in characteristic 2, preventing use of jolt's batch padding as written."*
   - **Verdict: confirmed** (for Whiteout's `JoltResidual::push_batch`, while noting that upstream `jolt-sumcheck::BatchPrelude` itself is already characteristic-2-safe).
   - **Evidence:** Checked directly against both upstream repositories:
     - In `a16z/jolt at 58ef3054b, crates/jolt-verifier/src/stages/zk/akita_zk/residual.rs` (lines 161–163), `JoltResidual::push_batch` hardcodes `member.input.scale(coefficient * F::pow2(padding))` and ignores `member_output_scale`. In `a16z/jolt at 58ef3054b, crates/jolt-algebra/src/algebra.rs` (lines 115–129), `pow2` computes `(Self::one() + Self::one())^padding`, which equals `0` in `F_{2^128}` for every `padding >= 1`, silently zeroing out every shorter batch member.
     - Conversely, in `a16z/jolt at 853ab6046, crates/jolt-sumcheck/src/batch.rs` (lines 41–60, 103–120, 187–195), `BatchPrelude` already avoids powers of two in characteristic 2 via `PaddingRule::ZeroExtension` (input scale `1`, output scale `prod_{j not in W} (1 - r_j)`). Binary Jolt's residual lowering simply needs to emit `BatchPrelude`'s `ZeroExtension` scaling instead of Whiteout's `pow2`.

---

## Part 4: Decisions for the Owner (Ranked by Consequence)

Each decision below is self-contained and ranked from highest to lowest cryptographic and architectural consequence. Every other decision is resolved in the Appendix.

---

### Decision 1: WHIR Affine Folding, LCH Domain Shift, and Commit-Time OOD Samples

**Background.** Binary Jolt's polynomial commitment is WHIR over `F_{2^128}` using the LCH additive NTT (in the novel polynomial basis `{X_t}`) and Johnson-regime list decoding. At every Johnson folding level, Binary Jolt uses an **affine combiner** `m' = (1 + a) m_e + a m_o + b * N(m_o)` (where `N` is a shift-and-project linear map) rather than plain scalar folding `(1 + a) m_e + a m_o`. Each round therefore sends **four** field elements `[u_0, u_2, e_0, e_1]` (`1 + 4 k_i` elements per level) plus `k_i` clear **overflow coefficients** `h`. In addition, the verifier draws **two commit-time out-of-domain (OOD) samples** immediately on the initial codeword `f_0` before any folding begins.

The plan cites ZOOK (checked against `2026/391`, §§6 and 11, Constructions 6.4 and 11.1) to hide WHIR. However, ZOOK assumes (a) plain scalar folding with only two round elements `(u_0, u_2)` masked by `p = 2` spare coordinates per row (Lemma 6.2), (b) no overflow coefficients, (c) low-degree seeds rather than high-end LCH seeds (where the vanishing polynomial `W_hat_c(x)` vanishes on the entire `2^c`-point subspace `S_c`, not just at `0`), and (d) no OOD samples on `f_0`. As a result, ZOOK's construction leaks `(e_0, e_1)` at every Johnson level, leaks `f_0`'s two commit OOD answers, and leaves `2^c` domain points unmasked unless the domain is shifted to a disjoint coset `S_d + eta` with `eta not in S_{d_0}` (Blockers **B1** and **B2**).

**Question to decide.** Should Binary Jolt keep the affine combiner on private WHIR levels with a decoupled per-level round mask (or expanded codeword mask), or switch private WHIR levels to plain scalar folding so ZOOK's Lemma 6.2 applies directly?

**Options.**

1. **Option A: Keep the affine combiner on `f_i` with a decoupled per-level round mask, aligned high-end LCH seeds on disjoint coset `S_d + eta` (`eta not in S_{d_0}`), and padded `f_0` OOD samples.**
   - *Security margin and proof burden:* Preserves Binary Jolt's certified Johnson MCA soundness analysis while bypassing the `b * beta(x)` breakdown of ZOOK Lemma 6.2 completely, because sum-check round masks for `[u_0, u_2, e_0, e_1]` sit in a small separate per-level mask polynomial rather than inside `f_i`'s folded codeword. Requires proving a concise lemma showing that `(u_0, u_2, e_0, e_1)` are uniformly masked by the separate per-level mask polynomial, that `h` depends only on `k_i` aligned high-end seed degrees of freedom, that `W_hat_c(x) != 0` on `S_d + eta`, and that `f_0`'s two commit OOD answers are masked (via ZOOK Lemma 9.4 zero-evader pads or two extra seeds with `z_1, z_2 in F \ L_0`).
   - *Proof bytes:* Adds ~`25` field elements per level for the per-level round masks (`< 2 KiB` total across 4 levels) plus seed-rate overhead (`+0` to `+3 KiB`). Retains `r1-s2`'s query counts.
   - *Prover and verifier time:* Keeps current affine-combiner NTT and query counts; adds `eta` coset XOR in `crates/binary-jolt-verifier/src/whir/code.rs` and `crates/binary-jolt-verifier/src/whir/fold.rs` (`< 1%` overhead).
   - *Engineering:* Medium: updates `crates/binary-jolt-verifier/src/whir/code.rs`, `crates/binary-jolt-verifier/src/whir/fold.rs`, `crates/binary-jolt-verifier/src/whir/projection.rs`, `OverflowScratch` (for the padded basis), and `QueryWeights`, and adds the small per-level mask polynomial.
   - *Lock-in:* Retains Binary Jolt's highest-density Johnson parameter sets (`r1-s2`).

2. **Option B: Keep the affine combiner and expand ZOOK's in-codeword mask block from `p = 2` to an affine-invariant mask region inside `f_i`.**
   - *Security margin and proof burden:* Highest proof burden: must prove an affine-surjectivity lemma for `1 + 4 k_i` round messages directly under `fold_leaf`'s multiplication by `b * beta(x)` and `N = pi o Y`.
   - *Proof bytes / time:* Saves `< 1 KiB` compared to Option A, with similar commit and folding time.
   - *Engineering:* Medium–high; tightly couples mask layout to `fold_leaf` and `OverflowScratch`.
   - *Lock-in:* Harder to audit and maintain than Option A for negligible byte savings.

3. **Option C: Switch private WHIR levels to plain scalar folding (`b = 0`) with ZOOK's `p = 2` mask, disjoint LCH coset, and `f_0` OOD padding.**
   - *Security margin and proof burden:* Lowest proof burden for folding: ZOOK Lemma 6.2 and Construction 6.4 apply directly (no `e_0, e_1`, no `b * beta(x)` mixing, no overflow `h`). Still requires the disjoint coset `S_d + eta` (`eta not in S_{d_0}`) and `f_0` OOD zero-evader padding, plus verifying the Johnson-regime MCA soundness bound for plain scalar folding at Binary Jolt's rates.
   - *Proof bytes:* Removes `(e_0, e_1)` and `h` (`-1` to `-2 KiB`), **but** plain scalar folding in the Johnson regime has weaker proximity bounds than the affine combiner at rate `1/2`, potentially adding `+15` to `+50 KiB` in extra queries or lower rate.
   - *Prover and verifier time:* Simpler folding (`b = 0` removes `N(m_o)` work), but potentially higher commit/NTT cost if rate drops from `1/2` to `1/4` or `1/8`, or more Merkle openings if `Q_i` grows.
   - *Engineering:* Medium: disables affine terms on ZK schedules, updates coset shift and `f_0` OOD pads, and adds scalar-folded ZK schedules to `binary-jolt-planner`.
   - *Lock-in:* Risks breaking the `<= 10%` proof-size cap if scalar-folded Johnson parameters require significantly more queries.

**Evidence/calculation that settles it (and who produces it).**
1. Run `binary-jolt-planner` on plain scalar folding (`b = 0`) vs affine folding at `t = 22..26` to measure the exact byte and commit-time penalty of Option C (planner engineer, 1–2 days).
2. Write out the 1-page algebraic proof of Option A confirming that the per-level round mask hides `[u_0, u_2, e_0, e_1]` and that aligned high-end LCH seeds `s_i >= Q_i + k_i + 2 + 1` on `S_d + eta` jointly hide `h`, OOD samples, and `Q_i` queries (cryptographer, 1 day).

**Recommendation and confidence.** **Recommend Option A (keep the affine combiner, place seeds in an aligned high-end LCH block on disjoint coset `S_d + eta`, pad `f_0`'s two commit OOD samples, and decouple the `[u_0, u_2, e_0, e_1]` round masks into a small per-level mask polynomial).** It preserves `r1-s2`'s proof size and commit speed while eliminating the `b * beta(x)` breakdown of ZOOK Lemma 6.2. **Confidence: high.**

---

### Decision 2: Merkle Leaf Hiding at `Q = 2^127.133` (32-Byte Salts vs 16-Byte Salts + Extra Seed vs Unsalted Appendix B)

**Background.** In WHIR, the prover commits to each folded codeword by hashing every leaf (a vector of `K = 2^{k_i}` field elements) into a Merkle tree. The verifier opens `Q_i` leaves; the remaining `2^{d_i} - Q_i` leaves stay unopened, while their hashes appear inside the Merkle authentication paths. In Binary Jolt today (`crates/binary-jolt-verifier/src/whir/merkle.rs`), leaf hashes carry no salt and no position, level, or root tag.

Binary Jolt certifies soundness against `Q = 2^127.133` classical hash queries (`docs/book/src/07-soundness.md`). Against `Q = 2^127.133` queries to a random oracle `S`, any unopened leaf with conditional min-entropy `kappa` bits can be guessed (breaking hiding) with probability up to `Q * 2^-kappa` (when leaves are domain-separated by `(chunk, root_role, level, pos)` so each query tests at most one leaf). The plan (D13) proposes 16-byte (128-bit) salts for v1 and an optional future proof (P9) to drop salts via ZOOK Appendix B. However, **16-byte salts alone give only `kappa = 128` bits**, yielding guessing probability `Q * 2^-128 approx 0.55` whenever the leaf value itself is determined by the `Q_i` opened leaves (Blocker **B3**).

**Question to decide.** How should version 1 guarantee `>= 256` bits of conditional min-entropy per unopened leaf (hiding error `<= Q * 2^-256 approx 2^-128.87`) at Binary Jolt's certified `Q = 2^127.133` bound?

**Options.**

1. **Option A: 32-byte (256-bit) per-leaf salts + domain-separated leaf hashes `S("bj-zk-leaf" || chunk || root_role || level || pos || salt_32 || leaf)`.**
   - *Security margin and proof burden:* Trivial 3-line proof. Unopened leaves have `>= 256` bits of conditional min-entropy from the salt alone, independent of the folding rule, overflow coefficients, OOD samples, seed count (`t_i` suffices), or `k_i` (works even at `k_i = 0` or `k_i = 1`). Hiding error is `<= Q * 2^-256 approx 2^-128.87`, matching the soundness margin.
   - *Proof bytes:* At `~340` to `400` total opened leaves across trace plus `PadTable` (`r1-s2` at `t = 24`), 32-byte salts cost `~10.9` to `12.8 KiB` (`+5.5` to `+6.4 KiB` more than 16-byte salts, roughly `+1.7%` of a 335 KiB proof).
   - *Prover and verifier time:* Negligible (`<= 1` extra Keccak rate block only when a leaf crosses a 136-byte boundary; at `k = 5`, leaf is 512 B, `512 + 32 + 16 = 560` B vs `512 + 16 + 16 = 544` B, using the exact same 5 Keccak permutations).
   - *Engineering:* Minimal; one constant change in `crates/binary-jolt-verifier/src/whir/merkle.rs` and the ZK commitment codec.
   - *Lock-in:* Easy to shrink later in a new parameter set if a P9 proof lands; zero risk to v1 launch.

2. **Option B: 16-byte (128-bit) per-leaf salts + domain tags + mandatory `t_i + 1` seeds + `k_i >= 1` + min-entropy lemma.**
   - *Security margin and proof burden:* Achieves `>= 256` bits of min-entropy (`128` from the salt plus `>= 128` from `>= 1` remaining degree of freedom in the `2^{k_i} >= 2` leaf entries), error `<= Q * 2^-256 approx 2^-128.87`. Requires proving that after revealing `Q_i` opened leaves, `k_i` overflow coefficients, and OOD samples, every unopened leaf retains `>= 128` bits of conditional min-entropy (strictly easier than full Appendix B because the codeword supplies only 128 bits, not 256+ bits, and `k_i = 1` suffices).
   - *Proof bytes:* Saves `~5.5` to `6.4 KiB` compared to Option A (total salt cost `~5.5` to `6.4 KiB`); costs `+1` extra seed per level (essentially zero proof bytes).
   - *Prover and verifier time:* Identical to Option A.
   - *Engineering:* Low, plus adding the `+1` seed and `k_i >= 1` invariant to the ZK planner.
   - *Lock-in:* Couples leaf hiding to the codeword's affine-folding min-entropy lemma.

3. **Option C: Unsalted leaves from day 1 (prove P9 immediately with `k_i >= 2`, `t_i + 1` seeds, domain tags).**
   - *Security margin and proof burden:* Highest proof burden: must prove a full `>= 256`-bit conditional min-entropy theorem for affine-folded LCH codewords with overflow and OOD under adaptive ROM queries (ZOOK Appendix B proves only non-adaptive scalar-folded RS without overflow, checked against `2026/391`, Appendix B).
   - *Proof bytes:* Saves `~11` to `13 KiB` vs Option A (`~5.5 KiB` vs Option B).
   - *Prover and verifier time:* Saves 16–32 B hashing per leaf (`< 1%`).
   - *Engineering:* Forces `k_i >= 2` on every private level (including tiny `PadTable` or `Advice` commitments).
   - *Lock-in:* Blocks v1 release on an unproved, error-prone min-entropy argument.

**Evidence/calculation that settles it (and who produces it).**
- Check whether `256`-bit conditional min-entropy via Option B (`128` salt plus `128` from one extra seed coordinate at `k_i >= 1`) holds cleanly under Decision 1's folding design (cryptographer, half a day), and check whether the `+5.5 KiB` difference between Option A and Option B pushes total proof size over the byte budget once Decision 5's true `PadTable` cost is measured (engineer, experiment [E2](E2-join-price.md)).

**Recommendation and confidence.** **Recommend Option A (32-byte salts + domain tags) for v1 if the byte budget absorbs `+5.5 KiB`, and Option B (16-byte salts + domain tags + `t_i + 1` seeds + `k_i >= 1` + a short min-entropy lemma) if the byte budget is tight; reject Option C for v1.** Never ship 16-byte salts without the `(t_i + 1)`-seed entropy proof. **Confidence: high.**

---

### Decision 3: Target Zero-Knowledge Notion, Oracle Model, Grinding Simulation, and Hiding-Error Budget

**Background.** Binary Jolt's soundness book (`docs/book/src/07-soundness.md`) proves straight-line knowledge soundness in an idealized model with a 1600-bit ideal duplex permutation `psi` and an independent 256-bit random oracle `S`, certifying `127.133` bits of average-case security (`Q <= 2^127.133`). The ZK plan, however, cites only interactive HVZK theorems in the IOP model (ZOOK Theorem 10.2, MORPS Theorem Z, ePrint `2026/2770` Theorem 4.3), leaving the non-interactive ZK definition, oracle model, grinding simulation, and statistical hiding budget unspecified (Blocker **B5**).

In particular, Binary Jolt's honest prover currently grinds deterministically from `nonce = 0, 1, 2, ...` until `check_word` has `g` zero bits (`crates/binary-jolt-transcript/src/lane.rs::search_pow_with`). A distinguisher seeing `nonce = k` can test `0..k-1` in `<= 2^20` queries, ruling out naive `O(1)` challenge programming. Furthermore, parallel GPU grinding in CUDA naturally returns whichever thread finishes first rather than the strict least nonce unless explicitly synchronized. In addition, the owner must set the release hiding-error floor alongside `127.133`-bit soundness (and decide whether OOD points are sampled strictly outside `L_i`).

**Question to decide.** What exact ZK security definition, oracle model, prover grinding rule, and hiding-error floor should Binary Jolt's release ZK certificate claim?

**Options.**

1. **Option A: Adaptive NIZK in the programmable `(psi, S)` model with randomized grinding start (`nonce_0 <- {0, 1}^64`), OOD points drawn distinct in `F \ L_i`, and hiding error `<= 2^-120` (single chunk) / `<= 2^-100` (`2^20` chunks) at `Q <= 2^127.133`.**
   - *Security margin and proof burden:* Matches the exact `(psi, S)` model of `docs/book/src/07-soundness.md` (with shared-Keccak-f independence stated explicitly as the same assumption). Randomized `nonce_0 <- {0, 1}^64` makes the winning nonce uniform in `{0, 1}^64`, enabling a clean `O(1)`-per-site ROM simulator without programming failing prefixes and making CPU and multi-threaded GPU nonce distributions identical. Sampling OOD points strictly outside `L_i` eliminates the `2 |L_0| / 2^128 approx 2^-102` collision term, keeping single-chunk hiding error below `2^-120` (dominated by BitZ integer pads `160 * 2^-128` and ROM programming `Q * N_prog * 2^-256`).
   - *Proof bytes:* Zero extra bytes.
   - *Prover and verifier time:* Identical prover work (`2^g` trials starting from `nonce_0` instead of `0`); zero verifier change.
   - *Engineering:* One 5-line change in ZK prover grinding (`nonce_0 <- rng.next_u64()`); 3-line rejection check `z not in L_i` in OOD sampling.
   - *Lock-in:* Non-deterministic proofs across fresh prover runs (already inherent to ZK pads and salts; deterministic RNG seeding preserves replay tests).

2. **Option B: Same adaptive NIZK in `(psi, S)`, but keep deterministic least-nonce grinding from `0` and accept an `O(2^g)`-time simulator.**
   - *Security margin and proof burden:* Achieves the same concrete hiding bound (`g <= 20` is polynomial time), because the simulator runs honest search on `psi` to find the least passing `nonce = k` and programs only bytes `8..127` at `k`. Slightly subtler proof (must argue the adversary did not pre-query `0..k`), and requires CUDA grinding to enforce strict least-nonce determinism across threads so hardware timing cannot leak into nonce choice.
   - *Proof bytes / time:* Identical to Option A; no change to CPU `search_pow_with`.
   - *Engineering:* Avoids touching CPU grinding, but requires auditing GPU grinding determinism in M10.
   - *Lock-in:* Ties the NIZK simulator to strict least-nonce ordering on every future accelerator.

3. **Option C: Claim only interactive HVZK for the IOP and treat Fiat–Shamir + grinding heuristically (no formal NIZK theorem).**
   - *Security margin and proof burden:* Lowest proof effort, **but** leaves an unproved gap between the IOP and the deployed non-interactive proof (missing issues like B3's `Q * 2^-128` root-entropy cliff and B5's grinding distinguisher).
   - *Proof bytes / time / engineering:* Same as Option B.
   - *Lock-in:* Weakens Binary Jolt's main differentiator (formal, certified ROM bounds matching `docs/book/src/07-soundness.md`).

**Evidence/calculation that settles it (and who produces it).**
- Confirm whether CUDA's current grinding kernel returns the strict least nonce or first-found nonce across threads (CUDA engineer, 1 hour), and write the 2-page BCS-with-grinding NIZK proof in `(psi, S)` (cryptographer, 2 days).

**Recommendation and confidence.** **Recommend Option A (adaptive NIZK in `(psi, S)`, randomized `nonce_0 <- {0, 1}^64`, OOD points sampled distinct in `F \ L_i`, hiding floor `<= 2^-120` single-chunk / `<= 2^-100` multi-chunk at `Q = 2^127.133`).** **Confidence: high.**

---

### Decision 4: Stage Hiding Architecture (Pads + Residual vs Covers) and Residual Zero-Check Form

**Background.** To hide the ~30 sum-check stages over `F_{2^128}`, two paradigms exist:
- The earlier ZK draft hides each stage directly with a ZOOK mask polynomial and **covers** `P'(X) = P(X) + xi * (X_j^2 - X_j)` on multiplied factors.
- Draft 3 (D1) follows MORPS and Whiteout: commit one-time pads before stage 1, send `value + pad` for every stage field element (leaving all ~30 CPU/GPU sum-check kernels untouched), record affine and quadratic checks generically via `ClaimDomain`, batch all affine rows at zero proof bytes, and run **one small 8–9 round residual zero-check** for the ~150–250 quadratic `ProductRow`s.

Our audit confirmed that covers fail on 0-variable layers (BitZ exponent GKR with `parent_vars = 0`, `piop.outer` with 0 rounds) and cross-stage products (`Xbigint` `bigint_claims_with`), while same-variable covers on 1–3 variable layers work only by raising round degrees to 6–9 (Part 3 Claim 1). That confirms D1 (pads + residual). However, an important algebraic constraint governs how to hide the small residual zero-check itself (plan D14): **because WHIR verifies only linear constraints, the residual zero-check's single endpoint product `A(alpha) * B(alpha) = C(alpha)` cannot be discharged linearly on simply padded `(a_hat, b_hat, c_hat)` without either covers on `(A, B)` or MORPS's second column sum-check over mask columns `Z_1, Z_2`.**

**Question to decide.** Confirm pads + residual over per-stage covers (D1), and choose whether the 8–9 round residual zero-check closes its endpoint multiplication via ZOOK covers (with `{0, 1}` exclusion) or via MORPS's two-step mask-column reduction.

**Options.**

1. **Option A: Pads + residual (confirm D1), hiding the residual zero-check with ZOOK mask `U(X)` + two covers on `(A, B)` + one pad `pi_C` on `C`, sampling `alpha_0, alpha_1 in F \ {0, 1}`.**
   - *Security margin and proof burden:* **Perfect HVZK** directly from ZOOK Lemma 6.2 and Construction 12.3 (checked against `2026/391`, §§6 and 12, pp. 54 and 82–87). Closes the quadratic residual into **purely linear** claims on `PadTable` in ONE 8–9 round sum-check (`A'(alpha) = A(alpha) + xi_A(alpha_0^2 + alpha_0)` is linear in `(A, xi_A)`; `B'(alpha)` is linear in `(B, xi_B)`; `U(alpha) + eps * eq(tau, alpha) * pi_C` is linear in `(U, pi_C)`). Padding `R_prod` to at least `4` rows guarantees `>= 2` variables always exist (trivial since `R_prod approx 150..250`). Requires reconciling multi-pair `ProductRow`s from `jolt-zk::masking` (`S1`) and excluding `{0, 1}` from `alpha_0, alpha_1` (`S2`).
   - *Proof bytes:* `~0.6 KiB` on the wire (8–9 rounds of degree 3–4 plus 3 endpoint scalars `a', b', c'`), plus `~35` cells in `PadTable` (`U`'s univariate coefficients, `xi_A, xi_B, pi_C`).
   - *Prover and verifier time:* `< 0.1` ms on CPU for `256` rows.
   - *Engineering:* Very simple (~150 lines of standalone Rust, zero coupling to WHIR internals).
   - *Lock-in:* None; completely modular behind `RecordDomain`.

2. **Option B: Pads + residual (confirm D1), using MORPS's full two-step residual (padded residual sum-check plus a second column sum-check over mask columns `Z_1, Z_2`).**
   - *Security margin and proof burden:* Perfect HVZK from `idealgroup/MORPS at d0f48a960, docs/zk-pads.md` §5 and `idealgroup/MORPS at d0f48a960, docs/zk-lincheck.md` §4 (checked against repository text), avoiding `{0, 1}` exclusion at the cost of importing MORPS's mask-column geometry (`Z_1, Z_2` and a second sum-check).
   - *Proof bytes:* Slightly larger than Option A (`~1 KiB` on the wire plus two extra mask columns in `PadTable`).
   - *Prover and verifier time:* Still `< 0.2` ms on CPU.
   - *Engineering:* Higher complexity than Option A because it adds a second sum-check and mask-column layout rules that WHIR does not need.
   - *Lock-in:* Unnecessary coupling to MORPS's Ligero matrix geometry.

3. **Option C: Revert to the earlier spec's direct covers across all ~30 stages (reject D1).**
   - *Security margin and proof burden:* Fails on 0-variable BitZ GKR layers, 0-round `piop.outer`, and cross-stage `Xbigint` `bigint_claims_with`, which STILL forces pads + residual for those sites (incurring the proof burden and complexity of both approaches).
   - *Proof bytes:* Saves `< 1 KiB` vs Option A.
   - *Engineering:* Invasive edits to ~30 CPU and CUDA sum-check kernels and every future precompile family.

**Evidence/calculation that settles it (and who produces it).**
- Confirm in spec S2 that `R_prod` is always padded to `>= 4` rows, decide whether multi-pair `ProductRow`s are flattened to `L * R = O` via auxiliary slots or given multi-pair cover variables, and specify `alpha_0, alpha_1 in F \ {0, 1}` in transcript sampling (engineer + cryptographer, 1 day).

**Recommendation and confidence.** **Confirm D1 (pads + residual) and choose Option A (ZOOK `U(X)` + two covers on `A, B` + one pad `pi_C` on `C` with `alpha_0, alpha_1 in F \ {0, 1}`).** Over a linear PCS like WHIR, covers on `A` and `B` are the cleanest way to discharge the residual's final multiplication in a single 8–9 round sum-check without MORPS's second sum-check. **Confidence: very high.**

---

### Decision 5: Mask Table Placement, Joint Opening Cost (Refuting 3–6 KiB), and Bit-Packing Bridge

**Background.** The plan (D10) puts the `2^12` to `2^13` field cells of `PadTable` (64 to 128 KiB) into a dedicated WHIR commitment joined into the trace opening, relying on [report 07](07-consult-end-state.md)'s estimate of "3 to 6 KiB." Our audit **refuted** that estimate (Part 3 Claim 5):
1. Existing `crates/binary-jolt-verifier/src/whir/verify/join.rs` is hardcoded to **2** sources (cannot join `Bits` + `Static` + `PadTable`).
2. `COMMITTED_JOHNSON` for `r1-s2` never selects `Join` for `b_s = 11..14`.
3. Even at the theoretical Johnson Pareto optimum (`rate 2^-8, k = 2, g = 20, Q = 27`), opening a separate Merkle-committed `2^12`–`2^13` `PadTable` costs **12.1 to 13.8 KiB** (or **23.6 to 24.7 KiB** under the existing `static` `k = 5, Q = 36` schedule, and **27.9 to 29.3 KiB** standalone).

Combined with salted leaves (`+5.5` to `+12.8 KiB` from Decision 2) and the bit-packing bridge (`~2 KiB`), a dedicated `PadTable` commitment yields **`~20 to 44 KiB` (`+6% to +13%` on a 335 KiB proof)**, pressing against or exceeding the plan's 10% cap (and missing its 6.5% aim).

In parallel, Binary Jolt's bit-packing bridge (`crates/binary-jolt-verifier/src/whir/bridge.rs::tau`) is only `F_2`-linear and cannot accept `F_{2^128}` pads directly. ePrint `2026/2770` (checked against §4 Theorem 4.3) resolves this cleanly once augmented with the `alpha_k * p_Y` term for hidden `Y_hat = Y + p_Y` (Finding **S6**), using 129 pad cells in `PadTable` and `~2 KiB` of proof bytes (`U_0..U_{127}` compressed to `127` elements plus `A`).

**Question to decide.** Given that a separate `PadTable` root costs 12 to 29 KiB rather than 3 to 6 KiB, should Binary Jolt build a new low-`k` `N`-way hiding join (staying under 10%), ship v1 with a standalone auxiliary opening for `PadTable` (+11% to +13% bytes, simplest v1), or attempt to pack `PadTable` inside `Bits`, and confirm ePrint `2026/2770` (`+ alpha_k * p_Y`) for the bridge?

**Options.**

1. **Option A: Dedicated `PadTable` root opened via a new low-`k` (`k_0 = 2..3`) `N`-way hiding join + ePrint `2026/2770` (`+ alpha_k * p_Y`) bridge.**
   - *Security margin and proof burden:* Clean separation: `PadTable` holds native `F_{2^128}` elements (no bit-packing bridge needed for `PadTable`) and never alters `Bits`'s sheet count `P_C`. Requires proving the `N`-way hiding join (S5) and spacing roots to keep `r <= 3` per rate block.
   - *Proof bytes:* **+12.5 to +14 KiB** for the `PadTable` join entrance (at a new `k = 2` Pareto schedule) + **~2 KiB** for ePrint `2026/2770` `U_k, A` + **+5.5 to +12.8 KiB** for trace salts = **~+20 to +29 KiB total (`+6% to +8.7%`)**, staying under the 10% cap.
   - *Prover and verifier time:* Very fast (`< 2 ms` CPU to commit 128 KiB `PadTable`; `< 0.1 ms` dense weight evaluation).
   - *Engineering:* Moderate: requires generalizing `crates/binary-jolt-verifier/src/whir/verify/join.rs` to `N` sources with hiding `h_root`, generating new `k_0 = 2..3` join schedules in `binary-jolt-planner`, and implementing the ePrint `2026/2770` (`+ alpha_k * p_Y`) bridge.
   - *Lock-in:* Scales cleanly to arbitrary future precompile families and keeps CUDA `PadTable` generation on CPU.

2. **Option B: Dedicated `PadTable` root opened via standalone auxiliary schedule (`r8-s1`, no join) + ePrint `2026/2770` (`+ alpha_k * p_Y`) bridge.**
   - *Security margin and proof burden:* Simplest proof and engineering (no `N`-way join required in v1; reuses existing auxiliary opening architecture).
   - *Proof bytes:* **+29.3 KiB** for `PadTable` + **~2 KiB** bridge + **+5.5 to +12.8 KiB** salts = **~+37 to +44 KiB (`+11% to +13%` on 335 KiB)**.
   - *Prover and verifier time:* Slightly higher verifier hashing (~30 extra Merkle paths vs joined).
   - *Engineering:* Lowest v1 engineering cost; the `N`-way join from Option A can be added later as a pure proof-size optimization.
   - *Lock-in:* None; clean upgrade path to Option A.

3. **Option C: Pack `PadTable` inside `Bits` (sharing `Bits`'s Merkle tree).**
   - *Security margin and proof burden:* Avoids an extra Merkle root, **but** faces a hard structural obstacle: native traces already use 153–249 of the 256 bit columns in sheet 0 (report 07), leaving no 128-bit-aligned native field region. Adding a second sheet (`P_C: 1 -> 2`) doubles `Bits` commitment cost and adds `+14 KiB` anyway, while placing `PadTable` in unused tail *rows* of `Bits` would corrupt every stage sum-check unless all ~30 CPU/GPU sum-check kernels were modified to gate out the tail rows.
   - *Engineering:* Highest invasive cost (either `2x` commit slowdown or rewriting every sum-check kernel).

**Evidence/calculation that settles it (and who produces it).**
- Run experiment [E2](E2-join-price.md) (`binary-jolt-planner` on a `k_0 = 2..3` `N`-way join vs standalone `r8-s1` auxiliary opening) to measure exact byte counts across the three frozen `log_T = 22` fixtures (engineer, 2–3 days). Confirm whether the release proof-size cap is strictly `10%` (requiring Option A) or `15%` (allowing Option B for v1).

**Recommendation and confidence.** **Reject Option C. Confirm ePrint `2026/2770` (`+ alpha_k * p_Y`) for the bridge. Choose Option B (standalone auxiliary opening) for v1 if `+11% to +13%` bytes is acceptable to ship faster with a simpler proof, or Option A (new `k = 2..3` `N`-way hiding join) if the `<= 10%` byte cap is strict.** **Confidence: high.**

---

### Decision 6: BitZ `F_q` Opening Path, Terminal Architecture, and Tier 1 Continuation Hand-Off vs ZK Recursion

**Background.** Two subsystems have structural blockers that interact with planner feasibility and certified soundness:
1. **BitZ (`P4`, Blocker B4):** BitZ runs `piop.outer`, a 4-round `F_q` residual zero-check, and `piop.inner` over a post-commitment prime `q`, with integer pads of `b + 128` bits committed before `q` is drawn. Because WHIR operates only over `F_{2^128}`, all `F_q` affine pad constraints and 4-round residual landing claims have **no path to WHIR** unless batched with a single `F_q` challenge `theta` into the BitZ exponent GKR's bit-linear target equation. In addition, hiding the terminal partial sum `T` via a committed quotient `k` under the plan's "one-column terminal" rule fails to plan today for `BitzVersion::DEFAULT` and exceeds `work_budget` for `BitzVersion::XBIGINT` at `log_N = 36` (and `levels == 1` has no `aux` root for `k`).
2. **Continuations (`P7`, Blocker B6):** Tier 1 flat continuations open `P_c` three times (violating ZOOK's fresh-input hypothesis) and open `S_c` and `Seam_c` twice (also outside ZOOK's single-opening theorem), while extra roots push `r > 3` (`docs/book/src/07-soundness.md`). Tier 2 (a ZK recursion root over non-ZK child proofs) avoids multi-opening commitments completely and gives `O(1)` proof size (~380 KiB), but relies on uncertified recursive Fiat–Shamir (`2N - 1` loss) and leaks four public fields today.

**Question to decide.** Should Binary Jolt route all `F_q` pad checks into the BitZ exponent GKR with a relaxed multi-column masked terminal, and fix Tier 1 flat continuations via single-opening `P_c` plus a 2-opening ZK lemma for `(S_c, Seam_c)` rather than promoting Tier 2 ZK recursion to the release mode?

**Options.**

1. **Option A: Batch `F_q` pad/residual claims into BitZ exponent GKR + allow multi-column masked terminal sum + fix Tier 1 flat continuations (1-opening `P_c`, 2-opening lemma for `S_c`/`Seam_c`, rate-block root spacing `r <= 3`).**
   - *Security margin and proof burden:* Preserves 127.133-bit certified ROM soundness for both single proofs and flat continuations up to `2^20` chunks. Eliminates the unplannable one-column BitZ restriction cleanly: when the terminal level has `C = 2^{column_log}` columns, checking `sum_c T_c = lift(u_combined) + k * q` over `Z` uses the exact same `mod M` and `mod 2` exponent GKR check (using one `(r + column_log)`-bit quotient `k` whenever `C * R * q < 2^128`, or `C` small `r`-bit quotients `k_c` plus carry bits). Requires proving the 2-opening ZK WHIR lemma for `S_c` and `Seam_c` (decoupled fresh `U^{(s)}` per session, `2x` seeds, `k_0 >= 2`, 32 B salts).
   - *Proof bytes:* BitZ overhead stays minimal (`< 1 KiB` for `k` and 4-round `F_q` residual); Tier 1 flat continuations add ~`20–35 KiB` per chunk (linear in `N`, same scaling as clear flat continuations).
   - *Prover and verifier time:* Keeps BitZ inside existing `work_budget` across `DEFAULT` and `XBIGINT` (`log_N <= 36`); avoids recursion's `35–60%` proving overhead.
   - *Engineering:* Medium: updates BitZ planner/terminal (`aux` always present when BitZ runs, even at `levels == 1`) and `SnapshotCertificate` pad separation.
   - *Lock-in:* Keeps Tier 2 ZK recursion cleanly optional for callers who want `O(1)` proof size and accept experimental recursive soundness.

2. **Option B: Force one-column BitZ terminals by raising `work_budget` / adding a GKR level, while still fixing Tier 1 flat continuations.**
   - *Security margin and proof burden:* Same certified soundness and ZK proof burden as Option A, with a slightly simpler terminal check (always `C = 1`, `R * q < 2^128`).
   - *Proof bytes / time:* Higher BitZ verifier work (violates current `work_budget = 131,072` for `XBIGINT` at `log_N = 36`) and extra GKR layer bytes/rounds when an extra level is forced.
   - *Engineering:* Requires re-benchmarking and re-certifying `BitzVersion` frontiers across all configurations.
   - *Lock-in:* Potentially degrades verifier work inside recursion guests.

3. **Option C: Drop Tier 1 private flat continuations and make Tier 2 (ZK recursion root over non-ZK children) the sole multi-chunk ZK mode (while fixing BitZ as in Option A).**
   - *Security margin and proof burden:* Eliminates the 2-opening ZK WHIR lemma completely (every child is non-ZK; only the single root proof is ZK, opening every table once). **Major security cost:** surrenders Binary Jolt's 127.133-bit provable ROM soundness for multi-chunk proofs (falling back to uncertified recursive Fiat–Shamir with `2N - 1` loss), caps executions at 256 chunks, and excludes public-program and unadvised runs.
   - *Proof bytes:* Best (`O(1)`, ~`380–420 KiB` regardless of `N`).
   - *Prover time:* Worst (`+35% to +60%` recursive proving overhead).
   - *Engineering:* Must still plug the 4 verified leaks in `binary-jolt-recursion` (`GroupContext`, `IntervalReceipt`, `final_pc`, `AdviceIdentity`).

**Evidence/calculation that settles it (and who produces it).**
- Run experiment [E5](E5-bitz-planner.md) on `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs` comparing Option A's multi-column masked terminal (`C * R * q < 2^128` or per-column `k_c`) against Option B's relaxed `work_budget` across `DEFAULT` and `XBIGINT` up to `log_N = 36` (BitZ engineer, 1–2 days).
- Confirm whether product requirements demand 127-bit certified ROM soundness for multi-chunk ZK (favoring Option A) or constant-size multi-chunk proofs first (favoring Option C as an interim milestone while Tier 1 matures).

**Recommendation and confidence.** **Recommend Option A: route all `F_q` pad/residual checks into the BitZ exponent GKR with a multi-column masked terminal (committing `k` in `aux` even at `levels == 1`), and fix Tier 1 flat continuations with single-opening `P_c` plus a 2-opening lemma for `(S_c, Seam_c)` as the certified release mode (keeping Tier 2 as an optional experimental mode after plugging its 4 leaks).** **Confidence: high.**

---

## Appendix: Reviewer-Resolved Decisions

Every remaining choice outside the six owner decisions above is resolved directly below:

1. **Format epoch and identifiers (D4):** Allocate a separate ZK parameter catalogue and proof kind (`kind 8`, `backend 3` as proposed in draft 3) without mutating epoch-1 clear tables or selections.
2. **`final_pc` hiding (D5):** Hide `final_pc` in the release ZK statement via a private halt-cycle check inside bytecode read checking, keeping public `final_pc` listed explicitly as a known leak only in early experimental milestones (M5-9).
3. **Advice byte length (D6):** Hide exact `AdviceRegion::byte_length` under public `capacity_bytes` (`max_untrusted_advice_size`), zero-padding unused advice words and updating `AdviceRegion::metadata()` to serialize capacity only.
4. **Per-class operation hiding (D7):** Keep per-class capacities public and hide which opcode inside each class ran by enforcing uniform neutral valid records across the class.
5. **First vertical-slice target (D9):** Keep RV64I, single chunk, public program, no advice, CPU as the first end-to-end ZK milestone before adding committed programs, families, continuations, and CUDA.
6. **`Queries::All` (`LevelKind::Exact`) elimination:** Forbid `Queries::All` on every private WHIR level (including tiny `PadTable`, `Advice`, and `BitzAux` schedules), enforcing `Q_i < 2^{d_i}` strictly in the ZK planner.
7. **Sum-check batch padding in characteristic 2:** Use `jolt-sumcheck::BatchPrelude` with `PaddingRule::ZeroExtension` (`a16z/jolt at 853ab6046, crates/jolt-sumcheck/src/batch.rs`) and reject Whiteout's `F::pow2(padding)` scaling.
8. **`EqFactoredRound` zero-challenge guard:** Guard `tau = 0` in `jolt-zk::masking` / `EqFactoredRound` compressed round reconstruction (reject or exclude `tau = 0` when inverting `weights[1] = tau`).
9. **Faithfulness enforcement (`ClaimDomain`):** Require every stage verifier (including BitZ `F_q` PIOP via `FqClaimDomain`, BitZ exponent GKR, Keccak GKR, and port links) to run through one generic trait with no clear-only bypasses.
10. **Characteristic-2 advice-coverage injectivity:** Enforce booleanity (`active * (active + 1) = 0`), zero contribution when `active = 0`, and strict cycle-index injectivity on active records so no two records cancel modulo 2 in `check_advice_coverage`.
11. **`F128` basis check for ePrint `2026/2770`:** Assert `d_0(1) = 1` (i.e., `beta_0 = 1`) at compile time on Binary Jolt's `F128` packing basis before applying ePrint `2026/2770` Lemma 4.2's implicit-`t_0` optimization.
12. **BitZ `aux` presence at `levels == 1`:** Always allocate a tiny post-`piop.inner` auxiliary commitment (or join slice) for the `r`-bit quotient `k` whenever BitZ runs in ZK mode, even when `levels == 1`.
13. **Duplex rate-block spacing for root count `r`:** Pad Merkle root absorptions in ZK sessions across 128-byte duplex rate-block boundaries so at most `r <= 3` roots share any rate block, preserving `c_r = 3/2` and the 127.133-bit soundness floor without loss.
14. **Tier 2 recursion leaks:** Plug all four verified leaks (`GroupContext` dimensions, `IntervalReceipt` `start`/`end`, `Port::Completion { final_pc }`, and `AdviceIdentity` length) before enabling ZK recursion roots even under `RecursionPolicy::Experimental`.

VERDICT: sound-with-changes 6
