# Hiding Argument for Zero-Knowledge WHIR with Binary Jolt's Affine Combiner (Proof Obligation P2)

> 2026-12-22. An outside model reviewer proposed an argument for hiding with affine WHIR folds.
> Draft 3 and the source surveys indicate a Binary Jolt baseline of `dcd01151f8`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

**Result.** All six hiding lemmas (a) through (f) are **proved** after changes to Binary Jolt's current WHIR opening; zero lemmas remain open.
Specifically, every lemma holds with **perfect honest-verifier zero knowledge** (statistical distance $0$) for the interactive oracle opening once the verifier samples nonzero mask-batching challenges $\varepsilon_i \in H^\times$ and a base-case affine challenge $(a_\star, b_\star) \in \mathcal{U}_\star$.
Unsalted Merkle compilation adds random-oracle simulation error at most $q_{\mathrm{RO}} \sum_{i} n_i \cdot 2^{-128(2^{k_i}-k_i-1)}$ (below $q_{\mathrm{RO}} \cdot 2^{-490}$ for all set-5 schedules).
The required changes keep Binary Jolt's Theorem 4.10 affine-combiner soundness law intact, but higher lane degrees at every level move the Johnson radius and require planner re-certification of $(A_{0,i}, Q_i)$ (adding 10, 3, and 4 total queries at `log_T` 20, 22, and 24 under release grinding caps).
Fixed ZK wire overhead outside query shifts is 1,784 to 2,088 bytes, plus no leaf salts.

---

## Literature Verification Scope

Every statement about a cited paper in this memo carries one of two labels:

- **Checked against text:** ePrint `2026/391` (ZOOK: §3.3, §6, §7, §8, §9, §10, §11, Appendix A, Appendix B), ePrint `2025/1015` (Diamond: §4), and MORPS (`idealgroup/MORPS at d0f48a960, docs/zk-lincheck.md` §4.1–§4.5, `idealgroup/MORPS at d0f48a960, docs/beep-opening.md` §5.1–§5.5).
- **Not checked against text:** ePrint `2026/2863` (*Affine Combiners for Reed–Solomon Proximity Gaps*) was unavailable to the reviewer. Every statement about `2026/2863` (Lemma 3.2, Theorem 4.10, and Theorem 5.2) comes from Binary Jolt's book (`docs/book/src/02-commitment.md`, `docs/book/src/07-soundness.md`, `docs/book/src/security/proofs.md`, `docs/book/src/appendix/proof-supplements.md`) and planner code (`crates/binary-jolt-planner/src/bounds.rs`, `crates/binary-jolt-planner/src/levels.rs`, `crates/binary-jolt-planner/src/phases.rs`).

---

## 1. Construction

### 1.1 Algebraic Setting, Coset Domain, and General Projection $N_D$

Let $H = \mathbb{F}_{2^{128}}$ with $q = 2^{128}$, and let $\beta_l = \theta^l$ (`1u128 << l`) be the standard $\mathbb{F}_2$-basis of $H$. For $d \ge 0$, define the $\mathbb{F}_2$-subspace $S_d = \mathrm{span}_{\mathbb{F}_2}(\beta_0, \dots, \beta_{d-1})$ of size $2^d$ and the Lin–Chung–Han (LCH) novel polynomial basis $\{X_t\}_{t \ge 0}$:
$$\widehat{W}_0(X) = X, \qquad \widehat{W}_{l+1}(X) = \kappa_l \big(\widehat{W}_l(X)^2 + \widehat{W}_l(X)\big), \qquad X_t(X) = \prod_{l : t_l = 1} \widehat{W}_l(X),$$
where $\kappa_l^{-1} = \widehat{W}_l(\beta_{l+1})(\widehat{W}_l(\beta_{l+1}) + 1)$ normalizes $\widehat{W}_l(\beta_l) = 1$ and $\ker(\widehat{W}_l) = S_l$. Write $\bar{\kappa}_0 = 1$ and $\bar{\kappa}_r = \prod_{l < r} \kappa_l^{-1}$.

**Coset evaluation domain (resolving B2).** In current Binary Jolt, level $i$ evaluates on the subspace $S_{d_i}$ ($d_i \le 32$). Because $\ker(\widehat{W}_{c_i}) = S_{c_i} \subset S_{d_i}$, any term $X_{K_i + t}$ vanishes identically on the first $K_i$ positions of $S_{d_i}$. In this construction, every level $i \in \{0, \dots, R - 1\}$ evaluates instead on the disjoint affine coset
$$L_i := S_{d_i} + \eta, \qquad \eta := \beta_{32} = \theta^{32} \notin S_{32} \supseteq S_{d_i}.$$
Write $\tilde{\beta}(x) := \beta(x) + \eta$ for the field point indexed by $x \in \{0, \dots, n_i - 1\}$ ($n_i = 2^{d_i}$). Because $L_i \cap S_{32} = \emptyset$ and $\ker(\widehat{W}_l) = S_l \subseteq S_{32}$ for all $l \le 32$, we have $\widehat{W}_l(\tilde{\beta}(x)) \neq 0$ for every $l < 32$ and every $x \in L_i$. Consequently, for every integer $B < 2^{32}$,
$$X_B(\tilde{\beta}(x)) = \prod_{l \in \mathrm{bits}(B)} \widehat{W}_l(\tilde{\beta}(x)) \neq 0 \qquad \forall x \in L_i.$$

**General non-power-of-two projection $N_D$ and aligned overflow.** For any integer $D \ge 1$ and any coefficient vector $v \in H^D$ representing $P_v(X) = \sum_{t=0}^{D-1} v[t] X_t(X)$, multiplication by $X$ in the novel basis satisfies
$$X \cdot X_t(X) = \sum_{r=0}^{\tau(t)-1} \bar{\kappa}_r X_{t + 1 - 2^r}(X) + \bar{\kappa}_{\tau(t)} X_{t + 1}(X),$$
where $\tau(t)$ is the trailing-ones count of $t$ (matching `crates/binary-jolt-verifier/src/whir/projection.rs::Projection`). Defining $N_D = \pi_{< D} \circ (X \cdot)$ as multiplication by $X$ followed by truncation to indices $< D$ gives
$$N_D(v)[0] = 0, \qquad N_D(v)[s] = \bar{\kappa}_z \Big(v[s - 1] + \mathbf{1}[s - 1 + 2^z < D]\, v[s - 1 + 2^z]\Big) \quad (1 \le s < D, \; z = \mathrm{tz}(s)),$$
where $\mathrm{tz}(s)$ is the trailing-zeros count of $s$. The sole term of $X \cdot P_v(X)$ with index $\ge D$ is $\bar{\kappa}_{\mathrm{tz}(D)} v[D - 1] X_D(X)$, because $\tau(D - 1) = \mathrm{tz}(D)$.

When a level performs $k$ affine folds, we require the alignment condition $2^{\lceil \log_2 k \rceil} \mid D$. Under this condition, the binary representation of $D$ has zero bits below $\lceil \log_2 k \rceil$, which implies two properties for all $t \in \{0, \dots, k - 1\}$:
1. $X_{D + t}(X) = X_D(X) \cdot X_t(X)$ identically;
2. for every $t < k - 1$, every term of $X \cdot X_{D + t}(X)$ has index in $[D, D + k - 1]$, with zero spill back into $[0, D)$.

Hence the overflow vector $h = (h_D, \dots, h_{D+k-1}) \in H^k$ obeys the same $k$-step recurrence as `crates/binary-jolt-pcs/src/affine.rs::AffineLevel::fold_overflow` (using carry constant $\bar{\kappa}_{\mathrm{tz}(D)}$ instead of $\bar{\kappa}_c$), and the verifier evaluates the overflow correction at $x \in L_i$ as
$$H_i(\tilde{\beta}(x)) = X_{D_i}(\tilde{\beta}(x)) \sum_{t=0}^{k_i - 1} h_{D_i + t} X_t(\tilde{\beta}(x)).$$

### 1.2 Per-Lane Coordinate Layout at Level $i$

The opening has $R$ Johnson levels $i = 0, \dots, R - 1$ with fold widths $k_i$ ($2^{k_i}$ lanes indexed by $u \in \{0, 1\}^{k_i}$), main lane lengths $K_i = 2^{c_i}$ ($K_{i-1} = 2^{k_i} K_i$ for $i \ge 1$, and $K_{R-1} = 2^{\mathrm{res}}$), domain exponents $d_i$ ($n_i = 2^{d_i}$), and query counts $Q_i$. Level $i$ commits $2^{k_i}$ lane polynomials of length $D_i = B_i + r_i = K_i + E_i$ (degree $< D_i$, with $D_i + k_i < n_i$).

Let $\mathrm{carry}_0 := M_{\mathrm{stage}}$ denote the total number of binary stage-pad and residual cells placed in the trace codeword (from [M1-4](M1-4-wire-census.md): 793 to 865 for public RV64I and 3,593 to 4,830 for full configurations), and let $\mathrm{carry}_i := E_{i-1}$ for $i \ge 1$. Write $\mathrm{align\_up}(x, a) := \lceil x / a \rceil \cdot a$. Each lane $u \in \{0, 1\}^{k_i}$ of level $i$ partitions $[0, D_i)$ into four contiguous blocks in strictly increasing index order:

$$\underbrace{[0, K_i)}_{\text{main}_i} \;\Big|\; \underbrace{[K_i, K_i + A_{\mathrm{used}, i})}_{\text{aux}_i + R_{\mathrm{ood}, i}} \;\Big|\; \underbrace{[M_i, M_i + p_i)}_{Z_{\mathrm{mask}, i}} \;\Big|\; \underbrace{[B_i, B_i + r_i)}_{S_i = (S^{\mathrm{lo}}_i,\, S^{\mathrm{hi}}_i)},$$

with zero-initialized alignment gaps $[K_i + A_{\mathrm{used}, i}, M_i)$ and (at intermediate levels) $[M_i + p_i, B_i)$ that carry weight $0$.

1. **Main block $[0, K_i)$.** At level $0$, lane $u$ holds trace cells $t = 2^{k_0} s + u$ ($0 \le s < K_0$). At level $i \ge 1$, lane $u$ holds the reshaped folded main message of level $i - 1$: $m_{i, u}[s] = m_{\mathrm{folded}}^{(i-1)}[2^{k_i} s + u]$.
2. **Auxiliary and OOD-pad block $[K_i, K_i + A_{\mathrm{used}, i})$.** Set
   $$A_{\mathrm{used}, i} := \left\lceil \frac{\mathrm{carry}_i + 2}{2^{k_i}} \right\rceil.$$
   Across the $2^{k_i}$ lanes, the first $\mathrm{carry}_i$ positions (flat index $t = 2^{k_i} s + u$ for $K_i \le s < K_i + A_{\mathrm{used}, i}$, $2^{k_i} K_i \le t < 2^{k_i} K_i + \mathrm{carry}_i$) store the stage pads and residual cells at level $0$, or the $E_{i-1}$ folded non-main coordinates $m_{\mathrm{folded}}^{(i-1)}[K_{i-1}..D_{i-1})$ at level $i \ge 1$. The next two positions hold **2 fresh uniform OOD pad elements** $R_{\mathrm{ood}, i} = (R_{\mathrm{ood}, i, 1}, R_{\mathrm{ood}, i, 2}) \leftarrow H^2$ (2 field elements total across all lanes, not per lane). Any remaining slack slots on the last row are zero and carry weight $0$.
3. **Mask block $[M_i, M_i + p_i)$.** Every lane $u \in \{0, 1\}^{k_i}$ receives $p_i$ fresh uniform random elements $Z_{\mathrm{mask}, i, u} \leftarrow H^{p_i}$, with alignment depending on whether $i < R - 1$ or $i = R - 1$:
   - *Intermediate levels ($i < R - 1$):* Set $p_i = 2^{a_i}$ to the smallest power of two satisfying $p_i \ge 2(k_i + 1)$ (giving $p_i = 8$ for $k_i = 3$ and $p_i = 16$ for $k_i \in \{4, 5\}$), and set
     $$M_i := \mathrm{align\_up}(K_i + A_{\mathrm{used}, i},\, 2 p_i).$$
     Define the public **2-row mask weight** $\omega_{Z, i}$ supported strictly on $[M_i, M_i + p_i)$ by:
     $$\omega_{Z, i}[u, M_i + 2^{a_i - 1} - 1] = 1, \qquad \omega_{Z, i}[u, M_i + 2^{a_i} - 1] = 1 + \sum_{t=0}^{k_i - 1} u_t \in \mathbb{F}_2,$$
     and $0$ on all other $p_i - 2$ rows of $[M_i, M_i + p_i)$.
   - *Final level ($i = R - 1$):* Let $r_{R-1}$ be the seed count below. Choose the smallest $m_{R-1}$ such that $2^{m_{R-1}} \ge \max\big(r_{R-1} + k_{R-1},\, 4(k_{R-1} + 2)\big)$, set $p_{R-1} := 2^{m_{R-1} - 1}$ (write $a_{R-1} = m_{R-1} - 1$), and place the mask block immediately below $B_{R-1}$ with zero gap between them:
     $$B_{R-1} := \mathrm{align\_up}(K_{R-1} + A_{\mathrm{used}, R-1} + p_{R-1},\, 2^{m_{R-1}}), \qquad M_{R-1} := B_{R-1} - p_{R-1}.$$
     Define the public **2-row coset mask weight** $\omega_{Z, R-1}$ on $[M_{R-1}, B_{R-1})$ by:
     $$\omega_{Z, R-1}[u, M_{R-1} + 2^{a_{R-1} - 1} - 1] = 1, \qquad \omega_{Z, R-1}[u, M_{R-1} + 2^{a_{R-1}} - 1] = 1 + \widehat{W}_{a_{R-1} - 1}(\beta_{a_{R-1}}) + \sum_{t=0}^{k_{R-1} - 1} u_t,$$
     and $0$ on all other rows of $[M_{R-1}, B_{R-1})$.
4. **Seed block $[B_i, B_i + r_i)$.** Every lane $u \in \{0, 1\}^{k_i}$ receives $r_i$ fresh uniform random seeds $S_{i, u} \leftarrow H^{r_i}$, split into lower seeds $S^{\mathrm{lo}}_{i, u}$ on $[B_i, B_i + r_{\mathrm{lo}, i})$ and upper seeds $S^{\mathrm{hi}}_{i, u}$ on $[D_i - k_i, D_i)$ (with any alignment padding $[B_i + r_{\mathrm{lo}, i}, D_i - k_i)$ filled with fresh random seeds):
   $$r_{\mathrm{lo}, i} := \begin{cases} Q_i & \text{if } i < R - 1, \\ Q_{R-1} + 1 & \text{if } i = R - 1, \end{cases} \qquad r_{\mathrm{hi}, i} := k_i, \qquad r_i := \mathrm{align\_up}\big(r_{\mathrm{lo}, i} + r_{\mathrm{hi}, i},\, 2^{\lceil \log_2 k_i \rceil}\big).$$
   For intermediate levels $i < R - 1$, choose the smallest $m_i$ such that $2^{m_i} \ge r_i + k_i$, and set $B_i := \mathrm{align\_up}(M_i + p_i,\, 2^{m_i})$. For all levels, $D_i := B_i + r_i$. Because $2^{\lceil \log_2 k_i \rceil} \mid 2^{m_i} \mid B_i$ and $2^{\lceil \log_2 k_i \rceil} \mid r_i$, we obtain $2^{\lceil \log_2 k_i \rceil} \mid D_i$ automatically. All weights on $[B_i, D_i)$ are identically $0$.

**Exact block-isolation property of $N_{D_i}$.** Because $2^{m_i} \mid B_i$ and $r_i < 2^{m_i}$, every $s < B_i$ with $z = \mathrm{tz}(s)$ satisfies either $s - 1 + 2^z < B_i$ (if $s + 2^z \le B_i$) or $s - 1 + 2^z \ge B_i + 2^{m_i} - 1 \ge D_i$ (if $s + 2^z > B_i$, dropped by truncation at $D_i$). Therefore $N_{D_i}$ has **zero downward backflow** from $[B_i, D_i)$ into $[0, B_i)$:
$$N_{D_i}\big([0, B_i),\, [B_i, D_i)\big) \equiv 0.$$
By the same bit-alignment check on $M_i$, $N_{D_i}$ has zero downward backflow from $[M_i, M_i + p_i)$ into $[0, M_i)$:
- At $i < R - 1$ ($2 p_i \mid M_i$): the unique index in $[M_i, M_i + p_i)$ whose partner lies above $M_i + p_i - 1$ is $s = M_i$, whose partner is either $\ge D_i$ (dropped) or in $[M_i + 2 p_i - 1, B_i)$. Because $[M_i + p_i, B_i)$ starts at zero and upward carry from $M_i + p_i - 1$ over $k_i$ rounds reaches at most $M_i + p_i + k_i - 2 < M_i + 2 p_i - 1$ (since $k_i < p_i$), the restriction of $N_{D_i}^r$ ($1 \le r \le k_i$) to $[M_i, M_i + p_i)$ equals $N_{p_i}^r$ identically.
- At $i = R - 1$ ($M_{R-1} = B_{R-1} - p_{R-1}$ with $2 p_{R-1} \mid B_{R-1}$): because $\mathrm{tz}(M_{R-1}) = a_{R-1}$, the partner of $M_{R-1}$ is $M_{R-1} - 1 + p_{R-1} = B_{R-1} - 1 \in [M_{R-1}, B_{R-1})$ itself. Thus $[M_{R-1}, B_{R-1})$ is strictly invariant modulo $[B_{R-1}, D_{R-1})$ under **all** powers $N_{D_{R-1}}^r$ ($r \ge 1$), and therefore under $(a_\star I + b_\star N_{D_{R-1}})^{-1}$ as well.

### 1.3 Encoding, Commitments, OOD Samples, Base Case, and Verifier View

**Encoder.** At level $i$, the prover zero-pads each lane vector $m_{i, u} \in H^{D_i}$ to length $n_i = 2^{d_i}$ and evaluates $f_{i, u}(x) = \sum_{s=0}^{D_i - 1} m_{i, u}[s] X_s(\tilde{\beta}(x))$ for all $x \in L_i$ using a shifted LCH additive NTT (adding $\widehat{W}_l(\eta)$ into the top-level twiddle constants). At each leaf $x \in L_i$, the Merkle leaf hashes the $2^{k_i}$ lane evaluations $(f_{i, u}(x))_{u \in \{0, 1\}^{k_i}}$ without leaf salts. At the final level $i = R - 1$, the prover additionally samples a uniform base-case mask $m_\star \leftarrow H^{D_{R-1}}$, encodes $g(x) = \sum_{s=0}^{D_{R-1} - 1} m_\star[s] X_s(\tilde{\beta}(x))$ on $L_{R-1}$, and hashes $(f_{R-1, u}(x))_{u \in \{0,1\}^{k_{R-1}}}$ together with $g(x)$ into the single leaf $x$ of `root_{R-1}`.

**Private OOD samples (every root $i = 0, \dots, R - 1$).** Following ZOOK Construction 11.1 and Lemma 9.4 (checked against ePrint `2026/391` §9, §11), immediately after committing `root_i`:
1. The verifier squeezes two points $z_{i, 1}, z_{i, 2} \leftarrow H$ and a uniform invertible matrix $M_i \leftarrow \mathrm{GL}_2(H)$ (rejection sampling $\det(M_i) \neq 0$ fails with probability $< 2^{-127}$).
2. Let $m^{\mathrm{msg}}_i$ denote the $N_{\mathrm{msg}, i} = 2^{k_i} K_i + \mathrm{carry}_i$ coordinates in `main_i` and `aux_i` (excluding $R_{\mathrm{ood}, i}$, $Z_{\mathrm{mask}, i}$, and $S_i$), indexed by flat position $t = 2^{k_i} s + u$. Define $\widehat{m}^{\mathrm{msg}}_i(z) := \sum_{t = 0}^{N_{\mathrm{msg}, i} - 1} m^{\mathrm{msg}}_i[t] X_t(z)$.
3. The prover sends the two OOD answers
   $$y_i = \begin{pmatrix} y_{i, 1} \\ y_{i, 2} \end{pmatrix} := \begin{pmatrix} \widehat{m}^{\mathrm{msg}}_i(z_{i, 1}) \\ \widehat{m}^{\mathrm{msg}}_i(z_{i, 2}) \end{pmatrix} + M_i \begin{pmatrix} R_{\mathrm{ood}, i, 1} \\ R_{\mathrm{ood}, i, 2} \end{pmatrix} \in H^2.$$

**Entry batching and affine fold rounds at level $i$.** Before level $i$'s entry challenge (after PIOP stages for $i = 0$, or after level $(i-1)$'s opened leaves and overflow for $i \ge 1$), the prover sends the single mask claim
$$\tilde{\mu}_i := \langle Z_{\mathrm{mask}, i}, \omega_{Z, i} \rangle \in H.$$
In level $i$'s entry phase (keeping the same single grinding site as today), the verifier squeezes the existing batching challenges ($\alpha, \gamma_0$ at $i = 0$, or $\lambda_i, \gamma_i$ at $i \ge 1$) together with a nonzero mask-batching challenge $\varepsilon_i \leftarrow H^\times$. The combined target and weight for level $i$ are:
- Level $0$: $\sigma_0 = \sigma_{\mathrm{trace+stage}} + \gamma_0 y_{0,1} + \gamma_0^2 y_{0,2} + \varepsilon_0 \tilde{\mu}_0$, with $\omega_0 = \omega_{\mathrm{trace+stage}} + \gamma_0 w^{\mathrm{ood}}_{0,1} + \gamma_0^2 w^{\mathrm{ood}}_{0,2} + \varepsilon_0 \omega_{Z, 0}$.
- Level $i \ge 1$: $\sigma_i = \sigma'_{i-1} + \sum_{q=1}^{Q_{i-1}} \lambda_i^q \bar{v}_{i-1, q} + \gamma_i y_{i, 1} + \gamma_i^2 y_{i, 2} + \varepsilon_i \tilde{\mu}_i$, where $\bar{v}_{i-1, q} = \mathrm{folded\_leaf}_{i-1}(x_q) + H_{i-1}(\tilde{\beta}(x_q))$ and the query weight $w^{\mathrm{query}}_{i-1, q}$ places $X_{2^{k_i} s + u}(\tilde{\beta}(x_q))$ on `main_i` and `aux_i` ($t < D_{i-1}$) and $0$ on $R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S_i$.

Then level $i$ runs $k_i$ standard Binary Jolt affine fold rounds using $N_{D_i}$: in round $j \in \{0, \dots, k_i - 1\}$, the prover sends $[u_{i,j,0}, u_{i,j,2}, e_{i,j,0}, e_{i,j,1}] \in H^4$, receives $(a_{i, j}, b_{i, j}) \leftarrow H^2$, and updates $m^{(j+1)} = (1 + a_{i, j}) m^{(j)}_e + a_{i, j} m^{(j)}_o + b_{i, j} N_{D_i}(m^{(j)}_o)$ and the overflow $h^{(j+1)}$. Let $m_{\mathrm{folded}}^{(i)} \in H^{D_i}$ and $\sigma'_i = \langle m_{\mathrm{folded}}^{(i)}, \omega_{\mathrm{folded}}^{(i)} \rangle$ be the folded message and claim after $k_i$ rounds.

**Passage from level $i$ to level $i + 1$ ($i < R - 1$).** The prover commits level $i + 1$ (`root_{i+1}`, $y_{i+1}$) containing $m_{\mathrm{folded}}^{(i)}[0..K_i)$ as `main_{i+1}`, $m_{\mathrm{folded}}^{(i)}[K_i..D_i)$ as `aux_{i+1}`, and fresh $(R_{\mathrm{ood}, i+1}, Z_{\mathrm{mask}, i+1}, S_{i+1})$, and sends level $i$'s overflow $h^{(i)} \in H^{k_i}$. The verifier draws $Q_i$ query positions in $L_i$ and authenticates the opened leaves against `root_i`.

**Affine base case and closing rounds at final level $i = R - 1$.** Write $m_{\mathrm{final}} := m_{\mathrm{folded}}^{(R-1)} \in H^{D_{R-1}}$, $\omega_{\mathrm{final}} := \omega_{\mathrm{folded}}^{(R-1)}$, and $D := D_{R-1}$.
1. After level $(R-1)$'s $k_{R-1}$ affine rounds, the prover sends level $(R-1)$'s overflow $h^{(R-1)} \in H^{k_{R-1}}$ together with two base-case mask scalars:
   $$\mu_\star := \langle m_\star, \omega_{\mathrm{final}} \rangle \in H, \qquad e_\star := \langle N_D(m_\star), \omega_{\mathrm{final}} \rangle \in H.$$
2. The verifier draws a base-case affine challenge $(a_\star, b_\star) \leftarrow \mathcal{U}_\star$ (one grinding site), where $\mathcal{U}_\star \subset H^2$ is the public admissible set
   $$\mathcal{U}_\star := \Big\{(a_\star, b_\star) \in H^2 : a_\star \neq 1,\; b_\star \neq 0,\; \frac{a_\star}{b_\star} \notin S_{\lceil \log_2 D \rceil} \cup L_{R-1} \cup \big\{b_{R-1, j}^{-1} : a_{R-1, j} = 1 \text{ and } b_{R-1, j} \neq 0\big\}\Big\}.$$
   Note that $0 \in S_{\lceil \log_2 D \rceil}$, which forces $a_\star \neq 0$ automatically on $\mathcal{U}_\star$.
3. The prover sends the masked final message and its single overflow scalar:
   $$m^* := (1 + a_\star) m_{\mathrm{final}} + (a_\star I + b_\star N_D) m_\star \in H^D, \qquad h_\star := \bar{\kappa}_{\mathrm{tz}(D)} m_\star[D - 1] \in H.$$
4. The verifier draws $Q_{R-1}$ positions in $L_{R-1}$. At each queried $x_q$, the verifier reads $(f_{R-1, u}(x_q))_u$ from the proof, computes $\bar{v}_q = \mathrm{folded\_leaf}_{R-1}(x_q) + H_{R-1}(\tilde{\beta}(x_q))$, reconstructs the base-case mask evaluation
   $$g(x_q) := (a_\star + b_\star \tilde{\beta}(x_q))^{-1} \Big(\mathrm{Enc}_D(m^*)(\tilde{\beta}(x_q)) + b_\star h_\star X_D(\tilde{\beta}(x_q)) + (1 + a_\star)\bar{v}_q\Big)$$
   (invertible since $a_\star / b_\star \notin L_{R-1}$), and verifies the Merkle leaf hash of $((f_{R-1, u}(x_q))_u,\, g(x_q))$ against `root_{R-1}`. (Sending $g(x_q)$ on the wire is unnecessary.)
5. Finally, the verifier computes $\sigma^* := (1 + a_\star)\sigma'_{R-1} + a_\star \mu_\star + b_\star e_\star$, evaluates the explicit folded auxiliary weight $\omega_{\mathrm{final, aux}}$ on $[K_{R-1}, D)$, subtracts $\langle m^*_{\mathrm{aux}}, \omega_{\mathrm{final, aux}} \rangle$ from $\sigma^*$ to obtain $\sigma^*_{\mathrm{main}}$, and runs Binary Jolt's existing `res` scalar closing sumcheck rounds on $(m^*_{\mathrm{main}}, \omega_{\mathrm{final, main}})$.

**Complete verifier view.** The verifier reads:
- Commitments and OOD answers: `root_0`, $y_0 \in H^2$ (commit time) and `root_i`, $y_i \in H^2$ for $i = 1, \dots, R - 1$.
- Mask claims: $\tilde{\mu}_i \in H$ for $i = 0, \dots, R - 1$.
- Affine round records: $[u_{i,j,0}, u_{i,j,2}, e_{i,j,0}, e_{i,j,1}] \in H^4$ for all $i < R, j < k_i$.
- Overflow vectors: $h^{(i)} \in H^{k_i}$ for $i = 0, \dots, R - 1$.
- Opened leaves and Merkle authentication paths: $(f_{i, u}(x_q))_u$ for $q \in [Q_i]$ at every level $i < R$.
- Base-case values: $\mu_\star, e_\star, h_\star \in H$, the masked final vector $m^* \in H^{D_{R-1}}$, and the `res` closing scalar round records $[u_{\mathrm{close}, j, 0}, u_{\mathrm{close}, j, 2}] \in H^2$.

### 1.4 Alternatives Considered

1. **Placing seeds below masks (`main < aux < seeds < mask`).** Rejected: $N_D$ carries upward from the top of `seeds` into `mask`, coupling seed randomness into the affine round messages $(u, e)$ and breaking block-triangularity. Ordering `main < aux+ood < mask < seeds` makes the linear map lower block-triangular.
2. **Plain univariate OOD hidden by 2 extra seeds per lane (without $M_i \in \mathrm{GL}_2(H)$).** Rejected: this costs $2 \cdot 2^{k_i} = 64$ extra seeds per level instead of 2 total coordinates, and fails when $z_{i,1}$ or $z_{i,2}$ lands in the zero set of $X_{B_i}$ or produces a singular $2 \times 2$ Vandermonde block with $Q_i$ leaves, giving statistical hiding error $\approx 2 \cdot 2^{k_i} D_i / q \approx 2^{-102}$ at `log_T = 24`.
3. **ZOOK scalar base case $g + \gamma_\star \bar{f}_{R-1}$ at level $R - 1$.** Rejected: level $R - 1$ operates in the Johnson regime, where 2-word scalar correlated agreement (BCIKS20) incurs error $O(n_{R-1}^2 / (\rho^{3/2} q)) \approx 2^{-89}$ at `log_T = 22`, violating 128-bit soundness. Switching level $R - 1$ to unique decoding raises $Q_{R-1}$ from 39 to roughly 121 (about $+42$ KiB). Our affine base case fits Theorem 4.10 natively at $+56 + 16 E_{R-1}$ bytes.
4. **Salted vs. unsalted Merkle leaves.** Unsalted leaves already carry at least $128(2^{k_i} - k_i - 1) \ge 512$ bits of conditional min-entropy at every level with $k_i \ge 3$ (Lemma (a) below), saving about 5 KiB of salts. Salting (16 bytes per distinct opened leaf) remains a fallback only if a future schedule ever introduces a level with $k_i \le 1$.

---

## 2. Honest-Verifier Zero-Knowledge Theorem and Proof

### 2.1 Theorem Statement

**Theorem 2.1 (Honest-Verifier Zero Knowledge).** Let $\Pi_{\mathrm{ZK}}$ be the interactive oracle opening protocol of Section 1 for any valid schedule with $R \ge 1$ levels and $k_i \ge 2$ at every level.

1. **(Perfect HVZK in the Interactive Oracle Model.)** There exists a polynomial-time simulator $\mathcal{S}$ that takes as input only the public schedule, the initial weight $\omega_{\mathrm{init}}$ on $(\mathrm{main}_0, \mathrm{aux}_0)$, the single claimed initial evaluation $\sigma_{\mathrm{init}} = \langle m_{\mathrm{init}}, \omega_{\mathrm{init}} \rangle$, and the honest verifier's challenge tape (with $\varepsilon_i \in H^\times$ and $(a_\star, b_\star) \in \mathcal{U}_\star$), and outputs a transcript together with every queried oracle evaluation $(f_i(x_q))_{i < R, q \in [Q_i]}$ and $g(x_q)_{q \in [Q_{R-1}]}$. For every witness $m_{\mathrm{init}}$ satisfying $\langle m_{\mathrm{init}}, \omega_{\mathrm{init}} \rangle = \sigma_{\mathrm{init}}$, the output of $\mathcal{S}$ is **identically distributed** (statistical distance $0$) to the verifier's view in an honest execution.
2. **(Unsalted Merkle Compilation in the Random-Oracle Model.)** When each level's ideal oracle is replaced by an unsalted Merkle tree over a 256-bit random oracle $H_{\mathrm{RO}}$, following ZOOK Appendix B (Lemmas B.1 and B.2, checked against ePrint `2026/391` Appendix B), any distinguisher making at most $q_{\mathrm{RO}}$ queries to $H_{\mathrm{RO}}$ distinguishes the compiled real execution from the Merkle-augmented simulator with advantage at most
   $$\delta_{\mathrm{RO}} \le q_{\mathrm{RO}} \sum_{i=0}^{R-1} n_i \cdot 2^{-128\,(2^{k_i} - k_i - 1)}.$$
   For all set-5 schedules at `log_T` 20, 22, and 24 ($k_i \ge 3$ and $n_i \le 2^{21}$), every unopened leaf has at least 512 bits of min-entropy, giving $\delta_{\mathrm{RO}} \le q_{\mathrm{RO}} \cdot 2^{-490}$.
3. **(Unrestricted Challenge Tape.)** If a verifier samples $\varepsilon_i \leftarrow H$ and $(a_\star, b_\star) \leftarrow H^2$ without rejecting the small excluded sets, the statistical distance of part 1 is at most
   $$\delta_{\mathrm{bad}} \le \frac{R}{q} + \frac{2 + 2^{\lceil \log_2 D_{R-1} \rceil} + n_{R-1} + k_{R-1}}{q} < 2^{-112}.$$

**Simulator $\mathcal{S}$ (explicit description).** Given $(\omega_{\mathrm{init}}, \sigma_{\mathrm{init}})$ and the verifier's coins:
- For each level $i = 0, \dots, R - 1$ in forward order:
  1. Sample $y_i \leftarrow H^2$ uniformly.
  2. Sample $\tilde{\mu}_i \leftarrow H$ uniformly, and form $\sigma_i$ from $\sigma_{\mathrm{init}}$ (at $i = 0$) or from $\sigma'_{i-1}$ and the already-simulated folded leaves $\bar{v}_{i-1}[Q_{i-1}]$ (at $i \ge 1$), together with $y_i$ and $\tilde{\mu}_i$.
  3. For each round $j = 0, \dots, k_i - 1$, sample $[u_{i,j,0}, u_{i,j,2}, e_{i,j,0}, e_{i,j,1}] \leftarrow H^4$ uniformly and update the running claim via `next_claim` to $\sigma'_{i}$.
  4. Sample dummy upper seeds $\tilde{S}^{\mathrm{hi}}_i \leftarrow H^{2^{k_i} \cdot k_i}$ and run the honest overflow recurrence on $\tilde{S}^{\mathrm{hi}}_i$ with $(a^{(i)}, b^{(i)})$ to produce $h^{(i)} \in H^{k_i}$.
  5. If $i < R - 1$: for each distinct queried position $x_q \in Q_i$, sample $(f_{i, u}(x_q))_u \leftarrow H^{2^{k_i}}$ uniformly (repeating the same leaf for duplicate draws), and compute $\bar{v}_{i, q} = \mathrm{folded\_leaf}_i(x_q) + H_i(\tilde{\beta}(x_q))$.
- At the end of level $i = R - 1$:
  6. Sample $e_\star \leftarrow H$, $m^* \leftarrow H^{D_{R-1}}$, and $h_\star \leftarrow H$ independently and uniformly.
  7. Set $\mu_\star := a_\star^{-1}\big(\langle m^*, \omega_{\mathrm{final}} \rangle + (1 + a_\star)\sigma'_{R-1} + b_\star e_\star\big)$ (matching $\sigma^* = \langle m^*, \omega_{\mathrm{final}} \rangle$).
  8. For each distinct queried position $x_q \in Q_{R-1}$, sample $(f_{R-1, u}(x_q))_u \leftarrow H^{2^{k_{R-1}}}$ uniformly, and compute $g(x_q)$ deterministically by the verifier's reconstruction equation in Section 1.3 step 4.
  9. Run the honest closing scalar prover on $m^*_{\mathrm{main}}$ and $\omega_{\mathrm{final, main}}$ to produce the `res` closing round records $[u_{\mathrm{close}, j, 0}, u_{\mathrm{close}, j, 2}]$.

### 2.2 Master Lower Block-Triangular Decomposition

Fix any witness $m_{\mathrm{init}}$ with $\langle m_{\mathrm{init}}, \omega_{\mathrm{init}} \rangle = \sigma_{\mathrm{init}}$ and fix any valid verifier challenge tape. At each level $i$, condition on the message inputs $(\mathrm{main}_i, \mathrm{aux}_i)$ (and on all previous levels $0, \dots, i - 1$) and order the level-$i$ fresh randomness blocks as
$$\big(R_{\mathrm{ood}, i},\; Z_{\mathrm{mask}, i},\; S^{\mathrm{hi}}_i,\; S^{\mathrm{lo}}_i\big) \qquad (\text{plus } m_\star \text{ at } i = R - 1).$$
Because OOD excludes $(Z_{\mathrm{mask}, i}, S_i)$, because $N_{D_i}$ has zero downward backflow from $[B_i, D_i)$ into $[0, B_i)$, and because no coordinate below $D_i - k_i$ enters $h^{(i)}$, the real prover's level-$i$ outputs depend on the level-$i$ randomness blocks via a **strictly lower block-triangular** affine map:

| Level-$i$ output | $R_{\mathrm{ood}, i}$ | $Z_{\mathrm{mask}, i}$ | $S^{\mathrm{hi}}_i$ | $S^{\mathrm{lo}}_i$ | $m_\star$ ($i = R - 1$) |
|---|:---:|:---:|:---:|:---:|:---:|
| $y_i \in H^2$ | $M_i$ (invertible) | $0$ | $0$ | $0$ | $0$ |
| $\tilde{\mu}_i$, rounds $(u, e)$, and (at $R - 1$) $e_\star$ | $\ast$ | Full-rank block (Lemma (b)/(f)) | $0$ | $0$ | $\ast$ (eliminated via $m^*$) |
| $h^{(i)} \in H^{k_i}$ | $0$ | $0$ | Honest overflow map (Lemma (c)) | $0$ | $0$ |
| $f_i[Q_i]$ and (at $R - 1$) $h_\star$ | $\ast$ | $\ast$ | $\ast$ | Full-rank block (Lemma (a)/(f)) | $\ast$ (eliminated via $m^*$) |
| $m^* \in H^{D_{R-1}}$ (at $R - 1$) | $\ast$ | $\ast$ | $\ast$ | $\ast$ | $T = a_\star I + b_\star N_D$ (invertible) |

Lemmas (a) through (f) below prove that every diagonal block is surjective (or, for $h^{(i)}$, identically distributed to the simulator's block) for every valid challenge tape, and that level $i + 1$'s simulated view depends on level $i$ only through the already-simulated public outputs $(\sigma'_i, \bar{v}_i[Q_i])$. By induction on $i$ from $R - 1$ down to $0$ (handling the base case first so that level $i + 1$'s transcript is independent of $(\mathrm{main}_{i+1}, \mathrm{aux}_{i+1})$ conditioned on $\sigma_{i+1}$), the joint distribution of the real view equals the simulator's distribution identically.

---

### 2.3 Lemma (a): Opened Positions Under the Affine Fold

- **Status:** Holds after changes.
- **Changes required:** Move every level's evaluation domain to the disjoint coset $L_i = S_{d_i} + \beta_{32}$; append an aligned seed block $[B_i, B_i + r_i)$ with $2^{m_i} \mid B_i$, $r_i + k_i \le 2^{m_i}$, $r_{\mathrm{lo}, i} = Q_i$ ($i < R - 1$) or $Q_{R-1} + 1$ ($i = R - 1$), and $r_{\mathrm{hi}, i} = k_i$.
- **Cost:** Degree increases by $E_i$ per lane (detailed in Section 3); query shifts $+10, +3, +4$ total queries at `log_T` 20, 22, 24 under release grinding caps (Section 5); prover NTT keeps the same domain size $n_i = 2^{d_i}$ with shifted twiddles (negligible prover overhead). Zero leaf salts.

**Lemma (a).** Fix any level $i \in \{0, \dots, R - 1\}$, any values of $(\mathrm{main}_i, \mathrm{aux}_i, R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S^{\mathrm{hi}}_i)$, any affine challenges $(a^{(i)}, b^{(i)}) \in H^{2 k_i}$, and any query multiset $Q_i$ of size at most $Q_i$ with distinct set $Q_i^{\mathrm{dist}} \subseteq L_i$.
1. Over uniform $S^{\mathrm{lo}}_i \leftarrow H^{2^{k_i} \cdot r_{\mathrm{lo}, i}}$, the opened leaves $(f_{i, u}(x))_{x \in Q_i^{\mathrm{dist}},\, u \in \{0, 1\}^{k_i}}$ are **uniform in $(H^{2^{k_i}})^{|Q_i^{\mathrm{dist}}|}$**.
2. Conditioned on $(f_i[Q_i],\, \bar{S}_i,\, h^{(i)})$ (where $\bar{S}_i$ is the folded seed vector in $m_{\mathrm{folded}}^{(i)}$ and $h^{(i)}$ is the level-$i$ overflow, and at $i = R - 1$ additionally conditioned on $h_\star$), for every unopened position $x^* \in L_i \setminus Q_i^{\mathrm{dist}}$, the unopened leaf $f_i(x^*) \in H^{2^{k_i}}$ is uniform over an affine subspace of $H^{2^{k_i}}$ of dimension at least $2^{k_i} - (k_i + 1)$.

**Proof.**
*Part 1.* Because $2^{m_i} \mid B_i$ and $r_{\mathrm{lo}, i} < r_i < 2^{m_i}$, the binary representations of $B_i$ and $t$ have disjoint support for every $t \in \{0, \dots, r_{\mathrm{lo}, i} - 1\}$, yielding $X_{B_i + t}(X) = X_{B_i}(X) \cdot X_t(X)$. Hence the contribution of lane $u$'s lower seeds $S^{\mathrm{lo}}_{i, u}$ to the lane evaluation $f_{i, u}(x)$ is
$$\Delta f_{i, u}(x) = X_{B_i}(\tilde{\beta}(x)) \sum_{t = 0}^{r_{\mathrm{lo}, i} - 1} S^{\mathrm{lo}}_{i, u}[t]\, X_t(\tilde{\beta}(x)).$$
Because $x \in L_i = S_{d_i} + \beta_{32}$ and $B_i < 2^{32}$, Section 1.1 guarantees $X_{B_i}(\tilde{\beta}(x)) \neq 0$ for every $x \in Q_i^{\mathrm{dist}}$. Because $\{X_0, \dots, X_{r_{\mathrm{lo}, i} - 1}\}$ is a basis of $H[X]_{< r_{\mathrm{lo}, i}}$ and $|Q_i^{\mathrm{dist}}| \le Q_i \le r_{\mathrm{lo}, i}$, Lagrange interpolation over the distinct points $\{\tilde{\beta}(x) : x \in Q_i^{\mathrm{dist}}\}$ implies that the evaluation map $S^{\mathrm{lo}}_{i, u} \mapsto (\Delta f_{i, u}(x))_{x \in Q_i^{\mathrm{dist}}}$ is surjective onto $H^{|Q_i^{\mathrm{dist}}|}$ for each lane $u$ independently. Because $S^{\mathrm{lo}}_{i, u}$ is uniform and independent across lanes, $(f_{i, u}(x))_{x \in Q_i^{\mathrm{dist}},\, u}$ is uniform in $(H^{2^{k_i}})^{|Q_i^{\mathrm{dist}}|}$.

*Part 2 (Unsalted Merkle min-entropy, affine analogue of ZOOK Lemma B.1, checked against ePrint `2026/391` Appendix B).* Consider the full seed polynomial of lane $u$, $S_{i, u}(X) = \sum_{t=0}^{r_i - 1} S_{i, u}[t] X_t(X)$ of degree $< r_i$. Under the $k_i$ affine folds, before projection at $D_i$, the unprojected folded seed polynomial is
$$P_{\mathrm{seed}}^{(k_i)}(X) = X_{B_i}(X) \sum_{u \in \{0, 1\}^{k_i}} c_u(X)\, S_{i, u}(X), \qquad c_u(X) := \prod_{j : u_j = 0}(1 + a_{i, j}) \prod_{j : u_j = 1}(a_{i, j} + b_{i, j} X).$$
Observe that $P_{\mathrm{seed}}^{(k_i)}(X)$ determines **both** the projected folded seeds $\bar{S}_i$ and the overflow $h^{(i)}$ (and at $i = R - 1$, also $P_{\mathrm{final}}(z_\star)$ and hence $h_\star$). Let $Z_{Q_i}(X) := \prod_{x \in Q_i^{\mathrm{dist}}} (X - \tilde{\beta}(x))$ of degree $|Q_i^{\mathrm{dist}}| \le Q_i$. Because $r_i \ge Q_i + k_i \ge |Q_i^{\mathrm{dist}}| + 1$, for every constant vector $q = (q_u)_{u \in \{0,1\}^{k_i}} \in H^{2^{k_i}}$, the shifted seed tuple $\delta S_{i, u}(X) := Z_{Q_i}(X) \cdot q_u$ has degree $\le |Q_i^{\mathrm{dist}}| < r_i$, lies inside the valid seed space, and vanishes identically on $Q_i^{\mathrm{dist}}$. Because the linear map $q \mapsto \sum_u c_u(X)\, q_u \in H[X]_{\le k_i}$ has codomain dimension $k_i + 1$, its kernel
$$\mathcal{K}_{\mathrm{const}} := \Big\{q \in H^{2^{k_i}} : \sum_{u \in \{0, 1\}^{k_i}} c_u(X)\, q_u \equiv 0\Big\}$$
has dimension at least $2^{k_i} - (k_i + 1)$. Adding $\delta S_{i, u}(X) = Z_{Q_i}(X) q_u$ for any $q \in \mathcal{K}_{\mathrm{const}}$ leaves $f_i[Q_i]$ and $P_{\mathrm{seed}}^{(k_i)}(X)$ (hence $\bar{S}_i, h^{(i)}, h_\star$) identically unchanged, while shifting an unopened leaf $f_i(x^*)$ ($x^* \in L_i \setminus Q_i^{\mathrm{dist}}$) by the injective map $q \mapsto X_{B_i}(\tilde{\beta}(x^*)) Z_{Q_i}(\tilde{\beta}(x^*)) \cdot q$ (since $X_{B_i}(\tilde{\beta}(x^*)) \neq 0$ and $Z_{Q_i}(\tilde{\beta}(x^*)) \neq 0$). Thus $f_i(x^*)$ is uniform over a coset of a subspace of dimension at least $2^{k_i} - (k_i + 1)$, giving min-entropy at least $128(2^{k_i} - k_i - 1)$ bits. $\square$

---

### 2.4 Lemma (b): Extra Round Values $e_0, e_1$ (and $u_0, u_2, \tilde{\mu}_i$)

- **Status:** Holds after changes.
- **Changes required:** Reserve an aligned in-codeword mask block $Z_{\mathrm{mask}, i}$ of $p_i$ uniform rows per lane ($p_i = 2^{a_i} \ge 2(k_i + 1)$ for $i < R - 1$, $p_{R-1} = 2^{m_{R-1} - 1}$ for $i = R - 1$) with the 2-row LCH mask weight $\omega_{Z, i}$; send $\tilde{\mu}_i = \langle Z_{\mathrm{mask}, i}, \omega_{Z, i} \rangle$ (16 B per level) and batch it into $\sigma_i$ with $\varepsilon_i \leftarrow H^\times$ in level $i$'s entry phase.
- **Cost:** $16 R$ wire bytes total (48 B for `log_T` 20 and 22; 64 B for `log_T` 24), $0$ extra grinding sites, and $p_i \in \{8, 16, 32\}$ rows per lane (absorbed into $B_i$'s alignment at levels 0 and 1). Prover overhead is $O(2^{k_i} p_i)$ field operations per level (microseconds).

**Lemma (b) (Exact Affine Mask Full Rank).** Fix an intermediate level $i < R - 1$ with fold width $k = k_i \ge 1$, mask size $p = p_i = 2^{a} \ge 2(k + 1)$ ($2p \mid M_i$), mask weight $\omega_{Z, i}$ from Section 1.2, nonzero batching scalar $\varepsilon_i \in H^\times$, and **every** sequence of affine fold challenges $(a, b) = ((a_0, b_0), \dots, (a_{k-1}, b_{k-1})) \in H^{2k}$. Over uniform $Z_{\mathrm{mask}, i} \leftarrow H^{2^k \cdot p}$, the $1 + 4k$ linear functionals
$$\Phi_i(Z_{\mathrm{mask}, i}) := \Big(\tilde{\mu}_i,\; \big(u_{i,j,0},\, u_{i,j,2},\, e_{i,j,0},\, e_{i,j,1}\big)_{j=0}^{k-1}\Big) \in H^{1 + 4k}$$
have **exact full rank $1 + 4k$** (uniform in $H^{1 + 4k}$, with zero bad challenge tuples).

**Proof.**
*Step 1: Diagonalization of $N_{D_i}$ on $[M_i, M_i + p)$ and eigenbasis form of $\omega_{Z, i}$.* By the block-isolation property in Section 1.2, for $r = 1, \dots, k$, the Jacobian of level $i$'s round messages with respect to $Z_{\mathrm{mask}, i}$ sees $N_{D_i}$ act on $[M_i, M_i + p)$ identically to $N_p : H^p \to H^p$. Now $N_p$ represents multiplication by $X$ modulo $\widehat{W}_a(X)$, because $\widehat{W}_a(X) = X_{2^a}(X) = X_p(X)$ is the monic-up-to-scale polynomial vanishing on $S_a$ (`crates/binary-jolt-verifier/src/whir/projection.rs::Projection`). Since $\widehat{W}_a(X)$ has $p = 2^a$ distinct simple roots $\alpha \in S_a$, the evaluation map $\mathcal{E}_a : z \in H^p \mapsto \hat{z}[\alpha] := \sum_{t=0}^{p-1} z[t] X_t(\alpha)$ ($\alpha \in S_a$) is a linear isomorphism $H^p \xrightarrow{\sim} H^{S_a}$ that **diagonalizes $N_p$**:
$$\widehat{N_p(z)}[\alpha] = \alpha \cdot \hat{z}[\alpha] \qquad \forall \alpha \in S_a.$$
Because the LCH basis satisfies the subspace-sum identities $\sum_{\alpha \in S_a} X_t(\alpha) = \mathbf{1}[t = 2^a - 1]$ and $\sum_{\alpha \in S_{a-1}} X_t(\alpha) = \mathbf{1}[t = 2^{a-1} - 1]$ (since $\sum_{\alpha \in S_r} X_t(\alpha)$ is the top finite difference over $S_r$, which vanishes for $\deg < 2^r - 1$ and equals $1$ at $X_{2^r - 1}$), splitting $S_a$ into the two disjoint halves $A := S_{a-1}$ and $B := S_{a-1} + \beta_{a-1}$ (each of size $2^{a-1} = p/2 \ge k + 1$) gives:
$$\sum_{\alpha \in S_a} \hat{z}[\alpha] = z[2^a - 1], \qquad \sum_{\alpha \in B} \hat{z}[\alpha] = z[2^{a-1} - 1] + z[2^a - 1]$$
(using characteristic 2 and $\widehat{W}_{a-1}(\alpha) = \mathbf{1}[\alpha \in B]$). Therefore, for any lane $u \in \{0, 1\}^k$, writing $\mathrm{par}(u) := \sum_{t=0}^{k-1} u_t \in \mathbb{F}_2$, the inner product with our 2-row weight $\omega_{Z, i}$ diagonalizes exactly to
$$\langle z_u, \omega_{Z, i}[u] \rangle = z_u[2^{a-1}-1] + (1 + \mathrm{par}(u)) z_u[2^a - 1] = \sum_{\alpha \in A} \mathrm{par}(u)\, \hat{z}_u[\alpha] + \sum_{\alpha \in B} (1 + \mathrm{par}(u))\, \hat{z}_u[\alpha].$$
Dividing the $4k$ round functionals by $\varepsilon_i \neq 0$ leaves the rank unchanged. It therefore suffices to prove the following general eigenbasis claim:

*Claim (Eigenbasis Full Rank).* For every $k \ge 1$, every $S \in H$, every pair of disjoint subsets $A, B \subset H$ with $|A|, |B| \ge k + 1$, and every $(a, b) \in H^{2k}$, define the weight $\hat{\omega}_S[\alpha, u] := S + \mathrm{par}(u)$ for $\alpha \in A$ and $1 + S + \mathrm{par}(u)$ for $\alpha \in B$, and let the $k$-round affine fold operate independently at each $\alpha \in A \sqcup B$ via $\hat{z}^{(j+1)}[\alpha, v] = (1 + a_j)\hat{z}^{(j)}[\alpha, 0v] + (a_j + b_j \alpha)\hat{z}^{(j)}[\alpha, 1v]$ and $\hat{\omega}^{(j+1)}[\alpha, v] = (1 + a_j)\hat{\omega}^{(j)}[\alpha, 0v] + a_j\hat{\omega}^{(j)}[\alpha, 1v]$. Then the $1 + 4k$ linear functionals on $\hat{z} \in H^{(A \sqcup B) \times \{0, 1\}^k}$ given by $\tilde{\mu} = \langle \hat{z}, \hat{\omega}_S \rangle$ and $(u_{j,0}, u_{j,2}, e_{j,0}, e_{j,1})_{j=0}^{k-1}$ are linearly independent.

*Step 2: Proof of Claim by induction on $k \ge 1$.* Recall that in characteristic 2, in round $j$ with even/odd halves $(m_e, m_o)$ and $(w_e, w_o)$:
$$u_{j,0} = \langle m_e, w_e \rangle, \quad u_{j,2} = \langle m_e + m_o, w_e + w_o \rangle, \quad e_{j,0} = \langle N m_o, w_e \rangle, \quad e_{j,1} = \langle N m_o, w_o \rangle.$$
Consider a vanishing linear combination of all $1 + 4k$ functionals:
$$L(\hat{z}) := \lambda_{\tilde{\mu}} \tilde{\mu} + \sum_{j=0}^{k-1} \big(\lambda_{j,0} u_{j,0} + \lambda_{j,2} u_{j,2} + \eta_{j,0} e_{j,0} + \eta_{j,1} e_{j,1}\big) \equiv 0.$$

*Base case $k = 1$ ($|A|, |B| \ge 2$).* At $k = 1$, for $\alpha \in A$ we have $(w_e[\alpha], w_o[\alpha]) = (S, 1 + S)$, and for $\alpha \in B$ we have $(1 + S, S)$; note $w_e + w_o = 1$ identically. Collecting coefficients of $\hat{z}_e[\alpha]$ and $\hat{z}_o[\alpha]$ in $L(\hat{z}) \equiv 0$:
- Coefficient of $\hat{z}_e[\alpha]$: $(\lambda_{\tilde{\mu}} + \lambda_{0,0}) S + \lambda_{0,2} = 0$ on $A$ and $(\lambda_{\tilde{\mu}} + \lambda_{0,0})(1 + S) + \lambda_{0,2} = 0$ on $B$. Adding the two equations gives $\lambda_{\tilde{\mu}} + \lambda_{0,0} = 0$, and then $\lambda_{0,2} = 0$.
- Coefficient of $\hat{z}_o[\alpha]$: $\lambda_{\tilde{\mu}}(1 + S) + \alpha\big(\eta_{0,0} S + \eta_{0,1}(1 + S)\big) = 0$ for all $\alpha \in A$, and $\lambda_{\tilde{\mu}} S + \alpha\big(\eta_{0,0}(1 + S) + \eta_{0,1} S\big) = 0$ for all $\alpha \in B$. Because $|A|, |B| \ge 2$, each affine polynomial in $\alpha$ has zero constant and linear terms: $\lambda_{\tilde{\mu}}(1 + S) = \lambda_{\tilde{\mu}} S = 0 \implies \lambda_{\tilde{\mu}} = \lambda_{0,0} = 0$, and $\begin{pmatrix} S & 1 + S \\ 1 + S & S \end{pmatrix} \begin{pmatrix} \eta_{0,0} \\ \eta_{0,1} \end{pmatrix} = 0$. The determinant is $S^2 + (1 + S)^2 = 1 \neq 0$, yielding $\eta_{0,0} = \eta_{0,1} = 0$.

*Inductive step $k \ge 2$ ($|A|, |B| \ge k + 1$).* Notice that after round $0$, $\hat{\omega}^{(1)}[\alpha, v] = (S + a_0) + \mathrm{par}(v)$ on $A$ and $1 + (S + a_0) + \mathrm{par}(v)$ on $B$, which is $\hat{\omega}_{S'}$ with $S' = S + a_0$. Also, because $k \ge 2$, the even and odd round-0 weight vectors $w_e[\alpha], w_o[\alpha] \in H^{2^{k-1}}$ satisfy $w_e[\alpha] + w_o[\alpha] = \mathbf{1}$ (the all-ones vector) and are linearly independent for every $\alpha$ (entries at $u_1 = 0, 1$ have determinant $1$).

For any $\alpha \in A \sqcup B$ and any $v \in H^{2^{k-1}}$, plug the round-0 kernel vector $(\hat{z}_e[\alpha], \hat{z}_o[\alpha]) = ((a_0 + b_0 \alpha) v,\, (1 + a_0) v)$ (zero at all other $\alpha'$) into $L$. This vector maps to $0$ under the round-0 fold, annihilating all rounds $j \ge 1$. Collecting the coefficients of the linearly independent vectors $w_e[\alpha]$ and $w_o[\alpha]$ in the inner product with $v$ gives two affine polynomials in $\alpha$ vanishing at all $\alpha \in A \sqcup B$ (at least $2k + 2 \ge 6$ points), forcing all four coefficients to vanish:
- Coeff of $w_e[\alpha]$: $(\lambda_{\tilde{\mu}} + \lambda_{0,0} + \lambda_{0,2}) a_0 + \lambda_{0,2}(1 + a_0) = 0$ and $(\lambda_{\tilde{\mu}} + \lambda_{0,0} + \lambda_{0,2}) b_0 + \eta_{0,0}(1 + a_0) = 0$.
- Coeff of $w_o[\alpha]$: $\lambda_{\tilde{\mu}}(1 + a_0) + \lambda_{0,2} = 0$ and $\lambda_{0,2} b_0 + \eta_{0,1}(1 + a_0) = 0$.

We split on whether $a_0 = 1$:
- **Case 1: $a_0 \neq 1$.** Because $1 + a_0 \neq 0$, we solve the four kernel equations directly in terms of $c_1 := \lambda_{0,0}$ (in characteristic 2, where $(1 + a_0) + a_0 = 1$):
  1. The third equation gives $\lambda_{0,2} = (1 + a_0)\lambda_{\tilde{\mu}}$.
  2. Substituting $\lambda_{0,2}$ into the first equation gives $(\lambda_{\tilde{\mu}} + \lambda_{0,0}) a_0 + (1 + a_0)\lambda_{\tilde{\mu}} = 0$, hence $\lambda_{\tilde{\mu}} = a_0 \lambda_{0,0} = c_1 a_0$ and $\lambda_{0,2} = c_1 a_0(1 + a_0)$.
  3. The second equation gives $\eta_{0,0}(1 + a_0) = (\lambda_{\tilde{\mu}} + \lambda_{0,0} + \lambda_{0,2}) b_0 = (1 + a_0)^2 c_1 b_0$, hence $\eta_{0,0} = c_1 b_0(1 + a_0)$.
  4. The fourth equation gives $\eta_{0,1}(1 + a_0) = \lambda_{0,2} b_0 = c_1 a_0(1 + a_0) b_0$, hence $\eta_{0,1} = c_1 b_0 a_0$.

  Direct expansion confirms that this exact round-0 combination equals $c_1 \langle \hat{z}^{(1)}, \hat{\omega}^{(1)} \rangle$. Therefore $L(\hat{z})$ collapses identically to $c_1 \tilde{\mu}^{(1)} + \sum_{j=1}^{k-1}(\dots)$ as a linear functional of $\hat{z}^{(1)}$. Because $1 + a_0 \neq 0$, the round-0 fold $(\hat{z}_e[\alpha], \hat{z}_o[\alpha]) \mapsto (1 + a_0)\hat{z}_e[\alpha] + (a_0 + b_0 \alpha)\hat{z}_o[\alpha]$ is surjective onto $H^{2^{k-1}}$ at every $\alpha \in A \sqcup B$. By the induction hypothesis for $k - 1$ (with $S' = S + a_0$ and $|A|, |B| \ge k + 1 > k$), $c_1 = 0$ and all round $j \ge 1$ coefficients vanish, forcing all round-0 coefficients to vanish.
- **Case 2: $a_0 = 1$.** The four kernel equations reduce to $\lambda_{0,2} = 0$, $\lambda_{\tilde{\mu}} = \lambda_{0,0} =: c_1$, and $(\lambda_{\tilde{\mu}} + \lambda_{0,0} + \lambda_{0,2}) b_0 = 0$ (automatic). Because $1 + a_0 = 0$, the round-0 fold is $\hat{z}^{(1)}[\alpha] = (1 + b_0 \alpha)\hat{z}_o[\alpha]$ (independent of $\hat{z}_e[\alpha]$), and the round-0 contribution of $\hat{z}_e[\alpha]$ vanishes identically since $\lambda_{\tilde{\mu}} + \lambda_{0,0} = 0$ and $\lambda_{0,2} = 0$. Write the rounds $j \ge 1$ part of $L$ as $\sum_{\alpha \in A \sqcup B} \langle \hat{z}^{(1)}[\alpha], \Psi_{\ge 1}(\alpha) \rangle$, where each entry of $\Psi_{\ge 1}(\alpha) \in H^{2^{k-1}}$ is a polynomial in $\alpha$ of degree at most $k - 1$ (each later fold multiplies by degree $\le 1$ in $\alpha$, and $e_{j, 0}, e_{j, 1}$ contribute one factor of $\alpha$ at their round and none after). Set $\eta' := \eta_{0,0} + \eta_{0,1}$. Collecting the coefficient of $\hat{z}_o[\alpha]$ in $L(\hat{z}) \equiv 0$, and using $w_o[\alpha] = \mathbf{1} + w_e[\alpha]$, gives for every $\alpha \in A \sqcup B$:
  $$c_1 w_o[\alpha] + \alpha\big(\eta_{0,1}\mathbf{1} + \eta' w_e[\alpha]\big) + (1 + b_0 \alpha) \Psi_{\ge 1}(\alpha) = 0.$$
  Notice that $\Psi_{\ge 1}(\alpha)$ depends on $\alpha$ only through the polynomial entries and the constant bit $\mathbf{1}[\alpha \in B]$, meaning it equals a single polynomial $\Psi_{\ge 1, A}(\alpha)$ on $A$ and $\Psi_{\ge 1, B}(\alpha)$ on $B$, each of degree $\le k - 1$.
  - *Subcase 2a: $b_0 \neq 0$.* On $A$, the LHS is a vector of polynomials in $\alpha$ of degree at most $k$ that vanishes at all $|A| \ge k + 1$ points; hence it is the zero polynomial in $H^{2^{k-1}}[T]$. Evaluate at $T = b_0^{-1}$ (which kills $(1 + b_0 T)\Psi_{\ge 1, A}(T)$):
    $$c_1 w_{o, A} + b_0^{-1}(\eta_{0,1}\mathbf{1} + \eta' w_{e, A}) = (c_1 + b_0^{-1}\eta_{0,1})\mathbf{1} + (c_1 + b_0^{-1}\eta') w_{e, A} = 0.$$
    Because $k \ge 2$, $\mathbf{1}$ and $w_{e, A}$ are linearly independent in $H^{2^{k-1}}$, forcing $c_1 = b_0^{-1}\eta_{0,1} = b_0^{-1}\eta'$. The same evaluation on $B$ gives $(c_1 + b_0^{-1}\eta_{0,1})\mathbf{1} + (c_1 + b_0^{-1}\eta') w_{e, B} = 0$, which gives the same equations: $c_1 b_0 = \eta_{0,1} = \eta'$. Substituting $\eta_{0,1} = \eta' = c_1 b_0$ back into the polynomial identity gives:
    $$c_1(1 + b_0 T) w_{o, A} + (1 + b_0 T)\Psi_{\ge 1, A}(T) \equiv 0 \implies c_1 w_{o, A} + \Psi_{\ge 1, A}(T) \equiv 0$$
    (and identically $c_1 w_{o, B} + \Psi_{\ge 1, B}(T) \equiv 0$ on $B$, noting that $w_{o, A} = \hat{\omega}^{(1)}_A$ and $w_{o, B} = \hat{\omega}^{(1)}_B$ when $a_0 = 1$). Thus the $(k-1)$-round functional $c_1 \tilde{\mu}^{(1)} + \sum_{j=1}^{k-1}(\dots)$ vanishes identically on all of $H^{(A \sqcup B) \times \{0, 1\}^{k-1}}$. By the induction hypothesis for $k - 1$, $c_1 = 0$ and all round $j \ge 1$ coefficients vanish, hence $\eta_{0,1} = \eta' = \eta_{0,0} = 0$.
  - *Subcase 2b: $b_0 = 0$.* Now $(1 + b_0 \alpha) = 1$, and we examine the all-zeros coordinate $v = \mathbf{0} \in \{0, 1\}^{k-1}$. For every later round $j \ge 1$, the fold multiplier along the all-zeros path is $\prod_{t=1}^{j-1}(1 + a_t)$ (degree $0$ in $\alpha$), and $e_{j, 0}, e_{j, 1}$ act only on odd halves $v_j = 1$ (zero at $\mathbf{0}$). Hence $\Psi_{\ge 1, A}(\alpha)[\mathbf{0}]$ and $\Psi_{\ge 1, B}(\alpha)[\mathbf{0}]$ are **constants independent of $\alpha$**. Because $|A|, |B| \ge 2$, the $\alpha^1$ coefficient at coordinate $\mathbf{0}$ must vanish on both $A$ and $B$: $\eta_{0,1} + \eta' S = 0$ and $\eta_{0,1} + \eta'(1 + S) = 0$, forcing $\eta' = \eta_{0,1} = \eta_{0,0} = 0$. The remaining equation $c_1 \hat{\omega}^{(1)}[\alpha] + \Psi_{\ge 1}(\alpha) = 0$ for all $\alpha \in A \sqcup B$ then triggers the induction hypothesis for $k - 1$, giving $c_1 = 0$ and all remaining coefficients $= 0$. $\square$

---

### 2.5 Lemma (c): Overflow Coefficients

- **Status:** Holds after changes.
- **Changes required:** Move the projection boundary from $K_i$ to $D_i = B_i + r_i$ with $2^{\lceil \log_2 k_i \rceil} \mid D_i$, and reserve the top $r_{\mathrm{hi}, i} = k_i$ seed rows $[D_i - k_i, D_i)$ exclusively for overflow generation.
- **Cost:** $k_i$ extra seed rows per lane ($3$ to $5$ rows/lane, already counted inside $r_i$); $0$ extra overflow wire bytes (level $i$ still sends $k_i$ overflow elements). Prover and verifier overflow evaluation cost stays $O(k_i)$ per leaf.

**Lemma (c).** For every level $i \in \{0, \dots, R - 1\}$, every witness and lower randomness $(\mathrm{main}_i, \mathrm{aux}_i, R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S^{\mathrm{lo}}_i)$, and **every** $(a^{(i)}, b^{(i)}) \in H^{2 k_i}$ (including cases where one or more $b_{i, j} = 0$), the level-$i$ overflow vector $h^{(i)} = (h_{D_i}, \dots, h_{D_i + k_i - 1}) \in H^{k_i}$ depends exclusively on the top $k_i$ seed rows $S^{\mathrm{hi}}_i$ (at $[D_i - k_i, D_i)$) and the public challenges $(a^{(i)}, b^{(i)})$, and has **zero dependence** on every coordinate in $[0, D_i - k_i)$. Consequently, simulating $h^{(i)}$ by running the honest overflow recurrence on fresh dummy $\tilde{S}^{\mathrm{hi}}_i \leftarrow H^{2^{k_i} \cdot k_i}$ reproduces its exact distribution with zero statistical error.

**Proof.** In each round $j \in \{0, \dots, k_i - 1\}$, the overflow recurrence adds $\bar{\kappa}_{\mathrm{tz}(D_i)} m^{(j)}_o[D_i - 1]$ to the lowest overflow slot and shifts existing overflow upward by $1$. In the operator $N_{D_i}(v)[s] = \bar{\kappa}_z(v[s-1] + \mathbf{1}[s-1+2^z < D_i]\, v[s-1+2^z])$, the partner index $s - 1 + 2^z \ge s$ moves values strictly downward or in place; only the term $v[s-1]$ moves values upward, by at most $+1$ index per application. By induction on round $j \in \{0, \dots, k_i - 1\}$, any coordinate vector initially supported on $[0, D_i - k_i)$ remains supported on $[0, D_i - k_i + j) \subseteq [0, D_i - 1)$ at the start of round $j$; hence its entry at index $D_i - 1$ is identically $0$ in every round $j = 0, \dots, k_i - 1$. Therefore $h^{(i)}$ is a linear function of $S^{\mathrm{hi}}_i$ alone. Because $S^{\mathrm{hi}}_i$ is uniform and independent of $(\mathrm{main}_i, \mathrm{aux}_i, R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S^{\mathrm{lo}}_i)$, and because every downstream effect of $S^{\mathrm{hi}}_i$ on opened leaves $f_i[Q_i]$ (and on $h_\star$ at $R - 1$) is independently re-randomized by $S^{\mathrm{lo}}_i$ (Lemmas (a) and (f)), replacing $S^{\mathrm{hi}}_i$ by dummy $\tilde{S}^{\mathrm{hi}}_i$ in the simulator is exact for all $(a^{(i)}, b^{(i)}) \in H^{2 k_i}$. $\square$

---

### 2.6 Lemma (d): Two Out-of-Domain Answers Per Root

- **Status:** Holds after changes.
- **Changes required:** Adopt ZOOK's private zero-evader OOD rule (ZOOK Lemma 9.4 and Construction 11.1, checked against ePrint `2026/391` §9, §11) at **every** root $i = 0, \dots, R - 1$ (including commit-time `root_0`): place 2 uniform pad coordinates $R_{\mathrm{ood}, i} \in H^2$ inside `aux_i`, squeeze $M_i \leftarrow \mathrm{GL}_2(H)$ alongside $z_{i, 1}, z_{i, 2} \leftarrow H$, and evaluate $\widehat{m}^{\mathrm{msg}}_i(z_{i, j})$ on `main_i + aux_i` only (excluding $Z_{\mathrm{mask}, i}$ and $S_i$).
- **Cost:** $0$ extra proof bytes (still 2 field elements per root), $2$ total field coordinates per level (not per lane), negligible prover cost ($M_i R_{\mathrm{ood}, i}$ is 4 field multiplies).

**Lemma (d).** For every level $i \in \{0, \dots, R - 1\}$, every $(\mathrm{main}_i, \mathrm{aux}_i)$, every $z_{i, 1}, z_{i, 2} \in H$, and every $M_i \in \mathrm{GL}_2(H)$, over uniform $R_{\mathrm{ood}, i} \leftarrow H^2$, the OOD answer pair $y_i = (\widehat{m}^{\mathrm{msg}}_i(z_{i, 1}),\, \widehat{m}^{\mathrm{msg}}_i(z_{i, 2}))^T + M_i R_{\mathrm{ood}, i}$ is **uniform in $H^2$** and independent of $(Z_{\mathrm{mask}, i}, S_i)$.

**Proof.** Because $M_i \in \mathrm{GL}_2(H)$ is invertible and $R_{\mathrm{ood}, i}$ is uniform in $H^2$ and independent of $(\mathrm{main}_i, \mathrm{aux}_i, Z_{\mathrm{mask}, i}, S_i)$, the affine shift $R_{\mathrm{ood}, i} \mapsto (\widehat{m}^{\mathrm{msg}}_i(z_{i, 1}), \widehat{m}^{\mathrm{msg}}_i(z_{i, 2}))^T + M_i R_{\mathrm{ood}, i}$ is a bijection on $H^2$. Hence $y_i$ is exactly uniform in $H^2$. Because $\widehat{m}^{\mathrm{msg}}_i$ excludes $(Z_{\mathrm{mask}, i}, S_i)$, the row of $y_i$ in the block-triangular table has zeros under $(Z_{\mathrm{mask}, i}, S_i)$, eliminating any coupling between $y_i$ and later blocks. $\square$

---

### 2.7 Lemma (e): Passage From One Level to the Next

- **Status:** Holds after changes.
- **Changes required:** Carry all $E_{i-1} = D_{i-1} - K_{i-1}$ folded non-main coordinates of level $i - 1$ into level $i$'s `aux_i` block as ordinary data (not as reused hiding randomness), and inject fresh $(R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S_i)$ at every level $i \ge 1$.
- **Cost:** Level $i$ carries $\mathrm{carry}_i = E_{i-1}$ coordinates across its $2^{k_i}$ lanes ($A_{\mathrm{used}, i} = 7$ to $25$ rows/lane at $i \ge 1$) plus fresh $p_i + r_i$ random rows/lane (exact totals in Section 3).

**Lemma (e).** Folded randomness $(\bar{R}_{\mathrm{ood}, i-1}, \bar{Z}_{\mathrm{mask}, i-1}, \bar{S}_{i-1})$ produced by level $i - 1$ cannot be reused as fresh hiding randomness for level $i$. Placing all $E_{i-1}$ folded non-main coordinates in `aux_i` and adding fresh $(R_{\mathrm{ood}, i}, Z_{\mathrm{mask}, i}, S_i)$ makes level $i$'s transcript and opened leaves conditionally independent of $(\mathrm{main}_i, \mathrm{aux}_i) = m_{\mathrm{folded}}^{(i-1)}$ given only level $i$'s entry claim $\sigma_i = \langle m_{\mathrm{folded}}^{(i-1)}, \omega_{\mathrm{entry}, i} \rangle$ (which is already determined by level $(i-1)$'s public outputs $\sigma'_{i-1}$ and $\bar{v}_{i-1}[Q_{i-1}]$).

**Proof.**
*Non-reusability of level-$(i - 1)$ randomness:* After level $i - 1$ folds its $2^{k_{i-1}}$ lanes down to 1 vector $m_{\mathrm{folded}}^{(i-1)}$ of length $D_{i-1}$, the $r_{i-1}$ folded seed coordinates $\bar{S}_{i-1}$ are already constrained by the $Q_{i-1}$ folded-leaf equations $\bar{v}_{i-1, q} = \mathrm{Enc}_{D_{i-1}}(m_{\mathrm{folded}}^{(i-1)})(\tilde{\beta}(x_q))$. When $\bar{S}_{i-1}$ is reshaped across level $i$'s $2^{k_i}$ lanes, it occupies only $\lceil r_{i-1} / 2^{k_i} \rceil$ rows per lane (about 2 to 8 rows, far below $Q_i + k_i \in [34, 64]$) and is correlated across lanes by level $(i-1)$'s opened leaves and overflow. Similarly, $\bar{Z}_{\mathrm{mask}, i-1}$ has lost $1 + 4 k_{i-1}$ linear degrees of freedom to level $(i-1)$'s round records and carries nonzero folded weight into level $i$.

*Fresh level-$i$ randomness:* Treating the entire folded vector $m_{\mathrm{folded}}^{(i-1)}$ (both its $K_{i-1}$ main entries and its $E_{i-1}$ non-main entries) as the fixed input $(\mathrm{main}_i, \mathrm{aux}_i)$ to level $i$, level $i$'s initial claim before adding level $i$'s OOD and mask terms is $\sigma_{\mathrm{entry}, i} = \sigma'_{i-1} + \sum_{q=1}^{Q_{i-1}} \lambda_i^q \bar{v}_{i-1, q}$, which is a deterministic function of level $(i-1)$'s already-simulated outputs $(\sigma'_{i-1}, f_{i-1}[Q_{i-1}], h^{(i-1)})$. By backward induction from level $R - 1$ (Lemma (f)) and Lemmas (a)–(d) applied at level $i$, the entire tail transcript from level $i$ through level $R - 1$ depends on $(\mathrm{main}_i, \mathrm{aux}_i)$ **solely** through $\sigma_{\mathrm{entry}, i}$. Consequently, level $i$ leaks no additional linear constraints on level $(i-1)$'s randomness $(R_{\mathrm{ood}, i-1}, Z_{\mathrm{mask}, i-1}, S_{i-1})$ beyond $(\sigma'_{i-1}, f_{i-1}[Q_{i-1}], h^{(i-1)})$. $\square$

---

### 2.8 Lemma (f): Final Message and Closing Scalar Rounds

- **Status:** Holds after changes.
- **Changes required:** Bundle a single-lane base-case mask $g = \mathrm{Enc}_D(m_\star)$ ($m_\star \leftarrow H^D$, $D = D_{R-1}$) into the leaves of `root_{R-1}`; set level $(R-1)$'s mask block to $p_{R-1} = 2^{m_{R-1} - 1}$ immediately below $B_{R-1}$ with the 2-row coset weight $\omega_{Z, R-1}$ and $r_{\mathrm{lo}, R-1} = Q_{R-1} + 1$ lower seeds; run the affine base-case combination $(1 + a_\star) m_{\mathrm{final}} + (a_\star I + b_\star N_D) m_\star$ over $(a_\star, b_\star) \leftarrow \mathcal{U}_\star$ (sending $\mu_\star, e_\star, m^*, h_\star$); subtract $\langle m^*_{\mathrm{aux}}, \omega_{\mathrm{final, aux}} \rangle$ and run Binary Jolt's existing `res` scalar closing rounds on $m^*_{\mathrm{main}}$.
- **Cost:** Wire overhead is 3 field elements ($\mu_\star, e_\star, h_\star = 48$ B) + 1 grinding nonce (8 B, 7–8 bits) + $16 E_{R-1}$ bytes for the auxiliary tail of $m^*$ (1,984 B at `log_T` 20; 1,792 B at `log_T` 22; 1,664 B at `log_T` 24). Prover overhead is one single-lane NTT of size $n_{R-1} \le 2^{15}$ (below 1% of level $(R-1)$'s $2^{k_{R-1}}$-lane NTT).

**Lemma (f).** At the final level $i = R - 1$ (write $k = k_{R-1}$, $D = D_{R-1}$, $B = B_{R-1}$, $p = p_{R-1} = 2^a$ with $p / 2 \ge k + 2$, $M = B - p$), for every $(\mathrm{main}_{R-1}, \mathrm{aux}_{R-1})$ satisfying the entry claim $\sigma_{\mathrm{entry}, R-1}$, every $\varepsilon_{R-1} \in H^\times$, every $(a^{(R-1)}, b^{(R-1)}) \in H^{2k}$, and every $(a_\star, b_\star) \in \mathcal{U}_\star$:
1. The operator $T := a_\star I + b_\star N_D : H^D \to H^D$ is invertible and preserves the lower block-triangular structure $[0, M) \mid [M, B) \mid [B, D)$.
2. Over uniform $(R_{\mathrm{ood}, R-1}, Z_{\mathrm{mask}, R-1}, S^{\mathrm{hi}}_{R-1}, S^{\mathrm{lo}}_{R-1}, m_\star)$, the real final-level view $(y_{R-1},\, \tilde{\mu}_{R-1},\, \text{rounds}_{R-1},\, h^{(R-1)},\, m^*,\, e_\star,\, h_\star,\, \mu_\star,\, f_{R-1}[Q_{R-1}],\, g[Q_{R-1}],\, \text{closing\_rounds})$ is **identically distributed** to the output of $\mathcal{S}$.

**Proof.**
*Step 1: Spectrum and invertibility of $T = a_\star I + b_\star N_D$.* Let $L = \lceil \log_2 D \rceil$ (hence $D \le 2^L$). Any eigenvalue $\lambda \in \bar{H}$ of $N_D$ with eigenvector $v \neq 0$ corresponds to a nonzero polynomial $P_v$ of degree $< D$ satisfying $P_v(X) \cdot (X + \lambda) = c X_D(X)$ for some scalar $c \in \bar{H}$. This forces $(X + \lambda) \mid X_D(X) = \prod_{l \in \mathrm{bits}(D)} \widehat{W}_l(X)$, and therefore $\lambda \in \bigcup_{l \in \mathrm{bits}(D)} S_l \subseteq S_L$. Thus $\mathrm{spec}(N_D) \subseteq S_{\lceil \log_2 D \rceil}$. Because $(a_\star, b_\star) \in \mathcal{U}_\star$ satisfies $b_\star \neq 0$ and $z_\star := a_\star / b_\star \notin S_{\lceil \log_2 D \rceil}$, $T = b_\star (z_\star I + N_D)$ is **invertible** on $H^D$. Moreover, because $N_D$ is block lower-triangular across $[0, M) \mid [M, B) \mid [B, D)$ (Section 1.2), its inverse $T^{-1}$ (a polynomial in $N_D$ by Cayley–Hamilton) is also block lower-triangular across $[0, M) \mid [M, B) \mid [B, D)$.

*Step 2: Eliminating $m_\star$ via the bijection $m_\star \leftrightarrow m^*$.* Condition on any values of $(R_{\mathrm{ood}, R-1}, Z_{\mathrm{mask}, R-1}, S_{R-1})$. Because $T$ is invertible, the map $m_\star \mapsto m^* = (1 + a_\star) m_{\mathrm{final}} + T m_\star$ is a bijection on $H^D$. Therefore **$m^*$ is uniform in $H^D$ and completely independent of $(R_{\mathrm{ood}, R-1}, Z_{\mathrm{mask}, R-1}, S_{R-1})$**. Substituting $m_\star = T^{-1}(m^* + (1 + a_\star) m_{\mathrm{final}})$ expresses the remaining three base-case quantities in terms of $m^*$ and $m_{\mathrm{final}}$:
- **$\mu_\star$:** Taking inner product of $m^* = (1 + a_\star) m_{\mathrm{final}} + a_\star m_\star + b_\star N_D(m_\star)$ with $\omega_{\mathrm{final}}$ gives $\langle m^*, \omega_{\mathrm{final}} \rangle = (1 + a_\star)\sigma'_{R-1} + a_\star \mu_\star + b_\star e_\star$. Since $a_\star \neq 0$ on $\mathcal{U}_\star$, $\mu_\star$ is deterministically fixed by $(m^*, \sigma'_{R-1}, e_\star)$, matching step 7 of $\mathcal{S}$.
- **$g[Q_{R-1}]$:** Evaluating the polynomial identity $P_{m^*}(X) + b_\star h_\star X_D(X) = (1 + a_\star) P_{\mathrm{final}}(X) + (a_\star + b_\star X) P_{m_\star}(X)$ at each $\tilde{\beta}(x_q)$ deterministically fixes $g(x_q)$ from $(m^*, h_\star, \bar{v}_q)$, matching step 8 of $\mathcal{S}$.
- **Closing scalar rounds:** Because $m^*$ is uniform in $H^D$ independent of all other variables, $m^*_{\mathrm{main}}$ is uniform in $H^{K_{R-1}}$ independent of all other variables, and running the honest closing prover on $m^*_{\mathrm{main}}$ matches step 9 of $\mathcal{S}$.

It remains to verify the exact joint uniformity of (i) $e_\star$ together with $(\tilde{\mu}_{R-1}, \text{rounds}_{R-1})$ over $Z_{\mathrm{mask}, R-1}$, and (ii) $h_\star$ together with $f_{R-1}[Q_{R-1}]$ over $S^{\mathrm{lo}}_{R-1}$, conditioned on $m^*$ (and $y_{R-1}, h^{(R-1)}$).

*Step 3: Exact rank $2 + 4k$ for $(e_\star, \tilde{\mu}_{R-1}, \text{rounds}_{R-1})$ on $Z_{\mathrm{mask}, R-1}$.* Substituting $m_\star = T^{-1}(m^* + (1 + a_\star) m_{\mathrm{final}})$ into $e_\star = \langle N_D m_\star, \omega_{\mathrm{final}} \rangle$ yields
$$e_\star = \langle N_D T^{-1} m^*,\, \omega_{\mathrm{final}} \rangle + (1 + a_\star)\langle N_D T^{-1} m_{\mathrm{final}},\, \omega_{\mathrm{final}} \rangle.$$
Because $T^{-1}$ and $N_D$ are block lower-triangular on $[0, M) \mid [M, B) \mid [B, D)$ and $\omega_{\mathrm{final}}$ vanishes on $[B, D)$, the term $\langle N_D T^{-1} m_{\mathrm{final}}, \omega_{\mathrm{final}} \rangle$ has **zero dependence on seeds $S_{R-1}$**, and its Jacobian with respect to $Z_{\mathrm{mask}, R-1}$ acts purely on the diagonal block $[M, B)$. Moreover, $1 + a_\star \neq 0$ on $\mathcal{U}_\star$.

We now determine the diagonal block $N_D|_{[M, B)}$. Because $M = B - p$ with $p = 2^a$ and $2p \mid B$, for every $t \in [1, p)$, $N_D$ matches $N_p$, and at $t = 0$ ($s = M$), $\mathrm{tz}(M) = a$, giving $N_D(v)[M] = \bar{\kappa}_a v[B - 1]$. In polynomial terms, $X \cdot X_{M + t} = X_M \cdot (X \cdot X_t)$ for $t < p - 1$, while for $t = p - 1$ we have $X \cdot X_{B - 1} \equiv \bar{\kappa}_a X_M \pmod{X_B}$ (because bit $a$ of $M$ is $1$, carrying $X_p = \widehat{W}_a$ into $1$ modulo $\widehat{W}_a(X) + 1$). Thus $N_D|_{[M, B)}$ represents multiplication by $X$ modulo $\widehat{W}_a(X) + 1$, whose $p = 2^a$ distinct roots are the **coset** $C_a := S_a + \beta_a \subset S_{a+1} \subseteq S_{\lceil \log_2 D \rceil}$. Splitting $C_a$ into $A := S_{a-1} + \beta_a$ and $B' := S_{a-1} + \beta_{a-1} + \beta_a$ (each of size $p / 2 \ge k + 2$), on $C_a$ we have $\widehat{W}_{a-1}(\alpha) + \widehat{W}_{a-1}(\beta_a) = \mathbf{1}[\alpha \in B']$. Therefore the 2-row coset weight $\omega_{Z, R-1}$ of Section 1.2 diagonalizes to the exact eigenbasis weight $\hat{\omega}_S[\alpha, u] = S + \mathrm{par}(u)$ on $A$ and $1 + S + \mathrm{par}(u)$ on $B'$ (with $S = 0$).

In this eigenbasis on $A \sqcup B'$, $N_D T^{-1}$ multiplies eigenvalue $\alpha \in A \sqcup B'$ by $\frac{\alpha}{a_\star + b_\star \alpha}$ (well-defined because $z_\star \notin S_{\lceil \log_2 D \rceil} \supseteq C_a$). Scaling by $(1 + a_\star)^{-1} \varepsilon_{R-1}^{-1}$, we must show that adding the single linear functional
$$\phi_\star(\hat{z}) := \sum_{\alpha \in A \sqcup B'} \frac{\alpha}{a_\star + b_\star \alpha}\, \hat{z}^{(k)}[\alpha]\, \hat{\omega}^{(k)}[\alpha]$$
to the $1 + 4k$ functionals of Lemma (b) gives **exact rank $2 + 4k$** whenever $|A|, |B'| \ge k + 2$, $z_\star \notin A \sqcup B'$, and $(1 + a_j, a_j + b_j z_\star) \neq (0, 0)$ for all $j < k$ (all guaranteed by $\mathcal{U}_\star$).

*Proof of the $2 + 4k$ extension by induction on $k \ge 1$.* Consider $\theta \phi_\star(\hat{z}) + L(\hat{z}) \equiv 0$.
- *Base case $k = 1$ ($|A|, |B'| \ge 3$).* Note $\hat{z}^{(1)}[\alpha] = (1 + a_0)\hat{z}_e[\alpha] + (a_0 + b_0 \alpha)\hat{z}_o[\alpha]$, $\hat{\omega}^{(1)}[\alpha] = S' := S + a_0$ on $A$ and $1 + S'$ on $B'$. Multiplying the $\hat{z}_e[\alpha]$ and $\hat{z}_o[\alpha]$ coefficient equations by $(a_\star + b_\star \alpha)$ yields polynomials in $\alpha$ of degree at most $2$ that vanish on $|A| \ge 3$ and $|B'| \ge 3$ points, hence vanish identically in $H[T]$. Evaluating at $T = z_\star$:
  $$\theta z_\star (1 + a_0) S' = 0, \quad \theta z_\star (1 + a_0)(1 + S') = 0, \quad \theta z_\star (a_0 + b_0 z_\star) S' = 0, \quad \theta z_\star (a_0 + b_0 z_\star)(1 + S') = 0.$$
  Since $z_\star \neq 0$, $(1 + a_0, a_0 + b_0 z_\star) \neq (0, 0)$, and $(S', 1 + S') \neq (0, 0)$, this forces $\theta = 0$, reducing to Lemma (b).
- *Inductive step $k \ge 2$ ($|A|, |B'| \ge k + 2$).* Plugging the round-0 kernel vector $((a_0 + b_0 \alpha)v, (1 + a_0)v)$ annihilates $\hat{z}^{(1)}$ and hence annihilates $\phi_\star$ as well as all rounds $j \ge 1$. Thus the exact same four kernel equations from Lemma (b) hold unchanged.
  - In **Case 1 ($a_0 \neq 1$)**, round 0 collapses to $c_1 \tilde{\mu}^{(1)}$, and since the round-0 fold is surjective onto $H^{2^{k-1}}$ at every $\alpha$, the induction hypothesis for $k - 1$ immediately forces $\theta = 0$ and all coefficients $= 0$.
  - In **Case 2 ($a_0 = 1$)**, $\hat{z}^{(1)}[\alpha] = (1 + b_0 \alpha)\hat{z}_o[\alpha]$, and $\phi_\star$ enters the $\hat{z}_o[\alpha]$ equation as $\theta \frac{\alpha}{a_\star + b_\star \alpha}(1 + b_0 \alpha)\Phi_{\star, A/B'}(\alpha)$, where $\Phi_{\star, A}(\alpha), \Phi_{\star, B'}(\alpha) \in H^{2^{k-1}}[\alpha]$ have degree at most $k - 1$ in $\alpha$ (coming from rounds $1, \dots, k - 1$). Multiplying the $\hat{z}_o[\alpha]$ equation on $A$ (and on $B'$) by $(a_\star + b_\star \alpha)$ produces a polynomial in $H^{2^{k-1}}[T]$ of degree at most $k + 1$ vanishing on $|A| \ge k + 2$ (and $|B'| \ge k + 2$) points, hence identically zero in $H^{2^{k-1}}[T]$. Evaluate at $T = z_\star$:
    $$\theta z_\star (1 + b_0 z_\star) \Phi_{\star, A}(z_\star) = 0, \qquad \theta z_\star (1 + b_0 z_\star) \Phi_{\star, B'}(z_\star) = 0.$$
    Here $z_\star \neq 0$ and $1 + b_0 z_\star = a_0 + b_0 z_\star \neq 0$ (since $a_0 = 1$ and $(a_\star, b_\star) \in \mathcal{U}_\star$). Moreover, $\Phi_{\star, A}(z_\star)[v] = \prod_{j=1}^{k-1} ((1 + a_j)\mathbf{1}[v_j = 0] + (a_j + b_j z_\star)\mathbf{1}[v_j = 1]) \cdot \hat{\omega}^{(k)}_A$ (and similarly with $\hat{\omega}^{(k)}_{B'} = 1 + \hat{\omega}^{(k)}_A$). Since $(1 + a_j, a_j + b_j z_\star) \neq (0, 0)$ for every $j \ge 1$, there exists a bitstring $v^* \in \{0, 1\}^{k-1}$ for which the product is nonzero, and at least one of $\hat{\omega}^{(k)}_A, \hat{\omega}^{(k)}_{B'}$ is nonzero. Hence at least one of $\Phi_{\star, A}(z_\star)[v^*], \Phi_{\star, B'}(z_\star)[v^*]$ is nonzero, forcing $\theta = 0$ and reducing to Lemma (b).

*Step 4: Exact rank $2^k |Q_{R-1}^{\mathrm{dist}}| + 1$ for $(f_{R-1}[Q_{R-1}], h_\star)$ on $S^{\mathrm{lo}}_{R-1}$.* Evaluate the polynomial identity
$$P_{m^*}(X) + b_\star h_\star X_D(X) = (1 + a_\star) P_{\mathrm{final}}(X) + (a_\star + b_\star X) P_{m_\star}(X)$$
at $X = z_\star = a_\star / b_\star$. Because $a_\star + b_\star z_\star = 0$ and $b_\star X_D(z_\star) \neq 0$ (since $z_\star \notin S_{\lceil \log_2 D \rceil}$), we obtain the exact closed-form identity:
$$h_\star = \frac{P_{m^*}(z_\star) + (1 + a_\star) P_{\mathrm{final}}(z_\star)}{b_\star X_D(z_\star)}.$$
Now fix $(m^*, R_{\mathrm{ood}, R-1}, Z_{\mathrm{mask}, R-1}, S^{\mathrm{hi}}_{R-1})$ (note that $m^*$, $y_{R-1}$, rounds, $e_\star$, and $h^{(R-1)}$ have zero dependence on $S^{\mathrm{lo}}_{R-1}$). Because $P_{\mathrm{final}}(X) = P_{\mathrm{unproj}}^{(k)}(X) + H_{R-1}(X)$, the contribution of the lower seeds $S^{\mathrm{lo}}_{R-1}$ (size $r_{\mathrm{lo}, R-1} = Q_{R-1} + 1$ per lane) to $P_{\mathrm{final}}(z_\star)$ is
$$\Delta P_{\mathrm{final}}(z_\star) = X_B(z_\star) \sum_{u \in \{0, 1\}^k} c_u(z_\star) \sum_{t=0}^{Q_{R-1}} S^{\mathrm{lo}}_{R-1, u}[t]\, X_t(z_\star).$$
Because $z_\star \notin L_{R-1} \supseteq Q_{R-1}^{\mathrm{dist}}$, the $|Q_{R-1}^{\mathrm{dist}}| + 1 \le Q_{R-1} + 1$ points $\{\tilde{\beta}(x) : x \in Q_{R-1}^{\mathrm{dist}}\} \cup \{z_\star\}$ are **pairwise distinct**. By Lagrange interpolation on $H[X]_{\le Q_{R-1}}$ (using $X_B(\tilde{\beta}(x)) \neq 0$ and $X_B(z_\star) \neq 0$), for every lane $u$ independently, the $|Q_{R-1}^{\mathrm{dist}}| + 1$ evaluations $(\Delta f_{R-1, u}(x))_{x \in Q_{R-1}^{\mathrm{dist}}}$ together with $\Delta S^{\mathrm{lo}}_{R-1, u}(z_\star)$ are independent uniform elements of $H$. Finally, because $(1 + a_j, a_j + b_j z_\star) \neq (0, 0)$ for all $j < k$ on $\mathcal{U}_\star$, the vector $(c_u(z_\star))_{u \in \{0, 1\}^k}$ has at least one nonzero entry, and $(1 + a_\star) / (b_\star X_D(z_\star)) \neq 0$. Therefore $h_\star$ is **uniform in $H$ and independent of $f_{R-1}[Q_{R-1}]$** (and of all prior variables). This completes Lemma (f) and Theorem 2.1. $\square$

*(Sanity note: the algebraic block-isolation of $N_D$ was verified in exact modular arithmetic over $\mathbb{F}_{10^9 + 7}$ on the concrete L0–L3 layouts below, and the full $2 + 4k$ rank theorem and base-case simulator equivalence were machine-checked over $\mathbb{F}_{2^8}$ across 25 adversarial and random challenge instances, including $a_j = 1$ and $b_j = 0$.)*

---

## 3. Private Coordinate Budget

### 3.1 General Formulas

At each level $i \in \{0, \dots, R - 1\}$ with fold width $k_i$ ($2^{k_i}$ lanes), main lane length $K_i = 2^{c_i}$, and query count $Q_i$:

- **Carried auxiliary rows per lane:** $A_{\mathrm{used}, i} = \lceil (\mathrm{carry}_i + 2) / 2^{k_i} \rceil$, where $\mathrm{carry}_0 = M_{\mathrm{stage}}$ and $\mathrm{carry}_i = E_{i-1}$ for $i \ge 1$.
- **Mask rows per lane:**
  $$p_i = \begin{cases} 2^{\lceil \log_2(2(k_i + 1)) \rceil} & (i < R - 1), \\ 2^{m_{R-1} - 1} & (i = R - 1). \end{cases}$$
- **Seed rows per lane:**
  $$r_i = \mathrm{align\_up}\!\big(Q_i + \mathbf{1}[i = R - 1] + k_i,\; 2^{\lceil \log_2 k_i \rceil}\big).$$
- **Aligned block boundaries and degree increase $E_i = D_i - K_i$ per lane:**
  - Intermediate levels ($i < R - 1$): $M_i = \mathrm{align\_up}(K_i + A_{\mathrm{used}, i},\, 2 p_i)$, $2^{m_i} = 2^{\lceil \log_2(r_i + k_i) \rceil}$, $B_i = \mathrm{align\_up}(M_i + p_i,\, 2^{m_i})$, $D_i = B_i + r_i$.
  - Final level ($i = R - 1$): $2^{m_{R-1}} = 2^{\lceil \log_2 \max(r_{R-1} + k_{R-1},\, 4(k_{R-1} + 2)) \rceil}$, $p_{R-1} = 2^{m_{R-1} - 1}$, $B_{R-1} = \mathrm{align\_up}(K_{R-1} + A_{\mathrm{used}, R-1} + p_{R-1},\, 2^{m_{R-1}})$, $M_{R-1} = B_{R-1} - p_{R-1}$, $D_{R-1} = B_{R-1} + r_{R-1}$.
- **Fresh random field elements sampled at level $i$:** $2^{k_i}(p_i + r_i) + 2$, plus $D_{R-1}$ elements for $m_\star$ at level $R - 1$.

### 3.2 Concrete Tables at `log_T` 20, 22, and 24 (Set 5 `r1-s2`)

We evaluate the budget using [E6](E6-fold-rule.md)'s level tables (`scripts/binary_jolt_johnson_schedules.json`, set 5 `r1-s2`) and [M1-4](M1-4-wire-census.md)'s stage-pad counts (`M_stage` = 793, 829, 865 for Public RV64I via $G + 70 = 363 + 18 \log_T + 70$, and 4,830 for the scaled Full C26 configuration). A helpful consequence of level-0 alignment ($2^{m_0} = 256$) is that **every $M_{\mathrm{stage}} \le 7{,}166$ (covering all Public RV64I and all Full M1-4 counts from 793 to 4,830) gives the exact same $B_0 = K_0 + 256$ and the exact same lane degree $D_0$**. Only if $M_{\mathrm{stage}}$ grows past 7,166 (such as [E2b](E2b-mask-placement.md)'s 8,192 synthetic cap) does $B_0$ step up by 256 to $K_0 + 512$.

Below we show the **fixed-point re-optimized query counts $Q_i^{\mathrm{ZK}}$** (certified under release grinding caps in Section 5, where $Q_i^{\mathrm{ZK}}$ and $r_i$ converge simultaneously) alongside E6's release $Q_i$. For each level, $E_i = D_i - K_i$ is the total per-lane degree extension (including alignment gaps $g_1, g_2$), and `fresh/lane` $= p_i + r_i$ counts the fresh private random rows per lane.

#### `log_T = 20` ($R = 3$; Public RV64I $M_{\mathrm{stage}} = 793$ and Full $M_{\mathrm{stage}} = 4{,}830$ share identical $B_i, D_i, E_i$)

| Level | $2^{k_i}$ | $K_i$ | $Q_i \to Q_i^{\mathrm{ZK}}$ | $A_{\mathrm{used}}$ (RV64I / Full) | $p_i$ | $r_i$ ($r_{\mathrm{lo}} + r_{\mathrm{hi}}$) | $E_i$ / lane (% of $K_i$) | Fresh / lane | Fresh total (all lanes) | [E2b](E2b-mask-placement.md) assumed (L0 only) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 65,536 | $226 \to 228$ | 25 / 151 | 16 | 240 ($228 + 5$) | 496 (0.76%) | 256 | 8,194 | 227 seeds (252 / 378 incl. stage) |
| 1 | 32 | 2,048 | $57 \to 59$ | 16 / 16 | 16 | 64 ($59 + 5$) | 192 (9.38%) | 80 | 2,562 | 0 |
| 2 | 8 | 256 | $48 \to 54$ | 25 / 25 | 32 | 60 ($55 + 3$) | 124 (48.44%) | 92 | 1,118 (incl. $m_\star$) | 0 |
| **Total** | | | $+10$ draws | | | | **23,008 extended cells** | | **11,874 random fields** | **7,264 seeds** (L0 only) |

*(At $M_{\mathrm{stage}} = 8{,}192$: level 0 has $A_{\mathrm{used}} = 257$, $B_0 = K_0 + 512$, $Q_0^{\mathrm{ZK}} = 229$, $E_0 = 752$; levels 1 and 2 are unchanged with $A_{\mathrm{used}, 1} = 24$ and identical $B_1, D_1, B_2, D_2$.)*

#### `log_T = 22` ($R = 3$; Public RV64I $M_{\mathrm{stage}} = 829$ and Full $M_{\mathrm{stage}} = 4{,}830$ share identical $B_i, D_i, E_i$)

| Level | $2^{k_i}$ | $K_i$ | $Q_i \to Q_i^{\mathrm{ZK}}$ | $A_{\mathrm{used}}$ (RV64I / Full) | $p_i$ | $r_i$ ($r_{\mathrm{lo}} + r_{\mathrm{hi}}$) | $E_i$ / lane (% of $K_i$) | Fresh / lane | Fresh total (all lanes) | [E2b](E2b-mask-placement.md) assumed (L0 only) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 262,144 | $221 \to 222$ | 26 / 151 | 16 | 232 ($222 + 5$) | 488 (0.19%) | 248 | 7,938 | 222 seeds (248 / 373 incl. stage) |
| 1 | 32 | 8,192 | $57 \to 57$ | 16 / 16 | 16 | 64 ($57 + 5$) | 192 (2.34%) | 80 | 2,562 | 0 |
| 2 | 16 | 512 | $39 \to 41$ | 13 / 13 | 32 | 48 ($42 + 4$) | 112 (21.88%) | 80 | 1,906 (incl. $m_\star$) | 0 |
| **Total** | | | $+3$ draws | | | | **23,552 extended cells** | | **12,406 random fields** | **7,104 seeds** (L0 only) |

*(At $M_{\mathrm{stage}} = 8{,}192$: level 0 has $A_{\mathrm{used}} = 257$, $B_0 = K_0 + 512$, $Q_0^{\mathrm{ZK}} = 222$, $E_0 = 744$; levels 1 and 2 are unchanged.)*

#### `log_T = 24` ($R = 4$; Public RV64I $M_{\mathrm{stage}} = 865$ and Full $M_{\mathrm{stage}} = 4{,}830$ share identical $B_i, D_i, E_i$)

| Level | $2^{k_i}$ | $K_i$ | $Q_i \to Q_i^{\mathrm{ZK}}$ | $A_{\mathrm{used}}$ (RV64I / Full) | $p_i$ | $r_i$ ($r_{\mathrm{lo}} + r_{\mathrm{hi}}$) | $E_i$ / lane (% of $K_i$) | Fresh / lane | Fresh total (all lanes) | [E2b](E2b-mask-placement.md) assumed (L0 only) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 1,048,576 | $217 \to 217$ | 28 / 151 | 16 | 224 ($217 + 5$) | 480 (0.05%) | 240 | 7,682 | 218 seeds (246 / 369 incl. stage) |
| 1 | 32 | 32,768 | $57 \to 57$ | 16 / 16 | 16 | 64 ($57 + 5$) | 192 (0.59%) | 80 | 2,562 | 0 |
| 2 | 16 | 2,048 | $39 \to 39$ | 13 / 13 | 16 | 44 ($39 + 4$) | 108 (5.27%) | 60 | 962 | 0 |
| 3 | 16 | 128 | $30 \to 34$ | 7 / 7 | 32 | 40 ($35 + 4$) | 104 (81.25%) | 72 | 1,386 (incl. $m_\star$) | 0 |
| **Total** | | | $+4$ draws | | | | **24,896 extended cells** | | **12,592 random fields** | **6,976 seeds** (L0 only) |

*(At $M_{\mathrm{stage}} = 8{,}192$: level 0 has $A_{\mathrm{used}} = 257$, $B_0 = K_0 + 512$, $Q_0^{\mathrm{ZK}} = 218$, $E_0 = 736$; levels 1–3 are unchanged.)*

### 3.3 Comparison With E2b's `Q + 1` Assumption

[E2b](E2b-mask-placement.md) assumed $e_0 = M_{\mathrm{stage}}/32 + Q_0 + 1$ extra rows per lane at level 0 and zero extra rows at later levels (`E2b-mask-placement.md` §A0):
- **At level 0:** Our exact fresh randomness per lane is $p_0 + r_0 = 240$ to $256$ rows (compared with E2b's $Q_0 + 1 = 218$ to $227$), an increase of only **22 to 29 random rows/lane** ($+16$ mask rows, $+4$ overflow seeds, plus rounding to a multiple of 8). Including the zero alignment gap below $B_0 = K_0 + 256$, total degree growth $E_0$ is $480$ to $496$ rows/lane (compared with E2b's 355 to 378 at 4,096 cells, and actually **smaller** than E2b's 474 to 483 at 8,192 cells for every $M_{\mathrm{stage}} \le 7{,}166$). Level 0's query shift ($+2, +1, 0$ at `log_T` 20, 22, 24) matches E2b's release-cap estimate ($+2, +1, 0$) identically.
- **At later levels ($i \ge 1$):** E2b omitted later levels entirely (its "What I did not check" section flagged this). Our construction adds 192 rows/lane at level 1, 108 to 124 rows/lane at level 2, and 104 rows/lane at level 3 (`log_T` 24). Because $K_i$ shrinks by $2^{k_i}$ at each level, $E_i / K_i$ reaches **21.9% to 81.3%** at the final level, driving the remaining query increases ($+8, +2, +4$ draws on levels $1$ through $R - 1$) and adding $16 E_{R-1} = 1{,}664$ to $1{,}984$ wire bytes to the masked final vector $m^*$. Total fixed ZK wire overhead (mask claims + base-case scalars + 1 nonce + $m^*_{\mathrm{aux}}$) is **2,088 B (`log_T` 20), 1,896 B (`log_T` 22), and 1,784 B (`log_T` 24)**, before the small query deltas.

---

## 4. Code Requirements for Specification S3

Today's WHIR codebase (`crates/binary-jolt-pcs`, `crates/binary-jolt-verifier`, `crates/binary-jolt-planner`) cannot execute this construction directly ([`E2b-mask-placement.md`](E2b-mask-placement.md) §A0). Specification S3 must require eight targeted changes:

1. **Shifted coset domain $L_i = S_{d_i} + \beta_{32}$.** Update `crates/binary-jolt-verifier/src/whir/code.rs::DomainTable`, `domain_coordinate`, `crates/binary-jolt-verifier/src/whir/fold.rs::fold_leaf`, `crates/binary-jolt-verifier/src/whir/projection.rs::overflow_correction`, and `crates/binary-jolt-pcs/src/ntt.rs::Encoder` to evaluate and fold on $S_{d_i} + \beta_{32}$ (shifting $\widehat{W}_0(x) = \beta(x) + \beta_{32}$ and propagating $\widehat{W}_l(\beta_{32})$ through the additive NTT twiddles and verifier coordinate lookup).
2. **Extended non-power-of-two lane length $D_i = B_i + r_i$ in encoder and schedule.** Extend `crates/binary-jolt-pcs/src/commit.rs::commit_through`, `crates/binary-jolt-pcs/src/ntt.rs::Encoder`, `crates/binary-jolt-verifier/src/whir/params.rs::Schedule::validate_records`, and `crates/binary-jolt-verifier/src/whir/verify.rs::check_levels` to carry explicit per-level $(A_{\mathrm{used}, i}, M_i, p_i, B_i, r_i, D_i)$ with $D_i + k_i < n_i$ and $2^{\lceil \log_2 k_i \rceil} \mid D_i$, instead of fixing lane length to $K_i = 2^{c_i}$.
3. **General non-power-of-two projection $N_{D_i}$ and factored overflow $X_{D_i}$.** Generalize `crates/binary-jolt-verifier/src/whir/projection.rs::Projection` (`gather` truncating partners $\ge D_i$, `carry` returning $\bar{\kappa}_{\mathrm{tz}(D_i)}$), `crates/binary-jolt-pcs/src/affine.rs::AffineLevel::fold_overflow`, and `crates/binary-jolt-verifier/src/whir/projection.rs::overflow_correction` (computing $X_{D_i}(\tilde{\beta}(x)) = \prod_{l \in \mathrm{bits}(D_i)} \widehat{W}_l(\tilde{\beta}(x))$ instead of $\widehat{W}_{c_i}(\beta(x))$). The $k_i \le 8$ overflow length still fits comfortably inside `OverflowScratch` (limit 64).
4. **Private OOD zero-evader at every root (including commit-time `root_0`).** Extend `crates/binary-jolt-pcs/src/sample.rs::row_answers`, `crates/binary-jolt-verifier/src/whir/sample.rs`, and `crates/binary-jolt-verifier/src/whir/verify/body.rs` to squeeze $M_i \leftarrow \mathrm{GL}_2(H)$ alongside $z_{i,1}, z_{i,2}$, evaluate $\widehat{m}^{\mathrm{msg}}_i$ strictly on `main_i + aux_i` (indices $t < 2^{k_i} K_i + \mathrm{carry}_i$), and add $M_i R_{\mathrm{ood}, i}$.
5. **In-codeword mask claim $\tilde{\mu}_i$ and nonzero challenge $\varepsilon_i \in H^\times$.** Add one 16-byte mask claim $\tilde{\mu}_i$ before each level's entry phase in `crates/binary-jolt-verifier/src/whir/wire.rs` and `crates/binary-jolt-verifier/src/whir/verify/body.rs::Entry`, squeeze $\varepsilon_i \leftarrow H^\times$ in the same entry phase, and apply the 2-row weight $\omega_{Z, i}$ on $[M_i, M_i + p_i)$.
6. **Suffix weight evaluator outside the $2^{k_i} K_i$ cube.** Extend `crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight`, `crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body`, `crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::run`, and `crates/binary-jolt-pcs/src/open/body/` so that the prover and verifier fold the explicit auxiliary weights (stage-pad weights at level 0, carried folded weights, query weights $X_{2^{k_i} s + u}(\tilde{\beta}(x_q))$, OOD weights, and 2-row mask weights) on $[K_i, B_i)$ alongside the multilinear cube on $[0, K_i)$.
7. **Bundled affine base case at level $R - 1$.** Extend level-$(R-1)$ leaf hashing in `crates/binary-jolt-pcs/src/commit.rs` and `crates/binary-jolt-verifier/src/whir/merkle.rs` to hash $g(x)$ alongside the $2^{k_{R-1}}$ lanes in each leaf; add $(\mu_\star, e_\star)$, the $\mathcal{U}_\star$ challenge + grinding site, $(m^* \in H^{D_{R-1}}, h_\star)$, verifier reconstruction of $g(x_q)$, and subtraction of $\langle m^*_{\mathrm{aux}}, \omega_{\mathrm{final, aux}} \rangle$ before `closing_rounds`.
8. **Planner certification for extended ZK degrees and base-case affine round.** Extend `binary-jolt-planner` (`crates/binary-jolt-planner/src/levels.rs`, `crates/binary-jolt-planner/src/phases.rs`, `crates/binary-jolt-planner/src/certificate.rs`, `crates/binary-jolt-planner/src/search.rs`) to compute the coupled fixed point $(D_i, A_{0,i}, Q_i)$ across all $R$ levels and certify the base-case affine round at level $R - 1$.

---

## 5. Soundness Impact Audit

We check every hypothesis of Binary Jolt's soundness certificate (`docs/book/src/07-soundness.md`, `docs/book/src/security/proofs.md`, `docs/book/src/appendix/proof-supplements.md`, and `crates/binary-jolt-planner/src/{bounds.rs, levels.rs, phases.rs}`). Statements about `2026/2863` below are not checked against its text and are taken from Binary Jolt's book and planner code.

### 5.1 Hypotheses That Do Not Change

1. **Affine-combiner MCA law (Theorem 4.10 of `2026/2863`, not checked against text; taken from `crates/binary-jolt-planner/src/bounds.rs`).** Theorem 4.10 bounds mutual correlated agreement for any Reed–Solomon code $\mathrm{RS}[H, L_i, d]$ on an arbitrary evaluation set $L_i \subset H$ of size $n_i$ with degree bound $d < n_i$. Shifting $L_i$ from $S_{d_i}$ to the affine coset $S_{d_i} + \beta_{32}$ and replacing power-of-two $K_i$ by general $D_i$ changes no hypothesis of Lemma 3.2 (Johnson list size) or Theorem 4.10, provided $D_i + k_i < n_i$ (`johnson_shape`) and $A_{0, i}^2 > n_i (D_i + k_i - 1)$.
2. **OOD zero-evader separation (`crates/binary-jolt-planner/src/phases.rs::separation_error`).** By ZOOK Lemmas 9.4, 9.5, and 9.11 (checked against ePrint `2026/391` §9) and the direct $\mathrm{GL}_2(H)$ calculation: for any two distinct message-and-pad pairs $(m^{\mathrm{msg}}, R_{\mathrm{ood}}) \neq (m'^{\mathrm{msg}}, R'_{\mathrm{ood}})$, the collision probability over $(z_{i,1}, z_{i,2}) \leftarrow H^2$ and $M_i \leftarrow \mathrm{GL}_2(H)$ is at most $\max\{((N_{\mathrm{msg}, i} - 1)/q)^2,\, 1/(q^2 - 1)\} = ((N_{\mathrm{msg}, i} - 1)/q)^2$ (for $N_{\mathrm{msg}, i} \ge 3$). Excluding $(Z_{\mathrm{mask}, i}, S_i)$ from OOD is sound because level 0 extracts $(\mathrm{main}_0, \mathrm{aux}_0)$ and level $i \ge 1$ checks level $(i-1)$'s folded word inside $(\mathrm{main}_i, \mathrm{aux}_i)$. Across all levels of `log_T` 20, 22, and 24, the separation error remains between $2^{-192.4}$ and $2^{-224.2}$, well below `COMMIT_SAMPLE_ERROR_BITS = 176`.
3. **Entry batching units (`crates/binary-jolt-planner/src/bounds.rs::sample_batching_units`).** Adding the mask claim $\varepsilon_i \tilde{\mu}_i$ with $\varepsilon_i \leftarrow H^\times$ to level $i$'s entry phase adds **zero** batching units to `sample_batching_units(nu, 2, ell) = max(nu + 2*(ell - 1), 2*ell)`:
   - Every candidate $u \in \Lambda_i$ matching $y_i$ shares the same $(\mathrm{main}_i, \mathrm{aux}_i, R_{\mathrm{ood}, i}) = p^*_i$ (except with OOD separation error), hence shares the exact same bridge or query discrepancy $\Delta_{\mathrm{main}}(\alpha \text{ or } \lambda_i; p^*_i)$.
   - All such $u$ with $\Delta_{\mathrm{mask}}(u) = 0$ fail on the **single** common event $\Delta_{\mathrm{main}} = 0$ (probability $\le \nu / q$).
   - Each such $u$ with $\Delta_{\mathrm{mask}}(u) \neq 0$ fails conditioned on $\alpha$ (or $\lambda_i$) at a unique $\varepsilon_i \in H^\times$ (probability $\le 1/(q - 1) < 2/q$).
   - Every candidate $u \in \Lambda_i$ not matching $y_i$ fails through $\gamma_i$ with probability $\le 2/q$.
   Summing over all $\ell_i$ candidates yields at most $\max(\nu + 2(\ell_i - 1),\, 2\ell_i) / q$, matching today's formula identically.

### 5.2 Terms That Move and Require Re-Certification

Four concrete terms move under the construction:

1. **Higher lane degree $d_i^{\mathrm{ZK}} = D_i + k_i - 1$ shifts the Johnson radius $\sqrt{n_i d_i^{\mathrm{ZK}}}$, list size $\ell_i$, MCA error, and far-agreement threshold $F_i$.**
   Because $D_i > K_i$ at every level, **today's recorded $A_{0, i}$ values fail the Johnson-radius check** ($A_{0, i}^2 > n_i d_i^{\mathrm{ZK}}$) at all three levels of `log_T` 20, at level 2 of `log_T` 22, and at level 3 of `log_T` 24 (where $D_3$ grows by $+81.25\%$), and inflate $\ell_i$ sharply on the remaining levels (`156 -> 519` at L0 of `log_T` 22, `89 -> 247` at L2 of `log_T` 24). Re-optimizing $A_{0, i}$ on the planner's existing $\eta$-grid (`crates/binary-jolt-planner/src/levels.rs::etas`) restores every hypothesis of Theorem 4.10 at the **same domain sizes $d_i$ and the same release `gq` caps**.
2. **One extra affine MCA round at the final level $R - 1$ (base case).**
   Level $(R-1)$'s base-case check applies Theorem 4.10 once more to the 2-word pair $(\bar{v}, g)$ at output degree $D_{R-1}$ and agreement $A_\star = A_{0, R-1} + k_{R-1} + 1$. Because $(1 + a_\star) u_e + (a_\star + b_\star X) u_o = f^*$ has degree $\le D_{R-1}$ and $b_\star \neq 0$, we automatically get $\deg(u_o) \le D_{R-1} - 1$, while any $X_{D_{R-1}}$ term in $u_e$ alters only the overflow coefficient $h_{D_{R-1}}$ and leaves $\pi_{< D_{R-1}}(u_e + H_{R-1}) = \pi_{< D_{R-1}}(u_e)$ intact for backward extraction.
   - **Far-agreement threshold at level $R - 1$:** moves by $+1$ from $F_{R-1} = A_{0, R-1} + k_{R-1} - 1$ to $F_{R-1}^{\mathrm{ZK}} = A_{0, R-1} + k_{R-1}$ (to yield agreement $\ge A_\star = A_{0, R-1} + k_{R-1} + 1$ for Theorem 4.10).
   - **Base-case grinding site:** adds one grinding site of **7 bits (`log_T` 20)** or **8 bits (`log_T` 22, 24)**, costing 8 wire bytes and $< 256$ hashes.
3. **Conditioning $(a_\star, b_\star)$ on $\mathcal{U}_\star$.**
   Restricting $(a_\star, b_\star)$ from $H^2$ to $\mathcal{U}_\star$ multiplies the base-case round error by $q^2 / |\mathcal{U}_\star| \le (1 - 2^{-112})^{-1} < 1 + 2^{-112}$, which changes no integer grinding bit (0.000 bits) and stays inside `bits_for` by a factor $> 2^{110}$.
4. **Total phase count $C$ and Fiat–Shamir composition.**
   Adding one base-case challenge phase at level $R - 1$ increases the opening's phase count by $+1$ (out of ~50 phases), keeping the average security level well above Binary Jolt's 127.133-bit target (`docs/book/src/07-soundness.md`). Also, `root_{R-1}` bundles $g(x)$ into the existing leaf rather than adding a new Merkle root, preserving the whole-run root-per-block bound $r \le 3$ (`docs/book/src/appendix/proof-supplements.md`).

### 5.3 Quantitative Re-Certification Summary (`log_T` 20, 22, 24; $M_{\mathrm{stage}} \le 7{,}166$)

Running the exact `crates/binary-jolt-planner/src/bounds.rs` (`johnson`, `affine_mca`) and `crates/binary-jolt-planner/src/phases.rs` (`positions_error`, `separation_error`, `sample_batching_units`) formulas on the fixed-point ZK lane degrees $D_i$ under release `gq` caps gives:

| `log_T` | Level | $d_i^{\mathrm{orig}} \to d_i^{\mathrm{ZK}}$ | Old $A_0$ valid? | New $A_0$ | $\ell_i^{\mathrm{orig}} \to \ell_i^{\mathrm{ZK}}$ | $Q_i \to Q_i^{\mathrm{ZK}}$ | Fold grinding `gf` (orig $\to$ ZK) | Base `g_*` | Entry bits (orig $\to$ ZK) | OOD sep (ZK) |
|---:|---:|---:|:---:|---:|---:|---:|---|---:|---:|---:|
| 20 | 0 | $65{,}540 \to 66{,}036$ | No | 93,240 | $78 \to 93$ | $226 \to 228$ ($+2$) | $[8^5] \to [9^5]$ | n/a | $9 \to 9$ | $2^{-201.9}$ |
| 20 | 1 | $2{,}052 \to 2{,}244$ | No | 8,740 | $75 \to 74$ | $57 \to 59$ ($+2$) | $[8^5] \to [8^5]$ | n/a | $9 \to 9$ | $2^{-212.6}$ |
| 20 | 2 | $258 \to 382$ | No | 1,853 | $41 \to 39$ | $48 \to 54$ ($+6$) | $[7^3] \to [7^3]$ | 7 | $8 \to 8$ | $2^{-224.2}$ |
| 22 | 0 | $262{,}148 \to 262{,}636$ | Yes ($\ell=519$) | 371,568 | $156 \to 156$ | $221 \to 222$ ($+1$) | $[9^5] \to [9^5]$ | n/a | $9 \to 9$ | $2^{-196.4}$ |
| 22 | 1 | $8{,}196 \to 8{,}388$ | Yes ($\ell=179$) | 33,487 | $76 \to 149$ | $57 \to 57$ ($+0$) | $[8^5] \to [9^5]$ | n/a | $9 \to 10$ | $2^{-206.6}$ |
| 22 | 2 | $515 \to 627$ | No | 4,700 | $87 \to 86$ | $39 \to 41$ ($+2$) | $[9^4] \to [9^3, 8]$ | 8 | $8 \to 8$ | $2^{-218.1}$ |
| 24 | 0 | $1{,}048{,}580 \to 1{,}049{,}060$ | Yes ($\ell=189$) | 1,485,220 | $156 \to 156$ | $217 \to 217$ ($+0$) | $[9^5] \to [9^5]$ | n/a | $9 \to 9$ | $2^{-192.4}$ |
| 24 | 1 | $32{,}772 \to 32{,}964$ | Yes ($\ell=88$) | 134,087 | $76 \to 76$ | $57 \to 57$ ($+0$) | $[8^5] \to [8^5]$ | n/a | $9 \to 9$ | $2^{-204.5}$ |
| 24 | 2 | $2{,}051 \to 2{,}159$ | Yes ($\ell=247$) | 17,113 | $89 \to 198$ | $39 \to 39$ ($+0$) | $[9^4] \to [10^4]$ | n/a | $8 \to 9$ | $2^{-211.7}$ |
| 24 | 3 | $131 \to 235$ | No | 3,026 | $93 \to 62$ | $30 \to 34$ ($+4$) | $[9^4] \to [8^4]$ | 8 | $8 \to 8$ | $2^{-223.0}$ |

Every level re-certifies inside the release grinding caps (at most 10 bits on any fold or entry site, and the original `gq` caps on every positions site), with **only $+10$, $+3$, and $+4$ total extra leaf queries** across the entire opening at `log_T` 20, 22, and 24.

RESULT: proved-with-changes All six hiding lemmas (a) through (f) are proved with perfect interactive HVZK (and negligible unsalted Merkle RO error below q_RO * 2^-490) under Binary Jolt's affine combiner after moving to the coset domain S_d + beta_32, adding aligned per-level mask and seed blocks with non-power-of-two N_D, using GL_2 private OOD samples, and bundling an affine base-case mask into the final root, with full Theorem 4.10 soundness preserved after planner re-certification of (A_0, Q).
