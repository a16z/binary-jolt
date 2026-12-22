# Spec: Hiding commitments and joint openings with ZkWhir

| Field | Value |
|---|---|
| Author(s) | Codex (draft for review) |
| Created | 2026-12-22 |
| Status | proposed |
| PR | Pending |

## Summary

A clear WHIR proof reveals samples of the witness, entire queried rows and the
last folded message. Hiding just the stage sends would leave these disclosures
intact. In zero-knowledge (ZK) mode, `ZkWhir` encodes the trace, pads and
opening randomness in one codeword. It authenticates all private reads in
one linear equation, keeps the affine combiner on every private level and
masks the final message. A separate planner catalogue determines which shapes
meet the security and resource bounds. This proposal (S3) enables no rows.

## Intent

### Goal

Implement a hiding commitment and one checked opening for each Binary Jolt
proof instance.

An **instance** is a single execution in version 1. A later chunk or cut
certificate also counts as an instance. A **source** is a committed table.
A **level** encodes several polynomials, called lanes, in one Merkle tree.
An opening folds lanes together until one vector remains. A **join** puts
the folded vectors of several sources into one new private level. The
**schedule** fixes the dimensions, draws, checks and costs for this process.

Use the binary field `F = GF(2^128)`, of size `q_F`. Reserve `q` for the
BitZ prime. The owner requires adaptive non-interactive zero knowledge with
hiding error at most `2^-128` in the [book's model](../docs/book/src/07-soundness.md),
and the existing 128-bit soundness target. The pending overview (S1) defines
the combined game and budgets. Neither property follows from a successful
round trip.

### Invariants

| Invariant | Enforcement and evidence |
|---|---|
| Both parties compute the same layout before any private draw. No live count or secret selects a row. | The checked plan rejects arithmetic overflow, a missing certificate or mismatched geometry. Compare symbolic counts with recorded events and both sides' offset maps. |
| A private root binds the message and fresh randomness before its sample draws. Every opening authenticates all its sources together. | The session type retains the root, parameters, points, matrix and answers. The finalizer consumes the checked source list and obligations. Test omissions and substitutions under fixed draws. |
| Each private level folds at least three variables, samples fewer positions than it has leaves and uses no leaf salt. | The schedule checker rejects an exhaustive or underseeded level, including a join or a one-level proof. Test the first supported size and its predecessor. |
| The prover never reveals an unpadded summand, an unmasked final vector or the private length of advice. | Typed equations, the packing check and the final affine check replace clear endpoints. Compare each observable with the simulator interface under P2, P3 and P9 below. |
| A private commitment opens once. Only a certified S6 boundary copy may open twice. | Consume a role-specific opening permit. Test replay within a package and reject any additional permit. Freshness across independently produced proofs is a prover obligation. |
| The clear adapter reproduces today's bytes, including the zero-extra commitment and opening. | Run the proof goldens, registration and session vectors and generated-table comparisons from the M2-0 baseline and S7. Never fall back to clear decoding. |

### Non-Goals

[S2](zk-pads-and-residual.md) defines binary sends and the residual check.
[S4](zk-hidden-shape.md) defines hidden execution shape.
[S5](zk-bitz.md) defines integer arithmetic and its planner.
[S6](zk-continuations.md) defines hand-offs and recursion.
[S7](zk-formats.md) alone assigns identifiers, tags, transcript encodings,
wire order and byte layouts inside epoch 1. S3 specifies their required
content, dependencies and size inputs. It does not hide the registered
program, change clear admission or certify CUDA, continuations or recursion
in version 1.

## Evaluation

### Acceptance Criteria

- [ ] **(a, d) Downstream driver.** Build the verifier alone for host and guest,
  and run a public and a committed counting loop through a downstream driver.
  Check the dependency graph on normal, build and dev edges. Compare the
  zero-extra adapter with the clear prover byte for byte, from key generation
  through the last squeeze.
- [ ] **(c) Planning.** Regenerate both catalogues independently. Require an
  empty diff for clear manifests of schedules, Rust selections, unkeyed
  tables and Lean outputs. Rebuild every ZK row and its witnesses with the
  production planner. Reproduce E7's ordinary and 8,192-pad controls
  at fixed geometry. Explain any differences when the production search
  changes the geometry, counts, phase bounds or pricing. Reject
  hand-entered parameters, a stale degree or an
  incomplete resource or error ledger.
- [ ] **(c, e) Layout.** Enumerate the supported geometry grid, including
  small inputs, capacity transitions, multiple sheets, the largest admitted
  reservations and each exception. Compare an independent bit-by-bit map
  with both implementations. Check every first and last bit, unaligned pad
  crossing, zero tail and one-past-end access. Exercise overflow, ties,
  no fit and a query count that changes the rounded seed count.
  Check the version 1 cutoff at `log_T` 11, 12, 15 and 16. Reject
  an unpadded small trace and any change to its logical execution length.
- [ ] **(c) Algebra.** Compare the shifted transform with direct evaluation,
  the projection with polynomial multiplication, and all folded weights,
  overflow corrections, reconstructed leaves and closing targets with
  dense reference arithmetic in `F`. Include non-power-of-two lengths,
  repeated positions, one level, multiple levels and a join. Compare direct
  bit reads with packed equations on both halves and on unaligned spans.
- [ ] **(a, c, d) Complete instances.** Freeze independent seeded proof,
  key, commitment, absorbed-byte and challenge vectors for both suites and
  every enabled route. Include S2's derived reads, S4's halt and advice,
  S5's worked MUL and quotient-only cases. Verify streamed and owned forms.
  Compare equal public shapes with different witnesses. Require identical
  schedules and bounds, and equal lengths at fixed draws and query sets.
  Vary the seed and check fresh roots and pads. Replay a seed exactly.
- [ ] **(e) Rejection.** With scripted draws, corrupt each target, pad
  mapping, packing message, sample, mask claim, round field, overflow,
  final coefficient, leaf tag, position, sibling and nonce in turn. Reject
  missing, duplicate, late or wrong-mode uses, forbidden challenges after
  retry exhaustion, wrong widths, crossed keys and trailing bytes. Check
  the failing relation directly when a changed transcript would fail earlier.
- [ ] **(c, d, e) Later profiles.** Before enabling S6, replay its spacing
  vector, both boundary variants and coincident and disjoint query sets.
  Check independent chunk and certificate cells, both allowed uses, a
  third-use rejection and the package byte ceiling. Test the last-node
  profile separately.
- [ ] **Release.** Require a machine check of every phase, the composed
  bounds and the measured budgets below. Require a human review record for
  P2, P3, P9 and their use in S1 for the exact catalogue, including P7 or P8
  where applicable. Reject a missing or mismatched record.

### Testing Strategy

Use the keep classes above on each new test, with a specific reason.
Class (a) covers the public contract, (c) a ground-truth invariant, (d)
wire compatibility and (e) soundness rejection. Keep the clear verifier,
wire, tamper, planner and Lean drift suites green. Run the focused clear
baseline with `cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden`.
M2-0 measured additional compatibility fixtures on the sync branch. Compare
against its archived bytes and digests when integrating that branch.
Add separate ZK proof, key, descriptor and session fixtures. Never refresh a
clear digest to accommodate a new row.

Start on CPU. Before enabling a device path, test mock dispatch failures
(e) and compare actual device and CPU bytes, leaves, recomputed paths,
folds, draws and least winning nonces (d) across thread counts, including
resident and recomputed codewords. Run small-field rank and simulator
checks (c) alongside production-field tests. These tests cannot establish
the security claims.

### Performance

At `log_T = 22` the plan §5 sets whole-proof caps of **+10% bytes** (aim
+6.5%), **+10% prover time** and **+20% verifier time**. Compare each of
public RV64I, committed production and all families with its own clear
fixture. Pair runs on the same host with fixed capacities, suite and worker
count. Predeclare the seed set and aggregation rule. Report serialized
lengths and a reconciled section ledger, elapsed times, peak resident and
device memory, retained trees and verifier work. Require unchanged clear
bytes and timing within measured noise. M5 measures the encoder and opening,
M5-9 the integrated first route and M8-5 the complete fixtures.

**Expected execution-stream bytes.** E7 computed the fixed sizes from
the verifier and estimated query bytes with the planner, rounding up
per level. These figures cover one public trace opening at the recorded
geometry. They exclude the common initial commitment and every other
proof section. E7 measured no serialized ZK proof. “Ordinary” denotes
the counts in the layout table below. “Both” also covers 8,192 fields.

| `log_T` | Carried fields | Clear bytes | ZK bytes | Fixed increase | Query increase | Total increase |
|---:|---|---:|---:|---:|---:|---:|
| 20 | Ordinary | 241,814 | 248,546 | 2,088 | 4,644 | 6,732 |
| 20 | 8,192 | 241,814 | 250,005 | 2,088 | 6,103 | 8,191 |
| 22 | Both | 265,079 | 268,753 | 1,896 | 1,778 | 3,674 |
| 24 | Both | 292,691 | 296,479 | 1,784 | 2,004 | 3,788 |

At 22 the estimate exceeds E7's 3 KiB opening allowance by 602 bytes
(computed from E7). Track that overrun separately from the whole-proof
percentage cap. Measure both on the integrated implementation.

**Clear comparison.** E6 computed expected trace opening sizes from source
of 241,663, 264,917 and 292,514 bytes at `log_T` 20, 22 and 24. At 22 the
affine extras account for 42 fields or 672 bytes. E2b estimated roughly
0–1,500 added bytes for first-level placement across the sweep, specifically
0 at fixed queries and 796 unsalted at the release cap at 22. That model
used only `Q+1` seeds at the first level. It omitted the later degree changes.
These planner prices include a variable nonce model. The execution stream
uses fixed-width nonces and inferred counts (E2b, computed from source).

**Ordinary layout, per report 12, unverified.** E7 reproduced the table
below from the layout formulas and the planner's own bound functions.
The ordinary examples use the clear one-sheet main dimensions and
793, 829 and 865 public pads respectively, or 4,830 full-profile pads.
E7 computed the same first seed offset through 7,166 carried fields at
entry. These examples exclude the complete S4 and S5 recount, packing,
additional sources and proof framing.

| `log_T` | Extra lane rows by level (% of main rows) | Fresh fields across levels | Extra position draws | Fixed extra opening bytes |
|---:|---|---:|---:|---:|
| 20 | 496 (0.76%), 192 (9.38%), 124 (48.44%) | 11,874 | 10 | 2,088 |
| 22 | 488 (0.19%), 192 (2.34%), 112 (21.88%) | 12,406 | 3 | 1,896 |
| 24 | 480 (0.05%), 192 (0.59%), 108 (5.27%), 104 (81.25%) | 12,592 | 4 | 1,784 |

The fixed estimate is `16(R + 3 + E_last) + 8` bytes for `R` mask claims,
three base-case scalars, the longer last vector and one positive grinding
site (per report 12, unverified). Changes to paths and other grinding sites
are separate. The proposal adds one proof nonce and one packing transcript
per instance. At S7's field width these cost 16 and `16 × 129 = 2,064`
bytes respectively before grinding (computed from the R1 ruling and
Frigo–shelat Figure 2). Tags and salts add zero transmitted bytes.

**Work and storage.** For a level with `l` lanes, `n` positions and `D`
coefficients per lane, charge `16 l D` bytes for the lane input and
`16 l n` for a resident encoding. Add `16(D+n)` for a resident final mask
and its encoding and `32(2n−1)` for a full binary tree. These are storage
counts computed from the field and digest widths in report 02 and E2b.
For the ordinary example at 22 the extended lane inputs total 23,552
extra fields or 376,832 bytes across all levels. Retaining the final
mask and its encoding adds 534,272 bytes for that level (computed
from E7's dimensions). Neither sum predicts peak memory.
At fixed `n,l` the prover shifts the transform and extends the input,
hashes the tags and last mask, folds the suffix and grinds the new sites.
Count butterflies, hashes, field operations, scratch and overlapping
lifetimes, including all sources retained at the join. The verifier
authenticates the actual paths, evaluates the suffix weights and reconstructs
one extra field per distinct last leaf. Measure these costs separately.
No paired ZK timings or peak-memory measurements establish the caps yet.
The plan sets no percentage cap on memory. Enforce each registered byte
ceiling and publish the measured peaks.

## Design

### Architecture

The admitted descriptor selects the scheme. The prover cannot select a
different verifier by changing a proof byte.

```text
public shape + candidate geometry
    -> symbolic verifier -> counts -> checked layout and schedule
    -> static key replay if committed, fresh advice identity if advised
    -> trace root and answers -> optional BitZ prime and auxiliary root
    -> stage and residual checks -> ordered equations
    -> one joint draw -> packing -> affine folds -> masked close
    -> exact consumption and acceptance
```

- `binary-jolt-zk-common` defines the public plan, checked offsets, typed
  equations, source identities, catalogue, labelled randomness and error
  inputs. It takes plain shape data. Both verifier-side crates use the
  verifier's lint policy.
- `binary-jolt-zk-verifier` defines `ZkWhir` and implements
  `crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme`.
  Extend the checked streaming, owned, borrowed, static replay and preparse
  interfaces to accept the complete planned request. Expose a checked
  stage runner and opening operations. Keep role construction sealed.
  A caller cannot convert unfinished work into a verification result.
  The verifier builds for the guest without the prover, PCS or CUDA.
- `binary-jolt-zk-prover` supplies a local driver with associated
  `Scheme = ZkWhir`, witnesses, seed streams, encoding and opening.
  E4 measured a working downstream verifier under backend 3. Rust rejected
  the foreign implementation of
  `crates/binary-jolt-prover/src/commitment/mod.rs::BitsCommitmentProver`.
  In M2-8 split the driver from scheme identity in the existing prover.
  Move setup, state, static and trace commits and opening methods to that
  driver. Parameterize preprocessing and the staged runner over it. Preserve
  a clear adapter. Expose the shared row and backend operations through
  `binary-jolt-pcs`. No existing crate depends on a ZK crate.

Protocol dimensions below are design requirements unless labelled as
estimates or measurements. Existing widths and packing conventions come
from source (reports 02, E4 and E6). The affine construction and budget
formulas are **per report 12, unverified**. They adapt ZOOK §§6, 9 and 11
to Binary Jolt's affine fold. ZOOK §12 supplies the separate residual
pattern used by S2. The joint entrance and repeated-use extension below
require additional arguments.

#### Public layout and one offset function

A **cell** holds one native field element or 128 packed bits. Number bits
from zero, least significant first. Let `T` be the cycle capacity and `P_C`
the committed sheet count after the clear placement rule. Keep the clear
trace prefix of `C = 2 T P_C` cells in global row order. A row contains
256 bit columns. Columns `128h+j` at global row `v` map to bit `j` of
cell `2v+h`. Preserve scheduled growth sheets. Append S4's witness bits
to the trace data, then the private randomness. Count the additional
witness separately from pad overhead.

Implement one pure function `layout(shape, geometry, schedule)`. It returns
typed half-open **logical bit ranges**, the map to **field coefficients**
and the per-level spans below. Use checked addition, multiplication,
shifts, ceiling division, alignment and narrowing throughout. Fail with a
typed layout error on overflow or inconsistent dimensions. Never allocate
from an unchecked extent.

```text
cursor = 128 C
take(name, bits):
    start = cursor
    cursor = checked_add(start, bits)
    ranges[name] = [start, cursor)
fields(name, count) = take(name, checked_mul(128, count))

take(shape_bits, W)
fields(stage, G)
fields(intermediate, I)
fields(residual, d_res (k_res + 1))
fields(covers, 2)
fields(product_target, 1)
take(integer, L (b + 136))
fields(bridge, 129)
fields(opening_mask, l_0 p_0)
fields(sample_pad, 2)
fields(seed, l_0 r_0)
logical_end = cursor
end = align_up(logical_end, 128)
take(zero_tail, end - logical_end)
```

For a single proof, use these counts and orders.

1. `W = 64 + n_bc + T + (1+log_T) Σ_c B_c + A` bits. Here `n_bc` is the
   bytecode index width, `B_c` the class capacities and `A` the advice
   capacity in bytes, zero when absent. Store endpoint, cycles, class
   activity and borrows, then advice prefix in
   [S4's order](zk-hidden-shape.md#shape-columns-and-check-order).
2. `G` counts the binary sends in [S2](zk-pads-and-residual.md#send-inventory)
   in event then lane order, including every hosted S5 binary send once.
   Store `I` intermediate pads in dependency order. These cells hold pads,
   never products that depend on later challenges.
3. For `n_pair` product pairs use `k_res = ceil(log2(max(4,n_pair)))` and
   `d_res = 4`. Store `σ[i,e]` with `i = 0..k_res` inclusive, then
   `e = 0..d_res−1` inside each row, followed by `ξ_A, ξ_B, π_C`.
   Keep the minimum even for the empty S2 residual.
4. Use S5's `L` prime sends in event order and `b = 128−r_max` from its
   candidate chain. Bit `j` of pad `i` is at `integer.start+i(b+136)+j`.
   The width follows R1, per report 11, unverified (P6). With no arithmetic
   take zero bits. Never align individual pads or expose the prime scalars.
5. Store the packing cells defined below, then the opening mask, the two
   sample pads and seeds. Within each rectangular block vary the lane
   first, then the row. At a last level the independent base mask is a
   separate lane polynomial in the same tree. It has no logical read.
   For an advice or auxiliary source the packed data forms the main block,
   with no stage, shape, integer or bridge allocation. Only the instance's
   trace or certificate stores the bridge. At later levels replace the
   application ranges with the carried vector.

**One alignment, two index spaces.** No `take` inserts a gap. In particular
a native field after an odd bit count still has exactly 128 bits. Map whole
native fields as units. Never split one across coefficients or treat bit
extraction as field-linear. For the trace, enumerate the following
coefficient sequence after the main block.

- Collect the bits of `shape_bits` then `integer` into one stream. Give
  stream bit `j` bit `j mod 128` of coefficient `floor(j/128)`. Use the
  single `zero_tail` for its unused high bits. Next place the native stage,
  intermediate, residual, covers, target and bridge fields in logical order.
  Thus `carry_0 = ceil((W+L(b+136))/128) + G + I + d_res(k_res+1) + 3 + 129`.
- Scatter the two sample pads immediately after that carry, and the
  opening masks and seeds at their prescribed lane offsets below. This
  permutation reconciles R1 X07 with the algebraic block order. Physical
  zero rows needed by the projection have no logical indices. They do
  count towards degree, storage and transform work.
- Reject a term outside its named range, a bit/field type mismatch, an
  alias across roles or access to the tail. Check exact use of allocated
  randomness. Initialize all extension, alignment and unused packing
  positions to zero. Give them zero application weight. Check unused
  packing bits and main input extension with the padding equations below.
  Physical gaps around the mask and seed blocks have zero entry weight.
  The transform extension beyond `D` is implicit in the degree bound.
  Never zero a folded carry just because its input slot was slack.

The three lengths are distinct. The logical length ends at `logical_end` before
the tail. The **transform span** is the next power of two above or equal
to the lane coefficient count `D`. The **code size** is `n` evaluations
per lane. The evaluation offset below is a field element, independent of
the bit offsets. In clear mode use the existing packed prefix with no
extra inputs, no shift, the old schedule, hashes and transcript. This
case bypasses the private layout entirely.

#### Sizing and schedule selection

Run the counting verifier of [S4](zk-hidden-shape.md#pad-region-sizing)
on each candidate geometry, before committing. Fix configuration, suite,
mode, role, program geometry, capacities, placement, model, arithmetic
chain and source geometry. Count after compression and alias elimination
and before evaluating any challenge. Keep structural zeros. Cache only
under the complete public inputs, geometry, catalogue and protocol versions.
A change to a host, width or schedule-dependent send requires a fresh count.

**Version 1 trace cutoff.** On the first ZK trace set use
`t_enc = max(log_T,16)` and `l_0 K_0 = 2 P_C 2^t_enc` packed cells.
Zero-extend the clear prefix to this capacity before scattering the
private coefficients. Keep the original row and sheet indices. The
tail after the last logical row has no execution semantics. The cutoff
is the orchestrator's ruling after E7. For the current domains E7
computed that `D+k<n` fails at level zero for exponents 12–15 and fits
at every level for 16–28 at each of 829, 4,830 and 8,192 carried fields.
E7 computed a minimum margin of 1,372 positions at 16. Recheck each
actual layout. This cutoff also covers all traces through exponent 11
that would otherwise open every leaf.

For other sources try the smallest supported main capacity that holds
the logical data. Lift small private inputs to the first sampled capacity.
The following lower search limits come from the clear catalogue
**per report 11, unverified** (P9). Write `μ = log2(l_0 K_0)` in packed
cells. For advice up to 4 KiB start at `μ = 9` and for small BitZ inputs
at `μ = 10` (bit capacity exponent 17). Take the maximum with the actual extent.
Apply the sampled-level test to every size, including multi-sheet traces,
later roots and joins. Keep logical domains, workload limits and placement
unchanged. Never enlarge the statement to fit the encoder.

For BitZ start with `a = ceil(log2(128P+r))` in bits and advance to the
first feasible sampled capacity, even above the arithmetic domain. At each
capacity intersect the available rate logs with `1..clamp(27−a,4,8)`
inclusive. Charge all initial symbols, including any extra mask lane,
against `2^30` bytes (S5, computed from source in E5). Reject a missing
rate or bound. Pass the exact rational opening price, symbol bytes and
unique rank back to [S5's selector](zk-bitz.md#planner-and-admission).
S5 compares different arithmetic chains. S3 compares closings for a fixed
candidate.

**Private fraction.** Always report `l_0 E_0 / C` against the original
packed trace, including carried witness bits, slack and all first-level
randomness. Report `(l_0 K_0−C)/C` separately for main padding, and
`E_i/K_i` for each level. Also break out the logical pad and mask bits
divided by `128 C`. A small logical fraction can coexist with a large
last-level degree increase.

For a proposed row define the maximum lane length allowed by the degree
and entry Johnson tests as

```text
D_limit = min(n−k−1, floor((A0²−1)/n)−k+1)
max_extra = align_down(D_limit, pow2ceil(k)) − K
```

Reject a negative result. The corresponding trace ceiling is
`l_0 max_extra_0 / C`. The catalogue must also publish a policy ceiling
as a rational per shape class. Take the lesser of the two and compare
by cross multiplication. The algebraic ceiling alone does not implement
the owner's “very small” requirement. No measured policy limit is available
yet. Until the sweep below fixes it, admit no release class without that
limit. **The sheet-doubling exception list starts empty.** The only
automatic size lift for a one-sheet trace is encoder padding below
`log_T = 16`. At 15 this doubles main capacity and below 15 it adds
more padding, always with the original logical sheet count. At or above
16 a failed fit rejects the row. A larger transform span alone never
doubles the trace.

Enumerate all feasible schedule records for a geometry, including coupled
query and seed choices. Reject uncertified dimensions, missing transitions
and excess work, storage, proof bytes or grinding before proof allocation.
Minimize the public capacity vector in source order, then expected serialized
opening bytes, then total positive grinding bits, then the lexicographic
sequence of all numeric row fields in catalogue order, including witnesses.
Within a fixed capacity try every legal degree and rate before growing it.
Only enumerate larger capacities where the role permits them. The
one-sheet cutoff above takes precedence over this search.
Deduplicate identical rows. Rank distinct records from zero in that order.
Publish the winner, the maximum sizes and the rank. Replay the same choice
on both sides. The proof cannot name a cheaper alternative.

M1-4 **measured** 3,317 and 3,250 binary sends on full clear proofs at
`log_T` 4 and 12. It **computed from source** 759 on public RV64I at 22
and 4,381 and 4,760 for scaled full profiles at 22 and 26. With the
**estimated** 70 residual cells, 4,096 fails and 8,192 holds all its
examples. Neither is a bound. Sweep the actual ZK counts including
intermediates, S4 columns, BitZ bits, bridge, rounded seeds and all folds
over small traces, every placement transition and maximal capacities.
Publish the ratios, rejected shapes and least fitting schedules by role.

#### Lane geometry and encoding

Use the following formulas at each private root, **per report 12,
unverified** (P2 and P9). Omit the level index `i` in local formulas.
Let `k` be the number of low variables folded, `l = 2^k` the lane count,
`K = 2^c` the number of main rows per lane, `n = 2^d` the number of leaves
and `Q` the number of position draws with replacement. Let `up(x,a)` be
the least multiple of `a` at least `x` and `pow2ceil(x)` the least power
of two at least `x`. For a single use compute

```text
A_used = ceil((carry + 2)/l)
r_lo   = Q + [last]
r      = up(r_lo + k, pow2ceil(k))
if not last:
    p = pow2ceil(2(k+1))
    M = up(K + A_used, 2p)
    B = up(M + p, pow2ceil(r + k))
else:
    H = pow2ceil(max(r + k, 4(k+2)))
    p = H/2
    B = up(K + A_used + p, H)
    M = B − p
D = B + r
E = D − K
```

Require `3 ≤ k ≤ min(8,K)`, `c ≥ 1`, `d ≤ 32`, `0 < Q < n`,
`D+k < n` and `pow2ceil(k)` dividing `D`. Check the transform span
fits `n`. Check every flat sample index against the supported basis width,
including carries. The current sample evaluator supports 33 variables
(computed from `crates/binary-jolt-verifier/src/whir/sample.rs::sample_weight`).
Reject larger indices until both sides implement and certify them.

At flat position `t = l s + u` use lane `u` and coefficient row `s`.
Fill the main block `[0,K)`, then `carry` fields starting at flat position
`l K`, then two fresh independent uniform sample pads **in total**. Leave
the rest below `M` zero. In each lane fill `[M,M+p)` with fresh independent
uniform mask fields `Z` and `[B,D)` with fresh independent uniform seed
fields. Leave `[M+p,B)` zero. The first `r_lo` seeds cover the queries
and the extra last-level observation. Reserve the top `k` for overflow.
Fill the rounding interval with randomness too. Give seeds zero direct
weight. The prover samples `l(p+r)+2+[last]D` fresh fields per level,
excluding the application inputs. A seed field here is a coefficient,
distinct from the prover's secret seed for S7's labelled streams.

For a single predecessor set `l_i K_i = K_(i−1)` and
`carry_i = E_(i−1)`. Reshape the **entire** folded vector in increasing
index order. The old masks and seeds become carried data. Draw independent
randomness for the new level. The join below generalizes this transition.

Use raw basis elements `β_j = 1 << j` and the span `S_d` of the first
`d` elements over the binary subfield. For position `x` let `β(x)` denote
its bit expansion in that basis. Use the book's normalized additive basis

```text
W_0(X) = X
W_(j+1)(X) = κ_j (W_j(X)² + W_j(X))
κ_j^−1 = W_j(β_(j+1)) (W_j(β_(j+1)) + 1)
X_t(X) = product of W_j(X) over set bits j of t
P_v(X) = Σ_(s<D) v[s] X_s(X)
```

Evaluate private lanes on `L_i = β_32 + S_d`, at `x' = β_32 + β(x)`.
This coset avoids `S_32`, including the zeros of the seed block factor
`X_B`. The domains need not be pairwise disjoint. Zero-extend from `D`
to the transform span and evaluate on all `n` points. Shift the additive
number-theoretic transform (NTT) twiddles by `W_j(β_32)` at layer `j`.
Use the same shift for query weights, leaf folding and overflow. Leave the
coefficient basis itself unchanged.

#### Leaves, commitments and sessions

A private leaf contains `P_(m_u)(x')` in increasing lane order. At the
last level sample a uniform independent vector `m_star` of length `D`
before committing. Append `g(x') = P_(m_star)(x')` to every leaf of that
tree, even for a single-level schedule. Hash the canonical tuple with
S7's private leaf tag binding the source role (including instance, object
and side where needed), level, position and original proof nonce. Use no
leaf salts. Separate leaf inputs from node inputs. Retain ordered left
and right child hashing under the scheduled suite. A path authenticates
the entire tuple.

Absorb 16 fresh random bytes per proof before the first squeeze and bind
them to its private sessions. Use S7's separate labels for fresh randomness
by instance, source, level, lane and purpose. The proof nonce is public.
A reused boundary retains the nonce of its original commitment. A reusable
static key contains no proof randomness.

**Private samples, per report 12, unverified (P2).** At every private
root, including advice, trace, auxiliary and joins, bind the root before
drawing two independent field points `z_1,z_2` and a uniform invertible
matrix `J` over `F` of size two by two. Draw four independent entries in
row order and retry the whole matrix on zero determinant. Keep the points
even on repetition or membership in the evaluation domain. Out-of-domain
(OOD) here denotes the full-field sampling rule. For `N = l K + carry`,
let `v[t]` be the main and carried fields. Send and absorb both answers
in point order before the next dependent draw.

```text
y_j = Σ_(t<N) X_t(z_j) v[t] + Σ_(h=1,2) J[j,h] R_h
```

Here `R_1,R_2` are the current sample pads. Give their coordinates
weights `J[j,1],J[j,2]`. Exclude current masks, seeds, slack and
`m_star`. Retain the points, matrix and answers for the entry equations.
Never sample a clear polynomial first and reveal that value.

**Widths.** S7 determines the framing. Require its `[0xff,id]` prefix
on each parameter-bearing ZK commitment and check the component rate ID
against the plan. Session preimages use the admitted trace ID throughout.
With the widths computed from
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::encoded_parameters`
and report 02, a prefixed private commitment takes `2+32+2×16 = 66`
bytes, including advice. An implicit-schedule intermediate root and
answers take 64 bytes. Neither carries points or a matrix. Use a trusted
static entrance with no samples, hence 32 bytes for its root plus the
parameter prefix when present. These counts exclude S7's session
metadata, proof nonce and alignment.

Derive the expected widths, header end and body ceiling from the checked
shape before reading variable proof data. Check the registration first.
For advice include exactly the metadata and prefixed commitment before
S7's final header alignment. Replay the committed static key under the
checked registration, program digest, suite, mode and static geometry on
the static session. Reject any key whose rate or geometry disagrees.
Use only trusted preprocessing derived from the fixed program. Bind a
fresh full-capacity advice identity even for repeated contents. The
identity contains no actual length.

Respect the relative order in
`crates/binary-jolt-verifier/src/verifier/commitments.rs::bind_trace`.
Bind the statement, placement, applicable model, role, capacities and
advice binding before the trace root. Finish its OOD answers before any
prime selection. S7 orders all such events. For the new rejection draws
in S3 use a proposed limit of four attempts per draw, matching S2's
cover convention. Consume a fresh complete candidate on each attempt,
accept the first allowed value and abort proving or reject verification
on exhaustion. Do not regrind or silently change support. Charge every
attempt and abort under S1.

#### BitZ and source selection

Use the following canonical source order for coefficient maps and joins.
Omit absent entries. The public program contributes locally computed
constants. The static source comprises the checked bytecode and any
scheduled image face of the committed program.

| Route | Sources in order |
|---|---|
| Public single | Trace, then BitZ auxiliary if enabled |
| Committed single | Trace, static, advice if advised, then BitZ auxiliary if enabled |
| Later chunk | Trace, static where applicable, genesis advice only in the first chunk, auxiliary if enabled, then local input and output objects, RAM before optional state |
| Later cut | Certificate codeword, outgoing RAM and optional state, incoming RAM and optional state |
| Later last node | Its own committed single schedule including private child input under the fixed S6 profile |

Use [S5's timeline](zk-bitz.md#commitments-and-draws). An empty arithmetic
reservation still binds the model but has no prime, quotient or auxiliary
root. Otherwise run the entire arithmetic path even for inactive records.
After selecting `q` reduce the trace pad bits modulo `q` as S5 specifies.
Bind the prime residual endpoints before `theta`. After `theta` compute
the combined query and commit the private auxiliary input, including both
masked answers, **before any exponent draw**.

Concatenate witness partials then pad partials, each by level then column,
with 128 low-first bits per column. After `p0` preceding columns, bit `j`
of local column `c0` is at `128(p0+c0)+j`. Append quotient bits at
`128P+j` for `0 ≤ j < r`, with `P` total partial columns. The input has
`128P+r` logical bits even for `P = 0`. Authenticate a quotient-only
source in the same way. Virtual zeros need no opening.

Map S5's `X0` through the original record placement and `P0` to the
exact trace integer bits above. Map positive-index `X` and `P` tables
and the quotient to the auxiliary source. Retain the common root sends,
sparse endpoints and all 128 hosted low-column partials in S2's inventory.
For an unaligned span at relative bit `o` use `Σ_i w_i eq(t,o+i)` at
the hosted point `t` with S5's piece scales. Extend by zero outside the
span. Here `eq(t,i)` is the product of `t_j` for set bits and `1+t_j`
for unset bits. Never apply a second binary pad to a prime endpoint.
Finish the binary residual before the one opening.

#### Checked equations and packing

Extend `crates/binary-jolt-verifier/src/commitment.rs::OpeningRequest`
with an ordered list of equations. Each has an obligation ID, typed
terms and a public target in `F`. A term gives the commitment instance,
logical domain, coefficient layout (packed bits or native fields), span
and public weight evaluator. The evaluator supplies individual weights
and the matching multilinear extension at a folding point. Allow dense,
sparse and factored weights, including arbitrary native weights over the
application region. Derive the list from the checked replay. No indices
or weights come from an unchecked prover list.

Follow [S2's opening contract](zk-pads-and-residual.md#opening-contract).
Register each evaluation once by producer and local ordinal, in stage,
event and lane order. Substitute derived affine forms and move constants
to the target. For `s = ⟨w,T⟩ + b + p` require `⟨w,T⟩ + p = s−b`.
After the stage reads append the affine batch even if zero, the residual
mask sum, covered A, covered B, padded C and the combined mask equation
in that order. Include the actual cover multipliers, product pad and
S2's coefficient weights. Append any required source padding checks in
source and coordinate order. S6 supplies the cut list instead of S2's
residual suffix.

For each maximal contiguous unused span in the initial packing or main
extension, append one zero-target equation. Use bit units for a partial
cell and field units for whole cells. For length `m`, take
`h=ceil(log2 m)` independent field draws after binding the sources and
before joint batching. Weight local index `i` by `eq(draws,i)` and
extend by zero to `2^h`. A singleton has weight one. Charge `h/q_F`
for this polynomial identity and count the draws and weight evaluation.
Do not generate an equation for an empty span.

Check planned IDs, source identities, modes, ranges, dimensions, term
order and counts before drawing. Bind all public targets, including
derived targets, under S7. The sole finalizer draws one vector of fresh
independent uniform field weights, one per equation, **once**. Apply
each coefficient to both sides. Keep zero coefficients. Combine by
coordinate without disclosing any partial sum. No stage draws this vector.
Later packing and level challenges serve different checks. Consume the
list and source permits on entry and issue a completion token only after
the last check. Reject unopened, repeated, reordered, unexpected or
unfinished obligations. Only the clear adapter accepts an empty list.

**Bit weights.** Use `β_j` to lift bit `j` of a word. Address each
Boolean coordinate before applying placement. The first seven column
variables select `j`, the eighth selects the half and higher variables
select the global row. For a tensor read with column point `c` and row
point `v` the coefficient at cell `2i+h`, bit `j` is

```text
eq(v,i) eq(c[0:7],j) ((1+c[7]) if h=0 else c[7]).
```

For a column claim use the corresponding selector. For a growth partial
fix the low column and retain the half factor. Include sheet selectors
and zero extensions before combining. Do not apply the clear bit
transpose to padded columns. Its linearity is only over the binary
subfield (report 02).

- For endpoint, activity, borrow, flag, pointer, digit, mirror and
  padding reads use the named S4 column and local rank weight. Map a
  shifted read to rank `i+1` before applying capacity tiles. Never wrap.
  Substitute zero outside the domain except the public `p_T = 1`.
  Keep the pad on an empty shifted read. Decode a pointer bit by summing
  the indicators carrying that bit. Pack payload groups low first.
  Apply S4's inactive-pointer correction, direct digits, mirrors in
  digit order and separate padding read. Keep hidden products in S2.
- For halt, open only S4's static linear combination at the public
  host challenge in committed mode. Compute it locally in public mode.
  Never use the hidden bytecode index as an opening point.
- Map full-capacity little-endian advice words to the scheduled initial
  RAM range. Give other words zero read weight. Enforce unused packing
  zeros and S4's private prefix relation. Include its first-word
  equality when the framed guest interface is enabled.

**Packing reduction (P3).** Use Frigo–shelat Figure 2 and §4.1 once on
the combined equation. Write it as
`Σ_(i,j) R[i,j] d_j(X_i) + p_Y = Y_hat`. The `X_i` are packed cells
across all sources, `d_j` extracts basis bit `j`, and `p_Y` is the
entire native linear form, including every pad term. Neither `p_Y` nor
the unpadded target is sent. Let `Tr` be the absolute binary trace.
Use the dual basis `Tr(α_j β_h) = [j=h]`, require `d_0(1)=1` and
take `ρ = α_0`, of trace one. The instance commits fresh uniform
`t_1,…,t_127,r_b` and `b_b = r_b²` in that order. Set
`t_0 = Σ_(j>0) β_j t_j` implicitly.

1. Put `Q[i,k] = Σ_j d_k(R[i,j]) α_j` and `c_k = d_k(Y_hat)`.
   Send and bind, for increasing `k` from 0 through 127,

   ```text
   U_k = Σ_i Q[i,k] X_i + α_k p_Y + ρ c_k + t_k² + t_k.
   ```

2. Reject unless `Tr(U_k)=0` for every `k`. Draw independent uniform
   `δ_k`, set `γ_k = δ_k²`, and bind `A = r_b + Σ_k δ_k t_k`.
3. Draw independent uniform `η` after `A`. Prove the second equation
   below plus `η` times the first as one field equation.

   ```text
   A = r_b + Σ_(k>0) (δ_k + δ_0 β_k) t_k
   Σ_k γ_k (U_k + ρ c_k) + A²
     = Σ_i (Σ_k γ_k Q[i,k]) X_i + (Σ_k γ_k α_k) p_Y
       + Σ_(k>0) (γ_k + γ_0 β_k) t_k + b_b
   ```

The final weight on a packed region at point `z` is
`Σ_i eq(z,i) Σ_k γ_k Q[i,k]` in its local embedding. Compute this
by summing the public tensor or tile contributions at their physical
indices. Keep the native term on its own coefficients. Never commute
`d_k` with a field-valued fold. Charge the actual evaluation algorithm,
including any dense scan. P3 must justify the combined correlated forms
and the two-half and arbitrary-span implementation. The paper treats
a hidden target explicitly. Its independent-pad hiding hypothesis alone
does not establish this joint case. The proposed independent-challenge
loss is at most `2/q_F` before grinding (per report 10, unverified).
Check it for adversarial bridge cells, including `b_b ≠ r_b²`, and
charge the joint draw separately.

#### Affine opening at a private level

The following single-source rules, including all mask weights and
challenge restrictions, are **per report 12, unverified** (P2). Start
with the packing equation, represented by a public target `σ` and a
weight vector `w` in coefficient order. Extend the input weights by zero
on new randomness. Maintain `σ = ⟨w,m⟩`. For a later level start with
the previous folded claim and reshape its weights exactly like its data.

**Entry.** Let `p = 2^a` and `par(u)` be the sum of the lane bits in
the binary subfield. In each lane the mask weight `ω` vanishes except at

```text
ω[u,M+p/2−1] = 1
ω[u,M+p−1]   = 1 + par(u) + [last] W_(a−1)(β_a).
```

Send and bind one `μ = ⟨Z,ω⟩` before the level entry draw. At level
zero do so after the stage and packing obligations are fixed. At later
levels first authenticate the predecessor queries. At the scheduled
entry site draw `λ` if there are predecessor queries, `γ` for the
samples and an independent `ε` uniformly outside zero. Update both
target and weight by the following pairs, adding the same multiple
on each side.

| Multiplier | Target | Weight |
|---|---|---|
| `λ^j`, distinct predecessor positions in ascending order from ordinal 1 | Corrected folded leaf at `x` | `X_t(x')` on predecessor vector coordinate `t < D_prev` in its new embedding |
| `γ, γ²` | `y_1, y_2` | The two private sample functionals |
| `ε` | `μ` | `ω` |

Do not charge duplicate query positions as new observations, but budget
seeds and soundness for the full draw count. Carry explicit weights on
the entire suffix alongside the main multilinear weight. In particular
the sample functional on a flat prefix is generally not a cube evaluation.

**Projection.** Put `C_z = ∏_(j<z) κ_j^−1` with `C_0=1`. Let `tz(s)`
count trailing zero bits for positive `s`. Define `N_D` by multiplication
by `X` in the novel basis and truncation at `D`.

```text
N_D(v)[0] = 0
N_D(v)[s] = C_z (v[s−1] + v[s−1+2^z]),   z = tz(s), 0 < s < D
carry(v)  = C_tz(D) v[D−1]
```

Treat a partner at or above `D` as zero. The carry multiplies `X_D`.
The projection for a non-power-of-two length cannot use `C_c` by default.

**One round.** Pair adjacent lanes low bit first. Let subscripts `e,o`
denote even and odd vectors, with projection applied separately per
remaining lane. Sum inner products over all pairs and rows. Bind four
fields before the round's grinding site and fresh uniform pair `(a,b)`.

```text
u_0 = ⟨m_e,w_e⟩                  u_2 = ⟨m_e+m_o,w_e+w_o⟩
e_0 = ⟨N_D(m_o),w_e⟩             e_1 = ⟨N_D(m_o),w_o⟩
m'  = (1+a)m_e + a m_o + b N_D(m_o)
w'  = (1+a)w_e + a w_o
σ'  = u_0 + (σ+u_2)a + u_2 a² + b((1+a)e_0 + a e_1)
```

The mask enters all four observations through `w`. Send no separate
unmasked round. Keep the high coefficients of the unprojected fold.
Equivalently start each lane with high polynomial `H=0` and update

```text
H' = (1+a)H_e + (a+bX)H_o + b carry(m_o) X_D.
```

After `k` rounds send `h_0,…,h_(k−1)` in increasing order, where
`H(X) = X_D(X) Σ_(j<k) h_j X_j(X)`. The alignment of `D` is required
for that factorization. At a queried position fold the authenticated
lane values using `(1+a)v_e + (a+b x')v_o` in the same order. Add
`H(x')` to obtain `v_bar(x)`, the evaluation of the projected vector.
Compute `X_D` by its set bits, not a single basis factor.

**Switch.** Unless last, commit the reshaped folded message with fresh
blocks, bind the next root and predecessor overflow before the next
sample draws, then finish the next root's masked answers. This keeps the
existing relative order of root and overflow. Draw the predecessor's
`Q` positions only after both are fixed and the answers are bound.
Use the low `d` bits of each independent 32-bit query word. Authenticate
ascending distinct positions with a canonical multiproof. Infer leaf
and sibling counts, reject any discrepancy and use the corrected values
at the next entry. The root already binds the leaves. Preserve the
book's rule that path hints do not enter the transcript.

#### Joint entrance for several sources

Use one running claim from packing through closing. The current
`crates/binary-jolt-verifier/src/whir/verify/join.rs::WhirBits::verify_committed`
selects between a two-source join and two recursions. Neither selection
defines this many-source reduction. The following is a proposed
synchronized entrance for M5-5, subject to P2 and fresh certification.

1. Require a common entrance width `k` for the sources. Each private
   source has its own `K,D,n,Q` and a nonfinal layout. Fix the static
   entrance from the trusted key independently of execution size. Use
   its unshifted domain and trusted scalar fold with the shared `a`,
   no sample pads or mask, and zero overflow. Reject an incompatible
   key or geometry. A source cannot terminate separately.
2. Bind one mask claim per private source level. Draw independent entry
   coefficients per source in source order. Add the weighted sample
   and mask equations to the **aggregate** packing equation. For each
   of the common rounds sum the four records coordinatewise before
   sending them. Use zero for the static correction fields. Draw one
   pair and update the single claim and each source's local vectors.
   Never send a source's accumulated target.
3. Concatenate the folded main vectors in source order, zero-extend
   to the next supported power-of-two main capacity, and concatenate
   all folded suffixes in the same order as the new carry. Use the
   identical injection for old weights. Give the new padding zero
   inherited and predecessor-query weight. Include it in the new main
   sample. P2 must show that ignoring those slots on extraction preserves
   the source relation. The new root is private even
   when one input was static. Commit it and bind all private overflows
   in source order, then draw and answer its private samples.
4. Draw each source's own position set at its scheduled site. Authenticate
   against the retained root and correct each private query locally.
   For a static query use the scalar fold at its own unshifted point.
   At the next entry enumerate query equations by source then distinct
   position, with one consecutive power sequence. Scatter each query
   weight only onto its source's main and suffix slots. Include the
   join's own sample and mask claims. Continue with the ordinary private
   recursion. A lone trace skips this entrance and uses its own schedule.

Require certification of shared challenges, including the simultaneous
candidate lists, static consistency, extra zero padding and all source
queries. Do not reuse a single-source error for a sum of records. If
no compatible certified join exists, reject that combination. This
restriction applies to a private auxiliary source even if it contains
only quotient bits.

#### Affine base case and closing

At the last private level use the following rule **per report 12,
unverified** (P2). Let `m_f,w_f,σ_f` be the folded vector, weight and
target. Bind the last overflow and two scalars
`μ_star = ⟨m_star,w_f⟩` and `e_star = ⟨N_D(m_star),w_f⟩`.
After the additional grinding site draw a uniform pair `(a_star,b_star)`
by rejection. Require `a_star ≠ 1`, `b_star ≠ 0` and

```text
a_star/b_star outside
    S_ceil(log2 D) ∪ L_last ∪ {1/b_j : a_j = 1 and b_j ≠ 0}.
```

Here `(a_j,b_j)` are the last level's ordinary fold pairs. This also
excludes `a_star = 0`. Bind the following vector and scalar before
drawing final positions.

```text
m* = (1+a_star)m_f + (a_star I + b_star N_D)m_star
h_star = C_tz(D) m_star[D−1]
```

For each distinct position read the ordinary lanes and compute `v_bar`.
Reconstruct the missing mask evaluation before verifying the **same**
leaf and path.

```text
g(x') = (P_(m*)(x') + b_star h_star X_D(x') + (1+a_star)v_bar(x))
        / (a_star + b_star x')
σ* = (1+a_star)σ_f + a_star μ_star + b_star e_star
```

Reject an invalid denominator or path. No `g` evaluation travels on the
wire. Subtract `⟨m*[K:D],w_f[K:D]⟩` from `σ*`. Run the book's scalar
closing rounds over the `c` main variables of `m*`, sending only `u_0,u_2`
and using the round update with `b=0`. At the resulting point require
the final target to equal the product of the multilinear evaluations
of `m*[0:K]` and `w_f[0:K]`. Compute the weight from the entire recorded
fold history. A scalar close over the already masked vector is distinct
from folding a sampled private tree. Reject an unfinished stream.

#### Flat continuations and a later root

Version 1 rejects these roles. For flat proofs follow
[S6's opening schedule](zk-continuations.md#opening-schedule-and-cut-certificate).
The first profile is committed, advised and Zicclsm. Each chunk has fresh
trace, pads, residual, bridge, opening randomness and any auxiliary source.
Open genesis advice only in the first chunk. Later chunks bind its identity.
The static program key is reusable public preprocessing.

At a cut form independent randomized outgoing and incoming commitments
to fixed-extent RAM and optionally the small state table. Bind both
identities before either neighbour's boundary draws. Bind the program,
run, cut, extent, variant, optional state digest, side and object per S6.
Process local input before output. At the RAM row point bind all 256
padded columns per side in column order before the eight column draws.
Use `64u+b` for bit `b` of word `u`. Export the verified row point,
last column coordinate, padded vector, side and chunk index under the
seal. Include local PC and register reads in the WHIR state variant.

The **certificate is a fresh instance**. Use its own zero main input at
the smallest feasible sampled capacity and its own private region in
that codeword. Allocate two send pads per compared table, the bridge
and the ordinary opening blocks. Omit S2's intermediate and residual
ranges. Commit and finish its private samples in a separate session
before the equality transcript's first challenge. Bind both identities,
the verified requests and seals and the independent certificate commitment
in S6 order. Draw RAM then optional state points. For each table prove

```text
B_minus(z) + p_minus = y_minus
B_plus(z)  + p_plus  = y_plus
p_minus − p_plus     = y_minus − y_plus.
```

Compare the unmasked logical data, including required logical zeros.
Exclude physical padding, packing randomness and all private extensions.
Use the same bit packing and joint finalizer. This certificate has
neither access to a chunk's pad region nor a separate chunk pad tree.

**Two permits.** Each boundary copy opens in its adjacent chunk and in
that cut's certificate only. Keep the original tag, nonce, root, matrix,
points and answers. Reserve two independent first-level mask blocks in
that commitment before either session draws. For a candidate nonfinal
entrance use the ordinary `M,p`, then a second block starting at
`up(M+p,2p)`. Compute `B` from the end of the second block. Use only
the first block's weight in the local chunk and the second block's
weight in the certificate. Use fresh packing
cells in the respective instance, independent later roots, masks, folds,
entry and position draws under separate session domains.

For pricing, reserve the sum of both query budgets and both overflow
budgets before rounding, `r = up(Q_local + Q_cut + 2k, pow2ceil(k))`,
with the same `k` and nonfinal entrance on both uses. Require
`Q_local + Q_cut < n`. Never deduct expected overlap. This is a proposed
lower search budget for the two-use proof, **not a certified seed count**.
P2, P7 and P9 must account jointly for the shared samples, both mask
claims, both affine projections and overflows, packing, query coincidences
and both tails. Keep this route disabled until the proof fixes the
sufficient count and layout.

Price both variants with the full schedule below. The RAM-only variant
adds one state digest and the incremental Keccak, link and padding work
in both chunks. Its private state salt under S6 is unrelated to WHIR
leaves. The WHIR state variant adds two small identities, their local
and certificate queries, masks, overflow and the extra equality pair.
At the proposed widths the digest is 32 bytes versus `2 × 66` for
prefixed state commitments and `2 × 16` additional certificate send
bytes (computed from report 02, S6 and the private commitment rule,
before framing, nonce and joint path changes). Charge retained state
until the second opening. For the later last-node route use one fixed
committed node profile over private clear children, with its own bounds,
certificate and P8 review.

#### Catalogue and certification

Use [S7's identifiers and ownership](zk-formats.md#identifiers-and-ownership)
and [catalogue rules](zk-formats.md#catalogue-and-generators). Under that
proposal backend 3 and execution kind 8 use a separate catalogue in
epoch 1. The first trace set (128) is reserved until its rows exist.
Pass explicit, disjoint ordered lists to generators, searches, checkers
and the auxiliary selector. E4 **measured** unchanged choices for all
5,376 old committed selections yet failures in Lean generation, 10 of
42 planner tests and four verifier tests after adding a set globally.
Keep clear unkeyed static and snapshot tables separate too. Project only
checked ZK definitions into base admission and compare the projection
with the downstream catalogue. Keep source freshness hashes current.

**Search inputs.** A nominal rate `2^−r0` sets `d_0=c_0+r0`.
Ordinary shrink `s` sets `d_next=d−s`. The actual input rate is
`D/n`. Start with these source-derived rate families (reports 02, E4,
E6 and S5). They are candidate inputs for new IDs, never permission
to use a clear ID.

| Role | Nominal rate and shrink to search | Entrance and transition |
|---|---|---|
| First trace set | `1/2, 2` | Private affine, ordinary switch or synchronized join |
| Trusted static | `1/8, 1` | Key-fixed scalar entrance only, then private join |
| Advice | `1/8, 1` | Private affine to join |
| BitZ auxiliary | `2^−r0, 1` under the S5 range | Private affine to join even for quotient alone |
| Private join | Search the trace rate and shrink pairs in S7 as new ZK candidates | Reset the domain from the joined main capacity, then ordinary switches |
| Later boundary, certificate and last node | Search separate profiles over the same rate families, subject to S6 and the two-use bound | Boundary entrances join locally and at the cut. Certify the certificate and node tails separately. |

For every role, source size and transition publish a record with its ID,
suite, model, placement and schedule versions, logical and padded dimensions,
rate, shrink or reset, encoding and tag rule, `k,c,d,K,n,carry,A_used,M,p,B,r,D,E`,
fold form, sample count, `Q`, agreement thresholds, list bounds, interpolation
witnesses, all grinding bits and retry caps. Include closing rounds, permissible
predecessors and successors, source maps, byte ceilings, expected bytes,
work, memory and the error ledger. Store actual dimensions for each rate.
Unassigned or incomplete records fail admission. A static key fixes its
entrance across all compatible statements.

**Search and replay.** Enumerate candidate widths and domain sizes.
For ordinary transitions enforce `c_next+k_next=c`, `d_next<d` and
`d_next+k_next<d+k`. Validate a join reset independently against all
source spans. Search the agreement grid and bounded integer query counts
together. Each `Q` changes `r,D` and the carry at the next level.
Recompute the whole suffix when one changes. Retain only simultaneous
solutions of the layout, query and security inequalities. Enumerate
rounding intervals or all counts when iteration is inconclusive. Never
accept the last iterate on a cycle. Recompute the selected witness in
exact arithmetic independent of the search.

**Affine combiner hypotheses.**
[Chiesa et al., §§1 and 3](https://opencryptology.org/2026/2863.pdf#page=3)
fix an arbitrary size-`n` subset of the field and an integer degree bound
`1 ≤ d_p < n`. Neither the evaluation set nor the degree needs a
power-of-two structure. [Theorem 4.10](https://opencryptology.org/2026/2863.pdf#page=24)
bounds mutual correlated agreement (MCA), the recovery of agreeing parent
polynomials from an agreeing affine combination, with one coordinate of
agreement loss. The normalized combination is `f+(α+βX)g` with uniform
coefficients and parent degree bounds `d_p` and `d_p−1`. This covers the
set and degree choices in report 12. It does not establish hiding or the
conditioned base-case bound.

Use `ρ=d_p/n`, `0<η<1−sqrt(ρ)`, `A=ceil((sqrt(ρ)+η)n)`.
For positive integers `m,D_int` set
`M_int=min(D_int,floor((mA−D_int−1)/d_p))` as in (4.1). Require
`M_int ≥ 1`, the strict interpolation inequality (4.5) and
`B_int² > n(d_p+1)`. The paper defines the intermediate threshold
`B_int=ceil((sqrt(ρ)+η/2)n)−1`. The book's [opening argument](../docs/book/src/security/proofs.md)
also allows a free threshold. For that version check
`d_p+1 < B_int < A` and the same strict square inequality. Record which
argument applies. Do not attribute a free threshold to the theorem's
literal statement. Replay (4.13) with
`crates/binary-jolt-planner/src/bounds.rs::affine_mca_at`.

**Phase checks.** Keep the existing clear certificate unchanged.
Reuse its Johnson list formula, finite MCA calculation, position sampling
law, scalar closing checks and book composition rule where their hypotheses
hold. Rebuild all ZK phase errors and the complete proof certificate.
The following candidate charges for the private opening are **per report
12, unverified**. P2 must justify them before release.

- At an ordinary affine level use `d_p=D+k−1` and
  `A0²>n d_p`. Require `A0+k<n` and room for the additional last
  threshold. For round `j` from zero set `A=A0+j+1`. Charge
  `MCA(n,d_p,A)+(1+2 L(n,d_p,A−1))/q_F`. Here
  `L(n,d_p,t)=floor(n(t−d_p)/(t²−n d_p))` under the strict Johnson
  test. Include the exceptional normalization line `1+a=0` and the
  claim residuals.
- At the base case use an additional affine check at degree `D` and
  agreement `A0+k+1`. Account for the claim and overflow residuals,
  and multiply the unrestricted error bound by
  `q_F² / |U_star|`, where `U_star` is the allowed pair set above.
  Compute its size or a conservative lower bound including the whole
  forbidden union. Do not round the factor to one.
- The far-agreement threshold is `F_far=A0+k−1+[last]`. Charge
  `(F_far/n)^Q` for positions. For trusted static use `K−1` with
  its own consistency proof. Price shared rounds against all branches.
- For separation of the sampled main, carry and pad tuples use
  `choose(ℓ,2) max(((N−1)/q_F)²,1/(q_F²−1))` for a list of size
  `ℓ`. Require the applicable unground sample bound, including the
  stricter `2^-176` canonical commit-session bound where used
  (computed from `crates/binary-jolt-planner/src/phases.rs::COMMIT_SAMPLE_ERROR_BITS`).
  Prove that ambiguity on unsampled mask and seed coordinates cannot
  change the extracted relation.
- For a single-source entry with discrepancy degree `ν` check the
  proposed `max(ν+2(ℓ−1),2ℓ)/q_F` bound including nonzero `ε`.
  Do not assume it covers the joint entrance. Charge equation batching,
  packing, padding, every sample and query batch, the joined list and
  the static contribution under the actual challenge sharing.
- For every phase require `error × 2^−g ≤ 2^−128` within the site caps.
  Recompute the composition at the certified query and verifier-work
  endpoints, including terminal grinding. Require at least 127.133 bits
  average security as in the book (computed from source in E6). These
  are soundness checks, separate from the hiding account.

**Reproduction targets.** At the ordinary pad counts E7 reproduced
every comparable cell of report 12 §5.3 and the layout in §3.2 using
the planner's bound code and arithmetic on the E6 dimensions. The
construction remains per report 12, unverified. The next two tables
give E7's computed values in level order. In the fold column `x^k`
means `k` repetitions of `x` bits. These are controls for the production
planner, never a substitute for its generated records.

| `log_T` | `k` | `K` | `p` | `r` | `Q` clear → candidate | Candidate `A0` |
|---:|---|---|---|---|---|---|
| 20 | 5,5,3 | 65536,2048,256 | 16,16,32 | 240,64,60 | 226,57,48 → 228,59,54 | 93240,8740,1853 |
| 22 | 5,5,4 | 262144,8192,512 | 16,16,32 | 232,64,48 | 221,57,39 → 222,57,41 | 371568,33487,4700 |
| 24 | 5,5,4,4 | 1048576,32768,2048,128 | 16,16,16,32 | 224,64,44,40 | 217,57,39,30 → 217,57,39,34 | 1485220,134087,17113,3026 |

| `log_T` | Entry bits | Fold bits by level | Position bits | Base bits |
|---:|---|---|---|---:|
| 20 | 9,9,8 | `9^5 / 8^5 / 7^3` | 16,16,13 | 7 |
| 22 | 9,10,8 | `9^5 / 9^5 / 9^3,8` | 18,16,14 | 8 |
| 24 | 9,9,9,8 | `9^5 / 8^5 / 10^4 / 8^4` | 20,16,14,12 | 8 |

For these inputs E7 computed zero grinding bits at each OOD site and
one per scalar closing round except four at the terminal site. The old
`A0` fails the enlarged Johnson test at all levels at 20, at level 2
at 22 and at level 3 at 24. Do not copy a clear row even where that
test still passes.

**8,192-pad control.** Use E7's computed first-level query counts
**230, 222 and 217** at 20, 22 and 24. These correct the estimates
229 at 20 and 218 at 24 (per report 12, unverified). E7 found no
interpolation witness in the search for 229 at 20. At 24 it found
a feasible 217-draw row. The corresponding first-level `A0` values
are 93,461, 371,748 and 1,484,745. E7 computed `B=K+512` at level
zero and `A_used=24` instead of 16 at level one for all three sizes.
Later aligned lengths and query counts stay fixed.

**Production planner work.** E7 assembled the calls outside the
production schedule. Replace the power-of-two length assumption in
`crates/binary-jolt-planner/src/levels.rs::Level::big_k` and
`crates/binary-jolt-planner/src/levels.rs::final_degree` on the ZK
path with separate main and actual lengths. Use the exact sampled
prefix length in separation and entry calculations. Add an affine
base-case variant to `crates/binary-jolt-planner/src/phases.rs::Site`
and emit its conditioning bound, witness, grinding bits and changed
position threshold. Rebuild them in the checker.

For the E7 controls hold `k,n` fixed. For each grid value `η_grid` in
`crates/binary-jolt-planner/src/levels.rs::etas` try
`floor(sqrt(n(D+k))) + ceil(n η_grid)` for `A0`. Require convergence,
including E7's computed last-level sequence `48 → 53 → 54` at 20.
The probe used entrance degree 127 or the preceding draw count and
assumed zero extra mask batching units (per report 12, unverified).
It checked the individual site targets under those assumptions. Reprice
the actual packing and joint entrance. E7 establishes neither the
hiding lemmas nor an encoded row or whole-run Fiat–Shamir certificate.

#### Bytes, replay and grinding

Compute the joint closing price as a rational before rounding. For each
queried root let `P(s)=(1−s/n)^Q`. Expected distinct leaves and sibling
digests follow from `crates/binary-jolt-planner/src/cost.rs::query_bytes`
(computed from source, E2 and E2b). Retain the fraction before that
function's final ceiling for S5's ranking. To reproduce the E7 byte
table only, round up the combined leaf and sibling cost per level
before subtracting the clear price.

```text
leaves  = n (1−P(1))
siblings = Σ_(h=0..d−1) (n/2^h) (P(2^h)−P(2^(h+1)))
path_bytes = 16 l leaves + 32 siblings
```

The final reconstructed mask lane adds no transmitted field. Charge
each root's path once per use. Bound it before draws by
`16 l Q + 32 d Q`, or the tighter checked multiproof ceiling. After
draws require the exact length for the actual distinct positions.

Sum the packing messages, one field per private mask claim, four per
affine round (one aggregate record at a synchronized entrance), `k`
overflow fields per private level, every intermediate root and answer
pair, `D_last+3` base fields, two fields per closing round and all
paths. Count one 8-byte nonce per positive site, none otherwise, as in
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`.
Do not include inferred path counts or modelled variable nonce lengths.
S7 adds the initial commitments, proof nonce, framing and stage sends
once. Compute separate ceilings for each component, role, certificate
and package by checked sums. Record hash calls, field operations, peak
buffers, sample and draw counts, retry maxima, absorb and squeeze lengths
and every grinding input. Check before allocation and meter replay.

Use S6's sliding-window rule in **every** session. Start an absorb phase
at zero, count the final byte of every root occurrence including the
instance, key, advice, auxiliary, boundary, certificate and join roots.
For the next unfilled end `e` and third most recent actual end `h`
absorb `max(0,h+128−e)` zero bytes immediately before the root, or none
without `h`. Recompute this fill locally. Only a nonempty squeeze resets
the phase. Include all framing, repeated roots and fill in the replay.
Reject any sliding 128 absorbed bytes containing more than three root
ends. The constants come from S6 and the book's hash term. Fill costs
work and no proof bytes.

Keep least-nonce grinding. At a positive site the prover searches from
zero below `2^(g+7)`, including on accelerators. The verifier checks the
bound and the scheduled predicate. It need not repeat all losing trials.
The bound is computed from
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`.
Treat search exhaustion exactly as specified in S1. No random starting
offset or timing-dependent winner is allowed.

#### Proof obligations and inputs to S1

One outside model produced reports 10, 11 and 12. Require independent
review of each lemma below.
Use the book's classical adaptive adversary, fixed program and trusted
preprocessing, ideal duplex permutation `ψ` with inverse access and
independent Merkle random function `S`. Distinguish interactive hiding,
hash simulation, and soundness of the compiled proof.

**P2. Interactive opening and binding.** For every admitted schedule,
public input, ordered list of true linear claims and allowed honest
challenge tape, require a polynomial-time simulator given only the
schedule, public data and weights, aggregate target, public static input
or its authenticated public view, and tape. It must reproduce the joint
distribution of all messages and queried symbols for every satisfying
private input, with statistical distance zero in the interactive oracle
model. It must supply early sample answers before later claims become
available. Extend the statement to adaptively determined weights using
only public history. Never give it a private source's individual target.
The following six obligations specialize the proposed single-source
argument **per report 12, unverified**.

1. **Queries.** Condition on the main and carried data, sample pads,
   mask and high seeds. For any set of at most `Q` distinct positions,
   require full rank of the map from low seeds to all queried lanes.
   Repeated positions return the same tuple. Establish the last-level
   joint version with the base overflow below.
2. **Mask and affine rounds.** Establish the required block isolation
   for every generalized projection through `k` folds. For every allowed
   challenge tape and nonzero `ε`, the mask map to `μ` and the four
   fields of every round has rank `1+4k`. Include `a=1` and `b=0`.
   Show independence from the observations reserved to the seed blocks.
3. **Overflow.** Show that the entire high polynomial has the distribution
   produced by running the recurrence on fresh top `k` rows with all
   other inputs zero. Require the joint distribution with the mask and
   query observations. Do not assume uniform independent overflow fields.
4. **Samples.** For every pair of points, show that the two masked
   answers are uniform given prior history and current data, jointly
   compatible with all later checks, including prime selection. Prove
   the separation and entry bounds for the sampled tuple.
5. **Transition.** Given only the folded target and corrected positions,
   show that fresh encoding hides the entire carried vector at each
   switch. Prove the same for the synchronized entrance, common rounds,
   different source lengths, shared challenges and independent queries.
   Include arbitrary auxiliary weights, repeated static keys and empty
   application support.
6. **Last vector.** Show that `a_star I+b_star N_D` is invertible on
   the allowed support, with the necessary invariant blocks. Conditional
   on the masked vector, require mask rank `2+4k` including `e_star`
   and low-seed rank `l × distinct_positions + 1` including `h_star`.
   Account for the forced `μ_star`, reconstruction of `g` and all
   scalar closing records. Require joint simulation with the earlier
   levels, including a one-level proof.

For soundness, require round-by-round extraction of one consistent
decoded application tuple for every accepting source, except with the
certified phase errors. Prove that the sample equations bind that tuple
before subsequent challenges, and that the folded query checks, overflow,
join injection and affine base case preserve the claimed relation in
both directions for honest data and backwards for extraction. Cover
arbitrary values in ignored physical slots, the restriction on the base
challenge, and a malicious mask row committed in the last tree. Combine
this with Merkle binding and S1's Fiat–Shamir argument. P1, P4 and P5
receive the decoded coordinates and their checked relations.

**P3. Packing.** Show that the combined bit and native equation implies
an accepting packing transcript for honest data. Conversely bound
acceptance when the extracted bits or pad terms violate that equation,
including adversarial bridge cells. Establish a simulator for the
trace-zero messages and linearized square response conditional on the
public history. Prove that substituting the combined native form for
the hidden target pad, with correlations from S2 and S5, preserves the
distribution and that the sparse and factored evaluators equal the
dense bit weights. Account for the joint draw and both packing challenge
groups. The target is zero interactive hiding error (per report 10,
unverified).

**P9. Unopened leaves.** For every single-use private tree and permitted
challenge tape, condition on all non-hash observations, including every
opened tuple, fold, carried seed observation, overflow, sample, packing
response and final disclosure. For any unopened position require
conditional maximum point probability at most `2^−κ_i` for its tagged
leaf payload, where `κ_i = 128(2^k_i−k_i−1)` bits (per report 12,
unverified). Include the bundled final mask. The minimum at `k=3` is
512 bits, computed from that proposed bound, per report 12, unverified.
Do not import a stronger entropy estimate from another seed layout.

Show that after simulating the duplex, the side information satisfies
the independence hypothesis of ZOOK Lemma B.2. Replace unopened leaf
digests by uniform strings, compute internal hashes consistently and
then substitute P2's simulator. Bound adaptive queries before and after
the proof, including repeated tags or proof nonces and previous proofs.
A conservative single-proof candidate is
`t_S Σ_i n_i 2^−κ_i` for `t_S` Merkle queries (per report 12, unverified).
Its claimed estimate below `t_S × 2^-490` applies only to the example
schedules, per report 12, unverified. Use a tighter tagged bound only
after proving it. For two uses repeat the conditional statement with
**both** complete views, the union of query sets and the same identity.
P7 must supply the resulting entropy and simulation error to S1.

**P6 inputs.** Supply the following ledger to the pending S1 overview
for each proof, role and package. These proposed accounting terms are
**per report 11, unverified**. S1 fixes the adaptive game, proof and
query budgets, retry policy and combined bound. Do not spend the full
hiding allowance independently at each layer.

| Contribution | Input to the combined statement |
|---|---|
| Interactive stages, covers, packing, samples, folds and close | Zero conditional on P1–P5, both residual cover draws outside `{0,1}` and the specified rejection supports. Count every rejection and exhaustion. |
| BitZ | Send `L,b,q` and the prime draw counts to S5. For `u = 2^(b+136) mod q` the pad term is at most `L u(q−u)/(q 2^(b+136))`. Add S5's challenge bias and sampler accounting once. |
| Unopened leaves | Per-tree `n,k,Q`, role, tag, nonce, use count and the P9 bound. Reconcile repeated identity and nonce events across proofs. |
| Least-nonce search | The simulator performs the honest search, preserving the inspected predicate bits and programming only the remaining challenge output and hidden state at success. Target zero distributional difference. Charge actual search work and identical abort behavior. |
| Duplex programming | Supply the first-squeeze entropy `κ_root` for each session, programmed squeeze count `N_prog`, total simulator work `v_sim` and forward plus inverse query count `t_ψ`. Include repeated or public pre-states separately. |

The candidate duplex term per report 11, unverified, is

```text
t_ψ 2^−κ_root + 2 t_ψ N_prog / 2^576
    + (t_ψ + v_sim)² (2^−576 + 2^−1600).
```

Justify first-squeeze entropy under the actual nonce, instance and root
order, including a root that straddles rate blocks. Never count the
same nonce as fresh twice. Charge labelled randomness expansion under
S7's seed model. S1 must combine all terms, including aborted attempts,
and check the owner's adaptive `2^-128` target in the book's model.

### Alternatives Considered

- **Separate pad tree or another sheet.** At `log_T = 22` E2 computed
  56,573 and 57,827 extra opening bytes for joining 4,096 and 8,192
  cells. The cheapest tails opened every leaf. E2b computed 11,700–14,818
  extra opening bytes across its doubled-sheet sweep and 128 MiB more
  raw trace storage at 22. Private input coordinates avoid that second
  tree and routine doubling.
- **Plain folding.** E6 found no certified scalar fold on a sampled
  untrusted level. ZOOK Lemma A.1 requires three times the permitted
  disagreements to be strictly below the minimum distance. That condition
  does not justify the Johnson schedules. Keep the affine combiner,
  including the base check.
- **Unshifted encoding or unpadded samples.** High basis factors vanish
  on part of the clear domain. The shift protects the queried positions.
  The invertible matrix covers every full-field sample pair, including
  duplicates. Neither change replaces the other (per report 12, unverified).
- **Leaf salts.** R1 chose unsalted tagged leaves. Report 11 estimated
  15.9–24.3 KiB for 32-byte salts across the full configuration at 22
  (per report 11, unverified). Require P9 before admission.

### Open points

- **P2 and P9 review.** Report 12 ends `proved-with-changes`, per report
  12, unverified. Its reported machine checks cover block isolation on
  concrete layouts over a prime field and rank and base simulation over
  `GF(2^8)`. They do not establish the production-field lemmas. Require
  independent review of the six statements, the generalized projection,
  ignored slack, conditioned soundness and the full unopened-leaf hybrid.
- **Joins and P3.** The synchronized entrance and single combined packing
  reduction are proposals. Settle them with the aggregate simulator,
  correlated-pad packing proof, joint list and shared-phase bounds and
  measured comparison of compatible widths. Include the key-fixed static
  entrance. Reject unsupported combinations.
- **Smaller traces.** E7 rules out the current level-zero geometry at
  12–15 for its tested counts. It did not search alternative geometries.
  Keep the version 1 floor of 16 on this set. As a later optimization
  search dedicated small-trace rows, compare complete bytes and work
  against the padded row and require fresh P2, P9 and planner coverage.
- **Rows and size policy.** Integrate E7's bound calculations in the
  production planner, repeat with the actual stage counts and reconcile
  the opening allowance at 22 with measured costs. Publish the full capacity
  sweep, numeric fraction limits and exact exception tuples if any.
  Require a measured necessity, public cutoff and explicit approval
  before allowing any one-sheet doubling. Generate each role's IDs,
  rates, records, memory and work ceilings with S7. No estimate qualifies
  a release row.
- **Compiled hiding.** S1 must settle the multi-proof programming terms,
  nonce reuse, bounded retries, grinding exhaustion and labelled randomness
  assumptions. Freeze the S3 retry limits, static and advice commitment
  framing, session replay and independent vectors with S7. Measure paired
  costs at M5 and M8 before publishing a supported profile.
- **Later roles.** Settle the two-use layout and exact seed allowance with
  P7 and P9, including joint overflow and overlap tests. Price RAM plus
  the digest and RAM plus the state table on complete packages. Certify
  the chosen flat profiles and the separate P8 last-node profile before
  enabling their S7 cells.

## Documentation

When the design lands, fold the layout, opening and packing into
[Commitment](../docs/book/src/02-commitment.md). Add the session and
grinding rules to [Transcript](../docs/book/src/01-transcript.md), the
catalogue and pricing to [Planners](../docs/book/src/implementation/planners.md)
and the admission split to [Formats and epochs](../docs/book/src/08-formats.md).
State the reviewed bounds in [Soundness parameters](../docs/book/src/07-soundness.md)
and [Soundness proofs](../docs/book/src/security/proofs.md). Update the
[ZK roadmap](../docs/book/src/future/zero-knowledge.md), [continuations](../docs/book/src/06-continuations.md)
and [design rationale](../docs/book/src/decisions.md).
Remove this spec and its index row after integration.

## Execution

First split the prover driver at
`crates/binary-jolt-prover/src/prover.rs::prove_in_execution_with` and
`crates/binary-jolt-prover/src/prover/batches.rs::prove_from_outer`.
Expose the checked replay underlying
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` without a
public unchecked acceptance path. Preserve the existing clear adapters.
Implement the following changes behind mode-neutral interfaces.

| Change | Existing implementation to generalize |
|---|---|
| Shifted domain and transform, including the position lookup | `crates/binary-jolt-pcs/src/ntt.rs::Encoder`, `crates/binary-jolt-verifier/src/whir/code.rs::DomainTable`, `crates/binary-jolt-verifier/src/whir/code/positions.rs::domain_coordinate`, `crates/binary-jolt-verifier/src/whir/fold.rs::fold_leaf` |
| Explicit lane dimensions, layout checks and commit requests | `crates/binary-jolt-pcs/src/commit.rs::commit_through`, `crates/binary-jolt-verifier/src/whir/params.rs::Schedule::validate_records`, `crates/binary-jolt-verifier/src/whir/verify.rs::check_levels` |
| Truncated partners, carry and high polynomial | `crates/binary-jolt-verifier/src/whir/projection.rs::Projection`, `crates/binary-jolt-pcs/src/affine.rs::AffineLevel::fold_overflow`, `crates/binary-jolt-verifier/src/whir/projection.rs::overflow_correction` |
| Padded samples at every root on host and device | `crates/binary-jolt-pcs/src/sample.rs::row_answers`, `crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` |
| Mask claim, nonzero challenge, round fields and wire validation | `crates/binary-jolt-verifier/src/whir/verify/body.rs::Entry`, `crates/binary-jolt-verifier/src/whir/fold.rs::FoldChallenges::next_claim`, `crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof` |
| General weights, packing and source injection | `crates/binary-jolt-pcs/src/open/body.rs::Bridge`, `crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`, `crates/binary-jolt-verifier/src/whir/claim_batch.rs::ClaimBatch::weight`, `crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` |
| Tagged leaves, bundled mask, reconstruction and masked close | `crates/binary-jolt-pcs/src/merkle.rs::MerkleTree::hash_canonical_into`, `crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf`, `crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::run`, `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` |
| Coupled search, base phase, join pricing and certificate replay | `crates/binary-jolt-planner/src/search.rs::generate`, `crates/binary-jolt-planner/src/levels.rs::fold_rows`, `crates/binary-jolt-planner/src/phases.rs::positions_error`, `crates/binary-jolt-planner/src/certificate.rs::verify_level`, `crates/binary-jolt-planner/src/compose.rs::kappa_avg` |

Start M5 with one native private source on CPU. Add the trace suffix,
packing and one finalizer before enabling public RV64I. Add joins, advice
and the late BitZ source only with their pricing and tests. Keep the
experimental and release policies distinct through M8.

## References

- [ZOOK, Zero-Knowledge IOPPs for Constrained Interleaved Codes](https://opencryptology.org/2026/391.pdf),
  §§6, 9, 11, 12 and Appendices A and B.
- [Affine Combiners for Reed–Solomon Proximity Gaps](https://opencryptology.org/2026/2863.pdf#page=24),
  Theorem 4.10 and the definitions in §§1, 3 and 4.
- [Sumcheck bit packing](https://opencryptology.org/2026/2770.pdf#page=10),
  Figure 2, Theorem 4.3 and §4.1.
- [R1 cross-spec review](../zk-experiments/R1-spec-review.md), requirements
  for S3. The R1 rulings govern shared interfaces, especially X07, X09,
  X14 and P03.
- The investigation plan §§2, 4, 5, 8 and 11–14 and the
  owner's decisions of 2026-12-22. Report 02 covers the clear commitment.
  E2 and E2b price placement, E4 checks the driver, E6 checks the fold,
  M1-4 counts sends and M2-0 records compatibility. E7 checks the
  private layout, phase parameters, domain fit and expected stream bytes.
  Reports 10 (security review), 11 (hiding error) and 12 (affine opening)
  are unverified inputs to the proof obligations.
