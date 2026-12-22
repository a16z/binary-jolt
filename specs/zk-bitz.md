# Spec: Zero knowledge for BitZ integer arithmetic

| Field | Value |
|---|---|
| Author(s) | Codex |
| Created | 2026-12-22 |
| Status | proposed |
| PR | |

## Summary

BitZ proves integer arithmetic over a prime field whose modulus the verifier can choose
after the witness commitment. The clear proof reveals field evaluations and the last
integer column sums. In zero-knowledge (ZK) mode the prover commits random integers
with the trace, uses their residues to hide the field messages and commits a bounded
quotient in place of the last sum. A single exponent circuit reduces the integer query
and the checks on its pads to claims on committed bits. The verifier admits only
capacity vectors for which it can plan that circuit with one terminal column.

## Intent

### Goal

Prove RV64M and Xbigint arithmetic in adaptive non-interactive zero knowledge with
a hiding error of at most `2^-128` for the whole proof, including flat private
continuations.

The [BitZ chapter](../docs/book/src/protocol/bitz.md) defines the integer relations.
Flat continuations prove consecutive chunks separately and link their private
boundary states. The verifier learns the chunk count and the uniform public profile.
Write `Fq` for the field modulo the odd prime `q` and `H` for the binary field
`GF(2^128)`. A pad is secret randomness reserved for one sent element. A residual
is the difference between the two sides of a verifier check. The ZK verifier
records checks on hidden values as equations in the pads. BitZ needs its own
residual zero-check over `Fq`. The exponent circuit uses the common stage protocol
over `H`. WHIR, the commitment scheme, opens only binary-field claims.

### Invariants

| Property | Enforcement |
|---|---|
| The public statement, configuration, capacities and chunk profile determine every dimension. Live counts, active slots, record contents, pads, sums and the quotient stay hidden. | Admission derives the layout and schedule before reading stage bytes. The shape test compares empty, sparse and full executions. |
| Every send has one pad in its own field. The prover writes and absorbs the same masked vector once. | A typed event cursor checks stage, member, occurrence, field, encoding and width. It rejects missing, duplicate, misordered and unused slots. The transcript test checks shared rounds. |
| Every integer pad is fixed before prime selection. Every partial and quotient bit is fixed before the exponent challenges. | Separate trace and auxiliary commitment states enforce this order. The decoder rejects missing roots, unexpected roots and noncanonical residues. |
| The prime-field reduction authenticates the same bits as the binary opening. | The verifier derives all bit weights and source offsets. It rejects a failed residual, exponent, parity, bridge or opening check with a typed error. No prover-supplied plan or unchecked conversion between fields is valid. |
| Every admitted terminal has one column and satisfies the integer bound below. | The planner checks dimensions, work and prime bounds with checked arithmetic. The verifier rejects unsupported models, overflow and infeasible schedules before allocation. |

The target and the format decisions below are requirements from the owner's
decision record (D4, D15–D17). Counts for existing code are measured or computed
from source as marked. Counts for the proposed protocol are estimates derived
from the stated construction. Indices, field identities and protocol identifiers
denote definitions.

### Non-Goals

This spec does not change the integer instruction semantics, expand the record
law, hide public capacities or choose new WHIR parameters. The hidden-shape
specification (S4) defines activity and neutral records. The continuation
specification (S6) defines the flat hand-off. Recursion comes later. This spec
states the proof obligation P4 and does not discharge it.

## Evaluation

### Acceptance Criteria

- [ ] The route test proves and verifies each route below on CPU, including the
  full configuration, a fixed-prime word operation, a sampled prime, a mixed
  integer workload with shared Keccak rounds and a flat multi-chunk execution.
- [ ] The shape and transcript tests reproduce the clear counts below for the
  same fixtures, reconcile every ZK byte and pad, and find no raw terminal sum.
  A positive capacity with no live records still runs BitZ.
- [ ] The algebra test checks the recorded equations against the clear verifier
  and an independent integer calculation through every reduction level. Both
  sides derive identical public weights, challenge order and opening sources.
- [ ] The planner test reproduces the E5 minima under E5 pricing, regenerates
  the ZK frontier and checks each decision against a constrained search with
  full ZK pricing. Each rejection identifies a failed bound.
- [ ] The rejection tests below fail at the intended check. Release admission
  rejects a row without a reviewed P4 bound and a complete hiding and soundness
  account for its maximum chunk count.
- [ ] The paired benchmark reports the costs below and reconciles the byte
  totals with the encoded proofs. The compatibility fixtures pass with every
  intentional change recorded by the formats specification (S7).

### Testing Strategy

Keep the clear `proof_golden`, `wire` and `tamper` suites, integer vectors,
frontier generation and shared-round tests passing. Existing anchors include
`crates/binary-jolt-prover/tests/rest/bitz/staged/determinism.rs::late_integer_sha3_proof_bytes_are_frozen`,
`crates/binary-jolt-prover/src/bitz/exponent/batch/tests.rs::shared_ticks_match_the_cpu_prover`
and `crates/binary-jolt-verifier/src/bitz/plan/schedule/generate.rs::frontier_is_generated`.
Run the relevant crates with `cargo nextest run --locked --cargo-quiet`.

| New test and keep class | Independent observation |
|---|---|
| Routes (a) | The public entry points accept valid proofs for public and committed programs. Fresh seeds change proofs without changing the statement or result. |
| Shape and transcript (d) | Freeze both codecs, root order, challenge prefixes, event offsets, nonces and source spans. Compare equal capacities with no live records, one per reserved class and full occupancy. Include absent BitZ, zero outer rounds, a single witness level and shared ticks. |
| Algebra (c) | On small exhaustive inputs, compare the residue histogram, affine replay, residual sum, batched bit query, exact partials and quotient with direct arithmetic. Exercise zero and maximal quotient, nonzero high pad bits and both parities. |
| Planner (c) | Check the vectors below at the minimum and one unit below it. Compare regenerated tables with checked-in tables and direct search. Record trace expansion, auxiliary capacity and charges separately. |
| Rejection (e) | Mutate a pad bit, terminal coordinate, residual coefficient, mirror, partial bit, quotient low or high bit and root order separately. Exercise an invalid parity with a matching group exponent in a component test. Reject a residue at least `q`, a raw partial, a missing single-level auxiliary root, cross-mode replay, wrong budget and an uncertified row. |
| Backend agreement (d) | When CUDA supports ZK, compare seeded CPU and device events, bytes and challenges, including shared ticks. Reject unsupported device geometries explicitly. |

ZK changes proof bytes and requires new descriptor, key-binding and proof fixtures.
New kinds and parameter sets are additive in epoch 1. S7 binds the model identity
and lists any small changes to existing encodings for integration or simpler code.
Regenerate affected goldens, registration digests and generated tables together.
M2-0 supplies the clear compatibility baseline. CPU coverage comes first. CUDA
must pad before the device absorbs a message.

### Performance

Use the wire census M1-4 and report 01 as the clear baseline. The following
estimates count the proposed residual and batching scheme below. They exclude
changes in the WHIR schedule unless stated. Let `Q` count clear prime-field
sends, `U` raw terminal sums and `L` all ZK prime-field sends. Write `b` for
the public prime bit bound and `r` for the terminal row exponent. B and C
are the committed routes in the [wire table](#clear-sends-and-their-replacements).

| Cost | Increment over the same clear route |
|---|---|
| Prime-field wire, estimated from M1-4 and MORPS phase one (report 08) | Replace each old residue in place. Add four pairs of coefficients and two endpoints, so `L = Q + 10` when present. Delete `U` raw words. At 16 bytes each the change is `16(10 - U)` bytes. Add five positive grinding sites at 8 bytes each for the residual and batching. |
| Trace storage, estimated from M1-4 and the integer-pad rule | Reserve `L(b + 128)` private bits, or `ceil(L(b + 128)/128)` packed cells before alignment. At `b = 116`, the B, C and scaled C26 examples need 58, 79 and 231 cells respectively. No BitZ means zero. Count binary pads separately. |
| Auxiliary storage, estimated from E5 geometry | For `P` nonterminal columns across both input blocks, commit `128P + r` bits before alignment. Subtract `128P_clear` for the old columns. A previously single-level proof gains an auxiliary commitment. |
| Binary wire and pads, estimated from reports 01 and E1 | Count the new forest and shared tick schedule minus the old one. Add one sent mirror per required mirror, plus any padded intermediate products from the common binary residual. Each extra binary send costs 16 bytes and one private binary-field cell. |
| Verifier work, estimated from E5 and report 08 | Add four quadratic folds, two evaluations on the residual grid, one endpoint product, one batching draw, five grind checks and a linear pass over the pad coefficients. Price the extra forests, quotient leaves, bridge and joint opening separately. The quotient bases need at most one inverse-power base and `r - 1` successive squarings. |

**Example estimate for one MUL without Keccak.** Use the clear M vector at
`log_N = 8` from E5 and the M1-4 counting rule. The clear planner selects
16 rows and 16 columns. For a ZK accounting example, keep the 256 witness
bits until the terminal and choose pad row exponents 9, 9 and 8. The 30
pads of 247 bits occupy 58 packed cells. The virtual pad rectangle has
32 by 256 bits. Its reductions produce 16, 4 and 2 columns, leaving 256
bits to merge with the witness. This gives `r = r_max = 9`, hence `b = 119`,
and 2,825 auxiliary bits before alignment.

Using the source counts in
`crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry::sent_values`
and `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::batch_counts`
(reports 01 and E5), this example grows from 2 layers and 10 rounds to
5 layers and 55 rounds. The standalone forest sends 250 binary elements
instead of 49, including roots, children and leaves. At 5 products per
round and 6 per layer, the layer work increases by 243 binary products.
These estimates exclude splits, binary residuals, nonces and opening costs.
The example illustrates the calculation. Admission still has to price it.

Run paired `binary-jolt-bench-prod` measurements on the same host at `log_T = 22`
for public RV64I, committed production and all families. Report proof bytes,
peak memory, prove and verify times, pad fraction of trace inputs, auxiliary
symbols, transcript permutations and model units. The whole-proof targets in
plan §5 are +10% bytes, +10% prover time and +20% verifier time. Report 09
and M2-0 provide no paired measurement establishing these targets.

## Design

### Architecture

The shared ZK crate derives the event layout and weights from the public shape.
The ZK prover keeps clear values for arithmetic. The ZK verifier runs the same
stage checks over recorded values under the active modulus. It passes only
claims over `H` to the joint opening. The common pads and residual specification
(S2) handles binary stages. The commitment specification (S3) handles private
inputs, bit packing and the joint opening, retaining the affine combiner on
private WHIR levels.

```text
program and advice bindings
  -> trace root (witness, integer pads, binary pads and masks)
  -> prime -> outer -> inner -> residual -> batching challenge
  -> auxiliary root (partial bits and quotient bits)
  -> exponent circuit -> bridge and binary checks -> joint WHIR opening
```

#### Clear sends and their replacements

Let `m = log_slots`, `n = log_N = log_bits` and `E` be the maximum number of
equations per record across reserved classes. The outer zero-check sends two
coefficients of the quadratic cofactor per round and then `E` ordered triples
`(A_e,B_e,C_e)`. With one slot it sends only the triples. The inner sum-check
sends two coefficients per round and the final bit evaluation `u`. Thus
`Q = 2(m + n) + 3E + 1`. The clear prover also sends one raw little-endian
`u128` per terminal column. Both kinds occupy 16 bytes. These counts come
from source (report 01 and M1-4),
`crates/binary-jolt-verifier/src/bitz/piop/wire.rs::PiopProof::wire_bound`
and `crates/binary-jolt-prover/src/bitz/exponent/batch.rs::forest_head`.

| Route and evidence from M1-4 | Trace exponent | Capacity per present class | Outer + inner residues | Q | U |
|---|---|---|---:|---:|---:|
| A, public RV64I, measured | 1, 12 | absent | 0 + 0 | 0 | 0 |
| B, committed RV64IM with Keccak, Zbc and Xgf128, measured | 3, 12 | 1 | 3 + 17 | 20 | 16 |
| C, B with Zicclsm, Xbigint and committed advice, measured | 4, 12 | 1 | 8 + 23 | 31 | 8 |
| B, computed from source | 22, 26 | 65,536 and 1,048,576 respectively | by formula | 84, 100 | 32, 32 |
| C, computed from source | 22, 26 | 65,536 and 1,048,576 respectively | by formula | 95, 111 | 4, 1 |

M1-4 measured B with MUL, carryless multiplication, binary-field multiplication
and short Keccak. C adds crossing loads and stores, slot-zero MulMod and
the Keccak sponge. At unit capacity the source projection for B and C at
both larger sizes keeps the measured counts. Size pads from the formula even
when a row exceeds the largest example of 111.

The clear verifier reduces each sum modulo `q`, exponentiates it and reads its
low bit for parity. ZK removes that entire wire vector and its absorption.
It also hides nonterminal root evaluations, exponent rounds, children, leaves,
splits, auxiliary reductions and bridge values. Grinding nonces remain public.

#### Commitments and draws

The following order applies independently in each flat chunk. Use fresh,
domain-separated randomness per proof, chunk, field and event. With no reserved
integer class omit the entire BitZ sequence, including the auxiliary root.
Otherwise run it even when every slot is inactive. M and Xbigint share one
prime, one integer query and one exponent circuit.

1. Bind the admitted statement, model, public capacities and program binding,
   then the advice binding if present, as in
   `crates/binary-jolt-verifier/src/verifier/commitments.rs::bind_trace`.
   Before the trace commitment, derive the entire pad layout including the
   residual and binary stages. Bind the trace root and complete its commit-time
   draws and answers. This root commits the witness and all integer pads.
2. Select the planned prime. For a fixed prime consume no sampler draws.
   Otherwise verify the projection nonce when required and replay the bounded
   prime sampler from this transcript. Reject exhaustion. Bind the prime
   before the first integer challenge. Neither route sends the modulus.
   Keep the rules in
   `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`.
3. Draw the outer point and equation weights, run `piop.outer`, bind its
   triples, draw the inner batching weights, run `piop.inner` and bind the
   padded `u`. Run the prime-field residual immediately. Bind both endpoints
   before drawing the batching challenge `theta`.
4. Compute the combined query, its partials and quotient. Bind the private
   auxiliary root and finish its commitment session before drawing any
   exponent column, slot or layer challenge. Keep this root even for one
   witness level. The clear ordering to extend is
   `crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`.
5. Run the padded exponent circuit, bridge and remaining binary stages.
   After the common binary residual, open the trace and auxiliary claims
   together with the other scheduled sources in S3. No pad-only root or
   independent clear auxiliary opening is permitted.

At each draw bind the scheduled messages first, verify any required nonce,
then squeeze. Filter aliases and compress before padding. Use the same vector
for the transcript and proof. Derive hidden input claims symbolically and
never absorb their clear values. Report 09 and experiment E3 identify the
separate writes and shared rounds that this order covers.

#### Integer pads

For a candidate schedule let `r_max` be the maximum row exponent including
the pad reduction and merged terminal. Set `b = 128 - r_max` and require
`q < 2^b` (computed from source, E5). For each sent residue sample an
independent uniform integer `p_i` in `[0, 2^(b+128))`. Store its bits in
event order, least significant first, in a disjoint private input region of
the trace codeword. Allocate outer coefficient pairs, triples in equation
order, inner pairs, the query value, residual pairs and the two endpoint
pads in that order. Pack consecutive bits across pad boundaries. Only the
final alignment tail is public zero. The verifier must authenticate the same
Boolean coordinates in the exponent leaves and the trace opening.

After selecting `q`, use `P_i = sum_j (2^j mod q) p_{i,j}` in `Fq`.
Normally send `v_hat_i = v_i + P_i` modulo `q` and record
`v_i = v_hat_i - P_i`. The two residual endpoints below use nonzero public
multipliers on their pads. Decode canonical residues only. Keep the original
quadratic formats in
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream`.
The prover folds clear polynomials at the challenges from the masked wire.
The verifier folds affine expressions, including the omitted coefficients.
For an outer cofactor it receives the masked linear and quadratic coefficients
and recovers the constant from the equality-weighted sum rule. For an inner
round it receives the masked constant and quadratic coefficients and recovers
the linear term from the ordinary sum rule.

Size the region for this shape only. Keep it small relative to the main
trace. Use the one-sheet encoder whenever it fits. Only S3's exceptional
overflow rule may double a one-sheet trace. The planner must count this
region alongside binary pads, masks, seeds and alignment before admission.

#### The prime-field residual

The only hidden products in the two integer sum-checks occur in the normalized
outer terminal. Let `s` be its output, zero if there were no rounds, and
`eta_e` the public equation weights with `eta_0 = 1`. The required relation is

```text
sum_e eta_e A_e B_e = s + sum_e eta_e C_e.
```

Individual triples at a random point need not satisfy `A_e B_e = C_e`.
Report 01 and the current catalogue give at most four products and twelve
terminal elements, computed from
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::descriptor`
and `crates/binary-jolt-verifier/src/bitz/piop/verify.rs::OuterChallenges::check_residual`.
Use the affine expressions for the triples in the inner batching rule. Record the
inner output equation `s_in = W(rho) u`, where `rho` is the inner challenge
point and `W` the public weight polynomial. Never divide by `W(rho)`.

This draft instantiates the plan's four-round check with the two free cells
of MORPS (report 08). A free cell is a random entry whose partner in the
product is zero. It hides an endpoint without changing the Boolean sum.

1. Form two length-16 arrays `A'` and `B'`. At index `e < E` put
   `eta_e A_e` and `B_e`. Reserve index 14 for `(P_a,0)` and 15 for
   `(0,P_b)` using the two endpoint pads. Fill every other entry with zero.
   Reject layouts with more than the plan's twelve product slots.
2. Starting from `s + sum_e eta_e C_e`, run sum-check on the product of the
   multilinear extensions of these arrays, low bit first. In each round send
   padded `c_0,c_2` for the quadratic. For incoming claim `v` recover
   `c_1 = v - 2c_0 - c_2` on the hidden coefficients. Evaluate at a fresh
   challenge uniform in `Fq` excluding zero and one. Use bounded rejection
   sampling and reject exhaustion.
3. At the resulting point `z`, send `a = A'(z)` then `d = B'(z)`.
   These already include their pads with multipliers `eq(z,14)` and
   `eq(z,15)`, both nonzero. Here `eq(z,i)` is the multilinear indicator
   of the Boolean index `i`. Do not pad them twice. Record the final
   running claim `s_res = a d` and both endpoint equations. Since `a,d`
   are on the wire, their product is public. All three equations are affine
   in the committed pads. The earlier round coefficients have independent
   pads even though the clear polynomials depend on the free cells.

#### From prime-field checks to the exponent circuit

WHIR cannot directly open the prime-field pad rows or residual endpoints.
The proposed remedy is to batch them into the exponent circuit's bit query
(report 10, finding B4, per the security review, unverified). The following
instantiation fixes the row order and accounts for the degree of the batch.

Write `x` for the logical witness bits. After binding the endpoints, form
these left sides in order, each with required value zero in `Fq`. Evaluate
all hidden expressions by the pad substitutions above.

```text
D0 = sum_s eq(rho,s) x_s + P_u - u_hat
D1 = s_in - W(rho) (u_hat - P_u)
D2 = s_res - a d
D3 = sum_e eq(z,e) eta_e A_e + eq(z,14) P_a - a
D4 = sum_e eq(z,e) B_e       + eq(z,15) P_b - d
```

Reconstruct omitted round coefficients from the running claims. This includes
the outer terminal relation in the starting claim for `D2`. No extra claimed
value may enter after the batch draw. Draw one fresh `theta` uniform in `Fq`.
Collect like terms in `sum_i theta^i D_i` and move the constant term to the
right. The verifier derives the public coefficients `lambda_i` and the
target `u_*` in the following equation.

```text
sum_s eq(rho,s) x_s + sum_i sum_j (lambda_i 2^j mod q) p_{i,j} = u_*  (mod q).
```

Price the new draws using the rule in
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::exact_q_grind`.
For loss `c` and support size `S`, use the least nonnegative `g` with
`2^g S >= 2^128 c`. The proposed residual rounds use `(c,S) = (2,q-2)`.
The five-row power batch has degree at most four and uses `(4,q)`.
A single draw here does not justify a unit loss. Include the new sites in
prime selection, the grinding schedule and the transcript certificate.

#### Reduction to one column

The clear query has a product of per-coordinate weights
(`crates/binary-jolt-verifier/src/bitz/leaves.rs::query_tensor`).
Arbitrary `lambda_i` need not have that form. This draft proposes two input
blocks in the same exponent circuit. Both contribute to the single target.
No block subtotal goes on the wire.

- Keep the witness block in the book's order. In the pad block use the pad
  index as the low axis and bit position as the high axis. Round each axis
  up to a power of two with virtual zeros. Map `(i,j)` to trace bit
  `i(b+128) + j` relative to the pad region. Virtual entries have no opening.
  Keep the entire pad index in the first row dimension. The remaining row
  axes can take low bits of `j`. For `j = h 2^t + l` with `t` low bits,
  row and column weights are `lambda_i 2^l` and `2^(h 2^t)` modulo `q`.
- For either block split weights into row and column factors. For every
  nonterminal column commit the 128 bits of the exact dot product of the
  input bits with canonical row weights in `[0,q)`. Check each such integer
  by the book's exponent and parity equations. Give its bit `j` the old
  column weight times `2^j` modulo `q` at the next level. This is the
  recurrence in `crates/binary-jolt-verifier/src/bitz/tensor.rs::CoefficientTensor::next_level`.
  A nonterminal split with row exponent `s` replaces exponent `n'` by
  `n' - s + 7` and must shrink it (computed from source, E5).
- Stop each block at a public size. Concatenate the remaining witness terms
  then the remaining pad terms, with their full public coefficients. Append
  zeros to the next power of two `R = 2^r`. This is the sole terminal
  column. Count all its rows when choosing the prime. A block that already
  fits can contribute its original terms directly. Never append extra pad
  terms to a terminal whose bound was computed for the witness alone.

#### Committed quotient and binary opening

Write `lift` for the canonical integer representative. For terminal bits
`y_i` and coefficients `a_i`, define

```text
T = sum_{i<R} lift(a_i) y_i,    0 <= T <= R(q - 1)
k = (T - lift(u_*)) / q,       0 <= k < R.
```

The prover checks exact divisibility and range. In the auxiliary input put
witness partials first, then pad partials, each in level then column order,
least significant bit first. Append exactly `r` Boolean digits `k_j` of
`k`. Even a quotient-only auxiliary input must have a hiding commitment
(report 10, B4, per the security review, unverified). The verifier derives
the width and authenticates these bits. It never receives `T` or `k`.

Let `g` generate the multiplicative group of `H`, of order `M = 2^128 - 1`.
Use the following terminal product and parity checks from the committed-quotient
construction in the earlier ZK specification. The sums in the parity line
are in the binary subfield.

```text
prod_i (1 + (g^lift(a_i) + 1) y_i)
  * prod_{j<r} (1 + (g^(-2^j q) + 1) k_j) = g^lift(u_*)
sum_i (lift(a_i) mod 2) y_i + k_0 = lift(u_*) mod 2
```

In circuit order, take the witness reductions, the pad reductions and then
the merged terminal. For each nonterminal level place the input product
tree before the tree for the committed partial bits. Repeat shorter column
axes over unused high coordinates. Use identity leaves for unused slots.
Place one leaf per quotient bit after the terminal rows in increasing bit
order. Pad the product tree with ones to a
power of four and rederive the shared layer dimensions. The extra leaves
change the circuit size, not the number of summands in `T`. Replace the
clear target and parity paths in
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::PublicInput::check_target`
and `crates/binary-jolt-verifier/src/bitz/exponent/claims.rs::level_parity`.

The prover uses the Goldwasser–Kalai–Rothblum (GKR) protocol to reduce all
product trees together. Send one padded common root evaluation for each
nonterminal equality. Derive the terminal root publicly. Bind the roots
before drawing the slot point. Pad the compressed round coefficients and
four children per layer, including a layer with no rounds. Record the
child product even then. On shared Keccak ticks pad each joint coefficient
once after compression. The arity and zero-round case follow from source
(report 01), `crates/binary-jolt-verifier/src/bitz/exponent/batch.rs::BatchGeometry`
and `crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::LayerVerifier::verify`.

Combine leaf and parity claims with fresh binary challenges after binding
the leaf values. Bind padded splits before the bridge challenges. Send
virtual witness claims through the record bridge, pad-bit claims to the
private trace region and partial and quotient claims to the auxiliary
region. For each hidden evaluation open the public-weight equation
`evaluation + binary pad = sent value` jointly across its sources. Include
the binary residual's final claims. Enforce Boolean packing on every bit
source. No `Fq` scalar is reinterpreted as an `H` scalar.

For Xbigint the clear verifier uses a direct pointer digit to weight a
second read at the complementary point, called its mirror. At the
`memory.bytecode` exit, send the padded direct digits, then the required
padded mirrors in digit order, then the padded read for inactive records.
Drop the old combined read. Open each
read with its own public weights. Record every digit times mirror product
in S2. This removes the hidden digit from the later opening weights in
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with`
(E1). Use S4's capacity-based weights and neutral records.

#### Planner and admission

Set the ZK Xbigint work budget to **160,000** binary-field multiplication
equivalents, the estimate discussed in E5. Retain **262,144** for ZK RV64IM
(computed from source, E5). The owner fixed a minimum of **136,682** for
Xbigint. This draft reserves the difference for ZK work because that minimum
leaves no room on Near. The proposed cap does not establish full coverage.

E5 measured planner decisions with one terminal column over the clear
arithmetic geometry. All 85 RV64IM vectors and 132 of 136 Xbigint vectors
fit. The latter comprise 57 of 57 M-only reservations, 51 of 51 Xbigint-only
and 24 of 28 mixed vectors. Empty, sparse and full bindings agreed.
E5 computed the following minima from source and the sweep, including an
estimated sampler charge but excluding ZK costs and joint placement.

| Mixed vector | log_N | Minimum work | Excess over 131,072 |
|---|---:|---:|---:|
| Split | 32 | 134,255 | 3,183 |
| Near | 33 | 136,682 | 5,610 |
| Dense | 35 | 133,367 | 2,295 |
| Tiles | 35 | 135,179 | 4,107 |

For reproducible boundary tests, use E5's input vectors in
`crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::ALL`
order. Use committed SHA3-256 and the smallest positive trace exponent
covering the total reserved records. These numbers are fixture inputs.

- **Split** assigns `2^k - 1` in order for
  `k = [18,18,18,18,19,20,19,20,20,21,21,20,21,18,16,18,16,18,16,18,16,18,16]`.
- **Near** assigns `2^17 - 1` to each M class, `2^20 - 1` to each MulMod
  and `2^18 - 1` to each InvMod, with secp256k1 MulMod set to 1,177,918.
- **Dense** assigns 511 everywhere and adds `2^24 - 2^20` to secp256k1 MulMod.
- **Tiles** assigns 1,023 to the first eleven M classes and 511 elsewhere,
  with secp256k1 MulMod set to `2^24 - 2^15 - 1`.

For each registration and public capacity vector the verifier must perform
the following checks.

1. Apply the existing record law and derive the full request, including spans,
   bit pieces and sparse checks. Choose the transcript domain from capacities.
   Never key it on live M activity. A ceiling on `log_N` cannot price the
   different spans at equal sizes.
2. Enumerate legal row maxima, derive pad widths and price both block chains
   and the merged column for each candidate. Keep only consistent maxima
   and a terminal column exponent of zero **before** final pruning. Generate
   a separate frontier. Filtering the clear table yielded only 62 feasible
   cases out of 221 (E5, measured). Derive auxiliary limits and rates from
   the full ZK geometry, including small rows where pad storage exceeds the
   logical witness size. Keep the source row exponent limit of 12 (E5).
3. Extend `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::select`.
   Charge the front end, residual, batching, all forests and parity checks,
   transcript permutations, sampler replay and late checks. Check auxiliary
   symbol and closing limits, private opening feasibility, grinding bounds
   and joint placement separately. Compare scaled work to the scaled cap
   before rounding. Use the existing score order on feasible candidates,
   breaking remaining ties lexicographically by witness then pad row chains.
   Reject if none fits. During verification meter actual prime replay from
   the budget remaining after fixed charges, as in
   `crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::new`.
4. Give the ZK execution model its own identity. Bind the terminal rule,
   geometry, work weights, budget and frontier version through S7. Include
   the model and full public request in schedule and continuation cache keys.
   Reject mismatches. The clear model in
   `crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::check_execution_model`
   rejects changed budgets. Keep its frontier and cache entries separate.

#### P4 theorem required for release

For every admitted shape and valid public statement, assume binding and
hiding commitments to the specified Boolean inputs, sound binary reduction
and opening, the book's prime and transcript hypotheses and independent
labelled randomness. Prove the following statements for the actual scheduled
protocol, including adaptively chosen statements and all flat chunks.

- **Completeness and soundness.** Subject to the specified sampler and
  grinding aborts, an honest witness verifies. Except for the certified
  projection, sum-check, batching, GKR, commitment and transcript errors,
  acceptance implies the original integer query and all recorded checks on
  the same committed bits. In particular, for `Delta = T - k q - lift(u_*)`
  establish both congruences modulo `M` and modulo two, the strict bound
  `abs(Delta) < R q < 2^128 < 2M` and exact integer equality. Include the
  one-level case, Boolean range of `k` and all pad terms in the row bound.
- **Hiding.** A simulator given only the public statement and shape must
  reproduce the joint non-interactive view within the allocated error.
  Include the trace and auxiliary roots, prime selection and retries,
  residual endpoints, nonces, shared ticks and openings. The sum of all
  component errors for the proof must be at most `2^-128`.

For a fixed independent prime, write `B = 2^(b+128)` and `h = B mod q`.
The proposed single-pad distance is `h(q-h)/(qB) <= q/(4B)` (report 10,
P4, per the security review, unverified). The looser estimate
`L q/B < L 2^-128` per chunk gives only `N L 2^-128` for `N` chunks
of equal shape by addition. This upper bound exceeds the whole-proof target.
P4 must justify conditioning on the commitment transcript and
compose the actual bound over all pads and chunks. A successful simulator
test alone cannot certify a row.

Adapt the integer-pad and quotient statements from the earlier ZK spec's
BitZ section, the book's *Integer query* and *Parity CRT* arguments,
and MORPS `docs/zk-pads.md` §§5.1–5.2 and 13 (Lemma Z, Theorem Z and
soundness). Use MORPS `docs/zk-lincheck.md` §4.5 for the joint-view
argument. Those sources do not supply an adaptive proof for this combination
of a transcript-selected prime and a binary WHIR opening.

### Alternatives Considered

- Mask polynomials and separate covers for every stage require cover
  variables even when the outer check or an exponent layer has no rounds.
  One-time pads preserve the scheduled messages. One residual zero-check
  per field handles the hidden products.
- A separate tree for pads adds another commitment and opening. E2 and E2b
  favor private trace-codeword inputs. The layout avoids routine sheet
  doubling and keeps challenge-dependent sums in the later auxiliary root.
- Padding a raw sum as an integer can exceed the range of the parity and
  exponent checks. Reducing it modulo the prime still requires a quotient.
  A wider terminal also needs a different hidden-sum check. One column
  keeps the range argument local to a single quotient.
- An exponent ceiling would discard feasible vectors while retaining some
  expensive mixtures. The raised cap and per-vector check preserve the
  record law. Flat private continuations apply the same rule per chunk
  without requiring a recursive verifier.

### Open points

- **Whole-proof hiding.** Obtain a reviewed adaptive bound for the chosen
  pad width, free cells, rejection draws and openings at the largest admitted
  chunk count. If the bound exceeds the allocation, quantify the extra
  randomness and work needed and revise the construction before certification.
- **Reduction and pricing.** Validate the proposed free-cell residual and
  two-block reduction against a direct evaluator and complete P4 review.
  Generate and independently replay the priced frontier, including auxiliary
  closing, shared ticks and the extra product-tree depth. Rerun E5 with full
  ZK costs to determine coverage under the proposed budget.
- **Placement and encoding.** S3 must supply the authenticated bit packing,
  small auxiliary hiding schedules, numeric space limits and exceptional
  sheet expansion rule. S7 must assign the model and transcript identifiers,
  bound the rejection sampler and publish the byte fixtures. Cross-check
  the resulting layouts and challenge traces on the route matrix.
- **Measured costs.** Reconcile the final binary pad and intermediate counts
  with S2, then run the paired benchmarks. Report separate charges for the
  added auxiliary root, the joint opening and the actual verifier work.

## Documentation

Fold the construction and diagram of commitment order into
[BitZ integer arithmetic](../docs/book/src/protocol/bitz.md). Update
[Planners](../docs/book/src/implementation/planners.md) with capacity-based
selection, [Formats and epochs](../docs/book/src/08-formats.md) with the ZK
binding and [Soundness proofs](../docs/book/src/security/proofs.md) with
P4 and its error account. Cross-link the private inputs in
[Commitment](../docs/book/src/02-commitment.md) and the flat chunk rule in
[Continuations and recursion](../docs/book/src/06-continuations.md).

## Execution

Implement the counting replay and constrained planner first. Check the
recorded prime-field equations against clear arithmetic before connecting
the auxiliary commitment. Then implement the merged terminal, exponent
and mirror changes, joint opening and end-to-end fixtures. Keep release
admission closed until the proof, costs and format bindings pass review.

## References

- [Binary Jolt BitZ tables](../docs/book/src/a-bitz-tables.md) and
  [soundness parameters](../docs/book/src/07-soundness.md).
- [Upstream masking recorder](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/recorder.rs#L31-L45)
  for the pad-before-challenge contract (report 05). Binary Jolt retains its
  own codecs and transcript schedule.
- MORPS, *Zero knowledge by pure pads and a compiled verifier system* and
  *Zero-knowledge opening of linear constraints* (report 08).
- Design evidence from 2026-12-22 includes the ZK plan §§2, 4, 8 and 11–12, the
  owner's decisions, reports 01 (stages), 02 (commitments), 09 (engineering)
  and 10 (security), and the earlier ZK spec at `610bf53708`.
- Experiment identifiers refer to E1 (intermediates), E2 and E2b (placement),
  E3 (event order), E4 (downstream scheme), E5 (planner), E6 (affine fold),
  M1-4 (wire census) and M2-0 (clear baseline).
