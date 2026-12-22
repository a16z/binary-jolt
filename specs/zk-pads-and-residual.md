# Spec: One-time pads and a residual zero-check for Binary Jolt

| Field | Value |
|---|---|
| Author(s) | Codex (draft for review) |
| Created | 2026-12-22 |
| Status | proposed |
| PR | |

## Summary

Binary Jolt's sum-check messages and evaluation claims reveal functions of the execution.
In zero-knowledge (ZK) mode the prover adds a fresh, precommitted one-time pad to each
binary field element that it sends in the stages. Both parties derive challenges from
the padded messages. The verifier records the checks that it would perform on the
clear values, batches the linear checks and verifies the remaining products in one
sum-check, the **residual zero-check**. The ZK WHIR commitment opening authenticates
the resulting linear equations. The CPU and CUDA sum-check kernels still compute
clear messages.

## Intent

### Goal

Hide every stage send over `F = GF(2^128)` while enforcing the same stage equations
as the clear verifier at the challenges drawn from the ZK transcript.

A **send** is an element that the prover actually puts on the stage wire. A **pad**
is an independent uniform field element reserved for one send. A **domain** gives the
stage verifier operations on either field values or symbolic expressions. A **row**
is an equation that the symbolic domain records in place of a comparison.

This spec (S2) contributes to adaptive non-interactive ZK with total hiding error at
most `2^-128` (owner decision D16). This is a requirement on the composed proof.
The stage argument alone does not establish it.

### Invariants

| Property | Enforcement |
|---|---|
| Public shape fixes the order and number of sends, rows and product pairs, and every pad index before the first challenge. | A checked layout counts the same operations as the verifier. The event cursor rejects exhaustion, reordering, duplication and leftovers with typed errors. |
| Each send consumes its own pad. Reusing a claim reuses its expression. | Disjoint ranges in the layout and the send census test below. The commitment binds the entire region before any draw. |
| The verifier and prover absorb the same transmitted elements in the same order. | One encoded vector per event, checked by the prefix and shared-tick fixtures and the transcript test below. |
| The recorded equations express every clear check, including deferred evaluations. | Both domains run the same generic verifier. The domain exposes no conversion from a private handle to a field element or Boolean. The equivalence test resolves every row. |
| Each intermediate has one definition that uses only earlier operands. Only public scalars enter opening weights. | The row builder checks operand indices and provenance. It rejects forward references and unsupported operations. |
| Successful verification discharges every row and opening obligation. | The ZK entry point accepts only the result of the checked opening finalizer. It rejects a wrong mode, malformed encoding or pending obligation with a typed error. |

### Non-Goals

- Hidden shape (S4) defines public capacities, neutral inactive records and hidden
  selectors. S2 consumes that shape. It does not hide a count that the header reveals.
- ZK WHIR (S3) defines the private encoding, bridge from packed bits, joint opening
  and its hiding proof. Private levels retain the affine combiner (D15).
- BitZ (S5) handles messages over the runtime prime field `F_q` and replaces raw
  integer partial sums. It keeps a one-column terminal and raises the planner budget
  under a separate execution model (D17). Its exponent circuit over `F` uses S2.
- The continuation spec (S6) defines flat private hand-offs between chunks (D12).
  Each chunk uses fresh pad material. Recursion comes later, with ZK at the last
  step over non-ZK children.
- Formats (S7) assigns identifiers, transcript domains and admission rules. New
  proof kinds and parameter sets are additive in epoch 1 (D4).

## Evaluation

### Acceptance Criteria

Each checkbox names a test or command. The letter gives the test-policy keep class
for each new test in that item.

- [ ] **(a) End to end.** Prove and verify a single-chunk public RV64I program
  without advice on CPU under an experimental ZK row. Verify with the real joint
  opening and no access to pads. Repeat for each route before enabling it.
- [ ] **(c) Layout.** Compare the counting pass, the actual sends and the recorded
  rows for distinct executions of the same public shape, including empty and full
  record slots and zero carries. Match ordered event IDs, ranges, the structure of
  defining rows and pair counts. Coefficients and targets may differ. Reconcile
  field widths with serialized bytes. Check that each decoded send contains
  its own pad with coefficient one before batching.
- [ ] **(d) Transcript.** Inject distinct nonzero offsets in the mixed BitZ and
  Keccak fixture. Match every write, absorb, nonce, challenge and final transcript
  state across prover and verifier. Compare clear folds at those same draws.
  Exercise a prefix exit, aliases, scheduled zeros and a shared tick. Require the
  same comparison against device receipts before enabling CUDA.
- [ ] **(c) Equivalence.** In tests only, resolve the expressions with known pads.
  Compare every running claim, terminal equality, opening request and verdict with
  clear evaluation on the decoded messages and the same challenge sequence.
  Include false equations, unequal member windows, zero-round members and a zero
  extension factor. Compare the unbatched rows before testing random batching.
- [ ] **(c) Residual.** On small systems enumerate the Boolean cube and compare the
  weighted row sum with the cube sum of the covered integrand before masking.
  Include a row whose products
  satisfy only their sum, a chain of products and unused slots. Check the mask sum,
  endpoint equations and final linear functional against direct evaluation.
  Exercise rejection sampling with both excluded values.
- [ ] **(e) Rejection.** Mutate each class of send, an intermediate, the mask sum,
  a residual coefficient, each endpoint and the opening target in valid fixtures.
  Reject each mutation. Also reject truncated or extra events, stale pad indices,
  cyclic definitions, invalid grinds, incomplete openings and either mode mismatch.
- [ ] **(c) Simulation.** Run the P1 simulator with just the public inputs and a
  simulated opening. Check acceptance and all transcript relations. This checks
  the construction of the simulator. It cannot establish the hiding bound.
- [ ] **(d) Compatibility.** Run the clear golden suite and compare proof, key,
  descriptor, registration and first-challenge digests against the M2-0 baseline.
  Account for every intentional change in S7.
- [ ] **(a) Build boundaries.** Check normal, build and dev edges with
  `cargo metadata --locked --format-version 1`. Build the downstream driver and
  the isolated verifier for host and guest. Fail CI on a reverse dependency or
  a prover dependency in the verifier build.

### Testing Strategy

Keep the verifier, wire and tamper suites green. Preserve the clear tests
`crates/binary-jolt-prover/src/stages/hosted/tests.rs::stream_interleaves_prefix_exit_and_rounds`
and `crates/binary-jolt-prover/src/bitz/exponent/batch/tests.rs::shared_ticks_match_the_cpu_prover`.
Run the clear wire fixtures with
`cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden`.
The helper `crates/binary-jolt-prover/tests/proof_golden/fixtures.rs::golden`
checks the existing path. M2-0 measured a separate baseline on the sync branch.
Its digest coverage extends beyond this helper.

ZK changes proof bytes. Add separate fixtures for ZK proofs and their admitted
descriptors and keys. S2 requires no specific edit to a clear encoding. D4 permits
small proof, key or descriptor changes that simplify integration or the code.
For each such change, regenerate affected fixtures and record the digest and
generated-table differences in S7. Keep tests that import ZK crates downstream.
Prefix each new test with `// keep: (x) <reason>` using the class above.

### Performance

Measure the full prover and verifier on matched clear and ZK workloads. Use the
public RV64I, committed production and full routes at `log_T = 22`. The plan §5
sets provisional whole-proof targets of at most 10% more bytes, 10% more proving
time and 20% more verification time. These are budget estimates, not measurements.
Alternate release runs on the same idle host with identical inputs and capacities.
Measure cold and warm layout caches separately. Report median ratios, peak memory,
recording time, weight construction time and bytes by section. Use unchanged
paired runs of `binary-jolt-bench-prod` to set the clear-path noise tolerance.

The plan §2.2 and D14 estimate **8–9 rounds, about 0.6 KiB and about 35 private
cells** for the residual, per the security review, unverified. Count pairs after
lowering before using that estimate. The exact cost formula below takes precedence
for allocation. Report pad and mask cells as a fraction of the main trace and
flag every change in the number of sheets.

## Design

### Architecture

The admission row selects the proof mode. The existing crates expose the same
operations to both modes. No existing crate depends on a ZK crate.

```text
admitted shape -> counting pass -> pad layout -> trace commitment
                                                     |
clear stage kernels -> scheduled sends + pads -> wire and transcript
           ^                                         |
           +------------ challenges -----------------+
                                                     |
                              generic verifier on symbolic values
                                                     |
                         padded intermediates -> completed rows
                                                     |
                     affine batch + one residual zero-check
                                                     |
                     linear equations -> joint ZK WHIR opening
```

| Crate | Responsibility |
|---|---|
| `binary-jolt-zk-common` | Define the layout over plain shape inputs, event indices, row types, checked linear equations, transcript labels and the seed with independent labelled streams. Depend on arithmetic, transcript and the upstream field and masking interfaces. |
| `binary-jolt-zk-verifier` | Run the counting and recording domains through the existing verifier, cache layouts by public shape, verify the residual, construct opening weights and finalize with the ZK WHIR scheme. Depend on common and the existing verifier. |
| `binary-jolt-zk-prover` | Provide a local driver for that scheme, sample the private cells, pad scheduled sends, evaluate intermediates, prove the residual and call the commitment and opening code. Depend on both ZK libraries, the existing prover and `binary-jolt-pcs`. Enable upstream `masking-prover` only here. |

Apply the verifier lints to both verifier-side crates. Keep them free of
dependencies on the prover, `binary-jolt-pcs` and CUDA.

#### Public layout and private coordinates

Before the first challenge, replay the verifier once in a counting domain. Use the
admitted configuration, program mode, trace and RAM dimensions, record and advice
capacities, and the resulting schedules. Include the encoding and shape version in
the cache key. Traverse public structure even when a coefficient later evaluates
to zero. Never size from live counts, witness values, sampled challenges or a
length supplied by the prover. Use checked arithmetic and reject shapes that
exceed admission limits before allocating.

Reserve consecutive ranges in this order, measured in elements of `F`.

```text
region size = pads + intermediate pads + residual cells + alignment
```

The first range follows stage send order, including any split endpoint reads.
The second follows the dependency order below. The third holds the residual
mask coefficients, the two cover scalars and the product-table pad. S3 specifies
the trailing alignment. No event may address that padding. The prover samples
all pads and masks from fresh, independently labelled randomness and binds them
as private input coordinates of the trace codeword before any challenge, including
the BitZ prime draw. All pads are fixed at this point. The prover computes
the corresponding intermediate products only after their input challenges
and operands exist (E1, computed from source).

Keep these extra coordinates very small relative to the main trace (D10).
They share its commitment and queries. Do not allocate a spare packed bit column,
a separate pad root or a second sheet by default. Only an explicitly admitted
rare edge case in S3 may double a one-sheet trace.

#### Send inventory

Count the transmitted representation after compression. Report 01 and the M1-4
wire census identify the following groups.

| Stage group | Elements that consume pads |
|---|---|
| Spartan and routers | Outer coefficients and lane or family outputs, slot rounds, native prefix exit and shares, slot folds, new cycle inputs, cycle rounds and outputs |
| Memory and records | Read, image, value and bytecode rounds, inputs and terminals, read and write addresses, hosted record and port reads, address links, coverage and straddle values |
| Reductions and advice | Cycle reductions, column claims, column-opening reduction rounds and outputs, advice evaluation, rounds and columns, and snapshot columns when sent |
| Keccak | Output lanes and flags, product coefficients, standalone rounds, initial scalar, layer terminals, slices, split and link values |
| BitZ over F | Exponent rounds, children, leaves and splits, plus each joint BitZ and Keccak round once |

Include coefficients of a cofactor when the codec factors out a public equality
polynomial. Include scheduled zeros. Exclude reconstructed coefficients, aliases,
locally derived values, challenges, grinding nonces, commitments (including their
field samples), headers, alignment bytes and WHIR opening messages. S3 hides
private opening data. A prime-field residue and a raw exponent partial are outside
this census even when their byte width equals that of an element of `F`.

M1-4 counted the following **clear stage sends**. In each row the counts follow
the listed trace exponents in order. The full route uses committed advice and
all families. The smaller committed route uses RV64IM with Keccak, Zbc and Xgf128
without advice. Capacity means records per present type. Scaled projections set
both capacity and the clear live count to one record per 64 cycles.

| Route | Capacity | `log_T` | Sends over F | Evidence (M1-4) |
|---|---|---|---|---|
| Public RV64I, no advice | No records | 1, 12 | 381, 579 | Measured |
| Committed | 1 | 3, 12 | 2,577, 2,634 | Measured |
| Full | 1 | 4, 12 | 3,317, 3,250 | Measured |
| Public RV64I, no advice | No records | 22, 26 | 759, 831 | Computed from source |
| Committed | 1 | 22, 26 | 2,861, 2,954 | Computed from source |
| Full | 1 | 22, 26 | 3,523, 3,635 | Computed from source |
| Committed | Scaled | 22, 26 | 3,577, 3,958 | Computed from source |
| Full | Scaled | 22, 26 | 4,381, 4,760 | Computed from source |

These counts exclude the new endpoint fields, intermediate sends and residual.
The largest M1-4 projection already exceeds the smaller candidate region of
4,096 cells. The plan §11 estimates an 8,192-cell region for large rows.
Neither figure is an admission rule.

#### Order of events

Identify each event by stage, member, occurrence, field, encoding, width and
action. Number lanes within a vector in wire order. The action distinguishes a
send, an absorb without a send and a skipped alias.

1. Filter aliases first. A skipped alias uses the original handle and consumes
   neither bytes nor pads. For an absorb alone the schedule must name a value
   that the verifier can derive from public inputs, prior wire elements and
   challenges. Never absorb a hidden clear value. If it needs a new disclosure,
   schedule a padded send and count it.
2. Form the clear scheduled vector `m`. For a compressed Boolean round omit the
   linear term and fill trailing zeros to the admitted width. For a joint round
   combine the members before encoding. Keep the clear polynomial and claims
   for arithmetic.
3. Apply the offset once, after filtering and encoding. For lane `i` form
   `s_i = m_i + p_i`. Use this single transformed vector for both the write
   and transcript absorption. Preserve the codec's order and framing. Never
   draw from one representation and serialize another.
4. After binding the vector, perform the scheduled grind and draw. The verifier
   binds the received vector and checks the nonce before drawing. The prover
   folds the clear polynomial at that challenge. The verifier uses the symbolic
   values `s_i + p_i` in the same arithmetic. Addition undoes the pad in
   characteristic two.

The ordinary round path starts at
`crates/binary-jolt-prover/src/recorder.rs::StreamRecorder::absorb_round_with_encoding`
and `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`.
Two paths require particular care.

- **Slot prefix.** After the last prefix draw, evaluate the native polynomial,
  then send and absorb the padded native exit, the memory share when present and
  the scheduled increments in order. Compute the exiting members' residual as
  the joint claim minus the native exit. Resume the tail with the native claim.
  Both the callback and the direct append in
  `crates/binary-jolt-prover/src/stages/hosted.rs::HostedRecorder::absorb_round_with_encoding`
  must use the transformed fields. The reader is
  `crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix`.
  The later cycle inputs that alias slot folds do not send or bind them again.
- **Shared tick.** A tick groups BitZ exponent and Keccak rounds on the same
  draws. Transform the joint compressed coefficients before the inner recorder
  binds them in
  `crates/binary-jolt-prover/src/bitz/exponent/wire.rs::TickRecorder::absorb_round_with_encoding`.
  Its later field write is too late to change the draw. Both members fold their
  clear polynomials at the joint challenge.

E3 measured agreement on all 959 binary-field and 11 prime-field challenge
values in a CPU proof with 101 nonzero test offsets across the slot batch and
first shared tick. The test verifier knew the offsets. E3 tested event order
on CPU only.

#### One verifier and three domains

Use the upstream [ClaimDomain interface][domain] from `jolt-transcript` and
the [recording implementation][rows] from `jolt-zk`. Separate the read of a
wire element from construction of a domain value. Keep points, challenges,
public coefficients, shape checks and malformed-input errors concrete.

- The clear domain evaluates the current field operations and compares values.
- The counting domain walks the same operations with symbolic indices. It
  allocates from expression structure alone.
- The recording domain represents a private read by the affine expression
  `s_i + p_i`. An affine expression has the form `b + Σ_j a_j p_j`, with
  public coefficients and constant. Addition and public scaling preserve this
  form. Use the upstream affine operand rule on both sides of a product.

Write each check once over this interface. For example, if the running sum is
`v` and a compressed round sends `c_0,c_2,…,c_d`, reconstruct
`c_1 = v + Σ_{j≥2} c_j` and evaluate at the draw in the domain. For a
round with the equality factor removed, recover the constant of the cofactor
as `v + τ Σ_{j≥1} c_j` for equality coordinate `τ`. Carry the cofactor's
evaluation as the next claim, including when `τ = 0`. Preserve the stage's
terminal convention for the public equality factor. See
`crates/binary-jolt-transcript/src/schedule/execute.rs::RoundMessage::check_claim`
and the upstream [round evaluator][round].

| Operation | Recorded check |
|---|---|
| Compare affine values | Subtract the right side and emit an affine row `b + ⟨a,p⟩ = 0`. |
| Check one product | Emit `L · R = O`, where all three expressions are affine. |
| Check a sum of products | Keep the pairs and the affine remainder in [ProductSum][sum]. For `b + Σ_j L_j R_j = t`, emit one [product row][product] with target `O = t − b`. |

The host checks its weighted sum of members against the running claim. Do not
assert that each member separately equals that claim. Preserve the public
coefficients of every member. Use [BatchPrelude][batch] with zero extension.
For each member start with native claim `m` and public scale `f = 1`.
An idle round contributes `f m (1 − X)` and updates `f ← f (1 − r)`
at draw `r`. An active round contributes `f s(X)` for the member's polynomial
`s` and updates `m ← s(r)`. Use the prelude's output scale for the final
`f m`. Never divide out the scale. A power-of-two multiplier `2^gap` would
erase any member with a positive gap in characteristic two.

An implementation must preserve the following correspondence at each event.
Substituting the committed pads into a handle gives the clear value at that
event. Substituting them into a row gives the clear comparison, subject to the
earlier defining rows. A deferred table read adds a matching opening equation.
Use one control flow for all domains, with branches only on public data.
Reject any unsupported private operation with a typed error. Compare with
the clear semantics of the same relation, including any split reads, at the
ZK draws. Rehashing decoded messages as a clear proof would change those draws.

#### Intermediate products

A product needs an **intermediate** when a later operation needs its value in
affine form, for example as a factor of another product. Keep the last pair of
each term pending through addition and public scaling until the actual equality.
If a sum must become affine first, materialize each pending pair in order.
Use source traversal order within each stage and member. Do not merge products
across terms or members. Reuse explicit aliases only.

For each materialized pair allocate a fresh intermediate pad during counting.
During stage verification record the operands and a reference to the future
slot. After all stage sends, the prover evaluates these instructions in
dependency order. It sends one block of `u_j = L_j R_j + p_j` in allocation
order, before any row batching or opening draw. Bind that block and check its
exact length. Resolve each slot as `u_j + p_j` and emit its defining product
row. Operands may refer only to public values, earlier stage handles or earlier
slots. No stage draw depends on the block. Buffer the instructions until the
block arrives because the upstream recording domain consumes a slot on
`product`.

For example, in `x y z + a b = t`, send only the padded value of `h = x y`.
Record `x y = h` and `h z + a b = t`. A chain of `d` hidden digits with a
public weight needs `max(d − 2, 0)` intermediate sends at a terminal equality.

Two cases fix the traversal and the endpoint encoding.

- In `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::MemberPlan::evaluate_compact`,
  visit every structurally present carry edge, even when the incoming hidden
  value is zero. Simplify only the public initial state and absent edges.
- In `crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with`,
  a hidden digit would enter a mirror's opening weights. At the ZK bytecode
  exit send the direct digits, required mirror reads in digit order, then the
  padding read, all separately padded. Restore each read's public constant
  when converting between the read and its stored linear part. Authenticate
  each read with public weights in the later reduction. Process the record
  prefixes before the port members.

For the Xbigint check, write `D_j` for a direct digit, `M_j` for its mirror
and `G` for the padding read. With mirror coefficients `β_j`, form the sum
`J = dead · G + Σ_j β_j D_j M_j` over the digits with mirrors. The host
includes `w ∏_j D_j + e_B (constant + J)`. Here `e_B` is the record equality
weight and `constant` is the mirror certificate's public constant. This is
the split form of
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_terminal`
and `crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual`.
Use S4's capacity-based membership weight `w` and inactive-slot weight `dead`.
If S4 requires a hidden selector, count it as a factor, never a public weight.

E1 computed the following example from source, assuming public capacity weights
and no product reuse. The comparisons use the same host equalities.

| Check | Extra endpoint sends | Intermediates with sums | Intermediates with one pair per row |
|---|---:|---:|---:|
| Spartan outer lane | 0 | 0 | 0 |
| Protected KeccakF port and address link | 0 | 13 | 25 |
| Xbigint record with 8 digits | 8 | 6 | 14 |
| Total | 8 | 19 | 39 |

Thus E1 computes **27 added sends versus 47** including the split reads. These
checks use different example geometries. Their sum is not a whole-proof count.

#### Affine batch

After the intermediate block, draw one independent challenge `ρ`. Number the
affine rows in emission order starting at zero. For rows `b_i + ⟨a_i,p⟩ = 0`,
append the following equation to the list for the opening.

```text
⟨Σ_i ρ^i a_i, p⟩ = −Σ_i ρ^i b_i
```

An empty sum is zero. The verifier computes both the weights and the target.
The prover sends no field for this batch. The challenge is separate from the
member scales in the stage batches.

#### One residual zero-check

The residual must test **row sums**. Testing each pair against the row target
would change the relation. This draft specializes the public row weights of
MORPS §5 to the following layout. Its equivalence is part of P1.

Number the `R` product rows from zero in emission order. After `ρ`, draw a
fresh point `τ` of length `ceil(log2(max(1,R)))` over `F`. This consumes no
draws for zero or one row. For row `i` let `w_i = eq(τ,i)`,
the product of `τ_j` for set bits and `1 − τ_j` for unset bits. A single row
has weight one. List all pairs consecutively, first by row, then in their
original order. For each pair allocate one position in four tables.

| Table | Entry for pair `j` of row `i` |
|---|---|
| `W` | The public weight `w_i` for every pair of this row |
| `A`, `B` | The affine factors `L_ij`, `R_ij` |
| `C` | The affine product target `O_i` for the first pair, zero for all others |

For `n` pairs set `k = ceil(log2(max(4,n)))` and zero-fill all tables to
`2^k`, including the empty case. Use least-significant-bit first throughout.
The minimum supplies distinct cover coordinates (report 10,
per the security review, unverified). Use the same letters for the
multilinear extensions.
The claimed Boolean sum of `W (A B − C)` is zero. On the cube it is exactly
`Σ_i w_i (Σ_j L_ij R_ij − O_i)`. In particular there is no independent weight
on the pair index within a row.

Use the following hiding form (D14, per the security review, unverified).
A **cover** adds a random polynomial that vanishes on the Boolean cube.
With fresh cells `ξ_A, ξ_B, π_C`, set

```text
A'(X) = A(X) + ξ_A (X_1² − X_1)
B'(X) = B(X) + ξ_B (X_2² − X_2)
G(X)  = W(X) (A'(X) B'(X) − C(X)).
```

Number the bound variables from 1 in draw order. Use the uniform individual
degree bound `d = 4` for this layout. The public weight contributes one
degree, the covered factor two and the remaining factor one. Use the mask
polynomial below for the residual only (ZOOK Lemma 6.2). Place the
independent cells `σ_{i,e}` in increasing
`i`, then `e` order, followed by `ξ_A, ξ_B, π_C`.

```text
P_0(X) = 1
P_e(X) = Σ_{j=1}^k X_j^e                         for e > 0
U(X)   = Σ_{e=0}^{d−1} P_e(X) Σ_{i=0}^k σ_{i,e} ∏_{j=i+1}^k X_j
```

1. The prover sends and binds `μ = Σ_{x in {0,1}^k} U(x)`. Defer this linear
   equation on the mask cells to the opening. Draw a fresh challenge `ε` only
   after binding `μ`.
2. Run one sum-check on `U + ε G` with initial claim `μ`. At each variable the
   prover sums over the remaining Boolean suffix and sends the compressed
   degree-`d` polynomial. The verifier restores the linear coefficient from
   the running claim, binds the sent coefficients, checks any scheduled grind,
   draws `α_j` and evaluates the polynomial there. These messages already
   contain the polynomial mask. They do not start another stage pad allocation.
3. For **both** `α_1` and `α_2`, draw uniformly outside `{0,1}` by repeated
   transcript draws until admissible. Both sides consume every rejected draw.
   Each cover multiplier must be nonzero (per the security review, unverified).
   Draw the remaining coordinates over `F`.
4. Bind the endpoint fields `a = A'(α)`, `b = B'(α)`, `c = C(α) + π_C`, in that
   order. Let `v` be the last running claim and `q = ε W(α)`. In addition to
   the mask sum, require the opening to prove

```text
A(α) + ξ_A (α_1² − α_1) = a
B(α) + ξ_B (α_2² − α_2) = b
C(α) + π_C                = c
U(α) + q π_C              = v − q (a b − c).
```

Only the public values `a,b` are multiplied at the endpoint. The verifier
computes `W(α)` directly. It must never request the separate clear values of
`U(α)`, `C(α)` or a factor.

For this uniform-width encoding, the mask formula and M1-4 field width give
`d(k + 1) + 3` private cells and `16(1 + dk + 3)` wire bytes before grinding.
At the plan's estimated 8–9 rounds, the counts computed from those sources
are 39–43 cells and 576–640 bytes. This exceeds D14's estimate of 35 cells
(per the security review, unverified).

#### Opening contract

Give S3 one general linear functional on the private pad coordinates at a point
fixed after all stages. Form it as follows.

1. For each hidden table evaluation with public weight `w` and padded send
   `s_i`, require `⟨w,T⟩ + p_i = s_i` for committed table `T`. Move public
   offsets to the right. Use the corresponding affine expression for a
   derived claim. Preserve the commitment, domain and coefficient layout of
   every term through the bridge.
2. Include the affine batch, the mask sum and all endpoint equations. Compute
   their coefficients from the public transcript, using multilinear weights at
   `α` on the pair positions. Collect constants on the right.
3. Once the targets are bound, use the joint opening's fresh batching weights
   on **both** sides of every equation. Sum the pad terms by coordinate into
   one vector `λ`. The joint equation has the form
   `⟨λ,p⟩ + Σ_T ⟨w_T,T⟩ = t`, with public `t`. Here `p` includes all residual
   cells. Reject a term outside its admitted range or an unconsumed equation.

The verifier must be able to specify arbitrary coefficients for the small
region. A single tensor evaluation of the region does not suffice. Prove the
joint equation in one hiding opening. Do not disclose its separate summands.

#### Proof obligation P1

P1 must establish zero knowledge and soundness of the padded stages and the
residual under the stated hiding and binding interface to S3. It must supply
the following results for the composed non-interactive argument.

- **Faithfulness.** For every admitted shape and transcript, evaluating the rows
  at the committed pads and satisfying their definitions must give exactly the
  clear verifier's checks and deferred claims on the decoded messages. Cover
  every codec, alias, window, prefix exit, shared draw and split endpoint. Prove
  that the count and evaluation orders agree and that intermediate dependencies
  are acyclic. Discharge the analogue of MORPS §13.3 Assumption C.
- **Hiding.** Give a simulator from the public statement and shape. Account
  jointly for the sequence of padded sends, the polynomial mask, both covers,
  the padded product target, rejected draws and all public opening targets.
  State the assumptions on independent streams and on the opening simulator.
  Supply the hiding contribution for the overall adaptive bound.
- **Soundness.** Relate any accepting transcript to a single committed assignment
  and a clear stage execution. Account for the affine batch, row weighting,
  flattening of pair sums, masked sum-check, restricted challenge sets and joint
  opening batch. Include empty systems and the possibility of zero weights.
  Supply the errors for composition with WHIR and Fiat–Shamir with grinding.

Adapt MORPS `docs/zk-pads.md` §13, Jolt's ZK front end and ZOOK Lemma 6.2 for
the mask. The generic verifier and differential tests support this obligation.
They do not discharge it.

### Alternatives Considered

- **Mask every stage polynomial and cover its factors.** Covers change the
  factors that the kernels fold. A zero-round member has no challenge coordinate
  for a cover, and the digit and mirror check spans a later authentication step.
  Pads work with the existing compressed, factored and joint rounds. The cost
  is a generic verifier and a separate proof of its recorded equations.
- **One pair per row.** This needs additional sends when several products share
  a target, as in E1. Keeping each sum intact lets the verifier apply one public
  weight to the whole equality.
- **A second sum-check as in MORPS.** MORPS pads the system rounds and reduces
  the endpoint claims over columns in another sum-check. The plan estimates
  about 1 KiB for this option (report 10, per the security review, unverified).
  The general linear functional in S3 lets the verifier compute the endpoint
  weights directly and use one sum-check with covers.
- **Commit the pads separately.** E2 computed the expected costs from the
  planner for an unsalted 4,096-cell table with auxiliary set 10 at
  `log_T = 22`. It costs 27,671 bytes to open alone or 56,573 extra bytes
  to join in the tested schedules. E2b estimates that
  the extra private coordinates can instead share the trace tree. Its prices
  cover only the first degree change. Doubling every one-sheet trace would
  defeat the small-region requirement.

### Open points

- **Exact sizes.** M1-4 counts current sends. Run the recording traversal on
  the S4 capacity schedules and S5 endpoint definitions to publish base sends,
  intermediate sends, affine rows, product rows, pairs and residual widths for
  each admitted route. Reconcile these counts with the serialized ZK fixtures.
- **Private geometry.** S3 must specify alignment, the maximum relative size of
  the region and the rare cases that permit doubling. Settle these with the
  encoder layout and a planner sweep through all opening levels, including
  small traces.
- **Transcript and error budget.** Complete P1 and review it against the
  actual mask polynomial and pair layout. The combined hiding and soundness
  accounts must determine the grinding schedule and any limits on resampling.
  S7 must pin domain tags, framing and challenge order in transcript vectors.
- **Cost limits.** Measure unchanged paired runs for the clear tolerance and
  compare the first integrated ZK routes against the plan's targets. Report
  the costs of the recording pass and opening weights separately before
  setting release limits.

## Documentation

Move the stage design and its rationale into the book's
[Zero knowledge](../docs/book/src/future/zero-knowledge.md) chapter when the
feature lands. Replace the per-stage cover design with the event diagram,
decoded-row correspondence and residual equations. Update
[Transcript](../docs/book/src/01-transcript.md) and
[Layout and stage order](../docs/book/src/05-layout.md) with the auxiliary block
and draw order. Describe the general linear claim in
[Commitment](../docs/book/src/02-commitment.md), the mode in
[Formats and epochs](../docs/book/src/08-formats.md) and the reviewed P1 argument
in [Soundness proofs](../docs/book/src/security/proofs.md).

## Execution

1. **Expose the generic verifier (M2-1 and M2-7).** Separate decoding from
   arithmetic in the stream channel. Start with the outer batch, slots and a
   memory batch with a hosted member. Extend the same interface to all remaining
   stage checks, including links, ports and both circuit verifiers. Keep the
   clear entry point working after each step.
2. **Unify sends (M2-2 and M2-3).** Parameterize stage drivers over
   `SumcheckRecorder<F128>` through
   `crates/binary-jolt-prover/src/prover/backend.rs::ProvingBackend`. Extend
   `crates/binary-jolt-prover/src/recorder.rs::ClaimLayout` to the common
   event contract. Give direct writers, Keccak and BitZ the same sink.
   Preserve Binary Jolt's scheduled widths. Accept a seed by value in the ZK
   prover. The clear path consumes no randomness.
3. **Separate driver from scheme (M2-8 and M2-9).** Split the prover driver
   from the scheme identity in
   `crates/binary-jolt-prover/src/commitment/mod.rs::BitsCommitmentProver`.
   A downstream prover can implement the driver for a local type with an
   associated verifier scheme. E4 exercised this split. Add the crates to
   workspace CI, including feature, dependency and isolated guest checks.
4. **Extend the opening and encoder (M2-4 and M2-5).** Pair
   `crates/binary-jolt-verifier/src/commitment.rs::OpeningRequest` with a
   checked list of linear equations. The clear adapter supplies an empty list.
   Distinguish logical coordinates, extra inputs per lane, transform span,
   domain offset and code size. Preserve the existing zero-extra case.
5. **Integrate on CPU.** First compare resolved rows with the clear verifier
   in a test-only finalizer. Then verify the residual and discharge the list
   through S3. Keep the public ZK entry closed until that finalization works.
6. **Integrate on CUDA.** Keep the stage kernels' clear arithmetic. If the
   device advances the transcript, provide pads before its absorb or return
   the draw to the host. Check the transmitted vector against the receipt and
   the clear reduction at the same challenge. Host replay after a device draw
   cannot correct an earlier clear absorb.

## References

- [Jolt claim domains][domain], [recorded rows][rows], [product sums][sum],
  [product row representation][product] and [batch padding][batch] at the
  revision in `Cargo.lock`.
- MORPS, [Zero knowledge by pure pads and a compiled verifier system](https://github.com/idealgroup/MORPS/blob/d0f48a960adf61e711a66d33efcdcd5e13c3c57b/docs/zk-pads.md),
  §§5 and 13, and [the linear opening](https://github.com/idealgroup/MORPS/blob/d0f48a960adf61e711a66d33efcdcd5e13c3c57b/docs/zk-lincheck.md),
  §4.
- Chiesa, Fenzi and Weissenberg, [Zero-Knowledge IOPPs for Constrained Interleaved Codes](https://eprint.iacr.org/2026/391)
  (ZOOK), Lemma 6.2 and Construction 12.3.
- Design and evidence labels refer to the Binary Jolt ZK plan §§2, 4, 5, 9,
  11 and 12 and the owner decisions of 2026-12-22. Reports 01 and 02 cover
  the stage and commitment interfaces, 05 the Jolt front end, 08 MORPS,
  09 engineering and 10 the security review. E1 traces intermediates, E2
  and E2b price placement, E3 measures event order, E4 tests the driver,
  E5 checks BitZ schedules and E6 prices folding. M1-4 is the wire census
  and M2-0 the clear compatibility baseline.

[domain]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-transcript/src/claim_domain.rs#L9-L94
[rows]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/lowering.rs#L318-L426
[sum]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/lowering.rs#L465-L539
[product]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/residual.rs#L209-L224
[batch]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-sumcheck/src/batch.rs#L41-L76
[round]: https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-poly/src/compressed_univariate.rs#L103-L120
