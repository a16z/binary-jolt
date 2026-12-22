# Spec: Private continuations and a zero-knowledge recursion root

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Codex (draft for Quang Dao)    |
| Created     | 2026-12-22                     |
| Status | proposed |
| PR          | Pending                        |

## Summary

A continuation splits a long execution into chunks that the prover can prove separately.
Today's verifier reads the registers and program counter at each cut and sees the
extent of each RAM snapshot. Build a flat zero-knowledge (ZK) proof first. The verifier
checks each chunk and a private hand-off at each cut. It learns the chunk count and a common size
declaration. Later, a prover can keep the entire tree of ordinary proofs private and publish
only a ZK proof of the last verification step. That proof discloses a bound on the chunk
count and needs a separate soundness certificate.

## Intent

### Goal

Prove one complete execution across private cuts under the same public input and output
contract as a single ZK proof.

The **execution statement** binds the program or its trusted key, the admitted registration
row, the device layout, public inputs and outputs, panic flag and the public halt and
advice policies defined under Part A. A **run profile** fixes the capacities that the prover declares for the whole
run. A **certified continuation profile** tells the verifier which declarations and chunk
limits the planner has checked. A **cut certificate** proves that one chunk resumes
from the state at the end of its predecessor.

### Invariants

| Invariant | Enforcement |
|---|---|
| The verifier checks one ordered execution from entry to an allowed halt. | The directory check rejects inconsistent roles, indices, keys and declarations before decoding bodies. The chunk relation checks the active rows. The verifier accepts only after checking every cut and the terminal output. |
| The successor starts with exactly the state that the predecessor produced. | Both chunk proofs bind their endpoints to the cut. The certificate checks equality of the hidden RAM images and, for the commitment variant, the hidden program counter (PC) and registers. For the hash variant, the verifier compares digests and each chunk proves its own preimage relation. |
| The proof reveals only the statement and the mode's public declaration. | The verifier derives every layout, message schedule and resource bound from public data and challenges. Shape tests compare executions with different witnesses. Proof obligations P7 and P8 cover the distributions. |
| Each pad masks one send and each pad region opens once. | The opening planner consumes a session's pad region when it builds the joint opening. A separate type permits only the two specified uses of a boundary commitment. Replay tests count both uses. |
| Release admission covers the whole run. | The verifier returns a typed admission error for a missing profile, an uncovered dimension or a cap violation. A flat profile never authorizes a recursive proof. |

The existing tests listed under Testing Strategy pin the clear protocol. The ZK tests
below extend those checks to hidden endpoints and new roles.

### Non-Goals

Part A does not hide the number of chunks. Part B does not require ZK at any child.
This spec does not certify recursion, change the guest instruction set, or address
leakage from a prover's timing, memory use or private logs. It states the proof
obligations without claiming that the proposed constructions meet them.

## Evaluation

### Acceptance Criteria

- [ ] **Flat execution.** On the CPU, prove and verify runs with and without a middle
  chunk. Compare output and panic with uninterrupted execution. Cover short and full
  cuts, a saturated record class, a store across a word boundary and a register-pair
  write immediately before a cut. On a program without the nonterminal padding row
  (PAD), reject short nonterminal chunks and accept terminal halt padding. Test both
  panic and success at a full terminal chunk. A halt at entry must take the
  single route. A halt exactly at a proposed cut must end that chunk. Reject an
  empty last chunk and a nonterminal chunk that reaches a halt.
- [ ] **Disclosure.** Hold the execution statement and run declaration fixed.
  Vary the cut positions, record occupancy, RAM extent, advice length and, under
  an unrestricted halt policy, the exit. Compare the deterministic fields by
  role, including indices, capacities, event types, field counts and byte bounds.
  Compare the equality pattern of repeated identities within each run. Exclude
  fresh nonces, commitments, digests derived from them, masked messages, draws,
  paths and seals from byte equality across runs. With the same witness and
  seed, replay the complete bytes. With distinct test seeds, check that fresh
  identities differ.
- [ ] **Length replay.** For each tree, reconstruct the query positions from
  the recorded draws. Sort and deduplicate them. Derive the leaf count and
  missing sibling count independently at each depth and compare the serialized
  lengths with the profile's widths and bound. Cross-check against
  `crates/binary-jolt-verifier/src/whir/merkle.rs::sibling_count`.
  Include repeated positions.
  At fixed draws and queries require identical lengths for either witness.
- [ ] **Authentication.** Reject a missing, duplicated or reordered chunk or certificate,
  a substituted request or seal, unequal boundary state, an invalid padding transition,
  a changed advice identity, a false halt and an altered output. Reject trailing bytes,
  cross-mode proofs and inconsistent declarations. Check that an incomplete prefix
  never yields success. In both modes reject a changed halt policy, a wrong
  exact PC, a prior advice pin, missing required advice and an unknown predicate.
- [ ] **Accounting.** Replay all enabled roles and both cut variants. Check the
  opening and pad counts, the spacing vector and both admission errors below.
  After extending the planner as specified under Certified continuation profiles,
  run `cargo run --locked --release -p binary-jolt-planner --features test-utils --bin grinding_policy -- --continuation-check`.
  Require byte equality for the separate clear and ZK ledgers and projections.
  Alter only the ZK ledger and require failure.
- [ ] **Release gate.** Delete a review record, change its covered schedule or
  horizon, substitute a different proof revision and exceed each security bound
  in separate fixtures. Require the generator to withhold the affected profile
  and the checker to reject a stale release entry. Human reviewers assess the
  proofs. The checker validates the record against the generated profile.
- [ ] **Later root.** Reject the reserved role in version 1. Once the experimental
  role is enabled, verify a direct group and a tree with an intermediate level.
  At fixed outer inputs and bound vary child sizes, count and tree. Compare the
  deterministic root fields and success output and repeat the length replay.
  Reject mixed child types, invalid fan-in, gaps, invalid children, wrong keys,
  a noncanonical length or unused slot, overflow and a changed result. Reject
  release even with a valid flat profile or a P8 review record alone.

Opening, shape, length and certificate checks that depend on S3 remain pending
until independent encoders and verifiers agree on seeded bytes, draws and
rejections. A mock opening cannot satisfy these criteria.

### Testing Strategy

Keep the existing continuation, advice, wire, tamper and recursion suites green. In
particular, retain these checks.

- `crates/binary-jolt-prover/tests/e2e/continuations/emissions.rs::frozen_rv64i_chunk_emissions`
  compares batch and streamed output.
- `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::register_boundaries_bind_nonzero_initial_and_final_values`
  and `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::snapshot_values_replace_genesis_and_terminal_openings`
  check the boundary terms.
- `crates/binary-jolt-verifier/src/admission/descriptor/continuation/profile.rs::certified_block_profile_membership`
  checks joint coverage. The existing root-count tests appear under Root spacing.
- `crates/binary-jolt-recursion/src/recursion_root.rs::root_requires_recursion_opt_in`,
  `crates/binary-jolt-recursion/src/recursion_root.rs::root_requires_continuation_opt_in`
  and `crates/binary-jolt-verifier/src/join/union/tests.rs::root_rejects_each_incomplete_exterior`
  check policy and complete coverage.

Prefix each new test with `// keep: (x) <reason>` using the indicated class.

| Class | New tests |
|---|---|
| (a) Public contract | Flat and root round trips, comparison with uninterrupted execution, public results and capacity overflow at the prover API. |
| (c) Independent invariant | Enumerate short padding columns against the last active row. Compare boundary evaluations with direct word-by-word replay. Compare paired shapes, query lengths and single-segment versus multi-segment GKR obligations. Count pad uses and root ends. Recompute the planner's endpoint bounds independently. |
| (d) Wire compatibility | Freeze seeded chunk, cut and root bytes, the absorbed events through each seal, the first certificate draw, the crossing of a rate block, key and registration digests. Compare batch and streamed proofs. |
| (e) Rejection | Exercise each negative case above. Commit inconsistent endpoints before generating otherwise valid local proofs. Change the PC, a register and a high RAM word separately. For the hash variant, substitute a valid hash of unrelated state. Test stale review records, profile omission, segment mismatches and both policy switches. |

ZK adds proof bytes, key and descriptor fixtures and transcript domains inside epoch 1
(owner decision D4). The formats spec (S7) must list any small edits to existing encodings
and regenerate affected wire fixtures, registration digests and Lean tables together.
Keep unaffected goldens. Start on CPU. Before enabling CUDA, add mock dispatch and
rejection tests (e) and compare fixed-seed CPU and real-device bytes, draws, roots and
seals (d), including resident snapshots and recomputation.

### Performance

Measure flat runs against clear continuations with the same program, cuts, capacities,
hash suite, machine and worker count. Report chunk and certificate bytes separately,
prover and verifier time, peak resident memory and bytes retained while waiting for
the next seal. Vary the RAM exponent and include the smallest admitted boundary table.
Report the additional encoding and opening work of the candidate below separately.

Report 10, decision 6, **estimates 20 to 35 KiB of ZK overhead per chunk** for flat
continuations (per the security review, unverified). This estimate does not price the
specific equality check below. The plan, §2.6, drawing on report 07, **estimates 35 to
60 percent more proving work** from node rows for recursion over flat proving.
Measure elapsed time separately. Neither estimate sets a pass threshold. For Part B measure the full tree, including root
padding, against the same base execution. Report published bytes and verification time
at fixed public capacity separately from total prover work.

## Design

### Architecture

[S7, Identifiers and ownership](zk-formats.md#identifiers-and-ownership) is the
sole registry for proof and key bytes, identifiers, sets, tags and domains.
Use its one ZK execution kind. Derive the role from the admitted descriptor
and check it against the execution and package position. Require distinct
session domains for Single, First, Middle, Last, the last node and the cut
certificate. A cut certificate cannot stand in for an execution proof.

Require [S7, Epoch rule and decoding order](zk-formats.md#epoch-rule-and-decoding-order)
to frame a flat package with a common declaration, indexed chunk and cut
directories and bounded, exactly consumed bodies. Reject missing, overlapping,
out-of-order or extra entries and mismatched registrations before decoding
bodies. [S7, Admission matrix](zk-formats.md#admission-matrix) keeps all Later
cells disabled in version 1, including under experimental policy. Allocation
alone enables no schedule. The designs below describe subsequent enablement.

```text
A   genesis -> First -> cut -> Middle -> cut -> Last -> public output
                 |               |                |
                 +-- certificate +-- certificate -+
                     (each uses the two adjacent seals)

B   ordinary chunks and certificates -> ordinary nodes, if needed
                                      -> private advice of the last node
                                      -> one public ZK proof
```

The owner's decisions in plan §12 set the security target and common ZK interface.
Counts in equations and schedules follow from the construction. Current wire widths
and limits are computed from the cited source.

#### Common ZK interface

Require adaptive non-interactive zero knowledge with hiding error at most
$2^{-128}$ for the published proof. S1 (pending, **Combined hiding statement**,
P6) defines the adaptive game, oracle and proof budgets, permitted retries and
aborts, and composition across invocations. The book's independent permutation
and random-function model applies. The average-case soundness calculation is
separate.

**Stages and openings.** Use [S2, Order of events](zk-pads-and-residual.md#order-of-events)
and [One residual zero-check](zk-pads-and-residual.md#one-residual-zero-check)
for binary-field stage sends only. Each such send uses a fresh additive pad.
Each chunk has one binary residual proof for its product equations. Include its
boundary and BitZ binary sends once. Keep pads and masks in the trace codeword.
[S4, Public weights and hidden products](zk-hidden-shape.md#public-weights-and-hidden-products)
determines the capacity-based weights.

Use [S5, Integer pads](zk-bitz.md#integer-pads),
[The prime-field residual](zk-bitz.md#the-prime-field-residual) and
[From prime-field checks to the exponent circuit](zk-bitz.md#from-prime-field-checks-to-the-exponent-circuit)
for BitZ. Reduce the widened integer pads modulo the prime. The separate prime
residual already scales its endpoint pads. Never add another offset. Authenticate
the reduction through bits. Keep the one-column terminal and import the raised
budget and feasibility test from [S5, Planner and admission](zk-bitz.md#planner-and-admission).

**Dependencies in each chunk.** Use [S7, Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains)
for the preamble and all byte order. Require these dependencies in addition to
[S5, Commitments and draws](zk-bitz.md#commitments-and-draws).

- Complete the genesis advice commitment before binding its identity in any
  chunk. Bind all applicable cuts and the shared identity before the chunk's
  first challenge. Finish the trace commitment, including all pad coordinates
  and commit-time answers, before prime selection.
- When arithmetic is present, finish the prime residual and its batching draw
  before committing the auxiliary input. Finish that commitment before any
  exponent challenge.
- Finish all boundary checks before the binary residual, including in chunks
  without arithmetic.
- After the binary residual, submit the ordered equations from
  [S2, Opening contract](zk-pads-and-residual.md#opening-contract) and all
  applicable sources to S3's single finalizer. Require it to draw joint weights
  once after all targets are bound. Open advice only at genesis. Finish all
  openings and grinding before deriving the seal.

**Hiding requirements.** The R1 rulings adopt the following rules from
report 11 (unverified). They require proofs P6 and P9. S7 assigns the fresh
proof nonce width and encoding, S5 the widened integer pad width and S3
the per-level seed, fold and sample-mask counts.

- **P6, randomness.** Require S7's fresh per-proof nonce before the first
  squeeze of each chunk, certificate and last-node proof. Keep the same
  commitment nonce when replaying a boundary identity. At every grinding
  site the CPU and every accelerator must return the least valid nonce in
  the range of `crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`.
  Reject exhaustion. Test identical winning nonces across backends. Apply
  [S2, One residual zero-check](zk-pads-and-residual.md#one-residual-zero-check)
  and [S5, The prime-field residual](zk-bitz.md#the-prime-field-residual)
  with rejection of zero and one for each cover draw. Include S5's widened pads and sampler failures in P6.
- **P9, private trees.** Require S3 (pending, **Hiding at every level**) to use
  unsalted leaves tagged by proof nonce, role, level and position, the affine
  combiner, its spare seeds beyond the opened positions in each lane and its
  minimum fold width at every private level. Require P9 to cover the joint observations at reused boundaries.
  The secret salt on a PC/register digest has a separate purpose.
- **P6 and P9, schedules.** Require S3 to pad commit-time out-of-domain answers
  with dedicated extra coordinates at each level and hide the overflow and
  terminal coefficients. No private tree may open every leaf. Under S7's
  admission rule, use S4 and S5 padding for small traces, advice and auxiliary
  inputs. Require S3 to extend to the first feasible sampled geometry for
  small boundary and certificate inputs too. Reject if none fits. S3 alone
  assigns offsets and alignment after counting each candidate geometry.

#### Part A. Flat private continuations

Let $N$ be the chunk count, $T=2^{\mathrm{log\_T}}$ the padded cycles per chunk
and $a$ the RAM exponent in words. Number chunks from zero. Cut $i$ separates
chunks $i-1$ and $i$. A flat package contains $N$ chunk proofs and $N-1$ cut
certificates. A single chunk uses [S4, Private halt and advice](zk-hidden-shape.md#private-halt-and-advice),
including the case of a halt at entry with no real instructions. In a multi-chunk
run only the first chunk initializes memory and only the last checks the output.
Every chunk must contain at least one real instruction. The assembler ends the
run in the chunk whose last real successor is the halt, even at a planned cut.
Cancel that cut. The verifier rejects an empty last chunk.

**Public predicates for both modes.** Require [S7, Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains)
to encode the following closed choices in the execution statement. The verifier
derives them from the caller, compares them with the admitted statement and
rejects any unsupported request before body verification.

- The halt policy is either the program's panic-selected halt alone or that
  halt at an exact public PC. Only the exact case carries a guest address.
  Reject a missing, surplus or invalid address. In the exact case Part A
  additionally constrains the terminal private PC bits to that public word.
  Part B checks the same equality on the authenticated completion port inside
  the last node. The caller thereby discloses the required address. Neither
  mode returns a witness-selected PC.
- The first profile requires nonempty private advice under the declared
  capacity. The public predicate carries no prior advice identity. Reject
  a caller-supplied pin, including a prior hiding commitment, in both modes.
  The verifier has no equality proof between that commitment and a fresh one.
  Part A checks genesis and common identity as below. Part B checks the
  ordinary children's common advice binding inside the guest.

Bind both policies in every flat run and in the last node's public input.
Changing either policy changes the statement even if the witness meets both.

**Disclosure contract.** Beyond the execution statement the verifier learns exactly
$N$, `log_T`, $a$ and one uniform run profile. The profile fixes the configuration,
record capacity of each class, advice capacity, schedule choices and allowed horizon.
Indices and roles follow from $N$. Choose these public bounds before proving.
Neither a smaller last chunk nor an unusually busy middle chunk can change them.

| Value | Visible today | Flat ZK rule |
|---|---|---|
| Cut position | Real cycle count `t_c` on nonterminal chunks, plus local declarations | Hide the active prefix and all live counts, including precompile occupancy. Send no short-cut flag. |
| Boundary PC and registers | Both neighbours publish the values. | Keep the PC and register words private. Publish only hiding commitments or a salted digest at each cut. |
| RAM snapshots | Extent, deterministic identity, sample answers and requested columns | Fix every extent to $2^a$ words. Randomize commitments, hide samples and pad the requested columns. Hide the highest touched and highest nonzero address. |
| `final_pc` | The proof header exposes the padded endpoint. The caller can check a halt PC. | Prove the successor and exit conditions privately, including any caller restriction. Return no chosen PC. |
| Advice | The genesis identity includes exact length and commitment. Later chunks repeat the binding. | Expose capacity only. Prove the length bound, canonical unused bytes and initialization privately. Open a fresh hiding commitment only at genesis. Later chunks import the same randomized identity. |

The profile determines the public header and the schedule for each role, including
neutral valid records for inactive slots. Plan the cuts before binding $N$. If the
run exceeds the declared bounds, return a typed capacity error. Do not resize a
single chunk to fit its witness.

Today `crates/binary-jolt-prover/src/continuation/advice.rs::with_untrusted_advice_with_backend`
commits the advice and seeds genesis RAM. The constructor for
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion` derives the opening
domain from the actual length. Use S4's capacity-based advice relation for
the genesis opening, including the private prefix, unused bytes and any
guest-visible length. Bind capacity and the fresh identity throughout the
run. Never hash a clear length into a public identifier.

**Current hand-off.** In
`crates/binary-jolt-prover/src/continuation.rs::ChunkAssembler`, the prover replays a
complete instruction through all its writes, selects the outgoing extent from sparse
RAM, commits it and builds the next statement.
`crates/binary-jolt-verifier/src/continuation.rs::Continuation` carries the
role-specific endpoints.
`crates/binary-jolt-verifier/src/continuation.rs::Continuation::check_shape` checks
register vector lengths and the incoming index.
`crates/binary-jolt-verifier/src/continuation.rs::check_boundaries` checks entry,
text membership, cut length and snapshot dimensions.
`crates/binary-jolt-verifier/src/continuation.rs::check_final_state` checks the
nonterminal endpoint and zero values in `x0` and unused register slots.
`crates/binary-jolt-verifier/src/join/census.rs::DirectoryCensus` compares shared
data and `crates/binary-jolt-verifier/src/join/census.rs::check_boundary` compares
PCs, registers and snapshot identities and checks both RAM bounds.

For each present side, input first,
`crates/binary-jolt-verifier/src/continuation.rs::requests_with` takes the RAM
address point, exchanges 256 column values, absorbs them and then draws the column
point. This width is computed from source (reports 01 and 09).
`crates/binary-jolt-verifier/src/snapshot.rs::SnapshotRequest` evaluates the selected
word and bit, including zero extension for a smaller snapshot.
`crates/binary-jolt-verifier/src/continuation.rs::seal` derives a post-terminal
transcript value, the **seal**, after all grinding.
`crates/binary-jolt-prover/src/continuation/certificate.rs::CertificateInput` pairs
the verified requests and seals for the worker.
`crates/binary-jolt-verifier/src/snapshot.rs::SnapshotContext` binds the key digest,
cut, snapshot, requests and seals, predecessor first.
`crates/binary-jolt-verifier/src/whir/verify/snapshot.rs::verify_snapshot_pair`
batches two requests in **one** clear opening (computed from source, report 02).
A request is provisional until the cut passes.

**Private cut relation.** Replace the public correction in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::with_cut`
with S4's committed Boolean padding column $b_j$, using PAD on nonterminal
suffixes and S4's stall relation on the terminal suffix. For $N>1$ require $b_0=0$ and
$b_j(1-b_{j+1})=0$ before the last row. Define the last-active-row indicator by

$$
e_j=(1-b_j)b_{j+1}\quad (j<T-1),\qquad e_{T-1}=1-b_{T-1}.
$$

Use $e_j$ as the cut selector (`cut_edge`). Constrain the shifted column to
the next row of the same commitment. Do not wrap at the end. Enforce the following rules inside the proof.

- Active rows execute non-halt instructions. The first fetch equals the trusted entry
  or the authenticated incoming PC. For consecutive active rows the next fetch equals
  the current instruction's successor. On the unique row with $e_j=1$, bind the
  successor to a non-halt outgoing text PC for a nonterminal chunk, even at
  full length.
- For a short nonterminal chunk require the program's PAD row, a self-loop with
  no effects, throughout the suffix. Without PAD every nonterminal chunk must
  be full. The nonterminal padded endpoint is PAD's PC for a short cut and the
  outgoing PC otherwise.
- For the terminal chunk bind the last active instruction's successor to the
  hidden `final_pc`. Prove that the row at that PC in the bound program is the
  halt selected by the panic flag, even when the chunk is full. Repeat that halt
  on any suffix, whether or not the program has PAD. This preserves the two
  cases in `crates/binary-jolt-prover/src/continuation.rs::padding_fact`.
  Enforce the caller's halt predicate and public output checks.
- Keep registers and RAM unchanged on the suffix. At the cut include all effects
  of the last instruction, including both words of a straddling store and both
  register writes of a paired operation. No family record crosses the cut.
  Enforce zero in register `x0` and every nonarchitectural register slot.
- In `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RegistersValEvaluation`
  replace the public initial and outgoing evaluations with claims on the private
  register bits. Start with zero registers at genesis. In
  `crates/binary-jolt-verifier/src/stages/memory/value/val_evaluation.rs::RamValEvaluation`
  use genesis image, inputs and advice or the incoming snapshot for the initial
  value. Use the outgoing snapshot or the terminal output check for the final
  value. Preserve the read and total-increment equations from the book.
  The fixed RAM extent removes the variable zero-extension factor.

#### Opening schedule and cut certificate

**Opening budget.** A session is one transcript from its domain-separated start
through its terminal checks. Several claims batched into one WHIR proof count as
one opening. A new session that folds the same commitment counts again. The schedule
that uses a middle chunk's pads in its own proof and both certificates has three
openings of those pads and two of each shared boundary commitment. These uses exceed
the single-opening hypothesis of the ZOOK hiding argument, and unspaced roots can
exceed the duplex limit (report 10, B6, per the security review, unverified).
Counting more query seeds alone does not establish joint hiding.

The verifier needs a link between the **unmasked** values. For example, proving
$y=C+p$ in a chunk and $y=C'+p'$ in a certificate with unrelated pads does not
enforce $C=C'$. The following candidate uses separate commitments to the two sides
of the same logical snapshot. It specifies where to check equality and gives a
baseline to price. It adds an encoding per cut relative to a shared root. The
single-opening restriction applies to pads even if the boundary encoding changes.

| Committed object | Session that first opens it | Further use |
|---|---|---|
| Chunk trace with its own pads and residual masks | That chunk's joint opening | None |
| Genesis advice | First chunk's joint opening | Later chunks bind the identity only |
| Outgoing boundary data $B_i^-$ | Predecessor chunk | Certificate at cut $i$ only |
| Incoming boundary data $B_i^+$ | Successor chunk | Certificate at cut $i$ only |
| Certificate's own small region of pads and masks | Joint opening of certificate $i$ | None |

A boundary object contains a fixed-extent RAM commitment and, in the WHIR variant,
a commitment to the PC and registers. Keep the chunk and certificate pad coordinates
out of these reusable objects. The certificate has its own small proof instance.
Its private input coordinates contain its pads and masks, independent of both traces.
They cannot occupy a slice of an already opened trace codeword.

**Logical tables.** Index coordinates least significant first. For word index
$u$ and bit $b$, the logical bit index is $64u+b$. The first six coordinates
select a bit, the next two select a word within a row and the remaining
coordinates select the row. RAM has $2^a$ words, hence $a+6$ bit coordinates
and $a-2$ row coordinates (computed from
`crates/binary-jolt-verifier/src/snapshot.rs::SnapshotIdentity::geometry_of`
and `crates/binary-jolt-verifier/src/snapshot.rs::SnapshotRequest::ram_value`,
report 02). In the WHIR variant, word zero of the state table holds the PC
and words 1 through 32 hold `x0` through `x31`. Constrain words 33 through 63
to zero. This gives 12 bit coordinates and four row coordinates by the same
rule. Include these logical zeros in equality. Exclude all extra physical
padding, masks, seeds and packing randomness. Constrain physical padding by S3.

**Session requirements for S7.** The following lists define ordered logical
dependencies for [S7, Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains).
S7 assigns all field encodings, delimiters, nonce positions and domain labels.
The **run binding** covers the common execution statement, both public policies,
$N$, the uniform declaration including the horizon, and the genesis advice
identity. It excludes cut values, proofs and seals. The descriptor selects
exactly one variant. The hash variant requires a state digest and forbids a
state table. The WHIR variant requires the state table and forbids the digest.

1. **Boundary commitment sessions.** Compute the state digest first when
   required. For each cut create independent commitments in outgoing then
   incoming order, RAM before state within each side. Before each commitment's
   first draw, bind registration, program key digest, run binding, cut index,
   RAM extent, variant, state digest when required, side, object (RAM or
   state), logical dimensions and that object's root. Finish S3's masked
   samples to form the identity. An identity includes the original commitment
   nonce, parameters, root and masked answers needed for replay. The ordered
   pair of side identities exists only after these sessions finish. Bind
   that pair, extent, variant and any state digest in **both** adjacent chunks
   before either draws a challenge. For a middle chunk bind its incoming
   cut before its outgoing cut. Bind the chunk index and role as well.
2. **Local requests.** Process input before output. For a RAM address point
   $x$, take the row point $x[2:a]$ (upper endpoint excluded). At that
   point send the 256 padded column evaluations in increasing column order
   $64(u\bmod 4)+b$ before drawing the eight column coordinates. The widths
   follow from the logical tables. Compute the RAM value from the symbolic
   unmasked columns at the read's word and bit coordinates. Authenticate the
   columns with S3's packing check in the chunk opening. For WHIR state,
   authenticate the PC bits and register evaluations used by the local
   relation against the same side's state commitment. For the digest, apply
   the hash check below. Include every local pad term in its own chunk's
   equations. No prover-supplied pad indices enter the request.
3. **Verified exports.** Derive the seal after the last chunk check and all
   grinding. Export exactly one RAM request per present side. Its projection
   is the chunk index, side, row point, **last** column coordinate and the
   entire padded column vector in send order. The cut record already identifies
   the corresponding commitment. Use the point projection of
   `crates/binary-jolt-verifier/src/snapshot.rs::SnapshotRequest::bind`.
   The other column coordinates and local PC/register checks remain bound
   by the chunk seal. Derive the requests and seals from verified transcripts.
   Never accept another copy from the prover.
   `crates/binary-jolt-prover/src/continuation/certificate.rs::worker_authorization_digest`
   uses the full point and a local generation counter. Neither its preimage
   nor its digest enters the proof transcript. Adapt that local consistency
   check to the ordered pair. Retain boundary opening state, then release
   the chunk trace and pads.
4. **Cut certificate session.** Bind registration, program key digest, run
   binding, cut index, extent, variant, optional state digest, outgoing then
   incoming identities (RAM before state), predecessor then successor requests,
   predecessor then successor seals and finally the independent certificate
   commitment. Prepare that last identity, including its samples, in a
   separate S3 commitment session before starting the equality transcript.
   Bind all required opening-mask commitments before the corresponding draws.
   The first draw in the certificate equality session is the first bit
   coordinate of the RAM point. Draw the entire RAM point, then the state
   point only for WHIR, in the coordinate order above. Use fresh independent
   binary-field coordinates for each table. No point depends on a sent equality
   evaluation.
5. **Equality messages.** For each table in that same order send the outgoing
   masked evaluation then the incoming masked evaluation. Each consumes one
   fresh binary pad in the certificate's **own codeword**, in send order.
   Thus the hash variant needs two evaluation pads and WHIR needs four,
   computed from the table count. S3 adds its own packing and opening cells.
   The profile permits no omitted evaluations or alternative direct equality
   encoding. For point $z$, logical tables $B^-,B^+$ and sent values $y^-,y^+$,
   submit these equations in order to the certificate finalizer.

   $$
   \widetilde B^-(z)+p^-=y^-,\qquad
   \widetilde B^+(z)+p^+=y^+,\qquad
   p^{-} - p^{+}=y^{-} - y^{+}.
   $$

   The tilde denotes multilinear extension. These equations are linear.
   They add no product residual. Bind all sends and targets before S3 batches
   the equations with the packing checks into one joint opening. Charge the
   polynomial identity error for each table. Neither chunk's pads occur here.
6. **Package verification.** Follow
   `crates/binary-jolt-verifier/src/join/bytes.rs::verify_package`.
   First check $N$ against the horizon, require exactly $N-1$ certificates and
   check the whole directory, including identical ordered cut identifiers
   on both sides, uniform capacities, profile membership and checked sums of byte
   bounds. Then verify chunks in order and check the preceding certificate after
   each successor. Return typed errors for malformed shape, failed chunk, failed
   cut or failed completion. Return success only after exact consumption.

**Two-opening obligation.** For every reusable table, give the two sessions
independent first-level sum-check masks, fresh subsequent masks, independent folds
and distinct transcript domains. Commit each session's mask before its challenge.
Treat a common root and its commit-time samples as one correlated view. Account for
all observed rows, out-of-domain samples, affine-combiner overflow, packing claims
and coincident queries across both sessions. Do not resample a commitment's
identity between openings.

Require S3 to support exactly these two uses of each boundary copy. A
single-opening argument for an unsalted tree does not cover the second view.
P7 and P9 must justify the joint seed budget, including the observations from
both folds, for RAM in either variant and for the WHIR state table. Reject a
third use or a schedule without that evidence.

#### Boundary PC and register choices

Use a canonical sequence of the successor PC followed by architectural registers
in index order. The raw input is 33 little-endian words, or 264 bytes, computed
from the RV64 word width and the register checks in
`crates/binary-jolt-verifier/src/continuation.rs::check_final_state` (report 07).
The proof constrains the unused slots to zero. These bytes are private.

| Choice | Incremental wire bytes beyond RAM | Prover work | Proof owed |
|---|---|---|---|
| Hiding WHIR commitments | For the candidate above, two root digests plus masked samples, packing and the additional opening messages and paths in both chunks and the certificate. A root pair alone costs 64 bytes at the current digest width. | Encode and commit both small tables, evaluate the register and PC claims, fold and authenticate each table locally and at the cut. Account for the minimum private table size. | Extend the two-opening lemma to the small packed tables and the joint equality check. |
| Salted Keccak digest | One 32-byte digest per cut if stored once and referenced by position, plus the increase in padded Keccak proof and opening bytes. The salt stays private. | Each neighbour proves the hash on its own endpoint. Include sponge padding, permutation rounds, links and any capacity increase. The certificate binds the common digest. | Show binding and hiding with a fresh secret salt, correctness of both input links and consistency of the hash model with the transcript. RAM still needs the two-opening lemma. |

Digest sizes are computed from the current root width in
`crates/binary-jolt-verifier/src/snapshot.rs::SnapshotIdentity` (report 02)
and the proposed Keccak-256 output (report 10 B6,
per the security review, unverified). These counts exclude framing. Measure
the full change in proof size for both variants.

**Price the hash first.** It avoids a pair of small private WHIR tables whose
minimum hiding size may dominate the raw state. The prover can use the existing
Keccak permutation proof. Measure the marginal cost even when the guest makes
no Keccak calls. A row without the necessary proof machinery cannot use this
variant until the planner covers that work.

For this variant, sample a fresh secret salt per cut and use the same salt on
the two sides. Price a 256-bit salt first (report 10 B6 proposal,
per the security review, unverified). Require S7 to frame a dedicated domain,
the run binding, cut index, secret salt and canonical state. Use the digest in both
chunk transcripts. The verifier compares the digests before body verification.
Inside each proof, link the actual endpoint bits to the sponge input. Constrain
the encoding, padding, block absorption and chaining between permutations.
Prove the permutations with the Goldwasser–Kalai–Rothblum (GKR) protocol for
Keccak and link the final lanes to the public digest. The reduction in
`crates/binary-jolt-keccak-gkr/src/verify.rs::verify` returns obligations for
inputs and output on every schedule.
`crates/binary-jolt-keccak-gkr/src/verify.rs::VerificationClaim::verify_tail`
also returns a middle-state claim only when the permutation has more than
one segment. Charge the middle sum-check, sends, pads and opening terms only
in that case. Discharge all returned claims against committed bits. Test a
single segment with no middle messages and multiple segments with the middle
claim present. Reject a surplus or missing middle claim and a valid hash of
unrelated state.

#### Root spacing

The duplex absorbs bytes in rate blocks. Count a Merkle root in the block that
contains its **last byte**, including roots inside an instance. The current
certificate assumes at most $r=3$ root ends per 128-byte block and uses
$c_r=3/2$, hence the Merkle coefficient $3/2^{257}$. These values are computed
from `crates/binary-jolt-planner/src/compose.rs::kappa_avg` and the book's
[hash term](../docs/book/src/07-soundness.md). The predicted excess for ZK
is from report 10 B6 (per the security review, unverified).

Require S7 to apply this rule to the actual encoded transcript. Start each
session at offset zero. Count the session identifier and encoded instance,
including framing, alignment and nonce bytes. The ASCII domain preimage
does not enter the duplex. A nonempty squeeze, including a challenge draw,
ends the absorb phase and clears the offset and root history for the next
absorb, as in `crates/binary-jolt-transcript/src/lane.rs::LaneKeccak`.
An empty call, separate absorb call or full rate block does not reset the
phase. Count every occurrence of a root, even if its value repeats.

Use zero-based byte offsets. Let $e$ be the next root's final byte without
fill, $h$ the third most recent root end after prior fill and $R$ the rate.
Immediately before the root absorb exactly $\max(0,h+R-e)$ zero bytes,
or none if $h$ does not exist. Record the resulting end offset. Both sides
derive this transcript-only fill. Accept no prover-supplied padding. Include
the extra blocks in verifier work and phase lengths for every session,
including advice, static, auxiliary, boundary, certificate and join roots.

Freeze this synthetic spacing vector (test inputs and offsets computed from
the rule at the current digest width). Use the byte sequence 0 through 111
as a synthetic session identifier and instance together. Append four adjacent
32-byte roots, each filled with its ordinal from 1 through 4. The first straddles
a block boundary. The first three end at 143, 175 and 207. The fourth would
end at 239. Insert 32 zeros before it, giving end 271. Squeeze one field,
then append the first root again. It ends at 31. Compare the absorbed
bytes, offsets and both field draws (one after each phase) with an
independent S7 encoder.

Replay actual alignment and every sliding rate-width window with
`crates/binary-jolt-verifier/src/test_utils/merkle_roots.rs::PhaseRoots`.
Extend `crates/binary-jolt-prover/tests/e2e/continuations/roots.rs::no_rate_block_ends_more_than_three_merkle_roots`
and `crates/binary-jolt-prover/tests/e2e/advice/scoped/roots.rs::advised_sessions_end_at_most_three_merkle_roots_per_rate_block`.
Reject a violating schedule. Any larger limit requires a new bound and regenerated
certificate before admission.

#### Certified continuation profiles

Extend `crates/binary-jolt-planner/src/grinding_report/family_levels/reader/certificate/continuation.rs::render`
and the profile selection in
`crates/binary-jolt-verifier/src/admission/descriptor/continuation/profile.rs::ContinuationProfile`.
Generate a distinct ZK catalogue and a reproducible ledger. Do not reuse clear
coverage. The first certified ZK continuation profile permits only committed
programs with required advice and Zicclsm, the route in
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::classify_route`.
Keep public-program and unadvised cells closed until S7 specifies their
program digest and role constraints and independent fixtures cover them.
For every candidate the planner must do the following.

- Key the entry by backend and ZK set, program mode, configuration, hash suite,
  trace exponent and boundary variant. Cover the RAM and matching snapshot
  exponent, advice capacity, per-class and aggregate family bounds, BitZ model
  and maximum chunk count. Include the exact schedule for each allowed shape or
  certify an upper bound over every shape in its range.
- Generate schedules for the single case separately, then first, middle, last,
  all private commitments and each cut session. Derive the pad inventory, masks,
  packing checks, queries, grinding, root spacing, proof bounds and verifier
  work from replay. Price both uses of every reusable table. Check the largest
  admitted vector and all schedule changes within the domain.
- At the horizon compute the maximum session completion error, sample errors
  for all boundary objects and genesis advice, seal guesses and total oracle
  work. Include new equality, hash and joint-opening terms. Use the sealed
  maximum only where P7 justifies it. Separately compose hiding errors across
  the whole package. Check smaller counts too unless monotonicity is established.
- Emit only entries meeting both targets. Generate verifier lookup data,
  the certificate cells, machine-readable ledger and corresponding Lean tables.
  Extend `crates/binary-jolt-planner/src/grinding_report/family_levels/reader/certificate/continuation.rs::continuation_file`.
  Today `--continuation-write` and `--continuation-check` cover clear data.
  Make each also generate or compare a distinct ZK ledger and verifier
  projection. Keep the clear inputs and outputs unchanged. Fail comparison
  on a missing file, changed entry, stale digest or unexpected release row.

**Review records.** Follow [S7, Policy and certification](zk-formats.md#policy-and-certification).
Index each release candidate by the digest of its canonical profile inputs,
including the descriptor domain, algorithm and schedule versions, variant,
capacities, horizon, replay inventory, P6 game version and computed bounds.
Exclude review metadata from that digest. Require an approved record for
each applicable proof, including P6, P7 and P9, with the exact profile digest,
proof revision digest, reviewer and decision date. Compare against the
reviewed artifacts and the trusted approval list, never proof-supplied data.
Withhold entries for missing, conflicting, stale or unapproved records.
A recursive candidate requires its own profile, P8 and recursive soundness
review. A matching review record alone never enables a reserved cell.

The current clear flat reference is a horizon of $2^{20}$ chunks and 127.133 bits of
average-case soundness with per-phase error at most $2^{-128}$ after grinding
(computed from the clear planner and [book](../docs/book/src/07-soundness.md),
report 07). Target that level for ZK. No current profile establishes it for ZK.
Use `crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::admit`
as the only admission path. Require one matching profile for the entire declared
horizon and every chunk and cut. Test both failure paths after the role
becomes eligible.

- Use a descriptor that passes basic route and catalogue checks but has no
  continuation coverage. Require `AdmissionError::ContinuationNotCertified`
  from `crates/binary-jolt-verifier/src/admission/descriptor/policy.rs::DescriptorPolicy::admit_row`.
- With an admitted descriptor, select a request outside its continuation
  profile while keeping the descriptor valid. Require
  `BinaryJoltVerifierError::ContinuationUncertified` from
  `crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::check_continuation_edge`
  through `crates/binary-jolt-verifier/src/preprocessing.rs::check_continuation_profile`.
  Test the horizon, each snapshot side and family limits independently.

A capped experimental opt-in supplies no certified level.

#### Inputs to the combined hiding statement

For each supported horizon supply S1's pending P6 account with the versioned
public view, the count of each role, the maximum proof invocations and retries
used under S1's limits, and the following contributions as functions of the
oracle budgets. Report 11 §1.4 suggests how errors can grow across invocations.
Nobody has verified that account. Do not infer a certified horizon from it.

- For Part A include the first and last chunk, every middle chunk and all
  $N-1$ certificates. Supply the statistical terms of the stage, BitZ,
  packing and opening simulators, including rejection or abort events.
  Count genesis advice once. Give a joint term for each boundary copy
  conditioned on both views, plus any state-digest hiding error. Do not
  treat the two uses as independent or count a shared term twice.
- Include nonce collisions, guessing and programming of roots and leaves,
  the full sequence of grinding queries, simulator work and permutation
  errors across all sessions. Include the adversary's prior proofs and oracle
  transcript under S1's adaptive rules. Record any observable failure or
  retry in that view. Supply bounds at every admitted count or justify using
  the horizon as the maximum.
- For Part B charge the single public root with its padded advice, trace,
  commitments, proof lengths and oracle view. Account for any observable
  effects of private child generation. Require P8 to justify which terms can
  be omitted. Never apply the sealed soundness maximum to hiding errors.

Require the versioned combined bound to meet the hiding target before release.
No local budget or restart policy overrides S1.

#### P7. Proof owed for flat private continuations

For every admitted multi-chunk declaration and adaptively chosen true execution statement,
give a simulator with only that statement and the Part A disclosure. It must
simulate the joint view of all chunks, commitments, advice bindings, requests,
seals, certificates, lengths, grinding and oracle responses within the whole-run
hiding target. State the bound as a function of oracle queries and the horizon,
including statistical and oracle simulation terms. A per-chunk bound alone
does not suffice.

Prove knowledge soundness in the book's sealed flat model. Extract one execution
with nonempty active prefixes, legal cuts, matching PC, registers and complete
RAM, consistent advice, correct entry, halt and output. Justify the two-opening
lemma and the equality test, plus the salted digest argument when selected.
Re-establish the sealed calculation for the new sessions. In the book's notation
the clear reference is

$$
(\eta+r e_c)(t_\psi+t_S)+\max_j H_j+(N-1)e_s+e_{\rm adv}
+\delta_{\rm exec}.
$$

Here $\eta$ is the phase error, $t_\psi,t_S$ count adversary queries, $H_j$ is
the completion error of session $j$, $e_s,e_{\rm adv}$ are snapshot and advice
sample errors, $e_c$ bounds either and $\delta_{\rm exec}$ covers hash work and
seal guesses. Derive the replacement for each affected term, including the
number of independent commitments at a cut. Do not assign the clear single
snapshot charge to two encodings without justification.

#### Part B. ZK at the last recursion step

Build this mode later. The prover makes ordinary non-ZK chunk proofs and snapshot
certificates. A **node** is a guest program that verifies a group of chunks or
proofs of smaller groups. A **receipt** states the covered half-open interval
and its endpoints, called **ports**, under a common execution context.
Intermediate nodes use ordinary proofs. The last node takes the child proofs
and their statements as private advice. Only this node uses the full single-proof
ZK prover. A small tree can end with a node that verifies chunks directly.

**Outer contract.** Require [S7, Epoch rule and decoding order](zk-formats.md#epoch-rule-and-decoding-order)
and [Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains)
to serialize the following types canonically. S7 assigns the tags, field
order, length encodings and bytes. The verifier reconstructs the public
values from trusted inputs. Reject any different or trailing value.

- **Public input.** Bind the last-node role, admitted root profile, base and
  ordinary node key digests and their registration digests, execution statement
  including Part A's public predicates, public bound $B$ and the profile's
  fixed root advice capacity. The base statement binds the guest layout,
  input, output and panic. Bind the last-node program through its own trusted
  verification key and registration in the outer verifier. The guest need
  not contain its own key. Do not accept a key selected by the witness.
- **Public output.** Require the single success value
  `crates/binary-jolt-verifier/src/join/union/output.rs::NODE_SUCCESS` in S7's
  fixed result encoding, with no phase, length, receipt or other payload.
  The node itself must complete without panic. The verified base program
  may have panicked as declared. The verifier checks both input and output
  in that same proof and returns only success or a typed failure.
- **Disclosure.** Only $B$ conveys partition information. Derive the root
  profile from the public inputs. Publish no hash of a private receipt,
  child proof, advice identity or actual tree.

**Private frame.** For the first experimental root require $2\le N\le B$
and bound $B$ by the minimum of the application's cap, the child admission
horizon, the root profile limit and the current recursive prover limit
given below. Set the children's declared horizon to $B$. Reject a single
chunk on this route. Use a fixed-capacity private envelope with these logical
fields. Apply the ordinary child codec to the active list only. The private
context and list lengths exclude the wrapper's zero fill.

| Field | Relation checked by the guest |
|---|---|
| Actual count and context | The count is $N$. A length-delimited canonical child context contains the private genesis dimensions and advised execution binding. Reconstruct it under the public keys, child registration, statement and horizon. Require byte equality. |
| Active child list | One length-delimited ordinary node advice list. Its checked count determines the active prefix. Every active item has the same discriminant, either `Base` or `Recursive`. No unknown or mixed list is valid. |
| Child item | Use the ordinary directory length and separately bounded request and verifier-advice lengths. Include the base descriptor exactly in the first base item. A base request authenticates one chunk and includes its incoming certificate exactly when its index is positive. A recursive item contains one ordinary node frame with its key, statement, proof and authenticated output receipt. |
| Unused capacity | Each length counts only its encoded payload under the selected codec. Enforce canonical internal alignment and consume each bounded slice exactly. Omit inactive directory entries. Fill every unused byte of the fixed envelope with zero. Reject overflow, overlapping slices, nonzero fill and an extra framed item even if empty. |

Use the ordinary list checks in
`crates/binary-jolt-keccak/rv-census/aggregator.rs::read_children` and
`crates/binary-jolt-keccak/rv-census/aggregator.rs::verify_framed` on the
active payload with its **private** length. Keep that length out of the
public frame. Authenticate the base key and ordinary node key against the
public pins. Admit every supplied descriptor against its pin. Check the
recursive frame's group or upper kind against its authenticated receipt as
in `crates/binary-jolt-keccak/rv-census/recursion_union.rs::Child`.

**Allowed groupings.** Compute the following limits from
`crates/binary-jolt-verifier/src/join/union.rs::NodeChildren::new`,
`crates/binary-jolt-verifier/src/join/union.rs::MAX_CHUNK_CHILDREN` and
`crates/binary-jolt-verifier/src/join/union.rs::MAX_NODE_CHILDREN` (current
node geometry, report 02). A base group contains 1 through 12 consecutive
chunks. A direct last-node group must contain exactly $N$ chunks, hence at
least two. A recursive join has 2 through 4 ordinary node children. Each
child covers a nonempty interval. Their ordered concatenation covers the
parent interval. Require these rules throughout the tree, subject to the
fixed resource bounds. The actual child count is the number of frames,
which can differ from $N$ for a join.

**Guest checks.** Require the private count to match the child context
and every child statement to match that context. Preserve the ordinary
children's halt policy in their internal context. Enforce any additional
exact-PC predicate on the authenticated result in the last node.
Verify each actual proof before using its
receipt. In a group, verify each internal certificate and the incoming certificate
if the group starts after genesis. In a join, require equal contexts, nonempty
adjacent intervals and identical interior ports, including the predecessor
request and seal. The right group already checked the incoming certificate.
These are the checks in
`crates/binary-jolt-verifier/src/join/group.rs::verify_components` and
`crates/binary-jolt-verifier/src/join/group.rs::append`. Require complete
coverage, the program entry and a permitted completion as in
`crates/binary-jolt-verifier/src/join/group.rs::check_root_receipt`. Only then
emit success. This keeps the original receipt relation private even when the
outer statement omits its fields.

**Public fields to remove.** Report 10 flags the following disclosures (P8,
per the security review, unverified). The cited encoders and return types show
where the current implementation exposes each value.

| Current path | Replacement at the last node |
|---|---|
| `crates/binary-jolt-recursion/src/recursion_root.rs::RootVerification` takes raw chunk context and request. `crates/binary-jolt-recursion/src/recursion_root.rs::with_group_context_on` builds the group. `crates/binary-jolt-verifier/src/join/group/context.rs::canonical_base` includes genesis trace and RAM exponents, actual count and horizon. | Replace the raw inputs with the outer contract. Keep actual dimensions and count in private advice. Check them against the pinned child policy and use them to reconstruct the internal context. Derive public bounds from $B$ and the registered profile. |
| `crates/binary-jolt-verifier/src/join/group/receipt.rs::IntervalReceipt` contains context, kind, `start` and `end`. `crates/binary-jolt-verifier/src/join/union/output.rs::encode_output` emits the receipt and its length. At the root, `end` is the exact count. | Check the interval $[0,N)$ privately. Replace the entire receipt frame with the fixed success output. Require coverage through the actual count, even when it is below the bound. |
| `crates/binary-jolt-verifier/src/join/group/receipt.rs::Port` includes `Completion { final_pc }`. `crates/binary-jolt-recursion/src/recursion_root.rs::finish` returns the PC, interval and count. | Check the authenticated completion port and Part A's halt policy inside the guest. Expose only successful verification. Hide the node's own exit through the single-proof ZK relation. |
| `crates/binary-jolt-verifier/src/join/group/context.rs::canonical_context` frames `crates/binary-jolt-verifier/src/advice/execution.rs::CheckedAdvisedExecution`. The encoded `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceIdentity` includes the commitment and the exact byte length from `crates/binary-jolt-verifier/src/advice/mod.rs::metadata`. | Keep the entire base advice identity private. Check its region, nonempty length, commitment and common binding inside the guest. Reject prior advice pins at the outer interface. |

A second length concerns the **node's** advice.
`crates/binary-jolt-recursion/src/tree.rs::node_input` writes the serialized byte
count into `crates/binary-jolt-verifier/src/join/union/input.rs::NodePublicInput`.
Replace it with the public capacity. Keep any actual frame lengths inside private
advice. Provide a separate public result. Keep
`crates/binary-jolt-recursion/src/lib.rs::ProgramProof`,
`crates/binary-jolt-recursion/src/lib.rs::ProofEvent` and
`crates/binary-jolt-recursion/src/node.rs::NodeProof` private. They can contain
child bytes, cuts, intervals, context or expanded row counts.

**Pad the root itself.** Child count and proof sizes affect parsing, memory,
hashing and verifier work. Today
`crates/binary-jolt-recursion/src/node.rs::check_trace` sizes the trace and RAM
from execution, and `crates/binary-jolt-recursion/src/node/gpu.rs::prepare`
counts actual records. For each public bound and policy, generate one root
profile covering every allowed last-node input, including different fan-ins
and child types. Use the same public root program, key, proof kind and schedule
for these alternatives.

- Bound the number of child slots and the bytes of each proof, statement,
  receipt, certificate and auxiliary witness. Check lengths and offsets with
  checked arithmetic. Require a nonempty active prefix, exact parsing of its
  contents and canonical zero fill in the remaining bytes and unused slots.
  Never count unused slots toward coverage.
- Fix the total advice region and public length, RAM exponent, padded trace
  length, per-class record capacities, Keccak partitions, integer schedules
  and public input and output frame sizes. Fill unused cycles and records by
  the single-proof ZK rules. Hide the actual branch, live counts and lengths.
  Apply these choices before commitment on every backend.
- Reject overflow without publishing a larger profile selected from private
  work. For fixed public inputs the proof size distribution and verification
  work may depend on public transcript draws only. The prover still computes
  every child proof.

**Admission and cost.** The recursive prover accepts 2 through 256 chunks
(computed from `crates/binary-jolt-recursion/src/block_stream.rs::CHUNK_CAP`
and `crates/binary-jolt-recursion/src/tree/plan.rs::check_chunks`, report 02).
This is a prover limit, separate from the flat horizon.
`crates/binary-jolt-recursion/src/recursion_root.rs::verify_root_with_replay`
requires an explicit experimental recursion policy.
`crates/binary-jolt-keccak/rv-census/aggregator.rs::admit_chunk_child`
refuses the release continuation policy even for a certified flat row. The caller
must also select capped experimental continuations. This path requires a
committed base key and advice. It has no public-program or unadvised route.

The book's [recursive bound](../docs/book/src/07-soundness.md) assumes knowledge
soundness of the instantiated recursive Fiat–Shamir protocol. Its loss factor
is $2N-1$ (computed from the bound on tree nodes, report 02). Apply the worst
case at $B$. Account separately for the proving overhead estimated in Performance.
To authorize release, justify the instantiation, verify that the pinned node
program implements the receipt and admission checks, and certify the child,
intermediate and ZK root schedules together. Include all allowed tree shapes,
the loss, oracle costs, padded resource limits and P8. Require a dedicated
recursive admission entry that reaches the release target before changing either
policy gate. Certifying a single execution of the node program alone is insufficient.

#### P8. Proof owed for the last node

For every adaptively chosen true outer statement and bound, give a simulator
for the entire public root view using only that statement, the trusted public
parameters and $B$, with hiding error at most $2^{-128}$ (D16). Cover varying
child proofs, private contexts, actual counts, shapes and advice lengths under
the same public bounds. Use S1's P6 game and budgets. Include the serialized
output and oracle view. No step
may require a simulator for a published non-ZK child. Separately show that
acceptance implies a complete execution under the stated recursive knowledge
assumption and its loss, with no unauthenticated receipt or inactive slot used
as evidence.

### Alternatives Considered

Flat proofs let the verifier check a long execution without taking on the
recursive Fiat–Shamir assumption. Their bytes and verification work grow with
the number of chunks. A last-node proof bounds the public work by one padded
proof. It also hides the exact count, at the cost of proving the verifier and
certifying recursion. Hiding every internal node would add work even though
only the last proof leaves the prover.

| Investment | Use if the last node becomes the release mode |
|---|---|
| Shared | Single-proof ZK, private advice and exit checks, capacity-based placement, padded Keccak and BitZ, hiding WHIR, transcript accounting and admission tooling remain necessary. |
| Part A only | Private cut selectors for nonterminal chunks, hiding snapshot and register links, two-opening analysis, certificate pad regions, flat ZK package format, P7 and its profile tables can be retired if flat ZK is retired. Ordinary chunk and certificate verification remains in the guest. |
| Part B only | Private child framing, the last-node guest and key, fixed public result, padded root profiles, recursive soundness certificate and P8 serve the recursive route. Flat verification needs none of them. |

### Open points

- **Reserved formats.** S7 must freeze the package framing, predicate and
  result encodings, session domains, nonce placement, ordered cut bindings
  and root wrapper, including private length fields and discriminants.
  Require independent byte and first-draw vectors for each flat variant
  before enabling it. Check both root branches before enabling the root.
  The current single-snapshot reservation cannot represent a two-copy cut.
- **S3 opening and sizing.** Require independent encoder and verifier vectors
  for the dedicated certificate codeword, both uses of each boundary copy,
  hidden packing targets, checked offsets and the smallest sampled geometry.
  P7 and P9 must justify the joint observations and unsalted leaf bound.
  A future shared encoding would require a separate schedule and proof.
- **Joint cost.** Measure both PC/register variants on the same rows, including
  both RAM encodings, Keccak segment choices and the certificate's own
  commitment. Select the variant and secret **state-digest** salt length
  only after the hiding and binding calculations and paired measurements.
  Set performance thresholds from those runs.
- **Release domain.** S1 must fix the adaptive budgets, retries and aborts.
  Generate the ZK ledger with the versioned P6 bound, equality errors and
  every extra commitment session. Review the result at each candidate
  horizon to determine the covered rows and work limits. Public-program
  and unadvised cells need their own digest, role rules and fixtures.
- **Recursive release.** Generate the private frame limits and padded root
  profile by measuring the largest admitted child envelopes on the actual
  guest. Freeze the supported bounds and S7 fixtures together. Keep the
  root experimental until a separate review of the recursive soundness
  argument, P8 and a passing recursive certificate authorizes release.

## Documentation

Fold Part A into [Continuations and recursion](../docs/book/src/06-continuations.md)
with the disclosure table, cut relation and session diagram. Update
[Formats and epochs](../docs/book/src/08-formats.md),
[Soundness parameters](../docs/book/src/07-soundness.md) and
[Soundness proofs](../docs/book/src/security/proofs.md) with the actual format,
scope, bounds and reviewed P7. Record the boundary choice in
[Design rationale](../docs/book/src/decisions.md). Keep Part B in
[Recursion and signature aggregation](../docs/book/src/future/recursion.md)
until it ships. Then document its public statement, padding, policy and P8
in the same protocol and security chapters.

## Execution

1. Derive the public shape and pad schedule for each role and the certificate.
   Implement the private cut and endpoint relations. Check them against clear
   replay before integrating the hiding openings.
2. Prototype the boundary encodings, starting with the salted PC/register digest.
   Integrate the certificate worker, ordered seals, whole-directory checks and
   transcript replay under experimental admission. Record costs and complete P7.
3. Generate and review the ZK profiles. Enable release only for covered rows.
   Keep the later root's statement and role separate in the format allocation.
4. Later, build the private last-node guest over ordinary children. Test the
   padded route under both experimental switches. Review P8 separately.

## References

- The book's [continuation relations](../docs/book/src/06-continuations.md),
  [commitment and packing checks](../docs/book/src/02-commitment.md) and
  [transcript](../docs/book/src/01-transcript.md) define the clear protocol.
- The pinned upstream [pad indices and layout](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/pads.rs#L19-L36)
  illustrate how to assign slots from a public schedule.
- [ZOOK](https://eprint.iacr.org/2026/391) is the reference for the single-opening
  hiding argument. P7 requires a separate result for reused boundary data.
- Design inputs are the ZK plan §§2, 4, 8 and 11–12 and the owner's decisions of
  2026-12-22. Report 01 covers the stages, 02 the commitment and recursion
  interfaces, 07 the two continuation modes, 09 the engineering review and 10
  the unverified security review. Report 11 is an unverified hiding-error
  account. The R1 rulings specify the changes required for P6 and P9. The M1-4 wire
  census covers single-proof sizing. M2-0 records compatibility fixtures for
  clear proofs, including continuation roles.
