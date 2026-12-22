# Spec: Private continuations and a zero-knowledge recursion root

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Codex (draft for Quang Dao)    |
| Created     | 2026-12-22                     |
| Status | proposed |
| PR          |                                |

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
row, the device layout, public inputs and outputs, panic flag and any caller-specified halt
condition. A **run profile** fixes the capacities that the prover declares for the whole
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
below extend those checks to hidden endpoints and new proof kinds.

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
  panic and success at a full terminal chunk.
- [ ] **Disclosure.** For witnesses with the same statement and declaration, vary the
  cuts, occupied record slots, RAM extent, advice length and allowed exit. Compare
  decoded public inputs, capacities, event kinds, field counts and byte bounds by role.
  Check that only public data and transcript randomness determine variable path lengths.
  Replaying a test seed reproduces the bytes. Fresh seeds change the hiding commitments.
- [ ] **Authentication.** Reject a missing, duplicated or reordered chunk or certificate,
  a substituted request or seal, unequal boundary state, an invalid padding transition,
  a changed advice identity, a false halt and an altered output. Reject trailing bytes,
  cross-mode proofs and inconsistent declarations. Check that an incomplete prefix
  never yields success.
- [ ] **Accounting.** Replay every admitted role and certificate schedule. Check the
  opening counts, root spacing and bounds below. Regenerate the profiles and run
  `cargo run --locked --release -p binary-jolt-planner --features test-utils --bin grinding_policy -- --continuation-check`.
  Require a matching ledger and negative admission tests just outside each bound.
- [ ] **Release gate.** Check that each enabled ZK profile has reviewed P7 evidence,
  a passing soundness calculation and a whole-run hiding bound at the declared horizon.
  Withhold each prerequisite in turn in a generator fixture and require no release entry.
- [ ] **Later root.** Under experimental admission, verify a root over ordinary children
  and a root with an intermediate level. Vary child sizes, count and tree under the same
  bound. Compare the public interfaces and root shapes. Reject invalid children,
  incomplete coverage, wrong keys, overflow and noncanonical padding. Require release
  rejection until the recursive certificate and P8 are approved.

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
| (c) Independent invariant | Enumerate short padding columns against the last active row. Compare boundary evaluations with direct word-by-word replay. Compare paired shapes, count pad uses and root ends, and recompute the planner's endpoint bounds independently. |
| (d) Wire compatibility | Freeze seeded chunk, cut and root bytes, the absorbed events through each seal, the first certificate draw, key and registration digests. Compare batch and streamed proofs. |
| (e) Rejection | Exercise each negative case above. Commit inconsistent endpoints before generating otherwise valid local proofs. Change the PC, a register and a high RAM word separately. For the hash variant, substitute a valid hash of unrelated state. Test profile omission and both policy switches. |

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
60 percent more prover time** for recursion over flat proving. Neither estimate is a
measurement or a pass threshold. For Part B measure the full tree, including root
padding, against the same base execution. Report published bytes and verification time
at fixed public capacity separately from total prover work.

## Design

### Architecture

The prover builds a private witness. The ZK verifier admits the public declaration,
reconstructs the checks and accepts only a complete execution. Keep separate proof
kinds, parameter sets and transcript domains for flat chunks, certificates and the
later root wherever their relations differ. Bind the kind, backend, set, program mode,
role and registration together. Reject a mismatch before reading a proof body.
S7 assigns the encodings. No child verifier needs to parse a ZK chunk for Part B.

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

Use adaptive non-interactive zero knowledge with hiding error at most $2^{-128}$
for the published proof in the book's independent permutation and random-function
model. Include the adversary's oracle view and grinding from a fresh random start.
Keep this target separate from the average-case soundness level.

The prover commits independent uniform one-time pads and masks as private input
coordinates of the trace codeword before the first stage challenge. For each stage
field element $v$, it sends and absorbs $y=v+p$ before drawing the next challenge.
The prover computes on $v$. The verifier represents $v$ by $y-p$ and batches
affine checks. A residual is the difference between the two sides of a required
equation. The prover gives one zero-check proof for the product residuals of
the stage system (S2). The verifier checks that proof and includes its final
claims in the opening. Send each challenge-dependent intermediate product with a fresh pad.
Reserve their positions from the public schedule. A reused claim refers to its
original slot. A new send requires a new pad.

The hiding WHIR opening (S3) proves the resulting linear constraints jointly across
the relevant commitments. Keep the affine combiner on private levels and hide its
extra coefficients and sample answers. Never select a private level that queries
every leaf. Derive placement and inactive records from capacities (S4). For BitZ,
the integer proof, use the one-column terminal and the separate ZK planner budget
of at least 136,682 work units (D17, computed from source and the planner sweep in
E5). Check the whole vector of capacities. Do not assume every vector fits.

#### Part A. Flat private continuations

Let $N$ be the chunk count, $T=2^{\mathrm{log\_T}}$ the padded cycles per chunk
and $a$ the RAM exponent in words. Number chunks from zero. Cut $i$ separates
chunks $i-1$ and $i$. A flat package contains $N$ chunk proofs and $N-1$ cut
certificates. A single chunk uses the single-proof route. Otherwise only the first
chunk initializes memory and only the last checks the output.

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
domain from the actual length. Derive it from capacity instead. On a required-advice
row prove that the private length is positive and at most the capacity and that
the unused suffix is zero. Replace the clear metadata in the header, commitment
session and common execution digest. Never hash a clear length or an unblinded
low-entropy value into a public identifier. If a caller pins advice, check the
caller's hiding binding. Do not silently drop a required equality.

**Current hand-off.** In
`crates/binary-jolt-prover/src/continuation.rs::ChunkAssembler`, the prover replays a
complete instruction through all its writes, selects the outgoing extent from sparse
RAM, commits it and builds the next statement.
`crates/binary-jolt-verifier/src/continuation.rs::Continuation` carries the
role-specific endpoints. The checks in
`crates/binary-jolt-verifier/src/continuation.rs::check_boundaries` and
`crates/binary-jolt-verifier/src/continuation.rs::check_final_state` cover entry,
text membership, cut length, padding and register shape.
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
with a committed Boolean column $b_j$ (`is_pad`), set on the padding suffix.
Require $b_0=0$ and
$b_j(1-b_{j+1})=0$ before the last row. Define the last-active-row indicator by

$$
e_j=(1-b_j)b_{j+1}\quad (j<T-1),\qquad e_{T-1}=1-b_{T-1}.
$$

Use $e_j$ as the cut selector (`cut_edge`). Constrain the shifted column to
the next row of the same commitment. Do not wrap
at the end. Enforce the following rules inside the proof.

- Active rows execute real instructions. The first fetch equals the trusted entry
  or the committed incoming PC. For consecutive active rows the next fetch equals
  the current instruction's successor. On the unique row with $e_j=1$, bind the
  successor to the outgoing text PC for a nonterminal chunk. Do this even at full
  length. Never allow an interior halt to continue as text.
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

1. **Fix the cut.** At assembly, commit independently to the outgoing and incoming
   copies of the same logical bits before either adjacent proof draws its boundary
   challenges. Include all words, including zero words above the live extent. Bind
   both identities in order and the PC/register digest if present. Domain-separate
   by protocol, registration and program binding, run declaration, cut, side and
   object type. Bind each chunk's role, index, applicable cuts and shared advice
   identity before its first stage draw. Use fresh coins for each run.
   Separate randomness by object, side, session and purpose, except for the
   common secret input to the two hash checks described below.
2. **Prove each side locally.** For every request retain the address-derived row
   point. Send padded columns in the current order before drawing the column point.
   Derive the RAM evaluation from the symbolic unmasked columns. Use the ZK
   bit-packing check to connect those bits to the WHIR field encoding. In the same
   joint opening as the chunk trace, prove each required linear equation
   $\langle w,B_i^s\rangle+p=y$ for side $s$, or its batched equivalent.
   Here $w$ selects the claimed logical evaluation, $p$ is the pad of that send
   and $y$ is the absorbed field. Include the PC and register evaluations for
   the WHIR variant. Bind all local claims before batching. No clear evaluation
   or pad index chosen by the prover enters the directory.
3. **Seal the chunks.** After the terminal checks, derive each seal as in the
   clear protocol. Squeeze two fields for a 32-byte seal (computed from
   `crates/binary-jolt-verifier/src/continuation.rs::seal`, report 07).
   Export the ordered identities, request points and masked
   messages from verified transcripts. Release the chunk trace and its pads.
   Keep each side's boundary opening state until the cut passes. Never accept
   a second, prover-supplied copy of a verified request.
4. **Check equality.** Start a fresh certificate transcript. Bind the common
   execution and key digest, cut index, extent, both boundary identities, both
   verified requests and both seals, predecessor first within each pair. Commit
   the certificate's fresh region before its first challenge. For each table
   draw a fresh multilinear evaluation point $z$ over its logical bit coordinates.
   Prove
   $\widetilde B_i^-(z)-\widetilde B_i^+(z)=0$
   by a joint hidden linear opening against both commitments. The tilde denotes
   the multilinear extension of the logical table in the book's bit order.
   Apply each table's packing check. Compare data coordinates only, excluding
   encoding randomness. If the prover sends individual evaluations, mask them
   with distinct certificate pads and enforce their unmasked difference in the
   same proof. Do not reveal the common value. Charge the polynomial identity
   error for every comparison. Bind all claims before combining tables.
5. **Finish the package.** Follow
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

As a candidate for pricing, report 10 B6 suggests doubling the first-level
observation budget before adding a spare seed, folding at least two variables
there and using 32-byte leaf salts (estimated design parameters,
per the security review, unverified). The planner must use the proved joint bound, including any
additional seeds and sample masks. The proposal sets no general leaf salt policy.
The two-opening lemma must cover RAM with either PC/register choice.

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
per the security review, unverified). Frame the domain tag, common execution
binding, cut index, salt and canonical state in that order. Exclude the cut
digest itself from the common binding. Use the digest in both
chunk transcripts. The verifier compares the digests before body verification.
Inside each proof, link the actual endpoint bits to the sponge input. Constrain
the encoding, padding, block absorption and chaining between permutations.
Prove the permutations with the Goldwasser–Kalai–Rothblum (GKR) protocol for
Keccak and link the final lanes to the public digest. The reduction in
`crates/binary-jolt-keccak-gkr/src/verify.rs::verify` returns obligations for
inputs, intermediate states and output. Discharge them against the committed
bits under the padded stage checks. A digest of an independently supplied copy
does not establish the endpoint relation.

#### Root spacing

The duplex absorbs bytes in rate blocks. Count a Merkle root in the block that
contains its **last byte**, including roots inside an instance. The current
certificate assumes at most $r=3$ root ends per 128-byte block and uses
$c_r=3/2$, hence the Merkle coefficient $3/2^{257}$. These values are computed
from `crates/binary-jolt-planner/src/compose.rs::kappa_avg` and the book's
[hash term](../docs/book/src/07-soundness.md). The predicted excess for ZK
is from report 10 B6 (per the security review, unverified).

Make the spacing deterministic. Within each absorb phase, track root end offsets
including domain and instance bytes. Before appending another root, insert
canonical zero fill until its last byte is at least one rate width after the
third preceding root end, if present. Derive the fill from the public event
layout on both sides. Never let the prover choose it or add a challenge to
obtain alignment. Reset offsets at a new phase. Include the extra blocks in
the planner's hash work and maximum phase length. Check all commitment, chunk,
certificate, join and root sessions, including advice, auxiliary and static roots.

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
coverage. Start with the committed, advised continuation route with Zicclsm in
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::classify_route`.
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
  Regenerate with `grinding_policy --continuation-write` and compare with
  `--continuation-check`. Require clean regeneration on unchanged input.

The current flat reference is a horizon of $2^{20}$ chunks and 127.133 bits of
average-case soundness with per-phase error at most $2^{-128}$ after grinding
(computed from the clear planner and [book](../docs/book/src/07-soundness.md),
report 07). Target that level for ZK. No current profile establishes it for ZK.
Use `crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::admit`
as the only admission path. Require one matching profile for the entire declared
horizon and every chunk and cut. Reject an uncovered release request with
`ContinuationUncertified` or the applicable typed dimension error. A capped
experimental opt-in supplies no certified level.

#### P7. Proof owed for flat private continuations

For every admitted declaration and adaptively chosen true execution statement,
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

**Outer contract.** The application pins the base program key, the verifier
program keys and admitted descriptors. It supplies the execution statement and a
public chunk bound $B$. The root profile follows from these public inputs.
The verifier checks the root proof against the pinned last-node key and requires
a fixed success output bound to that statement. A successful node may verify a
guest whose public panic flag is set. The node must itself finish successfully.
The only extra information about partitioning is $B$. Do not publish a hash of
a private receipt, child proof, advice identity or actual tree.

**Guest checks.** Inside the last node, parse a private count $N$ within the
allowed range up to $B$. Rebuild the complete child context using the pinned
keys, public execution and private dimensions. Require the child's public
statement to match this context. Verify each actual proof before using its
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
| `crates/binary-jolt-verifier/src/join/group/receipt.rs::IntervalReceipt` contains context, kind, `start` and `end`. `crates/binary-jolt-verifier/src/join/union/output.rs::encode_output` emits the receipt and its length. At the root, `end` is the exact count. | Check the interval $[0,N)$ privately. Replace the entire receipt frame with the fixed success output. Do not check $[0,B)$ unless the actual count equals the bound. |
| `crates/binary-jolt-verifier/src/join/group/receipt.rs::Port` includes `Completion { final_pc }`. `crates/binary-jolt-recursion/src/recursion_root.rs::finish` returns the PC, interval and count. | Check the authenticated completion port and any caller-specified halt restriction inside the guest. Expose only successful verification. Hide the node's own exit through the single-proof ZK relation. |
| `crates/binary-jolt-verifier/src/join/group/context.rs::canonical_context` frames `crates/binary-jolt-verifier/src/advice/execution.rs::CheckedAdvisedExecution`. The encoded `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceIdentity` includes the commitment and the exact byte length from `crates/binary-jolt-verifier/src/advice/mod.rs::metadata`. | Keep the entire base advice identity private. Check its region, length, commitment, common binding and any required caller binding inside the guest. Public policy fixes only the capacity. |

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
the same public bounds. Include the serialized output and oracle view. No step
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

- **Boundary representation.** The two-encoding candidate makes equality explicit.
  Settle whether one shared encoding can preserve the sealed certificate check
  without reopening pads or using a third boundary opening. Require an ordered
  transcript, a list of all linear claims by commitment and a reviewed P7
  argument for the chosen construction. Benchmark both if both qualify.
- **Joint hiding and cost.** Derive the two-opening observation and entropy
  bounds, private seed placement, leaf salts and smallest legal private schedule.
  Size the certificate region by replay. Price both PC/register variants on the
  same rows, including the cost of enabling Keccak and additional RAM encodings.
  Select the variant and secret salt length only after the hiding and binding
  calculations and paired measurements.
- **Release domain.** Settle the exact horizon, supported rows and work limits by
  generating the P7 ledger with the single-proof hiding budget, equality errors
  and all additional commitment sessions. Require review of the whole-run bound.
  Set performance thresholds from measured paired runs. S7's byte allocation
  and fixture diff settle the exact encodings.
- **Recursive release.** Generate worst-case child envelopes and root capacities
  from the admitted child catalogue. Test the largest legal frames on the actual
  guest. A reviewed recursive soundness argument, P8 and a passing certificate
  must determine which bounds can ship. Broader program or advice modes require
  guest support and their own admission and coverage tests.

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
  the unverified security review. E5 covers the BitZ work budget. The M1-4 wire
  census covers single-proof sizing. M2-0 records compatibility fixtures for
  clear proofs, including continuation roles.
