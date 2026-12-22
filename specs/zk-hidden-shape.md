# Spec: Hidden execution shape in zero-knowledge proofs

| Field | Value |
|---|---|
| Author(s) | Codex |
| Created | 2026-12-22 |
| Status | proposed |
| PR | |

## Summary

A Binary Jolt zero-knowledge (ZK) proof of a single execution reveals the public statement and the
capacities reserved for that execution. Today the verifier also learns live record counts, the final
program counter (PC) and the exact length of untrusted advice. Removing those fields alone would leave
the verifier using private values to select checks and opening weights. This specification (S4) makes
those choices public and requires the prover to justify the use of each slot without revealing its
activity.

## Intent

### Goal

Prove that the program reached the claimed exit within the declared capacities while hiding the
execution's use of those capacities.

An **advised proof** binds untrusted private input to the initial RAM through an advice commitment. A
**one-time pad** is an independent random value that the prover adds to a single field element before
sending it. A **residual zero-check** proves that all product equations left after recording the
verifier's checks hold on the hidden values.

An **admitted row** is a registration descriptor that the verifier accepts under its policy. A **class**
is the set of operations that share a global record type ID. A slot's **rank** is its index within that
reservation. A **live** record represents an executed instruction. A **neutral** record fills an unused
reserved slot, satisfies the family equations and has no execution effect. A **shape** consists of the
public dimensions and choices that determine the verifier's work. It includes the class capacities, even
for classes with no calls.

### Invariants

| Invariant | Enforcement and checks |
|---|---|
| The prover and verifier derive the same shape before the first challenge. | A checked public shape type excludes witness data. Admission rejects invalid declarations, unsupported plans and arithmetic overflow with typed errors before body decoding. The header matrix and the shape comparison below check both program modes. |
| Every call has exactly one live record of the right kind. No padding slot changes the execution. | The verifier checks committed activity, membership, ordering, coverage and neutral values. The dummy vectors and the rejection tests below cover these constraints. |
| The endpoint is the program's actual exit. Every advice byte outside the private prefix is zero. | The verifier checks the successor, halt and initial RAM relations before accepting. The endpoint fixtures and the advice tests below cover the boundary cases. |
| The layout reserves a distinct one-time pad for each transmitted stage field. | Both sides replay the same schedule. The verifier rejects missing or surplus fields, unresolved claims and unused scheduled slots. The wire test below accounts for each encoded byte independently. |

### Non-Goals

S4 covers single proofs in public and committed program modes. It gives no program privacy guarantee. It
does not conceal information implied by the statement or by the caller's choice of capacities, failures
before a proof exists, or the prover's runtime and memory access patterns. The continuations
specification (S6) covers multiple chunks, interval receipts and the completion port. Flat private
continuations come first. Later, recursion uses ZK at the last step over non-ZK children.

## Evaluation

### Acceptance Criteria

- [ ] **(a)** For rows that admit private advice, prove and verify pairs under identical public inputs,
      outputs, panic bit, program binding and capacities. Use private advice to vary the path, halt
      address, advice length, operation mix and live counts. Recompute each execution digest from its
      own advice identity. Compare the deterministic header fields, placement, plans, stage order, field
      widths, pad offsets, opening geometry and byte bounds for equality. Compare public weights and
      exact encoded lengths under a common test challenge and query sequence. On unadvised rows, verify
      repeated proofs with fresh randomness in both program modes and compare the same structural data.
- [ ] **(d)** Decode a ZK fixture for each supported route independently. Match the header and
      transcript inputs to the leak table. Reconcile every encoded byte, including alignment, nonces and
      openings. Match each padded send to one slot and its transcript absorption, including prefix
      exits, shared rounds and the split Xbigint terminal.
- [ ] **(c)** Compare the constrained records with direct execution and the neutral vectors below for
      every class. Check empty, partially used and full reservations, unit and non-power-of-two
      capacities, tile boundaries and both Keccak partitions. Compare the capacity-weighted sums with
      explicit sums over live ranks at fixed field points, including a live call at cycle zero.
- [ ] **(c)** Replay the port terminal with zero and nonzero intermediate states. Require identical
      product and slot sequences and agreement with an explicit sum over carry paths. Compare the split
      Xbigint terminal against direct evaluation of digits, mirrors and padding, including a member with
      no rounds.
- [ ] **(e)** Reject declarations that omit required types, repeat IDs, use disabled types, break
      ordering or exceed limits. Reject a spurious live count or endpoint word, wrong proof mode,
      invalid alignment, truncation, trailing data and a layout short by one cell. Check that the prover
      fails locally on a witness that exceeds a reservation and leaves the profile unchanged.
- [ ] **(e)** Reject a gap in activity, a non-bit, multiple operation flags, a duplicate or out-of-order
      cycle, a missing call, wrong instruction or offset, an inactive nonzero pointer, a changed dummy
      value or increment, and a changed mirror or padding read. Exercise the relation with recomputed
      commitments as well as byte tampering.
- [ ] **(e)** In each program mode reject an unhalted prefix, an unrelated valid halt, a wrong panic
      bit, a bad text index, a state change after halt or a return to execution after a stall. Accept a
      halt at entry and a halt reached exactly at the cycle bound.
- [ ] **(e)** Reject an empty prefix under the current required-advice rule, an advice prefix beyond
      capacity, a nonzero suffix including high bytes of a partial word, a different initial RAM image
      and a substituted advice identity. Check that the ZK verifier never returns the private length.

### Testing Strategy

The letters above are the primary keep classes for new tests. Prefix each test with
`// keep: (x) <reason>` using its class. Use **(a)** for public behavior, **(c)** for independent
relation checks, **(d)** for wire compatibility and **(e)** for rejection. For deterministic shape tests
without private inputs, compare the verifier replay with independently constructed record tables. Do not
require distinct executions of a deterministic guest on identical inputs.

Keep the clear `e2e`, `proof_golden`, `tamper` and `port_batch` targets passing. In particular, retain
`crates/binary-jolt-prover/tests/e2e/count_header.rs::count_header_matrix_matches_selected_wire`,
`crates/binary-jolt-arith/src/integer/tests.rs::dummies_are_the_spec_padding_records` and
`crates/binary-jolt-prover/tests/configured/endpoint.rs::canonical_halt_encodings_for_single_and_last`.
Run the affected crates with `cargo nextest run --locked --cargo-quiet` and their test features.

ZK proof bytes and transcript inputs change. Generate separate wire fixtures. S4 requires no change to
existing keys or descriptors. The formats specification (S7) lists any small changes to existing proofs,
keys or descriptors that simplify integration, and regenerates affected fixtures, registration digests
and Lean tables. Report M2-0 measured the clear compatibility baseline. Start with CPU proofs. When CUDA
supports the route, add **(d)** fixed-seed CPU/device parity for bytes, roots and challenges, and
**(e)** mock-device rejection of unsupported shapes.

### Performance

For paired clear and ZK runs use the same machine, program, capacities and workload. Report proof bytes
by section, prover and verifier time, pad cells relative to trace cells, and the number of trace sheets
before and after adding masks. Include public RV64I, committed production and all-family runs. At
`log_T = 22` the estimated planning limits for the whole proof are 10% more bytes, 10% more prover time
and 20% more verifier time (plan §5 and engineering report 09). These are targets. M2-0 supplies no
paired ZK timing. Measure empty and full reservations separately.

## Design

### Architecture

The caller fixes a common profile for the executions whose shapes should be indistinguishable. Let
`T = 2^log_T` be the cycle capacity, `K = 2^log_K_ram` the RAM capacity in words, `B_c` the capacity of
class `c` and `A` the untrusted advice capacity in bytes. The prover checks that the execution fits
before emitting a proof. An omitted class has zero capacity. In particular, the prover cannot drop an
unused reservation, choose the smallest RAM after observing the highest access, or round the actual
count independently for each proof without disclosing that choice. See
`crates/binary-jolt-trace/src/adapt.rs::seal` and
`crates/binary-jolt-arith/src/family/capacity.rs::ladder_k`.

```text
admitted row + program binding + public statement + declared capacities
    -> checked shape -> placement, plans, checks, pad ranges and byte bounds
private execution -> padded trace, advice and records -> hiding commitments
    -> padded stage messages -> recorded equations -> residual check and openings
```

The proposed verifier in `binary-jolt-zk-verifier` checks the header against trusted preprocessing. The
proposed `binary-jolt-zk-common` crate derives the layout from public dimensions for both the verifier
and `binary-jolt-zk-prover`. The prover and verifier use the same counting pass. The pads specification
(S2) defines how to record checks on hidden values and prove the remaining product equations with one
zero-check. The WHIR specification (S3) defines the hiding commitment and opening, including the affine
combiner on private levels. The BitZ specification (S5) covers the integer proof over a runtime prime
field.

#### Leak table

The table covers the public inputs to verification as well as fields on the wire. **Public** includes
values that the verifier derives. **Hidden** means the verifier receives no clear value or deterministic
digest of that private value. A randomized proof message is visible, but its underlying field value
remains hidden. The inventory follows reports 01 and 02 and wire census M1-4. It includes the values
bound by the current encoders. The proposed disclosure rules for the final PC, advice length and
operations implement plan defaults D5–D7.

| Current field or derived value | ZK visibility | Reason and rule |
|---|---|---|
| Public program, bytecode, image and digest, or registered key and key digest | Public binding | The caller chooses the program. In committed mode the verifier uses the key and static commitment. |
| Key magic `BJKY`, epoch, kind, registration and program digests, profile, PC base, extent, entry PC, lowest address, bytecode and image exponents, image start, family count and each kind and maximum exponent, optional padding index | Public | These fix the instruction grid, static geometry and applicable families. |
| Descriptor schema, epoch, hash suite, backend, parameter set, configuration, program mode, placement rule and registration digest | Public | They select the protocol and bind the admitted row. |
| Trace, RAM, bytecode, image, static and committed row masks, record domain count and keys, permitted sizes, absence rules, record limits, digit and sheet limits, tile, coefficient and pointer budgets | Public | Admission bounds work before the verifier reads private claims. |
| Snapshot, chunk, public I/O and advice caps, continuation scope and advice policy | Public | These limit the allowed statements and routes. |
| `Statement.device` program size, maximum trusted and untrusted advice sizes, maximum input and output sizes, start and end of each advice and I/O range, stack size and end, heap size and end, I/O end | Public | These determine the canonical memory layout. Both device advice vectors stay empty. |
| Inputs, outputs, their lengths and padding, panic flag | Public | The caller claims these exact values and selects the required halt. |
| Proof magic `BJPF`, epoch and kind, native, integer or bigint route, advised envelope presence, alignment zeros | Public | The verifier checks the route against the row. Advice presence is a profile choice even if policy permits either route. |
| Advised `n_max`, execution digest, identity version, role, packing, parameter set, start word, `capacity_bytes` and `log_words` | Public | The horizon bounds the chunk count and can exceed it even for a single proof. Recompute the digest with capacity metadata and a fresh hiding commitment. Derive the word exponent from capacity. |
| Advice `byte_length`, partial-word width, contents and last used word | Hidden | The advice relation proves a private prefix and zero suffix. No length enters the identity, session, header or verifier result. |
| Execution registration digest, `log_T`, `log_K_ram`, derived `log_K_bytecode`, family exponents and placement digest | Public | These fix all table domains. The verifier derives family exponents from reservations. |
| `RecordEntries` length, increasing global type IDs, each positive capacity, omitted IDs, family totals of capacities | Public | The list describes reservations. The length counts entries, including unused reservations. |
| Each encoded live count for M, Xbigint, Xgf128, Zbc, crossing loads and crossing stores, dense count arrays, family totals and tile populations | Hidden | Activity replaces the count in the proof. No live count enters the transcript or a plan cache. |
| Keccak Short and Sponge capacities | Public | They determine distinct port layouts and the common permutation domain. |
| Keccak partition occupancy and, for every family, operation flags, per-operation counts and the selected operation at each used slot | Hidden | Keccak already omits the count. The proof checks the private selectors for every reserved slot. A singleton class discloses its only possible operation. |
| Coverage evaluations for M, Xbigint classes, Zbc, Xgf128 and ports (`count_M`, `count_c`, `count_Cl`, `count_Gf`, `count_P`), straddle counts and trace and port gathers | Hidden | These field evaluations depend on which cycles issued calls, even without integer counts. |
| Real cycle count, stall boundary, `final_pc`, trace, register and RAM contents, highest address accessed | Hidden | The proof checks state transitions and a private halt lookup within the public bounds. |
| BitZ plan, equation and slot counts, exponent levels, auxiliary table presence, rate and size, Keccak batches and shared rounds | Public | The planner uses the whole capacity vector. It cannot select a cheaper plan for a sparse witness. |
| Commitment parameter prefixes, roots, sample counts, stage and opening dimensions, proof length and byte bounds | Public | Geometry fixes the schedule. Private roots use fresh hiding randomness. Query positions can affect the serialized multiproof length. |
| Stage coefficients, input and output claims, intermediate products, integer partials, private commitment samples, fold and overflow values, final coefficients and leaf data | Hidden underlying values | S2, S3 and S5 protect the transmitted representations. A raw integer partial cannot bypass them. |
| Transcript challenges, sampled prime, grinding sites and nonces, query indices, encoded leaves and sibling hashes | Public proof data | Their joint distribution must be simulatable. Only the prescribed transcript and opening rules can vary their values and path lengths. |
| `Statement.continuation`, role, chunk count and index, cut length, boundary PCs and registers, snapshot dimensions, roots and samples | Public single-chunk role and count | The block and all boundary fields are absent. S4 rejects continuation blocks. S6 specifies multi-chunk disclosure. |

The statement sources are `crates/binary-jolt-verifier/src/statement.rs::Statement`,
`crates/binary-jolt-verifier/src/transcript.rs::statement_instance`,
`crates/binary-jolt-verifier/src/transcript.rs::memory_layout_words`,
`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata` and
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DescriptorFields`.
The proof sources are `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::write_header`,
`crates/binary-jolt-verifier/src/format.rs::RecordBlock` and
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof`.

#### Admission and header

Add ZK kinds and parameter sets within epoch 1 (owner decision D4, current epoch computed from source in
report 02 and `crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`). S7 assigns the codes. Keep
`crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::Admission::admit` as the admission
boundary. Check kind, row digest, profile, mode, parameters and role before using the body.

Preserve the order in the header writer. An advised proof has one outer prefix, followed by the horizon,
execution digest, capacity in place of length, hiding advice commitment and zero alignment. Check the
capacity against the layout. The execution fields follow without another prefix. For an unadvised proof
they follow the prefix directly. Write the registration digest, trace and RAM exponents, entry count and
ordered pairs of ID and capacity, then zero alignment. Omit `final_pc`. Keep the current widths for
retained fields.

M1-4 computed the retained widths from source. Use the 9-byte common prefix, 4-byte horizon,
32-byte digests, 8-byte advice capacity and one byte per exponent. The record block uses one byte for
its length and, per entry, one ID byte and four capacity bytes. Use little-endian integers and pad each
header to an 8-byte boundary. S3 determines the commitment width.

The clear staged native header has the registration digest, exponents, non-integer declarations,
final PC and alignment. Its checked context supplies the integer declarations. The arithmetic half
uses the context prefix and has no record block. Reject both clear kinds on ZK routes.

Bind the same capacity list in the ZK statement preamble. Absorb the entry count followed by each packed
ID and capacity word in the order of
`crates/binary-jolt-arith/src/family/capacity/entries.rs::StatementWords`. Omit the optional live-count
word for every class. Preserve the registration binding and, on integer routes, the separate family
placement binding before commitment. Exclude the final PC and live counts from all public metadata
digests.

Use a capacity-only type instead of constructing clear entries with fabricated counts. Reject duplicate
IDs, absent required types, listed entries with zero capacity, disabled classes, and violations of
domain, family, resource or joint placement limits. Check `Σ_c B_c ≤ T` with checked arithmetic as in
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge`. Allow an empty list when the row
permits all types to be absent.

For the integer part of the shape, use the capacity key of
`crates/binary-jolt-verifier/src/statement/bigint/shapes.rs::ShapeCounts`. Do not rebind the plans to
live counts after lookup. Select the BitZ transcript domain from the reserved classes even when there
are no M calls. Exclude the legacy non-port Xbigint layout whose domain still depends on live counts in
`crates/binary-jolt-verifier/src/hosting.rs::bigint_record_bits`. Include the row, public dimensions,
route and ZK execution model in the cache key.

BitZ retains a one-column terminal. Raise its Xbigint work budget to at least 136,682 modeled units
(owner decision D17, computed from source and the planner sweep in E5, including estimated sampling
work). Require a schedule for each admitted vector. Keep the ZK model distinct from the clear defaults
in `crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::check_execution_model`.

#### Activity and coverage

Use the class keys in `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType`. M, Xgf128
and Zbc reserve by instruction, Xbigint by modulus and operation, straddles by load or store kind and
byte offset, and Keccak by partition. The verifier learns eligibility. To conceal which of several
singleton classes ran, reserve space in each of them.

For each class, assign local ranks in increasing cycle order. For shared tables, decompose each capacity
into descending powers of two. Sort these blocks (tiles) by decreasing size, preserving catalogue order
on ties. Place them consecutively from zero, retaining their local offsets. Use
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` with capacities. Do
not use the live tiles from
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles`. Round the shared
domain up to a power of two. Only the tail outside the total reservation is public padding. Keep the
book's implicit padding values there.

In the trace commitment, include a private activity bit `a_i` per local rank and a cycle pointer `σ_i`
in `[0,T)`. Commit operation bits `s_i,f` for alternatives within a class. For a singleton use `a_i` as
its selector. In Keccak keep each operation flag private even if its operation has no calls.

Prove the following constraints on Boolean ranks. For each pointwise equality, sum-check its residual
weighted by equality to a fresh random record point against zero. Batch equalities with independent
public coefficients after committing the columns. Bind every terminal read to those columns. Use the
same method on the cycle and byte domains for stall and advice constraints. Check adjacent ranks in
**local** order, including across tile boundaries. Use the public local-to-shared map for both reads.
Omit the successor check at the last rank.

- Require `a_i(a_i − 1) = 0` and `a_(i+1)(1 − a_i) = 0`. All-zero and all-one columns are valid. The
  private prefix length is the integer number of live ranks. A field sum in characteristic two would
  give only its parity.
- Require Boolean selectors, pairwise products zero and `Σ_f s_i,f = a_i`. Derive each port enable from
  the selectors of operations that use it. Check pointer digits with the book's one-hot test, including
  on inactive ranks. A disabled pointer encodes index zero, with the zero digit set explicitly or
  reconstructed in the affine layout.
- For adjacent live ranks require `σ_i < σ_(i+1)`. Decode the one-hot digits to bits, compare from the
  most significant bit and require the first difference to be from zero to one. Gate the comparison by
  `a_(i+1)`. Do not compare by field subtraction. This check excludes duplicate cycles within a class.
- For every live rank prove that its pointer selects a real cycle with the selected operation. Match the
  call bit `Advice` and instruction code `Imm`, or the crossing access kind, address and offset for a
  straddle. Require all applicable operands, results and port bases to agree. Distinct classes must have
  disjoint matching predicates. A cycle has only one decoded instruction.
- For each cycle `j`, the sum of `a_i [σ_i = j]` over call records must equal `Advice(j)`. The separate
  sum for crossing loads and stores must equal the crossing selector. Check these identities at the
  cycle challenge with the same pointers and selectors as the record checks. An absent family
  contributes zero. Keep the full call sum in
  `crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage`,
  including the binary contributions removed before the last equality.

S4 requires injectivity in addition to the book's parity check. Active duplicates could cancel in the
binary coverage sum (report 10, S8, **per the security review, unverified**). A prefix constraint alone
leaves the pointer order unrestricted.

#### Neutral records

Apply the following rules at every inactive rank **inside** the reservation. For each stored field `X`
with neutral value `D`, enforce `(1 − a_i)(X_i − D) = 0`. For a virtual field, use
`a_i X_trace(σ_i) + (1 − a_i)D` in the family relation. Use the corresponding port enable for optional
accesses. Gate the trace agreement, address, bounds, read, write and protection terms by their enable.
Force disabled bases and increments to zero. Never impose a dummy operand on the actual contents of
register or memory address zero.

| Family | Neutral record and checks that still run |
|---|---|
| M | Use the instruction's encoding of zero operands from `crates/binary-jolt-arith/src/integer/rv64m.rs::MOpcode::dummy`. Multiplication gives zero. Division by zero sets the zero-divisor flag and returns all ones. Remainder by zero sets that flag and returns zero. Unsigned remainder needs an all-ones advice word at the instruction width. Use the encoded flags, advice and extended result in every BitZ view. |
| Xbigint | Use `crates/binary-jolt-arith/src/integer/bigint.rs::BigintClass::dummy`. For modulus `p`, multiplication has zero inputs and result. Inversion has input and result one. Both have quotient zero and slack `p − 1 − result`. Check the arithmetic and canonical range guard. The logical result causes no RAM write. |
| Zbc | Set both operands, destination result and complementary word `H` to zero. Apply the reserved class's packing to the zero product. |
| Xgf128 | Set both source pairs, old and new destination pairs and high increment `IncHi` to zero. The multiply, accumulate and Horner identities all hold. Include the reflected register increment check. |
| Zicclsm crossing load | Use zero base, zero old words and zero virtual result. Apply the reserved extraction and extension rule, including a discarded result. No read contributes to RAM access. |
| Zicclsm crossing store | Use zero base, old words and source, with both XOR increments zero. Check both increment words even where the reduction reads all ranks. |
| Xkeccak Short and Sponge | Clear all flags, inputs, initialization terms and RAM increments. Run the permutation proof on the zero initial state. Use its actual midpoint and output, which need not be zero. Remove the inactive output from the RAM target as in `crates/binary-jolt-verifier/src/stages/link/keccak/ram.rs::RamGatherPoint::output`. |

For BitZ, authenticate the filled logical rows across the whole reservation, including dummy flags and
comparison inputs. A public dummy suffix can start only beyond capacity. The BitZ bridge must bind these
logical bits to the same binary witness as the record checks. In
`crates/binary-jolt-verifier/src/bitz/bigint/reads.rs::advice_claims_with_plan` read all reserved spans.
An empty public span can require a hidden zero equality but never a branch on the decoded endpoint. For
Keccak keep the public packing, partition offsets and minimum batch padding even when every flag is
zero.

#### Public weights and hidden products

For fixed public inputs and challenges, capacities alone determine the public weights. It cannot depend
on a live count, decoded private value or padded representation of that value. A **pushed weight** is a
prover claim about a gather from the trace. Treat it as a hidden value. Use only public coefficients to
authenticate it.

For a record point `u`, let `eq(u,i)` be the multilinear equality polynomial at the bit vector of rank
`i`. Use `P_B(u) = Σ_{i<B} eq(u,i)` and `P_B(v,u) = Σ_{i<B} eq(v,i) eq(u,i)` for ordinary and weighted
prefixes. Restrict the same sums to capacity tiles for class weights. The public tail factor is
`1 − P_B(u)`. Use the capacity of the relevant table, or the class capacity in local coordinates. See
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::prefix_mass`.

A capacity prefix alone would count dummy pointers as calls at cycle zero. For any public rank weight
`w_i`, write `Φ_i(r) = eq(r,σ_i)`. Over the binary field, use the following identity for a pointer-only
gather inside a reservation.

```text
Σ_{i<B} w_i a_i Φ_i(r)
  = Σ_{i<B} w_i Φ_i(r) + eq(r,0) Σ_{i<B} w_i (1 − a_i).
```

The record check proves the first sum on the right with public weights. Authenticate the correction as a
linear claim on activity with the same weights, since every inactive pointer is zero. Include it in the
gathered target. For a nonzero dummy value, include its known contribution times the inactive mass when
constructing the logical operand. For operation-dependent gathers or products with variable data, keep
the selector as a factor **inside** the sum-check. At the terminal, send the required reads under pads,
record their products in S2 and open each underlying column with public coefficients. Multiplying two
multilinear evaluations generally does not evaluate the multilinear extension of their pointwise
product.

Apply this rule at all of the following sites.

- Replace the live prefix in
  `crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::weight`. Use capacities for
  BitZ equation blocks, sparse endpoints, leaf and query weights, comparison tables, tile counts and
  resource charges. Do not decompose a private count into a variable number of terms.
- In `crates/binary-jolt-verifier/src/stages/link/binary/gf.rs::packed_claim` build every reserved Zbc
  tile even for an all-neutral table. Keep the full Xgf128 increment read. Derive presence of every
  family, gather, column reduction and port member from public geometry.
- In `crates/binary-jolt-verifier/src/stages/reduce/ports/check.rs::MemberEnds::column_values` use
  capacity tiles for ordinary and joint masses. Keep lane masks public. Keep the enabled flag and pushed
  trace values private.

**Port traversal.** In
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::MemberPlan::evaluate_compact` start the
carry state at `(1,0)`. For each matrix in order form `next[j] = Σ_i state[i] M[i,j]` over all
structurally present entries. Remove the `input.is_zero()` skip for hidden states. Only absent entries
and the public initial state permit simplification. Use the same traversal for counting, proving and
recording. Resolve aliases by public column identity, never by equality of values.

**Xbigint terminal.** The clear prover sends direct digit evaluations `D_j` and one combined value `J`.
The verifier then uses a digit as a coefficient for a mirror opening in
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with`.
Instead, at the bytecode batch exit send all direct reads, then the reflected reads `M_j` in digit order
for digits with a mirror coefficient, then the padding read `G`. A reflected read uses the complemented
cycle coordinates. Every read has its own pad and authenticated linear claim, even with no record
rounds. The padding read combines the pointer indicators with the certificate's public padding
coefficients.

Use the stored indicator weights of each read, moving its affine constant to the right side as in
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims_with`. Include
even a read whose public multiplier evaluates to zero.

At record point `u` use the public coverage coefficient times `P_B(u)` plus each membership coefficient
times `P_B(v,u)` for the digit-product weight, where `v` is that term's membership point. Include the
activity correction above for the corresponding pointer sums. In the terminal of
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_terminal`,
retain the mirror constant and equality factor. Replace `J` inside that factor by

```text
(1 − P_B(u)) G + Σ_{j with a mirror} β_j D_j M_j.
```

Here `β_j` is the public mirror challenge. The certificate evaluates these terms in
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual`. Record the
products on hidden reads. Check inactive pointers inside capacity separately. Update the later column
reduction and the scheduled claim count together.

For `d` digits and `m` mirrors the endpoint grows from `d + 1` to `d + m + 1` fields. E1 computed from
source that `log_T = 25`, capacity 13 and `d = m = 8` give 9 versus 17 fields, **8 extra**. This
increment excludes intermediate products and activity claims.

#### Private halt and advice

**Halt.** Commit a Boolean stall column `p_j` on the trace, with `p_j(1 − p_(j+1)) = 0` for adjacent
cycles. Require a real row to execute a non-halt instruction. A stall must execute the claimed halt,
leave registers and RAM unchanged, have zero increment and point back to itself. Preserve the entry PC
and every successor equation. Commit the final PC as bits and equate it to the last successor and to
each stall PC. With no real rows the endpoint is the entry PC. With no stalls it is the successor of the
last real row.

Prove a private bytecode lookup at that same PC. Check the text grid, base, range and odd tail as in
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`. Constrain a private index bit vector to
that grid position. At Boolean bytecode index `k`, use its equality indicator against the private index
to select the row. Sum-check the selected halt predicate against one. Authenticate the indicator from
the private bits and the row from public bytecode or the committed static table at the resulting
challenge. Replace both the clear index in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` and the public
final-PC terms of the committed route. Require `SUCCESS` for normal completion and `EBREAK` for panic,
zero low immediate and equal source register names, as in
`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor`. A self-loop alone does not
establish completion.

Concretely, replace the derived `FinalPc` in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new` by a
hidden word evaluation times `eq(r_3,T−1)`, where `r_3` is the cycle challenge. For the final membership
term, replace `EqFinal` by the equality evaluation on the same private index and the bytecode challenge.
Record its product with the halt evaluation in S2. The static opening uses only the public challenge
point.

**Advice.** Keep the scoped committed-program admission and aligned power-of-two region checks of
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion`. Set `A = max_untrusted_advice_size` and
check it against the descriptor cap. Compute `log_words` by applying the existing word rounding, minimum
and maximum to `A`. Bind the metadata with capacity alone throughout the advice session and
`crates/binary-jolt-verifier/src/advice/execution.rs::common_payload`. Use a fresh hiding commitment
even for repeated contents.

Commit a private prefix bit per byte with the record prefix constraints. The number of leading ones is
the private byte length. Require the first bit to be one under the present nonempty advice rule. Enforce
zero bits in every inactive byte and every extra packing word. Pack the whole region little-endian. Map
exactly the capacity words into initial RAM, assigning zero weight outside the region. Use capacity in
`crates/binary-jolt-verifier/src/advice/reduction.rs::full_weight` and remove the length-dependent
partial-word branch in `crates/binary-jolt-verifier/src/advice/reduction.rs::finish`. If the guest
consumes a length, constrain it to the same prefix boundary. Trailing zero bytes alone cannot
authenticate a unique length. Return only successful verification, never the length returned by
`crates/binary-jolt-verifier/src/verifier/entry.rs::RequiredSingle`.

#### Pad region sizing

For an admitted shape `S`, run a counting replay of the ZK verifier before the first challenge. Identify
each event by stage, member, occurrence, field, encoding, width and action. Count after the scheduled
coefficient omissions, zero filling and alias removal. An alias reuses an earlier claim without sending
it again. Use symbolic values and the same rule for reducing products to equations as the real verifier.
No shortcut may depend on a challenge yet to be drawn. Cache the result by the complete public shape and
protocol version. S2 uses these counts in binary field cells.

```text
G(S) = binary field elements in stage sends, excluding the intermediate block
I(S) = number of additional padded intermediate fields in the recorded equations
R(S) = cells required by S2 to hide the residual zero-check
L(S) = alignment gaps required by the committed layout
required(S) = G(S) + I(S) + R(S) + L(S)
```

Count joint rounds once. Include round coefficients, input and output claims, early exits, coverage,
addresses, all split reads, activity and halt checks, advice columns, binary exponent messages and any
extra column reduction. Reusing an earlier read costs no new pad. Exclude locally
derived values, challenges, nonces, headers and WHIR messages. S5 budgets prime-field pads and the
replacement for raw exponent partials separately. For the full profiles below M1-4 computed 31 to 111
prime-field sends from source. These counts describe the clear schedules. S3 accounts separately for its
opening masks and seeds.

Reserve ranges in transcript order for `G`, then dependency order for `I`, then the residual cells.
Compute alignment at each boundary. Select the smallest supported region that fits the checked total.
Reject overflow or a shape with no fitting region before commitment.

Before the first challenge the prover samples independent pads and commits the pads and masks as private
input coordinates of the trace codeword. It sends each stage field element plus its own pad and absorbs
that same representation before the next draw. Fold the clear values at the resulting challenge. Compute
challenge-dependent products only when their operands exist. Send their padded intermediate values after
the stage sends and before residual batching. Both sides check exact range consumption.

Pads and masks must occupy a very small fraction of the main trace. Keep a one-sheet trace on one sheet
except for rare public geometries explicitly covered by S3. Never double it because of a private count
or a failed proving attempt.

The following **binary stage pad counts are computed from source** in wire census M1-4 for the current
stage sends. Each column is a separate projection. The full configuration uses a committed program with
advice and selected classes of every family.

| Census profile | Capacity per present type | `log_T = 22` | `log_T = 26` |
|---|---|---:|---:|
| Public RV64I without advice | No records | 759 | 831 |
| Full configuration | 1 | 3,523 | 3,635 |
| Full configuration | One record per 64 cycles | 4,381 | 4,760 |

M1-4 **measured** 3,317 and 3,250 binary sends on full clear proofs at `log_T = 4` and `12`
respectively. Placement can remove a column reduction as the trace grows. Do not interpolate or use the
projections as ZK bounds. M1-4 **estimated** 70 residual cells for planning. The scaled full cases
already exceed 4,096 cells and fit 8,192 with that estimate (computed from source in M1-4, before
intermediates and alignment). Recount the actual ZK events, intermediates, residual and alignment for
every shape before selecting a region.

#### Proof obligation P5

Fix the public program or key, statement, admitted row and capacity profile. For every valid execution
that fits, the padded relation must admit a witness. Conversely, removing neutral records and stalls
from a satisfying witness must give a valid execution with the same public result, exactly the required
calls, the claimed halt and the prescribed initial memory.

For any two such executions, the verifier must derive identical deterministic metadata, placement,
message schedule, pad layout and resource bounds. At fixed public draws it must derive identical public
weights, query geometry and encoded lengths. In the composed protocol a simulator given only the public
inputs above must reproduce the verifier's view, including randomized headers, commitments, challenges,
nonces, query-dependent lengths and openings, within the adaptive non-interactive ZK hiding error of
`2^-128` (owner decision D16). The shape must require no additional witness-dependent input to the
simulator. This is the statement to prove. Equal lengths in tests alone cannot establish it.

#### Continuation boundary

S6 covers these recursive root disclosures (report 10, N2, **per the security review, unverified**).

- The group context exposes `genesis_log_T`, `genesis_log_ram` and `chunk_count`.
- `IntervalReceipt` exposes `start` and `end`, including the final count.
- The completion port `Port::Completion` exposes `final_pc`.
- `AdviceIdentity` exposes the advice commitment and exact byte length.

### Alternatives Considered

- **Only omit the live counts.** Live tiles, presence tests and partial-word weights would still require
  them. Capacity tiles and neutral records let the verifier construct its weights without the witness.
- **Substitute a private prefix evaluation in each weight.** Products of that evaluation with private
  reads would make opening coefficients private. S4 keeps the selector in the proved relation and
  authenticates each factor separately.
- **Mask polynomials and covers at every stage.** A cover adds a random term to a polynomial evaluation.
  Small tables can have no record variables, and different stage encodings would need different masking
  rules. One-time pads on every sent field element and one residual zero-check give a common interface.
- **A separate mask commitment or routine sheet doubling.** A separate tree needs another opening or a
  join. Experiments E2 and E2b priced these options with the planner. Private trace-codeword inputs
  avoid a second tree and preserve a small region on ordinary rows.

### Open points

- **Empty advised executions.** The current advised constructor rejects an empty byte string. Until the
  advice API defines whether a required envelope permits an empty private prefix, retain the nonempty
  check on advised rows. Settle this with the caller contract and empty versus all-zero advice fixtures.
  An unadvised route always discloses absence.
- **Exact cell counts and costs.** Run the S2 counting and recording passes for every admitted geometry,
  including the new comparison, activity and endpoint checks. Reconcile them with a wire census and the
  S5 integer ledger. Fix the sizes and alignment from these results. Certify the new degrees and work
  limits against each admitted range.
- **Small traces.** S3 needs a measured ratio of private coordinates to trace inputs and a planner sweep
  of small domains. Specify a public cutoff and enumerate any geometries that require an extra sheet
  before admitting those exceptions.
- **Release evidence.** Complete and independently review P5 with the stage, opening, integer and
  non-interactive hiding arguments. Check the aggregate error against the stated target before enabling
  release rows.

## Documentation

Fold the single-proof disclosure table and header into
[Formats and epochs](../docs/book/src/08-formats.md). Update
[Execution](../docs/book/src/03-execution.md) for the private halt and advice prefix,
[Precompile families](../docs/book/src/04-families.md) for neutral records and injectivity, and
[Layout and stage order](../docs/book/src/05-layout.md) for capacity tiles and the pad region. Record P5
in [Soundness proofs](../docs/book/src/security/proofs.md) and the design choices in
[Appendix C](../docs/book/src/decisions.md).

## Execution

Start with CPU, public RV64I and no advice. Check the private endpoint before adding families. Add
capacity plans and neutral vectors per family, then committed programs and advice. Integrate the integer
families with S5. At each step compare the counting pass with actual sends and
`crates/binary-jolt-verifier/src/proof/resources.rs::frontend_wire_bound` for the corresponding clear
sections. Recompute ZK bounds separately. Keep unsupported shapes out of release admission.

## References

- [Binary Jolt transcript](../docs/book/src/01-transcript.md),
  [commitment](../docs/book/src/02-commitment.md) and
  [BitZ integer arithmetic](../docs/book/src/protocol/bitz.md) define the underlying checks.
- Upstream Jolt's
  [auxiliary slot counter](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/lowering.rs#L80-L130)
  and
  [verifier slot checks](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/lowering.rs#L264-L344)
  give the counting and consumption interfaces.
- The project plan §12 and the decision record dated 2026-12-22 specify the protocol choices.
  Investigation reports 01 and 02 inventory the stages and commitments, 05 and 08 describe Jolt and
  MORPS, 09 covers engineering constraints and 10 lists unverified security findings. E1 covers terminal
  arithmetic, E2 and E2b mask placement, E3 event order, E4 admission, E5 BitZ planning and E6 affine
  folding. M1-4 is the wire census and M2-0 is the clear compatibility baseline.
