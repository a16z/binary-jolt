# Spec: Hidden execution shape in zero-knowledge proofs

| Field | Value |
|---|---|
| Author(s) | Codex |
| Created | 2026-12-22 |
| Status | proposed |
| PR | Pending |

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

An **advised proof** binds untrusted private input to the initial RAM through an advice commitment. For
binary stages over `F = GF(2^128)`, the prover adds an independent uniform field element (a **one-time
pad**) to each sent field element. One **residual zero-check** proves that the remaining binary
product equations hold on the hidden values. BitZ checks integer arithmetic over a separate prime
field. It uses its own pads and residual.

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
| The layout reserves a distinct one-time pad for each binary stage field the prover sends. | Both sides replay the same schedule. The verifier rejects missing or surplus fields, unresolved claims and unused scheduled slots. The wire test below accounts for each encoded byte independently. |

### Non-Goals

S4 covers single proofs in public and committed program modes. It gives no program privacy guarantee. It
does not conceal information implied by the statement or by the caller's choice of capacities, failures
before a proof exists, or the prover's runtime and memory access patterns. The continuations
specification (S6) covers multiple chunks, interval receipts and the completion port. Flat private
continuations come first. Later, recursion uses ZK at the last step over non-ZK children.

## Evaluation

### Acceptance Criteria

- [ ] **(a)** Prove and verify pairs with identical program binding, inputs, outputs, panic bit,
      advice convention and capacities. On advised rows vary private bytes, path, halt address,
      prefix length, operations and counts. Use fresh randomness for each proof. Independently recompute
      each proof's commitments, advice identity, execution digest and challenges from its own
      randomness, proof nonce and transcript. Compare only
      deterministic metadata, placement, plans, event order, widths, offsets, geometry and bounds.
      Repeat an unadvised proof in each program mode with fresh randomness. In a separate test replay
      freeze **all** draws, including prime selection, batching coefficients, points, folds and query
      positions. Require equal public weights and exact lengths there.
- [ ] **(d)** Decode each route independently. Match S7's advised offsets, reservation preimages and
      first draws for empty, singleton and multiple entries, and its advised mixed M and Xbigint
      preamble. Exercise each legal reservation case in S7's model table, including empty placement.
      Reconcile every byte, alignment gap, nonce, absorption, alias and pad slot with the counting
      replay. Include shared rounds, prefix exits and S5's complete binary opening inventory.
- [ ] **(c)** For each class compare the constrained records with direct execution and the neutral
      vectors below. Include absent, singleton, partial, full, non-power-of-two, cross-tile and padded
      domains and both Keccak partitions. Freeze all draws as above. Include a live cycle-zero call
      and an inactive pointer to zero. Compare the raw capacity sum with direct evaluation over
      **all** reserved ranks and the corrected gather with direct evaluation over **live** ranks.
- [ ] **(c)** Independently enumerate each shape host's sources, draw indices, degrees, round widths,
      terminal order and linear weights. Match both counting and proving to this list, including
      shifted reads across tiles and the singleton exit. Check the folded polynomial against direct
      evaluation on small domains. Reject a missing terminal or a shift that wraps.
- [ ] **(c)** Replay the port terminal with zero and nonzero intermediate states. Require identical
      product and slot sequences and agreement with an explicit sum over carry paths. Use the shared
      Xbigint fixture below and a zero-round member. Check each digit, mirror and padding read separately and compare
      the reconstructed terminal with direct evaluation.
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
      single proof at entry halt and at the cycle bound. Check S6's package fixtures for entry halt
      and for a halt exactly at a cut. Reject an empty final chunk in a multi-chunk package.
- [ ] **(e)** Reject an empty prefix under the current required-advice rule, an advice prefix beyond
      capacity, a nonzero suffix including high bytes of a partial word, a different initial RAM image
      and a substituted advice identity. Check that the verifier never returns a length.
- [ ] **(a)** Use identical all-zero advice RAM with room for at least nine bytes. Try boundaries
      eight and nine. Accept both under the raw convention. Under the framed convention accept only
      eight. Changing the payload count to one must reverse the framed result. Reject a convention
      mismatch, truncated frame and overflowing count.
- [ ] **(d)** At and around each small-domain cutoff compare independent seeded encoders and
      verifiers on bytes, challenges, offsets and query ranges. Require unchanged logical capacities,
      zero extension and a strict subset of leaves at every private level. Reject an unsupported fit.
      Check the least winning nonce on CPU and each enabled accelerator.

### Testing Strategy

Full proof, wire, offset and opening comparisons that require S3 remain **pending** until independent
encoders and verifiers agree on S3 vectors. Run the relation and logical event tests separately.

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
existing clear keys or descriptors. The formats specification (S7) lists any small changes to existing proofs,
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
    -> padded stage messages -> recorded equations -> residual checks and joint opening
```

The proposed verifier in `binary-jolt-zk-verifier` checks the header against trusted preprocessing. The
proposed `binary-jolt-zk-common` crate derives the layout from public dimensions for both the verifier
and `binary-jolt-zk-prover`. The prover and verifier use the same counting pass.
[S2, Order of events](zk-pads-and-residual.md#order-of-events)
governs binary sends and one binary residual. [S5, Integer pads](zk-bitz.md#integer-pads) and
[S5, The prime-field residual](zk-bitz.md#the-prime-field-residual) govern integer pads reduced
modulo the selected prime, their bit reduction and a separate residual. Never add a second pad to a
scaled endpoint. The pending WHIR specification (S3) must hide openings and keep the affine combiner
on private levels.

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
| Proof magic `BJPF`, epoch and kind, native, integer or bigint route, advised envelope presence, alignment zeros | Public | The verifier checks the route against the row. The caller fixes advice presence before proving. |
| Guest advice convention | Public | Trusted preprocessing fixes the prefix relation for the program. |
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
| Fresh proof nonce, transcript challenges, sampled prime, grinding sites and nonces, query indices, encoded leaves and sibling hashes | Public proof data | Their joint distribution must be simulatable. Only the prescribed transcript and opening rules can vary their values and path lengths. |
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
report 02 and `crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`). [S7, Identifiers and
ownership](zk-formats.md#identifiers-and-ownership) is the sole registry. A reserved identifier
does not enable a schedule. Keep
`crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::Admission::admit` as the
boundary. Check the kind, row digest, profile, mode, parameters and role before using the body.

Use [S7, Epoch rule and decoding order](zk-formats.md#epoch-rule-and-decoding-order) for the
registration-first ZK header and its alignment. Preserve the clear advised layout. Reject clear
kinds on ZK routes. Require the trace and RAM exponents and the reservation list. Omit `final_pc`
and all live counts. The advised content comprises the execution digest (32 bytes), capacity in
bytes in place of actual length (8 bytes), horizon `n_max` (4 bytes) and a fresh hiding advice
commitment. M1-4 computed the fixed widths from source. S3 must give the commitment width from
public geometry before the verifier locates the body. Require S7's advised offset fixture.

The clear staged native header carries the non-integer declarations and final PC. Its checked
context supplies the integer declarations. The clear arithmetic half uses the context prefix and
has no record block. The ZK reservation list covers every reserved class on either route.

Use [S7, Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains) for
the sole reservation encoding and ordered preamble. Bind the checked statement, program, row,
capacities, advice convention and optional identity, placement and model before the trace root.
Complete trace binding before any stage uses its private inputs. Exclude live counts, the private
endpoint and advice length from all public metadata digests. Require S7 vectors for the reservation
preimages and first draws and an advised mixed-route transcript through the trace commitment.

Use a capacity-only type instead of constructing clear entries with fabricated counts. Reject duplicate
IDs, absent required types, listed entries with zero capacity, disabled classes, and violations of
domain, family, resource or joint placement limits. Check `Σ_c B_c ≤ T` with checked arithmetic as in
`crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge`. Allow an empty list when the row
permits all types to be absent.

For the integer part of the shape, use the capacity key of
`crates/binary-jolt-verifier/src/statement/bigint/shapes.rs::ShapeCounts`. Do not rebind the plans to
live counts after lookup. Use the four reservation cases in
[S7, BitZ execution model](zk-formats.md#bitz-execution-model) for each legal configuration.
Bind the configuration's model even without arithmetic. Use S7's placement digest, including its
empty case, and its transcript tag. Only public reservations determine arithmetic presence.
Exclude the legacy non-port Xbigint layout whose domain still depends on live counts in
`crates/binary-jolt-verifier/src/hosting.rs::bigint_record_bits`. Include the row, public dimensions,
route, placement and model in the cache key. Require a schedule for each admitted vector under the
one-column terminal and raised budget of [S5, Planner and admission](zk-bitz.md#planner-and-admission)
(owner decision D17).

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

For each local rank `i` use an activity bit `a_i` and a cycle pointer `σ_i` in `[0,T)`.
For Keccak use the existing private operation flags `s_i,f`. For every other class the single
selector is `a_i`. The new record host checks activity, flags and order across tile boundaries
in local rank order.

- Require Boolean activity and `a_(i+1)(1 − a_i) = 0`. Allow the empty and full prefixes. The
  private count is the number of ones as an integer. A binary field sum would give only its parity.
- Require Boolean Keccak flags, pairwise products zero and `Σ_f s_i,f = a_i`. Derive each port
  enable as the sum of the selectors that use it. Keep the book's one-hot check on every pointer
  digit. An inactive pointer encodes cycle zero, including the explicit or reconstructed zero digit.
- Compare adjacent pointers by binary subtraction, low bit first. Write `x_h` and `y_h` for bit
  `h` of the current and next pointer. Start with `b_0 = 0`. For `h = 0,...,log_T−1` require a
  Boolean borrow `b_(h+1) = (1 − x_h)y_h + (1 + x_h + y_h)b_h`. Require
  `a_(i+1)(1 − b_log_T) = 0`. Thus adjacent live ranks have strictly increasing cycles. Beyond
  the class use zero for the next activity and pointer. The recurrence still runs at the last rank.

The existing trace and family hosts check the following links over the entire reservation.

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

For fixed public inputs and challenges, capacities alone determine the public weights. They cannot depend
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

The existing family host proves the raw sum and adds the correction **inside the same sum-check**. Extend
`w_i` by zero outside the reservation. Write `w(u)` and `a(u)` for the multilinear extensions of
the weights and activity on that host's ranks. Add `eq(r,0) w(u) (1 − a(u))` to the raw integrand.
This term is separate from the public tail and has individual degree at most two. Open `a(u)`
against the trace, mapping shared ranks back to the local activity columns. Use one such read per
distinct reservation set and host point, in first-use order after the member's usual reads. Reuse
only identical source maps at the same symbolic point. Keep the member's window and raise its degree
to the maximum of its old degree and the added terms' degrees. S2 counts the resulting host once.

For a dummy value `D`, add `D w(u) (1 − a(u))` to the corrected operand integrand when
constructing the logical operand with that default. For operation-dependent gathers or products with variable data, keep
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

**Xbigint terminal.** Use [S2, Intermediate products](zk-pads-and-residual.md#intermediate-products)
and [S5, Committed quotient and binary opening](zk-bitz.md#committed-quotient-and-binary-opening)
for the split reads and their products. The combined clear claim in
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with`
uses a hidden digit as a mirror coefficient. Require separate public linear weights for each direct
digit `D_j`, required reflected digit `M_j` and padding read `G`, including vanishing multipliers.
Move each public affine constant to the target as in
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::claims_with`.

For the digit product in
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_terminal`
use the following weights. Here `c` is the coverage coefficient, `v_t` the membership point of
tensor `t` and `m_t` its public membership factor at the bit challenge.

```text
w(u) = c P_B(u) + Σ_t m_t P_B(v_t,u)
dead(u) = 1 − P_B(u)
```

`dead` multiplies `G` and denotes only the **public tail**. Keep the equality factor, constant and
mirror terms of `crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual`.
Add the separate activity correction above for the pointer gathers. Neither the padding check nor
the mirror check replaces it. Update the later reduction and its claim count together.

Use one fixture across S2, S4 and S5. Take the capacity 13, live 9 case and points from
`crates/binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs::bigint_digit_and_combined_claims_open_reserved_spans`.
Use that fixture's cycle and record points, membership tensors, bit point, mirror draws and
coverage coefficient. Replace its live prefix in the weights with the capacity prefix. Repeat
with an empty live prefix at identical draws. E1 computed from source that at `log_T = 25`
the 8 digits and 8 mirrors give 17 reads in place of 9, **8 extra**, excluding activity and
intermediates. Match every read to direct evaluation and check the same weights in both runs.

#### Private halt and advice

**Halt.** For a single proof let `f` be the final PC bits and `h` the private bytecode index
bits. Keep the entry and every successor equation. Replace the public `FinalPc` term in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::new`
by the same word lift applied to `f`, times `eq(r_3,T−1)` at the cycle challenge `r_3`. Thus the
last successor equals the private endpoint even with no stalls. Move the committed route's
`EqFinal` halt term and the public test in
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` into the
same private lookup below. Do not reveal the index to the static opening.

For bytecode index `k` define `V(k)` to be one if the checked PC from
`crates/binary-jolt-arith/src/bytecode/grid.rs::Grid::pc_at` passes
`crates/binary-jolt-verifier/src/statement.rs::check_final_pc` and maps back to `k`, zero otherwise.
Let `W(k)` be that PC packed in the low field bits, zero on invalid indices. This checks the base,
stride, range and odd tail. Let `H(k)` be the packed linear combination in
`crates/binary-jolt-verifier/src/public/bytecode/halt.rs::HaltSuccessor`. The value one requires
`SUCCESS` for normal completion or `EBREAK` for panic, a zero low immediate and equal source
register names. A self-loop alone cannot satisfy this test. Use the multilinear extensions of
these tables and `E(h,k) = ∏_l (1 + h_l + k_l)`. The halt host checks

```text
Σ_k E(h,k) [λ V(k) + μ W(k) + ν H(k)] = λ + μ pack(f) + ν.
```

At cycle `j` let `x(j)` denote the fetched bytecode index bits and `p_j` the stall bit. Require
`p_j = E(h,x(j))`, a suffix of stalls and zero increment on a stall. The normal fetch, transition,
register and RAM checks still run. Each stall executes the claimed halt, preserves state and points
to itself. Since both halt instructions are self-loops, any earlier halt must already be the
endpoint. If the entry is a halt, all rows stall. This case applies only to a single proof.
Under [S6, Part A. Flat private continuations](zk-continuations.md#part-a-flat-private-continuations)
the assembler ends a multi-chunk run in the chunk whose successor reaches the halt, even exactly at
a cut. It must never append an empty last chunk.

**Advice.** Use `crates/binary-jolt-verifier/src/advice/mod.rs::scoped_row_for_entry` for the
committed key, admitted row, metadata and statement caps. For region geometry apply
`crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::new` with
`A = max_untrusted_advice_size` in place of the length. Keep the alignment, power-of-two,
word rounding and exponent bounds. Bind capacity throughout the advice session and
`crates/binary-jolt-verifier/src/advice/execution.rs::common_payload`. Commit afresh even for
repeated bytes.

Let `z_i` be the private prefix bit for byte `i`. Require a nonempty prefix on advised rows.
Zero every inactive byte and every extra packing word. Pack words little-endian. Map exactly
the capacity words to initial RAM and use zero weight outside the region. Use capacity in
`crates/binary-jolt-verifier/src/advice/reduction.rs::full_weight` and remove the partial-word
branch in `crates/binary-jolt-verifier/src/advice/reduction.rs::finish`. Return only successful
verification, never the length returned by
`crates/binary-jolt-verifier/src/verifier/entry.rs::RequiredSingle`.

The verifier looks up the guest interface by the admitted registration digest and program key
digest in trusted preprocessing. Require [S7, Sessions and transcript domains](zk-formats.md#sessions-and-transcript-domains)
to bind its convention with the program before any challenge. Reject conflicting declarations.
Never infer the convention from the advice or from guest instructions.

- **Raw bytes** apply to existing guests with no declared length interface. The length is existential.
  Any nonempty prefix within capacity with a zero suffix suffices. Trailing zeros need no unique
  boundary. No out-of-band guest length may be inferred from this relation.
- **Framed bytes, version 1** require explicit opt-in by the registered guest interface. The guest
  reads a little-endian unsigned 64-bit payload count at `untrusted_advice_start`. It counts bytes
  after the first eight bytes. The private prefix includes those eight bytes. Require `A ≥ 8`,
  `z_7 = 1` and a count at most `A − 8`. A zero payload is valid. Reject unknown versions or a
  guest that requires a length without a matching admitted convention. Keep this route disabled
  until S7 binds that choice.

For the framed check put `z_A = 0`. Enforce the following linear equation directly across the
trace and advice commitments. `pack` places bit `l` in binary field basis position `l`. The prover
never sends the frame separately.

```text
pack(first advice word) = Σ_{i=7}^{A−1} (z_i − z_(i+1)) pack(i+1−8).
```

Exactly one difference is set for a valid prefix. Compute each public offset as a checked integer
before packing. This equality enforces the bound without modular length arithmetic.

#### Shape columns and check order

A **host** here runs one sum-check or a scalar check with no rounds. Let `t = log_T` and
`n = log_K_bytecode`. Use the following relative positions in bits for the new private trace inputs.
Widths and degrees here and the guest frame above define the proposed relations. S3 assigns the base.
Within each column store rows in increasing order, with no gaps.

| Source in order | Relative start | Columns and lengths |
|---|---|---|
| Endpoint | `0` | The 64 bits of `f` followed by `n` bits of `h`, low bit first, one row each |
| Cycles | `64 + n` | `p` of length `T` |
| Class `c` in increasing global ID | `64 + n + T + (1+t) Σ_{d<c} B_d` | `a` then `b_1,...,b_t`, each of length `B_c` |
| Advised bytes only | `64 + n + T + (1+t) Σ_c B_c` | `z` of length `A` |

Thus S4 supplies `64 + n + T + (1+t) Σ_c B_c` bits plus `A` bits on the advised route.
Charge them as witness bits, separately from random pads and masks. Reuse existing pointer,
payload and Keccak flag cells. Each reference to a column below means its multilinear extension
on the indicated host domain. Scalar bits are constant across other domains.

The table applies to a single proof. S6 specifies the endpoint and padding relations for chunk
roles. Bind the endpoint vector immediately before the ZK counterpart of
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` prepares
`memory.bytecode` inputs, before the batch draws. Keep the existing binary hosts, including
any column reduction. Run the remaining S4 hosts in table order after those hosts and before
S2's intermediate block. Defer all openings to S3. Each new host runs alone from round zero
through its last round. The table lists terminal lanes left to right. Vector lanes run low to high.

| Host and window | Individual degree | Ordered terminal reads and opening sources |
|---|---|---|
| Endpoint, singleton | No rounds | `f` then `h` from the new trace bits |
| Halt, `n` rounds | 2 | Only `H`, from the committed static lanes at the final point. In public mode derive it locally. Reuse `h,f`. |
| Cycles, `t` rounds | `max(3,n+1)` | `p,p⁺` from the new trace bits, `x` from the trace bytecode indicators, then the packed trace increment. Reuse `h`. |
| Records, one host per positive `B_c` in ID order, `ceil(log₂ B_c)` rounds | 3 | `a,a⁺`, flags in flavour order, current pointer bits, next pointer bits, `b_1,...,b_t`, then stored payload groups. Activity and borrows use the new bits. Flags, pointers and payloads use the original record cells. |
| Advice, only when advised, `log₂ A` rounds | 3 | `z,z⁺` from the new trace bits, then the packed byte from the advice commitment |

Apply these rules to produce the same events in the counter, prover and verifier.

1. The prover sends the endpoint vector once. Record each bit equation `v(v−1)=0` in vector order.
   It has no draws. The halt host draws `λ,μ,ν` in that order and uses the displayed sum and
   target. Evaluate `E` by left multiplication in increasing bit order, then multiply by the
   bracket. Use the static linear combination for `H`, even if the result is zero.
2. For every other host draw a point `τ` of the window dimension from low variable to high,
   then one independent coefficient per equation below in list order, including the first.
   Sum-check `eq(τ,u)` times the linear combination of left sides minus right sides over Boolean
   `u` against zero. Each draw here, including the halt coefficients and round challenges, uses
   the whole binary field independently without rejection. S7 encodes the events. These draws
   are separate from residual covers.
3. Bind the low variable first. Use S2's compressed Boolean round without factoring out equality,
   with the table degree as fixed width. Draw the round challenge after absorbing that round.
   At exit send each listed private lane once under its own binary pad. Public evaluations and
   explicit reuses need no send or separate absorption. A singleton record host still draws its
   equation coefficients and sends its entire exit. An absent class consumes no events.
4. Bind every private lane to its named source through S3's joint opening in host and lane order.
   For a terminal point `r`, weight row `i` by `eq(r,i)`. A superscript `⁺` reads row `i+1`
   with that same weight. Never wrap. Substitute zero past the logical end except `p_T = 1`.
   Move public constants to the target. Give a structurally zero shifted read a padded zero
   lane and an equation with empty source support. Keep products of hidden lanes in S2.

The following lists fix the equation and source order. A bit check on `v` means `v(v−1)=0`.

- **Cycles.** Check the bit `p`, `p(1−p⁺)=0`, `p−E(h,x)=0`, then `p Inc=0`. Form `E`
  in the same order as for halt. Decode `x` by indicator parity as in
  `crates/binary-jolt-arith/src/layout.rs::Layout::bytecode_index` and pack the increment bits
  of `crates/binary-jolt-arith/src/layout.rs::Layout::inc`. These are linear reads.
- **Records.** Check the bit `a`, the prefix, then for Keccak the flag bits, flag pairs in
  lexicographic order and their sum against `a`. Use
  `crates/binary-jolt-arith/src/keccak.rs::KeccakPartition::flavours`. For each pointer bit
  in turn check `(1−a)x_h=0`, the next borrow bit and its recurrence. Check the final borrow
  gate, then one neutral equality per payload group. Decode each pointer bit by summing the
  digit indicators whose value has that bit set. The family host still proves one-hotness.
  For both current and shifted reads map the **resulting local rank** through the capacity
  tiles before addressing a shared table. For class-local tables use
  `crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::pieces`.
  Extend all local columns by zero beyond `B_c`. Use `D P_B(u)` for a constant dummy group
  `D` in the neutral equality, so the public extension satisfies it.
- **Payload groups.** Enumerate the remaining stored bits of one record in increasing logical
  segment order then column offset before physical placement. Exclude pointer indicators and
  operation flags. Pack consecutive bits low first into groups of at most 128, starting a new
  group at each segment or change of enable. Never split a group at a dyadic tile boundary.
  Use the class activity for unconditional groups and the port enable for optional groups. Zero-fill the high bits of the last group. The family host checks virtual
  operands and permutation outputs. They add no stored group.
- **Advice.** Check the bit `z`, `z⁺(1−z)=0`, `eq(u,0)(1−z)=0` and `(1−z) byte=0`.
  In framed mode append `eq(u,7)(1−z)=0`. Use byte offset `i` in the committed little-endian
  advice words. Append the framed linear equation after the terminal equations, with no draw
  or send. Physical padding outside `A` never participates.

#### Pad region sizing

For each candidate geometry of an admitted shape run the counting verifier before any challenge.
Use symbolic values. Identify an event by stage, member, occurrence, field, encoding, width and
action. Count after compression, zero filling and alias removal. For each new host count the
window length times its degree plus the number of transmitted terminal lanes. The endpoint
contributes only its exit. Include the earlier activity reads and any change to a shared host's
maximum degree. Never prune a term on a sampled value.

[S2, Send inventory](zk-pads-and-residual.md#send-inventory) counts the binary sends once.
Require an action for every S5 binary event, including common root evaluations of nonterminal
equalities, sparse endpoints and the hosted auxiliary reduction. Count joint rounds only once.
Include the split reads, early exits and scheduled zeros. Exclude derived values, aliases,
challenges, nonces, headers and WHIR messages. The **binary subtotal** in field cells is the
number of transmitted binary stage elements plus the intermediate and residual requirements of
[S2, Public layout and private coordinates](zk-pads-and-residual.md#public-layout-and-private-coordinates).
Use that section for their internal order. S5 supplies integer storage in bits separately.
The 31 to 111 prime-field sends M1-4 computed from source for full clear profiles do not enter
the binary subtotal.

Require S3's single checked offset function to combine the S4 witness bits, S2 subtotal, S5
integer storage, bridge cells, opening masks, sample pads and seeds. Use consecutive regions
without internal gaps. Align once at the end with inaccessible zeros. S3 must select the smallest
feasible supported fit by a deterministic tie rule. Cache by complete public shape, geometry and
protocol version. Reject overflow, an unsupported degree or no fit before allocation. Both sides
check exact range consumption. The prover binds pads and masks as private trace-codeword inputs
before the first stage challenge. Keep them very small relative to the main trace. Allow a second
sheet for a one-sheet trace only on rare public geometries certified by S3.

Pass ordered typed equations with public targets and source maps through
[S2, Opening contract](zk-pads-and-residual.md#opening-contract) to the sole S3 finalizer. It
draws joint weights once after binding all targets, applies them to both sides and consumes every
equation. No private summand gets a separate clear opening. Require S3 to enforce
zero extension in the encoder and verifier, including unused advice packing words.

**Small inputs and hiding requirements.** The following rules implement the R1 rulings on
report 11 (unverified). Their security arguments remain due under P6 or P9.

- **P9.** For traces with `log_T ≤ 11` and advice of at most 4 KiB (cutoffs computed from
  source in report 11, unverified), zero-extend the corresponding encoder input to the first
  supported sampled row under [S7, Admission matrix](zk-formats.md#admission-matrix).
  Preserve the original logical `T` and `A` and all placement and workload limits. Give
  extension positions zero weight in logical claims. Apply the small auxiliary rule of
  S5, Planner and admission, separately.
  Never open all leaves on any private level. Require S3's minimum folded dimension, extra
  seeds per lane and extra coordinates for commit-time out-of-domain answers at every level.
  Use unsalted private leaves tagged by role, level, position and proof nonce. Reject a plan
  that falls short of the minima in the R1 rulings, “Changes from the hiding-error account”,
  even if the logical trace fits.
- **P6.** Absorb the fresh random proof nonce from S7, Sessions and transcript domains,
  before the first squeeze. Every prover, including
  each accelerator, returns the least winning grinding nonce. Require rejection of zero and one
  for both cover challenges of each residual under [S2, One residual zero-check](zk-pads-and-residual.md#one-residual-zero-check)
  and S5's prime-field residual. Use the widened pads of S5, Integer pads, in the storage count.

The following **binary stage pad counts are computed from source** in wire census M1-4 for the current
stage sends. Each row is a separate projection. The full configuration uses a committed program with
advice and selected classes of every family.

| Census profile | `log_T` | Capacity per present type | Each encoded clear live count | Binary sends |
|---|---:|---:|---:|---:|
| Public RV64I without advice | 22 | Absent | Absent | 759 |
| Public RV64I without advice | 26 | Absent | Absent | 831 |
| Full configuration | 22 | 1 | 1 | 3,523 |
| Full configuration | 26 | 1 | 1 | 3,635 |
| Full, one record per 64 cycles | 22 | 65,536 | 65,536 | 4,381 |
| Full, one record per 64 cycles | 26 | 1,048,576 | 1,048,576 | 4,760 |

Keccak encodes no live count. ZK sizing never takes an actual live count as input.

M1-4 **measured** 3,317 and 3,250 binary sends on full clear proofs at `log_T = 4` and `12`
respectively. Placement can remove a column reduction as the trace grows. Do not interpolate or use the
projections as ZK bounds. M1-4 **estimated** 70 residual cells for planning. The scaled full cases
already exceed 4,096 cells and fit 8,192 with that estimate (computed from source in M1-4, before
intermediates and alignment). Recount the actual ZK events, intermediates, residual and alignment for
every shape before selecting a region.

#### Proof obligation P5

Fix the public program or key, guest interface, statement, admitted row and capacity profile. For every valid execution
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

S4 owes zero additional hiding error for deterministic shape choices conditional on the same public
inputs and draws. It permits no witness-dependent retry, fallback or abort on a fitting execution.
Supply the pending S1 overview (`zk-overview.md`, P6) with the leak table, deterministic derivation
of the shape, event counts by field, draw supports, commitment and opening observations, query and
byte bounds, and any public failure conditions for each admitted profile. S1 must specify the adaptive
oracle game, query and proof budgets, allowed retries and aborts, and a versioned combined bound
for each supported horizon. It must include the components' errors for the **published proof**.
Use report 11 (unverified) as the starting account and derive the combined bound independently.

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
  rules. One-time pads on every binary stage send and a single binary residual cover these cases.
  BitZ handles prime-field sends separately.
- **A separate mask commitment or routine sheet doubling.** A separate tree needs another opening or a
  join. Experiments E2 and E2b priced these options with the planner. Private trace-codeword inputs
  avoid a second tree and preserve a small region on ordinary rows.

### Open points

- **Guest registration.** S7 must bind a unique advice convention to the admitted program key.
  Enable framed guests only after a registration fixture rejects replay under the other convention.
- **Exact counts and costs.** Reconcile S2's counter with the recorded events and S5's integer
  ledger for each candidate geometry. Measure paired costs, certify the host degrees and work
  limits and price every level before admitting a row.
- **S3 layout and schedule (X07, X18).** The pending WHIR specification (`zk-whir.md`) must
  supply checked offsets, commitment widths, packing and opening maps, final alignment, the
  schedule tie rule and independent seeded vectors. Measure the private fraction, define its
  denominator and cutoff, sweep small domains and list the permitted one-sheet expansions.
  Check the first sampled rows and the seed, fold and sample requirements against P9
  (report 11, unverified).
- **Release evidence (X14).** Complete and independently review P5, the S3 opening assumptions
  and P9. Require S1's P6 account including the stage and integer arguments and the supported
  invocation limits before enabling release rows.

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
- R1 rulings, “Changes from the hiding-error account”, set the P6 and P9 requirements from
  report 11 (unverified).
