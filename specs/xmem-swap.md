# Spec: Exchange two 256-bit words with Xmem

| Field | Value |
|---|---|
| Author(s) | @GUJustin |
| Created | 2026-12-30 |
| Status | proposed |
| PR | |

## Summary

A guest that swaps two 256-bit words on RV64 loads eight limbs and stores eight limbs.
A port call can do the exchange in one CPU row. The four XOR increments that copy the
first word over the second also copy the second over the first. Commit each increment once
and use it at both addresses. The guest still pays for address setup, and the prover still
accounts for every RAM access.

## Intent

### Goal

Add a four-limb exchange to the [proposed Xmem family](https://github.com/a16z/binary-jolt/pull/35).
Also give its four-limb copy a form with two explicit source registers. Both calls operate
on ordinary RAM. Neither knows about the EVM, a stack pointer, gas or a dispatch table.

### Invariants

- The two operands are arrays of four consecutive little-endian 64-bit words. Both pointers
  are 8-byte aligned. The existing byte-address link and end-of-port bound apply to each
  array. Both writes pass the protected-address check. Check all lanes before changing RAM.
- For exchange the addresses are distinct and congruent modulo 32. They therefore name
  disjoint arrays. Prove this in the bounds member as described below. The tracer rejects
  bad inputs before either store. Copy keeps the snapshot and overlap rules of #35.
- Each read sees the pre-call state. Each written address contributes its increment to
  memory history once. Keep the duplicate-writer rejection in
  `crates/binary-jolt-kernels/src/memory/ports.rs::RamPortError`. The current
  `malformed_occurrences_are_refused` test in `crates/binary-jolt-kernels/tests/ram/events.rs`
  covers repeated writers.
- Bind the cycle, both bases, operation code, zero register increment, coverage and
  rank activity as in #35. Inactive ranks have zero pointer, cycle, selector and
  increment data. Verify both reads and both uses of the same increment even if the
  old values are equal. A zero increment does not exempt an address from protection.
- This is an epoch 2 proposal. Epoch 1 keeps its instruction profiles, descriptors,
  keys, proof bytes, transcript and admitted rows. Reject these encodings there.
  A new format needs a registered configuration, new fixtures and its own parameter
  accounting before release admission.

### Non-goals

Leave all existing encodings intact, including the implicit-register copy in #35.
Keep variable lengths, unaligned loads and overlapping exchanges out of scope. The
execution example measures guest work only. It cannot create a proof or admit an ELF
containing these calls for proving.

## Evaluation

### Acceptance criteria

- [ ] One source instruction and one CPU row per accepted call. No integer or hash
  arithmetic family. Exchange uses a single 256-bit increment per rank.
- [ ] The interpreter, replay and generated scout agree on all eight pre-call words,
  each changed word, the next PC and the output bytes. A rejected call has no effect.
- [ ] The verifier authenticates both old arrays and checks both write histories.
  Prove and verify a guest which reads both results, including across a chunk boundary.
- [ ] The guest opts in explicitly. The ordinary build still runs on the existing profile.

### Testing strategy

Follow the existing port tests in `crates/binary-jolt-tracer/src/source_trace/port_tests.rs`
and RAM event tests. Use the following keep classes.

- (a) Round-trip both encodings across all pairs of source registers. Reject nonzero `rd`,
  unused codes and calls outside the enabled profile. A four-word copy permits overlap in both directions.
- (c) Compare exchange with swapping two disjoint slices. Cover all four residues of the
  lower word index modulo four, both operand orders and a last lane at the RAM boundary.
  Exchange twice restores memory. Check scalar, replay and native executions against the
  same result.
- (e) Reject equal pointers, partial overlap, unequal low two index bits, misalignment,
  wrap, a port crossing the end of RAM, and a protected lane in either operand. Check
  that a failure at the second writer leaves the first unchanged.
- (e) In proof tests change an old value, an increment, the address selection or one
  destination's history. Exercise padding with a nonzero dead selector or increment.
  Require rejection by the link, memory or port reduction that consumes the claim.
- (d) Keep the epoch 1 wire fixtures on the current branch. At the epoch transition
  generate fixtures for the new descriptor, mixed call types, proofs and keys. Start
  with the public CPU prover. Unsupported device and recursive paths reject the profile
  until they implement it and have matching fixtures.

### Performance

Use `crates/binary-jolt-prover/examples/xmem_census.rs` to check the guest output and
count executed source instructions and calls. The example accepts the jeth block input
and its 72-byte expected result. It checks the phase word too. The tracer implements
the two operations only in this measurement path, behind `test-utils`. It reads an
instruction in a decoder hole only inside the immutable code interval. Normal execution
still rejects a fetch at that PC.

Compare the same bare-metal guest built with and without the calls. Keep the inputs,
execution profile apart from Xmem, number of worker threads and chunking rule fixed.
Record executed rows, calls by code, reserved ranks, ports, main table dimensions, proof
bytes, peak memory and time through verification. Include argument moves and spills.
Also compare exchange alone with both calls enabled. Count a speedup only after timing
verified proofs. Blocks that cross a power of two belong in a separate subtotal.

## Design

### Architecture

Use two unassigned custom-1 codes in the Xmem block of #35. Both calls have opcode
`0x2b`, `funct3 = 3`, `rd = x0` and no register write. Encode the byte addresses A
and D in `rs1` and `rs2`. The word is `base | (rs1 << 15) | (rs2 << 20)`.

| Operation | funct7 | Base word | ADVICE | Written ranges |
|---|---:|---:|---:|---|
| Exchange four words | 0x78 | `0xf000302b` | 1859 | A and D |
| Copy four words | 0x79 | `0xf200302b` | 1867 | D |

These two forms are exceptions to rule 1 of #35. Lower the actual register numbers
into the authenticated bytecode row. Use `rs1_value` and `rs2_value` for A and D
in the link. Bind the operation through the full ADVICE code. Register allocation
does not change the code or create a separate rank range. The result register and
its increment stay zero. Retain the fixed operands check on every other port code.

The threaded jeth interpreter keeps the instruction pointer and dispatch table in
`x10` and `x12`. Borrowing those registers for every call costs moves on both sides.
Two ordinary register inputs let the compiler pass the stack addresses directly.

Only exchange extends the one-writer rule in #35. Assign it one code and one rank
range. Let `a[i]` and `d[i]` be word `i` at A and D just before the call. For each
of the four lanes store

```text
delta[i] = a[i] XOR d[i]
D'[i]    = d[i] XOR delta[i] = a[i]
A'[i]    = a[i] XOR delta[i] = d[i]    (exchange only)
```

Read all eight words before either write. With two unequal elements of a U256 array
the relative-alignment check holds even if the array itself starts at byte 8 modulo 32.

#### Address check

Write x and y for RAM **word indices** relative to the same lowest address. Let
`K = 2^k` be the number of words in RAM. Require `k >= 3` when exchange is enabled.
Constrain the low two bits of x and y to agree. Recover the bit values by linear forms
on the existing one-hot pointer chunks. On each rank add `k − 2` committed binary
selectors. Check over the binary field

```text
x[0] + y[0] = x[1] + y[1] = 0
sum_{j=2}^{k-1} selector[j] * (x[j] + y[j]) = live
(1 + live) * selector[j] = 0     for every j
```

On a live rank the prover chooses one high bit where the indices differ. If they are
equal every summand vanishes. Otherwise such a selection exists, so no one-hot test
on these selectors is needed. The equal low bits then force a gap of at least four
words. The ordinary bounds tests on x and y rule out wrap. Copy needs none of these
extra columns. With at most 31 word-address bits, exchange adds at most 29 such bits
per rank.

#### Shared increment

Apply the four-word copy identity of #35 over the whole rank cube. With the two
authenticated pre-read words, the residual in each lane is

```text
pack(delta) + live * (pack(a) + pack(d)).
```

Check it at independent rank and lane coordinates after binding the columns.
Use the same committed source for both exchange increments. In
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::increment_forms`
separate the increment column from the destination port. In
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write`
retain the separate address weights and protection checks of both destinations.
In the bounds member mix the address and selector identities with independent
coefficients and enforce them per rank before reducing to openings. Account for
these checks and the extra bound-column degree in the epoch 2 schedule.

### Alternatives considered

Three four-word XOR calls implement a swap. They take three call rows, three increments
and three pairs of RAM reads. Two independent writing ports with separate increments
would commit a second copy of the same data and require an equality check. A fixed
stack distance in the instruction saves one address but fragments the records by
distance and excludes other array indices.

## Documentation

On adoption update [Precompile families](../docs/book/src/04-families.md), including
the one-writer assumption in the port section, [Guests and the ISA](../docs/book/src/guide/guests.md),
and [Formats and epochs](../docs/book/src/08-formats.md).

## Execution

Teach `crates/binary-jolt-arith/src/codec/port.rs::PortCodec::encode` and
`crates/binary-jolt-arith/src/bytecode/ports.rs::MemoryCall::lower_port_call` the operand
rule above. In `crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::PortRegister`
select roles by operand position for these codes. Test the link with the register
fields exchanged and a changed pointer at a fixed PC.

Extend the catalogue in `crates/binary-jolt-isa/src/ports.rs::PortCall`. Replace
first-writer selection with a validated list of destinations in
`crates/binary-jolt-tracer/src/source_trace/memory_call.rs::SourceProgram::execute_port_call_mode`,
segment replay and generated scouts. Count both writers in dirty pages, checkpoint
restoration and chunk planning. Reuse the same four deltas across their two lane
groups. Keep the scalar implementation in the guest for every target without Xmem.

## References

- [Base precompiles and Xmem](https://github.com/a16z/binary-jolt/pull/35)
- [Wide ports and batched calls](https://github.com/a16z/binary-jolt/pull/38)
- [jeth threaded interpreter](https://github.com/a16z/jeth/blob/9c5b225080d6178a3a6461f6a037a137a6f69d1e/crates/vendor/revm-interpreter/src/instructions/threaded.rs)
