# Spec: Base precompiles for epoch 2

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-24                     |
| Status | proposed |
| PR          | [#35](https://github.com/a16z/binary-jolt/pull/35) |

## Summary

Guests that verify hash-based signatures, MPC-in-the-head signatures and other symmetric
cryptography spend most of their rows outside the precompiles of epoch 1
([Performance](#performance) gives the runs). This spec adds port calls for SHA-2, BLAKE,
AES, bulk memory operations, wide products of binary polynomials and two more Keccak forms,
grouped in six families: Xkeccak, Xsha2, Xblake, Xaes, Xmem and Xclmul
([Goal](#goal) lists their calls). Every new instruction is a port call with a public
operation code on the RISC-V custom-1 opcode (0x2b), and its record goes into the existing
committed bit table. The check of each family is one of four kinds: a bit-layer GKR
(Keccak, SHA-2 and BLAKE), a quadratic zero test over committed S-box inverses (AES), a
linear zero test (bulk memory), or a polynomial identity at a random point, hosted in
`spartan.outer` (Xclmul). Every part of this spec changes proof bytes. The families enter
the format together with the redesign of the M extension, in one bump to epoch 2.

## Intent

### Goal

This spec adds port calls in six families:

- **Xkeccak** (existing add-on) gains a block hash with a byte offset and an output width,
  and an absorb with a byte offset.
- **Xsha2** adds SHA-256 and SHA-512 compression with an in-place update and a derive that
  writes a full or truncated result to a caller-chosen destination. That destination may
  overlap the input state.
- **Xblake** adds the BLAKE2s and BLAKE2b compressions and the BLAKE3 compression and
  parent node.
- **Xaes** adds AES-128, AES-192 and AES-256 counter ranges of 1 to 16 blocks, with
  overwrite or XOR-write, and single-block decryption.
- **Xmem** adds bulk XOR and bulk copy of 2 to 32 words.
- **Xclmul** adds the product of two binary polynomials of up to 16 words modulo
  `y^{64n} + p(y)`, with `p` a one-word polynomial read from memory.

Terms used throughout:

- A **port call** is an instruction that reads and writes RAM words at the aligned byte
  addresses in `x10`, `x11` and `x12` (ports A, B and D) and that the proof checks through a
  record rather than through trace columns, as the book's chapter on precompile families
  describes for the epoch 1 calls.
- An **operation code** (code) is one admitted variant of a call, such as "SHA-256 derive
  with byte offset 2 and two written words". Its ADVICE value is the `Imm` of the call's
  trace row.
- Each code has a public **capacity** C and a public **live count** L with `0 ≤ L ≤ C`. A
  rank g of the code is **live** when `g < L` and **dead** when `L ≤ g < C`;
  `s = [g < L]`.
- A **record** holds the committed bits of one rank: pointers, the XOR increment Δ of each
  written word, and the advice of the check.
- An **overwrite** port sets `D ← v` and binds `Δ = old_D XOR v`. An **XOR-write** port sets
  `D ^= v` and binds `Δ = v`.

The goals:

1. A guest can call every operation of [Calls and semantics](#calls-and-semantics) with the
   exact semantics stated there, and the verifier accepts a proof only if every executed
   call has that effect on RAM, except with the soundness error of its check.
2. Each family's records go into the one committed bit table through the existing segment
   allocator. No family gets a commitment of its own.
3. Each check states what is bound before each challenge, its soundness error and its
   grinding charge, or says that they are open.
4. The new instruction words decode through one arm on one opcode, the map from word to
   ADVICE value is a rearrangement of bits, and every epoch 1 word keeps its encoding and
   semantics.
5. The families serve these applications:

| Family | Calls | Applications |
|---|---|---|
| Xkeccak | block hash `[o, w]`, absorb with offset `[o]` | SLH-DSA-SHAKE, leanXMSS, leanSPHINCS |
| Xsha2 | SHA-256 and SHA-512 update and derive | SLH-DSA-SHA2, SHRINCS, XMSS and LMS, Ed25519 (SHA-512), Bitcoin and TLS |
| Xblake | BLAKE2s and BLAKE2b update, BLAKE3 compress and parent | BLAKE3 Merkle proofs, Zcash and Argon2-style BLAKE2b |
| Xaes | AES counter ranges, overwrite and XOR-write; single-block decryption | FAEST and FAEST-EM verification, other MPC-in-the-head signatures, AES-GCM |
| Xmem | bulk XOR, bulk copy | FAEST verification; `memcpy` and `memmove` of aligned words |
| Xclmul | `D ← A·B mod (y^{64n} + p)`, overwrite and XOR-write | FAEST verification (binary fields of 128 to 768 bits) |

### Invariants

These are requirements for epoch 2. The citations name existing code where each
requirement is or will be enforced. The new code paths, phase registrations, masks and
buffer sizes that the rows describe still have to be implemented. "New" marks a check or
test that has no counterpart today.

| Invariant | Enforced by |
|---|---|
| A port call takes its addresses from `x10`, `x11`, `x12`, has zero register fields and writes no register. | Decoder: the new custom-1 arm of `crates/binary-jolt-isa/src/decode.rs::decode_instruction` rejects non-zero register fields (new). Verifier: the port bound check of rule 7. Test: the decoder enumeration (new). |
| Every read sees RAM before the cycle; a call writes through one port, and the write history includes its Δ once. | Verifier: `memory.read` checks the pre-state reads and `memory.value` the write history. Tracer: snapshot buffers sized from the catalogue (P3). Test: overlap cases per family (new). |
| An XOR-write port has no old-word role, no post-state role and no output residual, and its Δ is checked on all ranks. | Type: the new `XorWrite` variant of `crates/binary-jolt-isa/src/ports.rs::PortAccess` and its lowering in `crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering` (new). Test: tamper on a dead-rank Δ (new). |
| Each active port is aligned, does not wrap, ends below `K_ram`, and has at most 32 words. | Verifier: the port bound check of rule 7; `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily::check` and `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::MAX_WORD_LANE_BITS` (5). |
| The sorted list of admitted codes with their capacities, live counts and rank ranges is bound before any challenge. | Type: `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new` requires strictly increasing record types. Verifier: transcript order (new codes). Test: the tamper suite on the record header. |
| Every executed call of code c is covered by an odd number of live records of c, also when the new family is empty. | Verifier: the ADVICE coverage and count identity in `router.cycles`. Test: tamper with a missing record, an even multiplicity and L greater than C (new); accept three consistent live copies of one call (new). |
| On a dead rank the masked sources are exactly those of rule 9, and every check forces Δ = 0. | Verifier: masked constants in each family check. Test: tamper with a nonzero dead-rank Δ per family (new). |
| The custom-1 map is injective, every unassigned or compressed word is rejected, and the epoch 1 words keep their encodings. | Test: decoder enumeration of all 1,024 `(funct7, funct3)` pairs (new); `crates/binary-jolt-arith/src/bytecode/mode.rs::tests::advice_codes_are_injective_across_families`, extended to the new blocks. |
| The record header holds every record type. | Type: the constant assertion in `crates/binary-jolt-verifier/src/format.rs::RecordBlock::write`, raised from `u8` to `u16` (P1). |
| The tracer's port buffers hold the widest port of every enabled code. | Type: the size assertions in `crates/binary-jolt-tracer/src/transpile/generate/segment/access.h` and the Rust constants (P3). Test: segment replay (new). |
| Every new phase draws its challenges after the values it tests are bound and is registered for grinding. | Verifier: phase registration in `crates/binary-jolt-verifier/src/grinding.rs::PlanEntry` and `crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseSite`. Test: transcript and grinding certificate tests (new). |
| The Keccak instance exponent stays in 9..=32. | Type: `MIN_LOG_INSTANCES` and `MAX_LOG_INSTANCES` of `crates/binary-jolt-keccak-gkr/src/shape.rs::Shape`. |
| The AES gate layout and the Keccak tiles are functions of the public capacities. | Verifier: it derives both from the record header (new). Test: layouts of the examples in [Xaes](#xaes) (new). |

### Non-Goals

- Ports wider than 32 words and batched calls: a later spec proposes them once guest
  measurements support them.
- The redesign of the M extension: it shares the epoch 2 bump but is specified separately.
- Changes to BitZ integer arithmetic.

## Evaluation

### Acceptance Criteria

Encoding and format:

- [ ] `FORMAT_EPOCH` is 2, and the epoch 2 bump also carries the M-extension change.
- [ ] A decoder test enumerates all 1,024 `(funct7, funct3)` pairs of custom-1 with zero
  register fields. With all add-ons enabled, 301 pairs decode to 301 distinct ADVICE
  values, 723 pairs are unassigned and 88 `funct7` rows have no assigned word. Disabling
  only Xclmul leaves 247 executable pairs and 95 rows without an executable pair. Its 777
  rejected pairs are the same 723 unassigned pairs and the 54 Xclmul words, which stay
  assigned but are disabled.
- [ ] Every compressed form and every word with a non-zero register field is rejected, and
  the word `0x0000102b` stays unassigned. For custom-1, the instruction decoder and the
  strict ELF path report an unknown word as a malformed image and a valid word of a
  disabled add-on as an illegal instruction. Under
  `crates/binary-jolt-isa/src/elf.rs::DecodeMode::DataHoles`, a test verifies that the
  rejected slots produce no instruction and that their bytes remain in memory.
- [ ] The epoch 1 Keccak arm rejects compressed forms.
- [ ] The ADVICE round trip holds for every active word, and the reverse lookup rejects the
  value 672, which the bit rearrangement alone would map to the word of 544.
- [ ] The record catalogue has 371 types, 54 of them Xclmul types. The number of declared
  types and each type identifier are encoded as u16 throughout the record header, the
  transcript packing, admission, indexing and continuation parsing. Capacities and live
  counts stay 32-bit, as `crates/binary-jolt-verifier/src/format.rs::RecordBlock::write`
  writes them today. The format tests exercise type identifiers and entry counts on both
  sides of 255/256.

Call semantics, each against a software reference and the cited standard's vectors:

- [ ] Xkeccak: the NIST example values for SHA3-256 and SHAKE256 (FIPS 202) through the
  block hash and the absorb with offset; Keccak-256 against the existing `Keccak256_64`
  call; every o in 0..7 and w in 2, 3, 4 of the block hash; every o in 1..7 of the absorb with offset; the four
  epoch 1 calls unchanged.
- [ ] Xsha2: the NIST example values for SHA-256, SHA-512 and SHA-384 (FIPS 180-4)
  through the update;
  every (o, w) of both derives; a derive whose D overlaps A; SHA-384 at w = 8 overwrites
  the 16 bytes after the digest.
- [ ] Xsha2, mixed widths: for each SHA variant, one proof combines the update and every
  derive width, including a derive whose D overlaps A. The test compares every written
  word with the reference and verifies that the words outside the destination keep their
  old values.
- [ ] Xblake: the RFC 7693 vectors for BLAKE2s-256 and BLAKE2b-512, including the final
  flag and the counter words; the official BLAKE3 test vectors through compress, parent and
  parent with ROOT.
- [ ] Xaes: the FIPS 197 example vectors for AES-128, AES-192 and AES-256, encryption and
  decryption; every n in 1..16 of the range in both modes against a software counter mode
  with the little-endian 32-bit counter, including a counter that wraps modulo 2^32.
- [ ] Xmem: A = D, A below D and A above D with overlap, for both calls; XOR at A = D clears
  the words and copy preserves them.
- [ ] Xclmul: every shape and mode against a reference carry-less product reduced modulo
  `y^{64n} + p`, with `p = 0`, a reducible modulus and the six low polynomials of
  [Xclmul](#xclmul); overlapping ports; dead and split spans; mixed codes in one proof.

Soundness rejections (`tamper` suite and per-family tests), each with the error it expects:

- [ ] For every family, the verifier rejects a flipped bit of Δ, a nonzero Δ on a dead
  rank, L greater than C, a record inconsistent with the live prefix, and an executed call
  with no live record or with an even number of them. With enough capacity, the verifier
  accepts three consistent live copies of one executed call.
- [ ] For each family with advice, the verifier rejects a corrupted constrained advice bit:
  an S-box inverse, a SHA-2 or BLAKE carry, a committed sum, a Keccak checkpoint bit, an
  unwritten SHA-2 feed-forward bit and an Xclmul quotient bit.
- [ ] Ports: misaligned, wrapping and out-of-range addresses, and an offset block whose
  extra word is out of range.
- [ ] Xkeccak: an altered tile output at a merge height; Xaes: an altered lane polynomial
  coefficient and an altered terminal value; Xmem: an altered pre-read claim; Xclmul: a
  quotient with its top bit set; Xblake: a flag word with a bit in 1..63 set.

Fixtures and benchmarks:

- [ ] The `proof_golden` fixtures, the compatibility golden file, the port-call fixtures
  and the fixtures of registered program keys are regenerated once, with the epoch bump.
- [ ] The grinding certificate covers every new phase, including the n Keccak merge
  phases and the Xclmul powers group.
- [ ] M2a is recorded before the AES lane count is frozen, and M2b before the SHA-2 and
  BLAKE segment length and the SHA-2 fallback are decided (see
  [Measurements owed](#measurements-owed)).
- [ ] M1 is recorded; no decision waits for it. M3 is recorded with a run that varies the
  number of Keccak calls at a fixed trace.
- [ ] The cost of the Xclmul member against the Xgf128 and Zbc records it replaces is
  measured before Xclmul lands.
- [ ] Each of the four hash-based signature guests of [Workloads](#workloads) is re-run
  with one signature and the new calls. The run records the fixture, configuration,
  revision, invocation, row count and the call count of each code. For FAEST, the same
  run data and inputs are published with the guest source or a reproducible guest
  artifact. Measured epoch 2 rows come only from a trace that executes the new
  instructions, and the count that replaces each call body by one row stays labelled as a
  projection.
- [ ] Paired runs of `crates/binary-jolt-bench-prod` report prove time and proof size of
  the existing benchmark programs before and after the format change. This spec sets no
  threshold for them (open).

### Testing Strategy

Each new test starts with `// keep: (x) <reason>` and uses the keep classes of the test
policy:

- **(a) public contract**: the semantics vectors per family, run through the tracer and
  through a whole proof, and the ELF, descriptor and segment replay behavior. The vectors
  are parameterized over (key, n, mode), (operation, n) and, for Xclmul, (n, m, mode), not
  enumerated per code.
- **(c) ground-truth invariant**: the decoder enumeration; ADVICE injectivity across all
  blocks; record bit counts of the generated circuits against the formulas of
  [Records and checks](#records-and-checks); the AES gate layout of the examples; valid
  odd coverage, such as three live copies of one call; agreement of mixed SHA-2 widths;
  the grinding calculations.
- **(d) wire and format compatibility**: the regenerated `proof_golden` fixtures; the
  16-bit record header; registration bytes of programs with each new add-on; the
  transcript order; wire round trips.
- **(e) soundness rejection**: the rejection cases of the acceptance criteria.

Epoch 2 changes both the proof bytes and the bytes of registered program keys: the epoch
is part of the key prefix (`crates/binary-jolt-verifier/src/key.rs::ProgramKey::to_bytes`
and `crates/binary-jolt-verifier/src/format.rs::write_prefix`), and the record header
widens. Both sets of fixtures are regenerated once, at the bump. The verifier, wire, tamper
and port-call suites keep passing, including
`crates/binary-jolt-verifier/src/format_tests.rs::record_block_rejects_bad_declarations`
and
`crates/binary-jolt-prover/src/stages/link/ports/tests/soundness.rs::port_bounds_reject_a_last_word_past_the_ram_domain`.
Whole-program proof tests run one at a time under `.config/nextest.toml`.

Each single-add-on configuration runs the checklist of P7 through ELF inputs and direct
descriptors. The CPU cases run for every enabled family. The `mock-cuda` suite must pass
whenever CUDA paths change, and once a CUDA path lands, its proof bytes are compared with
the CPU proof bytes. The CUDA kernels for the two new kernel kinds (bit layers and the
packed quadratic zero test) are open: this spec does not say whether they land with each
family or after. The Lean drift checks compare generated protocol tables; whether those
tables gain the new phases is open.

### Performance

Every number below carries a label: measured, derived or specified. Measured quantities are
traced event counts and elapsed times, and each says what was run. Counts inferred from
listings, shares, normalized timings, fits, hand estimates and model costs are derived.
Standards supply the specified parameters. For the lean runs, the estimates per committed
bit and per call divide by 256 times the rows required and by the next power of two of the
call count. The runs did not report the committed size or the padded call count directly.
The measured numbers come from tracer and prover runs on a development build that is not
part of this repository's history. The FAEST verifier guest is not in this repository.

In short, the SLH-DSA-SHA2-128s guest spends 97.6% of its 6,986,568 rows in a software
SHA-256 compression (rows measured, share derived). The Keccak guests store all 25 lanes
before each single-block permutation, and more than half the stores in each of the three
profiled Keccak runs write zero (derived). A FAEST-128s verifier runs 353,062,506 rows when
the AES and bulk memory operations are software functions and the wide binary-field
products are built from Xgf128 instructions (measured). With the new calls, a hand count of
the hash loops puts the SLH-DSA-SHA2-128s guest at about 21,000 rows, and the rows outside
those loops may exceed that (derived). The FAEST-128s trace projects to 1,334,177 rows when
each emulated call body, Xclmul included, costs one row and the caller instructions remain
(derived).

#### Workloads

**Signature guests.** Tracer runs of the four guests in
`crates/binary-jolt-prover/benches/guests/pq-sig`, one verified signature each, rows
including the claim digest and calls excluding it. The traces measure rows and calls. The
instruction classifications and the percentages are derived from the profiler's histograms
and listings.

| | leanXMSS | leanSPHINCS | SLH-DSA-SHAKE-128s | SLH-DSA-SHA2-128s |
|---|---:|---:|---:|---:|
| Rows today (measured) | 9,939 | 53,276 | 72,138 | 6,986,568 |
| Hash calls (measured) | 126 Keccak | 920 Keccak | 2,024 Keccak | 2,154 SHA-256 compressions in software |
| Share of rows in chain steps (derived) | 34.6% | 54.5% | 74.8% | 1.3% outside the compression |
| Stores other than `sp`-relative stores, share of rows (derived) | 32% | 43% | 70% | not measured |
| Rows remaining in scenario (a) (derived) | 30.3% | 18.0% | 17.7% | 0.74% |
| Rows with the new calls (derived by hand) | about 4,600 | about 14,400 | about 18,300 | about 21,000 |

Scenario (a) removes the block-building stores, the state loads and the lane assembly for
Keccak. For SHA-2 it replaces each compression with one row and removes selected
instructions of the chain step and of the node fold. The 37,545 rows at the other 93
compressions remain.

- The Keccak guests store all 25 lanes before each single-block permutation, because
  `KeccakF` permutes the state in place: per chain step 15 or 16 zero lanes, 5 to 7 lanes
  that do not change inside the loop, and 3 or 4 lanes of data. More than half the stores
  in each of the three profiled Keccak runs write zero (derived).
- In leanXMSS and leanSPHINCS, the shifts and ORs classified as block assembly take 26.5%
  and 26.9% of all rows (derived from the instruction histograms). Most of them move
  20-byte values by 16 bits; the class also includes address work.
- The SHA-2 guest spends 97.6% of its rows in the software compression (3,166 rows per
  call, derived). An `H` node has 143 or 144 further rows, of which 38 byte-swap the
  sibling (derived from the listing).
- No guest executes the two existing 64-byte hash calls. The profile has no category for
  copies; their share of rows is not measured.

**Loops with the new calls (derived).** The loops were written out instruction by
instruction and checked against listings of the two chain steps. No guest has been
rewritten.

| Loop | Current rows from listings and site averages | Projected rows by hand | Call and placement |
|---|---:|---:|---|
| SLH-DSA-SHAKE chain step | 31 | 4 to 5 | block hash `[0, 2]`, destination = lanes 6–7 of the block; one byte store of the hash address, the call, an increment and a branch |
| SLH-DSA-SHAKE node | 43–44 | 17 to 20 | block hash `[0, 2]`; two loads and two stores move the sibling to the other slot |
| lean chain step | 43 | 5 to 6 | block hash `[6, 3]`, destination = RAM words 6–8; one 4-byte store restores the padding byte and the three zero bytes that the third word overwrites |
| lean Merkle or FORS node | 72.5, 75.4, 83.5 (site averages) | 24 to 27 (averages of a left path of 21 or 24 rows and a right path of 27 or 30) | block hash `[6, 3]`; offset 6 puts the second value on a 4-byte boundary, and five 4-byte loads and stores move it without shifts |
| SLH-DSA-SHA2 chain step | 51 + 3,166 | 4 to 5 | SHA-256 derive `[2, 2]` from the midstate, destination inside the block |
| SLH-DSA-SHA2 node | 143–144 + 3,166 | 17 to 20 | SHA-256 derive `[2, 2]`; the digest is in byte order, which removes the byte swaps |

The absorb with offset removes the 16-bit packing of chain ends into the multi-block
buffers of the lean guests: 760 rows per leanXMSS signature and 1,302 per leanSPHINCS
signature (derived by hand), which the estimates in the first table include. For the SHA-2
guest, the 51,519 rows that remain in scenario (a) can exceed the estimate of 21,000.

**FAEST v3 small sets.** A guest verifies FAEST-128s, 192s and 256s
(specification v3.0) on the published known-answer vectors of the reference
implementation (tags v3.0.0 and v3.1.1), alone and in a batch, and rejects each after a
one-bit flip. The configuration is RV64IM with Zicclsm, Zbc, Xgf128 and Xkeccak (mask 31,
`crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL_ON`). The AES and bulk
calls of this spec are software functions with the call
convention of [Call rules](#call-rules), and a streaming trace counts executed rows and the
entries of each function. "Projected" replaces each call body by one row and keeps every
caller instruction. Rows are unpadded and per signature.

| Per signature | 128s | 192s | 256s |
|---|---:|---:|---:|
| Rows with the calls in software (measured) | 353,062,506 | 1,161,636,691 | 2,599,301,500 |
| Projected rows, first version of the guest (derived) | 7,655,379 | 22,880,087 | 51,029,676 |
| Projected rows, after optimizing the code around the calls (derived) | 2,257,158 | 6,895,171 | 14,604,302 |
| AES calls (measured) | 67,450 | 122,671 | 245,447 |
| AES blocks (measured) | 337,553 | 982,173 | 1,903,058 |
| Bulk XOR calls, words (measured) | 54,920, 617,792 | 89,035, 1,789,785 | 210,744, 3,534,475 |
| Bulk copy calls, words (measured) | 872, 13,080 | 1,308, 35,316 | 3,612, 63,210 |
| Keccak calls (measured) | 6,780 | 22,248 | 44,152 |
| Trace bits at 256 per row (derived from the optimized projection) | 578 M | 1,765 M | 3,739 M |
| AES record bits (derived at 124 bits per pointer, including the 26-bit chain of [Xaes](#xaes)) | 497.2 M | 1,630.7 M | 3,691.9 M |
| Bulk record bits (derived at 124 bits per pointer) | 61 M | 150 M | 310 M |

AES call counts from the specification with the maximum number of boundary seeds are
67,449, 122,670 and 245,447 (derived); the fixtures have 101, 161 and 225 boundary seeds.
AES lengths used: 2, 4 and 9 blocks (128s); 3, 6 and 15 (192s); 4, 8, 16 and 3 (256s,
whose 19-block stream splits). Stream pieces use XOR-write except the first of each small
VOLE. Bulk XOR widths used: 4, 6, 15 and 18 words (128s); 9, 27 and 30 (192s); 3, 6, 12 and
32 (256s). Measured bulk copy widths are 15 words on 128s, 27 on 192s, and 3 and 32 on
256s.

Where the optimized projected rows are. The counts are measured instructions outside the
emulated bodies, with one projected row per call in the remainder:

| Group | 128s | 192s | 256s |
|---|---:|---:|---:|
| Product of a 3λ-bit field element by a λ-bit value, one per opened leaf | 945,714 | 2,988,912 | 7,247,324 |
| Leaf loop and call setup | 271,436 | 493,552 | 740,025 |
| VOLE reconstruction (columns, masks, lift) | 465,050 | 978,607 | 2,299,039 |
| Base-field products and Horner steps | 61,920 | 1,294,015 | 2,415,825 |
| Commitment tree | 169,374 | 355,217 | 540,681 |
| Constraint evaluation | 110,381 | 443,644 | 672,102 |
| Keccak block preparation and squeeze | 72,195 | 55,283 | 99,097 |
| Calls, Keccak instructions and the rest | 161,088 | 285,941 | 590,209 |

The wide product takes 42, 73 and 118 rows per leaf with the Xgf128 instructions
(measured). The wide product and the base-field arithmetic account for 45%, 62% and 66% of
the optimized projected rows (derived). Without a
further call, a hand estimate puts the floor at 1.95 M, 6.0 M and 12.6 M rows (derived).
FAEST-128s hashes its leaf commitments with SHAKE128: 6,446 absorbs of 168 bytes, each the
existing `KeccakFXor` plus a four-word bulk XOR (measured). A rate-168 absorb would save
about 56 thousand rows on 128s (2.5%, derived) and none on 192s and 256s, which use
SHAKE256.

**FAEST with Xclmul.** Before the call, the leaf loop is 54, 85 and 130 instructions per
leaf including two calls; the product alone is 42, 73 and 118 rows and 15, 31 and 54
Xgf128 or Zbc records. On 192s and 256s a base-field product, a seven-term combination and
a Horner step take 47, 150, 33 and 71, 230, 51 rows (all measured).

Loops written out with the call (derived): an ascending leaf (AES, the product in
overwrite mode, one bulk XOR and the pointer steps) takes 13 rows. In a descending leaf the
AES call writes `x0 ‖ x1`, so that `x1` is already in the destination and an XOR-write
product finishes the leaf; a bulk copy saves `x0` (14 rows), or 2N scalar loads and stores
do (15, 17 and 19 rows), with N = λ/64. The slot stride of the Gray traversal stays 8, 16
and 16 words, and the allocation reserves N words before the first commitment. A Horner
step takes 6 rows, a combination 30 and 32, a base-field product at most 15 and 17.

| Scope | Rows in the projection above, without the unchanged leaf AES | Rows with the call | Saved | Net record-and-row bits saved, pointer width P = 124 (75) |
|---|---:|---:|---:|---:|
| 128s leaves, scalar save | 1,239,667 | 316,470 | 923,197 | 294 M (279 M) |
| 192s leaves and base field | 4,817,423 | 851,196 | 3,966,227 | 1,269 M (1,200 M) |
| 256s leaves and base field | 10,464,592 | 1,223,867 | 9,240,725 | 3,061 M (2,872 M) |

The 192s and 256s rows use the descending layout with a bulk copy. The guest keeps the
descending order across spans and restores the hidden commitment last, because the AES call
for the next higher index can overwrite its tail. Projected rows per signature: 1,333,961,
2,928,944 and 5,363,577, which is 40.9%, 57.5% and 63.3% below the optimized projection
(derived). The bit column is a nominal model: 256 bits per row, removed Xgf128, Zbc and
bulk records, added Xclmul and bulk records, at a common pointer width P, before padding.
For one signature per proof the padded trace length would halve on all three sets (2^22 to
2^21, 2^23 to 2^22, 2^24 to 2^23). The committed table then changes by 256 times the change
in `P_C·T` after joint placement, which these numbers do not determine and which must not
be added to the model column.

A second build of the guest calls Xclmul as a software function. Its software runs
measured 564,984,393, 2,308,283,956 and 5,553,867,403 rows per signature. Replacing each
emulated call body with one row and keeping the caller's jumps projects 1,334,177,
2,739,734 and 5,056,997 rows per signature, which is 40.9%, 60.3% and 65.4% below the
optimized projection. 128s is 216 rows from the derived figure above. 192s and 256s are
189,210 and 306,580 rows below it, because the guest stores reused operands with the
modulus word appended and needs no copy. Xclmul calls: 22,517, 83,239 and 112,817. No Zbc
instruction runs on any set and no Xgf128 instruction on 192s and 256s (20,533 remain on
128s, in the base field). Per leaf the loop is 15.06, 15.06 and 15.24 rows including two or
three calls. After the call, VOLE reconstruction is 35%, 36% and 45% of the rows, leaf call
setup 22%, 18% and 15%, and the commitment tree 13%, 13% and 11%. In this paragraph the
call and opcode counts are measured; the projections, differences, shares and per-leaf
averages are derived.

#### Cost per committed bit

Two estimates of the prover time per committed record bit, both scaled from one-thread
timings of a rate-1/16 auxiliary commitment to the rate-1/2 main commitment; neither is
measured:

| Case | First estimate | Second estimate |
|---|---:|---:|
| Record that adds commitment area | about 1.09 ns per bit | 1.32 ns per padded bit (1.04–1.70) |
| Record in spare columns of an existing sheet | 0.26 ns | 0.15–0.35 ns |

Derived from the timings measured so far: on the lean guests, at one thread, without proof
of work, on the four inputs with at least 1,024 padded calls, commitment plus opening takes
0.99 to 1.26 ns per committed bit averaged over the whole trace. This is not the marginal
price of a record bit.

The planner's cost model weighs a cell of an added sheet 23.6 times an inside bit
(`crates/binary-jolt-arith/src/family/planner.rs::SHEET_CELL_WEIGHT` and
`crates/binary-jolt-arith/src/family/planner.rs::INSIDE_BIT_WEIGHT`); it is a model, not a
measured cost.

#### Measurements owed

- **M1, price per committed record bit.** Fix the trace and vary the record width or
  count: within one sheet, across the first added sheet and across a doubling. Record the
  spans for placement, encoding and hashing, opening by level, cycle reduction, column
  continuation and gather separately, at one thread and at the default thread count. No
  decision of this spec waits for M1; it serves forecasts and the reopening rule of
  [Alternatives Considered](#alternatives-considered).
- **M2, kernels.** (a) The flat AES kernel at 8, 16 and 32 lanes with full key schedules,
  counters and mixed capacities, and the verifier, to freeze the lane count. (b) The
  carry-segment scans and transposes for SHA-256 and BLAKE2s at four and eight bits, to
  freeze the segment length and decide the SHA-2 fallback. (c) Optional: a byte-wire AES
  prototype for the reopening rule.
- **M3, one Keccak call against one trace row.** Not settled. The numbers are derived from
  timings of the lean guests without proof of work. On the four inputs with at least 1,024
  padded calls at one thread, the Keccak span time per padded call is 9 to 15 times the
  remaining time per padded row (about 21 on the smallest input). Estimates from total
  prove time give 150 rows per call at one thread and 24 at eight from paired inputs, and
  183 and 27 from fits over five inputs; they attribute every other difference between the
  two lean schemes to the calls. A run that varies the number of calls at a fixed trace is owed.
- **Xclmul cost.** The prover and verifier cost of the Xclmul member (operands at α across
  ranks, the gathers with the `α^b` table, grinding, the planner's sheets) against the
  Xgf128 and Zbc records it replaces.
- **AES verifier.** One count puts the verifier at 6,800 to 9,300 field multiplications
  for a FAEST proof (derived), on the condition that a 64-bit word weight vector is
  contracted once per source kind and scaled per tile (a word-table variant next to
  `crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::OmegaTensor::word_window`,
  whose `MAX_TERMS = 64` the per-bit decomposition would exceed). A second count did not
  get below 20,000 without that contraction (derived). M2 measures it.
- **Not measured.** The marginal price of a record bit in spare columns against an added
  sheet, and the cost of placing wide rectangles in words that hold indicator bits.

## Design

### Architecture

#### Call rules

These rules hold for every port call of this spec. They extend the port calls of epoch 1.

1. **Addresses in fixed registers, data in RAM.** A port call takes aligned byte addresses
   from `x10`, `x11`, `x12` for ports A, B and D (`PortCall::ROW_OPERANDS` in
   `crates/binary-jolt-isa/src/ports.rs::PortCall`). The instruction's register fields are
   zero. No call writes a register or carries data in one. A call with ports A and D only
   uses `x10` and `x12`.
2. **One writer and a pre-cycle snapshot.** Every read sees RAM before the cycle, also when
   D overlaps another port. A call writes through one port. The record commits the XOR
   increment Δ of every written word, and the write history includes Δ once.
3. **Overwrite and XOR-write.** An overwrite `D ← v` reads the old destination and binds
   `Δ = old_D XOR v`. An XOR-write `D ^= v` binds `Δ = v`. An XOR-write port has a stored
   increment and writer status, no old-word role, no post-state role and no output
   residual. The verifier skips the access term for it and keeps the address bounds and
   both write-address terms, including the protected-address term. The verifier checks Δ
   of an XOR-write on all ranks, not only on live ones. XOR-write is admitted for AES
   encryption, bulk XOR and Xclmul. BLAKE2 update is an overwrite: it reads `h` and binds
   `Δ = v_lo XOR v_hi`.
4. **Caller-chosen destination** for block hashes, derives, BLAKE3, AES and Xclmul. SHA-2
   and BLAKE2 updates work in place.
5. **Written widths.** A truncated digest writes whole words.
6. **Fixed byte offset on the block port.** The operation code fixes `o` in 0..7. The
   register holds an aligned address, and the logical block starts `o` bytes after it. In
   the verifier's transpose, logical block bit i goes to word and bit `divmod(8o + i, 64)`.
   The offset adds no committed bit and no selector degree. When `o ≠ 0` the port reads one
   more word.
7. **Port bounds.** For each active port the proof shows that the register equals the
   lowest address plus 8·base without wrap, that it is aligned, and that
   `base + words − 1 < K_ram`, counting the extra word of an offset block. No port exceeds
   32 words. `crates/binary-jolt-verifier/src/stages/link/record.rs::MAX_RECORD_SLOTS`
   sets the five-slot limit, and
   `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily::check`,
   `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::MAX_WORD_LANE_BITS`
   and `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::ColumnLayout` hold
   matching limits. A call
   uses `⌈log2(widest port)⌉` lane variables and a common stride at least the widest port.
   SHA-2 blocks with an offset (9 or 17 words) take one more lane variable than without.
8. **Public operation codes, no committed flags.** Each code c has a public capacity C, a
   public live count L with `0 ≤ L ≤ C`, and a rank range. The sorted list of admitted
   codes with their capacities, counts and ranges is bound before any challenge. For each
   code with C > 0 the proof binds:
   - one-hot digits of every cycle and base pointer chunk on live ranks, and pointer values
     zero on dead ranks;
   - on each live copy: the used registers, `Advice = 1`, the full `Imm` (the ADVICE
     code), `Store = Inc = 0` and the bytecode controls;
   - membership of every code in the coverage check, and the count identity
     `Σ_g s(g)·[σ(g) = j] = Advice(j)` over all families, also when a new family is empty.

   Coverage is odd multiplicity, as for the epoch 1 families. Copies of one call read the
   same earlier history and compute the same Δ. An odd number of copies therefore
   contributes one increment, and induction over cycles then gives execution. A code with
   C = 0 is omitted and has L = 0; coverage then excludes any executed row of that code. A code with C > 0
   and L = 0 runs the dead-rank checks, and its native tiles are allocated from C. An
   occupied code has a cost: `popcount(L)` live tiles, `popcount(C)` storage spans, its own
   pointer, bound and link work, and for AES one native tile of at least 32 ranks per block
   and per rank tile. Guest libraries should use arbitrary lengths for fixed-width hot
   loops and decompose variable-length calls into a few lengths.
9. **Dead ranks.** With `s = [rank < L]`, the following sources are multiplied by `s`
   before multilinear extension, and nothing else is:
   - every function: each pre-call RAM read;
   - AES: the round constants Rcon, the affine offsets 0x63 of the S-box and 0x05 of its
     inverse, and the counter increment `j·s`;
   - SHA-2: the round constants `K_t`, each inserted unit, and the constant in each
     complemented bit (`x_i XOR s`);
   - BLAKE: the IV words, the control words and the constants; in BLAKE3 parent mode also
     the IV used as key, the length 64 and the flags 4 or 12.

   Not masked: Δ, committed advice, the field coefficient ξ of the AES gates (including the
   ξ in the counter gates), the rotations and message permutations, and Keccak's round
   constants. Keccak masks the whole initial state, including the delimiter bits that the
   two epoch 1 short calls insert (6 or 1 in lane 8 and bit 63 of lane 16,
   `crates/binary-jolt-arith/src/keccak.rs::KeccakCallExt`), and uses the public dead
   states of [Xkeccak](#xkeccak). With these rules each function maps the all-zero input
   to the all-zero output on a dead rank (Keccak: to the public value `f(0)`), and the
   equations force Δ = 0.

#### Calls and semantics

Words are 64-bit RAM words; w is the number of written words.

##### Xkeccak calls

The four epoch 1 calls keep their semantics (`KeccakF`, `KeccakFXor`, `Sha3_256_64` and
`Keccak256_64` in `crates/binary-jolt-isa/src/keccak.rs::KeccakCall`). In epoch 2 they
become public codes like the new calls, and the two committed flags of today's Keccak
records go, so that all Keccak records enter one proof.

| New call | Ports | Semantics |
|---|---|---|
| block hash `[o, w]`, o in 0..7, w in 2, 3, 4 | A[17, or 18 if o ≠ 0] read; D[w] overwrite | The state is the 136 bytes that start `o` bytes after A, followed by 64 zero bytes. `D[0..w) ← first w lanes of Keccak-f(state)`. The guest writes the padding bytes into the block. |
| absorb with offset `[o]`, o in 1..7 | A[25] read and overwrite; B[18] read | `A ← Keccak-f(A XOR (block ‖ 64 zero bytes))`, where the block is the 136 bytes that start `o` bytes after B. For o = 0 this is the existing `KeccakFXor`. |

The absorb with offset serves a multi-block hash whose payload follows a header that is
not a multiple of eight bytes: the guest keeps the payload word-aligned in RAM, and the
call reads each block at the same offset. It uses rule 6 on port B and the existing proof
of `KeccakFXor`, and adds no committed bit. Rate 136 covers SHAKE256 and SHA3-256
(FIPS 202) and Keccak-256 (the padding of the original Keccak submission).

##### Xsha2 calls

State and block bytes are big-endian as in FIPS 180-4; the first `w` words of the state in
RAM are the first `8w` digest bytes.

| Call | Ports | Semantics |
|---|---|---|
| SHA-256 update | A[4] read and overwrite; B[8] read | `state ← compress(state, block)` |
| SHA-512 update | A[8] read and overwrite; B[16] read | the same |
| SHA-256 derive `[o, w]`, w in 2, 3, 4 | A[4] read; B[8, +1 if o ≠ 0] read; D[w] overwrite | `D[0..w) ← first w words of compress(A, block)`; A is unchanged unless D aliases it |
| SHA-512 derive `[o, w]`, w in 3, 4, 8 | A[8] read; B[16, +1 if o ≠ 0] read; D[w] overwrite | the same |

SHA-256 widths serve 16-, 24- and 32-byte digests; SHA-512 widths serve 24-, 32- and
64-byte digests. A SHA-384 caller uses w = 8, which also overwrites the 16 bytes after the
48-byte digest. Derive preserves the midstate when D is disjoint from A, which serves the
hot pattern of SLH-DSA-SHA2: many compressions from one precomputed midstate. Offset
`o = 2` aligns the payload after the 22-byte compressed address of FIPS 205.

##### Xblake calls

Words are little-endian. The guest does padding, parameter blocks and tree structure.

| Call | Ports | Semantics |
|---|---|---|
| BLAKE2s update | A[4] read and overwrite; B[10] read | B is 8 block words, one counter word and one flag word; bit 0 of the flag word is the final-block flag, and a linear check forces bits 1–63 to zero |
| BLAKE2b update | A[8] read and overwrite; B[19] read | 16 block words, two counter words and one flag word with the same check; 12 rounds |
| BLAKE3 compress | A[4] read; B[10] read; D[4] overwrite | B is 8 block words, a counter word, and a word with the block length in its low 32 bits and the flags in its high 32 bits; D receives the first 32 output bytes |
| BLAKE3 parent, and parent with ROOT | A[4], B[4] read; D[4] overwrite | children at A and B, key words = IV, counter 0, length 64, flags 4 or 12 |

One code is reserved for BLAKE3 compress with a 64-byte output (D[8]); the decoder rejects
it until a guest needs it.

##### Xaes calls

| Call | Ports | Semantics |
|---|---|---|
| AES-128/192/256 range, n in 1..16, overwrite | A[2, 3 or 4] read; B[2] read; D[2n] overwrite | block j of D ← `Enc_K(X_j)`; `X_j` is the block at B with the little-endian 32-bit word in bytes 0–3 replaced by that word plus j modulo 2^32, bytes 4–15 unchanged, and `X_0` is the block unchanged |
| the same, XOR-write | A, B as above; D[2n] XOR-write | block j of D ^= `Enc_K(X_j)` |
| AES-128/192/256 decrypt one block | A read; B[2] read; D[2] overwrite | `D ← Dec_K(block at B)` |

The key is the raw key, and every call recomputes the key schedule. The counter rule is
that of FAEST v3. A big-endian counter on bytes 12–15 (GCM) is not admitted; a GCM guest
uses n = 1. The set is a counter-mode keystream of n blocks up to the 32-word port limit.
It gives FAEST-128s (2, 4, 9 blocks), FAEST-192s (3, 6, 15) and the three EM variants
their exact lengths; FAEST-256s needs 19 blocks and splits once into 16 + 3.

##### Xmem calls

| Call | Ports | Semantics |
|---|---|---|
| bulk XOR, n in 2..32 | A[n] read; D[n] XOR-write | `D[i] ^= A[i]` |
| bulk copy, n in 2..32 | A[n] read; D[n] overwrite | `D[i] ← A[i]` with the pre-cycle snapshot (the behaviour of `memmove`) |

Neither call has a circuit; [Bulk XOR and copy](#bulk-xor-and-copy) gives the zero test.
n = 1 is excluded. At 124 bits per pointer, the excluded one-word call would cost 256 trace
bits and 3 × 124 + 64 = 436 record bits (derived). A one-word copy replaces two rows (load,
store) and a one-word XOR replaces four (two loads, XOR, store). The copy loses and the
XOR gains little. The profile of the signature guests did not count copies, and the length
at which a copy call wins is not measured. The copy call is admitted for general `memcpy`
and `memmove` of aligned words, not for those guests.

##### Xclmul calls

Polynomials are over F_2 in the variable y. A value of w words is the polynomial whose
coefficient of `y^{64ℓ+b}` is bit b of word ℓ (little-endian words, constant term in
bit 0).

| Port | Register | Words | Role |
|---|---|---|---|
| A | x10 | n + 1 | read. Words 0..n−1 are `A(y)`; word n is the low polynomial `p(y)`, of degree below 64 |
| B | x11 | m | read. `B(y)` |
| D | x12 | n | overwrite or XOR-write |

With `M(y) = y^{64n} + p(y)` and `R = A·B mod M`, overwrite sets `D ← R` and XOR-write sets
`D ← D ⊕ R`. Because M is monic of degree 64n for every `p`, R is defined for every input,
including `p = 0` (the low n words of the product) and a reducible M. Reads see memory
before the cycle, and the three ports may overlap in any way (rules 2 and 3).

Admitted shapes, both modes, 54 codes:

- square: `n = m` for n from 2 to 16 (128 to 1,024 bits), 30 codes;
- rectangular: `n = k·m` for k in {2, 3, 4} and m in {1, 2, 3, 4}, 24 codes.

The call covers arithmetic in `F_2[y]/(y^{64n} + p)` with a one-word `p`: the binary
fields of 128, 192, 256, 384, 576 and 768 bits with the low polynomials 0x87, 0x87, 0x425,
0x100d, 0x2019 and 0xa0011 that the FAEST guest uses, products of a field element by a
shorter polynomial, and folding steps that reduce modulo such an M. It does not cover
moduli whose low part exceeds one word (POLYVAL's), field sizes that are not a multiple of
64 bits without a conversion and a final fold in the guest (the NIST binary curves), or
cyclic rings (BIKE, HQC). Those moduli need additional guest work. The unreduced product
`D[n+m] ← A[n] ⊗ B[m]` is reserved, with its codes, until a guest shows a net gain from it;
every measured use reduces.

#### Encodings

Epoch 1 uses custom-0 (opcode 0x0b): `funct7` 0x60 is Xgf128, 0x61 is Xkeccak (four
words, `funct3` 0 to 3) and 0x62–0x65 belongs to Xbigint (16 moduli with two operations,
of which five moduli are assigned). These words keep their encodings. 0x66–0x6f stays
unassigned and rejected, as today, and is left for Xbigint and Xgf128. On custom-0,
`crates/binary-jolt-isa/src/port_fixture.rs::PortFixture::decode_instruction` intercepts
`funct7` 0x70–0x7f, and only 0x70 with `funct3 = 0` can select the optional scalar
fixture. This spec leaves that range alone.

Every word that epoch 2 adds is on custom-1 (opcode 0x2b), which no Binary Jolt add-on
uses today. The word is `(funct7 << 25) | (funct3 << 12) | 0x2b` with all register fields
zero. With `g = funct7 div 16` and `q = funct7 mod 16`, g is the ADVICE block of the
extension, and the operation code is

`ADVICE = 256·g + 8·q + funct3`,

which is a rearrangement of the word's bits and needs no table. The inverse is
`funct7 = 16·(ADVICE div 256) + (ADVICE div 8) mod 16` and `funct3 = ADVICE mod 8`. The
inverse discards bit 7 of the index within the block (672 would otherwise decode as 544).
A reverse lookup therefore first checks the full ADVICE value against the table.

| funct7 | Extension (block g) | q and funct3 | Operation | Index within the block |
|---|---|---|---|---|
| 0x02–0x05 | Xclmul (0) | `n = m = 1 + 4j + r`, with `j = funct7 − 2`, `r = funct3 div 2`, mode `funct3 mod 2`; `n = 1` (0x02, `funct3` 0, 1) rejected | square product | 18–47 |
| 0x06–0x08 | Xclmul (0) | `m = 1 + r`, `n = (j − 2)·m`, same j, r and mode | rectangular product | 48–71 |
| 0x24–0x26 | Xkeccak (2) | `q = 4 + (w − 2)`, `funct3 = o` | block hash `[o, w]`, w = 2, 3, 4 | 32–55 |
| 0x27 | Xkeccak (2) | `q = 7`, `funct3 = o`, o in 1..7 | absorb with offset | 57–63 |
| 0x40–0x42 | Xsha2 (4) | `q = w − 2`, `funct3 = o` | SHA-256 derive, w = 2, 3, 4 | 0–23 |
| 0x43–0x45 | Xsha2 (4) | `q = 3 + k`, `funct3 = o` | SHA-512 derive, w = 3, 4, 8 (k = 0, 1, 2) | 24–47 |
| 0x46 | Xsha2 (4) | `funct3` = 0, 1 | SHA-256 update, SHA-512 update | 48, 49 |
| 0x50 | Xblake (5) | `funct3` = 0…4 | BLAKE2s update, BLAKE2b update, BLAKE3 compress, parent, parent ROOT | 0–4 |
| 0x60–0x6c | Xaes (6) | `8·q + funct3 = i`, i in 0..=98 | AES call i | 0–98 |
| 0x70–0x73 | Xmem (7) | `8·q + funct3 = n − 1` | bulk XOR, n in 2..32 | 1–31 |
| 0x74–0x77 | Xmem (7) | `8·(q − 4) + funct3 = n − 1` | bulk copy, n in 2..32 | 33–63 |

For both Xclmul shapes, an even `funct3` selects overwrite (mode 0) and an odd `funct3`
selects XOR-write (mode 1). For example, at `funct7 = 0x02`, `funct3 = 2` overwrites D with
a 128-bit result (ADVICE 18), and `funct3 = 3` XORs the same result into D (ADVICE 19).

The AES index is `i = 2·(16·k + n − 1) + mode` for key index k (0, 1, 2 for AES-128,
AES-192, AES-256), length n, and mode 0 for overwrite and 1 for XOR-write; i = 96, 97, 98
are single-block decryption in key order. The new Keccak calls take block 2 indices 32–55
and 57–63. Indices 0–3 of block 2 are the epoch 1 calls, whose words stay on custom-0, and
custom-1 0x20–0x23 is left unassigned to mirror them. Block 0 holds the M codes (ADVICE
0–12) and the Zbc codes (13–15) of `crates/binary-jolt-arith/src/bytecode/mode.rs::Mode`;
Xclmul takes indices 18–71 above them. 192×192 and 256×256 are `0x02` with `funct3` 4, 5
and 6, 7; the FAEST leaf products 384×128, 576×192 and 768×256 are `0x07` with `funct3`
2, 3, then 4, 5, then 6, 7. `funct7` 0x09–0x0f is rejected, and its 54 codes (ADVICE
74–127; 0x09 with `funct3` 0, 1 stays rejected) are reserved for the unreduced product.

Rejected on custom-1: `funct7` 0x00 and 0x01; 0x02 with `funct3` 0 or 1 (n = 1); 0x27
with `funct3 = 0` (offset 0 is the
existing `KeccakFXor` on custom-0); 0x46 with `funct3` 2–7; 0x50 with `funct3` 5–7 (5 is
reserved for the BLAKE3 64-byte output); 0x6c with `funct3` 3–7; 0x70 and 0x74 with
`funct3 = 0` (n = 1); every word in an unused `funct7` row; compressed forms; non-zero
register fields; and the codes of a disabled add-on. In the instruction decoder and the
strict ELF path, an unknown word is a malformed image and a valid word of a disabled add-on
is an illegal instruction. An extension enables its
own words only. With every add-on enabled, 301 words decode to 301 distinct ADVICE values,
723 `(funct7, funct3)` pairs are unassigned and 88 `funct7` rows have no assigned word
(derived by enumeration). Disabling only Xclmul leaves 247 executable words and 95 rows
without an executable word. Its 777 rejected pairs are the same 723 unassigned pairs and
the 54 Xclmul words, which keep their assignment. Admission in both directions uses the
union. The
decoder tells the Xclmul port codes from the scalar codes of block 0 by the full ADVICE
value.

Each extension has unassigned `funct7` rows next to its own: 8 for Xkeccak, 9 for Xsha2,
15 for Xblake, 3 for Xaes and 8 for Xmem. A custom-1 word is rejected today in every
Binary Jolt profile, because the fallback decoder classifies it as an inline instruction,
which the base profiles do not admit. No production guest or tool emits one. One negative
test builds `0x0000102b`
(`scripts/tests/test_recover_ecdsa_build.py::CheckRv64imTests`), and in this map that word
stays unassigned.

#### Records and checks

Every record holds the pointers of rule 8, the Δ of each written word and the advice of its
check. The circuits go into one layered-circuit library with a versioned descriptor per
function. The prover needs two kernels: bit layers (SHA-2, BLAKE and Keccak) and the
packed quadratic zero test (AES).

##### Xkeccak

All Keccak records, of the epoch 1 and the new codes, enter one Keccak-f proof, a bit-layer
GKR.

1. **Tiles.** The verifier chooses aligned tiles deterministically from the capacities, by
   descending size, then code and local start. A capacity may be split into spans; a span
   that starts at local rank a uses `s = [a + g < L]`. The instance exponent n satisfies
   9 ≤ n ≤ 32 (`crates/binary-jolt-keccak-gkr/src/shape.rs::Shape`).
2. **Dead ranks and gaps.** Inside a capacity, a dead rank has initial state 0, a committed
   middle checkpoint equal to the public `f_12(0)`, and written lanes that the verifier
   tests against `s·old_D XOR Δ XOR (1 + s)·f(0)`, which forces Δ = 0. A gap outside every
   capacity supplies 0, `f_12(0)` and `f(0)` publicly, with no RAM and no cells.
3. **Merge of unequal tiles.** At height h the prover sends the 25-lane output vector of
   every tile of that height at the point `r[:h]`, in offset order, before `r_h` is drawn.
   The verifier interpolates `(1 + r_h)·left + r_h·right`. A single tile of height n needs
   no draw. The root is bound before the native segment and lane tests. The verifier tests
   the written lanes of each tile with independent coefficients per tile and authenticates
   them as for AES. The offset weights and the gap checkpoint mass enter both native
   openings.
4. **Phases.** Every height absorbs a framed marker, also when it has no tile, so that the
   n draws are n separate phases. The grinding certificate registers them; the entry for
   one double point is not reused. Where one coordinate tests both the checkpoint and the
   output, the budget is two per coordinate.

The block hash reads its block through rule 6 and writes w lanes. The verifier tests only
the written lanes against the destination. The two-partition parser, the flags and the
split inventory (`crates/binary-jolt-verifier/src/stages/link/keccak.rs::SplitTargets` and
`crates/binary-jolt-verifier/src/stages/link/keccak.rs::Routing`) are replaced.

Error for one bad written tile of height h: at most `h/Q` that its discrepancy vanishes at
the local point, `1/Q` for the batch of written lanes, and `(n − h)/Q` for the merges above
it, in total `(n + 1)/Q` with `Q = 2^128`; plus up to `n/Q` for the checkpoint identity, and
the native segment, lane, product, GKR, source and opening losses, which are unchanged
(derived).

##### Xsha2

The record commits `a'` for every round, W from round 16, and for each round the carries
into bit positions 4, 8, …, m−4 of the addition that derives `e'` (m is the word size, 32
or 64).

- `e' = a' + d − Σ0(a) − Maj(a, b, c)`: a first carry-save adder takes `a'`, d and the
  complement of Σ0; a second takes its outputs and the complement of Maj; one unit goes
  into each vacant low bit. The four-bit segments ripple three steps, which gives every sum
  bit by depth five; the boundary carries are checked at depth six.
- The forward equation `e' = d + H + Σ1(e) + Ch + K_t + W_t` and the schedule equation
  `W_t = σ1(W_{t−2}) + W_{t−7} + σ0(W_{t−15}) + W_{t−16}` are checked on those wires, depth
  ten in total. Induction over W and then over rounds fixes `e'` and `a'` uniquely.

| Function | Rounds R (FIPS 180-4) | Advice bits `(2R−16)m + R(m/4−1)` (derived) | Product slots (derived) | Depth |
|---|---:|---:|---:|---:|
| SHA-256 | 64 | 4,032 | 24,504 | 10 |
| SHA-512 | 80 | 10,416 | 62,936 | 10 |

**Mixed widths.** Calls with different written widths share one proof, and the final `e`
words are derived wires that a public width mask cannot reach at the source. Every SHA-2
record therefore carries all eight feed-forward sum words. The written words are bound to
the destination as `s·old_D XOR Δ`; the remaining words are advice bits with no port. The
public code selects, before extension, which words come from the destination and which
from advice. The circuit is the same for every width, and the eight checked sums determine
the advice words uniquely. The extra advice is 128, 64 and 0 bits for SHA-256 at w = 2, 3,
4, and 320, 256 and 0 bits for SHA-512 at w = 3, 4, 8, so that Δ and these words together
always occupy 8m bits. The slot count is the full count of the table for every width; the
advice bits of the table include neither these words nor Δ. For update the destination is
A and all eight words are written. For a derive whose D overlaps A, both ports use the
pre-cycle view and only the first w words are written.

The implementation generates the circuits, and the stream order, residual list, layer
widths and transpose are frozen from the generated netlist. The soundness error and the
grinding charge of the SHA-2 and BLAKE phases follow from those layer widths and degrees;
this spec does not state them (open).

##### Xblake

The record commits both `a` sums of every G and the carries into positions 4, 8, …, m−4
of each `c` sum. Each d is a rotation of the previous d XOR the corresponding a. For each
`c` index, bit i after update t is the initial bit XOR the prefix through t of
`d_u[i] XOR carry_u[i]`; one majority per bit gives the next carry. b follows by XOR and
rotation, and both three-input `a` sums of each G are checked. In chronological order of
the G calls, the prior state and the message fix each value, which removes the apparent
circularity.

| Function | G calls (specified: RFC 7693, BLAKE3) | Advice bits (derived) | Product slots (derived) | Depth |
|---|---:|---:|---:|---:|
| BLAKE2s | 80 | 6,240 | 14,720 | 5 |
| BLAKE2b | 96 | 15,168 | 36,096 | 5 |
| BLAKE3 | 56 | 4,368 | 10,304 | 5 |

The flag word of a BLAKE2 update enters a linear check that forces its bits 1–63 to zero.

##### Xaes

**Fields.** F is the proof field GF(2^128) in the GHASH basis with generator X. E is its
subfield GF(2^8), and α in E is a root of the AES polynomial; byte bits embed by the
powers `α^0 … α^7`. The gate coefficient is ξ = X, which is outside E.

**Inverse check.** For each S-box with input x and committed inverse byte y, the gate has
`U = x²`, `V = y`, `W = x`, `Z = y²` and requires `H = U·V + W + ξ(W·Z + V) = 0`. Both
`x²y + x` and `xy² + y` are in E on Boolean indices, and 1 and ξ are independent over E;
both therefore vanish. Then `y = x^{-1}` for `x ≠ 0` and `y = 0` for `x = 0`. U and Z are
formed from the squared basis columns before extension.

**Rounds.** Starting from plaintext XOR `K_0`, the committed inverse, the affine map,
ShiftRows, MixColumns and the key addition determine the inputs of rounds 1 to R−1. The
final round omits MixColumns, and its inverse bytes are not committed: they equal
`A_s^{-1}(InvShiftRows(ciphertext XOR K_R))`, where `A_s` is the S-box affine map with
offset `s·0x63` and `A_s^{-1}` has offset `s·0x05`. Every map is a bijection, including the
inverse extended by zero.

| Operation | Plaintext | Ciphertext |
|---|---|---|
| Range overwrite | `X_j` | `D_j XOR Δ_j` |
| Range XOR-write | `X_j` | `Δ_j` |
| Decrypt | `D XOR Δ` | `X` |

K, X and D are the masked pre-cycle key, input and old destination. On a dead rank the
round keys and counters are zero by induction; the first two rows give
`Δ_j = E_0(0, 0) = 0`, and the third gives `E_0(0, Δ) = 0`, hence Δ = 0 by injectivity.

**Key schedule.** With Nk = 4, 6, 8 key words, word i is word i−Nk XOR the transformed word
i−1: at multiples of Nk rotate one byte, substitute and add the masked Rcon; AES-256 also
substitutes at i ≡ 4 mod 8; otherwise copy (FIPS 197). This gives K = 40, 32 and 52
substitutions. Round r consumes words 4r to 4r+3.

**Counter, base form.** For block j ≥ 1 the record commits bits `z_1 … z_31` of the sum
`z = a + d mod 2^32`, where a is the masked low word of the block at B and `d = j·s`. With
`c = z XOR a XOR d`, `c_0 = 0` and `z_0 = a_0 XOR d_0`, gates i = 0..30 check
`c_{i+1} = Maj(a_i, d_i, c_i)` through `(u + ξ, V, W, 0)` with `u = z_i XOR d_i`,
`V = z_i XOR a_i`, `W = c_i XOR c_{i+1}`. The sum z is wired into bytes 0–3 of `X_j`, least
significant byte first.

**Counter, short form.** It replaces the base form for every call with b ≥ 2 blocks.
Because j < 16, bits 4–31 of d are zero.

- Per call the record commits a chain `h_6 … h_31` (26 bits) with `h_5 = a_4`, checked by
  the 26 gates `(a_i + ξ, h_i, h_{i+1}, 0)` for i = 5..30. Hence `h_i = a_4·a_5⋯a_{i−1}`.
- Per block j ≥ 1 the record commits `z_1 … z_31` as before. The base gates for i = 0..3
  check the carries of bits 0–3. Since `d_4 = 0`, gate 3 fixes `c_4 = z_4 XOR a_4`.
- For i ≥ 4 the carry out of bit i is `a_i·c_i`, which gives `c_i = c_4·h_i` for
  i = 5..31. Four gates check this: for each bit group 5–12, 13–20, 21–28 and 29–31, with
  the group's bits on successive powers of α and the last group zero-filled,
  `(c_4 + ξ, emb(h), emb(z XOR a), 0)`, that is `c_4·emb(h) = emb(z XOR a)` in E.

Given a and d, the chain and then z are unique, and the equations hold exactly for
`z = a + d mod 2^32` with `d = j·s`. On a dead rank a = d = 0 forces h = z = 0. Block 0 uses
the block at B directly. Per block this is 8 gates in place of 31, plus 26 chain gates per
call: with `S = 16Rb + K`, a call has `S + 26 + 8(b−1)` gates for b ≥ 2. The short form has
fewer gates from b = 3 (at b = 2 it has 34 against 31).

**Record bits** for b blocks, with four five-bit chunks per pointer as the example:
`496 + 128·R·b + 8K + 31(b−1) + 26·[b ≥ 2]`, with (R, K) = (10, 40), (12, 32), (14, 52).
Single block: 2,096, 2,288 and 2,704 bits. AES-256 with 16 blocks: 30,075 bits (derived).

**Lanes.** Each rank tile has at least 32 ranks. The five low rank variables are the lane
variables. The prover interpolates the four tables at the byte points emb(0) … emb(31) and
sends the 63 coefficients of the lane polynomial P of degree at most 62. The verifier
checks `Σ_i eq(τ[:5], i)·P(emb(i)) = 0`, then draws u uniformly in F.

**Lane polynomial and reductions.** Write the residual point as `τ = (τ_low, r)`, with
`τ_low = τ[:5]` on the lane variables and r on the `n − 5` high variables. Let `e_i` be the
Lagrange basis on the 32 byte points `emb(0) … emb(31)`. For each table D in (U, V, W, Z)
and each high index q, let `B_q(D, T) = Σ_i e_i(T)·D[32q + i]`. The prover sends the
coefficients of

`P(T) = Σ_q eq(r, q)·H(B_q(U, T), B_q(V, T), B_q(W, T), B_q(Z, T))`,

constant term first. After the lane check the verifier sets `ν_i = e_i(u)` and starts the
high rounds from the claim `P(u)`.

- **High rounds.** Each of the `n − 5` rounds binds one high variable `j`. The round omits
  the current equality factor: the prover sends the linear and quadratic coefficients of
  the quadratic cofactor `φ_j`, and the verifier recovers its constant term from the
  current claim v so that `v = (1 + r_j)·φ_j(0) + r_j·φ_j(1)` holds. The verifier then
  draws a fresh challenge and continues with `φ_j` at that challenge. It never multiplies
  the next claim by the dropped equality prefix.
- **Terminal.** At the high point p the prover sends the four evaluations of `B_q(D, u)`,
  extended in q to p, in the order U, V, W, Z. The verifier checks that H of these four
  values equals the current claim and absorbs all four. It then draws four independent
  coefficients β and continues with the dot product of β with the four values.
- **Low rounds.** For lane i let `F_i = Σ_D β_D Σ_q eq(p, q)·D[32q + i]`. The five low
  rounds are ordinary quadratic rounds on the product of the separate multilinear
  extensions of ν and F. The prover sends the constant and quadratic coefficients of each
  round polynomial, and the verifier recovers the linear one from the current claim. At
  the low point l the verifier uses the extension of ν at l as the weight in the final
  check `v = ν(l)·(constant + ram + cells)` (see the transcript order below) and
  authenticates both source claims even when that weight is zero.

The ledger for one proof with gate-cube exponent n (derived):

| Phase | Loss numerator over Q = 2^128 | Grind bits |
|---|---:|---:|
| Residual point τ, drawn after the header, the placement, the commitment and the code domains are bound | n | ⌈log2 n⌉ |
| P(u) | 62 | 6 |
| n − 5 normalized high rounds | 2 each | 1 each |
| Four terminal values, absorbed before an independent β | 1 | 0 |
| Five low rounds on the product of interpolating weights and batched lanes | 2 each | 1 each |

The interactive error is `(3n + 63)/Q` per key size, before the link and opening phases.
The proof body is `69 + 2n` field elements and `n + 2` nonces, `1,120 + 40n` bytes. The
lane count is a format constant; M2 compares 32 with 8 and 16 before it is frozen.

**Gate layout.** One gate cube of 2^n cells per occupied key size holds every occupied code
of that key size, each mode with its own tiles.

- **Rank tiles.** For a code with capacity C, split `32·⌈C/32⌉` into its binary expansion
  and lay the spans out in descending size from code-local rank 0. Each span is a rank
  tile t with local start `a_t` and size `2^{h_t}`, `h_t ≥ 5`. Ranks at or beyond C are
  virtual: they have no committed cells. The tile-local counts are
  `L_t = clamp(L − a_t, 0, 2^{h_t})` and `C_t = clamp(C − a_t, 0, 2^{h_t})`, with `a_t`
  the code-local start and never an offset on a packed axis. Within a tile, g is the local
  rank and `s = [g < L_t]`.
- **Storage spans.** Committed cells are stored in spans at successive offsets within the
  unrounded capacity (`crates/binary-jolt-arith/src/family/capacity.rs::spans`), and
  several spans can fall in one rank tile. For a span of `2^m` ranks that starts at code
  rank f inside tile t, let `r = f − a_t`. Alignment makes r a multiple of `2^m`, and span
  rank i is tile rank `g = r + i`. The span's contribution at the tile point is
  `eq(z[m:h_t], r >> m)` times the span's evaluation at `z[:m]`, with the bounds `g < C_t`
  and `g < L_t` applied to g. RAM weights are sliced into live spans by the same rule.
  Examples: C = 33 has one tile of 64 ranks and spans of 32 ranks at r = 0 and of one rank
  at r = 32, the second with factor `eq(z[:6], 32)`; C = 5 has one tile of 32 ranks and
  spans of 4 ranks at r = 0 and of one rank at r = 4.
- **Axes.** Three axes are packed: the block axis with one entry per (t, j) for j < b; the
  call axis with one entry per t; the counter axis with one entry per (t, j) for j ≥ 1.
  Each axis is sorted by decreasing `h_t`, then code, local start and j, and concatenated
  without gaps, so that every entry starts at a multiple of its size. Each non-empty axis
  is rounded up to a power of two `2^d`. An empty counter axis is omitted, and codes with
  b = 1 have no chain gates.
- **Regions.** Data gates take exactly `16R · 2^{d_block}` cells from cell 0, with plane
  `q = 16(r−1) + p`. Every other region has size `2^{d + w}` for its axis exponent d and
  plane width w: the key schedule on the call axis with w = 6, 5, 6 for the three key
  sizes; counter gates on the counter axis with w = 3 (w = 5 for the base form); the chain
  on the call axis with w = 5. In descending size, ties in the order key schedule, counter,
  chain, each region is placed at the next multiple of its size. The end is rounded up to
  `2^n`. A gate at region start B, plane q, entry offset O (in units of `2^{h_t}`) and
  local rank g has index `B + q·2^d + O·2^{h_t} + g`.
- **Cell contents.** Unused planes, axis slack, gaps between regions and the chain cells of
  single-block codes hold zero in all four tables. Dead and virtual ranks inside a tile
  hold the dead-rank values, including `U = ξ` in counter and chain gates.
- **Weights.** At the terminal point z, the weight of a gate is
  `eq(z[d:], (B >> d) + q) · eq(z[h_t:d], O) · eq(z[:h_t], g)`, because B is a multiple of
  the region size and the four summands of the index occupy disjoint bit ranges.
- **Verifier work.** The verifier transposes the linear maps of one AES block once, which
  gives weights on the plaintext bits, the ciphertext bits, the round keys, the inverse
  advice and a constant. It scales them by the tile scalar of each (t, j) and routes
  plaintext and ciphertext by the mode table. It walks the key schedule backward once with
  two coefficient vectors, one seeded by the round-key weights and one by the key-schedule
  gates; tile t receives the first with factor `Σ_j γ_{t,j}` and the second with its
  call-axis scalar. It transposes the counter and chain planes once, each from its own
  axis, and adds all weights that fall on the same low word of the block at B. Per tile,
  masked constants are weighted by the live mass `Σ_{g<L_t} eq(z[:h_t], g)`, RAM sources
  are restricted to `g < L_t`, and advice and Δ to `g < C_t`. The unmasked ξ offset takes
  mass one per actual counter or chain plane and tile, virtual ranks included.

Example of the tile-local counts: b = 2, L = 81, C = 96 gives tiles of 64 and 32 ranks. On
the second tile `L_t = 17`; its local rank 17 is code rank 81, which is dead. For the
FAEST-256s profile with capacity 65,536 per length, the regions in units of 2^21 cells are
data [0, 224), key schedule [224, 232), counter [232, 240) and chain [240, 244), which fits
n = 29; the base form would need data [0, 224), counter [224, 256), key schedule [256, 264)
and n = 30 (derived). Other capacities or mode splits can change n.

**One-product counter gates.** Inside the counter sub-cube every gate has `Z = 0` and the
same offset ξ in U, and the lane interpolation maps the constant ξ to itself, so that
`H = B(u)·B(V) + B(W)`. The prover uses this form only while both halves of a fold are
counter or chain gates. At the first fold against zero cells (also inside a padded region)
or against another gate kind, the prover restores `U = u + ξ` and uses the full H. The
chain gates have the same form.

**Transcript order.** The prover commits the bits before any native challenge. After the
low rounds the prover sends ram and cells in that order, even when either is zero, and the
verifier checks `v = ν(l)·(constant + ram + cells)` without division and absorbs both
scalars. The native splits finish before `spartan.outer`, and every gather is
fixed before the `router.slots` rounds. `memory.read` verifies the pre-state reads, and
`memory.value` includes Δ once in the write history, keeping the protected-address terms.
All cells are authenticated through `reduce.cycles`, `open.columns` and the commitment
opening, and every phase is registered.

##### Bulk XOR and copy

After commitment the verifier draws independent rank and lane coordinates `(r, u)` per
occupied code and checks, over the full rank cube and lanes ℓ < n,

- XOR: `Σ_g Σ_ℓ eq(r,g)·eq(u,ℓ)·[pack(Δ[g,ℓ]) + s(g)·pack(M_pre(A_g + ℓ))] = 0`;
- copy: the same with the additional term `s(g)·pack(M_pre(D_g + ℓ))`.

`pack` maps a word to `Σ v_i X^i`, which is injective because the basis of F contains the
first 64 powers of X. A nonzero residual passes with probability at most
`(m + ⌈log2 n⌉)/Q` for rank exponent m (derived). The pre-read and Δ claims are fixed
before the gather coefficients, and both are authenticated. On a dead rank Δ = 0. At A = D,
XOR clears the words and copy preserves them; shifted overlaps use the snapshot. The
protected-address check is kept for the XOR-write, which has no read of D.

The draw of the rank and lane coordinates has loss numerator `m + ⌈log2 n⌉` per occupied
code. The final grinding charges for these draws and for the independent gather mixes stay
open until the phase grouping is fixed.

##### Xclmul

Per record: four pointers (cycle σ and the bases of A, B and D), the XOR increment Δ of D
(n words) and the quotient `Q = (A·B) div M` (m words). Since `deg(A·B) ≤ 64(n+m) − 2`,
`deg Q ≤ 64m − 2`, and Q fits m words with its top bit zero. Payload: `64(n+m)` bits. The
pointer width depends on the trace length and the chunking of the allocator
(`crates/binary-jolt-arith/src/family/pointer.rs::Pointer`).

For a value V of w words and a field element α,
`V(α) = Σ_ℓ α^{64ℓ} Σ_b V_{ℓ,b} α^b`, with ℓ the limb index within that operand, counted
from zero. The low polynomial is logical word zero of `p`: the memory word at offset n of
port A enters with weight `α^b` and its own gather coefficient, not with the weight of its
offset.

**Identity.** With `R = D_pre + Δ` for overwrite and `R = Δ` for XOR-write, per record:

`A(α)·B(α) + Q(α)·(α^{64n} + p(α)) + R(α) = 0`.

As an identity in F_2[y] it has one solution `(Q, R)` with `deg R < 64n`: two solutions
would give `M·(Q + Q′) = R + R′` with the right side of degree below 64n. It also forces
the spare top bit of Q to zero. Applying Δ once gives the specified post-state in both
modes. Every input, including `p` and the old D, comes from the pre-cycle snapshot, under
any overlap of the ports.

**Dead ranks.** Memory reads are masked on Boolean ranks before the multilinear extension;
Q, Δ and the coefficient `α^{64n}` are not masked. On a dead rank the identity is
`y^{64n}·Q + Δ = 0` with disjoint supports: both vanish, and no write occurs. Ranks
beyond the capacity are zero-extended. Rule 8 checks pointers and coverage separately,
also when `L = 0 < C`. A code with `C = 0` is skipped.

**What is bound before α.** The bit table does not store the pre-cycle memory. Before α is
drawn, the transcript binds the statement, the code ranges and counts, the program image
and initial memory, the advice or snapshot, the trace controls, all pointers, the scalar
increments, and every record's Δ and Q. For valid links these determine each pre-cycle
word as its starting value XOR every effective increment at its address at an earlier
cycle, `M_pre(k, j) = M_start(k) ⊕ ⊕_{j′<j} Δ(k, j′)`; the later memory checks
authenticate that one virtual table. No memory table that the prover chooses is fixed
after α.

**Draws and endpoint.** At the start of the outer phase the verifier draws, in one squeeze
with no prover message between the draws, one fresh uniform α in GF(2^128) for all wide
relations (not the fixed root of the AES embedding), the linear mix, and one point `τ_c`
of `h_c = ⌈log2 C_c⌉` coordinates per code with positive capacity. At the last `h_c` outer
coordinates ρ the verifier checks `eq(τ_c, ρ)` times the residual formed from the
evaluations that the prover sends: `a`, `b`, `delta`, `p`, `q`, and `d_pre` for overwrite
(six values for overwrite, five for XOR-write). The check adds no outer rounds (`C ≤ T`)
and no phase.

**Error and grinding.** Fix one false code and rank before the draws. Its residual
polynomial is nonzero of degree at most `64(n+m) − 1`; a uniform α is a root with
probability at most that over 2^128, and otherwise the rank residual has a nonzero
multilinear extension, which a uniform `τ_c` hits with probability at most `h_c/2^128`. No
union over codes or ranks is needed. The phase charges `max_c(64(n_c+m_c) − 1 + h_c)`,
plus one for the linear batching in the same squeeze: 10, 10 and 11 bits for the three
FAEST leaf codes at h = 15, 16, 16, and 12 bits for 16×16 in the worst case (11 at
`C = 1`) (derived). A shared powers group priced at the largest degree plus the largest h
is a safe over-estimate when different codes attain the two. The round, gather, link and
opening losses are charged as for any hosted member. The grinding plan gains one powers
group for the wide relations.

**Discharge.** The verifier checks and absorbs all endpoint values before it draws
independent coefficients for `a`, `b`, `p` and `d_pre`; the slot phase has one multiplier
for its whole list and cannot provide them. The memory reads are routed as pre-state
gathers whose bit weights are a shared 64-entry table of `α^b`, scaled per limb by
`α^{64ℓ}`. The gather accepts an arbitrary word table; only the packed membership shortcut
(`OmegaTensor::membership_factor`) needs the `X^b` basis. Overwrite uses a routed read of
the old D plus the stored Δ; XOR-write uses the stored Δ alone; neither reads the
post-state or adds a `cΔ` claim. The memory exit is enabled even when Xclmul is the only
port family. `q` and `delta` are bound before the coefficients of `reduce.cycles` and enter
it as separate tensor claims with weights `α^{64ℓ+b}` local to each payload; widths that
are not a power of two are split or zero-padded.

The tracer needs at most 49 snapshot words and 16 post words for Xclmul (16×16 overwrite).

#### Placement of the records

Every family's records go into the one committed bit table through the existing segment
allocator (`crates/binary-jolt-arith/src/family/segments.rs::Site`). No family gets a
commitment of its own; the auxiliary root holds the BitZ partial tables only. The table
has 256 columns and `P_C·T` rows. Placement starts at `P_C = P_T` with the spare strips
and padding gaps of the trace sheets, and doubles `P_C` when no free rectangle holds the
next segment, up to `log2(P_C·T) ≤ 32`
(`crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS`). `open.columns` runs
exactly when `P_C > P_T`
(`crates/binary-jolt-verifier/src/statement.rs::FamilyDescriptor::grows`).
No family has a preferred sheet: the joint planner decides from the actual T, layout,
padded segments and capacities.

Increment and advice rectangles are kept logically separate from the pointer segments (P2)
and are placed on 64-column boundaries where the dyadic packing allows. A narrower
placement with the correct tensor map is admitted: a two-block AES-128 span has 2,681
advice bits and needs a narrow tail or padding.

This is a forecast, not a guarantee. Sparse hash calls may fit in spare columns, and a
dense workload may add sheets. For scale, 64 spare columns at T = 2^27 hold 8.59 G bits
before other reservations, more than the AES record bits of FAEST-256s (3.7 G, derived).

#### Stage order

This section places each new check in the terms of the
[stage-declarations spec](stage-declarations.md). No step consumes a claim before it is
bound. The proof runs the steps in this order:

```text
Bound statement, placement and bit table
  → hash chains → AES → spartan.outer (includes Xclmul)
  → straddle checks → bulk bindings → router.slots → router.cycles
  → memory.read → applicable image, advice and continuation steps
  → memory.value → memory.bytecode → reduce.cycles
  → open.columns on growth → bit table and applicable auxiliary/advice openings
```

| Check | Kind | Position | Claims handed on |
|---|---|---|---|
| Keccak-f for all Xkeccak codes; SHA-2 and BLAKE circuits | the bit-layer GKR of the chains phase, a path that keeps its own framing | before `spartan.outer`, after the statement, the placement and the bit table are bound | RAM claims to `router.slots` gathers and `memory.read`; cells to `reduce.cycles` |
| AES zero test | a new path with its own framing | immediately before `spartan.outer` | RAM claims before the gather mixing; cell claims before the family coefficients of `reduce.cycles` |
| Bulk XOR and copy zero tests | adjacent bindings, each with an identity function | after the straddle value checks, before `router.slots` | pre-state reads to `router.slots` gathers; Δ to `reduce.cycles` |
| Xclmul identity | a hosted member group of `spartan.outer`, one member per code with C > 0 | `spartan.outer` | `a`, `b`, `p`, `d_pre` to `router.slots` gathers; `q`, `delta` to `reduce.cycles` |
| Port links and ADVICE coverage | hosted members of the `router.cycles` ports group | `router.cycles` | coverage at `r₃` |
| Port family checks | hosted members of the `memory.bytecode` ports group | `memory.bytecode` | endpoints to the port and record checks after the engine |
| Record cells | the `reduce.cycles` family member | `reduce.cycles` | column claims to the openings |

**Hashes.** The chains phase pairs only BitZ and Keccak today
(`crates/binary-jolt-verifier/src/chains.rs::Chains`). Its end-aligned layer schedule,
active members, degrees and phase accounting are generalized to SHA-2 and BLAKE, including
a run with hashes and no BitZ. The Keccak tile outputs are bound before their merge draws
and the root before the native tests, and every hash fixes its RAM and cell split before
its claims are mixed.

**AES.** The zero test cannot be a member of `spartan.outer`. The outer host supports
unequal lengths and degrees, but the engine runs one uninterrupted reduction before it
reads endpoints and has no step at which to absorb the four intermediate values and draw
β. Order: bind the inputs of τ, draw τ, bind the 63 coefficients, draw u, run `n − 5`
rounds, absorb the four values, draw β, run five rounds, check the split, and absorb the
RAM and cell claims.

**Bulk XOR and copy.** No sum-check round. Per occupied code: draw `(r, u)`, check and
absorb the two (XOR) or three (copy) summands, then weight the RAM claims with independent
draws. The slot phase has one gather multiplier for the whole list
(`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::SlotsShape`), and its draws
cannot serve here. The live A words, and for copy the old D words, are routed as pre-state reads
with `X^i` bit weights; the unmasked Δ goes to `reduce.cycles` as a tensor claim. The
grinding plan is updated for these draws. The memory exit is enabled even when Xmem is the
only port family. Copy's D needs a routed input and a stored increment without a routed
output, which today's write role in `PortLowering` does not offer; XOR's D has no old read.

**Xclmul.** The member group is new code in `spartan.outer` beside today's product
members, a new variant of `crates/binary-jolt-verifier/src/verifier/outer.rs::OuterMember`
in a new group of `OuterShape`. Each member has degree 3 (`eq` times a product of two
multilinear factors) and implements the engine's `Hosted` trait, like
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs::ProductHost`; that host needs no α
today. The draws of α, the mix and the points `τ_c` happen at the stage, before the
engine's coefficient step, as the sparse prologue's draws do.

**Shared steps, in order.** `router.slots` (six word-bit rounds, then the native exit;
`c_mem` and the applicable `cΔ` values are bound before the remaining rounds, with one
`cΔ` per provider that uses the post-state); `router.cycles` (port links and the shared
ADVICE coverage at `r₃`, including Xmem); `memory.read` (old-word read addresses at `r₄`
and protected write addresses); `memory.image`, the advice reduction and continuation
requests where they apply; `memory.value` (each effective write once in the strict
prior-cycle history, write addresses at `r₅`); `memory.bytecode`, which hosts the port
checks; `reduce.cycles`, after every record endpoint is bound; `open.columns` when
`P_C > P_T`; one opening of the bit table, then the auxiliary and advice openings.

The order of the new groups within each shape is open; the implementation fixes it, and
the agreement test of the stage-declarations spec pins it.

#### Changes to the format and the verifier

All of these change proof bytes or interfaces in epoch 2.

- **P1, record header.** Record type identifiers and the type count are one byte today
  (`crates/binary-jolt-verifier/src/format.rs::RecordBlock` asserts
  `RecordType::COUNT <= u8::MAX`; `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType`
  has 68 types and `id() -> u8`). The catalogue grows to 317 types: 68 − 2 + 4 for Keccak's
  four public codes in place of two flagged partitions, plus 24 Keccak block hash, 7 Keccak
  absorb with offset, 50 SHA-2, 5 BLAKE, 99 AES and 62 memory. With the 54 Xclmul codes it
  has 371. Both fields become 16 bits, with the transcript packing, indexing, admission and
  continuation parsing. Capacities and live counts stay 32-bit.
- **P2, record placement.** Pointers, increment lanes and advice are placed as separate
  rectangles of known width per segment and capacity span, as
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry`
  expects, with the same logical bit counts. The map is bound to the circuit and to the
  write addresses.
- **P3, tracer buffers.** The native tracer's post buffer holds 25 words
  (`crates/binary-jolt-tracer/src/transpile/base_packets/execution/segment.rs::MAX_PORT_WORDS`
  and `SegmentPort` in `crates/binary-jolt-tracer/src/transpile/generate/segment/access.h`),
  and the scout budgets 25 post words
  (`crates/binary-jolt-tracer/src/source_trace/segment/scout.rs::Scout::next_segment`) and
  42 tape words
  (`crates/binary-jolt-tracer/src/source_trace/segment/scout.rs::Scout::advance_with`).
  AES with 13 or more blocks and bulk calls with 26 or more words exceed them. A 32-word
  bulk call needs 32 post words and 64 snapshot words, and the Keccak absorb
  with offset needs 25 post words and 43 snapshot words. The sizes are derived from the
  catalogue. Both tracer paths assemble the 17 block words of the absorb with offset from
  18 reads; the aligned XOR loop is not reused with 18 words.
- **P4, port roles and link.** The `XorWrite` access of rule 3 in `PortAccess`; one
  provider per occupied code (or selectors, applicability, word layout and link keyed by
  class) in `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::ColumnLayout`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortMember` and
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/links.rs::PortLink`; the new
  roles of `PortLowering` (a routed old-word read with a stored increment and no routed
  output, and a stored increment alone); a word-table weight variant next to
  `OmegaTensor::word_window`; relation tags
  (`crates/binary-jolt-verifier/src/grinding/phase.rs::RelationSet`) and the grinding
  certificate for every new phase.
- **P5, decoder and descriptors.** Exact dispatch of the new custom-1 words before the
  fallback in `decode_instruction`, with the compressed-form check on every arm and a
  malformed-image arm for unknown custom-1 words. The unassigned guard for custom-0
  0x62–0x6f stays, and the epoch 1 Keccak arm gains the compressed-form check that it lacks
  today. `crates/binary-jolt-isa/src/ports.rs::PortCall::from_key` and
  `crates/binary-jolt-arith/src/bytecode/call.rs::MemoryCall::from_key` extend to the
  assigned custom-1 keys and match the full key.
  `crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` dispatches memory
  calls first and then rejects the remaining custom-1 keys, as it rejects unknown custom-0
  keys today. `crates/binary-jolt-isa/src/port_fixture.rs::PortFixture::new` is extended
  to return a fixture whenever the supplied profile enables at least one port family. For custom-1, the instruction decoder and the strict ELF path report an
  unknown word as a malformed image and a valid word of a disabled add-on as an illegal
  instruction. Under `crates/binary-jolt-isa/src/elf.rs::DecodeMode::DataHoles`, rejected
  slots produce no instruction and their bytes remain in memory. Calls
  that use A and D only enumerate two consecutive active ports with bases `x10` and `x12`
  (the enumeration in `PortCall::ports` stops at a hole), with D on the pre-state
  destination role. SHA-2 and BLAKE2 updates use A and B at `x10` and `x11` and write A,
  and `KeccakFXor` keeps its state at `x10` and message at `x11`. The tracer gains call
  counters; ELF conversion and bytecode round-trip tests are added. All of these are
  parameterized over (key, n, mode), (operation, n) and, for Xclmul, (n, m, mode).
- **P6, profile and digest.** Profile bit 5 selects a compressed-decoding test mode
  (`TEST_COMPRESSED_BIT` in `crates/binary-jolt-isa/src/profile.rs::Profile`), and the
  profile's extension bits use bits 0 to 4. The new add-on bits skip bit 5, or the test bit
  moves. The program digest gets a dedicated tag for the new calls: `MemoryCall::opcode`
  maps the Keccak calls from 96 and the Xbigint flavours from 112, and extending the
  Keccak range would overlap the Xbigint range.
- **P7, checklist for a build with only one new add-on enabled.** Record IDs stay strictly
  increasing with disjoint checked placement and `ΣC ≤ T` (`RecordEntries::new`,
  `crates/binary-jolt-arith/src/family/capacity.rs::capacity_charge`). Codes with C = 0 are
  filtered before lowering
  (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan`). Grouped
  ports use the widest lane count and mask short lanes. The 64-term budget
  (`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::term_charge`) is checked
  before merging. The Rust and C tracer layouts change together, including the size
  assertion in `access.h`, the call counters that
  `crates/binary-jolt-tracer/src/transpile/generate.rs::write_functions` emits, the fast
  dispatch or a checked fallback, and the access fingerprints
  (`crates/binary-jolt-tracer/src/transpile/base_packets/segment_cache.rs::GENERATOR_FINGERPRINT`
  and
  `crates/binary-jolt-tracer/src/transpile/base_packets/release.rs::BaseKey::plan_hash_with_workers`),
  with a segment replay test. Inline eligibility (`Profile::supports_source`), the
  configuration masks (`crates/binary-jolt-arith/src/configuration.rs::Configuration`),
  source-profile conversion and
  `crates/binary-jolt-arith/src/configuration/port.rs::Configuration::port_calls` are
  extended.
  `crates/binary-jolt-tracer/src/source_trace/memory_call.rs::SourceTracerBackend::for_bytecode`
  registers the enabled ADVICE rows, and
  `crates/binary-jolt-tracer/src/source_trace/memory_call.rs::port_plan` checks that their
  PCs are aligned and distinct and agree with the decoded calls. Malformed, disabled,
  compressed and misaligned inputs are tested through ELF and direct descriptors.

#### Open points

- **Configurations and certification.** `Configuration::from_mask` admits masks below 64,
  and `Configuration::ALL` lists the 32 configurations admitted to proving. Which
  configurations with the five new add-ons are admitted, and how the certified continuation
  profiles of `grinding_policy --continuation-write` cover them, is open.
- **Member limits.**
  `crates/binary-jolt-verifier/src/proof/resources.rs::frontend_wire_bound` caps the
  combined count of native and hosted members across batches at 144
  (`crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_FRONTEND_MEMBERS`). The
  proposed Xclmul members, port links and port checks count toward that total. How many
  codes a program may occupy under that bound is open.
- **Soundness of the hash circuits.** The error and grinding charge of the SHA-2 and BLAKE
  phases follow from the generated netlists and are not stated here.
- **Bulk grinding.** The final grinding charges of the bulk draws and of their gather
  mixes wait until the phase grouping is fixed ([Bulk XOR and copy](#bulk-xor-and-copy)).
- **Zero knowledge.** The proposed zero-knowledge specs cover the epoch 1 families. How the
  new families behave in zero-knowledge mode is open.
- **CUDA.** Whether the CUDA kernels for bit layers and the quadratic zero test land with
  each family or after is open.
- **Landing before the bump.** The families land one pull request at a time, and the epoch
  changes once. How the intermediate pull requests keep epoch 1 proofs unchanged (a branch
  or a disabled build flag) is open.
- **FAEST guest.** The FAEST verifier guest of the measurements is not in this repository.
  Whether it joins the repository is open.

### Alternatives Considered

| Alternative | Why not | Evidence that would reopen it |
|---|---|---|
| Byte-wire GKR for AES | See below | The reopening rule below |
| Keccak start and finish calls | Start saves 25 rows per leanXMSS signature (0.42% of the 6,023 rows of an earlier leanXMSS workload, 0.25% of the 9,939 profiled rows); finish saves written lanes on rare final blocks | A workload dominated by long hashes (M3 and the row profile) |
| AES ranges above 16 blocks, bulk calls above 32 words | Would widen the port limit and add a lane variable | FAEST-256s as a priority |
| Big-endian AES counter; AES decryption with XOR-write; AES round instructions; Rijndael-256 | No workload | A guest that needs one |
| SHA-512 derive at w = 2 or 6 | No category-1 scheme uses SHA-512; w = 8 covers SHA-384 | |
| SHA-2 derive-e and BLAKE backward G layouts | They save 448 and 1,376 more bits than the carry layouts and add 7,408 and 13,840 products; at 0.34 ns per product and 42 ns per layer they win only above 5.81 and 3.69 ns per committed bit (derived) | A measured price in that range |
| Runtime byte offset from the pointer's low bits; data or tweak in a register | Rejected | |
| Output width of 20 bytes that keeps the rest of the third word | The Keccak output is bound as one field element per 64-bit lane. The proof would need 32 more advice bits per call if all three increment words are kept as stored, or a masked logical increment that reuses the 32 high positions, or 32-bit lanes. An aligned 4-byte store restores the overwritten bytes in one row, which leaves a gain of one row per lean chain step | |
| Two-pointer Merkle hash, unaligned copy, auto-padded short Keccak | No rows saved in the four signature guests, or specific to one scheme | An untweaked Keccak-256 tree workload |
| Rate-168 Keccak block hash | No measured guest hashes one SHAKE128 block per call. A rate-168 absorb, a different call, would save about 56 thousand rows on FAEST-128s (2.5%, derived) and none on 192s and 256s | |
| Bulk calls with n = 1 | At 124 bits per pointer, the excluded one-word call would cost 256 trace bits and 3 × 124 + 64 = 436 record bits (derived); a one-word copy replaces two rows and a one-word XOR four | |
| SHA-2 depth-5 layout | 5,632 bits and 24,440 slots for SHA-256; the four-bit segments save 1,600 bits for 64 products and five layers, 0.145 ns per bit at 0.34 ns per product and 42 ns per layer, which leaves about 1.37 μs per compression for extra linear work at 1 ns per bit (derived) | It is the fallback if the M2b scan benchmark fails |
| Eight-bit carry segments for BLAKE | 640 fewer bits for BLAKE2s and four more layers | M2b times both |
| Dropping the low `ctz(j)` counter bits of AES block j | At most 11 bits at b = 16 | |
| The unreduced Xclmul product `D[n+m] ← A ⊗ B` | Every measured use reduces | A guest that shows a net gain; its 54 codes stay reserved |

**Byte-wire GKR for AES.** A design that commits no round advice proves the rounds in 30
to 42 layers over GF(2^8) wires. Its layer reductions are correct, but its connection to
the VM had two blockers, its security calculation was wrong, and it had no proof that calls
of different lengths share one proof. Two replacements followed: one committed state in
the middle (15 to 21 layers, 23 to 35 KiB for FAEST, about 10 to 15 times the bytes of the
chosen design), and a hybrid (4 layers, about 7 KiB, two kernels). All three are deferred.

The chosen design commits 1,152 data bits per AES-128 block and 320 key-schedule bits per
call. The one-checkpoint variant removes 1,024 of the data bits and 192 key bits and adds
about 320 byte products per block and 14 or 15 layers. Derived estimates under assumed
prices follow. With optimistic kernel prices the AES part (advice plus circuit) of
FAEST-128s takes 0.42 s against 0.56 s at 1.00 ns per committed bit, and 0.44 s against
0.70 s at 1.35 ns. With conservative kernel prices the
two are equal at about 1.18 ns per bit for a single block. None of these prices is
measured, and the gain on a whole FAEST guest is smaller than on the AES part. The cost is
certain: a second layer kernel in the prover, the verifier, the recursion guest and the
CUDA backend, and the repairs to both blockers.

Reopening rule, a proposed decision threshold whose margin is the project owner's call:
with the flat kernel at 32 lanes
and a byte-wire prototype that includes the counter check and the endpoint
authentication, both measured on the same host, and with the price of a committed bit
measured, the byte-wire variant lowers the prove time of a whole FAEST verification guest
by at least 20% on both FAEST-128s and FAEST-256s, on CPU and on GPU, with a stated bound
on proof bytes and recursion cost.

**Encoding alternatives.** Placing the hashes on custom-0 0x66–0x6f and the rest on
custom-1 was rejected: custom-0 0x60–0x6f would be full, the SHA-2 updates and the BLAKE
calls would share one `funct7`, and the Keccak calls would sit in three places. With every
new word on custom-1 the decoder for epoch 2 is one arm on one opcode, and custom-0
0x66–0x6f stays in reserve for Xbigint and Xgf128. Before Xclmul was added, assigning the
five groups consecutively from 0 to 4 also avoided collisions and left 0x50–0x7f free.
This map instead sets the group equal to the ADVICE block, so that the code follows from
the word without a block table or an offset for Keccak. The
cost is that the free rows are split. The choice is one of convenience and does not affect
the proof. Moving the four epoch 1 Keccak words to custom-1 would force a rebuild of the
guests that use them and save no proof work.

## Documentation

When the families land, their design moves into the book at the book's level of detail,
and this spec and its index row are deleted.

- `docs/book/src/04-families.md`: "Port calls" gains rules 3, 6, 7, 8 and 9 (XOR-write,
  fixed byte offsets, port bounds, public operation codes and dead ranks); "Xkeccak" gains
  the new calls and the merge of unequal tiles; new sections for Xsha2, Xblake, Xaes, Xmem
  and Xclmul give each call's semantics and check.
- `docs/book/src/05-layout.md`: "Records and capacities" and "Placement" describe the
  separate increment and advice rectangles; "Stage order" adds the AES phase, the bulk
  bindings and the generalized chains phase; "Batching and hosting" adds the Xclmul
  group; "Virtual operands and memory ports" adds the new port roles.
- `docs/book/src/07-soundness.md`: the error terms of the AES test, the Keccak merge, the
  bulk test and the Xclmul identity, and the hash-circuit terms once the netlists fix them.
- `docs/book/src/08-formats.md`: "Versions and the epoch rule" records epoch 2 and the
  16-bit record header.
- `docs/book/src/guide/guests.md`: "Precompile calls" lists the custom-1 encodings and the
  call conventions; `docs/book/src/guide/configurations.md` lists the new add-ons.
- `docs/book/src/decisions.md`: the rationale of [Alternatives Considered](#alternatives-considered).
- `docs/book/src/future/precompiles.md`: this spec replaces the proposal of that chapter
  (its commit-all-sums circuits and Keccak flavours). The chapter is trimmed to what remains
  future work, wider ports and batched calls among it, and the roadmap's "More
  precompiles" section follows.

## Execution

Implementation proceeds in this order: P1–P7; the Keccak block hash and absorb with offset
with the merge; AES; bulk XOR and copy; Xclmul, after its cost measurement and tests;
SHA-256; SHA-512; BLAKE2s; BLAKE2b; BLAKE3.

Two tracks:

1. **Work that can start now.** The catalogue of codes and their semantics, the decoder and
   encoding tests (P5), the profile and digest tags (P6), the record header (P1), the
   tracer buffers and counters (P3), the layered-circuit library and its generator with
   tests against the standards' vectors, and the measurements M1, M2 and M3. None of these
   touches the stage engine.
2. **The proof side.** P2, P4 and each family's check start after the stage-declarations
   slices that touch `crates/binary-jolt-verifier/src/stages/reduce/ports/` and
   `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedMember` have merged: slice 6
   (`memory.bytecode`, which moves
   `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyCheck` and
   deletes `crates/binary-jolt-verifier/src/stages/reduce/ports/check.rs::PortCheck`) and
   slice 7 (`reduce.cycles` and the rest of the old engine around `HostedMember`). The new
   port links also use the `router.cycles` shape of slice 4, and the new gathers the
   `router.slots` prefix mode of slice 5.

The epoch changes once, when every family of this spec and the M-extension change are
ready, and the proof and program-key fixtures are regenerated in that change. How the
families land before then is open (see [Open points](#open-points)).

Not frozen by this spec: the AES lane count (M2a), the SHA-2 and BLAKE segment length and
the SHA-2 fallback (M2b). Xclmul lands only after its cost measurement and the tests of
overlapping ports, dead and split spans, varied `p` and mixed codes.

## References

- FIPS 180-4, Secure Hash Standard (SHA-256, SHA-384, SHA-512).
- FIPS 197, Advanced Encryption Standard.
- FIPS 202, SHA-3 Standard (Keccak-f, SHA3-256, SHAKE128, SHAKE256).
- FIPS 205, Stateless Hash-Based Digital Signature Standard (SLH-DSA).
- RFC 7693, The BLAKE2 Cryptographic Hash and Message Authentication Code.
- The BLAKE3 specification and its official test vectors.
- FAEST specification v3.0 and the reference implementation, tags v3.0.0 and v3.1.1.
- The RISC-V unprivileged ISA: the custom-0 and custom-1 opcodes.
- [One declaration per sum-check batch](stage-declarations.md).
- Binary Jolt book: `docs/book/src/04-families.md`, `docs/book/src/05-layout.md`,
  `docs/book/src/07-soundness.md`, `docs/book/src/08-formats.md`,
  `docs/book/src/future/precompiles.md`.
- Paired benchmark runs: `crates/binary-jolt-bench-prod/README.md`.
- Test keep classes: `.claude/skills/test-policy/SKILL.md`.
