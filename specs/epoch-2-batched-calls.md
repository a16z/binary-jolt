# Spec: Wide ports and batched calls for epoch 2

| Field       | Value                          |
|-------------|--------------------------------|
| Author(s)   | Quang Dao                      |
| Created     | 2026-12-25                     |
| Status | proposed |
| PR          | [#38](https://github.com/a16z/binary-jolt/pull/38) |

## Summary

Executed software traces of two verifier guests project to 1,334,177 rows per signature for
FAEST-128s on the calls of [Base precompiles for epoch 2](epoch-2-precompiles.md) (the base
spec below), Xclmul included, and to 16,644 rows for SLH-DSA-SHA2-128s on the base calls
(derived from traces, [Performance](#performance)). Each base call processes one AES key, one
field product or one hash, and most of the remaining rows are pointer setup and loop control
between calls. This spec makes two changes. A port may span up to `W_MAX`
words instead of 32, with `W_MAX` equal to 256 or 512. New calls on the RISC-V custom-2 opcode
(0x5b) process a whole group in one row: AES under many keys (`aes_grid`), strided copies and
bit-matrix transposes (`gather`, `transpose`), bit-matrix products (`gf2_matmul`), vectors of
binary-field products (`scale`, `mul`, `scale_wide`, `dot`), and five grouped hash calls for
hash-based signatures (`Bank`, `Path`, `Forest`, `Final`, `Absorb`); a rate-168 Keccak absorb
(`absorb168`) joins custom-1. On these calls the FAEST-128s trace projects to 81,097 rows at
`W_MAX = 512`, and the padded projections of all twelve FAEST and FAEST-EM sets range from 2^16
to 2^19 rows (derived from traces). A separate estimate on paper puts the hash-based signature
schemes at about 175 to 2,048 rows per signature at a batch of 64 (derived). None of these
projections measures an implemented epoch 2 proof.
Every part of this spec changes proof bytes, and it enters the format in the same bump to
epoch 2 as the base spec.

## Intent

### Goal

This spec raises the port limit to `W_MAX` words and adds two groups of calls:

- **Batched calls for FAEST** on custom-2 `funct3` 0 to 4: `aes_grid`, `gather`, `transpose`,
  `gf2_matmul` and the field vector calls `scale`, `mul`, `scale_wide` and `dot`; and
  `absorb168` on custom-1.
- **Grouped hash calls** on custom-2 `funct3` 5 to 7: `Bank`, `Path`, `Forest`, `Final` and
  `Absorb`, with a record profile for SHA-2, BLAKE2 and Keccak that also applies to the hash
  calls of the base spec.

Terms used throughout, in addition to those of the base spec (port call, operation code,
capacity, live count, live and dead rank, record, overwrite, XOR-write):

- `W_MAX` is the largest span of one port in words, a public constant of the epoch. This spec
  costs two profiles, 256 (eight lane bits) and 512 (nine), and leaves the choice open
  ([Open decisions](#open-decisions)).
- A **batched call** applies one operation to a group of like items in one row and one
  record: several AES keys, a vector of field elements, a bit matrix or a set of slices.
- A **grouped hash call** performs every hash of one step of a hash-based signature verifier
  in one row and one record: all chains of a Winternitz layer (`Bank`), one Merkle path
  (`Path`), a set of FORS trees (`Forest`), a tweakable hash over many values (`Final`), or
  many blocks of one message (`Absorb`).
- A **suite** fixes the hash functions, the address format, the padding and the output
  length n of one signature scheme. The operation code fixes the suite; no word in memory
  selects a hash.
- A **slot** is `w = ⌈n/8⌉` words that contain an n-byte value. Its remaining bytes are
  **slack**. Further, `r = 8n` and `v = 64w`.
- An **event** is one chain step inside a `Bank` record.
- P is the bit width of one pointer. The ledgers use the nominal P = 124 of the base spec.
- Q = 2^128 is the size of the proof field.

The goals:

1. The call rules of the base spec apply with the exceptions of [Call rules](#call-rules): a
   port of any call of this spec or of the base spec covers up to `W_MAX` words, custom-2 words
   carry payload in their register fields, and more calls admit XOR-write.
2. A guest can call every operation of [Batched calls for FAEST](#batched-calls-for-faest) and
   [Grouped hash calls](#grouped-hash-calls) with the semantics stated there, and the verifier
   accepts a proof only if every executed call has that effect on RAM, except with the
   soundness error of its check.
3. Each call's records go into the one committed bit table through the existing segment
   allocator. No call gets a commitment of its own.
4. Each check states what is bound before each challenge, its soundness error and its grinding
   charge, or says that they are open.
5. Every custom-2 word decodes through one arm, its ADVICE value follows from the word by
   arithmetic, and every epoch 1 and base spec word keeps its encoding and semantics.
6. The calls serve these applications:

| Calls | Applications |
|---|---|
| `aes_grid` | FAEST and FAEST-EM tree expansion, leaves and VOLE streams; other VOLE- and MPC-in-the-head signatures, puncturable PRFs, function secret sharing; counter mode under several keys |
| `gather`, `transpose` | FAEST leaf slicing, masks and lift; array-of-structures to structure-of-arrays; bit-slicing |
| `gf2_matmul` | FAEST VOLE columns, masks and bit-linear constraints; syndromes and encoding of binary codes |
| `scale`, `mul`, `scale_wide`, `dot` | FAEST constraint evaluation and universal hashes; GHASH with a table of powers; polynomial evaluation and folding over binary fields |
| `absorb168` | FAEST commitment hashing at 128 bits; SHAKE128 |
| `Bank`, `Path`, `Forest`, `Final` | SLH-DSA (FIPS 205) with SHA-2 and SHAKE, the limited-signature sets of the SP 800-230 draft, SHRINCS, ZPQ-B2SB-160, leanXMSS, leanSPHINCS |
| `Absorb` | Message digests and long streams in the same schemes; grouped FAEST commitment hashing (untested) |

### Invariants

These are requirements for epoch 2. The citations name existing code where each requirement
is or will be enforced; "new" marks a check or test that has no counterpart today. Nothing in
this table is implemented yet unless it says "existing".

| Invariant | Enforced by |
|---|---|
| Each port covers one aligned span of at most `W_MAX` words that does not wrap and ends below `K_ram`; the `Final` extension counts in the span of port A. | Verifier: the geometry limits of `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily::check`, which validates geometry and capacity, and `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::MAX_WORD_LANE_BITS`, raised (new values); the overflow member of each span, `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::bounds`, with the last offset `words − 1` (existing). Test: shape admission rejects a span of `W_MAX + 1` words; for each supported lane count from 6 to `log2 W_MAX`, a legal span of the largest width, address wrap and a last word at `K_ram` (new). |
| Two port terms with different addends never share a carry entry, and every lane coordinate counts with its true degree. | Verifier: carry entries keyed by the exact addend in `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::ColumnLayout::read_slot`, which clamps addends at 32 today (new); slot degrees from `crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::degrees_for`, or an equivalent packing in a `u128` that covers every lane and the call byte, in place of the five-byte constant of `RecordCheck::scoped_degrees` (new). Test: two codes with distinct addends of 32 or more in one family, and degree schedules at 6 to 9 lane bits (new). |
| Each custom-2 word maps to one ADVICE value and back; a word with a nonzero unused bit, an invalid size, a span above `W_MAX` or a disabled family is rejected; the numbering does not depend on the profile. | Decoder: a custom-2 arm of `crates/binary-jolt-isa/src/decode.rs::decode_instruction` that reads the full word before the fallback (new); `crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row`, which rejects register fields today, accepts them on custom-2 only (new). Test: re-encoding round trips and code counts per family (new). |
| Record type identifiers and the count of declared types are 32-bit, the declaration is sorted, and its length is checked before allocation. | Type: `crates/binary-jolt-verifier/src/format.rs::RecordBlock` and `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::new`, which requires strictly increasing types, widened (new). Test: identifiers on both sides of 2^16 and the largest ADVICE value (new). |
| No call changes a word of untrusted advice: the prover rejects a change even when a later write restores it, and it accepts a write of the same value. Guests keep signatures read-only and place every output in writable scratch memory. | Prover: `crates/binary-jolt-tracer/src/source_trace/ram.rs::SourceMemory::source_value_change_is_protected` (existing). Test: `crates/binary-jolt-prover/tests/e2e/advice/ranges.rs::protected_ranges_accept_same_values_and_reject_changes_even_when_restored` (existing; its targets 2 and 3 are the first and last words of untrusted advice); for each grouped call, a forced change of a protected word (new); a guest check that every grouped output lies in writable scratch (new). |
| Every read, the old D included, sees memory before the cycle under any overlap, and Δ enters the write history once. | Verifier: `memory.read` and `memory.value` as in the base spec. Tracer: each span validated without wrap and snapshotted once before any write, gather gaps included, in buffers of `3·W_MAX` snapshot words and `W_MAX` post words (new). Test: overlap cases per call (new). |
| On a dead rank exactly the sources of [Dead ranks and disabled events](#dead-ranks-and-disabled-events) are masked, and every check forces Δ = 0. | Verifier: masked constants in each check (new). Test: a nonzero dead-rank Δ per call (new). |
| A `Bank` record proves each lane's chain from its start to its end with exactly `q − d_i` enabled steps, and no edge crosses ranks. | Verifier: the per-rank product roots, label ranges and enable factors of [Bank check](#bank-check) (new). Test: the `Bank` rejections of the acceptance criteria (new). |
| `Bank` outputs have zero slack. | Verifier: the slack of `s·old_D ⊕ Δ` checked against zero (new). Test: one changed slack bit (new). |
| A handoff passes an output only to the next instance of the same chain, rank and tree. | Verifier: the public successor map of [Handoffs](#handoffs) (new). Test: a handoff across a tree boundary (new). |
| Each field vector record has the unique quotient and result with `deg R < 64n` (`192n` for `scale_wide`). | Verifier: the identity at a fresh α of [Field vector calls](#field-vector-checks) (new). Test: an altered quotient bit (new). |
| Each new phase draws its challenges after the values that it tests are bound, and its loss is registered for grinding. | Verifier: `crates/binary-jolt-verifier/src/grinding.rs::PlanEntry`, `crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseSite` and `crates/binary-jolt-verifier/src/grinding/phase.rs::RelationSet`, which maps every tag from 63 up to its top bit; the set is widened, or the plan accounts for every such tag sharing bit 63 (new). Test: transcript and grinding certificate tests (new). |
| Keccak runs at depth 12 until the depth 24 profile has its error bound, schedule and certificate. | Type: `crates/binary-jolt-keccak/src/schedule.rs::EventSchedule::new` and `crates/binary-jolt-keccak/src/wrapper.rs::gkr_schedule_with_ticks` admit depth 12 only (existing); `crates/binary-jolt-keccak-gkr/src/shape.rs::Shape::new` already accepts depth 24 (existing). |
| A CUDA build runs no port of more than five lane bits on the device until the device side supports it. | Type: `crates/binary-jolt-cuda/src/device/schedule/hosted_records/ports/compact.rs::COMPACT_MAX_LANE_BITS` and the width check in `crates/binary-jolt-cuda/src/device/schedule/ram/ports.rs::append_rules`, with wider calls routed to a checked CPU path (new routing). Test: `mock-cuda` with a call of six lane bits (new). |
| The front-end member count, native and hosted members accumulated across all batches, stays at most 144. | Verifier: `crates/binary-jolt-verifier/src/proof/resources.rs::frontend_wire_bound` with `crates/binary-jolt-verifier/src/admission/bounds.rs::MAX_FRONTEND_MEMBERS` (existing). Test: the member count of each benchmark fixture in B1 (new). |

### Non-Goals

- The base calls: the base spec specifies them, and this spec changes only their port limit,
  their record header width and the records of their hash circuits.
- The redesign of the M extension: it shares the epoch 2 bump but is specified separately.
- Changes to BitZ integer arithmetic.

## Evaluation

### Acceptance Criteria

Encoding and format:

- [ ] `FORMAT_EPOCH` is 2 (`crates/binary-jolt-verifier/src/format.rs::FORMAT_EPOCH`), and the
  same bump carries the base spec and the M-extension change.
- [ ] Record type identifiers and the number of declared types are encoded as u32 throughout
  the record header, the transcript packing, admission, indexing and continuation parsing.
  Declarations are sorted and sparse, and their lengths are checked before any allocation.
  The format tests exercise identifiers on both sides of 2^16 and the largest custom-2
  ADVICE value.
- [ ] For each custom-2 family, a decoder test round-trips every defined boundary under the
  full numbering of the `W_MAX = 512` domain: the smallest and largest value of every field,
  every value of each field with at most 64 values, and the first and last ordinal of each
  leading tuple field of `gf2_matmul` and the hash families. Decoding rejects a nonzero unused
  bit, an invalid size, an ordinal outside the family's full domain and every compressed form.
  A separate test filters by profile: it decodes the word first and then rejects a code of a
  disabled family or a span above the profile's `W_MAX`, without renumbering.
- [ ] An enumeration reproduces the code counts of [Encodings](#encodings): 2,306,568
  `gf2_matmul` codes; 2,144,112, 236,468 and 2,916 codes in hash families 5, 6 and 7; and
  2,518,000 FAEST-related types at `W_MAX = 512` and 2,268,358 at 256, counting the 371 types
  of the base spec and `absorb168`.
- [ ] `absorb168` decodes from custom-1 `funct7 = 0x28`, `funct3 = 0` to ADVICE 576, and the
  other words of that row stay unassigned.
- [ ] Under the 256-word profile, a code whose span exceeds 256 words keeps its ADVICE value
  and is rejected as the code of a disabled add-on. A code whose spans fit is accepted even
  when its ordinal exceeds the number of codes that the profile admits: `gf2_matmul(128, 1, 1)`
  in overwrite mode has ordinal 2,289,416, above the 2,179,456 `gf2_matmul` codes of that
  profile, and spans of 128, 1 and 128 words.
- [ ] With `absorb168` enabled, the base spec's enumeration of custom-1 gives 302 assigned
  pairs, 722 unassigned pairs and 87 `funct7` rows with no assigned word. With only Xclmul
  disabled it gives 248 executable pairs, 776 rejected pairs and 94 rows without an executable
  pair. The zero-register check and the full inverse check stay on custom-1.
- [ ] Fresh SHA and sponge `Absorb` calls enumerate two consecutive active ports, B at `x11`
  and D at `x12`, with no dummy A pointer. A test drives such a call through decoding,
  tracing and replay.

Call semantics, each against a software reference and the cited vectors:

- [ ] `aes_grid`: the FIPS 197 vectors for each key size; every `(k, j, δ)` shape that the
  FAEST guests execute; both 32-bit counters wrapping modulo 2^32, independently.
- [ ] `gather`, `transpose`, `gf2_matmul` and the field vector calls: boundary shapes
  (`s = 0`, `0 < s < c`, `s = c`, `s > c`; m and k not multiples of 64; p in 1..63 and
  multiples of 64; n = 2, 3, 4 with the six low polynomials of the base spec's Xclmul and
  with `p = 0`), both modes, XOR-write on scratch that is not zero, padding bits of D and
  overlapping ports.
- [ ] FAEST and FAEST-EM: the guest accepts the known-answer vectors of the reference
  implementation (tags v3.0.0 and v3.1.1) for all twelve sets and rejects each after a
  one-bit flip, with the calls in software and through a whole proof once the calls land.
- [ ] SLH-DSA: the FIPS 205 known-answer vectors for the six SHA2 and the six SHAKE sets
  through the grouped calls.
- [ ] SP 800-230 draft sets: vectors of a reference implementation with the parameters of the
  draft's Table 1, pinned to the draft version, including the split bank of the 256-24 sets.
- [ ] SHRINCS: the reference implementation of BIP-363 at a pinned version, and its vectors
  once published, at stateful depths 1, 3, 32, 33 and 255 and on the stateless branch.
- [ ] ZPQ-B2SB-160: the known-answer vectors linked from its specification, including a valid
  second counter, at a pinned version.
- [ ] leanXMSS and leanSPHINCS: the schemes' own vectors and the fixtures of the existing
  guests.
- [ ] Differential tests of raw and aligned signature encodings against the cited algorithms
  and guests: nonzero ignored bytes, mixed widths, aliased ports, tiled FORS indices, and
  BLAKE2 messages of 65 and 66 bytes that end in zeros.
- [ ] The guest places every grouped output in writable scratch memory. For each grouped
  call, a forced change of a protected word makes the prover fail, also after a later write
  restores it. A separate write of the same value passes the memory protection check, as the
  existing advice test requires.
- [ ] Hash record profile: for the base and grouped SHA-2 calls, the mixed-width tests of the
  base spec (mixed widths, aliasing, untouched memory) run on the shapes per output width.
  The advice tamper test corrupts a constrained carry or a written output in place of an
  unwritten feed-forward bit, which the profile no longer stores. Keccak checkpoint tamper
  tests run whenever checkpoints exist, that is, at depth 12.

Soundness rejections (`tamper` suite and per-call tests), each with the error it expects:

- [ ] For every call, the verifier rejects a flipped bit of Δ, a nonzero Δ on a dead rank,
  L greater than C, a record inconsistent with the live prefix, and an executed call with no
  live record or with an even number of them.
- [ ] Batched calls: an altered quotient bit (field vector), an altered counter or tweak sum
  bit (`aes_grid`), a `gather` with a source word in a hole, a set padding bit of D after an
  overwrite `transpose` or `gf2_matmul`, and an altered product bit.
- [ ] `Bank`: the verifier accepts an exact record with b = 0 and all lanes copied. In a
  separate padded case with b greater than the number of steps, it accepts correctly disabled
  events. It rejects a changed copy; a missing, repeated, out-of-range or cross-rank enabled
  event; a disabled event with an invalid hash or a contribution other than 1; and changed
  output slack. On dead ranks it rejects nonzero labels, inputs, enables, stored handoffs or
  Δ. At depth 12 it accepts the required Keccak checkpoint `f_12(0)` on a dead rank, as base
  Xkeccak requires, and rejects a changed checkpoint. Gaps are tested through the merge with
  their public states and no record cells. A wrong sum in exact mode and an exceeded budget in
  padded mode are tested as guest traps.
- [ ] `Path` and `Forest`: two separate calls do not enforce a pairing. A guest test therefore
  checks that the split guest keeps the selector digest, t, a, p and the B and D spans the same
  between its `leaves` and `nodes` calls. With the execution fixed, the verifier rejects a
  selector inconsistent with the authenticated read, a wrong sibling order or index bit, a
  handoff across a tree or rank boundary, and a changed gap address.
- [ ] `Final`: the verifier rejects an extension word outside the span of port A. `Absorb`:
  with the execution fixed, the verifier rejects a byte count inconsistent with the
  authenticated read of u, an illegal count, any nonzero byte in `[u, blockBytes)`, an
  overflowing byte total, a wrong final mask and a shortened output of a call that is not
  final, and it accepts the specified empty message.
- [ ] Ports: shape admission rejects a span of `W_MAX + 1` words. For each supported lane count
  from 6 to `log2 W_MAX`, the tests exercise a legal span of the largest width, address wrap
  and a last word at `K_ram`. The 256-word profile rejects spans of nine lane bits. The cases
  include mixed codes and split capacity spans, and they use synthetic wide fixtures before
  the new calls land.

Measurements owed (see [Measurements owed](#measurements-owed)):

- [ ] H1: Keccak at depth 24 against depth 12 is measured, and the 24-layer error bound is
  derived.
- [ ] H2: the SHA-256 netlists with derived schedule words at 4- and 8-bit spacing and the
  combined variant, and the BLAKE2 netlists at 8-bit spacing and with one segment, are
  generated and compared in depth, product slots and prover time with the base spec's
  layouts.
- [ ] H3: the hash guests run the grouped calls as software functions, every scheme of the
  ledger is traced, and the projected rows derived from those traces replace the ledger's
  estimates. The trace counts are measured; the projections stay derived.
- [ ] B1: the same existing calls run at five-, eight- and nine-bit port limits on matched
  hardware and thread counts, and the median prover time does not increase against the
  five-bit baseline. Each fixture reports its occupied codes and its member count, which
  stays within the 144-member bound.
- [ ] R1: the prover cost per record of every new call is measured.
- [ ] F1: the FAEST guest at `W_MAX = 256` is traced on all twelve sets with the current
  build.

### Testing Strategy

Each new test starts with `// keep: (x) <reason>` and uses the keep classes of the test
policy:

- **(a) public contract**: the semantics vectors per call and per scheme, run through the
  tracer and through a whole proof; the read-only signature rule. The vectors are
  parameterized over each call's shape fields, not enumerated per code.
- **(c) ground-truth invariant**: the decoder round trips and code counts; record bit counts
  of the generated circuits against the formulas of [Records and checks](#records-and-checks);
  the AES grid gate layout of the FAEST shapes; the grinding calculations.
- **(d) wire and format compatibility**: the regenerated `proof_golden` fixtures; the 32-bit
  record header; registration bytes of programs that use custom-2; the transcript order.
- **(e) soundness rejection**: the rejection cases of the acceptance criteria.

This spec changes proof bytes and the bytes of registered program keys. Its changes enter
the epoch 2 bump of the base spec, and the proof, compatibility, port-call and program-key
fixtures are regenerated once, in that change. The verifier, wire, tamper and port-call
suites keep passing, including
`crates/binary-jolt-verifier/src/format_tests.rs::record_block_rejects_bad_declarations` and
`crates/binary-jolt-prover/tests/e2e/advice/ranges.rs::protected_ranges_accept_same_values_and_reject_changes_even_when_restored`.
Whole-program proof tests run one at a time under `.config/nextest.toml`.

The CUDA backend fixes 32 lanes today ([Wide ports](#wide-ports)). Until its port kernels move,
a call above five lane bits runs on a checked CPU path. A `mock-cuda` test of that routing
takes keep class (a). Once a CUDA path for wide ports lands, a test that compares its proof
bytes with the CPU proof bytes takes keep class (d). Whether the Lean drift checks gain the new
phases is open, as in the base spec.

### Performance

#### Kinds of numbers

Every number in this spec carries one of three labels:

- **Measured**: a count from an executed software trace, such as the total rows, the rows in
  the call bodies, the number of calls of each kind and the rows of each stage, or a static
  instruction count from the guest's disassembly. In these traces every new call runs as a
  software function.
- **Derived**: computed from measured or specified numbers, or counted on paper. Projected
  rows are of this kind. For the batched FAEST traces and the base-call hash traces, the
  projected rows are the total rows minus the rows in the software call bodies: the call-site
  jump, which the trace retains, stands for the one row of the call. The older FAEST figures
  on the base calls (the base spec's 1,334,177 and 2,257,158 rows) use a different
  convention: they keep the caller instructions and add one row per emulated call. Padded
  sizes, sums across call kinds, shapes inferred from parameters, percentages and all ledgers
  on paper are derived too. The whole hash ledger with the grouped calls is of this kind: no
  guest runs those calls yet.
- **Specified**: stated by a standard or a scheme's specification. Proposed limits and
  encodings are requirements of this spec, not measurements.

The FAEST workloads are the verifier guests of
[pull request #37](https://github.com/a16z/binary-jolt/pull/37), which verify one signature
per run under configuration mask 31
(`crates/binary-jolt-arith/src/configuration.rs::Configuration::ALL_ON`). The hash workloads
are the signature guests of `crates/binary-jolt-prover/benches/guests/pq-sig`, extended with
the base calls as software functions on a branch that a later pull request publishes, one
signature per run. None of these projections measures an implemented epoch 2 proof.

No number in this section is a prover time. The prover's cost per record of every new call
is not measured (R1 of [Measurements owed](#measurements-owed)).

#### FAEST: all twelve sets

Parameters of the sets. Signature bytes are specified (FAEST v3.0); leaves and AES blocks per
tree node, leaf and VOLE stream are derived from the specification's parameters.

| Set | Signature bytes | Leaves | Blocks per node / leaf / stream |
|---|---:|---:|---|
| 128s | 4,066 | 22,528 | 2 / 4 / 9 |
| 128f | 5,170 | 2,304 | 2 / 4 / 9 |
| EM-128s | 3,466 | 22,528 | 2 / 2 / 6 |
| EM-128f | 4,170 | 2,304 | 2 / 2 / 6 |
| 192s | 9,410 | 40,960 | 3 / 6 / 15 |
| 192f | 11,738 | 5,120 | 3 / 6 / 15 |
| EM-192s | 7,874 | 49,152 | 3 / 3 / 10 |
| EM-192f | 9,818 | 4,352 | 3 / 3 / 10 |
| 256s | 16,626 | 61,440 | 4 / 8 / 19 |
| 256f | 20,856 | 6,400 | 4 / 8 / 18 |
| EM-256s | 14,554 | 61,440 | 4 / 4 / 15 |
| EM-256f | 18,084 | 6,400 | 4 / 4 / 15 |

One verifier source serves all twelve sets through per-set tables. It uses only the calls of
[Batched calls for FAEST](#batched-calls-for-faest) and the epoch 1 Keccak calls, no port
exceeds 512 words, and it accepts and rejects the vectors of the reference implementation.
The table gives per-signature results at `W_MAX = 512` from one trace series that uses a separate guest
executable for each parameter set:

| Set | Trace rows, calls in software (measured) | Projected rows (derived from trace) | Padded projection (derived) | Calls (derived sum) | AES calls (measured) | AES blocks (derived) | Words written (derived) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128s | 657,370,181 | 81,097 | 2^17 | 14,641 | 2,117 | 337,918 | 1,585,458 |
| 128f | 127,525,924 | 46,015 | 2^16 | 3,518 | 221 | 34,558 | 228,029 |
| EM-128s | 318,352,934 | 61,280 | 2^16 | 9,658 | 1,413 | 225,278 | 777,868 |
| EM-128f | 80,677,923 | 40,776 | 2^16 | 2,672 | 149 | 23,038 | 142,682 |
| 192s | 2,405,407,643 | 188,630 | 2^18 | 41,197 | 4,485 | 983,037 | 4,678,111 |
| 192f | 566,256,962 | 90,572 | 2^17 | 9,044 | 565 | 122,877 | 756,662 |
| EM-192s | 1,246,183,315 | 159,926 | 2^18 | 33,083 | 4,613 | 786,429 | 3,119,355 |
| EM-192f | 303,182,150 | 75,105 | 2^17 | 6,095 | 413 | 69,629 | 425,555 |
| 256s | 5,727,757,860 | 371,441 | 2^19 | 85,474 | 10,565 | 1,904,636 | 10,895,731 |
| 256f | 1,170,552,134 | 142,072 | 2^18 | 14,246 | 1,105 | 191,996 | 1,331,841 |
| EM-256s | 2,656,959,336 | 247,617 | 2^18 | 54,866 | 5,765 | 1,413,116 | 5,608,630 |
| EM-256f | 791,890,718 | 103,118 | 2^17 | 9,513 | 605 | 147,196 | 871,713 |

The calls column sums the measured counts of every call kind, including `absorb168` (6,456 on
128s, 4,309 on EM-128s; 682 and 461 on the fast 128-bit sets) and the epoch 1 Keccak calls (324
on 128s, 22,248 on 192s and 44,152 on 256s). For comparison, the trace of the FAEST-128s guest
on the base calls and Xclmul projects to 1,334,177 rows under the older convention of [Kinds of
numbers](#kinds-of-numbers) (derived, see the base spec). Outside the call bodies the guest has
7,190 to 9,890 static instructions (measured from its disassembly). It is built from loops,
with some local unrolling of the gate hashing and the word extraction.

FAEST-EM projects to 11.4% to 33.3% fewer rows than FAEST at the same level and speed, 19.7% to
35.8% fewer calls and 20.0% to 43.3% fewer AES blocks (derived). EM generates two λ-bit blocks
per leaf instead of four, commits all of them and uses the leaf seed as the stream key, and
therefore needs no wide leaf product; its commitments are 2n words instead of 3n; and its
verifier expands the public Rijndael key in software (768, 1,712 and 2,204 rows on EM-128f,
EM-192f and EM-256f, measured). The one-way function of EM is Rijndael with block size λ under
a public key, but the verifier only evaluates constraints over it and never encrypts a wide
block. No Rijndael call is therefore needed.

#### The port limit: 512 against 256

The traces favour `W_MAX = 512`. Relative to 256 words, 512 words reduce the projected rows
by 7.7% on 128f, 4.3% on EM-128f and 22.5% on an earlier build of 128s; conversely, 256 words
cost 4.5% to 29.0% more rows than 512. Each of the three pairs has the same padded projection
at both widths. The other sets await F1.

| Set | Projected rows at 512 (derived from trace) | Projected rows at 256 (derived from trace) | Change at 256, relative to 512 (derived) | Calls at 512 / 256 (derived sums) | Padded projection at both widths (derived) |
|---|---:|---:|---:|---:|---:|
| 128f | 46,015 | 49,849 | +3,834 (+8.3%) | 3,518 / 4,215 | 2^16 |
| EM-128f | 40,776 | 42,606 | +1,830 (+4.5%) | 2,672 / 3,029 | 2^16 |
| 128s, earlier build of the guest | 97,043 | 125,209 | +28,166 (+29.0%) | 15,150 / 20,911 | 2^17 |

On 128f most of the 3,834 extra rows are in streams and columns (1,584), leaves (595),
universal hashes (588), key gathers (544), lift (332) and constraints (160). On EM-128f the
leaves do not change, because its leaf grid already fits 256 words. The twelve-set series
reported here has paired 256-word results only for 128f and EM-128f. The 128s comparison uses
an earlier build of the guest, which later optimizations of the code around the calls took from
97,043 to 81,097 rows at 512 words. F1 covers all twelve sets at 256 words. At 512 words two
fast sets still split groups: the column tiles of 256f take 8 instead of 16 streams, because 16
streams of 36 words exceed 512, and the key gather of EM-192f (`w = 3`, `c = 1`, `s = 25`)
takes 4 slices per call instead of 8, because 8 slices would read `((8 − 1) × 25 + 1) × 3 =
528` words (derived).

#### Where the rows are on the fast sets

Measured exclusive counts grouped by stage at `W_MAX = 512`, with the projected totals, the
shares and the per-item costs derived:

| Stage | 128f rows | 128f per item | EM-128f rows | EM-128f per item |
|---|---:|---|---:|---|
| Tree | 8,394 (18.2%) | 77.7 per opening | 8,026 (19.7%) | 76.4 per opening |
| Key gathers | 949 (2.1%) | 55.8 per tree (17 trees) | 949 (2.3%) | 55.8 per tree |
| Leaves | 2,396 (5.2%) | 1.04 per leaf | 1,333 (3.3%) | 0.58 per leaf |
| Streams and columns | 2,575 (5.6%) | 17.9 per tile | 1,783 (4.4%) | 24.8 per tile |
| Commitment hashing | 3,282 (7.1%) | 4.8 per block (682 blocks) | 2,832 (6.9%) | 6.1 per block (461 blocks) |
| Masks, including gate hashes | 9,359 (20.3%) | 30.0 per gate | 9,347 (22.9%) | 30.0 per gate |
| Lift | 262 (0.6%) | 0.27 per row | 144 (0.4%) | 0.23 per row |
| Constraints | 9,240 (20.1%) | 46.2 per S-box (200) | 6,550 (16.1%) | 40.9 per S-box (160) |
| Universal hashes | 3,066 (6.7%) | 0.43 per element | 2,843 (7.0%) | 0.61 per element |
| Public key expansion | 0 | | 768 (1.9%) | 17.5 per 32-bit word |
| Framing and the rest | 6,492 (14.1%) | | 6,201 (15.2%) | |
| Total | 46,015 | | 40,776 | |

On all six fast sets, masks, the tree, constraints and commitment hashing take 58% to 75% of
the projected rows (derived). The tree rows are mostly scalar control of the opened paths:
sorting the hidden paths and patching the supplied seeds into the heap levels, about 76
instructions per opening (derived). [Open decisions](#open-decisions) lists the untested calls
that would reduce the other three stages.

#### FAEST committed bits

A nominal model of the committed bits of one FAEST-128s verification (derived): 256 bits per
row, P = 124, unpadded, AES records with the 26-bit chain of the base spec for single-key
codes, without placement, static data and the scalar M records.

| FAEST-128s | Rows | Trace bits | AES records | Other records | Total |
|---|---:|---:|---:|---:|---:|
| Base calls without Xclmul (projected rows, derived from trace) | 2,257,158 | 578 M | 497 M | 153 M | 1,228 M |
| Base calls with Xclmul (projected rows, derived from trace) | 1,334,177 | 342 M | 497 M | 95 M | 934 M |
| An earlier model at `W_MAX = 512`, on paper | about 99,000 | 25 M | 456 M | 77 M | 559 M |

The 559 M estimate comes from an earlier model at 512 words that assumed pitched and
transposed matrix views and unaligned copies. A second model, which gives the other ends of
the ranges below, assumed a field-matrix call. Neither model prices this exact catalogue. The
estimate predates the projected 81,097 rows, which give 20.8 M trace bits (derived), and its
record bits have not been recounted for the traced call histogram. At 2^17 rows the estimate
exceeds the 536,870,912 cells of sixteen sheets of 256 columns, and the actual records and
their placement are recounted before a sheet count is chosen. After batching, the AES records
are over 80% of the committed bits: a FAEST-128s verification evaluates about 338 thousand AES
blocks whatever the instruction set.

The two models give these committed bits per signature (derived, M bits): 547 to 559 for 128s,
72.0 to 76.6 for 128f, 353 to 366 for EM-128s, 52.0 to 55.8 for EM-128f, 155 to 167.6 for
EM-192f and 351 to 364.9 for EM-256f. This comparison reports no ranges for 192s, 192f, 256s,
256f, EM-192s or EM-256s. For aggregation, where the signature is private input, the parameter
set changes the cost more than any further call: 128f has about a tenth of the AES blocks of
128s, projects to 46,015 rows against 81,097 (derived from traces) and commits about 75 M bits
against about 550 M (derived), for a signature of 5,170 bytes against 4,066 (specified). Which
set an aggregation statement fixes is the application's choice, and the signer and the
statement must agree on it.

#### Hash-based signatures on the base calls

The hash guests with the base calls as software functions, one signature per run:

| Scheme, set | Trace rows, calls in software (measured) | Projected rows (derived from trace) | Emulated calls (measured) |
|---|---:|---:|---:|
| SLH-DSA-SHA2-128s | 11,928,775 | 16,644 | 2,575 |
| SLH-DSA-SHA2-128f | 36,677,726 | 43,728 | 7,470 |
| SLH-DSA-SHA2-192s | 19,476,761 | 24,637 | 3,943 |
| SLH-DSA-SHA2-192f | 54,370,529 | 60,291 | 10,756 |
| SLH-DSA-SHA2-256s | 27,138,846 | 33,022 | 5,461 |
| SLH-DSA-SHA2-256f | 56,665,554 | 62,019 | 11,138 |
| SLH-DSA-SHAKE-128s | 261,083 | 17,177 | 2,709 |
| leanXMSS | 28,965 | 4,194 | 193 |
| leanSPHINCS | 170,399 | 13,168 | 1,057 |

The calls column counts the emulated calls only: SHA-256 and SHA-512 derives, Keccak block
hashes, Keccak absorbs with an offset and bulk copies. The traces also contain epoch 1 Keccak
instructions: one in each SLH-DSA-SHA2 run, 39 in the SLH-DSA-SHAKE-128s run and two in each
lean run (measured). The base spec reports rows on the epoch 1 instructions for
SLH-DSA-SHA2-128s, SLH-DSA-SHAKE-128s and both lean guests.

#### Hash-based signatures on the grouped calls: the ledger

Per verified signature, rows and committed kbit (thousands of bits: 256 bits per row plus the
live record bits, allocator padding excluded). Every entry is derived. The rows follow one
hand schedule of the guest: one row per instruction, no spills, prealigned inputs from the
input provider, homogeneous signatures, an empty context, 32-byte messages (40 for lean),
P = 124, ordinary single-block calls for cold hashes and ordinary in-place absorbs for the
claim. Only the rows of SLH-DSA-SHA2-128s were counted twice, independently; the record bits
follow from the formulas of [Records and checks](#records-and-checks) and were recounted
independently for every line. Keccak runs at depth 24 ([Open decisions](#open-decisions)).

| Scheme, set | Compressions per signature | Batch 1: rows / kbit | Batch 64: rows / kbit | Record kbit at 64 |
|---|---|---:|---:|---:|
| SLH-DSA-SHA2-128s | 2,194 C256 | 875 / 7,033 | 752 / 7,001 | 6,808 |
| SLH-DSA-SHA2-128f | 6,409 C256 | 1,894 / 20,435 | 1,771 / 20,403 | 19,949 |
| SLH-DSA-SHA2-192s | 2,751 C256 + 379 C512 | 1,095 / 12,095 | 968 / 12,061 | 11,813 |
| SLH-DSA-SHA2-192f | 8,624 C256 + 561 C512 | 2,175 / 32,893 | 2,048 / 32,860 | 32,335 |
| SLH-DSA-SHA2-256s | 4,070 C256 + 527 C512 | 1,297 / 18,148 | 1,166 / 18,114 | 17,815 |
| SLH-DSA-SHA2-256f | 8,637 C256 + 704 C512 | 2,002 / 35,186 | 1,871 / 35,152 | 34,673 |
| SLH-DSA-SHAKE-128s | 2,154 Keccak-f | 757 / 819 | 634 / 786 | 624 |
| SHRINCS stateful, depth 1 | 256 C256 | 603 / 957 | 476 / 924 | 802 |
| SHRINCS stateful, depth 32 | 287 C256 | 603 / 1,049 | 476 / 1,016 | 894 |
| SHRINCS stateful, depth 255 | 510 C256 | 603 / 1,709 | 476 / 1,676 | 1,554 |
| SHRINCS stateless | 1,579 C256 | 761 / 5,094 | 634 / 5,061 | 4,899 |
| ZPQ-B2SB-160 | 654 C2s + 33 C2b | 1,131 / 4,637 | 1,006 / 4,604 | 4,346 |
| leanXMSS | 126 Keccak-f | 314 / 154 | 175 / 118 | 73 |
| leanSPHINCS | 920 Keccak-f | 833 / 566 | 694 / 530 | 352 |
| SP 800-230 draft, SHA2-128-24 | 299.5 C256 | about 670 / 1,090 | about 540 / 1,056 | 918 |

C256, C512, C2s and C2b count compressions of SHA-256, SHA-512, BLAKE2s and BLAKE2b. Notes:

- **Claim stream.** The compression counts exclude the claim stream. Its records and rows,
  amortized over the batch, enter the cost columns.
- **Seed blocks and specified totals.** The ZPQ-B2SB-160 count of 654 BLAKE2s and 33 BLAKE2b
  compressions is specified and already includes both cached seed blocks. SHRINCS specifies
  255 to 509 compressions for the stateful branch and 467 to 2,792 for the stateless branch,
  without the seed compression. The table adds that compression, which gives 256 to 510 and
  a stateless mean of 1,579 (derived).
- **SP 800-230.** 102.469 mean chain steps, 150 FORS, 22 path, 20 final and 5 cold
  compressions give 299.469 compressions and 917.616 record kbit at 64 (derived). Its rows
  are a rougher estimate, by analogy with the SHRINCS schedule plus the FORS and checksum
  work, and were not counted instruction by instruction. With one seed compression per hash width,
  the SHA2-192-24 and SHA2-256-24 sets take means of 245 C256 + 265 C512 and 213 C256 + 364
  C512 compressions, from mean chain steps of 234.970856 and 200.015997 per signature and
  k = 9 and 12 FORS leaves (derived). Their ledger lines and the SHAKE variants of the draft
  are not counted.
- **Other SHAKE sets.** With a multiply-based checksum schedule, SLH-DSA-SHAKE-128f, 192s,
  192f, 256s and 256f commit 2,272, 1,507, 4,479, 2,803 and 5,770 kbit at 64 (derived); their
  rows are not stated separately.
- **Split FORS.** The four wider SHA2 sets include 2, 2, 3 and 3 extra calls (192s, 192f,
  256s, 256f) of 496 bits and six rows each, already in the table.
- **Check of one line.** SLH-DSA-SHA2-128s records: 1,869.86 chain steps × 3,099 bits, 7 banks
  × 4,976, one `Forest` of 539,216, 7 paths × 27,136, 8 finals of 231,456 bits in total, 5
  cold calls of 17,300 bits in total and the claim records give about 6,808 kbit; 752 rows ×
  256 bits give 193 kbit.
- **Means, not maxima.** SLH-DSA step counts vary per signature. The maximum of 510 steps per
  SLH-DSA-SHA2-128s layer occurs at checksum c = 480; seven such banks give 12.27 Mbit per
  signature at 64, and fixed padded budgets give 12.26 Mbit (derived). A guest bounds its
  trace by the maximum.
- **Fixed sums.** Only stateful SHRINCS, leanXMSS, leanSPHINCS and ZPQ-B2SB-160 fix the sum
  of their digits. Exact `Bank` enforces each target through its budget, and the ledger
  charges no second sum check. Stateless SHRINCS follows the `sha2-16` rules, and its budget
  varies with the checksum.

Against the base-call trace projections, the grouped calls cut the rows at batch 1 by 13 times
on leanXMSS (4,194 to 314) up to 31 times on SLH-DSA-SHA2-256f (62,019 to 2,002). This ratio
compares a projection from a trace with an estimate on paper and is derived.

#### What the rows no longer decide

At a batch of 64 every scheme of the ledger takes about 175 to 2,048 rows per signature
(derived),
and the committed bits separate the schemes instead: one SHA-256 compression commits 2,832
advice bits, one BLAKE2s compression 5,600 and one Keccak permutation at depth 24 none
([Hash record profile](#hash-record-profile)). Committed bits are not prover time either:
SLH-DSA-SHAKE-128s commits 8.9 times fewer bits than SLH-DSA-SHA2-128s but has about 1.5
times more product slots, 82.7 M against 53.8 M, counted from 38,400 and 24,504 slots per
hash before the new reductions and netlist changes (derived).

For FAEST the same holds. At `T = 2^17` sixteen sheets of 256 columns have 536,870,912
cells, and the bit table of FAEST-128s may therefore need 32 sheets, which is the area of 16
sheets at `T = 2^18`. Halving T still halves the dense trace work and removes one round per
trace axis. Going from the projected 81,097 rows to 2^16 would save about 4.0 M logical bits
(derived).

#### Measurements owed

- **H1, Keccak depth.** Prover time per permutation, proof bytes and recursion verifier cost
  at depth 24 against depth 12, and the 24-layer error bound. No guest changes.
- **H2, hash netlists.** The SHA-256 netlist with derived schedule words at 4- and 8-bit
  spacing and the combined variant of [Alternatives Considered](#alternatives-considered),
  and the BLAKE2 netlist at 8-bit spacing and with one segment: depth, product slots and
  prover time against the base spec's layouts.
- **H3, hash guests.** The five grouped calls in the guests as software functions, and every
  scheme traced; both checksum schedules (30 and 23 rows per layer) with the records of their
  multiplies; the grouped `Absorb` variants for the ZPQ-B2SB-160 message hashes and the claim
  streams. The trace counts are measured. The projected rows derived from them replace the
  ledger's estimates and remain projections, not measurements of a proof.
- **H4, occupied codes.** The cost of one more occupied code, and of the wide ports for
  `Forest` (364 words on SLH-DSA-SHA2-128s).
- **B1, port machinery.** The same existing calls at port limits of five, eight and nine lane
  bits, on matched hardware and thread counts, with the FAEST-128s guest, the two lean guests
  and the SLH-DSA-SHA2-128s and SLH-DSA-SHAKE-128s guests as fixtures. The median prover time
  in paired runs must not increase against the five-bit baseline. Reports give the slot,
  bridge and tracer times and the sheet counts separately. Each fixture also reports its
  occupied codes and its native and hosted member count accumulated across all batches; the
  144-member bound is checked before proof support is claimed, and an inadmissible shape is
  recorded separately from the projected trace cost. Existing calls stop at five lane bits
  and do not exercise the wide kernels; actual wide calls are measured once their guest paths
  exist.
- **R1, prover cost per record.** For each new call kind, the prover time per record and per
  committed bit at one thread and at the default thread count, in paired runs of
  `crates/binary-jolt-bench-prod`. None is measured.
- **F1, FAEST at 256 words.** The build of the twelve-set series on all twelve sets at
  `W_MAX = 256`, paired with its results at 512 words.
- **F2, grouped FAEST absorb.** A trace of FAEST commitment hashing on `Absorb` before its
  saving is claimed.

Reports give the actual capacities, padded work and transcript budgets next to the guest
projections.

## Design

### Architecture

#### Call rules

The call rules of the base spec apply with the following exceptions and additions.

1. **Port limit** (replaces the 32-word bound of base rule 7). A call has three ports and one
   written span. Each port covers a contiguous span of at most `W_MAX` words, and the bound
   applies to every span that a port actually covers, the `Final` extension included. A group
   of ports uses the common geometry of its widest port and masks the shorter lanes, also for
   a short operand. A group whose ports all cover at most 32 words keeps today's geometry.
2. **Spans, pitches and offsets.** Base rule 6 stays for the offset blocks of the base spec.
   For the calls of this spec, the instruction word fixes the span of every port and the
   pitch of every row, slice or element, and each pitch is a whole number of words. Inside
   those spans two selections remain: `Bank` reads its digits from a bit offset that its code
   fixes, and a BLAKE2 `Absorb` reads an authenticated byte count u, which selects the bytes
   of its last block that count ([Absorb](#absorb)). No call takes an address, a span or a
   hash selector from memory.
3. **Register fields as payload, on custom-2 only** (an exception to base rule 1). A custom-2
   word carries part of its operation code in its register fields. The decoder lowers it to
   the fixed registers `x10`, `x11` and `x12` for ports A, B and D, as for every port call, and
   the call writes no register. Custom-1 words, `absorb168` included, keep zero register
   fields.
4. **More XOR-writers** (extends the list of base rule 3). `gather`, `transpose`,
   `gf2_matmul` and the four field vector calls also admit XOR-write. Base rule 3's rules for
   the access term, the stored increment and the protected-address term apply to them
   unchanged. `aes_grid` and the grouped hash calls overwrite.

The remaining base rules (2, the pre-cycle snapshot and one writer; 4, the caller-chosen
destination; 5, written widths; 8, public codes and odd coverage; 9, dead ranks) apply to the
new calls, with the slot rules of [Conventions](#conventions) and the masked sources of
[Dead ranks and disabled events](#dead-ranks-and-disabled-events) added.

#### Wide ports

**What limits a port to 32 words today.** These limits fix five lane bits:

- `crates/binary-jolt-verifier/src/stages/link/record.rs::MAX_RECORD_SLOTS` is 5, and
  `crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` packs
  the slot degrees in one `u64` with a constant of five one-bytes.
- `crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily::check` rejects
  more than five lane bits, and
  `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::MAX_WORD_LANE_BITS`
  is 5.
- `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::ColumnLayout` sizes 33
  carry digits per kind, and `ColumnLayout::read_slot` clamps the addend at 32.
- `crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortWeights::evaluate_pushed` has a
  fast path for at most five lane coordinates; its general path follows and stays.
- The tracer copies old words into a 32-word array in
  `crates/binary-jolt-tracer/src/source_trace/memory_call.rs::SourceProgram::execute_port_call_mode`,
  `crates/binary-jolt-tracer/src/source_trace/segment/replay.rs::TapeReplay::port_output`
  returns 32 words, and the scout and the segment buffers have the budgets that base P3
  lists.
- The CUDA backend fixes 32 lanes and five challenges
  (`crates/binary-jolt-cuda/src/device/schedule/hosted_records/ports/compact.rs::COMPACT_MAX_LANES`),
  and `crates/binary-jolt-cuda/src/device/schedule/ram/ports.rs::append_rules` packs a port
  width in eight bits with bit 8 as the write flag.

**What changes in the port argument.** Two of these limits are unsound if only the constant
is raised, and the others need new sizes:

1. Carry entries are keyed by the exact `(port, chunk, kind, addend)`, address digits
   included. With the clamp of `read_slot`, two distinct addends of 32 or more would share
   one carry entry.
2. Slot degrees come from `RecordCheck::degrees_for`, or from an equivalent packing in a
   `u128` that covers every lane and the call byte. A wider integer with the five-byte
   constant alone would count the upper lanes as degree one.
3. The geometry limits rise to the lane bits of `W_MAX` (eight or nine) at their two sites,
   `MAX_WORD_LANE_BITS` and the lane check of `PortFamily::check`, which validates geometry
   and capacity, and `MAX_RECORD_SLOTS` rises with them. `ColumnLayout` sizes its carry
   digits from the largest addend. The overflow member of each span,
   `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::bounds`, stays
   separate, with the last offset `words − 1` of the span.
4. The tracer validates every span without wrap and snapshots it once before any write, gather
   gaps included. Its buffers hold `3·W_MAX` snapshot words and `W_MAX` post words, in the
   Rust and C segment layouts, the scout budgets and the replay.
5. On CUDA, a call above five lane bits runs on a checked CPU path until both the Rust and
   the device side move the write flag above bit 9, mask widths with 1023, resize the lane
   and challenge arrays, recompute the adjacent offsets and check the expanded occurrence
   counts.
6. The shifted-digit carry computation of
   `crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan` is
   reused unchanged, because each lane bit enters one pointer chunk
   (`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::PortFamily::chunk_lanes`).
7. Dense RAM weights split into at most 64 bit selectors times word tables per fixed rank
   factor, or into further tiles, and keep the nine lane variables apart from the six bit
   variables (`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::MAX_TERMS` is 64 and
   `crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::COMPACT_TENSOR_LOG_LIMIT` is 12;
   one flat table of 15 variables would exceed the second). The verifier accumulates all
   contributions to each source word in the public word table before it builds the tensors.
   As base P7 requires,
   `crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::term_charge` then charges the
   resulting windows over every live prefix before tensors merge, and the verifier splits
   them into further tiles where the charge exceeds the limit.

**Cost** (derived). At a fixed pointer geometry the access terms stay at most cubic and the
write terms at most quadratic in the lanes. Short masks can change the actual degrees, and the
schedules are therefore recomputed. The padded port width must be at most `K_ram`. A port
member with capacity exponent h and ν lane bits has `h + ν` rounds. Grouping `2^k` items into
one record lowers h by k and raises ν by k, and the checks over ranks alone (bounds, one-hot
digits, links) lose k rounds and `2^k` in pointer bits, provided that the capacity and the
widest span scale together. The dense work per port is `nextpow2(C)·2^ν` slots: for 128s about
2^18 slots for the leaf AES ports and 2^20 for the stream ports, in either profile. A 364-word
`Forest` at C = 64 takes 32,768 slots per port and 15 rounds. B1 measures the slot, bridge and
tracer costs.

**Format.** The record header widens again ([Changes to the format, the verifier and the base
spec](#changes-to-the-format-the-verifier-and-the-base-spec)); the port bound itself is a
verifier rule and adds no field.

#### Batched calls for FAEST

All calls follow the call rules: addresses in `x10`, `x11` and `x12`, reads before the cycle,
any overlap of the ports, no register write, one record. Modes are overwrite and XOR-write
unless the table says otherwise. Words are little-endian 64-bit RAM words, λ = 64n, and P is
the pointer width.

| Call | Ports and semantics | Sizes | Record bits |
|---|---|---|---|
| `aes_grid(k, j, δ)`, overwrite only | A: k keys of n words (n = 2, 3, 4 for AES-128, 192, 256), contiguous. B: one 16-byte block c. D: 2kj words. Output block `(i, t)` for key `i < k` and block `t < j`, at byte `16(i·j + t)` of D, is `AES_{key_i}(c′)`, where c′ is c with the little-endian 32-bit integer in bytes 0..3 increased by t and the little-endian 32-bit integer in bytes 12..15 increased by `δ·i`, each modulo 2^32 and independently | k in {1, 2, 4, …, 64}, j in 1..19, δ in {0, 1}, `2kj ≤ W_MAX` | `4P + k(128·R·j + 8K) + 31(j−1) + 31δ(k−1)` |
| `gather(w, c, s, L)` | A: L slices; slice i is the `c·w` words at word offset `i·s·w`. D: `L·c·w` words; slice i at word offset `i·c·w` receives slice i of A | w, c in 1..4, s in 0..63, L in 1..512; A span `((L−1)s + c)w ≤ W_MAX`, D span `Lcw ≤ W_MAX` | `3P + 64z` for z written words |
| `transpose(m, k)` | A: an `m × k` bit matrix. D: its transpose, a `k × m` matrix. Overwrite clears the padding bits of D; XOR-write leaves them unchanged | m, k in 1..1024, spans `≤ W_MAX` | `3P + 64z` |
| `gf2_matmul(m, k, p)` | `D ← [D ⊕] A·B` over F_2 with A `m × k`, B `k × p`, D `m × p`. Padding bits of A and B are ignored; the product has zero padding | m, k in 1..128; p in 1..63 or a positive multiple of 64; spans `≤ W_MAX` | `4P + 64·m·⌈p/64⌉` |
| `scale(n, L)` | A: one element a, then the word p. `D[i] ← [D[i] ⊕] a·B[i]` for `i < L` | n in 2..4, L in 1..128, `L·n ≤ W_MAX` | `4P + 2λL` |
| `mul(n, L)` | A: L elements, then p. `D[i] ← [D[i] ⊕] A[i]·B[i]` | n in 2..4, L in 1..128, `L·n + 1 ≤ W_MAX` | `4P + 2λL` |
| `scale_wide(n, L)` | A: one element a of 3n words, then p. B: L elements of n words. D: L elements of 3n words. `D[i] ← [D[i] ⊕] a·B[i] mod (y^{192n} + p)` | n in 2..4, L in 1..128, `3nL ≤ W_MAX` | `4P + 4λL` |
| `dot(n, L)` | A: L elements, then p. B: L elements. D: one element. `D ← [D ⊕] Σ_i A[i]·B[i]` | n in 2..4, L in 1..128, `L·n + 1 ≤ W_MAX` | `4P + 2λ` |
| `absorb168` | A: the 25-word Keccak state, read and overwritten. B: 21 words. XOR B into lanes 0..20 of the state, then apply Keccak-f[1600] | one code | `3P + 3200` (`3P + 1600` at depth 24) |

Further semantics:

- **AES grid.** R and K are the rounds and key-schedule substitutions of the key size, as in
  the base spec's Xaes ((R, K) = (10, 40), (12, 32), (14, 52)). The output is stored key-major.
  A tree node expands to two λ-bit children, which is `j = n` blocks. The single-key AES codes
  of the base spec stay, with both modes.
- **Gather.** `s ≥ c` gives a strided gather, `s = 0` repeats one slice L times (broadcast),
  `0 < s < c` gives overlapping slices, and `s = c` is the bulk copy (overwrite) or bulk XOR
  (XOR-write) of the base spec, now up to `W_MAX` words. The base spec's bulk codes stay; the
  two encodings are separate codes.
- **Bit matrices.** A matrix is row-major, each row is `⌈cols/64⌉` words, and bit j of a row
  is bit `j mod 64` of word `j div 64`. In `gf2_matmul` overwrite clears the padding bits of D
  and XOR-write leaves them unchanged.
- **Field vector calls.** Elements are n words, reduced modulo `y^{64n} + p`, except in
  `scale_wide`: it takes a scalar of 3n words and elements of B of n words, and it returns
  elements of 3n words reduced modulo `y^{192n} + p`. In every case p is one word, the last
  word of port A, as for Xclmul in the base spec. The ring is a field when the modulus is
  irreducible, and the result is defined for every p. `mul(n, 1)` is
  Xclmul `n × n`, and `scale_wide(n, 1)` is Xclmul `3n × n`; the base spec's single products
  that these do not cover stay.
- **absorb168.** Port A is both read and written: the call XORs B into lanes 0 to 20 of the
  pre-cycle state, keeps lanes 21 to 24 and permutes. The epoch 1 calls stay: the bare
  permutation `KeccakF` and the absorb at rate 136 `KeccakFXor`.

The calls cover all twelve FAEST sets: n = 2, 3, 4 and `j ≤ 19` fit even four keys per grid
at `W_MAX = 256`, all six modulus tails fit one word, and the commitment hash is `absorb168`
at 128 bits and the epoch 1 rate-136 absorb at 192 and 256 bits. The PRG uses 128-bit blocks
in every set.

**How the FAEST verifier uses the calls.** This table explains the catalogue; it does not
bind a guest.

| Stage | Calls |
|---|---|
| Tree | `aes_grid(k, n, 1)` on runs of contiguous parents, with the heap index of the first parent added to the high word of the IV; children written contiguously; calls split within levels; dummy keys on the hidden paths. The guest validates the opening and patches the supplied seeds in, in the required order, before it uses a level. A parent and its child are never in one call |
| Leaves | Leaves in natural order, with gathers split where the tree stride changes; `aes_grid(k, 2n, 0)` on the IV with `L_total − 1 + i` added to its high word for vector i (the low counter restarts per key); `gather` with w = n, s = 4 and c = 1 (x0) or c = 3 (x1, from word n); `scale_wide` in XOR-write forms `x1 ⊕ u·x0`; the hidden commitment is replaced last, before hashing. EM uses `aes_grid(k, n, 0)`, commits all 2λ bits, uses the leaf seed as the stream key, needs no `scale_wide` and also replaces the hidden commitment last, before hashing |
| Streams and columns | `aes_grid(k, S, 0)` with S = 9, 15, 19 (18 on 256f; 6, 10, 15 for EM) on the IV with `2^31 + i` added to its high word, into a tile; `gf2_matmul` accumulates `U = Σ_j s_j` and `V_b = Σ_j bit_b(j)·s_j` over absolute indices, the dummy included; the output is `V_b ⊕ bit_b(hidden)·(U ⊕ c_i)` with `c_0 = 0`, and each witness correction `c_i` is zero-extended through the masks, on 256s including the high 32 bits of its last word; the hidden bits form a matrix of depth rows and one column, and the hidden correction is one product per output row tile. The first stream contribution to an output tile overwrites, later ones XOR, and the hidden correction is XORed last. No Gray walk |
| Commitment hashing | `absorb168` at 128 bits, the epoch 1 rate-136 absorb at 192 and 256 bits, on blocks in place |
| Masks and lift | `gf2_matmul`, `transpose`, `gather`; the epoch 1 `KeccakF` on a prepared state for the gate hashes, with the final SHAKE bit in lane 20 at 128 bits |
| Constraints and universal hashes | `gf2_matmul` for the bit-linear layers and `d ⊗ Δ`; `scale`, `mul` and `dot`; tables of powers in place of Horner steps |

#### Grouped hash calls

The grouped hash calls are specified at `W_MAX = 512`; their bounds, the `Final` extension and
the ledger assume that profile.

##### Conventions

| Rule | Content |
|---|---|
| Ports | Aligned byte addresses of A, B and D in `x10` to `x12`; no register writes; every read, the old D included, sees memory before the cycle, also when ports overlap; one written span D with committed increment `Δ = old_D ⊕ new`; every output word is checked as `s·old_D ⊕ Δ` (Keccak adds the correction of [Dead ranks and disabled events](#dead-ranks-and-disabled-events)); every actual span, the `Final` extension included, is 1 to 512 words |
| Sizes | 1 ≤ l ≤ 128, 1 ≤ z ≤ 255, 1 ≤ a ≤ 25, 1 ≤ p ≤ 64, 0 ≤ t ≤ 63, 1 ≤ j ≤ 136 and 1 ≤ m ≤ 64 where they apply, within the span and digest bounds. The code fixes the suite and every size |
| Slots | A value slot is w words; reads use the first n bytes and ignore the slack. `Bank` writes zero slack on every path, copies included, and the proof checks the slack of `s·old_D ⊕ Δ` against zero. Otherwise 32 bits of Δ of a 20-byte slot would be unchecked, and two copies of one call could write different Δ, which base rule 8 excludes. Other SHA-2 and BLAKE2 outputs zero their slack. Other short Keccak outputs write and authenticate whole lanes, intermediates included, and the guest cuts them to n bytes before reuse or a root comparison |
| Signature inputs | The input provider supplies aligned raw SLH-DSA advice, or lossless aligned signature fields for lean, SHRINCS and ZPQ-B2SB-160, as `crates/binary-jolt-prover/benches/guests/pq-sig/guest/src/lib.rs::aggregate_inputs` supplies the lean signatures in lane form today. BIP-363 tags and packed 20-byte strings are not aligned slots. The guest validates the original lengths, tags, order and ranges, ignores slot slack and trusts no digest or decision that the host derived. If the raw bytes are bound separately, the guest checks the correspondence, and a ledger charges that conversion separately; the ledger above assumes prealigned inputs |
| Read-only signatures | The prover rejects a write that changes a word of untrusted advice, even if a later write restores it (`crates/binary-jolt-prover/tests/e2e/advice/ranges.rs::protected_ranges_accept_same_values_and_reject_changes_even_when_restored`). The guest therefore keeps signatures read-only and places every output in writable scratch memory, copy lanes, `nodes` handoffs and `Final` extensions included. The pre-cycle snapshot grants no exception for a changed protected word |

##### Context in port A

`Bank`, `Path`, `Forest` and `Final` read 28 words of A, plus the `Final` extension, with byte
strings in increasing memory order. The guest sets every field from the authenticated seed,
checked inputs and the current layer; unused fields are ignored, and no host value is
trusted.

| Words | Content |
|---|---|
| 0–3 | SHA-256 or BLAKE2s chaining value after the cached seed block (SHA words in digest order, BLAKE2 state words little-endian) |
| 4–11 | SHA-512 or BLAKE2b chaining value, in the same orders |
| 12–15 | Seed bytes for `shake-n` and `lean` (the first n bytes are used) |
| 16–19 | The integers layer, tree, type and key pair; the call uses their low 8, 64, 8 and 32 bits |
| 20–27 | Call data: packed digits (`Bank`), the full selector digest (`Forest`), the leaf slot and then the index word (`Path`) |
| 28–59 | The `Final` extension of `max(jw − 512, 0)` words (4, 20, 24 and 32 at j = 129, 133, 134, 136 with w = 4), read-only during the call and counted in the span of A |

##### Addresses

The call writes layer, tree, type, key pair, u and v as zero-extended big-endian fields of
1, 8, 1, 4, 4 and 4 bytes in the 22-byte compressed address (SHA-2 suites, SHRINCS,
ZPQ-B2SB-160, lean), and of 4, 12, 4, 4, 4 and 4 bytes in the 32-byte SHAKE address (FIPS 205
§§4.2, 11, specified). FIPS 205, SP 800-230, stateless SHRINCS and ZPQ-B2SB-160 use the roles
below. Only hypertree parents clear the key pair, and FORS uses layer 0 and the bottom tree
(FIPS 205 Algorithms 8, 11, 17). [SHRINCS stateful](#shrincs-stateful) and
[leanXMSS and leanSPHINCS](#leanxmss-and-leansphincs) give the other layouts.

| Role | Call | Type | Key pair | (u, v) |
|---|---|---:|---|---|
| chain step | `Bank` | 0 | leaf | (base + lane, j) |
| chain ends | `Final` | 1 | leaf | (0, 0) |
| hypertree parent | `Path` | 2 | cleared | (height, index) |
| FORS leaf and node | `Forest` | 3 | bottom leaf | (height, index) |
| FORS roots | `Final` | 4 | bottom leaf | (0, 0) |

##### Hashing per suite

The suites are `sha2-16`, `sha2-24`, `sha2-32`, `shake-16`, `shake-24`, `shake-32`,
`shrincs-sf`, `zpq160` (ZPQ-B2SB-160) and `lean`, in this order. F, H and T are the chain
step, the Merkle node and the hash over many values.

| Suite | F / H / T | Start state | Bytes after the start state | Padding, counter, output | T blocks for j values |
|---|---|---|---|---|---|
| `sha2-16` | SHA-256 for all three | A[0..4), after one nonfinal block seed ‖ 0^(64−n) | address ‖ payload | 0x80, zeros, BE64 bit length counting the cached block; first n bytes | ⌈(22 + 16j + 9)/64⌉ |
| `sha2-24`, `sha2-32` | SHA-256 / SHA-512 / SHA-512 | F: A[0..4) as in `sha2-16`; H and T: A[4..12), after one nonfinal block seed ‖ 0^(128−n) | address ‖ payload | F as in `sha2-16`; SHA-512 with a BE128 bit length; first n bytes | ⌈(22 + jn + 17)/128⌉ |
| `shake-n` | SHAKE256 for all three | zero | seed (n) ‖ address (32) ‖ payload, XORed into the first 136 bytes as little-endian lanes, a permutation after every block | 0x1F, zeros, 0x80 ORed into byte 135 even if shared; first n bytes | ⌊(n + 32 + jn)/136⌋ + 1 |
| `lean` | Keccak-256 for all three | zero | P (20) ‖ address (22) ‖ payload, as above | 0x01, zeros, 0x80 ORed into byte 135; first 20 bytes | ⌊(42 + 20j)/136⌋ + 1 |
| `shrincs-sf` | SHA-256 for all three | as `sha2-16` | the address of [SHRINCS stateful](#shrincs-stateful) ‖ payload | as `sha2-16` | as `sha2-16` |
| `zpq160` | BLAKE2s / BLAKE2s / BLAKE2b, unkeyed, default parameters | F and H: A[0..4) after one nonfinal block of the 20-byte seed zero-filled to 64 bytes; T: A[4..12) after the seed zero-filled to 128 bytes | address ‖ payload | zero fill, not counted; little-endian byte total counting the cached block, 128 more per full T block; final flag on the last block only (totals F 106, H 126, T 150 + 20j, for example 510 and 1,210 at j = 18 and 53); first 20 bytes of the full digest | ⌈(22 + 20j)/128⌉ |

Every F and H call fits in one block after the start state (FIPS 205 §11; RFC 7693 §3;
specified).

##### Messages and digits

For FIPS 205, the SP 800-230 draft and stateless SHRINCS:

| Item | Rule |
|---|---|
| Message (FIPS 205 Algorithms 20, 24) | Pure form `M′ = 0x00 ‖ byte(len(ctx)) ‖ ctx ‖ M` with `len(ctx) ≤ 255`. SHAKE: `H_msg = SHAKE256(R ‖ seed ‖ root ‖ M′)`. SHA-2: `inner = SHA-x(R ‖ seed ‖ root ‖ M′)`, then MGF1-SHA-x over `R ‖ seed ‖ inner` with BE32 counters from 0 (x = 256 at n = 16, else 512). The set's m bytes are taken |
| Indices | The first `⌈ka/8⌉` bytes are the FORS digest. Tree and leaf follow as separately byte-rounded big-endian fields masked to `h − h′` and `h′` bits. Each next layer takes the low `h′` tree bits as its leaf and shifts the tree right by `h′` |
| Digits | Layer 0 signs the FORS public key and each later layer the previous root. Digits of `log2(q + 1)` bits are read most significant first from successive bytes: FIPS 205 takes the high nibble of each byte first; q is the largest digit and `q + 1` the radix |
| Checksum | `c = Σ(q − digit)` over the message digits, written most significant first and left-justified: 2n nibbles plus 3 for FIPS 205 and stateless SHRINCS (`BE16(c ≪ 4)` without its last nibble); for the SP 800-230 128-24, 192-24 and 256-24 sets, SHA2 and SHAKE alike, radices 4, 8 and 4 (q = 3, 7, 3) with 64 + 4, 64 + 3 and 128 + 5 digits (SP 800-230 draft, Table 1). Unused trailing bits are ignored |
| Steps | A layer takes `b = c + q·len₂ − digitSum(c)` steps; in radix 16, `b = 45 + 15(⌊c/16⌋ + ⌊c/256⌋)` |
| Guest checks | Lengths, layer coverage, the final n-byte root against the public key, and the original framing |

##### SHRINCS stateful

The suite `shrincs-sf` follows BIP-363 version 0.2.0 (specified):

| Item | Rule |
|---|---|
| Keys, tag, index, length | Public key seed ‖ sl_root ‖ sf_root. Depth u = 1…255: tag `255 − u`; index x big-endian in `⌈min(u, 32)/8⌉` bytes, `x < 2^min(u, 32)`; signature `531 + ⌈min(u, 32)/8⌉ + 16u` bytes (548 at u = 1, 4,615 at u = 255) |
| L9 | `tag ‖ BE64(x)`, in the layer and tree fields of the compressed address |
| Digest | `inner = SHA-256(R ‖ seed ‖ sf_root ‖ L9 ‖ framed(sl_root ‖ M))`, where the framing is `00 00 ‖ sl_root ‖ M` for an empty context; `digest = SHA-256(R ‖ seed ‖ inner ‖ L9)` |
| Digits | After the cached seed block, SHA-256 of `L9 ‖ byte(22) ‖ digest (32) ‖ zeros(8) ‖ BE16(counter)`; its first 16 bytes are 32 nibbles that must sum to 240, which gives b = 240 |
| `Bank` address | `L9 ‖ byte(16) ‖ BE32(0) ‖ BE32(i) ‖ BE32(j)` |
| `Final` address (chain ends) | `L9 ‖ byte(17) ‖ zeros(12)` |
| `Path` address | For a piece that starts at height h with index y, level j = 1…z: `byte(h + j) ‖ BE64(y ≫ j) ‖ byte(18) ‖ zeros(12)`; bit `j − 1` of y sets the order; a shift by 32 or more gives 0 |
| Split path | The first piece takes the leaf and `(h, y) = (255 − u, x)`; after k levels the next piece takes the previous root and `(255 − u + k, x ≫ k)`. h is in A[16] and y in the word after the leaf. The call checks `h + z ≤ 255`, which keeps every `h + j` below 256. The pieces use exactly u siblings, bottom up: a depth-3 split 2 + 1 hashes at heights 253, 254, 255 |
| Root check | The guest compares the reconstructed stateful root with sf_root |
| Stateless branch | Tag 255, 5,777 bytes, `sha2-16` rules with h = 45 and d = 5, the digest over the framed `sf_root ‖ M` with 24 digest bytes, and the root checked against sl_root. Both branches bind both roots |

One `Path` code per depth serves a batch with few depths. Beyond that the guest splits deep
paths into pieces whose lengths are powers of two and carries h and y across them; dispatch
cost, pointer cost and the number of occupied codes set the threshold.

##### ZPQ-B2SB-160

The suite `zpq160` follows ZPQ-B2SB-160 version 0.5.0-alpha.1 §§2–3, 6, the hash-based
signature for Zcash of draft ZIP 274 (specified):

| Item | Rule |
|---|---|
| Keys and sizes | n = 20; public key seed ‖ root; signature 7,812 bytes; layer heights 8, 8 and 16. The guest compares the reconstructed root with PK.root |
| Message hashes | `I` = BLAKE2b-512 personalized `ZPQMSGv1` over `R ‖ PK ‖ M′`, `62 + len(ctx) + len(M)` bytes; `D` = BLAKE2b-512 personalized `ZPQDGSv1` over `R ‖ seed ‖ I`, 104 bytes; both personalization strings zero-filled to 16 bytes. The guest can compute I, D and G with `Absorb` from personalized states that it computes; the ledger prices ordinary single-block calls |
| Indices | Bits [0, 180) of D: 18 ten-bit FORS indices, most significant first. Bits [180, 212): the position; the three layers take its low 8, 8 and 16 bits in turn. Signer pruning is not enforced |
| Digits per layer | G = the first 20 bytes of BLAKE2s-256 personalized `ZPQWOTv1` over `seed ‖ address (type 0, key pair = leaf, 0, 0) ‖ signed value (20) ‖ BE32(counter)`, byte totals 64 then 66. A set top bit rejects. `Bank` reads bits [1, 160) of G (digit offset 1) as 53 three-bit digits that sum to 232, which gives `b = 371 − 232 = 139`. Any qualifying counter is accepted |
| F, H, T | [Hashing per suite](#hashing-per-suite), with the address roles of [Addresses](#addresses) |

##### leanXMSS and leanSPHINCS

The suite `lean` follows the existing guests and the constants of the lean schemes that they
use:

| Item | leanXMSS | leanSPHINCS |
|---|---|---|
| Signature | `BE32(e) ‖ R ‖` 80 chain values ‖ 32 path nodes | `R ‖` 17 FORS openings (secret, 10 nodes) ‖ per layer a counter, 40 chain values and the path |
| Digest | `Keccak-256(R ‖ P ‖ root ‖ FRAME ‖ M ‖ BE32(e))` | `Keccak-256(R ‖ P ‖ root ‖ FRAME ‖ M)` |
| Indices | key pair and path index e; layer 0, tree 0 | 17 ten-bit FORS indices in bytes 0–21; tree = low 25 bits of the BE32 at byte 22; leaf = low 5 bits of byte 26; heights from the scheme's layer heights |
| Digits | first 20 digest bytes: 80 two-bit digits, most significant first, sum 160, b = 80 | per layer, `Keccak-256(P ‖ encoding address ‖ signed value (20) ‖ the four counter bytes as stored)`; its first 20 bytes are 40 nibbles, sum 375, b = 225 |
| Common | Keccak-256 (delimiter 0x01) over `P (20) ‖ compressed address (22) ‖ payload` with the scheme's address types; FRAME 20 bytes, M 40; public key `P ‖ root`; the input provider supplies values in lane form (three words each); the guest compares the first 20 root bytes | same |

##### Bank

| Item | Rule |
|---|---|
| Ports | A: the context, with l digits of `log2(q + 1)` bits read most significant first from successive bytes of A[20..28), starting at bit 1 for `zpq160`, at bit 256 for base 128 and at bit 0 otherwise, for SHA-2 and SHAKE alike; the code has no separate offset field. B: l start slots (the signature, read-only). D: l end slots in scratch |
| Semantics | For local lane `i < l` with digit `d_i`, x starts as the first n bytes of B[i]; for `j = d_i, …, q − 1`, x becomes the first n bytes of F at `(u, v) = (base + i, j)`. The call writes x to D[i] with zero slack; a lane with `d_i = q` copies. Exact mode requires `Σ(q − d_i) = b` and padded mode `Σ(q − d_i) ≤ b`; otherwise the call traps |
| Fixed sums | `lean`, `shrincs-sf` and `zpq160` use exact mode with `b = lq − target` (80 and 225 for leanXMSS and leanSPHINCS, 240, 139), which enforces the target sum without a second guest check. A verifier that must return false instead of trapping adds a check of its own, which the ledger does not price |
| Split layer | Each layer uses one `Bank`, except in the SP 800-230 256-24 sets, SHA2 and SHAKE, which have 133 lanes and split at lane 128. The first bank covers lanes 0–127 with base 0 and digit offset 0. The second covers the five checksum lanes with base 128 and offset 256 of the same A data, writes its ends to A[28..48) of the next `Final` and reads no output of the first. Both use `base + i` in each address. Exact budgets are `b = c` and `b = 15 − digitSum₄(c)`; fixed padded budgets can use 384 and 15 |
| Code and record | Code: suite, q, base, l, b, mode. Record: `4P + l·v + b·(f + 11 + r + e)`, plus one enable bit per event in padded mode. Each event commits its local lane (7 bits), j (4 bits), the r-bit input, the e-bit output and the compression advice |

Here f, h₀ and t₀ are the advice bits of one F, H and T compression
([Hash record profile](#hash-record-profile)), e = r for SHA-2 and BLAKE2 and e = v for
Keccak, and U is the full state (256, 512 or 1,600 bits).

##### Path

| Item | Rule |
|---|---|
| Ports | A: the context, the leaf slot at A[20..20+w), the index y in the next word and, for `shrincs-sf`, the start height h in A[16]. B: z sibling slots, bottom up. D: one root |
| Semantics | At level `j = 1, …, z` the sibling goes left if bit `j − 1` of y is set, and H hashes the pair at `(u, v) = (j, y ≫ j)` with the key pair cleared, y being the low 32 bits of the index (a shift by 32 or more gives 0). `shrincs-sf` uses its own address |
| Code and record | Code: suite and z with `z·w ≤ 512`. Record: `4P + v + (z − 1)·e + z·h₀` |

##### Forest

| Item | Rule |
|---|---|
| Ports | A: the context, with the full selector digest in A[20..28). B: p interleaved groups of one secret slot and a sibling slots, bottom up, in every mode. D: p slots |
| Semantics | Group g uses tree `i = t + g` and `x = (i ≪ a) + idx`, where `0 ≤ idx < 2^a` holds the a digest bits at absolute bit offset `i·a`, most significant first. Every hash keeps type 3, layer 0 and the bottom tree and key pair. `fors` hashes the secret with F at (0, x), folds a levels at `(j, x ≫ j)` in the order that bit `j − 1` of x sets, and writes the root to D[g]. `leaves` writes F(secret) at (0, x) to D[g]. `nodes` starts from the pre-cycle D[g], skips the secret slot, folds a levels and overwrites D[g] with the root; the old D[g] is bound once, as input and as overwrite source |
| Split | Only `sha2-24` and `sha2-32` use `leaves` then `nodes`, because their F is SHA-256 and their H is SHA-512 and no record links two hash families; `shake-24` and `shake-32` use `fors`. Both calls of a split take the same digest, t, a, p and interleaved B span, and both check all gap addresses. The tiles cover trees 0 to `k − 1` once, in order, and the guest concatenates all roots before the `Final` over the roots |
| Code and record | Code: suite, mode, a, t, p with `(t + p)·a ≤ 512` and `p·(a + 1)·w ≤ 512`; x stays below 2^32. Record: `fors` `4P + p·(v + a·e + f + a·h₀)`; `leaves` `4P + p·(v + f)`; `nodes` `4P + p·(v + (a − 1)·e + a·h₀)` |

##### Final

| Item | Rule |
|---|---|
| Ports | The call reads `A[0..28 + max(jw − 512, 0))` and `B[0..min(jw, 512))`: the context, a read-only extension that starts at word 28, and the first `min(jw, 512)` words. D: one slot. Only w = 4 with j > 128 uses the extension, with 4, 20, 24 and 32 words at j = 129, 133, 134 and 136; it ends at word 59 at most. The call checks the entire actual span |
| Semantics | Hash the context's address with a zero suffix, then the first n bytes of the j values in order (B, then the extension), with the padding or counters of the suite, and truncate to n bytes |
| Code and record | Code: suite and j. Record: `4P + v + (m − 1)·U + m·t₀`, with m the T block count of the suite |

##### Absorb

| Item | Rule |
|---|---|
| Code | Function (SHA-256, SHA-512, BLAKE2s, BLAKE2b, Keccak at rate 136, Keccak at rate 168, in this order); m with m times the block width at most 512 words; fresh or continuing; output, which is the full state (also used for full digests) or a terminal width (SHA 16, 24 or 32 bytes; BLAKE2 20; Keccak 16, 20, 24 or 32) |
| Ports | B: exactly m blocks of 8, 16, 8, 16, 17 or 21 words; SHA reads big-endian words, BLAKE2 and Keccak little-endian. A: absent for fresh SHA and sponge calls; continuing calls read `U/64` state words first. BLAKE2 calls read the controls from word 0 when fresh and from word `U/64` otherwise, and A has 3 or 7 words for fresh or continuing BLAKE2s and 4 or 12 for BLAKE2b. D: `U/64` words, or `⌈bytes/8⌉` for a terminal output |
| Semantics | The call starts from the SHA IV, the default-parameter BLAKE2 state or the zero sponge when fresh, and otherwise from the state in A, which may be a personalized initial state that the guest computed. It compresses the blocks in order; a sponge XORs each rate block into the state, keeps the capacity and permutes. The guest pads SHA and sponge messages exactly once across calls. The call writes the full state or the requested leading bytes under the slot rules |
| BLAKE2 controls | The preceding byte total T (one word for BLAKE2s, two for BLAKE2b), the byte count u of the last block and a final word in {0, 1}, as separate 64-bit fields in increasing address order, low word first. T is block-aligned and 0 when fresh. u is the block size unless final; when final, `1 ≤ u ≤` block size (u = 0 only for the empty message, with m = 1 and T = 0). The call requires bytes `[u, blockBytes)` of the last block to be zero. Block `k < m` (counted from 1) uses the total `T + k·size`, and block m uses `T + (m − 1)·size + u`, both checked for overflow. The all-ones final mask applies only at block m with the final bit set, and a shortened output requires the final bit. Without u, BLAKE2s messages of 65 and 66 bytes that end in zeros would share their padded blocks, first total and final flag, though not their final totals |
| Record | `(3 + [A present])·P` + written bits + `(m − 1)·U` + m·advice; the control gates are charged separately |

#### Encodings

`absorb168` is custom-1 `funct7 = 0x28`, `funct3 = 0`: block 2 of the base map at index 64,
ADVICE `256·2 + 8·8 + 0 = 576`. The other words of `funct7` 0x28 stay unassigned.

Every other call of this spec is on custom-2 (opcode 0x5b), which no Binary Jolt add-on uses
today. `funct3` selects the family, and the other 22 bits form the payload
`x = rd | rs1 << 5 | rs2 << 10 | funct7 << 15` (the register fields and `funct7`,
concatenated low first). The operation code is

`ADVICE = 2048 + 2^22·funct3 + x`,

inverted by division after subtracting 2048 and validated by re-encoding. The two ranges are
disjoint, because every ADVICE value of the base map is below 2,048 (block 7 ends at 1,919).
Fields are packed low first; unused bits are zero.

| `funct3` | Family | Payload |
|---:|---|---|
| 0 | `aes_grid` | key size as `n − 2` (2 bits), `log2 k` (3), `j − 1` (5), δ (1) |
| 1 | `gather` | mode (1), `w − 1` (2), `c − 1` (2), s (6), `L − 1` (9) |
| 2 | `transpose` | mode (1), `m − 1` (10), `k − 1` (10) |
| 3 | `gf2_matmul` | the zero-based ordinal of `(m, k, p, mode)` in lexicographic order over the domain of `W_MAX = 512`, 22 bits; 2,306,568 codes, with p in 1..63 or a positive multiple of 64 and p = 64 counted once, which gives `2·(63 + ⌊512/max(m, k)⌋)` codes per (m, k) |
| 4 | field vector | operation (2: `scale` 0, `mul` 1, `scale_wide` 2, `dot` 3), `n − 2` (2), `L − 1` (7), mode (1) |
| 5 | `Bank` | the zero-based ordinal of `(suite, q, base, l, b, padded)` |
| 6 | `Path`, then `Forest` | the ordinal of `Path (suite, z)`, then of `Forest (suite, mode, a, t, p)` |
| 7 | `Final`, then `Absorb` | the ordinal of `Final (suite, j)`, then of `Absorb (function, m, continuing, output)` |

The mode fields differ by family. In families 1 to 4, mode 0 selects overwrite and mode 1
selects XOR-write. The grid and every grouped hash call overwrite. In `Bank`, padded false
means an exact budget and true means an upper bound, and both modes overwrite. The `Forest`
mode selects `fors`, `leaves` or `nodes`, in that order. The ordinals of families 3 and 5 to 7
each start at zero and run over the domain of `W_MAX = 512`. The hash ordinals run over the
family's admitted tuples in lexicographic order of the listed fields, with false before
true, the suites in the order of [Hashing per suite](#hashing-per-suite), the `Forest` modes
in the order `fors`, `leaves`, `nodes`, the `Absorb` functions in the order of
[Absorb](#absorb), and the full-state output before the terminal widths in increasing order.
Lengths and counts are positive, offsets and b nonnegative, and every bound of
[Grouped hash calls](#grouped-hash-calls) holds.

Admitted hash tuples, with their counts (derived):

| Family | Admitted values | Codes |
|---|---|---:|
| 5 | q is the largest digit: 15 or the SP 800-230 value (3, 7, 3 at n = 16, 24, 32) for the SHA-2 and SHAKE suites, 15 for `shrincs-sf`, 7 for `zpq160`, 3 or 15 for `lean`. base is 0, or 128 for n = 32, q = 3 and `l ≤ 8`. `0 ≤ b ≤ min(1,023, lq)`. Both modes are admitted, and the fixed-sum suites use exact mode. `2·Σ_l(1 + min(1,023, lq))` is 49,792, 115,840 and 193,396 for q = 3, 7, 15, over five, three and eight suite choices, plus 464 base-128 codes | 2,144,112 |
| 6 | `leaves` and `nodes` only for `sha2-24` and `sha2-32`, `fors` for the other suites, no `Forest` for `shrincs-sf`. 1,701 paths and 234,767 forests | 236,468 |
| 7 | 1,224 finals and 1,692 absorbs | 2,916 |

Each family stays below 2^22 = 4,194,304 ordinals. The catalogue of record types is public and
fixed for the epoch: 2,518,000 types for the FAEST families at `W_MAX = 512` and 2,268,358 at
256, each counting the 371 types of the base spec and `absorb168`, plus the 2,383,496 hash
codes at 512 (derived). The hash families were counted at 512 only. The numbering never depends
on the profile. The decoder first decodes a word over the full domain, and then the profile
rejects a code of a disabled family or a code whose spans exceed its `W_MAX`, without
renumbering the others. For example, `gf2_matmul(128, 1, 1)` in overwrite mode has ordinal
2,289,416 and spans of 128, 1 and 128 words. It is valid at `W_MAX = 256` although its ordinal
exceeds 2,179,456, the number of matrix codes that fit that profile (derived). Two encodings
with the same semantics, such as `gather` with `s = c` and the base bulk copy, are separate
codes with distinct identifiers.

Rejected on custom-2: a nonzero unused payload bit, an invalid size, an ordinal outside the
family's full domain at `W_MAX = 512`, a span above the profile's `W_MAX`, a code of a disabled
family, compressed forms, and `funct3` of a family whose add-on is disabled. As for custom-1 in
the base spec, the instruction decoder and the strict ELF path report an unknown word as a
malformed image and a valid word of a disabled add-on as an illegal instruction. An add-on
enables its own families only.

#### Records and checks

Every record holds the pointers of base rule 8, the Δ of each written word and the advice of
its check, as in the base spec.

##### AES grid

The kernel of the base spec's Xaes: committed inverses, one quadratic layer, 32 lanes and the
factored gate layout. A record has k key schedules and `k·j` blocks.

- **Counters.** The block counter `c_0 + t` is computed once per record and shared by all
  keys (`j − 1` additions). For δ = 1 the tweak `c_3 + i` is computed once per key and wired
  to all j blocks of that key (`k − 1` additions). Each addition is the 31-gate adder of the
  base form, with constants masked before extension and no carry-chain bits: with d the live
  bit times t or `δ·i`, `z_0 = a_0 ⊕ d_0`, the carries are `c = z ⊕ a ⊕ d`, and the 31
  majority gates on bits 0 to 30 fix z modulo 2^32.
- **Outputs.** The final inverse bytes are derived from `D_pre ⊕ Δ` for every final block,
  as in the base spec. On dead ranks the sums, schedules and outputs vanish and force Δ = 0.
- **Layout.** The packing axes are (tile, key, block), (tile, key), (tile, `t > 0`) and, for
  δ = 1, (tile, `i > 0`), with 32 planes per adder axis. The schedule walk of key i is seeded
  with its schedule weight and the sum of its j block weights. The single-key adders of the
  base spec keep their own regions. At the dense FAEST counts with 32-rank tiles the block
  axes are 2^19, 2^20 and 2^21 and the gate cube exponents N are 27, 28 and 29 (derived);
  other capacities and groupings change them.
- **Error and grinding.** The native loss is `(3N + 63)/Q` per cube of exponent N, with the
  phase ledger and grind bits of the base spec's AES test (`⌈log2 N⌉` bits for the residual
  point, 6 for the lane polynomial, 1 per round).

##### Gather and transpose

The linear zero test of the base spec's bulk calls: at a random rank, word and bit point,
`D_pre + Δ` (overwrite) or Δ (XOR-write) equals the public linear reindexing of A, on all
words of D. There are no sum-check rounds and no advice. h is the rank exponent.

- **gather.** A source word x has the weight `Σ eq(u, i·cw + r)` over all `(i, r)` with
  `i·sw + r = x`, times `eq(v, b)` on bit b. Holes have weight zero; broadcast and
  overlapping slices add their contributions to the source word in the public word table
  before any tensor is built, and the 64-term charge applies to the resulting windows. Error at most
  `(h + ⌈log2 z⌉ + 6)/Q` for z written words.
- **transpose.** The verifier draws v on the `⌈log2 k⌉` output-row bits and u on the
  `6 + ⌈log2 ⌈m/64⌉⌉` padded column bits of D. `D[j, i]` has the weight
  `eq(v, j)·eq(u, i)` for every stored bit, padding included; `A[i, j]` has that weight for
  `i < m` and `j < k` only, with v split into the word and bit parts of A (unused high bits
  fixed to zero when `k < 64`) and one correction term for the last input word. Overwrite
  therefore clears the padding of D and XOR-write leaves it unchanged. Error at most
  `(h + ⌈log2 k⌉ + 6 + ⌈log2 ⌈m/64⌉⌉)/Q`.

The pre-read and Δ claims are fixed before the gather coefficients, and both are
authenticated, as for the base bulk calls. The final grinding charges of these draws and
their gather mixes are open until the phase grouping is fixed, as for the base bulk calls.

##### Bit-matrix product

After the commitment the verifier draws a row point `ρ_m`, a column point `ρ_p` (word and bit
coordinates of D) and a rank point τ. With
`a(g, t) = Σ_i eq(ρ_m, i)·A_g[i, t]`, `b(g, t) = Σ_j eq(ρ_p, j)·B_g[t, j]` and
`r(g) = Σ_{i,j} eq(ρ_m, i)·eq(ρ_p, j)·R_g[i, j]`, where `R = D_pre + Δ` (overwrite) or Δ
(XOR-write) over all stored bits of D, the member proves

`Σ_{g,t} eq(τ, g)·(a(g, t)·b(g, t) + [t = 0]·r(g)) = 0`.

- The member has degree 3 in the rank variables and 2 in t, runs `h + ⌈log2 k⌉` rounds and is
  hosted in `spartan.outer`. Bits are the field elements 0 and 1, and the member therefore
  needs no quotient and no advice. Indices `t ≥ k` are zero-extended, and the selector `[t =
  0]` is the multilinear `Π_b (1 + t_b)`.
- `ρ_p` has `6 + ⌈log2 ⌈p/64⌉⌉` coordinates and covers every stored bit of D, and the weights
  of B are zero for `j ≥ p`. The padding of the product is therefore zero: overwrite clears
  the padding of D (the padding of `D_pre` enters through the routed read, which handles
  scratch that is not zero), and XOR-write has Δ = 0 there.
- The endpoint values a, b and r are gathers of memory and of Δ with factored weights, at
  most two terms per operand for a partial last word. Reads are masked on dead ranks before
  extension and Δ is not. A dead rank therefore forces Δ = 0.
- Error before batching and rounds at most `(h + ⌈log2 m⌉ + 6 + ⌈log2 ⌈p/64⌉⌉)/Q`.

##### Field vector checks

As for the base spec's Xclmul. The field vector calls share one fresh α per proof with
Xclmul. In every call p is the last word of port A, and `R = D_pre + Δ` (overwrite) or Δ
(XOR-write).

- `scale`, `mul` and `scale_wide` use the identity per element,
  `A(α)·B(α) + Q(α)·(α^{64n} + p(α)) + R(α) = 0` (`α^{192n}` for `scale_wide`), and prove the
  residual on rank times element with eq, degree at most 3 and `h + ⌈log2 L⌉` rounds. Both
  scale operations broadcast a: the extension of a does not depend on the element. The proof
  commits, per element, one quotient of n words and one Δ of the output width (3n words for
  `scale_wide`, n words otherwise).
- Only `dot` uses a summed identity, with one quotient and one Δ per rank: `Σ_i A_i·B_i` has
  degree at most `128n − 2`, and one division by the monic modulus therefore determines
  `(Q, R)`. The member proves
  `Σ_{g,i} eq(τ, g)·(a(g, i)·b(g, i) + [i = 0]·(q(g)·(α^{64n} + p(g)) + r(g))) = 0`. The
  selector applies to the quotient and the result only, and there is no random weighting
  over i.
- Unused elements are zero-extended, Q and Δ included. Exponents restart per element, and p
  is logical word zero. On a dead rank the masked reads give `y^{64n}·Q + Δ = 0`
  (`y^{192n}·Q + Δ = 0` for `scale_wide`) with disjoint supports, and both therefore vanish; the
  monic coefficient, `α^{64n}` or `α^{192n}`, is unmasked on every allocated rank.
- Error at most `(128n − 1 + h + ⌈log2 L⌉)/Q` for `scale` and `mul`,
  `(256n − 1 + h + ⌈log2 L⌉)/Q` for `scale_wide` and `(128n − 1 + h)/Q` for `dot`, with the
  round, batching and link losses charged as for Xclmul. Example: the FAEST-256s trace
  counts 1,920 `scale_wide(4, 32)` calls (measured), the largest field relation of that set. At
  C = 2,048 (h = 11) the loss numerator `256·4 − 1 + 11 + 5 = 1,039` requires 11 grind bits
  before the other losses of the shared squeeze (derived).

##### absorb168

The call XORs the 21 words of B into lanes 0 to 20 of the pre-cycle state in A, keeps lanes
21 to 24, applies Keccak-f[1600] and overwrites all 25 words of A. Relative to the epoch 1
`KeccakFXor` it adds input weights for lanes 17 to 20 and no layer or round. The error terms of
the base spec's Xkeccak apply at the selected depth. The FAEST gate hashes are a separate use:
they call the epoch 1 `KeccakF` on a prepared state, with the final SHAKE bit in lane 20 at
128 bits.

##### Order, discharge and grinding of the batched calls

- The bit table is committed and the hash and AES phases run first. At the start of the outer
  phase the verifier draws α and the points of all hosted members in one squeeze. The
  endpoint values are absorbed before the gather coefficients are drawn, and the memory steps
  follow unchanged. A member of length `h + 7` may prepend one outer round.
- Before any draw, the statement, the profile, the shapes, the counts, the placement, the
  pointers and the committed increments determine the virtual pre-cycle memory, as for
  Xclmul in the base spec.
- In overwrite mode the result claim is split as `r = d_pre + delta`, and both parts are
  checked and absorbed before the mix. Live pre-reads are routed, both write terms are
  retained, and the unmasked Δ and Q claims over the capacity spans go to `reduce.cycles`
  before its coefficients are drawn. No call of this spec uses a post-state residual.
- The grinding plan registers, per squeeze, the largest sum of losses over the relations in
  it: the point losses above, the shared powers of α, the linear mix, every round, split and
  gather, slot sharing included. `RelationSet` is a 64-bit set today, and
  `crates/binary-jolt-verifier/src/grinding/phase.rs::RelationSet::of` maps every tag of 63 or
  more to bit 63, whatever the number of active relations. The set is widened, or the plan
  accounts for the tags that share bit 63.

##### Hash record profile

This profile applies to the grouped calls and to the hash calls of the base spec, cold
updates and claim absorbs included; the ISA semantics of the base calls do not change. With
the base spec's records the ordinary calls would keep the Keccak checkpoints and the larger
SHA-2 and BLAKE2 records.

| Function | Advice bits per compression | Base spec | Change |
|---|---:|---:|---|
| SHA-256 | 2,832 | 4,032 | commit `a′` and the carries of `e′` in every round and of `W_t` for `t ≥ 16`; derive W |
| SHA-512 | 7,280 | 10,416 | the same |
| BLAKE2s | 5,600 | 6,240 | carries every 8 bits |
| BLAKE2b | 13,632 | 15,168 | carries every 8 bits |
| Keccak-f | 0 | 1,600 | depth 24, no middle state |

- **SHA-2 with derived schedule words.** For word width m, R rounds and segment width s, the
  record commits every `a′` and the carries entering bit positions s, 2s, …, m − s of every
  `e′` and of every `W_t` for `t ≥ 16`. The circuit derives
  `e′ = a′ + d − Σ₀(a) − Maj(a, b, c)` as in the base spec and checks each segment carry
  against the preceding segment (initial carry 0) after carry-save reduction. Rounds `t < 16`
  check the forward equation with the block words. For `t ≥ 16` the circuit rebuilds
  `W_t = e′ + ¬d + ¬h + ¬Σ₁(e) + ¬Ch + (4 − K_t) mod 2^m` (each complement adds −1, and the 4
  cancels them) and checks the full schedule equation. The schedule fixes `W_t` from earlier
  words, the inverted round equation then fixes `e′`, and the base spec's argument fixes `a′`.
  The feed-forward sums that the output needs are checked. The advice is
  `Rm + (2R − 16)(m/s − 1)` bits, outputs excluded: 2,832 and 7,280 at s = 4, 2,384 and 6,128
  at s = 8 (derived). The ledger uses s = 4 until H2 measures both.
- **SHA-2 depth.** An XOR-contracted schedule bounds the SHA-2 core by 14 layers at s = 4 and
  22 at s = 8 (derived): `e′` at depth `s + 1`, W at `2s + 3`, its boundary checks one layer
  later and the schedule check at `2s + 6`. This is an upper bound, not a generated schedule,
  a minimum or a timing.
- **BLAKE2.** Two a sums and two sets of c boundary carries per G give `2G(m + m/8 − 1)` bits:
  5,600 and 13,632 at G = 80 and 96 (derived). The chronological induction of the base spec
  still applies. The depth is nine, excluding the variable control arithmetic of `Absorb`.
- **Truncated outputs.** For the SHA-2 calls of the base spec and the grouped SHA-2 calls, a
  circuit shape per public output width replaces the base spec's terminal circuit, which
  carries all eight feed-forward sums with advice for the unwritten ones. A terminal
  compression builds only the feed-forward sums that its output width needs, because a public
  mask cannot reach derived SHA wires (base spec, mixed widths), and it omits the unwritten
  sums and their advice. For a terminal SHA-256 compression the output bits fall from 256 to
  8n. Continuing blocks keep the full state and its updates, and RAM slack counts separately
  from meaningful bits. The base tests of mixed widths, aliasing and untouched memory stay. In
  this profile the base test that corrupts an unwritten feed-forward advice bit corrupts a
  constrained carry or a written output instead, because that advice no longer exists.
- **Keccak at depth 24.** The grouped Keccak record sizes of this spec assume depth 24. At
  depth 12, which stays enabled until certification, every permutation adds a separate
  1,600-bit middle checkpoint, including each `Bank` event, each internal block and each
  ordinary call, and the base checkpoint check and its loss stay. Checkpoint tamper tests run
  whenever checkpoints exist. One segment of 24 layers removes the middle checkpoint and its
  loss, and the records omit those cells and that check only after certification.
  The capacity tiles, the height vectors bound before each draw, the public gaps, the
  independent output checks and the merge loss of the base spec's Xkeccak stay. The wrapper,
  admission, the ticked and unticked phase budgets and the grinding certificate need
  rebuilding before the profile is enabled. [Open decisions](#open-decisions) gives the cost
  of each depth.

The prover cost of these layouts is not measured (H2).

##### Bank check

| Part | Statement |
|---|---|
| Commitments | Before any challenge the proof commits the pointers, the event labels (local lane, j), inputs, outputs, enables, Δ and advice, and binds the code domains and the initial memory |
| Products | Per live rank, the left product contains each start `(i, d_i, B[i])` once and each event's successor `(lane, j + 1, out)`; the right product contains each end `(i, q, D[i])` once and each event's predecessor `(lane, j, in)`. An event enters each side as `1 + E·(factor + 1)`, with the same committed Boolean enable E in both factors; exact mode sets E = 1. A disabled live event has zero labels and input, still proves its actual hash under the rank's context and contributes 1 to each side. Both trees pad with ones, and the proof compares the two roots of each rank separately |
| Bindings | Enabled events prove `lane < l`, `j < q` and `j + 1` as an integer without wrap. Each event binds its hash preimage to the rank's address, `base + lane`, j and the committed input, and its hash output to its whole e-bit output. Tuples compare exactly r value bits, and the next step reads the first n bytes. Starts bind to B, digits to A and ends to `s·old_D ⊕ Δ` with zero slack. A budget violation traps |
| Sufficiency | Fix a rank and a lane with digit d, and let `N_j` count its enabled events at step j, with `N_{−1} = N_q = 0`. Multiset equality gives the count identity `N_j + [j = q] = [j = d] + N_{j−1}`. Hence `N_j` is 1 on `[d, q)` and 0 elsewhere, and the value at each occupied step is B[i] first, then the preceding hash output, and D[i] last; for d = q the endpoints agree directly. Repeats, missing edges and extra paths fail, also for equal values, and out-of-range labels fail before the induction. Per-rank roots prevent exchanges between ranks; pooled products would need the rank and the code in each tuple. The number of enabled events is forced, also at b = 0 |

The per-chain call of [Alternatives Considered](#alternatives-considered) stays the fallback
if an independent review of this check fails. That review, with the `Bank` rejection tests,
comes before any circuit work.

##### Fingerprints and the error bound

| Part | Statement |
|---|---|
| Family | A tuple with bits x maps to `X₀ + Σ_i X_i·x_i`, with independent uniform coefficients, `X₀` included, drawn after the commitments and shared by both sides. Each factor is monic in `X₀`, and unique factorization separates unequal multisets, also with repeated factors in characteristic two. Total degree at most `b + l` bounds the loss by `(b + l)/Q` per false live rank; draws shared across ranks give the union bound `Σ_c L_c(b_c + l_c)/Q` |
| Reductions | Each auxiliary fan-in-two layered reduction with z instance bits, s′ padded wire bits and D layers, relays included, loses at most `(z + s′ + D(3z + 5s′))/Q`: the initial residual point, then per layer z cubic and `2s′` quadratic rounds and a degree-s′ line. This covers both product trees (depth `⌈log2(b + l)⌉`), the endpoint comparison and the range, successor, enable and dead constraints. Separate reductions add up, each fresh independent residual mix adds `1/Q`, and internal tree nodes need no commitments |
| Total | The hash, order, merge, router, memory, opening and transcript losses add to these. The total and the grinding charges are frozen once the actual widths, phase order and source reductions are fixed (open) |

##### Handoffs

`Path`, `Forest`, `Final` and `Absorb` pass each instance's output to the next. Cells are
indexed by code, rank, tree, local step and bit. Within one chain of L instances the map
sends input `t + 1` to the authenticated output cell of t only for `0 ≤ t < L − 1`, crosses no
tree or rank boundary and preserves the other coordinates. Initial inputs and terminal outputs
are routed separately, with tile offsets, partial spans and gaps. The verifier evaluates the
successor extension with a binary carry and an endpoint comparison, summing both bit choices
with source and destination equality weights per digit, in `O(log L)` per aligned piece. The
map is public and linear and adds no cells and no statistical loss.

##### Merkle order

The proof binds the hash-input claims before mixing them, then reduces the swap term
`bit·(cur ⊕ sib)` under the hash-input weights with separate selector and value extensions:
`left = cur ⊕ swap` and `right = sib ⊕ swap`, and a set bit puts the sibling left. One
independently mixed residual test over m bits (padded rank, path, level and payload bit)
loses at most `(1 + 4m)/Q`; separate tests add up. No swap vector is committed.

##### Dead ranks and disabled events

A dead rank (s = 0) is not a disabled live event.

- On a dead rank the proof masks by s, before extension, every RAM read and every inserted
  literal: padding, lengths, seeds and IVs, flags, counters, the SHA complement units and the
  bits of `(4 − K_t) mod 2^m`, in addition to the sources of base rule 9. For the batched
  calls it masks the memory reads and the AES constants of base rule 9.
- It does not mask Δ, committed advice, quotients, the monic coefficients `α^{64n}` and
  `α^{192n}` or the Keccak round constants.
- Explicit residuals force dead labels, inputs, enables, handoffs and Δ to zero; dead
  factors are neutral, and live-only tests are gated.
- Each Keccak output is checked against the stored handoff or `s·old_D ⊕ Δ`, plus
  `(1 + s)·f(0)` on the checked lanes; the stored zero passes onward, and gap states are
  public. Every hash equation stays active: with these masks, dead SHA-2 and BLAKE2 sources
  map to zero, and the zero handoff is checked at every Keccak step.
- A disabled live event instead hashes zero-label data on a live rank and contributes the
  factor 1 ([Bank check](#bank-check)).

##### Wide ports in the proof

The proof closes all auxiliary exits and the RAM and cell splits before `router.slots`, runs
the native hashes before `spartan.outer` and absorbs dependent claims before their batching
draws. Live reads, the old D included, go through the cycle and memory checks. Δ enters the
write history once, both write-address checks stay, and the committed sources open through
`reduce.cycles`, `open.columns` where it applies, and the commitment opening. The actual
weight splits and distinct rank points of the widest ports still need pricing (B1, H4).

#### Placement of the records

Every record goes into the one committed bit table through the existing segment allocator
(`crates/binary-jolt-arith/src/family/segments.rs::Site`), with the separate pointer,
increment and advice rectangles of base P2; no call gets a commitment of its own. The table
grows as in the base spec, up to `log2(P_C·T) ≤ 32`
(`crates/binary-jolt-arith/src/family/segments.rs::MAX_LOG_ROWS`).

The new records are much wider than the base spec's. A `Bank` record of SLH-DSA-SHA2-128s at
the mean of 267 steps has `4,976 + 267 × 3,099`, about 832 thousand bits, and an `aes_grid`
record of 64 AES-128 keys with j = 4 has 348,160 bits plus pointers and counters (derived). The
base spec already lists the cost of placing wide rectangles as not measured; R1 and B1 measure
it for these widths. An earlier estimate on paper put FAEST-128s at about 559 M record and
trace bits under a different call catalogue ([FAEST committed bits](#faest-committed-bits)). At
`T = 2^17` that estimate exceeds the 536,870,912 cells of sixteen sheets. The actual records
and placement need a recount before a sheet count is chosen.

#### Stage order

This section places each new check in the terms of the
[stage-declarations spec](stage-declarations.md), extending the stage order of the base
spec. No step consumes a claim before it is bound. The diagram gives one admissible order, in
which AES immediately precedes `spartan.outer`. Any admissible order binds the hash claims
before the reductions that depend on them, finishes every auxiliary exit and split before
`router.slots`, and absorbs each claim before the verifier draws its mixing coefficients. The
agreement test of the stage-declarations spec pins the order that the implementation chooses.

```text
Bound statement, placement and bit table
  → hash chains (Keccak with absorb168; SHA-2 and BLAKE2; the grouped hash compressions)
  → grouped-hash reductions (Bank products, Merkle order, ranges and successors)
  → AES (single-key regions and grid regions)
  → spartan.outer (Xclmul, gf2_matmul and field vector members)
  → straddle checks → bulk, gather and transpose bindings → router.slots → router.cycles
  → memory.read → applicable image, advice and continuation steps
  → memory.value → memory.bytecode → reduce.cycles
  → open.columns on growth → bit table and applicable auxiliary/advice openings
```

| Check | Kind | Position | Claims handed on |
|---|---|---|---|
| Keccak-f for `absorb168` and the Keccak suites; SHA-2 and BLAKE2 compressions of the grouped calls | the bit-layer GKR of the chains phase, extended | before `spartan.outer`, after the statement, the placement and the bit table are bound | hash inputs and outputs to the grouped-hash reductions; RAM claims to `router.slots` gathers and `memory.read`; cells to `reduce.cycles` |
| `Bank` products, Merkle order, ranges, successors and enables | auxiliary layered reductions, a new path with its own framing | after the hash chains, before `router.slots`; before AES in the diagram's order | cell claims before the family coefficients of `reduce.cycles`; RAM claims before the gather mixing |
| Handoffs | a public linear map in the verifier | inside the grouped-hash reductions | no cells of their own: their weights go to the authenticated predecessor cells, and the initial inputs and final outputs are routed separately |
| AES grid | new regions of the AES zero test | the AES phase, immediately before `spartan.outer` | as for the base AES test |
| `gf2_matmul` and field vector identities | hosted member groups of `spartan.outer`, one member per code with C > 0 | `spartan.outer` | a, b, p and `d_pre` to `router.slots` gathers; q and delta to `reduce.cycles` |
| `gather` and `transpose` zero tests | adjacent bindings, each with an identity function, beside the base bulk tests | after the straddle value checks, before `router.slots` | pre-state reads to `router.slots` gathers; Δ to `reduce.cycles` |
| Port links, coverage and family checks | hosted members of the `router.cycles` and `memory.bytecode` ports groups | as in the base spec | as in the base spec |

**Grouped-hash reductions.** The fingerprint coefficients are drawn after the bit table and
the hash chains bind every label, input, output, enable and Δ. The reductions cannot be members of
`spartan.outer`, because they interleave draws and absorbs, as the AES test does, and that
engine runs one uninterrupted reduction before it reads endpoints.

**Outer members.** The `gf2_matmul` and field vector members are new variants of
`crates/binary-jolt-verifier/src/verifier/outer.rs::OuterMember` in new groups of
`crates/binary-jolt-verifier/src/verifier/outer.rs::OuterShape`, beside the Xclmul group of
the base spec. Each has degree 3 and implements the engine's `Hosted` trait, like
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs::ProductHost`. The draws of α, the mix
and the points happen at the stage, before the engine's coefficient step. A longer member
prepends rounds through `crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule`.

**Hashes.** The chains phase of `crates/binary-jolt-verifier/src/chains.rs::Chains`, which the
base spec already generalizes to SHA-2 and BLAKE, gains the grouped-call instances, the
per-width terminal shapes, and the Keccak profile of depth 24 if it is adopted.

The order of the new groups within each shape is open; the implementation fixes it, and the
agreement test of the stage-declarations spec pins it.

#### Changes to the format, the verifier and the base spec

All of these change proof bytes or interfaces in epoch 2.

- **W1, port width.** Base rule 7 allows `W_MAX` words. The limits of
  [Wide ports](#wide-ports) change together: `MAX_RECORD_SLOTS`, `MAX_WORD_LANE_BITS`, the
  geometry and capacity check of `PortFamily::check`, the carry digits and keys of
  `ColumnLayout`, the slot degrees of `RecordCheck`, and the term splits of the bridge. The
  per-span overflow member of `PortFamily::bounds` stays separate, with last offset
  `words − 1`.
- **W2, record header.** Base P1 widens the record type identifier and the type count to 16
  bits; this spec widens both to 32 bits, because the catalogue has millions of types. The
  catalogue-sized arrays become sorted sparse declarations whose lengths are checked before
  allocation, and the profile and the full identifiers are bound through continuation.
  Capacities and live counts stay 32-bit.
- **W3, tracer buffers.** Base P3 sizes the buffers for 32-word ports; this spec sizes them at
  `3·W_MAX` snapshot words and `W_MAX` post words, in the Rust and C layouts, the scout,
  `SourceProgram::execute_port_call_mode` and `TapeReplay::port_output`, with the size
  assertions and access fingerprints of base P7.
- **W4, decoder and keys.** A custom-2 arm of `decode_instruction` reads the full word before
  the fallback, because the key that it builds today holds only the opcode, `funct3` and
  `funct7`, and `Bytecode::source_row` rejects nonzero register fields. The digest, class,
  provider, cache and link keys are widened end to end. Base rules 3 and 4 and base P5 to P7
  apply to the custom-2 calls. On custom-1, `absorb168` changes the totals of the base spec's
  decoder test: with it enabled, the enumeration gives 302 assigned pairs, 722 unassigned
  pairs and 87 empty rows, and with only Xclmul disabled it gives 248 executable pairs, 776
  rejected pairs and 94 rows without an executable pair. The zero-register and full inverse
  checks stay on custom-1. Fresh SHA and sponge `Absorb` calls have B and D but no A. They
  enumerate two consecutive active ports, B at `x11` and D at `x12`, with no dummy A pointer,
  because `crates/binary-jolt-isa/src/ports.rs::PortCall::ports` stops at the first absent
  port and base P5 covers only calls with A and D. Tests cover both through decode, tracing
  and replay.
- **W5, CUDA.** The routing of calls above five lane bits to a checked CPU path, then the
  device changes of [Wide ports](#wide-ports).
- **W6, grinding.** Per-squeeze registration of the batched calls, the grouped-hash
  reductions and, if adopted, the 24 Keccak layers; `RelationSet` widened, or the grinding plan
  accounts for every relation tag of 63 or more sharing bit 63, since `RelationSet::of` maps
  those tags to the top bit whatever the number of active relations; the grinding certificate
  covers every new phase.
- **W7, Keccak depth.** If depth 24 is adopted: the wrapper of
  `crates/binary-jolt-keccak/src/wrapper.rs::PermutationStatement` and the schedule of
  `crates/binary-jolt-keccak/src/schedule.rs::EventSchedule` admit depth 24, the phase
  budgets and the certificate are rebuilt, and the wire bound of
  `crates/binary-jolt-verifier/src/admission/wire_bound.rs::FrontEndNonceInventory::PEAK_NATIVE_SITES`
  follows. Only after certification do the records omit the middle checkpoint cells and the
  checkpoint check. Until then depth 12 keeps them, with the base checkpoint tamper tests.
- **W8, base hash records.** The SHA-2, BLAKE2 and Keccak records of the base spec follow the
  [Hash record profile](#hash-record-profile), and the base spec's 4-bit SHA-2 layout and its
  BLAKE carries every 4 bits are replaced for SHA-2 and BLAKE2 (BLAKE3 keeps the base layout).
  For SHA-2 a shape per public output width replaces the base spec's eight-sum terminal
  circuit. The base acceptance test that corrupts an unwritten feed-forward advice bit becomes
  a test that corrupts a constrained carry or a written output.
- **W9, port roles.** The base spec's `XorWrite` access and its new lowering roles serve the
  batched calls. `Bank` checks the slack of its output; `nodes` binds the old D once as input
  and overwrite source; `Final` reads its extension in port A.
- **W10, member limits.** The new outer members and port groups count toward the 144
  front-end members of `MAX_FRONTEND_MEMBERS`. How many codes one program may occupy under
  that bound is open, as in the base spec.

#### Open decisions

These decisions are for the maintainers. Each lists what each side costs.

1. **Exact or padded step counts in `Bank`.** Base rule 8 publishes the capacity and the live
   count of every code, and its coverage check counts odd multiplicity, not canonical
   multiplicity. Binary Jolt proofs are not zero-knowledge (`README.md`), and neither an
   ordered list of layer checksums nor secrecy follows from these headers.
   - *Exact counts* (one honest record per execution) publish the histogram of b per public
     code, across the layers and signatures that the proof does not tell apart. In radix 16,
     `b = 45 + 15(⌊c/16⌋ + ⌊c/256⌋)` strictly increases with `⌊c/16⌋`: SLH-DSA-128s has 31
     values and skips 285, and a singleton or separately identifiable layer reveals
     `⌊c/16⌋`. Other radices follow their checksum formula, and the first bank of each
     SP 800-230 256-24 split publishes the histogram of c itself. The fixed-sum suites have
     no variable total. Cost: the mean, 7.00 Mbit per SLH-DSA-SHA2-128s signature at a batch
     of 64 (derived).
   - *Fixed padded budgets* with uniform dispatch remove only that histogram. Capacities,
     other codes, the signature type, the path depth, the trace shape and the proof messages
     can still disclose information, and counts can include odd duplicates. Cost: 12.26 Mbit
     against 7.00 on SLH-DSA-SHA2-128s at 64, with 3,570 enable bits added and 42 dispatch
     rows removed per signature (derived).
   - *One exact call per positive chain* publishes a length histogram per code; zero lengths
     follow from the total lane count under canonical execution. It can disclose digit
     frequencies even at a fixed sum, but it need not reveal how the chains group into layer
     totals: layer checksums (0, 272) and (16, 256) can come from the same pooled message
     digits, with equal pooled checksum digits, but their b pairs differ (45, 315 against
     60, 300). Neither histogram determines the other in general. Cost: about 12 rows and one
     record header per chain (derived); an earlier count of 2,128 rows and 7.17 Mbit on
     SLH-DSA-SHA2-128s assumed in-place writes into the signature, which the prover rejects,
     and needs repricing with scratch outputs.
2. **Keccak at depth 24.** The ledger assumes it.
   - *Depth 24* removes 1,600 committed bits per permutation and the middle-checkpoint loss.
     It needs a new 24-layer error bound, grinding schedule, certificate and wire bound, and
     the Keccak proof has twice the layers. Under the exponent-29 assumptions of
     `PEAK_NATIVE_SITES`, the single segment of
     `crates/binary-jolt-keccak-gkr/src/schedule.rs::gkr_phases_with_ticks` gives
     `24·(29 − 4 + 11 + 2) + 13 = 925` native sites, and 997 at exponent 32, against 488 at
     depth 12 today (derived from the formulas in the code). `Shape::new` accepts depth 24
     at exponents 9 to 32, but `binary-jolt-keccak` admits only depth 12.
   - *Depth 12* keeps today's proof and adds 1,600 bits per permutation to the depth-24 hash
     ledger. Per signature at batch 64, SLH-DSA-SHAKE-128s adds 3.45 Mbit to 0.79 Mbit for
     4.23 Mbit in total, leanXMSS adds 0.20 Mbit to 0.12 Mbit for 0.32 Mbit, and leanSPHINCS
     adds 1.47 Mbit to 0.53 Mbit for 2.00 Mbit (derived, totals before rounding). The earlier
     FAEST-128s model already charges depth 12: moving its 6,780 permutations to depth 24
     removes 10.848 Mbit, about 2% of its committed bits (derived).
   - H1 measures the prover time per permutation, the proof bytes and the recursion
     verifier at both depths.
3. **The port limit.** `W_MAX` is 256 or 512.
   - *512*, relative to 256 words, reduces the projected rows by 7.7% on 128f, 4.3% on EM-128f
     and 22.5% on the earlier 128s build; conversely 256 costs 4.5% to 29.0% more rows than 512
     ([The port limit: 512 against 256](#the-port-limit-512-against-256), derived from traces).
     It is the profile at which the grouped hash calls are specified and counted. Its widest
     ports have nine lane bits, one more round per port member at full width, a catalogue of
     2,518,000 FAEST types against 2,268,358, and tracer buffers of 1,536 snapshot and 512 post
     words.
   - *256* gives the same padded projection as 512 on each of the three pairs (2^16 for 128f
     and EM-128f, 2^17 for the earlier 128s build); the other sets await F1. It keeps the
     widest port at eight lane bits. The grouped hash calls would need new
     bounds and a new ledger: a layer of the 256-bit SLH-DSA sets has 67 lanes of four words,
     268 words (derived). Both profiles need the same changes to the port machinery, because
     both exceed five lane bits.
   - *1,024*, not costed in the port machinery, would save about 80 thousand rows on 256s,
     about 20 thousand on 192s and 2,000 to 4,000 on 192f and 256f, and little on the
     128-bit sets (derived, untested).
4. **Further savings, untested.** None of these has a design that has been checked. Some
   candidates need new calls; others use the proposed `Absorb` and `gather` calls, different
   guest schedules or other circuit layouts. The row and bit savings are derived:
   - A batch of independent single-block Keccak hashes with a shared prefix (gate hashes):
     about 4,800 rows on 128f and EM-128f and 8,000 to 11,000 on 192f and 256f; also Merkle
     hashing in SLH-DSA and XMSS.
   - A field linear combination `D[i] ⊕= Σ_{b<r} A[b]·B[b][i]` with r = 7 or 8: about 3,400
     rows on 128f and EM-128f and 5,500 to 8,000 on 192f and 256f.
   - A field matrix-vector product replacing the `dot` calls of the constraints: about
     8,000, 20,000 and 26,000 rows on an earlier build of 128s, 192s and 256s.
   - `Absorb` for FAEST commitment hashing, eight blocks per call: about 11,000 rows on an earlier
     build of 128s and 2,500 on 128f and EM-128f (F2).
   - Remaining local copies: an earlier build of the small sets spent 6,566 to 9,240 rows in
     `memset` (measured), but the current projections already reflect uninitialized scratch
     buffers, and that saving cannot be counted again. The remaining copies need tracing
     before any further saving is estimated.
   - A 23-row checksum schedule per layer against 30: 703 and 585 rows at 64 on
     SLH-DSA-SHA2-128s and SHAKE-128s, 6.5% and 7.7% fewer, before the records of its
     multiplies are charged (H3).
   - Eight-bit SHA-2 carry spacing: about 983 kbit (14%) less on SLH-DSA-SHA2-128s at depth
     22 instead of 14 (H2).
   - A one-segment BLAKE2 record: 358,272 bits (7.8% of ZPQ-B2SB-160) less, at depths 33 and
     65 (H2).
   - A combined SHA-2 record with derived W and full words: 2,048 and 5,120 advice bits if
     generated correctly, about 1.72 Mbit less on SLH-DSA-SHA2-128s; its depth is unknown and
     no speedup is verified (H2). The full-word savings of 448 and 1,200 bits in
     [Alternatives Considered](#alternatives-considered) compare with the base layout that
     stores the late schedule words; H2 evaluates full words combined with derived schedule
     words separately.
   - An ordered `Bank`, in which each event takes its input from the previous event's output:
     about 239 kbit on SLH-DSA-SHAKE-128s and 12.8 kbit on leanXMSS before routing costs. It
     needs an authenticated indexed read of the start values, which no design provides.
   - Grouped `Absorb` from personalized states for the ZPQ-B2SB-160 message hashes: 87,144
     to 86,456 cold bits per signature, a negligible change (H3).

#### Other open points

- **Trap or false.** Exact `Bank` traps on a wrong sum or budget. A verifier that must return
  false adds a check of its own, and the ledger does not include its cost.
- **Moving specifications.** BIP-363 and ZIP 274 still change. The `shrincs-sf` and `zpq160`
  suites wait for pinned versions before their codes are frozen.
- **Hash circuit soundness.** As in the base spec, the error and grinding charges of the
  SHA-2 and BLAKE2 phases follow from the generated netlists (H2) and are not stated here.
- **Configurations.** Which configurations enable the custom-2 families, and how the
  certified continuation profiles cover them, is open.
- **Zero knowledge, CUDA kernels, landing before the bump.** Open, as in the base spec.

### Alternatives Considered

| Alternative | Why not | Evidence that would reopen it |
|---|---|---|
| Calls that write registers, advancing their own addresses | A row has one register increment column and one write address; two or three writes need new committed columns, history terms and next-state arithmetic on every row. With batching, the address updates are under 15 thousand rows on FAEST-128s (derived) | |
| A fourth port | A bytecode row carries three register indices; `crates/binary-jolt-isa/src/ports.rs::PortCall::ROW_OPERANDS` maps the ports to rs1, rs2 and rd | |
| Read views with a bit or byte offset or a pitch, or envelopes of 4,096 words | A port weight must be a sum of at most 64 products of a word factor and a bit factor (`MAX_TERMS`). A pitch that is not a whole number of words can still be written in that form, as the sum over bits b of its column b times the unit selector of b, but it may need up to 64 bit selectors per rank factor and further tiling. The new views use whole-word pitches | |
| A table of shapes that belongs to the program | It changes the program key, the digest, preprocessing and the recursion verifier; a fixed public catalogue with size fields in the word does not | |
| Straight-line expansion of long loops | The bytecode table would have 2^16 to 2^18 entries for no smaller padded trace, and fixed addresses fail for several signatures | |
| A separate reduction phase for the new product checks | Each member fits the outer host, which prepends rounds for a longer member | |
| A Horner call | Tables of powers with `dot` cost a fifth of the Horner records (derived) | |
| A FAEST-only multi-block Keccak call | `Absorb` chains Keccak blocks at rates 136 and 168 for every user | F2 |
| One call per chain in place of `Bank` | About 12 rows and one record header per chain, and no new argument; it stays the fallback | `Bank` fails its review |
| A grid of single-block hashes, batched BLAKE3 parents, a BLAKE2 derive call, automatic pointer advance | Each saves too little on these workloads; the grid saves under 1.5 kbit per signature (derived) | |
| Two hash families in one FORS record at n ≥ 24 | It could work with both verifiers bound to one leaf handoff; splitting into `leaves` and `nodes` avoids that new integration | |
| The full FORS index x in port A | It works if the guest recomputes x; extracting it in the call avoids guest work and an index that the host selects | |
| Outputs written in place into the signature | The prover rejects a changed word of untrusted advice | |
| One SHA-2 carry segment per word | It needs depth 38 (SHA-256) or 70 (SHA-512) to save 448 or 1,200 bits (derived), compared with the base layout that stores the late schedule words. Full words combined with derived schedule words are a separate candidate, which H2 evaluates | |
| A separate per-chain schedule with the base spec's records | 35% to 44% more total bits and 31% to 40% more record bits on the six FIPS SHA2 sets at a batch of 64, and 13% more total bits on ZPQ-B2SB-160 (derived). The comparison changes both the call selection and the guest schedule | |
| A Rijndael call for FAEST-EM | The verifier never encrypts a wide block | |
| A call that shares the key schedule of the leaf commitment and the stream in FAEST-EM | Two grid calls repeat it: about 3% of the leaf and stream record bits on EM-128, 2.3% of all AES record bits (derived) | |
| Pitched or transposed matrix views, unaligned copies, a field-matrix call | Not needed by the measured guest at its row targets; see [Open decisions](#open-decisions) for the untested field calls | A measured guest that needs one |

## Documentation

When the calls land, their design moves into the book at the book's level of detail, and this
spec and its index row are deleted.

- `docs/book/src/04-families.md`: "Port calls" gains the port limit of `W_MAX` words and the
  custom-2 exception; new sections give the batched calls for FAEST and the grouped hash
  calls, with their semantics and checks.
- `docs/book/src/05-layout.md`: "Records and capacities" and "Placement" describe the wide
  records; "Stage order" adds the grouped-hash reductions and the new outer groups;
  "Virtual operands and memory ports" describes ports above five lane bits.
- `docs/book/src/07-soundness.md`: the error terms of the `Bank` multiset argument, the
  layered reductions, the Merkle order test, the linear tests of `gather` and `transpose`,
  the bit-matrix product and the field vector identities, and Keccak at depth 24 if adopted.
- `docs/book/src/08-formats.md`: "Versions and the epoch rule" records the 32-bit record
  header and the custom-2 encoding.
- `docs/book/src/guide/guests.md`: "Precompile calls" lists the custom-2 encodings, the call
  conventions and the rule that signatures stay read-only;
  `docs/book/src/guide/configurations.md` lists the new add-ons.
- `docs/book/src/decisions.md`: the rationale of
  [Alternatives Considered](#alternatives-considered) and of the open decisions once taken.
- `docs/book/src/future/precompiles.md`: wider ports and batched calls leave the future work,
  and the untested calls of [Open decisions](#open-decisions) join it.

## Execution

This work follows the base spec's order (P1 to P7; the Keccak block hash and absorb with
offset; AES; bulk XOR and copy; Xclmul; SHA-256; SHA-512; BLAKE2s; BLAKE2b; BLAKE3). Two
tracks:

1. **Work that can start now.** None of it touches the stage engine.
   - The catalogue, the custom-2 decoder and the encoding tests (W4), the 32-bit record
     header (W2) and the tracer buffers (W3).
   - Software references of every call with the cited vectors, and the guests on the calls
     as software functions (H3 for the hash guests; F1 and F2 for FAEST).
   - The measurements H1 and H2, then an independent review of the `Bank` check with its
     rejection tests, before any circuit work for `Bank`.
   - If this spec is accepted before the base SHA-2 and BLAKE2 families are implemented,
     those families use the record profile of this spec from the start, and H2 fixes their
     segment widths (W8).
2. **The proof side.** It starts after the base spec's P2 and P4 and after the
   stage-declarations slices that the base spec waits for: slice 6 (`memory.bytecode`) and
   slice 7 (`reduce.cycles` and the rest of the old engine around `HostedMember`). The new
   outer members also use the hosted-only and outer outputs of slice 3, the new port links
   the `router.cycles` shape of slice 4, and the new gathers the `router.slots` prefix mode of
   slice 5. Implementation proceeds in this order:
   1. W1 and W5, the port machinery above five lane bits. Synthetic wide fixtures test it
      before the new calls land, and B1 compares the existing calls at the five-, eight- and
      nine-bit limits.
   2. `absorb168`, with the Keccak merge of the base spec.
   3. `gather` and `transpose`, with the base bulk calls.
   4. `aes_grid`, after the base AES test.
   5. The field vector calls, after Xclmul and its cost measurement.
   6. `gf2_matmul`.
   7. The hash record profile (W8) and, if adopted, Keccak at depth 24 (W7).
   8. `Final`, `Path` and `Absorb`, then `Forest` after H4, then `Bank` after its review.

The epoch changes once, when every part of this spec, the base spec and the M-extension
change are ready, and the proof and program-key fixtures are regenerated in that change.

Not frozen by this spec: `W_MAX`, exact or padded `Bank` budgets, the Keccak depth, the SHA-2
segment width (H2) and the BLAKE2 layout (H2).

## References

- [Base precompiles for epoch 2](epoch-2-precompiles.md), the spec that this one extends.
- [One declaration per sum-check batch](stage-declarations.md).
- FIPS 180-4, Secure Hash Standard (SHA-256, SHA-512).
- FIPS 197, Advanced Encryption Standard.
- FIPS 202, SHA-3 Standard (Keccak-f, SHAKE128, SHAKE256).
- FIPS 205, Stateless Hash-Based Digital Signature Standard (SLH-DSA).
- NIST SP 800-230, initial public draft of 2026-04-13: additional SLH-DSA parameter sets for a
  limited number of signatures.
- RFC 7693, The BLAKE2 Cryptographic Hash and Message Authentication Code.
- FAEST specification v3.0 and the reference implementation, tags v3.0.0 and v3.1.1.
- BIP-363, SHRINCS, version 0.2.0.
- ZPQ-B2SB-160, version 0.5.0-alpha.1, and draft ZIP 274.
- The FAEST verifier guests: [pull request #37](https://github.com/a16z/binary-jolt/pull/37).
- The hash-based signature guests: `crates/binary-jolt-prover/benches/guests/pq-sig`.
- The RISC-V unprivileged ISA: the custom-1 and custom-2 opcodes.
- Binary Jolt book: `docs/book/src/04-families.md`, `docs/book/src/05-layout.md`,
  `docs/book/src/07-soundness.md`, `docs/book/src/08-formats.md`,
  `docs/book/src/future/precompiles.md`.
- Paired benchmark runs: `crates/binary-jolt-bench-prod/README.md`.
- Test keep classes: `.claude/skills/test-policy/SKILL.md`.
