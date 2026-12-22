# Spec: Zero-knowledge formats and admission in epoch 1

| Field | Value |
|---|---|
| Author(s) | Codex |
| Created | 2026-12-22 |
| Status | proposed |
| PR | |

## Summary

A verifier must know whether to check a clear or a zero-knowledge (ZK) execution before it
reads any proof messages. A clear proof reveals execution data, even if it proves the same
public result. This specification adds a registered ZK proof kind, a separate catalogue of
WHIR schedules and distinct transcript domains inside epoch 1. The caller selects the
protocol through an admitted registration descriptor. Every existing proof, program key,
descriptor and transcript keeps its bytes.

## Intent

### Goal

Give each admitted ZK execution one canonical encoding and one verification path while
preserving every clear execution.

A **row** is a registration descriptor that fixes the commitment backend (the scheme),
parameter set, hash suite, configuration, program mode, permitted sizes and continuation
scope. A **route** determines which execution forms the row permits. A **role** says where
the execution occurs in a run. A **catalogue** lists parameter sets and their uses. A set
selects a complete rule for deriving schedules from public dimensions.

ZK version 1 covers single executions through certification, including committed programs,
advice and BitZ integer arithmetic. The first implementation covers public RV64I without
advice on the CPU. Flat private continuations follow certification. Recursion comes later,
with ZK only at the root. These are implementation stages within the same format epoch.

### Invariants

- Only `crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::Admission::admit`
  constructs the admission used by preprocessing. Policy checks apply to the entire row.
  `crates/binary-jolt-verifier/src/admission/descriptor/policy/tests.rs::certificate_checks_the_whole_domain`
  pins the coverage rule.
- The prover and verifier derive the same kind, session, schedule and resource bounds from
  the row and checked public inputs. The verifier rejects a known kind outside the route
  with `FormatError::DisallowedKind` before reading the payload. The matrix tests below
  cover both directions.
- Each set ID has one definition across catalogues. Each generator searches only the
  supplied candidates. Full table comparisons pin every clear choice, including choices
  that carry no set ID.
- A ZK row fixes the BitZ execution model even when all live counts vanish. A mismatched
  model fails with `PlanError::FrontierVersion`. A missing schedule cannot select a clear
  fallback. The capacity and cache tests below enforce both rules.
- Release requires a reviewed argument for adaptive non-interactive zero knowledge with
  hiding error at most `2^-128` and the book's soundness guarantee. The owner set this
  target in decision D16. A verifier accepts only after it has checked the residual
  zero-check and all opening obligations. A residual zero-check proves that the remaining
  nonlinear verifier equations hold on the hidden values.

### Non-Goals

This spec fixes dispatch, framing, identity and compatibility. The stage, WHIR, hidden-shape,
BitZ and continuation designs define their message arithmetic and payloads. This spec
neither certifies a new schedule nor changes the clear admission domain. Version 1 has no
standalone ZK arithmetic parts, ZK chunk decoder, recursive ZK verifier or CUDA requirement.

## Evaluation

### Acceptance Criteria

- [ ] A table-driven test enumerates every matrix cell, including omitted combinations.
  Each enabled route verifies a matching fixture. Crossed keys, schemes, sets, modes,
  roles and kinds fail at the specified check. A prefix alone suffices to test a
  disallowed kind. An enabled kind with only a prefix fails as truncated.
- [ ] Generation rejects duplicate IDs within and across catalogues. Admission rejects
  unallocated IDs, non-byte set values and rows outside policy. A ZK fixture passes only the
  experimental gate until its certificate covers the full row. Removing one required
  certificate cell from a test copy makes release admission fail.
- [ ] An independent encoder reproduces the ZK session vector below. The session tests
  compare preimages and identifiers across both catalogues and all supported purposes,
  suites, configurations and modes. Every frozen clear vector still matches.
- [ ] Regeneration from the legacy candidates matches the checked-in schedule manifest,
  Rust tables and Lean outputs byte for byte. Adding a cheaper ZK join tail, leaving a gap
  in the IDs or reordering the ZK inputs changes no clear selection or auxiliary rate.
- [ ] The BitZ generator reproduces its separate ZK table. The boundary fixture below
  admits a one-column terminal at the specified model cost. Interleaving clear and ZK
  requests in either order agrees with fresh uncached selection.
- [ ] The pull request wire job reports `compatibility::registered_bytes` executed and
  passed against the frozen M2-0 table. The complete clear golden suite passes. No
  existing vector changes.
- [ ] A dependency check finds no normal, build or development edge from an existing
  crate to a ZK crate. A verifier-only build rejects the ZK prefix with the typed error
  below. A downstream build verifies it with a matching ZK fixture.

### Testing Strategy

Give each new test a `// keep: (x) <reason>` comment. The classes below follow the
repository's [test policy](../.claude/skills/test-policy/SKILL.md).

| New test | Keep class and independent check |
|---|---|
| Route conformance | (a) Exercise each enabled entry point with its public program or registered key, including the base verifier's exact error. |
| Wrong route and malformed input | (e) Swap one field at a time, including the registration digest, commitment prefix and pinned model. Reject wrong epochs, missing bytes, nonzero padding, excessive lengths, trailing bytes and unfinished checks. |
| Policy boundary | (e) Try uncovered sizes, a clear certificate on a ZK row, an auxiliary ID as a trace, a chunk on a single row and a recursive request on a flat row. |
| Catalogue isolation | (c) Compare against a fixed list of legal pairs and rates. Inject duplicates, a missing ID and a cheaper foreign source and tail. |
| Planner and session vectors | (d) Compare all legacy records and new ZK preimages, session IDs and initial draws against independent fixtures. |
| BitZ model | (c) Compare the generated frontier and both caches with constrained enumeration, including the E5 boundary and different live counts at fixed capacities. |
| M2-0 clear compatibility | (d) Recreate the clear objects from fixed inputs and compare their full digests with the frozen values. |

Run these checks on the implementation. The focused command requires the M2-0 test
described under Compatibility. An empty selection fails the gate.

```sh
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils \
  --test proof_golden -E 'test(=compatibility::registered_bytes)'
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils --lib
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner
cargo run --locked -p binary-jolt-planner --bin gen_whir_schedules -- --check
cargo nextest run --locked --cargo-quiet -p binary-jolt-lean-gen --test current
python3 -B crates/binary-jolt-prover/tests/vectors/generate_key_vectors.py --check
python3 -B crates/binary-jolt-prover/tests/vectors/generate_digest_vectors.py --check
python3 -B crates/binary-jolt-verifier/tests/vectors/generate_session_vectors.py --check
```

Run the new integration tests downstream on the CPU. Keep existing clear CUDA coverage.
When a CUDA prover supports ZK, compare its bytes and transcript with the CPU prover's
for identical inputs and seed. Add separate ZK fixtures. Do not regenerate clear fixtures.

### Performance

Keep catalogue search offline. Admission and verification look up the selected set directly
and check bounds before allocating for the proof. Clear proofs and keys have zero added
bytes by design. Compare paired clear runs in `binary-jolt-bench-prod` on identical
workloads, checking proof size, peak memory and proving and verification time. M2-0 measured
compatibility, but established no timing tolerance. Set the tolerance from paired runs of
the unchanged binary before comparing revisions.

## Design

### Architecture

#### Identifiers and ownership

The numeric encodings below are computed from source as catalogued in reports 02
(commitments and formats), 09 (engineering review) and E4 (downstream scheme). New ID
allocations and domain literals are proposals in this spec. Version numbers, test inputs
and owner requirements are protocol choices. Measurements and cost estimates are labelled
where used.

| Namespace | Existing values, computed from source | Proposed allocation |
|---|---|---|
| Format epoch | `1` | Keep `1`. |
| Backend | `1` WHIR, `2` TransparentBits in tests | `3` ZkWhir |
| Proof kind | `1` unassigned, `2` RegisteredNative, `3` Integer, `4` Bigint, `5` StagedNative, `6` Arithmetic, `7` Advised | `8` ZkExecution |
| Key kind | `2` Registered | Reuse `2` for a committed ZK program. |
| Parameter set | `1–6` trace, `7–10` auxiliary | Reserve `128–255` for ZK. Allocate `128` to the first ZK trace set. Leave `0` and `11–127` unassigned. |

The high bit of the set ID partitions the parameter space without a catalogue length or a contiguous
scan. It never suffices for admission. Reject reserved IDs until their exact records exist.
Check the union of both catalogues for duplicate definitions. TransparentBits refers to
the baseline set `1` without defining another set. A ZK set cannot alias a clear set even
when their rates coincide. Never recycle an ID or change the rules behind an allocated ID.

Keep the base verifier responsible for the prefix, policy and checked row. Define the ZK
catalogue and domains in `binary-jolt-zk-common`. A downstream generator projects the
allocated pairs, roles, model identities and certificate data into checked-in admission
tables for the base verifier. Compare that projection with the catalogue in downstream CI.
The base verifier needs no dependency on the generator or the ZK implementation.
`binary-jolt-zk-verifier` implements
`crates/binary-jolt-verifier/src/commitment.rs::BitsCommitmentScheme` for ZkWhir.
`binary-jolt-zk-prover` supplies its own driver with that associated scheme. The caller
chooses the appropriate entry point. No feature flag or untrusted byte switches drivers.

#### Admission matrix

Read both tables together. The first selects a family of rows. The second gives every
role for that family. **V1** means admitted in version 1 subject to the listed conditions.
**Later** means reserved and rejected in version 1, including under experimental policy.
**Never** excludes the combination from this protocol. Every unlisted combination is
Never. These are permissions for complete executions. A valid cell still requires a valid
configuration, key or public program, route, policy, statement and schedule.

| Family | Backend | Descriptor set | Policy |
|---|---|---|---|
| C | `1` | `5` | Clear release where covered, or experimental |
| T | `1` | `1` | Clear experimental only |
| T | `2` | `1` | Test or `test-utils` build, experimental only |
| Z | `3` | An allocated ZK **trace** set | Experimental first, release only after ZK certification |
| None | All other pairs | Includes clear trace sets `2–4` and `6`, all auxiliary sets and unallocated IDs | Never for every kind, mode and role |

| Family | Proof kind | Program | Single | First | Middle | Last | Node | Root |
|---|---|---|---|---|---|---|---|---|
| C, T | `2`, `3` or `4` as determined below | Public or committed | V1 | V1¹ | V1¹ | V1¹ | Never | Never |
| C, T | `5` or `6` | Public or committed | Never | Never | Never | Never | Never | Never |
| C, T | `7` | Public | Never | Never | Never | Never | Never | Never |
| C | `7` | Committed | V1 | V1 | V1 | V1 | V1² | V1² |
| T | `7` | Committed | V1 | V1¹ | V1¹ | V1¹ | Never | Never |
| C, T | `8` | Public or committed | Never | Never | Never | Never | Never | Never |
| Z | `2–7` | Public or committed | Never | Never | Never | Never | Never | Never |
| Z | `8` | Public | V1 | Later | Later | Later | Never | Never |
| Z | `8` | Committed | V1 | Later | Later | Later | Never | Later |
| Any | All unassigned kinds, including `1` | Public or committed | Never | Never | Never | Never | Never | Never |

¹ Only under the existing test and experimental continuation checks. In particular, bare
chunks need the test route for native programs or the M or Xbigint exception to
`SingleOnly`. See
`crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::has_continuation_profile`
and `crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::permits_chunk_roles`.
Never apply that exception to Z.

² Node and root are trusted recursion contexts. Both use a single advised execution under
the committed node row in
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node_fields`.
Verifying the tree also requires the experimental recursion policy in
`crates/binary-jolt-recursion/src/recursion_root.rs::verify_root_with_replay`.
The wire roles remain those of `crates/binary-jolt-verifier/src/continuation.rs::Role`.
A future ZK root verifies clear children. Its program is the committed recursion guest,
regardless of the original program mode.

For a bare clear execution use `4` with Xbigint, `3` with M alone and `2` with neither.
Other add-ons do not affect this choice. Reject the other kinds in that cell. Keep the
staged native and arithmetic readers for `5` and `6` only as components of a checked clear
integer context. Kind `7` carries advice metadata followed by the execution header, with
no nested proof prefix. Require the existing advice policy and a committed key. The
advised chunk route requires Zicclsm and exact record domains. Check the continuation
profile or the caller's permitted cap.
See `crates/binary-jolt-verifier/src/proof/execution_header.rs::read_execution_kind`,
`crates/binary-jolt-verifier/src/advice/mod.rs::scoped_row_for_entry` and
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route`.

Kind `8` covers native and integer executions alike. Version 1 allows a public program
without advice, or a committed program with or without advice. Use `SingleOnly` for bare
ZK and `SingleAdvised` for advised ZK. Require a committed key for the latter. The row
determines the presence of advice. Never nest `7` and `8`. Classify an exact Xbigint
`SingleAdvised` ZK row as ordinary ZK advice. The clear node-shape restrictions in
`crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::check_bigint_single`
apply only to the clear route. Reject all chunk scopes and node or root contexts before
processing a version 1 ZK body.

#### Epoch rule and decoding order

Amend the book's one-format rule as follows. A build understands one epoch. Within that
epoch a fresh kind or set may add a canonical encoding for a previously inadmissible
combination. Each admitted combination still has exactly one reader. Adding an assignment
cannot make an old valid object mean something else. No reader tries another grammar on
failure. The owner permits small, explicitly reviewed edits to existing encodings for ZK
integration or simpler code. Such an edit requires a separate list of affected pins and
a coordinated update. This proposal uses no such exception. Incompatible replacements
still require a new epoch.

In the encodings below, `||` concatenates bytes. Magic values are ASCII. `LE32` and
`LE64` encode unsigned integers in little-endian order. The kind literals `02` and `08`
each denote a single hex byte.

1. Decode the bounded canonical descriptor with
   `crates/binary-jolt-verifier/src/admission/descriptor/policy.rs::DescriptorPolicy::admit_row`.
   Replace the backend-independent set check in
   `crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::supported_set` with the
   exact pair lookup above. Apply it in
   `crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters`
   and during metadata validation. Only TransparentBits gets the non-WHIR test override
   to set `1` in
   `crates/binary-jolt-verifier/src/admission/descriptor/admission.rs::Admission::fixture_under`.
2. Keep the descriptor schema. Backend and set are little-endian `u16` fields in a
   variable-length descriptor. Check conversion of the set to `u8` before lookup.
   Return `DomainError::Unknown("commitment backend")` for an unknown backend and
   `DomainError::Unknown("parameter set")` for an invalid pair or width. Recompute the
   registration digest as SHA3-256 over the literal `binary-jolt/registration-descriptor/v1`,
   a zero byte, the little-endian `u32` byte length and the original canonical bytes under
   either suite. See
   `crates/binary-jolt-verifier/src/admission/descriptor/codec.rs::DescriptorFields::encode`
   and `crates/binary-jolt-verifier/src/admission/descriptor/codec.rs::DescriptorDigest::of_bytes`.
3. Check scheme, mode and configuration against trusted preprocessing. For committed
   programs, read `BJKY || LE32(1) || 02 || registration_digest` before the key body.
   Resolve that digest against the admitted row and replay the ZK static session before
   accepting the static commitment. Preserve the key digest rule in
   `crates/binary-jolt-verifier/src/key.rs::ProgramKey::new_under`. It already binds the
   registration. Public programs have no serialized key. Reject a mismatched registration
   even if the program is identical.
4. Derive the permitted proof kind from the admitted pair, checked mode, configuration,
   role, advice policy and verifier entry point. Check magic, little-endian epoch, then
   kind, in that order. Before allocation of `8`, an old verifier reports
   `FormatError::UnknownKind(8)`. After allocation, inspection recognizes it. The updated
   base verifier without the ZK crate returns
   `BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(FormatError::DisallowedKind(8)))`
   on the execution path, even with no payload. The ZK entry rejects a clear kind with
   `DisallowedKind(received)`. Unassigned values still return `UnknownKind(received)`.
   Preserve the precedence of wrong magic, wrong epoch and truncation in
   `crates/binary-jolt-verifier/src/format.rs::FormatError` and
   `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::format_error`.
5. Start every ZK proof with `BJPF || LE32(1) || 08 || registration_digest || log_T || log_ram`.
   The digest is 32 raw bytes and each exponent is a byte. Require the digest immediately
   after the kind even for advice. Extend
   `crates/binary-jolt-verifier/src/admission/descriptor/envelope.rs::check_registration`
   and `crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::Prefix::read`
   accordingly. Compare the digest before interpreting dimensions. Reject a mismatch
   with `DomainError::Context("header registration")`.
6. After `log_ram`, write the capacity block. For `SingleAdvised` only, follow it with
   public advice metadata and then the advice commitment. Use the same canonical block
   bytes in the header and transcript. Check exponents, capacities, metadata and
   commitment against the row. Extend
   `crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context`
   to enforce the ZK role restrictions. Derive the schedule and byte bound from the
   admitted public shape. Do not copy live counts, exact advice length or final PC into
   the ZK header. Pad the complete header with zeros to the next 8-byte boundary.
   Reject an oversized proof before the body, then enforce exact consumption of the
   scheduled messages. Check each parameter-bearing ZK commitment against its planned
   set before parsing its schedule. Require `[0xff, id]` there. Keep the clear set-`1`
   exception in `crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::encoded_parameters`.
   Never infer a ZK set from a length.

#### Policy and certification

Start under `DescriptorPolicy::experimental()`, available only to tests or with
`test-utils`. This relaxes certificate coverage alone for single executions. Keep the
pair, route, parameter, resource and full-capacity checks. A mock opening can exercise
tests but cannot yield a verified execution.

For `DescriptorPolicy::release()`, dispatch on the pair before
`crates/binary-jolt-verifier/src/admission/descriptor/soundness.rs::Certificate::covers`.
Keep the clear certificate restricted to `(1, 5)`. Generate ZK cells separately, keyed by
backend, set, configuration, suite, mode, route, placement rule and applicable execution
model. Require the entire descriptor domain to fit, including sizes, capacities and
resource caps. Reject an undefined route or missing coverage with
`AdmissionError::RouteUndefined`. Neither a valid example nor a matching clear certificate
establishes coverage. Promote a row only after review of the stage, opening, bridge,
BitZ where applicable, hidden-shape and Fiat–Shamir arguments and their combined bounds.

`DescriptorPolicy::with_continuations` retains the release catalogue check. It cannot
enable a Later cell. When flat continuations ship, extend the lookup in
`crates/binary-jolt-verifier/src/admission/descriptor/continuation/profile.rs::RegistrationDescriptor::profile_for`
to check the backend as well as the set and existing dimensions. Require a certified
private hand-off for release and return `AdmissionError::ContinuationNotCertified` for missing coverage.
Do not reuse a clear profile. Recursion requires its own later review and explicit policy.

#### Catalogue and generators

Freeze `crates/binary-jolt-verifier/src/whir/params.rs::PARAMETER_SETS` in ID order.
The following pairs are `(log_inverse_rate, shrink)`, computed from source for E4.
The rate is two raised to minus the first coordinate.

| IDs in order | Pairs in order | Use |
|---|---|---|
| `1, 2, 3, 4` | `(1,1), (2,1), (3,1), (4,1)` | Trace and eligible auxiliary rates |
| `5, 6` | `(1,2), (2,2)` | Trace, with `5` the default |
| `7, 8, 9, 10` | `(5,1), (6,1), (7,1), (8,1)` | Auxiliary only |

A global candidate list can change a clear join even when its configured set stays fixed.
E4 measured no change to the 5,376 committed selections with a duplicate-rate probe, yet
Lean generation, 10 of 42 planner tests and four verifier tests failed. Separate the inputs
before search. Filtering finished rows cannot undo a different choice of tail.

Pass an immutable ordered catalogue explicitly to every generator, checker and search.
Validate byte range, uniqueness across both catalogues, role, and completeness of the
requested grid before use. Sort by ID for deterministic generation. Keep the list of
requested outputs distinct from the eligible sources and tails.

| Consumer | Required input and behavior |
|---|---|
| `crates/binary-jolt-planner/src/search.rs::parameter_sets`, `crates/binary-jolt-planner/src/search.rs::trace_parameter_sets` | Enumerate the supplied definitions, then filter by trace role where required. Never probe all byte values to discover candidates. |
| `crates/binary-jolt-planner/src/search.rs::jobs`, `crates/binary-jolt-planner/src/search.rs::generate` | Build jobs from the selected catalogue and its size domains. Keep legacy static, snapshot and auxiliary pricing jobs in the legacy run. |
| `crates/binary-jolt-planner/src/join.rs::committed_openings`, `crates/binary-jolt-planner/src/join.rs::select`, `crates/binary-jolt-planner/src/join.rs::trace_sources` | Pass ordered trace sources and tails explicitly through all three calls. Try the configured source first. For clear set `5`, fix the source and still search all legacy trace tails. Preserve compatibility checks, prices and tie order. |
| `crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::parameter_set` | Supply the ordered legacy IDs `[1,2,3,4,7,8,9,10]` for rate logs `[1,2,3,4,5,6,7,8]`. Require shrink `1` and the requested rate. Return `AuxError::Rate` if absent. Never stop at the first ID gap. Supply ZK rates separately. |
| `crates/binary-jolt-planner/src/bin/gen_whir_schedules.rs::main`, `crates/binary-jolt-planner/src/catalogue/generators.rs::whir`, `crates/binary-jolt-planner/src/certificate.rs::check` | Use the same selected list for manifest parsing, expected jobs, row counts, certification, reports and drift checks. Pass it through sweeps and grinding reports too. |
| `crates/binary-jolt-planner/src/rust_table.rs::johnson_tables`, `crates/binary-jolt-planner/src/rust_table.rs::johnson_trace_text`, `crates/binary-jolt-planner/src/rust_table/committed.rs::johnson_committed_text` | Render each catalogue separately. Preserve legacy indexing and empty slots. Static and snapshot choices have no set key, so keep their old tables intact and emit any ZK choices separately. |
| `crates/binary-jolt-lean-gen/src/whir.rs::render_tables` | Enumerate the explicit legacy catalogue. Check its trace and auxiliary roles and emit only its trace schedules. Check global uniqueness separately downstream against both lists, even for sets omitted from Lean. Generate ZK registrations, schedules and transcript data separately. |

Generate the ZK manifest, tables and checks in the same change as the first allocation.
Each definition fixes its role, rate, shrink, permitted sizes, private encoding, fold and
opening schedule, resource bounds and BitZ model selection. Keep the affine combiner on
private WHIR levels. Size the private input region from the public shape and the count
of stage sends, intermediate products, residual cells and alignment. Keep pads and masks
very small relative to the trace. Require a separately justified size exception before
doubling a one-sheet trace. A missing entry, including a private schedule too small to
meet the hiding bound, makes that shape unavailable.

Refresh the source hashes tracked by
`crates/binary-jolt-planner/src/catalogue/manifest.rs::SOURCES` in
`crates/binary-jolt-planner/data/binary-jolt-verifier-data-manifest.json` when the
admission code changes, even if every generated clear schedule stays fixed. Keep clear
artifact hashes distinct from source hashes. Include new generated artifacts in the
epoch inventory.

#### Sessions and transcript domains

A session identifier selects an initial sponge state. The public instance that follows
it binds the particular execution or commitment. Keep the serializer in
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::write_preimage`.
For ZK use the following proposed ASCII domains, without a terminator or length prefix.
Use the **admitted trace set** for every ZK purpose, even when a component uses a
different opening rate. Use the row's hash suite, configuration and program mode.

| Purpose | ZK domain | Public instance after the session identifier |
|---|---|---|
| Execution | `binary-jolt/zk/transcript/v1` | Checked statement and proof context below |
| Static commitment | `binary-jolt/zk/static-key/v1` | Key envelope version, registration digest, static metadata words and program digest in the clear static instance order |
| Advice commitment | `binary-jolt/zk/advice-commit/v1` | Registration digest and canonical public advice region metadata, including capacity and excluding actual length |
| Snapshot commitment, reserved | `binary-jolt/zk/snapshot/v1` | Registration, cut index and public extent |
| Snapshot certificate, reserved | `binary-jolt/zk/snapshot-cert/v1` | Registration, program or key digest, cut index, snapshot commitment, requests and chunk seals in predecessor then successor order |

For each purpose compute the first 32 bytes of SHAKE128 on this concatenation
(widths and order computed from source, E4).

```text
domain || LE32(epoch) || LE64(suite_word) || LE64(profile_word)
       || LE64(mode_word) || LE64(trace_set_id)
```

Use `0` for SHA3-256 and `1` for Keccak-256 per
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::session_word`. Use the
configuration mask plus one per
`crates/binary-jolt-arith/src/configuration.rs::Configuration::profile_word`.
`crates/binary-jolt-verifier/src/transcript/session.rs::ProgramMode` uses public `0`
and committed `1`, whereas descriptor mode masks are `1` and `2`. Widen the checked
set byte to a little-endian `u64`. The preimage includes neither backend nor catalogue
size. The separate domains and globally unique set definitions distinguish the schemes.
The registration digest binds the backend explicitly in the instance.

For a test vector use the ZK execution domain, epoch `1`, SHA3-256, public RV64I and
set `128`. The expected identifier, computed independently from the E4 source layout
with these proposed inputs, is
`b3a41f1e34851aa078740d4766282de6dbbdf157943174fc213c4f030f1be159`.

For the ZK execution instance, absorb the registration digest, then the kind and role
as separate `LE64` words. Use the existing role code for Single. Follow with the
statement fields from
`crates/binary-jolt-verifier/src/transcript.rs::statement_instance` through the program
or key digest, in order. This includes sizes, addresses, memory layout, public inputs,
outputs and panic flag. Append the canonical capacity block and, for an advised row,
the public advice metadata and commitment. Encode each variable block as
`crates/binary-jolt-verifier/src/transcript/session.rs::PaddedBytes`. Bind the BitZ
placement and model below when applicable. Complete this instance before absorbing the
trace commitment or drawing a proof challenge. The prover writes and absorbs each padded
stage element before the corresponding challenge. The verifier absorbs the wire values
in that order. A later chunk must also bind its index and boundary commitments before
its first challenge.

Keep all clear domain literals, instances and input choices. In particular,
`crates/binary-jolt-verifier/src/transcript.rs::static_descriptor_session` uses committed
mode and set `1` with the registered suite and configuration.
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::snapshot_commit_session_id`
and `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::commit_session` use
fixed committed RV64I identities under SHA3-256 with sets `1` and `3`, respectively.
Execution and snapshot certificates keep their execution identities. Adding a set
changes none of these inputs. Keep the legacy validation in
`crates/binary-jolt-verifier/src/transcript.rs::preamble` on the clear path and pass
a separately validated ZK identity to the ZK path.

#### BitZ execution model

An execution model fixes the cost rule and the allowed chains of arithmetic reductions.
The terminal is the last table in a chain. Require exactly one column there. Define the
following identities for the first ZK set. Budget units are modeled binary-field
multiplications. E5 computed the budgets from source and a planner sweep, including an
estimated sampler cost. They are not timing measurements.

| Configuration | Proposed model label | Work budget | Terminal columns |
|---|---|---:|---:|
| M without Xbigint | `binary-jolt/zk/bitz/m/v1` | 262,144 | 1 |
| Xbigint, with or without M | `binary-jolt/zk/bitz/xbigint/v1` | 136,682 | 1 |

Use the corresponding clear model's weights and other limits for this initial pricing.
Retain the clear budgets of 262,144 and 131,072 respectively (computed from source, E5).
The ZK Xbigint budget is the owner's minimum. E5 excluded the new ZK work. Do not
interpret this floor as evidence that all shapes fit.

- Derive the model from the admitted backend, trace set and configuration. Bind that
  mapping in the generated catalogue and certificate. The registration digest thus
  commits to the selection without a new descriptor field. Select Xbigint even when
  only M has reserved capacity. Never select by live counts.
- In the ZK analogue of
  `crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble`, append the
  placement digest, the model label as `PaddedBytes`, then the terminal column count
  and work budget as `LE64` words. Bind them before the original commitment, including
  on an empty integer execution. Leave clear placement tags and protocol versions intact.
  Reject a cached recipe unless its registration and model both match. Changing a bound
  budget or terminal rule requires a fresh model label and set ID.
- Extend `crates/binary-jolt-verifier/src/bitz/plan/version.rs::BitzVersion::check_execution_model`
  to check exact named models. Merely editing a clear budget triggers
  `PlanError::FrontierVersion`. Filter for terminal column log zero **before** final
  pruning in `crates/binary-jolt-verifier/src/bitz/plan/schedule/generate.rs::prune_bucket`.
  Generate and check a distinct ZK frontier, the table of candidate chains remaining
  after pruning. Filtering the clear winners can discard all valid ZK candidates.
- Include the model identity, terminal rule and budget in the key alongside the full
  request and version at
  `crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan`.
  Partition the price cache and the cut planner's
  `crates/binary-jolt-verifier/src/bitz/plan/schedule/cut.rs::BigintFrontier` by the
  same identity. Never reuse a clear cached success or failure for ZK.
- Check the complete capacity vector against the record law, placement and work cap.
  Use checked arithmetic. Reject an unschedulable declaration before the body. A trace
  size limit alone cannot account for the separate spans priced by
  `crates/binary-jolt-verifier/src/bitz/plan/frontend.rs::multiplications`.

For a reproducible boundary test use E5's Near vector with logical bit table exponent
`log_N = 33`. In `crates/binary-jolt-verifier/src/bitz/plan/catalog.rs::IntegerClass::ALL`
order reserve `2^17 - 1` per M opcode, `2^20 - 1` per MulMod and `2^18 - 1` per InvMod,
overriding secp256k1 MulMod with 1,177,918. Use committed SHA3-256 and the smallest
positive trace exponent covering the sum of capacities. E5 computed a minimum of
136,682 units before joint placement and extra ZK costs. In this pricing test the
one-column candidate fits at the cap and fails one unit below it. Exercise the lower
cap only in the offline cost test. A changed production budget must fail model validation.

#### Compatibility

M2-0 is the byte gate. Its measured baseline covers 13 clear SHA3-256 set-`5` proofs from
11 fixtures. These exercise public and committed RV64I, committed advice, Zbc, Xgf128,
Zicclsm, Xkeccak, M, Xbigint, the node registration and a first, middle and last chunk.
The node fixture checks the registration with a small guest. It does not verify a tree.

Bring the M2-0 test and its frozen `compatibility.golden` into the `proof_golden` target
before changing shared code. This checkout lacks that test. The SHA-256 of the table
measured in M2-0 is
`7abb29d860b35e111a5387cd5da9fd736a32c31dc3c513f12ed86761c0c355b4`.
Recreate each proof from the fixed inputs. Check SHA-256 of the complete proof,
serialized key when present and canonical descriptor, plus the program or key binding
and registration digest. Check SHA-256 of the recorded transcript prefix through the
last absorb before the first nonempty squeeze, and of the first two recorded binary
field challenges in order as little-endian 16-byte values. Leave
`UPDATE_REGISTERED_GOLDEN` unset. Never update the expected table in the compatibility job.

Make the `wire` leg of `binary-proof-tests` in
[the PR workflow](../.github/workflows/rust-binary-jolt-pr.yml) run it. Add
`test(=compatibility::registered_bytes)` as a disjunct to the existing `proof_golden`
filter in [the suite manifest](../ci/proof-selections.json). The current filter selects
only the public input loop and Keccak family. Require a passing test result in the job
output. [Extended CI](../.github/workflows/rust.yml) also runs the target through
`test-binary-jolt-prover` from the archive and `binary-jolt-arch` on native golden runs.

No existing pin moves. Compare against the pre-change checkout as well as running the
generators. Editing a generator and its expected output together can conceal drift.

| Pinned objects | Required comparison |
|---|---|
| Proof and key bytes | Keep the original whole-proof and section digests, archived wire fixtures, key bytes, key digests and all M2-0 columns unchanged. |
| Descriptors | Compare canonical bytes and registration digests for all 449 vectors in [the registration fixture](../scripts/fixtures/registration_descriptor.json), counted from source in M2-0. Keep `crates/binary-jolt-verifier/src/admission/descriptor/tests.rs::canonical_catalogue` green. |
| Sessions | Preserve the existing preimages, IDs, initial states and draws, including `crates/binary-jolt-verifier/src/transcript/session_tests.rs::identity_kats_cover_all_profiles_modes_parameter_sets_and_static_sessions`. |
| Planner | Compare the full clear manifest, all 320 trace slots including empty slots, all 5,376 committed records including source, forced join and tail, and both unkeyed tables (counts measured in E4). Keep the clear BitZ frontier fixed. |
| Lean | Compare all 55 existing outputs (count measured in M2-0), including registrations, WHIR schedules, protocol IDs and wire order. Run `crates/binary-jolt-lean-gen/tests/current.rs::committed_lean_matches_the_tables`. |

### Alternatives Considered

- **Cosmetic changes to clear objects.** A ZK flag in every descriptor would change
  registration digests and therefore keys and proofs. A uniform prefix for clear set
  `1` would invalidate existing commitments. Neither simplifies dispatch beyond the
  checked pair and fresh kind. Keep all clear encodings.
- **One catalogue or one epoch per mode.** A shared search can reselect a clear tail.
  An epoch bump would invalidate existing keys. Separate candidates and domains allow
  both protocols in a single build with one grammar per admitted combination.
- **Stage mask polynomials and covers.** A cover hides an evaluation by adding a random
  term to the polynomial. Applying that construction across stages requires special
  handling for short products, shared challenges and early exits. Use a fresh one-time
  pad on every sent stage field element and one residual zero-check. Commit pads and
  masks as private input coordinates of the trace codeword. A separate commitment
  requires an additional opening or join. Routine sheet doubling wastes space.
- **Plain private folds or wider BitZ terminals.** Keep the affine combiner because
  the current sampled-fold certificate depends on it (E6, computed from source).
  Keep the one-column terminal and increase the ZK work budget. An exponent cutoff
  alone misses mixed capacity vectors at smaller sizes.
- **Recursion first.** Flat private continuations come first. A later recursive proof
  hides the final verification step and can use clear children as private inputs.
  Intermediate ZK nodes are unnecessary for this design.

### Open points

- **First schedule and size exceptions.** The WHIR design must supply the actual rates,
  seed and leaf rules, opening bounds, maximum private-region fraction and rare cases
  that warrant doubling. Settle these with the full hiding argument for affine rounds,
  overflow coefficients and commit samples, plus planner costs over all allowed shapes.
  Keep set `128` disabled until its record is complete.
- **Remaining payloads.** Freeze the capacity and advice codecs, stage and residual
  message order, integer opening and resource formulas with independent prover and
  verifier vectors. Require equal shape for executions with different hidden counts.
  Until then, a prefix or mock transcript is insufficient for acceptance.
- **Final BitZ coverage.** Reprice the committed quotient, masking and joint opening,
  then check the full admitted capacity domain. Publish the covered subset and, if
  needed, a higher budget under its own identity before certifying those rows.
- **Later roles.** The continuation design must define public and committed profiles,
  boundary and certificate payloads, and the hiding bound for the complete run. Enable
  only profiles with reviewed hand-off proofs and vectors. A later recursive root also
  needs a reviewed guest statement and policy. Keep every Later cell closed until then.
- **Timing tolerance.** Run the paired unchanged-code benchmark on a quiet host and
  record its variation before setting a regression threshold.

## Documentation

Amend [Formats and epochs](../docs/book/src/08-formats.md) before introducing the new
envelope. Fold this spec's registration, kind, policy and compatibility rules into that
chapter when the implementation lands. Update [Transcript](../docs/book/src/01-transcript.md)
with the ZK session purposes, [Planners](../docs/book/src/implementation/planners.md)
with catalogue isolation and BitZ model selection, and
[Design rationale](../docs/book/src/decisions.md) with the reasons to keep the clear
encodings. Retain exact byte layouts and test vectors in code and rustdoc.

## Execution

1. Land the unchanged M2-0 fixture and PR selection. Record clear generator outputs
   before refactoring. Pass explicit candidate lists through the legacy generators.
2. Add the downstream catalogue, global checks and generated projection together.
   Extend `crates/binary-jolt-verifier/src/format_tests.rs::registered_kinds_keep_their_numbers`
   with the new discriminant. Move the unknown-kind assertion for `8` in
   `crates/binary-jolt-verifier/src/format_tests.rs::unknown_kinds_are_rejected_before_the_body`
   to a disallowed-kind test and retain the other unknown cases.
3. Implement the checked ZK entry, sessions and bounds on the experimental public row.
   Add committed, advised and integer fixtures as their schedules become available.
   Require the compatibility gate on each change.
4. Generate separate ZK certificates and Lean outputs. Review the combined security
   argument and the full clear diff before enabling release. Keep continuations and
   recursion outside this promotion.

## References

- The book defines the [commitment](../docs/book/src/02-commitment.md),
  [BitZ](../docs/book/src/protocol/bitz.md),
  [continuation](../docs/book/src/06-continuations.md) and
  [soundness](../docs/book/src/07-soundness.md) contracts.
- Upstream Jolt describes the pad and residual interface in
  [`crates/jolt-zk/src/masking/mod.rs`](https://github.com/a16z/jolt/blob/853ab6046d25580d841d7cd7e934d0b0322ebd94/crates/jolt-zk/src/masking/mod.rs#L1-L8).
- The decision references are the owner's format, folding, hiding, BitZ and continuation
  decisions of 2026-12-22. E4 covers catalogue isolation and session encoding, E5 the
  one-column planner sweep, E6 the affine fold, and M2-0 the clear compatibility baseline.
