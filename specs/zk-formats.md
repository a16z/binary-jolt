# Spec: Zero-knowledge formats and admission in epoch 1

| Field | Value |
|---|---|
| Author(s) | Codex |
| Created | 2026-12-22 |
| Status | proposed |
| PR | Pending |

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
  the row and checked public inputs. The verifier rejects a known kind outside its prefix allowlist
  with `FormatError::DisallowedKind` before reading the payload. The matrix tests below
  cover both directions.
- Each set ID has one definition across catalogues. Each generator searches only the
  supplied candidates. Full table comparisons pin every clear choice, including choices
  that carry no set ID.
- A ZK integer row fixes the BitZ model even when all live counts vanish. A mismatched
  model fails with `PlanError::FrontierVersion`. A missing schedule cannot select a clear
  fallback. The capacity and cache tests below enforce both rules.
- Release requires a reviewed argument for adaptive non-interactive zero knowledge with
  hiding error at most `2^-128` and the book's soundness guarantee. The owner set this
  target in decision D16. A residual zero-check proves the remaining nonlinear
  equations on hidden values. The verifier requires the binary check and, when
  arithmetic runs, the separate prime check. The finalizer must discharge every
  opening obligation. Evidence and finalization tests enforce both gates.

### Non-Goals

This spec fixes dispatch, framing, identity, byte encodings and compatibility.
The stage, WHIR, hidden-shape, BitZ and continuation designs determine the
relations, message contents and dependencies. Schedule certification and changes
to clear admission are outside this spec. Version 1 has no standalone ZK
arithmetic parts, ZK chunk decoder, recursive ZK verifier or CUDA requirement.

## Evaluation

### Acceptance Criteria

- [ ] A table-driven test enumerates every matrix cell, including omitted combinations.
  Each enabled route verifies a matching fixture. Crossed keys, schemes, sets, modes,
  roles, policies and kinds fail at the first specified check. Use only a prefix
  for kind rejection. Truncate valid headers at every byte and check error offsets.
- [ ] Generation rejects duplicate IDs within and across catalogues. Admission rejects
  unallocated IDs, non-byte set values and rows outside policy. A ZK fixture passes only the
  experimental gate until its certificate covers the full row. Omit an approval,
  change its revision, model, schedule, statement, horizon or bound, or supply
  conflicting reviews. The generator must omit the cell. Remove one required
  cell and check release rejection. Leave either residual, a single linear term
  or an opening pending and check that finalization rejects without a seal.
- [ ] An independent encoder reproduces every offset, preimage, ID, instance,
  digest, nonce and draw below. Compare full event logs against the prover and
  stream verifier across suites, modes, profiles and enabled purposes. Check
  that the V1 verifier rejects every disabled purpose. Preserve every clear vector. Full
  schedule tests remain pending until S3 supplies the inputs under Open points.
- [ ] Regeneration from the legacy candidates matches the checked-in schedule manifest,
  Rust tables and Lean outputs byte for byte. Adding a cheaper ZK join tail, leaving a gap
  in the IDs or reordering the ZK inputs changes no clear selection or auxiliary rate.
- [ ] The BitZ generator reproduces its separate ZK table. The boundary fixture below
  reproduces the offline one-column cutoff. Interleaving clear and ZK
  requests in either order agrees with fresh uncached selection.
- [ ] The wire job checks the M2-0 file hash before testing and reports that
  `compatibility::registered_bytes` ran and passed against the frozen table.
  The complete clear golden suite passes with every original vector unchanged.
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
| Approval and finalization | (e) Remove or corrupt each evidence input and each required obligation separately. Reject stale projections and incomplete transcripts. |
| Seeded transcripts | (d) Compare the independent codec vectors and all scheduled events including retry windows, least nonces, root spacing and seals. |
| Sampler failure | (e) Force each rejection limit, an out-of-range nonce and a failed check. Verify the first error and final cursor. |
| Catalogue isolation | (c) Compare against a fixed list of legal pairs and rates. Inject duplicates, a missing ID and a cheaper foreign source and tail. |
| Planner and session vectors | (d) Compare all legacy records and new ZK preimages, session IDs and initial draws against independent fixtures. |
| BitZ model | (c) Compare the generated frontier and both caches with constrained enumeration, including the E5 boundary and different live counts at fixed capacities. |
| M2-0 clear compatibility | (d) Recreate the clear objects from fixed inputs and compare their full digests with the frozen values. |

Run these checks on the implementation. The focused command requires the M2-0 test
described under Compatibility. An empty selection fails the gate.

```sh
set -eu
unset UPDATE_REGISTERED_GOLDEN
printf '%s  %s\n' 7abb29d860b35e111a5387cd5da9fd736a32c31dc3c513f12ed86761c0c355b4 \
  crates/binary-jolt-prover/tests/proof_golden/compatibility.golden | shasum -a 256 -c -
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

This spec (S7) is the sole registry for ZK identifiers, bytes, domains and
tags. The numeric encodings below are computed from source as catalogued in reports 02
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
| Parameter set | `1–6` trace, `7–10` auxiliary | Reserve `128–255` for ZK. Allocate `128` for singles. Reserve `129–131` for the later profiles below. Leave `0` and `11–127` unassigned. |

The high bit of the set ID partitions the parameter space without a catalogue length or a contiguous
scan. It never suffices for admission. Recognize only the listed descriptor
pairs at parameter validation. At route lookup reject a recognized pair if its
schedule is missing or its role is disabled. Check the union of both catalogues
for duplicate definitions. TransparentBits refers to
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

Expand the tables as a Cartesian product. **V1** permits the cell in version 1 only
after all its checks. **Later** reserves it but rejects it even under experimental
policy in version 1. **Never** covers all omitted cells, including every unassigned kind.
An ID reservation alone enables no schedule. For each pair run every configuration
class, mode, scope, advice policy and role below, including the negative cases.
Enumerate every mask accepted by
`crates/binary-jolt-arith/src/configuration.rs::Configuration::from_mask`.
The `ALL` list alone misses Xbigint. Use valid sizes and domain masks for
each positive fixture.

| Backend | Descriptor set | Family | Eligible policy |
|---|---|---|---|
| 1 | 5 | C | Covered clear rows or experimental |
| 1 | 1 | T1 | Experimental only |
| 2 | 1 | T2 | Test or `test-utils` build, experimental only |
| 3 | 128 | Z | Single, experimental until certified |
| 3 | 129 | Z | Later flat package with state hash |
| 3 | 130 | Z | Later flat package with state tables |
| 3 | 131 | Z | Later last node only |
| All other pairs | Including clear trace sets 2–4 and 6, auxiliary and unallocated sets | None | Never |

For C, T1 and T2 use bare kind `b` = 2 with neither integer extension, 3 with M
alone, 4 with Xbigint alone or both. Other add-ons do not change `b`. Write `A` for
advised kind 7. A listed kind means V1. A slash permits either kind subject to policy.
A dash means Never. The three chunk columns also require the indicated continuation checks.

| Clear scope | Program | Configuration | Single | First | Middle | Last |
|---|---|---|---|---|---|---|
| SingleOnly | Public | Neither | b | - | - | - |
| SingleOnly | Public | M, Xbigint or both | b | b* | b* | b* |
| SingleOnly | Committed | Neither | b | - | - | - |
| SingleOnly | Committed | M alone | b | b* | b* | b* |
| SingleOnly | Committed | Xbigint with or without M | b/A | b* | b* | b* |
| SingleAdvised | Committed | Xbigint with exact domains, with or without M | A | - | - | - |
| SingleAdvised | Committed | All other cases | b/A | - | - | - |
| Advised | Committed | Zicclsm with exact domains | A | A | A | A |
| TestChunks | Either | All, test builds only | b | b* | b* | b* |

An asterisk requires test support and experimental continuation policy at
`crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::has_continuation_profile`.
For advised chunks require a matching profile or permitted experimental cap.
Exact means the canonical record domains for the configuration and maximum trace
exponent. Apply
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route`,
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::supports_single_advice`
and `crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::requires_advice_envelope`.
For each nonempty clear cell, cross its eligible kinds with the caller policy.
This table gives the surviving kinds. A dash leaves no valid proof.

| Eligible | Forbid | Permit | Require |
|---|---|---|---|
| b | b | b | - |
| b/A | b | b/A | A |
| A | - | A | A |

Kind 7 retains its advice header and padding before the registered execution header
and its padding. Never nest another proof prefix. Kinds 5 and 6 remain components
of a checked clear integer context only. Reject 8 on every clear entry.

Node and Root are Never in the clear table except C, committed, kind 7, with the
exact single-advised node registration from
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node_fields` (V1 for both).
Both are Single executions. At the tree entry
`crates/binary-jolt-recursion/src/recursion_root.rs::verify_root_with_replay`
returns `RootError::Disabled` before inspecting children without recursion opt-in.
It then checks base admission before the request and the node frame. Check the
node's own execution against the pinned registration, key and required envelope.

| ZK trace ID and scope, kind 8 only | Program | Single | First | Middle | Last | Node | Root |
|---|---|---|---|---|---|---|---|
| 128 SingleOnly | Public or committed | V1 | Never | Never | Never | Never | Never |
| 128 SingleAdvised | Committed | V1 | Never | Never | Never | Never | Never |
| 129 or 130 Advised, exact Zicclsm | Committed | Never | Later | Later | Later | Never | Never |
| 131 SingleAdvised, root guest | Committed | Never | Never | Never | Never | Never | Later |

Apply every configuration class in the BitZ execution model table to each Z
row, subject to its stated restrictions and the admitted program. For Z, derive
advice presence strictly from scope. Never apply the clear M chunk
exception or the clear exact-Xbigint node test to an ordinary ZK single. Check the
admitted role family against the trusted entry. Within a flat package derive First,
Middle or Last from its checked index and count. Never read a role selector from a
proof. The first flat profile requires committed programs, advice and Zicclsm
([S6, Certified continuation profiles](zk-continuations.md#certified-continuation-profiles)).
Public and unadvised flat runs remain closed pending a separate digest rule, role
constraints and fixtures. A later root proves the committed guest over clear children.

**First failing check.** Cross one input at a time with an otherwise valid fixture.
Check the following in order, reporting the indicated inner error through the entry's
normal wrapper. Keep failures at distinct entry points separate.

| Crossing | First rejection |
|---|---|
| Unrecognized backend, wrong pair or set width | Descriptor parameter checks in step 2 below, before route lookup |
| Invalid mode mask | `DomainError::Unknown("program modes")` after checking the pair. A valid but incompatible mode fails route classification or metadata validation below. |
| Impossible scope, missing certificate or disabled role on a recognized pair | `AdmissionError::RouteUndefined` at route or coverage check. Missing continuation profile after coverage gives `AdmissionError::ContinuationNotCertified`. |
| Unknown expected key registration, then wrong carried registration | `DomainError::NotAdmitted`, then `DomainError::Context("key registration")` respectively at `crates/binary-jolt-verifier/src/key/staged.rs::ProgramKey::from_bytes_descriptor` |
| Wrong scheme, configuration, program mode on valid key metadata | `DomainError::Context` with `"commitment backend"`, `"configuration"` or `"program mode"` at `crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_metadata` |
| Wrong proof prefix or kind | Step 4 below. On the ordinary clear execution entry, Forbid removes A, Require removes b, Permit removes neither. A required envelope always removes b. Reject a removed or unrelated kind with `DisallowedKind(received)`. |
| Clear Single entry with continuation, or permitted A but no eligible advice row or committed key | `ContinuationRequiresJoin` after kind inspection, or `AdviceError::Admission` after a well-formed advice header at `crates/binary-jolt-verifier/src/advice/mod.rs::scoped_row_for_entry` |
| ZK role outside the trusted entry, then mismatched advice policy | `DomainError::Context("continuation scope")`, then `AdviceError::Forbidden` for advised with Forbid or `AdviceError::Required` for bare with Require. Permit accepts either eligible scope. |
| Wrong proof registration, then bad reservations | Step 5 below, then `DomainError::Declarations` for malformed or disallowed entries |
| Wrong context set or forbidden chunk scope | `DomainError::Context("parameter set")` or `DomainError::Context("continuation scope")` at `crates/binary-jolt-verifier/src/admission/descriptor/domain.rs::RegistrationDescriptor::validate_context` |
| Out-of-profile request after descriptor admission | `BinaryJoltVerifierError::ContinuationUncertified` at `crates/binary-jolt-verifier/src/preprocessing.rs::VerifierPreprocessing::check_continuation_edge` |

For the ordinary clear entry use
`crates/binary-jolt-verifier/src/proof/execution_header.rs::read_execution_kind`.
It can admit A at prefix inspection even when scope later forbids it. The dedicated
Integer and PinnedInteger entries first require kind 3, check the configured kind,
then check the bare advice profile and policy. Require fails with `AdviceError::Required`
on a valid bare profile. A pinned chunk entry with no continuation fails with
`DomainError::Context("advised continuation registration")`. See
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::StreamAdmission::check`.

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
   registration.
   For a ZK key use the order in `crates/binary-jolt-verifier/src/key.rs::write_key`.
   Replace only the static-key slot with `byte(convention) || C(static)`. The convention
   enters both static replay and the key digest. Use the exact key body
   from the program digest through the continuation extension as the
   `write_key` input to the existing hash rule. Keep the program digest, metadata
   words, family list and conditional continuation extension in their existing codecs.
   Public programs have no serialized key.
4. On the proof entry check magic, little-endian epoch, existence of a kind byte,
   assignment and route, in order. See `crates/binary-jolt-verifier/src/format.rs::ProofKind::inspect`
   and `crates/binary-jolt-verifier/src/format.rs::read_epoch`. Bad complete fields give
   `WrongMagic`, `WrongEpoch`, `UnknownKind(received)` or `DisallowedKind(received)`.
   An old verifier reports `UnknownKind(8)`. An updated base verifier without the ZK
   crate recognizes 8 but returns
   `BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(FormatError::DisallowedKind(8)))`
   before any payload. The ZK entry similarly rejects a clear kind.
5. Write `BJPF || LE32(1) || 08 || registration_digest || byte(log_T) || byte(log_ram)`.
   The digest occupies bytes [9,41), including for advised proofs. Require its presence in
   `crates/binary-jolt-verifier/src/admission/descriptor/envelope.rs::check_registration`.
   `crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::Prefix::read`
   already extracts it for every non-Advised kind.
   `crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::Prefix::check`
   calls `crates/binary-jolt-verifier/src/admission/descriptor/admission/identity.rs::check_row_digest`
   before the trace exponent. Fail with `DomainError::Context("header registration")`
   on inequality.
6. Write `byte(n)` then `byte(id) || LE32(capacity)` for each reservation in strictly
   increasing global record ID order. Validate the full vector as required by
   [S4, Admission and header](zk-hidden-shape.md#admission-and-header). On advised
   routes only append `LE32(n_max) || execution_digest || LE64(A) || I(advice)`.
   Append the raw proof nonce on every route. Append the minimum zero fill to make
   the entire header length a multiple of eight. There is no earlier alignment gap.
   No live count, actual advice length or final PC appears. Check the geometry and
   proof bound before the body, then require exact consumption. The body starts
   with `C(trace)` and follows the event schedule below.

**Commitment framing.** `byte` is one checked unsigned octet. Each digest and root
is 32 raw bytes. A nonce other than a grinding nonce is 16 raw bytes. For a component
`j` use `C(j) = ff || byte(component_set) || root || answers` where `ff` is one
hex byte. Answers are consecutive raw binary fields in the sampled order. An independent
identity `I(j) = commitment_nonce || C(j)` retains its nonce on replay. Inline trace,
auxiliary and join commitments use the proof nonce without another copy. The static
program is public and uses the registered static schedule without a private nonce.
S3 (pending, Commitment bytes and sessions) must supply the component set and
answer count `s` from public geometry before any read. The width of C is `34 + 16s`.
Check the marker and planned ID before decoding answers. Reject a wrong marker as
`ProofDecodeError::Scheme` and a wrong ID as `DomainError::Context("parameter set")`.
Never apply the clear set-1 exception in
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::encoded_parameters`.

**Offset fixture.** Use the synthetic mixed vector below with two reservations and
a two-answer advice schedule. These offsets are computed from this grammar.

| Half-open byte range | Field |
|---|---|
| [0,9), [9,41), [41,43) | Prefix, registration, trace and RAM exponents |
| [43,44), [44,49), [49,54) | Count, first entry, second entry |
| [54,58), [58,90), [90,98) | Horizon, common execution digest, capacity |
| [98,114), [114,116), [116,148), [148,180) | Advice nonce, parameter prefix, root, masked answers |
| [180,196), [196,200) | Proof nonce, zero padding. The trace starts at 200. |

Test truncation at every byte of every field in bare and advised proofs. Use `Wire { at, error: Truncated }`
at the first incomplete field's start, including 0, 4, 8, 9, 41, 42 and 43, then each
entry ID and capacity, advice subfield, answer, nonce and padding span. Preserve
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::format_error` for
the prefix. A complete wrong epoch wins over a missing kind. A complete wrong digest
wins over a missing exponent. Test wrong padding and trailing bytes separately.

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

**Release evidence.** The planner computes a profile digest independent of the
review records. Use `SHA3-256(Tag(profile) || P(descriptor) || W(role,variant,
horizon) || concat P(artifact))` with these canonical version-controlled artifact
bytes. In order use statement and convention rules, algorithm and model definitions,
schedule and placement tables, capacity and size domain, replay inventory including
grinds and resource bounds, P6 game and budgets, then the computed component and
combined bounds. Use the exact checked-in bytes of each input, an empty string
only for an inapplicable component, and zero for an absent variant. Include all
roles in a package's inventory. Use the package marker 10 for the aggregate
profile. Exclude approvals, generated release projections and the digest itself.
Do not include instance values such as a particular program key or the root
guest's digest-bearing input in the profile definition.

For each applicable proof require one trusted approval record containing that
profile digest, proof ID, SHA3-256 of the reviewed proof revision, named reviewer,
decision date and explicit approval. Require P1, P2, P3, P5, P6 and P9, plus P4
for integer configurations, P7 for flat packages and P8 and recursive soundness
for the last node. Verify revision hashes against the actual reviewed files
and reviewer identities against the project's trusted approval list. Human
reviewers decide approval. The generator must withhold a cell on missing,
conflicting, stale or negative evidence, failed bounds or an unsupported role.
Check the whole horizon, including smaller counts unless monotonicity is proved.
Release reads only the checked projection. CI regenerates it and fails on drift.
No evidence comes from the prover.

**Inputs to P6.** S1 (pending, Combined hiding statement) decides the adaptive
game, oracle and invocation budgets, allowed retries and composition at every
horizon. Supply the complete public byte and event view including lengths,
identifiers, statement, masks visible on the wire, tree paths, root positions,
nonce draws, seed derivation, honest search and discarded trials, squeeze windows,
rejection and abort outcomes, plus role multiplicities and the S2–S6 component
bounds. Deterministic injective framing introduces no independent sampling error.
Account for seed expansion, nonce collisions and pre-squeeze prediction, hash and
duplex queries, grinding, retries and composition in P6. Supply the leaf term
from P9. Do not assign these terms zero or infer the combined bound from a single
session. This accounting depends on report 11 (unverified). Require the reviewed
whole-proof hiding bound from Intent and a separate soundness check.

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
Lean generation and 10 of 42 planner tests failed. E4 also measured four failing
verifier executions across three distinct tests. Both selections ran the role test.
Separate the inputs before search. Filtering finished rows cannot undo a different
choice of tail.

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

Generate the ZK manifest, tables and checks together with the first allocation.
Each definition fixes component roles, rate, shrink, geometry, encoding, affine
fold, opening schedule, bounds and model. Require S3 (pending, One trace layout
and Sizing and admission) to select the smallest feasible sampled geometry with
a deterministic tie rule. Pass the relative counts from
[S2, Public layout and private coordinates](zk-pads-and-residual.md#public-layout-and-private-coordinates),
[S4, Pad region sizing](zk-hidden-shape.md#pad-region-sizing) and
[S5, Integer pads](zk-bitz.md#integer-pads) to its single checked offset function.
Include witness bits, binary sends, intermediates and residual cells, integer
bits, bridge cells, opening masks, sample protection and lane seeds. The binary
subtotal is not the encoder input size. Require contiguous ranges without internal
gaps, one final alignment and checked zero fill. Reject overflow or no fit before
allocation. Keep masks and pads small relative to the trace. Allow doubling a
one-sheet trace only for measured exceptions certified by S3.

No private level may open every leaf. Require S4's physical padding for traces
with `log_T ≤ 11` and advice up to 4 KiB, S5's small auxiliary padding and
S3's corresponding boundary and certificate padding up to the first feasible
sampled row. Test every private level even above these thresholds. Keep logical
dimensions unchanged. Enforce the minimum private fold width and dedicated
out-of-domain sample coordinates per level from S3 (pending, Hiding at every
level). These cutoffs and checks depend on P6 and P9 (report 11, unverified).
Require S3's rounded seed count in every lane at every level. It must cover
that level's queries and folded variables and the additional terminal demand
on the last level. Check the count after rounding for the fold width. This
requirement depends on P9 (report 12, unverified). Reject a short allocation
even if the overall codeword has spare space.

Refresh the source hashes tracked by
`crates/binary-jolt-planner/src/catalogue/manifest.rs::SOURCES` in
`crates/binary-jolt-planner/data/binary-jolt-verifier-data-manifest.json` when the
admission code changes, even if every generated clear schedule stays fixed. Keep clear
artifact hashes distinct from source hashes. Include new generated artifacts in the
epoch inventory.

#### Sessions and transcript domains

**Primitive encodings.** Concatenate fields in written order. `W(x)` means LE64,
`W(a,b,...)` the concatenation of those words, and `P(x)` means `W(len(x)) || x`
followed by the minimum zero fill to a multiple of eight. Use
`crates/binary-jolt-verifier/src/transcript/session.rs::PaddedBytes` with checked
length arithmetic. All lengths count bytes unless specified. Fixed-width values
have no length or padding. Booleans are words 0 or 1. `F` is the raw 16-byte
little-endian polynomial-basis field encoding. Use `H` for the admitted suite's
32-byte digest. `D(x)` is the literal ASCII `binary-jolt/zk/` followed by the
listed suffix `x` and `/v1`, with no length or terminator. `Tag(x) = P(D(x))`.
Compare a derived value against any copy on the wire before using it. Reject any
range error, unknown discriminant, unexpected field or noncanonical fill.

**Session registry.** Use the first 32 bytes of SHAKE128 on

`D(purpose) || LE32(1) || W(suite_word, profile_word, mode_word, trace_set_id)`.

Use SHA3-256 = 0 or Keccak-256 = 1 from
`crates/binary-jolt-verifier/src/hash_suite.rs::HashSuite::session_word`, the add-on
mask plus one from `crates/binary-jolt-arith/src/configuration.rs::Configuration::profile_word`
and public = 0 or committed = 1 from
`crates/binary-jolt-verifier/src/transcript/session.rs::ProgramMode`. Descriptor
mode masks are 1 and 2. Widen the admitted trace ID to a little-endian `u64`,
even in a component session. The backend and catalogue size are absent, as in
`crates/binary-jolt-verifier/src/transcript/session.rs::Identity::write_preimage`
(widths computed from source, E4). The registration binds the backend. Use these
suffixes exactly. The role codes extend the existing execution codes of
`crates/binary-jolt-verifier/src/continuation.rs::Role` only in the ZK registry.

| Purpose | Role code | Domain suffix | Availability |
|---|---|---|---|
| Single execution | 0 | `transcript` | V1 |
| Static key | 5 | `static-key` | V1 committed |
| Advice commitment | 6 | `advice-commit` | V1 advised |
| First, Middle, Last | 1, 2, 3 | `first`, `middle`, `last` respectively | Later |
| Last node | 4 | `last-node` | Later |
| Boundary object | 7 | `boundary` | Later |
| Certificate commitment | 8 | `cut-commit` | Later |
| Cut equality | 9 | `cut-equality` | Later |

The duplex absorbs the identifier, then the instance below, then scheduled events.
Never absorb the ASCII session preimage itself. Apply root spacing while absorbing,
including inside instances. It does not change wire bytes, hash preimages or length
words. Preserve all clear domains, instances and identity inputs. In particular
`crates/binary-jolt-verifier/src/transcript.rs::static_descriptor_session` uses
committed set 1 with the registered configuration and suite. Clear snapshots and
advice keep their fixed committed RV64I SHA3-256 identities at sets 1 and 3
respectively. No catalogue growth changes any old preimage.

**Inputs and maxima.** Let `R` be the admitted registration digest and `K` the
trusted program digest or checked key digest. The following definitions specify the
actual bytes before spacing. Derive all words from checked inputs, except for the
explicit wire fields above. No string below denotes a field name to absorb. The sections on events,
reserved formats and root spacing complete the session encoders.

- `S = W(log_T, log_K_bytecode, log_ram, lowest_address, entry_pc) || L ||
  P(inputs) || P(outputs) || W(panic) || K`. Use the 18 words `L` in
  `crates/binary-jolt-verifier/src/transcript.rs::memory_layout_words` order, as in
  `crates/binary-jolt-verifier/src/transcript.rs::statement_instance`. Bound each
  public byte string by both its layout maximum and the admitted statement cap.
  Check every dimension, address and layout word against the program and row.
- `V = W(n) || concat W(id + (capacity << 8))` in header order. Use the length
  and capacity words of `crates/binary-jolt-arith/src/family/capacity/entries.rs::StatementWords`
  with no live-count words. No outer `P`. Limit n to the enabled record types
  and the byte range. Check the positive u32 capacities before widening.
- `c` is the guest advice convention. Use 0 for no advice, 1 for raw bytes and
  2 for framed bytes version 1. Reserve 3 exclusively for the set-131 last-node
  wrapper, including its key, static session and advice metadata. The trusted
  registration of `(R,K)` must contain
  exactly one matching convention for every advised key. Reject missing, conflicting
  or unknown declarations and replay of the same key under another convention.
  Apply [S4, Private halt and advice](zk-hidden-shape.md#private-halt-and-advice).
  Require a crossed-convention rejection fixture before enabling framed guests.
- `A` is the layout's maximum untrusted advice size. Derive the start word and
  logical word exponent by `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::new`
  with capacity as its size argument. Apply the row cap, alignment and rounding
  checks, then S3's physical padding independently. Use
  `M = W(1,2,1,advice_set,log_words,start_word,A,c)` for version, untrusted role,
  little-endian packed words, component ID, logical size, start, capacity and convention.
  Never append the actual length slot of
  `crates/binary-jolt-verifier/src/advice/mod.rs::AdviceRegion::metadata`.
- `J(j) = commitment_nonce || W(component_set) || root || answers` is the
  transcript form of an already completed independent identity. Its width is
  `56 + 16s`. The receiver validates the wire prefix before widening the set.
  `Q` is the two public predicates defined below for flat or recursive base
  statements. For an ordinary Single and the outer guest's own statement Q is
  empty. `N = 1` outside a flat package. Require `1 ≤ N ≤ n_max` and check the
  horizon against both caller and row when advised. An advised Single can
  declare a larger horizon than its actual count. The outer guest's own
  horizon is one. Bare proofs have no horizon field.

**Active sessions.** These expressions also specify the pre-root state. For a
new commitment absorb `W(component_set) || root`, then implement S3's scheduled
sample draws and absorb the corresponding answers as F in draw order. Never
absorb the wire marker. A previously completed identity contributes J with no
repeat draws inside the consuming session.

1. Static instance = `W(1) || R || W(c) || static_words ||
   program_digest`. The first word is the envelope version from
   `crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::ENVELOPE_VERSION`.
   Use the eight words in
   `crates/binary-jolt-verifier/src/key/staged.rs::static_transcript_admitted`,
   including the final static row exponent. Append the static commitment as above.
   Replay this before computing K. The key convention byte must agree with scope.
2. Advice instance = `advice_nonce || R || K || M`. Commit once, complete its
   sample answers and verify that identity before the genesis opening. Bind a
   fresh identity even for identical advice. For advised executions recompute

   `E = H(Tag(common) || R || S || V || Q || W(N,n_max) || M || J(advice))`.

   This is the common execution digest, also the run binding for flat proofs.
   It includes neither a chunk index nor any cut, seal or claimed advice length.
   Reject a different carried digest. Define `Ablock = E || M || J(advice)`.
   On a bare path omit the entire block, including E. No presence byte is needed.
3. Execution instance = `proof_nonce || W(8,role) || S || W(c) || Q || cuts ||
   native_R || V || integer_R || B || Ablock`. For configurations without
   integer extensions, `native_R = R` and `integer_R` is empty. For M or
   Xbigint interchange those two fields. `B` is the model block below. The
   `cuts` field is empty except in a flat package. The common statement S uses
   genesis data throughout the run. These positions preserve the relative order
   of `crates/binary-jolt-verifier/src/bitz/placement.rs::commit_preamble` and
   `crates/binary-jolt-verifier/src/verifier/commitments.rs::bind_trace`.
   Bind placement and model before advice, then append the trace commitment.
   Complete all its answers before prime selection or stage challenges.

#### BitZ execution model

Use the cap and terminal rule of [S5, Planner and admission](zk-bitz.md#planner-and-admission)
for the selected configuration. There is one provisional Xbigint cap. Finish S5's
pricing sweep before enabling that model on set 128. Reserve `D(bitz/m)` for M
without Xbigint and `D(bitz/xbigint)` whenever Xbigint is enabled. A changed
released cap or terminal rule requires a new label and set. The same rules apply
to a future role's own set. Do not allocate an alternative model for the E5 minimum.

The row fixes the model. The positive integer reservations alone select the tag
and arithmetic. Ignore unrelated add-ons. A dash rejects disabled classes as
`DomainError::Declarations`. Each other entry gives the model and tag code.

| Enabled integer extensions | Neither reserved | M only | Xbigint only | Both |
|---|---|---|---|---|
| Neither | none / 0 | - | - | - |
| M | m / 0 | m / 1 | - | - |
| Xbigint | xbigint / 0 | - | xbigint / 2 | - |
| Both | xbigint / 0 | xbigint / 1 | xbigint / 2 | xbigint / 3 |

For no model, B is empty. For either model, let `t` be the code, and `U` the
subsequence of integer reservations encoded like V with its own count. Define

`placement = H(Tag(placement) || R || W(placement_rule_version,log_T,log_ram,t) || V || U)`

`B = Tag(p7) || placement || Tag(bitz/model) || W(terminal_columns,cap,t)`.

Substitute `m` or `xbigint` for `model`. This digest commits to the complete
public inputs for deterministic record placement under the registered rule. Use
the checked capacity-only layout required by [S4, Admission and header](zk-hidden-shape.md#admission-and-header).
For empty integer placement use `U = W(0)` even when binary classes are present.
Code 0 skips all arithmetic events. Nonzero codes run S5 even with no live
records. Never select the clear live-count-dependent placement tag. Check the
registration and exact named model in every pinned recipe and cache key.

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

Use the E5 Near minimum of 136,682 only in the offline selector replay in
[S5, Planner and admission](zk-bitz.md#planner-and-admission). E5 computed the
minimum using the old geometry and estimated sampler charge. Reject one unit below
it in that replay. Do not use it in the production registry or transcript.

#### Events, randomness and grinding

**Body grammar.** Expand the public schedule using
[S2, Order of events](zk-pads-and-residual.md#order-of-events),
[S4, Shape columns and check order](zk-hidden-shape.md#shape-columns-and-check-order)
and [S5, Commitments and draws](zk-bitz.md#commitments-and-draws).
They decide the event inventories, dependencies and supports. Number expanded
events from zero per session, including skipped actions. Retries consume
windows within their original event and never shift later ordinals. The ordinal is the
positional tag within that versioned schedule. Do not transmit or absorb indices,
counts or vector lengths. Use no tag bytes for inherited positional events.
Use the following additional **absorb-only** tags exactly once on entering each
present block, immediately before its first event and before any associated grind.

| Suffix for Tag | First event |
|---|---|
| `prime-residual` | First S5 prime residual round |
| `sparse` | S5 sparse prologue, even if its difficulty is zero |
| `shape` | S4 private endpoint vector |
| `intermediates` | S2 intermediate block, even when empty |
| `binary-residual` | S2 residual mask sum |
| `opening` | Submission of the joint opening targets to the S3 finalizer |

For `Send` write and absorb the identical contiguous encoded vector. For `Absorb`
only absorb the canonical public payload. `Skip` has no byte effect. Use F for
binary lanes and 16-byte little-endian canonical residues strictly below q for
prime lanes. Reject a noncanonical residue before absorption. Preserve the scheduled
width, including zero lanes, and bind each shared event once. A send of width k
costs `16k` wire bytes before grinding. Each scheduled positive site adds eight.
Count inline C and all S3 opening bytes separately, counting no tag or spacing
fill on the wire. For the planner replay every actual absorb and squeeze including
discarded windows on the submitted branch. Supply that byte and permutation trace
to [S5, Planner and admission](zk-bitz.md#planner-and-admission).

One fresh additive pad per sent stage field and one residual zero-check apply
to **binary** stage sends only. For prime sends import
[S5, Integer pads](zk-bitz.md#integer-pads) and
[The prime-field residual](zk-bitz.md#the-prime-field-residual), including
the widened integer pads (P6, report 11, unverified), modular reduction
and the scaled endpoints. Never add a second offset. Use
[S5, Prime-field events](zk-bitz.md#prime-field-events) for all
post-selection retry limits and supports. A window is 40 squeezed bytes as a
little-endian unsigned integer (`w = 320`, as in the book's Transcript chapter).
Use S5 rejection before reduction. Reject a plan unless `w − b ≥ 128`.
Use [S5, Prime selection and retries](zk-bitz.md#prime-selection-and-retries)
for projection, candidate and base draws, raw caps and meter rollback. Preserve
its existing 16-byte little-endian sampler draws. Never send or absorb q.

Use consecutive F windows for binary draws. Follow
[S2, Challenges and grinding](zk-pads-and-residual.md#challenges-and-grinding)
and [S5, Committed quotient and binary opening](zk-bitz.md#committed-quotient-and-binary-opening)
for sites and exceptions. For S4 use one schedule difficulty before each nonempty
initial host draw group and before each round challenge. No grind for a reused
draw. In both residuals enforce the respective cover exclusions of zero and one
(P6, report 11, unverified). Consume rejected windows without tags, messages or
another grind. Propagate the specified typed exhaustion. Never restart a proof.

Use `C(auxiliary)` inline at S5's late commitment site. Finish all stage and
applicable boundary checks before the binary intermediate block. Apply
[S2, Opening contract](zk-pads-and-residual.md#opening-contract) once. For a
certificate use S6's equality equations instead. S3 must append the required
packing checks in its schedule order. Validate the complete typed list locally.
Immediately after `Tag(opening)` absorb each public right-hand side as one F
in list order, including zeros. The plan fixes the list length, IDs and sources.
Send no second copy. S3's sole finalizer draws the joint weights once after
all targets are bound. Require its scheduled opening messages and final checks.
Reject outstanding residuals and missing, duplicate or unused opening obligations
before success or seal generation.

For a scheduled proof sum the aligned header length, each inline C, the
widths of all distinct sends, all positive nonce sites and S3's remaining
opening bytes. Count shared rounds once. Use S3's expected closing price
for S5 comparisons and its maximum for admission. For a package add its
envelope, directories, chunks and cut records including their equality bodies.
Check the resulting bounds against the row before reading variable data.

**Seed streams.** Take a fresh secret 32-byte uniform seed by value per proving
invocation. A flat invocation covers its package. Never put this seed on the wire.
For output of length l bytes take the first l bytes of SHAKE256 on

`Tag(seed) || seed || R || W(role,index,side,object,lane,level,event,slot) || Tag(stream)`.

Use the role code above, zero-based chunk index or positive cut index, the side and
object codes below, then zero-based lane, level, expanded event and within-event slot.
For private cells without a tape event use the relative cell index as slot. Use zero
for inapplicable positions. Distinguish multiple trees of a kind by their commitment
event. Allocate each tuple once and replay the same bytes for the same object.
This includes reused boundary identities. For stage sends, intermediates and
integer pads use the send's expanded event ordinal and the vector element index
as slot.
Leave the tree lane, level, side and object zero on these sends except for the
equality rule below. For S2 residual cells use only their index within the named
range as slot. For S3 cells use the creating commitment event, tree codes,
level, lane and cell index within that range. The stream suffixes are literal.

| Suffix | Output |
|---|---|
| `proof-nonce` | Fresh public 16 bytes per execution, cut equality proof and independent private commitment. Use the corresponding session role. |
| `binary-send`, `intermediate` | One F per stage or intermediate lane |
| `binary-mask`, `cover-a`, `cover-b`, `target-pad` | One F per S2 cell in its local order |
| `integer-pad` | S5 width rounded up to bytes, low bits first. Discard unused high bits. |
| `state-salt` | Secret salt for the hash variant of one cut, shared by its two sides |
| `bridge`, `opening-mask`, `sample-mask`, `lane-seed` | One F per S3 cell in the corresponding range |

For a proof or commitment nonce set lane, level, event and slot to zero.
Set side and object to zero except for boundary commitment sessions, which use
their side and object. For the shared state salt use `W(7,i,0,2,0,0,0,0)`.
For equality pads use `binary-send` with role 9, cut index i, side, object,
the S6 send event and all other indices zero. For independent masks in
different opening sessions use the consuming session's role and index.
The execution, commitment and certificate nonces start their instances before
any squeeze. No nonce is a seed. Replaying a supplied seed is
a test operation only. P6 must justify this derivation and the fresh nonce rule
(report 11, unverified).

**Grinding.** Keep the clear least-nonce rule (P6, report 11, unverified).
A zero difficulty has no bytes or check squeeze. For positive g, CPU and every
accelerator return the least successful candidate from zero below
`crates/binary-jolt-keccak/src/nonce.rs::GrindBits::nonce_bound`.
Write and absorb its W, then squeeze eight bytes. The low g bits of that
little-endian word must vanish. Continue squeezing for the guarded draw. The
verifier checks the submitted branch, including the bound, without repeating
the search. Apply S5's projection retry exception only there. Abort on exhaustion.

#### Reserved package and last-node formats

All entries here are disabled in V1. These rules encode
[S6, Part A](zk-continuations.md#part-a-flat-private-continuations),
[Opening schedule and cut certificate](zk-continuations.md#opening-schedule-and-cut-certificate)
and [Part B](zk-continuations.md#part-b-zk-at-the-last-recursion-step).
Use `Q = W(halt_policy) || [W(address)] || W(1)`. Code 0 selects the
panic-selected halt alone and omits the address. Code 1 requires the exact
checked public guest PC. The last word means required nonempty private advice
with no caller pin. Reject any other policy, surplus address or prior identity.
Derive Q from the caller. The package and root public input must match it.

**Package.** The envelope and certificate have distinct magic values outside
the BJPF namespace. Neither can be passed to an execution entry. Let `header0`
be the kind-8 header bytes from R through the last reservation, excluding magic,
epoch, kind and nonce. Use this exact concatenation with no additional alignment.

`BJZP || LE32(1) || header0 || K || Q || LE32(N) || LE32(n_max) ||
E || LE64(A) || I(advice) || chunks_directory || cuts_directory || bodies`.

Require N at least two. Here A is the advice capacity. Each directory entry is `LE32(index) || W(offset,length)`.
Use N chunk entries from 0 followed by N−1 cut entries from 1. Offsets start at
the beginning of bodies. Use the same order for the concatenated slices. The
first offset is zero, every next offset equals the previous end, and the last
end equals the exact body length. Check counts and all products and sums against
machine limits, available bytes, caller cap and certified per-role and aggregate
bounds before slicing or allocating. Reject zero lengths, omissions and duplicates.
Preflight all headers and cut records before any execution body. Require identical
header0, horizon, E, capacity and advice identity in each complete kind-8 chunk.
The cut records are the sole wire copies of the boundary data. Both neighbours
use those same bytes. Verify chunks in index order and check each cut immediately
after the successor. Require exact consumption of all slices and withhold success
until all cuts and chunks pass. Reject an empty last chunk as specified in S6.

**Cut i.** Set variant v to 1 for the hash profile or 2 for the state-table
profile. Use side 1 outgoing and 2 incoming, and object 1 RAM and 2 state.
Set `a = log_ram`. Define `T_i = W(i,a,v) || [state_digest]` and
`P_i = J(outRAM) || [J(outState)] || J(inRAM) || [J(inState)]`.
Include only the digest for v=1 and only the two state identities for v=2.
The wire record is

`BJZC || LE32(1) || R || T_i || wire_pair || certificate_nonce ||
I(cut-commit) || equality_body`.

Create commitments in the written order of `P_i`. In `wire_pair` use I in place
of each J in that expression. Check the trusted directory index,
extent and variant. For the state hash, use
`Keccak-256(Tag(state) || E || W(i) || salt || W(pc,x0,...,x31))` under either
suite. Price the same fresh secret 32-byte salt in both adjacent proofs first
(report 10 B6, per the security review, unverified). S6 must measure this
candidate before selection. This is a state commitment salt,
independent of the unsalted leaf construction. The salt and state stay private.

- Boundary instance = `commitment_nonce || R || K || E || T_i ||
  W(side,object,logical_words,bit_coordinates,row_coordinates)`. Use the
  dimensions of S6's logical tables. Append that object's commitment, including
  all sample exchanges, before using its identity. Keep its original nonce
  for both openings. Use independent streams in the two consuming sessions.
- In chunk j, `cuts = W(j,N) || E || concat(T_i || P_i)` for its adjacent
  cuts, input before output. First has only output and Last only input.
  Include the whole pair on each side. Process local requests per S6. The
  export `Req(j,side)` is `W(j,side) || row_point || last_column_coordinate ||
  padded_columns`, all three arrays of F in S6 order and exact dimensions.
  Derive the raw seal using `crates/binary-jolt-verifier/src/continuation.rs::seal`
  after final verification. Never read exports or seals from the package.
- Let `X = R || K || E || T_i || P_i || Req(i−1,1) || Req(i,2) ||
  predecessor_seal || successor_seal`. The independent certificate commitment
  session starts with `commitment_nonce || X` and completes its own C and
  sample exchanges. The equality instance is `certificate_nonce || X ||
  J(cut-commit)`. Append any scheduled S3 opening-mask commitments before
  their draws. The first equality draw is the low RAM bit coordinate.
  Encode S6's point draws and masked evaluations as F, with no transmitted
  points or optional direct evaluation path. Use one independent certificate
  codeword. Never reopen a chunk's pad region.

**Last node.** Use an ordinary kind-8 advised header under set 131. In this
wrapper B denotes S6's public chunk bound. Let
`Base = L || P(inputs) || P(outputs) || W(panic) || Q` use the base guest
layout and caps. Its public input is

`Tag(root-input) || W(4) || root_profile_digest || base_key_digest ||
base_registration || node_key_digest || node_registration || Base ||
W(B,root_advice_capacity)`.

Use the approved digest from Policy and certification with horizon B. The
verifier reconstructs these bytes from the caller and approved keys and
separately pins the last-node key and R.
Require exactly `W(NODE_SUCCESS)` from
`crates/binary-jolt-verifier/src/join/union/output.rs::NODE_SUCCESS` as output
and a false outer panic flag. The base panic is independent. Expose no receipt.

The private root convention is 3, permitted only on this guest. Let
`N_child` be the private base chunk count, independent of the outer Single.
Use `W(N_child) || P(child_context) || W(branch) || P(active_list)` followed by zeros
to exactly the profile's advice capacity. Branch 1 means Base and 2 Recursive.
Length words exclude all wrapper fill. Check `2 ≤ N_child ≤ B` and every S6 bound.
Use the advised child context from
`crates/binary-jolt-verifier/src/join/group/context.rs::canonical_context`
at horizon B and the ordinary node list codec consumed by
`crates/binary-jolt-keccak/rv-census/aggregator.rs::read_children` and
`crates/binary-jolt-keccak/rv-census/aggregator.rs::verify_framed` inside the
two bounded slices. Require every child to match the branch, and check internal
lengths, ordering, canonical fill and complete consumption. Keep wrapper lengths
private. The root consumes a single proof nonce. Clear children retain their own
formats and do not acquire ZK sessions.

#### Root spacing and private leaves

Implement [S6, Root spacing](zk-continuations.md#root-spacing) on the actual
absorbed stream. Count every root occurrence, including repeats inside J, after
the session ID and any earlier fields. Before its first byte insert the exact
transcript-only zero fill prescribed there. No wire count, caller padding,
separate absorb or block boundary resets the history. Start at zero per session
and reset after a nonempty squeeze, including a grind check. Charge the extra
permutations. Test the crossing and reset vector below.

For every private tree use the hash for its admitted component on
`Tag(leaf) || nonce || W(role,side,object,event,level,position) || leaf_bytes`.
Use the original identity's nonce and coordinates on replay. Object codes after
RAM and state are 3 trace, 4 advice, 5 auxiliary, 6 certificate, 7 join and
8 opening mask. Use side and object zero when inapplicable. Number levels from
zero at the initial codeword and positions from zero in encoded order. Event is
the commitment ordinal in the creating session, starting at zero. S3 must fix
the leaf bytes and the component hash for each tree. Use no leaf salts
(decision D13). The hiding claim depends on P9 (report 11, unverified).

#### Independent codec vectors

These are synthetic codec inputs, not admitted keys, schedules or proofs.
The following lengths, hashes and draws are computed from the encodings above
using the independent [Python duplex](../crates/binary-jolt-verifier/tests/vectors/generate_session_vectors.py).
Use hexadecimal for octets, decimal for word arguments and `xx^n` for n
copies of byte xx. Test fields separately before comparing the final hashes.

For each of the three active purposes use the preimage
`D(purpose) || LE32(1) || W(0,34,1,128)`. This is a committed SHA3-256
configuration with both integer extensions. The public RV64I control uses
`D(transcript) || LE32(1) || W(0,1,0,128)`. Its ID is
`b3a41f1e34851aa078740d4766282de6dbbdf157943174fc213c4f030f1be159`.

| Purpose | Session ID |
|---|---|
| `static-key` | `e4acc1fe299926ccf9d5c157c359b571e5932a30a09abca632718bd92fa22d2d` |
| `advice-commit` | `eeeef29d845b12eebce76578150ceded8ca3e3470d31f69b95f54ed14ea36435` |
| `transcript` | `8fa86f78ba1afa7649f0de5c61680f6745ff0d3ddc3c8bc393b4bd52bc696792` |

Set `R = 11^32`, `K = 22^32` and use K also as a synthetic program digest
in the isolated static test. The proof nonce Z runs from 00 through 0f.
Use the following instance bytes, before appending the new commitment.

- Static = `W(1) || R || W(1) || W(34,0,5,0,0,0,0,5) || K`.
- Advice = `44^16 || R || K || M` where `M = W(1,2,1,128,5,0,256,1)`.
  For reuse set `J = 44^16 || W(128) || 55^32 || 66^16 || 77^16`.
- Single = `Z || W(8,0) || S || W(1) || V || R || B || E || M || J`.
  Set `S = W(12,5,12,0,0) || L || W(0,0,0) || K`. Set the fifth word
  of L to 256 and every other word to zero. Compute E with empty Q and
  `N = n_max = 1`. Use placement rule 1, `U = V`, the indicated tag t
  and S5's provisional Xbigint cap. Record IDs 6 and 19 each reserve one
  record when present. For the mixed header the compact entries including
  the count are `0206010000001301000000`.

| t | V in hex |
|---|---|
| 0 | `0000000000000000` |
| 1 | `01000000000000000601000000000000` |
| 2 | `01000000000000001301000000000000` |
| 3 | `020000000000000006010000000000001301000000000000` |

For t = 3 the placement digest is
`924f820c65392315d53b413f82a9296353a6822d1179abe66fcb8f2e7c3c0c53`
and E is `c8c34c53c81ce957404b0a3a06fc4e89037b5ef63a43bbd701e09afa6d5868d6`.
Start each duplex with its ID. Absorb its instance followed by `W(128)` and
the new root. Use `88^32` for static, `55^32` for advice and `33^32` for
trace. Squeeze one F. The check hash below covers the instance alone.

| Case | Bytes | SHA-256 of instance | First F in squeeze order |
|---|---|---|---|
| Static | 144 | `98772b1e81a0a2b0a1ca7649f630fbd3fb669ae0a151befba35b5236f492fecc` | `1b3e3fbcf27f80d8286c501753421f8f` |
| Advice | 144 | `28ed072ab5b3e65de314d8c77a929466fd23dbec57fcfc51e587e78c7acd64bd` | `bac40bba0e2cfcd38a082bb935dd5eb1` |
| Single 0 | 632 | `9c1535ddee450c576636b6a46cc70ae3dcf151a562948696647afc5de17500e5` | `181090c6de8672d6955464eab55af72a` |
| Single 1 | 640 | `8eb054b6d371369a11887119a5e818eb2c1e8429184c8420a91a422369feefcf` | `5858cd6ed2d0f54736330f64317dab11` |
| Single 2 | 640 | `b1e492ca6fa5b881f626b861d6e80655596550deb2e9cc2ee916c16213742cfa` | `640874c866955a64f11397b2b0a8e203` |
| Single 3 | 648 | `8b33a0976ba9b60b7a3405501db4d168fdf016a508bb3f705e042f179ef3f041` | `0a7d8fb58b243a6e7a645e602a4a646f` |

For Single 3 squeeze again to get `04dcdfbf4846afbc46c2af9a236df7ba`.
Absorb synthetic answers `99^16 || aa^16`. A test squeeze gives
`5a8a3b0c18d27f8c9da277374cc9b9a7`. Do not add that probe to production.
For the [S6 spacing fixture](zk-continuations.md#root-spacing) the draws are
`62ed8703d0270c686a73092c82d015f6` and `cae20fc74a39ca06f5a5ba3a58e48b3b`.

- With seed 00 through 1f, the same R, every selector zero and stream
  `proof-nonce`, expect `a2ecd0a0c91e5d21657d76dd61830cef`.
- Start a fresh duplex with synthetic ID 00 through 1f. Absorb `Tag(sparse)`
  and grind at difficulty 3. The least nonce is 5. Its check bytes are
  `b83590be3ba7d871` and the next F is `f6fc8fb64a3fbfe76474431ea7819981`.
  Script failing checks through the bound and require exhaustion.
- In an isolated restricted prime draw with test modulus 17, supply an all-ff
  window followed by all zeros. Expect rejection then 2. Replace the second
  window with all ff and expect `ChallengeExhausted`. For each covered binary
  draw supply F values 0, 1, 2 and expect 2. Supply only zeros through S2's
  limit and require exhaustion. Check consumption and no repeated grind.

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
output. Check the table hash before invoking nextest in CI too. Fail on a missing
file, a mismatch, zero selected tests or a skipped result. [Extended CI](../.github/workflows/rust.yml) also runs the target through
`test-binary-jolt-prover` from the archive and `binary-jolt-arch` on native golden runs.

Keep clear vectors and rendered artifacts byte-identical. Refresh only the
affected source hashes as specified under Catalogue and generators. Compare
with the pre-change checkout. Editing a generator and its expected output
together can conceal drift.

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
  pad per sent binary stage field and one binary residual check. Use S5's
  integer pads and separate prime residual for arithmetic. Commit pads and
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

- **S3, schedules and openings (X07, X18).** S3 is unwritten. Keep set 128
  disabled until a checked catalogue record supplies component IDs, rates,
  geometry, private offsets, sampled leaf payloads and hashes, commit sample
  counts and draw order, packing checks, opening messages and byte and work
  bounds for every enabled route. Apply S3's counter to S2, S4 and S5 inputs.
  Measure the private fraction and one-sheet exceptions against a published
  limit. Check the affine folds, overflow and terminal protection, sample
  coordinates and lane seeds at every level. Require P2, P3 and P9. S7 must
  register any further message encodings before enabling the record.
- **S2, S4 and S5, full transcript fixtures (X09, X18).** The codec vectors
  fix the preamble and isolated draws. Full seeded vectors require the S3
  schedules and concrete capacity tapes. Freeze each event's action, offset,
  bytes, absorb and squeeze windows, selected nonce and final state. Include
  S2's shared rounds and intermediate block, S4's advised mixed execution
  and crossed guest conventions, and S5's fixed, sampled and retried primes.
  Pin each prime, post-selection state and first integer challenge, including
  the inner-first case. Exercise discarded trials, rejected draws and every
  exhaustion limit. Require independent encoder, prover and stream verifier
  agreement before accepting the corresponding route. These tests are pending.
- **S5, production pricing (X04).** Run the full capacity sweep in S5 with
  S3 closing costs and the actual permutation trace. Confirm or revise the
  provisional cap before allocation. Recompute the affected provisional
  vectors if it changes. Publish the covered domain and frontier together.
- **S6, later profiles (X10, X11, X13, X18).** Price both boundary variants
  and settle the state salt length with binding and hiding arguments. Require
  S3's independent certificate layout, joint treatment of both uses of each
  boundary and measured aggregate bounds. Freeze seeded byte and draw vectors
  through both seals and the first equality draw for each profile. Check
  both private root branches, caps and the approved guest before enabling
  the root. Keep Later cells closed in V1. A public or unadvised flat
  profile needs a separate program binding, role rules and fixtures.
- **S1, combined bound (X14).** S1 must publish the versioned adaptive game,
  budgets, retry policy and composition for each horizon. Require the review
  records under Policy and certification before release. The inputs from
  report 11 remain unverified pending P6 and P9.
- **Timing tolerance.** Run the paired unchanged-code benchmark on a quiet host
  and record its variation before setting a regression threshold.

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
- The R1 rulings assign interfaces across these specs. Reports 11 (hiding
  error) and 12 (affine folding) supply unverified inputs to P6 and P9.
