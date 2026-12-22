# M2-0 compatibility baseline for clear proofs

> Compatibility checks and a proposed timing procedure for clear proofs. 2026-12-22. Binary Jolt at `0fa4e94c402`.
> The experiment used additional code at `343efd4488e`, separate from this branch.
> Working note. Not reviewed.

The new golden test (`crates/binary-jolt-prover/tests/proof_golden/compatibility.rs`) pins 13 epoch-1 WHIR proofs from 11 fixtures, including all three roles of one continuation.
For each proof, it checks the program binding, serialized key where present, descriptor bytes, registration digest, transcript prefix and first two recorded field challenges.
Public programs have no serialized key, and the verifier has no separate key encoding.
The node fixture proves a small MUL guest under the canonical node registration. It does not run the recursive verifier guest.
Coverage is limited to the selected SHA3-256, set-5 examples of each class.

## Existing coverage

A frozen value detects a change even when the prover and verifier change together.
Round trips, rejection tests and agreement between two current implementations give different evidence.

| Check | Rows | Fixed values and comparisons |
| --- | --- | --- |
| [Proof goldens](../../crates/binary-jolt-prover/tests/proof_golden/fixtures.rs) and [constants](../../crates/binary-jolt-prover/tests/proof_golden/sha3.rs) | RV64I input-loop at log T 7 in both modes, committed recursion guest at 7 and large loop at 20, each with WHIR and TransparentBits | Eight whole-proof SHA-256 values. Public WHIR input-loop also fixes ordered section names and 64-bit hash prefixes. One and four Rayon threads must agree. Committed keys round-trip. The recursion ELF runs ordinary RV64I. |
| Other [proof_golden](../../crates/binary-jolt-prover/tests/proof_golden.rs) cases | Four Keccak calls in both modes, RV64I ingress, concurrency and crossed static geometry | Set 5 is literal. The other cases check verification, section consumption or equality across runs without independent proof hashes. |
| [Wire suite](../../ci/proof-selections.json) and [counting loop](../../crates/binary-jolt-prover/tests/e2e/stream/encoding.rs) | Committed RV64I TransparentBits. Stream tests also cover public and committed WHIR, integer, bigint, mixed and shared ticks, advice and straddles | The counting loop has archived proof and key bytes, program and key digests, preamble, commitment, wire length and SHA3-256. It compares the next squeeze with an independent sponge. Other stream cases check framing and mutations. PR wire selects the public WHIR input-loop and Keccak cases from the golden binary. |
| [Integer vectors](../../crates/binary-jolt-prover/tests/rest/bitz/staged/determinism.rs) and [continuations](../../crates/binary-jolt-prover/tests/rest/bitz/staged/continuations/budgeted.rs) | Eleven RV64IM populations in each mode, plus a committed three-chunk MUL run without advice at log T 5 | Whole-proof SHA3-256 and section sizes. The continuation fixes lengths and SHA3-256 for three proofs, three seals and two certificates. [Public RV64I emissions](../../crates/binary-jolt-prover/tests/e2e/continuations/emissions.rs) at log T 10 fix one SHA-256 over four debug statements, four proofs and three certificates with length prefixes. |
| [Tamper suite](../../crates/binary-jolt-prover/tests/tamper.rs), configured and [recursive roots](../../crates/binary-jolt-prover/tests/recursion_root/sha3.rs) | Public and committed RV64I, WHIR openings, Zicclsm, empty M, child proofs, node and root contexts | Rejects altered proof cells, statements, registrations, keys and receipts. These checks alone fix no complete byte string. |
| [Program keys](../../crates/binary-jolt-prover/src/key/tests.rs) and [verifier key tests](../../crates/binary-jolt-verifier/src/key/tests.rs) | Counting-loop keys for WHIR and transparent, configured Zicclsm and Zbc + Xgf128, synthetic RV64I and Xgf128 + Zicclsm with and without padding | Literal key bytes and digests for selected cases, configured roots and identities, and an independent continuation-extension encoding. [Verifier preprocessing](../../crates/binary-jolt-verifier/src/preprocessing.rs) uses a public program or the committed ProgramKey with unit WHIR setup. |
| [Catalogue](../../crates/binary-jolt-verifier/src/admission/descriptor/tests.rs) and [identity tests](../../crates/binary-jolt-verifier/src/admission/descriptor/admission/identity/tests.rs) | Per suite, 64 masks × two modes, 64 committed advice rows and 32 advised continuation rows including the production block. SHA3 adds the node. | [449 vectors](../../scripts/fixtures/registration_descriptor.json) fix canonical bytes and registration digests. A separate test recomputes SHA3-256 over the domain, little-endian length and bytes for RV64I, M, Keccak, bigint and both ports in both modes. |
| [Session tests](../../crates/binary-jolt-verifier/src/transcript/session_tests.rs) | Both suites, 64 masks, both modes, sets 1–6 and four session domains, plus snapshot commit | Checks unique parses and distinct identifiers. The frozen SHA3 grid covers the 32 non-Xbigint masks, both modes, six sets and proof/static sessions. Separate vectors fix snapshot identities and a synthetic committed RV64I set-3 first response, scheduled draws and states. |
| [Planner](../../crates/binary-jolt-planner/src/rust_table.rs) | Six trace sets × 32 trace sizes × 28 static sizes | `committed_table_is_current` regenerates 5,376 committed opening selections from the manifest and compares Rust source. Companion tests compare trace and auxiliary, static and snapshot tables. |
| [Lean generator](../../crates/binary-jolt-lean-gen/tests/current.rs) | Public RV64I registrations under both suites, 192 public WHIR schedules, arithmetic, decode and protocol data | `committed_lean_matches_the_tables` compares all 55 rendered files to checked-in text. Simultaneous generator and output edits can pass both generator checks. |
| [Release scanner](../../scripts/release/release.py) | Shipped, readable text after release rewrites | Checks internal references and other residue. It skips binaries and files over 2 MiB. It pins no protocol object. The separate epoch inventory records checksums and regeneration recipes for selected artifacts. |

## Gaps and fixture choices

The existing goldens lacked execution-specific key and draw checks, even where they already fixed proof bytes.
The new test reuses the input-loop, committed advice, binary-family, Keccak and BitZ helpers.
It runs the following cases sequentially. Times include fixture preparation, proving, replay and hashing in one focused nextest run.
The continuation time also includes certification and the join. Nextest reported no peak RSS.

| Fixture | Execution | Elapsed (ms) |
| --- | --- | ---: |
| Public | RV64I input-loop, input 8 | 42.94 |
| Committed | Same guest and input, committed program | 46.72 |
| Advice | Committed RV64IM, eight bytes encoding 23, output 69 | 32.76 |
| Zbc | Carryless multiply variants | 563.34 |
| Xgf128 | Three binary-field multiply variants | 553.49 |
| Zicclsm | Doubleword store and load across word boundaries | 465.71 |
| Xkeccak | Keccak-f and SHA3-256 on 64 bytes, covering both partitions | 655.42 |
| M | RV64IM MUL and DIV with live BitZ records | 488.62 |
| Xbigint | Slot-zero modular multiplication of 2 and 7 | 549.77 |
| Node | Mask 63, node-specific size limits, one MUL, eight zero advice bytes | 534.08 |
| First, Middle, Last | Existing committed RV64IM continuation with one MUL per chunk | 595.80 total |

All rows after Public use committed programs. The continuation shares the M registration and has a different program key.
Several shared helpers admit the fixture under the experimental test policy. I matched every descriptor and registration to the release catalogue.
Extended CI runs the new test in the archived prover suite and native golden jobs.
The PR wire filter excludes this standalone test. I left CI selection unchanged. Run the focused check on each compatibility change before relying on extended CI.

## Digests

The checked table (`crates/binary-jolt-prover/tests/proof_golden/compatibility.golden`) contains the full 256-bit values.
Its SHA-256 is `7abb29d860b35e111a5387cd5da9fd736a32c31dc3c513f12ed86761c0c355b4`.
The table below shows the first 12 hex digits for comparison. The test compares all digits.

- **Proof**, **key** and **descriptor** are SHA-256 of the complete proof, `ProgramKey::to_bytes()` and `RegistrationDescriptor::encode()`. A dash marks an absent key.
- **Binding** and **registration** are the verifier's program or key identity and domain-separated descriptor digest, shown directly.
- **Prefix** is SHA-256 of the [first recorded phase](../../crates/binary-jolt-verifier/src/test_utils/merkle_roots.rs), including the session ID, instance and all subsequent absorbs before the first nonempty squeeze. The identity preimage itself remains covered by the session tests.
- **Draws** is SHA-256 of the first two recorded F128 challenges in order, each encoded as 16 little-endian bytes. This excludes raw squeeze lengths and the separate prime-field query.

| Fixture | Proof | Key | Binding | Descriptor | Registration | Prefix | Draws |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Public | `d85126836707` | `-` | `2c718640ed1b` | `307d0fe4c5b1` | `888edd3e828e` | `e58d1a90a3b2` | `a3c0f1e9eb05` |
| Committed | `62a0a199529a` | `34155f1b1469` | `731a641afbbd` | `453cfc1d6f3c` | `7f3408ac1755` | `43d52d7562a2` | `456812037ede` |
| Advice | `0d014903fa30` | `5a9d1eec740d` | `ea0461074030` | `8e2c823b5b8f` | `a6c312468498` | `1cb4212285c6` | `d7f0edfe4084` |
| Zbc | `f1ce0a7a31dd` | `6013d769e01e` | `78ebfaff7a1d` | `427bd124303d` | `d69fd118ef78` | `a5a6ac1b31a0` | `0c3ea29fd2d6` |
| Xgf128 | `f6e66ebea409` | `ce7516e74305` | `3549fad299ae` | `06825d7cf403` | `ea660f8237f8` | `98162903ba21` | `0f0470a833e5` |
| Zicclsm | `aa4a5fc0871f` | `1e9646651fc2` | `40408e7cc0d8` | `601166c122a7` | `32a08fcfdeaf` | `aa640f472eef` | `ed3db7f5aa6e` |
| Xkeccak | `afcd0b0d657c` | `fc33a04ac5d6` | `fdb16345be01` | `4ab41b30203c` | `8b9d21132c9d` | `cce1a326b8ee` | `5437d080506d` |
| M | `298cb9a65e62` | `603b195dc1a3` | `35978d29765b` | `04514db77b94` | `ac4bae569601` | `020002002582` | `25d8b3e3c23f` |
| Xbigint | `a9a58843a14f` | `b81812873457` | `e15bdcb96007` | `06babfc5258c` | `e65d37fc79e3` | `f829039aece5` | `42e49f036b12` |
| Node | `09edc08c9dcd` | `ee7e7abd6caa` | `0cdd7c14218b` | `c7528ed5e245` | `fdad23e64a93` | `26bd822920e6` | `823c38118539` |
| First | `8f7ae4ad3b9a` | `1d7ad1d227ba` | `47ab94282149` | `04514db77b94` | `ac4bae569601` | `ca000abe7fd6` | `529a135be3ca` |
| Middle | `6dbecc6e40b8` | `1d7ad1d227ba` | `47ab94282149` | `04514db77b94` | `ac4bae569601` | `04be9ac0d47f` | `70a2837532aa` |
| Last | `45ef9d77b16c` | `1d7ad1d227ba` | `47ab94282149` | `04514db77b94` | `ac4bae569601` | `0eec2646bbbe` | `1e956f06884d` |

### Generator snapshots

I hashed the four generated Rust files in [the verifier's WHIR directory](../../crates/binary-jolt-verifier/src/whir) and the 55 outputs of the Lean generator. Compare these hashes before accepting a regeneration. A changed source hash calls for a diff of the old entries, since formatting or appended rows can change a file without changing an old selection.

| Output | SHA-256 |
| --- | --- |
| committed_johnson.rs | `5411d88ea5a51af5436abdc6704f5841560cb0eec8db7071312c0e85c307a5fe` |
| trace_johnson.rs | `202ca165e22258a49133dc5dceb715461aa27ec2c92379732b9eaf074ea3f9b3` |
| static_johnson.rs | `9a95209010f49fd2e1fc0f550a808ed9b01b7e911e726c715047d51ce07502d2` |
| snapshot_johnson.rs | `5386ae635bd4fdd6c7ceada1c3030a19d0fdce39ddefbf2d83e20fe501ea97af` |
| Lean file manifest | `aaeee39ae0ceba39dd8b87a669a48f774775e477825b8a31fed2f9785e50372b` |

I computed the hashes from the workspace root with this procedure. The Lean digest covers the sorted relative paths and file digests, including newlines.

```sh
python3 -B - <<'PY'
import hashlib, re
from pathlib import Path
def sha(b): return hashlib.sha256(b).hexdigest()
for file in sorted(Path('crates/binary-jolt-verifier/src/whir').glob('*_johnson.rs')):
    print(file.name, sha(file.read_bytes()))
src = Path('crates/binary-jolt-lean-gen/src')
paths = sorted(set(re.findall(r'"(BinaryJoltQed/[^"\n]+\.lean)"',
                              '\n'.join(f.read_text() for f in src.rglob('*.rs')))))
assert len(paths) == 55
print(sha(''.join(sha((Path('BinaryJoltQed')/f).read_bytes())+'  '+f+'\n' for f in paths).encode()))
PY
```

## Reproduction and results

I ran these checks on Apple silicon with Rust 1.99.1 and nextest 0.9.143, at `0fa4e94c402`.
I set `CARGO_BUILD_JOBS=5` and `NEXTEST_TEST_THREADS=1`. I checked the host lock before each heavy command and ran its wait command before the full golden suite.

### Check the existing baseline

```sh
export CARGO_BUILD_JOBS=5 NEXTEST_TEST_THREADS=1
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden \
  -E 'test(=compatibility::registered_bytes)' --success-output immediate
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden
```

The focused check passed in 4.548 s. All 22 tests passed in 18.833 s with no skips.
The original golden cases took the following times.

| Guest and mode | WHIR (ms) | Transparent (ms) |
| --- | ---: | ---: |
| Input-loop, public | 57 | 56 |
| Input-loop, committed | 58 | 48 |
| Recursion guest, committed | 57 | 52 |
| Large loop, committed | 1,899 | 2,830 |

These elapsed times describe test runs on a shared host. They exclude compilation.

### Regenerate after an intentional format change

Keep fixture changes in the prover golden suite. The verifier crate defines descriptor and session bytes, the planner selects Johnson schedules, and the Lean generator renders the extracted tables.
For a byte-preserving change, run the checks above with `UPDATE_REGISTERED_GOLDEN` unset. Investigate differences before updating any expected values.
For a reviewed format change, retain the old table in version control, then run this one command and review the diff.

```sh
UPDATE_REGISTERED_GOLDEN=1 cargo nextest run --locked --cargo-quiet -p binary-jolt-prover \
  --features test-utils --test proof_golden -E 'test(=compatibility::registered_bytes)' --success-output immediate
```

I ran the writer twice successfully. The second run left the file's SHA-256 unchanged.
The writer only updates `compatibility.golden`. Rerun the ordinary golden suite afterward so that the comparison uses the newly compiled values.
During development, the M-only advice helper rejected the node's Xbigint shape. An intermediate node trace also failed the outer proof check.
The final fixture builds a port-aware witness with explicit halt padding and replays the proof under the node registration.

### Other checks I ran

```sh
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner --lib -E 'test(table_is_current)'
cargo nextest run --locked --cargo-quiet -p binary-jolt-lean-gen --test current -E 'test(=committed_lean_matches_the_tables)'
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils --lib \
  -E 'test(canonical_catalogue) | test(release_node_rows_match_frozen_vectors) | test(port_descriptor_identity_is_one_per_configuration_and_mode) | test(transcript::tests::)'
python3 -B crates/binary-jolt-prover/tests/vectors/generate_key_vectors.py --check
python3 -B crates/binary-jolt-prover/tests/vectors/generate_digest_vectors.py --check
python3 -B crates/binary-jolt-verifier/tests/vectors/generate_session_vectors.py --check
cargo clippy --locked --quiet -p binary-jolt-prover --features test-utils --test proof_golden -- -D warnings
rustfmt --edition 2021 --check crates/binary-jolt-prover/tests/proof_golden.rs
git diff --check
```

Four planner tests, one Lean generation test and 21 verifier tests passed. All three independent Python checks passed.
Clippy passed after I scoped the test-only panic expectation to the imported BitZ helpers. Formatting and whitespace checks passed.
I checked the report links, shell syntax and digest prefixes. The release scanner found no residue in the five changed files.
I also compared all 13 descriptor hashes and registration identities with the catalogue in Python. Both input-loop proofs matched the original WHIR hashes.

## Quiet paired run for unchanged code

I did not run this procedure. It uses the [production CPU benchmark](../../crates/binary-jolt-bench-prod/README.md) and its [pairing rules](../../crates/binary-jolt-bench-prod/benches/real_programs/process.rs).
Use a quiet host, a clean checkout and the same compiler, target flags, Cargo profile and dependency features in each pair.
Build outside the timed interval. Check the lock separately before each build.

```sh
export CARGO_BUILD_JOBS=5
sha=$(git rev-parse HEAD)
cargo bench --locked -p binary-jolt-bench-prod --bench real_programs --no-run
cargo bench --locked -p binary-jolt-bench-prod --features test-utils --bench real_programs --no-run
```

Save the absolute executable paths from the two builds as `DEFAULT_EXE` and `FIXTURE_EXE`, respectively.
Use the same executable and full commit for both arms of each pair.
I chose eight threads and eight pairs per row, following the README's paired example. Use its log T 22 for the full fixture and the documented defaults for the other profiles.
Reserve the host for one profile per invocation, with a 60-minute ceiling. Release the reservation when the command exits. Discard a run if the reservation expires early. The example omits the host-specific lock wrapper. Set `out` to a separate output directory.

```bash
set -e
run_pair() {
  local exe=$1 profile=$2 log_t=$3
    "$exe" --profile "$profile" --log-t "$log_t" --threads 8 --samples 8 \
    --commit "$sha" --against "$exe" --base-commit "$sha" --json "$out/$profile.json"
}
run_pair "$DEFAULT_EXE" input-loop 6
run_pair "$DEFAULT_EXE" rv64i-public 20
run_pair "$DEFAULT_EXE" all-features-production 20
run_pair "$FIXTURE_EXE" rv64im 20
run_pair "$FIXTURE_EXE" all-features-fixture 22
run_pair "$FIXTURE_EXE" all-on-benchmark 20
```

The default build uses release registrations. The three fixture runs require `test-utils`.
The harness launches 16 fresh processes per row, starting base first and alternating pair order.
Require eight verified, comparable pairs, four in each order. Match build settings, workload, descriptor, geometry and proof digests. Inspect load and top processes in the JSON.
Save per-arm medians and ranges, proof sizes, peak RSS and the geometric mean and range of head/base proving times for each row.
Use deviations from 1 on unchanged code to set a tolerance before comparing revisions. The harness computes paired ratios only for proving time. Compare verification times separately by `sample_index`.

## Limits

I did not run timing benchmarks, set a performance tolerance, build Lean proofs, run CUDA, run the full wire or tamper suites, or build a recursive tree.
The test regenerates the selected byte strings from fixed inputs and stores digests. It does not archive additional raw proof or key files or establish compatibility for all possible executions.
No production code, protocol bytes, existing golden constants or CI filters changed.

RESULT: confirms-plan All requested classes have reproducible digest checks, with quiet-host measurement still pending.
