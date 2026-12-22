# E4. A downstream WHIR scheme and a new parameter ID

> Integration test of a downstream WHIR driver and a new parameter ID. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `3d73f3411fb`, separate from this branch.
> Working note. Not reviewed.

A downstream driver proved an RV64I counting loop with backend 3, and the downstream verifier accepted both the public and committed versions. The existing checked proof APIs sufficed once the prover had a driver adapter and the verifier admitted the test row. The verifier library compiled on the host and the recursion guest target, though only the host test build admits that row. Adding trace set 11 broke Lean generation, planner drift checks and verifier tests. A fresh search with a duplicate of set 5 changed none of the 5,376 old committed selections I compared. The inventory also detects the test-only change to the verifier’s admission code.

## Results

Counts and pass or fail results are measurements unless marked otherwise. IDs, field widths, dimensions and test inputs come from source. Commands ran on the arm64 worktree at `dcd01151f8`. Paths below use `V`, `P`, `C`, `G`, `L` and `Z` for the `src/` directories of `crates/binary-jolt-{verifier,prover,pcs,planner,lean-gen,zk-probe}`, respectively.

| Downstream attempt | Observed result | Required change or existing API |
|---|---|---|
| Implement `V/commitment.rs::BitsCommitmentScheme` on `Z/lib.rs::ProbeBits` | Compiled. The library owns the type. | Delegate the commitment, bounds, wire and opening operations to `V/whir/verify.rs::WhirBits`. Rebuild the variants of `V/commitment.rs::CommittedInput` for the target scheme. |
| Implement `P/commitment/mod.rs::BitsCommitmentProver` on `ProbeBits` in the integration test | E0117. The test target is a separate Rust crate. It owns neither the trait nor the scheme. | The test owns `ProbeDriver` and implements `P/commitment/driver.rs::BitsCommitmentDriver` with `Scheme = ProbeBits`. The old implementation in `P/commitment/whir.rs::WhirBits` supplies the CPU operations. |
| Call `P/prover.rs::prove_in_execution_with`, `P/prover/batches.rs::prove_from_outer` or `V/verifier.rs::verify_body` | E0603. The functions or enclosing module are private. | Use `P/prover.rs::prove` and `V/verifier/entry.rs::verify` for a complete run. |
| Use `V/whir/verify/body.rs::OpeningBody` or `C/open/body.rs::Bridge` | E0603 at both private body modules. | The existing stream methods handle WHIR. This experiment needed no PCS export. |
| Define a role, obtain the token for `ProofSource::run` or construct an arbitrary request | In `V/verifier/entry.rs`, `Role` requires private `sealed::SealedRole` (E0277), `sealed::Token` is inaccessible (E0603) and `VerifyRequest::new` is private (E0624). | Use `V/verifier/entry.rs::VerifyRequest::bytes` with `Single` and execution admission. No constructor was missing for this route. |
| Run before changing admission | `V/admission/descriptor/admission.rs::Admission::fixture_under` panicked on `Unknown("commitment backend")`. The non-WHIR fixture selects set 1. | Only with `test-utils`, `V/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` now accepts backend 3 for RV64I, single-only, set 1. `V/admission/descriptor/soundness.rs::Certificate::covers` still requires backend 1 and set 5. |
| Reuse the legacy prover and verify downstream | `P/commitment/driver.rs::Driven` implements both legacy traits. Its key type differs from `ProgramKey<ProbeBits>`. | `Driven::verifier` checks the key bytes with `V/key/staged.rs::ProgramKey::from_bytes_descriptor` under the same admission, or binds the public program with `V/preprocessing.rs::VerifierPreprocessing::with_descriptor`. No cast or unchecked constructor is needed. |
| Exercise `crates/binary-jolt-zk-probe/tests/driver.rs::downstream_rv64i` | The input was `P/test_programs.rs::Program::CountingLoop` with three iterations and `log_T = 5`. Both proofs verified. Both truncated proofs and both release admissions failed. | The committed key kept identical bytes and digest across the two types. Reading it as `WhirBits` failed at the backend check in `V/admission/descriptor/domain.rs::RegistrationDescriptor::validate_metadata`. |
| Build `Z/lib.rs::verify_probe` without dev dependencies | Host and guest library checks passed. The host normal and build graph contained no Binary Jolt prover, PCS or CUDA crate. | Only the test directly depends on the prover, PCS and Binary Jolt transcript crates. The transcript crate remains a transitive dependency of the verifier-only build. The guest cannot admit this test-only backend. |

| Final checks | Measured outcome |
|---|---|
| Probe and golden tests | The all-targets check, strict Clippy, downstream integration test and all 21 unchanged golden tests passed. |
| Restored catalogue | Both Lean drift tests, all 42 planner tests, all 38 selected verifier tests and a full schedule search against the checked-in manifest and tables passed. |
| Final catalogue inventory | 119 checks passed. Only `manifest.freshness` failed. All 11 asset hashes matched. Among 31 source hashes, only `V/admission/descriptor/mod.rs` differed. `G/catalogue/manifest.rs::SOURCES` includes the file even for a test-only edit. I left the generated inventory unchanged. |

### Generator and fixture results

| Check with set 11 | Measured outcome and cause |
|---|---|
| Lean CLI and `crates/binary-jolt-lean-gen/tests/current.rs::committed_lean_matches_the_tables` and `generator_recreates_a_deleted_file` | Both tests and the CLI failed with `unexpected parameter set 11`. `L/whir.rs::render_tables` scans byte IDs and allows only trace 1–6 and auxiliary 7–10. `L/generated.rs::write_generated` renders everything before writing. No replacement Lean table was produced. The test matched the registration file before the table error. |
| Planner tests | 32 passed and 10 failed. `G/certificate.rs::check` expected 441 rows and found 409. This affected `G/certificate.rs::check_rejects_a_level_without_a_final_message`, `G/families.rs::{family_certification_requires_set_1, oversized_public_all_position_level_is_rejected}`, `G/report.rs::{openings_need_nonempty_distinct_sets, one_set_composes_alone}` and `G/rust_table.rs::{default_committed_openings_use_r1_s2, committed_table_rejects_partial_sets}`. |
| Other planner failures included in that total | `G/rust_table.rs::{committed_table_is_current, johnson_table_is_current, every_johnson_bridge_matches_its_certified_phase}` failed in `johnson_row` on the missing set 11 row at exponent 1. |
| Search and inventory | `G/bin/gen_whir_schedules.rs::main` rejected the old manifest with `--check`. Generation and certification succeeded with separate outputs. `G/catalogue/generators.rs::whir` failed the row count and the inventory reported stale manifest freshness. Both failures disappeared after I restored the catalogue and before I changed the admission gate. Both runs also reported 26 unimplemented required checks. These alone kept the restored manifests stage at exit 1. |
| Full comparison of generated data | Removing the new trace rows left every old JSON section equal. Static and snapshot Rust files were byte-identical. Only ID 11 was added to the keyed arrays. I found 0 changes among 320 old trace slots (including empty auxiliary slots) and 0 among 5,376 committed records, including source, forced join and tail. |
| Verifier | The first selection passed 13 of 15 tests. `V/whir/params/tests.rs::only_trace_sets_are_configurable` expected no role at 11. `V/whir/johnson.rs::every_trace_and_auxiliary_row_matches_the_manifest` expected a row there. The overlapping session and parameter selection passed 21 of 23. It repeated the role failure and failed `V/transcript/session_tests.rs::admitted_session_identifiers_are_pairwise_distinct_across_kinds` on the hard-coded ID list before it compared preimages. |
| Passing compatibility checks | `V/whir/committed_record.rs::committed_selection_anchors`, the key, registration, format, mutation and certificate checks passed. `V/whir/wire/tests.rs::admitted_commitment_set_rejects_a_recognized_alternate_before_its_schedule` and `V/transcript/session_tests.rs::identity_kats_cover_all_profiles_modes_parameter_sets_and_static_sessions` only iterate over IDs 1–6. |
| Session preimages | **Computed from source.** No old preimage changes. `V/transcript/session.rs::Identity::write_preimage` writes domain, epoch, suite, configuration, mode and parameter. It widens the `u8` ID to a little-endian `u64`. The preimage contains neither backend nor catalogue size. The old session digest test passed. This corrects the description of a one-byte encoding in [report 09](09-plan-eng-review.md). |

## Method and evidence

I ran these commands from the repository root. The test profile uses optimized code without release LTO. The commands show successive experimental states. I have omitted local logging and host-specific wrappers. Only the final checks apply to the final tree.

```bash
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5
cargo metadata --offline --format-version 1 --filter-platform aarch64-apple-darwin
```

### Experimental catalogue

I changed the array length in `V/whir/params.rs::PARAMETER_SETS` from 10 to 11 and appended `&parameter_set(11, "r1-s2-probe", 1, 2, SetRole::Trace),`. I chose the rate and shrink of set 5 to isolate the effect of the ID. I left all checked-in tables in place. `ORIGINAL` denotes a separate file for the unmodified source. `MANIFEST` and `TABLES` denote separate outputs for the generated JSON and Rust tables.

```bash
v=crates/binary-jolt-verifier/src
cp "$v/whir/params.rs" "$ORIGINAL"
sed -i '' -e 's/ParameterSetRecord; 10/ParameterSetRecord; 11/' -e '/parameter_set(10,/a\
    \&parameter_set(11, "r1-s2-probe", 1, 2, SetRole::Trace),
' "$v/whir/params.rs"
git diff -- "$v/whir/params.rs"
cargo nextest run --locked --cargo-quiet -p binary-jolt-lean-gen --test current
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner --no-fail-fast
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils --lib --no-fail-fast -E 'test(only_trace_sets_are_configurable) | test(admitted_commitment_set_rejects_a_recognized_alternate_before_its_schedule) | test(every_trace_and_auxiliary_row_matches_the_manifest) | test(committed_selection_anchors) | test(identity_kats_cover_all_profiles_modes_parameter_sets_and_static_sessions) | test(native_static_key_is_root_only_and_binds_the_new_domains) | test(canonical_catalogue) | test(release_refuses_transparent_descriptors) | test(every_encoded_field_binds_the_digest) | test(certificate_checks_the_whole_domain) | test(registered_kinds_keep_their_numbers) | test(unknown_kinds_are_rejected_before_the_body)'
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils --lib --no-fail-fast -E 'test(transcript::tests::) | test(whir::params::tests::)'
cargo run --profile test --locked -p binary-jolt-planner --bin gen_whir_schedules -- --workers 5 --generate --manifest "$MANIFEST" --write-johnson --whir "$TABLES"
cargo run --profile test --locked -p binary-jolt-planner --bin gen_whir_schedules -- --workers 5 --check
cargo run --profile test --locked -p binary-jolt-lean-gen
cargo run --profile test --locked -p binary-jolt-planner --features test-utils --bin gen_verifier_data -- --check --stage manifests
cp "$ORIGINAL" "$v/whir/params.rs"
cargo run --profile test --locked -p binary-jolt-planner --features test-utils --bin gen_verifier_data -- --check --stage manifests
```

I compared the generated manifest with `scripts/binary_jolt_johnson_schedules.json` as JSON after filtering ID 11 from `traces`. For the Rust comparison, the script groups the generated arrays by ID and compares each old record in order. The committed index runs over trace exponents 1–32 and static row exponents 2–29 for each old trace set, as defined in `G/rust_table/committed.rs::johnson_committed_text`. I compared the unkeyed generated files in full.

### Downstream crate

I used the library and integration test as separate Rust crates. The temporary negative test attempted the foreign implementation, imported the private items in the table, implemented `Role`, and called `VerifyRequest::new`. I removed it from the test tree before compiling the adapter. The first run with the adapter preceded the test-only admission change. The initial strict lint run flagged complex return types. The final strict run passed. I introduced aliases for the commitment results, used the PCS state types directly, and moved the checked verifier call into the verifier-only library.

```bash
cargo check --locked -q -p binary-jolt-zk-probe --test boundary
# I moved the boundary test out of the test tree here.
cargo check --locked -q -p binary-jolt-zk-probe --lib --no-default-features
cargo tree --locked -p binary-jolt-zk-probe -e normal,build --no-default-features --prefix none --format '{p}|{f}'
cargo check --locked -q -p binary-jolt-zk-probe --all-targets
cargo nextest run --locked --cargo-quiet -p binary-jolt-zk-probe --test driver
cargo nextest run --locked --cargo-quiet -p binary-jolt-zk-probe --test driver
cargo clippy --locked -q -p binary-jolt-zk-probe --all-targets -- -D warnings
cargo clippy --locked -q -p binary-jolt-zk-probe --all-targets -- -D warnings
```

I ran the following final checks. All 21 unchanged golden tests passed, as did the probe test and all-targets check.

```bash
export NEXTEST_TEST_THREADS=1
cargo check --locked -q -p binary-jolt-zk-probe --all-targets || exit $?
cargo nextest run --locked --cargo-quiet -p binary-jolt-zk-probe --test driver || exit $?
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden
```

### Guest and restored catalogue

`crates/binary-jolt-recursion/src/guest/builder.rs::CensusGuestBuilder::build_node` invokes `crates/binary-jolt-keccak/rv-census/build-guest.sh` through its build runner. The isolated `crates/binary-jolt-keccak/rv-census/guest/Cargo.toml` enables Keccak precompilation and XGF128 for `node` with default features off. The script builds the standard library and the node binary for the custom target. I applied its target and compiler settings to the probe library in the main workspace. I ran the guest check before and after moving the verification call into the library.

```bash
export RUSTUP_TOOLCHAIN=1.99.1 RUSTC_BOOTSTRAP=1 CARGO_INCREMENTAL=0 CARGO_TARGET_RV64IM_CENSUS_LINKER=rust-lld
export RUSTFLAGS='--cfg getrandom_backend="custom" -C target-feature=-a,-c,-zca,-zaamo,-zalrsc -Zfmt-debug=none -Zlocation-detail=none -Zshare-generics=yes -Clink-arg=--icf=safe'
cargo -Zjson-target-spec -Zbuild-std=std,panic_abort check --locked --release -p binary-jolt-zk-probe --lib --no-default-features --features binary-jolt-verifier/xgf128,binary-jolt-verifier/keccak-precompile --target crates/binary-jolt-keccak/rv-census/guest/rv64im-census.json
```

I repeated the following checks after restoring the catalogue.

```bash
cargo check --locked -q -p binary-jolt-zk-probe --lib --no-default-features
cargo tree --locked -p binary-jolt-zk-probe -e normal,build --no-default-features --prefix none --format '{p}|{f}'
# I repeated the guest check at this point.
cargo nextest run --locked --cargo-quiet -p binary-jolt-lean-gen --test current
cargo nextest run --locked --cargo-quiet -p binary-jolt-planner --no-fail-fast
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils --lib --no-fail-fast -E 'test(transcript::tests::) | test(whir::params::tests::) | test(admitted_commitment_set_rejects_a_recognized_alternate_before_its_schedule) | test(every_trace_and_auxiliary_row_matches_the_manifest) | test(committed_selection_anchors) | test(every_committed_record_decodes) | test(native_static_key_is_root_only_and_binds_the_new_domains) | test(canonical_catalogue) | test(release_refuses_transparent_descriptors) | test(every_encoded_field_binds_the_digest) | test(certificate_checks_the_whole_domain) | test(registered_kinds_keep_their_numbers) | test(unknown_kinds_are_rejected_before_the_body) | test(canonical_decoder_rejects_malleable_and_unbounded_encodings)'
```

I also ran the following commands. The Git, line count and formatting checks printed to the terminal. I compared the SHA-256 values from the inventory to the files on disk, then substituted the original descriptor source and the experimental generator outputs in memory. With the original source and experimental tables, only the schedule JSON and the trace and committed Rust table hashes changed.

```bash
cargo run --profile test --locked -p binary-jolt-planner --bin gen_whir_schedules -- --workers 5 --check
cargo run --profile test --locked -p binary-jolt-planner --features test-utils --bin gen_verifier_data -- --check --stage catalogue
git grep -nE 'BitsCommitmentProver' HEAD -- 'crates/**/*.rs' | wc -l
git grep -nE 'BitsCommitmentProver' HEAD -- 'crates/**/*.rs' | cut -d: -f2 | sort -u | wc -l
git diff --numstat
wc -l crates/binary-jolt-prover/src/commitment/driver.rs crates/binary-jolt-zk-probe/{Cargo.toml,src/lib.rs,tests/driver.rs}
git diff --exit-code -- BinaryJoltQed scripts crates/binary-jolt-verifier/src/whir crates/binary-jolt-lean-gen crates/binary-jolt-planner
git diff --check
p=crates/binary-jolt-prover/src
rustfmt --edition 2021 --check crates/binary-jolt-zk-probe/{src/lib,tests/driver}.rs $p/commitment/driver.rs
```

## Limits

I tested a clear WHIR delegate on the CPU. I did not implement hiding, a new proof kind, a new opening, pending obligations, advice, chunking or CUDA. I checked the guest library including the concrete verifier call. I did not link a node ELF, inventory its traps or execute it. I did not compile Lean or run the full workspace suite.

The old session preimage result follows from the serializer and the unchanged inputs. I did not dump every preimage. I did not install experimental tables, change the Lean renderer to accept the new ID or try a cheaper candidate. The experimental committed table has 896 additional records, including 180 slice joins, by direct count. Installing it would invalidate the totals in `V/whir/committed_record.rs::every_committed_record_decodes`. That is a prediction from source.

## Changes for the plan and specs

**M2-8.** Keep the driver split and the downstream compile test. In the real prover, parameterize the internal runner and static state by driver `D`. Store `VerifierPreprocessing<D::Scheme>` and `ProgramKey<D::Scheme>` directly. Keep the current clear wrappers. This removes the adapter's second key type and its extra decode. Keep `ProofSource` sealed. For recorded checks, expose a checked stage result that only a finalizer can turn into acceptance. Define separate checked bridge and opening operations when the ZK implementation needs different arithmetic.

**Effort.** I counted 461 added lines in the existing crates, 451 in the probe including its manifest, and 14 in the workspace files. These counts include blank lines. A source search found 590 lines mentioning `BitsCommitmentProver` across 131 files at the base revision, including 155 lines in CUDA. I estimate 1,200–2,000 changed lines (additions plus deletions) for a direct driver migration and its compile tests, allowing roughly one replacement per matching line plus changes to projected types and tests. This estimate excludes new ZK logic, new guest admission and generator work.

**S7 and the first new set.** Keep the old catalogue and its unkeyed static and snapshot choices fixed. Assign globally unique byte-sized IDs and separate session domains. Check the backend, set, kind, mode and role together. Define the new catalogue downstream of the old crates and pass explicit candidate lists to each generator. Keep the admission rules in the existing verifier. Only enable a guest route once it can admit the new row without host test features.

* Pass the selected catalogue through `G/search.rs::{parameter_sets, trace_parameter_sets, jobs}` and `G/join.rs::{trace_sources, select, committed_openings}`. Filtering requested outputs alone leaves the global tail search in place. Even the default set fixes only its source. A lower-cost tail could change a clear choice.
* Give `V/bitz/auxiliary/mod.rs::parameter_set` an explicit ordered list of eligible legacy rates. The current search stops at the first missing ID and selects by rate and shrink across roles.
* Generate new tables separately. Have the old Lean renderer enumerate the legacy catalogue and check global uniqueness separately. Compare every old record, pin the new session IDs and keep the old vectors. Refresh the source inventory in the first approved admission change, even if no generated schedule changes.

RESULT: confirms-plan The driver split works, and a shared catalogue breaks drift checks even when all old selections stay fixed.
