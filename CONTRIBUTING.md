# Contributing to Binary Jolt

Binary Jolt welcomes bug reports, fixes, tests, documentation and protocol proposals. Report
security issues privately as [SECURITY.md](SECURITY.md) describes, not in a public issue.

- **Bug fixes, small improvements and documentation:** open a pull request directly.
- **Major features and architectural changes:** start with a spec. Changes to the proof format,
  the transcript or the parameter rows that the verifier admits are examples. As a rule of thumb,
  write a spec first if the implementation will be hard to review, such as more than 500 lines of
  non-trivial changes. The spec is small and reviewable, and the implementation follows from it.

## Spec workflow

A spec proposes a change before it is implemented. One pull request carries a feature from spec
to implementation.

1. **Write the spec.** Copy [`specs/TEMPLATE.md`](specs/TEMPLATE.md) to
   `specs/<feature-name>.md`, fill in each section, and add a row for it to
   [`specs/INDEX.md`](specs/INDEX.md) with status `proposed`. The `/new-spec <feature-name>`
   agent skill in `.claude/skills/` interviews you section by section and writes the file.
2. **Open a pull request** with the spec and its index row. Maintainers review the spec first.
3. **Implement the approved spec** in the same pull request. The `/implement-spec` agent skill
   plans and implements an approved spec, then runs its tests.
4. **Fold the spec into the book.** Once the feature lands, add the design and its rationale to
   the chapter of the [Binary Jolt book](docs/book/src/SUMMARY.md) that covers that part of the
   system, and delete the spec and its `specs/INDEX.md` row. The book stays at the design level:
   what the system does and why, with the math, but no file paths, internal constants or byte
   layouts. The code and its documentation define the implementation.

A spec has a metadata table and the sections of the template: Summary, Intent (goal, invariants
and non-goals), Evaluation (acceptance criteria, testing strategy and performance), Design
(architecture and alternatives considered), Documentation, Execution and References. Focus on
intent and evaluation: an implementer should be able to derive most of the execution from what
the feature must do and how it will be checked.

`specs/INDEX.md` defines the status values (`proposed`, `current`, `superseded-by: <path>` and
`retired`) and the grammar of the `Supersedes` and `Superseded by` rows.
`python3 -B scripts/check_specs_index.py` checks both.

## Adding a precompile family

A precompile, or an instruction that needs its own records, is a family with its own record types.
Kind-8 (zero-knowledge) proofs must cover every family, so the family's spec decides its
zero-knowledge mode from the start: it answers each item below, cites the governing section, and
says which items do not apply and why.

A *class* is the set of records that share one reservation key, a `RecordType`. A kind-8 proof
reveals each class's capacity and hides its live count. A *dead rank* is an unused position inside a
class's reservation, from the live count up to the capacity; positions past the capacity are public
padding with their clear values. Main implements most items in code written for each family. The
proposed [`specs/zk-integration.md`](specs/zk-integration.md) would move shared code into the crates
that own each step without changing bytes, and would keep the family-specific code. Rust paths are
relative to `crates/`, and section links without a spec name point into
[`specs/zk-hidden-shape.md`](specs/zk-hidden-shape.md).

1. **Classify the family's values.** Mark each value that the family adds to the proof or its
   inputs as public or hidden in the [Leak table](specs/zk-hidden-shape.md#leak-table).
2. **Choose the class key**: one instruction (M, Xgf128, Zbc), one modulus and operation (Xbigint)
   or one partition (Keccak) ([Activity and coverage](specs/zk-hidden-shape.md#activity-and-coverage)).
   Add the variants and their IDs to `binary-jolt-arith/src/family/capacity/entries.rs::RecordType`;
   hosted classes (item 4) take host ranks in increasing ID. The compiler lists the exhaustive
   matches to extend, among them `Front::new` and `integer_class` in
   `binary-jolt-zk-verifier/src/entry.rs`.
3. **Choose the add-on and the record domains.** Select or add an
   `binary-jolt-arith/src/configuration.rs::Addon` bit and a row in
   `binary-jolt-arith/src/family/catalogue.rs::FAMILIES`, which enables the record types through
   `Configuration::families` and `RecordType::enabled_in` and has no zero-knowledge field. Both
   straddle families share the Zicclsm bit. Set the clear limits in `versions.rs::ADDONS`,
   `versions.rs::Component::record_domain` and `domain.rs::RegistrationDescriptor::record_limits` of
   `binary-jolt-verifier/src/admission/descriptor/`. The kind-8 header then reads the present,
   enabled reservations with no family code
   ([Admission and header](specs/zk-hidden-shape.md#admission-and-header)).
4. **Choose the activity source** ([Activity and coverage](specs/zk-hidden-shape.md#activity-and-coverage),
   records row of [Shape columns and check order](specs/zk-hidden-shape.md#shape-columns-and-check-order)).
   - The records host checks Keccak, crossing and Xbigint classes, the types that
     `binary-jolt-verifier/src/stages/memory/records.rs::hosted` selects. `Front::new` refuses a
     front whose hosted capacities sum above
     `binary-jolt-verifier/src/whir/lanes.rs::classes_allowance` with `EntryError::Classes`. A family
     that must support larger reservations needs another activity source or a revised allowance.
   - [Public weights and hidden products](specs/zk-hidden-shape.md#public-weights-and-hidden-products)
     plans a range of its own for M, whose capacity can reach `T`. Main does not build it.
   - Zbc and Xgf128 have no activity: their family stages run over full capacity tiles.
5. **Install the prover refusal with the class.** In the change that enables the class in kind 8,
   make `binary-jolt-zk-prover/src/body.rs::prove_changed` refuse a partly filled class with
   `BodyError::DeadRecords`. Its `filled` predicate selects M, Xgf128 and Zbc by family and Bigint
   classes by the neutral record's endpoint words, and it does not refuse an omitted class. Remove
   the class once the items below that apply are built and a test proves a partly filled class.
6. **Choose the arithmetic route**, BitZ or binary family stages, independently of item 4: Xbigint
   uses the records host and BitZ, and M uses BitZ alone. A BitZ class needs a slot in
   `integer_class`, a BitZ schedule and a prover binding in
   `binary-jolt-prover/src/prover/entry.rs::prove_with_front`, which binds Xbigint records apart from
   M. Positive integer reservations require the `test-utils` feature of `binary-jolt-zk-verifier`,
   without which `with_bitz` selects no schedule, and only experimental admission routes kind 8
   (`binary-jolt-verifier/src/admission/descriptor/policy.rs::DescriptorPolicy::admit_row`,
   [`specs/zk-bitz.md`, Planner and admission](specs/zk-bitz.md#planner-and-admission)).
7. **Make every verifier consumer read the reservations.** On reserved declarations,
   `binary-jolt-verifier/src/statement/records.rs::CheckedInputs::records` fails with `ProofShape`
   even when every class is full. A consumer that handles both forms uses the crate-private
   `CheckedInputs::entries`, as `binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`
   and `binary-jolt-verifier/src/verifier/memory/stream.rs::verify` do. A consumer that needs only
   capacities uses `CheckedInputs::declared_capacities`, as
   `binary-jolt-verifier/src/bitz/bridge/slots.rs::SlotsShape::new` does. Both derive placement,
   membership, weights and stage presence from the capacities. The clear path keeps the live counts
   ([Public weights and hidden products](specs/zk-hidden-shape.md#public-weights-and-hidden-products)).
   A family tiled by `binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles`
   joins its family list, which excludes Bigint and Keccak.
8. **Decode each hosted record's pointer and flags.** A hosted family adds its pointer cells to
   `binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::pointer_cells` and maps its
   cycles to classes in `binary-jolt-prover/src/prover/batches/records.rs::classes`. Only Keccak has
   operation flags: its classes take the first host ranks and two flag bits, in `flags`,
   `keccak_ranks` and `check` of `binary-jolt-verifier/src/stages/memory/records.rs` and
   `binary-jolt-prover/src/prover/batches/records.rs::prove`. A second flagged family chooses its
   rank range, lane order and matching prover and verifier equations, including when it shares the
   host with Keccak ([Activity and coverage](specs/zk-hidden-shape.md#activity-and-coverage)).
9. **List the checks that read each dead rank, and choose how each handles it**
   ([Neutral records](specs/zk-hidden-shape.md#neutral-records),
   [Public weights and hidden products](specs/zk-hidden-shape.md#public-weights-and-hidden-products)).
   A check can run on the neutral data itself: the Keccak permutation runs on the zero input, and
   `binary-jolt-verifier/src/stages/link/keccak/ram.rs::RamGatherPoint::output` removes the inactive
   output with the flags and `KeccakRecord::DEAD_OUTPUT`. State how each virtual value is formed at
   a dead rank. A check can instead keep activity as a selector inside its sum-check, as the
   crossing checks do (`binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::straddle`),
   or gather pointers over the capacity and add the activity correction `eq(r,0) w(u)(1 − a(u))` to
   remove the dead pointers' count at cycle zero. Xbigint does the latter in
   `binary-jolt-prover/src/bitz/bridge/bigint_record.rs::rounds` and in `PointerCertificate::activate`
   and `bigint_terminal` of `binary-jolt-verifier/src/bitz/bridge/bigint_record/terminal.rs`.
   `TileTable::hosted_class` builds the capacity tiles and
   `binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members` opens the
   activity read, but neither applies the correction.
10. **Link live ranks to calls.** State how each live rank's pointer reaches a decoded call with its
    operands, results and port bases, and where the call enters coverage: the call sum of
    `binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs::check_port_advice_coverage`,
    or a separate check such as the crossing selector's
    ([Activity and coverage](specs/zk-hidden-shape.md#activity-and-coverage)).
11. **Choose the neutral record**: the value of each stored field at a dead rank, in the family's row
    of [Neutral records](specs/zk-hidden-shape.md#neutral-records), as `MOpcode::dummy` and
    `BigintClass::dummy` in `binary-jolt-arith/src/integer/` define. Every prover writer of the
    family's witness and advice fills dead ranks with it, as
    `binary-jolt-prover/src/bitz/piop/witness.rs::BigintRows::reserved` and
    `binary-jolt-prover/src/prover/bigint.rs::collect_advice_jobs` do.
12. **Replace each live-count target with a hidden mass.** The prover sends one padded mass per
    reserved class after the membership points, for full, partly filled and empty reservations
    alike, and the verifier obliges it to the class's activity runs at the joint opening. Xbigint
    does this in `binary-jolt-prover/src/bitz/bridge/bigint.rs::Run::register_classes`,
    `binary-jolt-verifier/src/bitz/bridge/bigint.rs::RegisteredBigint::with_masses` (the Advice and
    Imm gathers) and `binary-jolt-verifier/src/stages/memory/records.rs::receive_masses`. For a BitZ
    class whose neutral record reaches the endpoints with nonzero words, the spec proposes one padded
    send per record-point tensor. Main does not build it, so partly filled InvMod classes stay
    refused, and the prover refuses partly filled M classes because M has no committed activity (item 4; "Classes with
    dead ranks" in [Public weights and hidden products](specs/zk-hidden-shape.md#public-weights-and-hidden-products)).
13. **Frame and price the hidden sends.** Specify each send in the spec of the stage that sends it,
    as [`specs/zk-bitz.md`](specs/zk-bitz.md) does for Bigint, and its event in
    [`specs/zk-formats.md`](specs/zk-formats.md#events-randomness-and-grinding). Make the prover's
    sends and the verifier's receives agree in event order, group widths and opening claims; for
    Bigint, `binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Group::bigint` sets the
    hidden claim count. Add only the bytes above the clear bound: in
    `binary-jolt-verifier/src/stages/memory/records.rs`, `wire_allowance` prices the records host and
    `bigint_allowance` the Bigint extras, and
    `binary-jolt-verifier/src/stages/memory/bytecode/lookup.rs::wire_allowance` adds both.
14. **Price the family in the level-0 carry.** Add a term for its pads to
    `binary-jolt-verifier/src/whir/lanes.rs::private_trace_carry`; otherwise a front that overruns the
    carry fails with a typed `Carry` error. A term that depends on the configuration needs a schedule
    key in `binary-jolt-planner/src/search.rs::jobs` and in
    `binary-jolt-verifier/src/admission/descriptor/component_map.rs::schedule` and its selection, as
    PR 264 added for Keccak. Check the sheet count against `lanes.rs::private_trace_sheets`
    separately ([`specs/zk-whir.md`, Sizing and schedule selection](specs/zk-whir.md#sizing-and-schedule-selection)).
    If the proposed [`specs/zk-front-carry.md`](specs/zk-front-carry.md) lands, the verifier computes
    the carry from the declared front, the hand terms and keys go, and a hosted family only joins the
    sum that sizes the Classes range.
15. **Regenerate the schedules, then the artifacts.** If item 14 changes the pricing or a key, run
    `cargo run --locked --release -p binary-jolt-planner --bin gen_whir_schedules -- --zk --generate`,
    which writes `crates/binary-jolt-planner/data/zk-johnson-schedules.json` and `.md`. Then
    `python3 scripts/binary_jolt_regen.py --write cpu` regenerates the zero-knowledge schedule
    records and verifier tables, and `--write guests` regenerates the maintained and profiling trap
    baselines when verifier code in the recursion guest changes. Both refresh the SHA-256 pins in
    `scripts/binary-jolt-epoch-artifacts.json`.
16. **Choose the tests for the chosen path** ([Testing Strategy](specs/zk-hidden-shape.md#testing-strategy)).
    Every family needs a kind-8 proof with a full class. While item 5 refuses its partial fills, it
    needs every smaller fill, including zero, refused with `DeadRecords`;
    `binary-jolt-zk-tests/tests/differential.rs::kind_8_mul_runs_the_bitz_front_with_pads` checks three
    live calls at capacity four.
    Once partial fills work, it needs a partly filled and an empty reservation to prove, and equal
    pre-opening widths at one capacity and different fills, as `kind_8_proves_xbigint_calls` in the
    same file checks for MulMod. A hosted family
    also needs tampered activity or flags refused by the host and a front one record above the
    allowance refused. A family with a hidden send needs a forged send refused at the joint opening,
    as in `binary-jolt-zk-tests/tests/rejection.rs::kind_8_forged_membership_mass_fails_at_the_joint_opening`.

## Repository layout

| Path | Contents |
| --- | --- |
| `crates/` | The `binary-jolt-*` Rust crates. The book's [Crate map and data flow](docs/book/src/implementation/crates.md) says what each crate does and how they fit together. |
| `crates/binary-jolt-verifier` | The verifier, its trust boundary, the proof format and parameter admission |
| `crates/binary-jolt-prover` | The staged prover, its CPU kernels and continuations |
| `crates/binary-jolt-cuda` | The CUDA prover |
| `crates/binary-jolt-bench-prod` | The end-to-end benchmark harness |
| `BinaryJoltQed/` | The Lean 4 development |
| `third-party/sail-riscv-lean/` | The Lean translation of the Sail RISC-V model |
| `docs/book/` | The Binary Jolt book |
| `scripts/` | CI, consistency checks, and parameter and soundness calculations |

Example guests are under `crates/binary-jolt-prover/benches/guests/` (including ECDSA recovery,
post-quantum signature aggregation and continuation workloads) and
`crates/binary-jolt-trace/tests/fixtures/`.
[`prove_block.rs`](crates/binary-jolt-recursion/examples/prove_block.rs) proves an Ethereum block
with the [jeth](https://github.com/a16z/jeth) guest, which `scripts/build-jeth-guest.sh` builds.
[`prove_program.rs`](crates/binary-jolt-recursion/examples/prove_program.rs) proves any guest ELF
in continuation chunks and aggregates the chunk proofs by recursion into one root proof. The
execution must take 2 to 256 chunks, and the memory layout must include an untrusted advice region.

## Development setup

- **Rust.** Install [rustup](https://rustup.rs/). The first Cargo command installs the toolchain
  pinned in [`rust-toolchain.toml`](rust-toolchain.toml). On x86-64, set
  `RUSTFLAGS="-D warnings -C target-feature=+avx2,+pclmulqdq"`, as CI does. For faster
  incremental builds, use the `build-fast` profile: `cargo build --locked --profile build-fast`.
- **Python 3.11 or newer** for the checks under `scripts/`.
- **Tools:** [cargo-nextest](https://nexte.st/), [just](https://github.com/casey/just),
  [taplo](https://taplo.tamasfe.dev/), [typos](https://github.com/crate-ci/typos),
  [cargo-machete](https://github.com/bnjbvr/cargo-machete),
  [cargo-audit](https://github.com/rustsec/rustsec/tree/main/cargo-audit) and, for the book,
  [mdBook](https://rust-lang.github.io/mdBook/) 0.4.
- **Lean 4**, through [elan](https://github.com/leanprover/elan), if you change
  `BinaryJoltQed/`. Build it with `cd BinaryJoltQed && lake exe cache get && lake build`.
- **Pre-push hook.** `git config core.hooksPath scripts/hooks` installs a hook that runs
  `cargo fmt --all --check`, `taplo fmt --check`, `typos` and the style invariants before each
  push.

## Reproduce the CPU fixtures

From the repository root, use Python 3.11 or newer with `lzma`, `rsync`, Cargo and
`cargo-nextest`. Start with the [development setup](#development-setup) above.

```sh
python3 -B scripts/binary_jolt_regen.py --check cpu
```

The check regenerates all 21 CPU artifacts in scratch space and compares their SHA-256
digests with the [epoch manifest](scripts/binary-jolt-epoch-artifacts.json). A successful
run prints `cpu: reproduced 21 artifacts`. To update fixtures intentionally, run
`python3 -B scripts/binary_jolt_regen.py --write cpu`, inspect `git diff` for output and
manifest changes, then rerun the check. The CPU artifacts exclude the certified continuation
profiles, so after a catalogue change regenerate them with the planner's `--continuation-write`
command ([Regenerating and checking](crates/binary-jolt-planner/README.md#regenerating-and-checking)).
The planner test `continuation_ledger_is_current` fails while the profiles are stale.

The [bundled inputs](scripts/fixtures/shape-inputs/) contain the plan for Ethereum block
26437503 and the compressed RISC-V guest from
[Jeth](https://github.com/a16z/jeth/tree/a316c311e13080f49a4a379cd9cd19e69d19b93f).
The generator verifies both inputs against the manifest and uses them to derive
`block-key.bin`. The [Jeth build](scripts/build-jeth-guest.sh) depends on the absolute
checkout path, so the fixture preserves the exact ELF pinned in the
[block lock](scripts/jeth-guest/block.lock.json).

To use your own copy, pass `--inputs-dir DIR` or set `REGEN_INPUTS=DIR`. The directory
must contain `shape-inputs/block-26437503-plan.json` and the uncompressed
`shape-inputs/jeth-guest-c040eb49.elf`. A local `shape-inputs/` at the repository root
also takes precedence over the bundled files. If validation fails, check your overrides
before changing any pins.

## Checks before a pull request

`just` lists the recipes for the commands below.

```sh
# Formatting, spelling and unused dependencies
cargo fmt --all --check
taplo fmt --check
typos .
cargo machete && cargo machete --with-metadata

# Clippy on the feature sets that CI checks, with warnings denied
just clippy

# Tests: always use nextest, and select the crates your change touches
cargo nextest run --locked -p binary-jolt-verifier --features test-utils --cargo-quiet
cargo nextest run --locked -p binary-jolt-prover --features test-utils --cargo-quiet
cargo nextest run --locked -p binary-jolt-transcript --cargo-quiet

# Dependency advisories
cargo audit --deny unsound --deny yanked
```

`scripts/ci/quick-lints.sh` runs the fast checks of CI in one command, including the style
invariants, the file layout, formatting, unused dependencies, the spec index, the grinding
ledger, the freshness of the generated Lean tables, the documentation citations and the book. Point it at the commit
your branch starts from:

```sh
QUICK_LINTS_BASE=$(git merge-base HEAD origin/HEAD) bash scripts/ci/quick-lints.sh
```

If you change the book, also build it: `mdbook build docs/book`. If you change a Lean file or a
table that the Lean development reads, build `BinaryJoltQed/`. CI also runs the proof-test
suites (verifier, wire format, tamper and mock CUDA) and the CUDA builds.

## Code style

- Format with `cargo fmt` and keep Clippy free of warnings.
- Name math dimensions as in the paper, such as `log_T` and `ram_K`. Crates allow
  `non_snake_case` for them.
- Import types, traits, enums and constants, and refer to them by their short names.
  `scripts/check_style_invariants.py` enforces this rule on new lines, together with the other
  machine-checked style rules that its docstring lists.
- Give each protocol formula, sizing law, schedule and state transition one owner. Encode
  correlated state with typed structs, enums and `Option`, never with sentinel values.
- Enforce invariants at public boundaries in release builds with typed errors, not with
  `debug_assert!`.
- Keep comments for invariants, `SAFETY:` notes, constraints imposed from outside, and the reasons
  for not taking an obvious alternative. Delete comments that narrate the code or record its
  history.
- Benchmark changes to hot paths before and after. [Benchmarks](docs/book/src/guide/benchmarks.md)
  describes paired runs.

### Lints

The workspace (`Cargo.toml`, `[workspace.lints]`) enables `clippy::pedantic` as warnings, warns
on `unused_results`, and denies `dbg_macro`, `todo`, `unimplemented`, `print_stdout`,
`print_stderr`, `undocumented_unsafe_blocks`, `allow_attributes`, `panic`, `unwrap_used` and
`expect_used`. Every `binary-jolt-*` crate inherits these lints except `binary-jolt-keccak-gkr`,
which keeps its own table. Because `allow_attributes` is denied, suppress a lint with
`#[expect(clippy::<lint>, reason = "...")]` at the narrowest scope.

The verifier crate and four crates that it depends on (`binary-jolt-verifier`,
`binary-jolt-arith`, `binary-jolt-integer`, `binary-jolt-transcript` and `binary-jolt-xbigint`)
add a stricter set at the crate root:

- `unsafe_code` is forbidden. The verifier forbids it outside tests and denies it in tests, and
  `binary-jolt-transcript` denies it.
- These Clippy lints are denied: `indexing_slicing`, `get_unwrap`, `string_slice`,
  `fallible_impl_from`, `mem_forget`, `exit`, `panic_in_result_fn`, `let_underscore_must_use`,
  `host_endian_bytes` and `wildcard_enum_match_arm`.
- These Clippy lints warn: `match_same_arms`, `fn_params_excessive_bools`,
  `struct_excessive_bools` and `unnecessary_wraps`.

In these crates, an `#[expect(...)]` needs a reason that a reviewer can check at that site, such
as a lossless cast, an index that the surrounding code bounds, or a wildcard match that fails
closed.

### Tests

Add a test only if it guards a property that a maintainer wants checked regardless of how the
code is written. Start each new test with a `// keep: (<tag>) <reason>` comment, where the tag
names the reason for the test:

| Tag | Reason |
| --- | --- |
| `(a)` | A public contract: prover and verifier entry points and their documented behaviour |
| `(b)` | A regression test for a fixed bug |
| `(c)` | An invariant or algebraic property checked against independent ground truth |
| `(d)` | Wire, format or transcript compatibility: fixtures, frozen digests and golden files |
| `(e)` | A soundness check: a tampered proof, malformed input or mode mismatch that the verifier must reject |

Keep added test lines below added production lines, unless the pull request only adds soundness
tests.

## Pull requests

Pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/), and CI
checks them (`.github/workflows/pr-title.yml`):

```text
<type>[optional scope][optional !]: <description>
```

The allowed types are `feat`, `fix`, `chore`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`,
`style`, `revert` and `spec`. Pull requests are squash-merged, so CI checks only the title, not
the individual commit messages.

Describe what the change does and why, list the checks you ran, and call out any change to proof
or key bytes.

## Licence

Unless you explicitly state otherwise, any contribution that you intentionally submit for
inclusion in Binary Jolt, as defined in the Apache License, Version 2.0, is dual licensed under
the [MIT License](LICENSE-MIT) and the [Apache License, Version 2.0](LICENSE-APACHE), without any
additional terms or conditions.
