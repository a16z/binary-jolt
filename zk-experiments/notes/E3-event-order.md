# E3 event order at the slot exit and a shared tick

> CPU experiment on the order of transcript events. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `764dfb430ac`, separate from this branch.
> Working note. Not reviewed.

The CPU prover and test verifier agreed on the slot batch and the first shared BitZ/Keccak tick in a mixed WHIR proof. The proof verified with the offsets removed for arithmetic, and the ordinary verifier rejected it. I measured 101 distinct nonzero offsets and 48 matching tape events, with agreement on all 959 F128 and 11 Fq challenge values. The stream recorder alone covered the slot rounds and final folds. The prefix exit needed a change before its separate write and absorb, and the shared tick needed a change before the inner recorder drew its challenge. The golden suite passed all 21 tests in the measured run, and the default proof bytes matched the pinned fixtures.

## Evidence

I measured the event counts and widths in execution order. Width counts F128 elements. I computed the last column by multiplying the measured counts and widths for sends only.

| Event | Action | Events | Width | Offsets |
| --- | --- | ---: | ---: | ---: |
| First joint tick, opening rounds | Send | 4 | 5 | 20 |
| Same tick, remaining rounds | Send | 13 | 3 | 39 |
| Derived native slot input, test path only | Absorb only | 1 | 1 | 0 |
| Slot rounds through the exit draw | Send | 6 | 2 | 12 |
| Native exit, memory, increment | Send | 3 | 1 | 3 |
| Remaining slot rounds | Send | 11 | 2 | 22 |
| Variant, shift, memory, compare, branch folds | Send | 5 | 1 | 5 |
| Same folds as cycle inputs | Skip alias | 5 | 1 | 0 |

The prototype required no change to production behavior. The table lists the smallest changes I found for a future implementation. Paths start at `crates/binary-jolt-prover/src/` (P), `crates/binary-jolt-verifier/src/` (V) or `crates/binary-jolt-transcript/src/` (T).

| Site | Where to transform or recover the fields |
| --- | --- |
| P `recorder.rs::StreamRecorder::absorb_round_with_encoding` | Transform the scheduled vector after omitting the linear term and filling trailing zeros. Both the write and the bind use that vector. V `sumcheck/stream.rs::Channel::reduce_window` removes offsets after the draw and before evaluation. |
| P `stages/hosted.rs::HostedRecorder::absorb_round_with_encoding` | Keep the native evaluation and weighted shares clear. Pass each transformed scalar to both the callback and the direct append. Changing only P `recorder.rs::StreamRecorder::send_exit` misses the append. V `sumcheck/stream.rs::Channel::reduce_prefix` binds the received scalars, subtracts offsets, computes the residual and restarts on the clear native claim. |
| P `recorder.rs::StreamRecorder::finish` | Transform a copy of each sent fold for the write and append. V `bitz/bridge/slots/stream.rs::verify_inputs` checks the clear terminal equation and binds the received folds. V `verifier/lanes.rs::RouterSession::cycle_batch` reuses the clear folds without another send or absorb. |
| P `bitz/exponent/wire.rs::TickRecorder::absorb_round_with_encoding` | Form the joint compressed vector before calling the inner recorder. The test reinserts the linear term into a private copy so the existing recorder omits it again, binds the transformed coefficients, grinds and draws. Its completed proof supplies the same coefficients to P `bitz/exponent/wire.rs::Messages::fields`. V `bitz/exponent/gkr.rs::LayerVerifier::verify_round` binds and draws before V `bitz/exponent/gkr.rs::Tick::verify` removes offsets for the clear evaluation and product check. |
| T `schedule/execute.rs::replay_stream` | The test replays private computed fields, grinds and draws. For native rounds, T `schedule/execute.rs::Exchange::round` checks the wire against the receipt. T `schedule/execute.rs::RoundMessage::check_claim` and T `schedule/execute.rs::Reduction::bind` need clear coefficients. |

## Method

I used the committed mixed guest from P `bitz/exponent/batch/tests.rs::shared_ticks_match_the_cpu_prover` at base `dcd01151f8`. The fixture source sets RV64I with M, Xgf128 and Xkeccak, calls `Sha3_256_64` and requests `log_T = 12`. The measured execution had 2 shared ticks. I offset only the first tick's joint rounds and all field sends in `router.slots`. Nonces stayed structural.

P `bitz/exponent/batch/tests/event_order.rs::offset_event_order` runs the optimized prover and V `verifier/entry.rs::replay_bytes` with fresh tapes. Each side derives its own event ID from stage, member, occurrence, field, encoding, width and action. P `bitz/exponent/batch/tests/event_order.rs::Id::offset` maps the ID and lane to a deterministic field word with the low bit set. It checks for duplicate IDs and offsets, compares clear and wire values, matches sends against proof ranges and transcript absorbs, and compares the final sponge states. The measured F128 logs matched across 5,130 effects, including the exit draw, the consecutive exit absorbs and the next scheduled round.

The integer query runs outside that log. The test hook in V `transcript/session.rs::RecordedTranscript::integer_query_stream` runs the existing integer verifier with the same recording adapter as the prover. I compared the query position, modulus and canonical challenge bytes. The measured integer logs matched across 10 draws containing 11 values.

The first proof verified but the tape assertion failed. I measured 47 prover events and 49 verifier events because I logged RAM Store and Inc as absorb-only claims on the verifier. P `stages/memory/value.rs::prove_stream` marks a derived range, but V `stages/memory/value/mod.rs::MemoryValueBatchOutputClaims::native_values` already filters those aliases via `stages/memory/value/val_evaluation.rs::RamValEvaluation::aliased_output_openings`. For the test I explicitly bound the independently derived slot input on both sides before the batching draws. The default path skips that input. The cycle inputs exercise the existing skip rule.

P `bitz/exponent/batch/tests/event_order.rs::replay_tick` starts from the saved sponge after the integer query and replays the intervening CPU transcript effects. It checks the clear joint reduction against the prover's final claim. For the same tick, the schedule replay matched a measured 1,080 bytes, 17 nonces, 17 challenges and the final sponge state.

### Commands and logs

I ran the following commands from the repository root. I checked the benchmark lock before every Cargo command and ran tests serially. The first run failed. The next run passed after I corrected the derived claim. I measured 3 passes in the final focused run, including the existing clear prefix and shared-tick tests. `crates/binary-jolt-prover/tests/proof_golden/fixtures.rs::golden` checks the default proof digests against the pinned values. The last two Cargo commands produced the final results.

```sh
export CARGO_BUILD_JOBS=5 NEXTEST_TEST_THREADS=1
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --lib --no-capture offset_event_order
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --lib --success-output immediate offset_event_order
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --lib --success-output immediate offset_event_order shared_ticks_match_the_cpu_prover stream_interleaves_prefix_exit_and_rounds
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden
```

I also ran these checks on the uncommitted worktree. Formatting, whitespace, style and layout passed.

```sh
set -e
{
rustfmt --edition 2021 --config skip_children=true --check $(git ls-files -m -o --exclude-standard -- '*.rs')
git diff --check
python3 -B scripts/check_style_invariants.py --base dcd01151f8
python3 -B scripts/check_file_sizes.py --layout --all
}
```

## Limits

I did not run a device or replay a device receipt. The test uses `Op::Absorb` with `FieldSource::Computed` to replay the wire and checks the clear reduction separately. It does not run `Op::AbsorbRound` on offset fields. I did not test other configurations with offsets, the standalone component writer, real pads, hiding, padding of integer messages or performance. The test verifier knows the offsets.

## Changes for the plan

Keep M2-2. Specify the order after alias filtering and name the verifier-visible value for every derived absorb. Require a single transformed vector for the wire and the transcript, including scheduled zeros, and a separate clear vector for arithmetic. At the device boundary, require both the checked wire and a clear reduction at the same draw before accepting a receipt.

RESULT: confirms-plan Both CPU sites agree when the prover offsets scheduled fields before binding and keeps clear arithmetic.
