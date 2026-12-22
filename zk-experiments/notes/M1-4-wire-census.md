# M1-4. Stage messages on three Binary Jolt routes

> Measurements of stage messages and projections for larger traces. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `47f9fda1c92`, separate from this branch.
> Working note. Not reviewed.

The full route sent **3,317 GF(2^128) elements at `log_T = 4` and 3,250 at `log_T = 12`**, both above the earlier estimate of 2,700 to 3,200. All six measured proofs verified, and the census accounted for every byte. At the measured capacities, the source formulas give 3,523 and 3,635 binary pads for the full route at `log_T = 22` and `26`, leaving room in 4,096 cells for the estimated 70-cell residual. Raising each active capacity to one record per 64 cycles gives 4,381 and 4,760 binary pads in the same calculation, which requires the larger of the two proposed regions. Size the region from the admitted record capacities and budget the prime-field pads separately.

## Measured proofs

Columns identify a route and its `log_T`. A is public RV64I without advice. B is the book's committed RV64IM configuration with Keccak, Zbc and Xgf128, without advice. C adds Zicclsm and Xbigint and uses committed advice. Each proof covers one chunk. The measured capacity of every present record type is one.

| Stage sends by codec | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| GF(2^128), 16 bytes | 381 | 579 | 2,577 | 2,634 | 3,317 | 3,250 |
| Prime field, 16 bytes | 0 | 0 | 20 | 20 | 31 | 31 |
| Raw u128 exponent partials, 16 bytes | 0 | 0 | 16 | 16 | 8 | 8 |
| Raw u64 grinding nonces, 8 bytes | 36 | 91 | 332 | 368 | 357 | 388 |
| Opaque stage bytes | 0 | 0 | 0 | 0 | 0 | 0 |
| **Stage bytes** | **6,384** | **9,992** | **44,464** | **45,664** | **56,552** | **55,728** |

| Measured bytes | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| Header and alignment, excluding commitments | 56 | 56 | 88 | 88 | 166 | 166 |
| Trace commitment | 32 | 64 | 32 | 64 | 32 | 64 |
| Advice commitment inside header | 0 | 0 | 0 | 0 | 34 | 34 |
| Stages | 6,384 | 9,992 | 44,464 | 45,664 | 56,552 | 55,728 |
| Main opening | 280 | 119,464 | 5,656 | 125,328 | 10,920 | 125,656 |
| Auxiliary opening | 0 | 0 | 0 | 0 | 0 | 0 |
| Advice opening | 0 | 0 | 0 | 0 | 2,280 | 2,280 |
| **Serialized proof** | **6,752** | **129,576** | **50,240** | **171,144** | **69,984** | **183,928** |
| **Remainder** | **0** | **0** | **0** | **0** | **0** | **0** |

| Measured opening bytes by codec | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| Main GF(2^128) | 128 | 4,752 | 448 | 4,976 | 576 | 5,008 |
| Main u64 nonces | 24 | 120 | 88 | 160 | 104 | 168 |
| Main leaf bytes | 128 | 108,544 | 5,120 | 114,176 | 10,240 | 114,176 |
| Main sibling digests, 32 bytes each | 0 | 6,048 | 0 | 6,016 | 0 | 6,304 |
| Advice GF(2^128) | 0 | 0 | 0 | 0 | 192 | 192 |
| Advice u64 nonces | 0 | 0 | 0 | 0 | 40 | 40 |
| Advice leaf bytes | 0 | 0 | 0 | 0 | 2,048 | 2,048 |

The trace commitment contains a measured 32-byte digest and either zero or two 16-byte field samples. The advice commitment contains two parameter bytes and a 32-byte root. Neither commitment contributes stage pads.

### Measured stage and member counts

Each triple gives **round coefficients / input claims / output claims** in GF(2^128). A dash means zero sends. A joint round counts once, even when several members share it. Hosted exits, record addresses and terminal values count as outputs. The table groups individual sends by their use, including the Keccak product coefficients written under `computed`.

| GF | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| spartan.outer | 21/0/3 | 54/0/3 | 27/0/11 | 54/0/11 | 30/0/11 | 54/0/11 |
| keccak.output_lanes | – | – | 0/25/0 | 0/25/0 | 0/50/0 | 0/50/0 |
| keccak.output_flags | – | – | 0/2/0 | 0/2/0 | 0/4/0 | 0/4/0 |
| Keccak product | – | – | 564/0/0 | 564/0/0 | 564/0/0 | 564/0/0 |
| Keccak solo rounds | – | – | 482/0/0 | 482/0/0 | 392/0/0 | 392/0/0 |
| Keccak first scalar and terminals | – | – | 0/1/101 | 0/1/101 | 0/1/101 | 0/1/101 |
| bitz.keccak.round | – | – | 122/0/0 | 122/0/0 | 252/0/0 | 252/0/0 |
| bitz.children | – | – | 0/0/8 | 0/0/8 | 0/0/16 | 0/0/16 |
| bitz.leaves | – | – | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 |
| bitz.splits | – | – | 0/0/4 | 0/0/4 | 0/0/15 | 0/0/15 |
| keccak.split | – | – | 0/0/6 | 0/0/6 | 0/0/8 | 0/0/8 |
| router.slots | 34/0/5 | 34/0/5 | 34/0/8 | 34/0/8 | 34/0/10 | 34/0/10 |
| router.cycles | 5/0/18 | 60/0/18 | 15/1/49 | 60/1/49 | 20/5/65 | 60/5/65 |
| binary.coverage | – | – | 0/0/2 | 0/0/2 | 0/0/2 | 0/0/2 |
| integer.coverage | – | – | 0/0/1 | 0/0/1 | 0/0/1 | 0/0/1 |
| straddle.value | – | – | – | – | 0/0/7 | 0/0/7 |
| memory.read | 18/0/7 | 51/0/7 | 50/0/11 | 86/0/11 | 54/0/11 | 86/0/11 |
| memory.read.ra | – | – | 0/0/1 | 0/0/1 | 0/0/5 | 0/0/5 |
| memory.read.wa | – | – | 0/0/1 | 0/0/1 | 0/0/4 | 0/0/4 |
| memory.image | – | – | 4/1/256 | 4/1/256 | 6/1/256 | 6/1/256 |
| memory.value | 4/0/4 | 48/0/4 | 12/0/6 | 48/0/6 | 16/0/6 | 48/0/6 |
| memory.value.wa | – | – | 0/0/1 | 0/0/1 | 0/0/4 | 0/0/4 |
| keccak.records | – | – | 0/0/1 | 0/0/1 | 0/0/2 | 0/0/2 |
| memory.bytecode | 2/0/1 | 2/0/1 | 6/0/349 | 6/0/372 | 15/0/655 | 15/0/582 |
| reduce.cycles | 3/0/256 | 36/0/256 | 12/0/256 | 48/0/256 | 24/0/256 | 48/0/256 |
| open.columns | – | – | 18/0/128 | – | 18/0/128 | – |
| advice.evaluation | – | – | – | – | 0/1/0 | 0/1/0 |
| advice.round | – | – | – | – | 10/0/0 | 10/0/0 |
| advice.columns | – | – | – | – | 0/0/256 | 0/0/256 |

The prime-field triples use the same order. The integer tables count **other** sends. A residue occupies a u128 on the wire, but the verifier interprets it modulo the runtime prime. Only the partial sums remain raw u128 values.

| Fq | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| PIOP outer | – | – | 0/0/3 | 0/0/3 | 2/0/6 | 2/0/6 |
| PIOP inner | – | – | 16/0/1 | 16/0/1 | 22/0/1 | 22/0/1 |

| u128 | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| bitz.partial | – | – | 16 | 16 | 8 | 8 |

| u64 | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| memory.bytecode | 1 | 1 | 3 | 3 | 5 | 5 |
| memory.read | 6 | 17 | 14 | 23 | 15 | 23 |
| memory.read.phase | 1 | 1 | 2 | 2 | 2 | 2 |
| memory.value | 1 | 12 | 3 | 12 | 4 | 12 |
| reduce.cycles | 1 | 12 | 3 | 12 | 4 | 12 |
| router.cycles | 1 | 12 | 3 | 12 | 4 | 12 |
| router.slots | 17 | 17 | 17 | 17 | 17 | 17 |
| spartan.f2 | 1 | 1 | 1 | 1 | 1 | 1 |
| spartan.outer | 7 | 18 | 9 | 18 | 10 | 18 |
| binary.membership | – | – | 2 | 2 | 2 | 2 |
| binary.records | – | – | 2 | 2 | 2 | 2 |
| bitz.grind | – | – | 37 | 37 | 73 | 73 |
| Keccak native | – | – | 212 | 212 | 178 | 178 |
| PIOP inner | – | – | 9 | 9 | 12 | 12 |
| integer.pointer | – | – | 1 | 1 | 1 | 1 |
| integer.prime | – | – | 1 | 1 | 1 | 1 |
| keccak.low | – | – | 1 | 1 | 1 | 1 |
| memory.bytecode.ports | – | – | 1 | 1 | 1 | 1 |
| memory.image | – | – | 2 | 2 | 3 | 3 |
| open.columns | – | – | 9 | – | 9 | – |
| advice.round | – | – | – | – | 5 | 5 |
| bigint.records | – | – | – | – | 1 | 1 |
| PIOP outer | – | – | – | – | 2 | 2 |
| keccak.top | – | – | – | – | 1 | 1 |
| straddle.gather | – | – | – | – | 1 | 1 |
| straddle.value | – | – | – | – | 2 | 2 |

### Members of the joint batches

These counts subdivide the measured outputs above. I assigned members in verifier read order using the widths from source. The log retains the host, member, kind, codec, width, count and bytes for each group.

| GF outputs by member | A1 | A12 | B3 | B12 | C4 | C12 |
|---|---:|---:|---:|---:|---:|---:|
| Outer lane / Xgf128 / Zbc | 3/0/0 | 3/0/0 | 3/4/4 | 3/4/4 | 3/4/4 | 3/4/4 |
| Slot terminals / prefix exits | 5/0 | 5/0 | 5/3 | 5/3 | 5/5 | 5/5 |
| Cycle variant / shift / memory / compare / branch | 10/3/2/1/2 | 10/3/2/1/2 | 11/3/2/1/3 | 11/3/2/1/3 | 13/3/3/1/3 | 13/3/3/1/3 |
| Cycle flags / classes | – | – | 4/0 | 4/0 | 6/1 | 6/1 |
| Cycle M / Xgf128 / Zbc / Xbigint gathers | – | – | 6/13/6/0 | 6/13/6/0 | 6/13/6/4 | 6/13/6/4 |
| Cycle straddle gather / link | – | – | – | – | 2/4 | 2/4 |
| Read registers / RAM / final RAM | 4/2/1 | 4/2/1 | 8/2/1 | 8/2/1 | 8/2/1 | 8/2/1 |
| Value registers / RAM | 3/1 | 3/1 | 5/1 | 5/1 | 5/1 | 5/1 |
| Bytecode address / static columns | 1/0 | 1/0 | 1/256 | 1/256 | 1/256 | 1/256 |
| Bytecode Short / Sponge links | – | – | 7/0 | 12/0 | 8/8 | 12/12 |
| Bytecode M / Xgf128 / Zbc / Xbigint | – | – | 3/5/3/0 | 7/11/7/0 | 3/5/3/2 | 7/11/7/4 |
| Bytecode Short / Sponge / bigint ports | – | – | 74/0/0 | 78/0/0 | 122/84/121 | 78/59/79 |
| Bytecode crossing load / store ports | – | – | – | – | 20/22 | 26/30 |

Each slot member sends one terminal. B also sends native, memory and Short exits. C adds Xbigint and Sponge exits. The cycle inputs come from Short in B and Short, Sponge, Xbigint, load and store in C. Each port sends one read address. Each writer also sends a write address in both memory batches. Only the crossing load lacks a write. Each binary family sends one coverage value. The crossing load and store send three and four value terms respectively.

Each Keccak partition sends 25 lanes, two flags and one record address. Each of the two split boundaries sends one input and one checkpoint per partition, with two extra Short flags across the pair. The 12 product polynomials send 47 coefficients each. The 101 terminal values comprise 36 layer values, one middle word and 64 slices. The shared rounds send ten groups of five and 24 groups of three in B, versus 24 groups of five and 44 groups of three in C.

## Pad and byte projections from source

These are calculations from the verifier's dimensions, without generating proofs at the target sizes. The first six rows retain the measured record entries. The last four set every present capacity and every encoded live count to `2^(log_T - 6)` as a sensitivity check. A has no record entries. All other program, RAM and advice dimensions stay fixed.

**G** counts binary pads, **Q** counts separate prime-field pads, **U** counts raw partials and **N** counts nonces. The stage bytes describe today's encoding. The last three columns use the requested estimate of 70 residual cells. Negative space means the region is too small.

| Route | Capacity each | G | Q | U | N | Stage bytes | G + 70 | Free in 4,096 | Free in 8,192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A22 | 0 | 759 | 0 | 0 | 141 | 13,272 | 829 | 3,267 | 7,363 |
| A26 | 0 | 831 | 0 | 0 | 161 | 14,584 | 901 | 3,195 | 7,291 |
| B22 | 1 | 2,861 | 20 | 16 | 418 | 49,696 | 2,931 | 1,165 | 5,261 |
| B26 | 1 | 2,954 | 20 | 16 | 438 | 51,344 | 3,024 | 1,072 | 5,168 |
| C22 | 1 | 3,523 | 31 | 8 | 438 | 60,496 | 3,593 | 503 | 4,599 |
| C26 | 1 | 3,635 | 31 | 8 | 458 | 62,448 | 3,705 | 391 | 4,487 |
| B22 | 65,536 | 3,577 | 84 | 32 | 557 | 63,544 | 3,647 | 449 | 4,545 |
| B26 | 1,048,576 | 3,958 | 100 | 32 | 639 | 70,552 | 4,028 | 68 | 4,164 |
| C22 | 65,536 | 4,381 | 95 | 4 | 594 | 76,432 | 4,451 | -355 | 3,741 |
| C26 | 1,048,576 | 4,760 | 111 | 1 | 677 | 83,368 | 4,830 | -734 | 3,362 |

All listed binary counts with the residual fit 8,192 cells. On the scaled B26 row, 4,096 leaves only 68 cells before any extra intermediate products or alignment. The design at the time called for an integer pad of `b + 128` bits per prime-field send before drawing the prime. No such storage, quotient, or replacement for the raw partials is included in the free space calculation.

## Method

I ran the optimized CPU prover with WhirBits at `dcd01151f8` plus the test-only census. Below, `P`, `V` and `T` denote the source directories of `binary-jolt-prover`, `binary-jolt-verifier` and `binary-jolt-transcript` under `crates/`. The test entry point is `crates/binary-jolt-prover/tests/e2e/wire_census.rs::stage_wire_census`.

### Fixed inputs

The following are fixture choices and dimensions from the source and decoded headers. The small runs use the first power of two that fits each program. I extended each trace to 4,096 cycles with stalls, keeping the program and live work fixed.

- **A, mask 0.** An add-immediate and success take two cycles. The RAM exponent is 5.
- **B, mask 29.** I used the extensions named in the Costs section of `docs/book/src/future/zero-knowledge.md`. Three address setup instructions, MUL, carryless multiply, GF multiply, SHA3-256 on 64 bytes and success take eight cycles. The RAM exponent is 11. The four records are M(MUL), CarrylessMultiply(0), GfMultiply(0) and Keccak(Short).
- **C, mask 63.** I chose a committed, advised execution to include the advice path. The 16-cycle program also loads an eight-byte advice word, exercises crossing loads and stores, runs slot-zero MulMod and uses KeccakFXor. The extra records are StraddleLoad(14), StraddleStore(10), Bigint(0, MulMod) and Keccak(Sponge). The RAM exponent is 11. The advice region has word exponent 5.

The prover made one call per active Keccak partition. Keccak entries omit the live count. Every other entry encodes a live count of one. A and B use fixture rows, C uses the scoped ETH block row, and all use experimental admission. B follows the book's feature list. The similarly named `all-on-benchmark` in `crates/binary-jolt-bench-prod/README.md` uses mask 31, which also enables Zicclsm.

### Counting and reconciliation

I captured physical output ranges with `P/prover/wire_log.rs::capture` and `T/schedule/output.rs::Output`. This includes writes outside `P/recorder.rs::StreamRecorder`. The test verifies the serialized proof, records reads with `V/proof/stream/replay.rs::ProofReads::capture`, replays them with `V/proof/stream/replay.rs::ProofReads::replay` and uses the verifier's section offsets to separate openings. It checks contiguous writes from byte zero to the end, whole codec widths, exhausted member lists and equality between the sum of all classified bytes and the serialized length. It also compares G, Q, U and N independently with the shape calculation.

I split flattened lists using `P/stages/hosted.rs::HostedRecorder::finish_hosted`, `V/verifier/lanes.rs::RouterSession::cycle_batch`, `V/verifier/memory/stream.rs::verify` and `V/stages/link/keccak.rs::SplitTargets::values`. For phase names I used `crates/binary-jolt-keccak/src/schedule.rs::event_schedule_with_ticks`. I counted values sent to the verifier, excluding locally derived claims and challenges. The column reduction called `open.columns` still belongs to the stages. In B3 and C4 it sends 18 coefficients and 128 outputs because placement needs two sheets. Both larger measured runs pack into one sheet and omit those 146 sends. In C the bytecode batch also loses 73 outputs. These changes explain why padding C to a longer trace reduces its stage count.

The following header widths come from `V/proof/execution_header/stream.rs::write_header`, `V/format.rs::RecordBlock::write` and `V/advice/mod.rs::AdviceIdentity::write_header`. The prefix is four magic bytes, a four-byte epoch and a one-byte kind. Execution metadata adds a 32-byte registration digest, two one-byte exponents, a record block and an eight-byte final PC. The block takes `1 + 5 × entries + 4 × encoded counts` bytes. A and B measure 52 and 84 bytes before four alignment bytes each. C puts the prefix in the advice header with a four-byte horizon, 32-byte digest, eight-byte length and 34-byte commitment. Its measured spans are 87 bytes plus one alignment byte, then 107 plus five. This puts the body at byte 200, of which 34 bytes are charged to commitments.

### Growth with trace length and capacity

Let `t = log_T` and let `c` contain each record type, capacity and optional live count. For each target the test rebuilds the layout, port schedule and integer plan with `V/proof/execution_header/stream.rs::CheckedInputs::of_record_header`. The executable formula is `V/proof/wire_census.rs::count`. Its terms follow the verifier's accounting, which groups some of the measured stage outputs into bridges.

```text
G(t,c) = front + keccak_and_ticks + bridge + exponent + endpoints + advice
Q(t,c) = 2 × (log_slots + log_bits) + 3 × equation_slots + 1   if BitZ is present
U(t,c) = terminal_columns                                    if BitZ is present
N(t,c) = front_nonces + native_and_shared_nonces + advice_nonces + BitZ_nonces
stage_bytes(t,c) = 16 × (G + Q + U) + 8 × N
```

Absent terms are zero. The formulas below come from source.

- **Front.** Sum each host's round widths and transmitted claims, including record links, ports, coverage, addresses and any extra column reduction assigned to the front end. The active members determine each round's maximum width. See `V/hosting.rs::Hosting::widths` and `V/proof/resources.rs::frontend_wire_bound`. For these programs the outer, cycle router and memory value rounds contribute `3(t + 6)`, `5t` and `4t` respectively. Pointer lengths, port fields and sheet placement can change at different capacities.
- **Keccak and shared rounds.** Use `V/proof/resources.rs::KeccakWire::native_resources`. With `p` BitZ parent variables and `k` Keccak rounds, a shared tick adds `5p + 3 max(k − p, 0)` coefficients once, per `V/chains.rs::Tick::shared_degrees`.
- **Bridges and exponent.** Divide the field-only byte counts in `V/bitz/bridge/committed/codec.rs::CoverageShape::wire_bound` and `V/bitz/bridge/bigint.rs::BigintBridgeProof::wire_bound` by 16. Add the remaining exponent values from `V/bitz/exponent/proof.rs::WireShape::with_ticks`, then the leaf split count, sparse endpoint widths and 128 field partials if an auxiliary commitment exists. The raw terminal partials in `P/bitz/exponent/batch.rs::forest_head` count separately as U.
- **Advice and nonces.** Advice adds `1 + 256 + 2 × log_words` binary values and `log_words` nonces here, per `V/advice/reduction.rs::wire_bound`. Divide the front and native nonce bytes by eight. Add the solo exponent nonce count, one per PIOP round, one inner draw and one each for positive outer draw loss, prime draw bits and sparse prologue bits. See `V/bitz/piop/wire.rs::PiopProof::wire_bound` for the prime-field dimensions and draws.

With A's fixed RAM and bytecode, this reduces to `G = 363 + 18t`, `N = 31 + 5t` and `Q = U = 0` over the sizes considered. At unit capacities B and C retain their measured Q and U at both targets. From 22 to 26 the formula adds 93 binary sends in B and 112 in C, and 20 nonces in each. Increasing capacities can change the BitZ plan, including the number of raw partials. A line through the two small proofs would miss these changes.

### Commands and evidence

I ran the following commands from the worktree root in separate shells. `OUTPUT_DIR` denotes the census output directory. The first test explicitly selects the manual census and runs the six proofs sequentially. The second runs the unchanged golden target with one test at a time.

```sh
export CARGO_BUILD_JOBS=5 RAYON_NUM_THREADS=5 M14_DIR="$OUTPUT_DIR"
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test e2e --run-ignored only --no-capture stage_wire_census
result=$?
exit "$result"
```

```sh
export CARGO_BUILD_JOBS=5 NEXTEST_TEST_THREADS=1
cargo nextest run --locked --cargo-quiet -p binary-jolt-prover --features test-utils --test proof_golden
result=$?
exit "$result"
```

The census passed. The golden suite passed all 21 tests with zero skipped. The census output groups rows under `RUN` by mask and trace exponent. `ITEM` gives offset, length, label and writer kind. Tab-separated `COUNT` gives section, site, member, kind, codec, bytes per value, value count and bytes. A round member's suffix gives the field count of that write. `SHAPE` gives the source terms at fixed capacities and `SCALED` gives the sensitivity cases. The tables sum the corresponding rows by site and codec.

## Limits

I did not generate target-size proofs, reproduce the book's 335,016-byte workload, or measure ZK overhead. The book figure is a reference baseline for a different workload. Today's stage bytes include the clear values that padding would replace. Adding them again to a complete proof would double count them. The sensitivity cases passed the header geometry checks without witnesses. They do not establish a production record distribution or a worst-case bound.

The small traces are minimal for these programs. I did not search for shorter programs. C exercises every extension family with selected operations, not every opcode, bigint class or possible combination. Member assignments use the read order for these fixtures. The byte and codec checks do not independently prove the semantic name of each equal-width claim. I did not exercise auxiliary openings, continuations, recursive nodes or CUDA.

## Changes for the plan and specs

Replace the full-route estimate of 2,700 to 3,200 with a count per admitted shape. Under D10, apply the cell budget to extra trace-codeword coordinates. S2 should require `G + intermediate pads + residual cells + alignment` to fit before the first challenge. With the estimated residual alone, 4,096 works through 4,026 binary sends. Use 8,192 for the scaled C cases and check intermediate costs before accepting scaled B26. S5 should budget the Q integer pads separately and specify how it replaces U. For the byte cap, compare complete proofs with identical programs, capacities and opening parameters once the ZK encoding exists.

RESULT: changes-plan Size the mask region from admitted capacities. The full route can exceed 4,096 binary pads.
