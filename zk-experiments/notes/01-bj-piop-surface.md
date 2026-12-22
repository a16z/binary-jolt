# Binary Jolt ZK mode: PIOP-side surface

> 2026-12-22. Source survey of the PIOP stages in Binary Jolt `dcd01151f8`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

I read the source without building or running the code. HEAD refers to `dcd01151f8`.

**Path prefixes**

- `V/` = `crates/binary-jolt-verifier/src/`
- `P/` = `crates/binary-jolt-prover/src/`
- `K/` = `crates/binary-jolt-keccak-gkr/src/`
- `J/` = the root of `a16z/jolt` at `853ab6046`
- “Spec” refers to the earlier ZK draft. `book:` = `docs/book/src/`.

**Marks.** [V] = verified in code. [I] = inferred from code I read, or a mathematical argument I did not check beyond this page.

**Terms.** *Cover*: replace P by P + xi(X_j^2 - X_j), so P's evaluation at a sum-check's final point is uniform. *Pad*: add a committed uniform value to a message that is used only affinely. *Offset*: an input claim that contains earlier masks.

## 0. Verdict

The spec's route fits the plain GF(2^128) batches: their terminals are symbolic, their degrees are already data, and one shared verifier driver runs them. It does not fit the whole verifier as written. In order of severity:

| # | Problem | Status | What it needs |
|--|--|--|--|
| B1 | **Hiding live counts is not a linear change.** Live masses multiply sent values in the record and port terminals, and select which committed bits an opening reads. The spec calls each one "a linear claim". Record class and operation are also public, because they follow from the tiles. | [V] sites, [I] consequence | New record relations: committed activity and operation selectors as extra factors, or per-class capacities with inactive records forced to a neutral value |
| B2 | **Some products have too few variables to cover.** The spec needs a distinct variable for each factor. A pointer check multiplies up to 12 digits over log2(capacity) variables. Capacity-1 tables have none. Early exponent-GKR layers multiply 4 children over fewer than 4 variables. | [V] | Minimum capacities, or a small ZK product proof (the spec's MORPS fallback) |
| B3 | **Eq-factored round messages cannot carry ZOOK's mask.** Used by the F_q zero-check, the standalone exponent GKR and the Keccak slot rounds. | [V] format, [I] consequence | Full round polynomials (+1 element per round) or an eq-weighted mask with its own lemma |
| B4 | **`router.slots` is split after 6 rounds.** The prover sends a partial claim and further values mid-batch. One mask per batch does not hide them. | [V] | Pads for the split values, plus a proof for the two halves |
| B5 | **BitZ and Keccak layers share rounds ("ticks").** The spec treats them as two separate GKRs. | [V] | One mask per tick; per-layer masks and covers restated |
| B6 | **BitZ's terminal still discloses integer partial sums** and applies exponentiation, reduction mod q and bit extraction to them. | [V] | The spec's committed quotient, all new code. It also makes B2 worse. |
| B7 | **No prover component takes private randomness.** | [V] | Rule 9 from zero |

**An alternative the spec does not mention.** Upstream Jolt already contains a different masking front end, "Whiteout" (section 7). It pads every sent field element and proves a small residual system of linear and product rows in ZK. It avoids B2 to B4 for GF(2^128) batches without raising any degree. The cost is a hash-based ZK proof of product rows, which does not exist yet. Compare the two before writing code for covers.

## 1. Stage graph

Orchestration: `V/verifier.rs:60-80`, `V/verifier/commitments/stream.rs:71-251`, `V/verifier/memory/stream.rs:21-303`, `V/verifier/openings.rs:31-169`. Prover: `P/prover/batches.rs:51` (`prove_from_outer`). `t` = log T. "Input" says where the initial claim comes from.

### 1.1 Before `spartan.outer`

| Step | Verifier | Prover | Vars | Degree | Input | Sent at the end |
|--|--|--|--|--|--|--|
| Bind trace, header, advice | `V/verifier/commitments/stream.rs:71-108` | `P/prover/execution.rs` | - | - | - | roots |
| Sample prime q | `V/bitz/prime/mod.rs:158` | `V/bitz/prime/retry.rs:64-172` | - | - | after commitment | grind nonce |
| F_q zero-check (may be absent, `V/bitz/piop/verify.rs:217-233`) | `V/bitz/piop/verify.rs:116,197-267` | `P/bitz/piop/mod.rs:365` | log slots | 3; wire sends the quadratic cofactor, 2 elements (`V/bitz/piop/rounds.rs:1-3,64-70`) | public | 3E claims A, B, C, multiplied at the terminal (`verify.rs:51-82`) |
| F_q inner sum-check | same | `P/bitz/piop/mod.rs:407` | log bits | 2 | A, B, C combination: offset | `u`; check `output == W(r)*u` (`verify.rs:262-265`) |
| Recursive reduction | `V/bitz/front.rs:372-423` | `P/bitz/front.rs`, `P/bitz/front/arithmetic.rs` | - | - | `u` | auxiliary commitment; terminal partial sums as raw `u128` (`front.rs:396`) |
| Exponent GKR (rate-4 product tree) | `V/bitz/exponent/gkr.rs:458-597` | `P/bitz/exponent/batch.rs:57,315,471` | per layer: column_log + slot_log + 2*index | 5 (cofactor 4) | previous layer: offset | 4 children per layer |
| Leaves, parity | `V/bitz/leaves.rs:166-200`; `front.rs:462` | same | - | - | - | `split_count` leaf splits |
| Keccak GKR, 12 layers | `K/verify.rs:117-187` | `K/prover.rs:890,951`; `P/stages/link/keccak/framework.rs:442-604` | m_K slot rounds + 11 local | 3 | output lanes, then previous layer: offset | per layer 47 product coefficients (before rounds), 3 terminals |
| Keccak tail | `K/verify.rs:484-546` | `K/prover.rs:959` | middle: slot sum-check; input: 4 pack rounds + slot sum-check | 2 | offset | one word opening; 64 slices |

- When both BitZ and Keccak are on, their layers run as shared **ticks** (`V/chains.rs:64-149`; prover `P/bitz/exponent/batch.rs:120,503`, `P/stages/link/keccak/framework.rs:484`). [V]
- The Keccak prover also sends 25 output-lane values per partition and 2 flags at a fresh point before the GKR (`V/stages/link/keccak/stream.rs:138-147`). [V]

### 1.2 GF(2^128) batches

All use the shared stream driver. Every hosted member is tail-aligned inside its batch.

| Batch | Verifier | Prover | Rounds | Degree | Input | Sent |
|--|--|--|--|--|--|--|
| `spartan.outer` | `V/verifier/outer.rs:59-241` | `P/stages/spartan/lane.rs:133,189` | lane + t | 3 (`V/claims/spartan_outer.rs:63`) | 0; the hosted auxiliary reduction (degree 2, `V/bitz/auxiliary/reduce.rs:36`) has offset input | az, bz, cz (:142); sparse endpoints (:153); 128 auxiliary partials (:166); 4 values per product check (:180) |
| straddle | `V/verifier/commitments/stream.rs:211-221`; `V/bitz/bridge/straddle.rs:154` | `P/stages/link/ports/straddle.rs` | 0 | - | - | 3 + slot values, checked to sum to 0 |
| `router.slots` | `V/bitz/bridge/slots/stream.rs:28-142` | `P/stages/router/slots.rs:70,86` | 17, with an exit after 6 | 2 (`V/claims/router_short_lane.rs:57`) | az, bz, cz: offset | mid-batch `exit`, `memory`, `deltas`; then 5 folds |
| `router.cycles` | `V/verifier/lanes.rs:212-517` | `P/stages/router/cycles.rs:162,208` | t | variant 3, shift 5, memory 4, compare 5, branch 4 (`V/claims/router_cycle.rs:98,213,296,400,498`) | folds: offset | 18 cells (`V/proof/router_cycle.rs:14-46`) plus gather weights, reads, counts (`lanes.rs:274-307,475,489`) |
| `memory.read` | `V/stages/memory/read/verify.rs:394-474` | `P/stages/memory/read.rs:156,196` | address + t | 3, or 4 with pairs (`V/claims/registers_read_checking.rs:129`) | cycles cells: offset | rs1_ra, rs2_ra, rd_wa, registers_val, ram_ra, ram_val, optional pair, ram_final, port values |
| `memory.image` (committed program) | `V/stages/memory/image/verify.rs:110-157` | `P/stages/memory/image.rs:98` | image size | 2 | `ram_initial_image`, sent first (:123) | 256 static columns |
| `advice.reduction` | `V/advice/reduction.rs:278-302` | `P/prover/advice.rs:239`; `P/stages/memory/advice.rs:119` | log words | 2 | `evaluation`, sent first (:285) | 256 advice columns |
| `memory.value` | `V/stages/memory/value/verify.rs:269-317` | `P/stages/memory/value.rs:191` | t | 4 (`V/claims/val_evaluation.rs:136,248`) | read values: offset | rd_wa, store, inc, optional pair, ram_ra, port_wa |
| `memory.bytecode` | `V/stages/memory/bytecode/verify.rs:408-483` | `P/stages/memory/bytecode.rs:205` | bytecode size | 2 (`V/claims/bytecode_read.rs:468`); hosted record checks up to 13 | cells: offset | address_claim; 256 static columns if committed; record reads |
| `reduce.cycles` | `V/verifier/reduce.rs:19-59`; `V/stages/reduce/cycles/verify.rs:228-288` | `P/stages/reduce/cycles.rs:199` | t | chunks + 1 (`bytecode_read.rs:665`), chunk mirror 3 | offset | 256 column values per polynomial (:272) |
| `open.columns` (growth sheets) | `V/stages/reduce/cycles/columns.rs:256-314` | `P/stages/reduce/cycles/family.rs:682` | few | 2 | columns: offset | 128 partials |

### 1.3 Counts

The spec's estimates are 10 to 30 masked sum-checks with a public input, and 60 to 120 covered rounds (spec cost table). The non-layer counts below are [V]. The rest are [I].

| | RV64I base | All families on |
|--|--|--|
| GF(2^128) batches | 7 | 9, or 10 when `open.columns` runs |
| F_q sum-checks | 0 | 2 |
| Exponent-GKR layers | 0 | about row_log/2, roughly 4 to 7 |
| Keccak | 0 | 12 layers + 2 tail sum-checks |
| **Total** | **7 (8 with `open.columns`)** | **about 29 to 33, fewer with ticks** |
| **With public input** | **1** (`spartan.outer`) | **1 or 2** (`spartan.outer`, F_q zero-check) |
| **Covered rounds** | about 20 to 25 | about 80 to 120 |

- **The public-input estimate is wrong in kind.** Nearly every sum-check starts from earlier sent values, so nearly every mask uses the hidden-offset form. The cost is similar: the spec's `mu~` disappears, but the first round must then send the coefficient that the wire now omits (section 3). That is 16 bytes per sum-check either way.
- **The covered-round estimate is right at its upper end.** It omits the record checks, port checks and chunk mirror. Covered rounds at all-on: Keccak 36, exponent GKR 16 to 28, F_q 2, outer 2, product checks up to 4, `router.cycles` 4 to 6, read and value 5 to 7, `reduce.cycles` chunks + 1 to 2, record checks up to 12 between them (hosted members of one batch share its covered rounds).
- **The spec misses the eq-factored rounds.** Falling back to full polynomials adds one element per round: 12*m_K for Keccak (standalone), every exponent-GKR round (standalone), and log slots for the zero-check. For example, m_K = 10 adds 1.9 KB for Keccak alone.

## 2. Sent values against rule 1

| Class | Members | Treatment |
|--|--|--|
| Round message, Compressed | All GF(2^128) batches, ticks | ZOOK mask |
| Round message, eq-factored | F_q zero-check, standalone exponent GKR, Keccak slot rounds | **Does not fit** (B3) |
| Final-point evaluation used in a product | az, bz; `router.cycles` cells; ra, val, wa, store, inc; Keccak t0 to t2; F_q A, B; GKR children; reduce columns; record digits; product-check values | Cover, subject to B2 |
| Affine only | cz; 5 folds; straddle values; coverage counts; 128 auxiliary partials; 128 open partials; Keccak 47 coefficients, word, 64 slices, output lanes, flags, boundary splits; leaf splits; exponent roots; advice `evaluation`; `ram_initial_image`; `port` z-links | Pad |
| **Fits no class** | `router.slots` exit, memory, deltas | Partial claims taken mid-batch. Use is affine, so pads are plausible, but the sum-check is then cut in two. |
| **Fits no class** | Terminal integer partial sums | Replaced by the committed quotient |
| **Fits no class** | Header live counts, `final_pc` | Not field messages (section 4) |

**The spec assigns covers where covers cannot work.** Keccak output lanes, exponent-GKR roots and leaf values are evaluations at freshly drawn points, not at a sum-check's final point. A cover needs the latter. Their use is affine, so pads suffice. [V] use, [I] conclusion.

### Rule 2 violations

| Site | Operation on a sent value |
|--|--|
| `V/bitz/exponent/mod.rs:211-217,338-354` | Uses the terminal partial sums as exponents |
| `V/bitz/exponent/mod.rs:149-178` | Reduces them mod q and compares |
| `V/bitz/exponent/claims.rs:211-218`; `batch.rs:427-431` | Takes their low bits for parity |
| `V/bitz/exponent/gkr.rs:493-502` | A layer with no variables compares the claim with the product of 4 sent children, outside any sum-check |
| `V/stages/link/binary/gf.rs:68-78` | Branches on zero live Zbc records, then tests `high.is_zero()`. The spec does not list it. |
| `V/bitz/bigint/reads.rs:146-149` | With no live reads, requires the sent endpoint to be 0 |
| `V/verifier/lanes.rs:83-88` | Tests a residual for 0 when nothing is gathered |
| Bridge transpose | The spec's one known exception |

The last three code sites are affine equalities. They become deferred constraints once the branch condition is a public capacity instead of a live count. Straddle (`straddle.rs:154`) and leaf split sums (`leaves.rs:189`) are the same kind. [V]

### B2 in detail: products with too few variables

- **Pointer checks.** The terminal is `weight * prod(digits)` (`V/bitz/bridge/records.rs:87-94`), with 1 to 12 digits (:41) and round degree d + 1, at least 3 (:59). The number of rounds is `log_records` (`V/bitz/bridge/coverage.rs:243`). The bigint record check has the same shape (`V/bitz/bridge/bigint_record.rs:94,165`). A table with 8 digits needs at least 2^8 records for distinct variables. The mirror certificate multiplies the same digits again on the same point. [V]
- **Small tables.** `ladder_k` allows a capacity of 1 (`crates/binary-jolt-arith/src/family/capacity.rs:50`). Such a table has zero record rounds, so its digits are sent with nothing to cover them. [V]
- **Zbc and Xgf128 product checks** have `log2(capacity)` rounds (`V/stages/hosted/gf.rs:18-26`). Capacity 1 gives 0 rounds and capacity 2 gives 1, but the product has two factors. [V]
- **Exponent GKR.** Layer `index` has column_log + slot_log + 2*index variables and 4 children to multiply. The spec's one-column terminal sets column_log to 0, so the first one or two layers cannot be covered. [V] formula, [I] consequence.
- **Chunk mirror.** The terminal multiplies two linear forms of the **same** column values (`V/stages/reduce/cycles/chunk_mirror.rs:20-25,138-161`). Both factors carry the same cover, so that round rises by 2 degrees, not 1. This is not a blocker, but rule 3 and the byte count must allow it. [I]

A minimum capacity (for example 2^d records) fixes the small tables at some commitment cost, and also hides more about the counts. It does not fix the GKR layers. Those need pads plus a few product rows, or a first layer of higher arity with the products proved separately. [I]

## 3. Sum-check drivers

There is no single round codec. There are four [V]:

| Driver | Where | Wire | Degrees |
|--|--|--|--|
| Shared stream driver (all GF(2^128) batches) | `V/sumcheck/stream.rs:44-155`; `V/stages/hosted.rs:98-441` | Compressed: linear coefficient omitted | From `HostSchedule` and `SymbolicSumcheck::degree`: data |
| F_q PIOP | `V/bitz/piop/rounds.rs:20-77` | Eq-factored, own codec | **Hard-coded 2** |
| Exponent GKR | `V/bitz/exponent/gkr.rs:458-597` | Eq-factored, or Compressed in ticks | From layer arity |
| Keccak | `K/transcript.rs:117-141` | `Plain` or `Equality` | **Literal 3 or 4 coefficients** |

**Rule 3 holds only for the first driver.** The F_q and Keccak drivers need a degree parameter before a cover can raise one.

**The verifier performs no explicit round check.** Each codec omits one coefficient and recovers it from the running claim, so the check is implicit. With a hidden offset the verifier does not know the first claim. The first round must therefore send every coefficient, and the check becomes a deferred constraint. The spec describes the deferred check (its hidden-offset form) but not this wire change. [V] format, [I] consequence.

**Batching.** Members of a batch are combined with one coefficient each. Idle rounds contribute (1 + r_j), and input claims are derived rather than absorbed (`hosted.rs:407-417`). One mask per batch therefore suffices [I], except that:

- `router.slots` needs the prefix handled separately (B4).
- `memory.image` and `advice.reduction` send their input claim before the rounds, so it needs a pad.
- In a tick, the mask degree is the maximum of the BitZ and Keccak degrees (5, then 3). Both chains' terminals share the final point.
- A cell that appears in several `router.cycles` members must be covered on one variable that is distinct from its partners' variables in every member. `rs2_value`, `pos_ra_0/1` and `fall_through_pc` are such cells. This is a small colouring problem with a solution at any production t.

**Who provides the drivers.** Upstream supplies the vocabulary: `jolt_sumcheck` (`BatchPrelude`, `DegreeSchedule`), `jolt_poly` round wires, and the symbolic relations of `jolt_protocol_traits` / `jolt_claims`. Binary Jolt supplies all the loops above, the hosting layer, the prefix exit, ticks and every F_q and Keccak round. Native relations have a symbolic `output_expression` that lists products explicitly (for example `V/claims/spartan_outer.rs:69-79`), so cover assignment could be computed for them. Hosted record, port, product and Keccak members have hand-written terminals and could not. [V]

## 4. Live counts and public weights

### Status of the spec's list

Every path the spec names still exists [V]: `prefix_mass` (`V/bitz/bridge/weights.rs:943`), `ContinuationPlans` (`V/bitz/prepared.rs:36`), `bigint_record_bits` (`V/hosting.rs:68-77`), and `live_counts` (`V/statement/records.rs:170`). The execution-header writer also still writes counts (`V/proof/execution_header/stream.rs:541-551,829-834`). In single proofs, plans follow capacities (`stream.rs:597`). `ContinuationPlans` is keyed by the counts it is given, and I did not trace the continuation caller.

### Sites the spec does not list

| Site | Dependence on the live count |
|--|--|
| `V/bitz/bridge/coverage.rs:260` | Live mass is part of `weight`, which **multiplies all digit claims** |
| `V/bitz/bridge/certificate.rs:160`; `bigint_record.rs:143,383`; `bigint_record/terminal.rs:62-119` | Live mass in the certificate residual |
| `V/stages/reduce/ports/check.rs:135-143`; `ports/family.rs:80,166-175,555` | Class tile masses as **factors in products** |
| `V/stages/link/binary/gf.rs:61-110,307` | One opening weight per live tile, with class-specific packing weights. The number of tensors depends on the count. |
| `V/bitz/bridge/weights.rs:822-832`; `weights/tiles.rs:90` | Tile-weighted masses |
| `V/bitz/bridge/classes.rs:39,66,123`; `bridge/bigint.rs:347`; `bridge/verify.rs:56` | Per-class weights |
| `V/bitz/sparse/endpoints.rs:21-46,84,150,173` | One tensor per set bit of the count, so **the number of terms depends on the popcount** |
| `V/bitz/piop/query.rs:71`; `piop/layout.rs:548,660` | F_q query weights |
| `V/bitz/leaves/compile/shared.rs:272`; `V/bitz/front.rs:112` | Leaf and front weights |
| `V/bitz/bridge/coverage.rs:84,180`; `coverage/gf.rs:80` | Error budgets charge the popcount of the count |
| `V/statement/integer.rs:42,76`; `statement/bigint/shapes.rs:171-209` | Shape binding |
| `V/stages/reduce/cycles/verify.rs:200`; `V/statement.rs:441` | `has_live_records()` decides whether a member exists |
| `V/advice/reduction.rs:141-160,184-191,240-257` | Weights cut at the **private advice byte length** |

### Limits of activity bits alone

1. **They become factors.** In `coverage.rs:260` and the port checks, the mass multiplies sent values. A hidden activity evaluation there must be sent and covered, which uses another variable and worsens B2. [V] site, [I] consequence.
2. **They would make openings quadratic.** The `gf.rs`, sparse and F_q weights select which committed bits to sum. With a hidden count that is a sum of activity times bit, a product of two committed columns, not a linear claim. The fix is to force every inactive record to zero or to a neutral valid record, so that the weight can cover the whole capacity. The Keccak table already does this: unused records compute the public permutation of the zero state (`book:04-families.md`, about :318-322). [I]
3. **Tiles also reveal the operation of each record.** Tiles map a record's position to its class and operation (`book:04-families.md:35-61`). Hiding them needs committed operation selectors with a one-hot check, or a public capacity per class. The spec's hidden list omits this. The book says that public capacities are acceptable because Binary Jolt is not ZK (`book:05-layout.md:56-58`). [V] text, [I] remedy.

**`final_pc`** is in the header (`V/proof/execution_header.rs:39-62`) and checked at `V/statement/registration.rs:518`. It is a function of the execution, and the spec does not list it as public or hidden. For a program with one exit point it is harmless. The spec should decide. [V]

## 5. Prover randomness

- **No prover component has a randomness entry point.** Searching the prover, kernels, Keccak GKR, verifier and CUDA sources for `OsRng`, `thread_rng`, `StdRng`, `ChaCha` and `getrandom` finds only synthetic-trace generators and tests. [V]
- **The Keccak GKR and BitZ provers are deterministic**, on CPU and in the CUDA sources. Randomness must be passed into at least: the witness commitment (masks, covers, pads, integer pads), the auxiliary commitment, each batch recorder, the exponent forest, the Keccak prover, and the opening. [I]
- **Nonces are already deterministic, which satisfies rule 6.** `PreparedPow::search` returns the least passing nonce (`crates/binary-jolt-transcript/src/lane.rs:255-265`). The parallel search keeps the minimum (`crates/binary-jolt-pcs/src/arch/pow.rs:116-132`). When the prime sampler aborts, the prover moves to the next passing nonce (`V/bitz/prime/retry.rs:138-170`), so that nonce is a function of the public transcript but not the least one. [V] Rule 6's wording should allow this case.
- **F_q masks must exist before q does.** The prime is sampled after the trace commitment. The spec handles this with integer pads. No such code exists. [V]

## 6. Stale or wrong statements

| Statement | At HEAD |
|--|--|
| A prefix mass "becomes the linear claim" (the earlier ZK draft and the book’s ZK chapter, live-count section) | False where the mass multiplies sent values or selects bits (section 4) |
| GKR children, roots and leaves are all "covered" (spec; book ZK chapter, BitZ item 4) | Roots and leaves need pads. Early-layer children cannot be covered. |
| Keccak output lanes are covered | They are at a drawn point: pads |
| Zero-check rounds go "from degree 3 to 4" | The wire carries a degree-2 cofactor, not the cubic |
| 10 to 30 masked sum-checks have a public input | 1 or 2 do |
| "No check multiplies two hidden values, so the design needs no proof of products" (book, design decision 1) | Not established, given B2 |
| 4 covered rounds per exponent layer, 3 per Keccak layer | Correct for a standalone GKR; ticks are not mentioned |
| Rule 3, +1 degree per covered round | +2 for the chunk mirror |

**Still correct at HEAD** [V]: the Keccak layer term `kappa*t0 + (kappa + t1)*t2` (`K/verify.rs:179-187`), the affine Keccak tail, the disclosed BitZ partial sums the spec sets out to replace, and the spec-named paths `whir/bridge.rs:12,58`, `native_nonce.rs:12`, `whir/challenge.rs:79` and `whir/wire.rs:663`. I did not audit "general admission rows".

## 7. The upstream alternative (Whiteout)

`J/specs/whiteout-masking.md` is a design note, with code in `J/crates/jolt-zk/src/masking/` and `J/crates/jolt-sumcheck/src/masked.rs:209`. [V]

- Every private field message m is sent as m + p, with the pads p committed before the first challenge.
- The verifier's checks are lowered to affine rows plus product rows `sum(x_k * y_k) = z`, using the same symbolic `output_expression` relations Binary Jolt implements.
- Compressed and eq-factored rounds are both supported, and need no extra rows.
- The proof of the rows is a trait (`ZkBackend`) with **no implementation landed**.

| | Covers (the spec) | Pads plus product rows |
|--|--|--|
| B2, small tables and early layers | Unsolved | Uniform: product rows |
| B3, eq-factored wires | New lemma or more bytes | Supported |
| B4, prefix exit | Extra pads and argument | Same as any other message |
| Degree changes | Yes, in all four drivers | None |
| Missing piece | Section 0 list | A ZK proof of a few hundred to a few thousand product rows over GF(2^128), and an F_q story |
| B1, B6, B7 | Needed | Needed |

This resembles the book's "MORPS alone" row, for which the book claims slightly fewer bytes and names the compiler's faithfulness as the risk. The symbolic relations reduce that risk for native members, not for hosted ones. Binary Jolt depends on `jolt-zk` only transitively, and no Binary Jolt source uses it. [V] facts, [I] comparison.

**A mixed route** is also possible: covers where there are enough variables, and product rows only for B2. That needs the product proof anyway. [I]

## 8. Other gaps, and items checked that are not gaps

| Item | Finding |
|--|--|
| Public I/O binding | No gap. The verifier computes the public I/O evaluation. The only sent value is `ram_final` (`V/stages/memory/read/ram_output_check.rs`), which takes a cover. [V] |
| Committed-program columns | The static columns are public functions of the program, but at points derived from private-claim challenges. Clear values are safe if the challenges are simulated. The virtual `ram_initial_image` needs care: it is public when it covers only the program image. [I] |
| Advice | 256 column values each need their own cover or pad. The byte length needs a public capacity, and the weight at `reduction.rs:141-160` must change. [V] site |
| Column values in `reduce.cycles` | 256 per committed polynomial, each needing its own randomness. This is the largest single group. [V] count |
| Continuation snapshots | 256-value vectors in `V/verifier/memory/stream.rs:57-65`. The spec refuses flat multi-chunk ZK proofs, so they matter only if that changes. [V] |
| Univariate skip | No native batch uses it. No high-degree first round exists. [V] by search |
| Compressed small-value messages | None found. Integer partial sums are the only raw integers on the wire. [V] by search |
| Message lengths that depend on the witness | The sparse, GF and tile paths build a count-dependent number of claims (section 4). I found no proof vector whose length is read from a live count, but I did not check every one. [I] |
| Prover aborts | The prime retry depends only on the transcript. The Keccak product-point redraw does too. An honest-prover abort caused by the witness (count over capacity) reveals one bit to whoever sees the failure. The spec does not discuss it. [I] |
| Verifier errors | Verifier errors name the failing stage. They depend only on proof bytes, so they leak nothing. [I] |

## 9. Suggested order of work

1. Decide between covers, pads plus product rows, or the mixed route. B2 to B4 and all the degree work depend on it.
2. Specify hidden activity and operation selectors per family, with neutral inactive records. This is the largest protocol change, and it is independent of step 1.
3. Refactors that are safe today: degree parameters in the F_q and Keccak drivers, and minimum capacities or a ZK capacity profile.
4. BitZ committed quotient and integer pads.
5. Prover randomness plumbing.

## 10. Not checked

- I ran nothing. Every count in section 1.3 marked [I] is from reading, not from a recorded proof. Exponent-layer counts depend on the plan, and I did not evaluate a plan.
- The soundness and hiding claims marked [I] (eq-weighted masks, a cover shared by two factors, one mask per batch, mask of a split batch) are arguments, not proofs.
- I read port-family terminals and straddle placement only in part. The port degree is computed in `V/stages/reduce/ports/builder.rs:745-752`; I did not list its values, nor check whether products of port reads have enough variables.
- I did not trace `ContinuationPlans` to its continuation caller, or read the recursion verifier.
- I did not read the CUDA provers beyond the randomness search, or cross-check the paper's sections line by line.
- WHIR, the bridge transpose and the opening side are outside this slice.
