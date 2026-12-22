# Binary Jolt ZK specifications, second engineering review

**Needs fixes. Three blockers and seven major findings remain.** Of 49 R1 findings, 46 are resolved and three remain partial (X09, X14 and X18). Independent implementations still cannot reproduce the same opening and transcript.

1. **The join has two possible encodings.** S7 frames a commitment as a prefix, root and answers. S3 puts predecessor overflow between the root and the sample draws. This changes both decoding and challenges (J01).
2. **The bridge has 129 cells but only 128 random inputs.** Following S7 literally overwrites the square that S3 needs. The terminal mask also lacks a seed assignment (J02, J04).
3. **Keccak can produce two transcripts from the same sends.** S2 preserves the existing frames and S7 calls for bare positional vectors. Settle this before freezing the M2 event contract (J03).
4. **The opening still needs a complete replay rule.** In particular the two drafts leave the query word width on the duplex, padding draws and some grinding sites ambiguous (J05, W03).
5. **M2 can start once its baseline is in place.** This checkout lacks the [M2-0](notes/M2-0-baseline.md) compatibility test and table. The unchanged-code timing tolerance is also missing. Neither the S1 review nor a production WHIR row is needed to start the recorded value domain.

I reviewed the combined tree at `1ba29b595a9` against [R1](R1-spec-review.md), the [R1 interface rulings](../specs/zk-overview.md#shared-interfaces), the project owner's [decisions](../specs/zk-overview.md#components), the [milestones](../specs/zk-overview.md#execution) and the investigation reports. I compared the newest five fix summaries with the revised requirements. The deciding text is in [S2](../specs/zk-pads-and-residual.md), [S3](../specs/zk-whir.md), [S4](../specs/zk-hidden-shape.md), [S5](../specs/zk-bitz.md), [S6](../specs/zk-continuations.md) and [S7](../specs/zk-formats.md).

## R1 follow-up

“Resolved” means the drafts now specify the requested behavior or gate. Fixtures, measurements and approval can still be due. Only W and J findings count toward the verdict, once each. A pending proof by itself does not count as a drafting defect.

| R1 | Result | Evidence in the revised text and remaining work |
|---|---|---|
| F01 | resolved | S7 Admission matrix splits T1/T2 and crosses masks, scope, policy and entry. Committed Xbigint SingleOnly permits advice and exact SingleAdvised requires it, as in `route.rs`. The first-rejection table distinguishes prefix from later scope failure. |
| F02 | resolved | S7 Epoch steps 4–6 separate inspection, extraction and comparison. Checked `ProofKind::inspect`, `read_epoch`, `Prefix::read`, `Prefix::check` and the truncation offsets 0, 4 and 8 in `format_error`. The fixture extends truncation to every field. |
| F03 | resolved | S7 Catalogue reports four failures across three tests. S3 independently repeats the old error in W04. |
| F04 | resolved | S7 Sessions defines S, V, M, J, E, scope, caps and all active instances. Advice omits actual length. Independent codec vectors separate the preimages, instance hashes and probes. Static has no production sample under S3. |
| F05 | resolved | S7 Policy hashes the profile inputs and checks revision, reviewer, decision, coverage and bounds. Acceptance 2 removes or stales evidence and leaves binary, prime and opening obligations pending in separate failures. |
| F06 | resolved | S7 Compatibility separates mutable source hashes, freezes the table digest and requires a passing named test. Import is still due at [M2-0](notes/M2-0-baseline.md). |
| P01 | resolved | S2 Order of events maps sends, public observations and aliases. RAM Store and Inc and five cycle aliases skip. Only the offset fixture absorbs the slot input. The new framing conflict is J03. |
| P02 | resolved | S2 Intermediate products assigns rows immediately, visits left before right and replays buffered slots in place. [E1](notes/E1-intermediates.md) fixes 21 rows and 41 pairs, plus an empty case. |
| P03 | resolved | S2 Public layout passes counts per candidate. S3 Sizing orders capacity, price, grinding and numeric ties. Checked equations consumes the unbatched list and draws one vector for both sides. |
| P04 | resolved | S2 Testing Strategy separates the test-only opening and deterministic replay from production dispatch. Builder failures and wire corruptions have separate checks. |
| P05 | resolved | S2 Performance and Alternatives attribute the 35-cell and 1 KiB estimates to [report 10](notes/10-security-review.md) decision 4 and compute the current residual separately. |
| H01 | resolved | S4 Shape columns and check order fixes relative bits, host windows, degrees, equation order, shifts, reads and singleton behavior for singles. S3 maps them to the trace. See J06 for later roles. |
| H02 | resolved | S4 Private halt and advice distinguishes existential raw length from the first LE64 payload count excluding the frame. S7 binds the convention to registration and key and requires crossed replay rejection. |
| H03 | resolved | S4 cites `scoped_row_for_entry` for admission and `AdviceRegion::new` for geometry. |
| H04 | resolved | S4 Pad region sizing supplies capacities and encoded live counts of 65,536 and 1,048,576 for [M1-4](notes/M1-4-wire-census.md)'s 4,381 and 4,760 sends. Keccak has no encoded count. |
| H05 | resolved | S4 Acceptance and Public weights compare all ranks separately from corrected live ranks, include cycle zero and recompute fresh bindings independently at fixed draws. |
| B01 | resolved | S5 Prime selection and retries derives q without absorbing it. It specifies fixed, sampled and retried states, rollback, errors and the next draw even when triples come first. S7 supplies the windows. |
| B02 | resolved | S5 Committed quotient fixes raw generator 2, source IDs and first-use splits. The MUL vector orders three common roots, eleven coefficients, nine splits, four gammas and 128 partials. |
| B03 | resolved | S5 Planner defines two chains, limits, charges and the full key including S3 rank and rational price. Synthetic cases test both sides of the cap. Actual frontier pricing remains a gate. |
| B04 | resolved | S5 Testing and P4 retain pad partials for the single witness level. Even 28 pads at 252 bits occupy 7,056 bits. Quotient-only and zero-round cases are separate component tests. |
| B05 | resolved | S5 Acceptance and Testing require single success at M7, earlier flat rejection, later success at M9 and named decoder, relation, admission and P4 evidence failures. |
| B06 | resolved | S5 Offline replay labels the 62/221, 85/85, 132/136 and subgroup counts computed from selections and keeps the sampler charge estimated. |
| C01 | resolved | S6 Performance calls 35–60% extra work and asks for separate elapsed times. |
| C02 | resolved | S6 Current hand-off attributes widths to `Continuation::check_shape` and endpoint contents to the boundary and final-state checks. |
| C03 | resolved | S6 Boundary PC and register choices uses `verify_tail` and distinguishes one versus several segments for the middle claim. |
| C04 | resolved | S6 Public predicates and Guest checks restrict halt and advice policies. S7 Reserved formats encodes Q in the common statement and root input. Prior identity pins fail. |
| C05 | resolved | S6 Opening schedule fixes RAM before state, 33 words extended to 64, the last column coordinate and the full padded vector. Only the local worker digest uses the full point. |
| C06 | resolved | S6 Equality sends two pads per table from the certificate. Root spacing counts absorbed bytes and resets on nonempty squeeze. S7 supplies the draws for the crossing fixture. |
| C07 | resolved | S6 Certified profiles distinguishes descriptor `ContinuationNotCertified` from request `ContinuationUncertified`. |
| C08 | resolved | S6 Part B and S7 Last node specify the bounded private slices, branch, count, child checks, fixed success word, panic bit and key bindings. Guest limits remain a measurement. |
| C09 | resolved | S6 Acceptance and Certified profiles compare deterministic fields separately, derive path lengths and check a separate ledger. S7 binds approvals. Recursive release has its own gate. |
| X01 | resolved | S7 Epoch owns the advised layout. Registration starts at 9, advice identity at 98, proof nonce at 180 and trace at 200 in the fixture. S4 lists content. Kind 7 retains its two alignments. |
| X02 | resolved | S4 cites S7 Sessions. V uses statement words with lengths 8, 16 and 24 bytes in the empty, singleton and mixed controls. All four Single first draws reproduced. |
| X03 | resolved | S4 and S5 defer to S7. The execution instance binds placement and model before advice and then trace, consistent with `bind_trace` calling `commit_preamble` first. |
| X04 | resolved | S5 sets provisional 160,000 and keeps 262,144 for M alone. S7 uses the model reference. 136,682 appears only for offline replay. |
| X05 | resolved | S7 BitZ execution model tabulates all four reservation cases by configuration. Empty U uses a zero count. Code zero skips arithmetic while an enabled model stays bound. S4 and S5 cite this rule. |
| X06 | resolved | S5 specifies the roots between column and slot draws, splits, sparse endpoints and auxiliary vector. S2 imports each once, including joint ticks. S4 counts them. |
| X07 | resolved | S3 Public layout takes contiguous logical bits and aligns once. It separately maps combined shape and integer bits and complete native cells. S7 includes integer storage. Clarify the padding check in W01. |
| X08 | resolved | S2, S4, S6 and S7 scope the unit pad rule to binary stages. S5 reduces integer pads and applies endpoint scales once in its own residual. |
| X09 | partly | S2 and S5 give stage supports and retries. S7 supplies versioned labels and least-nonce search. Resolve the missing or conflicting encodings and seed slots in J01–J05. |
| X10 | resolved | S7 uses kind 8 with role dispatch, distinct session suffixes, sets 129–131 and separate BJZP and BJZC frames. All Later cells remain closed. |
| X11 | resolved | S6's ordered dependencies appear in S7's boundary instances, T_i, P_i, X and J. Both requests and seals precede the independent identity and first RAM draw. |
| X12 | resolved | S4 and S6 allow halt at entry only for Single. The chunk reaching halt ends a run. Entry and exact-cut tests exclude an empty Last. |
| X13 | resolved | S3, S6 and S7 restrict the first flat profile to committed advised Zicclsm. Other profiles need new bindings, role checks and fixtures. |
| X14 | partly | All six name S1 and give component inputs. S1 is still unwritten. No common invocation limits, adaptive query budgets, retry policy or composed bound exist yet. This is the intended deferral. |
| X15 | resolved | S7 remains the only allocator. Epoch 1, backend 3, kind 8, key kind 2 and single set 128 agree. Allocation alone cannot enable a row. |
| X16 | resolved | S4 defines the capacity weight, public tail, activity correction and shared 13/9 fixture. S2 and S5 use direct digits, ordered mirrors and a separate padding read. |
| X17 | resolved | S2, S3, S5 and S6 agree on trace answers before prime, prime endpoints before theta, auxiliary answers before exponent draws and binary residual before the joint opening. |
| X18 | partly | S3 now defines the common opening and a separate certificate codeword. Replay, terminal randomness, concrete schedules and the two-use bound remain incomplete. See the thirteen checks below. |

## S3 engineering review

### Evidence and scope

| Check | Result |
|---|---|
| Rust citations | I checked all 47 distinct path and symbol pairs, including the 28 entries in Execution. I inspected the declarations, relevant bodies and enclosing implementations. No missing, renamed or materially misdescribed symbol found. `WhirBits::verify_committed` delegates selection to `verify_committed_in`. `sample_weight` has 33 slots, `Level::big_k` uses a shift, and `Stream::nonce` reads eight bytes only at a positive site. The Execution table names code to change, not existing ZK behavior. |
| Measured and computed figures | [E4](notes/E4-downstream-scheme.md) confirms the downstream probe, driver restriction, 5,376 unchanged committed selections and 10/42 planner failures. See W04 for the verifier count. [M1-4](notes/M1-4-wire-census.md) measured 3,317 and 3,250 sends and computed 759, 4,381 and 4,760. The 70 extra cells are an estimate. The auxiliary cap and rate range follow `BitzVersion::DEFAULT` and `choose_rate`. |
| Opening controls | [E6](notes/E6-fold-rule.md)'s planner totals are 241,663, 264,917 and 292,514 bytes. [E7](notes/E7-zk-recert.md)'s fixed-width stream controls are 241,814, 265,079 and 292,691. Different nonce and count conventions explain why these series must stay separate. E7's ordinary increases are 6,732, 3,674 and 3,788. At 22, 1,896 fixed plus 1,778 expected query bytes exceed 3 KiB by 602. These are estimates, with no serialized ZK proof. |
| Layout and pricing | I compared E7's dimensions, ordinary and 8,192-pad controls, Q, agreement, site bits, rounding and domain-fit tables. The larger control corrects [report 12](notes/12-affine-fold-hiding.md)'s 229 to 230 at 20 and 218 to 217 at 24. Level one's used rows rise from 16 to 24 at all three sizes. At 22 the extra input costs `23,552 × 16 = 376,832` bytes and the final mask costs `(624 + 32,768) × 16 = 534,272`. [E2](notes/E2-join-price.md)'s 56,573/57,827 join prices and [report 11](notes/11-hiding-error.md)'s estimated 15.9–24.3 KiB across three salted trees agree. See W05 for [E2b](notes/E2b-mask-placement.md). |
| Owner decisions | S3 keeps the affine fold, joint private trace, single binary residual, separate BitZ path, epoch and flat-first roles. It states the adaptive target and leaves composition to S1. D10 still needs measured limits. The new floor preserves the logical sheet count, but physical capacity grows by a factor of `2^(16−log_T)` below 16. E7 tested three carry sizes, not the final S4/S5 census. |
| Template and invariants | All TEMPLATE sections are filled, including Execution. Enforcement is named for all six invariants through the plan, commitment session and finalizer, schedule checker, typed packing and close, opening permits, and clear goldens. The nondisclosure statement still requires P2/P3/P9. The permit tests cover local replay. Cross-proof freshness is a prover obligation. |
| Acceptance | Downstream, Layout, Algebra, Complete instances, Rejection and Later profiles describe observable checks once the inputs below exist. Planning's request to explain changes and Release's human sign-off cannot be decided by a test. See W03 and W06. |
| Proof review boundary | P2 gives the simulator view, timing, challenge quantifiers, six component claims and extraction target. P3 identifies the correlated target, adversarial cells and comparison with dense weights. P9 gives conditioning, per-tree quantity and joint-view requirement. The single-use statements are reviewable. Joined phase inputs, two-use parameters and the P6 budget still need the definitions below or under Open points. |

### S3 findings

| ID | Section | Severity | Finding | Concrete fix |
|---|---|---|---|---|
| W01 | Public layout, Checked equations | major | The layout rejects access to the zero tail and gives unused bits zero application weight. The finalizer must also open every unused packing span, but the unused high bits of the shared shape/integer coefficient are precisely that tail. | Separate application reads from verifier-generated padding checks. Give each check a physical span, unit, ID and order. Test a trace with one unused high bit and a separate whole-cell extension. Pin both weights, the number of draws and rejection of a user term on the high bit. |
| W02 | BitZ and source selection, Joint entrance, Catalogue | major | The static source has “any scheduled image face” and a key-fixed scalar fold, but no rule maps the faces, unequal lengths or a missing image to its main vector and query weights. The common entrance width must also be known when the key is made. | Specify whether to reuse `commitment.rs::StaticGeometry::face_offset`, `packed_variables` and `embed`. Fix static padding, leaf order, query mode and the key-time width selection independent of T. Test asymmetric faces, an absent image and the same key at two horizons. |
| W03 | Phase checks, Production planner work, Planning and Release | major | The production entry bound takes a discrepancy degree ν and list size ℓ without a derivation for the new packed or joined entrance. [E7](notes/E7-zk-recert.md) assumes degree 127 or the preceding draw count and zero extra mask units, leaving the replacement inputs to the checker author. | Define a per-site record with the source of ν, list and agreement witnesses, shared draws, caps and conditioning inputs. Give an independent recomputation or explicitly reject that phase until the corresponding review supplies it. Include a changed-degree negative fixture. |
| W04 | Catalogue and certification | minor | S3 reports four failing verifier tests. [E4](notes/E4-downstream-scheme.md) reports four failing executions across three distinct tests, as corrected in S7. | Name the repeated role test or cite the corrected S7 count. |
| W05 | Alternatives considered | minor | The stated [E2b](notes/E2b-mask-placement.md) range 11,700–14,818 describes only unsalted doubling from one sheet. The same row with salts starts at 11,544. Doubling two sheets gives 11,554–14,996 unsalted and 11,491–14,949 salted. | Label the quoted series “one to two sheets, unsalted, planner-computed”. Keep the 128 MiB at 22 scoped to one extra sheet. |
| W06 | Acceptance, Testing Strategy, Performance | minor | “Explain any differences” lacks a pass condition. The Release criterion has no keep class for its machine test, and “within measured noise” has no pinned tolerance yet. | Require a component diff that reconciles every changed total, mark review of its explanation as manual, and classify the release ledger and stale-record tests. Pin the tolerance after S7’s unchanged-code runs. |

### Thirteen requirements from R1

The later rulings supersede R1's old pad width, possible leaf salts, minimum fold width and random grinding start.

| No. | Result | S3 section, response and settlement |
|---|---|---|
| 1 | answered in part | Architecture and Catalogue split the downstream driver, isolate clear inputs and describe role searches. Generate the component ID map in S7 and checked rows with dimensions and ceilings in S3. The allocated trace set alone is insufficient. |
| 2 | answered in part | Leaves and sessions gives two answers on private roots and zero on trusted static. S7 supplies the identity and session fields. A prefixed private C is 66 bytes, independent advice I is 82 including its nonce, and static C is 34. Resolve J01 and J05 before deriving complete body offsets. |
| 3 | answered | Public layout specifies the clear prefix, logical bit cursor, one alignment, native-cell permutation, lane scatter, transform span, shift and code size. The bridge follows integer bits logically. W01 concerns checking the unused bits. |
| 4 | answered in part | Sizing defines denominators, an algebraic ceiling, the floor of 16, no automatic sheet exception and deterministic ranking. Rows and size policy still needs the measured fraction limit, full sweep, rejections and approved exceptions. |
| 5 | answered | Lane geometry through Affine base case defines all single-use levels, minimum k, rounded seeds, masks, shifted samples, overflow, final reconstruction and P2/P9. J04 concerns seeded replay. |
| 6 | answered in part | Checked equations fixes typed terms, the S2 suffix, one target vector, one draw vector, checks, completion token and clear adapter. Specify the verifier-only padding spans and their draw positions in W01 and J05. |
| 7 | answered in part | Bit weights and Packing cover halves, unaligned spans, activity, pointers, mirrors, public halt challenge, hidden target and full advice. W02 and J02 remain for committed faces and bridge generation. P3 review is explicit. |
| 8 | answered | Public layout and BitZ map each P0 bit into the trace in S5 order, width `b+136`. Trace answers precede q. Virtual zeros create no reads and no prime scalar enters the opening. |
| 9 | answered | BitZ, Sizing and Bytes specify the late source, `128P+r` input including P=0, sampled floor, rates, symbol limit, rational closing price and joint finalization. Actual winning schedules remain a pricing gate. |
| 10 | answered in part | Flat continuations assigns genesis advice, 256 local columns per side and a separate certificate with zero main input, its own pads, bridge and opening. Add the per-role deltas and measured bounds in J06. |
| 11 | listed under Open points | Later roles proposes two permits, two entrance masks and a rounded sum of query budgets plus 2k. P7/P9 must settle the count for both views and overlap cases. Price both complete boundary variants. |
| 12 | answered in part | Bytes and Flat continuations require every root occurrence, sliding fill, path ceilings, separate profile ledgers and a fixed later root. Supply the transition codec, actual phase inventories, measured role limits and separate P8 profile. |
| 13 | answered in part | Acceptance and Proof obligations require simulators, bound inputs, seeded vectors, negative tests, paired costs and CPU/device agreement. S1, the generated vectors and measured records are pending. W03 and W06 identify what each gate can check. |

## Shared interfaces and the rulings

| ID | Providing spec | Consuming spec | Sections and exchange | Severity | Consistent | Finding | Concrete fix |
|---|---|---|---|---|---|---|---|
| J01 | S7 | S3, S5 | Commitment framing, Active sessions vs Switch, Joint entrance, Bytes | blocker | No | S7 gives inline join C 66 bytes with contiguous answers and samples after absorbing the set word and root. S3 prices an implicit intermediate at 64 bytes and places overflow before sampling on both ordinary and joined transitions. | S7 must specify ordinary and joined transitions separately, including prefix, set word, root, each overflow, draws and answers. Count each byte once in S3 and S5. Pin a two-level and a joined trace. |
| J02 | S3 | S7 | Packing reduction vs Seed streams | blocker | No | S7 requests one random F for each of 129 bridge cells. S3 commits 127 independent t values, one random r_b and the derived square b_b. | Give only the first 128 cells seed slots, derive the final cell and test the 129-cell image against an independent encoder. |
| J03 | S7 | S2, S5 | Events vs Order of events, Keccak wrapper | blocker | No | S2 preserves codec framing while S7 specifies no inherited tag bytes and absorbs a contiguous vector. In `binary-jolt-keccak/src/wrapper.rs`, the wrapper and `Adapter::observe_label` include label frames and `Adapter::observe` prefixes individual fields with FIELD_FRAME. | Have S7 specify each label and field frame as an explicit absorb or explicitly replace it on ZK routes. Pin the first affected draw, a shared tick and the permutation count. Preserve clear framing. |
| J04 | S7 | S3 | Seed streams vs Lane geometry, Leaves, Two permits | major | Incomplete | S3 adds D independent `m_star` fields at the last tree outside the ordinary l × p mask range, with no S7 range or lane for them. The second boundary mask also needs an unambiguous creating event and consuming role. | Assign disjoint tuples, distinguish expanded event ordinals from commitment ordinals, and test one-level, later-level and reused roots for exact seed replay. |
| J05 | S3, S7 | S2, S5, S6 | Checked equations, Switch, Joint entrance vs Events | major | Incomplete | S3 uses 32-bit position words while S7's general binary rule uses 16-byte F windows. Neither fixes the exception or a complete ordering of padding squeezes, target absorption, packing grinds and entry draws for every source. | Specify each window, grind and relative position in S7 and pin the next squeeze. |
| J06 | S6, S4 | S2, S3, S7 | Private cut relation, Shape columns, Public layout | major | Incomplete | S6 calls `b_j` S4's padding column, but S4 uses `p` for stalls and `b` for borrows in a table limited to singles. S3's W is also single-only. | Specify First, Middle and Last deltas for PAD versus stall, cut_edge, endpoints, genesis flags, PC/register or hash reads, host degrees, send order and weights. Test both sides of Middle and price each variant. |
| J07 | S5 | S3, S4, S6, S7, S1 | Prime-field events vs cover counts and P6 inputs | major | Incomplete | [Report 11](notes/11-hiding-error.md) Part 2 and the ruling name two prime cover challenges. S5 rejects 0 and 1 on all four round coordinates for its two scaled endpoints, while S4 and S3 still say “both”. | State explicitly that this is a four-coordinate adaptation, cite S5 everywhere and give P6 the four supports and retry costs. Script a rejection at coordinates three and four. |
| J08 | S3 | S2, S4–S7 | Sizing vs sampled-row admission and references | minor | Compatible minima | S4 and S7 mention traces through 11, while S3 requires a floor of 16 after [E7](notes/E7-zk-recert.md), including 12–15. S4 points to S7 Admission matrix instead of Catalogue. | Cite S3 Sizing for the actual floor and S7 Catalogue for admission. Test 11, 12, 15 and 16. |
| J09 | S2, S4, S5, S6, S7 | S3 and peers | Public layout, BitZ, Flat continuations, Catalogue, Bytes | minor | Values agree, ownership does not | S3 repeats S7's IDs, prefix and nonce width, S4's W, S2's residual formula and order, S5's pad width, auxiliary offsets, rate and cap, and S6's local order and fill. S7 delegates exact fill to S6. | Import named counts and ordered inputs. Keep absolute mapping in S3 and the sole byte-level spacing rule in S7. S6 states the spacing bound. S5 supplies L, b, q and prime draws to the ledger, reversing S3's stated direction. |
| J10 | S3, S7 | S2, S4, S5, S6, S7 | Non-Goals, Common interface, Open points | minor | Stale | All five still describe S3 as pending or unwritten. S6 still calls the reservation single-snapshot, although S7 defines P_i with both sides. | Link the actual S3 sections and S7 Reserved package. Mark only the missing records, reviews and vectors pending. |
| J11 | S3 | S2, S4, S5, S6 | Lane geometry, Leaves vs hiding dependencies | minor | Wrong attribution | The consumers group the seed rule under report 11. S3 uses [report 12](notes/12-affine-fold-hiding.md)'s rounded formula. | Cite S3 by section and report 12 as unverified under P2/P9. Keep report 11 for the leaf policy and small-input observations. |
| J12 | S7 | S3, S4, S5, S6 | Registry, Sessions, BitZ, Reserved formats | check | Yes | No competing numeric assignments, model label or session domain found. S7's synthetic use of 128 for components is not an allocation. | Publish the real component mapping before enabling rows. |
| J13 | S1 pending | All | Combined hiding statement | check | Deferred | The six drafts consistently send component views to S1. | Keep the gate closed until one reviewed budget covers the whole horizon, including retries. |

For J05, S7 should give a per-site transcript table and explicitly exclude path hints from absorption as S3 requires. The existing `whir/challenge.rs::draw_positions` squeezes exactly `4Q` bytes and reads little-endian u32 words. Pin the next draw after an odd Q, a rejected matrix and a padded source.

### Adopted claims from [reports 11](notes/11-hiding-error.md) and [12](notes/12-affine-fold-hiding.md)

Both outside memos are **unverified**. The rows below track what the drafts adopted and what a reviewer would have to check. The tags apply to the claims even when the underlying engineering choice is settled.

| Item | Draft rule and source | Review status and obligation |
|---|---|---|
| Grinding | S7 Grinding, S2 Challenges, S5 Prime selection and S3 Bytes retain the least winner below `2^(g+7)` on every backend. S5 alone permits rollback for specified projection failures. | Unverified, report 11, P6. Match honest search, discarded trials, work, successful state and exhaustion. No random start. |
| Integer pads | S5 Integer pads and P6 inputs replace `b+128` with `b+136` before prime selection, including endpoint cells. | Unverified, report 11, P4/P6. Account for reduction conditional on the actual transcript, all sends and all invocations. |
| Covers | S2 excludes 0 and 1 on its first two residual coordinates, four attempts each. S5 excludes them on all four prime rounds, two windows each. | Unverified, report 11, P1/P4/P6. Resolve J07 and cover successful and exhausted sampling. |
| Tagged leaves | S7 Root spacing and private leaves binds nonce, role, side, object, event, level and position. S3 appends the last mask evaluation to the hashed tuple. There are no leaf salts. S6's state salt is separate. | Unverified, reports 11 and 12, P9 and P7 for reuse. State the conditional bound after the entire observed view, including repeated identities. |
| Seeds | S3 Lane geometry rounds `Q+k+[last]` up to a multiple of the least power of two at least k, per lane, with k at least three. Two-use pricing is provisional. | Unverified, report 12 §1.2, P2/P9. Check low seeds, overflow, final extra observation and joint views. See J11. |
| Out-of-domain answers | S3 Leaves draws two full-field points and an invertible matrix. There are two pad cells total per private root. Repeated points are allowed. | Unverified, reports 11 and 12 §1.3, P2/P6. Include adaptive sample timing, all attempts and separation. Freeze overflow placement in J01. |
| Proof nonce | S7 starts each private session instance with 16 fresh bytes, with separate independent commitment identities. A reused identity retains its nonce. Static preprocessing is public. | Unverified, report 11, P6/P9. Include the actual first squeeze, straddling roots, repeated commitments and nonce collisions. |
| Sampled levels only | S3 requires positive Q below n at every private level, including joins, and a combined bound for reuse. Advice and auxiliary search start at packed exponents 9 and 10 for small inputs. The first trace set uses the higher [E7](notes/E7-zk-recert.md) floor. | Unverified, report 11, P9/P6. Check every role and all padded sizes, not only the small examples. |
| Last-level base case | S3 Affine base case binds overflow and two scalars, draws the restricted pair, sends the masked length-D vector and one carry, reconstructs g before path verification and closes over K. | Unverified, report 12 §1.3, P2/P9 and compiled P6. Review the conditioned pair, joint observations and one-level case. J04 affects implementation. |

## Open points by what settles them

I split mixed bullets across categories. References below use each draft's Open points labels. Some requests now have a definition in another draft. Those entries identify the evidence still due.

**M2 impact.** [S1, Execution](../specs/zk-overview.md#execution) makes M2 a clear-compatible refactor. S2 Cost limits and S7 Timing tolerance **block the M2 exit** until unchanged paired runs establish a threshold. S7 Compatibility also requires the missing frozen [M2-0](notes/M2-0-baseline.md) test and table **before changing shared code**. That prerequisite is outside its Open points. Resolve J03 before freezing the M2-2 event interface. Keep the seed interface extensible for J02/J04 and the M2-4 request able to represent W01. The concrete WHIR fixtures, release proofs, final cap and later profiles below do not block starting M2-1.

### Measurements and reproducible checks

- **Clear baseline, S2 Cost limits and S7 Timing tolerance.** Import the original fixture, check the table hash and nonempty wire selection, then measure unchanged prove and verify variation separately on a quiet host. [M2-0](notes/M2-0-baseline.md) describes the procedure and explicitly did not run it. This is the M2 gate above.
- **Counts, S2 Exact sizes, S4 Exact counts and costs, S5 Measured costs.** Reconcile symbolic and recorded sends by field, intermediates, affine and product rows, pairs, residual widths, host degrees, integer ledger and actual bytes for each candidate. Report recording, weight evaluation, auxiliary commitment, joint opening and verifier work separately. Measure integrated routes against the plan.
- **Layout, S2 S3 layout and opening, S3 Rows and size policy, S4 S3 layout and schedule, S5 S3 acceptance, S7 S3 schedules and openings.** Generate component IDs, rows and work, byte and memory ceilings with the real counter. Sweep all levels and capacity changes. Publish ratios, failures, rank and smallest fit. Compare independent maps, final alignment, equation order, seeded bytes, weights, challenges, fixed-query lengths and final states. Reject malformed spans and exhaustive levels. Reconcile the 602-byte overrun at 22. S3 already supplies the denominator, tie rule and cutoff.
- **S3 Smaller traces, Joins and P3, Compiled hiding.** Compare dedicated small rows to the floor of 16 as a later optimization. Measure compatible widths including the static entrance. Freeze static and advice replay, retry bounds and independent vectors with S7. Run paired M5 and M8 costs. The small-row search can wait.
- **S2 Cross-spec fixtures and S7 Full transcript fixtures.** Record full independent tapes from concrete capacities, including aliases, shared ticks, intermediate blocks, S4's mixed advised case, cuts, fixed and sampled primes, inner-first and retry cases, exhaustion, every nonce and final state. Price all sites. Compare CPU and device winners before device enablement.
- **S4 Guest registration.** S7 now binds a unique convention. Require crossed-convention rejection for the same registration and key before enabling framed guests.
- **S5 and S7 Production pricing.** Regenerate the full frontier with actual permutation counts and S3 rational prices. Compare independent winners, charges and first failures for every [E5](notes/E5-bitz-planner.md) vector and role at the cap and one unit below. Publish the covered domain and refresh provisional vectors if the cap changes.
- **S6 Reserved formats, S3 opening and sizing, Joint cost, S3 Later roles, S7 Later profiles.** S7 supplies the package and root grammars. Freeze both flat variants through both seals and the first equality draw. Exercise both boundary uses, the independent certificate, packing, offsets, overlap and smallest sampled size. Measure both RAM encodings, Keccak segments, digest versus state table and full certificate costs together.
- **S6 Recursive release and S7 Later profiles.** Measure the largest admitted child frames in the actual guest. Generate padded root limits, fixtures for both branches and separate profile and aggregate bounds.

### Proof review

- **S2 Proofs and combined budget, S4 Release evidence, S5 Adaptive hiding and soundness.** Review P1 against the actual row order, masks and opening interface, P5 against the complete capacity and guest relation and P4 against the direct evaluator, free cells, power batch and two-block reduction.
- **S3 P2 and P9 review, Joins and P3, S7 S3 schedules and openings.** Review all six P2 statements, generalized projection, slack, conditioned base case, aggregate simulation, shared phases and lists, static entrance, correlated packing and unopened leaves. Repeat coverage for any new small schedule. Concrete rank tests do not settle these statements. Include the sample and leaf dependencies named in S2, S4 and S5.
- **S3 Later roles, S6 S3 opening and sizing, Joint cost and Release domain, S7 Later profiles.** Review P7/P9 jointly for both openings, exact seed and mask allowances, observations and overflow. Check state-digest binding and hiding. Generate and review each horizon's ledger including equality errors, every extra session and work ceilings.
- **S6 Recursive release and S7 Later profiles.** Require separate recursive soundness review, P8, approved guest and passing root certificate. Keep later cells closed. For every release use S7's current evidence records.

### Owner decisions after evidence

- **S3 Rows and size policy, S2 and S4 S3 layout, S5 S3 acceptance, S7 S3 schedules.** Approve a numeric private-fraction ceiling per shape and any measured exceptions to D10. The exception list starts empty. Report physical lifts separately so the owner can assess their frequency.
- **S5 and S7 Production pricing.** Confirm or revise the provisional 160,000 cap after the sweep, then freeze one model, label, frontier and set. The one-column rule is settled.
- **S6 Joint cost and Release domain, S3 Later roles, S7 Later profiles.** Choose the first state variant, digest salt length if applicable, performance thresholds and supported horizons from the comparisons and reviews. Expanding to public or unadvised runs requires separate program binding, role rules and fixtures. No expansion is required for the first profile.

### Unwritten overview

- **S1 and P6** must close S2 Proofs and combined budget, S3 Compiled hiding, S4 Release evidence, S5 Adaptive hiding and soundness, S6 Release domain and S7 Combined bound. Publish the versioned adaptive game, oracle access, proof and query budgets, invocation and chunk horizons, retries, aborts and exhaustion. Account once for seed expansion, nonce reuse and prediction, grinding work, duplex programming, sampler losses and all component views. Require a reviewed combined bound at each horizon before release.

## Review limits

I checked specification text, local source and the named investigation evidence. I reproduced the six S7 synthetic instance hashes and first draws using the repository's Python duplex, the mixed placement and execution digests, the extra mixed probes, proof-nonce vector, least nonce 5 and both spacing draws. These are codec probes. They do not exercise S3's full matrix or opening schedule.

I did not evaluate security arguments, verify the outside papers, rerun the investigation experiments, build Rust or Lean, benchmark hardware or generate release schedules or real ZK proofs. I checked the revised five drafts against R1 and the shared rules. The fresh exhaustive Rust citation check was for S3.

VERDICT: needs-fixes 3 7
