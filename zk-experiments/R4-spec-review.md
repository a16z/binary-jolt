# Fourth engineering review of the seven ZK specs

**Ready for the owner to read as one design.** The seven drafts follow the rulings on [R3](R3-spec-review.md). Both transcript blockers and all four major findings are resolved. I found no new blocker or major. One abbreviated checklist could be clearer.

**[M2-0](notes/M2-0-baseline.md) can start.** No unresolved spec choice blocks the first verifier slice. Before M2-1, S1 *Execution* and S7 *Compatibility* require the frozen baseline and separate proving and verification tolerances from unchanged paired runs. This branch still lacks `compatibility.rs` and `compatibility.golden` in `crates/binary-jolt-prover/tests/proof_golden/`. The M2-0 report says it did not measure timing. The event and seed rules are now consistent for M2-2 and M2-3.

## R3 follow-up

| ID | Status | Deciding sections and cross-check |
|---|---|---|
| R01 | resolved | S3 *Leaves, commitments and sessions* and *Flat continuations and a later root* defer to S7 *Seed streams and grinding*. A send uses its expanded event number. A tree uses its commitment number in the creating session. S7 *Seed replay* inserts skips and reuses the boundary identity without advancing either consumer's commitment counter. |
| R02 | resolved | S7 *Events, randomness and grinding* gives each new nonempty vector one label, one ordinal and a frame per field. S2 *One residual zero-check* sends one width-three `(a,b,c)`. S4 *Shape columns and check order* gives widths and lane order for a single exit per host, with no event for an empty exit. S5 *Prime-field events* sends one width-two `(a,d)` before the batch grind and theta. All three require next-draw fixtures. |
| R03 | resolved | S3 *BitZ and source selection* and *Catalogue and certification* agree with S7 *Catalogue and generators*. The key fixes the ID, geometry, entrance and root. The opening row selects mode and count. Both specs test two horizons and reject an altered entrance. |
| R04 | resolved | S1 *Execution*, S4 *Private halt and advice* and S7 *Policy and certification* isolate M5-9 under experimental policy. The test verifier absorbs `Tag(shape)` then the separate PC word at the endpoint before the bytecode draws. The PC stays outside proof bytes. Release requires M6-7. |
| R05 | resolved | S4 *Private halt and advice* and *Shape columns and check order* require all prefix bits set across the wrapper, the four common checks and then `1−z=0`. S6 Part B *Private frame* and S7 *Reserved package and last-node formats* use a base chunk count first. The guest checks lengths and fill. Both branches and crossed conventions have rejection tests specified. The root remains disabled. |
| R06 | resolved | S1 *Combined hiding statement*, Budgets, delegates the word to S7 *Policy and certification*. It is 1 for a bare Single, the certified limit for an advised Single or package, and B for the last node. Smaller declarations leave it unchanged. S7 includes the P6 record digest in the profile and the approval. |
| N01 | resolved | S2–S7 link their P6 inputs to S1 *Combined hiding statement*. S1 *Shared interfaces* and the component references now distinguish S3 *Opening event order*, S7 *Opening sites* and S7 *Seed streams and grinding*. |
| N02 | resolved | S1 *Public and private values*, *Non-Goals*, *Proof assembly* and the P6 opening row agree with S4 *Leak table*, S6 Parts A and B and S3 *Opening event order*. They distinguish visible messages from private inputs, caller-pinned PCs from witness choices, child advice from outer advice, and binding from later checking. The exhaustive-query ban applies to private trees. |
| N03 | resolved | S1 *Invariants*, *Shared interfaces*, *Admission and compatibility* and P6 use the component rules. S5 *Integer pads* supplies `J_bits` to S3 *Public layout*. S1 and S3 use S5's local B for the pad range and import the restricted supports. |
| N04 | resolved | S1 *Performance* matches [report 11](notes/11-%6E%65%6F%6E-hiding-error.md)'s historical estimates of 5.8–11.0 KiB for the core and 5.8–11.1 KiB including the optional nonce with unsalted leaves. |
| N05 | resolved | S1 *Acceptance Criteria* checks the next draw only on continuation and forbids another squeeze on terminal exhaustion. *Proof obligations* and *Execution* give the [reviewer order](../specs/zk-overview.md#proof-obligations) and separate S7 release approvals. |
| N06 | resolved | S6 *Boundary PC and register choices* tests depth 12 with two segments and depth 24 with one. S4 *Hash reads* identifies the statement, schedule, cache and observation changes. S2 *Order of events* retains S7's inherited frames at both depths. |

## Earlier findings

| ID | Status | Result |
|---|---|---|
| W02 | resolved | S3 *Static input* and S7 *Component map* now distinguish the reusable entrance from the row's queries. R03 closes the last gap. |
| J04 | resolved | S3 *Two permits* and S7 *Seed streams and grinding* agree on the creating root for both boundary blocks and the last tree's base mask. R01 removes the competing ordinal rule. |
| X09 | resolved | S2 *Order of events*, S4 *Shape columns and check order*, S5 *Prime-field events* and S7 *Events, randomness and grinding* now determine the disputed events and framing. S7 *Open points* still requires full seeded replay on real schedules. |
| X14 | partly | S1 *Combined hiding statement* and S7 *Policy and certification* specify the game and how to bind its limits. The owner's metric and horizons, combined calculation and independent review remain open. |
| X18 | partly | S3 *Opening event order* and *Flat continuations and a later root* agree with S6 *Opening schedule and cut certificate* and S7 *Opening sites*. Only generated schedules, independent replay and joint review of the two uses remain outstanding. |

## Revision checks

**Minor.** S6 *Certified continuation profiles*, Review records, lists the profile and proof revision digests but omits the separate P6 record digest now required by S7 *Policy and certification*. S6 explicitly imports S7, so the rule is unambiguous. Add the P6 digest to the checklist or use the S7 list directly.

I compared the seven changes from `f172d37e973` through `97534bab3ba`. I found no competing name, width, order or byte count. All 550 local Markdown links resolved, including 454 with anchors. I checked the changed references against their destination text and found no misplaced link.

I reproduced S7's two send probes at event numbers 1 and 4, all three isolated stage-vector windows (16, 16 and 40 bytes) and all four 216-byte profile preimages and their SHA3-256 digests. These checks used the repository's Python duplex and Python's standard hash functions. I did not run full proof fixtures or benchmarks, check external links or assess security arguments.

## Open points

The [merged list in R3](R3-spec-review.md#remaining-open-points) stands. S5, S6 and S7 now cite the written P6 game and leave its calculation and approvals pending. That work was already on the list.

VERDICT: ready
