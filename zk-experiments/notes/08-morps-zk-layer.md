# MORPS: how the zero-knowledge layer is built

> 2026-12-22. Source survey of `idealgroup/MORPS` at `d0f48a960adf61e711a66d33efcdcd5e13c3c57b`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

The commit dates to 2026-12-09. The source tree was clean. I read files only. I ran no build and no test, so every test below is listed by name and purpose, not by result. This report describes the design. It does not judge its security.

Marks: **[V]** I read the cited code. **[D]** a doc, comment or test name says so, and I did not confirm it in code. **[I]** my inference. Paths are relative to the MORPS root. `path:NN` is a line number at the commit above.

## 0. Summary

The description we started from is right in outline. It needs five corrections.

| Starting description | What the code does |
|---|---|
| A pad on every sent element | Every element the interactive protocol sends after the commitment is `value + pad`. The commitment cap, its sample answers, the three landing values of the hidden system, and all messages of the PCS opening carry no pad. The opening hides its messages with masks inside the committed matrix. [V] |
| Checks compiled into one degree-2 hidden system | The checks become one sum `Σ_j (Uu)_j (Au)_j (Bu)_j = 0`. The `U` factor is public and `A`, `B` are hidden, so hidden degree is 2 and the sum-check integrand has degree 3. [V] |
| Two-phase ZK sum-check | Two ordinary sum-checks whose messages carry one-time pads. No random mask polynomial exists. Phase one has degree 3, phase two degree 2. Two extra committed random cells protect the values between them. [V] |
| 68 elements | Correct when `n_g = 12` and `n_y = 14`: 65 padded and 3 clear, 1,088 bytes. The general count is `3·n_g + 2·n_y + 4`. It excludes the public inputs, the pads and the opening. [V] |
| Orbit-form padded ring switch | Correct. The switch sends 127 values, each with its own committed pad, and one more committed cell cancels the total effect of the pads. [V] |

The system's own two checks are not compiled again. Because they are linear in the pads, they go straight into the PCS opening as linear constraints. That is where the recursion of "hide the check, then hide the check of the check" stops. [V]

## 1. Fields and commitment

MORPS uses one field, GF(2^128), for messages, challenges, code symbols and pads. It commits with a zero-knowledge Ligero: one matrix, one Merkle tree, no separate masking oracle.

- **Field.** Polynomial basis modulo `x^128 + x^7 + x^2 + x + 1`, stored as `{lo, hi}` (`morps-field/src/lib.rs:1`) [V].
- **Code.** Each matrix row is encoded by an additive NTT on a coset, with `K` message symbols and a `2^log_domain` codeword (`morps-pcs/src/ligero/commit.rs::encode_row`, `layout.rs::Layout`) [V]. A Merkle leaf is one column, and the commitment is a Merkle cap (`commit_from`, `:192`) [V].
- **Hiding.** `commit_from` draws all hiding material before it hashes. Each kind has its own labelled random stream [V]:

| Stream | What it fills | What it hides |
|---|---|---|
| `pcs.mask` (`:228`) | Two mask columns `Z1`, `Z2`. One cell of each is fixed so that `Σ Z1 = 0` and the odd-parity sum of `Z2` is 0 | The row-round messages |
| `pcs.pad` (`:265`) | 127 uniform cells `π_1..π_127`, plus `ζ = Σ π_j^(2^-j)` | The ring-switch message |
| `pcs.random_row` (`:283`) | One uniform row | The combined row `ū` and the column rounds |
| `pcs.query_pad` (`:296`) | `q` uniform message coefficients in every row | The opened columns and the sample answers |
| `pcs.salt` (`:314`) | 16 bytes for each leaf | Unopened leaves |

  `Layout::hiding` (`layout.rs:104`) sets `q` to the next power of two at or above `queries + 2·ν`, where `2^ν` is the row cube [V]. A hiding layout needs `ν ≥ 3` (`MIN_MASK_NU`) [V].
- **Randomness.** There is no RNG trait. `morps-hash/src/prg.rs::ProverSeed` holds 32 bytes and expands them with Keccak into labelled streams. It is neither `Clone` nor `Copy`, and prover entry points take it by value. Prover code never draws entropy: production callers pass bytes to `ProverSeed::from_bytes`, and tests pass `ProverSeed::pinned(i)`, which is public [V].

## 2. Pads

The prover draws all pads from one stream and commits them in the same matrix as the witness, before any challenge exists.

- **Drawing.** `morps-snark/src/pads/layout.rs::PadLayout::draw` reads the stream `level.pads` in this order: protocol pads `m`, system pads `h`, free cells `d_A`, `d_B` [V]. `pads/prove.rs::prove_with` (`:45`) packs them beside the witness bits and then commits [V].
- **Sending.** `morps-core/src/sym.rs::Padding` (`:1617`) adds the next pad to each outgoing element. `PadCursor` (`:1533`) numbers pads by position in the transcript. A message sent with `clear_message` claims its slots and draws no pad. Protocol provers compute the usual values and do not know about padding [V].
- **Counts.** Counts and layout depend only on the public shape. `CompiledShape::derived` (`pads/shape.rs:298`) records the verifier over a stream of zeros and counts the reads [V].
- **On the wire.** The proof carries `x = v + m` in place of `v`, at the same size. Pads never appear on the wire [V].
- **Placement.** Each pad takes one full 16-byte cell. `system.rs::ULayout::new` splits the pads into aligned power-of-two runs, so the verifier can evaluate each run as one equality tensor [V].

## 3. The compiled hidden system

MORPS runs its ordinary verifier code over a recording type, then compiles the recorded arithmetic into one sparse system.

**Recording.** Verifier code is generic over `morps-core/src/sym.rs::Domain` (`:1031`), whose values implement `Arith`. Running it at `Trace<Truth>` yields a hash-consed expression graph. A padded read becomes a hidden leaf `Truth(t)`, a committed cell becomes `Z(k)`, and a check is a call to `emit` [V].

**Compiling.** `morps-snark/src/system/compile/mod.rs::compile` (`:240`) runs these steps [V]:

1. `graph.rs::Graph::classify` assigns each node a hidden degree.
2. `pass.rs::run` (`:58`) weights check `i` by `eq(λ, i)` and pushes the weights backwards through the graph. It stops at products of two hidden linear forms.
3. `program.rs` holds the shared program that computes every public coefficient.
4. `write.rs::system` writes `U`, `A`, `B` as one matrix file named by its content hash.

The compiler returns a `CompileError` for hidden degree above 2, for a hidden input to an opaque function, and for some node shapes it does not support [V].

**The vector `u`.** The public half holds the program values `p` and the elements as sent, `x`. The hidden half holds the pads `m`, the committed cells `z` and the free cells `d`. A true value is written as columns `x_t + m_t`. The top index bit selects the half [V].

**Rows.** There are four kinds: a product row, a linear row whose `B` side is the constant one, two free rows, and empty padding [V]. The matrices are fixed for a shape and stored as sparse rows (`system.rs::Stack`, `:422`) [V].

**Size.** These figures are the expected values pinned in `morps-snark/tests/fixed_point.rs::s_census_is_pinned` (`:3790`) and `s2_census_is_pinned` (`:3797`). They are for MORPS's recursion proofs with one child (`S`) and two children (`S2`). I read the pins and did not run the tests. [V]

| | S | S2 |
|---|---:|---:|
| Rows used, of 4,096 (`n_g = 12`) | 3,076 | 3,571 |
| Product / linear terms | 1,611 / 1,463 | 1,986 / 1,583 |
| Columns (`n_y = 14`) | 16,384 | 16,384 |
| Public program outputs | 2,447 | 2,621 |
| Protocol pads + system pads | 2,076 + 65 | 2,487 + 65 |
| Committed block `z`, used / aligned | 215 / 256 | 476 / 512 |
| Nonzeros `U` / `A` / `B` | 3,649 / 5,237 / 5,519 | 4,197 / 6,190 / 6,494 |
| Message stream / whole proof, bytes | 54,880 / 87,320 | 69,680 / 107,112 |

The table in `docs/zk-pads.md` §12.6 has older, smaller figures (for example 2,967 rows and a 73,912-byte proof for `S`), and other sections of that doc have different ones again. Use the pins. The doc gives 34 checks at `S` and 52 at `S2` [D]. For a Keccak chain without recursion it gives about 1,537 rows and 1,232 program outputs [D].

**Matrix evaluation.** The verifier needs one evaluation of the stacked matrix. It asks for it through a leaf named `level.matrix_mle`. A native verifier evaluates the sparse matrix directly. A recursive verifier defers the evaluation to an accumulator (`morps-sumcheck::accumulate`) [V for the leaf call, D for the deferral].

## 4. The proof of the system

`morps-snark/src/system.rs::prove` (`:530`) calls `phase_one` (`:537`) and `phase_two` (`:557`). `system.rs::verify` (`:683`) mirrors both. No new commitment is made. [V]

| Step | Sent | Hidden by |
|---|---|---|
| 1. Verifier draws `λ`. Both sides compute `p` | nothing | |
| 2. Phase one: `Σ_j (Uu)(Au)(Bu) = 0`, `n_g` rounds | `[c0, c2, c3]` each round | One pad for each coefficient |
| 3. Landing: the three factors at `r_x` | `[q, a, b]` | `q` is public. Free cells `d_A`, `d_B` randomize `a` and `b` |
| 4. Verifier draws `g` (two elements), which batches the three factors | nothing | |
| 5. Phase two: `n_y` rounds over the columns | `[c0, c2]` each round | One pad for each coefficient |
| 6. Hidden half of `u` at the final point | `y_hid` | One pad |

- **Omitted coefficient.** `c1` is not sent. The verifier recovers it from the running claim [V].
- **Free cells.** Each is a uniform committed cell that appears in one otherwise empty row, so it shifts `a` or `b` without changing the sum [V].
- **Final checks.** The verifier emits two relations. `K1` says the phase-one chain ends at `q·a·b`. `K2` says the phase-two chain ends at the matrix value times `u` at the final point. `morps-core/src/relate.rs::relate` rewrites each as a public constant plus public coefficients on pads, and it rejects a product of two padded values [V].
- **Public half of `u`.** The verifier evaluates it itself from `p` and `x`, through `CoeffMle` and `SentMle` [V].
- **Added size.** `ULayout::slots` (`:324`) gives `3·n_g + 3 + 2·n_y + 1 = 68` elements, 1,088 bytes [V]. The hidden system also adds 65 pads and 2 free cells to the commitment, next to the roughly 2,000 to 2,500 protocol pads [V].
- **Total cost of hiding.** Pinned proof sizes for the hiding and clear modes differ by 8,640 bytes at `S` (87,320 against 78,680) and 6,480 bytes at `S2` (107,112 against 100,632) [V]. The clear mode still runs the 68-element system, so this difference covers the hiding commitment and opening, not the system [I]. The two modes also have slightly different shapes [V].

## 5. The opening

One opening of one commitment proves every remaining claim. The hiding mode sends no extra kind of message. It opens a matrix with more rows and columns, with a longer `ū`.

**Tying a hidden value to the witness and pads.** The claim "the witness, weighted by `w`, equals the hidden value `v`" becomes `⟨witness, w⟩ + pad = x`, where `x = v + pad` is the element sent. Witness and pad are in the same matrix, so this is one linear constraint with a public right-hand side [V].

`morps-snark/src/pads/batch.rs::opening_batch` (`:30`) builds these constraints in order [V]:

1. The witness evaluation claim, plus its pad.
2. One claim for each statement claim on the committed block, plus its pad.
3. `K1`.
4. `K2`.
5. The hidden half of `u` at the final point, plus the pad of `y_hid`.

`morps-pcs/src/ligero/protocol/batch.rs::MaskConstraints` appends three constraints with value zero: the pad block with `ζ`, `Σ Z1 = 0`, and the parity sum of `Z2`. `batch_coefficients` combines all constraints with equality-polynomial weights at the point `(λ, λ^2, λ^4, ...)` of one challenge `λ`, which is separate from the compiler's `λ`. The pad-block constraint keeps coefficient one, because `ζ` is committed before that challenge [V].

**Sequence.** `protocol/open.rs::prove_committed` (`:514`) and `protocol/verify.rs::{verify_row_half (:103), verify_query_half (:333)}` run it: the ring-switch message, `ν` row rounds with two out-of-domain samples each, `ū` in the clear, `ν_c` column rounds, grinding, then column queries. The prover runs at the `Plain` sink, so no pad is added to opening messages [V].

## 6. The orbit-form ring switch

The witness is bits packed 128 to a cell, while claims are over GF(2^128). The ring switch turns a claim on bits into a claim on whole cells. Pads are whole cells already and do not go through the bit conversion.

In plain terms:

1. Any weight on the bits of a cell can be written as 128 weights on the cell, one for each repeated squaring (Frobenius power). MORPS calls these the orbit weights [D for the identity, V for the code that uses it].
2. The prover sends 127 sums `t_1..t_127`, one for each orbit weight except the first. The first is already linear in the cell and stays in the residual claim (`open.rs::orbit_for`, `:20`) [V].
3. Each `t_i` has its own uniform committed pad `π_i` added to it [V].
4. The verifier computes `Σ t_i^(2^-i)` with a chain of additions and squarings (`morps-artifact/src/leaf.rs::orbit_check`, `:314`). It adds this to the batched claim [V].
5. The pads change that sum by exactly `Σ π_i^(2^-i)`, which is the committed cell `ζ`. The zero-valued mask constraint removes it [V].

The switch runs once for the whole batch, whatever the weights are. `docs/zk-lincheck.md` §3.1 relates it to the usual 128-by-128 bit-matrix form by an invertible linear map [D]. Code: `morps-pcs/src/ligero/{commit.rs, constraints.rs, mu.rs, twist.rs}` and `protocol/`, plus `morps-artifact/src/leaf.rs`.

## 7. Code structure

The mode is a type parameter, and one body of code serves both modes. No Cargo feature selects zero knowledge. [V]

- `morps-artifact/src/mode.rs` defines `Pads` and `Clear` for the proof, and `Hiding` and `Plain` for the PCS. `Pads` implies `Hiding` [V].
- `Clear` runs the same schedule and the same system with zero pads and an unmasked matrix. It is not a cheaper protocol without the system [V].
- `morps-pcs/tests/mode_stays_at_the_boundary.rs` keeps mode names out of the PCS bodies, which look only at whether the layout has a mask region [D].

**Dependencies** (from the `Cargo.toml` files [V]): `morps-core` is at the bottom. `morps-sumcheck` and `morps-artifact` depend on it. `morps-pcs` depends on all three. `morps-snark` depends on those and on `morps-iop`. The ZK layer depends on the plain protocol, not the reverse. This requires the plain protocol code to be generic over `Domain` and `Sinks`.

| Part | Lines, without separate test files | Test lines |
|---|---:|---:|
| Compiler, `morps-snark/src/system/compile/` | 1,342 | 213 |
| System prover and verifier, `morps-snark/src/system.rs` | 718 | 713 |
| Pads and driver, `morps-snark/src/pads/` | 1,614 | 890 |
| Domains and pads, `morps-core/src/sym.rs` | 1,866 (tests included) | |
| Recorder, `morps-core/src/trace.rs` | 1,986 | |
| Linear relations, `morps-core/src/relate.rs` | 118 | |
| Tape format, `morps-core/src/artifact.rs` | 2,347 | |
| Commitment and layout, `morps-pcs/src/ligero/{commit,layout}.rs` | 1,215 | 578 |
| Opening, `morps-pcs/src/ligero/protocol/{open,verify,source,batch,beep}.rs` | 1,906 | 1,852 |
| Weight evaluation, `morps-pcs/src/ligero/{mu,twist,constraints}.rs` | 1,887 | |
| PCS entry, `morps-pcs/src/zk.rs` | 587 | 1,290 |
| Prover seed, `morps-hash/src/prg.rs` | 182 (tests included) | |

**Tests.** Purposes below are taken from names, except where the body is quoted elsewhere in this report [D].

| Location | Examples | What they check |
|---|---|---|
| `system/compile/tests.rs` | `the_gate_sum_is_the_batch`, `each_check_moves_the_sum`, `the_compile_refuses_what_it_cannot_compile` | The compiled sum equals the batch of checks, and bad inputs are refused |
| `system/tests.rs` | `honest_padded_runs_verify`, `every_tampered_element_is_refused`, `every_sent_element_looks_uniform`, `the_simulated_transcript_is_accepted`, `choosing_the_free_cell_after_r_x_is_refused` | Completeness, tampering, and transcript distribution |
| `pads/tests.rs` | `the_compiled_verdict_is_the_textbook_one_*`, `every_sent_element_has_its_own_pad`, `the_layouts_zero_knowledge_facts_hold_and_a_broken_one_is_reported` | Agreement with an uncompiled verifier, one pad for each element, layout facts |
| `ligero/commit/tests.rs` | `mask_constraints_hold`, `salts_hide_identical_witnesses`, `the_padding_subcode_hides_the_queries_at_the_new_offset` | Mask cells, salts and query padding |
| `ligero/protocol/tests.rs` | `the_mask_block_has_full_rank`, `isolation_rejects_mask_touching_source`, `tampered_messages_are_rejected` | Mask rank, separation of masks from witness claims, tampering |
| `zk/tests.rs` | `zk_commit_is_hiding`, `the_orbit_message_is_uniform`, `a_proof_shaped_batch_opens_in_both_modes` | Opening round trips in both modes |

## 8. Portability to Binary Jolt

The system prover and verifier move best. The compiler design is reusable, but it needs a recordable verifier and it covers only GF(2^128) checks. The Ligero commitment and opening do not move to WHIR as code. Every estimate here is [I].

I did not read Binary Jolt's code in depth. Facts about it come from sibling reports [01 on the PIOP](01-bj-piop-surface.md) and [02 on commitments](02-bj-pcs-surface.md), which I searched and did not verify.

| Component | Generic or MORPS-specific | Estimated lines | Verdict |
|---|---|---|---|
| Recorder and compiler | The algorithm works for any verifier that can run over a recording type with hidden degree at most 2. The code depends on MORPS's tape and matrix file formats | 1,500 to 2,500 including a small recorder | Reuse the design, port selected code |
| System prover and verifier | Depends only on field, transcript and sparse matrix. The result `Landed` names no PCS | 700 to 1,000 | Port |
| Pad sink, pad layout and `relate` | The sink and `relate` are small and generic. The layout follows MORPS's grid | 500 to 900 | Port the first two, rewrite the layout |
| Hiding commitment | Seed streams, salts and query padding are general ideas. Mask columns, random row and pad block assume a one-matrix Ligero | 600 to 1,200, plus GPU work | Redesign for WHIR |
| ZK opening | The orbit pads with `ζ` are a general idea. The row-round and `ū` masking are Ligero-specific | 1,000 to 2,000, plus GPU work | Redesign for WHIR |

Points that decide the cost:

1. **Non-binary checks.** The compiler works over GF(2^128) only [V]. Report 01 lists Binary Jolt rounds over a runtime prime field `F_q` (BitZ). Those checks need another treatment, or an encoding whose cost is unknown.
2. **Recording.** Every hidden check must run through code generic over the value type, with public inputs to every opaque function. Report 01 finds the shared GF(2^128) sum-check driver close to this, and the `F_q` and Keccak drivers further away.
3. **Hidden degree.** A final check that multiplies three or more hidden values does not compile directly. Report 01 lists such products, for example up to 12 digits. Each needs extra committed intermediate values, or sent-and-padded ones.
4. **Matrix evaluation.** Without recursion, the verifier evaluates the sparse matrix itself. At MORPS's sizes that is about 14,400 to 16,900 nonzeros. Binary Jolt's size is unknown until its checks are counted.
5. **One commitment.** MORPS relies on witness and pads being in one matrix. Report 02 says Binary Jolt opens its trace, auxiliary and advice commitments separately, and that no current opening proves a constraint across them.
6. **General linear constraints.** The opening must accept weights on whole pad cells and sparse pad coefficients. Report 02 finds the WHIR verifier ready for an arbitrary weight, and the prover limited to a closed set of weight kinds.
7. **Several oracles.** WHIR commits to new folded codewords as it goes. Each one that is queried needs its own hiding, while MORPS hides one codeword once.

**Licence.** `LICENSE` is MIT, copyright 2026 by the MORPS author [V]. The README says that the vendored `morps-ntt` and the field kernel in `morps-field` are Apache-2.0 OR MIT [D]. Copied code must keep the MIT copyright and permission notice. Binary Jolt has `LICENSE-APACHE`, `LICENSE-MIT` and `THIRD_PARTY_NOTICES.md` at its root, so there is a place for the notice.

## 9. Claims in the documentation

The docs give paper proofs for the pads, the system and the opening. They treat the correctness of the compiler as an assumption.

| Topic | Status given in the docs | Where |
|---|---|---|
| Zero knowledge of the padded protocol | Lemma Z and Theorem Z, honest-verifier statistical, distance at most `2n_g/2^128 + (2ν²+2)/2^128` | `docs/zk-pads.md` §13.2 |
| Zero knowledge of the opening | Marked proved, with a simulator, distance at most `(2ν²+2)/2^128` | `docs/zk-lincheck.md` §4.1 to §4.5, §8 |
| Conditions on the layout | D1 to D7, including enough query padding and `ν ≥ 3` | `docs/zk-lincheck.md` §5 |
| Soundness | Theorem S, which assumes A1 to A6 of `docs/accumulation-soundness.md` and Assumption C | `docs/zk-pads.md` §13.3 |
| Assumption C, the compiler preserves the checks | Assumed. The doc says a port of the compiler was machine-checked outside this repository | `docs/zk-pads.md` §13.4 |
| Opening's handling of `K1`, `K2` | Assumed in the machine-checked work, not modelled there | `docs/zk-pads.md` §13.4 |
| Lemma Z and Theorem Z in a proof assistant | Not done, listed as optional | `docs/zk-pads.md` §13.4 |
| Hypotheses of the joint-distribution lemma checked whole on a tiny layout | "not in code" | `docs/zk-lincheck.md` §8 |
| Layered evaluation of the public program | Modelled, not built | `docs/zk-pads.md` §12.7 |
| Fallback that packs several checks into a row | Not built | `docs/zk-pads.md` §4.2 |
| Open items | Native verifier cost, row headroom at `S2`, ragged pad runs, schedule digest, and others | `docs/zk-pads.md` §12.6, §14 |

`docs/zk-pads.md` §13.5 also explains a design limit: a later proof cannot commit to the public program values `p` on behalf of this one, because they would then be chosen after the challenges.

## 10. Not checked

- I ran no build, test or benchmark. Pinned sizes are what the tests expect.
- I did not read `morps-sumcheck::accumulate`, `morps-iop`, `morps-decider`, most of `morps-core/src/{trace,artifact,channel}.rs`, or `morps-snark/src/wiring/padded`, which is the recursive verifier's view of padded proofs.
- I read parts of `morps-pcs/src/ligero/{mu,constraints,layout}.rs` and `protocol/{source,beep}.rs`, and not `twist.rs`, `protocol/reference.rs` or `protocol/mask_rank.rs`.
- I did not read `docs/beep-opening.md`, which covers the sampling step, or `docs/accumulation-soundness.md`, which states A1 to A6.
- I did not check the proofs in the docs, or look for the external machine-checked work.
- I did not confirm which production caller supplies operating-system entropy to `ProverSeed::from_bytes`.
- I did not compare MORPS's field layout with `jolt-field`, or estimate the size of a compiled system for Binary Jolt.
