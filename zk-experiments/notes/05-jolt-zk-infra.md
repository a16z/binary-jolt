# Upstream Jolt ZK infrastructure and how Binary Jolt can build on it

> 2026-12-22. Comparison of Binary Jolt `dcd01151f8` with `a16z/jolt` at `5ab378ef9`, `853ab6046` and `58ef3054b`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

I read code, PR text and git history only. I built and ran nothing. Where I report test results, the PR authors claim them. Judgments that rest on my reading and not on a stated fact are marked **[my analysis]**.

## Conclusions

1. **The reusable part of Whiteout is already in the branch Binary Jolt depends on.** The masking front end (`jolt-zk::masking`) merged to main, and `extension-points` contains it, nearly byte for byte. Binary Jolt does not have to wait for any Whiteout PR.
2. **Binary Jolt's deferred constraint list is the affine subset of Whiteout's `ResidualRelation`.** `AffineRow` and the relation type fit. The way each protocol produces its rows does not: Whiteout puts one pad on every sent element and defers every check; Binary Jolt masks each sum-check with a structured polynomial, checks most rounds in the clear, and defers only the ends.
3. **Upstream has no code for four things Binary Jolt needs:** the ZOOK mask polynomial, covers, a ZK opening for a hash-based commitment, and hiding Merkle leaves. BlindFold needs a homomorphic commitment, and `MaskedGroupOpening` has Akita's shape.
4. **The conflicts between `extension-points` and Whiteout are almost all conflicts with main.** Merging main gives 29 conflicting files; merging pr/2657 or pr/2659 gives 33. None is in `jolt-zk`.
5. **Recommendation:** keep depending on `extension-points`, add `jolt-zk` as a direct dependency, and write the ZOOK layer and the ZK WHIR opening in Binary Jolt's crates. Do not create a long-lived `binary-jolt-zk` branch in jolt and do not merge the Whiteout stack.

## References used

| Short name | Repository and ref | Head |
|---|---|---|
| main | `a16z/jolt`, main | 5ab378ef9, 2026-12-22 |
| ext | `a16z/jolt`, extension-points | 853ab6046, 2026-12-18 |
| WO | `a16z/jolt`, PR #2659 | 58ef3054b, 2026-12-21 |
| BJ | Binary Jolt | dcd01151f8 |
| ZK spec | the earlier ZK draft | proposed 2026-12-15 |

Paths below are relative to the named repository at the listed commit. In crate tables, `src/` starts in `crates/<crate>/`. BJ's `Cargo.lock` pins ext at 853ab6046.

---

## 1. ZK infrastructure on `upstream/main`

Main holds two generations. BlindFold is the one that runs in production. The masking front end is merged but nothing on main implements its back end.

### 1.1 BlindFold: committed rounds plus a folded R1CS

The prover commits each round polynomial and each claim row with Pedersen. The verifier's checks become an R1CS, which BlindFold proves by folding the instance with a random satisfying one (Nova style), then Spartan sum-checks and Hyrax-style openings.

| Crate | Evidence (main) | What it does | Assumes |
|---|---|---|---|
| jolt-zk | `crates/jolt-zk/src/protocol.rs:14` `BlindFoldProtocol<F: JoltField, Com>`; `:107`, `:240`, `:567` require `Com: HomomorphicCommitment<F>`; `prove.rs:153`, `prove.rs:178`; `relaxed.rs:7`, `:35`, `:98`; `verify.rs:46` | Builds, folds, proves and verifies the relaxed R1CS | Homomorphic vector commitment, R1CS of the verifier, Nova folding |
| jolt-crypto | `src/commitment.rs:116` `VectorCommitment`, `:332` `HomomorphicCommitment`; `src/ec/pedersen.rs:44` | Pedersen over `JoltGroup` | An elliptic-curve group whose scalar field is the proof field |
| jolt-sumcheck | `src/committed.rs`, `src/r1cs.rs` (features `committed`, `r1cs`) | Committed round proofs, and the R1CS rows of a sum-check | `VectorCommitment` |
| jolt-claims | `src/r1cs.rs:21`, `:174`, `:209` | Lowers claim expressions to R1CS | R1CS builder |
| jolt-openings | `src/schemes.rs:402` `VerifierZkOpeningScheme`, `:427` `ZkOpeningScheme`, `:454`, `:542` `ZkBatchOpeningScheme`; implementation for `HomomorphicBatch` at `:575` | An opening that returns a *hiding commitment* to the evaluation, with its blind | The later protocol consumes the evaluation inside a commitment. The batch implementation needs `AdditivelyHomomorphic`; Dory supplies it |
| jolt-verifier | `src/stages/zk/blindfold/*`, `stages/zk/{committed,inputs,outputs}.rs`; `src/config.rs:45` `ZkConfig`, `:70` `for_zk`; `src/proof.rs:311` `JoltProofClaims` | Per-stage R1CS builders, mode word, clear or ZK claims | Dory; `config.rs:31` rejects `akita` with `zk` at compile time |
| jolt-verifier-derive | `src/lib.rs:751` generates `verify_zk` | Reads committed rounds | Committed rounds |
| jolt-prover | `src/recorder.rs:52` `ProofMode`; `src/blindfold.rs` | Chooses the clear or committed recorder by Cargo feature | `lib.rs:39` rejects `akita` with `zk` |

**None of this fits Binary Jolt.** GF(2^128) is not the scalar field of a usable group here, and a Merkle root is not homomorphic.

### 1.2 The masking front end

Merged as #2294, #2340, #2342, #2395, #2551, #2552, #2554 and #2555, on seams from #2292, #2334, #2335, #2336, #2341 and #2405. `crates/jolt-zk/src/lib.rs` leaves `masking` and `secret` outside the `blindfold` feature, so using them pulls in no curve code.

All paths are in `crates/jolt-zk/src/masking/`. The six files `opening`, `mod`, `residual`, `pads`, `channels` and `backend` are identical on main and ext.

| Item | Location | Purpose | Bounds |
|---|---|---|---|
| `ResidualVar`, `AffineRow<F>`, `ProductRow`, `ResidualRelation<F>`, `ResidualRows` | `residual.rs:14`, `:40`, `:213`, `:246`, `:301` | "These hidden cells satisfy these rows" | `F: Field`; no group, commitment scheme or characteristic assumption |
| `ZkBackend<F>`, `ZkBackendProver<F>` | `backend.rs:161`, `:257` | Commit the pads, then prove the relation | Commitment scheme abstract. No implementation on main |
| `PadLayout`, `MaskedMessages`, `CommittedPads` | `pads.rs:28`, `:132`, `:447` | Pad vector, tape of masked values and nonces, bounded decoding, wiped secrets | `Field` |
| `MaskedVerifier`, `MaskedProver`, `MaskedSession` | `channels.rs:135`, `:224`, `:300` | Send and receive masked values; check that every pad and tape entry is used | `Field + Encoding` |
| `MaskingRecorder` | `recorder.rs:38`; `SumcheckRecorder` impl at `:68` | Turns the ordinary batch driver into a masked one | same |
| `lower_factored`, `RoundFormat`, `sumcheck_rows`, `RowsDomain` | `lowering.rs:628`, `:742`, `:780`, `:267` | Turns symbolic claims and masked rounds into rows | `Field` |
| `MaskedGroupOpening<F>` | `opening.rs:71` | Masked group opening for Akita | Lattice-shaped; see 2.4 |

Supporting seams outside jolt-zk (ext line numbers):

- `crates/jolt-sumcheck/src/recorder.rs:55`, trait `SumcheckRecorder<F>`.
- `crates/jolt-sumcheck/src/single/prover.rs:7` and `single/channels.rs:18`, the prover and verifier round channels.
- `crates/jolt-sumcheck/src/schedule.rs:16`, `DegreeSchedule`: one public degree per round.
- `crates/jolt-sumcheck/src/masked.rs:209`, `receive_masked_rounds`.
- `crates/jolt-transcript/src/claim_domain.rs:25`, `ClaimDomain<F>`: write a check once and run it on clear values or as rows.
- `crates/jolt-transcript/src/private.rs:32`, `PrivateChannel`: marks which absorbs depend on the witness.
- `crates/jolt-transcript/src/shape.rs:52`, `ShapeTranscript`: replays the verifier without a proof to count messages.
- `crates/jolt-transcript/src/transcript.rs:249`, `CheckedTranscript`: a marker that stops `ShapeTranscript` from accepting a proof.

---

## 2. Whiteout (#2603 and its parts)

### 2.1 Design

**What is masked.** Every private field message `m` goes out as `m̂ = m + p`: all compressed round coefficients, all coefficients of the uni-skip rounds, and all output claims (WO `specs/whiteout-masking.md`, "Pad accounting"). Static aliases take no pad.

**What is committed.** The prover commits the whole pad vector `p` before the first challenge. The vector includes auxiliary slots for intermediate products.

**How checks on hidden values are discharged.** The verifier runs no stage check in the clear. It records each `m̂` with its pad index, draws the challenges, then replays the stages in a domain that emits rows. A linear check gives an affine row in `p`. A product of hidden values gives a product row. Together they form the `ResidualRelation`.

**How the opening becomes ZK for Akita.** Akita's fold messages are masked in the same way up to a chosen cut. The rows of that prefix and of the Jolt stages join one relation over the pads and the witness at the cut. An Akita-specific tail (a Σ-protocol plus a response proof) proves it. If a fold overflows or sampling runs out of attempts, the prover discards the attempt and restarts from stage 0 with fresh randomness (`specs/whiteout-vm.md`, "Final opening and retries").

**How the pad count is fixed.** `prepare_verifier` replays the masked verifier on synthetic messages and counts pads, so the count depends only on the public shape.

### 2.2 Layout and size

| PR | Adds | Size against main |
|---|---|---|
| #2656 | Akita group openings: `crates/jolt-akita-verifier/src/zk/*`, `crates/jolt-akita/src/zk/*`, schedule bundles | +7,982/−741, 73 files |
| #2657 | VM integration: `crates/jolt-verifier/src/stages/zk/akita_zk/{verify,replay,residual,groups}.rs`, `crates/jolt-prover/src/akita/zk/*`, derive output `verify_masked`, `ZkConfig::Whiteout` | +14,874/−1,721, 154 files (cumulative) |
| #2659 | Rest of the stack | +21,206/−1,850, 181 files (cumulative) |
| #2603 | Umbrella and paper reference | +19,110/−1,176, 153 files |

In `jolt-zk` and `jolt-sumcheck`, WO changes only four files relative to main: `lowering.rs` (125 lines touched), `opening.rs` (36), `mod.rs` (4) and `jolt-sumcheck/src/masked.rs` (4). It changes nothing in `jolt-transcript`, `jolt-claims` or `jolt-openings`.

### 2.3 Generic seams and where they stop being generic

| Seam | Location (WO) | Generic? |
|---|---|---|
| Mode word | `crates/jolt-verifier/src/config.rs`: Transparent 0, BlindFold 1, Whiteout 2 | No. Chosen by Cargo features `akita` and `zk` |
| Prover mode | `crates/jolt-prover/src/recorder.rs:59` `ProofMode`, `:114` `with_recorder` | The pattern is. The type needs `VectorCommitment` and `cfg` branches |
| Masked stage verifier | `crates/jolt-verifier-derive/src/lib.rs`, `verify_masked` | No. It names `stages::zk::akita_zk` and is gated on `akita` and `zk` |
| Stage residual builder | `crates/jolt-verifier/src/stages/zk/akita_zk/residual.rs:53` `JoltResidual` | Partly. Keyed by Jolt's `ComposedOpeningId` |
| Batch padding | `residual.rs:163`, `F::pow2(padding)` | **No.** `pow2` is `(1+1)^k` (`crates/jolt-algebra/src/algebra.rs:115`), which is zero in characteristic 2 for `k > 0` |
| Round lowering | `lowering.rs:808` `lower_sumcheck` | Yes |

The padding item is a correctness issue, not a missing optimization. `push_batch` scales inputs for constant extension and gives outputs no padding scale. Binary fields use zero extension, where the output carries `member_output_scale` (ext `crates/jolt-sumcheck/src/batch.rs:227`). Reusing `push_batch` over GF(2^128) would drop the input claim of every short member.

### 2.4 The Akita opening trait

`MaskedGroupOpening` (`opening.rs:71`) exposes a prefix, a cut, one-shot fold digits, group shapes with bounded or full-field dense sources, and a spongefish `VerifierState`. These describe Akita's fold, not a general ZK opening. WHIR has no counterpart to the cut or the tail.

### 2.5 Tests

- `crates/jolt-prover/tests/akita_zk_e2e.rs:326` tampers with the salt, pad commitment, argument bytes, header, output and tape.
- `:462` compares private-advice proofs: salts and pads differ, tape length does not depend on the witness, and low bits are balanced. This is a smoke test, not a proof of zero knowledge.
- `:288` checks that the ZK verifier rejects a clear payload.
- `crates/jolt-verifier/tests/` holds `fs_inventory`, `statistical_independence`, a tamper manifest and `fs_attacks`.
- `specs/whiteout-masking.md` proposes two useful structural tests: every pad has a nonzero coefficient in some row, and shifting any decoded value breaks the relation.

### 2.6 Review and stability

| PR | State on 2026-12-22 |
|---|---|
| #2655 | Merged 2026-12-22 |
| #2656, #2657, #2659, #2603 | Draft, conflicting with main, no reviews. #2656 also pins an unmerged Akita revision (Akita #535) |
| #2354 | Draft, base `whiteout/w3-shape-transcript`, untouched since 2026-11-08. Makes BlindFold the first `ZkBackend` and deletes the per-round Pedersen path. Its body asks for an a16z owner's approval of the wire change |
| #2351 | Mergeable, awaiting review. Moves the BlindFold modules into `crates/jolt-zk/src/blindfold/`; does not touch `masking/` |
| #2289 | Conflicting, no reviews. Dependency rename in `jolt-crypto`; irrelevant here |
| #2281 | Mergeable, one dismissed review. Rayon helpers in `jolt-algebra`; irrelevant here |

**Stability.** `residual.rs`, `pads.rs`, `channels.rs`, `backend.rs` and `recorder.rs` are the same on main and WO, so the current Whiteout stack needs no change to them. `lowering.rs` and `opening.rs` are still moving. The stage integration is a draft and will change under review.

---

## 3. The `extension-points` branch

### 3.1 Additions

- `crates/jolt-protocol-traits`: re-exports the claims, ids, expression and relation traits, so an external crate can declare its own protocol family.
- `crates/jolt-kernel-algorithms`: `lazy_ra`, `split_lt`, `mem`.
- Claim ids, witness planes and proof state supplied by an external family.
- `UniformBytes` for external sponges, and challenge fields whose prime is chosen at runtime.
- Scheduled-width clear rounds (`SumcheckRecorder::absorb_round_with_encoding`, `recorder.rs:114`), lists of windows for batch members, and `verify_compressed_scheduled` (`verifier.rs:133`).
- F128 back ends (`crates/jolt-algebra/src/binary/f128.rs`), with `Field` at `:226` and the encodings at `:239` and `:247`.

### 3.2 State

- Ext is 64 commits behind main and 136 ahead (merge base 102d42c13). The three-dot diff touches 290 files, +25,171/−4,573. Most of the 64 missing commits are CUDA work.
- **It contains `jolt-zk`, including the masking front end.** Against main, `jolt-zk` differs in five files by 17 insertions and 21 deletions.
- BJ's lock file already resolves `jolt-zk`, because `jolt-verifier` depends on it with the `blindfold` feature (ext `crates/jolt-verifier/Cargo.toml:44`). No BJ source uses it.

### 3.3 Integration process

Ext is maintained as an integration branch with its own PRs: #2571 (window lists), #2633 (Keccak hashing) and #2568 ("Sync extension-points with main") merged into it. I found no open PR with ext as its head and no text saying it will merge into main. Its content goes to main as separate PRs:

| PR | Content | State |
|---|---|---|
| #2532 | External sponges, runtime primes | Open, conflicts with main, no reviews |
| #2537 | F128 kernels and multiply hook | Open, mergeable, no reviews |
| #2043, #2045 | External protocol family; binary kernel primitives | Old drafts; #2043 conflicts and needs retargeting |

**Plan for ext to live a long time.** Ask the project owner whether a merge is intended. The repository does not say.

### 3.4 Conflicts

I ran `git merge-tree --write-tree` with ext on one side. Counts are conflicting files.

| Merged into ext | Files | By crate |
|---|---|---|
| main | 29 | jolt-kernels 21; jolt-sumcheck 3; jolt-transcript 2; jolt-prover 1; jolt-verifier 1; root `Cargo.toml` 1 |
| pr/2657 | 33 | the same 29, plus `jolt-prover/Cargo.toml`, `jolt-verifier-derive/src/lib.rs`, and two fuzz `Cargo.lock` files |
| pr/2659 | 33 | same list as pr/2657 |
| pr/2656 | 28 | |
| pr/2532 | 4 | jolt-transcript 3; jolt-verifier `fs_inventory` 1 |
| pr/2351 | 1 | jolt-verifier `fs_inventory` |

The five conflicts outside jolt-kernels that matter are `jolt-sumcheck/src/{lib,prover}.rs`, `jolt-transcript/src/{challenge,lib}.rs` and `jolt-prover/src/driver.rs`. Git reported no conflict in `jolt-zk`. A clean text merge does not prove that the result compiles: ext and main differ in `degrees()` and in `challenge_set()` against `CHALLENGE_SET`.

**Reading of the numbers.** Whiteout itself adds four conflicts, two of them lock files. The cost is the sync with main, which ext owes anyway.

---

## 4. Fit for Binary Jolt, ingredient by ingredient

### 4.1 Whiteout’s residual and “clear or linear”

**The statement type is the same. The protocol that fills it is not. [my analysis]**

| | Whiteout | Binary Jolt ZK spec |
|---|---|---|
| Hidden value on the wire | `m + p`, one pad per element | Round of `U + ε·G`; covered value `P(γ) + ξ(γ_j² − γ_j)`; pad `m + π` only on affine-only messages |
| Checks in the clear | None of the stage checks | Rounds after the first, and all rounds when the input claim is public |
| Deferred checks | All, as affine and product rows | First round of the hidden-offset form, every final check, openings of covered values, checks on padded messages |
| Products of hidden values | Allowed, as product rows with auxiliary slots | Forbidden. Two covered values are multiplied in the clear, at the terminal (invariants 2 and 3) |
| Where masks live | Separate pad commitment | Mask region of the main commitment (or a separate small one) |
| What proves the rows | A back end for degree-2 rows | The ZK WHIR opening, as a linear claim |

So the deferred constraint list is a `ResidualRelation` with `products` empty and variables that name committed cells. The spec's MORPS fallback (a pad on every element plus a compiled degree-2 system) is Whiteout's shape. If Binary Jolt ever needs that fallback, the masking front end supplies its verifier side, but a back end for product rows over WHIR would still have to be written.

### 4.2 Ingredients

| | Upstream abstraction | Works over GF(2^128) | Works with a hash PCS | What Binary Jolt must do |
|---|---|---|---|---|
| (a) Mode switch | `ZkConfig`, `ProofMode`, `with_recorder` | Not field-bound | No: enum and features name BlindFold, Dory, Akita | Copy the pattern, not the code. Select ZK by admission row |
| (b) Masked rounds | `SumcheckRecorder`, round channels, `DegreeSchedule` | Yes | Yes | Write a ZOOK recorder and a verifier round reader |
| (c) Deferred list | `AffineRow`, `ResidualRelation`, `ClaimDomain` | Yes by its bounds; untested | Yes | Name cells; drop pad layout and products |
| (d) Randomness | `RngCore + CryptoRng` argument, `secret`, zeroized pads | Yes | Yes | Add one entry point per component |
| (e) Proof shape | `MaskedMessages`, `ShapeTranscript` | Yes | Yes | Keep Binary Jolt's own stream; reuse shape counting |
| (f) Tests | Tamper manifest, marginals test, row probes | Patterns only | Patterns only | Rewrite on Binary Jolt fixtures |
| (g) ZK opening | `ZkBackend` seam | Yes | Seam yes; no implementation | Write ZK WHIR |

#### (a) Mode switch

Whiteout selects its mode at compile time, and one enum names every protocol. Binary Jolt already has a better place: `DescriptorFields` (BJ `crates/binary-jolt-verifier/src/admission/descriptor/mod.rs:206`) and `AdmittedDescriptor` (`policy.rs:58`). Invariant 8 requires ZK to be a separate row. Add a ZK field to the descriptor, so that its digest binds the mode, and pass a mode value from the admitted row. Do not add a Cargo feature. On the prover, let the choice of recorder decide the mode, as `with_recorder` does.

#### (b) Masked sum-check rounds

BJ's provers already send every batch through a type that implements `SumcheckRecorder<F128>`: `ClaimRecorder` and `StreamRecorder` (BJ `crates/binary-jolt-prover/src/recorder.rs:102`, `:221`).

**A recorder can add the ZOOK mask without touching the kernels. [my analysis]** The recorder receives `G`'s round polynomial, and it returns each challenge, so it knows the bound prefix. It can compute the round polynomial of `U`, send `U_i + ε·G_i`, and return the challenge. The batch driver keeps its own claim on `G`. `MaskingRecorder` shows that the trait allows this.

Three parts do not fit a recorder alone:

1. **Covers change the kernels.** Replacing `P` by `P + ξ(X_j² − X_j)` leaves the rounds before `j` unchanged, because the added term vanishes on the cube. In round `j` it adds terms that need new sums over the other factors. After round `j`, `P`'s table carries a constant offset. Each kernel needs a hook for this.
2. **The first round of the hidden-offset form needs a wider message.** Compressed rounds omit the linear coefficient, and the verifier recovers it from the claim (BJ `recorder.rs:270` on). In the hidden-offset form the verifier does not know the first claim, so the prover must send that coefficient. The spec does not mention this. The codec needs a full-width first round, and the schedule must record it.
3. **The verifier has no matching driver.** `verify_compressed_scheduled` starts from a public claimed sum. That suffices for the public-input form with claim `μ̃ + ε·μ`. The hidden-offset form needs a variant that starts from the first round's own sum and returns a deferred row.

`DegreeSchedule` already allows a different degree in each round, so covered rounds need no new type. BJ's streaming verifier (`crates/binary-jolt-verifier/src/stages/hosted.rs:318`) reads rounds itself and needs the same variant.

`MaskingRecorder` and `receive_masked_rounds` are not a substitute: they put a pad on every coefficient and check nothing in the clear.

#### (c) Hidden evaluations and the deferred list

`AffineRow` (`residual.rs:40`) already has the operations the list needs: constants, scaled sums and evaluation. `ClaimDomain` lets one function express a check for both modes. Generalize three things:

- **Cell names.** `ResidualVar` has only `Pad` and `Witness`. Binary Jolt needs mask cells and claims of the form `P(γ)`, which cover many cells. Either make the variable a type parameter, or map `Pad` to mask cells and `Witness` to named evaluation claims. The second needs no upstream change.
- **Layout.** `ResidualRelation::new` requires a `PadLayout`, which carries auxiliary and operand slots. Binary Jolt would leave them empty.
- **A guarantee of no products.** The type permits product rows. Binary Jolt should store `Vec<AffineRow<F128>>` in its own list type, so that a product row cannot be expressed.

`push_batch` must not be reused as it stands (section 2.3).

`lower_sumcheck` (WO) appears valid in characteristic 2: it needs the omitted coefficient to have weight 1, and the weight of the linear coefficient on the Boolean cube is 1 in every characteristic. The existing tests use a BN254 scalar field and an Akita prime field, not GF(2^128). Binary Jolt needs this function only for the MORPS fallback.

#### (d) Randomness

`ZkBackendProver::commit_pads` takes the generator as an argument (`backend.rs:257`), and `jolt-zk::secret` wipes secret buffers. Both match rule 9 of the spec. BJ's prover, verifier, PCS and Keccak GKR sources contain no production use of a random generator; the uses I found are tests and synthetic data. The entry points are therefore new, and none conflicts with an existing convention. BitZ's integer pads have no upstream counterpart.

#### (e) Proof shape and transcript

Binary Jolt should keep its own output stream and scheduled widths. It can reuse the idea of `ShapeTranscript`: replay the verifier on synthetic input to obtain the mask layout, and compare it with the layout the schedule certifies. BJ already extracts schedules by a similar method (`crates/binary-jolt-transcript/src/schedule/extract.rs:190`). `PrivateChannel::append_private` already marks round messages in BJ (`crates/binary-jolt-transcript/src/sumcheck.rs:43`). Output claims use plain `append` (`crates/binary-jolt-verifier/src/stages/mod.rs:36`), so the private marking is incomplete today.

#### (f) Tests to copy

1. Tamper with every element class, including `μ̃`, covered values and mask openings.
2. Check that message count and width are the same for different witnesses.
3. Prove twice and require different masks and masked values.
4. Require that every mask cell has a nonzero coefficient in some check, clear or deferred. For ZOOK masks this must count the clear round checks too.
5. Shift each sent value and require rejection.
6. Require that a ZK row rejects a clear proof, and the reverse.

#### (g) The ZK opening

Nothing upstream is reusable. `ZkOpeningScheme` returns a hiding commitment for a later homomorphic step. `MaskedGroupOpening` describes Akita. `ZkBackend` is neutral about the commitment, but it assumes a *separate* pad commitment and a residual proof distinct from the main opening. Binary Jolt puts the masks in the main commitment and proves the rows inside the opening. Extend BJ's own `BitsCommitmentScheme` (BJ `crates/binary-jolt-verifier/src/commitment.rs:380`) with an opening request that carries the batched affine rows.

---

## 5. Recommendation

### 5.1 Branch strategy

| Option | Benefit | Cost | Verdict |
|---|---|---|---|
| A. Depend on ext only; add `jolt-zk` as a direct dependency; put new code in Binary Jolt | Masking types already present; no wait; no new branch | Binary Jolt holds the ZOOK code until upstream wants it | **Recommended** |
| B. New `binary-jolt-zk` branch: ext plus Whiteout pieces | One place for jolt changes | A second long-lived branch to sync; the useful Whiteout delta is about 130 lines | Reject unless option A meets a real gap |
| C. Merge pr/2657 or pr/2659 into ext | Masked Jolt stages | 33 conflicts, an unmerged Akita pin, unreviewed code that Binary Jolt would not call | Reject |
| D. Vendor the masking module | No dependency on upstream | A fork of code that ext already provides | Reject |

Steps:

1. Add `jolt-zk = { git = ..., branch = "extension-points", default-features = false }` to BJ. Use `AffineRow`, `ClaimDomain` and `secret`. Enable `masking-prover` only if a prover type needs it.
2. Write in BJ: the deferred list, the mask-region layout, a ZOOK recorder around `StreamRecorder`, the hidden-offset verifier variant, and a test-only clear check of deferred rows. That check lets stage work proceed before the ZK WHIR opening exists.
3. Put kernel hooks for covers in BJ's kernels first. Move one to ext only when a shared algorithm in `jolt-kernel-algorithms` needs it.
4. If a jolt crate must change, open a small PR against `extension-points`, as #2571 did, and a matching one against main.
5. Sync ext with main as separate work, before or after ZK. Nothing in the ZK plan needs the missing 64 commits.
6. Take `lower_sumcheck` and `into_rounds` from #2657 only if the MORPS fallback becomes necessary.

### 5.2 Small upstream PRs

In order of value to Binary Jolt:

1. **F128 tests for `jolt-zk::masking`** (to ext, then main): `AffineRow`, `sumcheck_rows` and a masked round trip in characteristic 2. This tests a claim that so far rests on reading.
2. **A sum-check verifier entry whose first-round claim is deferred** (jolt-sumcheck). It returns the first round's sum and accepts a full-width first round. It names no mask scheme.
3. **A type parameter for the residual variable**, defaulting to `ResidualVar`. Open it only if mapping cells to `Pad` and `Witness` proves awkward.
4. **A review comment on #2657**: `push_batch` should take its scales from `BatchPrelude`, so that zero-extension fields work. A comment costs less than a PR while the draft moves.
5. **Land #2532 and #2537.** They shrink the gap between ext and main.

A ZOOK recorder could go upstream later. No upstream prover would use it now.

### 5.3 Risks

- **Whiteout churn.** Low under option A, because the files Binary Jolt would use are unchanged across the Whiteout stack. High for anything that imports `akita_zk`, `verify_masked` or `MaskedGroupOpening`.
- **#2354 and #2351 move or delete BlindFold code.** Neither should affect `masking`, but #2354 adds `ZkError` variants, so avoid exhaustive matches on `ZkError`.
- **Sync cost.** The 21 conflicts in jolt-kernels grow while CUDA work lands on main.
- **Review bandwidth.** None of the open PRs listed here has an approving review, and several have waited weeks. Make no Binary Jolt milestone depend on a merge into main.
- **Protocol work dominates.** The spec still owes the simulator across stages, ZK WHIR in this parameter regime, and the bridge and BitZ arguments. Upstream code reduces none of that.

### 5.4 Limits of verification

- I did not compile `jolt-zk::masking` with F128. The claim that it works rests on trait bounds and on reading.
- I did not check whether Binary Jolt's CUDA round drivers can use a masking recorder. They have their own message writers (BJ `crates/binary-jolt-cuda/src/backend/bitz/native/writer.rs`), so expect separate work.
- I did not prototype the cover hooks. The kernel effect in 4.2(b) is a derivation from the spec's formula.
