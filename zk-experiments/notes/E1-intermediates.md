# E1. Timing of verifier checks for masked products

> Source analysis of masked products and message order. 2026-12-22. Binary Jolt at `dcd01151f80`.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

Accept the early commitment to pads for these checks, but change how S2 counts the fields that the prover sends. The prover has the inputs for every product at the end of its host batch. The verifier can record those products if Xbigint sends separate mirror and padding reads and ports follow a fixed traversal. Jolt can check a sum of products in one row, whereas the earlier design specified one product per row. For the examples below, that choice changes the added wire cost from **27 to 47 field elements**, computed from source with the same arithmetic and no product reuse. Neither count establishes a whole-proof mask size.

## Counts and transcript order

All dimensions, round positions and counts below come from source or arithmetic on the stated examples. Costs describe proposed ZK encodings in GF(2¹²⁸) field elements. I made no measurements or estimates. The port and record examples use different test geometries. Their sum is an accounting example, not a proof profile.

| Check | Current endpoint fields | Proposed endpoint fields | Hidden multiplications | Intermediate sends with Jolt sums | Intermediate sends with one product per row |
|---|---:|---:|---:|---:|---:|
| Spartan outer lane | 3 | 3 | 1 | 0 | 0 |
| Protected KeccakF port family, including its address link | 25 | 25 | 25 | 13 | 25 |
| Xbigint class, 8 digits, including mirror checks | 9 | 17 | 15 | 6 | 14 |
| Sum | 37 | 45 | 41 | 19 | 39 |

Each proposed endpoint field or intermediate costs one wire field and one distinct precommitted pad. The split record adds 8 endpoint fields. Thus the totals are 45 + 19 = 64 or 45 + 39 = 84 fields and pads, versus 37 current fields. These totals exclude the earlier inputs, round messages, other batch members, residual proof and opening.

**Counting convention.** Keep the compact port arithmetic in source order. Use affine operands, no common-product cache and no algebraic refactoring across terms. With Jolt sums, leave each term's last pair pending until the host equality. With single-product rows, keep just one pending pair per host equality and send the other products. I assign that pair to Spartan in `spartan.outer` and to the last digit multiplication in `memory.bytecode`. The ports and Xbigint share the latter equality. No other member can claim that saving again. For a port-only host with an affine remainder, the port count would be 24. If the caller instead requires an affine value from every terminal, all 41 products need sends. With the chosen allocation the single-product layout uses 41 product rows. With sums, these terms contribute 19 defining rows and pairs in 2 host rows. Other members can add pairs to those rows.

| Transcript point | Prover action and first availability | Verifier action |
|---|---|---|
| Before the first challenge | Count from public geometry, sample independent uniform pads for base and auxiliary fields, commit to the pads. No challenge-dependent product is required yet. | Derive the same slot ranges, including the split record fields. |
| Each round of each host | Send the padded coefficients before the corresponding challenge. Fold clear values at that challenge. | Absorb exactly those bytes, check the scheduled grind, draw the challenge and update the running affine claim. |
| Outer exit, after its final draw | Send padded `az, bz, cz` in that order. | Record the lane term and use the same claims in `router.slots`. |
| Bytecode prologue | Supply the earlier targets listed below. The prover sends the Keccak address share here, before the port parameter draws and host rounds. | Form member inputs, draw port parameters and then host coefficients. |
| Bytecode exit, after its final draw | Send native outputs and hosted outputs in order. The Xbigint block follows Keccak, integer and binary records. Port vectors follow Xbigint, once per family. | Record the arithmetic symbolically. Absorb the padded outputs in the same order. Register the linear claims before the family batching draws. |
| After stage sends, before residual batching and opening challenges | Send one padded auxiliary block in dependency order. For these checks use record prefixes, record mirror products if required, then the port rows in table order. | Read and bind the block, resolve the recorded operations, check exact consumption, then batch the rows and verify the residual proof. |

The last row is a proposed transcript position. The verifier can defer row construction because no subsequent stage in these traces needs the product as a challenge input. It must retain the endpoint claims and the instructions for producing the rows. The clear verifier checks terminals before absorbing outputs. A streaming ZK implementation cannot call `RowsDomain::product` at that point with an unread auxiliary block.

Round numbers below are local to each member. A member with `n` rounds uses the last `n` challenges of its host. If the host has `R` rounds, these are rounds `R−n+1` through `R`, counting from 1. The output send follows host round `R`, even for a member with no rounds. Host coefficients and idle-round selectors multiply the terms publicly. Only the weighted **sum** equals the running claim.

Sources are relative to `crates/binary-jolt-verifier/src/` unless otherwise marked. See `stages/hosted.rs::HostSchedule::member_offsets`, `stages/hosted.rs::begin`, `sumcheck/stream.rs::Channel::reduce_window`, `stages/hosted.rs::HostedRounds::check_terminal`, `verifier/memory/stream.rs::verify` and `stages/memory/bytecode/verify.rs::Inputs::finish_stream`.

## Product rows and pads

In `a16z/jolt` at `853ab6046d25580d841d7cd7e934d0b0322ebd94`, under `crates/jolt-zk/src/masking/`, `residual.rs::AffineRow::masked` represents a hidden value as the received field minus its indexed pad. Subtraction equals addition here. `residual.rs::ResidualVar` also permits witness coordinates. This count uses only pads. The verifier needs the masked messages, pad indices and public coefficients for both operands, including earlier auxiliaries. It never needs the clear pads or a separate send of an affine combination.

| Operation | What must exist first | New prover fields | Constraint |
|---|---|---:|---|
| Addition or public scaling | Earlier affine forms and public scalars | 0 | Still affine |
| `product(x,y)` | Both operands as affine forms, next masked auxiliary and its slot | 1 | For clear product `z=xy`, the prover sends `ẑ=z+p_z`. Record `x·y=ẑ−p_z` and return that affine right side. |
| `products_into` | All pairs and an existing affine target, including any affine remainder moved across the equality | 0 | `Σ xᵢ·yᵢ=target`. With one pair this is the row from the earlier design. |
| `define_auxiliary` | An affine expression that must occupy its own slot | 1 | An affine defining equality, no product |

`lowering.rs::OperandShapeDomain` counts slots. `lowering.rs::ValuesDomain::product` computes the clear values in order. The caller masks and absorbs them with `pads.rs::CommittedPads::send`. `lowering.rs::RowsDomain::new` checks the received block against its range. `lowering.rs::RowsDomain::product` consumes the next entry and emits one pair. `lowering.rs::RowsDomain::finish` rejects leftovers. The row builder itself sends no bytes.

Use `residual.rs::OperandRule::Affine` in all passes. The default `MaskedSlot` requires a single decoded slot on the left. It can require another defining send when neither factor is a single opening. `residual.rs::ProductRow` has a first pair and a list of additional pairs. `lowering.rs::ProductSum::check_equals` can keep all of them together. `lowering.rs::ProductSum::into_value` consumes a slot per pending pair. For a term with `h≥2` hidden factors, `lowering.rs::lower_factored` needs `h−2` intermediate sends before the last pair, less any exact ordered prefix hits in `lowering.rs::ProductMemo`. In MORPS, `morps-snark/src/system/compile/mod.rs::compile` rejects a check of hidden degree above 2. It does not produce these intermediates.

## Spartan outer

| Operands and send | Challenges | Product and later use | Extra fields |
|---|---|---|---:|
| The prover sends both `az` and `bz`, then `cz`, at the outer exit after 6 row rounds and `log_T` cycle rounds. | The evaluations use `z₁=ρ₁ ++ r₁`. The verifier draws `τ` before the rounds and computes `e=eq(τ,z₁)`. | Keep `az·(e bz)` pending, add `e cz` affinely and apply the public host scale. The virtual claims pass to the short router. No later operand is missing. | 0 |

The polynomial has round degree 3 because of the equality factor. Only two factors are hidden. See `stages/spartan/lane/spartan_outer.rs::SpartanOuter::expected_output`, `claims/spartan_outer.rs::SpartanOuterSymbolic::output_expression`, `verifier/outer.rs::verify_batch` and `stages/router/slots/verify.rs::from_upstream_with_routes`.

## Port terminal

Under `stages/reduce/ports/`, `check.rs::PortCheck::terminal` calls `check.rs::PortCheck::terminal_with` and evaluates expanded paths via `stages/link/record.rs::RecordCheck::evaluate`. The production host instead calls `batch/carrier.rs::FamilyCheck::expected_final_claim` and `builder.rs::MemberPlan::evaluate_compact`. Both use `check.rs::MemberEnds::column_values`. Counting expanded paths would duplicate work. For example, the two access paths below each multiply five hidden factors, giving 8 products without reuse versus 5 compact products.

I selected the protected, flag-selected `keccak_family(&[KeccakCall::KeccakF])` case of `batch/tests.rs::indexed_plan_matches_first_use_across_port_routes`. In `tests.rs::keccak_family` and `crates/binary-jolt-isa/src/ports.rs::PortCall::ports`, one read/write port uses 25 words. The family also has an unused second base. The access and write members use 5 lane rounds then 3 record rounds. Bounds, one-hot and address use only the last 3 record rounds. Write `ℓ,g` for the shared lane and record points.

### Producers

| Value | Producer and transcript point | Dependence and use |
|---|---|---|
| Increment residual `δ`, word point `b` | Prover sends the delta at the `router.slots` prefix exit after round 6. Both sides derive `b` from those draws. | `δ` enters the write input, not a product. |
| Access target `RA`, protected write `WA₄`, write `WA₅` | Prover sends the first two at the `memory.read` exit and the last at the `memory.value` exit. | Read supplies address `a`, cycle `r₄` and public virtual fold `γ`. Value supplies `r₅`. Targets are `RA` and `WA₅+μ WA₄+μ′δ`. |
| Address share, link coefficients and point | Prover sends the share in the Bytecode prologue. Both sides already have `α,r_link` from `router.cycles`. | The share is the address target. Bounds and one-hot target zero. |
| `μ,μ′,τ_P,η,β,β″` | Both sides draw these in the Ports phase before Bytecode rounds. | Protection, increment, record equality, bounds, mirrors and padding, respectively. |
| `U=γ ω_in(ℓ,g)[ℓ<25]`, `V=ω_out(ℓ,g)` | Both sides evaluate these after the last host draw. No send. | Public Keccak gather tensors, registration coefficients, slot mixing challenges, `b,ℓ,g`. The hidden gather targets do not enter the weights. |
| All reads in the next table | Prover sends one family vector at the Bytecode exit. | Each distinct linear part has one pad. The verifier restores public constants and reuses the same slot for aliases. Authentication follows in `reduce.cycles`. |

See `sumcheck/stream.rs::Channel::reduce_prefix`, `stages/memory/read/verify.rs::RamProtection::draw`, `stages/link/keccak/framework.rs::KeccakChain::draw_records`, `stages/link/keccak/ram.rs::RamGatherPoint::add_input`, `bitz/bridge/ports.rs::PortWeights::evaluate_pushed`, `batch/pipeline.rs::prepare_ports_stream`, `batch/draws.rs::draw_parameters` and `batch/members.rs::member_target`.

| Hidden reads, all sent at the Bytecode exit | Point or coefficients | Fields |
|---|---|---:|
| Active flag `F`, increment `W` | `g` for the flag, `b,ℓ,g` for the word | 2 |
| Active head `a₀,a₁,c₀,c₁` | `a,ℓ,g` | 4 |
| Bounds `G₀,P₁,G₁` and address digits `X₀,X₁` | `g` and fixed addends, also `b` for the address lift | 5 |
| Direct and reflected base reads `Dᵢⱼ,Mᵢⱼ` for each base and digit, padding reads `Bᵢ` | `a,g` for digits and `β″,g` for padding. The unused base's two direct reads are its head entries. | 8 + 2 |
| Cycle reads `C₀,C₁` and `T₀,T₁` | `r₄,g` and `r₅,g` respectively | 4 |

`endpoint.rs::PortFamily::grouped` and `endpoint.rs::PortFamily::endpoint_values_for_verifier` give 25 fields. `batch/geometry.rs::FamilyPlan::index_openings` maps member reads into this shared list. A `Read(Flag)` is hidden. In tiled families the current verifier computes tiles from live counts. Under ZK only capacity-derived selectors can remain public. The same restriction applies to trace weights and joint tiles.

### Products in compact order

Each arrow below multiplies the preceding result by the next factor. The prover computes the products after the endpoint draw and sends each required intermediate plus its pad in the auxiliary block. Each product depends on the draws listed for both operands, including any earlier steps in its chain. For example, in the single-product layout the prover sends `a₀c₀+p₁` and `a₁c₁+p₂` first within Access. The verifier sums their decoded forms for `H`. The last column gives the send count with one product per row. With Jolt sums, omit exactly the pairs in the pending column. Neither schedule needs later column openings as operands.

| Member | Products in evaluation order | Pending pairs with Jolt sums | Jolt sends | Single-product sends |
|---|---|---:|---:|---:|
| Access head | `a₀·c₀`, `a₁·c₁`. Add to form `H`. | 0 | 2 | 2 |
| Access run | `(U F)·C₀ → ×C₁ → ×H` | 1 | 2 | 3 |
| Write head | Recompute the same two pairs for this member's `H`. | 0 | 2 | 2 |
| Write prefixes | `F·W → ×T₀ → ×T₁` gives `p`. `(μ F)·W → ×C₀ → ×C₁` gives `q`. | 0 | 6 | 6 |
| Write run and increment | `(p+q)·H`, `(μ′ F)·W` scaled by public `V` | 2 | 0 | 2 |
| Bounds | With `e=eq(τ_P,g)`, `(e η F)·G₀ → ×P₁` and `(e η F)·G₁` | 2 | 1 | 3 |
| One-hot | `(e βᵢⱼ Dᵢⱼ)·Mᵢⱼ` for both digits on both bases and `(e B₀)·F` for the active base. Other padding and constant terms are affine. | 5 | 0 | 5 |
| Address link | `(eq(r_link,g) α F)·Xⱼ` for each digit. The high word times the flag is affine. | 2 | 0 | 2 |
| Total | 25 multiplications | 12 | 13 | 25 |

The two radix-16 base digits give head matrices with first row `[a₀,a₁]` in the first chunk and final column `[c₀,c₁]` in the second. Starting at `(1,0)` makes the first step affine. In general, for each present entry compute `sᵢ·Mᵢⱼ` and sum into the next state. **Remove the branch on `input.is_zero()` for a hidden state.** A zero clear value still requires the same slots. Omit only structurally absent entries and simplify the public initial state. The bound adds `25−1=24=8+16`, giving `G₀P₁+G₁`. This address link has no carry terms because the low 8 bits of the word origin `0x7fff8000 / 8` are zero.

See `stages/link/pointer/shifted.rs::PointerFactorPlan::new`, `stages/link/pointer/scalar.rs::ScalarPlan::carry_factors`, `members.rs::PortFamily::plan_access`, `members.rs::PortFamily::plan_write`, `members.rs::PortFamily::plan_bounds`, `members.rs::PortFamily::plan_one_hot` and `batch/links.rs::PortFamily::address_monomials`.

## Xbigint record terminal

Let `d` be the number of pointer digits and `m` the number with a mirror coefficient. An affine one-bit digit needs no mirror. I used the `log_T=25`, capacity 13 geometry in `bitz/bridge/bigint_record/terminal.rs::bigint_digit_and_combined_claims_open_reserved_spans`. At the default 128-bit budget with 64 advice bits, 7 balanced digits require 81 indicator bits and 8 require 64. The latter widths are one 4 and seven 3s. Thus `d=m=8`. The member takes the final `ceil(log₂ 13)=4` Bytecode challenges as its point `u`. At capacity 1 the point is empty and the endpoint send still occurs.

| Value | Producer and first availability | Later use |
|---|---|---|
| Membership points and scales | Both sides draw registration points and gather coefficients before the outer batch. | Public membership tensors for advice and immediate. |
| `b,r₃`, pushed values and coverage claim | Slot rounds 1–6 give `b`. The cycle rounds give `r₃`. The prover sends the pushed values and coverage at the `router.cycles` exit. | The verifier forms an affine input from the hidden claims. |
| Membership mixing coefficients, `β_cov,τ_B,βⱼ,β″ⱼ` | Both sides draw them in BigintRecord after binding the cycle outputs. | `β_cov` is the **public coefficient**, distinct from the hidden coverage claim. |
| Weight `w` and equality `e_B` | Both sides compute them once `u` is known. | `w=β_cov prefix_mass(u,N)+Σₜ membership_factorₜ(b) weighted_prefix_mass(t.point,u,N)`, `e_B=eq(τ_B,u)`. No wire fields. |
| Direct digits `Dⱼ`, mirrors `Mⱼ`, padding read `G` | The prover has all folded reads at the Bytecode exit. `Dⱼ` uses the corresponding chunk of `r₃`, `Mⱼ` its bitwise field complement `1+r₃`, and `G` the padding coefficients `β″`. All use `u`. | Today the prover sends the digits and one combined field `J`. For ZK send `D`, then required mirrors in digit order, then `G`, each padded. Bind each read separately later. |

In `bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_terminal`, `N` is the live count. For the count above I assume S4 makes the weight and dead-prefix factor public functions of capacity, with neutral records for the unused slots. Simply reading today's live count would violate this requirement. If S4 instead supplies a hidden affine weight, `w·D₁` becomes a hidden product and the digit chain needs one more pair and one more intermediate for this example. A hidden dead-prefix factor times `G` also needs a pair. This alternative requires its own binding argument.

| Product | Operands and timing | Pairs | Jolt sends | Single-product sends |
|---|---|---:|---:|---:|
| Start | At the Bytecode exit, scale `D₁` by public `w` or move `w` to the final pair. | 0 | 0 | 0 |
| Prefixes | `P₁=D₁`. For `j=2…7` the prover computes `Pⱼ=Pⱼ₋₁·Dⱼ` after that exit and sends `Pⱼ+padⱼ` in ascending order in the auxiliary block. | 6 | 6 | 6 |
| Last digit | Use the earlier `P₇` slot and the Bytecode field `D₈` for `P₇·(w D₈)`. Keep this pair in the host equality. | 1 | 0 | 0 |
| Mirror terms after splitting `J` | For each certified digit use the two Bytecode fields `Dⱼ·Mⱼ`, scaled by `e_B βⱼ`. With a single-product row the prover sends each padded product after the prefixes. | 8 | 0 | 8 |
| Dead records | `e_B(1+prefix_mass(u,N)) G` is affine. The mirror target is public. | 0 | 0 | 0 |

In general the public-weight digit chain has `max(d−1,0)` pairs and `max(d−2,0)` internal products. The mirror repair adds `m` pairs and replaces `d+1` endpoint fields with `d+m+1`. The sum-check's degree bound is different from hidden degree.

### The later opening

The current terminal computes `w Π Dⱼ + e_B (constant + J)`. The prover forms `J=(1+prefix_mass(u,N)) G + Σ βⱼ Dⱼ Mⱼ`. In `bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_claims_with` the verifier uses `βⱼ Dⱼ` to scale each mirror's stored weights and adjusts the right side for affine constants. There is **no separate mirror message** later in the clear proof. The later column reduction authenticates the combined read. A padded digit cannot serve as a public weight, and the verifier has no decoded affine slot for the missing mirror at the Bytecode exit. Delaying just the product does not make those weights public.

Sending the separate reads in place of `J` gives the verifier public weights and affine right sides, including the read constants. It can use the pattern in `bitz/bridge/certificate.rs::PointerCertificate::claims_with`. The prover already folds the tables in `crates/binary-jolt-prover/src/bitz/bridge/product/certificate.rs::CertificateRounds::bigint_values`. The record padding read `G` is a witness evaluation with its own random pad.

For both ports and records, `verifier/reduce.rs::family_claims` collects the claims. `stages/reduce/cycles/family/hosted.rs::FamilyMember::bind` draws the batching coefficients. The prover sends columns at the `reduce.cycles` exit. With growth, `stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` defers the residual to `open.columns`. The commitment opening follows. This is later authentication of earlier messages. No product above takes a column first sent there. See `stages/reduce/ports/batch/claims.rs::PortClaims::new_fused`, `stages/reduce/cycles/verify.rs::verify_stream` and `verifier/openings.rs::verify_stream`.

Other source anchors are `crates/binary-jolt-arith/src/integer/record.rs::RecordLayout::new`, `crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror`, `verifier/lanes.rs::RouterSession::read_cycles`, `bitz/bridge/bigint.rs::RegisteredBigint::prepare`, `bitz/bridge/bigint_record.rs::BigintRecordReduction::prepare`, `bitz/bridge/bigint_record/terminal.rs::PointerCertificate::bigint_terminal` and `stages/link/pointer.rs::MirrorCertificate::residual`.

## Method

I read draft 3 of the design and [report 09](09-plan-eng-review.md), then traced the stream readers backward from each terminal to the corresponding draws and prover outputs. I classified each operand as public, a decoded slot, or an affine expression in earlier slots. I counted one pair at each hidden-by-hidden multiplication and marked whether the result enters another product. An independent read of the port fixture gave the same compact count. The checked revisions were Binary Jolt `dcd01151f8` and Jolt `853ab6046`, matching the Jolt pin in `Cargo.lock`. The MORPS compiler source I read had no Git metadata. [Report 08](08-morps-zk-layer.md) identifies the corresponding file in MORPS at `d0f48a960adf61e711a66d33efcdcd5e13c3c57b`. I could not verify the revision of my copy.

### Extending the count

1. For each admitted public shape, enumerate actual send events by stage, host round, prefix exit, codec and field index. Index aliases by the original send. Include zero-round members and distinguish derived claims from new sends.
2. Replay the same traversal for slot counting, prover values and verifier rows. Track the latest required draw and send for each operand, including deferred claims. Reject a use before its producer or a hidden coefficient in a public opening weight.
3. For a compact head, count one product per present edge with two hidden inputs after simplifying public initial states. For each single term with `h` hidden factors count `max(h−1,0)` pairs. For each run count both prefixes separately, add them affinely, then count the head multiplication if both sides are hidden. Apply the chosen reuse policy consistently across passes.
4. Aggregate pending pairs by actual equality. For `k>0` pending pairs charge either one sum row or `k−1` extra sends and `k` single-product rows. If a later operation needs an affine result, charge all `k` sends. Report distinct base pads, auxiliary pads, affine definitions, rows and pairs separately. Compare event order and slot counts across witnesses of the same shape, including zero carries. Reconcile field counts with the codec before sizing the table.

### Commands and output

I used targeted `rg`, `sed` and `cat` reads during the trace. These commands show the source checks and arithmetic from the repository root in zsh. Set `JOLT` and `MORPS` to the respective repository roots. Long listings were truncated, and I saved no separate logs. The tables above contain the hand counts.

```sh
J="$JOLT/crates/jolt-zk/src/masking"
V=crates/binary-jolt-verifier/src
B=$V/bitz/bridge
S=$V/stages
D=$S/reduce/ports
R=crates/binary-jolt-prover/src/bitz/bridge
set -e
git rev-parse HEAD
git -C "$J" rev-parse HEAD
rg -A2 'name = "jolt-zk"' Cargo.lock
rg -n 'product|port|record' "zk-experiments/notes/09-plan-eng-review.md"
sed -n '240,271p' "$MORPS/morps-snark/src/system/compile/mod.rs"
sed -n '38,251p' "$J/residual.rs"
sed -n '82,425p;461,715p' "$J/lowering.rs"
sed -n '24,52p;503,545p' "$J/pads.rs"
cat "$V"/{sumcheck/stream,verifier/{outer,lanes,memory/stream,reduce},claims/spartan_outer}.rs
cat "$S"/{hosted,spartan/lane/{verify,spartan_outer},memory/{read,value,bytecode}/verify}.rs
cat "$D"/{check,builder,reads,members,endpoint,linear,family,direction,tests}.rs
cat "$D"/batch/{carrier,geometry,members,pipeline,draws,claims,links,late}.rs
sed -n '382,478p' "$D/batch/tests.rs"
cat "$S"/link/{record,pointer,pointer/{shifted,scalar},binary/descriptor,keccak/{ram,framework},keccak_port/link}.rs
cat "$B"/{slots/stream,ports,bigint,bigint_record,bigint_record/terminal,certificate,weights}.rs
cat "$V"/bitz/{plan/version,bigint/pointer}.rs "$R"/{bigint_record,product/certificate}.rs
cat crates/binary-jolt-arith/src/{integer/record,family/pointer,mirror,keccak}.rs crates/binary-jolt-isa/src/ports.rs
cat "$S"/reduce/cycles/{verify,family/{claims,hosted}}.rs
python3 -B - <<'PY'
for d in (7, 8):
    q, r = divmod(25, d)
    print(d, r*((2<<q)-1)+(d-r)*((1<<q)-1))
port = [(5,1),(10,2),(3,2),(5,5),(2,2)]
pairs = sum(n for n,k in port)
inner = sum(n-k for n,k in port)
base = 1+1+(4+3+2+4)+(2+2)+4+2
print(base, pairs, inner)
print(3+base+9, 3+base+17, 1+pairs+7+8, inner+6+8, pairs+6+8+8)
PY
```

The arithmetic check printed the following values. The first two rows give digits and indicator bits. The third gives port fields, pairs and internal products. The last gives current fields, proposed fields, pairs and the two wire increments.

```text
7 81
8 64
25 25 13
37 45 41 27 47
```

## Limits

I did not run Cargo, execute fixtures, implement a recorder, or verify a proof. I did not count all families or routes, price a residual prover for sums of products, or test an optimized product cache. I did not verify the neutral-record construction, prove hiding or soundness, or establish that either proposed mask-table size suffices.

## Changes for the plan and specs

- **S2 and M4-1.** Count products that share a target even when their hidden degree is only 2. For the stated single-product backend, budget the extra sends. Adopt the smaller count only if the residual proof supports a sum of pairs on one target. Specify the auxiliary block boundary, operand rule, slot order and reuse scope before M3-7.
- **S4.** Replace the hidden carry skip with a traversal fixed by public geometry. Specify how public capacity weights replace live prefixes and which selectors remain hidden.
- **S5 and M7-6.** Specify the full replacement for `J`, including the padding read, its affine constant and the order of mirror fields. Update the ZK endpoint count and later family claim schedule together. Preserve the clear encoding.

RESULT: changes-plan Keep the early pad commitment and budget extra sends when several products share one terminal target.
