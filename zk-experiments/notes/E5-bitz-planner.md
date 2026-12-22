# E5. BitZ schedules with a one-column terminal

> BitZ planner sweep over record capacities. 2026-12-22. Binary Jolt at `dcd01151f80`.
> The experiment used additional code at `14a6000dba8`, separate from this branch.
> Working note. Not reviewed.
> The arguments and formulas here are unverified. They are design input, not established results.

**A cap at `log_N = 35` does not make one-column BitZ feasible for every Xbigint row.** In the sweep, four mixed capacity vectors that pass the current record law exceeded the 131,072-unit budget, including one at 32 and one at 33. Covering all four would require at least 136,682 modeled work units. All 85 tested RV64IM vectors fit their 262,144-unit budget, including REM at 36. Empty, sparse and full live counts gave identical planner results at fixed capacities. S5 should check the full capacity vector before admitting a ZK row.

## Decisions at the boundary

Here n denotes `log_N`, the exponent of the logical bit table. The test measured planner selections and capacity checks at `dcd01151f8`. All work, dimensions, counts and differences below are computed from that run and the source at this revision. Work includes an estimated sampler charge. I measured no execution times or proof sizes. A capacity pass means that the descriptor accepts the records before joint placement. Code paths without a crate prefix are relative to `crates/binary-jolt-verifier/src/`.

| Configuration | Tested n within the record law | Fit with one column | Failures |
|---|---|---:|---|
| RV64IM, DEFAULT | 7–36 | 85 of 85 | None |
| M and Xbigint enabled, only M reserved | 7–35 | 57 of 57 | None |
| Xbigint only | 10–35 | 51 of 51 | None |
| Mixed M and Xbigint | 14 and 16–35 | 24 of 28 | Split at 32, Near at 33, Dense and Tiles at 35 |

The table below compares each failure with a feasible row of the same size. **Margin** is the budget minus the cheapest one-column work. **Width** is the fewest terminal columns that fit the current budget. The capacity key below specifies the vectors.

| Case | n | Today's work | Forced work at budget | One-column minimum | Margin | Width |
|---|---:|---:|---:|---:|---:|---:|
| P25 | 32 | 129,828 | 130,156 | 81,230 | +49,842 | 1 |
| Split | 32 | 130,697 | none | 134,255 | −3,183 | 8 |
| P26 | 33 | 130,813 | 125,974 | 86,590 | +44,482 | 1 |
| Near | 33 | 130,966 | none | 136,682 | −5,610 | 16 |
| Mix | 35 | 126,184 | 121,650 | 112,816 | +18,256 | 1 |
| Dense | 35 | 130,421 | none | 133,367 | −2,295 | 4 |
| Tiles | 35 | 131,032 | none | 135,179 | −4,107 | 8 |

Near at 33 reserves 8,386,856 records, below the 2^23 joint count limit. Split at 32 uses 4,240,689,171 logical bits, below the 2^32 joint bit limit. Both vectors have many disjoint record spans. The verifier prices the spans and bit pieces separately in `bitz/plan/frontend.rs::multiplications`. This is why n alone misses expensive rows.

### Review of the three consult claims

| Claim from [report 07](07-consult-end-state.md) | Finding |
|---|---|
| DEFAULT selects no one-column chain | Confirmed for RV64IM. The generated frontier **contains** one such candidate at each of 7–10 and none at 11–36. None won across all 5,413 nonempty M capacity vectors of at most 1,024 logical bits. |
| Xbigint at 36 costs 144,008 with one column | The minimum chain starts at 12 followed by twelve 9s. It exceeds the budget by more than the consult reported. The chain plus sampler alone costs 123,847.20 + 20,280 = 144,127.20. The full minima are 150,752 for InvMod and 150,780 for MulMod. Both vectors fail the record law before planning. |
| A ceiling of 35 suffices | Refuted. Split at 32 needs 134,255 and Near at 33 needs 136,682. At 35, Mix fits but Dense and Tiles fail. |

### One-column entries in the checked-in frontier

Counts include all legal row maxima before the request-specific tests. Each count applies separately to every exponent in the range. A table entry can lose on score or fail the complete work check.

| n | DEFAULT | XBIGINT |
|---|---:|---:|
| 7–9 | 1 | 1 |
| 10 | 1 | 2 |
| 11 | 0 | 2 |
| 12 | 0 | 3 |
| 13–14 | 0 | 2 |
| 15–16 | 0 | 1 |
| 17–24 | 0 | 0 |
| 25 | 0 | 1 |
| 26–27 | 0 | 0 |
| 28 | 0 | 1 |
| 29 | 0 | 0 |
| 30 | 0 | 1 |
| 31 | 0 | 3 |
| 32–33 | 0 | 0 |
| 34–35 | 0 | 1 |
| 36 | 0 | 0 |

Among the 221 vectors that passed the record law, filtering the existing table found a feasible one-column chain for only 62. Searching before final pruning found one for 217. Today's planner selected one column for six of the XBIGINT vectors, namely XM, I and B at 30 and 31.

### Per-capacity sweep

Each line reports **empty, sparse and full together**. The test required equal requests and schedules for all three bindings. Sparse means one live record per reserved class. At capacity one, sparse and full coincide. Omitting all capacities instead produced no schedule for either version, with zero phases, levels and auxiliary roots.

- `n` is `log_N`. `Law` reports the descriptor capacity check. The work limits are 262,144 for DEFAULT and 131,072 for XBIGINT.
- Both schedule columns show **row chain, terminal columns, work, levels, phases, auxiliary shape**, in that order. Dots separate row exponents. For example, `11.9x12` means 11 followed by twelve 9s. The auxiliary triple gives the capacity exponent in bits, the negative log of the rate, and the WHIR level count. Thus `32/1/4` means 2^32 bits, rate 1/2 and four WHIR levels. A dash means absent.
- **Today** uses the checked-in frontier. **Filter** gives the work of its best feasible one-column entry, or a dash if none fits. **Forced** uses candidates before final pruning. On failure it shows the chain at the minimum higher budget. **Min** is the least work among one-column chains. **Sampler** is the expected prime replay charge in Forced. **Fits** compares Min with the budget independently of Law.
- Phases count arithmetic challenge executions through equation combination. This includes the sampled-prime phase when present, the nonempty joint draw, each outer round, the batching draw, each inner round and the standalone exponent phases. The count excludes the auxiliary opening, sparse and bridge phases, other families and any new ZK phases.

#### Capacity key

Capacities below are test inputs. Unlisted classes have zero capacity. The catalogue order is the 13 M opcodes followed by the 10 Xbigint flavours in `bitz/plan/catalog.rs::IntegerClass::ALL`.

| Case | Reserved records |
|---|---|
| W, M, R | RV64IM with MULW, MUL or REM alone, respectively. Capacity is 2^(n−7), 2^(n−8) or 2^(n−9). |
| XW, XM | M and Xbigint enabled, with the same capacities as W and M and no bigint records. |
| I, B | Xbigint alone with secp256k1 InvMod at 2^(n−10) or MulMod at 2^(n−11). |
| All | Each class has 2^k−1 records, k = 1 through 21 in output order. |
| Dense | Every class has 511, with another 2^24−2^20 for secp256k1 MulMod. This is the vector in `bitz/plan/tests_bigint.rs::xbigint_admitted_plan_can_exceed_cuda_eight_level_limit`. |
| Tiles | First 11 M classes have 1,023 each. The other classes have 511 each except secp256k1 MulMod with 2^24−2^15−1. |
| Near | At 32 all classes have 2^18−1 except secp256k1 MulMod with 685,145. At 33 the M, MulMod and InvMod capacities are 2^17−1, 2^20−1 and 2^18−1 respectively, except secp256k1 MulMod with 1,177,918. |
| Split | Each capacity is 2^(k−s)−1, where s = 32−n. In catalogue order k is `18 18 18 18 19 20 19 20 20 21 21 20 21 18 16 18 16 18 16 18 16 18 16`. |
| MIXM, DM | All M opcodes have 2^22−1, with another 2^23 for REM. MIXM enables Xbigint and DM uses DEFAULT. |
| Mix | REM at 2^24 and secp256k1 MulMod at 3 × 2^22. |
| P25, P26 | Integer capacities from the two distinct vectors in `binary-jolt-prover/src/continuation/run_profiles_generated.rs::RUN_PROFILES`, by `binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id`. I tested just the integer capacities at trace exponents 23 and 24, respectively. |

<details>
<summary>DEFAULT with M (85 capacity vectors)</summary>

| Case | n | Law | Today | Filter | Forced | Min | Sampler | Fits |
|---|---:|---|---|---:|---|---:|---:|---|
| W | 7 | yes | `4 8 1435 1 20 -` | 3713 | `7 1 3713 1 25 -` | 3713 | 0 | yes |
| W | 8 | yes | `4 16 1828 1 25 -` | 6330 | `8 1 6330 1 28 -` | 6330 | 0 | yes |
| W | 9 | yes | `6 8 2931 1 33 -` | 11874 | `9 1 11874 1 39 -` | 8755 | 0 | yes |
| W | 10 | yes | `6 16 3360 1 38 -` | 10988 | `9.8 1 14468 2 58 8/1/1` | 10962 | 0 | yes |
| W | 11 | yes | `8 8 7388 1 47 -` | - | `9x2 1 16120 2 65 9/1/1` | 12996 | 0 | yes |
| W | 12 | yes | `8 16 7852 1 53 -` | - | `9.8.9 1 18428 3 77 11/1/1` | 14949 | 0 | yes |
| W | 13 | yes | `8 32 8535 1 59 -` | - | `9x3 1 20080 3 84 12/1/1` | 17018 | 0 | yes |
| W | 14 | yes | `8 64 9562 1 65 -` | - | `9.8.9x2 1 22149 4 91 13/1/1` | 18670 | 0 | yes |
| W | 15 | yes | `9 64 15411 1 82 -` | - | `9x4 1 23801 4 98 14/1/1` | 20978 | 0 | yes |
| W | 16 | yes | `9 128 17256 1 89 -` | - | `9.8.9x3 1 26110 5 110 15/1/1` | 22630 | 0 | yes |
| W | 17 | yes | `9 256 20602 1 96 -` | - | `9x5 1 27761 5 117 16/1/1` | 24730 | 0 | yes |
| W | 18 | yes | `9 512 26951 1 103 -` | - | `9.8.9x4 1 29831 6 124 17/8/1` | 26382 | 0 | yes |
| W | 19 | yes | `9 1024 39308 1 110 -` | - | `9x6 1 31482 6 131 18/8/1` | 28421 | 0 | yes |
| W | 20 | yes | `9 2048 63678 1 117 -` | - | `9.8.9x5 1 33552 7 138 19/8/1` | 30072 | 0 | yes |
| W | 21 | yes | `9x4 64 27338 4 140 20/7/1` | - | `9x7 1 35204 7 145 20/7/1` | 32111 | 0 | yes |
| W | 22 | yes | `9x5 32 30205 5 152 21/6/1` | - | `9.8.9x6 1 37242 8 152 21/6/1` | 33763 | 0 | yes |
| W | 23 | yes | `10x4 16 44538 4 149 21/6/1` | - | `10.9x2.10x3 1 50525 6 154 21/6/1` | 36102 | 0 | yes |
| W | 24 | yes | `10x4 32 45256 4 156 22/5/2` | - | `10.9.10x4 1 53486 6 161 22/5/2` | 37754 | 0 | yes |
| W | 25 | yes | `10x4 64 46349 4 163 23/4/2` | - | `10x6 1 56447 6 168 23/4/2` | 39823 | 0 | yes |
| W | 26 | yes | `10x5 16 51460 5 175 24/4/2` | - | `10.9x2.10x4 1 57176 7 175 24/4/2` | 41475 | 0 | yes |
| W | 27 | yes | `11x4 16 82989 4 202 24/4/2` | - | `11x5 1 93800 5 208 24/4/2` | 43514 | 0 | yes |
| W | 28 | yes | `11x4 32 83743 4 210 25/4/2` | - | `11.10x3.11x2 1 89389 6 216 25/4/2` | 45166 | 0 | yes |
| W | 29 | yes | `12.11x2.12 16 134167 4 212 25/4/2` | - | `12.11x3.12 1 144978 5 218 25/4/2` | 47235 | 0 | yes |
| W | 30 | yes | `12.11.12x2 16 145020 4 220 26/4/2` | - | `12.11x2.12x2 1 155861 5 226 26/4/2` | 48887 | 0 | yes |
| W | 31 | yes | `12x4 16 155903 4 228 27/4/3` | - | `12.11.12x3 1 166713 5 234 27/4/3` | 50956 | 0 | yes |
| W | 32 | yes | `12x4 32 156656 4 236 28/4/3` | - | `12x5 1 177596 5 242 28/4/3` | 52608 | 0 | yes |
| W | 33 | yes | `12x4 64 157816 4 244 29/4/3` | - | `12.11x4.12 1 157474 6 250 29/4/3` | 57708 | 0 | yes |
| W | 34 | yes | `12.11x2.12x2 16 157790 5 258 30/3/3` | - | `12.11x3.12x2 1 168326 6 258 30/3/3` | 67867 | 0 | yes |
| M | 8 | yes | `4 16 23593 1 24 -` | 27347 | `8 1 27347 1 27 -` | 27347 | 21052 | yes |
| M | 9 | yes | `6 8 24402 1 33 -` | 32730 | `9 1 32730 1 39 -` | 29772 | 20891 | yes |
| M | 10 | yes | `6 16 24830 1 38 -` | 31844 | `9.8 1 35293 2 58 8/1/1` | 31844 | 20891 | yes |
| M | 11 | yes | `8 8 28374 1 47 -` | - | `9x2 1 36944 2 65 9/1/1` | 34012 | 20891 | yes |
| M | 12 | yes | `8 16 28869 1 53 -` | - | `9.8.9 1 39253 3 77 11/1/1` | 35804 | 20891 | yes |
| M | 13 | yes | `8 32 29520 1 59 -` | - | `9x3 1 40905 3 84 12/1/1` | 37874 | 20891 | yes |
| M | 14 | yes | `8 64 30578 1 65 -` | - | `9.8.9x2 1 43005 4 91 13/1/1` | 39525 | 20891 | yes |
| M | 15 | yes | `9 64 36267 1 82 -` | - | `9x4 1 44656 4 98 14/1/1` | 41834 | 20891 | yes |
| M | 16 | yes | `9 128 38111 1 89 -` | - | `9.8.9x3 1 46965 5 110 15/1/1` | 43486 | 20891 | yes |
| M | 17 | yes | `9 256 41457 1 96 -` | - | `9x5 1 48617 5 117 16/1/1` | 45555 | 20891 | yes |
| M | 18 | yes | `9 512 47807 1 103 -` | - | `9.8.9x4 1 50686 6 124 17/8/1` | 47207 | 20891 | yes |
| M | 19 | yes | `9 1024 60163 1 110 -` | - | `9x6 1 52338 6 131 18/8/1` | 49276 | 20891 | yes |
| M | 20 | yes | `9 2048 84534 1 117 -` | - | `9.8.9x5 1 54377 7 138 19/8/1` | 50928 | 20891 | yes |
| M | 21 | yes | `9x4 64 48193 4 140 20/7/1` | - | `9x7 1 56028 7 145 20/7/1` | 52967 | 20891 | yes |
| M | 22 | yes | `9x5 32 51030 5 152 21/6/1` | - | `9.8.9x6 1 58098 8 152 21/6/1` | 54618 | 20891 | yes |
| M | 23 | yes | `10x4 16 65234 4 149 21/6/1` | - | `10.9x2.10x3 1 71189 6 154 21/6/1` | 56958 | 20731 | yes |
| M | 24 | yes | `10x4 32 65952 4 156 22/5/2` | - | `10.9.10x4 1 74150 6 161 22/5/2` | 58609 | 20731 | yes |
| M | 25 | yes | `10x4 64 67045 4 163 23/4/2` | - | `10x6 1 77111 6 168 23/4/2` | 60648 | 20731 | yes |
| M | 26 | yes | `10x5 16 72155 5 175 24/4/2` | - | `10.9x2.10x4 1 77872 7 175 24/4/2` | 62300 | 20731 | yes |
| M | 27 | yes | `11x4 16 103524 4 202 24/4/2` | - | `11x5 1 114334 5 208 24/4/2` | 64369 | 20570 | yes |
| M | 28 | yes | `11x4 32 104277 4 210 25/4/2` | - | `11.10x3.11x2 1 109924 6 216 25/4/2` | 66021 | 20570 | yes |
| M | 29 | yes | `12.11x2.12 16 154412 4 212 25/4/2` | - | `12.11x3.12 1 165223 5 218 25/4/2` | 68090 | 20280 | yes |
| M | 30 | yes | `12.11.12x2 16 165264 4 220 26/4/2` | - | `12.11x2.12x2 1 176106 5 226 26/4/2` | 69742 | 20280 | yes |
| M | 31 | yes | `12x4 16 176147 4 228 27/4/3` | - | `12.11.12x3 1 186958 5 234 27/4/3` | 71811 | 20280 | yes |
| M | 32 | yes | `12x4 32 176901 4 236 28/4/3` | - | `12x5 1 197841 5 242 28/4/3` | 73463 | 20280 | yes |
| M | 33 | yes | `12x4 64 178060 4 244 29/4/3` | - | `12.11x4.12 1 177719 6 250 29/4/3` | 78564 | 20280 | yes |
| M | 34 | yes | `12.11x2.12x2 16 178035 5 258 30/3/3` | - | `12.11x3.12x2 1 188571 6 258 30/3/3` | 88563 | 20280 | yes |
| M | 35 | yes | `12.11.12x3 16 188887 5 266 31/2/3` | - | `12.11x2.12x3 1 199454 6 266 31/2/3` | 110592 | 20280 | yes |
| R | 9 | yes | `6 8 24967 1 32 -` | 33295 | `9 1 33295 1 38 -` | 30337 | 20891 | yes |
| R | 10 | yes | `6 16 25460 1 37 -` | 32444 | `9.8 1 35923 2 57 8/1/1` | 32444 | 20891 | yes |
| R | 11 | yes | `8 8 29039 1 46 -` | - | `9x2 1 37609 2 64 9/1/1` | 34647 | 20891 | yes |
| R | 12 | yes | `8 16 29568 1 52 -` | - | `9.8.9 1 39983 3 76 11/1/1` | 36504 | 20891 | yes |
| R | 13 | yes | `8 32 30285 1 58 -` | - | `9x3 1 41669 3 83 12/1/1` | 38638 | 20891 | yes |
| R | 14 | yes | `8 64 31377 1 64 -` | - | `9.8.9x2 1 43804 4 90 13/1/1` | 40355 | 20891 | yes |
| R | 15 | yes | `9 64 37131 1 81 -` | - | `9x4 1 45521 4 97 14/1/1` | 42698 | 20891 | yes |
| R | 16 | yes | `9 128 39010 1 88 -` | - | `9.8.9x3 1 47864 5 109 15/1/1` | 44385 | 20891 | yes |
| R | 17 | yes | `9 256 42421 1 95 -` | - | `9x5 1 49550 5 116 16/1/1` | 46519 | 20891 | yes |
| R | 18 | yes | `9 512 48805 1 102 -` | - | `9.8.9x4 1 51685 6 123 17/8/1` | 48236 | 20891 | yes |
| R | 19 | yes | `9 1024 61227 1 109 -` | - | `9x6 1 53402 6 130 18/8/1` | 50340 | 20891 | yes |
| R | 20 | yes | `9 2048 85632 1 116 -` | - | `9.8.9x5 1 55506 7 137 19/8/1` | 52027 | 20891 | yes |
| R | 21 | yes | `9x4 64 49327 4 139 20/7/1` | - | `9x7 1 57192 7 144 20/7/1` | 54130 | 20891 | yes |
| R | 22 | yes | `9x5 32 52259 5 151 21/6/1` | - | `9.8.9x6 1 59296 8 151 21/6/1` | 55847 | 20891 | yes |
| R | 23 | yes | `10x4 16 66497 4 148 21/6/1` | - | `10.9x2.10x3 1 72453 6 153 21/6/1` | 58221 | 20731 | yes |
| R | 24 | yes | `10x4 32 67250 4 155 22/5/2` | - | `10.9.10x4 1 75479 6 160 22/5/2` | 59908 | 20731 | yes |
| R | 25 | yes | `10x4 64 68408 4 162 23/4/2` | - | `10x6 1 78475 6 167 23/4/2` | 62012 | 20731 | yes |
| R | 26 | yes | `10x5 16 73553 5 174 24/4/2` | - | `10.9x2.10x4 1 79270 7 174 24/4/2` | 63728 | 20731 | yes |
| R | 27 | yes | `11x4 16 104987 4 201 24/4/2` | - | `11x5 1 115798 5 207 24/4/2` | 65832 | 20570 | yes |
| R | 28 | yes | `11x4 32 105805 4 209 25/4/2` | - | `11.10x3.11x2 1 111421 6 215 25/4/2` | 67519 | 20570 | yes |
| R | 29 | yes | `12.11x2.12 16 155975 4 211 25/4/2` | - | `12.11x3.12 1 166786 5 217 25/4/2` | 69653 | 20280 | yes |
| R | 30 | yes | `12.11.12x2 16 166892 4 219 26/4/2` | - | `12.11x2.12x2 1 177703 5 225 26/4/2` | 71370 | 20280 | yes |
| R | 31 | yes | `12x4 16 177810 4 227 27/4/3` | - | `12.11.12x3 1 188621 5 233 27/4/3` | 73444 | 20280 | yes |
| R | 32 | yes | `12x4 32 178629 4 235 28/4/3` | - | `12x5 1 199538 5 241 28/4/3` | 75161 | 20280 | yes |
| R | 33 | yes | `12x4 64 179823 4 243 29/4/3` | - | `12.11x4.12 1 179451 6 249 29/4/3` | 80326 | 20280 | yes |
| R | 34 | yes | `12.11x2.12x2 16 179832 5 257 30/3/3` | - | `12.11x3.12x2 1 190368 6 257 30/3/3` | 90360 | 20280 | yes |
| R | 35 | yes | `12.11.12x3 16 190750 5 265 31/2/3` | - | `12.11x2.12x3 1 201286 6 265 31/2/3` | 112455 | 20280 | yes |
| R | 36 | yes | `12x5 16 201667 5 273 32/1/4` | - | `12.11.12x4 1 212203 6 273 32/1/4` | 152525 | 20280 | yes |
| DM | 34 | yes | `12.11x2.12x2 16 211991 5 258 30/3/3` | - | `12.11x3.12x2 1 222527 6 258 30/3/3` | 122519 | 20280 | yes |

</details>

<details>
<summary>XBIGINT with only M capacities (57 capacity vectors)</summary>

| Case | n | Law | Today | Filter | Forced | Min | Sampler | Fits |
|---|---:|---|---|---:|---|---:|---:|---|
| XW | 7 | yes | `4 8 1435 1 20 -` | 3713 | `7 1 3713 1 25 -` | 3713 | 0 | yes |
| XW | 8 | yes | `4 16 1828 1 25 -` | 6330 | `8 1 6330 1 28 -` | 6330 | 0 | yes |
| XW | 9 | yes | `6 8 2931 1 33 -` | 11874 | `9 1 11874 1 39 -` | 8755 | 0 | yes |
| XW | 10 | yes | `6 16 3360 1 38 -` | 22033 | `10 1 22033 1 41 -` | 10962 | 0 | yes |
| XW | 11 | yes | `8 8 7388 1 47 -` | 42763 | `11 1 42763 1 54 -` | 12996 | 0 | yes |
| XW | 12 | yes | `8 16 7852 1 53 -` | 83058 | `12 1 83058 1 56 -` | 14949 | 0 | yes |
| XW | 13 | yes | `10 8 23229 1 63 -` | 25481 | `10x2 1 29209 2 74 10/1/1` | 17018 | 0 | yes |
| XW | 14 | yes | `10 16 23759 1 70 -` | 35640 | `12.9 1 87507 2 86 9/1/1` | 18670 | 0 | yes |
| XW | 15 | yes | `12 8 84422 1 81 -` | 46492 | `12.10 1 90504 2 94 10/1/1` | 20978 | 0 | yes |
| XW | 16 | yes | `12 16 84988 1 89 -` | 66707 | `12.11 1 96150 2 102 11/1/1` | 22630 | 0 | yes |
| XW | 17 | yes | `12 32 85772 1 97 -` | - | `12x2 1 107002 2 110 12/1/1` | 24730 | 0 | yes |
| XW | 18 | yes | `12 64 86901 1 105 -` | - | `12.10x2 1 97629 3 124 14/1/1` | 26382 | 0 | yes |
| XW | 19 | yes | `12 128 88811 1 113 -` | - | `12.10.11 1 103275 3 132 15/1/1` | 28421 | 0 | yes |
| XW | 20 | yes | `12 256 92193 1 121 -` | - | `12.11x2 1 108890 3 140 16/1/1` | 30072 | 0 | yes |
| XW | 21 | yes | `12 512 98609 1 129 -` | - | `12.11.12 1 119773 3 148 17/8/1` | 32111 | 0 | yes |
| XW | 22 | yes | `12 1024 111001 1 137 -` | - | `12x3 1 130625 3 156 18/8/1` | 33763 | 0 | yes |
| XW | 23 | yes | `12x2 64 110844 2 158 18/8/1` | - | `12.10.11x2 1 115740 4 164 19/8/1` | 36102 | 0 | yes |
| XW | 24 | yes | `12x2 128 112755 2 166 19/8/1` | - | `12.11x3 1 121386 4 172 20/7/1` | 37754 | 0 | yes |
| XW | 25 | yes | `12x2 256 116136 2 174 20/7/1` | 56447 | `12.10x3.11 1 117219 5 186 21/6/1` | 39823 | 0 | yes |
| XW | 26 | yes | `12x2 512 122552 2 182 21/6/1` | - | `12.10x2.11x2 1 122865 5 194 22/5/2` | 41475 | 0 | yes |
| XW | 27 | yes | `12.11x3 8 122719 4 196 23/4/2` | - | `12.10.11x3 1 128480 5 202 23/4/2` | 43514 | 0 | yes |
| XW | 28 | yes | `12.11x3 16 123284 4 204 24/4/2` | 63098 | `12.10x4.11 1 124069 6 210 24/4/2` | 45166 | 0 | yes |
| XW | 29 | yes | `12.10.11x3 4 129356 5 218 25/4/2` | - | `12.10x3.11x2 1 129715 6 218 25/4/2` | 47235 | 0 | yes |
| XW | 30 | yes | `12.10x3.11x2 2 130113 6 226 26/4/2` | 100650 | `12.10x6 1 125274 7 226 26/4/2` | 48887 | 0 | yes |
| XW | 31 | yes | `12.10x3.11x2 4 130561 6 234 27/4/3` | 106296 | `12.10x5.11 1 130889 7 234 27/4/3` | 50956 | 0 | yes |
| XW | 32 | yes | `12.10x6 4 126119 7 242 28/4/3` | - | `12.9.10x6 1 129066 8 242 28/4/3` | 52608 | 0 | yes |
| XW | 33 | yes | `12.9.10x6 2 129494 8 250 29/4/3` | - | `12.9x3.10x5 1 130198 9 256 29/4/3` | 57708 | 0 | yes |
| XW | 34 | yes | `12.9.10x6 4 129912 8 258 30/3/3` | 113115 | `12.9x5.10x4 1 130993 10 264 30/3/3` | 67867 | 0 | yes |
| XM | 8 | yes | `4 16 23593 1 24 -` | 27347 | `8 1 27347 1 27 -` | 27347 | 21052 | yes |
| XM | 9 | yes | `6 8 24402 1 33 -` | 32730 | `9 1 32730 1 39 -` | 29772 | 20891 | yes |
| XM | 10 | yes | `6 16 24830 1 38 -` | 42698 | `10 1 42698 1 41 -` | 31844 | 20731 | yes |
| XM | 11 | yes | `8 8 28374 1 47 -` | 63298 | `11 1 63298 1 54 -` | 34012 | 20570 | yes |
| XM | 12 | yes | `8 16 28869 1 53 -` | 103303 | `12 1 103303 1 56 -` | 35804 | 20280 | yes |
| XM | 13 | yes | `10 8 43894 1 63 -` | 46015 | `10x2 1 49904 2 74 10/1/1` | 37874 | 20731 | yes |
| XM | 14 | yes | `10 16 44424 1 70 -` | 56174 | `12.9 1 107752 2 86 9/1/1` | 39525 | 20280 | yes |
| XM | 15 | yes | `12 8 104666 1 81 -` | 66736 | `12.10 1 110748 2 94 10/1/1` | 41834 | 20280 | yes |
| XM | 16 | yes | `12 16 105232 1 89 -` | 86951 | `12.11 1 116394 2 102 11/1/1` | 43486 | 20280 | yes |
| XM | 17 | yes | `12 32 106016 1 97 -` | - | `12x2 1 127246 2 110 12/1/1` | 45555 | 20280 | yes |
| XM | 18 | yes | `12 64 107145 1 105 -` | - | `12.10x2 1 117873 3 124 14/1/1` | 47207 | 20280 | yes |
| XM | 19 | yes | `12 128 109056 1 113 -` | - | `12.10.11 1 123488 3 132 15/1/1` | 49276 | 20280 | yes |
| XM | 20 | yes | `12 256 112437 1 121 -` | - | `12.11x2 1 129134 3 140 16/1/1` | 50928 | 20280 | yes |
| XM | 21 | yes | `12 512 118853 1 129 -` | - | `12.10x3 1 124723 4 148 17/8/1` | 52967 | 20280 | yes |
| XM | 22 | yes | `12x2 32 129929 2 150 17/8/1` | - | `12.10x2.11 1 130339 4 156 18/8/1` | 54618 | 20280 | yes |
| XM | 23 | yes | `12.11 128 122116 2 158 18/8/1` | - | `12.9.10x3 1 128821 5 170 19/8/1` | 56958 | 20280 | yes |
| XM | 24 | yes | `12.11 256 125498 2 166 19/8/1` | - | `12.9x3.10x2 1 129647 6 178 20/7/1` | 58609 | 20280 | yes |
| XM | 25 | yes | `12.10x3 16 126653 4 180 21/6/1` | 77111 | `12.9x5.10 1 130443 7 186 21/6/1` | 60648 | 20280 | yes |
| XM | 26 | yes | `12.10x3 32 127406 4 188 22/5/2` | - | `11.10.11x3 1 108719 5 200 23/4/2` | 62300 | 20570 | yes |
| XM | 27 | yes | `12.9x3.10x2 8 130980 6 202 23/4/2` | - | `11x5 1 114334 5 208 24/4/2` | 64369 | 20570 | yes |
| XM | 28 | yes | `12.8.9x6 8 130884 8 210 24/4/2` | 83794 | `11x4.12 1 124927 5 216 25/4/2` | 66021 | 20280 | yes |
| XM | 29 | yes | `12.9x6 32 130129 7 218 25/4/2` | - | `11.10x2.11x3 1 115569 6 224 26/4/2` | 68090 | 20570 | yes |
| XM | 30 | yes | `11.10.11x4 1 121185 6 232 27/4/3` | 121185 | `11.10.11x4 1 121185 6 232 27/4/3` | 69742 | 20570 | yes |
| XM | 31 | yes | `11x6 1 126830 6 240 28/4/3` | 126830 | `11x6 1 126830 6 240 28/4/3` | 71811 | 20570 | yes |
| XM | 32 | yes | `11x6 2 127228 6 248 29/4/3` | - | `11.10x3.11x3 1 122358 7 248 29/4/3` | 73463 | 20570 | yes |
| XM | 33 | yes | `11x6 4 127676 6 256 30/3/3` | - | `11.10x2.11x4 1 128004 7 256 30/3/3` | 78564 | 20570 | yes |
| XM | 34 | yes | `11.10x2.11x4 2 128432 7 264 31/2/3` | - | `11.10x5.11x2 1 123563 8 264 31/2/3` | 88563 | 20570 | yes |
| XM | 35 | yes | `11.10x2.11x4 4 128850 7 272 32/1/4` | - | `11.10x4.11x3 1 129178 8 272 32/1/4` | 110592 | 20570 | yes |
| MIXM | 34 | yes | `10x8 8 125597 8 231 32/1/4` | - | `10.9x3.10x6 1 129122 10 236 32/1/4` | 122519 | 20731 | yes |

</details>

<details>
<summary>XBIGINT with only bigint capacities (53 capacity vectors)</summary>

| Case | n | Law | Today | Filter | Forced | Min | Sampler | Fits |
|---|---:|---|---|---:|---|---:|---:|---|
| I | 10 | yes | `6 16 24954 1 36 -` | 42822 | `10 1 42822 1 39 -` | 31968 | 20731 | yes |
| I | 11 | yes | `8 8 28498 1 45 -` | 63391 | `11 1 63391 1 52 -` | 34106 | 20570 | yes |
| I | 12 | yes | `8 16 28993 1 51 -` | 103427 | `12 1 103427 1 54 -` | 35928 | 20280 | yes |
| I | 13 | yes | `10 8 44018 1 61 -` | 46139 | `10x2 1 50029 2 72 10/1/1` | 37998 | 20731 | yes |
| I | 14 | yes | `10 16 44548 1 68 -` | 56268 | `12.9 1 107845 2 84 9/1/1` | 39649 | 20280 | yes |
| I | 15 | yes | `12 8 104760 1 79 -` | 66860 | `12.10 1 110872 2 92 10/1/1` | 41958 | 20280 | yes |
| I | 16 | yes | `12 16 105356 1 87 -` | 87045 | `12.11 1 116488 2 100 11/1/1` | 43610 | 20280 | yes |
| I | 17 | yes | `12 32 106110 1 95 -` | - | `12x2 1 127371 2 108 12/1/1` | 45679 | 20280 | yes |
| I | 18 | yes | `12 64 107269 1 103 -` | - | `12.10x2 1 117997 3 122 14/1/1` | 47331 | 20280 | yes |
| I | 19 | yes | `12 128 109149 1 111 -` | - | `12.10.11 1 123613 3 130 15/1/1` | 49400 | 20280 | yes |
| I | 20 | yes | `12 256 112561 1 119 -` | - | `12.11x2 1 129258 3 138 16/1/1` | 51052 | 20280 | yes |
| I | 21 | yes | `12 512 118947 1 127 -` | - | `12.10x3 1 124848 4 146 17/8/1` | 53091 | 20280 | yes |
| I | 22 | yes | `12x2 32 130053 2 148 17/8/1` | - | `12.10x2.11 1 130463 4 154 18/8/1` | 54743 | 20280 | yes |
| I | 23 | yes | `12.11 128 122240 2 156 18/8/1` | - | `12.9.10x3 1 128945 5 168 19/8/1` | 57082 | 20280 | yes |
| I | 24 | yes | `12.11 256 125622 2 164 19/8/1` | - | `12.9x3.10x2 1 129772 6 176 20/7/1` | 58733 | 20280 | yes |
| I | 25 | yes | `12.10x3 16 126777 4 178 21/6/1` | 77236 | `12.9x5.10 1 130567 7 184 21/6/1` | 60772 | 20280 | yes |
| I | 26 | yes | `12.10x3 32 127530 4 186 22/5/2` | - | `11.10.11x3 1 108843 5 198 23/4/2` | 62424 | 20570 | yes |
| I | 27 | yes | `12.8.9x6 4 130521 8 200 23/4/2` | - | `11x5 1 114458 5 206 24/4/2` | 64493 | 20570 | yes |
| I | 28 | yes | `12.8.9x6 8 131008 8 208 24/4/2` | 83918 | `11x4.12 1 125051 5 214 25/4/2` | 66145 | 20280 | yes |
| I | 29 | yes | `12.9x6 32 130253 7 216 25/4/2` | - | `11.10x2.11x3 1 115663 6 222 26/4/2` | 68214 | 20570 | yes |
| I | 30 | yes | `11.10.11x4 1 121309 6 230 27/4/3` | 121309 | `11.10.11x4 1 121309 6 230 27/4/3` | 69866 | 20570 | yes |
| I | 31 | yes | `11x6 1 126924 6 238 28/4/3` | 126924 | `11x6 1 126924 6 238 28/4/3` | 71905 | 20570 | yes |
| I | 32 | yes | `11x6 2 127352 6 246 29/4/3` | - | `11.10x3.11x3 1 122482 7 246 29/4/3` | 73557 | 20570 | yes |
| I | 33 | yes | `11x6 4 127800 6 254 30/3/3` | - | `11.10x2.11x4 1 128128 7 254 30/3/3` | 78688 | 20570 | yes |
| I | 34 | yes | `11.10x2.11x4 2 128526 7 262 31/2/3` | - | `11.10x5.11x2 1 123687 8 262 31/2/3` | 88656 | 20570 | yes |
| I | 35 | yes | `11.10x2.11x4 4 128974 7 270 32/1/4` | - | `11.10x4.11x3 1 129302 8 270 32/1/4` | 110716 | 20570 | yes |
| I | 36 | no | `- - - - - -` | - | `12.9x12 1 150752 13 278 32/1/4` | 150752 | 20280 | **no** |
| B | 11 | yes | `8 8 28556 1 44 -` | 63449 | `11 1 63449 1 51 -` | 34164 | 20570 | yes |
| B | 12 | yes | `8 16 29020 1 50 -` | 103485 | `12 1 103485 1 53 -` | 35956 | 20280 | yes |
| B | 13 | yes | `10 8 44076 1 60 -` | 46197 | `10x2 1 50087 2 71 10/1/1` | 38056 | 20731 | yes |
| B | 14 | yes | `10 16 44606 1 67 -` | 56326 | `12.9 1 107903 2 83 9/1/1` | 39707 | 20280 | yes |
| B | 15 | yes | `12 8 104818 1 78 -` | 66918 | `12.10 1 110930 2 91 10/1/1` | 42016 | 20280 | yes |
| B | 16 | yes | `12 16 105414 1 86 -` | 87102 | `12.11 1 116546 2 99 11/1/1` | 43668 | 20280 | yes |
| B | 17 | yes | `12 32 106168 1 94 -` | - | `12x2 1 127428 2 107 12/1/1` | 45737 | 20280 | yes |
| B | 18 | yes | `12 64 107327 1 102 -` | - | `12.10x2 1 118055 3 121 14/1/1` | 47389 | 20280 | yes |
| B | 19 | yes | `12 128 109207 1 110 -` | - | `12.10.11 1 123671 3 129 15/1/1` | 49428 | 20280 | yes |
| B | 20 | yes | `12 256 112619 1 118 -` | - | `12.11x2 1 129316 3 137 16/1/1` | 51079 | 20280 | yes |
| B | 21 | yes | `12 512 119005 1 126 -` | - | `12.10x3 1 124875 4 145 17/8/1` | 53149 | 20280 | yes |
| B | 22 | yes | `12x2 32 130111 2 147 17/8/1` | - | `12.10x2.11 1 130521 4 153 18/8/1` | 54801 | 20280 | yes |
| B | 23 | yes | `12.11 128 122298 2 155 18/8/1` | - | `12.9.10x3 1 129003 5 167 19/8/1` | 57140 | 20280 | yes |
| B | 24 | yes | `12.11 256 125680 2 163 19/8/1` | - | `12.9x3.10x2 1 129829 6 175 20/7/1` | 58791 | 20280 | yes |
| B | 25 | yes | `12.10x3 16 126804 4 177 21/6/1` | 77294 | `12.9x5.10 1 130625 7 183 21/6/1` | 60830 | 20280 | yes |
| B | 26 | yes | `12.10x3 32 127588 4 185 22/5/2` | - | `11.10.11x3 1 108871 5 197 23/4/2` | 62482 | 20570 | yes |
| B | 27 | yes | `12.8.9x6 4 130549 8 199 23/4/2` | - | `11x5 1 114516 5 205 24/4/2` | 64521 | 20570 | yes |
| B | 28 | yes | `12.8.9x6 8 131036 8 207 24/4/2` | 83945 | `11x4.12 1 125079 5 213 25/4/2` | 66172 | 20280 | yes |
| B | 29 | yes | `12.9x6 32 130281 7 215 25/4/2` | - | `11.10x2.11x3 1 115721 6 221 26/4/2` | 68272 | 20570 | yes |
| B | 30 | yes | `11.10.11x4 1 121367 6 229 27/4/3` | 121367 | `11.10.11x4 1 121367 6 229 27/4/3` | 69924 | 20570 | yes |
| B | 31 | yes | `11x6 1 126982 6 237 28/4/3` | 126982 | `11x6 1 126982 6 237 28/4/3` | 71963 | 20570 | yes |
| B | 32 | yes | `11x6 2 127410 6 245 29/4/3` | - | `11.10x3.11x3 1 122540 7 245 29/4/3` | 73615 | 20570 | yes |
| B | 33 | yes | `11x6 4 127858 6 253 30/3/3` | - | `11.10x2.11x4 1 128186 7 253 30/3/3` | 78746 | 20570 | yes |
| B | 34 | yes | `11.10x2.11x4 2 128584 7 261 31/2/3` | - | `11.10x5.11x2 1 123714 8 261 31/2/3` | 88714 | 20570 | yes |
| B | 35 | yes | `11.10x2.11x4 4 129032 7 269 32/1/4` | - | `11.10x4.11x3 1 129360 8 269 32/1/4` | 110774 | 20570 | yes |
| B | 36 | no | `- - - - - -` | - | `12.9x12 1 150780 13 277 32/1/4` | 150780 | 20280 | **no** |

</details>

<details>
<summary>XBIGINT with both families (31 capacity vectors)</summary>

| Case | n | Law | Today | Filter | Forced | Min | Sampler | Fits |
|---|---:|---|---|---:|---|---:|---:|---|
| All | 14 | yes | `10 16 49036 1 69 -` | 60755 | `12.9 1 112333 2 85 9/1/1` | 44137 | 20280 | yes |
| All | 16 | yes | `12 16 110943 1 88 -` | 92631 | `12.11 1 122074 2 101 11/1/1` | 49196 | 20280 | yes |
| All | 17 | yes | `12 32 112638 1 96 -` | - | `12.9.10 1 121499 3 115 13/1/1` | 52208 | 20280 | yes |
| All | 18 | yes | `12 64 115086 1 104 -` | - | `12.10x2 1 125814 3 123 14/1/1` | 55148 | 20280 | yes |
| All | 19 | yes | `12 128 118615 1 112 -` | - | `12.9x2.10 1 128259 4 131 15/1/1` | 58836 | 20280 | yes |
| All | 20 | yes | `12 256 123696 1 120 -` | - | `12.9x4 1 131060 5 145 16/1/1` | 62187 | 20280 | yes |
| All | 21 | yes | `11 1024 104629 1 134 -` | - | `11.12x2 1 123963 3 153 18/8/1` | 66386 | 20280 | yes |
| All | 22 | yes | `11.12 64 106323 2 155 18/8/1` | - | `11.10.11x2 1 111509 4 161 19/8/1` | 70179 | 20570 | yes |
| All | 23 | yes | `11.12 128 110539 2 163 19/8/1` | - | `11x4 1 119460 4 169 20/7/1` | 74823 | 20570 | yes |
| All | 24 | yes | `11.12 256 116452 2 171 20/7/1` | - | `11.10x3.11 1 117824 5 183 21/6/1` | 79006 | 20570 | yes |
| All | 25 | yes | `11.12 512 125563 2 179 21/6/1` | 100235 | `11.10x2.11x2 1 126196 5 191 22/5/2` | 83771 | 20570 | yes |
| All | 26 | yes | `11x4 8 128941 4 193 23/4/2` | - | `11.10x5 1 124676 6 199 23/4/2` | 88314 | 20570 | yes |
| All | 27 | yes | `11.10.11x2 32 127762 4 201 24/4/2` | - | `11.9x2.10x4 1 128589 7 207 24/4/2` | 93469 | 20570 | yes |
| All | 28 | yes | `11.9x3.10x3 4 129719 7 215 25/4/2` | 116205 | `11.9x7.10 1 130770 9 221 25/4/2` | 98433 | 20570 | yes |
| All | 29 | yes | `11.9x7 16 129051 8 223 26/4/2` | - | `10.9x2.10x5 1 120442 8 195 27/4/3` | 104009 | 20731 | yes |
| All | 30 | yes | `10x7 4 124158 7 202 28/4/3` | - | `10.9.10x6 1 127105 8 202 28/4/3` | 109363 | 20731 | yes |
| All | 31 | yes | `10.9x2.10x5 4 128785 8 209 29/4/3` | - | `10.9x6.10x3 1 129800 10 214 29/4/3` | 115299 | 20731 | yes |
| All | 32 | yes | `10.9x3.10x4 16 130867 8 216 30/3/3` | - | `9x5.10x5 1 129656 10 226 31/2/3` | 121012 | 20731 | yes |
| All | 33 | no | `10.9x8 128 130927 9 228 31/2/3` | - | `9x13 1 130400 13 233 32/1/4` | 130400 | 20891 | yes |
| All | 34 | no | `- - - - - -` | - | `10.9x12 1 144882 13 235 32/1/4` | 144882 | 20731 | **no** |
| All | 35 | no | `- - - - - -` | - | `11.9x12 1 171589 13 277 32/1/4` | 171589 | 20570 | **no** |
| Dense | 35 | yes | `11.9x11 4 130421 12 275 32/1/4` | - | `11.9x12 1 133367 13 275 32/1/4` | 133367 | 20570 | **no** |
| Tiles | 35 | yes | `11.8.9x10 8 131032 12 275 32/1/4` | - | `11.9x12 1 135179 13 275 32/1/4` | 135179 | 20570 | **no** |
| Near | 32 | yes | `9x4.10x4 32 130097 8 221 31/2/3` | - | `8.9x12 1 129683 13 231 32/1/4` | 129683 | 20891 | yes |
| Near | 33 | yes | `9x11 16 130966 11 232 32/1/4` | - | `9x13 1 136682 13 232 32/1/4` | 136682 | 20891 | **no** |
| Split | 32 | yes | `9x10 32 130697 10 227 31/2/3` | - | `8.9x12 1 134255 13 232 32/1/4` | 134255 | 20891 | **no** |
| Split | 31 | yes | `10.9x7 128 130754 8 210 29/4/3` | - | `9x12 1 130528 12 220 30/3/3` | 127466 | 20891 | yes |
| Split | 30 | yes | `10.9x4.10x3 8 130553 8 203 28/4/3` | - | `9.10x7 1 131043 8 208 29/4/3` | 120499 | 20731 | yes |
| Mix | 35 | yes | `11.10x5.11x2 2 126184 8 270 32/1/4` | - | `11.10x8 1 121650 9 276 32/1/4` | 112816 | 20570 | yes |
| P25 | 32 | yes | `11.10.11x4 4 129828 6 247 29/4/3` | - | `11.10x3.11x3 1 130156 7 247 29/4/3` | 81230 | 20570 | yes |
| P26 | 33 | yes | `11.10x3.11x3 2 130813 7 255 30/3/3` | - | `11.10x6.11 1 125974 8 255 30/3/3` | 86590 | 20570 | yes |

</details>

### Costs when one column fails

These are all the failures, including four diagnostic rows outside the law. The schedule fields follow the same order as above. A dash under the narrowest schedule means even the unrestricted minimum exceeds the current budget.

| Case | n | Extra budget for one | Narrowest feasible schedule | Cheapest by work at any width |
|---|---:|---:|---|---|
| I | 36 | 19680 | `-` | `12.9x9 64 143126 10 278 32/1/4` |
| B | 36 | 19708 | `-` | `12.9x9 64 143184 10 277 32/1/4` |
| All | 34 | 13810 | `-` | `10.9x9 64 137256 10 235 32/1/4` |
| All | 35 | 40517 | `-` | `11.9x9 64 163994 10 277 32/1/4` |
| Dense | 35 | 2295 | `11.9x11 4 130421 12 275 32/1/4` | `11.9x9 64 125772 10 275 32/1/4` |
| Tiles | 35 | 4107 | `11.8.9x10 8 131032 12 275 32/1/4` | `11.9x9 64 127583 10 275 32/1/4` |
| Near | 33 | 5610 | `9x11 16 130966 11 232 32/1/4` | `9x10 64 129086 10 232 32/1/4` |
| Split | 32 | 3183 | `8.9x9.10 8 130840 11 232 32/1/4` | `8.9x9 64 126660 10 232 32/1/4` |

The following work totals use the minimum one-column chain. Chain includes the shared forest. Fixed includes the integer front end and any late batch. Transcript is the extra block charge in the selector. The selector rounds up the sum once after adding the already rounded sampler charge.

| Case | n | Front-end Fq products | Chain | Sampler | Fixed | Transcript | Minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| I | 36 | 345 | 123847.20 | 20280 | 2554.80 | 4069.80 | 150752 |
| B | 36 | 399 | 123847.20 | 20280 | 2612.76 | 4039.20 | 150780 |
| All | 34 | 33267 | 62118.72 | 20731 | 57564.28 | 4467.60 | 144882 |
| All | 35 | 36086 | 83624.48 | 20570 | 62284.24 | 5110.20 | 171589 |
| Dense | 35 | 13227 | 83624.48 | 20570 | 24307.08 | 4865.40 | 133367 |
| Tiles | 35 | 14310 | 83624.48 | 20570 | 26118.80 | 4865.40 | 135179 |
| Near | 33 | 34478 | 52063.04 | 20891 | 59351.72 | 4375.80 | 136682 |
| Split | 32 | 35940 | 47035.20 | 20891 | 61891.80 | 4437.00 | 134255 |

## Method

### Planner costs

A **column chain** starts with a table of 2^n logical bits. A level splits it into 2^r rows and 2^(n−r) columns. The prover commits a 128-bit partial sum for each nonterminal column. The next exponent is n−r+7. Only r ≥ 8 and n > r permit another level. See `bitz/plan/geometry.rs::Level::continuation`.

The **terminal** is the last level. The clear prover sends its column sums. The verifier checks their weighted sum modulo the prime, combines their exponentials and checks parity. A single column means r = n at that level. Earlier levels can still have many columns. See `bitz/exponent/mod.rs::PublicInput::check_target`, `bitz/exponent/mod.rs::terminal_root` and `bitz/exponent/claims.rs::level_parity`.

The **work budget** limits modeled verifier work in binary-field multiplication equivalents. The weights are 1 per binary-field product, 41/25 per prime-field product, 15 per exponentiation and 153/5 per permutation. The selector includes the integer polynomial checks, late sparse batch, level and shared forest costs, sampler replay and transcript blocks. It checks auxiliary symbol bytes separately. DEFAULT scores expected bytes plus penalties for work, levels and symbols. XBIGINT minimizes expected bytes before breaking ties. A winning chain can therefore cost more work than the minimum. See `bitz/plan/version.rs::BitzVersion::DEFAULT`, `bitz/plan/schedule.rs::cost`, `bitz/plan/sampler.rs::expected_charge` and `bitz/plan/schedule.rs::ScheduleRequest::select`.

### Reachable sizes and live counts

For these per-class layouts, n is the ceiling of the base-two logarithm of the sum of capacity times logical width. The layout widens classes only within spare space. The M family spans 128–320 bits per record with at most 2^27 records. Xbigint records use 1,024 or 1,281 bits. Every branch of the Xbigint record law implies at most 2^35 logical bits, even when only M records are present. See `binary-jolt-arith/src/family/capacity/slots.rs::optimal_widen_mask`, `bitz/plan/catalog.rs::IntegerClass::descriptor` and `admission/descriptor/versions.rs::IntegerRecordBudget::xbigint_branches`.

The experiment in `bitz/plan/schedule/e5.rs::e5_bitz_planner_sweep` used committed SHA3-256 descriptor fixtures and the smallest positive trace exponent covering the sum of the integer capacities. It checked each binding with `admission/descriptor/capacity.rs::RegistrationDescriptor::check_capacities` and rebound the live prefixes with `bitz/piop/layout.rs::IntegerLayout::bind_bigint_counts`. It recovered capacities from the bound layout and captured the request from `bitz/plan/mod.rs::plan_present`. It compared the result with `bitz/prepared.rs::plan_records` or `bitz/plan/mod.rs::plan_bigint_records`.

### Candidate and cost checks

The test read `bitz/plan/schedule/frontier.rs::ROWS` via `bitz/plan/schedule/generate.rs::tabled_bucket`. Direct selection agreed with `bitz/plan/schedule.rs::ScheduleRequest::plan` and, for Xbigint, `bitz/plan/schedule/cut.rs::BigintFrontier::schedule_for`. The last-request key includes the request and version. The cut cache fixes the Xbigint model. For the small DEFAULT cross-check, the test enumerated all opcode capacities through 2^10 logical bits at trace exponent 3. Larger layouts have no one-column candidates in the checked-in table.

For the forced search, `bitz/plan/schedule/e5.rs::Sweep::bounded` filtered `bitz/plan/schedule/generate.rs::candidates` before `bitz/plan/schedule/generate.rs::prune_bucket`. Earlier Pareto comparisons group equal batch geometry and length. Within a group a dominating chain has no more terminal elements, which preserves an upper bound on terminal width. The test used the same selector, prime rules, row tiers and auxiliary limits for both searches. It never wrote a frontier.

`bitz/plan/schedule/e5.rs::minimum` varied only the work cap in direct test calls to the selector. It checked success at the minimum and rejection one unit below. The test counted exponent executions with `grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows`, checked the planned root against `bitz/plan/aux.rs::AuxRoot::planned` and obtained the WHIR depth from `bitz/auxiliary/mod.rs::AuxSource::schedule`.

The test printed chain and fixed costs in units of 1/25. I recovered the transcript block count by taking the floor of (rounded minimum − chain − sampler − fixed) / 30.6. The final rounding adds less than one unit, which cannot change this integer count. For B at 36, the 132 blocks add 4,039.20 units. The total is 150,779.16 before rounding.

### Reproduction

I ran these commands from the repository root. Nextest reported one pass. This report retains the output as tables. The 226 per-capacity lines each cover three live bindings. The frontier counts are grouped by consecutive equal values, and the cost rows above convert scaled integers to work units. The all-targets verifier check and Clippy passed without diagnostics on the final run.

```bash
export CARGO_BUILD_JOBS=5
cargo nextest run --locked --cargo-quiet -p binary-jolt-verifier --features test-utils e5_bitz_planner_sweep --success-output immediate
rc=$?
if [ "$rc" != 0 ]; then exit "$rc"; fi
```

```bash
export CARGO_BUILD_JOBS=5
cargo check --locked -q -p binary-jolt-verifier --all-targets --features test-utils
```

```bash
export CARGO_BUILD_JOBS=5
cargo clippy --locked -q -p binary-jolt-verifier --all-targets --features test-utils --no-deps -- -D warnings
```

## Limits

I did not enumerate all large capacity vectors, run whole proofs, measure proving or verification time, or test joint placement, statement caches, CUDA or shared ticks with Keccak. These checks cover arithmetic scheduling before placement. The model uses current auxiliary closing estimates. It does not include ZK pads, a committed quotient, a masked terminal proof or a new opening. A single-level chain has no current auxiliary root. S5 still needs storage for its quotient.

## Changes for S5 and M7

1. **Keep one column and test each capacity vector.** Require a feasible constrained schedule as part of ZK admission. This retains 132 of the 136 XBIGINT vectors that pass today's capacity check. An Xbigint ceiling of 31 would drop all four observed failures along with 21 feasible vectors, including P25 and P26. It gives no general guarantee below 32. Keep the separate RV64IM limit. Xbigint at 36 would require a record-law change even if a schedule fit.
2. **Raise the ZK budget to retain all tested vectors that pass the record law.** The smallest such Xbigint budget is 136,682, up 5,610 units. This is a lower bound on the budget needed for full coverage before adding ZK costs. The consult's proposed 160,000 also covers the two single-class stress cases at 36. Both canonical models rejected even a one-unit change with `FrontierVersion` in `bitz/plan/version.rs::BitzVersion::check_execution_model`. Give the ZK execution model and caches distinct identities, including the terminal rule and budget. Constrain candidates before final pruning, generate a separate table and check it against the generator. Leave the clear table and cache entries unchanged.
3. **Allow a wider terminal if the budget stays fixed.** A limit of 16 columns covers all four failures within the current record law in today's cost model. For C columns the verifier has C−1 more partials and exponentiations. The column coefficients are public challenges in `bitz/leaves.rs::query_tensor` and `bitz/tensor.rs::CoefficientTensor::table`. Hence the weighted target adds C−1 public-scalar products and zero hidden-by-hidden products over the prime field. The outer zero-check's product count in `bitz/piop/verify.rs::OuterChallenges::check_residual` does not depend on C.

For a concrete **estimate** of hidden binary-field products, suppose S5 computes each secret power directly from its 128 hidden bits. Each bit selects between one and a public power from `bitz/generator.rs::partial_bases` by an affine expression. Multiplying 128 such factors takes 127 binary products. Relative to the same construction at one column, 4, 8 and 16 columns add 381, 889 and 1,905 hidden products respectively. This estimate excludes the cost of binding bits to residues and quotients. The clear cost of three binary-field multiplications per column in `bitz/plan/schedule.rs::counts` does not measure those hidden products. The shared arity-four check uses three binary products per layer regardless of width at fixed row maximum, as in `bitz/exponent/batch.rs::BatchGeometry::layers` and `bitz/exponent/gkr.rs::LayerVerifier::verify`.

RESULT: changes-plan Mixed Xbigint rows can exceed budget at 32, 33 and 35. Check each capacity vector.
