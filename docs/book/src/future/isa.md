# Bit manipulation, atomic, compressed and system instructions

Binary Jolt Epoch 1 proves RV64I with up to six add-ons (M, Zicclsm, Zbc, Xgf128, Xkeccak and
Xbigint), one instruction per cycle. Two gaps remain in the instruction set. First, Ethereum block
guests spend millions of cycles on byte swaps, scaled indexing adds and rotations that the ratified
RISC-V bit-manipulation extension B (Zba, Zbb and Zbs) collapses into single instructions. Second,
stock bare-metal Rust toolchains and the upstream Jolt guest runtime emit atomic memory operations
(A = Zaamo + Zalrsc), 16-bit compressed instructions (Zca), machine-mode CSR accesses (Zicsr) and
ECALL/MRET trap paths, which Epoch 1 rejects.

This chapter presents the unified post-Epoch-1 ISA architecture that supports all four add-ons (B,
A, Sys and Zca) together across both transparent proofs and zero-knowledge proofs while keeping one
cycle per executed instruction, zero new base-trace columns, five routers with 17 short slots and a
single 256-lane static bytecode sheet (239 of 256 lanes used). The protocol extensions below are
not implemented yet (Epoch 1 already includes system-page layout-reserve helpers and reserved
family placeholders, with no prover, verifier or decoder integration). Implementation is scheduled
after Epoch 1 zero-knowledge mode, and its ordering relative to the other post-Epoch-1 format
changes (before, after or bundled into the same format cut) is not yet decided; references below to
Epoch 2 denote the target format cut relative to Epoch 1 and shift mechanically if another format
cut lands first.

| Extension | Instructions | Row | Proof object |
|---|---|---|---|
| B (Zba, Zbb, Zbs) | 37 of 40 ratified RV64 B ops | one native row | none |
| B (Zbb binary ops) | `orc.b`, `cpop`, `cpopw` | one ADVICE row (NOOP when `rd = x0`) | one record in BitmanipBinary when `rd != x0`, checked by BitCircuit (zero records when `rd = x0`) |
| A (Zaamo, Zalrsc) | All 18 AMO and 4 LR/SC ops | one ADVICE row | one record in Rmw, checked by BitCircuit |
| Sys (Zicsr) | CSRRW/RS/RC and immediate forms on six M-mode CSRs | one ADVICE row (or NOOP for read-only `rd = x0`) | one record in Rmw for CSR writes and `rd != x0` reads, checked by BitCircuit (zero records for read-only `rd = x0`) |
| Sys (ECALL, MRET) | Trap entry and return | one native trap row (Memory access kinds 14 and 15) | one record in Trap, checked linearly |
| Zca | All valid RV64 16-bit compressed instructions | one native row on a stride-2 grid (`Compressed = 1`) | none (degree-3 bytecode sum-check on Zca keys) |

## Motivation and goals

An unpublished internal pattern-counting study over 34 Ethereum blocks (counting removable
byte-swap, scaled-add and rotation sequences in an Epoch 1 guest, rather than recompiled guest
traces, and not yet archived in this repository) estimates 1.1M to 18.4M removable rows per block
(median 5.0M; 172.6M rows total, roughly 3% of trace rows) from Zba and Zbb alone. Supporting only
a subset of Zbb conflicts with compiler flags: enabling `+zbb` lets LLVM emit `min`, `max`, `clz`,
`ctz`, `orc.b` and `cpop`. Supporting all 40 ratified RV64 B instructions cleanly lets guests
compile directly with `+b`.

Meanwhile, stock `rv64imac` Rust targets emit Zca encodings wherever one exists and compile Rust
atomics to Zaamo or Zalrsc. The upstream SDK runtime installs its trap vector with Zicsr at boot
and serves system calls through ECALL and MRET, and ZeroOS (`std`) uses all six machine-mode CSRs.
Upstream Jolt proves these instructions by expanding atomics into 3 to 21 virtual rows, CSRs into
up to 6 rows, ECALL into 6 rows and MRET into 3 rows. Binary Jolt instead keeps one cycle per
executed instruction, adds no column to every cycle, shares one 64-row \\(\mathbb{F}\\_2\\)
BitCircuit engine between BitmanipBinary and Rmw, adds no Zca-specific lane, degree or stride
overhead for programs without Zca and aims to keep every new soundness term far below
\\(2^{-120}\\).

## Harmonized design decisions

### Full B inside the existing five routers

After compacting Epoch 1's six retired variant slots (legacy ECALL, CAPADDR, CAPRET and slots 47 to
49), the 27 new B variants and two trap variants bring the dense variant count to 74 (a uniform
7-bit selector, fitting inside the Variant router's 17 short slots with zero idle slots). Every
router stays within 17 short slots and keeps its exact Epoch 1 cycle-routing degree `(3, 5, 4, 5, 4)`:

- **Four zero-variant lowerings (`andn`, `orn`, `xnor`, `zext.h`).** After strict B-encoding
  validation, `andn`, `orn` and `xnor` lower into the existing `AND`, `OR` and `XOR` variants with
  immediate `u64::MAX`, reusing the combined right operand `Rs2 XOR Imm`. `zext.h` lowers into
  `AND` with `rs2 = x0` and immediate `0x0000_FFFF`.
- **Single-bit Zbs through the Shift router.** Adding the public constant `One` to the Shift router
  (zero new virtual openings, degree 5) and widening the shift selector to 4 bits accommodates
  `slli.uw`, four rotates (`rol`, `ror`, `rolw`, `rorw`) and four Zbs ops (`bclr`, `bext`, `binv`,
  `bset`) in 15 of 16 slots. Word-rotate sign extension and Zbs identity copies move into the
  Variant router's expected-destination form, keeping short shift forms at two terms.
- **Signed-key consolidation, M3 min/max and sentinel clz/ctz through the Compare router.** Because
  \\([X <\_{\mathrm{signed}} Y] = [X <\_{\mathrm{unsigned}} Y] \oplus X\_{63} \oplus Y\_{63}\\),
  moving the 1-bit sign XOR into the Variant router drops the two signed key kinds and frees five
  slots in 3 bits. `min`, `minu`, `max` and `maxu` use the AND rail with `A = Fill(SB)`,
  `B = Rs1 XOR Rs2` and `C = Rd XOR Rs2` (or `Rd XOR Rs1`) to check the selected result, paired
  with `rd_expected = RD` in the Variant router (which cancels `Rd` out of the destination
  residual) so a MinMax key kind can route its positional difference residual into the destination
  residual and bind `Rs2[p]` to `SB` (or `SB XOR Rs1[63] XOR Rs2[63]`) in control bit 1.
  On a tie `Rs1 = Rs2`, `p = 0` binds `SB = Rs2[0]` while `B = 0` forces `Rd = Rs1 = Rs2`. Four
  sentinel-bit key kinds prove `clz`, `clzw`, `ctz` and `ctzw` with `KeysDiffer = 1`
  unconditionally, filling all 8 key-kind slots. The Branch router and static Exit stay untouched.

### Unified BitCircuit engine in `spartan.outer`

Three Zbb instructions (`orc.b`, `cpop`, `cpopw`) and the nonlinear Rmw instructions (AMOADD,
AMOAND, AMOOR, AMOMIN/MAX, SC failure, CSRRS and CSRRC) are single-word \\(\mathbb{F}\\_2\\)
circuits of at most 64 AND gates. Both BitmanipBinary (one linear channel) and Rmw (three linear
channels) share one dedicated hosted member of `spartan.outer`, BitCircuitHost, over \\(6 + m\\)
rounds of degree 3:

\\[
0 = \sum\_{r \in \\{0,1\\}^6} \sum\_{g \in \\{0,1\\}^m} \operatorname{eq}(\tau, (r, g))
\Bigl(\widetilde{A}(r, g)\widetilde{B}(r, g) + \widetilde{C}(r, g) + \sum\_{k=1}^{K\_L} \theta\_k \widetilde{L}\_k(r, g)\Bigr).
\\]

In clear mode, all gate tables vanish on unused and dead ranks \\(g \ge L\_P\\) before
multilinear extension (in zero-knowledge mode, inactive neutral records follow class-local prefixes
inside capacity tiles, and scaling constant terms by each slot's private activity bit makes neutral
records satisfy the same scheduled degree-3 identity). Because \\(m = \lceil \log\_2 B\_P \rceil \le \log T\\),
BitCircuitHost tail-aligns inside `spartan.outer`'s \\(6 + \log T\\) degree-3 rounds with zero
extra rounds and zero degree increase. At the endpoint \\((r', g')\\), transposing each class's
fixed gate matrix against \\(\operatorname{eq}(r', r)\\) discharges virtual trace operands through
the gather, virtual RAM reads through the port provider and committed words through `reduce.cycles`.
On GPU, gate masks pack into 64-bit words (32 bytes per BitmanipBinary record, 48 bytes per Rmw
record). Pure B and BitmanipBinary calls with `rd = x0` lower to NOOP with zero records.

### Virtual reads and 0-to-128-bit records in Rmw

Earlier drafts committed four words per Rmw record (`Old`, `Resv`, `Src` and a chain `c`, 256 bits)
and added a separate BitwiseCheck sum-check. Epoch 1 already proves virtual RAM reads through port
providers and virtual trace operands through gathers ([Precompile families](../04-families.md)).
Harmonized Rmw reuses both:

- `Old`, `Resv` and `Src` stay virtual (zero committed bits).
- From declared positive capacities alone, each Rmw record commits 0, 64 or 128 bits of payload
  (`W0`, `W1`) plus pointers (`Cycle`, and guest base `A` only when a guest class is declared;
  CSR-read-only proofs commit zero payload words). `W0` holds the guest XOR increment on writing
  AMOs and SC success, and reuses that unused slot for the 64-bit prefix-OR chain on SC failure.
  `W1` holds the reservation or CSR increment on LR, SC and CSR writes, and reuses that unused slot
  for the borrow chain on AMOMIN and AMOMAX. Each active write port takes its increment from a
  fixed payload word (`W0` for guest writes, `W1` for system writes) with zero port muxing.
- AMOADD derives carries linearly as \\(c = \mathrm{Src} \oplus \Delta\\) via
  \\((\mathrm{Old} \oplus \mathrm{Src} \oplus \Delta) \cdot \Delta = c\_r \oplus c\_{r+1}\\),
  requiring zero auxiliary committed bits.
- Register and immediate CSR writes collapse into one class per `(csr, op, rd_flag)` by placing the
  5-bit `zimm` in immediate bits 26 to 30, masking those five bits in immediate membership and
  defining `Src` as the XOR of the register operand and shifted immediate bits. Together with
  dropping 12 separate `mtvec`-mode outcomes, unifying register and immediate CSR writes (36 fewer
  classes) and adding 6 read-only `CSR_READ` classes (while lowering read-only `rd = x0` CSR
  instructions to NOOP), Rmw drops from the prototype's 180 classes to 138 classes
  (`180 - 12 - 36 + 6 = 138`, using 86 static codes in `Block 0`'s upper half, disjoint from
  planned `custom-1` and `custom-2` precompiles).

### System page, per-port protection and native-jump Trap

The six CSRs (`mtvec`, `mepc`, `mstatus XOR 0x1800`, `mcause`, `mtval`, `mscratch`), the LR
reservation and one reserved word occupy 64 bytes directly below guest RAM whenever A or Sys is
enabled. Every word starts at zero on a fresh execution, leaving initial-RAM evaluation unchanged.
Across a proof-only continuation boundary (clear or zero-knowledge), adjacent chunks share the RAM
base address and preserve all eight system-page words (including the LR reservation) exactly in the
RAM snapshot.

Write protection adds the system page as a 6th protected interval, rejecting any guest store that
changes a system-page word while still allowing ordinary guest loads. Each writing port carries a
static protection flag (`1` for guest-addressed ports, `0` for public-head system ports), splitting
write shares into `WA_all` (value evaluation) and `WA_prot` (read-checking protection) so only
public-head system ports may modify the system page. Port bounds enforce \\(A \ge k\_{\mathrm{start}}\\)
on every active guest Rmw record (including SC failure) using the existing carry-overflow kernel.

Because the RAM read value belongs to the Memory router rather than the Variant router, trap entry
(ECALL) and trap return (MRET) take catalogue access kinds 14 and 15 (filling all 16 slots in 4
bits). Each trap row loads `mtvec` or `mepc` natively at offset 0 (excluded from Zicclsm straddling
and classified as an even-PC predecessor for continuation padding) and routes the masked value
directly into the next PC (`mtvec & ~3` for ECALL, `mepc & ~3` without Zca or `mepc & ~1` with Zca).
Trap stays a separate family of two classes, commits one uniform 4-word increment over a public-head
4-lane port, checks all CSR transitions linearly with zero `spartan.outer` rounds and binds coverage
through the variant weights.

### Single-lane Compressed at degree-3 `memory.bytecode`

Earlier Zca proposals used 25 to 29 static mask lanes to keep `memory.bytecode` at degree 2.
Combined with B's 27 new variants (238 lanes before Zca), 25 to 29 lanes total 263 to 267 lanes and
overflow the 256-lane static sheet, which would add 4,096 proof bytes to every committed proof and
double the static WHIR table.

Epoch 2 instead adds one static lane `Compressed` (239 of 256 total lanes, 17 spare) when Zca is
enabled, on a configuration-fixed stride-2 grid. With even base \\(p\_0 = 2B\\) and
\\(k' = -(B + 2) \bmod 2^{63}\\), the fall-through difference mask
\\(M(k) = \operatorname{PC4}(k) \oplus \operatorname{PC2}(k)\\) satisfies \\(M(k)\_0 = 0\\) and
\\(M(k)\_{j+1} = \mathbf{1}[k \equiv k' \pmod{2^j}]\\) for all \\(0 \le j \le 62\\). Writing
\\(w\_i = \operatorname{eq}(r\_{\mathrm{bit}}, i)\\), \\(q\_i = \operatorname{eq}\\_1(a\_i, k'\_i)\\),
\\(j\_{\max} = 62\\) if \\(k' \gg b = 0\\) else \\(b + \operatorname{tz}(k' \gg b)\\),
and \\(S\_b = \sum\_{j=b}^{j\_{\max}} w\_{j+1}\\), backward Horner evaluation
\\(S\_i = w\_{i+1} + q\_i S\_{i+1}\\) computes \\(\widetilde{M}(a\_{\mathrm{bc}}) = S\_0\\) in
exactly \\(b\\) field multiplications and matches the prover's nested recurrence without an
additional \\(2^b\\)-sized mask array in VRAM.

Substituting \\(\mathrm{FT}(x) = \mathrm{PC4}(x) + \widetilde{\mathrm{Compressed}}(x)\widetilde{M}(x)\\)
raises `memory.bytecode` from degree 2 to degree 3 only on Zca keys. At fixed bytecode exponent
\\(b\\) and commitment geometry, the incremental round-message cost is
\\(16 \sum\_t (\max(d\_t, 3) - \max(d\_t, 2))\\) bytes, where \\(d\_t\\) is the maximum competing
hosted-member degree in aligned round \\(t\\) (zero bytes when hosted families cover every round
at degree at least 3, up to \\(16b\\) bytes on unhosted RV64I, with zero extra nonce bytes). Total
proof size must be measured separately whenever stride-2 halfword holes increase \\(b\\) by one
bit. Programs without compressed code use a non-Zca configuration and pay zero Zca-specific lane,
degree or stride overhead.

### Zero-knowledge harmonization

Zero-knowledge mode lands inside Epoch 1 ([Zero knowledge](zero-knowledge.md)), with public
declared capacities, private record activity, neutral records and a padded stage domain. Every new
ISA stage runs generically over the stage domain with no reverse crate dependencies:

- **Hidden activity in BitCircuit and Trap.** BitmanipBinary gates are homogeneous and accept
  all-zero neutral records directly. For Rmw and Trap, multiplying every constant term by each
  slot's private activity bit keeps BitCircuit at scheduled degree 3 and Trap all-linear while
  reducing each family's constant contributions to one padded linear opening on that family's
  activity bits (one for Rmw when a declared class has constant-1 support, and one for Trap when
  declared).
- **Port bounds and reads under neutral records.** Rmw replaces the clear guest lower-bound check
  \\(1 + \mathrm{Ovf} = 0\\) with \\(a(g) + \mathrm{Ovf} = 0\\) (zero extra degree), enforces
  \\(A = 0\\) on inactive guest slots by appending packed non-cycle base-pointer indicator groups
  after the ordinary payload groups in the zero-knowledge records host, uses neutral address
  default \\(L + o\_c\\) for `Rs1Value`, and cancels inactive port reads via the lane-indexed
  additive correction while keeping port writes free of extra activity factors because neutral
  records force zero increments.
- **Zca and private continuations.** Compressed `C.EBREAK` matches the zero-knowledge halt lookup
  and stall check unchanged, the bytecode fall-through mask stays affine in the opened static
  columns (zero residual products), and fixed-extent private RAM snapshots hide and preserve all
  eight system-page words across cuts automatically.

### Epoch 2 configurations, headers, descriptors and digests

To support the 10 active add-ons (M, Zicclsm, Zbc, Xgf128, Xkeccak, Xbigint, B, A, Sys, Zca) plus
planned SHA-2, BLAKE, AES, bulk-memory, wide-clmul and batched precompiles without overflowing
16-bit masks or 8-bit class IDs, Epoch 2 upgrades four wire-format boundaries alongside
non-exponential route and planner tables:

- **32-bit configuration masks and reserved add-on bands.** Configuration and profile masks widen
  to 32 bits, placing B, A, Sys and Zca on bits 6 to 9 and reserving non-overlapping bands for
  planned precompiles and batched calls.
- **Per-family sparse execution headers.** Each present family writes its family ID and its
  declared 24-bit local classes in strictly ascending `(family_id, local_class_id)` order, lifting
  Epoch 1's 255-entry flat byte cap to 16.7 million local classes per family (matching future
  batched precompiles) in a single 64-bit transcript word across both clear proofs and
  zero-knowledge reservation headers (which omit live counts on every family). Header, transcript,
  placement, tile tie-breaking and zero-knowledge class layouts all share this single canonical
  ordering.
- **Per-family descriptor domains.** Descriptors key record domains by family with a 32-bit
  family-wide wildcard and optional per-class overrides, shrinking a full 10-family or 25-family
  descriptor well under 1 KiB while leaving ample headroom under the descriptor byte cap (exact
  wire layouts and byte counts are fixed in the ISA specification).
- **Injective source serialization in the program digest.** Each source text row hashes its PC,
  byte length (2 or 4), disjoint family record tag (with reserved tags for planned `custom-1` and
  `custom-2` precompiles), 16-bit source opcode (the raw compressed parcel for 2-byte rows),
  registers and 64-bit immediate before lowering. This avoids the prospective collision if Epoch
  1's single-byte opcode numbering grew past 50 to M wire byte 64, and keeps 16-bit encodings
  (including distinct HINT parcels), zero-variant B lowerings and discarded pure calls distinct.
- **Non-exponential route and planner tables.** Making the JALR low-bit check unconditional and
  gating the MRET alignment toggle by `Sys && Zca` collapses all Epoch 2 masks (and any future
  add-ons that affect routes only through advice gating) into 21 reachable route-feature keys,
  while the planner and Lean generator certify named profile families instead of enumerating all
  \\(2^N\\) masks.

## Soundness

The analytical error bounds below are proposed bounds pending formal proofs and regenerated planner
certificates (clear and zero-knowledge) targeting Epoch 1's floor (per-query error at most
\\(2^{-128}\\) after grinding, average-case security at least 127.133 bits at up to \\(2^{50}\\)
verifier queries):

- BitCircuitHost adds an analytical bound of at most \\((4m + 26)/2^{128}\\) per occupied family
  inside `spartan.outer`'s degree-3 rounds, plus a binary gather of loss \\((m + 1)/2^{128}\\) (or
  \\((m + 2)/2^{128}\\) when adjacent to `router.slots`).
- Rmw and Trap add port protection and link terms of order \\((a + m + 1)/2^{128}\\) and
  \\(\max(m + 1, t)/2^{128}\\) under the phase-loss maximum rule.
- On Zca keys, unhosted `memory.bytecode` rounds move from degree 2 (1 grind bit) to degree 3 (2
  grind bits).
- Every `rd = x0` Rmw class explicitly enforces zero register increment, SC separates `rd = x0` from
  `rd != x0` static codes, guest port bounds enforce \\(A \ge k\_{\mathrm{start}}\\) on every active
  guest record including SC failure, and RAM write protection covers the full 8-byte hull of
  stride-2 code.

## Platform behavior and divergences

| Case | Upstream Jolt or vendored Sail | Binary Jolt Epoch 2 | Effect |
|---|---|---|---|
| AMO below guest RAM (`a < RAM_START`) | executes | no witness | Removes witness |
| Guest store changing a system-page word | plain memory | no witness (unchanged stores and loads allowed) | Removes witness |
| Misaligned AMO, LR or SC | rejected by expansion | no witness | Removes witness |
| `mepc` write without Zca | clears bit 0 (vendored Sail keeps Zca supported) | clears bits 1 and 0 (`IALIGN = 32`) | Observable CSR value |
| `mtvec` write with nonzero mode bits | vendored Sail preserves mode `01` | clears bits 1 and 0 (Direct-only WARL) | Observable CSR value |
| Guest load from the system page | plain memory below guest RAM | reads stored system-page words (including reset-XOR `mstatus` and `resv`) | Observable memory alias |
| `EBREAK` and `C.EBREAK` | vendored Sail takes breakpoint trap | stops before execution (`panic = 1` halt) | Observable halt convention |

## Open questions

- Whether Ethereum block guests and the recursive verifier guest should move to Zca builds once
  recompiled-guest proof sizes are measured against any extra bytecode index bit.
- Sequencing relative to other post-Epoch-1 format changes: this ISA work follows Epoch 1
  zero-knowledge mode, while whether it lands before, after or in the same format cut as
  SHA-2/BLAKE precompiles, new Keccak flavours or the 384-bit Xbigint tier is undecided.
- Whether a later optimization should skip BitCircuitHost on Rmw proofs whose occupied classes are
  all linear.
