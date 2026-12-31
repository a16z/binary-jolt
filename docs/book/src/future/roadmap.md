# Roadmap

Binary Jolt proves RV64I programs with up to six add-ons (M, Zicclsm, Zbc, Xgf128, Xkeccak and
Xbigint), and it splits long executions into chunks whose proofs the verifier checks one by one
([Configurations and proof profiles](../guide/configurations.md),
[Continuations and recursion](../06-continuations.md)). Four directions would extend what a
guest can run, what a proof hides, which hash functions are cheap to prove and how many proofs
one proof can replace. Each of the next four chapters takes one direction, giving its rationale
and design decisions before the proposed design. [Other open items](open-items.md) collects the
smaller directions.

## Four directions

### Bit manipulation, atomic, compressed and system instructions

Ethereum block guests spend millions of cycles on byte swaps, scaled indexing adds and rotations
that the ratified RISC-V bit-manipulation extension B (Zba, Zbb and Zbs) handles in one
instruction. Stock RISC-V toolchains and the upstream Jolt guest runtime also emit atomic memory
operations (A = Zaamo + Zalrsc), compressed instructions (Zca), machine-mode CSR accesses (Zicsr)
and ECALL/MRET trap paths. Epoch 1 rejects all of them. The unified post-Epoch-1 design adds four
add-ons (B, A, Sys and Zca) across both transparent and zero-knowledge proofs at one cycle per
executed instruction, zero new base-trace columns, the same five routers and 17 short slots, and
one 256-lane static bytecode sheet (239 of 256 lanes used). Thirty-seven of the 40 RV64 B
instructions run directly in the native routers; `orc.b`, `cpop`, `cpopw` (BitmanipBinary) and the
harmonized virtual-read Rmw family share one 64-row \\(\mathbb{F}\\_2\\) BitCircuit engine hosted
in `spartan.outer`; ECALL and MRET jump through Memory access kinds 14 and 15 and check their
four-word CSR update linearly in Trap; and Zca uses a single `Compressed` lane at degree-3
`memory.bytecode` on a stride-2 grid. Per-family sparse headers (unified across clear and ZK
reservation headers), per-family descriptors and a source-level `binary-jolt-program-v2` digest
ship in the same format cut. Implementation follows Epoch 1 zero-knowledge mode, while its ordering
relative to the other post-Epoch-1 format changes (before, after or bundled together) is not yet
decided. [Bit manipulation, atomic, compressed and system instructions](isa.md) gives the design.

### Zero knowledge

Binary Jolt proofs are not zero knowledge: their sum-check messages, claimed evaluations, opened
Merkle leaves and several header fields depend on the execution and the untrusted advice. The
proposed mode hides the execution, the live record counts and the advice, while the statement and
the declared capacities stay public. The prover pads every stage message with a committed one-time
pad, proves the products of hidden binary-field values in one residual zero-check and opens all
claims with a hiding WHIR opening. BitZ gets integer pads committed before the prime is drawn and
its own prime-field residual. The targets are at most 10% more proof bytes and proving time and 20%
more verification time, and no paired end-to-end ZK measurement at the target size exists yet. [Zero knowledge](zero-knowledge.md) gives the design.

### More precompiles

Keccak-f[1600] is the only hash function that Binary Jolt proves natively
([Precompile families](../04-families.md)). SLH-DSA with SHA-2, the SHRINCS signature proposed for
Bitcoin, the Bonsai signature proposed for Zcash and the EVM's SHA-256 and BLAKE2b precompiles all
need other hash functions, which a guest computes in software at thousands of cycles per
compression: one SLH-DSA-SHA2-128s verification spends about 7.0 million cycles on compressions.
The proposal adds precompiles for SHA-256, SHA-512, BLAKE2s, BLAKE2b and BLAKE3, each proved by its
own GKR circuit over the 128-bit binary field. For SHA-256 this commits about 130 times fewer
bits than software. It needs a GKR prover and verifier for general layered binary circuits.
SHA-256 comes first, then BLAKE2s and BLAKE2b. The chapter also proposes two Keccak flavours that
serve as a truncated-hash instruction for hash chains. [More precompiles](precompiles.md) gives
the design.

### Recursion and signature aggregation

A flat continuation's bundle grows linearly with the execution. Recursion replaces it with one root
proof: a Node guest runs the Binary Jolt verifier on child proofs, and a tree of Node proofs ends
in one root. An experimental CPU prover and root verifier exist, but the release admits flat
continuations only, and no recursive security level is certified. The proposed work closes the
soundness obligations, sets one measured row budget per child, makes the guest verifier cheaper
and adds a fixed-shape codec with a two-digest statement. The same machinery aggregates
hash-based signatures such as leanXMSS and leanSPHINCS, with the signatures as untrusted advice
and the sorted claim list as the statement. [Recursion and signature aggregation](recursion.md)
gives the design.

## Status

A **proposed design** has its decisions and details written and is ready to implement once its
dependencies land. A **sketch** has a known approach and main costs, but its design or proof is
incomplete. An **idea** has a rationale and no design. Because the verifier accepts one format at a
time, all changes assigned to a given format epoch ship together in that cut
([Formats and epochs](../08-formats.md)); which post-Epoch-1 items belong to which cut, and in
what order, remains undecided.

| Item | Status | Depends on | Chapter |
|---|---|---|---|
| Post-Epoch-1 ISA format substrate: 32-bit add-on masks, per-family sparse headers with 24-bit local class IDs (clear and ZK), per-family descriptors, `program-v2` digest and non-exponential route/profile tables (compatible with planned SHA-2/BLAKE/AES and batched precompiles) | Proposed design | After Epoch 1 zero knowledge; format cut (ordering vs other format items undecided) | [ISA](isa.md) |
| Full RV64 `B` (`Zba`, `Zbb`, `Zbs`) and unified `BitCircuit` engine (`BitmanipBinary`) | Proposed design | Post-Epoch-1 ISA format substrate | [ISA](isa.md) |
| System page, per-port `WA_prot` and harmonized virtual-read `Rmw` family (`Zaamo`, `Zalrsc`, `Zicsr`) | Proposed design | Post-Epoch-1 ISA format substrate, `BitCircuit` | [ISA](isa.md) |
| Native-jump `ECALL` and `MRET` via `AccessKind` 14–15 and linear `Trap` family | Proposed design | System page, per-port `WA_prot` | [ISA](isa.md) |
| Compressed instructions (`Zca`) via 1-lane `Compressed` at degree-3 `memory.bytecode` | Proposed design | Post-Epoch-1 ISA format substrate | [ISA](isa.md) |
| Zero-knowledge proofs | Proposed design | New proof kind and parameter sets in the current epoch | [Zero knowledge](zero-knowledge.md) |
| A GKR prover and verifier for layered binary circuits | Sketch | None | [Precompiles](precompiles.md) |
| SHA-256, BLAKE2s and BLAKE2b compressions | Proposed design | Layered-circuit GKR, new add-on bits | [Precompiles](precompiles.md) |
| SHA-512 and BLAKE3 compressions | Proposed design | SHA-256 and BLAKE2s circuits | [Precompiles](precompiles.md) |
| Two Keccak flavours, including a truncated-hash instruction | Proposed design | Format change | [Precompiles](precompiles.md) |
| Keccak flavours with 2-word outputs or output feedback | Sketch | The one-block flavour, packing of unequal Keccak partitions | [Precompiles](precompiles.md) |
| Recursion soundness obligations and guest conformance | Sketch | None | [Recursion](recursion.md) |
| One child budget, enforced by a profiling job | Proposed design | A profile of the current guest | [Recursion](recursion.md) |
| Cheaper guest verification | Sketch | None | [Recursion](recursion.md) |
| A fixed-shape codec and a two-digest statement | Proposed design | None | [Recursion](recursion.md) |
| Recursion on by default | Sketch | The obligations, certified flat profiles, a verifier-work certificate | [Recursion](recursion.md) |
| Chunk proving on the GPU in recursive runs | Sketch | None | [Recursion](recursion.md) |
| Wrapping, mixed children and streaming | Idea | One child budget | [Recursion](recursion.md) |
| Signature aggregation trees | Sketch | Recursion on by default | [Recursion](recursion.md) |
| New Xbigint operations, variable moduli and a 384-bit tier | Sketch | Format change | [Other](open-items.md) |
| BitZ planner gates | Sketch | None | [Other](open-items.md) |
| Device proving of the remaining configurations | Sketch | None | [Other](open-items.md) |
| Segment expansion on the GPU | Proposed design | None | [Other](open-items.md) |
| Memory tiers, a router-entry cap and several GPUs | Sketch | None | [Other](open-items.md) |
| Keccak tables that are not a power of two | Idea | Format change | [Other](open-items.md) |
| Porting the Lean development to the current format, and Lean proofs of paper results | Sketch | None | [Other](open-items.md) |
| Extending the executable Lean verifier, and differential testing | Proposed design | None | [Other](open-items.md) |
| Soundness model extensions and production-row inputs | Sketch | None | [Other](open-items.md) |
| Smaller format changes for prover cost | Sketch or idea | Format change | [Other](open-items.md) |
| Measurements that calibrate the cost models | Sketch | None | [Other](open-items.md) |
