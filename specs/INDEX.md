# Binary Jolt Specifications Index

This index lists every active specification directly under `specs/`. A spec proposes a major change before it is implemented. When the change lands, its design and rationale move into the [Binary Jolt book](../docs/book/src/00-scope.md), and the spec and its row here are deleted.

## Status Values

Every specification directly under `specs/` uses a closed status vocabulary:

- `current` describes an implemented feature or a rule that governs the current codebase.
- `proposed` describes an accepted or draft design awaiting implementation.
- `superseded-by: <path>` points to the replacement, which records a matching `Supersedes` entry.
- `retired` marks a specification without a direct replacement.

## Supersession Grammar

`scripts/check_specs_index.py` parses every `Supersedes` and `Superseded by` metadata row and the `Supersession` column below as a sequence of complete clauses separated by `,` or sentence-ending `. `. Semicolons in prose outside opaque Markdown link spans (destinations, titles, and link labels) and unconsumed trailing qualifications (such as `; §2 remains in force`) fail the check.

- **Empty entry**: leave the cell blank or write `—`.
- **Spec reference (`<ref>`)**: write a relative Markdown link (`[label](path.md)` or `[label](path.md#heading)`) or a repo-root path (`` `specs/...md` `` or `` `docs/...md` ``, optionally without backticks). Local fragment links (`#heading`) must target a rendered Markdown heading or a plain top-level HTML anchor (such as `<a id="...">` or `<a name="...">`) outside raw `<select>`, `<template>`, `<svg>`, and `<math>` HTML tree-construction nesting; `scripts/check_specs_index.py` enforces this narrowed fragment grammar rather than full WHATWG HTML5 parsing.
- **Whole-spec replacement**: write `[Supersedes [and] | and] <ref>`, optionally followed by `(whole spec)`, `(whole draft)`, or a dated note such as `(Nov 30)` or `(2026-11-30, <fields>)` whose comma-separated metadata fields use only `status <current|proposed|draft|retired|frozen>`, `design frozen`, or `written against [the] <baseline>` and contain no scope or exception terms. Whole-spec replacements must form an acyclic graph (no self-replacements or cycles) and require reciprocal `superseded-by: <path>` status and matching `Supersedes` and `specs/INDEX.md` entries.
- **Partial amendment**: write `Amends <ref>`, `the <parts> of|in <ref>` (without whole-scope words), `<ref> §<num>[–§<num>] ["Title"]`, `<ref> (lines ...)` / `(sections ...)`, or a `<ref>` with a `#heading` fragment. Partial clauses may include a descriptive parenthetical without scope-exception words, comma-separated `its ...` sub-part continuations after `Amends`, a leading `No earlier <...> draft.` sentence, and (when the cell has no whole-spec replacement) a trailing `Its <...> stay as they are.` or `remain unchanged.` sentence.
- **Non-spec citations**: write `[and] [the] paper §<num>[...]` (optionally followed by `where ...` without scope terms) or an external `http://` / `https://` Markdown link.

## Active Specifications (`specs/`)

| Spec | Status | Scope | Supersession |
|---|---|---|---|
| [One declaration per sum-check batch](stage-declarations.md) | `proposed` | One `Batch` trait per sum-check batch with a plan of reads and events, hosted members, ordinary and prefix modes, and one domain-generic engine | — |
| [Base precompiles for epoch 2](epoch-2-precompiles.md) | `proposed` | Xkeccak additions, Xsha2, Xblake, Xaes, Xmem and Xclmul: calls, custom-1 encodings, records, checks, placement and format changes | [#35](https://github.com/a16z/binary-jolt/pull/35) |
| [Wide ports and batched calls for epoch 2](epoch-2-batched-calls.md) | `proposed` | Ports of up to `W_MAX` words, batched FAEST calls and grouped hash calls for hash-based signatures: semantics, custom-2 encodings, records, checks, placement and format changes | Amends [Base precompiles for epoch 2](epoch-2-precompiles.md) |
| [Zero knowledge for Binary Jolt](zk-overview.md) | `proposed` | Entry point for ZK mode, public statement, combined hiding requirement, proof obligations and release gates | |
| [Zero-knowledge formats and admission in epoch 1](zk-formats.md) | `proposed` | ZK proof and parameter identifiers, admission, sessions, BitZ planning and clear proof compatibility | — |
| [One-time pads and a residual zero-check for Binary Jolt](zk-pads-and-residual.md) | `proposed` | Stage sends, recorded verifier checks and the linear opening for zero knowledge | — |
| [Hidden execution shape in zero-knowledge proofs](zk-hidden-shape.md) | `proposed` | Public capacities, private activity, neutral records, halt and advice checks, and pad sizing for a single execution | — |
| [Zero knowledge for BitZ integer arithmetic](zk-bitz.md) | `proposed` | Integer pads, residual zero-check, committed quotient, exponent circuit and capacity-based admission | — |
| [Private continuations and a zero-knowledge recursion root](zk-continuations.md) | `proposed` | Flat ZK hand-offs, certified profiles and a later ZK root over private non-ZK children | — |
| [Hiding commitments and joint openings with ZkWhir](zk-whir.md) | `proposed` | Private trace coordinates, affine WHIR, packing, joint openings and ZK schedule certification | — |
