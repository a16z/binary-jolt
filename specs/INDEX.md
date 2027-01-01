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
| [Exchange two 256-bit words with Xmem](xmem-swap.md) | `proposed` | One increment shared by two four-word writes in a single CPU row | — |
| [Zero knowledge for Binary Jolt](zk-overview.md) | `proposed` | Entry point for ZK mode, public statement, combined hiding requirement, proof obligations and release gates | |
| [Zero-knowledge formats and admission in epoch 1](zk-formats.md) | `proposed` | ZK proof and parameter identifiers, admission, sessions, BitZ planning and clear proof compatibility | — |
| [One-time pads and a residual zero-check for Binary Jolt](zk-pads-and-residual.md) | `proposed` | Stage sends, recorded verifier checks and the linear opening for zero knowledge | — |
| [Hidden execution shape in zero-knowledge proofs](zk-hidden-shape.md) | `proposed` | Public capacities, private activity, neutral records, halt and advice checks, and pad sizing for a single execution | — |
| [Zero knowledge for BitZ integer arithmetic](zk-bitz.md) | `proposed` | Integer pads, residual zero-check, committed quotient, exponent circuit and capacity-based admission | — |
| [Private continuations and a zero-knowledge recursion root](zk-continuations.md) | `proposed` | Flat ZK hand-offs, certified profiles and a later ZK root over private non-ZK children | — |
| [Hiding commitments and joint openings with ZkWhir](zk-whir.md) | `proposed` | Private trace coordinates, affine WHIR, packing, joint openings and ZK schedule certification | — |
| [A ZK trace carry computed from the declared front](zk-front-carry.md) | `proposed` | The kind-8 level-0 carry computed by the verifier from the admitted row and declared reservations | Amends [S3, Public layout and one offset function](zk-whir.md#public-layout-and-one-offset-function). Amends [S3, Sizing and schedule selection](zk-whir.md#sizing-and-schedule-selection). Amends [S3, Catalogue and certification](zk-whir.md#catalogue-and-certification). Amends [S4, Shape columns and check order](zk-hidden-shape.md#shape-columns-and-check-order). Amends [S7, Catalogue and generators](zk-formats.md#catalogue-and-generators). Amends [S7, Compatibility](zk-formats.md#compatibility). |
| [Zero knowledge as a mode of each component](zk-integration.md) | `proposed` | Where ZK code lives: hidden modes in the crates that own each step, ZK-only sub-protocols in the ZK crates | Amends [S1, Crates and dependencies](zk-overview.md#crates-and-dependencies). Amends [S2, Architecture](zk-pads-and-residual.md#architecture). Amends [S3, Architecture](zk-whir.md#architecture). Amends [S7, Identifiers and ownership](zk-formats.md#identifiers-and-ownership). |
| [Narrower level-0 leaves in clear trace openings](clear-level0-width.md) | `proposed` | Level-0 width search for clear trace schedules, its proof, prover and verifier cost, and the epoch-1 format decision | — |
| [Fixes on the experimental ZK route that the proof referees confirmed](zk-route-fixes.md) | `proposed` | Auxiliary padding grinds, one ZK work cap, truncated source reads with reserved padding IDs, and obligation origins on the kind-8 route | Amends [S3, Checked equations and packing](zk-whir.md#checked-equations-and-packing). Amends [S3, Opening event order](zk-whir.md#opening-event-order). Amends [S2, Opening contract](zk-pads-and-residual.md#opening-contract). Amends [S7, Opening sites](zk-formats.md#opening-sites). Amends [S5, Reduction to one column](zk-bitz.md#reduction-to-one-column). |
