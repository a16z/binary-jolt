import BinaryJoltQed.Piop.Composition.Full.HonestSheets
import BinaryJoltQed.Piop.Composition.Full.InScopeShape
import BinaryJoltQed.Piop.Composition.Configured.Epoch1.Statements

/-!
# The full top statements give the epoch-1 top statements

The full statements of `Headline.lean` cover every add-on mask. The epoch-1 statements of
`Configured/Epoch1/Statements.lean` cover masks 0 to 3 with a public program and no advice.
This file states, as named propositions, that each full statement gives its epoch-1 statement.
None is proved here. Each docstring lists what a proof needs.

## What the parts already give

* The verifier: at a plain shape, parts whose batches are today's run today's verifier after the
  message (`remainingAt_of_today`).
* The honest input: at a `shapeOf` shape, `HonestRun`, the ladder header and today's sheets give
  `HonestProverInput` (`honestProverInput_of_honestRun`).
* The relation and the ledger total are today's (`relation_and_total_shapeOf`).
* The shapes: an in-scope epoch-1 shape with an admitted instance is the core of the supported,
  header-admitted, plain full shape `todayFullShape mirrors core` (`todayFullShape_spec`). The
  premises are the mirror laws at that header.

## What no module gives yet

* The message. The full witness message is the sheets and an advice table. Today's message is
  the sheets alone. A path of one protocol is not a path of the other. A proof needs the map
  between their paths and challenge nodes.
* The node errors. The full protocol reads each error from the full ledger by position
  (`ledgerError`). Today's reads it from the compressed ledger (`PathBudget.atNode`). Only their
  totals are known to agree (`total_of_plain`).
* The shapes without an admitted instance. No full shape is known to project to them, but the
  epoch-1 statements still range over them.
* The sheets. The epoch-1 witness is any sheets with an honest encoding. The full prover computes
  its sheets with the field `sheets`. Completeness transfers only if every honest encoding gives
  the same run of the verifier, or if the epoch-1 witness is the parts' sheets.

## How to read these propositions

The epoch-1 statements are already theorems (`Configured/Epoch1/Proofs/Statements.lean`). So
`CompleteGivesEpoch1` and `PathErrorLeGivesEpoch1` hold trivially, from those theorems alone.
They are kept as named propositions only to record the intended route. A proof that uses the
full statement needs the three maps above, at each shape `todayFullShape mirrors core`.

## Main definitions

* `FullProtocolParts.CompleteGivesEpoch1`, `RbrKnowledgeSoundGivesEpoch1`,
  `PathErrorLeGivesEpoch1`: each full statement gives its epoch-1 statement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

namespace FullProtocolParts

variable (P : FullProtocolParts) (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
  (support : SupportFlags)

/-- **Full completeness gives epoch-1 completeness.** If the honest full prover always convinces
the full verifier, the epoch-1 prover always convinces the epoch-1 verifier, at every shape in
scope.

Unproved through the full statement. It holds trivially from `binaryJolt_complete`, so its
content is the route. A proof through `FullComplete` needs the parts' batches to be today's script (`remainingAt_of_today`), the
parts' sheets to be today's (`SheetsAreTodays`), and the honest routes to be today's pointers.
It also needs the map between the two messages, since the full message adds an advice table.
`crates/binary-jolt-prover/src/prover.rs:527` (`prove`) -/
def CompleteGivesEpoch1 : Prop :=
  FullComplete P mirrors support → Configured.Epoch1.BinaryJoltComplete

/-- **Full knowledge soundness gives epoch-1 knowledge soundness.** If the full verifier is
round-by-round knowledge sound for `FullRelation`, the epoch-1 verifier is for `HaltingSailRun`,
at every shape in scope.

Unproved. The relations agree (`relation_and_total_shapeOf`). A proof also needs the verifiers to
agree under the two maps (`remainingAt_of_today`), the map between the two messages, and the
node errors to agree. The prime-count bound stays a premise of the theorem, outside both
propositions.
`crates/binary-jolt-verifier/src/verifier/entry.rs:136` (`verify`) -/
def RbrKnowledgeSoundGivesEpoch1 : Prop :=
  FullRbrKnowledgeSound P support → Configured.Epoch1.BinaryJoltRbrKnowledgeSound

/-- **The full path bound gives the epoch-1 path bound.** If on every full path the errors sum to
at most the full total, then on every epoch-1 path they sum to at most the epoch-1 total.

Unproved through the full statement. It holds trivially from `binaryJolt_pathError_le`. The
totals agree (`total_of_plain`). A proof through `FullPathErrorLe` also needs the map from epoch-1 paths to
full paths, and the agreement of the full ledger error with `binaryJoltNodeError` on the nodes
of a path.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def PathErrorLeGivesEpoch1 : Prop :=
  FullPathErrorLe P support → Configured.Epoch1.BinaryJoltPathErrorLe

end FullProtocolParts

end BinaryJoltQed.Piop.Composition.Full
