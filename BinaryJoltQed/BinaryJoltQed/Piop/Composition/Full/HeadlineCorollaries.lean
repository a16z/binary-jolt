import BinaryJoltQed.Piop.Composition.Full.HonestSheets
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

## What no module gives yet

* The message. The full witness message is the sheets and an advice table. Today's message is
  the sheets alone. A path of one protocol is not a path of the other. A proof needs the map
  between their paths and challenge nodes.
* The node errors. The full protocol reads each error from the full ledger by position
  (`ledgerError`). Today's reads it from the compressed ledger (`PathBudget.atNode`). Only their
  totals are known to agree (`total_of_plain`).
* The shapes. Each epoch-1 shape in scope must be the core of a supported full shape.

## Main definitions

* `FullProtocolParts.CompleteGivesEpoch1`, `RbrKnowledgeSoundGivesEpoch1`,
  `PathErrorLeGivesEpoch1`: each full statement gives its epoch-1 statement.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

namespace FullProtocolParts

variable (P : FullProtocolParts) (support : SupportFlags)

/-- **Full completeness gives epoch-1 completeness.** If the honest full prover always convinces
the full verifier, the epoch-1 prover always convinces the epoch-1 verifier, at every shape in
scope.

Unproved. A proof needs the parts' batches to be today's script (`remainingAt_of_today`), the
parts' sheets to be today's (`SheetsAreTodays`), and the honest routes to be today's pointers.
It also needs the map between the two messages, since the full message adds an advice table.
`crates/binary-jolt-prover/src/prover.rs:527` (`prove`) -/
def CompleteGivesEpoch1 : Prop :=
  FullComplete P support → Configured.Epoch1.BinaryJoltComplete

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

Unproved. The totals agree (`total_of_plain`). A proof also needs the map from epoch-1 paths to
full paths, and the agreement of the full ledger error with `binaryJoltNodeError` on the nodes
of a path.
`crates/binary-jolt-verifier/src/grinding/phase.rs:201` (`loss`) -/
def PathErrorLeGivesEpoch1 : Prop :=
  FullPathErrorLe P support → Configured.Epoch1.BinaryJoltPathErrorLe

end FullProtocolParts

end BinaryJoltQed.Piop.Composition.Full
