import BinaryJoltQed.Piop.Composition.Full.Instances.Host.Layout
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Span.ReductionRows

/-!
# The cycle reduction's host batch is priced at the host layout

After the member coefficients, the cycle reduction runs its host batch: the batching
coefficients and one challenge per Sum-check round. `ReductionHostRowsPriced` says that each of
these draws errs at most as its ledger row. This file states it at the view and batch shape of
`hostedLayout` and the ledger of the layout's parts.

One premise remains: the admitted round degree is at most the ledger's. It holds when the
admitted chunk widths are the ledger's (`admitted_degree_le_ledger`, under the placement's
native layout).

## Main results

* `hostedLayout_reductionHostRowsPriced`: the host batch's draws cost at most their rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape LedgerInputParts)

/-- **The cycle reduction's host batch is priced by the ledger at the host layout**, when the
admitted round degree is at most the ledger's (`degree`). The batching coefficients cost the
error of their row. Each round costs the admitted degree over the field size, at most its row's.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:228` (`verify_stream`) -/
theorem hostedLayout_reductionHostRowsPriced (parts : Shape → LedgerInputParts)
    (red : ReductionInputs) (wires : ∀ s, StageWires s) (s : Shape)
    (degree : Verifier.Stages.Reduce.Cycles.degree (red.admitted s) ≤
      (s.ledgerShape (s.ledgerInputs (parts s))).base.reduceDegree) :
    ReductionHostRowsPriced ((hostedLayout parts red wires).view s)
      ((hostedLayout parts red wires).shape s) (s.ledgerShape (s.ledgerInputs (parts s))) :=
  reductionHostRowsPriced _ _ _ degree

end BinaryJoltQed.Piop.Composition.Full
