import BinaryJoltQed.Piop.Composition.Full.Interface.ScheduledTransfer
import BinaryJoltQed.Piop.Composition.Full.Proofs.Schedule.Lifting

/-!
# The run-view host is sound at the host's error

`Host.scheduled_checked` says that the verifier of the scheduled host is sound at the host's
error. The run-view host `Host.scheduledWithRunView` has the same verifier and the same error
(`Host.scheduledWithRunView_eq_scheduled`). So the same certificates give the same soundness
for it. This is the form to use: every result about the full verifier uses the run-view host.

## Main results

* `Host.scheduledWithRunView_checked`: the run-view host's verifier is sound at its error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction Schedule
open Router.Slots (Checked)
open Spec.Full.Epoch1 (Shape)

namespace Host

/-- **The run-view host's verifier is sound at the host's error.** This is
`Host.scheduled_checked` for the host whose honest view is read from its run. The premises are
those of `Host.scheduled_checked`, and they mean the same here.

* The add-ons' calls sit at the add-on stages (`slotExtensions`).
* The host's ledger at `s` is the body's rows, then the closing rows (`ledger`).
* Every piece of the body is certified at its own rows (`cert`).
* The closing script is certified from the last condition (`close`).

The decoder `decode` and the exposed values `expose` only shape the honest view. Soundness does
not read them.

This is the form `ExtensionProof.sound_of_checked` asks for, with `fin` the trivial check.
`crates/binary-jolt-verifier/src/verifier.rs:60` (`verify_body`) -/
theorem scheduledWithRunView_checked (H : Host) (σ : Shape → Type)
    (facts : Shape → DerivedFacts)
    (batches : ∀ s, HostBatches (H.Route s × H.Instance s) (H.Bundle s) (σ s))
    (other : ∀ s, Extensions (H.Route s × H.Instance s) (H.Bundle s) (σ s))
    (calls : ∀ s, Addon → ExchangePosition →
      AddonCall (H.Route s) (H.Instance s) (H.Bundle s) (σ s))
    (priced : ∀ s, PricedBy (H.schedule s)
      (fullWire (facts s) s (batches s) (slotExtensions (calls s) (facts s) s (other s))))
    (hostFree : ∀ s, (batches s).RouteFree)
    (extFree : ∀ s st, (slotExtensions (calls s) (facts s) s (other s) st).RouteFree)
    (decode : (s : Shape) → PublicStatement s → List StageMoves → H.Transcript s)
    (expose : (s : Shape) → (p : HostPosition) → List StageMoves → H.Draws s p)
    (s : Shape) (r : H.Route s) (i : H.Instance s) (d : (H.Bundle s).Data)
    (hostRows : Stage → List Ledger.Full.Event)
    (events : Addon → ExchangePosition → List Ledger.Full.Event)
    (closeRows : List Ledger.Full.Event) (inv : ℕ → σ s → Prop)
    (fin : Unit → OracleBundle.empty.Data → Prop)
    (ledger : H.schedule s = bodyRows hostRows events (facts s) s ++ closeRows)
    (cert : ∀ n (h : n < bodyPieces.length),
      (bodyPieces[n].step (calls s) (facts s) s (batches s) (other s)).CheckedAt
        (bodyPieces[n].rows hostRows events (facts s) s) (r, i) d (inv n) (inv (n + 1)))
    (close : ∀ y, haveI := (batches s).closeUniform
      Checked ((batches s).close (r, i) y) d (inv bodyPieces.length y) fin
        (ledgerError closeRows (batches s).closeWire)) :
    Checked ((H.scheduledWithRunView σ facts batches
        (fun s => slotExtensions (calls s) (facts s) s (other s)) priced hostFree extFree decode
        expose).remaining s r i) d
      (inv 0 ((batches s).start (r, i))) fin
      ((H.scheduledWithRunView σ facts batches
        (fun s => slotExtensions (calls s) (facts s) s (other s)) priced hostFree extFree decode
        expose).error s) :=
  scheduled_checked H σ facts batches other calls priced hostFree extFree s r i d hostRows events
    closeRows inv fin ledger cert close

end Host

end BinaryJoltQed.Piop.Composition.Full
