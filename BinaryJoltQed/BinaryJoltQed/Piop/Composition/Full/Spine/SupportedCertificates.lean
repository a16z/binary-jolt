import BinaryJoltQed.Piop.Composition.Full.Spine.HostKnowledgeSound

/-!
# Knowledge soundness of the full verifier from certificates at the supported shapes

`fullRbrKnowledgeSound_of_certificates` builds the full host, so it asks that the full ledger
price every challenge of the wire at every shape, supported or not. The headline
`FullRbrKnowledgeSound` quantifies only over supported shapes that pass header admission and the
plan checks, and Rust rejects every other shape before it runs the verifier
(`crates/binary-jolt-verifier/src/admission/descriptor/policy.rs:130`,
`DescriptorPolicy::admit_row`). Off those shapes the pricing may fail.

The certificate route needs no host. The host's verifier after the commitments is
`P.remainingAt` at the default route, and its errors are the ledger errors of the wire
(`fullHost_remaining`, `fullHost_error`), both by definition. So this file states the
certificate on those two objects directly, and asks for nothing at the shapes that Rust rejects.

## Main results

* `fullRbrKnowledgeSound_of_certificatesOn`: `FullRbrKnowledgeSound` from a certificate on the
  verifier after the commitments at every supported, admitted shape, with no pricing premise.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Spec.Full.Epoch1 (Shape slotSpanLogBits)

/-- **`FullRbrKnowledgeSound` from a certificate at every supported, admitted shape.** Suppose
that at every supported shape that passes header admission and the plan checks, some claim `Ids`
on the statement and the committed data has a certificate on the verifier after the witness
message, at the default route and the ledger error of each challenge. Suppose also that `Ids`
makes the decoded witness, the step count `steps s` and the message's advice bytes, a witness of
`FullRelation`. Then the full protocol is round-by-round knowledge sound for `FullRelation` at
the node errors `P.nodeError`.

Unlike `fullRbrKnowledgeSound_of_certificates`, the statement asks no pricing of the wire, and
nothing at the shapes that admission rejects.
`crates/binary-jolt-verifier/src/verifier/entry.rs:139` (`verify`),
`crates/binary-jolt-verifier/src/admission/descriptor/policy.rs:130`
(`DescriptorPolicy::admit_row`) -/
theorem fullRbrKnowledgeSound_of_certificatesOn (P : FullProtocolParts) {support : SupportFlags}
    (mirrors : _root_.BinaryJoltQed.Full.Epoch1.Mirrors)
    (steps : (s : Shape) → PublicStatement s × (programBundle s).Data → TraceSheets s → ℕ)
    (certified : ∀ s, SupportedShape support s →
      s.PlanLayoutAdmitted mirrors slotSpanLogBits →
      ∃ Ids : PublicStatement s → (committedBundle s).Data → Prop,
        ClaimCertificate (P.remainingAt s (P.defaultRoute s))
          (ledgerError (P.ledger s).schedule (P.wire s)) Ids ∧
        ∀ i d, Ids i d →
          FullRelation fullTyping s (i, d.1) (extractWith (steps s) (i, d.1) d.2)) :
    FullRbrKnowledgeSound P mirrors support := fun s hs admitted =>
  let ⟨_, cert, holds⟩ := certified s hs admitted
  rbrKnowledgeSound_of_certificate (P.remainingAt s (P.defaultRoute s))
    (ledgerError (P.ledger s).schedule (P.wire s)) cert (FullRelation fullTyping s) (steps s)
    holds

end BinaryJoltQed.Piop.Composition.Full.Spine
