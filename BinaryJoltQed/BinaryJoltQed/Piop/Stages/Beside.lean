import BinaryJoltQed.Piop.Stages.Seq

/-!
# A stage under a claim about the committed data

Some input claims of a stage are not output claims of the stage before it but facts about the
committed data, such as the claim of `router.cycles` that every chunk of the witness is one-hot,
which `router.slots` does not output. Such a fact `Inv` cannot pass through `Stage.Cert.seq`,
whose link asks that the second stage's input claims hold exactly when the first stage's output
claims do. Instead it enters the input claims of the block: `s.assuming Inv` is the stage `s` with
the input claims `s.Pre x d ∧ Inv d`.

`s.assuming Inv` is not certified from a certificate of `s` alone. Let `s` have no messages, the
input and output claims `True` and error zero, and let `Inv` be `False`: the input claims of
`s.assuming Inv` are false, and every run ends with true output claims. The stage is certified
when `Inv` also enters its output claims (`Stage.beside`, `Stage.Cert.beside`): every run keeps
the committed data, so a false `Inv` stays false. In a sequence the output claims need not carry
`Inv` when the second stage's input claims hold exactly when the first stage's output claims and
`Inv` do (`Stage.Cert.seq_assuming`).

## Main definitions

* `Stage.assuming`: a stage with a claim about the committed data added to its input claims.
* `Stage.beside`: a stage with a claim about the committed data added to its input and output
  claims.

## Main statements

* `Stage.Cert.beside`: a certified stage is certified beside any claim about the committed data.
* `Stage.Cert.seq_assuming`: two certified stages in sequence are certified under a claim `Inv`
  about the committed data when the first stage's output claims and `Inv` give the second stage's
  input claims, and the second stage's input claims give back both.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open scoped ENNReal

variable {O : OracleBundle} {In Mid Mid' Out : Type}

/-- **A stage under a claim about the committed data**: the stage `s`, with the claim `Inv d`
about the committed data `d` added to its input claims. The script, the output claims and the
errors are those of `s`. -/
def Stage.assuming (s : Stage O In Out) (Inv : O.Data → Prop) : Stage O In Out where
  spec := s.spec
  script := s.script
  Pre x d := s.Pre x d ∧ Inv d
  Post := s.Post
  err := s.err
  errBound := s.errBound

/-- **A stage beside a claim about the committed data**: the stage `s`, with the claim `Inv d`
about the committed data `d` added to its input and to its output claims. The script and the
errors are those of `s`. -/
def Stage.beside (s : Stage O In Out) (Inv : O.Data → Prop) : Stage O In Out where
  spec := s.spec
  script := s.script
  Pre x d := s.Pre x d ∧ Inv d
  Post y d := s.Post y d ∧ Inv d
  err := s.err
  errBound := s.errBound

/-- **A certified stage is certified beside any claim about the committed data**: every run
keeps the data, so a true claim stays true for completeness, and a false claim stays false, so
that no run ends with it true. -/
theorem Stage.Cert.beside {s : Stage O In Out} (c : s.Cert) (Inv : O.Data → Prop) :
    (s.beside Inv).Cert :=
  Stage.Cert.of_inputs c.keeps
    (fun _ _ pre obs h => (c.completeAt pre.1 obs h).imp_right fun h => ⟨h.1, h.2, pre.2⟩)
    (fun x d => c.soundAt_beside Inv x d) c.bound

/-- **Two certified stages in sequence under a claim about the committed data are certified**
when the first stage's output claims and the claim give the second stage's input claims, and the
second stage's input claims give back both. From true input claims and a true claim every honest
run of the first stage ends with true output claims, and the data is kept, so the second starts
from true input claims. From false input claims of the first stage, it ends with true output
claims only through a bad challenge, and otherwise the second stage starts from false input
claims. From a false claim, the second stage starts from false input claims, since they imply
the claim and the data is kept. In both cases it ends with true output claims only through a bad
challenge of its own. -/
theorem Stage.Cert.seq_assuming {s₁ : Stage O In Mid} {s₂ : Stage O Mid' Out}
    {input : Mid → Mid'} {Inv : O.Data → Prop} (c₁ : s₁.Cert) (c₂ : s₂.Cert)
    (forward : ∀ y d, s₁.Post y d → Inv d → s₂.Pre (input y) d)
    (backward : ∀ y d, s₂.Pre (input y) d → s₁.Post y d ∧ Inv d) :
    ((s₁.seq s₂ input).assuming Inv).Cert :=
  (c₁.beside Inv).seq (input := input) c₂ fun y d => ⟨fun h => forward y d h.1 h.2, backward y d⟩

end BinaryJoltQed.Piop.Stages
