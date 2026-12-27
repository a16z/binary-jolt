import BinaryJoltQed.Piop.Stages.Scope
import BinaryJoltQed.Piop.Stages.Seq

/-!
# Two stages in sequence that output both outputs

The `RV64I_Zicclsm` tail reads claims of `router.slots` that `router.cycles` does not pass on:
the virtual read `c_mem` of the slot exit and the store increment claim of the value bind. Under
mask 2 the native input of `router.cycles` holds only the cycle point `r₁`, the slot point `x`
and the folds (`CycleRoutersInput`), so the output of `router.cycles` does not carry them. Rust's
`memory.read` reads both outputs, `ReadInputs::upstream(&router.slots, &cycles.output)`
(`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:43-50`).

`Stage.seqCarry s₁ s₂ input K` runs `s₁` and then `s₂` on `input y`, as `Stage.seq`, and outputs
the pair of the two outputs. Its output claims are `K y` about the first output, a part of the
first stage's output claims that the second stage does not read, and the second stage's output
claims. The second stage keeps the committed data, so a claim `K y d` that holds after `s₁` holds
after `s₂`, and a false one stays false: the errors are those of `Stage.seq`.

## Main definitions

* `Stage.seqCarry`: the two stages in sequence, outputting both outputs.

## Main statements

* `Stage.Cert.seqCarry`: the sequence is certified when the first stage's output claims give the
  second stage's input claims and `K`, and the second stage's input claims and `K` give back the
  first stage's output claims.
* `Stage.seqCarry_errBound`: the error is the sum of the two errors.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {O : OracleBundle} {In Mid Mid' Out : Type}

/-- **Two stages in sequence that output both outputs**: `s₁` on the input, then `s₂` on
`input y` of the output `y` of `s₁`; the block outputs `(y, z)` with `z` the output of `s₂`. The
input claims are those of `s₁`; the output claims are `K y`, the claims about `y` that `s₂` does
not read, and the output claims of `s₂`. Each challenge is charged by the stage that draws it. -/
def Stage.seqCarry (s₁ : Stage O In Mid) (s₂ : Stage O Mid' Out) (input : Mid → Mid')
    (K : Mid → O.Data → Prop) : Stage O In (Mid × Out) where
  spec := s₁.spec.append fun _ => s₂.specThenOutput
  script :=
    protocol
      input x
      run y ← fun _ => s₁.script x
      run z, oracles o ← fun _ => s₂.script (input y)
      output (y, z), oracles o
  Pre := s₁.Pre
  Post w d := K w.1 d ∧ s₂.Post w.2 d
  err := s₁.errThen s₂.errThenOutput
  errBound := s₁.errBound + s₂.errBound

/-- **The error of two stages in sequence that output both outputs** is the sum of their errors. -/
theorem Stage.seqCarry_errBound (s₁ : Stage O In Mid) (s₂ : Stage O Mid' Out) (input : Mid → Mid')
    (K : Mid → O.Data → Prop) :
    (s₁.seqCarry s₂ input K).errBound = s₁.errBound + s₂.errBound :=
  rfl

/-- **Two certified stages in sequence that output both outputs are certified** when the first
stage's output claims give the second stage's input claims and the carried claims `K y`
(`forward`), and the second stage's input claims with `K y` give back the first stage's output
claims (`backward`). Completeness: the honest run of `s₁` ends with true output claims, which
give the input claims of `s₂` and `K y`; `s₂` keeps the data, so `K y` still holds at its end.
Soundness: from false input claims, an accepting run of `s₁` ends with true output claims only
through a bad challenge; otherwise either the input claims of `s₂` or `K y` are false. A false
`K y d` stays false, since `s₂` keeps the data, and from false input claims an accepting run of
`s₂` ends with true output claims only through a bad challenge of its own. -/
theorem Stage.Cert.seqCarry {s₁ : Stage O In Mid} {s₂ : Stage O Mid' Out} {input : Mid → Mid'}
    {K : Mid → O.Data → Prop} (c₁ : s₁.Cert) (c₂ : s₂.Cert)
    (forward : ∀ y d, s₁.Post y d → s₂.Pre (input y) d ∧ K y d)
    (backward : ∀ y d, s₂.Pre (input y) d → K y d → s₁.Post y d) :
    (s₁.seqCarry s₂ input K).Cert := by
  refine Stage.Cert.of_inputs ?_ ?_ ?_ ?_
  · exact fun x d => eval_bind_keeps (c₁.keeps x d) fun _ =>
      eval_bind_keeps (c₂.keeps _ d) fun _ _ => rfl
  · intro x d pre
    refine c₁.bindComplete pre fun y post => ?_
    exact CompleteAt.bind (c₂.completeAt (forward y d post).1) fun _ _ reduced =>
      completeAt_output ⟨reduced.1, (forward y d post).2, reduced.2⟩
  · intro x d
    refine c₁.bindScope (frame := True) (fun h => h.1) fun y => ?_
    exact (SoundAt.bind_of_accepts (c₂.soundAt_beside (K y) (input y) d) fun _ _ =>
      soundAt_output (post := fun (w : Mid × Out) e => K w.1 e ∧ s₂.Post w.2 e) (z := (y, _))
        fun h => ⟨h.2, h.1⟩).weaken
      (fun (h : s₂.Pre (input y) d ∧ K y d) => ⟨backward y d h.1 h.2, trivial⟩) fun _ _ h => h
  · exact c₁.sum_errThen_le c₂.sum_errThenOutput_le

end BinaryJoltQed.Piop.Stages
