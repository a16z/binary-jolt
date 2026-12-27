import BinaryJoltQed.Piop.Stages.Beside

/-!
# The seam from the `RV64I_Zicclsm` front chain to the `RV64I_Zicclsm` tail

The mask-2 verifier runs the front chain (`spartan.outer`, the value bind, `router.slots`,
`router.cycles`) and then the tail (`memory.read` with ports, `memory.value` with port writes,
`memory.bytecode` with the port members, `reduce.cycles`, `open.columns`). The two compose into one
certified stage when the front chain's output claims, with a claim about the public program that
the tail tests itself (its halt), are exactly the tail's input claims at the tail input built
from the front chain's output. `FrontFeedsTail` states this, and `FrontFeedsTail.cert` composes
two certified stages along it.

## The seam is not yet available for the mask-2 front chain

The tail's input claims contain two claims at the bit point `p = x_{0:6}` that `router.slots`
draws: the output claim of `memory.read`, that `IoMask(k) (RamFinal⁺(k, p) + ValIo(k, p))`
vanishes at every RAM word `k`, and the entry term of `memory.bytecode`. Rust's output check takes
its six bit coordinates from `router.slots`
(`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs:43-51`). The plain RV64I
front chain binds these claims at `x` through side families of `router.slots` (`EntryAt`,
`OutputsAt` in `Router/Cycles/Deferred.lean`). The mask-2 front chain has as data side family only
the combined protection table and the rank side family (`ZicclsmFrontParams.dataSide`), so none of
its output claims mentions the final RAM or the entry PC.

So the iff fails at the mask-2 front chain for every tail input map. The smallest counterexample
has no declared family. Take committed data whose final RAM disagrees with the public outputs at
one I/O word `k` and is honest otherwise. Take the front chain's output whose sent values are the
true values at the drawn points. Every output claim of the front chain holds there. The output
residual at `k` is a nonzero multilinear polynomial in `p`, so it is nonzero at all but a fraction
`6 / |F|` of bit points, and the tail's input claim `outputs` fails at the image of every such
output. Adding `OutputsAgree` as a claim about the data does not help: the backward direction
would then have to derive the claim on the whole cube from its value at one point.

The true form adds the two tables to the data side family of the front, as the plain RV64I front
does. That family is a field of the front chain (`FrontChain.lean`), which this file does not
change.

## Main definitions

* `FrontFeedsTail`: the front chain's output claims and a claim about the data are the tail's
  input claims at the mapped input.

## Main statements

* `FrontFeedsTail.cert`: two certified stages compose along a seam.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive

variable {O : OracleBundle} {In Mid TailIn : Type}

/-- **The front chain feeds the tail** at the tail input map `input` under the claim `Inv` about
the committed data: at every output `y` of the front chain and every committed data `d`, the
front chain's output claims at `y` with `Inv d` are the tail's input claims at `input y`. The
forward direction gives completeness, the backward direction soundness. In the composed verifier
`Inv` is the halt claim of the final row, which `memory.bytecode` tests itself
(`ZicclsmTailInputHolds.halts`). -/
def FrontFeedsTail (front : Stage O In Mid) (tail : Stage O TailIn Unit) (input : Mid → TailIn)
    (Inv : O.Data → Prop) : Prop :=
  ∀ y d, front.Post y d ∧ Inv d ↔ tail.Pre (input y) d

/-- **Two certified stages compose along a seam**: the front chain, then the tail at the mapped
input, under the claim `Inv`, is certified with the sum of the two errors
(`Stage.Cert.seq_assuming`). -/
theorem FrontFeedsTail.cert {front : Stage O In Mid} {tail : Stage O TailIn Unit}
    {input : Mid → TailIn} {Inv : O.Data → Prop} (seam : FrontFeedsTail front tail input Inv)
    (c₁ : front.Cert) (c₂ : tail.Cert) : ((front.seq tail input).assuming Inv).Cert :=
  c₁.seq_assuming c₂ (fun y d post inv => (seam y d).mp ⟨post, inv⟩) fun y d pre =>
    (seam y d).mpr pre

end BinaryJoltQed.Piop.Stages
