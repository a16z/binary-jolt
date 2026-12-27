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

## What the seam at the mask-2 front chain needs

The tail's input claims contain two claims at the bit point `p = x_{0:6}` that `router.slots`
draws: the output claim of `memory.read`, that `IoMask(k) (RamFinal⁺(k, p) + ValIo(k, p))`
vanishes at every RAM word `k`, and the entry term of `memory.bytecode`. Rust's output check takes
its six bit coordinates from `router.slots`
(`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs:43-51`). The front chain
carries both at `x` (`ZicclsmFrontParams.IoSideAt`): its data side family holds the table of
`EntryPc` and the output tables with the port writes (`ZicclsmFrontParams.ioSide`), as the plain
RV64I front holds `EntryAt` and `OutputsAt`.

The iff needs one set of port tables: the front's output table adds the port writes of the
front's port tables, the tail's output claim those of the tables read off the port sums
(`zicclsmSumHooks`), and with a port write in one and not the other the two output claims differ.
The soundness statement for halting Sail runs (`rv64iZicclsmStage_haltingSailRun_sound`) fixes the
front's port tables to `zicclsmSumHooks`, as Rust's verifier has one `RA_P` and one `WA_P` per
family (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). The iff still
needs two things that the certificate's parameters do not yet fix.

* **One bit table.** The front reads the committed data through one bit table and the tail
  through another. With unrelated tables the iff fails: take honest front data and a tail table
  whose final RAM differs at one I/O word.
* **The tail input.** The tail input carries the added column claims, the store increment claim,
  the code claim and the router data of the port members, which must be built from the output of
  `router.cycles` and the value bind's claims.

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
