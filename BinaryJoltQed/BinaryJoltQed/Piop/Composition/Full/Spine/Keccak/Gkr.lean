import BinaryJoltQed.Piop.Keccak.ArkLib.Sound.Reduction
import BinaryJoltQed.Piop.Composition.Full.Sound.Transport

/-!
# The Keccak GKR certificate on the host's committed data

`Piop.Keccak.keccakGkr_rbrSound` certifies the Keccak GKR over its own oracle, the committed
Keccak tables. The host verifier reads committed data of another shape. An oracle map `tables`
answers the GKR's table queries from the host's data: it is the view of the committed sheets as
Keccak tables. This file restates the GKR's certificate there.

Two forms. The first runs the GKR through the map (`Choreo.mapBundle`), and its output oracles
are the tables. The second is for a host script that keeps the host's data: it needs only that
the script's checks and output claims are the GKR's on the viewed tables, and that its output
data views as the GKR's output tables (`RunsGkr`). The native Keccak exchange runs the GKR in
this second form, between the statement and the finish.
`crates/binary-jolt-verifier/src/stages/link/keccak/framework.rs:137`
(`KeccakChain::verify_native_stream`), `crates/binary-jolt-keccak-gkr/src/verify.rs:241`
(`verify`)

## Main definitions

* `RunsGkr`: a host script runs the Keccak GKR on the tables that `tables` views.

## Main statements

* `keccakGkr_checked_mapBundle`: the GKR through the map is certified from a true output claim.
* `RunsGkr.checked`: a host script that runs the GKR has the same certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive Interaction
open Router.Slots (Checked)
open Verifier.Transcript (F128)
open Piop.Keccak (Params OutputClaim Claims keccakTables keccakGkr keccakGkrProtocolSpec
  keccakGkrRoundError)

variable (params : Params F128) [SampleableType params.productPoints] (shape : Piop.Keccak.Shape)
  {O : OracleBundle} (tables : OracleMap O (keccakTables shape F128))

/-- **The Keccak GKR on the host's data.** Run the GKR on the claim `claim`, reading the tables
through `tables`. If the output claim is false on the viewed tables, a run passes every check and
ends with true openings only after a bad challenge, at the errors `keccakGkrRoundError`.

The premises are those of `keccakGkr_rbrSound`: the packing is correct and the word tail is
defined.
`crates/binary-jolt-keccak-gkr/src/verify.rs:241` (`verify`) -/
theorem keccakGkr_checked_mapBundle (hcorrect : params.rmfe.Correct)
    (htail : params.WordTailDefined) (claim : OutputClaim shape F128) (d : O.Data) :
    Checked ((keccakGkr params shape claim).mapBundle (c' := .base O) tables) d
      (claim.Holds params (tables.f d).start (tables.f d).outputs)
      (fun out t => out.Holds t.start t.outputs) (keccakGkrRoundError params shape) :=
  Transport.checked_mapBundle tables
    (Checked.of_sound (Piop.Keccak.keccakGkr_rbrSound params hcorrect htail) id fun _ h => h)

/-- **A host script runs the Keccak GKR** on the tables that `tables` views, from the claim
`claim`. On every data and transcript, the script makes the GKR's checks and outputs the GKR's
claims, and its output data views as the GKR's output tables.

A script that keeps the host's data meets the last condition when the GKR hands its tables on
unchanged. -/
def RunsGkr (claim : OutputClaim shape F128)
    {M : OracleBundle} (view : OracleMap M (keccakTables shape F128))
    (g : Choreo .oracle (.base O) M Unit Unit (Claims shape F128)
      (keccakGkrProtocolSpec params shape)) : Prop :=
  ∀ d tr,
    (g.eval d tr).1 = ((keccakGkr params shape claim).eval (tables.f d) tr).1 ∧
      (g.eval d tr).2.1 = ((keccakGkr params shape claim).eval (tables.f d) tr).2.1 ∧
        view.f (g.eval d tr).2.2 = ((keccakGkr params shape claim).eval (tables.f d) tr).2.2

/-- **A host script that runs the Keccak GKR is certified as the GKR is.** If the output claim is
false on the viewed tables, a run passes every check and ends with openings true on the viewed
output tables only after a bad challenge, at the errors `keccakGkrRoundError`. -/
theorem RunsGkr.checked (hcorrect : params.rmfe.Correct) (htail : params.WordTailDefined)
    {claim : OutputClaim shape F128} {M : OracleBundle}
    {view : OracleMap M (keccakTables shape F128)}
    {g : Choreo .oracle (.base O) M Unit Unit (Claims shape F128)
      (keccakGkrProtocolSpec params shape)}
    (runs : RunsGkr params shape tables claim view g) (d : O.Data) :
    Checked g d (claim.Holds params (tables.f d).start (tables.f d).outputs)
      (fun out m => out.Holds (view.f m).start (view.f m).outputs)
      (keccakGkrRoundError params shape) := by
  obtain ⟨tree⟩ := Checked.of_sound (a := claim) (d := tables.f d)
    (post := fun out t => out.Holds t.start t.outputs)
    (Piop.Keccak.keccakGkr_rbrSound params hcorrect htail) id fun _ h => h
  refine ⟨tree.weaken id fun tr h => ?_⟩
  obtain ⟨checks, out, data⟩ := runs d tr
  rw [← checks, ← out, ← data]
  exact h

end BinaryJoltQed.Piop.Composition.Full.Spine
