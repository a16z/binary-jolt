import BinaryJoltQed.Piop.Stages.Zicclsm.Cert
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.Halting

/-!
# Soundness of the `RV64I_Zicclsm` PIOP for halting Sail runs

This file states what the certificate of the `RV64I_Zicclsm` PIOP (`rv64iZicclsm_cert`) proves
about the public relation, as `Stages/Sail/Cert.lean` does for the plain RV64I PIOP. Fix an
epoch-1 public instance `i` of configuration `RV64I_Zicclsm` and a mask-2 admitted context that
matches it. If `i` has no halting Sail run (`Spec.Epoch1.HaltingSailRun`), the stage verifier is
round-by-round sound: each challenge `c` turns the verifier's state from false to true with
probability at most `err c`, and along every run of the verifier these errors sum to at most the
stage's error bound (`rv64iZicclsmStage_errBound` gives its value).

The input claims of the stage are those of the front chain and the claimed halt: the vanishing
mask-2 lane residual, the value bind's identity, the vanishing data side family (protection,
rank side, entry and outputs) and `zicclsmHalts`. The value bind's identity is
`Zicclsm.StraddleValueHolds` (`Zicclsm.straddleValuesHold_iff`). That the remaining claims give
the input claims `ZicclsmPre`, which `zicclsmPre_haltingSailRun_of_matches` consumes, is not
proved here: it is the named premise `ZicclsmFrontGivesPre`.

## What the statement leaves out

The statement inherits the caveats of `rv64iZicclsm_cert` (`Zicclsm/Cert.lean`): the seam from
the front chain to the tail (`FrontFeedsTail`) is a premise, the deferred opening checks one
scalar, the column weights are not proved equal to Rust's, and the soundness error of the WHIR
opening is not in the bound. `TableAgrees`, that the trace view and the bit table read the same
committed data, and `hpub`, that the public rows of the mask-2 layout are the admitted ones, are
premises of the tail.

## Main definitions

* `ZicclsmFrontGivesPre`: the front's input claims and the claimed halt give `ZicclsmPre`
  (unproved).

## Main statements

* `rv64iZicclsmStage_haltingSailRun_sound`: if the fixed instance has no halting Sail run, the
  `RV64I_Zicclsm` PIOP is round-by-round sound with the error of its certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open StraddlePort
open scoped ENNReal

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (p : ZicclsmFrontParams adm O)
  (viewF : TableView adm.layout O) (bitsOfF : O.Data → adm.layout.BitTable)
  {admitted : Admitted} (view : ZicclsmCommittedTable admitted O)
  (hL : adm.layout = admitted.layout)
  (mirror : MirrorSet admitted.widths) (bitsOf : O.Data → BitTable admitted)
  (H : PortMemoryHooks O admitted.logKRam admitted.logT) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) (plan : ZicclsmPortPlan adm.occupancy H) {PortIn : Type}
  {ports : ℕ} (K : ZicclsmChunkKeys G admitted.logT)
  (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (base : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
  (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ admitted.logKRam) → F128) (r₀ : PortIn)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (oracle : TraceOracle view.toSizedTable)
  (tailOf : ZicclsmChainOut viewF bitsOfF adm.occupancy.any →
    ZicclsmTailInput view.toSizedTable adm.occupancy PortIn)

/-- The front chain at the cells of the admitted instance. -/
local notation "frontZ" => frontChainZicclsm p viewF bitsOfF
  (Zicclsm.loadCells adm viewF bitsOfF) (Zicclsm.storeCells adm viewF bitsOfF)

/-- The field tables of the port members. -/
local notation "cellsZ" =>
  zicclsmChunkCells view.toSizedTable G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)

/-- The field tables of the port members at the port points. -/
local notation "tableZ" => zicclsmPortTable view.toSizedTable G cellsZ

/-- The field tables at the port points as tables in the port draw, with weights that do not
read the draw. -/
local notation "drawnZ" => zicclsmPortConstTables view.toSizedTable G cellsZ

/-- The port claims of `reduce.cycles`, with the weights at the port draw. -/
local notation "claimsZ" =>
  zicclsmDrawnEndpointClaims view.toSizedTable G (zicclsmConstWeights view.toSizedTable G cellsZ)
    order

/-- The public data of the port members, with fixed tiles and pushed-weight tables. -/
local notation "pubZ" => zicclsmFixedPublics base tile pushW

/-- The mask-2 tail of `rv64iZicclsmStage`. -/
local notation "tailZ" => zicclsmTailStage view.toSizedTable adm hL mirror G claimsZ bitsOf
  (zicclsmSumHooks plan pubZ G tableZ r₀ default)
  (plan.onSums pubZ G tableZ r₀ default) pubZ drawnZ oracle

/-- The `RV64I_Zicclsm` PIOP at the parameters of this section. -/
local notation "stageZ" => rv64iZicclsmStage adm p viewF bitsOfF view hL mirror bitsOf H G plan K ν
  base tile pushW r₀ order oracle tailOf

/-- The input claims of `zicclsmCyclesCarry` after a stage `s` include those of `s`. -/
private theorem pre_of_cyclesCarry (Delta : ZicclsmFrontOut adm → O.Data → Prop)
    (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm)) (straddle : Bool)
    (s : Stage O SpartanOuterInput
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle))
    {x : SpartanOuterInput} {d : O.Data}
    (h : (zicclsmCyclesCarry p viewF bitsOfF Delta G straddle s).Pre x d) : s.Pre x d := by
  cases straddle
  · exact h.1
  · exact h.1

/-- **The front's input claims give the input claims of the Zicclsm PIOP** (unproved premise):
if the mask-2 lane residual vanishes, the value bind's identity holds, the data side family of
the front (the combined protection table, the rank side family, the entry and output tables;
`ZicclsmFrontParams.dataSide`) vanishes and the final row is the claimed halt, then the bit table
satisfies `ZicclsmPre`. The residual is its first conjunct and the halt its final-row conjunct;
the entry PC, the outputs, the protection, the one-hot chunks, the range of the decoded straddle
tables, the key link, the coverage identity and the one-hot digits are not derived here from
the front's claims.
`crates/binary-jolt-verifier/src/verifier/outer.rs:126-136` -/
def ZicclsmFrontGivesPre : Prop :=
  ∀ d,
    (∀ i j,
      Tables.laneResidual Encoding.theta (zicclsmOuterWitness adm viewF bitsOfF d) i j = 0) →
    Zicclsm.StraddleValueHolds adm viewF bitsOfF d → (∀ i, p.dataSide viewF bitsOfF d i = 0) →
      zicclsmHalts adm hL → ZicclsmPre adm viewF bitsOfF d

/-- **The `RV64I_Zicclsm` PIOP is sound for halting Sail runs.** Let a mask-2 admitted context
match an epoch-1 instance `i` (`ZicclsmAdmittedMatchesInstance`), and take the premises of
`rv64iZicclsm_cert`: the trace view and the bit table read the same committed data
(`TableAgrees`), the public rows of the mask-2 layout are the admitted ones (`hpub`), and the
front chain feeds the tail (`FrontFeedsTail`). Let the front's input claims give `ZicclsmPre`
(`ZicclsmFrontGivesPre`). If `i` has no halting Sail run, some state function is false on the
empty transcript, stays false under every prover message, makes the verifier reject from a false
state, and turns from false to true at challenge `c` with probability at most `err c`; along
every run of the verifier these errors sum to at most the stage's error bound
(`rv64iZicclsmStage_errBound`).
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem rv64iZicclsmStage_haltingSailRun_sound {s : Shape} {i : Instance s}
    (m : ZicclsmAdmittedMatchesInstance i adm) (agrees : TableAgrees view.toSizedTable bitsOf)
    (hpub : (adm.onLayout admitted hL).pub = admitted.pub)
    (seam : FrontFeedsTail (frontZ) (tailZ) tailOf fun _ => zicclsmHalts adm hL)
    (front : ZicclsmFrontGivesPre adm p viewF bitsOfF hL) :
    (Choreo.oracleVerifier (stageZ).script).rbrSoundness {_z | ∃ n, HaltingSailRun i n} Set.univ
        (stageZ).err ∧
      ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (stageZ).spec path, (stageZ).err c ≤
        (stageZ).errBound := by
  have cert := rv64iZicclsm_cert adm p viewF bitsOfF view hL mirror bitsOf H G plan K ν base tile
    pushW r₀ order oracle tailOf agrees hpub seam
  refine ⟨SoundAt.sound fun x d => (cert.soundAt x d).weaken (fun pre => ?_)
    (fun _ _ _ => trivial), cert.bound⟩
  obtain ⟨front₀, halts⟩ := pre
  obtain ⟨residual, values, side⟩ := pre_of_cyclesCarry adm p viewF bitsOfF _ _ _ _ front₀
  have value := (Zicclsm.straddleValuesHold_iff (adm := adm) (view := viewF) (bitsOf := bitsOfF)
    (d := d)).mp values
  exact zicclsmPre_haltingSailRun_of_matches m (front d residual value side halts) value

end BinaryJoltQed.Piop.Stages
