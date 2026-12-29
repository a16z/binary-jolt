import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.BaseWords
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.CarryReads
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.FrontClaims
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
rank side, entry and outputs), the one-hot address chunks, with a family the fit of every record
table, and `zicclsmHalts`. The value bind's identity is `Zicclsm.StraddleValueHolds`
(`Zicclsm.straddleValuesHold_iff`). These claims give the claims `ZicclsmDecodedPre`, which
`zicclsmPre_haltingSailRun_of_matches` consumes (`zicclsmDecodedPre_of_frontClaims`), when the
front's port tables are the decoded store increments at the committed data
(`ZicclsmPortWritesDecoded`), its protection tables are the admitted ones
(`ZicclsmFrontParams.ofAdmitted`), and the base words of the live records leave room for their
successor. The front's port tables are those that the tail reads off the port sums
(`zicclsmSumHooks`), and the premise `ZicclsmPortWritesDecodedFit` asks them to decode only at
data with one-hot base digits and fitting base words. The front does not check the base words;
the tail does, with the port member `PortBounds`. Since the front chain is certified, its true
input claims give some true output claims (`Stage.Cert.exists_post`), the seam turns them into
the tail's input claims, and the `PortBounds` gap among those gives the bound
(`zicclsmBaseWords_of_frontPre`).
The stage is stated at the tiles that the verifier computes from the census
(`zicclsmCensusTile`). The step needs one-hot base digits from the `PortOneHot` claims at every
port point (`ZicclsmBaseOneHotRead`, unproved) and the bounds carries reading the committed top
cells,
which follows from the carry reads of the chunk weights (`ZicclsmBoundsCarryReads`,
`boundsCarriesReadTopCells_of_carryReads`). The protection
claims need no unprotected word: at each cycle the key link leaves a RAM word with no record
increment (`ZicclsmAdmitted.exists_increment_eq_zero`). The one-hot digits of `ZicclsmPre` are
not needed: the reconstruction reads only decoded values, and the front's fit of the record
tables bounds the decoded cycles.

## What the statement leaves out

The statement inherits the caveats of `rv64iZicclsm_cert` (`Zicclsm/Cert.lean`): the seam from
the front chain to the tail (`FrontFeedsTail`) is a premise, the deferred opening checks one
scalar, the column weights are not proved equal to Rust's, and the soundness error of the WHIR
opening is not in the bound. `LayoutTableAgrees`, that the trace view and the bit table read the
same committed data, is a premise of the tail. The tail reads the public rows of the mask-2
statement itself, so programs with `LOAD2_X0`, `LOAD4_X0` or `LOAD8_X0` rows are covered.

## Main definitions

* `ZicclsmPortWritesDecodedFit`: the port tables decode the store increments at data with
  one-hot base digits and fitting base words (unproved).

## Main statements

* `zicclsmBaseDigitsOneHot_of_frontPre`: the base digits are one-hot at every true front input.
* `zicclsmBaseWords_of_frontPre`: the base words fit at every true front input.
* `rv64iZicclsmStage_haltingSailRun_sound`: if the fixed instance has no halting Sail run, the
  `RV64I_Zicclsm` PIOP is round-by-round sound with the error of its certificate.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open StraddlePort
open scoped ENNReal

variable {O : OracleBundle} (adm : ZicclsmAdmitted)
  (view : ZicclsmCommittedTable adm.memoryView O) (bitsOf : O.Data → adm.layout.BitTable)
  (mirror : MirrorSet adm.widths)
  (H : PortMemoryHooks O adm.memoryView.logKRam adm.memoryView.logT) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) (plan : ZicclsmPortPlan adm.occupancy H) {PortIn : Type}
  {ports : ℕ} (K : ZicclsmChunkKeys G adm.layout.logT)
  (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ adm.layout.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (base : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ adm.layout.logKRam) → F128) (r₀ : PortIn)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (oracle : TraceOracle view.toSizedTable)
  (tailOf : ZicclsmChainOut view.toSizedTable bitsOf adm.occupancy.any →
    ZicclsmTailInput view.toSizedTable adm.occupancy PortIn)

/-- The field tables of the port members. -/
local notation "cellsZ" =>
  zicclsmChunkCells view.toSizedTable G K.toZicclsmChunkReads (zicclsmKeyedWeights K ν)

/-- The field tables of the port members at the port points. -/
local notation "tableZ" => zicclsmPortTable view.toSizedTable G cellsZ

/-- The field tables at the port points as tables in the port draw, with weights that do not
read the draw. -/
local notation "drawnZ" =>
  Geometry.LaneTables.affine (zicclsmPortLaneConstTables view.toSizedTable G cellsZ)

/-- The field tables at the port points as lane tables, with zero constants. -/
local notation "laneZ" => zicclsmPortLaneConstTables view.toSizedTable G cellsZ

/-- The lane tables read each field's own linear part. -/
local notation "laneZ_aliased" => zicclsmPortLaneConstTables_aliased view.toSizedTable G cellsZ

/-- The port claims of `reduce.cycles`, with the weights at the port draw. -/
local notation "claimsZ" =>
  zicclsmSentEndpointClaims view.toSizedTable G (zicclsmConstWeights view.toSizedTable G cellsZ)
    (Grouping.id G) order

/-- The public data of the port members, with fixed tiles and pushed-weight tables. -/
local notation "pubZ" => zicclsmFixedPublics base (zicclsmCensusTile adm) pushW

/-- The read and write tables of the memory stages, read off the port sums at the router data
`r₀` and the default port points. The front's output and protection tables and the tail's memory
stages read these same tables, as Rust's verifier has one `RA_P` and one `WA_P` per family
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). -/
local notation "hooksZ" => zicclsmSumHooks plan pubZ G tableZ r₀ default

/-- The front's parameters at the admitted instance, with the port tables read off the port
sums. -/
local notation "pZ" => ZicclsmFrontParams.ofAdmitted adm bitsOf hooksZ

/-- The front chain at the cells of the admitted instance. -/
local notation "frontZ" => frontChainZicclsm (pZ) view.toSizedTable bitsOf
  (Zicclsm.loadCells adm view.toSizedTable bitsOf) (Zicclsm.storeCells adm view.toSizedTable bitsOf)

/-- The mask-2 tail of `rv64iZicclsmStage`. -/
local notation "tailZ" => zicclsmTailStage adm view.toSizedTable mirror G claimsZ bitsOf
  hooksZ (plan.onSums pubZ G tableZ r₀ default) pubZ laneZ laneZ_aliased oracle

/-- The `RV64I_Zicclsm` PIOP at the parameters of this section. -/
local notation "stageZ" => rv64iZicclsmStage adm (pZ) view bitsOf mirror H G plan K ν
  base (zicclsmCensusTile adm) pushW r₀ order oracle tailOf

/-- **The port tables decode the store increments at well-formed data** (unproved premise): at
every committed data `d` whose base digits are one-hot (`StraddleBaseDigitsOneHot`) and whose
live records have a base word with a successor in RAM, the summed port write of the front's
parameters `p` is the record increment at every RAM word, word bit and cycle
(`ZicclsmPortWritesDecoded`). Rust adds the port writes to the RAM history
(`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:210-214`), and its `WA_P` is the
`PortWrite` sum (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:158-213`). The
two hypotheses are what the stage's input claims give at the data in hand
(`zicclsmBaseDigitsOneHot_of_frontPre`, `zicclsmBaseWords_of_frontPre`); at ill-formed data the
port sums need not decode to any increment.

Three things stand between this premise and a proof for the port tables read off the port sums
(`zicclsmSumHooks`):

* the model's chunk tables let the head paths and the increment forms read no batch point
  (`ZicclsmChunkReads.heads_quiet`, `ZicclsmChunkReads.words_quiet`), so their `WA_P[k, b, j]`
  depends on neither the word `k` nor the bit `b`, while a store record's increment lies on its
  words $A$ and $A + 1$ alone. The premise is false for those tables at every data with a live
  store record of nonzero increment. Rust binds the head at $a_{\mathrm{ram}}$
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:206-212`) and reads each
  increment form at the bit point
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:515-531`);
* the sum reads the cycle of each write through its cycle digits at $r_5 = j$, so it needs
  one-hot cycle digits. Rust's `OneHot` member checks them at the link point $r_3$ only
  (`crates/binary-jolt-verifier/src/stages/link/record.rs:310-328`, the certificate built at
  $r_3$ in `crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:151-169`);
* the committed cells must be bits, so that a cell's field value is its decoded bit. -/
def ZicclsmPortWritesDecodedFit (p : ZicclsmFrontParams adm O) (tv : TableView adm.layout O) :
    Prop :=
  ∀ d, StraddleBaseDigitsOneHot adm tv d →
    (∀ family m, adm.occupancy.records family = some m → ∀ g < (adm.census family).live,
      (adm.straddleRowsOf tv d family g).baseWord + 1 < 2 ^ adm.layout.logKRam) →
    ZicclsmPortWritesDecoded p tv d

/-- **The `PortOneHot` claims make the base digits one-hot at every true front input.** Let the
front chain feed the tail, let the claimed halt hold, and let the input claims of the front chain
hold at committed data `d`. Some output of the certified front chain has true output claims
(`Stage.Cert.exists_post`), the seam makes the tail's input claims true at its image, and with a
family those state the port claims at every port point, from which `oneHot` reads one-hot base
digits. Without a family no record is live. -/
theorem zicclsmBaseDigitsOneHot_of_frontPre
    (seam : FrontFeedsTail (frontZ) (tailZ) tailOf fun _ => zicclsmHalts adm)
    (oneHot : ZicclsmBaseOneHotRead adm (pubZ) G (drawnZ) view.toSizedTable)
    (halts : zicclsmHalts adm) {x : SpartanOuterInput} {d : O.Data} (pre : (frontZ).Pre x d) :
    StraddleBaseDigitsOneHot adm view.toSizedTable d := by
  cases hany : adm.occupancy.any
  · exact fun family m hm => absurd hm (adm.records_ne_some_of_any_eq_false hany family m)
  obtain ⟨y, post⟩ := (frontChainZicclsm_cert_cells (p := pZ) (view := view.toSizedTable)
    (bitsOf := bitsOf)).exists_post pre
  exact oneHot _ _ (ZicclsmTailInputHolds.ports ((seam y d).mp ⟨post, halts⟩) hany)

/-- **The tail's `PortBounds` member bounds the base words at every true front input.** Let the
front chain feed the tail (`FrontFeedsTail`), let the claimed halt hold, and let the input claims
of the front chain hold at committed data `d`. The front chain is certified
(`frontChainZicclsm_cert_cells`), so some output of it has true output claims
(`Stage.Cert.exists_post`), and the seam makes the tail's input claims true at its image. With a
family, those claims state the gaps of the port members other than `PortAccess` and `PortWrite`
at every port point, `PortBounds` among them. With the tiles that the verifier computes from the
census (`zicclsmCensusTile`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::selects`), one-hot
base digits from those claims at every port point (`ZicclsmBaseOneHotRead`) and the carry reads
of the chunk weights (`ZicclsmBoundsCarryReads`), which make the bounds carries read the top
cells (`boundsCarriesReadTopCells_of_carryReads`), the successor of every live record's base word
is a RAM word (`ZicclsmAdmitted.straddleBase_succ_lt_of_routerGaps`). -/
theorem zicclsmBaseWords_of_frontPre
    (seam : FrontFeedsTail (frontZ) (tailZ) tailOf fun _ => zicclsmHalts adm)
    (oneHot : ZicclsmBaseOneHotRead adm (pubZ) G (drawnZ) view.toSizedTable)
    (carries : ZicclsmBoundsCarryReads adm view.toSizedTable G K ν)
    (halts : zicclsmHalts adm) {x : SpartanOuterInput} {d : O.Data} (pre : (frontZ).Pre x d)
    (family : Family) (m : ℕ) (hm : adm.occupancy.records family = some m)
    (g : ℕ) (hg : g < (adm.census family).live) :
    (adm.straddleRowsOf view.toSizedTable d family g).baseWord + 1 < 2 ^ adm.layout.logKRam := by
  cases hany : adm.occupancy.any
  · exact absurd hm (adm.records_ne_some_of_any_eq_false hany family m)
  obtain ⟨y, post⟩ := (frontChainZicclsm_cert_cells (p := pZ) (view := view.toSizedTable)
    (bitsOf := bitsOf)).exists_post pre
  have ports := ZicclsmTailInputHolds.ports ((seam y d).mp ⟨post, halts⟩) hany
  have claims := ports default
  refine adm.straddleBase_succ_lt_of_routerGaps (oneHot _ _ ports) (fun m ha hw => ?_)
    (straddleBoundsRead_of_tiles
      (portTilesLive_fixedPublics (admitted := adm.memoryView) adm base pushW
        (tailOf y).ports default)
      (boundsCarriesReadTopCells_of_carryReads carries default d)) family m hm g hg
  have gap := claims m ha hw
  rw [zicclsmPortLaneConstTables_affine] at gap
  exact (G.gapDrawn_ofTable (tableZ) default m _ d).symm.trans gap

/-- **The `RV64I_Zicclsm` PIOP is sound for halting Sail runs.** Let a mask-2 admitted context
match an epoch-1 instance `i` (`ZicclsmAdmittedMatchesInstance`). If `i` has no halting Sail run,
some state function is false on the empty transcript, stays false under every prover message,
makes the verifier reject from a false state, and turns from false to true at challenge `c` with
probability at most `err c`; along every run of the verifier these errors sum to at most the
stage's error bound (`rv64iZicclsmStage_errBound`). The base words of the live records come from
the tail's `PortBounds` member (`zicclsmBaseWords_of_frontPre`). The remaining premises, and why
each is still one:

* `agrees`: the trace view and the bit table read the same committed data
  (`LayoutTableAgrees`), a premise of the tail in `rv64iZicclsm_cert`, not proved there;
* `seam`: the front chain feeds the tail (`FrontFeedsTail`), a premise of `rv64iZicclsm_cert`,
  not proved there (`Zicclsm/Seam.lean` lists what it needs);
* `writes`: at data with one-hot base digits and fitting base words, the port tables read off
  the port sums are the decoded store increments (`ZicclsmPortWritesDecodedFit`); the tail
  checks the port writes only through the `PortWrite` member at the drawn points, not at every
  word, bit and cycle, and the premise is false for the model's chunk tables, whose heads and
  increment forms read no batch point;
* `oneHot`: the port claims at every port point make the base digits one-hot
  (`ZicclsmBaseOneHotRead`). `zicclsmBaseOneHotRead_of_targets` derives it from public base
  targets read at $a_{\mathrm{ram}}$ (`ZicclsmBaseTargetsAtAram`) and base pairs that read the
  digits there (`ZicclsmBasePairsRead`, unproved). The fixed public data do not meet the first:
  they take the base mirror targets from the router data, while Rust computes them at
  $a_{\mathrm{ram}}$ (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:516`). A claim at
  one port point would not do: the mirror check at one point passes digits that are not one-hot
  (`mirrorCounterDigit_mirror_holds`);
* `carries`: the bounds carries are the top-value reads of the base digits, as weights of their
  committed chunks (`ZicclsmBoundsCarryReads`), a fact about the geometry `G` and the chunk reads
  `K`, `ν`, which the composition leaves as parameters; it no longer refers to the port points
  or the committed data.

The tiles are those the verifier computes from the census (`zicclsmCensusTile`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::selects`).

`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt` -/
theorem rv64iZicclsmStage_haltingSailRun_sound {s : Shape} {i : Instance s}
    (m : ZicclsmAdmittedMatchesInstance i adm)
    (agrees : LayoutTableAgrees view.toSizedTable bitsOf)
    (seam : FrontFeedsTail (frontZ) (tailZ) tailOf fun _ => zicclsmHalts adm)
    (writes : ZicclsmPortWritesDecodedFit adm (pZ) view.toSizedTable)
    (oneHot : ZicclsmBaseOneHotRead adm (pubZ) G (drawnZ) view.toSizedTable)
    (carries : ZicclsmBoundsCarryReads adm view.toSizedTable G K ν) :
    (Choreo.oracleVerifier (stageZ).script).rbrSoundness {_z | ∃ n, HaltingSailRun i n} Set.univ
        (stageZ).err ∧
      ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (stageZ).spec path, (stageZ).err c ≤
        (stageZ).errBound := by
  have cert := rv64iZicclsm_cert adm (pZ) view bitsOf mirror H G plan K ν base
    (zicclsmCensusTile adm) pushW r₀ order oracle tailOf agrees seam
  refine ⟨SoundAt.sound fun x d => (cert.soundAt x d).weaken (fun pre => ?_)
    (fun _ _ _ => trivial), cert.bound⟩
  obtain ⟨front₀, halts⟩ := pre
  have baseWords := zicclsmBaseWords_of_frontPre adm view bitsOf mirror H G plan K ν base
    pushW r₀ order oracle tailOf seam oneHot carries halts front₀
  have decoded := writes d (zicclsmBaseDigitsOneHot_of_frontPre adm view bitsOf mirror H G plan
    K ν base pushW r₀ order oracle tailOf seam oneHot halts front₀) baseWords
  obtain ⟨⟨residual, values, side⟩, chainSide⟩ := front₀
  obtain ⟨chunks, links⟩ := zicclsmChainSide_parts adm view.toSizedTable bitsOf chainSide
  have value := (Zicclsm.straddleValuesHold_iff (adm := adm) (view := view.toSizedTable)
    (bitsOf := bitsOf) (d := d)).mp values
  exact zicclsmPre_haltingSailRun_of_matches m
    (zicclsmDecodedPre_of_frontClaims (ramWords_le_of_fits m.ramFits)
      (ZicclsmFrontParams.protectionParams_ofAdmitted adm bitsOf hooksZ) decoded
      ⟨residual, value, side, chunks, links⟩ baseWords halts) value

end BinaryJoltQed.Piop.Stages
