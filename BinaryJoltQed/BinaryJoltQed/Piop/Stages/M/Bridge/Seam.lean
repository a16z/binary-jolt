import BinaryJoltQed.Piop.Stages.M.Bridge.RegisterCert
import BinaryJoltQed.Piop.Stages.M.Bridge.SlotsCert

/-!
# M registration, then `router.slots` in prefix mode

With reserved M ranks the verifier registers the integer claims after `spartan.outer` and then
runs `router.slots` in prefix mode on the outer claims and the registered gathers
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:304-359`, `register_integer`;
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`, lines 192-223).
The prefix adds every gather under one coefficient `α`
(`crates/binary-jolt-verifier/src/stages/engine/prefix.rs:107-110`), so it checks only the sum of
the gathers, and registration outputs exactly that summed claim (`RegisterView.GatherSumHolds`).

The two stages meet at the gather polynomials: the slots stage reads the summed claim as the cube
sum of the sum of the prefix gather polynomials `G_j`, and registration states it with the
weighted claims on the virtual sources. They agree when each `G_j` sums over the word-bit cube to
its gather's weighted claim (`RegisterView.GathersSum`).

The outer claims `(ρ₁, r₁, az, bz, cz)` of `spartan.outer` pass through registration as its
arithmetic claims and enter the slots stage beside the gathers. The front's arithmetic claims do
not: the slots stage has no input claim that it passes on unchanged, so they need a stage that
keeps them beside this one.

## Main definitions

* `RegisterView.GathersSum`: each gather polynomial sums to its gather's weighted claim.
* `registerThenSlots`: registration, then the prefix `router.slots`.

## Main statements

* `RegisterView.gatherSumHolds_iff_holds`: the two forms of the summed gather claim agree.
* `registerThenSlots_cert`, `registerThenSlots_errBound`: the sequence is certified with error
  $m/q + 1/q + 36/q$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages.M

open Interactive
open Verifier.Transcript (F128)
open Integer.Bridge (virtualClaim gatherWeight CoverageOutput)
open scoped ENNReal

variable {O : OracleBundle} {logT : ℕ} (view : RegisterView O)

/-- **Each prefix gather polynomial sums to its gather's weighted claim**: for every registration
output `g`, source `j` and committed data, the cube sum over the six word bits of `gather g j d`
is the weighted claim of the gather weight of `j` on the virtual source `j`. For the bridge's
prefix gather polynomial `Integer.Bridge.prefixGatherSummand` it holds when the virtual sources
read the trace at their records' cycles and the gather weights vanish off the live records
(`Integer.Bridge.GatherClaimIdentity`).
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES` (line 37, the gather
polynomial over the word bits) -/
def RegisterView.GathersSum
    (gather : CoverageOutput view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128) : Prop :=
  ∀ g j d, Hosted.cubeSum (gather g j d) =
    virtualClaim (gatherWeight view.registration view.live g.membershipPoint g.coefficients j)
      (view.virtualSource j d)

/-- **The summed gather claim of registration is the gather claim of the prefix stage** when each
gather polynomial sums to its gather's weighted claim. -/
theorem RegisterView.gatherSumHolds_iff_holds
    (gather : CoverageOutput view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2) (sums : view.GathersSum gather)
    (g : CoverageOutput view.logRecords view.sourceCount view.endpointCount) (d : O.Data) :
    view.GatherSumHolds g d ↔ (rv64imSlotsGathers gather gather_le).Holds g d := by
  have total : Hosted.cubeSum (∑ j, gather g j d) = ∑ j, Hosted.cubeSum (gather g j d) := by
    simp only [Hosted.cubeSum, map_sum]
    exact Finset.sum_comm
  change _ = _ ↔ ∑ j, g.gatherValues j = Hosted.cubeSum (∑ j, gather g j d)
  have each : ∀ j, Hosted.cubeSum (gather g j d) = _ := fun j => sums g j d
  rw [total]
  simp only [each]

/-- **M registration, then `router.slots` in prefix mode**: registration reads the endpoint values
and the outer claims of `spartan.outer` (its arithmetic claims, true when the outer values are
the true lane values `N.trueValues`); the prefix stage reads the outer claims and the registered
gathers, whose summed claim is the cube sum of the gather polynomials `gather`. -/
def registerThenSlots (N : SlotsNative O logT)
    (gather : CoverageOutput view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2) :
    Stage O (RegisterInput view.endpointCount (SlotsPrefixInput logT Unit))
      (SlotsPrefixOutput logT (CoverageOutput view.logRecords view.sourceCount view.endpointCount)
        Unit) :=
  (registerIntegerStage view fun a d => a.values = N.trueValues d a.ρ₁ a.r₁).seq
    (prefixRouterSlotsStage N (rv64imSlotsGathers gather gather_le))
    fun z => ⟨z.arithmetic.ρ₁, z.arithmetic.r₁, z.arithmetic.values, z.coverage⟩

/-- **M registration, then `router.slots` in prefix mode, is certified** under the route algebra
of the native data (`SlotsNative.Facts`) and when each gather polynomial sums to its gather's
weighted claim (`RegisterView.GathersSum`). From true endpoints, class membership and true outer
values, every honest run accepts with true folds and the pending cycle claim; from false input
claims an accepting run ends with true output claims only through a bad challenge of one of the
two stages. -/
theorem registerThenSlots_cert (N : SlotsNative O logT) (h : N.Facts)
    (gather : CoverageOutput view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2) (sums : view.GathersSum gather) :
    (registerThenSlots view N gather gather_le).Cert :=
  Stage.Cert.seq (registerIntegerStage_cert view _) (prefixRouterSlotsStage_cert N h _)
    fun z d => by
      change view.GatherSumHolds z.coverage d ∧
          z.arithmetic.values = N.trueValues d z.arithmetic.ρ₁ z.arithmetic.r₁ ↔
        z.arithmetic.values = N.trueValues d z.arithmetic.ρ₁ z.arithmetic.r₁ ∧
          (rv64imSlotsGathers gather gather_le).Holds z.coverage d
      rw [view.gatherSumHolds_iff_holds gather gather_le sums]
      exact and_comm

/-- **The error of M registration, then `router.slots` in prefix mode**, is the sum of the two:
$m/q + 1/q$ for registration and $36/q$ for the prefix stage. -/
theorem registerThenSlots_errBound (N : SlotsNative O logT)
    (gather : CoverageOutput view.logRecords view.sourceCount view.endpointCount →
      Fin view.sourceCount → O.Data → MvPolynomial (Fin 6) F128)
    (gather_le : ∀ g j d i, (gather g j d).degreeOf i ≤ 2) :
    (registerThenSlots view N gather gather_le).errBound =
      (view.logRecords : ℝ≥0∞) / Fintype.card F128 + (Fintype.card F128 : ℝ≥0∞)⁻¹ +
        (36 : ℝ≥0∞) / Fintype.card F128 := by
  change (registerIntegerStage _ _).errBound + (prefixRouterSlotsStage _ _).errBound = _
  rw [registerIntegerStage_errBound, prefixRouterSlotsStage_errBound]

end BinaryJoltQed.Piop.Stages.M
