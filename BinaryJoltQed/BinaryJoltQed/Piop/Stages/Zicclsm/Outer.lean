import BinaryJoltQed.Piop.Stages.Spartan.Lane
import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted

/-!
# `spartan.outer` for `RV64I_Zicclsm`

Stage 1 of the mask-2 verifier is the constraint sum-check of `Spartan/Lane.lean` over the mask-2
routed witness `zicclsmLaneWitness`. In this stage

1. the verifier draws `τ ∈ F^{6+t}`;
2. the prover and verifier run `6 + t` sum-check rounds of degree three from the claim `0`, which
   says that `∑_y eq(τ, y) (A(y) B′(y) + C″(y))` vanishes;
3. the prover sends `az`, `bz`, `cz`, and the verifier checks `v' = eq(τ, r) (az bz + cz)` at the
   final point `r = (ρ₁, r₁)`.

The input claim is that the lane residual `A B′ + C″` of the mask-2 routed witness vanishes at
every row and cycle; the output claims are that `az`, `bz`, `cz` are the lane factors `A`, `B′`,
`C″` at `(ρ₁, r₁)`. The error is the RV64I error `(4t + 25) / |F|`.

Mask 2 changes only the witness. Its lane routes are the configured tensor with the presence bit
of the load family, so a store-only proof routes as a proof with no family; its sources add the
record counts to the Variant router and the record increments to the RAM history.

## Main definitions

* `zicclsmOuterWitness`: the mask-2 routed witness of the committed data.
* `spartanOuterZicclsmStage`: the stage.

## Main statements

* `spartanOuterZicclsmStage_pre`, `spartanOuterZicclsmStage_post`,
  `spartanOuterZicclsmStage_errBound`: the claims and the error `(4t + 25) / |F|`.
* `spartanOuterZicclsmStage_pre_of_zicclsmPre`: the Zicclsm input claims give the stage's.
* `spartanOuterZicclsmStage_of_any_eq_false`: with no straddle family the stage is the outer
  stage over the configured witness with no records and the routes of an absent load family.
* `spartanOuterZicclsmStage_errBound_eq`: its error is that of the RV64I stage of the same `t`.

`Zicclsm/OuterCert.lean` certifies the stage (`spartanOuterZicclsmStage_cert`).

## Implementation notes

The stage has no further member beside the constraint sum-check: mask 2 has no integer front,
which exists only under M or Xbigint, and no product family, whose add-ons are Xgf128 and Zbc,
while mask 2 admits the straddle families alone.

## References

* `crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` (lines 126-136): the
  stage.
* `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:126-152`: the integer front
  runs only under Xbigint or M.
* `crates/binary-jolt-verifier/src/stages/hosted/gf.rs::rounds` (lines 23-30): the product
  families are `GfMultiply` and `CarrylessMultiply`.
* `crates/binary-jolt-arith/src/family/catalogue.rs:126,145,166,171`: their add-ons are Xgf128
  and Zbc; the straddle families are those of Zicclsm.
* `crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane` (lines 461-474) and
  `crates/binary-jolt-verifier/src/preprocessing.rs::route_tensors` (lines 371-378): the route
  tensor depends on the occupancy only through `straddle_load`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable (adm : ZicclsmAdmitted) {O : OracleBundle} (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The mask-2 routed witness** of the committed data `d`: `zicclsmLaneWitness` on the bit
table `bitsOf d` with the reading of the straddle rows `adm.straddleRowsOf view d` decoded from
the committed cells. -/
def zicclsmOuterWitness (d : O.Data) : Fin 448 → Fin (2 ^ adm.layout.logT) → F128 :=
  zicclsmLaneWitness adm (bitsOf d) (adm.readingOf (adm.straddleRowsOf view d))

/-- **`spartan.outer` for `RV64I_Zicclsm`**: the outer stage over the mask-2 routed witness, from
the claim that its lane residual vanishes to the claims that `az`, `bz`, `cz` are its lane
factors `A`, `B′`, `C″` at `(ρ₁, r₁)`.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` (lines 126-136) -/
def spartanOuterZicclsmStage : Stage O SpartanOuterInput (LaneOuterOutput adm.layout.logT) :=
  laneOuterStage adm.layout.logT (zicclsmOuterWitness adm view bitsOf)

/-- **The input claim**: the lane residual of the mask-2 routed witness vanishes at every row and
cycle, the first native claim of `ZicclsmNativePre`. -/
theorem spartanOuterZicclsmStage_pre (x : SpartanOuterInput) (d : O.Data) :
    (spartanOuterZicclsmStage adm view bitsOf).Pre x d ↔
      ∀ i j, Tables.laneResidual Encoding.theta (zicclsmOuterWitness adm view bitsOf d) i j = 0 :=
  Iff.rfl

/-- **The output claims**: `az`, `bz`, `cz` are `A`, `B′`, `C″` of the mask-2 routed witness at
`(ρ₁, r₁)`. -/
theorem spartanOuterZicclsmStage_post (y : LaneOuterOutput adm.layout.logT) (d : O.Data) :
    (spartanOuterZicclsmStage adm view bitsOf).Post y d ↔
      y.values = laneTrueValues (zicclsmOuterWitness adm view bitsOf d) y.ρ₁ y.r₁ :=
  Iff.rfl

/-- **The error of `spartan.outer` for `RV64I_Zicclsm`** is `(4t + 25) / |F|`, with
`t = log T`. -/
theorem spartanOuterZicclsmStage_errBound :
    (spartanOuterZicclsmStage adm view bitsOf).errBound =
      (4 * adm.layout.logT + 25 : ℝ≥0∞) / Fintype.card F128 :=
  laneOuterStage_errBound _ _

/-- **The Zicclsm input claims give the stage's input claim.** -/
theorem spartanOuterZicclsmStage_pre_of_zicclsmPre {d : O.Data}
    (h : ZicclsmPre adm view bitsOf d) (x : SpartanOuterInput) :
    (spartanOuterZicclsmStage adm view bitsOf).Pre x d :=
  h.1.1

/-! ## With no straddle family -/

/-- With no straddle family the mask-2 routed witness is the configured witness with no records,
under the routes of an absent load family. -/
theorem zicclsmOuterWitness_of_any_eq_false (h : adm.occupancy.any = false) (d : O.Data) :
    zicclsmOuterWitness adm view bitsOf d =
      Constraints.Run.routedWitness adm.widths (bitsField (bitsOf d)) [] adm.pub
        (Constraints.Run.laneRoute zicclsmConfiguration adm.widths adm.lowestAddress.toBitVec
          false) := by
  rw [zicclsmOuterWitness, adm.readingOf_of_any_eq_false h, zicclsmLaneWitness_zero,
    zicclsmRoutes_of_any_eq_false adm h]

/-- **With no straddle family the stage is the outer stage over the configured witness**: the
RV64I construction of `spartan.outer` read with the mask-2 routes of an absent load family and no
records. Its claims are those of `laneOuterStage_pre` and `laneOuterStage_post` at that witness,
and its error is `(4t + 25) / |F|`. The RV64I stage is the same construction at the RV64I
witness (`spartanOuterStage_pre_iff_lane`, `spartanOuterStage_post_iff_lane`). -/
theorem spartanOuterZicclsmStage_of_any_eq_false (h : adm.occupancy.any = false) :
    spartanOuterZicclsmStage adm view bitsOf =
      laneOuterStage adm.layout.logT fun d =>
        Constraints.Run.routedWitness adm.widths (bitsField (bitsOf d)) [] adm.pub
          (Constraints.Run.laneRoute zicclsmConfiguration adm.widths adm.lowestAddress.toBitVec
            false) :=
  congrArg (laneOuterStage adm.layout.logT)
    (funext (zicclsmOuterWitness_of_any_eq_false adm view bitsOf h))

/-- **The error is the RV64I error**: for an RV64I instance with the same trace exponent, the two
stages of `spartan.outer` have the same error `(4t + 25) / |F|`, for every occupancy. -/
theorem spartanOuterZicclsmStage_errBound_eq {admitted : Admitted}
    (rv64iBitsOf : O.Data → BitTable admitted) (hT : admitted.logT = adm.layout.logT) :
    (spartanOuterZicclsmStage adm view bitsOf).errBound =
      (spartanOuterStage admitted rv64iBitsOf).errBound := by
  rw [spartanOuterZicclsmStage_errBound, spartanOuterStage_errBound, hT]

end BinaryJoltQed.Piop.Stages
