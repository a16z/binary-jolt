import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.Joint
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Full.MLeaves
import BinaryJoltQed.Piop.Integer.Proofs.Bigint.XbigintClaims

/-!
# The whole front at Rust's Xbigint layout of a plan

The joint front takes three premises about the Xbigint layout: it covers its region, it does not
meet the M region, and the bits outside both are public padding. Its end claim takes a fourth:
each bound piece carries the compiled weights of its class. At Rust's layout of the plan
(`planXbigintLayout`), on the places of the live Xbigint record bits (`planXbigintRegion`), the
first and the fourth hold (`planXbigintLayout_covers`, `planXbigintLayout_binds`), and the
second holds when the M leaves sit at the plan's M slots. The third holds with the plan's padding
(`planPadding`) when the base's bits are the plan's vector of fitting live records and the M
leaves cover the plan's M slots (`JointMLeaves.padded_planPadding`). The M leaves of the plan
(`planMLeaves`) sit at its M slots and cover them. This file states the front and its end claim
at those M leaves with the four premises removed. The premise that the base's bits are the
plan's vector (`SplitBase.AtPlan`) remains, since the base is abstract.

## Main definitions

* `JointMLeaves.AtPlanMSlots`: the M leaves sit at the plan's M slots.
* `planJointSources`: the joint sources at the plan's M leaves and Xbigint layout.

## Main statements

* `JointMLeaves.disjoint_planXbigintRegion`: the M region and the Xbigint region are disjoint.

* `planFullBitzFront_complete`: completeness of the whole front at the plan.
* `planFullBitzFront_round_by_round_sound`: its round-by-round soundness.
* `XbigintLayout.planClaims_of_endpoints`: true endpoints of the compiled pieces give the
  exponent claims of the plan's Xbigint front.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive

namespace JointMLeaves

variable {base : SplitBase} (m : JointMLeaves base) (capacities counts : CatalogueClass → ℕ)
  (widenMask : ℕ)

/-- **The M leaves sit at the plan's M slots**: every position that the M leaves place is, in the
joint logical vector, the place of a logical bit of a slot that the plan gives an M class.
The M leaves of a plan sit there (`planMLeaves_atPlanMSlots`). In Rust the M blocks
and the Xbigint blocks are blocks of one layout and share its logical vector.
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs:426` (`IntegerLayout::from_bigint_plan`) -/
def AtPlanMSlots : Prop :=
  ∀ index ∈ m.region, ∃ slot < 2 ^ (planLayout capacities widenMask).logSlots, ∃ op bit,
    (planLayout capacities widenMask).slotClass slot = some (.m op) ∧
      (planLayout capacities widenMask).bitPosition slot bit = some index.val

variable {m capacities widenMask} in
/-- **The M region and the plan's Xbigint region are disjoint** when the M leaves sit at the
plan's M slots: a place of a live Xbigint record bit lies in a slot of an Xbigint span, and the
plan places bits of distinct slots apart. -/
theorem disjoint_planXbigintRegion (atPlan : m.AtPlanMSlots capacities widenMask) :
    Disjoint m.region (planXbigintRegion capacities counts widenMask base.system.logBits) := by
  refine Finset.disjoint_left.2 fun index hm hx => ?_
  obtain ⟨slot, hslot, op, bit, hclass, hpos⟩ := atPlan index hm
  obtain ⟨call, -, record, -, xbit, -, hx⟩ := (Finset.mem_filter.1 hx).2
  obtain ⟨flavour, -, span, hspan, hcls, -, hhi, hp⟩ := planXbigintPosition_eq_some hx
  obtain ⟨rfl, -⟩ := (planLayout_placesBitsApart capacities widenMask).apart hslot
    (slot_lt_of_span hspan hhi) hpos hp
  have holds : span.holds (span.slotBase + (record - span.firstRank)) = true :=
    decide_eq_true ⟨Nat.le_add_right _ _, by omega⟩
  have found : (planLayout capacities widenMask).slotClass
      (span.slotBase + (record - span.firstRank)) = some span.cls := by
    simp only [planLayout, classSpans_find_eq hspan holds, Option.map_some]
  rw [hclass, hcls] at found
  cases found

end JointMLeaves

variable {base : SplitBase} {capacities counts : CatalogueClass → ℕ} {widenMask : ℕ}
  (h : base.AtPlan capacities counts widenMask) (fits : ∀ op, capacities (.m op) < 2 ^ 32)
  (present : ∃ op, capacities (.m op) ≠ 0) {logRows : ℕ}
  (view : base.bundle.Data ≃ ConfiguredBits logRows)

/-- **The joint sources of a plan**: the plan's M leaves (`planMLeaves`), and Rust's Xbigint
layout of the plan on the places of the live records' logical bits, with the plan's padding. -/
noncomputable abbrev planJointSources : SplitSources :=
  (planMLeaves h fits present view).jointSources
    (planXbigintLayout capacities counts widenMask base.system.logBits)
    (planXbigintRegion capacities counts widenMask base.system.logBits)
    (planPadding capacities widenMask base.system.logBits)

/-- **Completeness of the whole front at Rust's layout of a plan**, with Rust's prime source.
The M leaves are those of the plan (`planMLeaves`). The Xbigint classes are those that
`original_sizes` compiles for the plan's capacities `capacities`, read on the live records
`counts`, and their region is the places of the live records' logical bits. If the carried
claims and the integer equations of the joint layout hold and the schedule admits every prime of
the source, the honest run succeeds with true pending claims except with the sampler's abort
probability.

The premises are facts about the plan and the base:
* `h`: the base's bits are the plan's vector of fitting live records (`SplitBase.AtPlan`,
  unproved, since the base is abstract);
* `fits` and `present`: every M capacity fits in 32 bits and some M capacity is positive, so
  the plan's M-only layout is admitted;
* `view`: the base's committed data are the configured tables of the M-only layout's rows.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic`,
`crates/binary-jolt-verifier/src/bitz/leaves/compile/sizes.rs:16-84` (`original_sizes`) -/
theorem planFullBitzFront_complete (schedule : ExponentSchedule base.system.logBits)
    (context : FullFrontContext (planJointSources h fits present view))
    (source : PrimeSource) (hadm : schedule.AdmitsSource source) :
    (Choreo.oracleReduction
        (fullBitzFront (planJointSources h fits present view) schedule context source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw
        (fullBitzFrontProtocolSpec source base.system schedule
          (planJointSources h fits present view))⟩)
      {input | input.1 ∈ FullFrontContext.inputLanguage _ context}
      {output | output.1 ∈ FullFrontContext.outputLanguage _ schedule context}
      (primeAbortProbability source) :=
  (planMLeaves h fits present view).fullBitzFront_complete _
    (JointMLeaves.disjoint_planXbigintRegion counts
      (planMLeaves_atPlanMSlots h fits present view))
    (planXbigintLayout_covers capacities counts widenMask base.system.logBits)
    ((planMLeaves h fits present view).padded_planPadding h
      (planMLeaves_coversPlanMSlots h fits present view))
    schedule context source hadm

/-- **Round-by-round soundness of the whole front at Rust's layout of a plan**, with Rust's
prime source and the errors of `fullBitzFrontRoundError` at the joint sources. If a carried
claim or an integer equation of the joint layout fails, acceptance with true pending claims on
the M and Xbigint classes requires a bad challenge. A fixed prime must satisfy $2^D \le q$.

The premises are those of `planFullBitzFront_complete`: `h`, a fact about the base, and `fits`,
`present` and `view`, which define the M leaves of the plan.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
theorem planFullBitzFront_round_by_round_sound (schedule : ExponentSchedule base.system.logBits)
    (context : FullFrontContext (planJointSources h fits present view))
    (source : PrimeSource)
    (hlarge : ∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ base.system.logBound ≤ prime) :
    (Choreo.oracleVerifier
        (fullBitzFront (planJointSources h fits present view) schedule context source)).rbrSoundness
      (FullFrontContext.inputLanguage _ context)
      (FullFrontContext.outputLanguage _ schedule context)
      (fullBitzFrontRoundError source base.system schedule
        (planJointSources h fits present view)) :=
  (planMLeaves h fits present view).fullBitzFront_round_by_round_sound _
    (JointMLeaves.disjoint_planXbigintRegion counts
      (planMLeaves_atPlanMSlots h fits present view))
    (planXbigintLayout_covers capacities counts widenMask base.system.logBits)
    ((planMLeaves h fits present view).padded_planPadding h
      (planMLeaves_coversPlanMSlots h fits present view))
    schedule context source hlarge


namespace XbigintLayout

variable {base : SplitBase} (capacities counts : CatalogueClass → ℕ) (widenMask : ℕ)
  {region : Finset base.Index} {pad : base.Index → Bool}

/-- **True endpoints of the compiled pieces give the exponent claims of the plan's Xbigint
front.** At Rust's layout of the plan, bind the value of class `i` to the piece that the
compiler builds for it (`XbigintLayout.compiledPiece`, with the RAM chunks' word offsets). Let
the records' logical bits `bits` have the layout's live counts and sit at their places. If every
piece's endpoint holds on `bits` and every auxiliary claim holds on the committed payload, the
claims are in `exponentClaimsLanguage`. This is `claims_of_endpoints` with its `bound` premise
discharged by `planXbigintLayout_binds`.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs:645-690` (`bigint_original`),
`crates/binary-jolt-verifier/src/bitz/leaves.rs:250-334` (`normalize_endpoints`) -/
theorem planClaims_of_endpoints {schedule : ExponentSchedule base.system.logBits}
    {claims : ExponentClaims ((planXbigintLayout capacities counts widenMask
      base.system.logBits).toSplitSources region pad) schedule}
    {output : (exponentOracles ((planXbigintLayout capacities counts widenMask
      base.system.logBits).toSplitSources region pad) schedule).Data}
    (bits : XbigintClassBits)
    (hcount : bits.count = (planXbigintLayout capacities counts widenMask
      base.system.logBits).count)
    (placed : ∀ ordinal record bit index,
      planXbigintPosition capacities widenMask base.system.logBits ordinal record bit =
        some index →
      base.bitsOf (configuredData ((planXbigintLayout capacities counts widenMask
        base.system.logBits).toSplitSources region pad) schedule schedule.hasAuxiliary output)
        index = bits.bit ordinal record bit)
    (endpoints : ∀ i endpoint,
      ((planXbigintLayout capacities counts widenMask base.system.logBits).compiledPiece
        claims.weight (planChunkOffsets widenMask) (claims.original i)
        ((planXbigintLayout capacities counts widenMask base.system.logBits).classes.get i)
        ).endpoint? = some endpoint → endpoint.Holds bits)
    (deferred : ∀ level, (claims.auxiliary level).Holds
      (auxiliaryData ((planXbigintLayout capacities counts widenMask
        base.system.logBits).toSplitSources region pad) schedule schedule.hasAuxiliary output)) :
    (claims, output) ∈ exponentClaimsLanguage ((planXbigintLayout capacities counts widenMask
      base.system.logBits).toSplitSources region pad) schedule :=
  XbigintLayout.claims_of_endpoints _ bits hcount placed _
    (fun i => planXbigintLayout_binds capacities counts widenMask base.system.logBits
      claims.weight _ (claims.original i)) endpoints deferred

end XbigintLayout

end BinaryJoltQed.Piop.Integer
