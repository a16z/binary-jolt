import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bytecode
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace
import BinaryJoltQed.Piop.Router.Cycles.Proofs.OpeningValues

/-!
# Bytecode selectors on the honest trace

A live plan opens the advice selector in the cycle router. The port families share a single
straddle code opening.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Verifier.Transcript Memory Integer.Bridge Reduce.Ports

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {sheets : Witness shape}
  {bundle : OracleBundle} {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {view : Reduce.Cycles.TableView admitted bundle}

/-- A present bytecode consumer receives the router's reported field element. -/
private theorem added_value (present : Bool) (value : F128) :
    (addedClaim present value).value = if present then value else 0 := by
  cases present <;> rfl

/-- The shared kind code is the multilinear extension of the bytecode straddle tags. -/
private theorem straddle_code (native : Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (input : Router.Cycles.Input admitted) (data : bundle.Data)
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry))
    (point : Fin admitted.logT → F128) (occupied : (occupiedFamilies geometry).isEmpty = false) :
    ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
      linked point data).shared.code =
      EvalContext.mleAt point (Tables.fetch admitted.widths (fieldTable (trace data))
        (Bytecode.straddleRowTable native)) := by
  have present : (geometry.occupied .load || geometry.occupied .store) = true := by
    cases load : geometry.occupied .load <;> cases store : geometry.occupied .store
    · simp [occupiedFamilies, load, store] at occupied
    all_goals rfl
  rw [StraddleOpening.shared, dite_eq_left present]
  exact Router.Cycles.eval_table_eq_mleAt
    (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.straddleRowTable native)) point

/-- Both advice schedules and every straddle occupancy give the required bytecode openings. -/
theorem bytecode_selectors (native : Bytecode.NativeConfiguration admitted)
    (trace : bundle.Data → BitTable admitted) (records : bundle.Data → List Rv64i.StraddleRecord)
    (placement : PortPlacement geometry view) (claims : MemoryClaims native placement)
    (data : bundle.Data) (input : Router.Cycles.Input admitted) (point : Fin admitted.logT → F128)
    (linked : Router.Cycles.LinkedStatement Unit (linkPhase geometry)) (advice : Bool)
    (occupancy : Bytecode.Occupancy)
    (reported : claims.router = routerClaims geometry input point
      (routerValues (bundle := bundle) native trace records input (geometry.occupied .load)
        advice (geometry.occupied .store) point data) linked
      ((links (bundle := bundle) geometry native trace placement.tables input).openingAt
        linked point data))
    (present : occupancy.advice = advice)
    (occupied : occupancy.straddle = !(occupiedFamilies geometry).isEmpty)
    (chunks : ChunksOneHot admitted.widths (fieldTable (trace data)))
    (absent : advice = false → ∀ j, Tables.fetch admitted.widths (fieldTable (trace data))
      (Bytecode.adviceRowTable native) j = 0) :
    Bytecode.BytecodeMirrorsVanish admitted (trace data) claims.router.cycle ∧
    (native.configuration.adv = true →
      (claims.bytecode occupancy).adviceClaim.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.adviceRowTable native))) ∧
    (occupancy.straddle = true →
      (claims.bytecode occupancy).straddleValue.value = EvalContext.mleAt claims.router.cycle
        (Tables.fetch admitted.widths (fieldTable (trace data)) (Bytecode.straddleRowTable native))) := by
  refine ⟨?_, ?_, ?_⟩
  · intro chunk _
    rw [Bytecode.mirrorResidualAtCycle, (chunksOneHot_iff_mirrorResidual _ _).mp chunks chunk,
      map_zero]
  · intro enabled
    simp only [MemoryClaims.bytecode, added_value, Bytecode.advicePresent, enabled, present,
      Bool.and_true, reported, routerClaims]
    cases advice with
    | false =>
      have zero := absent rfl
      simp [EvalContext.mleAt, zero]
    | true => rfl
  · intro active
    have nonempty : (occupiedFamilies geometry).isEmpty = false := by
      simpa only [occupied, Bool.not_eq_true'] using active
    simp only [MemoryClaims.bytecode, added_value, active, reported, routerClaims, nonempty,
      Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some]
    exact straddle_code native trace placement input data linked point nonempty

end BinaryJoltQed.Piop.Composition
