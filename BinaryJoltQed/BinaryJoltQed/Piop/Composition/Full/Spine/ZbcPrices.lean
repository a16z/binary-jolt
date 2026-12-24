import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.ProductExchanges
import BinaryJoltQed.Piop.Composition.Full.Interface.Proof
import BinaryJoltQed.Piop.Composition.Full.Spine.CarrylessSlots

/-!
# The ledger prices of the carry-less product

The `prices` field of the carry-less product's proof (`CarrylessParts.proof`) asks that the
ledger prices the product's exchanges exactly, and that an exchange that does not run has no
rows (`AddonPricesMatch`). This file decides that field from the rows that the slots take as
parameters: `gatherEvents` before `router.slots` and `recordEvents` before `memory.bytecode`.

Rust registers the carry-less product in one phase `BinaryGather` that draws the record point
$\sigma$ and the five gather coefficients $\lambda$
(`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58`), and prepares it in one phase
`BinaryRecords` (`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:140`). It does both
only for a product endpoint in the proof, so only where the carry-less family has records
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:204`). The ledger rows of these
phases are `productRegistrationRows` and `productPreparationRows` for the product `cl`.

Exact pricing reads only the number of ledger nodes. The slots draw $\sigma$ and $\lambda$ as two
challenges (`gatherSpec`). The gather phase has two nodes when the carry-less gather closes the
slot inputs (`Ledger.Epoch1.ReplayShape.finalProduct`) and one node otherwise. $\lambda$ always
takes a node, and $\sigma$ takes one when it has a coordinate. So the rows price the registration
exactly when two facts agree: the gather closes the slot inputs, and $\sigma$ has a coordinate.
Two cases with Zbc on fail the field:

* The carry-less family has no records. The slots still hold the rows of the reads exchange
  after `router.cycles`, but that exchange does not run (`not_pricesMatch_of_unoccupied`).
* The carry-less gather does not close the slot inputs, because an occupied crossing family
  follows it, and $\sigma$ has a coordinate. The slots draw two challenges and the ledger has
  one node (`pricesMatch_iff_of_rows`). The converse case fails too: a closing gather whose
  $\sigma$ has no coordinate has two nodes for one priced draw.

## Main definitions

* `CarrylessParts.LedgerRowsAt`: the slots' rows are the carry-less product's ledger rows.

## Main results

* `CarrylessParts.pricesMatch_of_off`: where Zbc is off, the field holds.
* `CarrylessParts.not_pricesMatch_of_unoccupied`: with Zbc on and no carry-less record, it fails.
* `CarrylessParts.pricesMatch_iff_of_rows`: with the ledger rows, it holds exactly when the gather
  closes the slot inputs if and only if $\sigma$ has a coordinate.
* `CarrylessParts.prices_of_rows`: the `prices` field of `CarrylessParts.proof`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full.Spine

open Interactive Interaction PFunctor
open Spec.Full.Epoch1 (Shape)
open Schedule (Addon familyOccupied)
open Verifier.Transcript (F128)
open Ledger.Epoch1 (Product ProductShape)

/-! ### The rows of the two phases -/

/-- The registration draws $\sigma$, then $\lambda$: a run of two challenges. -/
theorem gatherSpec_eq (logRecords : ℕ) :
    gatherSpec logRecords = challengesThen [logRecords, 5] OracleProtocolSpec.done :=
  rfl

/-- The record preparation draws one vector. -/
theorem recordSpec_eq (drawCount : ℕ) :
    recordSpec drawCount = challengesThen [drawCount] OracleProtocolSpec.done :=
  rfl

/-- **The carry-less gather phase has two nodes when it closes the slot inputs, one otherwise.**
The closing gather draws the slot multipliers as a second part.
`crates/binary-jolt-verifier/src/grinding/phase.rs:123` (`PhaseGroups::binary_gather`) -/
theorem length_ledgerNodes_registration (dims : ProductShape) (final : Option Product) :
    (ledgerNodes (productRegistrationRows [(.cl, dims)] final)).length =
      if final = some .cl then 2 else 1 := by
  have nodes := length_ledgerNodes_liftDraw (.binaryGather .cl) (guard := .phase 2) rfl _
    (coordinates_productGatherParts dims.recordBits (final = some .cl))
  simp only [productRegistrationRows, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [nodes]
  by_cases closing : final = some .cl <;>
    simp [productGatherParts, Ledger.Epoch1.gatherParts, closing]

/-- **The carry-less record phase has one node.** -/
theorem length_ledgerNodes_preparation (dims : ProductShape) :
    (ledgerNodes (productPreparationRows [(.cl, dims)])).length = 1 := by
  have nodes := length_ledgerNodes_liftDraw (.binaryRecords .cl) (guard := .phase 1) rfl
    [dims.storedRecordGroups .cl] fun part mem => by
      rw [List.mem_singleton.1 mem]
      exact coordinates_storedRecordGroups_ne_zero .cl dims
  simp only [productPreparationRows, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  rw [nodes, List.length_singleton]

/-- Rows that exactly price one protocol have as many nodes as any other such rows: both counts
are the number of draws on one path. -/
theorem ExactlyPricedBy.length_eq {e₁ e₂ : List Ledger.Full.Event} {p : OracleProtocolSpec}
    (h₁ : ExactlyPricedBy e₁ p) (h₂ : ExactlyPricedBy e₂ p) (path : FreeM.Path p) :
    (ledgerNodes e₁).length = (ledgerNodes e₂).length :=
  (h₁.exact path).symm.trans (h₂.exact path)

/-- **Rows with as many nodes as the registration's challenges price it.** $\lambda$ always takes
one node, and $\sigma$ takes one exactly when it has a coordinate. -/
theorem gather_exactlyPricedBy {logRecords : ℕ} {e : List Ledger.Full.Event}
    (count : (ledgerNodes e).length = if logRecords = 0 then 1 else 2) :
    ExactlyPricedBy e (gatherSpec logRecords) := by
  rw [gatherSpec_eq]
  by_cases zero : logRecords = 0
  · rw [ite_eq_left zero] at count
    have rest := exactlyPricedBy_challengesThen [5] (by simp) (e₁ := e) (by rw [count]; rfl)
      exactlyPricedBy_done
    rw [List.append_nil] at rest
    have width : (ledgerNodes ([] : List Ledger.Full.Event)).length =
        drawWidth oracleRoles (OraclePos.challenge (Fin logRecords → F128)) := by
      rw [drawWidth_challenge, ite_eq_left ((subsingleton_vector_iff F128 _).2 zero)]
      rfl
    exact ExactlyPricedBy.challenge width rest
  · rw [ite_eq_right zero] at count
    have run := exactlyPricedBy_challengesThen [logRecords, 5] (by simp [zero]) (e₁ := e)
      (by rw [count]; rfl) exactlyPricedBy_done
    rwa [List.append_nil] at run

/-- **The carry-less gather rows price the registration exactly when two facts agree**: the
gather closes the slot inputs, and $\sigma$ has a coordinate. -/
theorem registration_exactlyPricedBy_iff (logRecords : ℕ) (dims : ProductShape)
    (final : Option Product) :
    ExactlyPricedBy (productRegistrationRows [(.cl, dims)] final) (gatherSpec logRecords) ↔
      (final = some .cl ↔ logRecords ≠ 0) := by
  constructor
  · intro h
    let model : Option Product := if logRecords = 0 then none else some .cl
    have modelPriced : ExactlyPricedBy (productRegistrationRows [(.cl, dims)] model)
        (gatherSpec logRecords) := by
      refine gather_exactlyPricedBy ?_
      rw [length_ledgerNodes_registration]
      by_cases zero : logRecords = 0 <;> simp [model, zero]
    have path : FreeM.Path (challengesThen [logRecords, 5] OracleProtocolSpec.done) :=
      ⟨(), (), ⟨⟩⟩
    have same := ExactlyPricedBy.length_eq h modelPriced path
    rw [length_ledgerNodes_registration, length_ledgerNodes_registration] at same
    by_cases zero : logRecords = 0 <;> by_cases closing : final = some .cl <;>
      simp_all [model]
  · intro iff
    refine gather_exactlyPricedBy ?_
    rw [length_ledgerNodes_registration]
    by_cases zero : logRecords = 0 <;> simp_all

/-! ### Where the carry-less exchanges run -/

/-- The carry-less product has no exchange in a host stage. -/
theorem zbc_hostedAt (p : ExchangePosition) : Addon.zbc.hostedAt p = false := by
  cases p <;> rfl

/-- **The carry-less exchange after `spartan.outer` runs where Zbc is on and the carry-less
family has records.** Before `spartan.outer` it has no exchange.
`crates/binary-jolt-verifier/src/stages/hosted/gf.rs:18` (`rounds`) -/
theorem zbc_runsAt {s : Shape} {p : ExchangePosition} (hp : p ≠ .beforeOuter) :
    Addon.zbc.runsAt s.derivedFacts s p =
      (Addon.zbc.enabled s.configuration && familyOccupied s .carrylessMultiply) := by
  cases p
  · exact absurd rfl hp
  all_goals
    simp only [Schedule.Addon.runsAt, Schedule.Addon.callStage?, Schedule.Addon.stagesAt,
      Schedule.Addon.partCondition, List.find?_cons, List.find?_nil, Schedule.Condition.holds]
    cases familyOccupied s .carrylessMultiply <;> rfl

namespace CarrylessParts

variable {H : Host} (C : CarrylessParts H.toHostObjects)
  (replay : ∀ s, Addon.zbc.enabled s.configuration = true → ∀ i d, H.CoreIdentities s i d →
    (C.view s).Relation (C.digits s) d →
      AddonStepValid H.sup .zbc (H.semantic s i d) (H.decodeRun s i d))

/-- Where Zbc is on, the rows of the slots are the rows of `contents`. -/
theorem slots_events_of_on {s : Shape} (on : Addon.zbc.enabled s.configuration = true)
    (p : ExchangePosition) : (C.slots replay).contents.events s p = C.contents.events s p := by
  simp only [slots, gatedContents, on, ↓reduceIte]

/-- Where Zbc is on, the protocols of the slots are the protocols of `contents`. -/
theorem slots_spec_of_on {s : Shape} (on : Addon.zbc.enabled s.configuration = true)
    (p : ExchangePosition) : (C.slots replay).contents.spec s p = C.contents.spec s p := by
  simp only [slots, gatedContents]
  rw [on]
  rfl

/-- **Where Zbc is off, the ledger prices the carry-less slots.** They have no row and every
exchange is empty. -/
theorem pricesMatch_of_off {s : Shape} (off : Addon.zbc.enabled s.configuration = false) :
    AddonPricesMatch H .zbc (C.slots replay).contents s := by
  have empty := (C.slots replay).disabled_empty s off
  intro p
  refine ⟨⟨fun _ => ?_, fun hosted => absurd hosted (by rw [zbc_hostedAt]; decide)⟩,
    fun _ _ => empty.events p⟩
  rw [empty.events p, empty.spec p]
  exact exactlyPricedBy_done

/-- **With Zbc on and no carry-less record, the ledger cannot price the carry-less slots.** The
reads exchange after `router.cycles` keeps its rows, the absorb of the count and the advice
check, but it does not run. Rust reads the product's cycles only for a registered product
(`crates/binary-jolt-verifier/src/verifier/lanes.rs:474`). -/
theorem not_pricesMatch_of_unoccupied {s : Shape} (on : Addon.zbc.enabled s.configuration = true)
    (empty : familyOccupied s .carrylessMultiply = false) :
    ¬ AddonPricesMatch H .zbc (C.slots replay).contents s := by
  intro h
  have idle : Addon.zbc.runsAt s.derivedFacts s .afterCycles = false := by
    rw [zbc_runsAt (by decide), on, empty]
    rfl
  have nil := (h .afterCycles).2 (zbc_hostedAt _) idle
  rw [slots_events_of_on C replay on] at nil
  simp [contents, productReadsEvents, Ledger.Full.lift] at nil

/-- **The slots' rows are the carry-less product's ledger rows** at the shape `s`. The carry-less
family has records, with the ledger dimensions `dims`. Before `router.slots` the rows are its
gather phase, which closes the slot inputs when the shape's ledger says so. Before
`memory.bytecode` they are its record phase.

This is unproved: `gatherEvents` and `recordEvents` are parameters of `CarrylessParts`, and no
module builds them from the shape's ledger yet.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:58` (`RegisteredProduct::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:140` (`RegisteredProduct::prepare`) -/
def LedgerRowsAt (s : Shape) : Prop :=
  ∃ dims, s.product .carrylessMultiply = some dims ∧
    C.gatherEvents s = productRegistrationRows [(.cl, dims)] s.ledgerBase.finalProduct ∧
    C.recordEvents s = productPreparationRows [(.cl, dims)]

/-- The carry-less family has records where the shape has its ledger dimensions. -/
theorem occupied_of_product {s : Shape} {dims : ProductShape}
    (h : s.product .carrylessMultiply = some dims) :
    familyOccupied s .carrylessMultiply = true := by
  unfold Spec.Full.Epoch1.Shape.product at h
  split at h
  · assumption
  · cases h

/-- The record vector has a coordinate: the count coefficient $\beta$. -/
theorem recordDrawCount_ne_zero (s : Shape) :
    (C.view s).recordDrawCount (C.digits s) false ≠ 0 := by
  simp only [Binary.BinaryView.recordDrawCount]
  omega

/-- **With Zbc on and the ledger rows, the ledger prices the carry-less slots exactly when two
facts agree**: the gather closes the slot inputs, and $\sigma$ has a coordinate.

Only the registration can fail. The reads exchange and the record phase are priced by their
rows (`productReads_exactlyPricedBy`), and each exchange runs, since the family has records.
The condition fails at a shape whose carry-less records need a record bit and that has an
occupied crossing family: the gather phase then has one node for two draws.
`crates/binary-jolt-verifier/src/grinding/phase.rs:123` (`PhaseGroups::binary_gather`) -/
theorem pricesMatch_iff_of_rows {s : Shape} (on : Addon.zbc.enabled s.configuration = true)
    (rows : C.LedgerRowsAt s) :
    AddonPricesMatch H .zbc (C.slots replay).contents s ↔
      (s.ledgerBase.finalProduct = some .cl ↔ (C.view s).logRecords ≠ 0) := by
  obtain ⟨dims, product, gather, records⟩ := rows
  constructor
  · intro h
    have priced := (h .beforeSlots).1.exact (zbc_hostedAt _)
    rw [slots_events_of_on C replay on, slots_spec_of_on C replay on] at priced
    change ExactlyPricedBy (C.gatherEvents s) (gatherSpec (C.view s).logRecords) at priced
    rw [gather] at priced
    exact (registration_exactlyPricedBy_iff _ dims _).1 priced
  · intro closes p
    have runs : p ≠ .beforeOuter → Addon.zbc.runsAt s.derivedFacts s p = true := fun hp => by
      rw [zbc_runsAt hp, on, occupied_of_product product]
      rfl
    refine ⟨⟨fun _ => ?_, fun hosted => absurd hosted (by rw [zbc_hostedAt]; decide)⟩,
      fun _ idle => ?_⟩
    · rw [slots_events_of_on C replay on, slots_spec_of_on C replay on]
      cases p
      · exact exactlyPricedBy_done
      · change ExactlyPricedBy (C.gatherEvents s) (gatherSpec (C.view s).logRecords)
        rw [gather]
        exact (registration_exactlyPricedBy_iff _ dims _).2 closes
      · exact productReads_exactlyPricedBy .cl (C.reads s)
      · change ExactlyPricedBy (C.recordEvents s)
          (recordSpec ((C.view s).recordDrawCount (C.digits s) false))
        rw [records, recordSpec_eq]
        have run := exactlyPricedBy_challengesThen
          [(C.view s).recordDrawCount (C.digits s) false]
          (fun n mem => List.mem_singleton.1 mem ▸ C.recordDrawCount_ne_zero s)
          (e₁ := productPreparationRows [(.cl, dims)])
          (by rw [length_ledgerNodes_preparation]; rfl) exactlyPricedBy_done
        rwa [List.append_nil] at run
    · cases p
      · rw [slots_events_of_on C replay on]
        rfl
      all_goals exact absurd (runs (by decide)) (by rw [idle]; decide)

/-- **The `prices` field of the carry-less product's proof** (`CarrylessParts.proof`), from the
ledger rows. At each supported shape where Zbc is on, the slots' rows are the product's ledger
rows (`LedgerRowsAt`), and the carry-less gather closes the slot inputs if and only if $\sigma$
has a coordinate. Where Zbc is off nothing is needed. -/
theorem prices_of_rows (support : SupportFlags)
    (rows : ∀ s, SupportedShape support s → Addon.zbc.enabled s.configuration = true →
      C.LedgerRowsAt s ∧ (s.ledgerBase.finalProduct = some .cl ↔ (C.view s).logRecords ≠ 0)) :
    ∀ s, SupportedShape support s →
      AddonPricesMatch H (C.slots replay).semantics.addon (C.slots replay).contents s := by
  intro s supported
  cases on : Addon.zbc.enabled s.configuration
  · exact C.pricesMatch_of_off replay on
  · obtain ⟨ledger, closes⟩ := rows s supported on
    exact (C.pricesMatch_iff_of_rows replay on ledger).2 closes

end CarrylessParts

end BinaryJoltQed.Piop.Composition.Full.Spine
