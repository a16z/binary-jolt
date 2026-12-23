import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.Readers
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Link.PlannedLists

/-!
# The reader laws of a linked family whose plan comes from one read plan

`Link/Readers.lean` proves the reader laws of a linked Keccak partition and a linked Xbigint
class from the plan's laws. This file builds the plan from one read plan (`PortedPlan.ofReadPlan`)
and the `LinkAddr` member from the same read plan (`LinkAddressReads.withReadPlan`). Then most of
those laws hold by the lemmas of `Link/ReadPlan.lean` and `Link/PlannedLists.lean`.

What stays a premise: aliased keys share their linear part, the family is not a straddle family,
and each flag selector of the link names a sent flag. The plan lists the members' reads given
three facts: the family writes, each port with digits has padding blocks, and every base digit
has positive width. An Xbigint class also needs the batch's class-link flag; it always writes.

## Main statements

* `keccakRoutes_words`, `bigintRoutes_words`: a routed port has words.
* `bigint_lowersWrites`: an Xbigint class writes.
* `LinkedKeccak.onReadPlan_readerLaws`, `LinkedBigint.onReadPlan_readerLaws`: the reader laws.
* `LinkedKeccak.onReadPlan_familyTermsAgree`, `LinkedBigint.onReadPlan_familyTermsAgree`: their
  claims agree in the batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (PortId KeccakPortRecord BigintPortRecord keccakFlavour)
open Memory.Read.Epoch1 (Endpoint)
open General

/-- **A written port of a Keccak flavour has words.** It holds for each flavour's port list, by
computation.

`crates/binary-jolt-isa/src/ports.rs:42` (`PortCall::ports`) -/
theorem keccakPorts_words : ∀ (sponge : Bool) (f : Fin 2) (π : Fin (keccakPortCount sponge)),
    ((((keccakFlavour sponge f).ports[(π : ℕ)]?).map fun port => port.direction.writes).getD
      false) = true →
    0 < (((keccakFlavour sponge f).ports[(π : ℕ)]?).map fun port => port.words).getD 0 := by
  decide

/-- **A routed Keccak port has words.** A port with an output view is a port of an active
flavour, and every port of a Keccak flavour has words.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
theorem keccakRoutes_words (sponge : Bool) (called : Fin 2 → Bool) (f : Fin 2)
    (π : Fin (keccakPortCount sponge)) (h : keccakRoutes sponge called f π = true) :
    0 < keccakWords sponge called f π := by
  unfold keccakRoutes at h
  unfold keccakWords
  cases hc : called f
  · simp [hc] at h
  · simp only [hc, Bool.true_and, ite_true] at h ⊢
    exact keccakPorts_words sponge f π h

/-- **A routed Xbigint port has words.** Every port of an Xbigint call holds one 256-bit integer.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:77` (`PortLowering::new`) -/
theorem bigintRoutes_words (flavour : Fin 10) (f : Fin 1) (π : Fin (bigintPortCount flavour))
    (_h : bigintRoutes flavour f π = true) : 0 < bigintWords flavour f π := by
  revert f π
  revert flavour
  decide

/-- **An Xbigint class writes**: its result port has an output view and words.

`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:269` (`writes`) -/
theorem bigint_lowersWrites (flavour : Fin 10) :
    lowersWrites (bigintWords flavour) (bigintRoutes flavour) = true := by
  revert flavour
  decide

variable {O : OracleBundle} {S : Type}

/-! ### A linked Keccak partition -/

section Keccak

variable {sponge : Bool} (called : Fin 2 → Bool) (capacity : ℕ)
  (records : O.Data → List KeccakPortRecord) (bitPoint : Fin 6 → F128)
  (endpoints : S → List Endpoint) (layouts : PortedLayouts (keccakPortCount sponge))
  (points : PortedPoints)
  (indicator : O.Data → PointerOf → ℕ → Vertex (keccakRecordBits capacity) → ℕ → F128)
  (reads : FamilyReadPlan (keccakPortCount sponge)) (constantRead : EndpointKey → Bool)
  (aliasClass : EndpointKey → Option ℕ) (pointBits : ℕ) (claims : PortedClaims S)
  (degrees : PortedDegrees (keccakLaneBits sponge called) (keccakRecordBits capacity))
  (router : LinkAddressReads O S (keccakRecordBits capacity))
  (terms : List (Fin (keccakPortCount sponge) × LinkSelector))

/-- The plan of a Keccak partition from its read plan. Its selectors are the committed flags. -/
local notation "keccakReadPlan" => PortedPlan.ofReadPlan (recordBits := keccakRecordBits capacity)
  reads layouts (keccakWords sponge called) (keccakRoutes sponge called) constantRead aliasClass
  FamilySelector.flags

/-- The layout geometry of a Keccak partition on the plan from its read plan. -/
local notation "keccakPlannedGeometry" => PortedGeometry.ofLayouts (S := S) layouts points
  indicator (keccakWords sponge called) (keccakRoutes sponge called)
  (fun data => keccakSelector (records data)) (fun data => keccakIncrement sponge bitPoint
    (records data)) keccakReadPlan pointBits claims degrees

/-- **The reader laws of a linked Keccak partition whose plan comes from one read plan.**

How to read it. The plan is `ofReadPlan` with flag selectors, and the `LinkAddr` member keeps
the router's parts with the read plan's address plans.

Why each premise is there:
* `writes`: the family writes, so the plan lists the value endpoint. It does when a flavour is
  called.
* `padded`: each port with digits has padding blocks, so the plan lists its padding read.
* `positive`: every base digit has positive width, as in Rust's pointer layouts.
* `aliases`: keys in one group share their linear part, and a skipped key has none.
* `unstraddled`: a Keccak partition reads its byte addresses, so it is not a straddle family.
* `flags`: a flag selector of the link names a flag that the endpoint sends.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/late.rs:90` (in `LateInputs::links`) -/
theorem LinkedKeccak.onReadPlan_readerLaws
    (laws : (keccakDescriptor sponge called capacity records bitPoint endpoints
      keccakPlannedGeometry).DegreeLaws)
    (writes : lowersWrites (keccakWords sponge called) (keccakRoutes sponge called) = true)
    (padded : ∀ π, 0 < (layouts.baseWidths π).length → reads.padded π = true)
    (positive : ∀ π, ∀ w ∈ layouts.baseWidths π, 0 < w)
    (aliases : ∀ data draws, AliasesShareLinearParts constantRead aliasClass
      (PortedPlan.candidateReads keccakReadPlan layouts (keccakWords sponge called)
        (keccakRoutes sponge called))
      (layouts.keyLinear (laneBits := keccakLaneBits sponge called) points (reads.lowest / 8)
        (keccakWords sponge called)
        (keccakRoutes sponge called) (keccakSelector (records data))
        (keccakIncrement sponge bitPoint (records data)) (indicator data) draws))
    (unstraddled : reads.straddle = false)
    (flags : ∀ term ∈ terms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.flags (recordBits := keccakRecordBits capacity)).source
        (keccakWords sponge called)) :
    (LinkedKeccak.onLayouts called capacity records bitPoint endpoints layouts points indicator
      keccakReadPlan pointBits claims degrees laws
      (router.withReadPlan terms reads layouts (keccakWords sponge called)
        constantRead)).ReaderLaws :=
  LinkedKeccak.onLayouts_readerLaws called capacity records bitPoint endpoints layouts points
    indicator _ pointBits claims degrees laws _
    { lists := PortedPlan.ofReadPlan_listsReads _ _ _ _ _ _ _ writes padded positive
      aliases := aliases
      heads := PortedPlan.ofReadPlan_directHeadsLaneFree _ _ _ _ _ _ _
      tiles := fun _ _ h => nomatch h
      routed := fun f π h => keccakRoutes_words sponge called f π h }
    (PortedPlan.ofReadPlan_listsLinkAddress _ _ _ _ _ _ _ router terms unstraddled flags)

variable (contracts : PortId → PortFamilyContract O S) (ids : List PortId)
  {shape : Hosted.NativeShape} (native : Hosted.NativePart O shape)
  (preceding : List (HostedClaim O)) (statement : S)

/-- **A linked Keccak partition whose plan comes from one read plan agrees on terms.**

Why each premise is there:
* `writes`, `padded`, `positive`, `aliases`, `unstraddled`, `flags`: as in `onReadPlan_readerLaws`.
* `listed`, `named`: the batch runs the partition's linked contract under its name. -/
theorem LinkedKeccak.onReadPlan_familyTermsAgree
    (laws : (keccakDescriptor sponge called capacity records bitPoint endpoints
      keccakPlannedGeometry).DegreeLaws)
    (writes : lowersWrites (keccakWords sponge called) (keccakRoutes sponge called) = true)
    (padded : ∀ π, 0 < (layouts.baseWidths π).length → reads.padded π = true)
    (positive : ∀ π, ∀ w ∈ layouts.baseWidths π, 0 < w)
    (aliases : ∀ data draws, AliasesShareLinearParts constantRead aliasClass
      (PortedPlan.candidateReads keccakReadPlan layouts (keccakWords sponge called)
        (keccakRoutes sponge called))
      (layouts.keyLinear (laneBits := keccakLaneBits sponge called) points (reads.lowest / 8)
        (keccakWords sponge called)
        (keccakRoutes sponge called) (keccakSelector (records data))
        (keccakIncrement sponge bitPoint (records data)) (indicator data) draws))
    (unstraddled : reads.straddle = false)
    (flags : ∀ term ∈ terms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.flags (recordBits := keccakRecordBits capacity)).source
        (keccakWords sponge called))
    (listed : PortId.keccak sponge ∈ ids)
    (named : contracts (.keccak sponge) = (LinkedKeccak.onLayouts called capacity records
      bitPoint endpoints layouts points indicator keccakReadPlan pointBits claims degrees laws
      (router.withReadPlan terms reads layouts (keccakWords sponge called)
        constantRead)).contract) :
    FamilyTermsAgree contracts ids native preceding statement (.keccak sponge) :=
  (LinkedKeccak.onLayouts called capacity records bitPoint endpoints layouts points indicator
    keccakReadPlan pointBits claims degrees laws
    (router.withReadPlan terms reads layouts (keccakWords sponge called)
      constantRead)).familyTermsAgree contracts ids native preceding statement
    (LinkedKeccak.onReadPlan_readerLaws called capacity records bitPoint endpoints layouts points
      indicator reads constantRead aliasClass pointBits claims degrees router terms laws writes
      padded positive aliases unstraddled flags) listed named

end Keccak

/-! ### A linked Xbigint class -/

section Bigint

variable {flavour : Fin 10} (capacity live : ℕ)
  (records : O.Data → List (BigintPortRecord flavour)) (bitPoint : Fin 6 → F128)
  (endpoints : S → List Endpoint) (layouts : PortedLayouts (bigintPortCount flavour))
  (points : PortedPoints)
  (indicator : O.Data → PointerOf → ℕ → Vertex (bigintRecordBits capacity) → ℕ → F128)
  (reads : FamilyReadPlan (bigintPortCount flavour)) (constantRead : EndpointKey → Bool)
  (aliasClass : EndpointKey → Option ℕ) (pointBits : ℕ) (claims : PortedClaims S)
  (degrees : PortedDegrees (bigintLaneBits flavour) (bigintRecordBits capacity))
  (router : LinkAddressReads O S (bigintRecordBits capacity))
  (terms : List (Fin (bigintPortCount flavour) × LinkSelector))
  (weights : ClassLinkReads O S (bigintRecordBits capacity))

/-- The plan of an Xbigint class from its read plan. Its selector is the public live tile. -/
local notation "bigintReadPlan" => PortedPlan.ofReadPlan (recordBits := bigintRecordBits capacity)
  reads layouts (bigintWords flavour) (bigintRoutes flavour) constantRead aliasClass
  (FamilySelector.tiles (bigintSelector live))

/-- The layout geometry of an Xbigint class on the plan from its read plan. -/
local notation "bigintPlannedGeometry" => PortedGeometry.ofLayouts (S := S) layouts points
  indicator (bigintWords flavour) (bigintRoutes flavour) (fun _ => bigintSelector live)
  (fun data => bigintIncrement flavour bitPoint (records data)) bigintReadPlan pointBits claims
  degrees

/-- **The reader laws of a linked Xbigint class whose plan comes from one read plan.**

How to read it. The plan is `ofReadPlan` with the live tile as its selector, and the `LinkAddr`
member keeps the router's parts with the read plan's address plans.

Why each premise is there:
* `padded`: each port with digits has padding blocks, so the plan lists its padding read.
* `positive`: every base digit has positive width, as in Rust's pointer layouts.
* `aliases`: keys in one group share their linear part, and a skipped key has none.
* `unstraddled`: an Xbigint class is not a straddle family.
* `hlinked`: the batch has a class link. Rust sets the flag when the router's class links are
  not empty, and this class has one.
* `flags`: a flag selector of the link names a sent flag. A tiled class sends no flag, so the
  link has no flag selector.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/late.rs:97` (in `LateInputs::links`) -/
theorem LinkedBigint.onReadPlan_readerLaws
    (laws : (bigintDescriptor flavour capacity live records bitPoint endpoints
      bigintPlannedGeometry).DegreeLaws)
    (padded : ∀ π, 0 < (layouts.baseWidths π).length → reads.padded π = true)
    (positive : ∀ π, ∀ w ∈ layouts.baseWidths π, 0 < w)
    (aliases : ∀ data draws, AliasesShareLinearParts constantRead aliasClass
      (PortedPlan.candidateReads bigintReadPlan layouts (bigintWords flavour)
        (bigintRoutes flavour))
      (layouts.keyLinear (laneBits := bigintLaneBits flavour) points (reads.lowest / 8)
        (bigintWords flavour) (bigintRoutes flavour)
        (bigintSelector live) (bigintIncrement flavour bitPoint (records data)) (indicator data)
        draws))
    (unstraddled : reads.straddle = false) (hlinked : reads.linked = true)
    (flags : ∀ term ∈ terms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.tiles
        (bigintSelector (recordBits := bigintRecordBits capacity) live)).source
        (bigintWords flavour)) :
    (LinkedBigint.onLayouts capacity live records bitPoint endpoints layouts points indicator
      bigintReadPlan pointBits claims degrees laws
      (router.withReadPlan terms reads layouts (bigintWords flavour) constantRead)
      weights).ReaderLaws :=
  LinkedBigint.onLayouts_readerLaws capacity live records bitPoint endpoints layouts points
    indicator _ pointBits claims degrees laws _ weights
    { lists := PortedPlan.ofReadPlan_listsReads _ _ _ _ _ _ _ (bigint_lowersWrites flavour)
        padded positive
      aliases := aliases
      heads := PortedPlan.ofReadPlan_directHeadsLaneFree _ _ _ _ _ _ _
      tiles := fun _ _ h _ => by cases h; rfl
      routed := fun f π h => bigintRoutes_words flavour f π h }
    (PortedPlan.ofReadPlan_listsLinkAddress _ _ _ _ _ _ _ router terms unstraddled flags)
    (PortedPlan.ofReadPlan_linkable _ _ _ _ _ _ _ Nat.one_pos hlinked unstraddled)

variable (contracts : PortId → PortFamilyContract O S) (ids : List PortId)
  {shape : Hosted.NativeShape} (native : Hosted.NativePart O shape)
  (preceding : List (HostedClaim O)) (statement : S)

/-- **A linked Xbigint class whose plan comes from one read plan agrees on terms.**

Why each premise is there:
* `padded`, `positive`, `aliases`, `unstraddled`, `hlinked`, `flags`: as in `onReadPlan_readerLaws`.
* `listed`, `named`: the batch runs the class's linked contract under its name. -/
theorem LinkedBigint.onReadPlan_familyTermsAgree
    (laws : (bigintDescriptor flavour capacity live records bitPoint endpoints
      bigintPlannedGeometry).DegreeLaws)
    (padded : ∀ π, 0 < (layouts.baseWidths π).length → reads.padded π = true)
    (positive : ∀ π, ∀ w ∈ layouts.baseWidths π, 0 < w)
    (aliases : ∀ data draws, AliasesShareLinearParts constantRead aliasClass
      (PortedPlan.candidateReads bigintReadPlan layouts (bigintWords flavour)
        (bigintRoutes flavour))
      (layouts.keyLinear (laneBits := bigintLaneBits flavour) points (reads.lowest / 8)
        (bigintWords flavour) (bigintRoutes flavour)
        (bigintSelector live) (bigintIncrement flavour bitPoint (records data)) (indicator data)
        draws))
    (unstraddled : reads.straddle = false) (hlinked : reads.linked = true)
    (flags : ∀ term ∈ terms, ∀ f, term.2 = .flag f →
      f ∈ sentFlags (FamilySelector.tiles
        (bigintSelector (recordBits := bigintRecordBits capacity) live)).source
        (bigintWords flavour))
    (listed : PortId.bigint flavour ∈ ids)
    (named : contracts (.bigint flavour) = (LinkedBigint.onLayouts capacity live records
      bitPoint endpoints layouts points indicator bigintReadPlan pointBits claims degrees laws
      (router.withReadPlan terms reads layouts (bigintWords flavour) constantRead)
      weights).contract) :
    FamilyTermsAgree contracts ids native preceding statement (.bigint flavour) :=
  (LinkedBigint.onLayouts capacity live records bitPoint endpoints layouts points indicator
    bigintReadPlan pointBits claims degrees laws
    (router.withReadPlan terms reads layouts (bigintWords flavour) constantRead)
    weights).familyTermsAgree contracts ids native preceding statement
    (LinkedBigint.onReadPlan_readerLaws capacity live records bitPoint endpoints layouts points
      indicator reads constantRead aliasClass pointBits claims degrees router terms weights laws
      padded positive aliases unstraddled hlinked flags) listed named

end Bigint

end BinaryJoltQed.Piop.Reduce.Ports.Ported
