import BinaryJoltQed.Piop.Stages.BatchSide
import BinaryJoltQed.Piop.Stages.M.Bridge.Slots
import BinaryJoltQed.Piop.Stages.Ports.Memory
import BinaryJoltQed.Piop.Stages.PrefixBatchCert
import BinaryJoltQed.Piop.Stages.Router.Slots.DeferredDefs
import BinaryJoltQed.Piop.Stages.Zicclsm.SlotsRoute

/-!
# `router.slots` for `RV64I_Zicclsm`

Stage 2 of the mask-2 verifier runs the slot-routing Sum-check over the mask-2 routes
(`Zicclsm/SlotsRoute.lean`). Its form depends on whether a straddle family is declared
(`ZicclsmOccupancy.any`). The verifier, with paths under `crates/binary-jolt-verifier/src/`,

1. draws the lane pair `c = (c_A, c_B)` (`bitz/bridge/slots/stream.rs:212`);
2. draws the member coefficient `c_0` (`stages/engine.rs:726-728`), and with a family the
   gathers' coefficient `α` right after it (`stages/engine/prefix.rs:107-110`);
3. *with no family* runs the 17 rounds of degree two of the ordinary batch from
   `c_0 (c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1))` (`stages/engine.rs:732-737`);
   *with a family* adds `α g_j` for every gather (`stages/engine/prefix.rs:108-110`), runs six head
   rounds of degree two (`sumcheck/stream.rs:89-93`), reads and absorbs the exit fields `c_native`
   and `c_mem` (`sumcheck/stream.rs:103` and `sumcheck/stream.rs:111`, absorbed by
   `ProofStream::private_scalar`, `proof/stream.rs:414-418`), sets the residual to the head claim
   plus `c_native` (`sumcheck/stream.rs:104`) and runs the eleven tail rounds from `c_native`
   (`sumcheck/stream.rs:119-120`);
4. reads the five folds and checks `v' = c_0 ∑_ρ W_ρ(x) f_ρ` (`stages/engine.rs:741-743`).

The exit shape with a straddle family is `ExitShape { memory: true, increments: 0 }`
(`bitz/bridge/slots.rs::SlotsShape::exit`, lines 107-114), so the exit is `(c_native, c_mem)`.
`router.cycles` reads the trace share `residual + c_mem` of the straddle trace gathers
(`verifier/lanes.rs::PrefixContinuation::traced`, lines 124-141, with `PortExit::trace`,
`bitz/bridge/ports/prefix.rs:77-82`), and `memory.read` reads `c_mem` as its virtual read target
(`bitz/bridge/slots/stream.rs::output`, lines 248-265).

The stage is defined over the native data `SlotsNativeOf`: a route weight, a fold and the true
lane values. The prefix stage of `M/Bridge/Slots.lean` fixes the route weight to
`routeSlotWeight` of a route tensor in the RV64I slot geometry, in which the Memory router has one
word slot; the mask-2 weight `zicclsmSlotWeight` reads two (slots 9 and 10), so it is not of that
form. This file therefore states the ordinary and the prefix batch over a weight given as data.

A side family of polynomials in the 17 slot variables passes through both forms: the input claims
say that each is zero, the output claims that each vanishes at `x`. The families that later
stages read at the bit point `x_{0:6}` are tables on the 64 word bits (`bitSlotSide`): the
combined protection residual (`protectionSlotTable`) and the overlap of the port reads with the
native protected stores (`overlapSlotTable`).

## Main definitions

* `SlotsNativeOf`, `SlotsNativeOf.Facts`: the native data and its route algebra.
* `ZicclsmSlotGathers`: the trace and RAM gathers of the straddle families.
* `ZicclsmPending`, `ZicclsmSlotsOutput`: the output claims, for `router.cycles` and
  `memory.read`.
* `zicclsmSlotsDraw`, `zicclsmSlotsBatch`, `zicclsmSlotsPrefixBatch`: the lane draw, the
  ordinary batch and the prefix batch.
* `routerSlotsOrdinaryStage`, `routerSlotsStraddleStage`: the two forms of the stage.
* `zicclsmSlotsNative`, `routerSlotsZicclsmStage`: the mask-2 stage.
* `bitSlotSide`, `protectionSlotTable`, `overlapSlotTable`: side families on the word bits.

## Implementation notes

Rust draws `c_0` and `α` one after the other with no message between them; the prefix batch draws
them as one pair (`PrefixBatch`), the same distribution. The output keeps the input claims, so
`router.cycles` reads the cycle point `r₁` from them.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Protocol.Tables (LaneRouter)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

/-! ## Native data with a route weight -/

/-- **The native data of `router.slots`** over the committed data `O`, with `2 ^ logT` cycles:
the route weight `W_ρ(ρ₁, c, x)` that the verifier computes, the fold `Fold_ρ(x)` of each router
at the cycle point `r₁`, and the true values of the lane factors `A`, `B′`, `C″` at `(ρ₁, r₁)`. -/
structure SlotsNativeOf (O : OracleBundle) (logT : ℕ) where
  /-- The route weight `W_ρ(x)` at the row point `ρ₁` and the lane coefficients `c`. -/
  weight : (Fin 6 → F128) → (Fin 2 → F128) → (Fin 17 → F128) → LaneRouter → F128
  /-- The fold `Fold_ρ(x)` of router `ρ` at the slot point `x`, on the committed data. -/
  fold : O.Data → (Fin logT → F128) → (Fin 17 → F128) → LaneRouter → F128
  /-- The true values of `A(ρ₁, r₁)`, `B′(ρ₁, r₁)` and `C″(ρ₁, r₁)` on the committed data. -/
  trueValues : O.Data → (Fin 6 → F128) → (Fin logT → F128) → SpartanOuterValues

namespace SlotsNativeOf

variable {O : OracleBundle} {logT : ℕ} (N : SlotsNativeOf O logT)

/-- The native polynomial `∑_ρ W̃_ρ · F̃old_ρ` in the 17 slot variables. -/
def summand (ρ₁ : Fin 6 → F128) (c : Fin 2 → F128) (d : O.Data) (r₁ : Fin logT → F128) :
    MvPolynomial (Fin 17) F128 :=
  ∑ ρ, onePartProd [fun k => N.weight ρ₁ c (bits k) ρ, fun k => N.fold d r₁ (bits k) ρ]

/-- **The Sum-check claim of the native member**: its input claim
`c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1)` is `∑_u ∑_ρ W_ρ(u) Fold_ρ(u)`. -/
def SumcheckClaim (ρ₁ : Fin 6 → F128) (r₁ : Fin logT → F128) (v : SpartanOuterValues)
    (c : Fin 2 → F128) (d : O.Data) : Prop :=
  slotClaim ρ₁ c v = ∑ k, ∑ ρ, N.weight ρ₁ c (bits k) ρ * N.fold d r₁ (bits k) ρ

/-- **The route algebra of the native data**: the slot-routing identity (the paper's
`eq:piop-2a`) at the true values, and the multilinearity of the route weight and of the fold in
the slot point. -/
structure Facts : Prop where
  /-- The slot-routing identity: at the true values the native claim is the cube sum. -/
  routing : ∀ d ρ₁ r₁ c, N.SumcheckClaim ρ₁ r₁ (N.trueValues d ρ₁ r₁) c d
  /-- The route weight is multilinear in the slot point. -/
  weight_mle : ∀ ρ₁ c x ρ, mleAt x (fun k => N.weight ρ₁ c (bits k) ρ) = N.weight ρ₁ c x ρ
  /-- The fold is multilinear in the slot point. -/
  fold_mle : ∀ d r₁ x ρ, mleAt x (fun k => N.fold d r₁ (bits k) ρ) = N.fold d r₁ x ρ

end SlotsNativeOf

/-! ## The gathers and the output claims -/

/-- **The straddle gathers of `router.slots`**, read from input claims of type `Γ`: the summed
claim `v_G` that the value bind leaves (`Zicclsm.GatherAcc.claimed`), and the trace gathers'
polynomial `G_T` and the RAM gathers' polynomial `G_R` in the six word-bit variables, each of
degree at most two in each (`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::GATHER_DEGREES`,
line 37). The value bind adds `λ_P v₀` to the trace gather and `lo_P v₁ + hi_P v₂` to the RAM
gather of family `P` (`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs:221-240`). -/
structure ZicclsmSlotGathers (O : OracleBundle) (Γ : Type) where
  /-- The summed claim `v_G` of all gathers. -/
  claim : Γ → F128
  /-- The trace gathers' polynomial `G_T`. -/
  trace : Γ → O.Data → MvPolynomial (Fin 6) F128
  /-- The RAM gathers' polynomial `G_R`. -/
  ram : Γ → O.Data → MvPolynomial (Fin 6) F128
  /-- `G_T` has degree at most two in each word-bit variable. -/
  trace_le : ∀ g d j, (trace g d).degreeOf j ≤ 2
  /-- `G_R` has degree at most two in each word-bit variable. -/
  ram_le : ∀ g d j, (ram g d).degreeOf j ≤ 2

namespace ZicclsmSlotGathers

variable {O : OracleBundle} {Γ : Type} (G : ZicclsmSlotGathers O Γ)

/-- The gathers' polynomial `G = G_T + G_R`. -/
def poly (g : Γ) (d : O.Data) : MvPolynomial (Fin 6) F128 :=
  G.trace g d + G.ram g d

/-- **The gathers' input claim**: the summed claim is the cube sum of `G`. -/
def Holds (g : Γ) (d : O.Data) : Prop :=
  G.claim g = Hosted.cubeSum (G.poly g d)

end ZicclsmSlotGathers

/-- **The claims that the straddle prefix leaves**: the word-bit point `r_bit`, the gathers'
coefficient `α`, and two claimed values.

* `trace`, the trace share `residual + c_mem`: it claims `α G_T(r_bit)`. `router.cycles` takes it
  as the residual of the straddle scalar's pending cycle claim, with `α` for each trace gather
  (`crates/binary-jolt-verifier/src/verifier/lanes.rs::PrefixContinuation::traced`, lines
  124-141).
* `memory`, the exit field `c_mem`: it claims `α G_R(r_bit)`, the virtual reads of the RAM
  gathers, which `memory.read` takes as its read target
  (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamMemoryRead`, lines 266-273). -/
structure ZicclsmPending where
  /-- The word-bit point `r_bit`, the first six coordinates of the slot point. -/
  bitPoint : Fin 6 → F128
  /-- The gathers' coefficient `α`. -/
  alpha : F128
  /-- The trace share `residual + c_mem`. -/
  trace : F128
  /-- The exit field `c_mem`. -/
  memory : F128

/-- The pending claims are true: `trace = α G_T(r_bit)` and `memory = α G_R(r_bit)`. -/
def ZicclsmSlotGathers.PendingHolds {O : OracleBundle} {Γ : Type} (G : ZicclsmSlotGathers O Γ)
    (g : Γ) (p : ZicclsmPending) (d : O.Data) : Prop :=
  p.trace = p.alpha * MvPolynomial.eval p.bitPoint (G.trace g d) ∧
    p.memory = p.alpha * MvPolynomial.eval p.bitPoint (G.ram g d)

/-- **The output claims of `router.slots` for `RV64I_Zicclsm`**: the input claims (with the cycle
point `r₁` of `spartan.outer`), the slot point `x`, the sent folds, which claim `Fold_ρ(x)` for
each router (the claims `router.cycles` reduces as in RV64I), and, with a straddle family, the
pending straddle claims. -/
structure ZicclsmSlotsOutput (logT : ℕ) (Γ : Type) where
  /-- The input claims, passed on. -/
  input : SlotsPrefixInput logT Γ
  /-- The slot point `x`, low first. -/
  x : Fin 17 → F128
  /-- The sent folds. -/
  folds : RouterSlotsFolds
  /-- The pending straddle claims, present exactly with a straddle family. -/
  straddle : Option ZicclsmPending

/-! ## The draw and the two batches -/

variable {O : OracleBundle} {logT : ℕ} {Γ : Type}

/-- **The lane draw** `c = (c_A, c_B)`, from true outer values and the claims `Rest` (the gathers
and the side claims) to the native Sum-check claim and `Rest`.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs:212` -/
def zicclsmSlotsDraw (N : SlotsNativeOf O logT) (Rest : SlotsPrefixInput logT Γ → O.Data → Prop) :
    Stage O (SlotsPrefixInput logT Γ) (WithValue (SlotsPrefixInput logT Γ) (Fin 2 → F128)) :=
  drawStage (Fin 2 → F128) (fun y d => y.values = N.trueValues d y.ρ₁ y.r₁ ∧ Rest y d)
    (fun z d => N.SumcheckClaim z.claims.ρ₁ z.claims.r₁ z.claims.values z.value d ∧
      Rest z.claims d)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **The ordinary batch**, with no straddle family: 17 rounds of degree two from
`c_0 (c_A az + c_B bz + cz + θ⁴ eq(ρ₁, 1))`, the five folds after the rounds and the term
`∑_ρ W_ρ(x) f_ρ`. The output has no pending straddle claim.
`crates/binary-jolt-verifier/src/stages/engine.rs::verify` (lines 723-743) -/
def zicclsmSlotsBatch (N : SlotsNativeOf O logT) :
    Batch O (WithValue (SlotsPrefixInput logT Γ) (Fin 2 → F128)) (ZicclsmSlotsOutput logT Γ) where
  Member := Unit
  rounds := 17
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  Points := Fin 17 → F128
  SentOut := RouterSlotsFolds
  points _ x := x
  claim z _ := slotClaim z.claims.ρ₁ z.value z.claims.values
  term z x f _ := ∑ ρ, N.weight z.claims.ρ₁ z.value x ρ * f.get ρ
  makeOutput z x _ f _ := ⟨z.claims, x, f, none⟩
  summand z d _ := N.summand z.claims.ρ₁ z.value d z.claims.r₁
  honestSent z x d := RouterSlotsFolds.ofFn (N.fold d z.claims.r₁ x)
  Pre z d := N.SumcheckClaim z.claims.ρ₁ z.claims.r₁ z.claims.values z.value d
  Post y d := y.folds = RouterSlotsFolds.ofFn (N.fold d y.input.r₁ y.x)

/-- The pending claims that the prefix forms at the slot point `x`, from `α`, the exit
`(c_native, c_mem)` and the residual `ρ`: the trace share is `ρ + c_mem`. -/
def zicclsmPendingOf (x : Fin (6 + 11) → F128) (α : F128) (ex : F128 × F128) (ρ : F128) :
    ZicclsmPending :=
  ⟨fun i => x (Fin.castAdd 11 i), α, ρ + ex.2, ex.2⟩

/-- **The prefix batch**, with a straddle family: six head and eleven tail rounds of degree two,
the gathers `G = G_T + G_R` of degree two in the head; the exit is `(c_native, c_mem)`, the honest
`c_mem` being `α G_R(r_h)`; the five folds are sent after the tail. The output claims are the
true folds and the pending claims `zicclsmPendingOf`.
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new` (lines 25-52) -/
def zicclsmSlotsPrefixBatch (N : SlotsNativeOf O logT) (G : ZicclsmSlotGathers O Γ) :
    PrefixBatch O (WithValue (SlotsPrefixInput logT Γ) (Fin 2 → F128))
      (ZicclsmSlotsOutput logT Γ) where
  exit := 6
  tail := 11
  degNat _ := 2
  degGath _ := 2
  degNat_pos _ := by omega
  SentExit := F128 × F128
  nativeClaim := Prod.fst
  SentOut := RouterSlotsFolds
  natClaim z := slotClaim z.claims.ρ₁ z.value z.claims.values
  gathClaim z := G.claim z.claims.gathers
  natTerm z x f := ∑ ρ, N.weight z.claims.ρ₁ z.value x ρ * f.get ρ
  makeOutput z x _ α ex f ρ := ⟨z.claims, x, f, some (zicclsmPendingOf x α ex ρ)⟩
  natSummand z d := N.summand z.claims.ρ₁ z.value d z.claims.r₁
  gathSummand z d := G.poly z.claims.gathers d
  honestExit z rh β α d :=
    (β * Hosted.cubeSum
        (PrefixBatch.atHead (t := 11) rh (N.summand z.claims.ρ₁ z.value d z.claims.r₁)),
      α * MvPolynomial.eval rh (G.ram z.claims.gathers d))
  honestOut z x d := RouterSlotsFolds.ofFn (N.fold d z.claims.r₁ x)
  Pre z d := N.SumcheckClaim z.claims.ρ₁ z.claims.r₁ z.claims.values z.value d ∧
    G.Holds z.claims.gathers d
  Post y d := y.folds = RouterSlotsFolds.ofFn (N.fold d y.input.r₁ y.x) ∧
    y.straddle.elim False fun p => G.PendingHolds y.input.gathers p d

/-! ## The two forms of the stage -/

variable {ι : Type}

/-- The side claims after the lane draw: each side polynomial is zero, and its output claim says
it vanishes at the slot point. -/
def zicclsmSlotsSide (N : SlotsNativeOf O logT)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (zicclsmSlotsBatch (Γ := Γ) N).Side ι where
  poly z d i := side z.claims d i
  degree_le z d i j := degree_le z.claims d i j
  post y d := ∀ i, MvPolynomial.eval y.x (side y.input d i) = 0
  post_iff _ _ _ _ _ _ := Iff.rfl

/-- The side family on the prefix batch. -/
def zicclsmSlotsPrefixSide (N : SlotsNativeOf O logT) (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    (zicclsmSlotsPrefixBatch N G).Side ι where
  poly z d i := side z.claims d i
  degree_le z d i j := degree_le z.claims d i j
  post y d := ∀ i, MvPolynomial.eval y.x (side y.input d i) = 0
  post_iff _ _ _ _ _ _ _ _ _ := Iff.rfl

/-- **`router.slots` with no straddle family**: the lane draw, then the ordinary batch carrying
the side family. -/
def routerSlotsOrdinaryStage (N : SlotsNativeOf O logT)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    Stage O (SlotsPrefixInput logT Γ) (ZicclsmSlotsOutput logT Γ) :=
  (zicclsmSlotsDraw N fun y d => ∀ i, side y d i = 0).seq
    ((zicclsmSlotsBatch N).stageWithSide (zicclsmSlotsSide N side degree_le)) id

/-- **`router.slots` with a straddle family**: the lane draw, then the prefix batch carrying the
side family. -/
def routerSlotsStraddleStage (N : SlotsNativeOf O logT) (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    Stage O (SlotsPrefixInput logT Γ) (ZicclsmSlotsOutput logT Γ) :=
  (zicclsmSlotsDraw N fun y d => G.Holds y.gathers d ∧ ∀ i, side y d i = 0).seq
    ((zicclsmSlotsPrefixBatch N G).stageWithSide (zicclsmSlotsPrefixSide N G side degree_le)) id

/-! ## The mask-2 stage -/

variable (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The mask-2 native data**: the mask-2 route weight `zicclsmSlotWeight`, the mask-2 fold
`zicclsmSlotFold` on the bit table and the straddle rows decoded from the committed cells, and
the lane factors of the mask-2 routed witness that `spartan.outer` reduces
(`zicclsmOuterWitness`). -/
def zicclsmSlotsNative : SlotsNativeOf O adm.layout.logT where
  weight := zicclsmSlotWeight adm
  fold d := zicclsmSlotFold adm (bitsOf d) (adm.readingOf (adm.straddleRowsOf view d))
  trueValues d := laneTrueValues (zicclsmOuterWitness adm view bitsOf d)

/-- **`router.slots` for `RV64I_Zicclsm`**, from the output claims of `spartan.outer` (and, with a
straddle family, the value bind's summed gather claim) and the side claims `side = 0`, to the
fold claims at the slot point `x`, the side claims at `x` and, with a family, the pending
straddle claims. With no straddle family it is the ordinary batch over the mask-2 routes, with a
family the prefix batch.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` (lines 192-223) -/
def routerSlotsZicclsmStage (G : ZicclsmSlotGathers O Γ)
    (side : SlotsPrefixInput adm.layout.logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128)
    (degree_le : ∀ y d i j, (side y d i).degreeOf j ≤ 2) :
    Stage O (SlotsPrefixInput adm.layout.logT Γ) (ZicclsmSlotsOutput adm.layout.logT Γ) :=
  cond adm.occupancy.any
    (routerSlotsStraddleStage (zicclsmSlotsNative adm view bitsOf) G side degree_le)
    (routerSlotsOrdinaryStage (zicclsmSlotsNative adm view bitsOf) side degree_le)

/-! ## Side families on the word bits -/

/-- **A side family of word-bit tables**: for each index `i`, the extension of the table
`table y d i` on the 64 word bits in the bit slots `0` to `5` (`bitSlotPoly`). It is zero exactly
when the table is, and at `x` it is the table read at the bit point `x_{0:6}`. -/
def bitSlotSide (table : SlotsPrefixInput logT Γ → O.Data → ι → Fin (2 ^ 6) → F128) :
    SlotsPrefixInput logT Γ → O.Data → ι → MvPolynomial (Fin 17) F128 :=
  fun y d i => bitSlotPoly (table y d i)

/-- **The combined protection tables on the word bits**: at RAM word `k` and cycle `j`, the
table `bit ↦ native[bit, j] + C(k) Σ_P WA_P[k, bit, j]` (`combinedProtectionTable`). The port
tables `H y` may read the claims before `router.slots`, not its draws. -/
def protectionSlotTable {a t : ℕ} (H : SlotsPrefixInput logT Γ → PortMemoryHooks O a t)
    (native : SlotsPrefixInput logT Γ → O.Data → Fin 64 → Fin (2 ^ t) → F128)
    (mask : Fin (2 ^ a) → F128) :
    SlotsPrefixInput logT Γ → O.Data → Fin (2 ^ a) × Fin (2 ^ t) → Fin (2 ^ 6) → F128 :=
  fun y d i bit => combinedProtectionTable (H y) (native y d) mask d i.1 bit i.2

/-- **The overlap tables on the word bits**: for each virtually read word `w` and cycle `j`, the
table `bit ↦ (Σ_k A_w[k, j] C(k)) Store(j) Inc[bit, j]`, where `A_w` is the read-address table of
`w` before its weight. Rust weighs each virtual word by `α ω(i, r_bit)`
(`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs:293-300`), which `router.slots` draws, so
the side family holds the unweighted tables; `portOverlapValue_eq_zero_of_slot` recovers the
overlap of the weighted read-address tables. -/
def overlapSlotTable {a t : ℕ} {W : Type}
    (A : SlotsPrefixInput logT Γ → O.Data → W → Fin (2 ^ a) → Fin (2 ^ t) → F128)
    (mask : Fin (2 ^ a) → F128) (store : O.Data → Fin (2 ^ t) → F128)
    (inc : O.Data → Fin 64 → Fin (2 ^ t) → F128) :
    SlotsPrefixInput logT Γ → O.Data → W × Fin (2 ^ t) → Fin (2 ^ 6) → F128 :=
  fun y d i bit => (∑ k, A y d i.1 k i.2 * mask k) * store d i.2 * inc d bit i.2

end BinaryJoltQed.Piop.Stages
