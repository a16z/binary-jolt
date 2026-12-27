import BinaryJoltQed.Piop.Stages.Ports.Memory
import BinaryJoltQed.Piop.Stages.Router.Mirror
import BinaryJoltQed.Piop.Stages.Zicclsm.CycleRouters

/-!
# The side families of `router.cycles` for `RV64I_Zicclsm`

Three claims about the committed data ride beside the five routers of `router.cycles`
(`zicclsmCycleBatch`) as side families, adding no error:

* the address mirrors (`zicclsmMirrorSide`): every chunk is one-hot, reduced to the batched
  mirror residual of every chunk at `r₃` (`ChunkMirrorsRestricted`), as in RV64I;
* the combined protection (`zicclsmProtectionSide`): `router.slots` leaves the combined protection
  table `native + C(k) Σ_P WA_P` at the bit point `x_{0:6}` at every word `k` and cycle `j`, and
  the rounds bind the cycles, so the side output claim is `combinedProtectionResidual` at
  `(x_{0:6}, r₃)`, the coefficient of `γ_p` that `memory.read` tests;
* the port overlap (`zicclsmOverlapSide`): the overlap of the read-address tables with the native
  protected stores at the bit point at every cycle. `memory.read` sums it over the cycles
  (`portOverlapValue`), so the claim passes the rounds unchanged (`CycleRouters.keptSide`).

## Main definitions

* `zicclsmMirrorSide`, `zicclsmProtectionSide`, `zicclsmOverlapSide`: the three families.
* `zicclsmCycleSides`: the three as one side family.

## Main statements

* `zicclsmProtectionSide_post_iff`: the protection side output claim is the combined residual.
* `zicclsmProtectionSide_zero_iff`: its side claim is the side output claim of `router.slots`.
* `zicclsmProtectionSide_zero_of_split`: native and port writes on disjoint cycles that vanish
  give the side claim (`combinedProtection_splits_of_disjoint`).

## Implementation notes

The families are a device of the proof; the verifier of `router.cycles` sends and checks nothing
for them. The port tables `H`, the native protected-write residual and the read-address tables
are parameters: the straddle families supply them, and they may read the input claims of
`router.cycles`, not its draws.

## References

* `crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` (lines 69-71).
* The protection residual and the overlap in the RAM read claim:
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`
  (lines 72-89).
* `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::Output::r_3` (lines 93-96).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt slice)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
  (bitsOf : O.Data → adm.layout.BitTable)

/-- **The mirror side family under mask 2**: for each chunk `c` and digit monomial `s`, the
multilinear polynomial `h_{c,s}` in the cycle variables whose value at `r` is the coefficient of
`U^s` in the batched mirror residual `Q_c(r, ·)` (`cycleMirrorCoeff`). The side claim is that
every chunk is one-hot (`cycleMirrorCoeff_eq_zero_iff`), and the side output claim is
`ChunkMirrorsRestricted` at `r₃`.
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` (lines 69-71) -/
def zicclsmMirrorSide :
    (zicclsmCycleBatch adm view bitsOf).Side (MirrorMonomial adm.layout) where
  poly _ d i := cycleMirrorCoeff (bitsOf d) i
  degree_le _ d i k := (degreeOf_cycleMirrorCoeff_le (bitsOf d) i k).trans (by show 1 ≤ 5; omega)
  post y d := ChunkMirrorsRestricted adm.layout y.r₃ (bitsOf d)
  post_iff _ d r _ _ _ := (forall_eval_cycleMirrorCoeff_iff (bitsOf d) r).symm

variable {a : ℕ} (H : CycleRoutersInput adm.layout.logT → PortMemoryHooks O a adm.layout.logT)
  (native : CycleRoutersInput adm.layout.logT → O.Data → Fin 64 → Fin (2 ^ adm.layout.logT) →
    F128)
  (mask : Fin (2 ^ a) → F128)

/-- **The combined protection side family**: for each RAM word `k`, the combined protection
table `bit, j ↦ native[bit, j] + C(k) Σ_P WA_P[k, bit, j]` (`combinedProtectionTable`) at the
bit point `x_{0:6}`, extended in the cycle variables (`CycleRouters.bitPointSide`).
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`
(lines 72-89) -/
def zicclsmProtectionSide : (zicclsmCycleBatch adm view bitsOf).Side (Fin (2 ^ a)) :=
  (zicclsmCycleRouters adm view bitsOf).bitPointSide fun c d k =>
    combinedProtectionTable (H c) (native c d) mask d k

/-- **The protection side output claim is the combined residual** at `(x_{0:6}, r₃)` at every
word, the claim that `memory.read` reads. -/
theorem zicclsmProtectionSide_post_iff
    (y : CycleRoutersOutput adm.layout.logT (zicclsmCycleRouters adm view bitsOf).Cell)
    (d : O.Data) :
    (zicclsmProtectionSide adm view bitsOf H native mask).post y d ↔
      ∀ k, combinedProtectionResidual (H y.input) (native y.input d) mask d
        (slice y.input.x 0 6) y.r₃ k = 0 :=
  Iff.rfl

/-- **The protection side claim is the side output claim of `router.slots`**: the combined
protection table vanishes at the bit point `x_{0:6}` at every word and cycle
(`protectionSlotSide_post_iff`). -/
theorem zicclsmProtectionSide_zero_iff (c : CycleRoutersInput adm.layout.logT) (d : O.Data) :
    (∀ k, (zicclsmProtectionSide adm view bitsOf H native mask).poly c d k = 0) ↔
      ∀ k cycle, mleAt (slice c.x 0 6)
        (fun bit : Fin 64 => combinedProtectionTable (H c) (native c d) mask d k bit cycle) = 0 :=
  CycleRouters.bitPointSide_zero_iff _ _ c d

/-- **The split protection claims give the side claim.** With native and port writes on disjoint
cycles (`WriteCyclesDisjoint`, unproved), the native residual vanishing and the port writes
vanishing at the protected words are the combined claim on the cube
(`combinedProtection_splits_of_disjoint`), which gives the side claim at every slot point. -/
theorem zicclsmProtectionSide_zero_of_split (c : CycleRoutersInput adm.layout.logT) (d : O.Data)
    (disjoint : WriteCyclesDisjoint (H c) (native c d) d)
    (noNative : ∀ bit cycle, native c d bit cycle = 0)
    (noPorts : ∀ k bit cycle, mask k * (H c).portWrites d k bit cycle = 0) :
    ∀ k, (zicclsmProtectionSide adm view bitsOf H native mask).poly c d k = 0 := by
  have cube := (combinedProtection_splits_of_disjoint (H c) (native c d) mask d disjoint).2
    ⟨noNative, noPorts⟩
  refine (zicclsmProtectionSide_zero_iff adm view bitsOf H native mask c d).2 fun k cycle => ?_
  have zero : (fun bit : Fin 64 => combinedProtectionTable (H c) (native c d) mask d k bit cycle) =
      fun _ => 0 :=
    funext fun bit => (combinedProtectionResidual_bits _ _ _ _ bit cycle k).symm.trans
      (cube k bit cycle)
  rw [zero]
  exact mleAt_const _ 0

variable {W : Type}
  (A : CycleRoutersInput adm.layout.logT → O.Data → W → Fin (2 ^ a) → Fin (2 ^ adm.layout.logT) →
    F128)
  (store : O.Data → Fin (2 ^ adm.layout.logT) → F128)
  (inc : O.Data → Fin 64 → Fin (2 ^ adm.layout.logT) → F128)

/-- **The port overlap side family**: for each virtually read word `w` and cycle `j`, the overlap
`(Σ_k A_w[k, j] C(k)) Store(j) Inc[bit, j]` at the bit point `x_{0:6}`, passed on unchanged
(`CycleRouters.keptSide`). Its side claim is the side output claim of `overlapSlotTable` at
`router.slots`, and its side output claim is the premise of `portOverlapValue_eq_zero_of_slot`
at `p = x_{0:6}`, which `memory.read` sums over the cycles.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output`
(lines 72-89) -/
def zicclsmOverlapSide :
    (zicclsmCycleBatch adm view bitsOf).Side (W × Fin (2 ^ adm.layout.logT)) :=
  (zicclsmCycleRouters adm view bitsOf).keptSide fun c d i =>
    mleAt (slice c.x 0 6) fun bit : Fin 64 =>
      (∑ k, A c d i.1 k i.2 * mask k) * store d i.2 * inc d bit i.2

/-- **The side families of `router.cycles` under mask 2**: the mirrors, the combined protection
and the port overlap. -/
def zicclsmCycleSides :
    (zicclsmCycleBatch adm view bitsOf).Side
      ((MirrorMonomial adm.layout ⊕ Fin (2 ^ a)) ⊕ (W × Fin (2 ^ adm.layout.logT))) :=
  ((zicclsmMirrorSide adm view bitsOf).prod
    (zicclsmProtectionSide adm view bitsOf H native mask)).prod
      (zicclsmOverlapSide adm view bitsOf mask A store inc)

end BinaryJoltQed.Piop.Stages
