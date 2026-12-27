import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.OneHotDigits

/-!
# The base mirror targets at the address point

`PortOneHot` checks the mirror certificate of each base digit at the address point
$a_{\mathrm{ram}}$: for a certified chunk with coordinates $u$ of $a_{\mathrm{ram}}$, the
product of the direct read $D(u)$ and the mirrored read $\bar D(u)$ of the digit, plus the public
target $\prod_h u_h (1 + u_h)$ in characteristic two
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:495-526`, the certificate built at
$a_{\mathrm{ram}}$ in `crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:229-240`).
`ZicclsmBaseMirrorReads` asks that this sum be the digit's mirror residual at coordinates that
the port points range over.

This file splits that property into its two sources. The public data must compute the base
targets at the chunk coordinates of $a_{\mathrm{ram}}$ (`ZicclsmBaseTargetsAtAram`), as Rust's
verifier does (`pointer.rs:516`). The member's base pairs must read the direct and mirrored
digit reads at the same coordinates, from a stored digit table that reflects the committed
indicators (`ZicclsmBasePairsRead`), a fact about the geometry and the port tables. When each
digit's chunk coordinates are distinct coordinates of $a_{\mathrm{ram}}$, every point of the
digit's width is reached, and the two give `ZicclsmBaseMirrorReads`
(`zicclsmBaseMirrorReads_of_targets`).

## What targets at the address point change in the tail

`ZicclsmBaseOneHotRead` reads the port claims at every port point, which the tail's input claims
state through the modelling premise that the members other than `PortAccess` and `PortWrite` read
no port point (`ZicclsmRouterReadsNoPoints`). With base targets that read $a_{\mathrm{ram}}$, that
premise fails for `PortOneHot`: at data with a base digit that is not one-hot, the gap vanishes at
the zeros of the digit's mirror residual and not elsewhere. The claims at every port point then
come at a cost: the stage's error bound must charge the probability that a nonzero base residual
vanishes at the drawn $a_{\mathrm{ram}}$, at most $2/|F|$ for each round of `memory.read` that
fixes one of the digit's coordinates (`Binary.card_mirrorHolds_le`).

## Main definitions

* `ZicclsmBaseTargetsAtAram`: the public base targets are the mirror targets at the chunk
  coordinates of $a_{\mathrm{ram}}$.
* `ZicclsmBasePairsRead`: the base pairs read the direct and mirrored digit reads at those
  coordinates (unproved).

## Main statements

* `zicclsmBaseMirrorReads_of_targets`: the targets, the pairs and injective chunk coordinates
  give `ZicclsmBaseMirrorReads`.
* `zicclsmBaseOneHotRead_of_targets`: with the census tiles they give `ZicclsmBaseOneHotRead`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Binary
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (cubeWeight)
open StraddlePort

variable (adm : ZicclsmAdmitted) {O : OracleBundle} {admitted : MemoryView} {PortIn : Type}
  {counts : DrawCounts}
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry adm.occupancy counts) (table : G.DrawnTables O (ZicclsmPortPoints admitted))
  (view : TableView adm.layout O)
  (index : Family → ℕ → ℕ)
  (chunk : Family → (i : ℕ) → Fin (zicclsmBaseWidth adm i) → Fin admitted.logKRam)

/-- **The public base targets are read at the address point**: for every declared family and
base digit `i`, at every router data `p` and port points `q`, the base targets of draw index
`index family i` sum to the mirror target $\prod_h u_h (1 + u_h)$ at the digit's chunk
coordinates $u$ = `q.aRam ∘ chunk family i` of $a_{\mathrm{ram}}$. Rust's verifier adds
$\beta \cdot$ `mirror_target(chunk.point(point))` for each certified chunk
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:516`), with `point` the address point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:229-240`). The model's fixed
public data (`zicclsmFixedPublics`) take the base targets from the router data alone, so they do
not meet it. -/
def ZicclsmBaseTargetsAtAram : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∀ i < (straddleDigitWidths adm.layout.logKRam).length, ∀ p q,
      ((pubOf p q (adm.occupancy.familySlot family h)).baseTargets.map fun e =>
          if e.1.val = index family i then e.2 else 0).sum =
        Protocol.mirrorTarget (q.aRam ∘ chunk family i)

/-- **The base pairs read the digit at the address point** (unproved; the Lean model of the
pointer plan does not exist yet). For every declared family and base digit `i` there is a stored
digit table `stored d g` of committed data `d` at record `g` such that:

* a stored table that is the indicator of a value is a digit that sets at most one committed
  indicator: the value-zero entry is one plus the sum of the cells, since an affine digit read is
  $c_0 + \sum_v (c_v + c_0)\,x_v$ over the committed cells $x_v$
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-74`);
* at every port points `q`, live record and draw, the base pairs of draw index `index family i`
  give $D(u)\,\bar D(u)$ at $u$ = `q.aRam ∘ chunk family i`: the direct read
  $\sum_v \mathrm{eq}(u, v)\, s_v$ and the mirrored read
  $\sum_v \mathrm{eq}(u, v \oplus (2^w - 1))\, s_v$ of the stored table. Rust reads the direct
  digit with the equality weights of the chunk coordinates and the mirrored digit at the
  reflected value (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:495-526`), each
  product with coefficient $\beta_u$ (lines 345-371). -/
def ZicclsmBasePairsRead : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∀ i < (straddleDigitWidths adm.layout.logKRam).length,
      ∃ stored : O.Data → ℕ → Fin (2 ^ zicclsmBaseWidth adm i) → F128,
        (∀ d g, g < (adm.census family).live →
          (∃ value < 2 ^ zicclsmBaseWidth adm i,
            ∀ entry, stored d g entry = if entry.val = value then 1 else 0) →
          straddleDigitCount
            (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g)
            .base i (zicclsmBaseWidth adm i) ≤ 1) ∧
        ∀ (q : ZicclsmPortPoints admitted) (d : O.Data)
          (g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1)),
          g.val < (adm.census family).live → ∀ c : DrawIndex adm.occupancy counts → F128,
            ((G.shape (adm.occupancy.familySlot family h)).basePairs.map fun e =>
                if e.1.val = index family i then
                  eval c (table.affine q (adm.occupancy.familySlot family h) e.2.1 d 0 g) *
                    eval c (table.affine q (adm.occupancy.familySlot family h) e.2.2 d 0 g)
                else 0).sum =
              storedRead (cubeWeight (q.aRam ∘ chunk family i)) (stored d g.val) *
                storedRead (fun value => cubeWeight (q.aRam ∘ chunk family i)
                  (value ^^^ (2 ^ zicclsmBaseWidth adm i - 1))) (stored d g.val)

variable {adm pubOf G table view index chunk}

/-- **Distinct chunk coordinates reach every point**: if the chunk coordinates `chunk` are
distinct coordinates of $a_{\mathrm{ram}}$, every point of the chunk's width is the chunk of the
address point of some port points. -/
theorem surjective_aRam_comp {w : ℕ} {chunk : Fin w → Fin admitted.logKRam}
    (hinj : Function.Injective chunk) :
    Function.Surjective fun q : ZicclsmPortPoints admitted => q.aRam ∘ chunk :=
  fun u => ⟨{ (default : ZicclsmPortPoints admitted) with aRam := Function.extend chunk u 0 },
    funext fun i => hinj.extend_apply u 0 i⟩

/-- **The targets at the address point and the base pairs give the mirror reads.** If the public
base targets are the mirror targets at the chunk coordinates of $a_{\mathrm{ram}}$
(`ZicclsmBaseTargetsAtAram`), the base pairs are the direct and mirrored digit reads there
(`ZicclsmBasePairsRead`), and each digit's chunk coordinates are distinct
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:516` reads them with
`chunk.point(point)`), then `PortOneHot` reads the mirror residual of each base digit at
coordinates that the port points range over: in characteristic two the pairs plus the target
are $D(u)\,\bar D(u) - \prod_h u_h (1 + u_h)$ (`eval_mirrorResidual`). -/
theorem zicclsmBaseMirrorReads_of_targets
    (targets : ZicclsmBaseTargetsAtAram adm pubOf index chunk)
    (pairs : ZicclsmBasePairsRead adm G table view index chunk)
    (hinj : ∀ family i, Function.Injective (chunk family i)) :
    ZicclsmBaseMirrorReads adm pubOf G table view := by
  intro family h i hi
  obtain ⟨stored, hcount, hpairs⟩ := pairs family h i hi
  refine ⟨index family i, fun q => q.aRam ∘ chunk family i, stored,
    surjective_aRam_comp (hinj family i), hcount, fun p q d g hg c => ?_⟩
  rw [hpairs q d g hg c, targets family h i hi p q, eval_mirrorResidual, CharTwo.sub_eq_add]

/-- **The targets at the address point make the base digits one-hot**: with the census tiles,
`zicclsmBaseMirrorReads_of_targets` and `zicclsmBaseOneHotRead_of_mirrorReads` give one-hot base
digits from the port claims at every port point. -/
theorem zicclsmBaseOneHotRead_of_targets
    (targets : ZicclsmBaseTargetsAtAram adm pubOf index chunk)
    (pairs : ZicclsmBasePairsRead adm G table view index chunk)
    (hinj : ∀ family i, Function.Injective (chunk family i))
    (htile : ∀ p q, PortTilesLive adm (pubOf p q)) :
    ZicclsmBaseOneHotRead adm pubOf G table view :=
  zicclsmBaseOneHotRead_of_mirrorReads (zicclsmBaseMirrorReads_of_targets targets pairs hinj)
    htile

end BinaryJoltQed.Piop.Stages
