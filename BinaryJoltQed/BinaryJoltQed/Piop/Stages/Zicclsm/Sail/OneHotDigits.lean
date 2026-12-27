import BinaryJoltQed.Piop.Binary.Proofs.MirrorDigit
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Drawn
import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Tiles

/-!
# One-hot base digits from the mirror check

The `OneHot` and `PortOneHot` members of a straddle port carry the mirror certificates of the
cycle and base pointers: for each certified chunk, the product of the direct read $D$ and the
mirrored read $\bar D$ of the digit, minus the public target $\prod_h u_h (1 + u_h)$, at the
point $u$ of the chunk's coordinates
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-371`, the reads and the target at
lines 495-526).

A check at one point does not make a digit one-hot. The digit of width two whose values $0$ and
$2$ are both set passes it at every point whose first coordinate is $0$
(`mirrorCounterDigit_mirror_holds`), and a digit that is not one-hot passes it on the zeros of
its residual, at most $2w q^{w-1}$ of the $q^w$ points but not none
(`Binary.card_mirrorHolds_le`). The tail's input claims fix the router data and quantify over
the port points, so they give the check at every point only for a digit whose coordinates the
port points range over.

The base certificate of `PortOneHot` is read at the address point $a_{\mathrm{ram}}$, one of
the port points (`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:229-240`). A
digit whose residual vanishes at every point is one-hot
(`oneHot_of_mirrorResidual_eval_eq_zero`), so the claims at every port point make the base
digits one-hot once the member reads the residual of each base digit at coordinates that the port
points range over (`ZicclsmBaseMirrorReads`). The base word bound needs only the base digits.

## The cycle digits

The decoding of the port writes needs one-hot cycle digits: the `PortWrite` sum reads the cycle of
each write through the record's cycle digits at $r_5 = j$, so a cycle digit with two set indicators
writes at two cycles (`ZicclsmPortWritesDecodedFit`). Rust's `OneHot` member checks the mirror
certificate of the cycle pointer (`crates/binary-jolt-verifier/src/stages/link/record.rs:310-328`),
built at the point $r_3$ that ends the router's cycle rounds and batched over the records by the
link draw $u_P$ (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:145-169`). The
tail's input claims quantify over the port points ($a_{\mathrm{ram}}$, $p$, $r_4$, $r_5$,
$\gamma_{\mathrm{mem}}$) at one router data, and $r_3$ and $u_P$ are router data, so the claims give
the cycle check at the drawn points only. One-hot cycle digits therefore cost soundness error that
the stage's error bound (`rv64iZicclsmStage_errBound`) does not yet charge. A cycle digit that is
not one-hot has a nonzero mirror residual of degree at most two in each coordinate, so it vanishes
at the drawn $r_3$ with probability at most $2/|F|$ for each round of `router.cycles` that fixes one
of the digit's coordinates (`Binary.card_mirrorHolds_le`); the batch over records adds the term of
the link draw $u_P$, and the batch over digits with the mirror coefficients, drawn after $r_3$ with
the port draws (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:261-266`), adds
$1/|F|$. The first terms belong to the rounds of `router.cycles` in the front chain's bound, the
last to the port draw of `reduce.cycles`.

## Main definitions

* `StraddleBaseDigitsOneHot`: the base digits of every live record are one-hot.
* `ZicclsmBaseMirrorReads`: `PortOneHot` reads, at each live record, the mirror residual of each
  base digit at coordinates of the port points (unproved).
* `ZicclsmBaseOneHotRead`: the port claims at every port point make the base digits one-hot.
* `StraddleBaseDigitsOneHotAll`, `StraddleBaseDeadZero`: the base digits of every record are
  one-hot, and those of the dead records blank; the round-by-round claims that replace the
  claims at every port point.

## Main statements

* `mirrorCounterDigit_mirror_holds`: a digit with two set values that passes the mirror check
  at a point.
* `oneHot_of_mirrorResidual_eval_eq_zero`: a digit whose mirror residual vanishes at every point
  is one-hot.
* `StraddlePort.portOneHot_coeff_eq_zero`: a vanishing `PortOneHot` gap gives, at each live
  record, the mirror check of each draw coefficient.
* `zicclsmBaseOneHotRead_of_mirrorReads`: the mirror reads and the census tiles give
  `ZicclsmBaseOneHotRead`.
* `straddleBaseDigitsOneHot_of_all`: one-hot base digits at every record are one-hot at the live
  ones.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Binary
open BinaryJoltQed.Verifier.Transcript (F128)
open Integer (cubeWeight)

/-! ## A check at one point does not make a digit one-hot -/

/-- **A digit of width two with two set values**: the stored indicators of values $0$ and $2$
are one, the others zero. -/
def mirrorCounterDigit : Fin (2 ^ 2) → F128 :=
  fun value => if value.val = 0 ∨ value.val = 2 then 1 else 0

/-- The digit `mirrorCounterDigit` is not the indicator of any value. -/
theorem mirrorCounterDigit_not_oneHot :
    ¬ ∃ value < 2 ^ 2, ∀ entry,
      mirrorCounterDigit entry = if entry.val = value then 1 else 0 := by
  rintro ⟨value, -, h⟩
  have h0 := (h 0).symm.trans (ite_eq_left (Or.inl rfl))
  have h2 := (h ⟨2, by decide⟩).symm.trans (ite_eq_left (Or.inr rfl))
  rcases eq_or_ne (0 : Fin (2 ^ 2)).val value with hv | hv
  · rw [ite_eq_right fun e => absurd (e.trans hv.symm) (by decide)] at h2
    exact zero_ne_one h2
  · rw [ite_eq_right hv] at h0
    exact zero_ne_one h0

/-- The equality weight of an odd index vanishes at a point whose first coordinate is zero. -/
theorem cubeWeight_odd_eq_zero {width : ℕ} (point : Fin (width + 1) → F128) (h0 : point 0 = 0)
    {index : ℕ} (hodd : index % 2 = 1) : cubeWeight point index = 0 :=
  Finset.prod_eq_zero (Finset.mem_univ 0) (by
    rw [ite_eq_left (by rw [Fin.val_zero, Nat.testBit_zero, hodd]; rfl), h0])

/-- **The digit `mirrorCounterDigit` passes the mirror check at every point with first coordinate
zero**: there the mirrored read $\bar D$ and the target are both zero, since each set value
$v \in \{0, 2\}$ has odd reflection $v \oplus 3$. So the mirror check at one point, which is
what a member's claim at one router data and one port point gives, does not make a digit
one-hot. -/
theorem mirrorCounterDigit_mirror_holds (point : Fin 2 → F128) (h0 : point 0 = 0) :
    storedRead (cubeWeight point) mirrorCounterDigit *
        storedRead (fun value => cubeWeight point (value ^^^ (2 ^ 2 - 1))) mirrorCounterDigit =
      Protocol.mirrorTarget point := by
  have hMirror : storedRead (fun value => cubeWeight point (value ^^^ (2 ^ 2 - 1)))
      mirrorCounterDigit = 0 := by
    refine Finset.sum_eq_zero fun value _ => ?_
    unfold mirrorCounterDigit
    split_ifs with hv
    · rcases hv with hv | hv <;>
        (rw [hv]; beta_reduce; rw [cubeWeight_odd_eq_zero point h0 (by decide), zero_mul])
    · exact mul_zero _
  rw [hMirror, mul_zero, Protocol.mirrorTarget, Fin.prod_univ_two, h0, zero_mul, zero_mul]

/-! ## The mirror check at every point -/

/-- **A digit whose mirror residual vanishes at every point is one-hot.** The residual has degree
at most two in each coordinate (`OneHotMirror.degreeOf_mirrorResidual_le`) and the field has
$2^{128}$ elements, so a residual that vanishes on the whole cube $\mathbb{F}^w$ is the zero
polynomial (Mathlib's `MvPolynomial.eq_zero_of_eval_zero_at_prod_finset`), which only a one-hot
digit has (`Binary.mirrorResidual_ne_zero`). -/
theorem oneHot_of_mirrorResidual_eval_eq_zero {width : ℕ} (stored : Fin (2 ^ width) → F128)
    (h : ∀ point : Fin width → F128,
      eval point (OneHotMirror.mirrorResidual (digitTable stored)) = 0) :
    ∃ value < 2 ^ width, ∀ entry, stored entry = if entry.val = value then 1 else 0 := by
  by_contra hNot
  refine mirrorResidual_ne_zero stored hNot (eq_zero_of_eval_zero_at_prod_finset _
    (fun _ => Finset.univ) (fun i => ?_) fun point _ => h point)
  rw [Finset.card_univ, show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128]
  exact (OneHotMirror.degreeOf_mirrorResidual_le _ i).trans_lt (by norm_num)

/-! ## The per-record identity of `PortOneHot` -/

namespace StraddlePort

open BinaryJoltQed.Protocol

variable {occ : ZicclsmOccupancy} {counts : DrawCounts}

/-- **The draw that reads base coefficient `j` of `PortOneHot` at record `g`**: every record
point $\tau_P$ at the bits of `g`, every base mirror coefficient of index `j` at one, and every
other parameter at zero. -/
def oneHotDraw (g j : ℕ) (x : DrawIndex occ counts) : F128 :=
  Sum.elim (fun _ => 0) (Sum.elim (fun _ => 0) (Sum.elim
    (fun i => if g.testBit i.val then 1 else 0) (Sum.elim (fun _ => 0)
      (fun k => if k.val = j then 1 else 0)))) x.2

theorem oneHotDraw_baseIdx (g j : ℕ) (s : OccupiedSlot occ) (k : Fin (counts.base s.1)) :
    oneHotDraw g j (baseIdx s k) = if k.val = j then 1 else 0 :=
  rfl

/-- A term with $\mathrm{eq}(\tau_P, g)$, summed over the cube at `oneHotDraw g j`, is its
coefficient times its columns at `g`. -/
theorem cubeSum_oneHot_term {Field P : Type} (s : OccupiedSlot occ)
    (t : ProductTerm P (DrawIndex occ counts) Field (occ.dim s.1) false) (ht : t.tau = true)
    (p : P) (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128)
    (g : Fin (2 ^ occ.dim s.1)) (j : ℕ) :
    Hosted.cubeSum (t.poly p tab (tauIdx s) (oneHotDraw g.val j)) =
      eval (oneHotDraw g.val j) (t.coef p) *
        (t.factors.map fun col => eval (bits g) (col.poly p tab)).prod := by
  obtain ⟨a, ha, tau, fs⟩ := t
  cases ht
  have hτ : (fun i => oneHotDraw (occ := occ) (counts := counts) g.val j (tauIdx s i)) = bits g :=
    rfl
  simp only [ProductTerm.poly, Bool.cond_true, hτ]
  rw [cubeSum_C_mul_eqColumn_mul, map_list_prod, List.map_map]
  rfl

/-- The terms of `PortOneHot`: the base pairs, the public targets, and the padding pair. -/
theorem relation_portOneHot_terms {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1)) :
    (relation s G .portOneHot).terms =
      G.basePairs.map (fun q => drawTerm (fun _ => X (baseIdx s q.1))
          (fun _ => (totalDegree_X _).le) true [.read q.2.1, .read q.2.2]) ++
        drawTerm (fun p => linearForm (p.baseTargets.map fun q => (baseIdx s q.1, q.2)))
          (fun _ => totalDegree_linearForm_le _) true [] ::
        G.basePadding.toList.flatMap fun g =>
          [constTerm (fun _ => 1) true [.read g],
            constTerm (fun _ => 1) true [.read g, .pub Publics.tile]] :=
  rfl

/-- The target of `PortOneHot` is zero. -/
theorem relation_portOneHot_target {Field : Type} (s : OccupiedSlot occ)
    (G : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1)) :
    (relation s G .portOneHot).target p = 0 :=
  rfl

variable {Field : Type} (s : OccupiedSlot occ)
  (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tab : Field → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128) (g : Fin (2 ^ occ.dim s.1))
  (j : ℕ)

/-- A base pair of draw index `k`, summed at `oneHotDraw g j`, is $A(g) \bar A(g)$ when
`k = j` and zero otherwise. -/
theorem cubeSum_oneHot_pair (k : Fin (counts.base s.1)) (A A' : Field) :
    Hosted.cubeSum ((drawTerm (ℓ := false) (fun _ => X (baseIdx s k))
        (fun _ => (totalDegree_X _).le) true [.read A, .read A']).poly p tab (tauIdx s)
        (oneHotDraw g.val j)) = if k.val = j then tab A 0 g * tab A' 0 g else 0 := by
  rw [cubeSum_oneHot_term s (drawTerm (fun _ => X (baseIdx s k)) (fun _ => (totalDegree_X _).le)
    true [.read A, .read A']) rfl p tab g j]
  simp only [drawTerm, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, Column.poly,
    eval_rename_onePart_bits, eval_X, oneHotDraw_baseIdx, mul_one]
  split_ifs <;> simp

/-- The public targets, summed at `oneHotDraw g j`, are the targets of index `j`. -/
theorem cubeSum_oneHot_targets :
    Hosted.cubeSum ((drawTerm (ℓ := false) (Field := Field)
        (fun p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1) =>
          linearForm (p.baseTargets.map fun q => (baseIdx s q.1, q.2)))
        (fun _ => totalDegree_linearForm_le _) true []).poly p tab (tauIdx s)
        (oneHotDraw g.val j)) =
      (p.baseTargets.map fun e => if e.1.val = j then e.2 else 0).sum := by
  rw [cubeSum_oneHot_term s (drawTerm _ (fun _ => totalDegree_linearForm_le _) true []) rfl p tab
    g j]
  simp only [drawTerm, List.map_nil, List.prod_nil, mul_one, linearForm, map_list_sum,
    List.map_map]
  refine congrArg List.sum (List.map_congr_left fun e _ => ?_)
  simp only [Function.comp_apply, map_mul, eval_C, eval_X, oneHotDraw_baseIdx]
  split_ifs <;> simp

/-- The padding terms, summed at `oneHotDraw g j`, cancel at a record whose tile is one:
$G + G \cdot 1 = 0$ in characteristic two. -/
theorem cubeSum_oneHot_padding (htile : p.tile g = 1) (pad : Option Field) :
    ((pad.toList.flatMap fun f =>
        [constTerm (D := DrawIndex occ counts) (fun _ => (1 : F128)) true
            [(Column.read f : Column (Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
              Field (occ.dim s.1) false)],
          constTerm (fun _ => 1) true [.read f, .pub Publics.tile]]).map fun t =>
      Hosted.cubeSum (t.poly p tab (tauIdx s) (oneHotDraw g.val j))).sum = 0 := by
  cases pad with
  | none => rfl
  | some f =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    rw [cubeSum_oneHot_term s (constTerm (fun _ => 1) true [.read f]) rfl p tab g j,
      cubeSum_oneHot_term s (constTerm (fun _ => 1) true [.read f, .pub Publics.tile]) rfl p tab
        g j]
    simp only [constTerm, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil,
      Column.poly, eval_rename_onePart_bits, eval_C, htile, mul_one, one_mul]
    exact CharTwo.add_self_eq_zero _

/-- **A vanishing `PortOneHot` sum at `oneHotDraw g j` is the mirror check of coefficient `j` at
a selected record `g`**: the products $A \bar A$ of the base pairs of draw index `j` plus the
public targets of index `j` are zero, since the padding terms cancel where the tile is one. -/
theorem portOneHot_coeff_eq_zero (G : Shape Field (counts.cycle s.1) (counts.base s.1))
    (htile : p.tile g = 1)
    (h : Hosted.cubeSum ((relation s G .portOneHot).poly p tab (tauIdx s) (oneHotDraw g.val j))
      = 0) :
    (G.basePairs.map fun e => if e.1.val = j then tab e.2.1 0 g * tab e.2.2 0 g else 0).sum +
      (p.baseTargets.map fun e => if e.1.val = j then e.2 else 0).sum = 0 := by
  rw [MemberProducts.poly, cubeSum_list_sum, List.map_map, relation_portOneHot_terms,
    List.map_append, List.sum_append, List.map_cons, List.sum_cons] at h
  refine Eq.trans ?_ h
  congr 1
  · rw [List.map_map]
    exact congrArg List.sum (List.map_congr_left fun e _ =>
      (cubeSum_oneHot_pair s p tab g j e.1 e.2.1 e.2.2).symm)
  · rw [← add_zero (List.sum _)]
    congr 1
    · exact (cubeSum_oneHot_targets s p tab g j).symm
    · exact (cubeSum_oneHot_padding s p tab g j htile G.basePadding).symm

end StraddlePort

open StraddlePort

/-! ## The base digits from the port claims -/

variable (adm : ZicclsmAdmitted) {O : OracleBundle}

/-- **The base digits of every live record are one-hot**: every digit of the base pointer of a
live rank of a declared family sets at most one indicator. It is the base half of
`StraddleDigitsOneHot`, the half that the base word bound reads. -/
def StraddleBaseDigitsOneHot (view : TableView adm.layout O) (d : O.Data) : Prop :=
  ∀ family m, adm.occupancy.records family = some m → ∀ g < (adm.census family).live,
    PointerOneHot (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g)
      .base (straddleDigitWidths adm.layout.logKRam)

/-- The width of base digit `i`. -/
abbrev zicclsmBaseWidth (i : ℕ) : ℕ :=
  (straddleDigitWidths adm.layout.logKRam).getD i 0

variable {admitted : MemoryView} {PortIn : Type} {counts : DrawCounts}
  (pubOf : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry adm.occupancy counts) (table : G.DrawnTables O (ZicclsmPortPoints admitted))
  (view : TableView adm.layout O)

/-- **`PortOneHot` reads the mirror residual of each base digit** (unproved; the Lean model of
the pointer plan does not exist yet). For every declared family and every base digit `i` there
are a draw index `j`, coordinates `coord q` of the port points, and the digit's stored table
`stored d g` of committed data `d` at record `g`, such that:

* every point of the digit's width is `coord q` for some port points `q`: the coordinates are
  the digit's chunk of the address point $a_{\mathrm{ram}}$, at which the base certificate is
  built (`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:229-240`, the chunk
  coordinates `chunk.point(point)` at
  `crates/binary-jolt-verifier/src/stages/link/pointer.rs:516`);
* a stored table that is the indicator of a value is a digit that sets at most one committed
  indicator: the value-zero entry is one plus the sum of the cells, since an affine digit read
  is $c_0 + \sum_v (c_v + c_0)\,x_v$ over the committed cells $x_v$
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:66-74`);
* at every live record and every draw, the base pairs of index `j` give $D \bar D$ and the public
  targets of index `j` give $\prod_h u_h (1 + u_h)$ at $u = $ `coord q`, so their sum is the
  digit's mirror residual in characteristic two. Rust reads the direct read with the equality
  weights of the chunk coordinates and the mirrored read at the reflected value, and adds
  $\beta_u \cdot$ `mirror_target` of the chunk coordinates
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:495-526`), each product with
  coefficient $\beta_u$ (lines 345-371); `PortOneHot` emits one certificate per port
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:285-355`).

The model's fixed public data (`zicclsmFixedPublics`) take the base targets from the router data
alone, while Rust computes them at $a_{\mathrm{ram}}$ (`pointer.rs:516`), so the third condition
does not hold for them. `zicclsmBaseMirrorReads_of_targets` splits the property into the public
targets at $a_{\mathrm{ram}}$ and the base pairs reading the digits there. -/
def ZicclsmBaseMirrorReads : Prop :=
  ∀ family (h : (adm.occupancy.records family).isSome = true),
    ∀ i < (straddleDigitWidths adm.layout.logKRam).length,
      ∃ (j : ℕ) (coord : ZicclsmPortPoints admitted → Fin (zicclsmBaseWidth adm i) → F128)
        (stored : O.Data → ℕ → Fin (2 ^ zicclsmBaseWidth adm i) → F128),
        Function.Surjective coord ∧
        (∀ d g, g < (adm.census family).live →
          (∃ value < 2 ^ zicclsmBaseWidth adm i,
            ∀ entry, stored d g entry = if entry.val = value then 1 else 0) →
          straddleDigitCount
            (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g)
            .base i (zicclsmBaseWidth adm i) ≤ 1) ∧
        ∀ (p : PortIn) (q : ZicclsmPortPoints admitted) (d : O.Data)
          (g : Fin (2 ^ adm.occupancy.dim (adm.occupancy.familySlot family h).1)),
          g.val < (adm.census family).live → ∀ c : DrawIndex adm.occupancy counts → F128,
            ((G.shape (adm.occupancy.familySlot family h)).basePairs.map fun e =>
                if e.1.val = j then
                  eval c (table.affine q (adm.occupancy.familySlot family h) e.2.1 d 0 g) *
                    eval c (table.affine q (adm.occupancy.familySlot family h) e.2.2 d 0 g)
                else 0).sum +
              ((pubOf p q (adm.occupancy.familySlot family h)).baseTargets.map fun e =>
                if e.1.val = j then e.2 else 0).sum =
            eval (coord q) (OneHotMirror.mirrorResidual (digitTable (stored d g.val)))

/-- **The port claims at every port point make the base digits one-hot**: whenever the gaps of
the port members that read no port value vanish at router data `p` and at every port point
(`ZicclsmRouterPortClaims`, the form in which the tail's input claims state them), the base
digits of every live record are one-hot. `zicclsmBaseOneHotRead_of_mirrorReads` derives it from
`ZicclsmBaseMirrorReads`. -/
def ZicclsmBaseOneHotRead : Prop :=
  ∀ p d, (∀ q, ZicclsmRouterPortClaims pubOf G table p q d) →
    StraddleBaseDigitsOneHot adm view d

variable {adm pubOf G table view}

/-- **The mirror reads make the base digits one-hot.** Fix a live record and a base digit. At
every point $u$ of the digit's width, take port points `q` with `coord q = u`; the `PortOneHot`
claim at `q`, read at `oneHotDraw` (`portOneHot_coeff_eq_zero`), with the census tile one at the
live record, says that the digit's mirror residual vanishes at $u$. So it vanishes everywhere,
the stored table is an indicator (`oneHot_of_mirrorResidual_eval_eq_zero`), and the digit sets
at most one indicator. -/
theorem zicclsmBaseOneHotRead_of_mirrorReads (reads : ZicclsmBaseMirrorReads adm pubOf G table view)
    (htile : ∀ p q, PortTilesLive adm (pubOf p q)) :
    ZicclsmBaseOneHotRead adm pubOf G table view := by
  intro p d claims family m hm g hg i hi
  have hs : (adm.occupancy.records family).isSome = true := by rw [hm]; rfl
  have hlt : g < 2 ^ adm.occupancy.dim (adm.occupancy.familySlot family hs).1 := by
    rw [adm.occupancy.dim_familySlot hm]
    exact hg.trans_le ((adm.ranks_le family m hm).1.trans (adm.ranks_le family m hm).2)
  obtain ⟨j, coord, stored, hsurj, hcount, hres⟩ := reads family hs i hi
  refine hcount d g hg (oneHot_of_mirrorResidual_eval_eq_zero _ fun u => ?_)
  obtain ⟨q, rfl⟩ := hsurj u
  let s := adm.occupancy.familySlot family hs
  let c : DrawIndex adm.occupancy counts → F128 := oneHotDraw g j
  have gap : (relation s (G.shape s) .portOneHot).gapDrawn (pubOf p q s)
      (fun f => table.affine q s f d) (tauIdx s) = 0 :=
    claims q ⟨(familySlotBit family, .portOneHot), s.2, rfl⟩ nofun nofun
  have e := MemberProducts.eval_gapDrawn (relation s (G.shape s) .portOneHot) (pubOf p q s)
    (fun f => table.affine q s f d) (tauIdx s) c
  rw [gap, map_zero, relation_portOneHot_target, map_zero, zero_sub, eq_comm, neg_eq_zero] at e
  have htl : (pubOf p q s).tile ⟨g, hlt⟩ = 1 := by
    rw [htile p q family hs]
    simp only [liveTile, hg, ↓reduceIte]
  exact (hres p q d ⟨g, hlt⟩ hg c).symm.trans
    (portOneHot_coeff_eq_zero s (pubOf p q s) (fun f i k => eval c (table.affine q s f d i k))
      ⟨g, hlt⟩ j (G.shape s) htl e)

/-! ## The one-hot claims on the base digits of every record -/

/-- **The base digits of every record are one-hot**: at every record $g < 2^m$ of a declared
family of record dimension $m$, live or dead, every digit of the base pointer sets at most one
indicator. The `PortOneHot` member checks the mirror certificate of the base pointer over the whole
record cube (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:285-355`), with the
digit reads at the address point $a_{\mathrm{ram}}$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:495-528`). -/
def StraddleBaseDigitsOneHotAll (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
    (d : O.Data) : Prop :=
  ∀ family m, adm.occupancy.records family = some m → ∀ g < 2 ^ m,
    PointerOneHot (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g)
      .base (straddleDigitWidths adm.layout.logKRam)

/-- **Every base digit of every dead record is blank**: at every record $L \le g < 2^m$ of a
declared family with live count $L$, no base digit sets an indicator. `PortOneHot` reads the
unused-pointer read of each base digit, the sum of its stored cells, at the dead records
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`). -/
def StraddleBaseDeadZero (adm : ZicclsmAdmitted) (view : TableView adm.layout O)
    (d : O.Data) : Prop :=
  ∀ family m, adm.occupancy.records family = some m → ∀ g, (adm.census family).live ≤ g →
    g < 2 ^ m → ∀ i < (straddleDigitWidths adm.layout.logKRam).length,
      straddleDigitCount (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d
        family g) .base i (zicclsmBaseWidth adm i) = 0

/-- **One-hot base digits at every record are one-hot at the live records**: the live count is at
most $2^m$ (`ZicclsmAdmitted.ranks_le`). -/
theorem straddleBaseDigitsOneHot_of_all {adm : ZicclsmAdmitted} {view : TableView adm.layout O}
    {d : O.Data} (h : StraddleBaseDigitsOneHotAll adm view d) :
    StraddleBaseDigitsOneHot adm view d :=
  fun family m hm g hg =>
    h family m hm g (hg.trans_le ((adm.ranks_le family m hm).1.trans (adm.ranks_le family m hm).2))

end BinaryJoltQed.Piop.Stages
