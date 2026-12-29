import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Decoded

/-!
# The members that read no port value read no port point

The link members, `OneHot`, `PortBounds` and `PortOneHot` of a family read neither the pushed
weights nor the cycle chunks at `r_4` and `r_5`: Rust builds them from the cycle chunks at the
link point `u`, the mirrors, the padding, the base read, the carries and the heads
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:51-127`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:236-354`). With the
equality-kernel port tables (`zicclsmKernelTable`), whose quiet fields read no batch point, their
claims therefore do not depend on the port points (`ZicclsmRouterReadsNoPoints`). This covers the
linear chunk tables of `zicclsmChunkCells` and the decoded tables `zicclsmDecodedTable`.

## Main statements

* `MemberProducts.gap_congr`: a member's gap depends on the public data only through its
  target, coefficients and public columns, and on the tables only at the fields it reads.
* `relation_pushed_agrees`: the members other than `PortAccess` and `PortWrite` do not read the
  pushed weights.
* `zicclsmRouterReadsNoPoints_kernel`: `ZicclsmRouterReadsNoPoints` for the equality-kernel port
  tables, with the corollaries `zicclsmRouterReadsNoPoints_chunks` for the linear chunk tables and
  `zicclsmRouterReadsNoPoints_decoded` for the decoded tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

namespace StraddlePort

section Congr

variable {P Draw Field : Type} {n : ℕ} {ℓ : Bool}

/-- **The column reads the public data `p` and `p'` alike.** Committed columns read none. -/
def Column.PubAgrees (p p' : P) : {ℓ : Bool} → Column P Field n ℓ → Prop
  | _, .mask t => t p = t p'
  | _, .pub t => t p = t p'
  | _, .pubLane t => t p = t p'
  | _, .read _ => True
  | _, .readLane _ => True

/-- A column reads the public data only through its table and the tables only at the fields it
reads. -/
theorem Column.poly_congr {S : Field → Prop} {p p' : P}
    {tab tab' : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128}
    (htab : ∀ f, S f → tab f = tab' f) (c : Column P Field n ℓ) (hp : c.PubAgrees p p')
    (hc : c.ReadsWithin S) : c.poly p tab = c.poly p' tab' := by
  cases c with
  | mask t => exact congrArg (fun u => rename _ (MLE (onePart u))) hp
  | pub t => exact congrArg (fun u => rename _ (MLE (onePart u))) hp
  | pubLane t => exact congrArg (fun u => rename _ (MLE (twoPart u))) hp
  | read f => simp only [Column.poly, htab f hc]
  | readLane f => simp only [Column.poly, htab f hc]

/-- **A member's gap reads the public data through its target, coefficients and public columns,
and the tables only at the fields its columns read.** -/
theorem MemberProducts.gap_congr (M : MemberProducts P Draw Field n ℓ) (τ : Fin n → Draw)
    {p p' : P} {S : Field → Prop} {tab tab' : Field → Fin (2 ^ 1) → Fin (2 ^ n) → F128}
    (htab : ∀ f, S f → tab f = tab' f) (htarget : M.target p = M.target p')
    (hpub : ∀ t ∈ M.terms, t.coef p = t.coef p' ∧ ∀ c ∈ t.factors, c.PubAgrees p p')
    (hreads : ∀ t ∈ M.terms, ∀ c ∈ t.factors, c.ReadsWithin S) :
    M.gap p tab τ = M.gap p' tab' τ := by
  unfold MemberProducts.gap
  rw [htarget]
  refine congrArg (_ - ·) (congrArg List.sum (List.map_congr_left fun t ht => ?_))
  unfold ProductTerm.sumPoly
  rw [(hpub t ht).1, List.map_congr_left fun c hc =>
    Column.poly_congr htab c ((hpub t ht).2 c hc) (hreads t ht c hc)]

end Congr

variable {occ : ZicclsmOccupancy} {counts : DrawCounts} {Field : Type}

/-- **The members other than `PortAccess` and `PortWrite` do not read the pushed weights**: their
targets, coefficients and public columns are unchanged when the pushed weights change. -/
theorem relation_pushed_agrees (s : OccupiedSlot occ)
    (Sh : Shape Field (counts.cycle s.1) (counts.base s.1))
    (p : Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
    (x : Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) → F128) {r : Relation}
    (h₁ : r ≠ .portAccess) (h₂ : r ≠ .portWrite) :
    (relation s Sh r).target { p with pushed := x } = (relation s Sh r).target p ∧
      ∀ t ∈ (relation s Sh r).terms, t.coef { p with pushed := x } = t.coef p ∧
        ∀ c ∈ t.factors, c.PubAgrees { p with pushed := x } p := by
  cases r
  case portAccess => exact absurd rfl h₁
  case portWrite => exact absurd rfl h₂
  all_goals
    refine ⟨rfl, ?_⟩
    simp only [relation, constTerm, drawTerm, reads, Relation.lanes, Column.PubAgrees,
      List.forall_mem_cons, List.forall_mem_append, List.forall_mem_map, List.forall_mem_flatMap,
      List.not_mem_nil, false_implies, implies_true, and_self]

end StraddlePort

variable {O : OracleBundle} {admitted : MemoryView} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  (view : TableView admitted O) (G : Geometry occ counts) (C : ZicclsmChunkReads G admitted.logT)
  (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  {PortIn : Type}
  (base : PortIn → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (pushW : PortIn → (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ admitted.logKRam) → F128)

variable (val : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ 1) →
    Fin (2 ^ occ.dim s.1) → O.Data → Fin (2 ^ C.width s f) → F128)

/-- The table of a field that reads no batch point does not depend on the port points. -/
theorem zicclsmKernelTable_quiet {s : OccupiedSlot occ} {f : G.Field s}
    (hf : C.side s f = .quiet) (q q' : ZicclsmPortPoints admitted) (d : O.Data) :
    zicclsmKernelTable G C val q s f d = zicclsmKernelTable G C val q' s f d := by
  funext i k
  simp only [zicclsmKernelTable, hf, ZicclsmCycleSide.point]

/-- **The members that read no port value read no port point**, for the equality-kernel port
tables of any chunk values: their gaps at the port points `q` are those at the default points, as
they read no pushed weight (`relation_pushed_agrees`) and only quiet fields
(`ZicclsmChunkReads.router_quiet`). -/
theorem zicclsmRouterReadsNoPoints_kernel :
    ZicclsmRouterReadsNoPoints (zicclsmChunkPublics base pushW) G
      (Geometry.DrawnTables.ofTable G (zicclsmKernelTable G C val)) := by
  intro r q q' d hq m h₁ h₂
  refine (G.gapDrawn_ofTable _ q' m _ d).trans ?_
  have key (q₁ : ZicclsmPortPoints admitted) :
      (G.products m).gap (zicclsmChunkPublics base pushW r q₁ m.slot)
          (fun f => zicclsmKernelTable G C val q₁ m.slot f d) (tauIdx m.slot) =
        (G.products m).gap (base r m.slot)
          (fun f => zicclsmKernelTable G C val default m.slot f d) (tauIdx m.slot) := by
    have h := relation_pushed_agrees m.slot (G.shape m.slot) (base r m.slot)
      (fun i k => mleAt q₁.aRam (pushW r m.slot i k)) h₁ h₂
    exact MemberProducts.gap_congr _ _
      (fun f hf => zicclsmKernelTable_quiet G C val hf q₁ default d) h.1 h.2
      (C.router_quiet m h₁ h₂)
  rw [key q', ← key q]
  exact (G.gapDrawn_ofTable _ q m _ d).symm.trans (hq m h₁ h₂)

/-- **The members that read no port value read no port point**, for the linear chunk tables of
`zicclsmChunkCells` (`zicclsmChunkTable_eq_kernel`). -/
theorem zicclsmRouterReadsNoPoints_chunks :
    ZicclsmRouterReadsNoPoints (zicclsmChunkPublics base pushW) G
      (Geometry.DrawnTables.ofTable G
        (zicclsmPortTable view G (zicclsmChunkCells view G C ω))) := by
  rw [zicclsmChunkTable_eq_kernel]
  exact zicclsmRouterReadsNoPoints_kernel G C base pushW _

/-- **The members that read no port value read no port point**, for the decoded tables
`zicclsmDecodedTable` of an affine layout. -/
theorem zicclsmRouterReadsNoPoints_decoded :
    ZicclsmRouterReadsNoPoints (zicclsmChunkPublics base pushW) G
      (Geometry.DrawnTables.ofTable G (zicclsmDecodedTable view G C ω)) :=
  zicclsmRouterReadsNoPoints_kernel G C base pushW _

end BinaryJoltQed.Piop.Stages
