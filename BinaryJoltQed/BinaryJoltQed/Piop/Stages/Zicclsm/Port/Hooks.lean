import BinaryJoltQed.Piop.Stages.Zicclsm.Port.Quiet

/-!
# The port tables of the memory stages as the port sums

Rust's read table `RA_P` and write table `WA_P` are virtual: the port members `PortAccess` and
`PortWrite` define them as sums over the family's records
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`,
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingOutputClaims`, lines
25-37). This file builds the tables of `PortMemoryHooks` in that way, from the port sums on the
Boolean cube (`zicclsmSumHooks`), so that `ZicclsmPortHooksOnCube` holds once the sums on the
cube read nothing else (`zicclsmPortHooksOnCube_sumHooks`).

For the equality-kernel port tables the sums on the cube read nothing else when the tiles and the
pushed-weight tables do not depend on the router data (`zicclsmFixedPublics`) and the cycle
chunks at `r_4` and at `r_5` are one committed chunk read at two points (`ZicclsmChunkTwins`).

## Main definitions

* `zicclsmSumHooks`: the read and write tables of the memory stages as the port sums.
* `zicclsmFixedPublics`: public data whose tiles and pushed-weight tables are fixed.
* `ZicclsmChunkTwins`: the cycle chunk `i` at `r_4` is the chunk `i` at `r_5` moved to `r_4`.

## Main statements

* `zicclsmPortHooksOnCube_sumHooks`: the cube agreement from the independence of the sums.
* `zicclsmPortHooksOnCube_chunks`: the cube agreement for the equality-kernel port tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive MvPolynomial
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

namespace StraddlePort

section Congr

variable {Field : Type} {n cyc base : ℕ} {Sh : Shape Field cyc base}
  {p p' : Publics n cyc base} {tab tab' : Field → Fin (2 ^ n) → F128}

theorem accessSum_congr
    (hcols : ∀ h ∈ Sh.paths, (accessColumns Sh h).map (Column.poly p tab) =
      (accessColumns Sh h).map (Column.poly p' tab')) :
    accessSum Sh p tab = accessSum Sh p' tab' := by
  unfold accessSum cubeProd
  exact congrArg List.sum (List.map_congr_left fun h hh => by rw [hcols h hh])

theorem writeSum_congr {cycle cycle' : Fin Sh.d → Field}
    (hcols : ∀ w ∈ Sh.words, ∀ h ∈ Sh.paths, (writeColumns Sh cycle w h).map (Column.poly p tab) =
      (writeColumns Sh cycle' w h).map (Column.poly p' tab')) :
    writeSum Sh cycle p tab = writeSum Sh cycle' p' tab' := by
  unfold writeSum cubeProd
  exact congrArg List.sum (List.map_congr_left fun w hw =>
    congrArg List.sum (List.map_congr_left fun h hh => by rw [hcols w hw h hh]))

/-- The columns of `PortAccess` read the pushed weights, the tile, the cycle chunks and the
heads. -/
theorem accessColumns_map_congr (h : (Fin (2 ^ 1) → Field) × (Fin Sh.rest → Field))
    (hpush : p.pushed = p'.pushed) (htile : p.tile = p'.tile)
    (hcyc : ∀ i, tab (Sh.cycleRead i) = tab' (Sh.cycleRead i))
    (h₁ : ∀ i, tab (h.1 i) = tab' (h.1 i)) (h₂ : ∀ i, tab (h.2 i) = tab' (h.2 i)) :
    (accessColumns Sh h).map (Column.poly p tab) =
      (accessColumns Sh h).map (Column.poly p' tab') := by
  simp only [accessColumns, reads, List.map_append, List.map_cons, List.map_nil, List.map_ofFn,
    Function.comp_def, Column.poly, hpush, htile, hcyc, h₁, h₂]

/-- The columns of `PortWrite` read the tile, the increment form, the cycle chunks and the heads;
chunks `cycle` and `cycle'` that read alike give the same columns. -/
theorem writeColumns_map_congr {cycle cycle' : Fin Sh.d → Field} (w : Fin (2 ^ 1) → Field)
    (h : (Fin (2 ^ 1) → Field) × (Fin Sh.rest → Field)) (htile : p.tile = p'.tile)
    (hw : ∀ i, tab (w i) = tab' (w i)) (hcyc : ∀ i, tab (cycle i) = tab' (cycle' i))
    (h₁ : ∀ i, tab (h.1 i) = tab' (h.1 i)) (h₂ : ∀ i, tab (h.2 i) = tab' (h.2 i)) :
    (writeColumns Sh cycle w h).map (Column.poly p tab) =
      (writeColumns Sh cycle' w h).map (Column.poly p' tab') := by
  simp only [writeColumns, reads, List.map_append, List.map_cons, List.map_nil, List.map_ofFn,
    Function.comp_def, Column.poly, htile, hw, hcyc, h₁, h₂]

end Congr

end StraddlePort

/-! ## The hooks read off the port sums -/

section Hooks

variable {O : OracleBundle} {admitted : Admitted} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  {PortIn : Type} {H : PortMemoryHooks O admitted.logKRam admitted.logT}
  (plan : ZicclsmPortPlan occ H)
  (pubAt : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (G : Geometry occ counts)
  (tableAt : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s → O.Data →
    Fin (2 ^ occ.dim s.1) → F128)
  (r₀ : PortIn) (q₀ : ZicclsmPortPoints admitted)

/-- **The read and write tables of the memory stages as the port sums**: `RA_P[k, j]` of the
accessor of family `P` is its `PortAccess` sum with `a_ram = k` and `r_4 = j`, and `WA_P[k, b, j]`
of its writer is its `PortWrite` sum with `a_ram = k`, `p = b` and `r_5 = j`, at the router data
`r₀` and the other coordinates of `q₀`. Rust's `RA_P` and `WA_P` are these virtual sums
(`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:121-213`). -/
def zicclsmSumHooks : PortMemoryHooks O admitted.logKRam admitted.logT :=
  { H with
    portRa := fun i d k j => zicclsmAccessSum pubAt G tableAt r₀ (q₀.atRead k j) d
      (plan.accessor.symm i)
    portWa := fun w d k b j => zicclsmWrittenSum pubAt G tableAt r₀ (q₀.atWritten k b j) d
      (plan.writer.symm w).1 }

/-- The plan of `plan` for the hooks read off the port sums, which keep its accessors and
writers. -/
def ZicclsmPortPlan.onSums : ZicclsmPortPlan occ (zicclsmSumHooks plan pubAt G tableAt r₀ q₀) :=
  ⟨plan.accessor, plan.writer⟩

/-- **The port tables read off the port sums agree with the sums on the cube** when the sums on
the cube depend on neither the router data nor the coordinates they do not read, and the
`PortWrite` sum at `r_4 = j` is the one at `r_5 = j`. -/
theorem zicclsmPortHooksOnCube_sumHooks
    (hacc : ∀ r (q : ZicclsmPortPoints admitted) d s k j,
      zicclsmAccessSum pubAt G tableAt r (q.atRead k j) d s =
        zicclsmAccessSum pubAt G tableAt r₀ (q₀.atRead k j) d s)
    (hwr : ∀ r (q : ZicclsmPortPoints admitted) d s k b j,
      zicclsmWrittenSum pubAt G tableAt r (q.atWritten k b j) d s =
        zicclsmWrittenSum pubAt G tableAt r₀ (q₀.atWritten k b j) d s)
    (hgu : ∀ r (q : ZicclsmPortPoints admitted) d s, guards counts s = true → ∀ k b j,
      zicclsmGuardedSum pubAt G tableAt r (q.atGuarded k b j) d s =
        zicclsmWrittenSum pubAt G tableAt r₀ (q₀.atWritten k b j) d s) :
    ZicclsmPortHooksOnCube (plan.onSums pubAt G tableAt r₀ q₀) pubAt G tableAt where
  access r q d s k j := (hacc r q d s k j).trans
    (congrArg (zicclsmAccessSum pubAt G tableAt r₀ (q₀.atRead k j) d)
      (plan.accessor.symm_apply_apply s).symm)
  written r q d s k b j := (hwr r q d s.1 k b j).trans
    (congrArg (fun x : {s : OccupiedSlot occ // s.1 = true} =>
      zicclsmWrittenSum pubAt G tableAt r₀ (q₀.atWritten k b j) d x.1)
      (plan.writer.symm_apply_apply s).symm)
  guarded r q d s hs k b j := (hgu r q d s.1 hs k b j).trans
    (congrArg (fun x : {s : OccupiedSlot occ // s.1 = true} =>
      zicclsmWrittenSum pubAt G tableAt r₀ (q₀.atWritten k b j) d x.1)
      (plan.writer.symm_apply_apply s).symm)

end Hooks

/-! ## The equality-kernel port tables -/

section Chunks

variable {O : OracleBundle} {admitted : Admitted} {occ : ZicclsmOccupancy} {counts : DrawCounts}
  (view : TableView admitted O) (G : Geometry occ counts) (C : ZicclsmChunkReads G admitted.logT)
  (ω : (s : OccupiedSlot occ) → (f : G.Field s) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ C.width s f) → Fin (2 ^ admitted.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  {PortIn : Type}
  (base : PortIn → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tile : (s : OccupiedSlot occ) → Fin (2 ^ occ.dim s.1) → F128)
  (pushW : (s : OccupiedSlot occ) → Fin (2 ^ 1) → Fin (2 ^ occ.dim s.1) →
    Fin (2 ^ admitted.logKRam) → F128)

/-- **Public data whose tiles and pushed-weight tables are fixed**: the router data `r` sets the
rest of `base r`, while the tile of each family is `tile` and its pushed weights read the fixed
tables `pushW` at `a_ram`. Rust's tiles are public program data
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:45-49`), and the read
table `RA_P`, which the pushed weights define on the cube, is one polynomial for every router
draw. -/
abbrev zicclsmFixedPublics : PortIn → ZicclsmPortPoints admitted → (s : OccupiedSlot occ) →
    Publics (occ.dim s.1) (counts.cycle s.1) (counts.base s.1) :=
  zicclsmChunkPublics (fun r s => { base r s with tile := tile s }) fun _ => pushW

/-- **The cycle chunk `i` at `r_4` is the chunk `i` at `r_5` moved to `r_4`**: the two read the
same committed chunk, Rust's `Functional::Cycle { point, chunk }` at the points `Read` and `Value`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:518-536`). A modelling
assumption on the weights `ω`. -/
def ZicclsmChunkTwins : Prop :=
  ∀ (s : OccupiedSlot occ) (i : Fin (G.shape s).d) (q q' : ZicclsmPortPoints admitted),
    q.r₄ = q'.r₅ → zicclsmChunkCells view G C ω q s ((G.shape s).cycleRead i) =
      zicclsmChunkCells view G C ω q' s ((G.shape s).cycleValue i)

local notation "T" => zicclsmPortTable view G (zicclsmChunkCells view G C ω)
local notation "Pub" => zicclsmFixedPublics base tile pushW

theorem zicclsmPortTable_congr_cells
    (cellsOf : ZicclsmPortPoints admitted → (s : OccupiedSlot occ) → G.Field s →
      Fin (2 ^ occ.dim s.1) → Fin (2 ^ admitted.logT) →
      Fin (256 * 2 ^ view.logCommittedSheets) → F128)
    {q q' : ZicclsmPortPoints admitted} {s : OccupiedSlot occ} {f f' : G.Field s}
    (h : cellsOf q s f = cellsOf q' s f') (d : O.Data) :
    zicclsmPortTable view G cellsOf q s f d = zicclsmPortTable view G cellsOf q' s f' d := by
  unfold zicclsmPortTable
  rw [h]

/-- The table of a field depends on the port points only through the batch point it reads. -/
theorem zicclsmChunkTable_point {s : OccupiedSlot occ} {f : G.Field s}
    {q q' : ZicclsmPortPoints admitted} (h : (C.side s f).point q = (C.side s f).point q')
    (d : O.Data) : T q s f d = T q' s f d := by
  funext k
  simp only [zicclsmPortTable, zicclsmChunkCells, h]

theorem zicclsmChunkAccess_cube (r r' : PortIn) (q q' : ZicclsmPortPoints admitted) (d : O.Data)
    (s : OccupiedSlot occ) (k : Fin (2 ^ admitted.logKRam)) (j : Fin (2 ^ admitted.logT)) :
    zicclsmAccessSum Pub G T r (q.atRead k j) d s =
      zicclsmAccessSum Pub G T r' (q'.atRead k j) d s :=
  accessSum_congr fun h hh => accessColumns_map_congr h rfl rfl
    (fun i => zicclsmChunkTable_point view G C ω (by rw [C.cycleRead_side]; rfl) d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).1 i) _ _ d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).2 i) _ _ d)

theorem zicclsmChunkWritten_cube (r r' : PortIn) (q q' : ZicclsmPortPoints admitted) (d : O.Data)
    (s : OccupiedSlot occ) (k : Fin (2 ^ admitted.logKRam)) (b : Fin (2 ^ 6))
    (j : Fin (2 ^ admitted.logT)) :
    zicclsmWrittenSum Pub G T r (q.atWritten k b j) d s =
      zicclsmWrittenSum Pub G T r' (q'.atWritten k b j) d s :=
  writeSum_congr fun w hw h hh => writeColumns_map_congr w h rfl
    (fun i => zicclsmChunkTable_quiet view G C ω (C.words_quiet s w hw i) _ _ d)
    (fun i => zicclsmChunkTable_point view G C ω (by rw [C.cycleValue_side]; rfl) d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).1 i) _ _ d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).2 i) _ _ d)

theorem zicclsmChunkGuarded_cube (twins : ZicclsmChunkTwins view G C ω) (r r' : PortIn)
    (q q' : ZicclsmPortPoints admitted) (d : O.Data) (s : OccupiedSlot occ)
    (k : Fin (2 ^ admitted.logKRam)) (b : Fin (2 ^ 6)) (j : Fin (2 ^ admitted.logT)) :
    zicclsmGuardedSum Pub G T r (q.atGuarded k b j) d s =
      zicclsmWrittenSum Pub G T r' (q'.atWritten k b j) d s :=
  writeSum_congr fun w hw h hh => writeColumns_map_congr w h rfl
    (fun i => zicclsmChunkTable_quiet view G C ω (C.words_quiet s w hw i) _ _ d)
    (fun i => zicclsmPortTable_congr_cells view G _
      (twins s i (q.atGuarded k b j) (q'.atWritten k b j) rfl) d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).1 i) _ _ d)
    (fun i => zicclsmChunkTable_quiet view G C ω ((C.heads_quiet s h hh).2 i) _ _ d)

variable {H : PortMemoryHooks O admitted.logKRam admitted.logT} (plan : ZicclsmPortPlan occ H)
  (r₀ : PortIn)

/-- **The cube agreement for the equality-kernel port tables**: with fixed tiles and
pushed-weight tables and twin cycle chunks, the hooks read off the port sums are the port sums
on the cube. -/
theorem zicclsmPortHooksOnCube_chunks (twins : ZicclsmChunkTwins view G C ω) :
    ZicclsmPortHooksOnCube (plan.onSums Pub G T r₀ default) Pub G T :=
  zicclsmPortHooksOnCube_sumHooks plan Pub G T r₀ default
    (fun r q d s k j => zicclsmChunkAccess_cube view G C ω base tile pushW r r₀ q default d s k j)
    (fun r q d s k b j =>
      zicclsmChunkWritten_cube view G C ω base tile pushW r r₀ q default d s k b j)
    (fun r q d s _ k b j =>
      zicclsmChunkGuarded_cube view G C ω base tile pushW twins r r₀ q default d s k b j)

end Chunks

end BinaryJoltQed.Piop.Stages
