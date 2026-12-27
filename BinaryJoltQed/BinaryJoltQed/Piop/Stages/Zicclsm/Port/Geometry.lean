import BinaryJoltQed.Piop.Stages.Ports.Relations
import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted

/-!
# The port geometry of the Zicclsm straddle families

The port members of a straddle family read committed endpoint fields whose roles Rust fixes in
its read plan. This module defines those fields for the two Zicclsm straddle families, the
number of mirror coefficients each family draws, and the shape of each family, and proves the
obligations of `StraddlePort.Geometry` for them.

A straddle family has a cycle pointer of $\log T$ bits and a RAM base pointer of
$\log K_{\mathrm{ram}}$ bits, split into $d = \lceil \log T / 4 \rceil$ and
$e = \lceil \log K_{\mathrm{ram}} / 4 \rceil$ balanced digits
(`crates/binary-jolt-verifier/src/statement/straddle.rs:24-28`). Its port has capacity two words
(`crates/binary-jolt-arith/src/straddle/geometry.rs:7-8`), so the port's lane cube has one
coordinate and only base digit zero, whose bits start at zero, depends on the lane
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-120`).

* *Cycle reads.* Each cycle digit is read at the link point $r_3$, at the batch points $r_4$ and
  $r_5$, and, when it needs a mirror test, at the mirrored link point
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:86-95` and `:242-259`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:409-441`).
* *Base reads.* The aligned base index, one read over every base digit; the direct read of base
  digit zero, the mirrored read of every base digit that needs a mirror test, and the padding
  read (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:383-406`). The direct
  read of a base digit above zero is its head without carries
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:102-103`).
* *Heads.* Every head path of the base pointer plus the port offset stops its carry at one
  digit $t$: digit zero sends a carry when $t > 0$, the digits in $(0, t)$ pass it on, digit $t$
  absorbs it and the digits above $t$ see none
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-120` and `:348-379`).
* *Carries.* The bounds of the port add the last offset one to the base: digit zero generates a
  carry and every digit above it propagates it, one product over the $e$ digits
  (`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs:47-95` and `:206-219`).
* *Store word.* A store sends its increment, one field on the lane and the records
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-401`).

## Main definitions

* `ZicclsmField`: the endpoint fields of a Zicclsm straddle family.
* `zicclsmDrawCounts`, `zicclsmShape`: the mirror draws and the shape of each family.
* `zicclsmGeometry`: the port geometry of the Zicclsm statement.

## Main statements

* `zicclsmShape_drawn_mirror`, `zicclsmShape_budget`, `zicclsmShape_scoped`: the field-scope
  and draw-degree obligations of the shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort

/-! ## Mirror draws -/

/-- **The mirror coefficients a digit of width `w` draws**: the padding coefficient $\beta''$,
and the mirror coefficient $\beta$ when the digit needs a mirror test. An affine one-bit digit
is one-hot for every committed bit and needs none
(`crates/binary-jolt-arith/src/mirror.rs:31-37`,
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:243-254`). -/
def straddleMirrorDraws (w : ℕ) : ℕ :=
  if w = 1 then 1 else 2

/-- **The mirror coefficients of a pointer** with digit widths `widths`, summed over its digits
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::draws`, lines
243-254). -/
def straddlePointerDraws (widths : List ℕ) : ℕ :=
  (widths.map straddleMirrorDraws).sum

/-- **The draw index of the mirror coefficient of digit `i`**: the draws of the digits below it.
Each digit draws its mirror coefficient, when it has one, before its padding coefficient
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCoefficients::split`, lines
266-290). -/
def straddleMirrorIndex (widths : List ℕ) (i : ℕ) : ℕ :=
  ((widths.take i).map straddleMirrorDraws).sum

/-- **The mirror index of a certified digit is a draw of the pointer**: the digit itself draws
after it. -/
theorem straddleMirrorIndex_lt {widths : List ℕ} {i : ℕ} (hi : i < widths.length) :
    straddleMirrorIndex widths i < straddlePointerDraws widths := by
  have split := List.sum_take_add_sum_drop (widths.map straddleMirrorDraws) i
  rw [← List.map_take] at split
  have hdrop : 0 < ((widths.map straddleMirrorDraws).drop i).sum := by
    rw [List.drop_eq_getElem_cons (by simpa using hi), List.sum_cons, List.getElem_map]
    unfold straddleMirrorDraws
    split <;> omega
  unfold straddleMirrorIndex straddlePointerDraws
  omega

/-- **The certified digits of a pointer**: for each digit that needs a mirror test, the draw
index of its mirror coefficient, its direct read and its mirrored read, in digit order
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:476-510`). A digit whose index is not
a draw of `draws` is dropped; for `draws = straddlePointerDraws widths` none is
(`straddleMirrorIndex_lt`). -/
def straddleMirrorPairs {Field : Type} (widths : List ℕ) (draws d : ℕ)
    (direct mirror : Fin d → Field) : List (Fin draws × Field × Field) :=
  (List.finRange d).filterMap fun i : Fin d =>
    if h : widths.getD i.val 0 ≠ 1 ∧ straddleMirrorIndex widths i.val < draws then
      some (⟨straddleMirrorIndex widths i.val, h.2⟩, direct i, mirror i)
    else none

/-- **A property of every certified digit** is a property of each digit that needs a mirror
test, at its draw index, its direct read and its mirrored read. -/
theorem forall_mem_straddleMirrorPairs {Field : Type} {widths : List ℕ} {draws d : ℕ}
    {direct mirror : Fin d → Field} {P : Fin draws × Field × Field → Prop} :
    (∀ q ∈ straddleMirrorPairs widths draws d direct mirror, P q) ↔
      ∀ (i : Fin d) (h : widths.getD i.val 0 ≠ 1 ∧ straddleMirrorIndex widths i.val < draws),
        P (⟨straddleMirrorIndex widths i.val, h.2⟩, direct i, mirror i) := by
  constructor
  · intro hP i h
    exact hP (⟨straddleMirrorIndex widths i.val, h.2⟩, direct i, mirror i)
      (List.mem_filterMap.mpr ⟨i, List.mem_finRange i, by split <;> trivial⟩)
  · intro hP q hq
    obtain ⟨i, -, hi⟩ := List.mem_filterMap.mp hq
    split at hi
    next h => cases hi; exact hP i h
    next => cases hi

/-- A property of every element of `if c then l else []` is a property of every element of `l`
when `c` holds. -/
theorem forall_mem_ite_nil {α : Type} {c : Prop} [Decidable c] {l : List α} {P : α → Prop} :
    (∀ x ∈ (if c then l else []), P x) ↔ (c → ∀ x ∈ l, P x) := by
  split <;> simp_all

/-- A property of every element of `cond c l []` is a property of every element of `l` when
`c` holds. -/
theorem forall_mem_cond_nil {α : Type} {c : Bool} {l : List α} {P : α → Prop} :
    (∀ x ∈ cond c l [], P x) ↔ (c = true → ∀ x ∈ l, P x) := by
  cases c <;> simp

/-! ## The endpoint fields -/

/-- **The endpoint fields of a Zicclsm straddle family** with `d` cycle digits and `rest + 1`
base digits: one constructor per read of Rust's straddle read plan, and one per head entry that
Rust's carry matrices keep. The load family reads neither the value-point cycle reads nor the
store word, which every family's `Shape` names, and a one-bit cycle digit has no mirrored read;
no product of the family reads such a field.
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:307-441` -/
inductive ZicclsmField (d rest : ℕ) where
  /-- Cycle digit `i` at the link point $r_3$, `StraddleRead::Cycle { point: Link, chunk: i }`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:86-88`). -/
  | cycleLink (i : Fin d)
  /-- Cycle digit `i` at the read point $r_4$, `Functional::Cycle { point: Read, chunk: i }`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:411-441`). -/
  | cycleRead (i : Fin d)
  /-- Cycle digit `i` at the value point $r_5$, `Functional::Cycle { point: Value, chunk: i }`,
  sent by a writing family
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:411-441`). -/
  | cycleValue (i : Fin d)
  /-- Cycle digit `i` at the mirrored link point, $\bar D$, `StraddleRead::Mirror { chunk: i }`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:89-90`). -/
  | cycleMirror (i : Fin d)
  /-- The unused-pointer read $G$ of the cycle pointer, `StraddleRead::Padding`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:91-92`). -/
  | cyclePadding
  /-- The aligned base index `lift_b(8A)`, `StraddleRead::Base`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:93-94`). -/
  | baseRead
  /-- The direct read of base digit zero, `Functional::Direct { port: 0, chunk: 0 }`: digit zero
  holds the lane bit, so no head aliases it
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:391-399`). -/
  | baseDirect
  /-- The mirrored read of base digit `i`, `Functional::Mirror { port: 0, chunk: i }`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:400-406`). -/
  | baseMirror (i : Fin (rest + 1))
  /-- The unused-pointer read $G$ of the base pointer, `Functional::Padding { port: 0 }`
  (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:507-529`). -/
  | basePadding
  /-- The head of base digit zero with no incoming carry and outgoing carry `carryOut`, one
  field on the lane and the records
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:102-118`,
  `crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:403-431`). -/
  | headZero (carryOut : Bool)
  /-- The head of base digit `i + 1` with an incoming and an outgoing carry,
  `Functional::Head`; the top digit sends no carry out, so the digit is below the top
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-127`). -/
  | headPass (i : Fin (rest - 1))
  /-- The head of base digit `i + 1` with an incoming carry and no outgoing carry
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-127`). -/
  | headStop (i : Fin rest)
  /-- The head of base digit `i + 1` with no carry in or out, also its direct read; a digit
  above zero holds no lane bit, so it never sends a carry it did not receive
  (`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-127`). -/
  | headQuiet (i : Fin rest)
  /-- The carry read of base digit `i` for the bounds: the generate read of digit zero and the
  propagate read of each digit above it, `Functional::Carry`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:340-370`). -/
  | carry (i : Fin (rest + 1))
  /-- The increment of a store, `Functional::Word`, one field on the lane and the records
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-401`). -/
  | word
  deriving DecidableEq, Fintype

namespace ZicclsmField

variable {d rest : ℕ}

/-- **Whether a field is read on the lane and the records**: the head of base digit zero, whose
bits hold the lane bit, and the store word; Rust's `(ColumnScope::Record, lanes)`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431`). -/
def onLane : ZicclsmField d rest → Bool
  | headZero _ | word => true
  | cycleLink _ | cycleRead _ | cycleValue _ | cycleMirror _ | cyclePadding | baseRead
  | baseDirect | baseMirror _ | basePadding | headPass _ | headStop _ | headQuiet _
  | carry _ => false

/-- **Whether a field's table depends on the port draw**: the unused-pointer reads $G$, whose
weights are the padding coefficients $\beta''$
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:507-515`). -/
def drawn : ZicclsmField d rest → Bool
  | cyclePadding | basePadding => true
  | cycleLink _ | cycleRead _ | cycleValue _ | cycleMirror _ | baseRead | baseDirect
  | baseMirror _ | headZero _ | headPass _ | headStop _ | headQuiet _ | carry _ | word => false

/-- **The head of base digit `j + 1` on the path that stops the carry at digit `t`**: it passes
the carry on below `t`, absorbs it at `t` and sees none above `t`. -/
def pathHead (t : Fin (rest + 1)) (j : Fin rest) : ZicclsmField d rest :=
  if h : j.val + 1 < t.val then headPass ⟨j.val, by omega⟩
  else if j.val + 1 = t.val then headStop j else headQuiet j

/-- **The head path that stops the carry at base digit `t`**: digit zero sends a carry when
`t > 0`, digit `j + 1` receives one when `j + 1 ≤ t` and sends one when `j + 1 < t`. Rust's
carry matrices keep exactly these paths, ending with no carry out of the top digit
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:95-127` and `:348-379`). -/
def headPath (t : Fin (rest + 1)) : ZicclsmField d rest × (Fin rest → ZicclsmField d rest) :=
  (headZero (decide (t.val ≠ 0)), pathHead t)

/-- A head entry above digit zero is read on the records only. -/
@[simp] theorem onLane_pathHead (t : Fin (rest + 1)) (j : Fin rest) :
    (pathHead t j : ZicclsmField d rest).onLane = false := by
  unfold pathHead; split_ifs <;> rfl

/-- A head entry does not depend on the draw. -/
@[simp] theorem drawn_pathHead (t : Fin (rest + 1)) (j : Fin rest) :
    (pathHead t j : ZicclsmField d rest).drawn = false := by
  unfold pathHead; split_ifs <;> rfl

/-- **The direct read of base digit `i`** in its mirror test: `baseDirect` on digit zero, and
above it the head with no carries, which the carry matrices name as the digit's direct read
(`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs:102-103`,
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:487-501`). -/
def baseDirectRead (i : Fin (rest + 1)) : ZicclsmField d rest :=
  if h : i.val = 0 then baseDirect else headQuiet ⟨i.val - 1, by omega⟩

/-- The direct read of a base digit is read on the records only. -/
@[simp] theorem onLane_baseDirectRead (i : Fin (rest + 1)) :
    (baseDirectRead i : ZicclsmField d rest).onLane = false := by
  unfold baseDirectRead; split <;> rfl

/-- The direct read of a base digit does not depend on the draw. -/
@[simp] theorem drawn_baseDirectRead (i : Fin (rest + 1)) :
    (baseDirectRead i : ZicclsmField d rest).drawn = false := by
  unfold baseDirectRead; split <;> rfl

end ZicclsmField

open ZicclsmField

/-! ## The shape of a family -/

variable (adm : ZicclsmAdmitted)

/-- The digit widths of the cycle pointer, over $\log T$ bits. -/
abbrev zicclsmCycleWidths : List ℕ := straddleDigitWidths adm.layout.logT

/-- The digit widths of the base pointer, over $\log K_{\mathrm{ram}}$ bits. -/
abbrev zicclsmBaseWidths : List ℕ := straddleDigitWidths adm.layout.logKRam

/-- The number $d$ of cycle digits. -/
abbrev zicclsmCycleDigits : ℕ := (zicclsmCycleWidths adm).length

/-- The number $e - 1$ of base digits above digit zero. -/
abbrev zicclsmBaseRest : ℕ := (zicclsmBaseWidths adm).length - 1

/-- **The mirror draws of each family**: both families draw the coefficients of their cycle and
base pointers, and the store family protects its write with `μ` exactly when it is declared:
the verifier sets `protected` to "the port plan has a writer"
(`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:203-212`). -/
def zicclsmDrawCounts : DrawCounts where
  cycle _ := straddlePointerDraws (zicclsmCycleWidths adm)
  base _ := straddlePointerDraws (zicclsmBaseWidths adm)
  protects := adm.occupancy.hasStore

/-- The endpoint fields of each Zicclsm family. -/
abbrev ZicclsmPortField : Type := ZicclsmField (zicclsmCycleDigits adm) (zicclsmBaseRest adm)

/-- **The shape of a Zicclsm straddle family**: the link point cycle digits are the direct reads
of the cycle certificate, the base direct reads are `baseDirect` on digit zero and the head
without carries above it, the head paths stop the carry at each base digit, the bounds are one
carry product over the base digits, and a store sends one word.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:77-151`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:307-441` -/
def zicclsmShape (store : Bool) :
    Shape (ZicclsmPortField adm) ((zicclsmDrawCounts adm).cycle store)
      ((zicclsmDrawCounts adm).base store) where
  d := zicclsmCycleDigits adm
  rest := zicclsmBaseRest adm
  cycleLink := cycleLink
  cycleRead := cycleRead
  cycleValue := cycleValue
  baseRead := baseRead
  cyclePairs := straddleMirrorPairs (zicclsmCycleWidths adm) _ _ cycleLink cycleMirror
  cyclePadding := cyclePadding
  basePairs := straddleMirrorPairs (zicclsmBaseWidths adm) _ _ baseDirectRead baseMirror
  basePadding := some basePadding
  paths := List.ofFn headPath
  words := if store then [word] else []
  carries := [⟨⟨zicclsmBaseRest adm + 1, Nat.lt_succ_self _⟩, carry⟩]

/-! ## The obligations of the geometry -/

section Columns

variable {P : Type} {n : ℕ} {ℓ : Bool} {d rest : ℕ}

/-- The draw degree of a record read is that of its field. -/
@[simp] theorem ZicclsmField.drawDeg_read (f : ZicclsmField d rest) :
    Column.drawDeg (fun f : ZicclsmField d rest => f.drawn.toNat) (.read f : Column P _ n ℓ) =
      f.drawn.toNat := rfl

/-- The draw degree of a lane read is that of its field. -/
@[simp] theorem ZicclsmField.drawDeg_readLane (f : ZicclsmField d rest) :
    Column.drawDeg (fun f : ZicclsmField d rest => f.drawn.toNat)
      (.readLane f : Column P _ n true) = f.drawn.toNat := rfl

/-- A public column has draw degree zero. -/
@[simp] theorem ZicclsmField.drawDeg_pub (t : P → Fin (2 ^ n) → F128) :
    Column.drawDeg (fun f : ZicclsmField d rest => f.drawn.toNat) (.pub t : Column P _ n ℓ) = 0 :=
  rfl

/-- A lane mask has draw degree zero. -/
@[simp] theorem ZicclsmField.drawDeg_mask (t : P → Fin (2 ^ 1) → F128) :
    Column.drawDeg (fun f : ZicclsmField d rest => f.drawn.toNat) (.mask t : Column P _ n true) =
      0 := rfl

/-- A pushed weight has draw degree zero. -/
@[simp] theorem ZicclsmField.drawDeg_pubLane (t : P → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    Column.drawDeg (fun f : ZicclsmField d rest => f.drawn.toNat) (.pubLane t : Column P _ n true) =
      0 := rfl

/-- A record read is scoped when its field is off the lane. -/
@[simp] theorem ZicclsmField.scoped_read (f : ZicclsmField d rest) :
    Column.Scoped (fun f : ZicclsmField d rest => f.onLane) (.read f : Column P _ n ℓ) ↔
      f.onLane = false := Iff.rfl

/-- A lane read is scoped when its field is on the lane. -/
@[simp] theorem ZicclsmField.scoped_readLane (f : ZicclsmField d rest) :
    Column.Scoped (fun f : ZicclsmField d rest => f.onLane) (.readLane f : Column P _ n true) ↔
      f.onLane = true := Iff.rfl

/-- A public column is scoped. -/
@[simp] theorem ZicclsmField.scoped_pub (t : P → Fin (2 ^ n) → F128) :
    Column.Scoped (fun f : ZicclsmField d rest => f.onLane) (.pub t : Column P _ n ℓ) :=
  trivial

/-- A lane mask is scoped. -/
@[simp] theorem ZicclsmField.scoped_mask (t : P → Fin (2 ^ 1) → F128) :
    Column.Scoped (fun f : ZicclsmField d rest => f.onLane) (.mask t : Column P _ n true) :=
  trivial

/-- A pushed weight is scoped. -/
@[simp] theorem ZicclsmField.scoped_pubLane (t : P → Fin (2 ^ 1) → Fin (2 ^ n) → F128) :
    Column.Scoped (fun f : ZicclsmField d rest => f.onLane) (.pubLane t : Column P _ n true) :=
  trivial

/-- A property of every committed read of a list of fields is a property of each field's read. -/
theorem forall_mem_reads {Field : Type} {k : ℕ} {f : Fin k → Field}
    {Q : Column P Field n ℓ → Prop} : (∀ c ∈ reads f, Q c) ↔ ∀ i, Q (.read (f i)) := by
  simp only [reads, List.forall_mem_map, List.forall_mem_ofFn_iff]

end Columns

variable {adm}

/-- The store family protects its write exactly when it is declared. -/
theorem guards_zicclsmDrawCounts (b : Bool) (hb : (adm.occupancy.slot b).isSome = true) :
    guards (occ := adm.occupancy) (zicclsmDrawCounts adm) ⟨b, hb⟩ =
      (b && adm.occupancy.hasStore) := rfl

/-- **Only the mirror certificates read a drawn field**: the unused-pointer reads enter only
`OneHot` and `PortOneHot`, as in Rust's `mirror_summand`
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-371`). -/
theorem zicclsmShape_drawn_mirror (s : OccupiedSlot adm.occupancy) (r : Relation)
    (h1 : r ≠ .oneHot) (h2 : r ≠ .portOneHot) :
    ∀ t ∈ (relation (counts := zicclsmDrawCounts adm) s (zicclsmShape adm s.1) r).terms,
      ∀ col ∈ t.factors,
        Column.drawDeg (fun f : ZicclsmPortField adm => f.drawn.toNat) col = 0 := by
  obtain ⟨b, hb⟩ := s
  cases r
  case oneHot => exact absurd rfl h1
  case portOneHot => exact absurd rfl h2
  all_goals cases b <;> cases hp : adm.occupancy.hasStore <;>
    simp [relation, zicclsmShape, constTerm, drawTerm, forall_mem_reads, headPath,
      guards_zicclsmDrawCounts, hp, Relation.lanes, or_imp, forall_and, forall_eq] <;>
    simp [ZicclsmField.drawn]

/-- **Every term has draw degree at most one**: a drawn field enters only the padding terms of
the mirror certificates, whose coefficient is one, and no term reads two drawn fields
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:345-387`). -/
theorem zicclsmShape_budget (s : OccupiedSlot adm.occupancy) (r : Relation)
    (p : Publics (adm.occupancy.dim s.1) ((zicclsmDrawCounts adm).cycle s.1)
      ((zicclsmDrawCounts adm).base s.1)) :
    ∀ t ∈ (relation (counts := zicclsmDrawCounts adm) s (zicclsmShape adm s.1) r).terms,
      (t.coef p).totalDegree +
        (t.factors.map (Column.drawDeg fun f : ZicclsmPortField adm => f.drawn.toNat)).sum ≤ 1 := by
  intro t ht
  by_cases hr : r ≠ .oneHot ∧ r ≠ .portOneHot
  · rw [List.sum_eq_zero fun n hn => by
      obtain ⟨col, hc, rfl⟩ := List.mem_map.mp hn
      exact zicclsmShape_drawn_mirror s r hr.1 hr.2 t ht col hc]
    exact t.coef_le p
  · obtain rfl | rfl : r = .oneHot ∨ r = .portOneHot := by
      by_contra h; exact hr ⟨fun e => h (Or.inl e), fun e => h (Or.inr e)⟩
    all_goals revert t
    all_goals simp only [relation, zicclsmShape, constTerm, drawTerm, List.forall_mem_append,
      List.forall_mem_map, List.forall_mem_cons, List.forall_mem_flatMap, Option.toList_some,
      forall_mem_straddleMirrorPairs]
    all_goals (simp [Relation.lanes, totalDegree_linearForm_le]; simp [ZicclsmField.drawn])

/-- **Every relation reads each field by its scope**: the chunk-zero heads and the store word on
the lane and the records, every other field on the records only
(`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431`). -/
theorem zicclsmShape_scoped (s : OccupiedSlot adm.occupancy) (r : Relation) :
    (relation (counts := zicclsmDrawCounts adm) s (zicclsmShape adm s.1) r).Scoped
      fun f : ZicclsmPortField adm => f.onLane := by
  obtain ⟨b, hb⟩ := s
  cases r <;> cases b <;> cases hp : adm.occupancy.hasStore <;>
    simp only [MemberProducts.Scoped, relation, zicclsmShape, constTerm, drawTerm, headPath,
      guards_zicclsmDrawCounts, hp, forall_mem_cond_nil, forall_mem_ite_nil, forall_mem_reads,
      forall_mem_straddleMirrorPairs, List.forall_mem_append, List.forall_mem_map,
      List.forall_mem_cons, List.forall_mem_flatMap, List.forall_mem_ofFn_iff,
      Option.toList_some] <;>
    simp [Relation.lanes] <;> simp [ZicclsmField.onLane]

/-- **The cycle pointer has at most 8 digits**: $\log T \le 32$ gives
$\lceil \log T / 4 \rceil \le 8$ (`crates/binary-jolt-verifier/src/statement/straddle.rs:24-28`). -/
theorem zicclsmCycleDigits_le : zicclsmCycleDigits adm ≤ 8 := by
  have hl : (straddleDigitWidths adm.layout.logT).length = (adm.layout.logT + 3) / 4 := by
    simp only [straddleDigitWidths, Protocol.Layout.balancedWidths, List.length_map,
      List.length_range]
  have := adm.dims.trace.2
  simp only [zicclsmCycleDigits, zicclsmCycleWidths, hl]
  omega

/-- The base pointer has $\lceil \log K_{\mathrm{ram}} / 4 \rceil$ digits
(`crates/binary-jolt-verifier/src/statement/straddle.rs:24-28`). -/
theorem zicclsmBaseDigits_eq :
    (zicclsmBaseWidths adm).length = (adm.layout.logKRam + 3) / 4 := by
  simp only [zicclsmBaseWidths, straddleDigitWidths, Protocol.Layout.balancedWidths,
    List.length_map, List.length_range]

/-- **The base pointer has `rest + 1` digits**: $\log K_{\mathrm{ram}} \ge 5$ gives at least two
(`crates/binary-jolt-verifier/src/statement.rs:593-595`). -/
theorem zicclsmBaseRest_add_one : zicclsmBaseRest adm + 1 = (zicclsmBaseWidths adm).length := by
  have := adm.ramFive
  simp only [zicclsmBaseRest, zicclsmBaseDigits_eq]
  omega

/-- **The base pointer has at most 8 digits**: $\log K_{\mathrm{ram}} \le 32$
(`crates/binary-jolt-arith/src/layout.rs:450-471`). -/
theorem zicclsmBaseRest_add_one_le : zicclsmBaseRest adm + 1 ≤ 8 := by
  have : adm.layout.logKRam ≤ 32 := adm.dims.ram.2
  rw [zicclsmBaseRest_add_one, zicclsmBaseDigits_eq]
  omega

variable (adm)

/-- **The port geometry of a Zicclsm statement**: each declared straddle family reads the fields
of Rust's straddle read plan (`ZicclsmField`) in the shape `zicclsmShape`, with the chunk-zero
heads and the store word on the lane, and the unused-pointer reads drawn. The exponent bounds of
the admitted statement give at most 8 digits per pointer.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs:77-151`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:307-441`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs:398-431` -/
def zicclsmGeometry : Geometry adm.occupancy (zicclsmDrawCounts adm) where
  Field _ := ZicclsmPortField adm
  shape s := zicclsmShape adm s.1
  lane _ f := f.onLane
  reads_scoped := zicclsmShape_scoped
  store_protects h := h
  cycle_chunks_le _ := zicclsmCycleDigits_le
  base_chunks_le _ := zicclsmBaseRest_add_one_le
  drawn _ f := f.drawn
  budget := zicclsmShape_budget
  drawn_mirror := zicclsmShape_drawn_mirror

end BinaryJoltQed.Piop.Stages
