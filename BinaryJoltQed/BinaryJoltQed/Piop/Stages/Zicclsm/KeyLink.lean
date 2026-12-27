import BinaryJoltQed.Exec.SparseIo
import BinaryJoltQed.Piop.KeyLink.Agreement
import BinaryJoltQed.Piop.Field
import BinaryJoltQed.Piop.Straddle.Defs.Columns
import BinaryJoltQed.Piop.Straddle.Projection
import BinaryJoltQed.Piop.VirtualOperands.Weight
import BinaryJoltQed.Records.PublicTiles.Mass
import BinaryJoltQed.Records.PublicTiles.Proofs.Rank

/-!
# The epoch-1 straddle key link

For each declared straddle family $P$ the cycle router draws two coefficients
$\alpha_K, \alpha_A$ and a record point $u_P$ of length $m_P$. Write $s(g) = [g < L]$ for the
live selector, $e(g) = \mathrm{eq}(u_P, g)\,s(g)$ and $W_P(j) = \sum_g e(g)\,[\sigma(g) = j]$.
The router's straddle member sums the trace side and the record members sum the record side of

$$\sum_j W_P(j)\,\big(\alpha_K C(j) + \alpha_A \mathrm{lift}_b(\mathrm{addr}(j))\big)
  = \sum_g e(g)\,\big(\alpha_K c_k + \alpha_A(\mathrm{lift}_b(8A) + \mathrm{lift}_b(o))\big),$$

where $C(j)$ is the kind code of cycle $j$'s access, $(k, o)$ is the public class of rank $g$
and $A$ is its committed base word. The link fixes, for every live record, its cycle's kind code
and relative byte address (`keyLink_agrees`, `tableKey_agrees`). The value of the access is
bound separately, by the value check before slot routing.

Coverage ties the records to the straddling cycles: each family's count table
$\mathrm{Cnt}_P(j) = \sum_{g < L} [\sigma(g) = j]$ enters the Variant router, whose constraints
force $\mathrm{Str}(j) + \sum_P \mathrm{Cnt}_P(j) = 0$ at every cycle. In characteristic two this
fixes the parity of the number of records at each cycle (`coverage_parity`).

A family of capacity one has $m_P = 0$: its record point is empty and the link has no
record-coordinate rounds. When it has one live record, the equality weight of rank $0$ is $1$
and the key link is a single linear equation in $(\alpha_K, \alpha_A)$
(`keyLinkAt_of_logRecords_eq_zero`). A capacity of one also admits zero live records, a case that
lemma does not cover.

The definitions here unfold to the shared ones of `BinaryJoltQed.Piop.KeyLink`, which state the
link with the two coefficients as plain field elements, and the theorems apply its proofs.

## Main definitions

* `KeyCoefficients`: the two link coefficients.
* `keyCycleSum`, `keyRecordSum`, `KeyLinkAt`: the two sides of the key link over a ring.
* `countTable`, `coverCount`, `CoverageHolds`: the live counts and the coverage identity.
* `KeyCycle`, `KeyAgrees`: the trace's key words at a cycle and agreement with a record.
* `tableRecords`, `tablePair`, `tableCode`, `tableAddress`, `TableKeyLinkAt`: the key link of a
  decoded straddle table.

## Main results

* `keyLink_agrees`: the key link at every draw gives rankwise agreement.
* `tableKey_agrees`: the same for a decoded table, in terms of the key words.
* `coverage_parity`, `covered_of_straddling`: what the coverage identity says per cycle.
-/

namespace BinaryJoltQed.Piop.Stages.Zicclsm

open scoped BigOperators
open BinaryJoltQed.Bytecode
open BinaryJoltQed.Protocol (lift)
open BinaryJoltQed.Records.PublicTiles (Census cubeWeight)
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Piop.Straddle (Family Table kindCodeField kindCode boolF)
open BinaryJoltQed.Verifier.Transcript (F128)

/-! ## The key link over a ring -/

section Ring

variable {F : Type} [CommRing F]

variable (F) in
/-- The two link coefficients $(\alpha_K, \alpha_A)$ of one straddle family, drawn as one group
of two before the family's record point.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
structure KeyCoefficients where
  /-- The kind coefficient $\alpha_K$. -/
  kind : F
  /-- The address coefficient $\alpha_A$. -/
  address : F

/-- The coefficients of a drawn group of two, in draw order.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups` -/
def KeyCoefficients.ofVector (v : Fin 2 → F) : KeyCoefficients F :=
  ⟨v 0, v 1⟩

/-- The key value $\alpha_K\,c + \alpha_A\,a$ of a code $c$ and a lifted address $a$. -/
def KeyCoefficients.combine (α : KeyCoefficients F) (code address : F) : F :=
  α.kind * code + α.address * address

/-- The Boolean point of rank `g` with `m` coordinates, low bit first. -/
def rankPoint (m g : ℕ) : Fin m → F :=
  fun k => if g.testBit k then 1 else 0

/-- The push of a record weight to the cycles: cycle `j` receives
$\sum_{g < L} w(g)\,[\sigma(g) = j]$. -/
def pushWeight (T : RecordTable) (w : ℕ → F) (j : ℕ) : F :=
  T.push (fun g _ => w g) j 0

/-- The live count table $\mathrm{Cnt}(j) = \sum_{g < L} [\sigma(g) = j]$ of a family, which the
record member `LinkCount` reduces.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:51-66` -/
def countTable (T : RecordTable) : ℕ → F :=
  pushWeight T fun _ => 1

/-- **The trace side** of the key link:
$\sum_{j < 2^{\log T}} W_P(j)\,(\alpha_K C(j) + \alpha_A a(j))$, where $W_P$ pushes
$\mathrm{eq}(u, g)$ and `code`, `address` are the trace's code and lifted address at each cycle.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::pairs` -/
def keyCycleSum (logT : ℕ) (T : RecordTable) (code address : ℕ → F) (α : KeyCoefficients F)
    (u : Fin T.logRecords → F) : F :=
  ∑ j ∈ Finset.range (2 ^ logT), pushWeight T (cubeWeight u) j * α.combine (code j) (address j)

/-- **The record side** of the key link: $\sum_{g < L} \mathrm{eq}(u, g)\,(\alpha_K c(g) +
\alpha_A a(g))$, where `code`, `address` are each live rank's code and lifted address.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:67-76` -/
def keyRecordSum (T : RecordTable) (code address : ℕ → F) (α : KeyCoefficients F)
    (u : Fin T.logRecords → F) : F :=
  ∑ g ∈ Finset.range T.live, cubeWeight u g * α.combine (code g) (address g)

/-- **The key link identity** at coefficients $\alpha$ and record point $u$: the trace side
equals the record side. The trace keys are indexed by cycle and the record keys by rank. -/
def KeyLinkAt (logT : ℕ) (T : RecordTable) (traceCode traceAddress recordCode recordAddress :
    ℕ → F) (α : KeyCoefficients F) (u : Fin T.logRecords → F) : Prop :=
  keyCycleSum logT T traceCode traceAddress α u = keyRecordSum T recordCode recordAddress α u

instance [DecidableEq F] (logT : ℕ) (T : RecordTable) (tc ta rc ra : ℕ → F)
    (α : KeyCoefficients F) (u : Fin T.logRecords → F) :
    Decidable (KeyLinkAt logT T tc ta rc ra α u) :=
  inferInstanceAs (Decidable (_ = _))

/-- The number of live records of a family that point at cycle `j`. -/
def coverCount (T : RecordTable) (j : ℕ) : ℕ :=
  ((Finset.range T.live).filter fun g => T.pointer g = j).card

variable (F) in
/-- **The coverage identity** on the cycle cube: at every cycle the straddle selector plus the
live counts of the families is zero. The Variant router writes this sum into a control bit that
the constraints force to zero. An absent family has no live record and counts zero.
`crates/binary-jolt-verifier/src/public/routes.rs:89-92` (the two straddle counts are Variant
source words 13 and 14) -/
def CoverageHolds (logT : ℕ) (straddling : ℕ → Bool) (tables : List RecordTable) : Prop :=
  ∀ j < 2 ^ logT, boolF (straddling j) + (tables.map fun T => countTable T j).sum = (0 : F)

/-- The equality weight at the Boolean point of rank `g` is the indicator of `g` on the cube. -/
theorem cubeWeight_rankPoint {m g h : ℕ} (hg : g < 2 ^ m) (hh : h < 2 ^ m) :
    cubeWeight (rankPoint m g : Fin m → F) h = if g = h then 1 else 0 :=
  KeyLink.cubeWeight_rankPoint hg hh

/-- **Rankwise agreement.** If the key link holds at every coefficient pair and record point,
then the trace code and address at each live record's cycle are the record's. -/
theorem keyLink_agrees (logT : ℕ) (T : RecordTable)
    {traceCode traceAddress recordCode recordAddress : ℕ → F}
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) (fits : T.live ≤ 2 ^ T.logRecords)
    (identity : ∀ α u, KeyLinkAt logT T traceCode traceAddress recordCode recordAddress α u) :
    ∀ g < T.live,
      traceCode (T.pointer g) = recordCode g ∧ traceAddress (T.pointer g) = recordAddress g :=
  KeyLink.keyLink_agrees logT T inside fits fun αK αA u => identity ⟨αK, αA⟩ u

/-- **The key link at capacity one.** A table with record dimension zero and one live record
reads an empty record point. Its key link is the single equation between the trace key at the
record's cycle and the record key, at every draw of the coefficients. -/
theorem keyLinkAt_of_logRecords_eq_zero (logT : ℕ) (T : RecordTable)
    {traceCode traceAddress recordCode recordAddress : ℕ → F}
    (zero : T.logRecords = 0) (one : T.live = 1) (inside : T.pointer 0 < 2 ^ logT)
    (α : KeyCoefficients F) (u : Fin T.logRecords → F) :
    KeyLinkAt logT T traceCode traceAddress recordCode recordAddress α u ↔
      α.combine (traceCode (T.pointer 0)) (traceAddress (T.pointer 0)) =
        α.combine (recordCode 0) (recordAddress 0) := by
  have weight : cubeWeight u 0 = 1 := Finset.prod_eq_one fun k _ => by
    simp only [Nat.zero_testBit, Bool.false_eq_true, ite_false]
    exact absurd k.isLt (by omega)
  simp only [KeyLinkAt, keyCycleSum, keyRecordSum, pushWeight, RecordTable.push, one,
    Finset.sum_range_one, weight, one_mul, ite_mul, zero_mul, Finset.sum_ite_eq,
    Finset.mem_range, inside, ite_true]

/-! ## Coverage -/

/-- **Coverage parity.** In characteristic two, the coverage identity makes the number of live
records at each cycle odd exactly when the cycle straddles. -/
theorem coverage_parity {F : Type} [Field F] (two : ∀ x : F, x + x = 0) {logT : ℕ}
    {straddling : ℕ → Bool} {tables : List RecordTable}
    (covers : CoverageHolds F logT straddling tables) :
    ∀ j < 2 ^ logT, (tables.map fun T => coverCount T j).sum % 2 = (straddling j).toNat :=
  KeyLink.coverage_parity two covers

/-- **Class coverage.** In characteristic two, every straddling cycle is the cycle of some live
record of some family. -/
theorem covered_of_straddling {F : Type} [Field F] (two : ∀ x : F, x + x = 0) {logT : ℕ}
    {straddling : ℕ → Bool} {tables : List RecordTable}
    (covers : CoverageHolds F logT straddling tables) {j : ℕ} (hj : j < 2 ^ logT)
    (straddles : straddling j = true) :
    ∃ T ∈ tables, ∃ g < T.live, T.pointer g = j :=
  KeyLink.covered_of_straddling two covers hj straddles

end Ring

/-! ## The key link of a decoded table -/

/-- The trace words that the key link reads at one cycle: the kind code and the relative RAM
byte address. -/
structure KeyCycle where
  /-- The kind code $C(j)$ as a field element. -/
  code : F128
  /-- The relative RAM byte address. -/
  address : BitVec 64

/-- A record of class `pair` and base word $A$ agrees with the key words of a cycle: the cycle's
kind code is the class's and its relative address is $8A + o$. -/
structure KeyAgrees (cycle : KeyCycle) (pair : StraddlePair) (baseWord : ℕ) : Prop where
  /-- The cycle's kind code is the class's. -/
  code : cycle.code = kindCodeField pair.kind
  /-- The cycle's relative address is $8A + o$. -/
  address : cycle.address = BitVec.ofNat 64 (8 * baseWord + pair.offset)

variable {family : Family}

/-- The record table of a decoded straddle table: its record dimension, live prefix and cycle
pointers. -/
def tableRecords (table : Table family) : RecordTable :=
  ⟨table.logRecords, table.census.live, fun g => (table.row g).cycle⟩

/-- The public class of rank `g`, absent off the live prefix. -/
def tablePair (table : Table family) (g : ℕ) : Option StraddlePair :=
  (table.census.unrank g).map fun p => family.pair p.1

/-- The record-side code of rank `g`: the kind code of its class, zero off the live prefix.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::kind_projection` -/
def tableCode (table : Table family) (g : ℕ) : F128 :=
  ((tablePair table g).map fun pair => kindCodeField pair.kind).getD 0

/-- The record-side lifted address of rank `g` at the bit point `b`:
$\mathrm{lift}_b(8A) + \mathrm{lift}_b(o)$, zero off the live prefix.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:67-76` -/
def tableAddress (table : Table family) (b : Fin 6 → F128) (g : ℕ) : F128 :=
  ((tablePair table g).map fun pair =>
    lift (BitVec.ofNat 64 (8 * (table.row g).baseWord)) b +
      lift (BitVec.ofNat 64 pair.offset) b).getD 0

/-- **The key link of a decoded table** at coefficients $\alpha$, bit point $b$ and record
point $u$, against the key words of the trace's cycles. -/
def TableKeyLinkAt (logT : ℕ) (table : Table family) (cycles : ℕ → KeyCycle)
    (α : KeyCoefficients F128) (b : Fin 6 → F128) (u : Fin table.logRecords → F128) : Prop :=
  KeyLinkAt logT (tableRecords table) (fun j => (cycles j).code)
    (fun j => lift (cycles j).address b) (tableCode table) (tableAddress table b) α u

instance (logT : ℕ) (table : Table family) (cycles : ℕ → KeyCycle) (α : KeyCoefficients F128)
    (b : Fin 6 → F128) (u : Fin table.logRecords → F128) :
    Decidable (TableKeyLinkAt logT table cycles α b u) := by
  unfold TableKeyLinkAt KeyLinkAt
  infer_instance

/-- **The pair link.** If a valid table's key link holds at every coefficient pair, bit point
and record point, then every live record points inside the trace and its cycle's key words
agree with its class and base word. -/
theorem tableKey_agrees (logT : ℕ) (table : Table family) (valid : table.Valid)
    (cycles : ℕ → KeyCycle) (identity : ∀ α b u, TableKeyLinkAt logT table cycles α b u) :
    ∀ g < table.census.live, (table.row g).cycle < 2 ^ logT ∧
      ∀ pair, tablePair table g = some pair →
        KeyAgrees (cycles (table.row g).cycle) pair (table.row g).baseWord := by
  intro g hg
  have agree := KeyLink.tableKey_agrees logT table valid (fun j => (cycles j).code)
    (fun j => (cycles j).address) (fun αK αA b u => identity ⟨αK, αA⟩ b u) g hg
  exact ⟨agree.1, fun pair hp => ⟨(agree.2 pair hp).1, (agree.2 pair hp).2⟩⟩

end BinaryJoltQed.Piop.Stages.Zicclsm
