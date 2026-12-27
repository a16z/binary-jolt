import BinaryJoltQed.Piop.Straddle.Defs.Family

/-!
# Straddle occupancy of a Zicclsm proof

Under Zicclsm the verifier's branches depend on which straddle families the statement declares,
not on the configuration alone. Each family $P$ (loads, then stores) is either absent or declared
with a record table of capacity $B_P$, whose record dimension is
$m_P = \operatorname{bitwidth}(B_P - 1)$. A capacity of one gives $m_P = 0$: the family's record
point is empty and its record-only members have no rounds.

The four regimes are empty, load only, store only and both. Every step that Rust gates on
`has_straddle_load()` (the `Inc` opening of the Memory router, the `IncLink` challenge of the
bits reduction, the crossing loads of the lane routes) is gated on `hasLoad`. A store-only proof
is occupied (`any`) but has no straddle load.

## Main definitions

* `ZicclsmOccupancy`: the record dimensions of the declared families.
* `ZicclsmOccupancy.hasLoad`, `hasStore`, `any`, `count`, `occupied`: the regime.
* `ZicclsmOccupancy.M`: the largest record dimension, which sets the link and port phases.
* `ZicclsmOccupancy.d`, `ZicclsmOccupancy.e`: the digit counts of a cycle and of a RAM word
  index in a straddle segment.
-/

namespace BinaryJoltQed.Piop.Stages

open BinaryJoltQed.Piop.Straddle (Family)

/-- **The straddle occupancy** of a Zicclsm statement: for each family, the record dimension
$m_P$ of its declared table, or `none` when the family declares no record. Rust computes it from
the declared capacities, in `Family::ALL` order.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_records`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::records` -/
structure ZicclsmOccupancy where
  /-- The record dimension $m_L$ of the load family, when declared. -/
  load : Option ℕ
  /-- The record dimension $m_S$ of the store family, when declared. -/
  store : Option ℕ
  deriving DecidableEq, Repr

namespace ZicclsmOccupancy

variable (occ : ZicclsmOccupancy)

/-- The record dimension of a family, when declared. -/
def records : Family → Option ℕ
  | .load => occ.load
  | .store => occ.store

/-- Whether the load family is declared. Rust gates the Memory router's `Inc` opening, the
`IncLink` challenge and the crossing loads of the lane routes on this bit.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::has_straddle_load`,
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs:88`,
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs:292`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs:234-240` -/
def hasLoad : Bool :=
  occ.load.isSome

/-- Whether the store family is declared. Only a store writes RAM through a port, so this bit
gates the port write terms. -/
def hasStore : Bool :=
  occ.store.isSome

/-- Whether some straddle family is declared: the proof then runs the straddle value bind, the
key link and the port reductions. -/
def any : Bool :=
  occ.hasLoad || occ.hasStore

/-- The number $k$ of declared families. -/
def count : ℕ :=
  occ.hasLoad.toNat + occ.hasStore.toNat

/-- The declared families in key order, loads first.
`crates/binary-jolt-arith/src/straddle.rs::Family::ALL` -/
def occupied : List Family :=
  [Family.load, Family.store].filter fun family => (occ.records family).isSome

/-- The largest record dimension $M = \max(m_L, m_S)$, zero when no family is declared. Each
declared family draws its record point of length $m_P$ in its own relation of the link phase and
of the port phase, so both phases are sound up to degree $M + 1$.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::push_groups`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def M : ℕ :=
  max (occ.load.getD 0) (occ.store.getD 0)

/-- The number $d = \lceil \log T / 4 \rceil$ of balanced digits of a cycle index in a straddle
segment.
`crates/binary-jolt-verifier/src/statement/straddle.rs::digit_widths` -/
def d (logT : ℕ) : ℕ :=
  (logT + 3) / 4

/-- The number $e = \lceil \log K_{\mathrm{ram}} / 4 \rceil$ of balanced digits of a RAM word
index in a straddle segment.
`crates/binary-jolt-verifier/src/statement/straddle.rs::digit_widths` -/
def e (logKRam : ℕ) : ℕ :=
  (logKRam + 3) / 4

/-- The empty regime: no straddle record. -/
def empty : ZicclsmOccupancy := ⟨none, none⟩

theorem count_eq_length : occ.count = occ.occupied.length := by
  rcases occ with ⟨_ | _, _ | _⟩ <;> rfl

theorem any_eq_decide : occ.any = decide (0 < occ.count) := by
  rcases occ with ⟨_ | _, _ | _⟩ <;> rfl

/-- The occupancy is empty exactly when no family is declared. -/
theorem any_eq_false_iff : occ.any = false ↔ occ = empty := by
  rcases occ with ⟨_ | _, _ | _⟩ <;> simp [any, hasLoad, hasStore, empty]

theorem records_load : occ.records .load = occ.load := rfl

theorem records_store : occ.records .store = occ.store := rfl

/-- Each declared record dimension is at most $M$. -/
theorem le_M {family : Family} {m : ℕ} (h : occ.records family = some m) : m ≤ occ.M := by
  cases family <;> simp only [records] at h <;> simp only [M, h, Option.getD_some]
  · exact le_max_left _ _
  · exact le_max_right _ _

/-! ## The four occupancy regimes -/

/-- The empty regime takes no straddle branch. -/
theorem empty_regime :
    empty.hasLoad = false ∧ empty.hasStore = false ∧ empty.any = false ∧ empty.count = 0 ∧
      empty.M = 0 ∧ empty.occupied = [] := by
  decide

/-- A load-only proof of capacity one: occupied, with a straddle load and $M = 0$. -/
theorem loadOnly_regime :
    let occ : ZicclsmOccupancy := ⟨some 0, none⟩
    occ.hasLoad = true ∧ occ.hasStore = false ∧ occ.any = true ∧ occ.count = 1 ∧ occ.M = 0 ∧
      occ.occupied = [.load] := by
  decide

/-- A store-only proof of capacity one is occupied but has no straddle load, so it takes none of
the branches that Rust gates on `has_straddle_load()`. -/
theorem storeOnly_regime :
    let occ : ZicclsmOccupancy := ⟨none, some 0⟩
    occ.hasLoad = false ∧ occ.hasStore = true ∧ occ.any = true ∧ occ.count = 1 ∧ occ.M = 0 ∧
      occ.occupied = [.store] := by
  decide

/-- Both families declared, with $m_L = 2$ and $m_S = 1$: $M = 2$. -/
theorem both_regime :
    let occ : ZicclsmOccupancy := ⟨some 2, some 1⟩
    occ.hasLoad = true ∧ occ.hasStore = true ∧ occ.any = true ∧ occ.count = 2 ∧ occ.M = 2 ∧
      occ.occupied = [.load, .store] := by
  decide

/-- At the admitted sizes ($1 \le \log T$, $5 \le \log K_{\mathrm{ram}} \le 31$) a cycle has at
least one digit and a RAM word index at least two.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::general_sizes` -/
theorem one_le_d {logT : ℕ} (h : 1 ≤ logT) : 1 ≤ d logT := by
  unfold d
  omega

theorem two_le_e {logKRam : ℕ} (h : 5 ≤ logKRam) : 2 ≤ e logKRam := by
  unfold e
  omega

end ZicclsmOccupancy

end BinaryJoltQed.Piop.Stages
