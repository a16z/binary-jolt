import BinaryJoltQed.Piop.Stages.Zicclsm.Cert
import BinaryJoltQed.Piop.Stages.Zicclsm.Tail

/-!
# The error of the `RV64I_Zicclsm` PIOP is below one

`rv64iZicclsmStage_errBound` writes the error of the mask-2 verifier as the front chain's error
plus the five terms of the tail (`zicclsmTailStage_errBound`). This module bounds each term by a
count over $|F| = 2^{128}$ and sums the counts: the whole error is at most $2^{11} / 2^{128}$.

The counts come from Rust's range checks on the layout and the admission checks of the record
tables. The exponents lie in Rust's ranges (`ExponentRange`: $\log T \le 32$,
$\log K_{\mathrm{ram}} \le 32$, $\log K_{\mathrm{bytecode}} \le 28$) and the two addresses have
at most 12 chunks each (`WidthsChecked`), so the cycle degree is at most 13. The last two theorems
take these checks as premises. Every record dimension is at most 32 (`ZicclsmAdmitted.M_le`).

Two quantities are parameters of the tail, not fields of the admitted instance; the structures
that carry them hold Rust's limits as fields. The port geometry `G` has at most
$\lceil \log T / 4 \rceil \le 8$ cycle chunks and $\lceil \log K_{\mathrm{ram}} / 4 \rceil \le 8$
base chunks per family (`Geometry.cycle_chunks_le`, `Geometry.base_chunks_le`), the balanced
digits of `crates/binary-jolt-verifier/src/statement/straddle.rs:24-28` (`digit_widths`). The
committed table has at most $2^{32}$ sheets (`ZicclsmCommittedTable.sheets_le`): growth adds a
sheet only while $\log T + \log P_C$ is below `MAX_LOG_ROWS` $= 32$
(`crates/binary-jolt-arith/src/family/segments.rs:414-428`).

## Main results

* `zicclsmReadErr_le`, `zicclsmValueErr_le`, `memoryBytecodeZicclsmStage_errBound_le`,
  `zicclsmCyclesErr_le`, `zicclsmOpeningErr_le`: the five tail terms, one lemma each.
* `frontChainZicclsm_numerator_le_of_logT`: the front's numerator at $\log T \le 32$.
* `rv64iZicclsmStage_errBound_le`, `rv64iZicclsmStage_errBound_lt_one`: the whole error is at
  most $2^{11} / 2^{128}$, so below one.
-/

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Exec (WidthsChecked)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

/-- A count of at most `c` over the field size is at most `c` over the field size. -/
theorem natCast_div_fieldCard_mono {n c : ℕ} (h : n ≤ c) :
    (n : ℝ≥0∞) / Fintype.card F128 ≤ (c : ℝ≥0∞) / Fintype.card F128 :=
  ENNReal.div_le_div_right (Nat.cast_le.mpr h) _

/-! ## The five tail terms -/

/-- **The error of `memory.read` with ports is at most `226 / |F|`**: its numerator
`4a + 3t + 1 + [store]` has $a = \log K_{\mathrm{ram}} \le 32$ and $t = \log T \le 32$. -/
theorem zicclsmReadErr_le (L : StageLayout) (ha : L.logKRam ≤ 32) (ht : L.logT ≤ 32)
    (hasStore : Bool) :
    (4 * L.logKRam + 3 * L.logT + 1 + hasStore.toNat : ℝ≥0∞) /
        Fintype.card F128 ≤ ((226 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have hs : hasStore.toNat ≤ 1 := by cases hasStore <;> decide
  refine ENNReal.div_le_div_right ?_ _
  exact_mod_cast (show 4 * L.logKRam + 3 * L.logT + 1 + hasStore.toNat ≤ 226 by omega)

/-- **The error of `memory.value` with port writes is at most `130 / |F|`**: its numerator is
`4t + 2` with $t \le 32$. -/
theorem zicclsmValueErr_le (L : StageLayout) (ht : L.logT ≤ 32) :
    (4 * L.logT + 2 : ℝ≥0∞) / Fintype.card F128 ≤
      ((130 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  refine ENNReal.div_le_div_right ?_ _
  exact_mod_cast (show 4 * L.logT + 2 ≤ 130 by omega)

/-- **The cycle degree is at most 13**: each address has at most 12 chunks, Rust's check in
`Layout::from_widths` (`WidthsChecked`,
`crates/binary-jolt-arith/src/layout.rs:540-552`), and the degree is $\max(3, 1 + d_b, 1 + d_r)$. -/
theorem cycleDegree_le_thirteen (L : StageLayout) (chunks : WidthsChecked L.widths) :
    cycleDegree L ≤ 13 := by
  have hb := chunks.1.2.1
  have hr := chunks.2.2.1
  show max 3 (max (1 + L.widths.bytecode.length) (1 + L.widths.ram.length)) ≤ 13
  omega

/-- **The error of `reduce.cycles` is at most `418 / |F|`**: its numerator is `2 + t D` with
$t \le 32$ and the cycle degree $D \le 13$. -/
theorem zicclsmCyclesErr_le (L : StageLayout) (ht : L.logT ≤ 32) (hD : cycleDegree L ≤ 13) :
    (2 + L.logT * cycleDegree L : ℝ≥0∞) / Fintype.card F128 ≤
      ((418 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have hD : L.logT * cycleDegree L ≤ 32 * 13 := Nat.mul_le_mul ht hD
  refine ENNReal.div_le_div_right ?_ _
  exact_mod_cast (show 2 + L.logT * cycleDegree L ≤ 418 by omega)

/-- **The error of `open.columns` is at most `82 / |F|`** when the committed table has at most
$2^{32}$ sheets: `(2 + 2 n) / |F|` with $n = 8 + \log P_C$ rounds when the family defers, and
`(s + 1) / |F|` with $s = \log P_T \le \log P_C$ otherwise. -/
theorem zicclsmOpeningErr_le {O : OracleBundle} {L : StageLayout} (view : TableView L O)
    (deferred : Bool) (sheets : view.logCommittedSheets ≤ 32) :
    (if deferred then (2 + 2 * openingRounds view : ℝ≥0∞) / Fintype.card F128
      else (view.logTraceSheets + 1 : ℝ≥0∞) / Fintype.card F128) ≤
      ((82 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  have hT := view.trace_le
  cases deferred
  · simp only [Bool.false_eq_true, ↓reduceIte]
    refine ENNReal.div_le_div_right ?_ _
    exact_mod_cast (show view.logTraceSheets + 1 ≤ 82 by omega)
  · simp only [↓reduceIte]
    refine ENNReal.div_le_div_right ?_ _
    exact_mod_cast (show 2 + 2 * openingRounds view ≤ 82 by
      simp only [openingRounds]
      omega)

section Bytecode

variable {O : OracleBundle} (A : ZicclsmAdmitted) (bitsOf : O.Data → A.layout.BitTable)
  {PortIn : Type} {counts : DrawCounts} (G : Geometry A.occupancy counts) {K : Type}
  [Inhabited K] (keyOf : PortIn → K)
  (pubOf : PortIn → (s : OccupiedSlot A.occupancy) →
    Publics (A.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (table : G.DrawnTables O K)

/-- **The error of the mask-2 `memory.bytecode` is at most `613 / |F|`** when
$\log K_{\mathrm{bytecode}} \le 28$; every family of the port geometry has at most 8 cycle
chunks and at most 8 base chunks (`Geometry.cycle_chunks_le`, `Geometry.base_chunks_le`). With
a family it is the hosted stage's `(M + 3 + 2 max(b, M + 1) + M (d + e)) / |F|`
(`memoryBytecodeZicclsmHostedStage_errBound_le`) with $M \le 32$ and $d, e \le 8$; without one
the plain stage's `(2b + 2) / |F|`. -/
theorem memoryBytecodeZicclsmStage_errBound_le (hb : A.layout.logKBytecode ≤ 28) :
    (memoryBytecodeZicclsmStage A bitsOf G keyOf pubOf table).errBound ≤
      ((613 : ℕ) : ℝ≥0∞) / Fintype.card F128 := by
  cases h : A.occupancy.any
  · rw [memoryBytecodeZicclsmStage_of_any_eq_false A bitsOf G keyOf pubOf table h,
      memoryBytecodeZicclsmPlainStage_errBound]
    refine ENNReal.div_le_div_right ?_ _
    exact_mod_cast (show 2 * A.layout.logKBytecode + 2 ≤ 613 by omega)
  · rw [memoryBytecodeZicclsmStage_of_any A bitsOf G keyOf pubOf table h]
    refine (memoryBytecodeZicclsmHostedStage_errBound_le A bitsOf G keyOf pubOf table
      (G.degreeBounds (fun x : ZicclsmBytecodeState A PortIn => keyOf x.claims.2)
        (fun x : ZicclsmBytecodeState A PortIn => pubOf x.claims.2)
        table G.cycle_chunks_le G.base_chunks_le)).trans
      (natCast_div_fieldCard_mono ?_)
    have hM := A.M_le
    have hMd : A.occupancy.M * (8 + 8) ≤ 32 * 16 := Nat.mul_le_mul hM le_rfl
    omega

end Bytecode

/-! ## The whole error -/

/-- The numerator of the front's error is at most 463 at $\log T \le 32$: with
`valueBindNumerator` at most 79 and $M \le 32$. -/
theorem frontChainZicclsm_numerator_le_of_logT (adm : ZicclsmAdmitted)
    (ht : adm.layout.logT ≤ 32) :
    9 * adm.layout.logT + 62 + adm.occupancy.valueBindNumerator +
      cond adm.occupancy.any (adm.occupancy.M + 2) 0 ≤ 463 := by
  have hv := adm.valueBindNumerator_le
  have hM := adm.M_le
  cases adm.occupancy.any <;> simp only [Bool.cond_true, Bool.cond_false] <;> omega

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (p : ZicclsmFrontParams adm O)
  (view : ZicclsmCommittedTable adm.memoryView O) (bitsOf : O.Data → adm.layout.BitTable)
  (mirror : MirrorSet adm.widths)
  (H : PortMemoryHooks O adm.memoryView.logKRam adm.memoryView.logT) {counts : DrawCounts}
  (G : Geometry adm.occupancy counts) (plan : ZicclsmPortPlan adm.occupancy H) {PortIn : Type}
  {ports : ℕ} (K : ZicclsmChunkKeys G adm.layout.logT)
  (ν : (s : OccupiedSlot adm.occupancy) → K.Key s → (w : ℕ) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ w) → Fin (2 ^ adm.layout.logT) →
    Fin (256 * 2 ^ view.logCommittedSheets) → F128)
  (base : PortIn → (s : OccupiedSlot adm.occupancy) →
    Publics (adm.occupancy.dim s.1) (counts.cycle s.1) (counts.base s.1))
  (tile : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ adm.occupancy.dim s.1) → F128)
  (pushW : (s : OccupiedSlot adm.occupancy) → Fin (2 ^ 1) →
    Fin (2 ^ adm.occupancy.dim s.1) → Fin (2 ^ adm.layout.logKRam) → F128) (r₀ : PortIn)
  (order : Fin ports ≃ (s : OccupiedSlot adm.occupancy) × G.Field s)
  (oracle : TraceOracle view.toSizedTable)
  (tailOf : ZicclsmChainOut view.toSizedTable bitsOf adm.occupancy.any →
    ZicclsmTailInput view.toSizedTable adm.occupancy PortIn)

/-- **The error of the `RV64I_Zicclsm` PIOP is at most $2^{11} / 2^{128}$**: the port geometry
has at most 8 cycle chunks and 8 base chunks per family and the committed table at most $2^{32}$
sheets (Rust's limits, fields of `Geometry` and `ZicclsmCommittedTable`). The numerators of
`rv64iZicclsmStage_errBound` sum to at most 1932: 463 for the front chain and 226, 130, 613, 418
and 82 for the five tail stages.

The two premises are Rust's range checks on the layout, which it runs for every configuration,
`RV64I_Zicclsm` included:
* `range`: $1 \le \log T \le 32$ (Rust caps $\log T$ at `LOG_T_MAX` $= 31$ in
  `TraceExponent::try_from` and rejects $0$ in `check_trace_exponent`,
  `crates/binary-jolt-arith/src/trace_exponent.rs:45-54`,
  `crates/binary-jolt-verifier/src/proof.rs:329-351`), $5 \le \log K_{\mathrm{ram}}$
  (`crates/binary-jolt-verifier/src/statement.rs:593-595`), $\log K_{\mathrm{ram}} \le 32$ and
  $1 \le \log K_{\mathrm{bytecode}} \le 28$ (`Layout::check_domain`,
  `crates/binary-jolt-arith/src/layout.rs:450-471`);
* `chunks`: each address has between 1 and 12 chunks of 1 to 6 bits (`Layout::from_widths`,
  `crates/binary-jolt-arith/src/layout.rs:540-552`).

`ZicclsmAdmitted` does not record them yet. It excludes the soundness error of the WHIR
opening. -/
theorem rv64iZicclsmStage_errBound_le (range : ExponentRange adm.layout.logT adm.layout.widths)
    (chunks : WidthsChecked adm.layout.widths) :
    (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile pushW r₀ order oracle
        tailOf).errBound ≤ 2 ^ 11 / 2 ^ 128 := by
  have ht : adm.layout.logT ≤ 32 := range.trace.2
  have ha : adm.layout.logKRam ≤ 32 := range.ram.2
  have hb : adm.layout.logKBytecode ≤ 28 := range.bytecode.2
  have hD : cycleDegree adm.layout ≤ 13 := cycleDegree_le_thirteen adm.layout chunks
  rw [rv64iZicclsmStage_errBound, zicclsmTailStage_errBound]
  refine (add_le_add (natCast_div_fieldCard_mono (frontChainZicclsm_numerator_le_of_logT adm ht))
    (add_le_add (add_le_add (add_le_add (add_le_add (zicclsmReadErr_le adm.layout ha ht _)
      (zicclsmValueErr_le adm.layout ht))
      (memoryBytecodeZicclsmStage_errBound_le adm bitsOf G _ _ _ hb))
      (zicclsmCyclesErr_le adm.layout ht hD))
      (zicclsmOpeningErr_le view.toSizedTable _ view.sheets_le))).trans ?_
  simp only [ENNReal.div_add_div_same, ← Nat.cast_add]
  exact natCast_div_fieldCard_le (by norm_num)

/-- **The error of the `RV64I_Zicclsm` PIOP is below one**, by `rv64iZicclsmStage_errBound_le`,
under Rust's range checks on the layout (`range`, `chunks`). -/
theorem rv64iZicclsmStage_errBound_lt_one
    (range : ExponentRange adm.layout.logT adm.layout.widths)
    (chunks : WidthsChecked adm.layout.widths) :
    (rv64iZicclsmStage adm p view bitsOf mirror H G plan K ν base tile pushW r₀ order oracle
        tailOf).errBound < 1 :=
  (rv64iZicclsmStage_errBound_le adm p view bitsOf mirror H G plan K ν base tile pushW r₀ order
    oracle tailOf range chunks).trans_lt
    (two_pow_div_fieldCard_lt_one (by norm_num))

end BinaryJoltQed.Piop.Stages
