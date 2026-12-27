import BinaryJoltQed.Piop.Binary.Proofs.MirrorDigit
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroupCert
import BinaryJoltQed.Piop.Stages.Zicclsm.Admitted
import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Zippel

/-!
# The one-hot checks of the record digits at a drawn point

Rust checks the one-hot certificates of the straddle pointers at drawn points only. The `OneHot`
member of a record batches, over the records $g$, the mirror certificate of the cycle pointer
with the equality weight $\mathrm{eq}(u_P, g)$ of the link draw $u_P$, and reads each certified
digit at the point $r_3$ that ends the cycle rounds of `router.cycles`
(`crates/binary-jolt-verifier/src/stages/link/record.rs:310-328`, the certificate's reads at
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:495-528`). Each record also carries the
unused-pointer read $G$, the sum of the stored cells of each digit with its padding coefficient
$\beta''$ (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`), multiplied by
$1 + \mathrm{used}$, so it is read exactly at the dead records.

This file states the two batched residuals over any stored digit map and proves the facts that a
round-by-round state for them needs.

* The **mirror batch** $H(u, X) = \sum_g \mathrm{eq}(u, g)\, R_g(X)$, where $R_g$ is the mirror
  residual of the digit of record $g$ with its coordinates placed among the cycle rounds. It has
  degree at most two in each round variable (`degreeOf_mirrorBatch_le`), so the rounds of
  `router.cycles`, of degree at least two, reduce it at no extra error.
* The **dead padding batch** $P(u) = \sum_{g \ge L} \mathrm{eq}(u, g)\, G_g$ over the records at or
  above the live count $L$.
* If some digit is not one-hot, $H(u, \cdot)$ is a nonzero polynomial with probability at least
  $1 - m/|F|$ over the record point $u$ of $m$ coordinates (`prob_mirrorBatch_eq_zero_le`), and
  likewise $P(u) \ne 0$ when some dead record has a nonzero padding read
  (`prob_deadPaddingBatch_eq_zero_le`).
* At the Boolean point of record $g$ the batches are $R_g$ and $G_g$, so their vanishing there
  makes the digit one-hot (`indicator_of_mirrorBatch_vertex`) and the padding read zero
  (`deadPaddingBatch_vertex`).

## Main definitions

* `DigitIndicator`: a stored digit table is the indicator of one value.
* `mirrorBatch`, `deadPaddingBatch`: the two batched residuals.
* `StraddleCycleDigitsCertifiedOneHotAll`: every certified cycle digit of every record is
  one-hot.
* `StraddleCycleDeadZero`: every cycle digit of every dead record sets no indicator.

## Main statements

* `degreeOf_mirrorBatch_le`, `prob_mirrorBatch_eq_zero_le`, `prob_deadPaddingBatch_eq_zero_le`.
* `indicator_of_mirrorBatch_vertex`, `deadPaddingBatch_vertex`.
* `pointerOneHot_cycle_of_certified`: the certified digits one-hot make the whole cycle pointer
  one-hot, since a digit of width one has one cell.
* `straddleDigitCount_eq_zero_of_cast`: a digit with at most one set cell whose cell sum is zero
  in the field sets none.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open MvPolynomial OracleComp
open Interactive (OracleBundle)
open BinaryJoltQed.Piop.Binary
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Records.PublicTiles (prefixSum cubeWeight)
open scoped ENNReal

variable {m w n : ℕ}

/-- **A stored digit table is the indicator of one value**: some value below $2^w$ has entry one
and every other entry is zero. -/
abbrev DigitIndicator (stored : Fin (2 ^ w) → F128) : Prop :=
  ∃ value < 2 ^ w, ∀ entry, stored entry = if entry.val = value then 1 else 0

/-! ## Schwartz–Zippel for a sum with equality weights -/

/-- **The sum with equality weights at the Boolean point of a record** is the record's term:
$\sum_{g < 2^m} \mathrm{eq}(\mathrm{bits}(a), g)\, e_g = e_a$. -/
theorem prefixSum_vertex (a : Fin (2 ^ m)) (e : ℕ → F128) :
    prefixSum (Integer.Front.vertex a : Fin m → F128) e (2 ^ m) = e a := by
  rw [prefixSum, Finset.sum_range]
  exact Integer.Front.at_vertex a fun i => e i

/-- **A sum with equality weights rarely vanishes**: when some term $e_k$ with $k < 2^m$ is
nonzero, $\sum_{g < 2^m} \mathrm{eq}(u, g)\, e_g$ vanishes at a uniform point $u$ with probability
at most $m/|F|$. It is the multilinear extension of $e$, a nonzero polynomial of total degree at
most $m$ (`Straddle.card_prefixSum_zero_le`). -/
theorem prob_prefixSum_eq_zero_le (e : ℕ → F128) (h : ∃ k < 2 ^ m, e k ≠ 0) :
    Pr{let u ← $ᵗ (Fin m → F128)}[prefixSum u e (2 ^ m) = 0] ≤
      (m : ℝ≥0∞) / Fintype.card F128 := by
  rw [SampleableType.prEvent_uniformSample, Fintype.card_fun, Fintype.card_fin]
  refine ENNReal.div_le_div_of_mul_le Fintype.card_pos ?_
  refine (Nat.mul_le_mul_right _ (Straddle.card_prefixSum_zero_le e h)).trans ?_
  rcases m with _ | k
  · simp
  · rw [Nat.add_sub_cancel, mul_assoc, ← pow_succ]

/-! ## The mirror batch -/

/-- **The mirror residual of the digit of record `g`**, with the digit's $w$ coordinates placed
at positions `coord` among the $n$ round variables: $R_g = D_g \bar D_g - \prod_h X_h (1 + X_h)$
for the stored table `stored g` of the digit. -/
def digitResidualAt (coord : Fin w → Fin n) (stored : ℕ → Fin (2 ^ w) → F128) (g : ℕ) :
    MvPolynomial (Fin n) F128 :=
  rename coord (OneHotMirror.mirrorResidual (digitTable (stored g)))

/-- **The mirror batch** $H(u, X) = \sum_{g < 2^m} \mathrm{eq}(u, g)\, R_g(X)$: the mirror
residuals of one digit over the $2^m$ records, batched with the equality weights of the record
point $u$. For a cycle digit, $u$ is the link draw $u_P$ and $X$ the cycle rounds of
`router.cycles`, which Rust reads at $r_3$
(`crates/binary-jolt-verifier/src/stages/link/record.rs:310-328`). -/
def mirrorBatch (m : ℕ) (coord : Fin w → Fin n) (stored : ℕ → Fin (2 ^ w) → F128)
    (u : Fin m → F128) : MvPolynomial (Fin n) F128 :=
  ∑ g ∈ Finset.range (2 ^ m), C (cubeWeight u g) * digitResidualAt coord stored g

/-- **The mirror batch has degree at most two in each round variable**, at every record point:
each residual has degree at most two in each digit coordinate
(`OneHotMirror.degreeOf_mirrorResidual_le`) and none in the other rounds. -/
theorem degreeOf_mirrorBatch_le {coord : Fin w → Fin n} (hinj : Function.Injective coord)
    (stored : ℕ → Fin (2 ^ w) → F128) (u : Fin m → F128) (j : Fin n) :
    (mirrorBatch m coord stored u).degreeOf j ≤ 2 := by
  refine (degreeOf_sum_le j _ _).trans (Finset.sup_le fun g _ => ?_)
  exact (degreeOf_C_mul_le _ _ _).trans (degreeOf_rename_le hinj (deg := fun _ => 2)
    (fun k => OneHotMirror.degreeOf_mirrorResidual_le _ k) j)

/-- Each coefficient of the mirror batch is a sum with equality weights of the residuals'
coefficients. -/
theorem coeff_mirrorBatch (coord : Fin w → Fin n) (stored : ℕ → Fin (2 ^ w) → F128)
    (u : Fin m → F128) (α : Fin n →₀ ℕ) :
    (mirrorBatch m coord stored u).coeff α =
      prefixSum u (fun g => (digitResidualAt coord stored g).coeff α) (2 ^ m) := by
  simp only [mirrorBatch, coeff_sum, coeff_C_mul, prefixSum]

/-- A digit that is not one-hot has a nonzero residual coefficient. -/
theorem exists_coeff_digitResidualAt_ne_zero {coord : Fin w → Fin n}
    (hinj : Function.Injective coord) {stored : ℕ → Fin (2 ^ w) → F128} {g : ℕ}
    (hnot : ¬ DigitIndicator (stored g)) :
    ∃ α : Fin n →₀ ℕ, (digitResidualAt coord stored g).coeff α ≠ 0 :=
  MvPolynomial.ne_zero_iff.mp ((map_ne_zero_iff _ (rename_injective coord hinj)).mpr
    (mirrorResidual_ne_zero (stored g) hnot))

/-- **A digit that is not one-hot survives the record draw**: if the digit of some record
$g < 2^m$ is not one-hot, the mirror batch at a uniform record point $u$ is the zero polynomial
with probability at most $m/|F|$. Take a coefficient $X^\alpha$ of $R_g$ that is nonzero; the
coefficient of $X^\alpha$ in $H(u, \cdot)$ is a sum with equality weights that is nonzero at
record $g$ (`prob_prefixSum_eq_zero_le`). With $m \le M$ this is within the error $(M + 1)/|F|$
that the link draw of `router.cycles` already charges. -/
theorem prob_mirrorBatch_eq_zero_le {coord : Fin w → Fin n} (hinj : Function.Injective coord)
    {stored : ℕ → Fin (2 ^ w) → F128} (h : ∃ g < 2 ^ m, ¬ DigitIndicator (stored g)) :
    Pr{let u ← $ᵗ (Fin m → F128)}[mirrorBatch m coord stored u = 0] ≤
      (m : ℝ≥0∞) / Fintype.card F128 := by
  obtain ⟨g, hg, hnot⟩ := h
  obtain ⟨α, hα⟩ := exists_coeff_digitResidualAt_ne_zero hinj hnot
  refine (prEvent_mono _ _ _ fun u (hu : mirrorBatch m coord stored u = 0) =>
    (?_ : prefixSum u (fun g => (digitResidualAt coord stored g).coeff α) (2 ^ m) = 0)).trans
    (prob_prefixSum_eq_zero_le _ ⟨g, hg, hα⟩)
  rw [← coeff_mirrorBatch, hu]
  rfl

/-- **The mirror batch at the Boolean point of a record is that record's residual**, so its
vanishing there makes the record's digit one-hot. This is how the input claim "every $R_g$ is
zero" of the round-by-round state follows from the batched one at every record point. -/
theorem indicator_of_mirrorBatch_vertex {coord : Fin w → Fin n}
    (hinj : Function.Injective coord) {stored : ℕ → Fin (2 ^ w) → F128} (a : Fin (2 ^ m))
    (h : mirrorBatch m coord stored (Integer.Front.vertex a) = 0) :
    DigitIndicator (stored a) := by
  by_contra hnot
  obtain ⟨α, hα⟩ := exists_coeff_digitResidualAt_ne_zero hinj hnot
  have e := coeff_mirrorBatch coord stored (Integer.Front.vertex a) α
  rw [h, prefixSum_vertex] at e
  exact hα e.symm

/-! ## The dead padding batch -/

/-- **The dead padding batch** $P(u) = \sum_{L \le g < 2^m} \mathrm{eq}(u, g)\, G_g$: the
unused-pointer reads `pad g` of the records at or above the live count $L$, batched with the
equality weights of the record point $u$. In Rust the read $G$ enters each record's mirror sum
with the factor $1 + \mathrm{used}$, which is one exactly at the dead records
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`). -/
def deadPaddingBatch (m live : ℕ) (pad : ℕ → F128) (u : Fin m → F128) : F128 :=
  prefixSum u (fun g => if live ≤ g then pad g else 0) (2 ^ m)

/-- **The dead padding batch at the Boolean point of a dead record** is its padding read. -/
theorem deadPaddingBatch_vertex {live : ℕ} (pad : ℕ → F128) (a : Fin (2 ^ m))
    (ha : live ≤ a.val) : deadPaddingBatch m live pad (Integer.Front.vertex a) = pad a := by
  rw [deadPaddingBatch, prefixSum_vertex]
  simp only [ha, ↓reduceIte]

/-- **A dead record with a nonzero padding read survives the record draw**: the dead padding
batch vanishes at a uniform record point with probability at most $m/|F|$. -/
theorem prob_deadPaddingBatch_eq_zero_le {live : ℕ} {pad : ℕ → F128}
    (h : ∃ g, live ≤ g ∧ g < 2 ^ m ∧ pad g ≠ 0) :
    Pr{let u ← $ᵗ (Fin m → F128)}[deadPaddingBatch m live pad u = 0] ≤
      (m : ℝ≥0∞) / Fintype.card F128 := by
  obtain ⟨g, hl, hg, hne⟩ := h
  refine prob_prefixSum_eq_zero_le (fun g => if live ≤ g then pad g else 0) ⟨g, hg, ?_⟩
  simpa only [hl, ↓reduceIte] using hne

/-! ## The one-hot claims on the committed cycle digits -/

/-- **A digit of width at most one sets at most one indicator**: it has at most one cell. Rust
certifies no such digit (`DigitZero::needs_mirror`,
`crates/binary-jolt-arith/src/mirror.rs:32-36`). -/
theorem straddleDigitCount_le_one_of_width_le_one (bit : StraddleSegment → ℕ → ℕ → Bool)
    (block : ℕ → ℕ → StraddleSegment) (digit : ℕ) {width : ℕ} (hw : width ≤ 1) :
    straddleDigitCount bit block digit width ≤ 1 := by
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hw with rfl | rfl
  · exact Nat.zero_le _
  · simp only [straddleDigitCount, Finset.sum_range_one, pow_zero]
    split <;> omega

/-- **A digit with at most one set cell whose cell sum is zero in the field sets none**: the sum
of the cells in $\mathbb{F}_{2^{128}}$ is the number of set cells modulo two. With the dead
records' digits one-hot, the vanishing padding read makes them blank. -/
theorem straddleDigitCount_eq_zero_of_cast {count : ℕ} (hle : count ≤ 1)
    (hcast : (count : F128) = 0) : count = 0 := by
  rcases Nat.le_one_iff_eq_zero_or_eq_one.mp hle with h | rfl
  · exact h
  · exact absurd hcast one_ne_zero

variable (adm : ZicclsmAdmitted) {O : OracleBundle} (view : TableView adm.layout O)

/-- The cycle digit widths of the layout, low digit first. -/
abbrev zicclsmCycleWidths : List ℕ := straddleDigitWidths adm.layout.logT

/-- **Every certified cycle digit of every record is one-hot**: at every record $g < 2^m$ of a
declared family of record dimension $m$, live or dead, every cycle digit of width at least two
sets at most one indicator. These are the digits whose mirror certificate the `OneHot` member
checks (`crates/binary-jolt-verifier/src/stages/link/pointer.rs:490-494`); the sum over the
records runs over the whole record cube
(`crates/binary-jolt-verifier/src/stages/link/record.rs:310-328`). -/
def StraddleCycleDigitsCertifiedOneHotAll (d : O.Data) : Prop :=
  ∀ family m, adm.occupancy.records family = some m → ∀ g < 2 ^ m,
    ∀ i < (zicclsmCycleWidths adm).length, 2 ≤ (zicclsmCycleWidths adm).getD i 0 →
      straddleDigitCount (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d
        family g) .cycle i ((zicclsmCycleWidths adm).getD i 0) ≤ 1

/-- **Every cycle digit of every dead record is blank**: at every record $L \le g < 2^m$ of a
declared family with live count $L$, no cycle digit sets an indicator. The `OneHot` member reads
the unused-pointer read of each digit at the dead records
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:124-159`), which an honest prover makes
zero by leaving the record blank. -/
def StraddleCycleDeadZero (d : O.Data) : Prop :=
  ∀ family m, adm.occupancy.records family = some m → ∀ g, (adm.census family).live ≤ g →
    g < 2 ^ m → ∀ i < (zicclsmCycleWidths adm).length,
      straddleDigitCount (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d
        family g) .cycle i ((zicclsmCycleWidths adm).getD i 0) = 0

variable {adm view}

/-- **One-hot certified digits make the cycle pointer one-hot** at every record below $2^m$: a
digit of width at most one has at most one cell. -/
theorem pointerOneHot_cycle_of_certified {d : O.Data}
    (hone : StraddleCycleDigitsCertifiedOneHotAll adm view d) {family : Straddle.Family}
    {m : ℕ} (hm : adm.occupancy.records family = some m) {g : ℕ} (hg : g < 2 ^ m) :
    PointerOneHot (straddleRecordBit adm.placement adm.ranks adm.layout.logKRam view d family g)
      .cycle (zicclsmCycleWidths adm) := by
  intro i hi
  rcases Nat.lt_or_ge ((zicclsmCycleWidths adm).getD i 0) 2 with hw | hw
  · exact straddleDigitCount_le_one_of_width_le_one _ _ _ (Nat.le_of_lt_succ hw)
  · exact hone family m hm g hg i hi hw

end BinaryJoltQed.Piop.Stages
