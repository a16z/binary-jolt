import BinaryJoltQed.Piop.Stages.Zicclsm.RoutedColumns
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.Entries
import BinaryJoltQed.Piop.Stages.Zicclsm.Sail.KeyLink

/-!
# The input claims of the Zicclsm PIOP from the claims of its front

The input claims of the front chain of the `RV64I_Zicclsm` PIOP (`frontChainZicclsm`) are the
vanishing mask-2 lane residual, the value bind's identity, the vanishing data side family of
`router.slots` (`ZicclsmFrontParams.dataSide`) and, beside them, the one-hot claim on the address
chunks that `router.cycles` checks (`ZicclsmChunksOneHot`); with a declared family also the fit of
every record table (`ZicclsmLinksValid`). With the claimed halt (`zicclsmHalts`) they give most of
the claims that the Sail reconstruction reads (`ZicclsmDecodedPre`):

* the lane residual is its first conjunct, by definition of the mask-2 routed witness;
* the entry term of the data side family gives the entry PC (`entryPc_of_dataSide`);
* the output terms give the output check with the record increments, once the front's port
  tables are the increments of the decoded store records (`outputs_of_dataSide`);
* the protection terms give the protection claims, once the front's protection tables are the
  admitted ones, with the key link, which leaves at each cycle a RAM word with no record
  increment (`ZicclsmAdmitted.exists_increment_eq_zero`, `protection_of_dataSide`);
* the side claims of `router.cycles` give the one-hot chunks (`chunksOneHot_of_front`);
* the fit of the record tables bounds the decoded cycles (`straddleRowsOf_cycle_lt_of_front`);
* the residual and the one-hot chunks give the coverage identity
  (`straddleCoverageHolds_of_front`);
* the rank terms of the data side family give the key link, once the base words fit
  (`straddleKeyLinkHolds_of_rankSide`);
* the claimed halt is the halt of `ZicclsmNativePre` (`finalRowHalts_of_zicclsmHalts`).

The remaining conjunct, the bound on the base words, is the field of `ZicclsmFrontGaps`,
unproved; its docstring says why it does not follow from the front's claims and which check of
Rust supplies it. The one-hot digits of `ZicclsmPre` are not needed: the reconstruction reads only
decoded values.

## Main definitions

* `ZicclsmFrontClaims`: the front's claims on committed data.
* `ZicclsmPortWritesDecoded`: the front's port tables are the decoded store increments.
* `ZicclsmProtectionParams`: the front's protection tables are the admitted ones.
* `ZicclsmFrontParams.ofAdmitted`: the front's parameters with the admitted protection tables.
* `ZicclsmFrontGaps`: the conjunct of `ZicclsmDecodedPre` that the front does not check
  (unproved).

## Main statements

* `zicclsmFrontClaims_of_pre`: the input claims of the front chain give `ZicclsmFrontClaims`.
* `ZicclsmFrontParams.protectionParams_ofAdmitted`: `ofAdmitted` has the admitted protection
  tables.
* `ZicclsmAdmitted.exists_increment_eq_zero`: under the key link, some RAM word carries no
  record increment at each cycle.
* `protection_of_dataSide`: the protection terms and the key link give the protection claims.
* `straddleCoverageHolds_of_front`: the residual and the one-hot chunks give coverage.
* `straddleRowsOf_cycle_lt_of_front`: the fit of the record tables bounds the decoded cycles.
* `zicclsmDecodedPre_of_frontClaims`: the front's claims, the claimed halt, the port and
  protection tables and the gaps give `ZicclsmDecodedPre`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Piop.Straddle (Family)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {O : OracleBundle} (adm : ZicclsmAdmitted) (p : ZicclsmFrontParams adm O)
  (view : TableView adm.layout O) (bitsOf : O.Data → adm.layout.BitTable)

/-- **The claims of the front on committed data `d`**: the mask-2 lane residual vanishes, the
value bind's identity holds, the data side family of `router.slots` vanishes, every address chunk
is one-hot, and with a declared family every record table fits the trace. These are the input
claims of `frontChainZicclsm` (`zicclsmFrontClaims_of_pre`). Rust checks the residual in
`spartan.outer` (`crates/binary-jolt-verifier/src/verifier/outer.rs:126-136`). -/
def ZicclsmFrontClaims (d : O.Data) : Prop :=
  (∀ i j, Tables.laneResidual Encoding.theta (zicclsmOuterWitness adm view bitsOf d) i j = 0) ∧
    Zicclsm.StraddleValueHolds adm view bitsOf d ∧ (∀ i, p.dataSide view bitsOf d i = 0) ∧
    ZicclsmChunksOneHot adm bitsOf d ∧
    (adm.occupancy.any = true → ZicclsmLinksValid adm view bitsOf d)

/-- **The side claims of the front chain give the one-hot chunks**, and with a family the fit
of every record table. -/
theorem zicclsmChainSide_parts {straddle : Bool} {d : O.Data}
    (h : zicclsmChainSide adm view bitsOf straddle d) :
    ZicclsmChunksOneHot adm bitsOf d ∧
      (straddle = true → ZicclsmLinksValid adm view bitsOf d) := by
  cases straddle
  · exact ⟨h, fun e => absurd e Bool.false_ne_true⟩
  · exact ⟨h.1, fun _ => h.2⟩

variable {adm p view bitsOf}

/-- **The entry term of the data side family gives the entry PC**: the table
`entry_i + PC[i, 0]` vanishes on every word bit, so in characteristic two the PC of cycle 0 is
the entry PC.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs:49-66` -/
theorem entryPc_of_dataSide {d : O.Data} (side : ∀ i, p.dataSide view bitsOf d i = 0) :
    EntryPc adm.widths (bitsField (bitsOf d)) adm.pub := by
  have h := (bitSlotPoly_eq_zero_iff _).mp (side (.inr (.inr (.inl ()))))
  exact fun i => (CharTwo.add_eq_zero.mp (h i)).symm

/-- **The front's port tables are the increments of the decoded store records** (unproved
premise): at every RAM word `k`, word bit `i` and cycle `j` the summed port write
`Σ_P WA_P[k, i, j]` of the front's parameters is the record increment that the reading of the
decoded rows adds to the RAM history. Rust adds the port writes of each writing family to the
RAM history (`crates/binary-jolt-verifier/src/claims/val_evaluation.rs:210-214`,
`RamValEvaluationSymbolic::with_port_writes`). The write tables are committed witness tables
(`PortMemoryHooks`), and the front reads them only through `p.H`. The tail ties them to the
records with the `PortWrite` member, whose target is `WA_P(a_ram, b, r_5) + μ WA_P(a_ram, b, r_4)
+ μ′ c_{Δ,P}` (`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:98-105`, lines
158-160). The drawn endpoint tables of the tail (`zicclsmPortConstTables`) read the tail's view
and never `p.H`, so they do not give this premise. -/
def ZicclsmPortWritesDecoded (p : ZicclsmFrontParams adm O) (view : TableView adm.layout O) :
    Prop :=
  ∀ d k i j, p.H.portWrites d k i j = (adm.readingOf (adm.straddleRowsOf view d)).increment k i j

/-- **The output terms of the data side family give the output check with the record
increments**: `IoMask[k] (RamFinal[k, i] + Σ_j WA[k, i, j] + ValIo[k, i])` vanishes at every RAM
word `k` and bit `i`, and the port writes are the record increments.
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs:43-51` -/
theorem outputs_of_dataSide (writes : ZicclsmPortWritesDecoded p view) {d : O.Data}
    (side : ∀ i, p.dataSide view bitsOf d i = 0) (k : Fin (2 ^ adm.layout.logKRam)) (i : Fin 64) :
    Tables.ioMask adm.widths adm.pub k *
      (Tables.ramFinal adm.widths (bitsField (bitsOf d)) adm.pub k i +
        ∑ l, (adm.readingOf (adm.straddleRowsOf view d)).increment k i l +
        Tables.valIo adm.widths adm.pub k i) = 0 := by
  have h := (bitSlotPoly_eq_zero_iff (p.outputTable bitsOf d k)).mp
    (side (.inr (.inr (.inr k)))) i
  have e : ∑ l, (adm.readingOf (adm.straddleRowsOf view d)).increment k i l =
      ∑ l, p.H.portWrites d k i l :=
    Finset.sum_congr rfl fun l _ => (writes d k i l).symm
  rw [e]
  exact h

/-- **The front's protection parameters are the admitted instance's**: the
protected-word table of the front is the mask $C$ of the admitted protected words, and its native
table is the protected-write residual $(\sum_k \mathrm{RamRa}[k, j]\, C[k])\,\mathrm{Store}[j]\,
\mathrm{Inc}[i, j]$ of the bit table. Rust weighs the protected writes by
$\gamma\,\mathrm{eq}(q, a)\,\tilde C(a)$ over the admitted ranges
(`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:320-338`, `protect`). The front's
parameters leave both tables free; `ZicclsmFrontParams.ofAdmitted` fixes them, and
`ZicclsmFrontParams.protectionParams_ofAdmitted` proves this predicate for it. -/
structure ZicclsmProtectionParams (p : ZicclsmFrontParams adm O)
    (bitsOf : O.Data → adm.layout.BitTable) : Prop where
  /-- The protected-word table is the mask of the admitted protected words. -/
  mask : p.mask = Tables.protectedMask adm.protectedWords
  /-- The native table is the protected-write residual of the bit table. -/
  native : ∀ d i j, p.native d i j =
    (∑ k, Tables.ramRa adm.widths (bitsField (bitsOf d)) k j *
        Tables.protectedMask adm.protectedWords k) *
      Tables.store adm.widths (bitsField (bitsOf d)) adm.pub j *
        Tables.incTable (bitsField (bitsOf d)) i j

variable (adm) in
/-- **The front's parameters at an admitted instance**: the port tables `H`, the protected-write
residual of the bit table `bits` as the native table, and the mask of the admitted protected
words as the protected-word table. The verifier computes both protection tables from the
admitted ranges (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:320-338`,
`protect`), so only the port tables are free. -/
def ZicclsmFrontParams.ofAdmitted (bits : O.Data → adm.layout.BitTable)
    (H : PortMemoryHooks O adm.layout.logKRam adm.layout.logT) : ZicclsmFrontParams adm O where
  H := H
  native d i j := (∑ k, Tables.ramRa adm.widths (bitsField (bits d)) k j *
      Tables.protectedMask adm.protectedWords k) *
    Tables.store adm.widths (bitsField (bits d)) adm.pub j *
      Tables.incTable (bitsField (bits d)) i j
  mask := Tables.protectedMask adm.protectedWords

variable (adm) in
/-- The front's parameters at an admitted instance have the admitted protection tables. -/
theorem ZicclsmFrontParams.protectionParams_ofAdmitted (bits : O.Data → adm.layout.BitTable)
    (H : PortMemoryHooks O adm.layout.logKRam adm.layout.logT) :
    ZicclsmProtectionParams (ZicclsmFrontParams.ofAdmitted adm bits H) bits :=
  ⟨rfl, fun _ _ _ => rfl⟩

variable (adm) in
/-- **At every cycle some RAM word carries no record increment**, under the key link. Every live
store record that names cycle `j` has the cycle's RAM index `A` as its base word, so its
increment lies on the words `A` and `A + 1` (`rowIncrement`), and the RAM has at least $2^5$
words (`ZicclsmAdmitted.ramFive`). The protection side family needs such a word to isolate the
native residual: every RAM word may be protected, since Rust bounds only the end of the code
hull by the RAM size and its start by the lowest address
(`crates/binary-jolt-verifier/src/statement.rs:117-125`,
`crates/binary-jolt-verifier/src/statement/code_end.rs:5-8`). -/
theorem ZicclsmAdmitted.exists_increment_eq_zero {bits : adm.layout.BitTable} {rows : StraddleRows}
    (link : StraddleKeyLinkHolds adm bits rows) (j : Fin (2 ^ adm.layout.logT)) :
    ∃ k : Fin (2 ^ adm.layout.logKRam), ∀ i, (adm.readingOf rows).increment k i j = 0 := by
  obtain ⟨A, hA⟩ : ∃ A, (laneParts bits adm.widths j).ramIndex.toNat = A := ⟨_, rfl⟩
  have three : 3 < 2 ^ adm.layout.logKRam :=
    lt_of_lt_of_le (by decide) (Nat.pow_le_pow_right (by decide) adm.ramFive)
  obtain ⟨k, hk, ne₀, ne₁⟩ : ∃ k < 2 ^ adm.layout.logKRam, k ≠ A ∧ k ≠ A + 1 :=
    ⟨if 2 ≤ A then 0 else 3, by split_ifs <;> omega, by split_ifs <;> omega,
      by split_ifs <;> omega⟩
  refine ⟨⟨k, hk⟩, fun i => ?_⟩
  simp only [ZicclsmAdmitted.readingOf]
  split_ifs with hs
  · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hs
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hx
    obtain ⟨glive, gcyc⟩ := List.mem_filter.mp hg
    have glive : g < (adm.census .store).live := List.mem_range.mp glive
    have gcyc : (rows .store g).cycle = j.val := of_decide_eq_true gcyc
    obtain ⟨⟨h, _⟩, hu⟩ :=
      Option.isSome_iff_exists.mp (((adm.census .store).unrank_isSome_iff g).mpr glive)
    have hpair : Zicclsm.tablePair (adm.table .store (rows .store)) g =
        some (Straddle.Family.store.pair h) := by
      show ((adm.census .store).unrank g).map (fun p => Straddle.Family.store.pair p.1) = _
      rw [hu]
      rfl
    have hj : (rows .store g).cycle < 2 ^ adm.layout.logT := by rw [gcyc]; exact j.isLt
    obtain ⟨-, base, -⟩ := link .store m hm g _ hpair hj
    rw [show (⟨(rows .store g).cycle, hj⟩ : Fin (2 ^ adm.layout.logT)) = j from Fin.ext gcyc,
      hA] at base
    simp only [rowIncrement, ← base, ne₀, ne₁, ite_false]
  · rfl

/-- **The protection terms of the data side family give the protection claims**: the table
`native[i, j] + C(k) Σ_P WA_P[k, i, j]` vanishes at every word `k`. At cycle `j` the key link
leaves a word with no record increment (`ZicclsmAdmitted.exists_increment_eq_zero`); there the
table is the native residual, which therefore vanishes (no store changes a protected word), and
then at every word `C(k)` times the record increment vanishes. The weight `C(k)` alone cannot
isolate the residual, because every RAM word may be protected.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:320-330` -/
theorem protection_of_dataSide (params : ZicclsmProtectionParams p bitsOf)
    (writes : ZicclsmPortWritesDecoded p view) {d : O.Data}
    (link : StraddleKeyLinkHolds adm (bitsOf d) (adm.straddleRowsOf view d))
    (side : ∀ i, p.dataSide view bitsOf d i = 0) :
    ProtectedStoresKeep adm.widths (bitsField (bitsOf d)) adm.pub adm.protectedWords ∧
      ∀ k i j, Tables.protectedMask (R := F128) adm.protectedWords k *
        (adm.readingOf (adm.straddleRowsOf view d)).increment k i j = 0 := by
  have table (k : Fin (2 ^ adm.layout.logKRam)) (i : Fin 64) (j : Fin (2 ^ adm.layout.logT)) :
      p.native d i j + p.mask k * p.H.portWrites d k i j = 0 :=
    (bitSlotPoly_eq_zero_iff _).mp (side (.inl (k, j))) i
  have native (i : Fin 64) (j : Fin (2 ^ adm.layout.logT)) : p.native d i j = 0 := by
    obtain ⟨k₀, h₀⟩ := adm.exists_increment_eq_zero link j
    have h := table k₀ i j
    rw [writes d k₀ i j, h₀, mul_zero, add_zero] at h
    exact h
  refine ⟨fun i j => (params.native d i j).symm.trans (native i j), fun k i j => ?_⟩
  have h := table k i j
  rw [native, zero_add, params.mask, writes d k i j] at h
  exact h

/-- **The side claims of `router.cycles` give the one-hot chunks**: every mirror coefficient of
the bit table vanishes exactly when every chunk is one-hot at every cycle
(`cycleMirrorCoeff_eq_zero_iff`). -/
theorem chunksOneHot_of_front {d : O.Data} (h : ZicclsmChunksOneHot adm bitsOf d) :
    ChunksOneHot adm.widths (bitsField (bitsOf d)) :=
  (cycleMirrorCoeff_eq_zero_iff (bitsOf d)).mp h

variable (adm) in
/-- **The record counts of the declared families sum to the reading's two counts**: the count
tables of `recordTables` are those of the declared families, and an absent family reads zero. -/
theorem countTable_sum_recordTables (rows : StraddleRows) (j : ℕ)
    (hj : j < 2 ^ adm.layout.logT) :
    ((adm.recordTables rows).map fun T => Zicclsm.countTable (F := F128) T j).sum =
      (adm.readingOf rows).count .load ⟨j, hj⟩ +
        (adm.readingOf rows).count .store ⟨j, hj⟩ := by
  unfold ZicclsmAdmitted.recordTables ZicclsmOccupancy.occupied ZicclsmAdmitted.readingOf
  cases hl : (adm.occupancy.records .load).isSome <;>
    cases hs : (adm.occupancy.records .store).isSome <;>
    simp [hl, hs]

/-- **The front's claims give the coverage identity**: at every cycle the crossing bit is the
parity of the two record counts (`crossingBit_eq_counts`, from the vanishing residual, the
one-hot chunks and the Boolean counts and increments of the decoded reading), so the crossing
bit plus the count tables of the declared families vanishes in characteristic two. Rust adds the
two counts to the crossing toggle of the Variant router
(`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect`). -/
theorem straddleCoverageHolds_of_front {d : O.Data}
    (front : ZicclsmFrontClaims adm p view bitsOf d) :
    StraddleCoverageHolds adm (bitsOf d) (adm.straddleRowsOf view d) := by
  intro j hj
  obtain ⟨bl, hl⟩ := readingOf_count_bit adm (adm.straddleRowsOf view d) .load ⟨j, hj⟩
  obtain ⟨bs, hs⟩ := readingOf_count_bit adm (adm.straddleRowsOf view d) .store ⟨j, hj⟩
  have cross := crossingBit_eq_counts (readingOf_count_bit adm _)
    (readingOf_increment_bit adm _) (chunksOneHot_of_front front.2.2.2.1) front.1 ⟨j, hj⟩ hl hs
  beta_reduce
  rw [dite_eq_left hj, cross, countTable_sum_recordTables adm _ j hj, hl, hs]
  cases bl <;> cases bs <;>
    simp [Straddle.boolF, Tables.ofBool, CharTwo.add_self_eq_zero]

/-- **The claimed halt is the halt of the native claims**: `zicclsmHalts` states the final-row
halt of the admitted instance itself. -/
theorem finalRowHalts_of_zicclsmHalts (h : zicclsmHalts adm) :
    Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub adm.statement.panic :=
  h

/-- **The front's link validity bounds the decoded cycles**: a declared family makes
`ZicclsmLinksValid` a front claim, and its slot's table names a trace cycle at every live rank.
`crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::native_reads` -/
theorem straddleRowsOf_cycle_lt_of_front {d : O.Data}
    (front : ZicclsmFrontClaims adm p view bitsOf d) {family : Family} {m : ℕ}
    (hm : adm.occupancy.records family = some m) {g : ℕ} (hg : g < (adm.census family).live) :
    (adm.straddleRowsOf view d family g).cycle < 2 ^ adm.layout.logT := by
  cases hany : adm.occupancy.any
  · exact absurd hm (adm.records_ne_some_of_any_eq_false hany family m)
  have links := front.2.2.2.2 hany
  cases family
  · exact (links ⟨false, by show (adm.occupancy.records .load).isSome = true; rw [hm]; rfl⟩).1
      g hg
  · exact (links ⟨true, by show (adm.occupancy.records .store).isSome = true; rw [hm]; rfl⟩).1
      g hg

variable (adm p view bitsOf)

/-- **The conjunct of `ZicclsmDecodedPre` that the front does not check** (unproved premise),
under the front's claims (`ZicclsmFrontClaims`) at committed data `d`, with
`rows = adm.straddleRowsOf view d` the decoded straddle rows: the successor of every live
record's base word is a RAM word. It does not follow from the front's claims: a straddling cycle
whose RAM index is `K - 1` links to a record with base word `K - 1`, and no claim of the front
reads the successor. The tail excludes it with the port member `PortBounds`
(`ZicclsmAdmitted.straddleBase_succ_lt`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs:216-282`). -/
structure ZicclsmFrontGaps : Prop where
  /-- The successor of every live record's base word is a RAM word. -/
  baseWords : ∀ d, ZicclsmFrontClaims adm p view bitsOf d →
    ∀ family m, adm.occupancy.records family = some m → ∀ g < (adm.census family).live,
      (adm.straddleRowsOf view d family g).baseWord + 1 < 2 ^ adm.layout.logKRam

variable {adm p view bitsOf}

/-- **The front's claims, the claimed halt and the gaps give the claims that the Sail
reconstruction reads**: the residual, the entry PC, the outputs with the record increments, the
one-hot chunks and the halt from the front (`entryPc_of_dataSide`, `outputs_of_dataSide`,
`chunksOneHot_of_front`, `finalRowHalts_of_zicclsmHalts`), the range of the decoded cycles from
the fit of the record tables (`straddleRowsOf_cycle_lt_of_front`), the key link from the rank
terms and the base words (`straddleKeyLinkHolds_of_rankSide`), which needs $K \le 2^{61}$
(`fits`), the protection claims from the protection terms and the key link
(`protection_of_dataSide`), coverage from the residual (`straddleCoverageHolds_of_front`), and the
base words from `ZicclsmFrontGaps`. -/
theorem zicclsmDecodedPre_of_frontClaims (fits : 2 ^ adm.layout.logKRam ≤ 2 ^ 61)
    (writes : ZicclsmPortWritesDecoded p view) (params : ZicclsmProtectionParams p bitsOf)
    (gaps : ZicclsmFrontGaps adm p view bitsOf)
    {d : O.Data} (front : ZicclsmFrontClaims adm p view bitsOf d) (halts : zicclsmHalts adm) :
    ZicclsmDecodedPre adm view bitsOf d :=
  have link := straddleKeyLinkHolds_of_rankSide fits (fun i => front.2.2.1 (.inr (.inl i)))
    (gaps.baseWords d front)
  ⟨⟨front.1, entryPc_of_dataSide front.2.2.1, outputs_of_dataSide writes front.2.2.1,
      protection_of_dataSide params writes link front.2.2.1, chunksOneHot_of_front front.2.2.2.1,
      finalRowHalts_of_zicclsmHalts halts⟩,
    ⟨fun family m hm g hg => ⟨straddleRowsOf_cycle_lt_of_front front hm hg,
        gaps.baseWords d front family m hm g hg,
        fun hs => hs ▸ adm.straddleRowsOf_delta_isSome view d g⟩,
      link, fun _ => straddleCoverageHolds_of_front front⟩⟩

end BinaryJoltQed.Piop.Stages
