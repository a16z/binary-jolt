import BinaryJoltQed.Piop.Stages.Zicclsm.Cert

/-!
# The input claims of the Zicclsm PIOP from the claims of its front

The input claims of the front chain of the `RV64I_Zicclsm` PIOP (`frontChainZicclsm`) are the
vanishing mask-2 lane residual, the value bind's identity, the vanishing data side family of
`router.slots` (`ZicclsmFrontParams.dataSide`) and, beside them, the one-hot claim on the address
chunks that `router.cycles` checks (`ZicclsmChunksOneHot`); with a declared family also the fit of
every record table (`ZicclsmLinksValid`). With the claimed halt (`zicclsmHalts`) they give most of
`ZicclsmPre`:

* the lane residual is its first conjunct, by definition of the mask-2 routed witness;
* the entry term of the data side family gives the entry PC (`entryPc_of_dataSide`);
* the output terms give the output check with the record increments, once the front's port
  tables are the increments of the decoded store records (`outputs_of_dataSide`);
* the side claims of `router.cycles` give the one-hot chunks (`chunksOneHot_of_front`);
* the claimed halt is the halt of `ZicclsmNativePre` (`finalRowHalts_of_zicclsmHalts`).

The other conjuncts are the fields of `ZicclsmFrontGaps`, unproved; its docstring says why each
does not follow from the front's claims and which check of Rust supplies it.

## Main definitions

* `ZicclsmFrontClaims`: the front's claims on committed data.
* `ZicclsmPortWritesDecoded`: the front's port tables are the decoded store increments.
* `ZicclsmFrontGaps`: the conjuncts of `ZicclsmPre` that the front does not check (unproved).

## Main statements

* `zicclsmFrontClaims_of_pre`: the input claims of the front chain give `ZicclsmFrontClaims`.
* `zicclsmPre_of_frontClaims`: the front's claims, the claimed halt, the port tables and the
  gaps give `ZicclsmPre`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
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

/-- **The input claims of `router.cycles` after a stage `s` give the one-hot chunks**, and with a
family the fit of every record table, beside the input claims of `s`. -/
theorem cyclesCarry_pre (Delta : ZicclsmFrontOut adm → O.Data → Prop)
    (G : ZicclsmSlotGathers O (ZicclsmFrontOut adm)) (straddle : Bool)
    (s : Stage O SpartanOuterInput
      (ZicclsmSlotsOutput adm.layout.logT (ZicclsmFrontOut adm) straddle))
    {x : SpartanOuterInput} {d : O.Data}
    (h : (zicclsmCyclesCarry p view bitsOf Delta G straddle s).Pre x d) :
    s.Pre x d ∧ ZicclsmChunksOneHot adm bitsOf d ∧
      (straddle = true → ZicclsmLinksValid adm view bitsOf d) := by
  cases straddle
  · exact ⟨h.1, h.2, fun e => absurd e Bool.false_ne_true⟩
  · exact ⟨h.1, h.2.1, fun _ => h.2.2⟩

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
`RamValEvaluationSymbolic::with_port_writes`); the front's parameters leave the tables free, so
this is a fact about the tables that the verifier fixes, not a check. -/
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

/-- **The side claims of `router.cycles` give the one-hot chunks**: every mirror coefficient of
the bit table vanishes exactly when every chunk is one-hot at every cycle
(`cycleMirrorCoeff_eq_zero_iff`). -/
theorem chunksOneHot_of_front {d : O.Data} (h : ZicclsmChunksOneHot adm bitsOf d) :
    ChunksOneHot adm.widths (bitsField (bitsOf d)) :=
  (cycleMirrorCoeff_eq_zero_iff (bitsOf d)).mp h

/-- **The claimed halt is the halt of the native claims**: the admitted instance on the equal
layout of the tail is the same instance (`ZicclsmAdmitted.onLayout_eq`). -/
theorem finalRowHalts_of_zicclsmHalts {admitted : Admitted} {hL : adm.layout = admitted.layout}
    (h : zicclsmHalts adm hL) :
    Constraints.Run.FinalRowHalts zicclsmConfiguration adm.widths adm.pub adm.statement.panic := by
  rw [zicclsmHalts, ZicclsmAdmitted.onLayout_eq] at h
  exact h

variable (adm p view bitsOf)

/-- **The conjuncts of `ZicclsmPre` that the front does not check** (unproved premises). Each
field assumes the front's claims (`ZicclsmFrontClaims`) at committed data `d`, with
`rows = adm.straddleRowsOf view d` the decoded straddle rows and `R` their reading.

* `protection`: no store and no record changes a protected word. The protection side family
  gives `native[i, j] + C(k) Σ_P WA_P[k, i, j] = 0` at every word `k`, but `p.native` and
  `p.mask` are free parameters: with both zero the family vanishes whatever the stores write.
  Rust weighs the record increments at the protected words in `memory.read`
  (`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs:320-330`, `protect`).
* `baseWords`: the successor of every live record's base word is a RAM word. The front reads a
  record only through its decoded pointers and increment, so a record at the last RAM word
  passes it. Rust stores the base word as `log K_ram` digit blocks
  (`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment`).
* `keyLink`: every live record agrees with the key words of its cycle. The rank side family
  compares the kind code and the address bits of a rank with those of its cycle; reading these
  as the access kind, the RAM word and the byte offset of the lane row needs the decoding of
  `zicclsmLinkBits`, which is not proved here. Rust reads the pairs in `router.cycles`
  (`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:140-150`, `pairs`).
* `coverage`: with a declared family the records cover the crossing cycles. It is a parity
  identity of the Variant router's crossing toggle inside the lane residual
  (`Zicclsm.coverage_parity`), whose extraction from the residual is not proved here
  (`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect`).
* `digits`: the digits of every live record are one-hot. No claim of the front reads the digit
  cells one by one: a cycle digit block with two set indicators decodes to some cycle, and the
  front checks only that decoded value. Rust checks it with the `OneHot` record member of
  `reduce.cycles`
  (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:77-90`). -/
structure ZicclsmFrontGaps : Prop where
  /-- No store and no record changes a protected word. -/
  protection : ∀ d, ZicclsmFrontClaims adm p view bitsOf d →
    ProtectedStoresKeep adm.widths (bitsField (bitsOf d)) adm.pub adm.protectedWords ∧
      ∀ k i j, Tables.protectedMask (R := F128) adm.protectedWords k *
        (adm.readingOf (adm.straddleRowsOf view d)).increment k i j = 0
  /-- The successor of every live record's base word is a RAM word. -/
  baseWords : ∀ d, ZicclsmFrontClaims adm p view bitsOf d →
    ∀ family m, adm.occupancy.records family = some m → ∀ g < (adm.census family).live,
      (adm.straddleRowsOf view d family g).baseWord + 1 < 2 ^ adm.layout.logKRam
  /-- Every live record agrees with the key words of its cycle. -/
  keyLink : ∀ d, ZicclsmFrontClaims adm p view bitsOf d →
    StraddleKeyLinkHolds adm (bitsOf d) (adm.straddleRowsOf view d)
  /-- With a declared family the records cover the crossing cycles. -/
  coverage : ∀ d, ZicclsmFrontClaims adm p view bitsOf d → adm.occupancy.any = true →
    StraddleCoverageHolds adm (bitsOf d) (adm.straddleRowsOf view d)
  /-- The digits of every live record are one-hot. -/
  digits : ∀ d, ZicclsmFrontClaims adm p view bitsOf d → StraddleDigitsOneHot adm view d

variable {adm p view bitsOf}

/-- **The front's claims, the claimed halt and the gaps give the input claims of the Zicclsm
PIOP**: the residual, the entry PC, the outputs with the record increments, the one-hot chunks
and the halt from the front (`entryPc_of_dataSide`, `outputs_of_dataSide`,
`chunksOneHot_of_front`, `finalRowHalts_of_zicclsmHalts`), the range of the decoded tables from
the one-hot digits and the base words (`ZicclsmAdmitted.straddleTablesValid_of_oneHot`), and the
rest from `ZicclsmFrontGaps`. -/
theorem zicclsmPre_of_frontClaims {admitted : Admitted} {hL : adm.layout = admitted.layout}
    (writes : ZicclsmPortWritesDecoded p view) (gaps : ZicclsmFrontGaps adm p view bitsOf)
    {d : O.Data} (front : ZicclsmFrontClaims adm p view bitsOf d) (halts : zicclsmHalts adm hL) :
    ZicclsmPre adm view bitsOf d := by
  have digits := gaps.digits d front
  exact ⟨⟨front.1, entryPc_of_dataSide front.2.2.1, outputs_of_dataSide writes front.2.2.1,
      gaps.protection d front, chunksOneHot_of_front front.2.2.2.1,
      finalRowHalts_of_zicclsmHalts halts⟩,
    ⟨adm.straddleTablesValid_of_oneHot digits (gaps.baseWords d front), gaps.keyLink d front,
      gaps.coverage d front⟩, digits⟩

end BinaryJoltQed.Piop.Stages
