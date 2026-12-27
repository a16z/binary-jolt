import BinaryJoltQed.Piop.Stages.Zicclsm.Cert

/-!
# The key link of the Zicclsm records from the rank side family

The rank side family of `router.slots` (`ZicclsmAddressBits.rankSide` at `zicclsmLinkBits`)
vanishes exactly when every live rank $g$ of a declared family has the kind code and the address
bits of the cycle $\sigma(g)$ that it names (`ZicclsmAddressBits.rankSide_zero_iff`). Rust reads
these pairs in `router.cycles`
(`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs:140-150`, `pairs`). Decoding
the two sides gives `StraddleKeyLinkHolds`:

* the record-side code of a live rank is the kind code of its class, and a cycle code equal to a
  family kind's code names that kind (`Zicclsm.decode_kindCode`);
* the record-side address bits are those of $8A$ plus those of the class offset $o < 8$, so the
  cycle's relative byte address $8\cdot\mathrm{ramIndex} \oplus (\mathrm{pos} \wedge 7)$ is
  $8A + o$ (`KeyLink.ofNat_xor_offset`, `Zicclsm.lift_injective`);
* with the RAM index and the base word below $2^{61}$ the 64-bit address does not wrap, so the
  RAM index is $A$ and the byte offset is $o$ (`Protocol.ramAddress_toNat`).

The RAM index is below $K = 2^{\log K_{ram}}$ by its decoding, and the base word is below $K$ when
its successor is; $K \le 2^{61}$ holds because the RAM words end by $2^{64}$.

## Main statements

* `straddleKeyLinkHolds_of_rankSide`: the rank side claim and the base-word bound give
  `StraddleKeyLinkHolds`.
* `ramWords_le_of_fits`: $K \le 2^{61}$ when the RAM words end by $2^{64}$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive (OracleBundle)
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.Straddle (Family Table kindCodeField)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort (OccupiedSlot)

variable {O : OracleBundle} {adm : ZicclsmAdmitted} {view : TableView adm.layout O}
  {bitsOf : O.Data → adm.layout.BitTable}

/-- The multilinear reading of a word's bits at a bit point is its lift. -/
private theorem lift_eq_mleAt_wordBit (U : BitVec 64) (q : Fin 6 → F128) :
    lift U q = mleAt q (fun b : Fin (2 ^ 6) => Tables.wordBit (R := F128) U b) := by
  simp only [EvalContext.mleAt, lift, Tables.wordBit, Tables.ofBool]

/-- **Equal address bits give the aligned address plus the offset**: if the bits of a word `U`
are, as field elements, the sum of the bits of $8A$ and of an offset $o < 8$, then
$U = 8A + o$. -/
theorem word_eq_of_wordBit_add {U : BitVec 64} {A o : ℕ} (ho : o < 8)
    (h : (fun b : Fin (2 ^ 6) => Tables.wordBit (R := F128) U b) = fun b =>
      Tables.wordBit (BitVec.ofNat 64 (8 * A)) b + Tables.wordBit (BitVec.ofNat 64 o) b) :
    U = BitVec.ofNat 64 (8 * A + o) := by
  rw [← KeyLink.ofNat_xor_offset _ _ ho]
  refine KeyLink.lift_injective fun q => ?_
  rw [KeyLink.lift_xor_eq_add, lift_eq_mleAt_wordBit, lift_eq_mleAt_wordBit,
    lift_eq_mleAt_wordBit, h]
  exact mleAt_add q _ _

/-- **The relative byte address of a RAM index and a position**: for a RAM index below $2^{61}$
and a position below 64, $(\mathrm{ramIndex} \ll 3) \oplus (\mathrm{pos} \wedge 7)$ is
$8\cdot\mathrm{ramIndex} + (\mathrm{pos} \bmod 8)$ (`Protocol.ramAddress_toNat`). -/
theorem address_toNat_of_parts {R : BitVec 64} {P : BitVec 8} (hR : R.toNat < 2 ^ 61)
    (hP : P.toNat < 64) :
    ((R <<< 3) ^^^ (P.zeroExtend 64 &&& 7#64)).toNat = 8 * R.toNat + P.toNat % 8 := by
  have eR : BitVec.ofNat 64 R.toNat = R :=
    BitVec.eq_of_toNat_eq (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt R.isLt])
  have eP : BitVec.ofNat 8 P.toNat = P :=
    BitVec.eq_of_toNat_eq (by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt P.isLt])
  have h := ramAddress_toNat R.toNat P.toNat hR hP
  rw [eR, eP] at h
  exact h

/-- **At most $2^{61}$ RAM words**: $2^{\log K_{ram}}$ words of eight bytes from some lowest
address end by $2^{64}$ (`ZicclsmAdmittedMatchesInstance.ramFits`). -/
theorem ramWords_le_of_fits {a k : ℕ} (h : a + 8 * 2 ^ k ≤ 2 ^ 64) : 2 ^ k ≤ 2 ^ 61 := by
  have e : (2 : ℕ) ^ 64 = 8 * 2 ^ 61 := by norm_num
  omega

/-- A rank with a class is live. -/
theorem Zicclsm.lt_live_of_tablePair {family : Family} {table : Table family} {g : ℕ}
    {pair : Reduce.Ports.StraddlePair} (h : Zicclsm.tablePair table g = some pair) :
    g < table.census.live := by
  refine (table.census.unrank_isSome_iff g).mp ?_
  cases hu : table.census.unrank g with
  | none => rw [Zicclsm.tablePair, Table.pairAt, hu] at h; exact absurd h (by simp)
  | some _ => rfl

/-- The class of a rank is a catalogue pair of its family. -/
theorem Zicclsm.mem_pairs_of_tablePair {family : Family} {table : Table family} {g : ℕ}
    {pair : Reduce.Ports.StraddlePair} (h : Zicclsm.tablePair table g = some pair) :
    pair ∈ family.pairs := by
  obtain ⟨p, -, rfl⟩ := Option.map_eq_some_iff.mp h
  exact List.get_mem _ _

/-- **The agreement of one rank of a declared slot gives its key link**: a rank of class `pair`
whose cycle `j` has the rank's code and address bits has the class's access kind at `j`, the
base word as its RAM index and the class offset as its byte offset, when the base word is below
$2^{61}$ and $K \le 2^{61}$. -/
theorem keyLink_of_rankAgrees (fits : 2 ^ adm.layout.logKRam ≤ 2 ^ 61) {d : O.Data}
    (s : OccupiedSlot adm.occupancy) {g : ℕ} {pair : Reduce.Ports.StraddlePair}
    (hpair : Zicclsm.tablePair (zicclsmSlotTable adm view s d) g = some pair)
    (hj : (adm.straddleRowsOf view d (slotFamily s.1) g).cycle < 2 ^ adm.layout.logT)
    (word : (adm.straddleRowsOf view d (slotFamily s.1) g).baseWord < 2 ^ 61)
    (code : zicclsmCycleCode adm (bitsOf d) (adm.straddleRowsOf view d (slotFamily s.1) g).cycle =
      (zicclsmSlotTable adm view s d).recordCode g)
    (bits : (fun b => Tables.wordBit (R := F128) (zicclsmCycleAddress adm (bitsOf d)
        (adm.straddleRowsOf view d (slotFamily s.1) g).cycle) b) =
      zicclsmRecordBits adm view s d g) :
    let j : Fin (2 ^ adm.layout.logT) := ⟨_, hj⟩
    (Constraints.Run.laneRow zicclsmConfiguration (bitsOf d) adm.widths adm.pub j).accessKind
        zicclsmConfiguration = some pair.kind ∧
      (laneParts (bitsOf d) adm.widths j).ramIndex.toNat =
        (adm.straddleRowsOf view d (slotFamily s.1) g).baseWord ∧
      (laneParts (bitsOf d) adm.widths j).pos.toNat % 8 = pair.offset := by
  intro j
  have member := Zicclsm.mem_pairs_of_tablePair hpair
  have offset := (KeyLink.pair_kind_offset member).2
  rw [Table.recordCode, show (zicclsmSlotTable adm view s d).pairAt g = some pair from hpair,
    zicclsmCycleCode, dite_eq_left hj] at code
  have record : zicclsmRecordBits adm view s d g = fun b =>
      Tables.wordBit (BitVec.ofNat 64 (8 * (adm.straddleRowsOf view d (slotFamily s.1) g).baseWord))
        b + Tables.wordBit (BitVec.ofNat 64 pair.offset) b := by
    funext b
    rw [zicclsmRecordBits, show (zicclsmSlotTable adm view s d).pairAt g = some pair from hpair]
    rfl
  rw [record] at bits
  have address := word_eq_of_wordBit_add offset bits
  rw [zicclsmCycleAddress, dite_eq_left hj] at address
  have ram : (laneParts (bitsOf d) adm.widths j).ramIndex.toNat < 2 ^ 61 :=
    (laneParts_ramIndex_lt (bitsOf d) adm.widths j).trans_le fits
  have small : 8 * (adm.straddleRowsOf view d (slotFamily s.1) g).baseWord + pair.offset <
      2 ^ 64 := by omega
  have value := congrArg BitVec.toNat address
  rw [address_toNat_of_parts ram (laneParts_pos_lt (bitsOf d) adm.widths j), BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt small] at value
  refine ⟨KeyLink.decode_kindCode (KeyLink.pair_kind_offset member).1
    ((Constraints.Run.laneRow zicclsmConfiguration (bitsOf d) adm.widths adm.pub j).accessKind
      zicclsmConfiguration) code, by omega, by omega⟩

/-- **The rank side claim and the base-word bound give the key link**: when the rank side family
vanishes, every live record's successor base word is a RAM word, and $K \le 2^{61}$, every live
record agrees with the key words of its cycle (`keyLink_of_rankAgrees`). -/
theorem straddleKeyLinkHolds_of_rankSide (fits : 2 ^ adm.layout.logKRam ≤ 2 ^ 61) {d : O.Data}
    (rank : ∀ i, (zicclsmLinkBits adm view bitsOf).rankSide d i = 0)
    (baseWords : ∀ family m, adm.occupancy.records family = some m →
      ∀ g < (adm.census family).live,
        (adm.straddleRowsOf view d family g).baseWord + 1 < 2 ^ adm.layout.logKRam) :
    StraddleKeyLinkHolds adm (bitsOf d) (adm.straddleRowsOf view d) := by
  have agree := ((zicclsmLinkBits adm view bitsOf).rankSide_zero_iff d).mp rank
  intro family m hm g pair hpair hj
  obtain ⟨s, rfl⟩ : ∃ s : OccupiedSlot adm.occupancy, slotFamily s.1 = family :=
    match family, hm with
    | .load, hm =>
      ⟨⟨false, show (adm.occupancy.records .load).isSome = true by rw [hm]; rfl⟩, rfl⟩
    | .store, hm =>
      ⟨⟨true, show (adm.occupancy.records .store).isSome = true by rw [hm]; rfl⟩, rfl⟩
  have hg : g < (adm.census (slotFamily s.1)).live := Zicclsm.lt_live_of_tablePair hpair
  obtain ⟨code, bits⟩ := agree s g hg
  have word := (Nat.lt_of_succ_lt (baseWords _ m hm g hg)).trans_le fits
  exact keyLink_of_rankAgrees fits s hpair hj word code bits

end BinaryJoltQed.Piop.Stages
