import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Bigint
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Increment

/-!
# The Xbigint descriptor follows the Xbigint records

The increment summand of a ported family sums to the family's true increment when the
descriptor's tables follow the family's records (`PortedDescriptor.IncrementLaws`). This file
proves those laws for the descriptor of an Xbigint class, against the reads built from the same
committed records.

The laws need two facts about the records. The class's public live count is the number of
committed records, and the admitted capacity holds them. Unlike a Keccak partition, no premise
on the records' flavours is needed: a class has one flavour, and its records commit no flags.

## Main statements

* `bigintDescriptor_incrementLaws`: the Xbigint descriptor meets the increment laws.
* `cubeSum_bigintIncrement`: its increment summand sums to the class's true increment.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Ports (BigintPortRecord PortRecord bigintCall callAccesses laneIncrement)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord)
open Memory.Read.Epoch1 (Endpoint FamilyReads pointWeight)
open Straddle (wordBits)

variable {O : OracleBundle} {S : Type}

/-- Row `r` of the reads is the committed form of record `r`. -/
theorem bigintReads_getElem (flavour : Fin 10) (records : List (BigintPortRecord flavour))
    (endpoints : List Endpoint) (r : ℕ)
    (h : r < (bigintReads flavour records endpoints).records.length) :
    (bigintReads flavour records endpoints).records[r] =
      CommittedRecord.ofPort (.bigint flavour (records[r]'(by simpa [bigintReads] using h))) := by
  simp [bigintReads]

/-- A record of an Xbigint class has one access per port of its class. -/
theorem bigint_accesses_length (flavour : Fin 10) (record : BigintPortRecord flavour) :
    (PortRecord.bigint flavour record).accesses.length = bigintPortCount flavour := by
  simp [PortRecord.accesses, callAccesses, bigintPortCount]

/-- Port `π` of a record has the word count $n_\pi$ of the descriptor. -/
theorem bigint_access_words (flavour : Fin 10) (record : BigintPortRecord flavour)
    (π : Fin (bigintPortCount flavour))
    (h : (π : ℕ) < (PortRecord.bigint flavour record).accesses.length) :
    ((PortRecord.bigint flavour record).accesses[(π : ℕ)]).words = bigintWords flavour 0 π := by
  simp [PortRecord.accesses, callAccesses, bigintWords]
  rfl

/-- Port `π` of a record reads the record's increment words when it is written. -/
theorem bigint_access_increment (flavour : Fin 10) (record : BigintPortRecord flavour)
    (π : Fin (bigintPortCount flavour))
    (h : (π : ℕ) < (PortRecord.bigint flavour record).accesses.length) :
    ((PortRecord.bigint flavour record).accesses[(π : ℕ)]).increment =
      laneIncrement ((bigintCall flavour).ports[(π : ℕ)]'π.isLt).direction
        ((bigintCall flavour).ports[(π : ℕ)]'π.isLt).words record.increment := by
  simp [PortRecord.accesses, callAccesses]
  rfl

/-- **A port without an output view has no increment.** Only the written port reads the
record's increment words. -/
theorem bigint_unrouted_increment (flavour : Fin 10) (record : BigintPortRecord flavour)
    (π : Fin (bigintPortCount flavour))
    (h : (π : ℕ) < (PortRecord.bigint flavour record).accesses.length) (lane : ℕ)
    (routed : bigintRoutes flavour 0 π = false) :
    ((PortRecord.bigint flavour record).accesses[(π : ℕ)]).increment lane = 0 := by
  rw [bigint_access_increment flavour record π h]
  simp [laneIncrement, show ((bigintCall flavour).ports[(π : ℕ)]'π.isLt).direction.writes = false
    from routed]

/-- Every word count fits the lane cube. -/
theorem bigintWords_le (flavour : Fin 10) (f : Fin 1) (π : Fin (bigintPortCount flavour)) :
    bigintWords flavour f π ≤ 2 ^ bigintLaneBits flavour :=
  calc bigintWords flavour f π
      ≤ 2 ^ Nat.clog 2 (bigintWords flavour 0 π) := Nat.le_pow_clog (by norm_num) _
    _ ≤ 2 ^ bigintLaneBits flavour :=
        Nat.pow_le_pow_right (by norm_num)
          (Finset.le_sup (f := fun π : Fin (bigintPortCount flavour) =>
            Nat.clog 2 (bigintWords flavour 0 π)) (Finset.mem_univ π))

/-- A table of `capacity` rows fits the record cube. -/
theorem le_two_pow_bigintRecordBits {n capacity : ℕ} (fits : n ≤ capacity) :
    n ≤ 2 ^ bigintRecordBits capacity := by
  have := Nat.lt_size_self (capacity - 1)
  unfold bigintRecordBits
  omega

variable (flavour : Fin 10) (capacity live : ℕ)
  (records : O.Data → List (BigintPortRecord flavour)) (p : Fin 6 → F128)
  (endpoints : S → List Endpoint)
  (geometry : PortedGeometry O S (bigintLaneBits flavour) (bigintRecordBits capacity) 1
    (bigintPortCount flavour))

/-- **The Xbigint descriptor meets the increment laws** against the reads of the same records,
with the endpoints that the bridge registered for the statement.

Why each premise is there:
* `fits`: the class's admitted capacity holds its live records. Rust checks it when it builds
  the tile table.
* `counted`: the public live count is the number of committed records. The selector reads the
  public count, and the true increment reads the records.

`crates/binary-jolt-verifier/src/statement/bigint/ports.rs:383` (`port_family`) -/
theorem bigintDescriptor_incrementLaws (statement : S) (data : O.Data) (fits : live ≤ capacity)
    (counted : (records data).length = live) :
    (bigintDescriptor flavour capacity live records p endpoints geometry).IncrementLaws
      statement data (bigintReads flavour (records data) (endpoints statement)) p
      (fun _ => (0 : Fin 1)) where
  fits := by
    show (bigintReads flavour (records data) (endpoints statement)).records.length ≤
      2 ^ bigintRecordBits capacity
    simpa [bigintReads, counted] using le_two_pow_bigintRecordBits fits
  selector f record := by
    show bigintSelector live f record = _
    have hf : (0 : Fin 1) = f := Subsingleton.elim _ _
    by_cases h : vertexIndex record < live
    · rw [dite_eq_left_of_eq_true (by simpa [bigintReads, counted] using h)]
      simp [bigintSelector, h, hf]
    · rw [dite_eq_right_of_eq_false (by simpa [bigintReads, counted] using h)]
      simp [bigintSelector, h]
  ports_le r := by
    have hr : (r : ℕ) < (records data).length := by simpa [bigintReads] using r.2
    have key : (bigintReads flavour (records data) (endpoints statement)).records[r] =
        CommittedRecord.ofPort (.bigint flavour ((records data)[(r : ℕ)]'hr)) :=
      bigintReads_getElem _ _ _ r r.2
    rw [key]
    exact (bigint_accesses_length _ _).le
  words r π := by
    have hr : (r : ℕ) < (records data).length := by simpa [bigintReads] using r.2
    have key : (bigintReads flavour (records data) (endpoints statement)).records[r] =
        CommittedRecord.ofPort (.bigint flavour ((records data)[(r : ℕ)]'hr)) :=
      bigintReads_getElem _ _ _ r r.2
    generalize hrec : (bigintReads flavour (records data) (endpoints statement)).records[r] = rec
    rw [key] at hrec
    subst hrec
    have hπ : (π : ℕ) < (PortRecord.bigint flavour ((records data)[(r : ℕ)]'hr)).accesses.length :=
      (bigint_accesses_length _ _).symm ▸ π.2
    split
    next h' => exact (bigint_access_words _ _ π h').symm
    next h' => exact absurd hπ h'
  lanes f π := bigintWords_le flavour f π
  increment record h π hπ lane := by
    have hr : vertexIndex record < (records data).length := by simpa [bigintReads] using h
    show bigintIncrement flavour p (records data) π lane record = _
    generalize hrec : (bigintReads flavour (records data) (endpoints statement)).records[
      vertexIndex record]'h = rec at hπ ⊢
    rw [bigintReads_getElem] at hrec
    subst hrec
    simp only [bigintIncrement, CommittedRecord.ofPort] at hπ ⊢
    rw [List.getElem?_eq_getElem hr]
    simp only
    rw [List.getElem?_eq_getElem hπ]
    rfl
  unrouted r π hπ lane routed small := by
    have general : ∀ rec : CommittedRecord,
        rec = CommittedRecord.ofPort (.bigint flavour
          ((records data)[(r : ℕ)]'(by simpa [bigintReads] using r.2))) →
        ∀ hπ : (π : ℕ) < rec.accesses.length, rec.accesses[(π : ℕ)].increment lane = 0 := by
      rintro _ rfl hπ
      exact bigint_unrouted_increment flavour _ π hπ lane routed
    have key : (bigintReads flavour (records data) (endpoints statement)).records[r] =
        CommittedRecord.ofPort (.bigint flavour
          ((records data)[(r : ℕ)]'(by simpa [bigintReads] using r.2))) :=
      bigintReads_getElem _ _ _ r r.2
    exact general _ key hπ
  out _ _ _ := rfl

/-- **The Xbigint increment summand sums to the class's true increment**: the cube sum of
$\sum_\pi s\,[\ell < n_\pi]\,\Delta_\pi\,\omega_{{\rm Out},\pi}$ is the `RamPost` weights on the
committed increments. The premises are those of `bigintDescriptor_incrementLaws`. -/
theorem cubeSum_bigintIncrement (statement : S) (data : O.Data) (fits : live ≤ capacity)
    (counted : (records data).length = live) :
    Hosted.cubeSum ((bigintDescriptor flavour capacity live records p endpoints geometry)
        |>.incrementSummand statement data) =
      (bigintReads flavour (records data) (endpoints statement)).incrementPart p :=
  PortedDescriptor.cubeSum_incrementSummand
    (bigintDescriptor_incrementLaws flavour capacity live records p endpoints geometry statement
      data fits counted)

end BinaryJoltQed.Piop.Reduce.Ports.Ported
