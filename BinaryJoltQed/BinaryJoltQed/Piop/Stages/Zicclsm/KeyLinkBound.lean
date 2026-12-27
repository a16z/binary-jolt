import BinaryJoltQed.Piop.KeyLink.Bounds
import BinaryJoltQed.Piop.Stages.Zicclsm.KeyLink
import ToMathlib.Algebra.MvPolynomial.SchwartzZippel

/-!
# The straddle key link against random draws

A key mismatch at a live record makes the difference of the two sides of the key link a nonzero
polynomial in the draws. In the coefficients and the record point it has degree at most
$m + 1$: one for the coefficients and at most $m$ for the multilinear record weight. The address
is lifted at a bit point $b$, and a word lifts to a multilinear polynomial of degree at most six
in $b$. The Schwartz-Zippel lemma then bounds the bad draws.

At capacity one ($m = 0$) the record point is empty and the bounds read $|F|$ out of $|F|^2$
coefficient draws and $7\,|F|^7$ out of $|F|^8$ draws of coefficients and bit point.

## Main results

* `card_keyLink_bad_le`: the bad draws of the key link at fixed addresses.
* `card_tableKeyLink_bad_le`: the bad draws of a decoded table's key link.
* `card_tableKeyLink_bad_le_of_logRecords_eq_zero`: the same at capacity one.
-/

namespace BinaryJoltQed.Piop.Stages.Zicclsm

open scoped BigOperators
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Piop.Straddle (Family Table)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The key link at random draws.** If the trace key at some live record's cycle differs from
the record key, at most $(m + 1)\,|F|^{m+1}$ of the $|F|^{m+2}$ draws of the coefficient pair
and the record point satisfy the key link. -/
theorem card_keyLink_bad_le {F : Type} [Field F] [Fintype F] [DecidableEq F] (logT : ℕ)
    (T : RecordTable) {traceCode traceAddress recordCode recordAddress : ℕ → F}
    (inside : ∀ g < T.live, T.pointer g < 2 ^ logT) (fits : T.live ≤ 2 ^ T.logRecords)
    (bad : ∃ g < T.live, traceCode (T.pointer g) ≠ recordCode g ∨
      traceAddress (T.pointer g) ≠ recordAddress g) :
    (Finset.univ.filter fun draw : (Fin 2 → F) × (Fin T.logRecords → F) =>
        KeyLinkAt logT T traceCode traceAddress recordCode recordAddress
          (KeyCoefficients.ofVector draw.1) draw.2).card ≤
      (T.logRecords + 1) * Fintype.card F ^ (T.logRecords + 1) := by
  refine Eq.trans_le ?_ (KeyLink.card_keyLink_bad_le logT T inside fits bad)
  exact congrArg Finset.card (Finset.filter_congr fun _ _ => Iff.rfl)

variable {family : Family}

/-- **The pair link at random draws.** If some live record of a valid table points outside the
trace or disagrees with its cycle's key words, at most $(m + 7)\,|F|^{m+7}$ of the $|F|^{m+8}$
draws of the coefficient pair, the bit point and the record point satisfy the key link. -/
theorem card_tableKeyLink_bad_le (logT : ℕ) (table : Table family) (valid : table.Valid)
    (cycles : ℕ → KeyCycle)
    (bad : ∃ g < table.census.live, ∃ pair, tablePair table g = some pair ∧
      ¬((table.row g).cycle < 2 ^ logT ∧
        KeyAgrees (cycles (table.row g).cycle) pair (table.row g).baseWord)) :
    (Finset.univ.filter fun draw :
        (Fin 2 → F128) × (Fin 6 → F128) × (Fin table.logRecords → F128) =>
        TableKeyLinkAt logT table cycles (KeyCoefficients.ofVector draw.1) draw.2.1
          draw.2.2).card ≤
      (table.logRecords + 7) * Fintype.card F128 ^ (table.logRecords + 7) := by
  obtain ⟨g, live, pair, hp, mismatch⟩ := bad
  refine Eq.trans_le ?_ (KeyLink.card_tableKeyLink_bad_le logT table valid
    (fun j => (cycles j).code) (fun j => (cycles j).address)
    ⟨g, live, pair, hp, fun ⟨i, c, a⟩ => mismatch ⟨i, c, a⟩⟩)
  exact congrArg Finset.card (Finset.filter_congr fun _ _ => Iff.rfl)

/-- **The pair link at capacity one.** For a table of record dimension zero the bad draws of
the coefficient pair and the bit point number at most $7\,|F|^7$ of $|F|^8$. -/
theorem card_tableKeyLink_bad_le_of_logRecords_eq_zero (logT : ℕ) (table : Table family)
    (valid : table.Valid) (zero : table.logRecords = 0) (cycles : ℕ → KeyCycle)
    (bad : ∃ g < table.census.live, ∃ pair, tablePair table g = some pair ∧
      ¬((table.row g).cycle < 2 ^ logT ∧
        KeyAgrees (cycles (table.row g).cycle) pair (table.row g).baseWord)) :
    (Finset.univ.filter fun draw :
        (Fin 2 → F128) × (Fin 6 → F128) × (Fin table.logRecords → F128) =>
        TableKeyLinkAt logT table cycles (KeyCoefficients.ofVector draw.1) draw.2.1
          draw.2.2).card ≤
      7 * Fintype.card F128 ^ 7 := by
  simpa only [zero, Nat.zero_add] using card_tableKeyLink_bad_le logT table valid cycles bad

end BinaryJoltQed.Piop.Stages.Zicclsm
