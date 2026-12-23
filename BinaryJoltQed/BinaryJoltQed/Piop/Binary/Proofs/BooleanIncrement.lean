import BinaryJoltQed.Piop.Binary.Proofs.HighBoolean
import Batteries.Tactic.OpenPrivate

/-!
# The high increment holds bits from the record stage's claim on the cube

`TraceSources.HighAsRust` asks the Xgf128 record stage's claim (`BinaryView.HighCertified`) at
every point. Its only user, `TraceSources.highBoolean_of_highAsRust`, reads the claim at the
Boolean points of each bit and cycle, and nowhere else. A run's certificate gives the claim at
one point: the run's $(r_{\mathrm{bit}}, r_5)$ (`checked_recordPhase_highCertified`). One point
does not give a table entry, so the run's point does not suffice for that user.

This file restates the user on the Boolean cube and names the missing step from the run's point
to the cube.

## Main definitions

* `BinaryView.HighCertifiedOnCube`: the record stage's claim at every Boolean point.
* `BinaryView.HighCubeFromPoint`: the missing step. Off the cube's identity, the claim holds at
  few points.

## Main statements

* `TraceSources.highCertifiedOnCube_of_highAsRust`: `HighAsRust` gives the claim on the cube.
* `BinaryView.highBoolean_of_certifiedOnCube`, `TraceSources.highBoolean_of_certifiedOnCube`:
  the claim on the cube gives a Boolean high increment.

## What is not proved here

`HighCubeFromPoint` is a Schwartz-Zippel statement. Turning it into a certificate also needs the
run's point to be uniform and drawn after the tables are fixed. Rust absorbs the commitment
before every challenge (`commitment.rs:379`), but no certificate here yet charges that error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Binary

open Interactive Verifier.Transcript
open Protocol.Tables (IsBit)
open Integer.Bridge (wordBits)

open private isBit_sum from BinaryJoltQed.Piop.Binary.Proofs.HighBoolean

namespace BinaryView

variable {O : OracleBundle} (view : BinaryView O) (digits : DigitPointer O view.logT)

/-- **The record stage's claim on the Boolean cube.** At the Boolean point of each word bit $i$
and each cycle $j$, the high increment is the committed high words read through the pointer.

How to read it: `Protocol.bits i` is the Boolean point of index `i`, low bit first.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage/gf.rs:154` (`RegisteredProduct::prepare`) -/
def HighCertifiedOnCube (data : O.Data) (high : Fin 64 → Fin (2 ^ view.logT) → F128) : Prop :=
  ∀ (i : Fin 64) (j : Fin (2 ^ view.logT)),
    view.HighCertified digits data high (Protocol.bits (n := wordBits) i) (Protocol.bits j)

open Classical in
/-- **The missing step from the run's point to the cube.** If the record stage's claim fails at
some Boolean point, it holds at no more than `degree` times $q^{n-1}$ of the $q^n$ points
$(p, r)$, with $n = 6 + t$ and $q$ the field size.

How to read it: the claim is a polynomial identity in $(p, r)$. Failing on the cube makes the
difference a nonzero polynomial. Schwartz-Zippel bounds its zeros by its total degree. So this
holds once `degree` bounds the total degree of $\mathrm{IncHi}(p, r) - \sum_i P_i(r)\,W_i(p)$.

Why it is a named statement: no lemma here bounds the degree of the pointer factor $P_i$, and
the probability that a uniform run's point lands among those zeros is not charged.
`crates/binary-jolt-verifier/src/stages/link/binary/gf.rs:220` (`RecordReduction::new`) -/
def HighCubeFromPoint (data : O.Data) (high : Fin 64 → Fin (2 ^ view.logT) → F128)
    (degree : ℕ) : Prop :=
  ¬ view.HighCertifiedOnCube digits data high →
    (Finset.univ.filter fun x : (Fin wordBits → F128) × (Fin view.logT → F128) =>
        view.HighCertified digits data high x.1 x.2).card ≤
      degree * Fintype.card F128 ^ (wordBits + view.logT - 1)

/-- **The claim on the cube gives a Boolean high increment.** If the record stage certifies the
table `high` at every Boolean point, every entry of `high` is 0 or 1.

How to read it: this is `highBoolean_of_certified` with its premise read only where its proof
reads it.

Why each premise is there: `hCube` is the record stage's claim on the cube. `hEncodes` and
`hWords` are as in `highBoolean_of_certified`.
`crates/binary-jolt-verifier/src/stages/link/binary/gf.rs:220` (`RecordReduction::new`) -/
theorem highBoolean_of_certifiedOnCube {data : O.Data}
    {high : Fin 64 → Fin (2 ^ view.logT) → F128} {cycle : ℕ → ℕ}
    (hCube : view.HighCertifiedOnCube digits data high)
    (hEncodes : digits.Encodes data view.logRecords cycle)
    (hWords : ∀ record < 2 ^ view.logRecords, ∀ bit : Fin 64,
      IsBit (view.committed data record bit))
    (i : Fin 64) (j : Fin (2 ^ view.logT)) : IsBit (high i j) := by
  have h := hCube i j
  rw [HighCertified, highExtension_bits] at h
  rw [h]
  refine isBit_sum _ _ fun record _ => ?_
  rw [digits.digitProduct_bits hEncodes j record.isLt, bitWeight_bits]
  split
  · rw [one_mul]
    exact hWords record record.isLt i
  · rw [zero_mul]
    exact Or.inl rfl

end BinaryView

namespace TraceSources

variable {admitted : Verifier.Admitted} {O : OracleBundle} (sources : TraceSources admitted O)

/-- **`HighAsRust` gives the record stage's claim on the cube.** So the cube form asks less than
`HighAsRust`, and it is all that `highBoolean_of_highAsRust` reads. -/
theorem highCertifiedOnCube_of_highAsRust {view : BinaryView O}
    {digits : DigitPointer O view.logT} {hLogT : view.logT = admitted.logT}
    (hRust : sources.HighAsRust true view digits hLogT) (data : O.Data) :
    view.HighCertifiedOnCube digits data
      (fun i j => sources.high data i (Fin.cast (by rw [hLogT]) j)) :=
  fun _ _ => hRust data _ _

/-- **With a GF family, the claim on the cube gives Rust's high increment as bits.**

Why each premise is there: `hCube` is the record stage's claim on the cube, for the sources'
table. `hEncodes` and `hWords` are as in `BinaryView.highBoolean_of_certified`. -/
theorem highBoolean_of_certifiedOnCube {view : BinaryView O} {digits : DigitPointer O view.logT}
    (hLogT : view.logT = admitted.logT) (data : O.Data)
    (hCube : view.HighCertifiedOnCube digits data
      (fun i j => sources.high data i (Fin.cast (by rw [hLogT]) j)))
    {cycle : ℕ → ℕ} (hEncodes : digits.Encodes data view.logRecords cycle)
    (hWords : ∀ record < 2 ^ view.logRecords, ∀ bit : Fin 64,
      IsBit (view.committed data record bit)) :
    sources.HighBoolean data := fun i j => by
  have h := view.highBoolean_of_certifiedOnCube digits hCube hEncodes hWords i
    (Fin.cast (by rw [hLogT]) j)
  simpa using h

end TraceSources

end BinaryJoltQed.Piop.Binary
