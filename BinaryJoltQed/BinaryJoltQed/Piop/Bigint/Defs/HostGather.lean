import BinaryJoltQed.Piop.Bigint.Defs.MembershipDraw

/-!
# Reading the Xbigint gather draws from a host record

`GatherDraws` holds a class's registration point $\tau$ and its two gather coefficients
$\gamma_A$, $\gamma_I$. In the full protocol these come from the host's draws. This file names
the fields a host record must expose for them, and reads `GatherDraws` from any record with
those fields. The host's Xbigint record then needs one definition to plug in.

## The fields, in Rust's order

1. `points`: one point per class, of the class's record exponent, drawn in the
   `BigintRegistration` phase in placement order.
2. The RAM endpoint coefficients, one per endpoint. They belong to the RAM gathers, so the
   reader does not use them.
3. `membership`: for each class in placement order, $\gamma_A$ and then $\gamma_I$.

## Main definitions

* `RegistrationDraws`: an abstract record with the two fields the reader uses.
* `RegistrationDraws.gather`: the `GatherDraws` of one class.
* `RegistrationDraws.classes`: the classes with their draws, for the membership gathers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Bigint

open Interactive Verifier.Transcript

/-- **The Xbigint registration draws a host record exposes**, for $n$ classes with record
exponents `logRecords`.

How to read the fields: `points j` is class $j$'s registration point $\tau_j$. `membership j 0`
and `membership j 1` are its coefficients $\gamma_{A,j}$ and $\gamma_{I,j}$.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:388` (`RegisteredBigint::register`) -/
structure RegistrationDraws (n : ℕ) (logRecords : Fin n → ℕ) where
  /-- The registration point of each class. -/
  points : ∀ j, Fin (logRecords j) → F128
  /-- The two gather coefficients of each class, `Advice` first. -/
  membership : Fin n → Fin 2 → F128

namespace RegistrationDraws

variable {O : OracleBundle} {n : ℕ} {logRecords : Fin n → ℕ}
  (d : RegistrationDraws n logRecords)

/-- **The gather draws of class $j$**, read from the record.

How to read it: `classes` are the classes' records. `hLog` says each class's record exponent
is the one the record's point has, so the point is cast along it. -/
def gather (classes : Fin n → ClassRecords O)
    (hLog : ∀ j, (classes j).reduction.logRecords = logRecords j) (j : Fin n) :
    GatherDraws (classes j).reduction :=
  ⟨fun coordinate => d.points j (Fin.cast (hLog j) coordinate), d.membership j 0,
    d.membership j 1⟩

/-- **The classes with the record's draws**, in placement order. This is `drawnClasses` at the
record's points and coefficients. -/
def classes (records : Fin n → ClassRecords O)
    (hLog : ∀ j, (records j).reduction.logRecords = logRecords j) : List (MemberClass O) :=
  drawnClasses records (fun j => (d.gather records hLog j).tau) d.membership

end RegistrationDraws

end BinaryJoltQed.Piop.Bigint
