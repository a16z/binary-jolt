import BinaryJoltQed.Piop.Integer.Defs.Catalogue

/-!
# What the statement registers for Xbigint

The proof header gives one record count per Xbigint class. The verifier checks the counts
against the record domains of the admitted row. It then registers every class with a positive
count, in flavour order. Each registered class gets a capacity, a call pointer, a record point
and a RAM port family. With no Xbigint record at all, nothing is registered.

Rust items and their Lean names:

* `check_bigint_header`, `validate_bigint_counts`, `validate_live`: `HeaderAdmits`, `LiveFits`.
* `present_classes`, `place_classes`: `registeredFlavours`, `registration`.
* `ClassShape::append`, `ClassShape::placed`: `RegisteredClass`, its capacity and its port.
* `log_class_records`: `RegisteredClass.logRecords`.
* `registration_phase`: `registrationPointLengths`.
* `class_pushed_count`, `pushed_count`: `pushedCount`, two pushed weights per class.
* The skip test `bigint_records == 0` of `place_classes`: `Skipped`.

## Main definitions

* `LiveFits`, `HeaderAdmits`: the header check of the Xbigint counts.
* `RegisteredClass`, `registeredFlavours`, `registration`: the registered classes.
* `Skipped`: no class is registered.
* `registrationPointLengths`, `pushedCount`: the draws that the registration fixes.
-/

namespace BinaryJoltQed.Piop.Bigint

open Ext.Bigint (Call)

/-- **A live count fits its record domain.**

Read it as: the count is at most the domain's largest count. A zero count needs a domain that
allows an absent class. A positive count needs its exponent $\lceil \log_2 n \rceil$ in the
domain's exponent mask.
`crates/binary-jolt-verifier/src/statement/bigint.rs:762` (`validate_live`) -/
def LiveFits (domain : Full.RecordDomain) (live : ℕ) : Prop :=
  live ≤ domain.maxRealRecords ∧ (live = 0 → domain.allowAbsent = true) ∧
    (live ≠ 0 → domain.presentLogRows.testBit (Full.clog2 live) = true)

/-- **The header check of the Xbigint counts.**

Read it as: the configuration has Xbigint. Without M, every M count is zero. Every Xbigint
count fits its class's record domain, and every M count fits its own domain. All records
together fit in the $2^{\log T}$ cycles.

How to read the arguments: `domain f` and `mDomain o` are the record domains of the admitted
row. `counts f` is the count of Xbigint flavour `f` and `mCounts o` that of M opcode `o`.

Why each premise: each conjunct is one rejection of `check_bigint_header`. Rust also rejects a
header that arrives after an integer placement or a registration digest. Lean does not model
that order.
`crates/binary-jolt-verifier/src/statement/bigint.rs:344` (`check_bigint_header`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:740` (`validate_bigint_counts`) -/
def HeaderAdmits (configuration : Bytecode.Configuration) (logT : ℕ)
    (domain : Fin 10 → Full.RecordDomain) (mDomain : Fin 13 → Full.RecordDomain)
    (counts : Fin 10 → ℕ) (mCounts : Fin 13 → ℕ) : Prop :=
  configuration.xbigint = true ∧
    (configuration.m = false → ∀ opcode, mCounts opcode = 0) ∧
    (∀ flavour, LiveFits (domain flavour) (counts flavour)) ∧
    (configuration.m = true → ∀ opcode, LiveFits (mDomain opcode) (mCounts opcode)) ∧
    ∑ flavour, counts flavour + ∑ opcode, mCounts opcode ≤ 2 ^ logT

/-- **One registered Xbigint class**: its flavour and its capacity.

Read it as: the class of flavour `flavour` has `capacity` records. The registration places
exactly as many record slots as the header counts, so the capacity is the live count.
`crates/binary-jolt-verifier/src/statement/bigint.rs:786` (`ClassShape::append`),
`crates/binary-jolt-verifier/src/statement/bigint.rs:827` (`ClassShape::placed`) -/
structure RegisteredClass where
  /-- The flavour index `2 · slot + op` of the class. -/
  flavour : Fin 10
  /-- The number of records of the class, which is also its live count. -/
  capacity : ℕ
  deriving DecidableEq, Repr

namespace RegisteredClass

variable (c : RegisteredClass)

/-- The Xbigint instruction of the class. -/
def call : Call := Ports.bigintCall c.flavour

/-- **The record exponent of the class**: $\lceil \log_2 B \rceil$ for the capacity $B$, the
length of the class's record point.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:208` (`log_class_records`) -/
def logRecords : ℕ := Full.clog2 c.capacity

/-- **The RAM port family of the class.** Every placed class has port tiles.
`crates/binary-jolt-verifier/src/statement/bigint.rs:827` (`ClassShape::placed`) -/
def port : Ports.PortId := Ports.PortId.ofBigint c.call

end RegisteredClass

/-- **The flavours that the statement registers**: those with a positive count, in flavour
order.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs:223` (`present_classes`) -/
def registeredFlavours (counts : Fin 10 → ℕ) : List (Fin 10) :=
  (List.finRange 10).filter fun flavour => decide (counts flavour ≠ 0)

/-- **The registered classes**, in flavour order, each with its count as capacity.
`crates/binary-jolt-verifier/src/statement/bigint.rs:406` (`place_classes`) -/
def registration (counts : Fin 10 → ℕ) : List RegisteredClass :=
  (registeredFlavours counts).map fun flavour => ⟨flavour, counts flavour⟩

/-- **Registration is skipped**: no Xbigint class has a record. Rust then places no call
pointer and no class.
`crates/binary-jolt-verifier/src/statement/bigint.rs:418` (`place_classes`) -/
def Skipped (counts : Fin 10 → ℕ) : Prop := ∑ flavour, counts flavour = 0

/-- **The record point lengths that the `BigintRegistration` phase draws**: one point per
registered class, of the class's record exponent.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:196` (`registration_phase`) -/
def registrationPointLengths (counts : Fin 10 → ℕ) : List ℕ :=
  (registration counts).map RegisteredClass.logRecords

/-- **The number of pushed weights of the record phase**: two per registered class, one for the
`Advice` source and one for the `Imm` source.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:168` (`pushed_count`),
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs:19` (`MEMBERSHIP_SOURCES`) -/
def pushedCount (counts : Fin 10 → ℕ) : ℕ := 2 * (registration counts).length

end BinaryJoltQed.Piop.Bigint
