import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Ported.Keccak.IdleRows

/-!
# The flags of a Keccak row from the link's checks

`cubeSum_keccakIncrement_of_idle` asks each row of a Keccak table to set no flag, or the one flag
of a called flavour. This file splits that premise into the two facts that Rust's checks give.

* At most one flag is set (`KeccakFlagsExclusive`). Each flag is one committed bit. The Keccak
  link's `GroupFlags` member is a zero-check of `eq · prefix · Fl_1 · Fl_0` with claimed sum
  zero, which forces `Fl_0 · Fl_1 = 0` on every row up to its soundness error.
* A set flag is of a called flavour (`KeccakFlagsCalled`). The link's `LinkWeights` and
  `LinkCount` members tie each flagged row to a trace cycle that calls its flavour, and only a
  flavour the key's bytecode holds is called.

No Lean statement of the Keccak link's members exists yet, so both facts are named premises here.

## Main definitions

* `KeccakFlagsExclusive`, `KeccakFlagsCalled`: the two facts about a row's flags.

## Main statements

* `keccakCalledOrIdle_of_flags`: together they give `KeccakCalledOrIdle`.
-/

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open BinaryJoltQed.Piop.Ports (KeccakPortRecord)

/-- **At most one flag of a row is set.** This is what the Keccak link's `GroupFlags` member
checks: the product of the two flags is zero on every row. The flags are bits by construction.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:206` (`link_members`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:63` (`input_terms`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/shape.rs:17` (`FLAG_BITS`) -/
def KeccakFlagsExclusive (record : KeccakPortRecord) : Prop :=
  ¬(record.flags[(0 : Fin 2)] = true ∧ record.flags[(1 : Fin 2)] = true)

/-- **Every set flag of a row is of a called flavour.** Read `called f` as: the key's bytecode
calls flavour `f`.

Rust gets this from the link to the trace. `LinkWeights` and `LinkCount` weigh each row's flags
by its cycle pointer, against the trace's per-flavour call claims, and a flavour the bytecode
lacks has no call. The lowering keeps only called flavours.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:153` (`link_members`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:379` (`early_members`),
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs:174` (`FamilyLowering::new`) -/
def KeccakFlagsCalled (called : Fin 2 → Bool) (record : KeccakPortRecord) : Prop :=
  ∀ f : Fin 2, record.flags[f] = true → called f = true

/-- A vector of two flags is the vector of its two entries. -/
theorem flags_eq_pair (flags : Vector Bool 2) :
    flags = #v[flags[(0 : Fin 2)], flags[(1 : Fin 2)]] := by
  refine Vector.ext fun i hi => ?_
  interval_cases i <;> rfl

/-- **A row with at most one flag, of a called flavour, is called or idle.** -/
theorem keccakCalledOrIdle_of_flags {called : Fin 2 → Bool} {record : KeccakPortRecord}
    (exclusive : KeccakFlagsExclusive record) (calledFlags : KeccakFlagsCalled called record) :
    KeccakCalledOrIdle called record := by
  unfold KeccakFlagsExclusive at exclusive
  unfold KeccakCalledOrIdle KeccakIdle KeccakCalled
  have flag0 := calledFlags 0
  have flag1 := calledFlags 1
  rw [flags_eq_pair record.flags]
  cases h0 : record.flags[(0 : Fin 2)] <;> cases h1 : record.flags[(1 : Fin 2)] <;>
    simp_all +decide

end BinaryJoltQed.Piop.Reduce.Ports.Ported
