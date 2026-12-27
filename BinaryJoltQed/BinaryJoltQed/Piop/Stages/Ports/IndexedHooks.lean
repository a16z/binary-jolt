import BinaryJoltQed.Piop.Stages.Ports.Read

/-!
# Port hooks indexed by the port input and the bit point

The read-address table `RA_P` of a port family is not a function of the committed data alone.
Rust binds the port weights at points drawn before `memory.read`, among them the bit point
(`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs:199-201` binds the trace
weight at `r_bit`), and the port input fixes the rest. Indexing `RA_P` by the port input alone
is not enough: for one load record that reads bit 0 of word 0 at cycle 0, the pushed weight is
`eq(r_bit, 0)`, so the access sum is `1` at the bit point `0` and `0` at the bit point
`(1, 0, 0, 0, 0, 0)`, for the same port input, word and cycle.

`IndexedPortHooks` therefore indexes each `RA_P` by the port input `r` and the bit point `p`.
At a fixed `(r, p)` it gives the hooks `PortMemoryHooks` that `memory.read` with ports reads
(`IndexedPortHooks.toMemoryHooks`); the accessor and writer counts do not depend on `(r, p)`, so
neither do the draws and the sent values. `ReadPortsIndexedInput` is the input of `memory.read`
with the port input beside it, and `IndexedInputHolds` its input claims at the hooks of its own
`(r, p)`.

## Main definitions

* `IndexedPortHooks`, `IndexedPortHooks.toMemoryHooks`, `PortMemoryHooks.indexed`: the hooks
  indexed by `(r, p)`, their value at one `(r, p)`, and hooks that ignore `(r, p)`.
* `ReadPortsIndexedInput`, `IndexedInputHolds`: the input with the port input, and its claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction OracleComp
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)

/-- **Port hooks indexed by the port input and the bit point**: the accessors and writers as in
`PortMemoryHooks`, with the read-address table of each accessor a function of the port input `r`
and the bit point `p`. -/
structure IndexedPortHooks (PortIn : Type) (O : OracleBundle) (a t : ℕ) where
  /-- The number of accessors, the families that read their old words virtually. -/
  accessors : ℕ
  /-- The number of writers. -/
  writers : ℕ
  /-- The read-address table of each accessor at the port input `r` and the bit point `p`. -/
  portRa : PortIn → (Fin 6 → F128) → Fin accessors → O.Data → Fin (2 ^ a) → Fin (2 ^ t) → F128
  /-- The write table of each writer. -/
  portWa : Fin writers → O.Data → Fin (2 ^ a) → Fin 64 → Fin (2 ^ t) → F128

variable {PortIn : Type} {O : OracleBundle} {a t : ℕ}

/-- **The hooks at one port input and bit point**, the hooks that `memory.read` with ports reads
when its input carries `r` and `p`. -/
def IndexedPortHooks.toMemoryHooks (H : IndexedPortHooks PortIn O a t) (r : PortIn)
    (p : Fin 6 → F128) : PortMemoryHooks O a t :=
  ⟨H.accessors, H.writers, H.portRa r p, H.portWa⟩

/-- **Hooks that ignore the port input and the bit point.** -/
def PortMemoryHooks.indexed (H : PortMemoryHooks O a t) (PortIn : Type) :
    IndexedPortHooks PortIn O a t :=
  ⟨H.accessors, H.writers, fun _ _ => H.portRa, H.portWa⟩

/-- **Some family reads virtually**: there is an accessor, at every `(r, p)`. -/
def IndexedPortHooks.readsVirtually (H : IndexedPortHooks PortIn O a t) : Bool :=
  decide (H.accessors ≠ 0)

/-- Hooks that ignore `(r, p)` are the original hooks at every `(r, p)`. -/
theorem PortMemoryHooks.toMemoryHooks_indexed (H : PortMemoryHooks O a t) (r : PortIn)
    (p : Fin 6 → F128) : (H.indexed PortIn).toMemoryHooks r p = H :=
  rfl

/-- Whether a family reads virtually does not depend on `(r, p)`. -/
theorem IndexedPortHooks.readsVirtually_toMemoryHooks (H : IndexedPortHooks PortIn O a t)
    (r : PortIn) (p : Fin 6 → F128) : (H.toMemoryHooks r p).readsVirtually = H.readsVirtually :=
  rfl

variable (admitted : Admitted) in
/-- **The input of `memory.read` with ports and the port input**: the input claims
`ReadPortsInput` and the port input `r` at which the read-address tables are bound. -/
structure ReadPortsIndexedInput (PortIn : Type) (virtual : Bool) extends
    ReadPortsInput admitted virtual where
  /-- The port input. -/
  ports : PortIn

variable {admitted : Admitted}

/-- **The input claims at the input's own port input and bit point**: `PortInputHolds` for the
hooks at `(x.ports, x.base.p)`. -/
def IndexedInputHolds (H : IndexedPortHooks PortIn O admitted.logKRam admitted.logT)
    (hasStore : Bool) (x : ReadPortsIndexedInput admitted PortIn H.readsVirtually)
    (bits : BitTable admitted) (d : O.Data) : Prop :=
  PortInputHolds (H.toMemoryHooks x.ports x.base.p) hasStore x.toReadPortsInput bits d

end BinaryJoltQed.Piop.Stages
