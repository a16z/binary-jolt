import BinaryJoltQed.Piop.Composition.Full.Defs.PortedTables
import BinaryJoltQed.Piop.Router.Cycles.Defs.Native

/-!
# The cycle join's oracles in the full configuration

The router's cycle batch reads an oracle bundle and the trace table inside its data
(`Router.Cycles.ConfiguredOracles`). In the full configuration the bundle is every committed
oracle the verifier reads after the message (`committedBundle`): the program's input oracle, the
trace sheets and the advice table. The five base routers read sheet zero, at the cycles of the
admitted trace exponent. This file names those oracles, so that a cycle join of the full
configuration and the epoch-1 slot handoff at its trace routing
(`Schedule.SlotHandoff.PrefixHandoff.ofSource`) read the same committed data.

## Main definitions

* `committedOracles`: the full configuration's committed bundle with sheet zero as the trace.

## Main results

* `committedOracles_bundle`: the bundle is the full configuration's committed bundle.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Spec.Full.Epoch1 (Shape)

/-- **The cycle join's oracles in the full configuration.** The bundle is the committed bundle
of the shape. The trace table is sheet zero of the committed trace sheets, read at the admitted
trace exponent, which must be the shape's.
`crates/binary-jolt-verifier/src/verifier/commitments.rs:79` (`bind_trace`, the sheets in the
witness message), `crates/binary-jolt-verifier/src/verifier/lanes.rs:430`
(`RouterSession::read_cycles`, the base routers on the trace) -/
def committedOracles (s : Shape) (admitted : Verifier.Admitted) (logT : admitted.logT = s.logT) :
    Router.Cycles.ConfiguredOracles admitted where
  bundle := committedBundle s
  trace data cycle column :=
    committedSheets data ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) logT) cycle) column

/-- The bundle of the full configuration's cycle join oracles is the committed bundle. -/
@[simp] theorem committedOracles_bundle (s : Shape) (admitted : Verifier.Admitted)
    (logT : admitted.logT = s.logT) :
    (committedOracles s admitted logT).bundle = committedBundle s :=
  rfl

end BinaryJoltQed.Piop.Composition.Full
