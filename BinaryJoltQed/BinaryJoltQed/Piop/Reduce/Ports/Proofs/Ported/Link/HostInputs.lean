import BinaryJoltQed.Piop.Composition.Full.KeccakLink.HostInputs

/-!
# Re-export of the Keccak early link's inputs from the host's values

The link's inputs read the full host's draws at `memory.bytecode`, so their module is
`Piop.Composition.Full.KeccakLink.HostInputs`. This module only imports it, for
`Piop.Composition.Full.Spine.EndReaders`, which imports this path. It goes away when that file
imports the module directly.
-/
