import BinaryJoltQed.Piop.Composition.Full.KeccakLink.CommittedFlags

/-!
# Re-export of the committed flag cells of the Keccak early link

The flag cells of a Keccak corner read the full composition's committed corners, so their module
is `Piop.Composition.Full.KeccakLink.CommittedFlags`. This module only imports it, for
`Piop.Binary.Proofs.PortExit.FlagColumns`, which imports this path. It goes away when that file
imports the module directly.
-/
