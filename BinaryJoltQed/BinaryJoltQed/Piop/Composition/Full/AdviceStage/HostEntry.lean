import BinaryJoltQed.Piop.Composition.Full.AdviceStage.Certificate
import BinaryJoltQed.Piop.Composition.Full.AdviceStage.Ledger

/-!
# How the advice and image stages should enter the host

Recommendation: the advice batch and the image batch enter the host as host stages beside the
add-ons. They should not become `Addon`-like values. This module states the reason; it changes
no interface.

The reason is the Rust control flow. Both batches run inside the memory stream, between
`memory.read` and `memory.value` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:45`,
`stream.rs:51`). None of the four add-on exchanges sits there: `beforeOuter`, `beforeSlots`,
`afterCycles` and `beforeBytecode` (`ExtensionSlots`). The two batches put no members, gathers,
providers or claims into a shared batch. Each runs its own single Sum-check with no batching
coefficient. Their outputs go to the host's own value batch, as parts of the genesis term
(`stream.rs:72`, `stream.rs:75`). No add-on reads them.

Their gates also differ from an add-on's. An add-on is on when the configuration enables it.
The image batch runs when the key has a static geometry and the role has no input. The advice
batch runs when the proof has advice and starts from genesis. Both gates are facts of the shape.

So each should be a host step with its own error and its own `Router.Slots.Checked`
certificate, as `adviceStage_checked` and `readThenImage_initialImage_round_by_round_sound`
give. Its error is the shape's charge (`advice_path_error_le_ledgerError`).
-/
