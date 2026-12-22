import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Obligations
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Front.Block
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Reading
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Join
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.ReaderJoin

/-!
# The integer certificates of the reserved reader

Each theorem here states one obligation of `Sound/Reserved/Obligations.lean` for the public
verifier. The proofs are not yet written. Each theorem is listed in `owed-proofs.txt`.

The certificates hold at the public defaults: the zero record pointer and the zero crossing
route of `PublicVerifier.defaultRun`. Each docstring names the earlier soundness theorems that
its proof should reuse. Every certificate prices its challenges at `reservedRate`. The fit
`PathBound.reserved_fits` gives each charged challenge its row.

## Main results

* `reading_nonempty` gives a reading that agrees with the reader. It needs no challenge.
* `arithmetic_block`, `sparse_block`, `pointer_block`, `parity_block` and `membership_block`
  give the five integer certificates.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction

open Spec.Epoch1 (Shape Instance)

variable {s : Shape} (on : s.placement.integer ≠ none)

-- CHECK: crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::prepare
-- fixes the bridge, pointer layout and arithmetic layout before the first draw.
/-- **The reader's bridge reads the sheets.** For every instance, pointer policy and sheets,
some reading agrees with the reserved reader.

The structural equations, including the pointer spans and digit widths, come from the fields
of the reader's host: `digits`, `rectangles`, `commitment` and `cells`. The datum restricts to
the packed sheets. The arithmetic witness takes the reader's layout, sparse shape and advice
words. No challenge is involved. -/
theorem reading_nonempty (π : ℕ → ℕ) (i : Instance s) (sheets : s.Sheets) :
    Nonempty (ReaderReading on π i sheets) := by
  exact exists_reader_reading on π i sheets

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream
-- runs the BitZ front before the sparse prologue, with a fixed or sampled prime.
/-- **The BitZ front tests the integer equations.** The reader rejects unless the integer
equations hold on every reading that agrees with it. The premises are one-hot chunks, one-hot
pointer digits and class membership.

The front tests the packed records of the sheets. The reading reads its records through the
pointers. One-hot pointer digits select one cycle per record. One-hot chunks select one
position and one bytecode row per cycle. Class membership fixes the class of the fetched row.
`ReservedNative.reductionBlock`, `pointer_block` and `membership_block` supply the premises.

The proof should start from one front theorem: `Integer.single_front_round_by_round_sound`,
`Integer.ideal_single_front_round_by_round_sound`, `Integer.idealStage_round_by_round_sound`
or the fixed multilevel front of `Configured.PrimePrice.multiple_fixed`. The later batches
carry the false claims of the front to a rejecting check.

The premise `primeCount` bounds the probability of a bad prime. These theorems price the front
at the epoch-5 ledger rows. The proof needs new pricing lemmas against `reservedRate`.
The fit `PathBound.reserved_fits` gives each challenge its row.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem arithmetic_block (primeCount : Integer.PublishedPrimeCountBound) :
    ArithmeticBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact FrontBlock.arithmetic_checked primeCount on (fun _ => 0) UnreservedVerifier.zeroRoute i d

-- CHECK: crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw
-- draws the decoder and auxiliary coefficients after the front fixes its split.
/-- **The sparse prologue tests the sparse relations.** The reader rejects unless the sparse
relations hold on every reading that agrees with it. The premises are one-hot chunks, one-hot
pointer digits and class membership.

The prologue tests the packed records of the sheets. The reading reads its sources through the
pointers. One-hot pointer digits select one cycle per record. One-hot chunks select one
position and one bytecode row per cycle. Class membership fixes the class of the fetched row.
`ReservedNative.reductionBlock`, `pointer_block` and `membership_block` supply the premises.

The proof should reuse `Integer.Records.sparsePrologue_roundByRoundSound` for the prologue
draws. It should reuse `Integer.integerHost_round_by_round_sound` for the hosted sumcheck of
the members. The final openings reject a false member value.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem sparse_block : SparseBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact SparseBlock.sparse_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare
-- checks the pointer certificate together with the record claim in one shared draw.
/-- **Record preparation tests the pointer digits.** The proof should reuse
`Ledger.shared_records_round_by_round_sound` for the shared draw of record preparation. Its
premise `AffineMirrorResidual` must hold for the reader's certificate. A certified pointer then
has one-hot digits. -/
theorem pointer_block : PointerBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact (pointer_parity_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d).weaken
    (fun h r => (h r).1) (fun _ _ ok => ok)

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
-- checks the M count against the other counts and the Advice flag at the cycle point.
/-- **The advice coverage check tests the parity of the records.** An accepted run passes the
coverage identity at the cycle point, by `IntegerHost.reserved_path`. The record claim of
`Ledger.shared_records_round_by_round_sound` relates the M count to the pointer digits. A false
parity then gives a nonzero difference of degree one in the cycle point. -/
theorem parity_block : ParityBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact (pointer_parity_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d).weaken
    (fun h r => (h r).2) (fun _ _ ok => ok)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- registers the coverage endpoints and draws the membership point and gather coefficients.
/-- **Coverage registration tests class membership.** Given one-hot chunks, the reader rejects
unless class membership holds on every reading that agrees with it.

Class membership asks that the virtual Advice bit is one and the virtual immediate is the class
code. The later batches read the trace correctly only when the chunks are one-hot.
`ReservedNative.reductionBlock` supplies that premise. The proof should reuse
`Integer.Bridge.coverageSum_round_by_round_sound` for registration. It reduces membership to
the summed gather residual. A false gather value then reaches the cycle reduction of
`Integer.sharedCycle_round_by_round_sound` and the final openings.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem membership_block : MembershipBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact membership_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction
