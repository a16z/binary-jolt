import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Obligations
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Front.Block
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Reading
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.Join
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Reserved.Proofs.ReaderJoin

/-!
# The integer certificates of the reserved reader

Each theorem here proves one obligation of `Sound/Reserved/Obligations.lean` for the public
verifier. Each docstring names the certificate that proves it.

The certificates hold at the public defaults: the zero record pointer and the zero crossing
route of `PublicVerifier.defaultRun`. Every certificate prices its challenges at
`reservedRate`.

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

`FrontBlock.arithmetic_checked` proves the certificate. The premise `primeCount` bounds the
probability of a bad sampled prime.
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

`SparseBlock.sparse_checked` proves the certificate. The sparse draw tests the relations at
the reported datum. The joint batch tests the member sums.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
theorem sparse_block : SparseBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact SparseBlock.sparse_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare
-- checks the pointer certificate together with the record claim in one shared draw.
/-- **Record preparation tests the pointer digits.** The reader rejects unless every reading
that agrees with it has one-hot pointer digits. `pointer_parity_checked` proves this together
with the parity coverage. -/
theorem pointer_block : PointerBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact (pointer_parity_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d).weaken
    (fun h r => (h r).1) (fun _ _ ok => ok)

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
-- checks the M count against the other counts and the Advice flag at the cycle point.
/-- **The advice coverage check tests the parity of the records.** The reader rejects unless
every reading that agrees with it passes the parity coverage. `pointer_parity_checked` proves
this together with the pointer digits. The test reads only the original sheet cells, which every
agreeing reading shares. -/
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
`ReservedNative.reductionBlock` supplies that premise. `membership_checked` proves the
certificate. The suffix after the sparse report tests membership on the reported data. The result
then holds on every agreeing reading.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
theorem membership_block : MembershipBlock on (fun _ => 0) UnreservedVerifier.zeroRoute := by
  intro i d
  exact membership_checked on (fun _ => 0) UnreservedVerifier.zeroRoute i d

end BinaryJoltQed.Piop.Composition.Epoch1.ReservedExtraction
