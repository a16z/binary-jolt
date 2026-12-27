import BinaryJoltQed.Piop.Stages.Sail.Committed

/-!
# Admission of a committed RV64I program

The soundness theorem of the committed RV64I PIOP (`rv64iCommittedStage_haltingSailRun_sound`,
`Piop/Stages/Sail/Committed.lean`) holds at every admitted context that matches an epoch-1
instance. A committed verifier cannot build that context itself: it holds the program key, not
the program rows and image. This file models what it does hold and checks, and shows that a
passing check under trusted key generation gives the context public admission would build.

## The committed check in Rust

The verifier holds a `ProgramKey` (`crates/binary-jolt-verifier/src/key.rs:342-350`): the inner
program digest, the eight metadata words and the static commitment. Both modes run the same
admission (`CheckedInputs::check_header_geometry` and `check_finish`,
`crates/binary-jolt-verifier/src/statement.rs:649-752`) on `preprocessing.program().metadata()`,
which in committed mode is the key's (`crates/binary-jolt-verifier/src/program.rs:281-286`).
`committedAdmit` runs, in Rust's order:

* the key checks: the profile word (`crates/binary-jolt-verifier/src/key.rs:452-454`), the
  static geometry, `1 ≤ b ≤ 28` and `2 ≤ m ≤ 26`
  (`crates/binary-jolt-verifier/src/commitment.rs:73-100`), the entry PC on the text grid
  (`crates/binary-jolt-verifier/src/key.rs:244-246`) and the aperture of the PC range
  (`crates/binary-jolt-verifier/src/key.rs:247-257`,
  `crates/binary-jolt-arith/src/bytecode/table.rs:96-115`);
* the header and layout checks of public admission, at the key's `b` and lowest address
  (`crates/binary-jolt-verifier/src/statement.rs:665-671`);
* the device checks against the key's lowest address
  (`crates/binary-jolt-verifier/src/statement.rs:132-170`);
* the I/O range and the image region of the key
  (`crates/binary-jolt-verifier/src/statement.rs:96-117`);
* the code range of the key's PC base and extent
  (`crates/binary-jolt-verifier/src/statement.rs:118-125`);
* `check_final_pc` on the key's grid (`crates/binary-jolt-verifier/src/statement.rs:553-583`);
* the advice regions and the protected words, which Rust computes in `memory.read`
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`), as
  `Verifier.admitChecks` does.

Its result is the committed metadata (`CommittedMeta`) the committed scripts read.

Rust skips, in committed mode, every check that reads the rows or the image: the image order,
nonzero words, address bounds and start of `describe`
(`crates/binary-jolt-verifier/src/program.rs:69-99`), the lowering and encoding of the rows, and
both digests. The verifier recomputes neither the inner digest
(`crates/binary-jolt-verifier/src/program.rs:148-177`) nor the outer digest of the public program
(`crates/binary-jolt-verifier/src/program.rs:227-241`); the transcript binds the key digest
instead (`crates/binary-jolt-verifier/src/transcript.rs:126-127`), which hashes the inner digest,
the metadata words and the static key (`crates/binary-jolt-verifier/src/key.rs:293-306`).
Nothing in the committed path compares the key with the instance's program digest.

## The trusted key generation premise

`HonestKey` says that the key's inner digest and metadata are those of the instance's program:
Rust derives them with `describe` (`crates/binary-jolt-verifier/src/program.rs:105-133`) inside
`derive_program_key` (`crates/binary-jolt-prover/src/key.rs:330-341`), and the verifier takes the
key from that trusted pipeline (`crates/binary-jolt-verifier/src/preprocessing.rs:62-69`). The
static commitment is not part of this premise; `StaticEncodes` states it at the stage.

## Main definitions

* `CommittedKey`, `CommittedKey.ofProgram`: the key's inner digest and metadata words, and the
  honest key of a trusted program.
* `CommittedDevice`: the device of a statement, without the program.
* `committedAdmit`: the committed admission check, from the key, the device and the header.
* `HonestKey`: the key is the honest key of an RV64I instance's program.

## Main statements

* `CommittedKey.ofProgram_validate`: the honest key passes the key checks.
* `CommittedKey.ofProgram_outerDigest`: the honest key determines the outer program digest.
* `admitChecks_committedMeta`: on the honest key, committed admission is public admission
  followed by `Admitted.committedMeta`.
* `committedAdmit_admit`: a passing committed check on an instance's honest key gives the context
  public admission builds for the instance's program, with the check's metadata, and that
  context matches the instance.
* `rv64iCommittedStage_haltingSailRun_sound_of_committedAdmit`: the committed RV64I PIOP is
  round-by-round sound at that context.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Verifier (Admitted AdmissionError PublicIo Statement
  TrustedProgram admitChecks admitLayout checkFinalPc adviceRegionsCheck protectedWordsOf
  ramStart)
open BinaryJoltQed.Verifier.Decode (Header fixtureTraceMax logTMax)
open BinaryJoltQed.Verifier.Transcript (F128 le64 rv64iProfileWord)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open scoped ENNReal

/-! ## The program key -/

/-- **The verifying key of a committed RV64I program**, without its static commitment: the inner
program digest and the eight metadata words in key order (`ProgramMetadata::words`,
`crates/binary-jolt-verifier/src/key.rs:260-271`). The static commitment enters the stage as the
static table (`StaticEncodes`). -/
structure CommittedKey where
  /-- The inner SHA3-256 digest of the text and the image. -/
  programDigest : Vector UInt8 32
  /-- The profile word. -/
  profile : UInt64
  /-- `pc_base`, the PC of row 0. -/
  pcBase : UInt64
  /-- `b = log K_bytecode`. -/
  logKBytecode : ℕ
  /-- The extent, one past the highest valid row. -/
  extent : ℕ
  /-- `lowest_address`, the lowest RAM byte address. -/
  lowestAddress : UInt64
  /-- `image_start`, the RAM word of the first image word. -/
  imageStart : ℕ
  /-- `m = log_image_words`. -/
  logImageWords : ℕ
  /-- `entry_pc`, the PC of the first cycle. -/
  entryPc : UInt64

/-- **The inner program digest** of a trusted RV64I program: SHA3-256 of its valid rows in PC
order and its image words. `crates/binary-jolt-verifier/src/program.rs:148-177` -/
def _root_.BinaryJoltQed.Verifier.TrustedProgram.innerDigest (p : TrustedProgram) :
    Vector UInt8 32 :=
  let text := Verifier.ProgramDigest.nativeRows p.lowestAddress
    (p.rows.toRows p.pcBase p.logKBytecode)
  let bytes := Verifier.ProgramDigest.programPreimage .rv64i p.lowestAddress text p.image
  ⟨(VCVio.Algorithms.Keccak.sha3Digest256 bytes).data,
    VCVio.Algorithms.Keccak.sha3Digest256_size bytes⟩

/-- **The honest key of a trusted program**: the inner digest and the metadata `describe` derives
(`crates/binary-jolt-verifier/src/program.rs:105-133`). -/
def CommittedKey.ofProgram (p : TrustedProgram) : CommittedKey where
  programDigest := p.innerDigest
  profile := rv64iProfileWord
  pcBase := p.pcBase
  logKBytecode := p.logKBytecode
  extent := p.extent
  lowestAddress := p.lowestAddress
  imageStart := p.imageStart
  logImageWords := p.logImageWords
  entryPc := p.entryPc

/-- **The outer program digest a key determines**: SHA3-256 of the domain tag, the inner digest
and the eight metadata words, the digest `PublicProgram::new` computes. The committed verifier
does not compute it. `crates/binary-jolt-verifier/src/program.rs:227-241` -/
def CommittedKey.outerDigest (key : CommittedKey) : Vector UInt8 32 :=
  let metadata := [key.profile, key.pcBase, key.logKBytecode.toUInt64, key.extent.toUInt64,
    key.lowestAddress, key.imageStart.toUInt64, key.logImageWords.toUInt64, key.entryPc]
  let bytes := metadata.foldl (fun bytes word => bytes ++ le64 word)
    ("binary-jolt-public-program-f128-ud-v1".toUTF8 ++ ⟨key.programDigest.toArray⟩)
  ⟨(VCVio.Algorithms.Keccak.sha3Digest256 bytes).data,
    VCVio.Algorithms.Keccak.sha3Digest256_size bytes⟩

/-- **The honest key determines the program's outer digest**: the digest of `CommittedKey.ofProgram
p` is the one `Verifier.TrustedProgram` caches for `p`, since the outer hash reads only the
inner digest and the metadata words. -/
theorem CommittedKey.ofProgram_outerDigest (p : TrustedProgram) :
    (CommittedKey.ofProgram p).outerDigest = p.digest := by
  rw [p.digest_eq]
  unfold CommittedKey.outerDigest Verifier.BytecodeRows.publicDigest
  apply congrArg fun b => (⟨(VCVio.Algorithms.Keccak.sha3Digest256 b).data,
    VCVio.Algorithms.Keccak.sha3Digest256_size b⟩ : Vector UInt8 32)
  have hm : Bytecode.Configuration.rv64i.m = false := rfl
  have hz : Bytecode.Configuration.rv64i.zicclsm = false := rfl
  unfold Verifier.ProgramDigest.publicPreimage
  simp only [CommittedKey.ofProgram, p.extent_eq, rv64iProfileWord, TrustedProgram.imageStart,
    TrustedProgram.logImageWords, hm, hz, Bool.false_eq_true, ite_false, ByteArray.append_empty]
  rfl

/-! ## The key checks -/

/-- The rejections of a program key:
`KeyError` (`crates/binary-jolt-verifier/src/error.rs::KeyError`) for the checks
of `ProgramKey::read_under` and `ProgramMetadata::validate_words`. -/
inductive CommittedKeyError where
  /-- `Profile`: the profile word is not RV64I's. -/
  | profile
  /-- `BytecodeDimension`: `b` lies outside `1..=28`. -/
  | bytecodeDimension
  /-- `ImageDimension`: `m` lies outside `2..=26`. -/
  | imageDimension
  /-- `PcAlignment`: the entry PC or the PC base is not 4-aligned. -/
  | pcAlignment
  /-- `Extent`: the extent exceeds `2^b`. -/
  | extent
  /-- `BaseOverflow`: the `2^b` rows pass `2^64`. -/
  | baseOverflow

/-- **The key checks**, in Rust's order: the profile word
(`crates/binary-jolt-verifier/src/key.rs:452-454`), the static geometry
(`crates/binary-jolt-verifier/src/commitment.rs:73-100`), the entry PC
(`crates/binary-jolt-verifier/src/key.rs:244-246`) and the aperture
(`crates/binary-jolt-verifier/src/key.rs:247-257`,
`crates/binary-jolt-arith/src/bytecode/table.rs:96-115`). A passing check returns `m ≥ 2`, which
the committed metadata records. -/
def CommittedKey.validate (key : CommittedKey) :
    Except CommittedKeyError (PLift (2 ≤ key.logImageWords)) :=
  if key.profile ≠ rv64iProfileWord then .error .profile
  else if key.logKBytecode = 0 ∨ 28 < key.logKBytecode then .error .bytecodeDimension
  else if hm : key.logImageWords < 2 ∨ 26 < key.logImageWords then .error .imageDimension
  else if key.entryPc.toNat % 4 ≠ 0 then .error .pcAlignment
  else if key.pcBase.toNat % 4 ≠ 0 then .error .pcAlignment
  else if 2 ^ key.logKBytecode < key.extent then .error .extent
  else if 2 ^ 64 < key.pcBase.toNat + 4 * 2 ^ key.logKBytecode then .error .baseOverflow
  else .ok ⟨by omega⟩

/-- The extent of a row set is at most its number of rows. -/
private theorem extent_le_flags (rows : Verifier.BytecodeRows) :
    rows.extent ≤ rows.flags.size := by
  unfold Verifier.BytecodeRows.extent
  generalize rows.flags.size = n
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    split <;> omega

/-- **The honest key passes the key checks**: a trusted program has `1 ≤ b ≤ 28`, an image
exponent of at most 26, an aligned entry PC, an aligned and non-wrapping PC range, and an extent
of at most `2^b`. -/
theorem CommittedKey.ofProgram_validate (p : TrustedProgram) :
    (CommittedKey.ofProgram p).validate = .ok ⟨two_le_logImageWords p⟩ := by
  have hm : 2 ≤ p.logImageWords := two_le_logImageWords p
  have hm' : p.logImageWords ≤ 26 := p.imageOk.2.2.2.2
  have hx : p.extent ≤ 2 ^ p.logKBytecode := by
    rw [p.extent_eq, ← p.sized.2.2.2.2.2.2.2.2.2]
    exact extent_le_flags p.rows
  have ha : p.pcBase.toNat % 4 = 0 := p.pcRange.aligned
  have hf : p.pcBase.toNat + 4 * 2 ^ p.logKBytecode ≤ 2 ^ 64 := p.pcRange.fits
  have hb := p.dimension
  have he := p.entryAligned
  have c₁ : ¬(p.logKBytecode = 0 ∨ 28 < p.logKBytecode) := by omega
  have c₂ : ¬(p.logImageWords < 2 ∨ 26 < p.logImageWords) := by omega
  have c₃ : ¬2 ^ p.logKBytecode < p.extent := by omega
  have c₄ : ¬2 ^ 64 < p.pcBase.toNat + 4 * 2 ^ p.logKBytecode := by omega
  unfold CommittedKey.validate
  simp only [CommittedKey.ofProgram, ne_eq, not_true_eq_false, ↓reduceIte, ↓reduceDIte, c₁,
    c₂, c₃, c₄, he, ha]

/-! ## The committed admission check -/

/-- **The device of a statement**: `device.memory_layout`, the inputs, the outputs and the panic
bit, which the committed verifier receives with no program. -/
structure CommittedDevice where
  /-- `device.memory_layout`. -/
  memoryLayout : BinaryJoltQed.Verifier.Transcript.MemoryLayout
  /-- `device.inputs`. -/
  inputs : ByteArray
  /-- `device.outputs`. -/
  outputs : ByteArray
  /-- `device.panic`. -/
  panic : Bool

/-- The device of a verifier statement. -/
def CommittedDevice.ofStatement (st : Statement) : CommittedDevice :=
  ⟨st.memoryLayout, st.inputs, st.outputs, st.panic⟩

/-- **The device checks at the key's lowest address** (`Statement::check_device`,
`crates/binary-jolt-verifier/src/statement.rs:132-170`): the checks of
`Verifier.checkMemoryBounds`, with the lowest address of the key in place of the program's. -/
def committedMemoryBounds (key : CommittedKey) (dev : CommittedDevice) (logKRam : ℕ) :
    Except AdmissionError Unit := do
  let m := dev.memoryLayout
  let canonical ← m.canonical.mapError .memoryLayout
  if canonical.words ≠ m.words then throw .nonCanonicalMemoryLayout
  if key.lowestAddress.toNat ≠ m.lowestAddress then throw .lowestAddressMismatch
  let maxRamK ← m.maxRamK.mapError .ramBound
  if Nat.log2 maxRamK < logKRam then throw .ramTooLarge
  if m.maxInputSize.toNat < dev.inputs.size then throw .inputsTooLong
  if m.maxOutputSize.toNat < dev.outputs.size then throw .outputsTooLong

/-- **The admission checks of the committed verifier** on a key, a device and a header: the
checks of `Verifier.admitChecks`, in the same order, with every program field read from the key's
metadata (`CheckedInputs::check_header_geometry`, `check_finish`,
`crates/binary-jolt-verifier/src/statement.rs:649-752`). The result is the committed metadata:
the key's metadata, the header's trace exponent and final PC, the device, and the chunk widths,
I/O indices and protected words that admission computes. -/
def committedAdmitChecks (key : CommittedKey) (hm : 2 ≤ key.logImageWords) (dev : CommittedDevice)
    (h : Header) :
    Except AdmissionError CommittedMeta := do
  let logT := h.logT.toNat
  if logT = 0 then throw .traceExponentZero
  if logTMax < logT then throw .traceExponentTooLarge
  if fixtureTraceMax < logT then throw .traceOutsideRegistration
  let logKRam := h.logKRam.toNat
  let ⟨w, hw⟩ ← admitLayout logT key.logKBytecode logKRam key.lowestAddress.toNat
  committedMemoryBounds key dev logKRam
  let floor ← (dev.memoryLayout.remapped ramStart).mapError .publicIo
  match PublicIo.of dev.memoryLayout dev.inputs dev.outputs with
  | .error e => throw (.publicIo e)
  | .ok io =>
  if 2 ^ logKRam < io.maskEnd then throw .ioRangeTooLarge
  else if key.imageStart < floor then throw .imageInsideIo
  else if him : 2 ^ logKRam < key.imageStart + 2 ^ key.logImageWords then
    throw .imageOutsideRam
  else if key.pcBase.toNat < dev.memoryLayout.lowestAddress ∨
      2 ^ logKRam < (key.pcBase.toNat - dev.memoryLayout.lowestAddress + 4 * key.extent + 7) / 8
    then throw .codeOutsideRam
  else
    let ⟨hfin⟩ ← checkFinalPc key.pcBase key.logKBytecode h.finalPc
    match adviceRegionsCheck dev.memoryLayout (2 ^ logKRam) with
    | some (some e) => throw (.protectionLayout e)
    | some none => throw .adviceRegion
    | none =>
    match protectedWordsOf dev.memoryLayout key.pcBase.toNat key.extent (2 ^ logKRam) with
    | .error e => throw (.protectionLayout e)
    | .ok pw =>
    pure
      { logT := logT, widths := w, lowestAddress := key.lowestAddress, pcBase := key.pcBase,
        entryPc := key.entryPc, finalPc := h.finalPc, imageStart := key.imageStart,
        logImageWords := key.logImageWords, imageGeTwo := hm,
        imageInRam := hw.2.1.2.2.1 ▸ Nat.le_of_not_lt him,
        finalChecked := by rw [hw.2.1.2.2.2]; exact hfin, panic := dev.panic, io := io,
        inputs := dev.inputs, outputs := dev.outputs, protectedWords := pw }

/-- The rejections of committed admission: a key check or an admission check. -/
inductive CommittedAdmitError where
  /-- A key check fails. -/
  | key (e : CommittedKeyError)
  /-- An admission check fails. -/
  | admission (e : AdmissionError)

/-- **Committed admission**: the key checks, which Rust runs when it reads the key
(`crates/binary-jolt-verifier/src/key.rs:435-497`), then the admission checks on the key's
metadata, the device and the header. -/
def committedAdmit (key : CommittedKey) (dev : CommittedDevice) (h : Header) :
    Except CommittedAdmitError CommittedMeta := do
  let ⟨hm⟩ ← key.validate.mapError .key
  (committedAdmitChecks key hm dev h).mapError .admission

/-- On the honest key, committed admission is its admission checks. -/
theorem committedAdmit_ofProgram (p : TrustedProgram) (dev : CommittedDevice) (h : Header) :
    committedAdmit (CommittedKey.ofProgram p) dev h =
      (committedAdmitChecks (CommittedKey.ofProgram p) (two_le_logImageWords p) dev h).mapError
        .admission := by
  unfold committedAdmit
  rw [CommittedKey.ofProgram_validate]
  rfl

/-- On the honest key, the device checks are those of `Verifier.checkMemoryBounds`. -/
theorem checkMemoryBounds_committed (st : Statement) (logKRam : ℕ) :
    Verifier.checkMemoryBounds st logKRam =
      committedMemoryBounds (CommittedKey.ofProgram st.program) (CommittedDevice.ofStatement st)
        logKRam :=
  rfl

/-- **On the honest key, committed admission is public admission.** The admission checks of the
committed verifier on the key of a statement's program and the statement's device accept or
reject as `Verifier.admitChecks` does on the statement, with the same error; on acceptance they
return the committed metadata of the context `Verifier.admitChecks` builds. -/
theorem admitChecks_committedMeta (st : Statement) (hdr : Header) :
    (admitChecks st hdr).map Admitted.committedMeta =
      committedAdmitChecks (CommittedKey.ofProgram st.program) (two_le_logImageWords st.program)
        (CommittedDevice.ofStatement st) hdr := by
  unfold admitChecks committedAdmitChecks
  simp only [← checkMemoryBounds_committed]
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]
  dsimp only [CommittedKey.ofProgram, CommittedDevice.ofStatement]
  by_cases h0 : hdr.logT.toNat = 0
  · simp only [h0, ↓reduceIte]
    rfl
  by_cases h31 : logTMax < hdr.logT.toNat
  · simp only [h0, h31, ↓reduceIte]
    rfl
  by_cases h28 : fixtureTraceMax < hdr.logT.toNat
  · simp only [h0, h31, h28, ↓reduceIte]
    rfl
  simp only [h0, h31, h28, ↓reduceIte]
  generalize admitLayout _ _ _ _ = layout
  cases layout with
  | error => rfl
  | ok w =>
  dsimp only
  generalize Verifier.checkMemoryBounds _ _ = memory
  cases memory with
  | error => rfl
  | ok =>
  dsimp only
  generalize Except.mapError _ _ = floor
  cases floor with
  | error => rfl
  | ok floor =>
  dsimp only
  split
  · rename_i he
    simp only [he]
    rfl
  rename_i io hio
  simp only [hio]
  by_cases c₁ : 2 ^ hdr.logKRam.toNat < io.maskEnd
  · simp only [c₁, ↓reduceIte, ↓reduceDIte]
    rfl
  by_cases c₂ : st.program.imageStart < floor
  · simp only [c₁, c₂, ↓reduceIte, ↓reduceDIte]
    rfl
  by_cases c₃ : 2 ^ hdr.logKRam.toNat < st.program.imageStart + 2 ^ st.program.logImageWords
  · simp only [c₁, c₂, c₃, ↓reduceIte, ↓reduceDIte]
    rfl
  by_cases c₄ : st.program.pcBase.toNat < st.memoryLayout.lowestAddress ∨
      2 ^ hdr.logKRam.toNat < (st.program.pcBase.toNat - st.memoryLayout.lowestAddress +
        4 * st.program.extent + 7) / 8
  · simp only [c₁, c₂, c₃, c₄, ↓reduceIte, ↓reduceDIte]
    rfl
  simp only [c₁, c₂, c₃, c₄, ↓reduceIte, ↓reduceDIte]
  generalize checkFinalPc _ _ _ = final
  cases final with
  | error => rfl
  | ok final =>
  obtain ⟨final⟩ := final
  dsimp only
  generalize adviceRegionsCheck _ _ = advice
  cases advice with
  | some advice => cases advice <;> rfl
  | none =>
  dsimp only
  split
  · rename_i he
    simp only [he]
    rfl
  rename_i pw hpw
  simp only [hpw]
  rfl

/-! ## Committed admission of an RV64I instance -/

variable {s : Shape} (hcfg : s.configuration = .rv64i)

/-- **Trusted key generation for an RV64I instance.** The key's inner digest and its metadata
words are those of the instance's program read at RV64I. This is the trust premise of committed
mode: no verifier check gives it. Rust derives the key from the program with `describe`
(`crates/binary-jolt-verifier/src/program.rs:105-133`) in `derive_program_key`
(`crates/binary-jolt-prover/src/key.rs:330-341`), and the verifier retains a key that it derived
or that the trusted pipeline supplied (`crates/binary-jolt-verifier/src/preprocessing.rs:62-69`).
The premise says nothing about the static commitment, which `StaticEncodes` covers. -/
def HonestKey (i : Instance s) (key : CommittedKey) : Prop :=
  key = CommittedKey.ofProgram (rv64iTrustedProgram hcfg i.base.statement.program)

/-- The device of an instance's statement. -/
def CommittedDevice.ofInstance (i : Instance s) : CommittedDevice :=
  ⟨i.statement.memoryLayout, i.statement.inputs, i.statement.outputs, i.statement.panic⟩

/-- **Committed admission at an instance**: the check on a key, with the device of the instance's
statement and the header of the instance's trace exponent, RAM exponent and final PC. -/
def committedAdmitOfInstance (i : Instance s) (key : CommittedKey) :
    Except CommittedAdmitError CommittedMeta :=
  committedAdmit key (CommittedDevice.ofInstance i) (admittedOfInstance hcfg i).header

/-- The statement of an RV64I instance read at RV64I carries the instance's fields. -/
theorem rv64iStatement_matchesInstance (i : Instance s) :
    StatementMatchesInstance i (rv64iStatement hcfg i.base.statement) := by
  rw [(admitBase_fields i.checked).1]
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **Committed admission gives public admission.** Let the key be the honest key of an RV64I
instance's program (`HonestKey`), and let committed admission accept the key, the device of the
instance's statement and a header with the shape's trace and RAM exponents and the instance's
final PC. Then public admission (`Verifier.admit`) accepts the instance's statement read at
RV64I and the header, the context it builds has the committed metadata that committed admission
returned, and that context matches the instance. -/
theorem committedAdmit_admit {i : Instance s} {key : CommittedKey} {hdr : Header}
    {cm : CommittedMeta} (honest : HonestKey hcfg i key) (ht : hdr.logT.toNat = s.logT)
    (hr : hdr.logKRam = s.logKRam) (hf : hdr.finalPc = i.finalPc)
    (passed : committedAdmit key (CommittedDevice.ofInstance i) hdr = .ok cm) :
    ∃ adm, Verifier.admit (rv64iStatement hcfg i.base.statement) hdr = .ok adm ∧
      adm.committedMeta = cm ∧ AdmittedMatchesInstance hcfg i adm := by
  have hdev : CommittedDevice.ofInstance i =
      CommittedDevice.ofStatement (rv64iStatement hcfg i.base.statement) := by
    rw [(admitBase_fields i.checked).1]
    rfl
  have eq : (admitChecks (rv64iStatement hcfg i.base.statement) hdr).map Admitted.committedMeta =
      committedAdmitChecks (CommittedKey.ofProgram (rv64iTrustedProgram hcfg
        i.base.statement.program)) (two_le_logImageWords _)
        (CommittedDevice.ofStatement (rv64iStatement hcfg i.base.statement)) hdr :=
    admitChecks_committedMeta _ hdr
  rw [honest, hdev, committedAdmit_ofProgram, ← eq] at passed
  cases h : admitChecks (rv64iStatement hcfg i.base.statement) hdr with
  | error e =>
    rw [h] at passed
    cases passed
  | ok adm =>
    rw [h] at passed
    have accepted : Verifier.admit (rv64iStatement hcfg i.base.statement) hdr = .ok adm := by
      unfold Verifier.admit
      rw [h]
      rfl
    exact ⟨adm, accepted, Except.ok.inj passed,
      admit_matchesInstance hcfg (rv64iStatement_matchesInstance hcfg i) ht hr hf accepted⟩

/-- **Committed admission at an instance gives public admission**: `committedAdmit_admit` at the
header of the instance's dimensions and final PC. -/
theorem committedAdmitOfInstance_admit {i : Instance s} {key : CommittedKey} {cm : CommittedMeta}
    (honest : HonestKey hcfg i key) (passed : committedAdmitOfInstance hcfg i key = .ok cm) :
    ∃ adm, Verifier.admit (rv64iStatement hcfg i.base.statement)
        (admittedOfInstance hcfg i).header = .ok adm ∧
      adm.committedMeta = cm ∧ AdmittedMatchesInstance hcfg i adm := by
  have m := admittedOfInstance_matches hcfg i
  refine committedAdmit_admit hcfg honest m.logT ?_ m.finalPc passed
  apply UInt8.toNat_inj.mp
  exact (UInt8.toNat_ofNatLT).trans (admitBase_fields i.checked).2.2.2.1

/-! ## Soundness at committed admission -/

/-- **The committed RV64I PIOP is sound at committed admission.** Let `i` be an epoch-1 instance
of configuration `RV64I`, let the key be the honest key of its program (`HonestKey`, trusted key
generation), and let committed admission accept the key with the instance's device and header,
returning the metadata `cm`. Then public admission accepts the instance's program with a context
`adm` whose committed metadata is `cm`, so the committed verifier reads exactly the data of
`adm`. At `adm`, for every trace view and bit table that read the same committed data
(`TableAgrees`) and every static table that is the honest key's (`StaticEncodes`): if `i` has no
halting Sail run, the committed stage verifier is round-by-round sound, with the errors along
every run summing to at most `(4a + 2b + 2m + (16 + D) t + s + 73) / |F|`
(`rv64iCommittedStage_haltingSailRun_sound`).
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 85-98) -/
theorem rv64iCommittedStage_haltingSailRun_sound_of_committedAdmit {i : Instance s}
    {key : CommittedKey} {cm : CommittedMeta} (honest : HonestKey hcfg i key)
    (passed : committedAdmitOfInstance hcfg i key = .ok cm) :
    ∃ adm : Admitted, Verifier.admit (rv64iStatement hcfg i.base.statement)
        (admittedOfInstance hcfg i).header = .ok adm ∧ adm.committedMeta = cm ∧
      ∀ {O : OracleBundle} (view : TableView adm O) (mirror : MirrorSet adm.widths)
        (bitsOf : O.Data → BitTable adm)
        (staticOf : O.Data → StaticTable adm.committedMeta.shape)
        (traceOracle : TraceOracle view) (staticOracle : StaticFaceOracle staticOf),
        TableAgrees view bitsOf → StaticEncodes adm staticOf →
        (Choreo.oracleVerifier (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle
            staticOracle).script).rbrSoundness {_z | ∃ n, HaltingSailRun i n} Set.univ
            (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).err ∧
        ∀ path, ∑ c ∈ challengeNodesOn oracleRoles
            (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).spec
            path,
            (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).err c ≤
          (4 * adm.logKRam + 2 * adm.logKBytecode + 2 * adm.program.logImageWords +
            (16 + cycleDegree adm) * adm.logT + view.logTraceSheets + 73 : ℝ≥0∞) /
            Fintype.card F128 := by
  obtain ⟨adm, accepted, hcm, m⟩ := committedAdmitOfInstance_admit hcfg honest passed
  exact ⟨adm, accepted, hcm, fun view mirror bitsOf staticOf traceOracle staticOracle agrees
    encodes => rv64iCommittedStage_haltingSailRun_sound m view mirror bitsOf staticOf traceOracle
    staticOracle agrees encodes⟩

end BinaryJoltQed.Piop.Stages
