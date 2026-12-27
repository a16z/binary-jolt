import BinaryJoltQed.Piop.Stages.Sail.CommittedAdmit

/-!
# The registration checks of committed RV64I admission

Before the admission checks that `committedAdmit` models, the committed verifier checks the
header and the statement against the registration row that preprocessing admitted for the key's
descriptor (`crates/binary-jolt-verifier/src/preprocessing.rs:207-211`). Rust runs these checks
in `admit_geometry` (`crates/binary-jolt-verifier/src/statement/registration.rs:454-484`), which
the execution header's admission calls
(`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs:695-703`,
`crates/binary-jolt-verifier/src/statement/registration/native.rs:113-122`) before
`check_header_geometry`. This file models them and adds them to `committedAdmit`.

## The row

The row of a committed RV64I program is the canonical Single row of RV64I in program mode 2
(`fixture_fields`, `crates/binary-jolt-verifier/src/admission/descriptor/rows.rs:132-143`): the
general size law (`general_sizes`,
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs:42-52`)
and the largest statement caps (`StatementCaps::MAX`,
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs:39-44`). Its limits that
committed admission does not check are the RAM exponent at most 31, the public I/O words and the
untrusted advice capacity (`WithinCommittedRow`).

## Scope

The model covers a single execution with no continuation block, decoded and unpadded key
metadata, and the stream path, whose record block was checked before (`native.entries` is set,
`crates/binary-jolt-verifier/src/statement/registration.rs:609-614`). On that path the following
checks pass by construction, and the model does not repeat them: `check_header_continuation`
(`crates/binary-jolt-verifier/src/statement/registration.rs:369-407`) returns at once without a
continuation block; the commitment backend and the supported parameter set are properties of the
row and the scheme (`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:83-104`); the
parameter set is the row's own, since the native path passes none
(`crates/binary-jolt-verifier/src/statement/registration.rs:552`); the role is Single; the key has
no padding index; `log_K_bytecode` fits a byte and equals the dimension built from it; the joint
continuation budget does not apply to native records.

## Main definitions

* `RegistrationRow`, `rv64iCommittedRow`: the size limits and statement caps of a row, and the
  committed RV64I row.
* `RegistrationRow.admitGeometry`: the registration checks, in Rust's order.
* `committedAdmitRegistered`: the key checks, the registration checks, then the admission checks
  of `committedAdmit`.

## Main statements

* `committedAdmit_of_committedAdmitRegistered`: a passing registered check is a passing
  `committedAdmit` with the same metadata.
* `committedAdmitRegistered_eq_ok_iff`: within the row's limits, the two accept the same inputs.
* `rv64iCommittedStage_haltingSailRun_sound_of_committedAdmitRegistered`: the soundness of the
  committed RV64I PIOP at a passing registered check.
-/

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Verifier (Admitted AdmissionError)
open BinaryJoltQed.Verifier.Decode (Header fixtureTraceMax logTMax)
open BinaryJoltQed.Verifier.Transcript (F128 rv64iProfileWord)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open scoped ENNReal

/-! ## The registration row -/

/-- **An inclusive exponent range**, the mask `exponent_mask(lo, hi)`
(`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs:282-287`). Every range below has
`hi < 64`, so `contains` (`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs:290-295`)
is membership. -/
structure ExponentMask where
  /-- The least admitted exponent. -/
  lo : ℕ
  /-- The largest admitted exponent. -/
  hi : ℕ

/-- `contains(mask, bits)`: the exponent lies in the range. -/
def ExponentMask.Contains (r : ExponentMask) (n : ℕ) : Prop := r.lo ≤ n ∧ n ≤ r.hi

instance (r : ExponentMask) (n : ℕ) : Decidable (r.Contains n) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- **The fields of a registration row that the registration checks read**: the exponent masks
of `SizeMasks` (`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs:42-52`), whether
the row admits committed programs (`program_modes`), and two statement caps (`StatementCaps`,
`crates/binary-jolt-verifier/src/admission/descriptor/production.rs:31-36`). -/
structure RegistrationRow where
  /-- `trace_bits`, the range of `log T`. -/
  trace : ExponentMask
  /-- `ram_bits`, the range of `log K_ram`. -/
  ram : ExponentMask
  /-- `bytecode_bits`, the range of `b = log K_bytecode`. -/
  bytecode : ExponentMask
  /-- `image_bits`, the range of `m = log_image_words`. -/
  image : ExponentMask
  /-- `static_row_bits`, the range of the static row exponent. -/
  staticRows : ExponentMask
  /-- Bit 2 of `program_modes`: the row admits committed programs. -/
  committedMode : Bool
  /-- `public_io_words_max`. -/
  publicIoWordsMax : ℕ
  /-- `advice_bytes_max`. -/
  adviceBytesMax : ℕ

/-- **The committed RV64I row** (`fixture_fields(RV64I, 2, _)`,
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs:132-143`). The trace exponent runs
to `TRACE_MAX = 28` (`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs:35`), the RAM
exponent from `min_log_ram = 5`
(`crates/binary-jolt-arith/src/configuration.rs:182-190`) to `CHUNK_LOG_RAM_MAX = 31`
(`crates/binary-jolt-verifier/src/continuation.rs:18`), `b` to 28, `m` from 2 to 26 and the
static rows from 2 to 29 (`crates/binary-jolt-verifier/src/commitment.rs:63-66`). The caps are
`MAX_PUBLIC_IO_WORDS = 2^22` (`crates/binary-jolt-verifier/src/admission/bounds.rs:28`) and
`8 << MAX_LOG_WORDS = 2^25` advice bytes (`crates/binary-jolt-verifier/src/advice/mod.rs:39`). -/
def rv64iCommittedRow : RegistrationRow where
  trace := ⟨1, 28⟩
  ram := ⟨5, 31⟩
  bytecode := ⟨1, 28⟩
  image := ⟨2, 26⟩
  staticRows := ⟨2, 29⟩
  committedMode := true
  publicIoWordsMax := 2 ^ 22
  adviceBytesMax := 2 ^ 25

/-- **The rejections of the registration checks**: the `DomainError` values
(`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DomainError`) that the modelled
checks raise. `AdmissionError` has no constructor for them. -/
inductive RegistrationError where
  /-- `TraceExponentTooLarge`: `log T > LOG_T_MAX = 31`. -/
  | traceExponentTooLarge
  /-- `Context("configuration")`: the key's profile is not RV64I's. -/
  | configuration
  /-- `Context("program mode")`: the row does not admit committed programs. -/
  | programMode
  /-- `Context("program metadata")`: `m > log K_ram` or the extent passes `2^b`. -/
  | programMetadata
  /-- `Dimension("bytecode")`. -/
  | bytecodeDimension
  /-- `Dimension("image")`. -/
  | imageDimension
  /-- `Dimension("static rows")`. -/
  | staticRowsDimension
  /-- `Dimension("trace")`. -/
  | traceDimension
  /-- `Dimension("RAM")`. -/
  | ramDimension
  /-- `Resource("public I/O words")`. -/
  | publicIoWords
  /-- `Resource("untrusted advice")`. -/
  | untrustedAdvice

/-! ## The checks -/

/-- `Statement::check_cycles` (`crates/binary-jolt-verifier/src/statement.rs:184-191`) for a
single execution: a proof needs at least two cycles. -/
def checkSingleCycles (h : Header) : Except AdmissionError Unit :=
  if h.logT.toNat = 0 then .error .traceExponentZero else .ok ()

/-- `check_trace_exponent`
(`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:166-171`). -/
def RegistrationRow.checkTraceExponent (logT : ℕ) : Except RegistrationError Unit :=
  if logTMax < logT then .error .traceExponentTooLarge else .ok ()

/-- The static row exponent `b_s = 1 + max(b, m - 2)` of a key
(`crates/binary-jolt-verifier/src/commitment.rs:122-127`). -/
def CommittedKey.logStaticRows (key : CommittedKey) : ℕ :=
  1 + max key.logKBytecode (key.logImageWords - 2)

/-- `validate_metadata_restrictions`
(`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:94-138`) on a committed key:
the configuration, the program mode, then the bytecode, image and static row exponents. -/
def RegistrationRow.validateMetadata (row : RegistrationRow) (key : CommittedKey) :
    Except RegistrationError Unit :=
  if key.profile ≠ rv64iProfileWord then .error .configuration
  else if row.committedMode = false then .error .programMode
  else if ¬row.bytecode.Contains key.logKBytecode then .error .bytecodeDimension
  else if ¬row.image.Contains key.logImageWords then .error .imageDimension
  else if ¬row.staticRows.Contains key.logStaticRows then .error .staticRowsDimension
  else .ok ()

/-- `validate_dimensions`
(`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:140-163`): the trace exponent
bound, then the trace, RAM and bytecode masks. -/
def RegistrationRow.validateDimensions (row : RegistrationRow) (logT logKRam logKBytecode : ℕ) :
    Except RegistrationError Unit :=
  if logTMax < logT then .error .traceExponentTooLarge
  else if ¬row.trace.Contains logT then .error .traceDimension
  else if ¬row.ram.Contains logKRam then .error .ramDimension
  else if ¬row.bytecode.Contains logKBytecode then .error .bytecodeDimension
  else .ok ()

/-- `validate_context` (`crates/binary-jolt-verifier/src/admission/descriptor/domain.rs:173-205`)
for a single execution of a committed key, with the header's exponents and the key's `b`. The
parameter set and role checks pass on this path (module docstring), and the bytecode exponent
equals the dimension built from it. -/
def RegistrationRow.validateContext (row : RegistrationRow) (key : CommittedKey) (h : Header) :
    Except RegistrationError Unit := do
  RegistrationRow.checkTraceExponent h.logT.toNat
  row.validateMetadata key
  row.validateDimensions h.logT.toNat h.logKRam.toNat key.logKBytecode
  if h.logKRam.toNat < key.logImageWords ∨ 2 ^ key.logKBytecode < key.extent then
    throw .programMetadata

/-- The public I/O words of a device, `ContextBound::io_words`
(`crates/binary-jolt-verifier/src/admission/bounds.rs:297-308`):
`⌈inputs/8⌉ + ⌈outputs/8⌉ + 2`. -/
def CommittedDevice.ioWords (dev : CommittedDevice) : ℕ :=
  (dev.inputs.size + 7) / 8 + (dev.outputs.size + 7) / 8 + 2

/-- `validate_statement_caps` with no advice bytes and no horizon
(`crates/binary-jolt-verifier/src/admission/descriptor/production.rs:95-132`) on a device with no
advice and no continuation: the public I/O words, capped by both the row and
`MAX_PUBLIC_IO_WORDS`, then the untrusted advice capacity of the layout. -/
def RegistrationRow.validateStatementCaps (row : RegistrationRow) (dev : CommittedDevice) :
    Except RegistrationError Unit :=
  if min row.publicIoWordsMax (2 ^ 22) < dev.ioWords then .error .publicIoWords
  else if row.adviceBytesMax < dev.memoryLayout.maxUntrustedAdviceSize.toNat then
    .error .untrustedAdvice
  else .ok ()

/-- The rejections of committed admission with its registration checks. -/
inductive RegisteredAdmitError where
  /-- A key check fails. -/
  | key (e : CommittedKeyError)
  /-- A registration check fails. -/
  | registration (e : RegistrationError)
  /-- `check_cycles` or an admission check fails. -/
  | admission (e : AdmissionError)

/-- **The registration checks** of `admit_geometry` for a registered row
(`crates/binary-jolt-verifier/src/statement/registration.rs:454-484`), with
`validate_registration_header` on the stream path
(`crates/binary-jolt-verifier/src/statement/registration.rs:521-617`): `check_cycles`, then
`validate_context`, then `validate_statement_caps`. -/
def RegistrationRow.admitGeometry (row : RegistrationRow) (key : CommittedKey)
    (dev : CommittedDevice) (h : Header) : Except RegisteredAdmitError Unit := do
  (checkSingleCycles h).mapError .admission
  (row.validateContext key h).mapError .registration
  (row.validateStatementCaps dev).mapError .registration

/-- **Committed admission with its registration checks**, in Rust's order: the key checks, which
Rust runs when it reads the key at preprocessing (`crates/binary-jolt-verifier/src/key.rs:453-473`),
then the registration checks of the committed RV64I row, then the admission checks of
`committedAdmit` (`crates/binary-jolt-verifier/src/statement/registration/native.rs:113-130`).
It still assumes the key reader's other checks (see `committedAdmit`). -/
def committedAdmitRegistered (key : CommittedKey) (dev : CommittedDevice) (h : Header) :
    Except RegisteredAdmitError CommittedMeta := do
  let ⟨hm⟩ ← key.validate.mapError .key
  rv64iCommittedRow.admitGeometry key dev h
  (committedAdmitChecks key hm dev h).mapError .admission

/-! ## Agreement with `committedAdmit` -/

private theorem bind_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {b : β} :
    x >>= f = .ok b ↔ ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x <;> simp [bind, Except.bind]

private theorem mapError_eq_ok {ε ε' α : Type} {x : Except ε α} {f : ε → ε'} {a : α} :
    x.mapError f = .ok a ↔ x = .ok a := by
  cases x <;> simp [Except.mapError]

/-- **A passing registered check passes `committedAdmit`** with the same metadata: the
registration checks only add rejections. -/
theorem committedAdmit_of_committedAdmitRegistered {key : CommittedKey} {dev : CommittedDevice}
    {h : Header} {cm : CommittedMeta} (passed : committedAdmitRegistered key dev h = .ok cm) :
    committedAdmit key dev h = .ok cm := by
  simp only [committedAdmitRegistered, bind_eq_ok, mapError_eq_ok] at passed
  obtain ⟨⟨hm⟩, hv, -, -, hc⟩ := passed
  simp only [committedAdmit, bind_eq_ok, mapError_eq_ok]
  exact ⟨⟨hm⟩, hv, hc⟩

/-- **The row limits that committed admission does not check**: the RAM exponent at most 31, at
most `2^22` public I/O words, and an untrusted advice capacity of at most `2^25` bytes. Public
admission (`Verifier.admitChecks`) checks none of them: it admits a RAM exponent of 32
(`Verifier.admitLayout`) and bounds the inputs and outputs only by the layout's sizes. -/
structure WithinCommittedRow (dev : CommittedDevice) (h : Header) : Prop where
  /-- `log K_ram` lies below the row's RAM maximum. -/
  ram : h.logKRam.toNat ≤ rv64iCommittedRow.ram.hi
  /-- The public I/O words lie within the row's cap. -/
  ioWords : dev.ioWords ≤ rv64iCommittedRow.publicIoWordsMax
  /-- The layout's untrusted advice capacity lies within the row's cap. -/
  advice : dev.memoryLayout.maxUntrustedAdviceSize.toNat ≤ rv64iCommittedRow.adviceBytesMax

/-- The bounds a passing key check gives. -/
theorem CommittedKey.validate_bounds {key : CommittedKey} {x : PLift (2 ≤ key.logImageWords)}
    (hv : key.validate = .ok x) :
    key.profile = rv64iProfileWord ∧ 1 ≤ key.logKBytecode ∧ key.logKBytecode ≤ 28 ∧
      key.logImageWords ≤ 26 ∧ key.extent ≤ 2 ^ key.logKBytecode := by
  unfold CommittedKey.validate at hv
  split_ifs at hv with c₁ c₂ c₃ c₄ c₅ c₆ c₇
  exact ⟨not_not.mp c₁, by omega, by omega, by omega, Nat.le_of_not_lt c₆⟩

/-- The exponent bounds a passing admission check gives: `1 ≤ log T ≤ 28`, `log K_ram ≥ 5`, and
`m ≤ log K_ram` since the image region ends by `2^(log K_ram)` words. -/
theorem committedAdmitChecks_bounds {key : CommittedKey} {hm : 2 ≤ key.logImageWords}
    {dev : CommittedDevice} {h : Header} {cm : CommittedMeta}
    (passed : committedAdmitChecks key hm dev h = .ok cm) :
    1 ≤ h.logT.toNat ∧ h.logT.toNat ≤ 28 ∧ 5 ≤ h.logKRam.toNat ∧
      key.logImageWords ≤ h.logKRam.toNat := by
  unfold committedAdmitChecks at passed
  simp only [bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at passed
  by_cases c₀ : h.logT.toNat = 0
  · simp only [c₀, ↓reduceIte, reduceCtorEq] at passed
  by_cases c₁ : logTMax < h.logT.toNat
  · simp only [c₀, c₁, ↓reduceIte, reduceCtorEq] at passed
  by_cases c₂ : fixtureTraceMax < h.logT.toNat
  · simp only [c₀, c₁, c₂, ↓reduceIte, reduceCtorEq] at passed
  simp only [c₀, c₁, c₂, ↓reduceIte] at passed
  generalize Verifier.admitLayout _ _ _ _ = layout at passed
  cases layout with
  | error => cases passed
  | ok w =>
  obtain ⟨w, hw⟩ := w
  dsimp only at passed
  generalize committedMemoryBounds _ _ _ = memory at passed
  cases memory with
  | error => cases passed
  | ok =>
  dsimp only at passed
  generalize Except.mapError _ _ = floor at passed
  cases floor with
  | error => cases passed
  | ok floor =>
  dsimp only at passed
  split at passed
  · cases passed
  split at passed
  · cases passed
  split at passed
  · cases passed
  split at passed
  · cases passed
  rename_i him
  refine ⟨by omega, Nat.le_of_not_lt c₂, hw.2.1.2.2.1 ▸ hw.1.ram.1, ?_⟩
  exact (Nat.pow_le_pow_iff_right (by decide)).mp
    ((Nat.le_add_left _ _).trans (Nat.le_of_not_lt him))

/-- **Within the row's limits, the registration checks pass** on a key that passes the key checks
and a device and header that pass the admission checks. -/
theorem rv64iCommittedRow_admitGeometry {key : CommittedKey} {dev : CommittedDevice} {h : Header}
    (hp : key.profile = rv64iProfileWord) (hb : 1 ≤ key.logKBytecode ∧ key.logKBytecode ≤ 28)
    (hm : 2 ≤ key.logImageWords ∧ key.logImageWords ≤ 26)
    (hx : key.extent ≤ 2 ^ key.logKBytecode)
    (ht : 1 ≤ h.logT.toNat ∧ h.logT.toNat ≤ 28) (hr : 5 ≤ h.logKRam.toNat)
    (hi : key.logImageWords ≤ h.logKRam.toNat) (lim : WithinCommittedRow dev h) :
    rv64iCommittedRow.admitGeometry key dev h = .ok () := by
  have c₀ : ¬h.logT.toNat = 0 := by omega
  have c₁ : ¬logTMax < h.logT.toNat := Nat.not_lt.mpr (ht.2.trans (by decide))
  have c₂ : rv64iCommittedRow.committedMode = true := rfl
  have c₃ : rv64iCommittedRow.bytecode.Contains key.logKBytecode := hb
  have c₄ : rv64iCommittedRow.image.Contains key.logImageWords := hm
  have c₅ : rv64iCommittedRow.staticRows.Contains key.logStaticRows := by
    show 2 ≤ 1 + max _ _ ∧ 1 + max _ _ ≤ 29
    omega
  have c₆ : rv64iCommittedRow.trace.Contains h.logT.toNat := ht
  have c₇ : rv64iCommittedRow.ram.Contains h.logKRam.toNat := ⟨hr, lim.ram⟩
  have c₈ : ¬(h.logKRam.toNat < key.logImageWords ∨ 2 ^ key.logKBytecode < key.extent) :=
    not_or.mpr ⟨Nat.not_lt.mpr hi, Nat.not_lt.mpr hx⟩
  have c₉ : ¬min rv64iCommittedRow.publicIoWordsMax (2 ^ 22) < dev.ioWords :=
    Nat.not_lt.mpr (le_min lim.ioWords lim.ioWords)
  have c₁₀ :
      ¬rv64iCommittedRow.adviceBytesMax < dev.memoryLayout.maxUntrustedAdviceSize.toNat :=
    Nat.not_lt.mpr lim.advice
  simp only [RegistrationRow.admitGeometry, checkSingleCycles, RegistrationRow.validateContext,
    RegistrationRow.checkTraceExponent, RegistrationRow.validateMetadata,
    RegistrationRow.validateDimensions, RegistrationRow.validateStatementCaps, hp, ne_eq,
    not_true_eq_false, Bool.true_eq_false, c₀, c₁, c₂, c₃, c₄, c₅, c₆, c₇, c₈, c₉, c₁₀, ↓reduceIte,
    Except.mapError, bind, Except.bind, pure, Except.pure]

/-- **Within the row's limits, committed admission with its registration checks accepts exactly
the inputs `committedAdmit` accepts**, with the same metadata. The statement holds for every key,
in particular for the honest key of an instance (`HonestKey`). Without `WithinCommittedRow` the
converse fails: a header with RAM exponent 32 that `committedAdmit` accepts fails the row's RAM
mask (`Dimension("RAM")`). -/
theorem committedAdmitRegistered_eq_ok_iff {key : CommittedKey} {dev : CommittedDevice}
    {h : Header} {cm : CommittedMeta} (lim : WithinCommittedRow dev h) :
    committedAdmitRegistered key dev h = .ok cm ↔ committedAdmit key dev h = .ok cm := by
  refine ⟨committedAdmit_of_committedAdmitRegistered, fun passed => ?_⟩
  simp only [committedAdmit, bind_eq_ok, mapError_eq_ok] at passed
  obtain ⟨⟨hm⟩, hv, hc⟩ := passed
  obtain ⟨hp, hb₁, hb₂, hm₂, hx⟩ := CommittedKey.validate_bounds hv
  obtain ⟨ht₁, ht₂, hr, hi⟩ := committedAdmitChecks_bounds hc
  simp only [committedAdmitRegistered, bind_eq_ok, mapError_eq_ok]
  exact ⟨⟨hm⟩, hv, (), rv64iCommittedRow_admitGeometry hp ⟨hb₁, hb₂⟩ ⟨hm, hm₂⟩ hx ⟨ht₁, ht₂⟩ hr
    hi lim, hc⟩

/-! ## Soundness at committed admission with its registration checks -/

variable {s : Shape} (hcfg : s.configuration = .rv64i)

/-- **Committed admission with its registration checks at an instance**: the check on a key, with
the device of the instance's statement and the header of the instance's exponents and final PC. -/
def committedAdmitRegisteredOfInstance (i : Instance s) (key : CommittedKey) :
    Except RegisteredAdmitError CommittedMeta :=
  committedAdmitRegistered key (CommittedDevice.ofInstance i) (admittedOfInstance hcfg i).header

/-- **The committed RV64I PIOP is sound at the public-admission context**, from committed
admission with its registration checks. Let `i` be an epoch-1 instance of configuration `RV64I`,
let the key be the honest key of its program (`HonestKey`), and let committed admission with the
registration checks of the committed RV64I row accept the key with the instance's device and
header, returning `cm`. Then public admission accepts the instance's program with a context `adm`
whose committed metadata is `cm`, and at `adm` the committed stage verifier is round-by-round sound
against instances with no halting Sail run, with the error bound of
`rv64iCommittedStage_haltingSailRun_sound_of_committedAdmit`, from which this follows by
`committedAdmit_of_committedAdmitRegistered`. -/
theorem rv64iCommittedStage_haltingSailRun_sound_of_committedAdmitRegistered {i : Instance s}
    {key : CommittedKey} {cm : CommittedMeta} (honest : HonestKey hcfg i key)
    (passed : committedAdmitRegisteredOfInstance hcfg i key = .ok cm) :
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
            Fintype.card F128 :=
  rv64iCommittedStage_haltingSailRun_sound_of_committedAdmit hcfg honest
    (committedAdmit_of_committedAdmitRegistered passed)

end BinaryJoltQed.Piop.Stages
