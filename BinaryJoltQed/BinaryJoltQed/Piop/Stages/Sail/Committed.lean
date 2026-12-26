import BinaryJoltQed.Piop.Stages.Rv64i.CommittedCert
import BinaryJoltQed.Piop.Stages.Sail.Cert

/-!
# Soundness of the committed RV64I PIOP for halting Sail runs

This file carries the Sail bridge of the plain RV64I PIOP (`Piop/Stages/Sail/Cert.lean`) to the
PIOP of a committed program (`rv64iCommittedStage`, `Piop/Stages/Rv64i/CommittedCert.lean`). The
input claims of the committed PIOP are those of the public mode, `Rv64iPre`
(`rv64iCommittedStage_pre`), so every consequence of `Rv64iPre` carries over unchanged: the
ideal trace of the decoding lemma and, at an admitted context that matches an epoch-1 instance
`i` of configuration `RV64I`, a halting Sail run of `i`.

With the certificate of the committed PIOP (`rv64iCommitted_cert`), this gives soundness for the
public relation. If `i` has no halting Sail run, the committed stage verifier is round-by-round
sound: each challenge `c` turns the verifier's state from false to true with probability at most
`err c`, and along every run of the verifier these errors sum to at most
`(4a + 2b + 2m + (16 + D) t + s + 73) / |F|` (`rv64iCommittedStage_errBound`). Here
`a = log K_ram`, `b = log K_bc`, `m` is the log of the number of image words, `t = log T`,
`s = log P_T` and `D` is the cycle degree. Against the public bound, `memory.image` adds `2m + 2`
and committed `memory.bytecode` adds one.

## What the committed mode adds

The premises are those of `rv64iStage_haltingSailRun_sound` and one more, `StaticEncodes`: the
static table that the key commits to is the packed sheet of the admitted rows and holds the
admitted image words. No verifier check gives `StaticEncodes`; trusted key generation does.
Rust derives the key from the program in the trusted preprocessing
(`crates/binary-jolt-prover/src/key.rs:330-341`, `derive_program_key`), and the verifier retains
a key derived locally or supplied by that pipeline
(`crates/binary-jolt-verifier/src/preprocessing.rs:62-69`, `VerifierPreprocessing::committed`).
`TableAgrees` is a premise of both modes.

## What is left out

* **Admission of a committed program.** The model has one admission function, `Verifier.admit`,
  which builds the admitted context from a statement that holds the program rows and image. In
  committed mode the Rust verifier holds the key and its metadata, not the rows: the transcript
  binds the key's digest (`crates/binary-jolt-verifier/src/transcript.rs:103-104`). The public
  analogue `rv64iStage_haltingSailRun_sound_of_admit` takes `StatementMatchesInstance`, which
  equates the statement's rows and image with the instance's. For a committed program that is a
  fact about the program that trusted key generation read, which the verifier cannot check. The
  committed analogue needs a model of committed admission from `CommittedMeta` and the key, and
  the obligation that the key's digest is the digest of the instance's program, so that the rows
  `StaticEncodes` names are the instance's. Neither exists yet, so this file states no such
  theorem.
* The caveats of `Piop/Stages/Sail/Cert.lean` and `Piop/Stages/Rv64i/CommittedCert.lean` carry
  over: the bound excludes the soundness error of the WHIR opening, the stage models one segment
  with no continuation, and grinding and the wire format sit below the model.

## Main statements

* `rv64iCommittedPre_idealTrace`: the committed input claims give the ideal trace.
* `rv64iCommittedPre_haltingSailRun_of_matches`, `rv64iCommittedPre_haltingSailRun`: the
  committed input claims give a halting Sail run of the instance.
* `rv64iCommittedStage_haltingSailRun_sound`: if the instance has no halting Sail run, the
  committed RV64I PIOP is round-by-round sound with the error `rv64iCommittedStage_errBound`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open scoped ENNReal

/-- **The committed input claims give the ideal trace.** On committed data whose bit table
satisfies the input claims of the committed RV64I PIOP, the field table satisfies the ideal trace
of the protocol layer (`IdealTrace`): the input claims are `Rv64iPre`
(`rv64iCommittedStage_pre`), which gives the ideal trace (`rv64iPre_idealTrace`).
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::output_expression` -/
theorem rv64iCommittedPre_idealTrace {admitted : Admitted} {O : OracleBundle}
    {view : TableView admitted O} {mirror : MirrorSet admitted.widths}
    {bitsOf : O.Data → BitTable admitted}
    {staticOf : O.Data → StaticTable admitted.committedMeta.shape}
    {traceOracle : TraceOracle view} {staticOracle : StaticFaceOracle staticOf}
    {x : SpartanOuterInput} {d : O.Data}
    (pre : (rv64iCommittedStage admitted view mirror bitsOf staticOf traceOracle
      staticOracle).Pre x d) :
    IdealTrace admitted.widths (fieldTable (bitsOf d)) admitted.pub
      admitted.lowestAddress.toBitVec :=
  rv64iPre_idealTrace ((rv64iCommittedStage_pre admitted view mirror bitsOf staticOf traceOracle
    staticOracle x d).mp pre)

/-- **The committed input claims give a halting Sail run.** Let an admitted context match an
epoch-1 instance of configuration `RV64I`. If committed data satisfies the input claims of the
committed RV64I PIOP at that context, the instance has a halting Sail run
(`rv64iPre_haltingSailRun_of_matches`, through `rv64iCommittedStage_pre`). The halt at the final
PC enters through the membership term of committed `memory.bytecode`, the halt check of
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs:289-295`. -/
theorem rv64iCommittedPre_haltingSailRun_of_matches {s : Shape} {hcfg : s.configuration = .rv64i}
    {i : Instance s} {adm : Admitted} (m : AdmittedMatchesInstance hcfg i adm)
    {O : OracleBundle} {view : TableView adm O} {mirror : MirrorSet adm.widths}
    {bitsOf : O.Data → BitTable adm} {staticOf : O.Data → StaticTable adm.committedMeta.shape}
    {traceOracle : TraceOracle view} {staticOracle : StaticFaceOracle staticOf}
    {x : SpartanOuterInput} {d : O.Data}
    (pre : (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).Pre x d) :
    ∃ n, HaltingSailRun i n :=
  rv64iPre_haltingSailRun_of_matches m
    ((rv64iCommittedStage_pre adm view mirror bitsOf staticOf traceOracle staticOracle x d).mp pre)

/-- **The committed input claims give a halting Sail run**, at the admitted context of the
instance (`admittedOfInstance`): `rv64iCommittedPre_haltingSailRun_of_matches` with
`admittedOfInstance_matches`. -/
theorem rv64iCommittedPre_haltingSailRun {s : Shape} (hcfg : s.configuration = .rv64i)
    (i : Instance s) {O : OracleBundle} {view : TableView (admittedOfInstance hcfg i) O}
    {mirror : MirrorSet (admittedOfInstance hcfg i).widths}
    {bitsOf : O.Data → BitTable (admittedOfInstance hcfg i)}
    {staticOf : O.Data → StaticTable (admittedOfInstance hcfg i).committedMeta.shape}
    {traceOracle : TraceOracle view} {staticOracle : StaticFaceOracle staticOf}
    {x : SpartanOuterInput} {d : O.Data}
    (pre : (rv64iCommittedStage (admittedOfInstance hcfg i) view mirror bitsOf staticOf
      traceOracle staticOracle).Pre x d) : ∃ n, HaltingSailRun i n :=
  rv64iCommittedPre_haltingSailRun_of_matches (admittedOfInstance_matches hcfg i) pre

/-- **The committed RV64I PIOP is sound for halting Sail runs.** Let an admitted context match an
epoch-1 instance `i` of configuration `RV64I`, let the trace view and the bit table read the same
committed data (`TableAgrees`), and let the static table be the honest key of the admitted
program (`StaticEncodes`, given by trusted key generation). The input language holds for every
stage input `(x, d)` when `i` has a halting Sail run and for none otherwise; the output language
holds for every output, since the output claim is `True`. If `i` has no halting Sail run, some
state function is false on the empty transcript, stays false under every prover message, makes
the verifier reject from a false state, and turns from false to true at challenge `c` with
probability at most `err c`. Along every run of the verifier these errors sum to at most
`(4a + 2b + 2m + (16 + D) t + s + 73) / |F|` (`rv64iCommittedStage_errBound`).

The bound leaves out the soundness error of the WHIR opening of the trace and static faces
(module docstring).
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 83-96) -/
theorem rv64iCommittedStage_haltingSailRun_sound {s : Shape} {hcfg : s.configuration = .rv64i}
    {i : Instance s} {adm : Admitted} (m : AdmittedMatchesInstance hcfg i adm)
    {O : OracleBundle} (view : TableView adm O) (mirror : MirrorSet adm.widths)
    (bitsOf : O.Data → BitTable adm) (staticOf : O.Data → StaticTable adm.committedMeta.shape)
    (traceOracle : TraceOracle view) (staticOracle : StaticFaceOracle staticOf)
    (agrees : TableAgrees view bitsOf) (encodes : StaticEncodes adm staticOf) :
    (Choreo.oracleVerifier (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle
        staticOracle).script).rbrSoundness {_z | ∃ n, HaltingSailRun i n} Set.univ
        (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).err ∧
      ∀ path, ∑ c ∈ challengeNodesOn oracleRoles (rv64iCommittedStage adm view mirror bitsOf
          staticOf traceOracle staticOracle).spec path,
          (rv64iCommittedStage adm view mirror bitsOf staticOf traceOracle staticOracle).err c ≤
        (4 * adm.logKRam + 2 * adm.logKBytecode + 2 * adm.program.logImageWords +
          (16 + cycleDegree adm) * adm.logT + view.logTraceSheets + 73 : ℝ≥0∞) /
          Fintype.card F128 := by
  have cert := rv64iCommitted_cert adm view mirror bitsOf staticOf traceOracle staticOracle
    agrees encodes
  refine ⟨SoundAt.sound fun x d => (cert.soundAt x d).weaken
    (rv64iCommittedPre_haltingSailRun_of_matches m) (fun _ _ _ => trivial), fun path => ?_⟩
  rw [← rv64iCommittedStage_errBound]
  exact cert.bound path

end BinaryJoltQed.Piop.Stages
