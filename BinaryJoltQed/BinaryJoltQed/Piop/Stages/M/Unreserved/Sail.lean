import BinaryJoltQed.Piop.Stages.M.Unreserved.ChainCert
import BinaryJoltQed.Spec.Defs.Instance.Admission

/-!
# Soundness of the RV64IM verifier with no M record for halting Sail runs

This file states what the certificate of the RV64IM verifier with no reserved M record
(`M.unreservedChainStage_cert`) proves about the public relation, as `Stages/Sail/Cert.lean` does
for plain RV64I. Fix an epoch-1 public instance `i` of configuration RV64IM whose placement
reserves no M record, and an admitted context, configured rows and route context that match it
(`M.UnreservedMatchesInstance`). If `i` has no halting Sail run (`Spec.Epoch1.HaltingSailRun`),
the stage verifier is round-by-round sound against every committed bit table, and along every
run of the verifier the errors sum to at most `(4a + 2b + (16 + D) t + s + 70) / |F|`, the error
of plain RV64I (`M.unreservedChainStage_errBound`).

## The open link

The theorem takes one statement that is not proved: the input claims of the chain
(`M.UnreservedChainPre`) give a halting Sail run of a matching instance (`M.UnreservedRunLink`).
Plain RV64I proves its link (`rv64iPre_haltingSailRun_of_matches`) through the RV64I extractor,
whose premises read the admitted RV64I rows `admitted.pub`, the RV64I routes and a program that
lists no M instruction. Neither form of that proof carries over:

* the RV64I lemmas cannot be reused on the configured rows. Under RV64IM the `SUCCESS` halt has
  selector 45 in the configured rows and 44 in `admitted.pub` (`M/Unreserved/Path.lean`). The
  smallest counterexample is a program that does not panic: the chain's claimed halt
  `ConfiguredFinalRowHalts` sets selector 45 at the final row, while the RV64I claim
  `FinalRowHalts admitted.widths admitted.pub` asks for selector 44 there. Moreover an RV64IM
  source may list an M instruction that the run never reaches, which the RV64I extractor's
  premise `Program.Admits false` excludes;
* the composition's sheet extraction, which already covers a shape with no M reservation
  (`identitiesRelation` with its zero-`Advice` branch), lies under `Piop/Composition`, which the
  stage layer does not import.

The configured extractor of the machine does not close the link either. `Machine.Run.extract_trace`
and `Machine.Run.configured_sail_extract_sound` take `Configuration.ZicclsmLines`, which asks
for Zicclsm, and RV64IM has none (`M.rv64imConfiguration_not_zicclsmLines`). The replay that
covers every configuration without expansion rows, Zicclsm or not
(`Constraints.Run.Epoch1.traceRuns_of_liveTables`), lies under `Piop/Ports`, which the stage
layer does not import.

`M/Unreserved/Entries.lean` proves the entries of `Constraints.Run.ConstraintEquations` that the
empty record list settles: the straddle obligations, the RAM access, the outputs and the integer
records. A proof of the link through an extractor for aligned configurations still needs the
lane rows and the routing identity (the residual on `rv64imRouteTensors` read as
`Constraints.Run.routedWitness` with no record), the register reads, and register zero, which
needs that every valid configured row lowers a source instruction (a fact of the instance) and
an aligned form of `Constraints.Run.regVal_zero_of_lowered`, which takes the Zicclsm lines.

## What the statement leaves out

As for plain RV64I: the trace commitment is an ideal oracle of the packed trace rows, so the
soundness error of the WHIR opening is not in the bound; grinding and the checks of the wire
format are left out; `TableAgrees` is a premise about the layout of the commitment. The
committed data is an input of the stage, so the statement is soundness for the relation of the
instance, not knowledge soundness.

## Main definitions

* `M.UnreservedMatchesInstance`: an admitted context, configured rows and route context that
  carry the fields of an RV64IM instance with no M reservation.
* `M.UnreservedRunLink`: the open link from the input claims of the chain to a halting Sail run.

## Main statements

* `M.unreservedChainStage_haltingSailRun_sound`: if the fixed instance has no halting Sail run,
  the RV64IM verifier with no M record is round-by-round sound with the error of plain RV64I.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Piop.Memory.Bytecode (NativeConfiguration)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Spec.Epoch1 (HaltingSailRun Instance Shape)
open scoped ENNReal

namespace M

/-- **An admitted context, configured rows and route context match an RV64IM instance with no M
reservation** when the instance has configuration RV64IM and its placement reserves no M record,
the configured rows are the RV64IM rows of the base, and the context carries the base's chunk
widths, I/O indices, lowest address, panic bit and protected words, the shape's trace exponent
and the instance's final PC. The route context names the same widths and lowest address, so
`rv64imRouteTensors ctx` are the RV64IM lane routes of the instance.
`crates/binary-jolt-arith/src/integer/placement.rs:368-371` (no record pointer without reserved
ranks), `crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish` -/
structure UnreservedMatchesInstance {s : Shape} (i : Instance s) (adm : Admitted)
    (native : NativeConfiguration adm) (ctx : Protocol.Routes.Context) : Prop where
  /-- The instance has configuration RV64IM. -/
  configuration : s.configuration = rv64imConfiguration
  /-- The placement reserves no M record. -/
  unreserved : s.placement.integer = none
  /-- The configured rows use the RV64IM codec. -/
  codec : native.configuration = rv64imConfiguration
  /-- The configured rows are the base's public rows. -/
  rows : HEq native.pub i.base.pub
  /-- The admitted chunk widths are the base's. -/
  widths : adm.widths = i.base.widths
  /-- The admitted I/O word indices are the base's. -/
  io : adm.io = i.base.io
  /-- The admitted lowest RAM address is the base's. -/
  lowestAddress : adm.lowestAddress = i.base.lowestAddress
  /-- The admitted panic bit is the base's. -/
  panic : adm.statement.panic = i.base.statement.panic
  /-- The admitted protected words are the base's. -/
  protectedWords : adm.protectedWords = i.base.protectedWords
  /-- The admitted trace exponent is the shape's. -/
  logT : adm.logT = s.logT
  /-- The admitted final PC is the instance's. -/
  finalPc : adm.finalPc = i.finalPc
  /-- The route context has the admitted chunk widths. -/
  ctxWidths : ctx.widths = adm.widths
  /-- The route context has the admitted lowest address. -/
  ctxLowestAddress : ctx.lowestAddress = adm.lowestAddress.toBitVec.toNat

/-- **The input claims of the chain give a halting Sail run (unproved).** For every RV64IM
instance with no M reservation and every matching context, a bit table that satisfies the five
input claims of the chain (`M.UnreservedChainPre`: the lane residual on the configured rows and
the RV64IM routes, entry PC, outputs, protected stores and position chunks, one-hot chunks, no
`ADVICE` fetch, the configured halt) witnesses a halting Sail run of the instance.

This is the RV64IM counterpart of `rv64iPre_haltingSailRun_of_matches`, which is proved for plain
RV64I. It is open: the module docstring says why the RV64I proof does not carry over and which
configured lemmas a proof would use. It is a fact about the extractor of the machine, not about
the verifier, so the soundness theorem below takes it as a premise.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 87-100),
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-783` (no `ADVICE` fetch with a zero M
count) -/
def UnreservedRunLink : Prop :=
  ∀ {s : Shape} {i : Instance s} {adm : Admitted} {native : NativeConfiguration adm}
    {ctx : Protocol.Routes.Context}, UnreservedMatchesInstance i adm native ctx →
    ∀ {O : OracleBundle} {bitsOf : O.Data → BitTable adm} {d : O.Data},
      UnreservedChainPre adm native bitsOf ctx d → ∃ n, HaltingSailRun i n

/-- **The RV64IM verifier with no M record is sound for halting Sail runs.** Let an admitted
context, configured rows and route context match an epoch-1 instance `i` of configuration
RV64IM with no M reservation (`UnreservedMatchesInstance`), let the trace view and the bit table
read the same committed data (`TableAgrees`), and grant the open link `UnreservedRunLink`. The
input language holds for every stage input `(x, d)` when `i` has a halting Sail run and for none
otherwise; the output language holds for every output, since the output claim is `True`. If `i`
has no halting Sail run, some state function is false on the empty transcript, stays false under
every prover message, makes the verifier reject from a false state, and turns from false to true
at challenge `c` with probability at most `err c`. Along every run of the verifier these errors
sum to at most `(4a + 2b + (16 + D) t + s + 70) / |F|`, with `a = log K_ram`, `b = log K_bc`,
`t = log T`, `s = log P_T` and the cycle degree `D` (`unreservedChainStage_errBound`), the bound
of plain RV64I.

The bound leaves out the soundness error of the WHIR opening, and the verifier leaves out
grinding and the wire format (module docstring).
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 87-100) -/
theorem unreservedChainStage_haltingSailRun_sound {s : Shape} {i : Instance s} {adm : Admitted}
    {native : NativeConfiguration adm} {ctx : Protocol.Routes.Context}
    (m : UnreservedMatchesInstance i adm native ctx) (link : UnreservedRunLink)
    {O : OracleBundle} (view : TableView adm O) (mirror : MirrorSet adm.widths)
    (bitsOf : O.Data → BitTable adm) (oracle : TraceOracle view)
    (agrees : TableAgrees view bitsOf) :
    (Choreo.oracleVerifier
        (unreservedChainStage adm native bitsOf ctx view mirror oracle).script).rbrSoundness
        {_z | ∃ n, HaltingSailRun i n} Set.univ
        (unreservedChainStage adm native bitsOf ctx view mirror oracle).err ∧
      ∀ path, ∑ c ∈ challengeNodesOn oracleRoles
          (unreservedChainStage adm native bitsOf ctx view mirror oracle).spec path,
          (unreservedChainStage adm native bitsOf ctx view mirror oracle).err c ≤
        (4 * adm.logKRam + 2 * adm.logKBytecode + (16 + cycleDegree adm) * adm.logT +
          view.logTraceSheets + 70 : ℝ≥0∞) / Fintype.card F128 := by
  have cert := unreservedChainStage_cert (native := native) (ctx := ctx) (mirror := mirror)
    (oracle := oracle) agrees
  refine ⟨SoundAt.sound fun x d => (cert.soundAt x d).weaken (fun pre => link m pre)
    (fun _ _ _ => trivial), fun path => ?_⟩
  rw [← unreservedChainStage_errBound]
  exact cert.bound path

end M

end BinaryJoltQed.Piop.Stages
