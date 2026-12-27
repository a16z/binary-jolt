import BinaryJoltQed.Piop.Stages.M.Bridge.Coverage.Empty

/-!
# The checks after `router.cycles` without kept M coverage

The verifier keeps the registered M coverage only when the configuration has M and the M
placement has a pointer, that is when some opcode has a reserved rank. Without M it registers no
coverage (`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:333-335`); with M but
no reserved rank it registers the coverage and drops it
(`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:368-373`,
`crates/binary-jolt-verifier/src/statement/integer.rs:22-26`), and it prepares the M read plan
only from kept coverage (`crates/binary-jolt-verifier/src/verifier/lanes.rs:701-705`). On both
paths the verifier (`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782`)

1. reads no coverage contribution and runs no M preparation: it takes $\mathrm{count}_M = 0$ and
   checks the advice coverage equation once, `check_port_advice_coverage`
   (`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:20-34`), whose
   residual is $\mathrm{count}_M$ plus the port flag counts plus $\mathrm{Advice}(r_3)$ when
   `router.cycles` sends that cell
   (`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:142-152`);
2. draws no pointer certificate and no read coefficients, and hands no M column claim to
   `reduce.cycles`.

The check draws nothing, so its error is zero; the positive read-plan error of
`M.emptyPostCyclesMStage` (`Coverage/Empty.lean`) belongs to a path that keeps the coverage
without a pointer, which Rust does not take. The stage is the no-message check of
`M.emptyCoverageCheckStage` over a view with no column read: `advice` is the rest of the residual
that the input carries. On RV64I, where no family sends $\mathrm{Advice}(r_3)$ and no port flag
exists (`crates/binary-jolt-verifier/src/proof/router_cycle.rs:107-110`, `LinkPresence::advice`),
the residual is the constant zero: the check always passes and the stage passes every claim on
unchanged, so the RV64I stages run from `router.cycles` to `memory.read` with nothing between.

## Main definitions

* `M.absentView`: the view with no column read.
* `M.absentPostCyclesStage`: the advice coverage check with $\mathrm{count}_M = 0$.

## Main statements

* `M.eval_absentPostCyclesStage`: the verifier checks $0 + a = 0$ and outputs its input.
* `M.absentPostCyclesStage_cert`, `M.absentPostCyclesStage_errBound`: the check is certified with
  error zero.
* `M.absentPostCyclesStage_pre_iff`, `M.absentPostCyclesStage_post_iff`: with no other
  contribution, its input and output claims are the carried claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Verifier.Transcript (F128)

namespace M

variable {O : OracleBundle} {I : Type}

/-- **The values the checks without kept M coverage read**: no column read, and the rest
`advice` of the advice residual, the port flag counts plus $\mathrm{Advice}(r_3)$ when sent, with
its true value `trueAdvice`.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs:142-152` -/
def absentView (advice : I → F128) (trueAdvice : I → O.Data → F128) : EmptyView O I 0 where
  reads _ := Fin.elim0
  advice := advice
  trueReads _ _ := Fin.elim0
  trueAdvice := trueAdvice

variable (advice : I → F128) (trueAdvice : I → O.Data → F128) (Rest : I → O.Data → Prop)

/-- **The checks after `router.cycles` without kept M coverage**: the prover sends nothing, and the
verifier checks $0 + \mathrm{advice} = 0$ with $\mathrm{count}_M = 0$ and passes its input on. It
draws nothing and hands no column claim on.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
def absentPostCyclesStage : Stage O I I :=
  emptyCoverageCheckStage (absentView advice trueAdvice) Rest

/-- **The verifier's checks after `router.cycles` without kept M coverage.** On the input claims
`x` the verifier makes one check,
$$0 + a = 0,$$
the advice coverage equation with $\mathrm{count}_M = 0$, where $a$ = `advice x` is the port flag
counts plus $\mathrm{Advice}(r_3)$ when sent. It outputs `x` and keeps the committed data.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` and
`crates/binary-jolt-verifier/src/stages/router/cycles/ports/coverage.rs:20-34` -/
theorem eval_absentPostCyclesStage (x : I) (d : O.Data) :
    ((absentPostCyclesStage advice trueAdvice Rest).script x).eval d ⟨⟩ =
      ([⟨"advice coverage", decide (0 + advice x = 0)⟩], x, d) :=
  rfl

/-- **The checks without kept M coverage are certified**: a true residual passes the check from
the coverage identity, and a passed check with a true residual gives it.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
theorem absentPostCyclesStage_cert : (absentPostCyclesStage advice trueAdvice Rest).Cert :=
  EmptyView.emptyCoverageCheckStage_cert _ Rest

/-- **The error of the checks without kept M coverage is zero**: they draw nothing.
`crates/binary-jolt-verifier/src/verifier/lanes.rs:778-782` -/
theorem absentPostCyclesStage_errBound :
    (absentPostCyclesStage advice trueAdvice Rest).errBound = 0 :=
  rfl

/-- **With no other contribution the checks take the carried claims**: when the advice residual
reads zero and is zero, as on RV64I, the input claims are exactly `Rest`.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs:107-110` -/
theorem absentPostCyclesStage_pre_iff (x : I) (d : O.Data) :
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0) Rest).Pre x d ↔ Rest x d :=
  ⟨fun pre => pre.1.1, fun h => ⟨⟨h, rfl⟩, funext (·.elim0), zero_add 0⟩⟩

/-- **With no other contribution the checks pass the carried claims on**: the output claims are
exactly `Rest`.
`crates/binary-jolt-verifier/src/proof/router_cycle.rs:107-110` -/
theorem absentPostCyclesStage_post_iff (x : I) (d : O.Data) :
    (absentPostCyclesStage (fun _ => 0) (fun _ _ => 0) Rest).Post x d ↔ Rest x d :=
  ⟨fun post => post.1.1, fun h => ⟨⟨h, rfl⟩, funext (·.elim0)⟩⟩

end M

end BinaryJoltQed.Piop.Stages
