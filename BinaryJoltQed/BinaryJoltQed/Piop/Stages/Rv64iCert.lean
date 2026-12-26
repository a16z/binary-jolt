import BinaryJoltQed.Piop.Stages.Router.TailSeam
import BinaryJoltQed.Piop.Stages.TailCert

/-!
# The certificate of the plain RV64I PIOP

This file composes the stages of the plain RV64I PIOP into one certified stage
(`rv64iStage`), from the empty input of `spartan.outer` to nothing pending:

```
spartan.outer → router.slots → router.cycles → memory.read → memory.value
  → memory.bytecode → reduce.cycles → open.columns
```

The first three stages form the front chain (`frontChain`): `spartan.outer` reduces the lane
relation to the claims `az`, `bz`, `cz` at `(ρ₁, r₁)`; `router.slots` draws the slot point `x`
and leaves the router folds `Fold_ρ(x)`; `router.cycles` draws the cycle point `r₃` and leaves the
18 router factors at `(x, r₃)`. The last five stages form the tail (`rv64iTailStage`), run on the
plain RV64I shape (`plainRv64iShape mirror`: no added column claim, no family) at the input
`tailInputOf mirror y` built from the output `y` of `router.cycles`.

The input claims (`Rv64iPre`) are claims about the committed bit table `bitsOf d`:

* `OuterResidualVanishes`: `A[i, j] B′[i, j] + C″[i, j] = 0` at every row `i` and cycle `j`, the
  lane relation of every cycle (the claim of `spartan.outer`);
* `EntryPc`: the PC of cycle 0 is the entry PC of the statement (condition (E) of
  `lem:piop-replay`);
* `OutputsAgree`: the final RAM agrees with the public outputs at every word of the output mask
  (condition (O));
* `ProtectedStoresKeep`: no store changes a protected word;
* `ChunksOneHot`: every chunk of the table is one-hot at every cycle (the first half of (R));
* `FinalRowValid`: the final PC of the public program indexes a valid row.

The first five are the claims about the witness that the PIOP tests: `router.slots` binds
`EntryPc`, `OutputsAgree`, `ProtectedStoresKeep` and the one-hot claim of the position chunks at
`x`; `router.cycles` binds the protected-write and position claims and the one-hot claim of the
tested address chunks at `r₃` (`Router/Slots/Deferred.lean`, `Router/Cycles/Deferred.lean`).
`FinalRowValid` is a claim about the public program alone, which admission does not check and
the membership term of `memory.bytecode` tests; it enters at the seam into the tail
(`routerCyclesDeferred_post_iff_tailPre`). The output claim is `True`: `open.columns` closes every
claim against the column oracle.

The error is the sum of the eight stage errors (`rv64iStage_errBound`),

```
((4t + 25) + 36 + (5t + 1) + (4a + 3t + 1) + (4t + 2) + (2b + 2) + (2 + t D) + 0) / |F|
  = (4a + 2b + (16 + D) t + 69) / |F|
```

for `a = log K_ram`, `b = log K_bc`,
`t = log T` and the cycle degree `D` (`cycleDegree`). On this shape the family does not defer, so
`open.columns` opens the columns directly with error zero.

Two caveats bound what this certificate says.

* **The halt check is not part of it.** Rust's `memory.bytecode` also runs the public check
  `check_public_halt`, that the final row halts; the stage model leaves it out. The certificate
  assumes only `FinalRowValid`, which the halt check implies.
* **The error excludes the commitment opening.** `open.columns` checks the claims against an
  ideal column oracle. Rust still folds the sheets with challenges `π` and draws the column point
  `ρ_col` on the direct path; those draws belong to the compiler that replaces the oracle by the
  commitment opening, and their error is not in `rv64iStage_errBound` (`OpeningsCert.lean`).

## Main definitions

* `rv64iStage`: the front chain, then the tail, under `FinalRowValid`.
* `Rv64iPre`: the six input claims.

## Main statements

* `rv64iStage_pre`, `rv64iStage_post`, `rv64iStage_errBound`: the claims and the error.
* `rv64i_cert`: the stage is certified when the trace view and the bit table read the same
  committed data (`TableAgrees`).

## References

* `sections/04_piop.tex` of the paper: the stages of §4 and the decoding lemma
  (`lem:piop-replay`), whose conditions (R), (E), (O) the input claims give with the lane rows.
* `crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 83-96) and
  `verify_stages` (lines 118-145): `spartan.outer` and `router.slots` in
  `crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` (lines 206, 273),
  then `router.cycles` and the memory stages, then `reduce.cycles` and the openings in
  `crates/binary-jolt-verifier/src/verifier/openings.rs::finish_stages` (lines 92-120).
* `crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::check_public_halt`
  (lines 311-335): the public halt check that the certificate leaves out.
* `crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::fold` (lines 38-53): the
  sheet fold of the commitment opening.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive
open BinaryJoltQed.Protocol
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open scoped ENNReal

variable (admitted : Admitted) {O : OracleBundle} (view : TableView admitted O)
  (mirror : MirrorSet admitted.widths) (bitsOf : O.Data → BitTable admitted)
  (oracle : ColumnOracle view)

/-- **The plain RV64I PIOP**: the front chain `spartan.outer`, `router.slots`, `router.cycles`
with the claims they bind at `x` and `r₃` (`frontChain`), then the tail `memory.read`,
`memory.value`, `memory.bytecode`, `reduce.cycles`, `open.columns` on the plain RV64I shape at
the input `tailInputOf mirror y`, with the validity of the final row of the public program added
to the input claims.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` (lines 83-96) -/
def rv64iStage : Stage O SpartanOuterInput Unit :=
  ((frontChain admitted bitsOf).seq (rv64iTailStage admitted view (plainRv64iShape mirror) bitsOf
    oracle) (tailInputOf mirror)).assuming fun _ => FinalRowValid admitted

/-- **The input claims of the plain RV64I PIOP**, about the committed bit table `bitsOf d`: the
lane residual vanishes at every row and cycle, the PC of cycle 0 is the entry PC, the final RAM
agrees with the public outputs, no store changes a protected word, every chunk is one-hot, and
the final row of the public program is valid. -/
def Rv64iPre (bitsOf : O.Data → BitTable admitted) (d : O.Data) : Prop :=
  OuterResidualVanishes (bitsOf d) ∧
    EntryPc admitted.widths (fieldTable (bitsOf d)) admitted.pub ∧
    Protocol.OutputsAgree admitted.widths (fieldTable (bitsOf d)) admitted.pub ∧
    ProtectedStoresKeep admitted.widths (fieldTable (bitsOf d)) admitted.pub
      admitted.protectedWords ∧
    ChunksOneHot admitted.widths (fieldTable (bitsOf d)) ∧
    FinalRowValid admitted

/-- **The input claims of `rv64iStage` are `Rv64iPre`**: those of the front chain
(`frontChain_pre`) and the validity of the final row. -/
theorem rv64iStage_pre (x : SpartanOuterInput) (d : O.Data) :
    (rv64iStage admitted view mirror bitsOf oracle).Pre x d ↔ Rv64iPre admitted bitsOf d :=
  (and_congr_left' (frontChain_pre admitted bitsOf x d)).trans
    ⟨fun ⟨⟨s, e, o, p, c⟩, f⟩ => ⟨s, e, o, p, c, f⟩,
      fun ⟨s, e, o, p, c, f⟩ => ⟨⟨s, e, o, p, c⟩, f⟩⟩

/-- **The output claim of `rv64iStage` is `True`**: `open.columns` leaves no claim. -/
theorem rv64iStage_post (u : Unit) (d : O.Data) :
    (rv64iStage admitted view mirror bitsOf oracle).Post u d ↔ True :=
  Iff.rfl

/-- **The error of the plain RV64I PIOP** is `(4a + 2b + (16 + D) t + 69) / |F|`, with
`a = log K_ram`, `b = log K_bc`, `t = log T` and the cycle degree `D`: the sum of
`(4t + 25) / |F|` for `spartan.outer`, `36 / |F|` for `router.slots`, `(5t + 1) / |F|` for
`router.cycles`, and the errors of the tail (`rv64iTailStage_errBound`), where `open.columns`
opens directly with error zero because the plain shape has no family. It excludes the error of
the commitment opening that replaces the column oracle. -/
theorem rv64iStage_errBound :
    (rv64iStage admitted view mirror bitsOf oracle).errBound =
      (4 * admitted.logKRam + 2 * admitted.logKBytecode +
        (16 + cycleDegree admitted) * admitted.logT + 69 : ℝ≥0∞) / Fintype.card F128 := by
  rw [show (rv64iStage admitted view mirror bitsOf oracle).errBound =
      (spartanOuterStage admitted bitsOf).errBound +
        (routerSlotsDeferredStage admitted bitsOf).errBound +
        (routerCyclesDeferredStage admitted bitsOf).errBound +
        (rv64iTailStage admitted view (plainRv64iShape mirror) bitsOf oracle).errBound from rfl,
    spartanOuterStage_errBound, routerSlotsDeferredStage_errBound,
    routerCyclesDeferredStage_errBound, rv64iTailStage_errBound,
    show familyDeferred view (plainRv64iShape mirror) = false from rfl]
  simp only [Bool.false_eq_true, ite_false, add_zero, ENNReal.div_add_div_same]
  congr 1
  ring

/-- **The plain RV64I PIOP is certified**, with the error `rv64iStage_errBound`, when the trace
view and the bit table read the same committed data (`TableAgrees`). The front chain is certified
(`frontChain_cert`), the tail is certified (`rv64iTail_cert`), and the output claims of the front
chain with `FinalRowValid` are exactly the input claims of the tail
(`routerCyclesDeferred_post_iff_tailPre`). -/
theorem rv64i_cert (agrees : TableAgrees view bitsOf) :
    (rv64iStage admitted view mirror bitsOf oracle).Cert :=
  (frontChain_cert admitted bitsOf).seq_assuming
    (rv64iTail_cert bitsOf view (plainRv64iShape mirror) oracle agrees)
    (fun y d post final =>
      (routerCyclesDeferred_post_iff_tailPre bitsOf agrees mirror y d).mp ⟨post, final⟩)
    fun y d => (routerCyclesDeferred_post_iff_tailPre bitsOf agrees mirror y d).mpr

end BinaryJoltQed.Piop.Stages
