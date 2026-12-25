import BinaryJoltQed.Piop.Stages.Cycles.Reduce

/-!
# The column opening `open.columns`

`reduce.cycles` ends with the claims `CycleOutputClaims` about the committed table: the trace
column values `C` at the final cycle point `r₆` are `C_y = Trace(r₆, y)`, and, when the family
member defers (`familyDeferred`), the residual of its endpoint is `β_F` times the family's value
at `r₆` over all committed columns, growth sheets included. The column opening closes these
claims against the committed table, which the verifier reads through an oracle
(`ColumnOracle`): a query at a point `u` of the column and sheet variables and a cycle point `r`
answers the multilinear extension of the committed cells, `A_r(u) = ∑_z eq(u, z) Cells(r, z)`.

**Without a deferred family** (`directOpeningStage`) the verifier checks that the endpoint is
absent and queries the oracle at the Boolean point of each trace column `y` and at `r₆`; the
answer is `Trace(r₆, y)`, and the verifier checks it against `C_y`. It draws no challenge.

**With a deferred family** (`deferredOpeningStage`) the verifier cannot evaluate the family's
weights against the growth sheets from `C`, so it reduces both claims to one query by a
quadratic Sum-check over the `log W_C` column and sheet variables (`openingRounds`).

1. It checks that the endpoint is present (`endpointPresent`).
2. It draws one coefficient `δ_y` per trace column (`mixDraw`) and forms the mixed claim
   `h = ρ + ∑_y δ_y C_y` from the residual `ρ`.
3. The one-member batch `columnBatch` draws the scale `α`, runs the Sum-check of
   `α · Ψ(z) · A_{r₆}(z)` from `α · h` over the column cube, where
   `Ψ(z) = β_F ∑_i γ_i ω̂_i(r₆, z) + δ_z` (the `δ_z` only on trace columns, `psiWeight`), and
   receives the value `a` that the prover claims for `A_{r₆}(q)` at the point `q` of its
   challenges. It checks `v' = α · Ψ̃(q) · a`.
4. It queries the oracle at `(q, r₆)` and checks the answer against `a` (`openingCheck`).

`columnOpeningStage` selects the case from the public shape, as Rust selects it from the
presence of the deferred member
(`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`, lines 76-99).

**What the model leaves out.** The oracle stands for the opening of the trace commitment. The
compiler that replaces it by the WHIR commitment and its opening proof is outside this model.
In particular:

* Without a deferred family, Rust does not open each column: it folds the sheets of `C` with
  challenges `π` (`crates/binary-jolt-verifier/src/verifier/sheet_fold.rs::SheetFold::new`,
  lines 17-47), draws a column point `ρ`
  (`crates/binary-jolt-verifier/src/verifier/openings.rs:86-88`) and opens the trace commitment
  at the folded point. Those draws belong to the commitment opening, so here the verifier
  queries every trace column at `r₆` and draws nothing.
* With a deferred family, Rust's prover sends the column partials after the rounds and the
  verifier computes `A_{r₆}(q)` from them
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`, lines
  300-311, which call `bits_at_in`); the WHIR opening then proves the partials. Here the prover
  sends the value `a` itself, and the oracle query checks it.
* The verifier here computes `Ψ̃(q)` as the multilinear extension of the Boolean weights `Ψ`.
  Rust computes it from the tensor factors of `q` (`columns.rs::psi_at`, lines 173-205, and
  `ColumnEquality::psi`); that the two agree is not proved here.
* `CycleOutput` carries the endpoint as an option, and the verifier checks that it is present
  exactly when the family defers. In Rust the endpoint is the deferred member's, so the check
  is the branch at
  `crates/binary-jolt-verifier/src/verifier/openings.rs:76-77`.

## Main definitions

* `openingRounds`, `openingColumn`, `openingTable`: the column and sheet variables, the committed
  column at a vertex of their cube, and the committed values at a cycle point on that cube.
* `ColumnOracle`, `ColumnOracle.valueAt`: the oracle of the committed table and its query.
* `ColumnClaims`, `openingCheck`: claimed values of the committed table at points, and the stage
  that checks them against the oracle.
* `checkStage`: a stage that makes one check and passes its input on.
* `tracePoint`, `traceClaims`, `endpointAbsent`, `directOpeningStage`: the opening without a
  deferred family.
* `DeferredColumns`, `endpointPresent`, `mixedClaim`, `mixedTrue`, `MixHolds`, `mixDraw`,
  `psiWeight`, `psiTable`, `openingSummand`, `columnBatch`, `deferredOpeningStage`: the opening
  with a deferred family.
* `columnOpeningStage`: the opening selected by the shape.

## Main statements

* `eval_openingCheck`: the verifier's one check against the oracle answers.
* `eval_checkStage`: the check and the output of a one-check stage.

`OpeningsCert.lean` proves the certificate and the error bound.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive Interaction
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open scoped ENNReal Interactive.Choreo.ProtocolNotation

variable {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
  (shape : CycleBatchShape admitted)

/-! ## The oracle of the committed table -/

/-- `log W_C = 8 + log P_C`, the column variables within a sheet and then the sheet variables,
low first: the number of rounds of the column Sum-check.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::round_count` (lines 35-37) -/
abbrev openingRounds : ℕ := 8 + view.logCommittedSheets

/-- The column cube has one vertex per committed column. -/
theorem openingRounds_card : 2 ^ openingRounds view = 256 * 2 ^ view.logCommittedSheets := by
  show 2 ^ (8 + view.logCommittedSheets) = _
  rw [pow_add]
  rfl

/-- The committed column at a vertex of the column cube: its low eight bits select the column in
its sheet, the others the sheet. -/
def openingColumn (v : Fin (2 ^ openingRounds view)) : Fin (256 * 2 ^ view.logCommittedSheets) :=
  Fin.cast (openingRounds_card view) v

/-- **The committed values at the cycle point `r`** on the column cube:
`A_r(z) = Cells(r, z) = ∑_j eq(r, j) Cells(j, z)`. -/
def openingTable (r : Fin admitted.logT → F128) (d : O.Data) :
    Fin (2 ^ openingRounds view) → F128 :=
  fun v => committedValuesAt view r d (openingColumn view v)

/-- **The oracle of the committed table.** A query at a point `u` of the column and sheet
variables and a cycle point `r` answers `A_r(u) = ∑_z eq(u, z) Cells(r, z)`, the multilinear
extension of the committed cells, first in the cycle variables and then in the column variables.
The bundle may hold other oracles, so the query selects the trace table. The oracle stands for
the opening of the trace commitment; the WHIR opening that replaces it is outside the model.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` (lines 107-114) -/
structure ColumnOracle where
  /-- The query at a column point and a cycle point. -/
  query : (Fin (openingRounds view) → F128) → (Fin admitted.logT → F128) → O.Query
  /-- The field element read from the answer. -/
  read : ∀ q, O.spec q → F128
  /-- The answer is the multilinear extension of the committed cells. -/
  agrees : ∀ d u r, read (query u r) (O.answer d (query u r)) = mleAt u (openingTable view r d)

variable {view} in
/-- The verifier's query to the oracle through the handle `table`, at the column point `u` and
the cycle point `r`. -/
def ColumnOracle.valueAt (oracle : ColumnOracle view) {scope : Choreo.OracleScope}
    (table : OracleMap scope.bundle O) (u : Fin (openingRounds view) → F128)
    (r : Fin admitted.logT → F128) : Choreo.VerifierComp scope F128 :=
  .queryThen (o := ⟨O.Data, O.toInterface⟩) table (oracle.query u r) fun answer =>
    .pure (oracle.read (oracle.query u r) answer)

/-- **Claims about the committed table at `k` points**: at the cycle point `r` and the column
points `u_i`, the claimed values `a_i`. -/
structure ColumnClaims (k : ℕ) where
  /-- The cycle point `r`. -/
  cyclePoint : Fin admitted.logT → F128
  /-- The column points `u_i`. -/
  points : Fin k → Fin (openingRounds view) → F128
  /-- The claimed values `a_i`. -/
  values : Fin k → F128

variable {view} in
/-- The claims hold of the committed data `d`: `a_i = A_r(u_i)` for every `i`. -/
def ColumnClaims.Holds {k : ℕ} (c : ColumnClaims view k) (d : O.Data) : Prop :=
  ∀ i, c.values i = mleAt (c.points i) (openingTable view c.cyclePoint d)

/-- **The check against the oracle**: the verifier queries the oracle at each point `(u_i, r)`
and checks that every answer is the claimed value `a_i`. It draws nothing, and the claims after
it say nothing (`True`): a false claim fails the check. -/
def openingCheck (oracle : ColumnOracle view) (k : ℕ) : Stage O (ColumnClaims view k) Unit where
  spec := OracleProtocolSpec.done
  script :=
    protocol
      input c, oracles table
      verifier runs answers := Choreo.VerifierComp.ofFn k (β := fun _ => F128)
        fun i => oracle.valueAt table (c.points i) c.cyclePoint
      verifier checks "column openings" : ∀ i, answers i = c.values i
      output (), oracles table
  Pre := ColumnClaims.Holds
  Post _ _ := True
  err _ := 0
  errBound := 0

/-- **A stage of one check.** The verifier checks `test x` under the name `name` and outputs
`next x`; it draws nothing and keeps the committed data. -/
def checkStage {In Out : Type} (name : String) (test : In → Bool) (next : In → Out)
    (Pre : In → O.Data → Prop) (Post : Out → O.Data → Prop) : Stage O In Out where
  spec := OracleProtocolSpec.done
  script x := checkThenOutput name (test x) (next x)
  Pre := Pre
  Post := Post
  err _ := 0
  errBound := 0

/-! ## Without a deferred family -/

/-- The Boolean point of the column variables that selects trace column `y`; the trace sheets
come first among the committed sheets, so its sheet bits above the trace sheets are zero. -/
def tracePoint (y : Fin view.traceColumns) : Fin (openingRounds view) → F128 :=
  Protocol.bits (Fin.cast (openingRounds_card view).symm (view.traceColumn y))

/-- The column claims `C_y` at `r₆` and the Boolean point of each trace column. -/
def traceClaims (x : CycleOutput view shape) : ColumnClaims view view.traceColumns :=
  ⟨x.point, tracePoint view, x.columns⟩

/-- **The check that no family endpoint is present**, from the output claims of `reduce.cycles`
to the column claims `C_y` at the points of the trace columns. -/
def endpointAbsent : Stage O (CycleOutput view shape) (ColumnClaims view view.traceColumns) :=
  checkStage "no family endpoint" (fun x => x.endpoint.isNone) (traceClaims view shape)
    (CycleOutputClaims view shape) ColumnClaims.Holds

/-- **The opening without a deferred family.**

1. The verifier checks that no family endpoint is present.
2. For each trace column `y` it queries the oracle at the Boolean point of `y` and at `r₆`, and
   checks that the answer `Trace(r₆, y)` is the claimed value `C_y`.

It draws no challenge, so its error is zero. In Rust the second step is the sheet fold and the
opening of the trace commitment
(`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream`, lines 81-95). -/
def directOpeningStage (oracle : ColumnOracle view) : Stage O (CycleOutput view shape) Unit :=
  (endpointAbsent view shape).seq (openingCheck view oracle view.traceColumns) id

/-! ## With a deferred family -/

/-- **The claims of a deferred family**: the cycle point `r₆`, the trace column values `C` and
the family endpoint. -/
structure DeferredColumns where
  /-- The cycle point `r₆`. -/
  point : Fin admitted.logT → F128
  /-- The trace column values `C` claimed at `r₆`. -/
  columns : Fin view.traceColumns → F128
  /-- The family endpoint: the tensor claims, `γ_F`, `β_F` and the residual `ρ`. -/
  endpoint : CycleFamilyEndpoint view (familySize shape)

variable {view shape} in
/-- The claims of a deferred family hold of the committed data `d`: `C_y = Trace(r₆, y)` for
every trace column, and `ρ = β_F ∑_i γ_{F,i} ∑_z ω̂_i(r₆, z) Cells(r₆, z)`. -/
def DeferredColumns.Holds (x : DeferredColumns view shape) (d : O.Data) : Prop :=
  (∀ y, x.columns y = columnValuesAt view x.point d y) ∧
    x.endpoint.residual = x.endpoint.weight *
      familyGrowthValue view x.endpoint.claims x.endpoint.gammas x.point d

/-- The endpoint with no tensor weight, read when the endpoint is absent, where the check
`endpointPresent` fails. -/
def zeroEndpoint (count : ℕ) : CycleFamilyEndpoint view count :=
  ⟨fun _ => ⟨fun _ _ => 0, 0⟩, fun _ => 0, 0, 0⟩

/-- The claims of a deferred family from the output claims of `reduce.cycles`. -/
def deferredColumns (x : CycleOutput view shape) : DeferredColumns view shape :=
  ⟨x.point, x.columns, x.endpoint.getD (zeroEndpoint view _)⟩

/-- **The check that the family endpoint is present**, from the output claims of
`reduce.cycles` to the claims of the deferred family. -/
def endpointPresent : Stage O (CycleOutput view shape) (DeferredColumns view shape) :=
  checkStage "family endpoint" (fun x => x.endpoint.isSome) (deferredColumns view shape)
    (CycleOutputClaims view shape) DeferredColumns.Holds

variable {view shape} in
/-- **The mixed claim** `h = ρ + ∑_y δ_y C_y`, which the verifier fixes before it draws `α`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnMix::draw`
(lines 146-170) -/
def mixedClaim (x : DeferredColumns view shape) (δ : Fin view.traceColumns → F128) : F128 :=
  x.endpoint.residual + ∑ y, δ y * x.columns y

variable {view shape} in
/-- The true value of the mixed claim:
`β_F ∑_i γ_{F,i} ∑_z ω̂_i(r₆, z) Cells(r₆, z) + ∑_y δ_y Trace(r₆, y)`. -/
def mixedTrue (x : DeferredColumns view shape) (δ : Fin view.traceColumns → F128)
    (d : O.Data) : F128 :=
  x.endpoint.weight * familyGrowthValue view x.endpoint.claims x.endpoint.gammas x.point d +
    ∑ y, δ y * columnValuesAt view x.point d y

/-- The mixed claim holds of the committed data: `h` is its true value. -/
def MixHolds (y : WithValue (DeferredColumns view shape) (Fin view.traceColumns → F128))
    (d : O.Data) : Prop :=
  mixedClaim y.claims y.value = mixedTrue y.claims y.value d

/-- **The draw of `δ`**, one coefficient per trace column, from the claims of the deferred
family to the mixed claim, at error `1 / |F|`. The prover sends nothing and the verifier
checks nothing. -/
def mixDraw : Stage O (DeferredColumns view shape)
    (WithValue (DeferredColumns view shape) (Fin view.traceColumns → F128)) :=
  drawStage (Fin view.traceColumns → F128) DeferredColumns.Holds (MixHolds view shape)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

variable {view shape} in
/-- **The column weight** `Ψ(z) = β_F ∑_i γ_{F,i} ω̂_i(r₆, z) + δ_z` at the committed column
`z`, where `ω̂_i(r₆, z) = ∑_j eq(r₆, j) ω_i(j, z)`; only a trace column receives a `δ`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::psi_at` (lines 173-205) -/
def psiWeight (x : DeferredColumns view shape) (δ : Fin view.traceColumns → F128)
    (z : Fin (256 * 2 ^ view.logCommittedSheets)) : F128 :=
  x.endpoint.weight * ∑ i, x.endpoint.gammas i *
      mleAt x.point (fun j => (x.endpoint.claims i).weight j z) +
    ∑ y, if view.traceColumn y = z then δ y else 0

variable {view shape} in
/-- The column weight `Ψ` on the column cube. -/
def psiTable (x : DeferredColumns view shape) (δ : Fin view.traceColumns → F128) :
    Fin (2 ^ openingRounds view) → F128 :=
  fun v => psiWeight x δ (openingColumn view v)

variable {view shape} in
/-- **The polynomial of the column Sum-check**, `Ψ(z) · A_{r₆}(z)` on the column cube: the
product of the multilinear extensions of the two tables, of degree two in each variable. -/
def openingSummand (x : DeferredColumns view shape) (δ : Fin view.traceColumns → F128)
    (d : O.Data) : MvPolynomial (Fin (openingRounds view)) F128 :=
  onePartProd [psiTable x δ, openingTable view x.point d]

/-- **The column Sum-check as a one-member batch.** The batching coefficient of the one member
is the scale `α`; the combined claim is `α · h`. The `log W_C` rounds have degree two and
bind the column variables before the sheet variables. The prover sends `a = A_{r₆}(q)` at the
point `q` of the challenges, and the terminal check is `v' = α · Ψ̃(q) · a`. The output is the
claim `a = A_{r₆}(q)`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`
(lines 298-318) -/
def columnBatch : Batch O (WithValue (DeferredColumns view shape) (Fin view.traceColumns → F128))
    (ColumnClaims view 1) where
  Member := Unit
  rounds := openingRounds view
  window _ := .full
  degree _ := 2
  degree_pos _ := one_le_two
  deferred := none
  Points := Fin (openingRounds view) → F128
  SentOut := F128
  points _ q := q
  claim x _ := mixedClaim x.claims x.value
  term x q a _ := mleAt q (psiTable x.claims x.value) * a
  makeOutput x q _ a _ := ⟨x.claims.point, fun _ => q, fun _ => a⟩
  summand x d _ := openingSummand x.claims x.value d
  honestSent x q d := mleAt q (openingTable view x.claims.point d)
  Pre := MixHolds view shape
  Post := ColumnClaims.Holds

/-- **The opening with a deferred family.**

1. The verifier checks that the family endpoint is present (`endpointPresent`).
2. It draws `δ`, one coefficient per trace column, and forms `h = ρ + ∑_y δ_y C_y` (`mixDraw`).
3. It draws `α` and runs the `log W_C` quadratic rounds from `α · h` over
   `α · Ψ(z) · A_{r₆}(z)`; the prover sends `a`, and the verifier checks
   `v' = α · Ψ̃(q) · a` at the point `q` of the rounds (`columnBatch`).
4. It queries the oracle at `(q, r₆)` and checks the answer against `a` (`openingCheck`).

`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify_stream`
(lines 268-320) -/
def deferredOpeningStage (oracle : ColumnOracle view) : Stage O (CycleOutput view shape) Unit :=
  (endpointPresent view shape).seq ((mixDraw view shape).seq
    ((columnBatch view shape).stage.seq (openingCheck view oracle 1) id) id) id

/-- **`open.columns`**, from the output claims of `reduce.cycles` (`CycleOutputClaims`) to
nothing pending: the opening with a deferred family when the family member defers, and the
direct opening otherwise. The public shape selects the case, so the prover cannot choose it.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` (lines 76-99) -/
def columnOpeningStage (oracle : ColumnOracle view) : Stage O (CycleOutput view shape) Unit :=
  if familyDeferred view shape then deferredOpeningStage view shape oracle
  else directOpeningStage view shape oracle

/-! ## The checks -/

/-- **The check against the oracle**: on its one transcript the verifier makes the check
`A_r(u_i) = a_i` for every `i`, outputs nothing and keeps the committed data. -/
theorem eval_openingCheck (oracle : ColumnOracle view) {k : ℕ} (c : ColumnClaims view k)
    (d : O.Data) :
    ((openingCheck view oracle k).script c).eval d ⟨⟩ =
      ([⟨"column openings", decide (∀ i,
        mleAt (c.points i) (openingTable view c.cyclePoint d) = c.values i)⟩], (), d) := by
  simp only [openingCheck, Choreo.withInputOracles, Choreo.eval,
    Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure]
  erw [Choreo.VerifierComp.eval_ofFn_of_checks_eq_nil _ _ _ (fun _ => rfl)]
  simp only [ColumnOracle.valueAt, Choreo.VerifierComp.eval, List.nil_append, List.append_nil,
    ← oracle.agrees d]
  rfl

/-- **The check of a one-check stage**: on its one transcript the verifier makes the check
`test x`, outputs `next x` and keeps the committed data. -/
theorem eval_checkStage {In Out : Type} (name : String) (test : In → Bool) (next : In → Out)
    (Pre : In → O.Data → Prop) (Post : Out → O.Data → Prop) (x : In) (d : O.Data) :
    ((checkStage name test next Pre Post).script x).eval d ⟨⟩ = ([⟨name, test x⟩], next x, d) :=
  rfl

end BinaryJoltQed.Piop.Stages
