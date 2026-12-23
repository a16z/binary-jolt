import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Link.EarlyProducts

/-!
# The opening of a Keccak partition's early outputs

The prover sends the early outputs at the five members' common record endpoint. The verifier
then binds each sent output to the committed table. This file states that binding as Rust makes
it, as tensor claims on the committed cells.

## What Rust does

Rust checks that the five members end at one point
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:391`, `finish_link`).
It then builds one check per sent output
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:14`, `link_claims`).

* A flag is claimed as one cell of the flag segment, with no constant.
* A cycle, mirrored or padding output has a read with a public constant. Rust reads it on each
  cycle block and keeps the blocks with a nonzero weight. The sent value plus the constant is
  claimed as the sum of the kept blocks' reads.
* If no block is kept, nothing is opened. Rust checks that the sent value plus the constant is
  zero (`claims.rs:57`). A tensor claim with no read is rejected
  (`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs:842`, `TensorClaim::check`).

The claims go to the cycle reduction as tensor claims. That stage proves them about the
committed table.

## How to read the model

The committed table is a grid of cells, `cells cycle column`. For the cycle reduction it is
`view.cells data` of a `Cycles.TableView`. Each read is given by its weight on every cell at the
endpoint. That weight is the record equality at the endpoint times the read's column weight.

## Main definitions

* `EarlyTensorClaim`: a weight on each cell and a claimed value.
* `EarlyOutputRead`: how the verifier reads one early output from the cells.
* `keptBlocks`, `outputCheck`, `earlyLinkChecks`: the check Rust makes for each sent output.
* `earlyLinkClaims`: the tensor claims that go to the opening.
* `ConstantChecksPass`: the checks Rust makes at once.
* `EarlyClaimsHold`: the opening's soundness, as a premise.
* `EarlyPartition.ColumnsAreReads`: the model's record columns are the reads of the cells.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle}

/-- **A read's value on the committed cells**: the sum over all cells of weight times cell.

`weight` and `cells` are grids indexed by cycle row and committed column. -/
def cellSum {cycles columns : ℕ} (weight cells : Fin cycles → Fin columns → F128) : F128 :=
  ∑ cycle, ∑ column, weight cycle column * cells cycle column

/-- **One tensor claim**: the weighted sum of the committed cells equals `value`.

This is the form the cycle reduction takes as input.

`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs:836` (`TensorClaim`) -/
structure EarlyTensorClaim (cycles columns : ℕ) where
  /-- The claim's weight on each committed cell. -/
  weight : Fin cycles → Fin columns → F128
  /-- The claimed value. -/
  value : F128

/-- **A tensor claim is true of the cells**: its weighted sum of `cells` is its value. -/
def EarlyTensorClaim.Holds {cycles columns : ℕ} (claim : EarlyTensorClaim cycles columns)
    (cells : Fin cycles → Fin columns → F128) : Prop :=
  cellSum claim.weight cells = claim.value

/-- **How the verifier reads one early output from the committed cells.**

How to read the constructors. `flag weight` is a flag: `weight` selects its cell of the flag
segment. `pointer blocks constant` is a cycle, mirrored or padding output. Each entry of `blocks`
is the read's weight on one cycle block. `constant` is the read's public constant.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:275` (`link_reads`),
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:31` (`AuxRead`) -/
inductive EarlyOutputRead (cycles columns : ℕ) where
  /-- A flag, read as one cell of the flag segment. -/
  | flag (weight : Fin cycles → Fin columns → F128)
  /-- A pointer output, read on the cycle blocks, with a public constant. -/
  | pointer (blocks : List (Fin cycles → Fin columns → F128)) (constant : F128)

/-- **The output a read describes**, on the cells: the flag's cell, or the sum of the block
reads minus the constant. -/
def EarlyOutputRead.value {cycles columns : ℕ} (cells : Fin cycles → Fin columns → F128) :
    EarlyOutputRead cycles columns → F128
  | .flag weight => cellSum weight cells
  | .pointer blocks constant => (blocks.map fun weight => cellSum weight cells).sum - constant

/-- **The verifier's check on one sent output**: a tensor claim to open, or a value that must be
zero. -/
inductive EarlyOutputCheck (cycles columns : ℕ) where
  /-- A tensor claim, sent to the opening. -/
  | opened (claim : EarlyTensorClaim cycles columns)
  /-- A value the verifier checks to be zero at once. -/
  | constant (target : F128)

/-- **The check is true of the cells**: the claim holds, or the target is zero. -/
def EarlyOutputCheck.Holds {cycles columns : ℕ} (cells : Fin cycles → Fin columns → F128) :
    EarlyOutputCheck cycles columns → Prop
  | .opened claim => claim.Holds cells
  | .constant target => target = 0

/-- The tensor claim of a check, if it opens one. -/
def EarlyOutputCheck.claim? {cycles columns : ℕ} :
    EarlyOutputCheck cycles columns → Option (EarlyTensorClaim cycles columns)
  | .opened claim => some claim
  | .constant _ => none

open Classical in
/-- **The blocks Rust keeps for a read**: those whose weight is not zero, in block order.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:53` (in `link_claims`) -/
def keptBlocks {cycles columns : ℕ} (blocks : List (Fin cycles → Fin columns → F128)) :
    List (Fin cycles → Fin columns → F128) :=
  blocks.filter fun weight => weight ≠ 0

/-- **Rust's check on one sent output** with read `read` and sent value `value`.

A flag opens the claim that its cell is `value`. A pointer output keeps the blocks whose weight
is not zero. If some block is kept, it opens the claim that their reads sum to `value` plus the
constant. If none is kept, the verifier checks that `value` plus the constant is zero.

Rust tests the block's column weights. A zero column weight gives a zero cell weight. The test
only decides whether a claim is opened: both branches check the same equation
(`outputCheck_holds_iff`).

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:37` (flag),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:46` (pointer output),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:57` (no block) -/
def outputCheck {cycles columns : ℕ} (read : EarlyOutputRead cycles columns) (value : F128) :
    EarlyOutputCheck cycles columns :=
  match read with
  | .flag weight => .opened ⟨weight, value⟩
  | .pointer blocks constant =>
    match keptBlocks blocks with
    | [] => .constant (value + constant)
    | _ :: _ => .opened ⟨(keptBlocks blocks).sum, value + constant⟩

/-- **Rust's checks on the sent early outputs**, in wire order.

`reads o` is the read of output `o`. `sent` is the vector the prover sends. A missing entry
reads zero here. Rust rejects a vector of the wrong length (`ConstantChecksPass` requires it).

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:35` (in `link_claims`) -/
def earlyLinkChecks {cycles columns wire : ℕ} (reads : Fin wire → EarlyOutputRead cycles columns)
    (sent : List F128) : List (EarlyOutputCheck cycles columns) :=
  List.ofFn fun o => outputCheck (reads o) (sent.getD o.val 0)

/-- **The tensor claims Rust sends to the opening**: those of the opened checks, in wire order.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:79` (in `link_claims`) -/
def earlyLinkClaims {cycles columns wire : ℕ} (reads : Fin wire → EarlyOutputRead cycles columns)
    (sent : List F128) : List (EarlyTensorClaim cycles columns) :=
  (earlyLinkChecks reads sent).filterMap EarlyOutputCheck.claim?

/-- **The checks Rust makes at once pass.** The sent vector has one entry per early output.
Every output that opens nothing has value plus constant zero.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:30` (length),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:59` (zero) -/
def ConstantChecksPass {cycles columns wire : ℕ} (reads : Fin wire → EarlyOutputRead cycles columns)
    (sent : List F128) : Prop :=
  sent.length = wire ∧ ∀ target, EarlyOutputCheck.constant target ∈ earlyLinkChecks reads sent →
    target = 0

/-- **The opening's soundness, as a premise**: every early tensor claim is true of the committed
cells.

Which check this stands for. The claims join the tensor claims of the cycle reduction. That
stage proves each about the committed table: the family clause of `Cycles.InputClaimsHold`,
with `cells` as `view.cells data`. `PortClaimsHold` states the same clause for the port claims.

`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs:18` (`tensor_claims`) -/
def EarlyClaimsHold {cycles columns : ℕ} (cells : Fin cycles → Fin columns → F128)
    (claims : List (EarlyTensorClaim cycles columns)) : Prop :=
  ∀ claim ∈ claims, claim.Holds cells

/-- **The model's record columns are the reads of the committed cells**, at `point`.

`P.column data o` is the honest record column of output `o`. This premise says its value at the
endpoint is what the verifier's read computes from the cells. It fixes which committed data the
model's columns name: the flag cells and the cycle blocks.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:275` (`link_reads`) -/
def EarlyPartition.ColumnsAreReads {cycles columns : ℕ} (P : EarlyPartition O) (data : O.Data)
    (point : Fin P.recordBits → F128) (reads : Fin P.wire → EarlyOutputRead cycles columns)
    (cells : Fin cycles → Fin columns → F128) : Prop :=
  ∀ o, P.honestOutputs data point o = (reads o).value cells

end BinaryJoltQed.Piop.Reduce.Ports.Ported
