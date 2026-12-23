import BinaryJoltQed.Piop.Reduce.Ports.Defs.Ported.Link.Early

/-!
# The products of the early link members, as Rust builds them

`EarlyPartition` takes the product lists of a Keccak partition's five early members from its
fields. This file builds those fields from the partition's shape and draws, as Rust does. It also
models Rust's positional column lists, the degrees Rust registers, and what the sent outputs are.

## What Rust does

*Products.* Rust builds the five members in one function
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:127`, `members`).
`LinkWeights`, `LinkCount` and `LinkTable` take one product per flag and cycle path, or per flag.
`OneHot` takes the products of the mirror certificate
(`crates/binary-jolt-verifier/src/stages/link/pointer.rs:407`, `mirror_terms`).
`GroupFlags` takes one product.

*Wire order.* The early outputs are the two flags, the cycle reads, the mirrored reads of the
certified chunks, then one padding piece per cycle block
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:229`, `link_output_iter`).

*Columns.* Each member keeps a list of distinct columns. A product names its factors by their
positions in that list
(`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:59`, `Builder::column`).
`OneHot` registers all its columns before its products.

*Xbigint classes.* An Xbigint class has no early members. Only the router's Keccak chain draws
them (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs:102`). The record-only members
`LinkWeights`, `LinkCount`, `LinkTable` and `OneHot` of the port batch belong to straddle
families (`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs:14`). An
Xbigint record is not one
(`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs:105`, `straddle_family`). An
Xbigint class has the link members `LinkAddr` and `LinkWeights` only
(`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/links.rs:111`, `link_members`).
`bigintAddressLinks` states them. So this file builds no Xbigint early partition.

## Main definitions

* `KeccakEarlyShape`, `KeccakEarlyDraws`, `KeccakEarlyLink`: the inputs of the early members.
* `KeccakEarlyShape.oneHotTerms`: the products of `OneHot`.
* `keccakEarlyPartition`: the early partition with Rust's product lists.
* `registerTerms`, `positionalValue`: Rust's column lists and positional evaluation.
* `recordCallDegree`, `registeredDegrees`: the round degrees Rust registers.
* `EarlyPartition.SentOutputsAreColumns`: the sent outputs are the record columns at a point.
  `Link/Opening.lean` proves it from the early opening's checks.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Ported

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle}

/-! ### The inputs of a Keccak partition's early members -/

/-- **The shape of a Keccak partition's early members**: what fixes their factor lists.

How to read the fields. `cycleChunks` counts the cycle reads. `certified` lists the certified
chunks of the cycle layout, in layout order. `blocks` counts the cycle pointer's blocks. Each
entry of `paths` is one product of the cycle pointer, as the chunks it reads.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:137` (in `members`) -/
structure KeccakEarlyShape where
  /-- The number of cycle reads. -/
  cycleChunks : ℕ
  /-- The certified chunks of the cycle layout, in layout order. -/
  certified : List (Fin cycleChunks)
  /-- The number of cycle pointer blocks, one padding piece each. -/
  blocks : ℕ
  /-- The products of the cycle pointer, each as the chunks it reads. -/
  paths : List (List (Fin cycleChunks))

namespace KeccakEarlyShape

variable (shape : KeccakEarlyShape)

/-- **The number of early outputs**: two flags, the cycle reads, the mirrored reads and the
padding pieces.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:229` (`link_output_iter`) -/
def wire : ℕ :=
  2 + shape.cycleChunks + shape.certified.length + shape.blocks

/-- **The wire position of flag $Fl_f$**: position `f`. -/
def flagPosition (f : Fin 2) : Fin shape.wire :=
  ⟨f.val, by have := f.isLt; unfold KeccakEarlyShape.wire; omega⟩

/-- **The wire position of cycle read `c`**: right after the two flags. -/
def cyclePosition (c : Fin shape.cycleChunks) : Fin shape.wire :=
  ⟨2 + c.val, by have := c.isLt; unfold KeccakEarlyShape.wire; omega⟩

/-- **The wire position of the `k`-th mirrored read**: after the cycle reads. Mirrored reads
follow the order of `certified`. -/
def mirrorPosition (k : Fin shape.certified.length) : Fin shape.wire :=
  ⟨2 + shape.cycleChunks + k.val, by have := k.isLt; unfold KeccakEarlyShape.wire; omega⟩

/-- **The wire position of padding piece `b`**: after the mirrored reads. -/
def paddingPosition (b : Fin shape.blocks) : Fin shape.wire :=
  ⟨2 + shape.cycleChunks + shape.certified.length + b.val,
    by have := b.isLt; unfold KeccakEarlyShape.wire; omega⟩

/-- **The products of `OneHot`**: the mirror certificate's summand.

In order: $\beta_i \cdot \mathrm{eq} \cdot A_i \cdot \bar A_i$ for each certified chunk $i$, then
the constant $c \cdot \mathrm{eq}$, then $\mathrm{eq} \cdot G_b$ and
$\mathrm{eq} \cdot G_b \cdot Fl_f$ for each padding piece $b$ and flag $f$. Here $A_i$ is the
cycle read, $\bar A_i$ the mirrored read and $G_b$ the padding piece.

`mirror i` is the mirror coefficient $\beta_i$ of chunk `i`. Rust reads zero for a chunk with no
mirror coefficient. `constant` is the certificate's public constant.

`crates/binary-jolt-verifier/src/stages/link/pointer.rs:348` (`mirror_summand`),
`crates/binary-jolt-verifier/src/stages/link/pointer.rs:407` (`mirror_terms`) -/
def oneHotTerms (mirror : Fin shape.cycleChunks → F128) (constant : F128) :
    List (EarlyTerm shape.wire) :=
  let chunks : List (EarlyTerm shape.wire) :=
    (List.finRange shape.certified.length).map fun k =>
      ⟨mirror (shape.certified[k]),
        [.equality, .output (shape.cyclePosition (shape.certified[k])),
          .output (shape.mirrorPosition k)]⟩
  let padding : List (EarlyTerm shape.wire) :=
    (List.finRange shape.blocks).flatMap fun b =>
      ⟨1, [.equality, .output (shape.paddingPosition b)]⟩ ::
        [0, 1].map fun f : Fin 2 =>
          ⟨1, [.equality, .output (shape.paddingPosition b), .output (shape.flagPosition f)]⟩
  chunks ++ ((⟨constant, [.equality]⟩ : EarlyTerm shape.wire) :: padding)

/-- **The columns `OneHot` registers before its products**, in Rust's order: the equality
column, the certified cycle reads, the mirrored reads, the padding pieces and the two flags.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:179` (in `members`) -/
def oneHotColumnOrder : List (EarlyColumn shape.wire) :=
  let cycles : List (EarlyColumn shape.wire) :=
    shape.certified.map fun i => .output (shape.cyclePosition i)
  let mirrors : List (EarlyColumn shape.wire) :=
    (List.finRange shape.certified.length).map fun k => .output (shape.mirrorPosition k)
  let padding : List (EarlyColumn shape.wire) :=
    (List.finRange shape.blocks).map fun b => .output (shape.paddingPosition b)
  let flags : List (EarlyColumn shape.wire) :=
    [0, 1].map fun f : Fin 2 => .output (shape.flagPosition f)
  EarlyColumn.equality :: (cycles ++ (mirrors ++ (padding ++ flags)))

end KeccakEarlyShape

/-- **The draws of a Keccak partition's early members.**

How to read the fields. `rho` and `prefixCoefficient` are the flag coefficients and the
`GroupFlags` prefix. `mirror` and `mirrorConstant` are the mirror certificate's coefficients and
public constant at the cycle point.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:40` (`KeccakPortLinkDraw`) -/
structure KeccakEarlyDraws (shape : KeccakEarlyShape) where
  /-- The flag coefficients $\rho_0, \rho_1$. -/
  rho : Fin 2 → F128
  /-- The prefix coefficient of `GroupFlags`. -/
  prefixCoefficient : F128
  /-- The mirror coefficient $\beta_i$ of each cycle chunk, zero when it has none. -/
  mirror : Fin shape.cycleChunks → F128
  /-- The mirror certificate's public constant. -/
  mirrorConstant : F128

/-- **The router's flag link and the early inputs of a Keccak partition**, over `wire` outputs.

The fields are those of `EarlyPartition` that the shape and draws do not fix.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:368` (`early_members`) -/
structure KeccakEarlyLink (O : OracleBundle) (wire : ℕ) where
  /-- The number of record bits of the partition. -/
  recordBits : ℕ
  /-- The record point $r_{\rm link}$ of the router's flag link. -/
  linkPoint : Fin recordBits → F128
  /-- The flag link's lane value. -/
  lane : F128
  /-- The honest record column of each early output. -/
  column : O.Data → Fin wire → Vertex recordBits → F128
  /-- The two weight values that `LinkWeights` combines with $\rho_0, \rho_1$. -/
  weightInputs : Fin 2 → F128
  /-- The count that `LinkCount` claims. -/
  count : F128
  /-- The router's link value $z_{\rm link}$. -/
  linkValue : F128
  /-- The bound address that the prover sends after the draws. -/
  address : F128

/-- **A Keccak partition's early members with Rust's product lists.**

The flags sit at wire positions 0 and 1. Each cycle path reads its chunks' wire positions.
`OneHot` takes the mirror certificate's products. The other three lists of `EarlyPartition`
follow from these fields.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:153` (`LinkWeights`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:164` (`LinkCount`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:172` (`LinkTable`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:178` (`OneHot`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:204` (`GroupFlags`) -/
def keccakEarlyPartition (shape : KeccakEarlyShape) (draws : KeccakEarlyDraws shape)
    (link : KeccakEarlyLink O shape.wire) : EarlyPartition O where
  recordBits := link.recordBits
  wire := shape.wire
  flag := shape.flagPosition
  paths := shape.paths.map (List.map shape.cyclePosition)
  oneHotTerms := shape.oneHotTerms draws.mirror draws.mirrorConstant
  linkPoint := link.linkPoint
  rho := draws.rho
  prefixCoefficient := draws.prefixCoefficient
  lane := link.lane
  column := link.column
  weightInputs := link.weightInputs
  count := link.count
  linkValue := link.linkValue
  address := link.address

/-! ### Rust's positional column lists -/

deriving instance DecidableEq for EarlyColumn

/-- **A product with positional factors**: a coefficient and the positions of its factor columns
in the member's column list.

`crates/binary-jolt-verifier/src/stages/link/record.rs:67` (`ProductTerm`) -/
structure PositionalTerm where
  /-- The product's coefficient. -/
  coefficient : F128
  /-- The positions of the product's factor columns. -/
  factors : List ℕ

/-- **Registering one column**: its position if the list has it, else append it.

The result is the new column list and the column's position.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:59` (`Builder::column`) -/
def registerColumn {wire : ℕ} (columns : List (EarlyColumn wire)) (column : EarlyColumn wire) :
    List (EarlyColumn wire) × ℕ :=
  if column ∈ columns then (columns, columns.idxOf column)
  else (columns ++ [column], columns.length)

/-- **Registering a product's factors**, in order. The result is the final column list and the
factors' positions. -/
def registerFactors {wire : ℕ} :
    List (EarlyColumn wire) → List (EarlyColumn wire) → List (EarlyColumn wire) × List ℕ
  | columns, [] => (columns, [])
  | columns, column :: rest =>
    let first := registerColumn columns column
    let later := registerFactors first.1 rest
    (later.1, first.2 :: later.2)

/-- **Registering a member's products**, in order, from the column list `columns`. The result is
the member's column list and its positional products.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:67` (`Builder::term`) -/
def registerTerms {wire : ℕ} :
    List (EarlyColumn wire) → List (EarlyTerm wire) →
      List (EarlyColumn wire) × List PositionalTerm
  | columns, [] => (columns, [])
  | columns, term :: rest =>
    let first := registerFactors columns term.factors
    let later := registerTerms first.1 rest
    (later.1, ⟨term.coefficient, first.2⟩ :: later.2)

/-- **A member's value through positions**: the sum of its products, each factor read from
`values` at its position.

A position outside `values` reads zero here. Rust rejects such a product when it builds the
member, and the registered positions always lie inside.

`crates/binary-jolt-verifier/src/stages/link/record.rs:598` (`evaluate_products`) -/
def positionalValue (values : List F128) (terms : List PositionalTerm) : F128 :=
  (terms.map fun t => t.coefficient * (t.factors.map fun i => values[i]?.getD 0).prod).sum

/-- **The five early members' column orders and products**, in host order. Only `OneHot`
registers columns before its products: `oneHotColumns`.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/members.rs:127` (`members`) -/
def memberBuilds (P : EarlyPartition O) (oneHotColumns : List (EarlyColumn P.wire)) :
    List (List (EarlyColumn P.wire) × List (EarlyTerm P.wire)) :=
  [([], P.weightsTerms), ([], P.countTerms), ([], P.tableTerms), (oneHotColumns, P.oneHotTerms),
    ([], P.groupFlagsTerms)]

/-- **The columns `OneHot` registers before its products**: `oneHotColumnOrder`, deduplicated. -/
def KeccakEarlyShape.oneHotColumns (shape : KeccakEarlyShape) : List (EarlyColumn shape.wire) :=
  (registerFactors [] shape.oneHotColumnOrder).1

/-! ### The degrees Rust registers -/

/-- **The call degree Rust computes for a member**: the largest factor count of a product, and at
least one.

Every early column is a call column and no member has slot bits. So Rust counts every factor.

`crates/binary-jolt-verifier/src/stages/link/record.rs:444` (`RecordCheck::degrees`) -/
def recordCallDegree (terms : List PositionalTerm) : ℕ :=
  (terms.map fun t => t.factors.length).foldl max 1

/-- **The round degrees Rust registers for the five early members**: each member's call degree
on every record round.

Rust computes them from the members built with zero draws. Only the shape fixes the factors.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:192` (`link_degrees`),
`crates/binary-jolt-verifier/src/hosting.rs:300` (`place_keccak_members`) -/
def registeredDegrees (P : EarlyPartition O) (oneHotColumns : List (EarlyColumn P.wire)) :
    List (List ℕ) :=
  (memberBuilds P oneHotColumns).map fun build =>
    List.replicate P.recordBits (recordCallDegree (registerTerms build.1 build.2).2)

/-! ### What the sent outputs are -/

/-- **The sent early outputs are the record columns at `point`.** Here `sent` is the vector the
prover sends for the partition, and `point` is the members' common record endpoint.

The model assumes this: `GroupFlags` sends `honestOutputs`.

What proves it. Rust binds the sent vector by tensor claims at the common endpoint
(`finish_link`, `link_claims`). `Link/Opening.lean` models those claims. A flag is claimed as one
cell of the flag segment. A cycle, mirrored or padding output, plus its read's public constant,
is claimed as a weighted sum of cycle block cells. An output whose read has no nonzero local
weight opens nothing; Rust checks that it equals minus the constant.
`EarlyPartition.sentOutputsAreColumns_of_checks` proves this statement from three premises: the
checks Rust makes at once, the opening's soundness (`EarlyClaimsHold`), and
`EarlyPartition.ColumnsAreReads`. The cycle reduction's input claims give the second
(`earlyClaimsHold_of_inputClaimsHold`). `Link/BlockReads.lean` builds the reads from Rust's block
weights. `ColumnsAreReads` stays a premise: nothing yet derives `column` from the reads.

`crates/binary-jolt-verifier/src/stages/link/keccak_port/link.rs:391` (`finish_link`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:14` (`link_claims`),
`crates/binary-jolt-verifier/src/stages/link/keccak_port/link/claims.rs:57` (in `link_claims`) -/
def EarlyPartition.SentOutputsAreColumns (P : EarlyPartition O) (data : O.Data)
    (point : Fin P.recordBits → F128) (sent : List F128) : Prop :=
  sent = List.ofFn (P.honestOutputs data point)

end BinaryJoltQed.Piop.Reduce.Ports.Ported
