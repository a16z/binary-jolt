import BinaryJoltQed.Piop.Chains.Defs.Tick

/-!
# End-aligned chains of layer sum-checks

A proof with both an arithmetic front and Keccak runs two streams of layer sum-checks side by
side (`LayerStream`). The streams are *end-aligned*: their last layers meet in the same tick.
The longer stream first runs its extra layers alone. Every later tick is *shared*: it batches one
layer of each stream into a single Sum-check (`tick`).

`chains` takes two optional streams, as Rust does. Without the second stream it is the first
stream alone, and the reverse.

## Main definitions

* `chains`, `chainsSpec`, `chainsError`: the end-aligned chain of two optional streams.
* `chainsInput`, `chainsOutput`: its input and output languages.

## Main statements

None here; see `BinaryJoltQed.Piop.Chains.Proofs`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Chains

open scoped ENNReal Interactive.Choreo.ProtocolNotation
open Interactive Interaction PFunctor CoreDefinitions Verifier.Transcript MvPolynomial
open BinaryJoltQed.Piop.Hosted

variable {O : OracleBundle} {X Y : Type}

/-! ### End alignment -/

/-- The messages and challenges of two end-aligned lists of layers, both in reverse protocol
order. While both lists have layers, their heads form the last shared tick. Once one list is
empty, the rest of the other list runs alone first. -/
def alignedSpecRev : List (Layer O X) → List (Layer O Y) → OracleProtocolSpec
  | [], [] => aloneSpecRev ([] : List (Layer O X))
  | u :: us, [] => aloneSpecRev (u :: us)
  | [], v :: vs => aloneSpecRev (v :: vs)
  | u :: us, v :: vs => FreeM.append (alignedSpecRev us vs) fun _ => tickSpec u v

/-- The challenges of two end-aligned lists of layers are uniform. -/
instance alignedSpecRev.uniform : (us : List (Layer O X)) → (vs : List (Layer O Y)) →
    Choreo.HasUniformChallenges (alignedSpecRev us vs)
  | [], [] => aloneSpecRev.uniform ([] : List (Layer O X))
  | u :: us, [] => aloneSpecRev.uniform (u :: us)
  | [], v :: vs => aloneSpecRev.uniform (v :: vs)
  | u :: us, v :: vs =>
    have := alignedSpecRev.uniform us vs
    Choreo.HasUniformChallenges.append (alignedSpecRev us vs) fun _ => tickSpec u v

/-- **Two end-aligned lists of layers**, both in reverse protocol order. Their heads are the last
layers, and they meet in the last shared tick. Removing both heads leaves the earlier ticks.
When one list runs out, the other list's remaining layers run alone, before every shared tick.
`crates/binary-jolt-verifier/src/chains.rs:64` (`Chains::ticks`),
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:287` (`verify_chains`) -/
def alignedRev : (us : List (Layer O X)) → (vs : List (Layer O Y)) →
    Step O (X × Y) (X × Y) (alignedSpecRev us vs)
  | [], [] => frameFirst (aloneRev ([] : List (Layer O X)))
  | u :: us, [] => frameFirst (aloneRev (u :: us))
  | [], v :: vs => frameSecond (aloneRev (v :: vs))
  | u :: us, v :: vs => fun x => (alignedRev us vs x).bind (tick u v)

/-- The round-by-round error of `alignedRev`: each challenge is charged the error of its layer
run alone or of its shared tick. -/
def alignedErrorRev : (us : List (Layer O X)) → (vs : List (Layer O Y)) →
    ChallengeNode oracleRoles (alignedSpecRev us vs) → ℝ≥0∞
  | [], [] => aloneErrorRev ([] : List (Layer O X))
  | u :: us, [] => aloneErrorRev (u :: us)
  | [], v :: vs => aloneErrorRev (v :: vs)
  | u :: us, v :: vs => combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (alignedSpecRev us vs)
      (fun _ => tickSpec u v) (alignedErrorRev us vs) fun _ => tickError u v

/-! ### The chain of two optional streams -/

/-- **The messages and challenges of the chain** of two optional streams. -/
def chainsSpec : Option (LayerStream O X) → Option (LayerStream O Y) → OracleProtocolSpec
  | some a, some b => alignedSpecRev a.layers.reverse b.layers.reverse
  | some a, none => aloneSpecRev a.layers.reverse
  | none, some b => aloneSpecRev b.layers.reverse
  | none, none => OracleProtocolSpec.done

/-- The challenges of the chain are uniform. -/
instance chainsSpec.uniform : (first : Option (LayerStream O X)) →
    (second : Option (LayerStream O Y)) → Choreo.HasUniformChallenges (chainsSpec first second)
  | some a, some b => alignedSpecRev.uniform a.layers.reverse b.layers.reverse
  | some a, none => aloneSpecRev.uniform a.layers.reverse
  | none, some b => aloneSpecRev.uniform b.layers.reverse
  | none, none => Choreo.HasUniformChallenges.done

/-- **The end-aligned chain of two optional streams.** The statement is a pair: the first
stream's statement and the second stream's statement.
* With both streams, the longer stream first runs its extra layers alone. Then each shared tick
  batches one layer of each stream (`tick`), until both streams end together.
* With one stream, it runs alone, and the absent stream's statement passes through unchanged.
* With neither stream, nothing happens.

`crates/binary-jolt-verifier/src/chains.rs:64` (`Chains::ticks`),
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs:287` (`verify_chains`),
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:103` -/
def chains : (first : Option (LayerStream O X)) → (second : Option (LayerStream O Y)) →
    Step O (X × Y) (X × Y) (chainsSpec first second)
  | some a, some b => alignedRev a.layers.reverse b.layers.reverse
  | some a, none => frameFirst a.alone
  | none, some b => frameSecond b.alone
  | none, none => fun x => Choreo.done x (OracleMap.id O)

/-- **The round-by-round error of the chain**: each challenge is charged the error of the layer
or shared tick it belongs to (`aloneErrorRev`, `tickError`). -/
def chainsError : (first : Option (LayerStream O X)) → (second : Option (LayerStream O Y)) →
    ChallengeNode oracleRoles (chainsSpec first second) → ℝ≥0∞
  | some a, some b => alignedErrorRev a.layers.reverse b.layers.reverse
  | some a, none => aloneErrorRev a.layers.reverse
  | none, some b => aloneErrorRev b.layers.reverse
  | none, none => fun _ => 0

/-- The language before the first layer of an optional stream; everything when it is absent. -/
def startLanguage : Option (LayerStream O X) → Set (X × O.Data)
  | some a => a.language 0
  | none => Set.univ

/-- The language after the last layer of an optional stream; everything when it is absent. -/
def endLanguage : Option (LayerStream O X) → Set (X × O.Data)
  | some a => a.language a.layers.length
  | none => Set.univ

/-- **The input language of the chain**: both streams' claims before their first layers. -/
def chainsInput (first : Option (LayerStream O X)) (second : Option (LayerStream O Y)) :
    Set ((X × Y) × O.Data) :=
  pairLanguage (startLanguage first) (startLanguage second)

/-- **The output language of the chain**: both streams' claims after their last layers. -/
def chainsOutput (first : Option (LayerStream O X)) (second : Option (LayerStream O Y)) :
    Set ((X × Y) × O.Data) :=
  pairLanguage (endLanguage first) (endLanguage second)

end BinaryJoltQed.Piop.Chains
