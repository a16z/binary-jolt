import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.DrawCounts
import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.FrontRows
import BinaryJoltQed.Piop.Integer.Exponent.Defs.ProtocolSpec

/-!
# Exact pricing of the BitZ front under Xbigint

The front under Xbigint is the prime phase, the integer argument over $\mathbb{F}_q$, the
auxiliary commitment and the exponent forest (`FullShape.frontEvents_eq`). The library's spec of
the whole front, `fullBitzFrontProtocolSpec`, runs the same four parts in the same order. This
file prices each part exactly by its ledger rows, then the whole front when the forest runs
alone.

Each part is priced by counting (`DrawCount`): the spec's part takes as many priced draws on
every path as the ledger's phase has nodes. The counts on the ledger side are in
`Addon/FrontRows.lean`.

The spec reads its dimensions from its own inputs: the prime source, the integer system and the
exponent schedule. `FrontAgrees` says that these give the ledger's counts.

With the Keccak GKR in shared ticks, the forest's rows hold the Keccak rows too. The spec of the
front has no Keccak move, so this file does not price that case.

## Main definitions

* `sourceDraws`: the priced draws of a prime source.
* `FrontAgrees`: the spec's inputs give the ledger's dimensions.

## Main results

* `prime_exactlyPricedBy`, `integerArgument_exactlyPricedBy`, `auxiliaryCommit_exactlyPricedBy`,
  `forest_exactlyPricedBy`: each phase is exactly priced by its rows.
* `frontEvents_exactlyPricedBy`: the whole front, with the forest alone, is exactly priced by its
  rows.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Full

open Interactive Interaction PFunctor BF128Ghash
open Integer (PrimeSource IntegerSystem ExponentSchedule LeafSources)
open Ledger.Epoch1 (FrontShape)
open Ledger.Full (FullShape ArithmeticFront lift)

/-! ### The spec's counts -/

/-- A run of parts that each count one draw counts one per part. -/
theorem sum_range_one (n : ℕ) : ((List.range n).map fun _ => 1).sum = n := by
  simp

/-- A word of `n + 1` bits takes more than one value. -/
theorem nontrivial_fin_two_pow (n : ℕ) : Nontrivial (Fin (2 ^ (n + 1))) :=
  Fin.nontrivial_iff_two_le.2 (by
    rw [Nat.pow_succ]
    have := Nat.one_le_two_pow (n := n)
    omega)

/-- The raw draws of the sampler take more than one value. -/
instance : Nontrivial (Fin (2 ^ 128)) := nontrivial_fin_two_pow 127

-- The type checker compares `2 ^ 320` with `2 ^ (319 + 1)`; the default threshold of 256 only
-- warns there, as in `Piop/Integer/Proofs/Front/Batch.lean`.
set_option exponentiation.threshold 320 in
/-- A wide draw takes more than one value. -/
instance : Nontrivial (Fin (2 ^ 320)) := nontrivial_fin_two_pow 319

/-- The number of priced draws of a prime source: one for a sampled prime, none for a fixed
one. -/
def sourceDraws : PrimeSource → ℕ
  | .fixed .. => 0
  | .sampled .. => 1

/-- **The choice of the prime counts one draw when sampled.** The spec draws all the sampler's
raw values as one challenge. -/
theorem drawCount_prime (source : PrimeSource) :
    DrawCount (Integer.primeProtocolSpec source) (sourceDraws source) := by
  cases source with
  | fixed => exact DrawCount.done
  | sampled =>
    exact (DrawCount.vector (Fin (2 ^ 128)) Integer.rawDrawCap DrawCount.done).congr
      (by simp [Integer.rawDrawCap, sourceDraws])

/-- A joint draw counts one draw, or none when it is empty. -/
theorem drawCount_joint (count : ℕ) :
    DrawCount (Integer.jointDrawProtocolSpecOf count) (if count = 0 then 0 else 1) := by
  cases count with
  | zero => exact DrawCount.done
  | succ count => exact (DrawCount.vector Integer.WideDraw (count + 1) DrawCount.done).congr rfl

/-- A round of either Sum-check modulo $q$ counts one draw. -/
theorem drawCount_round :
    DrawCount (OracleProtocolSpec.message Integer.Word fun _ =>
      OracleProtocolSpec.message Integer.Word fun _ =>
        OracleProtocolSpec.challenge Integer.WideDraw OracleProtocolSpec.done) 1 :=
  DrawCount.message fun _ => DrawCount.message fun _ =>
    (DrawCount.single Integer.WideDraw DrawCount.done).congr rfl

/-- **The part after the record Sum-check counts one draw plus one per inner round.** The draw
is the $3E$ coefficients $\lambda$, nonempty since $E \ge 1$. -/
theorem drawCount_query (system : IntegerSystem) :
    DrawCount (Integer.queryProtocolSpec system) (1 + system.logBits) := by
  have weights := DrawCount.vector Integer.WideDraw (3 * system.equationCount) DrawCount.done
  have inner := DrawCount.repeat (fun _ => Integer.innerRoundProtocolSpec) (fun _ => 1)
    (fun _ => drawCount_round) system.logBits (DrawCount.messageDone Integer.Word)
  have pos := system.equationCount_pos
  exact ((DrawCount.messageDone _).append fun _ =>
    weights.append fun _ => inner).congr (by rw [sum_range_one]; split_ifs <;> omega)

/-- **The front modulo $q$ counts its priced draws.** One for a nonempty joint draw, one per
outer round, one for $\lambda$ and one per inner round. -/
theorem drawCount_modularFront (system : IntegerSystem) :
    DrawCount (Integer.modularFrontProtocolSpec system)
      ((if system.jointDrawCount = 0 then 0 else 1) +
        (system.logRecords + (1 + system.logBits))) := by
  have outer := DrawCount.repeat (fun _ => Integer.outerRoundProtocolSpec) (fun _ => 1)
    (fun _ => drawCount_round) system.logRecords (drawCount_query system)
  rw [sum_range_one] at outer
  exact (drawCount_joint system.jointDrawCount).append fun _ => outer

/-- The auxiliary commitment counts no draw: it is an oracle message, or nothing. -/
theorem drawCount_payload {bits : ℕ} (schedule : ExponentSchedule bits) (present : Bool) :
    DrawCount (Integer.payloadProtocolSpec schedule present) 0 := by
  cases present with
  | false => exact DrawCount.done
  | true => exact DrawCount.oracle DrawCount.done

/-- A point counts one draw, or none in dimension zero. -/
theorem drawCount_point (dimension : ℕ) :
    DrawCount (Integer.pointProtocolSpec dimension) (if dimension = 0 then 0 else 1) := by
  cases dimension with
  | zero => exact DrawCount.done
  | succ dimension =>
    exact (DrawCount.vector ConcreteBF128Ghash (dimension + 1) DrawCount.done).congr rfl

/-- A vector message counts no draw. -/
theorem drawCount_fieldValues (count : ℕ) :
    DrawCount (Integer.fieldValuesProtocolSpec count) 0 := by
  cases count with
  | zero => exact DrawCount.done
  | succ count => exact DrawCount.message fun _ => DrawCount.done

/-- **One layer counts one draw per round and one for its selector.** -/
theorem drawCount_layer {bits : ℕ} (schedule : ExponentSchedule bits) (layer : ℕ) :
    DrawCount (Integer.layerProtocolSpec schedule layer) (schedule.parentVars layer + 1) := by
  have rounds := DrawCount.repeatDown (fun _ => Integer.layerCodec.roundProtocolSpec)
    (fun _ => 1) (fun _ => DrawCount.message fun _ =>
      (DrawCount.single ConcreteBF128Ghash DrawCount.done).congr rfl)
    (schedule.parentVars layer) DrawCount.done
  have selector := DrawCount.vector ConcreteBF128Ghash 2 DrawCount.done
  exact (rounds.append fun _ => (DrawCount.messageDone _).append fun _ =>
    selector).congr (by simp)

/-- **The moves after the layers count one draw**: the combination of the claim tables. -/
theorem drawCount_leaf {bits : ℕ} (schedule : ExponentSchedule bits) (sources : LeafSources) :
    DrawCount (Integer.leafProtocolSpec schedule sources) 1 := by
  have combination := DrawCount.vector ConcreteBF128Ghash schedule.equationCount DrawCount.done
  have splits := (drawCount_fieldValues (Integer.splitArity schedule sources)).append
    fun _ => DrawCount.done
  exact ((DrawCount.messageDone _).append fun _ =>
    combination.append fun _ => splits).congr (by simp [ExponentSchedule.equationCount])

/-- **The exponent argument counts `forestDraws`.** The column point, the slot point, each
layer's rounds and selector, and the combination. -/
theorem drawCount_exponentArgument {bits : ℕ} (schedule : ExponentSchedule bits)
    (sources : LeafSources) :
    DrawCount (Integer.exponentArgumentProtocolSpec schedule sources) (forestDraws schedule) := by
  have layers := DrawCount.repeat (Integer.layerProtocolSpec schedule)
    (fun layer => schedule.parentVars layer + 1) (drawCount_layer schedule) schedule.layerCount
    (drawCount_leaf schedule sources)
  exact ((DrawCount.messageDone _).append fun _ =>
    (drawCount_point _).append fun _ => (drawCount_fieldValues _).append fun _ =>
      (drawCount_point _).append fun _ => layers).congr (by simp [forestDraws, layerDraws])

/-! ### Each phase -/

/-- **The prime phase is exactly priced by its rows.** A sampled prime takes one node and one
challenge, a fixed prime neither.

`agrees` says that the plan and the spec's prime source agree on whether the prime is sampled.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:158` (`verify_stream`) -/
theorem prime_exactlyPricedBy (arithmetic : ArithmeticFront) (source : PrimeSource)
    (agrees : primeDraws arithmetic.front.plan.prime = sourceDraws source) :
    ExactlyPricedBy (lift arithmetic.primeEvents) (Integer.primeProtocolSpec source) :=
  drawCount_prime source _ (by rw [length_ledgerNodes_primeEvents, agrees])

/-- **The integer argument is exactly priced by its rows.** The joint draw, the outer rounds,
the coefficients $\lambda$ and the inner rounds each take their node.

The premises say that the spec's system has the ledger's dimensions: $m$ record slots in log,
$n$ bits in log and $E$ equation slots.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs:197` (`run`) -/
theorem integerArgument_exactlyPricedBy (arithmetic : ArithmeticFront) (system : IntegerSystem)
    (logRecords : system.logRecords = arithmetic.front.plan.logSlots)
    (logBits : system.logBits = arithmetic.front.plan.logBits)
    (equations : system.equationCount = arithmetic.equations) :
    ExactlyPricedBy (lift arithmetic.arithmeticEvents) (Integer.modularFrontProtocolSpec system) :=
  drawCount_modularFront system _ (by
    rw [length_ledgerNodes_arithmeticEvents, IntegerSystem.jointDrawCount, logRecords, logBits,
      equations]
    omega)

/-- **The auxiliary commitment is exactly priced by its rows.** Neither has a priced draw: the
spec sends an oracle, and the ledger prices the sample draw with the opening.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs:199` (`commit_stream`) -/
theorem auxiliaryCommit_exactlyPricedBy (front : FrontShape) {bits : ℕ}
    (schedule : ExponentSchedule bits) (present : Bool) :
    ExactlyPricedBy (lift front.auxiliaryCommitEvents)
      (Integer.payloadProtocolSpec schedule present) :=
  drawCount_payload schedule present _ (length_ledgerNodes_auxiliaryCommitEvents front)

/-- **The lone exponent forest is exactly priced by its rows.** Each point, round, selector and
the combination take their node.

`forest` says that the plan has a forest and that it has the spec's counts.
`crates/binary-jolt-verifier/src/bitz/front.rs:430` (`verify_exponent`) -/
theorem forest_exactlyPricedBy (front : FrontShape) {bits : ℕ} (schedule : ExponentSchedule bits)
    (sources : LeafSources)
    (forest : front.plan.toExponentSchedule.map forestDraws = some (forestDraws schedule)) :
    ExactlyPricedBy (lift front.exponentEvents)
      (Integer.exponentArgumentProtocolSpec schedule sources) :=
  drawCount_exponentArgument schedule sources _ (by
    rw [length_ledgerNodes_exponentEvents, forest, Option.getD_some])

/-! ### The whole front -/

/-- **The spec's inputs give the ledger's dimensions.** The prime source is sampled when the
plan's prime is. The integer system has the plan's $m$ and $n$ and the version's $E$. The
exponent schedule has the counts of the plan's forest. -/
structure FrontAgrees (arithmetic : ArithmeticFront) (source : PrimeSource)
    (system : IntegerSystem) {bits : ℕ} (schedule : ExponentSchedule bits) : Prop where
  /-- Both sample the prime, or neither does. -/
  prime : primeDraws arithmetic.front.plan.prime = sourceDraws source
  /-- The record slots, in log. -/
  logRecords : system.logRecords = arithmetic.front.plan.logSlots
  /-- The bits, in log. -/
  logBits : system.logBits = arithmetic.front.plan.logBits
  /-- The equation slots of the Xbigint version. -/
  equations : system.equationCount = arithmetic.equations
  /-- The plan has a forest with the schedule's counts. -/
  forest : arithmetic.front.plan.toExponentSchedule.map forestDraws = some (forestDraws schedule)

/-- **The front under Xbigint, with the forest alone, is exactly priced by its rows.** The four
phases are priced in order, and the spec runs the same four parts in that order.

* `xbigint` and `occupied` say that the front exists.
* `lone` says that the forest runs alone: no Keccak GKR, or no forest layer. With shared ticks the
  rows hold Keccak rows that the spec does not have.
* `agrees` says that the spec's inputs give the ledger's dimensions.

`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs:109` (`read_body`),
`crates/binary-jolt-verifier/src/bitz/front.rs:372` (`verify_arithmetic_stream`) -/
theorem frontEvents_exactlyPricedBy (full : FullShape) (arithmetic : ArithmeticFront)
    (xbigint : full.xbigint = true) (occupied : full.arithmetic = some arithmetic)
    (lone : full.keccak = none ∨ Ledger.Full.forestLayers arithmetic.front = 0)
    (source : PrimeSource) (system : IntegerSystem) (schedule : ExponentSchedule system.logBits)
    (sources : LeafSources) (agrees : FrontAgrees arithmetic source system schedule) :
    ExactlyPricedBy full.frontEvents
      (Integer.fullBitzFrontProtocolSpec source system schedule sources) := by
  have forestRows :
      FullShape.frontForestRows full arithmetic.front = lift arithmetic.front.exponentEvents := by
    unfold FullShape.frontForestRows
    rcases lone with none | flat
    · rw [none]
    · split
      · simp [flat]
      · rfl
  rw [FullShape.frontEvents_eq full arithmetic xbigint occupied, forestRows,
    List.append_assoc (lift arithmetic.primeEvents ++ lift arithmetic.arithmeticEvents)]
  exact ((prime_exactlyPricedBy arithmetic source agrees.prime).append fun _ =>
    integerArgument_exactlyPricedBy arithmetic system agrees.logRecords agrees.logBits
      agrees.equations).append fun _ =>
    (auxiliaryCommit_exactlyPricedBy arithmetic.front schedule schedule.hasAuxiliary).append
      fun _ => forest_exactlyPricedBy arithmetic.front schedule sources agrees.forest

end BinaryJoltQed.Piop.Composition.Full
