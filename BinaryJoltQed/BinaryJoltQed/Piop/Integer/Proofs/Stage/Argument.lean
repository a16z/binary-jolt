import BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay

/-!
# The checks of the exponent argument, as formulas

After the PIOP over `𝔽_q` the verifier holds the bit query `(q, r, u)`: a claim `u` about the
record bits at the point `r` modulo `q`. The exponent argument (`IntegerStage.bindRecordLeaves`)
reduces it to claims on the bits and the auxiliary partial sums over `F_{2^128}`. This file states
every check that the verifier makes on a transcript of the argument as a formula in the prover's
messages and the verifier's draws, without assuming that any check passes.

On the terminal partials `p`, the column point `κ`, the roots, the slot point `σ`, the rounds,
children `V_h` and selector `s` of each product layer, the leaf values `ℓ`, the combination
coefficients `α` and the split message, the verifier

1. checks that the schedule admits `q` (`"modulus admitted"`), and that the partials sum to the
   claim, `T(r, p) = u` (`"terminal target"`);
2. starts the product layers at the root claim at the point `(κ, σ)`;
3. in each layer, runs one Sum-check round per parent variable (`"sum"`, which always holds since
   the verifier recovers the omitted coefficient from the claim), then checks that the folded claim
   is `∏_h V_h` (`"layer product"`), and moves to the claim `∑_h eq(s, h) V_h` at the child point;
4. checks the leaf claim at the final point `ρ` (`"leaf claim"`), draws `α`, and checks that the
   split values sum to the combined target (`"split sum"`).

## Main definitions

* `argumentTranscript`: the transcript of the argument from the prover's messages, the
  verifier's draws and the split message.
* `layerStateAfter`: the claim at the start of each product layer.

## Main statements

* `eval_bindRecordLeaves`: the verifier's checks of the exponent argument, as formulas.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction PFunctor
open Choreo (VerifierCheck)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {system : IntegerSystem} {levels : ExponentSchedule system.logBits}
  {sources : LogicalSources system.logBits}

/-- **The transcript of the exponent argument**, in transcript order: the terminal partials of
`messages`, the column point of `draws`, the roots, the slot point, the rounds, children and
selector of each product layer, the leaf values, the combination coefficients, and the split
message `sent` before decoding. `exponentTranscript` is the same after the auxiliary commitment
(`exponentTranscript_eq`). `crates/binary-jolt-verifier/src/bitz/exponent/mod.rs:263-292` -/
def argumentTranscript (messages : ArithmeticMessages system levels sources)
    (draws : ExponentDraws levels) (sent : Fin (logicalSplitArity levels sources) → F128) :
    OracleTranscript (logicalArgumentProtocolSpec levels sources) :=
  ⟨messages.partials,
    Generic.Transcript.append (columnPointProtocolSpec levels)
      (fun _ => FreeM.append (assertedRootsProtocolSpec levels) fun _ =>
        FreeM.append (slotPointProtocolSpec levels) fun _ =>
          Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
            (logicalLeafProtocolSpec levels sources))
      (pointTranscript levels.maxColumnLog draws.columns) <|
    Generic.Transcript.append (assertedRootsProtocolSpec levels)
      (fun _ => FreeM.append (slotPointProtocolSpec levels) fun _ =>
        Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
          (logicalLeafProtocolSpec levels sources))
      (fieldValuesTranscript levels.nonterminalCount messages.roots) <|
    Generic.Transcript.append (slotPointProtocolSpec levels)
      (fun _ => Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
        (logicalLeafProtocolSpec levels sources))
      (pointTranscript levels.slotLog draws.slots) <|
    repeatTranscript (layerProtocolSpec levels) levels.layerCount
      (tail := logicalLeafProtocolSpec levels sources)
      (fun layer => layerTranscript levels layer (messages.layers layer) (draws.layers layer))
      ⟨messages.leaves, draws.coefficients,
        Generic.Transcript.append (fieldValuesProtocolSpec (logicalSplitArity levels sources))
          (fun _ => OracleProtocolSpec.done) (fieldValuesTranscript _ sent) ⟨⟩⟩⟩

/-- The transcript of the auxiliary commitment and the exponent argument is the committed tables
followed by `argumentTranscript`, with the split values encoded as the split message. -/
theorem exponentTranscript_eq (messages : ArithmeticMessages system levels sources)
    (draws : ExponentDraws levels) (splits : SplitValues levels sources)
    (tables : levels.AuxiliaryTables) :
    exponentTranscript system levels sources messages draws splits tables =
      ⟨tables, argumentTranscript messages draws (splitVector levels sources splits)⟩ :=
  rfl

/-- **The claim at the start of product layer `k`**: at `k = 0` the root claim `root`; after
layer `k`, the claim at the child point of its round challenges `r` and selector `s`, with value
`∑_h eq(s, h) V_h` over its four children `V_h`.
`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer` -/
def layerStateAfter (root : LayerState levels 0)
    (messages : ArithmeticMessages system levels sources) (draws : ExponentDraws levels) :
    (k : ℕ) → k ≤ levels.layerCount → LayerState levels k
  | 0, _ => root
  | k + 1, hk =>
    ⟨levels.childPoint k (draws.layers ⟨k, hk⟩).rounds (draws.layers ⟨k, hk⟩).selector,
      ∑ child : Fin 4, cubeWeight (draws.layers ⟨k, hk⟩).selector child *
        (messages.layers ⟨k, hk⟩).children child⟩

/-- Product layer `i` makes its round checks and its product check, and moves the claim from the
start of layer `i` to the start of layer `i + 1`. -/
theorem eval_logicalLayer_after {prime : ℕ} (point : Fin system.logBits → ZMod prime)
    (data : (logicalOracles system levels).Data) (root : LayerState levels 0)
    (messages : ArithmeticMessages system levels sources) (draws : ExponentDraws levels)
    (i : Fin levels.layerCount) :
    let state := layerStateAfter root messages draws i i.isLt.le
    (IntegerStage.logicalLayer system levels point i state).eval data
      (layerTranscript levels i (messages.layers i) (draws.layers i)) =
      (List.replicate (levels.parentVars i) (⟨"sum", true⟩ : VerifierCheck) ++
        [⟨"layer product", decide ((List.finRange (levels.parentVars i)).foldl
          (fun value round => nextLayerClaim value (state.point round)
            ((messages.layers i).coefficients round) ((draws.layers i).rounds round))
          state.claim = ∏ child, (messages.layers i).children child)⟩],
        layerStateAfter root messages draws (i + 1) i.isLt, data) :=
  eval_logicalLayer point data _ _ _

/-- **The verifier of the exponent argument, check by check.** On the bit query `query` =
`(q, r, u)`, the logical oracles `data` and the transcript of the prover's messages `messages`,
the verifier's draws `draws` and the split message `sent` (`argumentTranscript`), the verifier
checks, in order,

* `"modulus admitted"`: the schedule admits `q`;
* `"terminal target"`: the terminal partials `p` give the claim, `T(r, p) = u`
  (`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs:296-311`);
* for each product layer `i`, from the root claim at `(κ, σ)` (`mod.rs:313-350`): one `"sum"`
  check per round, which holds by construction, and `"layer product"`: the claim folded through
  the rounds is the product of the four children
  (`crates/binary-jolt-verifier/src/bitz/exponent/gkr.rs::verify_layer`);
* `"leaf claim"`: the leaf values `ℓ` give the claim at the final point `ρ` (`mod.rs:352-375`);
* `"split sum"`: the decoded split values sum to the combined target at the coefficients `α`
  (`crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind`).

It outputs the bound split `(query, ρ, α, split)` and leaves the oracles unchanged. -/
theorem eval_bindRecordLeaves (binding : LeafBinding sources) (query : BitQuery system)
    (data : (logicalOracles system levels).Data)
    (messages : ArithmeticMessages system levels sources) (draws : ExponentDraws levels)
    (sent : Fin (logicalSplitArity levels sources) → F128) :
    (IntegerStage.bindRecordLeaves system levels binding query).eval data
        (argumentTranscript messages draws sent) =
      let root : LayerState levels 0 := ⟨levels.rootPoint draws.columns draws.slots,
        levels.rootClaim draws.columns draws.slots messages.roots messages.partials⟩
      let state := layerStateAfter root messages draws
      let leaf := state levels.layerCount le_rfl
      let target := binding.target levels query.point leaf.point draws.coefficients
        (levels.combinedValue leaf.point draws.coefficients messages.leaves messages.partials)
      let split := valuesOfVector levels sources target sent
      (⟨"modulus admitted", decide (levels.AdmitsModulus query.prime)⟩ ::
        ⟨"terminal target",
          decide (levels.terminalTarget query.point messages.partials = query.value)⟩ ::
        ((List.ofFn fun i : Fin levels.layerCount =>
          List.replicate (levels.parentVars i) (⟨"sum", true⟩ : VerifierCheck) ++
            [⟨"layer product", decide ((List.finRange (levels.parentVars i)).foldl
              (fun value round => nextLayerClaim value ((state i i.isLt.le).point round)
                ((messages.layers i).coefficients round) ((draws.layers i).rounds round))
              (state i i.isLt.le).claim = ∏ child, (messages.layers i).children child)⟩]).flatten ++
        [⟨"leaf claim", decide (levels.leafClaim leaf.point messages.leaves = leaf.claim)⟩,
          ⟨"split sum", decide ((∑ piece, split.1 piece) + (∑ level, split.2 level) = target)⟩]),
        ⟨query, leaf.point, draws.coefficients, split⟩, data) := by
  have terminal : (IntegerStage.logicalTerminalCheck system levels query).eval data
      ⟨messages.partials, ⟨⟩⟩ =
      ([⟨"modulus admitted", decide (levels.AdmitsModulus query.prime)⟩,
        ⟨"terminal target",
          decide (levels.terminalTarget query.point messages.partials = query.value)⟩],
        messages.partials, data) := rfl
  dsimp only [IntegerStage.bindRecordLeaves, argumentTranscript]
  erw [Choreo.eval_bind (IntegerStage.logicalTerminalCheck system levels query) _ data
    ⟨messages.partials, ⟨⟩⟩, terminal]
  dsimp only
  erw [Choreo.eval_bind, eval_pointTranscript]
  dsimp only
  erw [Choreo.eval_bind, eval_fieldValuesTranscript]
  dsimp only
  erw [Choreo.eval_bind, eval_pointTranscript]
  dsimp only
  erw [eval_repeatUp_along data (layerStateAfter ⟨levels.rootPoint draws.columns draws.slots,
      levels.rootClaim draws.columns draws.slots messages.roots messages.partials⟩
      messages draws) _ (fun i => IntegerStage.logicalLayer system levels query.point i) _
    (eval_logicalLayer_after query.point data _ messages draws)]
  dsimp only [Choreo.withInputOracles, IntegerStage.recordSplits, Choreo.eval, Choreo.eval_check]
  erw [Choreo.eval_bind, eval_fieldValuesTranscript]
  simp only [List.cons_append, List.nil_append, Choreo.eval,
    Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
    Choreo.VerifierComp.eval_monadPure]
  rfl

end BinaryJoltQed.Piop.Integer
