import BinaryJoltQed.Piop.Integer.Proofs.Bigint.KeepsData
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# A script on a projection of the host's bundle that hands the host's bundle on

The BitZ front's tail reads only the configured bits of the host's committed oracles, commits the
auxiliary payload and runs the exponent forest
(`crates/binary-jolt-verifier/src/bitz/front.rs:389` to `:404`). The library states that argument
on the leaf sources' own bundle, and it ends with the auxiliary payload added. On the host, the
verifier queries the configured bits through the host's commitments, keeps the auxiliary payload
as a commitment the later openings read, and the next stage starts from the host's commitments.

`onHost proj s` is that run: `s` answers its input oracles through `proj` from the host's
bundle, and every final output map of `s` becomes the projection back to the host's bundle,
through any oracle messages `s` sends. The checks and the output statement are those of `s` on
the projected data.

## Main definitions

* `handOn back s`: `s` with each final output map replaced by `back`, read through the oracle
  messages sent before it.
* `onHost proj s`: `s` on the host's bundle, through `proj`, handing the host's bundle on.

## Main statements

* `eval_onHost`: the checks and output statement are those of `s` on `proj` of the data, and the
  output data is the host's data.
* `onHost_keepsData`: the lifted script keeps the host's data.
* `onHost_checked`: a certificate of `s` on the projected data, whose end claim reads the
  host's data, is one of the lifted script on the host's data, at the same errors.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction
open Router.Slots (Checked Errors)

/-- **Replace the final output maps.** `handOn back s` runs `s` and ends with the oracles that
`back` reads from the scope `s` starts in: at each oracle message the map is moved to the larger
scope by dropping the new oracle. Nothing else changes. -/
def handOn {B : OracleBundle} : {m : Choreo.Mode} → {c : Choreo.OracleScope} →
    {Out : OracleBundle} → {P Q S : Type} → {p : m.Tree} → OracleMap c.bundle B →
    Choreo m c Out P Q S p → Choreo m c B P Q S p
  | _, _, _, _, _, _, _, back, .finish _ decision => .finish back decision
  | _, _, _, _, _, _, _, back, .send X msg k => .send X msg fun x => handOn back (k x)
  | _, c, _, _, _, _, _, back, .sendOracle X I msg k =>
      .sendOracle X I msg fun h =>
        handOn (back.comp (OracleMap.fst c.bundle (OracleBundle.of X I))) (k h)
  | _, _, _, _, _, _, _, back, .challenge C k => .challenge C fun ch => handOn back (k ch)
  | _, _, _, _, _, _, _, back, .proverUpdate step k => .proverUpdate step (handOn back k)
  | _, _, _, _, _, _, _, back, .verifierRun prog k =>
      .verifierRun prog fun a => handOn back (k a)

/-- The run of `handOn back s` has the checks and output statement of `s`, and ends with `back`
of the data it started from. -/
theorem eval_handOn {B : OracleBundle} : {m : Choreo.Mode} → {c : Choreo.OracleScope} →
    {Out : OracleBundle} → {P Q S : Type} → {p : m.Tree} → (back : OracleMap c.bundle B) →
    (s : Choreo m c Out P Q S p) → (d : c.bundle.Data) → (tr : Generic.Transcript m.roles p) →
    (handOn back s).eval d tr = ((s.eval d tr).1, (s.eval d tr).2.1, back.f d)
  | _, _, _, _, _, _, _, _, .finish _ _, _, ⟨⟩ => rfl
  | .plain, _, _, _, _, _, _, back, .send _ _ k, d, ⟨x, tr⟩ => eval_handOn back (k x) d tr
  | .oracle, _, _, _, _, _, _, back, .send _ _ k, d, ⟨x, tr⟩ => eval_handOn back (k x) d tr
  | .oracle, c, _, _, _, _, _, back, .sendOracle X I _ k, d, ⟨x, tr⟩ =>
      eval_handOn (c := .extend c (OracleBundle.of X I))
        (back.comp (OracleMap.fst c.bundle (OracleBundle.of X I)))
        (k (OracleMap.snd c.bundle (OracleBundle.of X I))) (d, x) tr
  | .plain, _, _, _, _, _, _, back, .challenge _ k, d, ⟨ch, tr⟩ => eval_handOn back (k ch) d tr
  | .oracle, _, _, _, _, _, _, back, .challenge _ k, d, ⟨ch, tr⟩ => eval_handOn back (k ch) d tr
  | _, _, _, _, _, _, _, back, .proverUpdate _ k, d, tr => eval_handOn back k d tr
  | _, _, _, _, _, _, _, back, .verifierRun _ k, d, tr => by
      simp only [handOn, Choreo.eval, eval_handOn back (k _) d tr]

/-- **Run a script on a projection of the host's bundle and hand the host's bundle on.** The
script `s` reads its input oracles through `proj` from the host's committed oracles; its oracle
messages stay in its own scope, and its run ends with the host's oracles, unchanged. -/
def onHost {H In Out : OracleBundle} {P Q S : Type} {p : OracleProtocolSpec}
    (proj : OracleMap H In) (s : Choreo .oracle (.base In) Out P Q S p) :
    Choreo .oracle (.base H) H P Q S p :=
  handOn (OracleMap.id H) (s.mapBundle (c' := .base H) proj)

variable {H In Out : OracleBundle} {S : Type} {p : OracleProtocolSpec}

/-- The run of `onHost proj s` on the host's data `d` has the checks and output statement of `s`
on `proj` of `d`, and ends with `d`. -/
theorem eval_onHost {P Q : Type} (proj : OracleMap H In)
    (s : Choreo .oracle (.base In) Out P Q S p) (d : H.Data)
    (tr : Generic.Transcript oracleRoles p) :
    (onHost proj s).eval d tr = ((s.eval (proj.f d) tr).1, (s.eval (proj.f d) tr).2.1, d) := by
  rw [onHost, eval_handOn, Choreo.eval_mapBundle]
  rfl

/-- **The lifted script keeps the host's data.** -/
theorem onHost_keepsData (proj : OracleMap H In) (s : Choreo .oracle (.base In) Out Unit Unit S p) :
    KeepsData (onHost proj s) := fun d tr => by
  rw [eval_onHost]

/-- **A certificate of the script on the projected data lifts to the host.** Let `s` carry
`state` to `post` of its output statement on `proj` of the host's data `d`, with `post` read at
`d`, at the errors `err`. Then `onHost proj s` carries `state` to `post` on `d` at the same
errors: its checks and output statement are those of `s` on the projected data, and it ends with
`d`. The inner end claim cannot read the inner output oracles, which the lifted run drops. -/
theorem onHost_checked [Choreo.HasUniformChallenges p] {proj : OracleMap H In}
    {s : Choreo .oracle (.base In) Out Unit Unit S p} {d : H.Data} {state : Prop}
    {post : S → H.Data → Prop} {err : Errors p}
    (cert : Checked s (proj.f d) state (fun a _ => post a d) err) :
    Checked (onHost proj s) d state post err := by
  simp only [Checked, eval_onHost] at cert ⊢
  exact cert

end BinaryJoltQed.Piop.Integer
