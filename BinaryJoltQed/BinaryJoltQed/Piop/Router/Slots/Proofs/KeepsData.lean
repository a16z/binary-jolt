import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# Composing certificates through a step that keeps the oracle data

`Checked.bind` composes two certificates, but it asks for the second one at every oracle data.
Most steps return the data they start from. For such a step the second certificate is needed
only at that data (`Checked.bind_of_keeps`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots.Checked

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM
open private graft rejected from BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-- **Composing certificates through a step that keeps the oracle data.** If the first step
returns the data it starts from on every transcript, the second step needs a certificate at
that data only, for each output the first step can return.

How to read it: `Checked.bind` asks for the second certificate at every oracle data. The
premise `hKeeps` removes that need. The second step may end with other oracles `N` than it
starts with, as the verifier's last step does. -/
theorem bind_of_keeps {O N : OracleBundle} {A B : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
    {s : Choreo .oracle (.base O) O Unit Unit A p}
    {k : A → Choreo .oracle (.base O) N Unit Unit B q} {data : O.Data} {state : Prop}
    {mid : A → O.Data → Prop} {post : B → N.Data → Prop} {err : Errors p} {cost : Errors q}
    (hs : Checked s data state mid err) (hKeeps : ∀ tr, (s.eval data tr).2.2 = data)
    (hk : ∀ a, Checked (k a) data (mid a data) post cost) :
    Checked (s.bind k) data state post
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) err fun _ => cost) := by
  classical
  have hAt : ∀ a (other : O.Data), other = data → Checked (k a) other (mid a other) post cost := by
    rintro a _ rfl
    exact hk a
  unfold Checked
  rw [Choreo.uniformDraw_append]
  obtain ⟨tree⟩ := hs
  refine ⟨graft (Choreo.uniformDraw q) cost tree _ fun tr => ?_⟩
  by_cases ok : ∀ chk ∈ (s.eval data tr).1, chk.holds = true
  · refine (Classical.choice (hAt _ _ (hKeeps tr))).weaken (fun hn h => hn ⟨ok, h⟩) ?_
    intro tail h
    rw [Choreo.eval_bind] at h
    exact ⟨fun chk hc => h.1 chk (List.mem_append_right _ hc), h.2⟩
  · refine rejected fun tail h => ok ?_
    rw [Choreo.eval_bind] at h
    exact fun chk hc => h.1 chk (List.mem_append_left _ hc)

end BinaryJoltQed.Piop.Router.Slots.Checked
