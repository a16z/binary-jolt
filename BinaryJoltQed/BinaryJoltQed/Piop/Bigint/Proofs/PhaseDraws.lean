import BinaryJoltQed.Piop.Bigint.Proofs.MembershipDraw
import BinaryJoltQed.Piop.Ledger.Defs.Full.Schedule

/-!
# The Xbigint membership draws in Rust's draw shape

Rust's `RegisteredBigint::register` makes two draws for the membership gathers.

* The `BigintRegistration` phase draws one vector. Its coordinates are the class points in class
  order, $m_j$ coordinates for class $j$. Each point enters its own relation.
* Then Rust draws one plain coefficient per native endpoint, and then $\gamma_A$, $\gamma_I$ per
  class, in class order. These draws are back to back. The ledger and the spec read them as one
  vector of $E + 2n$ coefficients.

`Proofs/MembershipDraw.lean` drew each class point as its own challenge. This file restates its
two certificates over these two vectors.

The point vector has error $\max_j m_j / q$ (`registrationPoints_checked`). A false class makes
its own point close its sums with probability at most $m_j / q$. The other coordinates are
independent of that point (`prob_splitPoints_eq`). The ledger charges the phase loss, and that
is at least every $m_j$ (`logRecords_le_registrationLoss`). So the ledger covers the error.

The coefficient vector has error $1/q$ (`gatherCoefficients_checked`). The endpoint coefficients
are independent of the class coefficients. The rest of the router may depend on them in any way.
The ledger charges loss 1 for this plain draw.

## Main statements

* `splitPoints`, `splitGammas`: the class points and coefficients inside Rust's two vectors.
* `registrationPoints_checked`: the certificate of the registration phase.
* `gatherCoefficients_checked`: the certificate of the gather coefficients.
* `logRecords_le_registrationLoss`: the ledger's phase loss covers each class's point length.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Bigint

open Interactive Interaction OracleComp Verifier.Transcript
open scoped ENNReal
open VirtualOperands (Weight)
open Router.Slots (Checked Errors)

variable {O : OracleBundle} {n : ℕ}

/-! ### The registration phase -/

/-- **The length of the registration vector**: the sum of the class record exponents. -/
abbrev pointCoordinates (classes : Fin n → ClassRecords O) : ℕ :=
  ∑ j, (classes j).reduction.logRecords

/-- **The longest class point**: $\max_j m_j$, the loss of the registration phase. -/
def maxPointLength (classes : Fin n → ClassRecords O) : ℕ :=
  Finset.univ.sup fun j => (classes j).reduction.logRecords

/-- **The class points inside the registration vector.** Class $j$ reads the $m_j$ coordinates
after those of the classes before it.

How to read it: `finSigmaFinEquiv_apply` gives the offset of class $j$ as the sum of the earlier
lengths. Rust draws each point with `point_scalars` in class order.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
def splitPoints (classes : Fin n → ClassRecords O) :
    (Fin (pointCoordinates classes) → F128) ≃
      ((j : Fin n) → Fin (classes j).reduction.logRecords → F128) :=
  (Equiv.arrowCongr finSigmaFinEquiv.symm (Equiv.refl F128)).trans
    (Equiv.piCurry fun _ _ => F128)

/-- Coordinate $i$ of class $j$'s point is coordinate `finSigmaFinEquiv ⟨j, i⟩` of the vector. -/
theorem splitPoints_apply (classes : Fin n → ClassRecords O)
    (v : Fin (pointCoordinates classes) → F128) (j : Fin n)
    (i : Fin (classes j).reduction.logRecords) :
    splitPoints classes v j i = v (finSigmaFinEquiv ⟨j, i⟩) := rfl

/-- **One class point of a uniform registration vector is uniform.** An event that reads only
class $j$'s point has the same probability as over a uniform point of length $m_j$. -/
theorem prob_splitPoints_eq (classes : Fin n → ClassRecords O) (j : Fin n)
    (event : (Fin (classes j).reduction.logRecords → F128) → Prop) :
    Pr{let v ← $ᵗ (Fin (pointCoordinates classes) → F128)}[event (splitPoints classes v j)] =
      Pr{let u ← $ᵗ (Fin (classes j).reduction.logRecords → F128)}[event u] := by
  classical
  let : SampleableType ((k : Fin n) → Fin (classes k).reduction.logRecords → F128) :=
    SampleableType.ofFintype _
  let : SampleableType ((k : { k // k ≠ j }) → Fin (classes k).reduction.logRecords → F128) :=
    SampleableType.ofFintype _
  refine (SampleableType.prEvent_uniformSample_equiv (splitPoints classes)
    (fun w => event (w j))).trans ?_
  refine (SampleableType.prEvent_uniformSample_equiv
    (Equiv.piSplitAt j fun k => Fin (classes k).reduction.logRecords → F128)
    (fun z => event z.1)).trans ?_
  exact SampleableType.prEvent_uniformSample_fst event

/-- **A false class survives the registration phase with probability at most $\max_j m_j/q$.**
It suffices that one class's membership fails. That class's own point then closes its sums
rarely.

Why the premise: `hValid` says every live record of every class points inside the trace. -/
theorem prob_registrationPoints_le (logT : ℕ) (classes : Fin n → ClassRecords O)
    (advice imm : Weight F128)
    (hValid : ∀ j, ∀ record < (classes j).reduction.live, (classes j).pointer record < 2 ^ logT)
    (hFalse : ¬ ∀ j, (classes j).MembershipHolds advice imm) :
    Pr{let v ← $ᵗ (Fin (pointCoordinates classes) → F128)}[
      ∀ j, (classes j).SumsClose logT advice imm (splitPoints classes v j)] ≤
      (maxPointLength classes : ℝ≥0∞) / Fintype.card F128 := by
  obtain ⟨j, hj⟩ := not_forall.mp hFalse
  calc Pr{let v ← $ᵗ (Fin (pointCoordinates classes) → F128)}[
        ∀ j, (classes j).SumsClose logT advice imm (splitPoints classes v j)]
      ≤ Pr{let v ← $ᵗ (Fin (pointCoordinates classes) → F128)}[
          (classes j).SumsClose logT advice imm (splitPoints classes v j)] :=
        prEvent_mono_of_support _ _ _ fun _ _ h => h j
    _ = Pr{let u ← $ᵗ (Fin (classes j).reduction.logRecords → F128)}[
          (classes j).SumsClose logT advice imm u] :=
        prob_splitPoints_eq classes j _
    _ ≤ ((classes j).reduction.logRecords : ℝ≥0∞) / Fintype.card F128 :=
        (classes j).prob_sumsClose_le logT advice imm (hValid j) hj
    _ ≤ (maxPointLength classes : ℝ≥0∞) / Fintype.card F128 := by
        gcongr
        exact Finset.le_sup (f := fun j => (classes j).reduction.logRecords) (Finset.mem_univ j)

/-- **The registration phase is checked.** The verifier draws the registration vector, then runs
the rest `k`. Suppose each continuation is checked from "every class's sums close at its point".
Then the whole is checked from "every class's membership holds". The error is $\max_j m_j/q$.

How to read it: `price` names that error. `children` is the certificate of the rest. The class
points are `splitPoints classes v`.

Why the premise: `hValid` says every live record of every class points inside the trace.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
theorem registrationPoints_checked (logT : ℕ) (classes : Fin n → ClassRecords O)
    (advice imm : Weight F128)
    (hValid : ∀ j, ∀ record < (classes j).reduction.live, (classes j).pointer record < 2 ^ logT)
    {M : OracleBundle} {A : Type} {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail]
    {k : (Fin (pointCoordinates classes) → F128) → Choreo .oracle (.base O) M Unit Unit A tail}
    {data : O.Data} {post : A → M.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge (Fin (pointCoordinates classes) → F128) tail)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = (maxPointLength classes : ℝ≥0∞) / Fintype.card F128)
    (children : ∀ v, Checked (k v) data
      (∀ j, (classes j).SumsClose logT advice imm (splitPoints classes v j)) post
      (errChild oracleRoles err v)) :
    Checked (.challenge _ k) data (∀ j, (classes j).MembershipHolds advice imm) post err := by
  refine Checked.draw _ (fun bad => ?_) children
  rw [price]
  exact prob_registrationPoints_le logT classes advice imm hValid bad

/-! ### The gather coefficients -/

/-- **The gather coefficients inside Rust's coefficient vector**: first the $E$ endpoint
coefficients, then $\gamma_A$ and $\gamma_I$ of each class in class order.

How to read it: `splitGammas_snd_apply` places $\gamma_j(s)$ at index $E + 2j + s$.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:371` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:388` (`RegisteredBigint::register`) -/
def splitGammas (endpoints n : ℕ) :
    (Fin (endpoints + 2 * n) → F128) ≃ (Fin endpoints → F128) × (Fin n → Fin 2 → F128) :=
  (Fin.appendEquiv endpoints (2 * n)).symm.trans
    (Equiv.prodCongr (Equiv.refl _)
      ((Equiv.arrowCongr ((finCongr (Nat.mul_comm 2 n)).trans finProdFinEquiv.symm)
        (Equiv.refl F128)).trans (Equiv.curry _ _ _)))

/-- Endpoint coefficient $e$ is coordinate $e$ of the vector. -/
theorem splitGammas_fst_apply (endpoints n : ℕ) (v : Fin (endpoints + 2 * n) → F128)
    (e : Fin endpoints) :
    (splitGammas endpoints n v).1 e = v (Fin.castAdd (2 * n) e) := rfl

/-- $\gamma_j(s)$ is coordinate $E + 2j + s$ of the vector: Rust's draw order. -/
theorem splitGammas_snd_apply (endpoints n : ℕ) (v : Fin (endpoints + 2 * n) → F128)
    (j : Fin n) (s : Fin 2) :
    (splitGammas endpoints n v).2 j s = v ⟨endpoints + (2 * j + s), by omega⟩ := by
  simp only [splitGammas, Equiv.trans_apply, Equiv.prodCongr_apply, Prod.map_snd,
    Equiv.curry_apply, Fin.appendEquiv, Equiv.coe_fn_symm_mk]
  refine congrArg v (Fin.ext ?_)
  simp [finProdFinEquiv, Fin.natAdd]
  omega

/-- **One false class makes the router's sum close rarely**, at most $1/q$ over Rust's
coefficient vector. The rest's residual `other` may be any function of the endpoint
coefficients. -/
theorem prob_gatherCoefficients_le (logT : ℕ) (classes : Fin n → ClassRecords O)
    (taus : ∀ j, Fin (classes j).reduction.logRecords → F128) (advice imm : O.Data → Weight F128)
    (data : O.Data) {endpoints : ℕ} (other : (Fin endpoints → F128) → F128)
    (bad : ∃ j, ¬ (classes j).SumsClose logT (advice data) (imm data) (taus j)) :
    Pr{let v ← $ᵗ (Fin (endpoints + 2 * n) → F128)}[
      MembershipGathersClose logT classes taus advice imm data
        (other (splitGammas endpoints n v).1) (splitGammas endpoints n v).2] ≤
      (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
  refine (SampleableType.prEvent_uniformSample_equiv (splitGammas endpoints n)
    (fun z => MembershipGathersClose logT classes taus advice imm data (other z.1) z.2)).trans_le ?_
  exact SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ fun x =>
    prob_membershipGathersClose_le logT classes taus advice imm data (other x) bad

/-- **The gather coefficients are checked.** The verifier draws Rust's coefficient vector, then
runs the rest `k`. Suppose each continuation is checked from "the router's sum closes". Then
the whole is checked from "every class's membership sums close". The error is $1/q$.

How to read it: `price` names that error. `other` is the residual of the rest of the router.
It may depend on the endpoint coefficients, for the RAM endpoint gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:371` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:388` (`RegisteredBigint::register`) -/
theorem gatherCoefficients_checked (logT : ℕ) (classes : Fin n → ClassRecords O)
    (taus : ∀ j, Fin (classes j).reduction.logRecords → F128) (advice imm : O.Data → Weight F128)
    (data : O.Data) {endpoints : ℕ} (other : (Fin endpoints → F128) → F128)
    {M : OracleBundle} {A : Type} {tail : OracleProtocolSpec} [Choreo.HasUniformChallenges tail]
    {k : (Fin (endpoints + 2 * n) → F128) → Choreo .oracle (.base O) M Unit Unit A tail}
    {post : A → M.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge (Fin (endpoints + 2 * n) → F128) tail)}
    (price : err ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (children : ∀ v, Checked (k v) data
      (MembershipGathersClose logT classes taus advice imm data
        (other (splitGammas endpoints n v).1) (splitGammas endpoints n v).2) post
      (errChild oracleRoles err v)) :
    Checked (.challenge _ k) data
      (∀ j, (classes j).SumsClose logT (advice data) (imm data) (taus j)) post err := by
  refine Checked.draw _ (fun bad => ?_) children
  rw [price]
  exact prob_gatherCoefficients_le logT classes taus advice imm data other (not_forall.mp bad)

/-! ### The ledger's price of the registration phase -/

private theorem le_foldr_max {x : ℕ} : ∀ {l : List ℕ}, x ∈ l → x ≤ l.foldr max 0
  | a :: l, h => by
    rcases List.mem_cons.mp h with rfl | h
    · exact le_max_left _ _
    · exact le_max_of_le_right (le_foldr_max h)

/-- **A phase's loss covers each of its groups**: the loss of a group is at most the loss of
any phase that draws it in some relation. -/
theorem loss_le_phaseLoss {groups : List Ledger.ChallengeGroup} {g : Ledger.ChallengeGroup}
    (hg : g ∈ groups) {relation : ℕ} (hRelation : relation ∈ g.relations) :
    g.kind.loss ≤ Ledger.phaseLoss groups := by
  classical
  have hBit : Ledger.relationBit relation ∈
      (groups.flatMap fun g => g.relations.map Ledger.relationBit).dedup :=
    List.mem_dedup.mpr (List.mem_flatMap.mpr ⟨g, hg, List.mem_map_of_mem hRelation⟩)
  have hNonempty : ¬ (groups.flatMap fun g => g.relations.map Ledger.relationBit).dedup.isEmpty :=
    fun h => by simp [List.isEmpty_iff.mp h] at hBit
  simp only [Ledger.phaseLoss, hNonempty]
  refine le_trans ?_ (le_foldr_max (List.mem_map_of_mem hBit))
  exact List.le_sum_of_mem (List.mem_map_of_mem (List.mem_filter.mpr
    ⟨hg, decide_eq_true (List.mem_map_of_mem hRelation)⟩))

/-- **The ledger covers each class point.** The registration phase of the ledger charges at least
$m$ for every occupied class with point length $m$. So it charges at least $\max_j m_j$.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:324` (`RegisteredBigint::register`) -/
theorem logRecords_le_registrationLoss (records : Ledger.Full.BigintRecords)
    {bigint : Ledger.Full.BigintClass} (hMem : bigint ∈ records.classes) :
    bigint.logRecords ≤ Ledger.phaseLoss (records.classes.zipIdx.flatMap fun (bigint, relation) =>
      Ledger.group (.point bigint.logRecords) relation) := by
  rcases Nat.eq_zero_or_pos bigint.logRecords with hZero | hPos
  · omega
  obtain ⟨relation, hRelation⟩ := List.mem_iff_getElem?.mp hMem
  have hPair : (bigint, relation) ∈ records.classes.zipIdx :=
    List.mem_zipIdx_iff_getElem?.mpr hRelation
  have hGroup : (⟨.point bigint.logRecords, [relation]⟩ : Ledger.ChallengeGroup) ∈
      records.classes.zipIdx.flatMap fun (bigint, relation) =>
        Ledger.group (.point bigint.logRecords) relation :=
    List.mem_flatMap.mpr ⟨(bigint, relation), hPair, by
      simp [Ledger.group, Ledger.GroupKind.len, hPos.ne']⟩
  exact loss_le_phaseLoss hGroup (List.mem_singleton_self relation)

end BinaryJoltQed.Piop.Bigint
