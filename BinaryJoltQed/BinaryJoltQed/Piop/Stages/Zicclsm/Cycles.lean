import BinaryJoltQed.Piop.Stages.Beside
import BinaryJoltQed.Piop.Stages.Configured.Cycle.Gather
import BinaryJoltQed.Piop.Stages.HostedBatch
import BinaryJoltQed.Piop.Stages.Ports.StraddleGroup
import BinaryJoltQed.Piop.Stages.Zicclsm.KeyLink

/-!
# `router.cycles` for `RV64I_Zicclsm` with a declared straddle family

When a straddle family is declared, `router.cycles` hosts, beside the five native routers, one
gather member and one straddle member per declared family $P$ (loads first). The verifier

1. draws, for each declared family, the link coefficients $(\alpha_K, \alpha_A)$ and a record
   point $u_P$ of $m_P$ coordinates (`PhaseSite::Link`, `linkDrawStage`);
2. reads the link claim $z_P$ of each family (`linkSendStage`);
3. runs the native batch hosted with the gather and straddle members over the $t = \log T$ cycle
   rounds (`hostExtendOn`), the hosted members of degree two;
4. draws one coefficient $\beta_P$ per family, which scales the trace weight $W^{tr}_P(r_3)$
   into the record weight claim that `memory.bytecode` reduces (`straddleBindDrawStage`).

The straddle member of $P$ is the trace side of the key link (`Zicclsm.keyCycleSum`):
$z_P = \sum_j W_P(j)\,(\alpha_K C(j) + \alpha_A A(j))$, where $W_P(j)$ pushes
$\mathrm{eq}(u_P, g)$ from every live rank $g$ to its cycle, $C(j)$ is the kind code of cycle
$j$'s access and $A(j)$ its lifted RAM address at the bit point $x_{0:6}$ of `router.slots`. The
record side, $z_P = \sum_{g < L} \mathrm{eq}(u_P, g)(\alpha_K c_g + \alpha_A a_g)$, passes on to
`memory.bytecode`, whose port members reduce it. The gather member reduces the pending cycle
claim of `router.slots`, $\sum_P \sum_j W^{tr}_P(j)\,V_P(j)$, with $W^{tr}_P$ the cycle push of
the value-check weights of $P$ and $V_P$ the trace word that the value check gathers. Its terminal
is $\sum_P w_P\,V_P(r_3)$, where $w_P$ is the sent weight and $V_P(r_3)$ is computed from the
values that the native routers send (`word`), as Rust's `cycle_pairs` pairs each pushed weight
with $\alpha$ times the source that `SourceId::native_value` reads from `RouterCycleValues`
(`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:152-177`). That these native values give
the true $V_P(r_3)$ is the premise `StraddleCycleTables.ReadsNative`.

The native batch and its side families are parameters here (`N`, `S`): under mask 2 they are the
five routers with the record counts in the Variant sources and, with the load family only, the
increment `Inc` in the Memory sources, and the address mirror and combined protection
families. The trace and record tables of the straddle members are the fields of
`StraddleCycleTables`.

## Main definitions

* `ZicclsmCycleInput`: the native input of the routers and the pending cycle claim.
* `StraddleCycleTables`: the record tables and the trace tables that the hosted members read.
* `StraddleLinkDraws`, `StraddleBindDraws`: the draws of the link phase and of the bind.
* `linkDrawStage`, `linkSendStage`: the link draw and the link claims.
* `StraddleCycleTables.gather`: the gather terms, one per family, as a `CycleGather`
  (`Configured/Cycle/Gather.lean`), whose member the M terms share under mask 3.
* `StraddleLinkSent.withNative`, `straddleLinkInput`: the link state read at the native input.
* `StraddleCycleTables.ReadsNative`: the native values give the true gathered words.
* `straddleCycleGroup`: the gather member and the straddle members, as a hosted group that reads
  the native routers' sent values.
* `straddleCyclesStage`: the native batch hosted with the group, with the record claims beside.
* `straddleBindDrawStage`: the draw of $\beta_P$.
* `routerCyclesZicclsmStage`: the four in sequence.

`Zicclsm/CyclesCert.lean` certifies the stage and computes its error.

## Scope

The key link is stated for a family whose record table fits: every live pointer names a cycle
of the trace and the live count is at most $2^{m_P}$ (`StraddleCycleTables.LinkValid`). The
one-hot claims on the pointer digits, which `memory.bytecode` binds, give that condition.

## References

* `crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` (lines 190-224)
  and `crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws`
  (`draw_groups`, lines 77-93; `push_groups`, lines 97-103): the link draws.
* `crates/binary-jolt-verifier/src/stages/router/cycles/shape.rs::CyclesShape::members`
  (lines 140-147) and `CyclesShape::plan` (lines 158-163): the hosted members and their rounds.
* `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` (lines 326-343).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

open Interactive OracleComp
open BinaryJoltQed.Protocol
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open BinaryJoltQed.Piop.VirtualOperands (RecordTable)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open BinaryJoltQed.Piop.Stages.Zicclsm (KeyCoefficients pushWeight keyRecordSum KeyLinkAt)
open BinaryJoltQed.Verifier.Transcript (F128)
open StraddlePort
open scoped ENNReal

/-! ## The input and the tables -/

/-- The record dimension $m_P$ of a declared family. -/
def StraddlePort.OccupiedSlot.recordDim {occ : ZicclsmOccupancy} (s : OccupiedSlot occ) : ℕ :=
  occ.dim s.1

/-- The record dimension of a declared family is at most $M$. -/
theorem StraddlePort.OccupiedSlot.recordDim_le_M {occ : ZicclsmOccupancy} (s : OccupiedSlot occ) :
    s.recordDim ≤ occ.M :=
  occ.dim_le_M _


/-- **The input claims of `router.cycles` under mask 2**: the input of the native routers, which
`router.slots` builds (the cycle point `r₁`, the slot point `x` and the five folds), and the
pending cycle claim $\mathrm{residual} + c_{\mathrm{mem}}$ that the prefix of `router.slots`
leaves for the gather member.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` (lines 638-639:
`Gather.claim` is `pending.claim()`) -/
structure ZicclsmCycleInput (NIn : Type) where
  /-- The input of the native routers. -/
  native : NIn
  /-- The pending cycle claim of the gather member. -/
  pending : F128

/-- **The tables that the hosted members read**, over the cycles of a trace of $2^t$ cycles, for
the declared families of `occ`. The record side is each family's live count and cycle pointers
and each live rank's key words; the trace side is the kind code and lifted address of every
cycle and, for the gather, each family's trace weight and gathered word. The address tables
read the bit point of the native input. -/
structure StraddleCycleTables (O : OracleBundle) (NIn : Type) (occ : ZicclsmOccupancy)
    (t : ℕ) where
  /-- The live count $L_P$ of each declared family. -/
  live : OccupiedSlot occ → O.Data → ℕ
  /-- The cycle pointer $\sigma_P(g)$ of each rank. -/
  pointer : OccupiedSlot occ → O.Data → ℕ → ℕ
  /-- The kind code $C(j)$ of cycle $j$'s access. -/
  code : O.Data → ℕ → F128
  /-- The lifted relative address $A(j)$ of cycle $j$ at the bit point of the input. -/
  address : NIn → O.Data → ℕ → F128
  /-- The record-side kind code $c_g$ of each rank. -/
  recordCode : OccupiedSlot occ → O.Data → ℕ → F128
  /-- The record-side lifted address $a_g$ of each rank at the bit point. -/
  recordAddress : OccupiedSlot occ → NIn → O.Data → ℕ → F128
  /-- The trace weight $W^{tr}_P(j)$ of the value check, pushed to the cycles. It reads the native
  input, which carries the value bind's draws and the bit point. -/
  gatherWeight : OccupiedSlot occ → NIn → O.Data → ℕ → F128
  /-- The trace word $V_P(j)$ that the value check gathers, at the bit point. -/
  gatherWord : OccupiedSlot occ → NIn → O.Data → ℕ → F128

variable {O : OracleBundle} {NIn NOut : Type} {occ : ZicclsmOccupancy} {t : ℕ}

namespace StraddleCycleTables

variable (D : StraddleCycleTables O NIn occ t)

/-- The record table of a declared family, of record dimension $m_P$. -/
abbrev records (s : OccupiedSlot occ) (d : O.Data) : RecordTable :=
  ⟨s.recordDim, D.live s d, D.pointer s d⟩

/-- **The record table fits the trace**: every live pointer names a cycle and the live count is
at most $2^{m_P}$. -/
def LinkValid (s : OccupiedSlot occ) (d : O.Data) : Prop :=
  (∀ g < D.live s d, D.pointer s d g < 2 ^ t) ∧ D.live s d ≤ 2 ^ s.recordDim

/-- **Every live rank agrees with its cycle**: the kind code and lifted address of the cycle
that rank $g$ names are the rank's. This is what the key link fixes. -/
def RanksAgree (x : NIn) (s : OccupiedSlot occ) (d : O.Data) : Prop :=
  ∀ g < D.live s d, D.code d (D.pointer s d g) = D.recordCode s d g ∧
    D.address x d (D.pointer s d g) = D.recordAddress s x d g

/-- **The key link at the draw** `c` of family `s`: coefficients `c.1`, record point `c.2`. -/
def LinkAt (x : NIn) (s : OccupiedSlot occ) (d : O.Data)
    (c : (Fin 2 → F128) × (Fin s.recordDim → F128)) : Prop :=
  KeyLinkAt t (D.records s d) (D.code d) (D.address x d) (D.recordCode s d)
    (D.recordAddress s x d) (KeyCoefficients.ofVector c.1) c.2

/-- **The record weight** $W_P(j)$ at the record point `u`, pushed to the cycles. -/
def linkWeight (s : OccupiedSlot occ) (d : O.Data) (u : Fin (s.recordDim) → F128) :
    Fin (2 ^ t) → F128 :=
  cycleTable t (pushWeight (D.records s d) (cubeWeight u))

/-- **The trace key** $\alpha_K C(j) + \alpha_A A(j)$ on the cycles. -/
def keyTable (x : NIn) (d : O.Data) (α : KeyCoefficients F128) : Fin (2 ^ t) → F128 :=
  fun j => α.combine (D.code d j.val) (D.address x d j.val)

/-- **The pending cycle claim is true**: it is $\sum_P \sum_j W^{tr}_P(j)\,V_P(j)$. -/
def GatherHolds (x : NIn) (d : O.Data) (pending : F128) : Prop :=
  pending = ∑ s, ∑ j,
    cycleTable t (D.gatherWeight s x d) j * cycleTable t (D.gatherWord s x d) j

end StraddleCycleTables

variable (occ) in
/-- **The draws of the link phase**: for each declared family, its two link coefficients and its
record point of $m_P$ coordinates. Rust draws them in one phase, a relation per family.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws::draw_groups`
(lines 77-93) -/
def StraddleLinkDraws : Type :=
  (s : OccupiedSlot occ) → (Fin 2 → F128) × (Fin s.recordDim → F128)

instance : Fintype (StraddleLinkDraws occ) := by
  unfold StraddleLinkDraws
  infer_instance

instance : Nonempty (StraddleLinkDraws occ) :=
  ⟨fun _ => (0, 0)⟩

/-- The verifier draws the link phase uniformly. -/
instance : SampleableType (StraddleLinkDraws occ) :=
  .ofFintype _

variable (occ) in
/-- **The bind coefficients** $\beta_P$, one per declared family.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` (lines 326-343) -/
def StraddleBindDraws : Type :=
  OccupiedSlot occ → F128

instance : Fintype (StraddleBindDraws occ) := by
  unfold StraddleBindDraws
  infer_instance

instance : Nonempty (StraddleBindDraws occ) :=
  ⟨fun _ => 0⟩

/-- The verifier draws the bind coefficients uniformly. -/
instance : SampleableType (StraddleBindDraws occ) :=
  .ofFintype _

/-! ## The link draw and the link claims -/

variable (N : Batch O NIn NOut) {ι : Type} (S : N.Side ι) (D : StraddleCycleTables O NIn occ t)

/-- The claims of the native routers and of the gather member, which the link phase passes on. -/
def ZicclsmCycleInput.Holds (x : ZicclsmCycleInput NIn) (d : O.Data) : Prop :=
  (N.Pre x.native d ∧ ∀ i, S.poly x.native d i = 0) ∧ D.GatherHolds x.native d x.pending

/-- **The link draw** (`PhaseSite::Link`). From the input claims and the claim that every live
rank of a fitting family agrees with its cycle, to the key link of each fitting family at its
drawn coefficients and record point. A family whose key words disagree survives its draw with
probability at most $(m_P + 1)/|F|$, so the draw charges $(M + 1)/|F|$.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links` (lines 212-222) -/
def linkDrawStage :
    Stage O (ZicclsmCycleInput NIn) (WithValue (ZicclsmCycleInput NIn) (StraddleLinkDraws occ)) :=
  drawStage (StraddleLinkDraws occ)
    (fun x d => x.Holds N S D d ∧ ∀ s, D.LinkValid s d → D.RanksAgree x.native s d)
    (fun y d => y.claims.Holds N S D d ∧
      ∀ s, D.LinkValid s d → D.LinkAt y.claims.native s d (y.value s))
    (((occ.M + 1 : ℕ) : ℝ≥0∞) / Fintype.card F128)

/-- The state after the link claims: the link draws and the sent claims $z_P$. -/
abbrev StraddleLinkSent (NIn : Type) (occ : ZicclsmOccupancy) : Type :=
  WithValue (WithValue (ZicclsmCycleInput NIn) (StraddleLinkDraws occ)) (OccupiedSlot occ → F128)

namespace StraddleLinkSent

variable (y : StraddleLinkSent NIn occ)

/-- The native input. -/
abbrev native : NIn := y.claims.claims.native

/-- The link coefficients of family `s`. -/
abbrev coeffs (s : OccupiedSlot occ) : KeyCoefficients F128 :=
  KeyCoefficients.ofVector (y.claims.value s).1

/-- The record point of family `s`. -/
abbrev point (s : OccupiedSlot occ) : Fin (s.recordDim) → F128 :=
  (y.claims.value s).2

end StraddleLinkSent

/-- **The gather terms**: one per declared family, with weight $W^{tr}_P$ and word $V_P$. The
terminal reads $V_P(r_3)$ from the native values (`Native`, one word per family), which the
hosted group computes from the native routers' sent values; the group sends no word of its own. -/
def StraddleCycleTables.gather : CycleGather O (StraddleLinkSent NIn occ) t where
  Term := OccupiedSlot occ
  Native := OccupiedSlot occ → F128
  Words := Unit
  weight y d s := D.gatherWeight s y.native d
  word y d s := D.gatherWord s y.native d
  wordAt _ u _ s := u s
  honestNative y r d s := mleAt r (cycleTable t (D.gatherWord s y.native d))
  honestWords _ _ _ := ()
  wordAt_honest _ _ _ _ := rfl

/-- **The link claims are true**: $z_P$ is the trace side of the key link, as the sum over the
cycles that the straddle member reduces. -/
def StraddleCycleTables.LinkSumHolds (y : StraddleLinkSent NIn occ) (d : O.Data) : Prop :=
  ∀ s, y.value s = ∑ j, D.linkWeight s d (y.point s) j * D.keyTable y.native d (y.coeffs s) j

/-- **The record claims**: for each fitting family, $z_P$ is the record side of the key link,
which `memory.bytecode` reduces. -/
def StraddleCycleTables.RecordsHold (y : StraddleLinkSent NIn occ) (d : O.Data) : Prop :=
  ∀ s, D.LinkValid s d → y.value s = keyRecordSum (D.records s d) (D.recordCode s d)
    (D.recordAddress s y.native d) (y.coeffs s) (y.point s)

/-- **The link claims** $z_P$, one per declared family, which the prover sends as the scalar
inputs of the straddle members. The honest $z_P$ is the trace side of the key link; the output
claims say that it is, and that it is the record side for a fitting family.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Cycles::inputs` (lines 402-424) -/
def linkSendStage :
    Stage O (WithValue (ZicclsmCycleInput NIn) (StraddleLinkDraws occ))
      (StraddleLinkSent NIn occ) :=
  sendStage (OccupiedSlot occ → F128)
    (fun y d s => ∑ j, D.linkWeight s d (y.value s).2 j *
      D.keyTable y.claims.native d (KeyCoefficients.ofVector (y.value s).1) j)
    (fun y d => y.claims.Holds N S D d ∧
      ∀ s, D.LinkValid s d → D.LinkAt y.claims.native s d (y.value s))
    (fun z d => z.claims.claims.Holds N S D d ∧ D.LinkSumHolds z d ∧ D.RecordsHold z d)

/-! ## The hosted members -/

variable (occ) in
/-- **The cells the hosted members send**: the shared kind code and address at $r_3$, and for
each family its record weight and its trace weight at $r_3$. The gathered word is not sent: the
gather terminal computes it from the native routers' values.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues`
(lines 115-127) -/
@[ext]
structure StraddleCells where
  /-- $C(r_3)$. -/
  code : F128
  /-- $A(r_3)$. -/
  address : F128
  /-- $W_P(r_3)$, the record weight at $u_P$. -/
  linkWeight : OccupiedSlot occ → F128
  /-- $W^{tr}_P(r_3)$, the trace weight of the value check. -/
  gatherWeight : OccupiedSlot occ → F128

variable (NIn occ t) in
/-- The output of the hosted members: the state of the link phase, the cycle point and the
cells. -/
structure StraddleCyclesOut where
  /-- The link draws and claims, passed on. -/
  state : StraddleLinkSent NIn occ
  /-- The cycle point $r_3$. -/
  r₃ : Fin t → F128
  /-- The sent cells. -/
  cells : StraddleCells occ

/-- **The true cells** at the cycle point `r`. -/
def StraddleCycleTables.honestCells (y : StraddleLinkSent NIn occ) (r : Fin t → F128)
    (d : O.Data) : StraddleCells occ where
  code := mleAt r (cycleTable t (D.code d))
  address := mleAt r (cycleTable t (D.address y.native d))
  linkWeight s := mleAt r (D.linkWeight s d (y.point s))
  gatherWeight s := mleAt r (cycleTable t (D.gatherWeight s y.native d))

/-- **The link state at the native input `n`**: the state `y` with its native input replaced. -/
def StraddleLinkSent.withNative (y : StraddleLinkSent NIn occ) (n : NIn) :
    StraddleLinkSent NIn occ :=
  ⟨⟨⟨n, y.claims.claims.pending⟩, y.claims.value⟩, y.value⟩

/-- **The link state that the hosted group reads** from the pair of the native input and the link
state: the link state at the native input. In the stage the native input is the state's own
(`straddleCyclesStage` is entered at `(y.native, y)`), so this is the state itself. -/
abbrev straddleLinkInput (x : NIn × StraddleLinkSent NIn occ) : StraddleLinkSent NIn occ :=
  x.2.withNative x.1

variable (word : NIn → N.SentOut → OccupiedSlot occ → F128)

/-- **The native values give the true gathered words**: at the native routers' honest values, and
at sent values whose native output claims are true, `word` gives for each family the true word
$V_P(r_3)$ at the gather's point. The points are those of the merged batch point `r`: the native
routers' points from its last `n` coordinates, the gather's point its last `t`. This is the
`CycleGather.ReadsNative` of the straddle gather, with the native values read through the native
input as well, since the word $V_P = \alpha S_P$ carries the gathers' coefficient $\alpha$. -/
structure StraddleCycleTables.ReadsNative : Prop where
  /-- The native routers' honest values give the true words. -/
  honest : ∀ (x : NIn) d (r : Fin (max N.rounds t) → F128), N.Pre x d →
    word x (N.honestSent x (N.points x ((MemberWindow.last _ (le_max_left _ t)).point r)) d) =
      fun s => mleAt ((MemberWindow.last _ (le_max_right N.rounds _)).point r)
        (cycleTable t (D.gatherWord s x d))
  /-- True native output claims give the true words. -/
  post : ∀ (x : NIn) d (r : Fin (max N.rounds t) → F128) β s₀ residual,
    N.Post (N.makeOutput x (N.points x ((MemberWindow.last _ (le_max_left _ t)).point r)) β
      s₀ residual) d →
    word x s₀ = fun s => mleAt ((MemberWindow.last _ (le_max_right N.rounds _)).point r)
      (cycleTable t (D.gatherWord s x d))

/-- **The gather member and the straddle members** as a hosted group over the $t$ cycle rounds,
all of degree two, none deferred, reading the link state at the native input
(`straddleLinkInput`). Member `none` is the gather, with claim the pending cycle claim and term
$\sum_P w_P\,V_P(r_3)$, where $w_P$ is the sent trace weight and $V_P(r_3)$ is `word` of the
native routers' sent values; member `some P` is the straddle member of family $P$, with claim
$z_P$ and term $W_P(r_3)(\alpha_K C(r_3) + \alpha_A A(r_3))$ from the sent cells.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Gather::pairs` (lines 268-305),
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs:152-177` and
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::pairs`
(lines 142-173) -/
def straddleCycleGroup :
    HostedGroupOn N (StraddleLinkSent NIn occ) (StraddleCyclesOut NIn occ t) where
  Member := Option (OccupiedSlot occ)
  rounds := t
  window _ := .full
  degree _ := 2
  degree_pos _ := by omega
  deferred := none
  SentOut := StraddleCells occ
  claim x
    | none => x.2.claims.claims.pending
    | some s => x.2.value s
  term x _ s₀ c
    | none => D.gather.term (straddleLinkInput x) (word x.1 s₀) c.gatherWeight ()
    | some s => c.linkWeight s * (x.2.coeffs s).combine c.code c.address
  makeOutput x r _ c _ := ⟨straddleLinkInput x, r, c⟩
  summand x d
    | none => D.gather.summand (straddleLinkInput x) d
    | some s => onePartProd [D.linkWeight s d (x.2.point s), D.keyTable x.1 d (x.2.coeffs s)]
  honestSent x r d := D.honestCells (straddleLinkInput x) r d
  Pre x d := D.GatherHolds x.1 d x.2.claims.claims.pending ∧ D.LinkSumHolds (straddleLinkInput x) d
  Post o d := o.cells = D.honestCells o.state o.r₃ d

/-- **The native routers hosted with the straddle group**, with the native side families moved
to the native rounds and the record claims beside: the batch passes the link state at the native
input on. -/
def straddleCyclesStage :
    Stage O (NIn × StraddleLinkSent NIn occ) (NOut × StraddleCyclesOut NIn occ t) :=
  ((hostExtendOn N (straddleCycleGroup N D word)).stageWithSide (hostExtendOnSide S)).besideKept
    straddleLinkInput (fun o => o.2.state) D.RecordsHold

/-! ## The bind and the stage -/

/-- **The claims after the bind**: the native output claims and side claims, the record claims,
the code and address at $r_3$, and for each family the bound weight
$W_P(r_3) + \beta_P W^{tr}_P(r_3)$ of `memory.bytecode`. -/
def StraddleCycleTables.BoundHolds
    (w : WithValue (NOut × StraddleCyclesOut NIn occ t) (StraddleBindDraws occ))
    (d : O.Data) : Prop :=
  let o := w.claims.2
  let r := o.r₃
  ((N.Post w.claims.1 d ∧ S.post w.claims.1 d) ∧ D.RecordsHold o.state d) ∧
    (o.cells.code = mleAt r (cycleTable t (D.code d)) ∧
      o.cells.address = mleAt r (cycleTable t (D.address o.state.native d))) ∧
    ∀ s, o.cells.linkWeight s + w.value s * o.cells.gatherWeight s =
      mleAt r fun j => D.linkWeight s d (o.state.point s) j +
        w.value s * cycleTable t (D.gatherWeight s o.state.native d) j

/-- **The bind** (`Straddles::bind`): the verifier draws $\beta_P$ for each family and keeps
$W_P(r_3) + \beta_P W^{tr}_P(r_3)$ in place of the two weights. A false weight survives with
probability at most $1/|F|$.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` (lines 326-343) and
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` (line 735) -/
def straddleBindDrawStage :
    Stage O (NOut × StraddleCyclesOut NIn occ t)
      (WithValue (NOut × StraddleCyclesOut NIn occ t) (StraddleBindDraws occ)) :=
  drawStage (StraddleBindDraws occ) (straddleCyclesStage N S D word).Post (D.BoundHolds N S)
    (Fintype.card F128 : ℝ≥0∞)⁻¹

/-- **`router.cycles` for `RV64I_Zicclsm` with a declared straddle family**:

1. the link draw (`linkDrawStage`);
2. the link claims $z_P$ (`linkSendStage`);
3. the native batch hosted with the gather and straddle members (`straddleCyclesStage`);
4. the bind draw of $\beta_P$ (`straddleBindDrawStage`).

The front chain runs this stage only with a declared family; with none it runs the native batch
with its side families instead (`zicclsmCyclesCarry`). Its checks are those of the hosted batch
(`eval_routerCyclesZicclsm`). -/
def routerCyclesZicclsmStage :
    Stage O (ZicclsmCycleInput NIn)
      (WithValue (NOut × StraddleCyclesOut NIn occ t) (StraddleBindDraws occ)) :=
  (linkDrawStage N S D).seq ((linkSendStage N S D).seq
    ((straddleCyclesStage N S D word).seq (straddleBindDrawStage N S D word) id)
    fun y => (y.claims.claims.native, y)) id

end BinaryJoltQed.Piop.Stages
