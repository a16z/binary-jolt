import BinaryJoltQed.Piop.Stages.Ports.SentFields

/-!
# The alias classes of the base-pointer reads

A straddle family reads each chunk of its base pointer through head reads, carry reads, and the
direct and mirrored plain reads of the one-hot certificate, in that order
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:307-406`). Rust groups them
into sent fields chunk by chunk: every chunk starts a fresh class table (`endpoint.rs:322`), so
two reads alias only when they read the same chunk and have the same alias class. The classes are
those of `Linear::alias_index`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`):

* in an affine one-bit chunk every plain and carry read has class zero, a head has the class of
  its equality-atom mask, class zero when the mask is full, and an address read has no class;
* in any other chunk the generate carry with addend one and the propagate carry with addend zero
  have class zero, a carry with addend $2^w - 1$ of an affine chunk has class one, and no other
  read has a class.

This module states these classes (`baseAliasIndex`), the list of a chunk's reads in Rust's order
(`chunkBaseReads`), and the grouping that `firstReads` and `classFirst` give, as
`firstReads_cycle_affine`, `classFirst_cycle_affine` and `firstReads_cycle_plain` do for the
cycle reads.

## Main definitions

* `CarryKind`, `BaseReadKind`: Rust's kinds of a base-chunk read.
* `baseAliasIndex`: Rust's alias class of a base-chunk read.
* `chunkBaseReads`: a chunk's reads in Rust's order, with their classes.

## Main statements

* `classFirst_of_prefix`: a read aliases the first read of its class.
* `firstReads_base_oneBit`, `classFirst_base_oneBit`: in an affine one-bit chunk whose heads
  have full masks, the chunk sends one field, and every read aliases the first.
* `classFirst_base_head`: two heads of an affine one-bit chunk with the same partial mask alias.
* `firstReads_base_unclassed`: reads without a class are each their own field.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Stages

namespace StraddlePort

/-- **The two carry reads of a digit**, Rust's `CarryKind`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs:645-648`). -/
inductive CarryKind
  | generate
  | propagate
  deriving DecidableEq

/-- **The kind of a base-chunk read**, Rust's `linear::Kind`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:9-15`). A head carries the mask of
its equality atoms over the digit values zero and one, the bits that `Linear::alias_index` sets
from `Linear::atoms` (`linear.rs:53-79`, `:155-160`). -/
inductive BaseReadKind
  /-- A head read with the given atom mask. -/
  | head (mask : ℕ)
  /-- A plain read of the chunk's cells, direct or mirrored. -/
  | plain
  /-- A carry read of the given kind and addend. -/
  | carry (kind : CarryKind) (addend : ℕ)
  /-- An address read. -/
  | address
  deriving DecidableEq

/-- **Rust's alias class of a base-chunk read** on a chunk of `width` bits read on `lanes` lane
bits, `Linear::alias_index`
(`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:146-179`): in an affine one-bit
chunk a plain or carry read has class zero, a head the class of its mask, zero for the full mask
$2^{2 \cdot \mathrm{lanes}} - 1$, and an address read none; otherwise only the generate carry with
addend one and the propagate carry with addend zero (class zero) and, in an affine chunk, a carry
with addend $2^w - 1$ (class one) have a class. -/
def baseAliasIndex (affine : Bool) (width lanes : ℕ) : BaseReadKind → Option ℕ
  | .address => none
  | .head mask =>
    if affine && width == 1 then some (if mask = 2 ^ (2 * lanes) - 1 then 0 else mask) else none
  | .plain => if affine && width == 1 then some 0 else none
  | .carry kind addend =>
    if affine && width == 1 then some 0
    else if (kind == .generate && addend == 1) || (kind == .propagate && addend == 0) then some 0
    else if affine && addend + 1 == 2 ^ width then some 1 else none

/-- **The reads of chunk `u` in Rust's order**, each a key, its kind, and whether its support is
empty (`Linear::is_constant`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs:142-144`), with the class
`(u, baseAliasIndex …)` when the read has one
(`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs:307-406`). -/
def chunkBaseReads {Key : Type} (affine : Bool) (width lanes u : ℕ)
    (rs : List (Key × BaseReadKind × Bool)) : List (PortRead Key) :=
  rs.map fun r => ⟨r.1, r.2.2, (baseAliasIndex affine width lanes r.2.1).map (u, ·)⟩

variable {Key : Type}

/-- **A read aliases the first read of its class**: when no earlier read with nonempty support
has class `c`, the first functional of class `c` is the read `r`. -/
theorem classFirst_of_prefix (c : ℕ × ℕ) (pre : List (PortRead Key)) (r : PortRead Key)
    (post : List (PortRead Key)) (hr : r.constant = false ∧ r.class? = some c)
    (hpre : ∀ r' ∈ pre, r'.constant = true ∨ r'.class? ≠ some c) :
    classFirst c (pre ++ r :: post) = some r.key := by
  induction pre with
  | nil => simp only [List.nil_append, classFirst, hr, Bool.not_false, decide_true,
      Bool.and_self, ↓reduceIte]
  | cons r' pre ih =>
    rw [List.cons_append, classFirst, ite_eq_right, ih fun r'' h => hpre r'' (List.mem_cons_of_mem _ h)]
    rcases hpre r' List.mem_cons_self with h | h <;> simp [h]

/-- In an affine one-bit chunk every plain and carry read, and every head with full mask, has
class zero. -/
theorem baseAliasIndex_oneBit (lanes : ℕ) (k : BaseReadKind)
    (hk : k = .plain ∨ (∃ kind addend, k = .carry kind addend) ∨ k = .head (2 ^ (2 * lanes) - 1)) :
    baseAliasIndex true 1 lanes k = some 0 := by
  rcases hk with rfl | ⟨kind, addend, rfl⟩ | rfl <;> simp [baseAliasIndex]

/-- **In an affine one-bit chunk whose heads have full masks the chunk sends one field**: when
every read has nonempty support and is a plain read, a carry or a head with full mask, the sent
field is the first read's. -/
theorem firstReads_base_oneBit (lanes u : ℕ) (r : Key × BaseReadKind × Bool)
    (rs : List (Key × BaseReadKind × Bool))
    (h : ∀ x ∈ r :: rs, x.2.2 = false ∧ baseAliasIndex true 1 lanes x.2.1 = some 0) :
    firstReads [] (chunkBaseReads true 1 lanes u (r :: rs)) = [r.1] := by
  obtain ⟨hc, hi⟩ := h r List.mem_cons_self
  simp only [chunkBaseReads, List.map_cons, firstReads, hc, hi, Option.map_some,
    Bool.false_eq_true, ↓reduceIte, List.not_mem_nil]
  refine congrArg _ (firstReads_of_seen _ _ fun x hx => ?_)
  obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
  obtain ⟨hyc, hyi⟩ := h y (List.mem_cons_of_mem _ hy)
  exact ⟨hyc, (u, 0), List.mem_singleton_self _, by simp [hyi]⟩

/-- **In an affine one-bit chunk every read of class zero aliases the first read**: the first
functional of class `(u, 0)` is the first read's, when it has nonempty support and class zero. -/
theorem classFirst_base_oneBit (lanes u : ℕ) (r : Key × BaseReadKind × Bool)
    (rs : List (Key × BaseReadKind × Bool))
    (hr : r.2.2 = false ∧ baseAliasIndex true 1 lanes r.2.1 = some 0) :
    classFirst (u, 0) (chunkBaseReads true 1 lanes u (r :: rs)) = some r.1 :=
  classFirst_of_prefix (u, 0) [] ⟨r.1, r.2.2, _⟩ _ ⟨hr.1, by simp [hr.2]⟩ fun _ h => by cases h

/-- **Two heads of an affine one-bit chunk with the same partial mask alias**: a head with mask
`m`, not the full mask, aliases the first earlier-or-equal head with mask `m` that has nonempty
support, when no read before that head has class `(u, m)`. -/
theorem classFirst_base_head (lanes u m : ℕ) (hm : m ≠ 2 ^ (2 * lanes) - 1)
    (pre post : List (Key × BaseReadKind × Bool)) (key : Key)
    (hpre : ∀ x ∈ pre, x.2.2 = true ∨ baseAliasIndex true 1 lanes x.2.1 ≠ some m) :
    classFirst (u, m) (chunkBaseReads true 1 lanes u (pre ++ (key, .head m, false) :: post)) =
      some key := by
  rw [chunkBaseReads, List.map_append, List.map_cons]
  refine classFirst_of_prefix (u, m) _ _ _ ⟨rfl, by simp [baseAliasIndex, hm]⟩ fun r' h => ?_
  obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
  rcases hpre x hx with h | h
  · exact .inl h
  · exact .inr fun he => h (by cases hi : baseAliasIndex true 1 lanes x.2.1 <;> simp_all)

/-- **Reads without a class are each their own sent field**, in Rust's order: in a chunk wider
than one bit the heads, the plain reads, the address reads and the carries other than the generate
carry with addend one, the propagate carry with addend zero and the affine carry with addend
$2^w - 1$. -/
theorem firstReads_base_unclassed (affine : Bool) (width lanes u : ℕ)
    (rs : List (Key × BaseReadKind × Bool))
    (h : ∀ x ∈ rs, x.2.2 = false ∧ baseAliasIndex affine width lanes x.2.1 = none) :
    firstReads [] (chunkBaseReads affine width lanes u rs) = rs.map Prod.fst := by
  rw [chunkBaseReads, firstReads_of_none _ _ fun r hr => ?_, List.map_map]
  · rfl
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hr
    exact ⟨(h x hx).1, by simp [(h x hx).2]⟩

/-- In a chunk wider than one bit a head, a plain read and an address read have no class. -/
theorem baseAliasIndex_wide (affine : Bool) {width : ℕ} (hw : width ≠ 1) (lanes : ℕ)
    (k : BaseReadKind) (hk : k = .plain ∨ k = .address ∨ ∃ mask, k = .head mask) :
    baseAliasIndex affine width lanes k = none := by
  rcases hk with rfl | rfl | ⟨mask, rfl⟩ <;> simp [baseAliasIndex, hw]

end StraddlePort

end BinaryJoltQed.Piop.Stages
