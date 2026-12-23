import BinaryJoltQed.Piop.Integer.Bridge.Defs.Replay

/-!
# Single draws in a row are one vector draw

Rust draws some coefficient vectors one element at a time. The Xbigint registration draws its
gather coefficients so: one call per endpoint, then one per membership claim. No absorb and no
prover message sits between two of those calls. The ledger and the Lean spec treat the whole
run as one vector draw, with one ledger node.

This file proves that the two readings give the same transcript. On the duplex, `n` single
draws in a row return the same elements, leave the same state and record the same draws as
one draw of `n` elements (`runDuplexFrom_drawScalars_bind`). A squeeze of `a + b` bytes is a
squeeze of `a` bytes, then one of `b` bytes (`Duplex.squeeze_add`). So the verifier's wire
does not change, and the spec's one vector challenge, priced by one ledger node
(`exactlyPricedBy_vectorDraw`), is exact for the run.

## Main results

* `Duplex.squeeze_add`: two squeezes in a row are one squeeze of both lengths.
* `drawDuplex_succ`: a draw of `n + 1` elements is a draw of one, then a draw of `n`.
* `runDuplexFrom_drawScalars_bind`: single draws in a row run as one vector draw.
-/

namespace BinaryJoltQed.Verifier.Transcript

namespace Duplex

/-- **The squeeze loop over `a + b` bytes** is the loop over `a` bytes, then over `b`. -/
theorem squeezeLoop_add (a b : Nat) (lanes : Array UInt64) (pos : Nat) (out : ByteArray) :
    squeezeLoop (a + b) lanes pos out =
      squeezeLoop b (squeezeLoop a lanes pos out).1 (squeezeLoop a lanes pos out).2.1
        (squeezeLoop a lanes pos out).2.2 := by
  induction a generalizing lanes pos out with
  | zero => simp [squeezeLoop]
  | succ a ih =>
    rw [Nat.add_right_comm]
    simp only [squeezeLoop]
    split <;> exact ih _ _ _

/-- **The squeeze loop appends its bytes to the output it starts from.** -/
theorem squeezeLoop_out (n : Nat) (lanes : Array UInt64) (pos : Nat) (out : ByteArray) :
    squeezeLoop n lanes pos out =
      ((squeezeLoop n lanes pos .empty).1, (squeezeLoop n lanes pos .empty).2.1,
        out ++ (squeezeLoop n lanes pos .empty).2.2) := by
  induction n generalizing lanes pos out with
  | zero => simp [squeezeLoop, ByteArray.append_empty]
  | succ n ih =>
    simp only [squeezeLoop]
    split
    · rw [ih _ _ (out.push _), ih _ _ (ByteArray.empty.push _)]
      refine Prod.ext rfl (Prod.ext rfl (ByteArray.ext ?_))
      simp [ByteArray.data_append, ByteArray.data_push]
    · rw [ih _ _ (out.push _), ih _ _ (ByteArray.empty.push _)]
      refine Prod.ext rfl (Prod.ext rfl (ByteArray.ext ?_))
      simp [ByteArray.data_append, ByteArray.data_push]

/-- An empty buffer with a capacity hint is the empty buffer. -/
theorem emptyWithCapacity_eq (n : Nat) : ByteArray.emptyWithCapacity n = .empty :=
  rfl

/-- Two states with the same lanes and cursors are equal. -/
theorem ext_fields {d e : Duplex} (lanes : d.lanes = e.lanes) (absorbed : d.absorbed = e.absorbed)
    (squeezed : d.squeezed = e.squeezed) : d = e := by
  cases d
  cases e
  simp only at lanes absorbed squeezed
  subst lanes absorbed squeezed
  rfl

/-- **Two squeezes in a row are one squeeze of both lengths.** The bytes are those of the first
squeeze, then those of the second, and the final states agree. Both lengths are positive: a
squeeze of no bytes leaves the state as it is.
`crates/binary-jolt-transcript/src/lane.rs:148` (`squeeze`) -/
theorem squeeze_add (d : Duplex) {a b : Nat} (ha : a ≠ 0) (hb : b ≠ 0) :
    d.squeeze (a + b) =
      ((d.squeeze a).1 ++ ((d.squeeze a).2.squeeze b).1, ((d.squeeze a).2.squeeze b).2) := by
  have hab : a + b ≠ 0 := by omega
  have whole := squeezeLoop_add a b d.lanes d.squeezed ByteArray.empty
  rw [squeezeLoop_out b] at whole
  refine Prod.ext ?_ (ext_fields ?_ ?_ ?_) <;>
    simp only [squeeze, hab, ha, hb, ite_false, emptyWithCapacity_eq, whole]

end Duplex

/-! ### Decoding the bytes of two squeezes -/

/-- A left fold depends only on its step at the list's elements. -/
theorem foldl_congr_mem {α β : Type} {f g : β → α → β} :
    ∀ (l : List α) (b : β), (∀ a ∈ l, ∀ b, f b a = g b a) → l.foldl f b = l.foldl g b
  | [], _, _ => rfl
  | a :: l, b, h => by
    simp only [List.foldl_cons]
    rw [h a List.mem_cons_self]
    exact foldl_congr_mem l _ fun x mem => h x (List.mem_cons_of_mem a mem)

/-- A little-endian read depends only on the bytes it reads. -/
theorem readLE_congr {b b' : ByteArray} {off off' len : Nat}
    (h : ∀ i < len, b[off + i]! = b'[off' + i]!) : readLE b off len = readLE b' off' len := by
  unfold readLE
  exact foldl_congr_mem _ _ fun i mem acc => by rw [h i (List.mem_range.1 mem)]

/-- An element decoded from bytes depends only on the bytes it reads. -/
theorem ofLE128_congr {b b' : ByteArray} {off off' : Nat}
    (h : readLE b off 16 = readLE b' off' 16) : ofLE128 b off = ofLE128 b' off' := by
  unfold ofLE128
  rw [h]

/-- A byte of the first part of a concatenation. -/
theorem getElem!_append_left {x y : ByteArray} {k : Nat} (h : k < x.size) :
    (x ++ y)[k]! = x[k]! := by
  have h' : k < (x ++ y).size := by rw [ByteArray.size_append]; omega
  rw [getElem!_pos (x ++ y) k h', getElem!_pos x k h, ByteArray.getElem_append_left h]

/-- A byte of the second part of a concatenation. -/
theorem getElem!_append_right (x y : ByteArray) (k : Nat) : (x ++ y)[x.size + k]! = y[k]! := by
  by_cases h : k < y.size
  · have h' : x.size + k < (x ++ y).size := by rw [ByteArray.size_append]; omega
    rw [getElem!_pos (x ++ y) _ h', getElem!_pos y k h,
      ByteArray.getElem_append_right (Nat.le_add_right _ _)]
    simp
  · have h' : ¬ x.size + k < (x ++ y).size := by rw [ByteArray.size_append]; omega
    rw [getElem!_neg (x ++ y) _ h', getElem!_neg y k h]

/-- **The first element decoded from two parts** is the one decoded from the first part, when the
first part holds one element. -/
theorem decodeFields_append_zero {x y : ByteArray} (hx : x.size = 16) (n : Nat) :
    (decodeFields (x ++ y) (n + 1))[0] = (decodeFields x 1)[0] := by
  simp only [decodeFields, Vector.getElem_ofFn]
  exact ofLE128_congr (readLE_congr fun i lt => getElem!_append_left (by omega))

/-- **A later element decoded from two parts** is the one decoded from the second part. -/
theorem decodeFields_append_succ {x y : ByteArray} (hx : x.size = 16) (n i : Nat) (lt : i < n) :
    (decodeFields (x ++ y) (n + 1))[i + 1] = (decodeFields y n)[i] := by
  simp only [decodeFields, Vector.getElem_ofFn]
  refine ofLE128_congr (readLE_congr fun t _ => ?_)
  rw [show 16 * (i + 1) + t = x.size + (16 * i + t) by omega, getElem!_append_right]

/-! ### Single draws run as one vector draw -/

namespace FS

/-- Binding is associative on transcript programs. -/
theorem bind_assoc {ε α β γ : Type} (p : FS ε α) (f : α → FS ε β) (g : β → FS ε γ) :
    (p.bind f).bind g = p.bind fun a => (f a).bind g := by
  induction p with
  | pure a => rfl
  | fail e => rfl
  | absorb m k ih => simp only [bind, ih]
  | draw n k ih => simp only [bind, ih]
  | grind bits nonce k ih => simp only [bind, ih]

/-- Binding a returned value runs the continuation on it. -/
@[simp] theorem pure_bind {ε α β : Type} (a : α) (f : α → FS ε β) : (FS.pure a).bind f = f a :=
  rfl

end FS

/-- The elements decoded from two parts are those of the first part, then of the second. -/
theorem decodeFields_append_toArray {x y : ByteArray} (hx : x.size = 16) (n : Nat) :
    (decodeFields (x ++ y) (n + 1)).toArray =
      (decodeFields x 1).toArray ++ (decodeFields y n).toArray := by
  apply Array.ext
  · simp [Nat.add_comm]
  · intro i h₁ h₂
    rw [Array.getElem_append]
    split
    · obtain rfl : i = 0 := by simp at *; omega
      simpa using decodeFields_append_zero hx n
    · obtain ⟨j, rfl⟩ : ∃ j, i = j + 1 := ⟨i - 1, by simp at *; omega⟩
      simpa using decodeFields_append_succ hx n j (by simp at h₁; omega)

/-- **A squeeze for `n + 1` elements** is a squeeze for one, then a squeeze for `n`. -/
theorem squeeze_sixteen_succ (d : Duplex) (n : Nat) :
    d.squeeze (16 * (n + 1)) =
      ((d.squeeze 16).1 ++ ((d.squeeze 16).2.squeeze (16 * n)).1,
        ((d.squeeze 16).2.squeeze (16 * n)).2) := by
  by_cases zero : n = 0
  · subst zero
    simp [Duplex.squeeze, ByteArray.append_empty]
  · rw [show 16 * (n + 1) = 16 + 16 * n by omega]
    exact Duplex.squeeze_add d (by omega) (by omega)

/-- A draw that fits squeezes its bytes and decodes them. -/
theorem drawDuplex_of_fits {n : Nat} (d : Duplex) (fits : drawFits n) :
    drawDuplex n d = .ok (decodeFields (d.squeeze (16 * n)).1 n, (d.squeeze (16 * n)).2) := by
  simp [drawDuplex, fits]

/-- **Single draws in a row run as one vector draw.** On every duplex state and every record of
earlier draws, `n` single draws followed by `k` give the same result, state and record as one
draw of `n` elements followed by `k`. The vector must fit one draw (`drawFits`), as the ledger's
one node assumes.

Rust draws the Xbigint gather coefficients one call at a time, with nothing between the calls.
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:371` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/bigint.rs:388` (`RegisteredBigint::register`),
`crates/binary-jolt-verifier/src/bitz/bridge/mod.rs:61` (`draw`) -/
theorem runDuplexFrom_drawScalars_bind {β : Type} :
    ∀ (n : Nat) (k : (Fin n → F128) → FS String β) (d : Duplex) (acc : Array F128),
      drawFits n →
      FS.runDuplexFrom ((Piop.Integer.Bridge.drawScalars n).bind k) d acc =
        FS.runDuplexFrom ((drawF n).bind fun v => k fun i => v[i]) d acc
  | 0, k, d, acc, fits => by
    simp [Piop.Integer.Bridge.drawScalars, drawF, FS.bind, FS.runDuplexFrom,
      drawDuplex_of_fits d fits, Duplex.squeeze, pure]
    have empty : (decodeFields ByteArray.empty 0).toArray = #[] :=
      Array.eq_empty_of_size_eq_zero (by simp)
    rw [empty, Array.append_empty]
    congr 2
    funext i
    exact i.elim0
  | n + 1, k, d, acc, fits => by
    have one : drawFits 1 := by unfold drawFits maxChallengeBytes; omega
    have rest : drawFits n := by unfold drawFits at fits ⊢; omega
    have lhs : (Piop.Integer.Bridge.drawScalars (n + 1)).bind k = .draw 1 fun v =>
        ((Piop.Integer.Bridge.drawScalars n).bind fun r => FS.pure (Fin.cons v[0] r)).bind k :=
      rfl
    rw [lhs]
    simp only [FS.bind_assoc, FS.pure_bind]
    simp only [FS.runDuplexFrom, drawDuplex_of_fits d one]
    rw [runDuplexFrom_drawScalars_bind n _ _ _ rest]
    simp only [drawF, FS.bind, FS.runDuplexFrom, drawDuplex_of_fits _ rest,
      drawDuplex_of_fits d fits, squeeze_sixteen_succ d n, Nat.mul_one]
    have hx : (d.squeeze 16).1.size = 16 := Duplex.squeeze_size d 16
    rw [decodeFields_append_toArray hx, Array.append_assoc]
    congr 2
    funext i
    refine Fin.cases ?_ (fun j => ?_) i
    · simpa using (decodeFields_append_zero hx n).symm
    · simpa using (decodeFields_append_succ hx n j j.2).symm

end BinaryJoltQed.Verifier.Transcript
