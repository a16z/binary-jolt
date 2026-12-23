import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.PrimeSqueeze

/-!
# The prime sampler's draws are a prefix of one squeeze

Rust's prime sampler draws one field element at a time. The spec draws all
`Integer.rawDrawCap` raw values as one challenge. This file proves `PrimeDrawsOneSqueeze`: the
sampler's first `k` elements are the first `k` elements of one squeeze of the cap.

The proof splits the long squeeze into the short one and the rest (`Duplex.squeeze_add`). The
first `16 k` bytes are those of the short squeeze, and each element reads only its own 16
bytes.

The statement is about the values only. The Lean model has typed challenges, and no statement
of the spec reads the duplex state after the sampler. Two statements read the byte stream after
it: `Integer.BitzFrontReplayRefines` and `Integer.BitzFrontReplayComplete`. They put the first
wide draw right after the sampler's last read draw, as Rust does. They feed the spec the
read draws padded by other values, so they do not use this lemma.

## Main results

* `Duplex.size_squeeze`: a squeeze of `n` bytes returns `n` bytes.
* `Duplex.squeeze_prefix_ofLE128`, `decodeFields_squeeze_prefix`: a short squeeze's elements
  start a longer squeeze.
* `primeDrawsOneSqueeze`: the proof of `PrimeDrawsOneSqueeze`.
-/

namespace BinaryJoltQed.Verifier.Transcript

namespace Duplex

/-- **A squeeze of `n` bytes returns `n` bytes.** -/
theorem size_squeeze (d : Duplex) (n : Nat) : (d.squeeze n).1.size = n := by
  unfold squeeze
  split
  · subst_vars
    rfl
  · simp [squeezeLoop_size, emptyWithCapacity_eq]

/-- **The elements of a short squeeze start a longer squeeze.** From every state `d`, element
`i` of a squeeze of `16 k` bytes is element `i` of a squeeze of `16 m` bytes, for `k ≤ m`.

Read `ofLE128 out (16 * i)` as element `i` of the bytes `out`. The premise `inside` says that
element `i` lies in the short squeeze. -/
theorem squeeze_prefix_ofLE128 (d : Duplex) {k m i : Nat} (le : k ≤ m) (inside : i < k) :
    ofLE128 (d.squeeze (16 * k)).1 (16 * i) = ofLE128 (d.squeeze (16 * m)).1 (16 * i) := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le le
  rcases Nat.eq_zero_or_pos r with zero | pos
  · subst zero
    rfl
  · rw [Nat.mul_add, squeeze_add d (by omega) (by omega)]
    refine ofLE128_congr (readLE_congr fun j lt => ?_)
    rw [getElem!_append_left (by rw [size_squeeze]; omega)]

end Duplex

/-- **The decoded elements of a short squeeze start a longer squeeze.** As
`Duplex.squeeze_prefix_ofLE128`, read through `decodeFields`. -/
theorem decodeFields_squeeze_prefix (d : Duplex) {k m : Nat} (le : k ≤ m) (i : Fin k) :
    (decodeFields (d.squeeze (16 * k)).1 k)[i] =
      (decodeFields (d.squeeze (16 * m)).1 m)[Fin.castLE le i] := by
  simp only [decodeFields, Fin.getElem_fin, Vector.getElem_ofFn, Fin.val_castLE]
  exact Duplex.squeeze_prefix_ofLE128 d le i.isLt

/-- **The sampler's single draws are a prefix of one squeeze of the raw draws.** This proves
`PrimeDrawsOneSqueeze`: from every state, the `k` elements of a squeeze of `16 k` bytes are the
first `k` of a squeeze of `16 * rawDrawCap` bytes.

It speaks of values only. No statement of the spec reads the duplex state after the sampler.
`Integer.BitzFrontReplayRefines` and `Integer.BitzFrontReplayComplete` read the byte stream
after it, and they place the next draw after the sampler's last read draw, as Rust does.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:35` (`TranscriptSqueeze::squeeze`),
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:73` (`Draws::draw_bits`) -/
theorem primeDrawsOneSqueeze : PrimeDrawsOneSqueeze := fun d _ inside i =>
  decodeFields_squeeze_prefix (m := Piop.Integer.rawDrawCap) d inside i

end BinaryJoltQed.Verifier.Transcript
