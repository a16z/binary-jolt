import BinaryJoltQed.Piop.Composition.Full.Interface.Addon.SingleDraws
import BinaryJoltQed.Piop.Integer.Defs.PrimeSampler

/-!
# The prime sampler's draws against one squeeze of the raw draws

Rust's prime sampler draws one field element at a time, as many as its rejection loops need. The
spec draws all `Integer.rawDrawCap` raw values as one challenge (`Integer.RawDraws`), and the
ledger prices that challenge with one node. This file states how the two readings meet on the
duplex. `primeDrawsOneSqueeze` (`Addon/SqueezePrefix.lean`) proves it.

By `runDuplexFrom_drawScalars_bind_squeeze`, `k` single draws in a row are one squeeze of
`16 k` bytes. What remains is that those `k` elements are the first `k` entries of the spec's
one squeeze of `16 * rawDrawCap` bytes (`PrimeDrawsOneSqueeze`).

The statement is about the values only. The duplex state after `k` single draws is the state
after `16 k` bytes, not after `16 * rawDrawCap`. So the two readings leave different transcript
states for the draws that follow, unless the sampler reads every raw value.

## Main definitions

* `PrimeDrawsOneSqueeze`: the sampler's first `k` draws are a prefix of one squeeze.
-/

namespace BinaryJoltQed.Verifier.Transcript

/-- **The sampler's single draws are a prefix of one squeeze of the raw draws.** From every
duplex state `d`, and for every count `k` up to the cap, the `k` elements of a squeeze of
`16 k` bytes are the first `k` of the `rawDrawCap` elements of a squeeze of `16 * rawDrawCap`
bytes.

Read `decodeFields out n` as the `n` field elements in the bytes `out`, 16 bytes each. Rust reads
each element as its raw 128 bits, which is how `Integer.RawDraws` reads it. The premise
`inside` says that the sampler never draws more than the cap.

`primeDrawsOneSqueeze` (`Addon/SqueezePrefix.lean`) proves it.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:35` (`TranscriptSqueeze::squeeze`),
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs:73` (`Draws::draw_bits`),
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs:251` (`bind_prime`) -/
def PrimeDrawsOneSqueeze : Prop :=
  ∀ (d : Duplex) (k : ℕ) (inside : k ≤ Piop.Integer.rawDrawCap) (i : Fin k),
    (decodeFields (d.squeeze (16 * k)).1 k)[i] =
      (decodeFields (d.squeeze (16 * Piop.Integer.rawDrawCap)).1
        Piop.Integer.rawDrawCap)[Fin.castLE inside i]

end BinaryJoltQed.Verifier.Transcript
