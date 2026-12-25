//! The tweakable hash on `KeccakF` and `KeccakFXor` alone, for builds without the proposed epoch 2 calls.
//!
//! `P | A` is 42 bytes: a [`Prefix`] holds lanes 0 to 3 (`P`, then the address up to the first half of its keypair)
//! and the keypair's second half, fixed for one key and address type. The address's last two words, which change
//! from call to call, are one lane `w` (as [`chain_words`] and the path fold build it): bytes 34 to 39 go in lane 4
//! above the keypair, bytes 40 and 41 in lane 5 below the first value. So a value starts two bytes into a lane, and
//! every block is built from whole-lane stores.

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::{Adrs, Types, Value, cut, t_blocks, t_words};
use crate::block::Block;
use crate::buf::Buf;
use crate::keccak::{
    KECCAK_PAD, PAD_LAST, RATE_LANES, State, absorb_block, permute_block, zero_state,
};

const PAD: u64 = KECCAK_PAD as u64;

/// Lanes 0 to 3 of `P | A` (`P`, the address's layer, tree, type and the keypair's first two bytes), then the
/// keypair's last two bytes, the low 16 bits of lane 4.
#[derive(Clone, Copy)]
struct Prefix([u64; 5]);

impl Prefix {
    /// The compressed address `layer (1) | tree (8) | type (1) | keypair (4) | word2 | word3`, big endian, after the
    /// 20-byte `P`: bytes 20 to 41 of the input.
    #[inline(always)]
    fn new(p: &Value, a: Adrs, typ: u8, keypair: u32) -> Self {
        let tree = a.tree.swap_bytes();
        let keypair = u64::from(keypair.swap_bytes());
        Self([
            p[0],
            p[1],
            p[2] | u64::from(a.layer) << 32 | tree << 40,
            tree >> 24 | u64::from(typ) << 40 | keypair << 48,
            keypair >> 16,
        ])
    }

    /// Lanes 4 and 5 below the values: the keypair's end and the address's last two words `w`.
    #[inline(always)]
    fn words(&self, w: u64) -> [u64; 2] {
        [self.0[4] | w << 16, w >> 48]
    }

    /// The fixed lanes of a one-block hash: the prefix and the last padding bit.
    #[inline(always)]
    fn block(&self) -> [u64; RATE_LANES] {
        let mut lanes = [0; RATE_LANES];
        lanes[..4].copy_from_slice(&self.0[..4]);
        lanes[RATE_LANES - 1] = PAD_LAST;
        lanes
    }

    /// Lanes 0 to 5 of `P | A` for the address's last two words `w`; lane 5 holds bytes 40 and 41 only.
    #[inline(always)]
    fn lanes(&self, w: u64) -> [u64; 6] {
        let [l4, l5] = self.words(w);
        [self.0[0], self.0[1], self.0[2], self.0[3], l4, l5]
    }
}

/// The address's last two words for chain `i`, step `j`, both below 256, so no byte swap.
#[inline(always)]
fn chain_words(i: u32, j: u32) -> u64 {
    debug_assert!(i < 256 && j < 256);
    u64::from(i) << 24 | u64::from(j) << 56
}

/// The value in three words at `at`, with the bytes above its 20 cleared.
#[inline(always)]
fn value(at: *const u64) -> Value {
    // SAFETY: the callers pass a value's three words of the signature.
    cut(unsafe { [at.read(), at.add(1).read(), at.add(2).read()] })
}

/// Path node `z` of the path at `auth`.
#[inline(always)]
fn node(auth: *const u64, z: usize) -> Value {
    value(auth.wrapping_add(3 * z))
}

/// `Th` of one value under a prefix: a chain step or a FORS leaf. Lanes 4 to 7 change; the padding byte is byte 62.
struct Th1<'a> {
    block: Block<'a, 0xF0>,
    prefix: Prefix,
}

impl<'a> Th1<'a> {
    #[inline(always)]
    fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self {
            block: Block::new(scratch, prefix.block()),
            prefix: *prefix,
        }
    }

    #[inline(always)]
    fn hash(&mut self, w: u64, x: &Value) -> Value {
        let [l4, l5] = self.prefix.words(w);
        cut(self.block.hash(|bytes| {
            bytes.u64(32, l4);
            bytes.u64(40, l5 | x[0] << 16);
            bytes.u64(48, x[0] >> 48 | x[1] << 16);
            bytes.u64(56, x[1] >> 48 | x[2] << 16 | PAD << 48);
        }))
    }
}

/// `Th` of two values: a Merkle node from its children. Lanes 4 to 10 change; the padding byte is byte 82.
struct Th2<'a> {
    block: Block<'a, 0x7F0>,
    prefix: Prefix,
}

impl<'a> Th2<'a> {
    #[inline(always)]
    fn new(scratch: &'a mut MaybeUninit<State>, prefix: &Prefix) -> Self {
        Self {
            block: Block::new(scratch, prefix.block()),
            prefix: *prefix,
        }
    }

    #[inline(always)]
    fn hash(&mut self, w: u64, left: &Value, right: &Value) -> Value {
        let [l4, l5] = self.prefix.words(w);
        cut(self.block.hash(|bytes| {
            bytes.u64(32, l4);
            bytes.u64(40, l5 | left[0] << 16);
            bytes.u64(48, left[0] >> 48 | left[1] << 16);
            bytes.u64(56, left[1] >> 48 | left[2] << 16 | right[0] << 48);
            bytes.u64(64, right[0] >> 16 | right[1] << 48);
            bytes.u64(72, right[1] >> 16 | right[2] << 48);
            bytes.u64(80, right[2] >> 16 | PAD << 16);
        }))
    }

    /// The root that `leaf`, at index `x` of its tree, and the `height` siblings of the path at `auth` ([`node`])
    /// reach; `x` carries the tree's index base above bit `height`.
    #[inline(always)]
    fn fold(&mut self, leaf: Value, x: u32, height: usize, auth: *const u64) -> Value {
        crate::path::fold(
            leaf,
            x,
            height,
            |z| node(auth, z),
            |w, left, right| self.hash(w, left, right),
        )
    }
}

/// Calls `f(i, digit)` for the first `COUNT` `BITS`-bit digits of `lanes`, little endian, most significant first
/// within a byte. Each lane's digits are reversed within their bytes once, so a digit is the low bits of a register
/// that shifts right.
#[inline(always)]
fn for_each_digit<const BITS: u32, const COUNT: usize>(
    lanes: &Value,
    mut f: impl FnMut(usize, u32),
) {
    const NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const PAIRS: u64 = 0x3333_3333_3333_3333;
    let per_lane = 64 / BITS as usize;
    let () = const { assert!((BITS == 2 || BITS == 4) && COUNT * BITS as usize <= 160) };
    for (lane, &word) in lanes.iter().enumerate().take(COUNT.div_ceil(per_lane)) {
        let word = (word >> 4) & NIBBLES | (word & NIBBLES) << 4;
        let mut word = if BITS == 2 {
            (word >> 2) & PAIRS | (word & PAIRS) << 2
        } else {
            word
        };
        for i in per_lane * lane..COUNT.min(per_lane * (lane + 1)) {
            f(i, (word & ((1 << BITS) - 1)) as u32);
            word >>= BITS;
        }
    }
}

/// `Th` of `COUNT` values in a buffer: `P | A`, the values at 20-byte steps from byte 42, then padding. Two values
/// are five lanes: an even value starts two bytes into a lane and an odd one six, and the bytes of the lane it starts
/// in that come before it are `carry`, written with it.
struct Values<const COUNT: usize> {
    base: *mut u64,
    next: *mut u64,
    carry: u64,
    odd: bool,
}

impl<const COUNT: usize> Values<COUNT> {
    const END: usize = 42 + 20 * COUNT;
    const LANES: usize = RATE_LANES * t_blocks(COUNT);

    /// Values into `buf`, of [`t_words`] words, after `P | A` for the prefix and last two address words `w`.
    #[inline(always)]
    fn new(buf: Buf, prefix: &Prefix, w: u64) -> Self {
        let base = core::hint::black_box(buf.at(0));
        let [l0, l1, l2, l3, l4, carry] = prefix.lanes(w);
        for (k, lane) in [l0, l1, l2, l3, l4].into_iter().enumerate() {
            buf.put(k, lane);
        }
        Self {
            base,
            next: base.wrapping_add(5),
            carry,
            odd: false,
        }
    }

    /// Stores the next value.
    ///
    /// # Safety
    /// Must be called at most `COUNT` times before [`Self::finish`].
    #[inline(always)]
    unsafe fn push_unchecked(&mut self, x: &Value) {
        let p = self.next;
        // SAFETY: after `k < COUNT` calls `p` is lane `(42 + 20 k) / 8`, and the value's lanes end before lane
        // `END / 8 < LANES`.
        unsafe {
            if self.odd {
                p.write(self.carry | x[0] << 48);
                p.add(1).write(x[0] >> 16 | x[1] << 48);
                p.add(2).write(x[1] >> 16 | x[2] << 48);
                self.carry = x[2] >> 16;
                self.next = p.add(3);
            } else {
                p.write(self.carry | x[0] << 16);
                p.add(1).write(x[0] >> 48 | x[1] << 16);
                self.carry = x[1] >> 48 | x[2] << 16;
                self.next = p.add(2);
            }
        }
        self.odd = !self.odd;
    }

    /// `Th` of the `COUNT` values stored.
    #[inline(always)]
    fn finish(self) -> Value {
        let end = Self::END / 8;
        assert!(self.next == self.base.wrapping_add(end));
        let mut scratch = MaybeUninit::uninit();
        let state = zero_state(&mut scratch);
        // SAFETY: the buffer holds `t_words(COUNT) > LANES` words, and `push_unchecked` wrote every lane before
        // `end`.
        unsafe {
            self.base
                .add(end)
                .write_volatile(self.carry | PAD << (8 * (Self::END % 8)));
            for k in end + 1..Self::LANES {
                self.base.add(k).write_volatile(0);
            }
            *self.base.add(Self::LANES - 1) |= PAD_LAST;
            for b in 0..t_blocks(COUNT) {
                absorb_block(
                    state,
                    &*self.base.add(RATE_LANES * b).cast::<[u64; RATE_LANES]>(),
                );
            }
        }
        cut([state[0], state[1], state[2]])
    }
}

/// `P` for the hashes of one key.
#[derive(Clone, Copy)]
pub struct Key(Value);

impl Key {
    #[inline(always)]
    pub fn new(p: &Value) -> Self {
        Self(*p)
    }
}

/// The buffers of a batch: `ENDS` words for the chain ends' `T`, `ROOTS` for the FORS roots' ([`t_words`]).
pub struct Buffers<const ENDS: usize, const ROOTS: usize> {
    ends: [u64; ENDS],
    roots: [u64; ROOTS],
}

/// The tweakable hash of a batch, over its `T` buffers.
pub struct Th<'a> {
    ends: Buf,
    roots: Buf,
    storage: PhantomData<&'a mut [u64]>,
}

impl<'a> Th<'a> {
    /// Places the buffers in `buffers` for `T` hashes of `values` chain ends and of `roots` FORS roots (zero for
    /// none).
    pub fn new<const ENDS: usize, const ROOTS: usize>(
        buffers: &'a mut MaybeUninit<Buffers<ENDS, ROOTS>>,
        values: usize,
        roots: usize,
    ) -> Self {
        assert!(ENDS == t_words(values) && (roots == 0 || ROOTS == t_words(roots)));
        let base = buffers.as_mut_ptr();
        // SAFETY: fields of `buffers`, which the hash borrows for its lifetime.
        unsafe {
            Self {
                ends: Buf::of(&raw mut (*base).ends),
                roots: Buf::of(&raw mut (*base).roots),
                storage: PhantomData,
            }
        }
    }

    /// The root that a one-time signature reaches: the `V` chains of `2^BITS` values whose starts are the words at `starts`
    /// walk from the digits of `digits` to their ends under the address `a` (the leaf `a.keypair` of its tree), the
    /// ends hash to the leaf, and the leaf folds over `height` levels with the path at `auth`.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the address, types, digits and signature fields of one key"
    )]
    pub fn wots<const BITS: u32, const V: usize, const IB: usize>(
        &self,
        key: &Key,
        a: Adrs,
        t: Types,
        digits: &Value,
        starts: *const u64,
        height: usize,
        auth: *const u64,
    ) -> Value {
        let mut scratch = MaybeUninit::uninit();
        let mut ends = Values::<V>::new(self.ends, &Prefix::new(&key.0, a, t.pk, a.keypair), 0);
        {
            let mut chain = Th1::new(&mut scratch, &Prefix::new(&key.0, a, t.chain, a.keypair));
            let last = (1 << BITS) - 1;
            let mut start = starts;
            for_each_digit::<BITS, V>(digits, |i, digit| {
                let mut end = value(start);
                start = start.wrapping_add(3);
                let mut words = chain_words(i as u32, digit);
                for _ in digit..last {
                    end = chain.hash(words, &end);
                    words += 1 << 56;
                }
                // SAFETY: `for_each_digit::<BITS, V>` calls this `V` times.
                unsafe { ends.push_unchecked(&end) };
            });
        }
        let leaf = ends.finish();
        let mut node = Th2::new(&mut scratch, &Prefix::new(&key.0, a, t.tree, 0));
        node.fold(leaf, a.keypair, height, auth)
    }

    /// The FORS key that `K` openings at `openings` (a secret and `HEIGHT` path nodes each) reach for the leaves
    /// `leaves` (tree `c`'s leaf index in its low `HEIGHT` bits, `c` above), under the address `a` with the tree and
    /// roots types `tree` and `roots`.
    #[inline(always)]
    pub fn fors<const K: usize, const HEIGHT: usize, const IB: usize>(
        &self,
        key: &Key,
        a: Adrs,
        [tree, roots]: [u8; 2],
        leaves: &[u32; K],
        openings: *const u64,
    ) -> Value {
        let prefix = Prefix::new(&key.0, a, tree, a.keypair);
        let (mut leaf_lanes, mut node_lanes) = (MaybeUninit::uninit(), MaybeUninit::uninit());
        let mut secret = Th1::new(&mut leaf_lanes, &prefix);
        let mut node = Th2::new(&mut node_lanes, &prefix);
        let mut values = Values::<K>::new(self.roots, &Prefix::new(&key.0, a, roots, a.keypair), 0);
        let mut opening = openings;
        for &x in leaves {
            let leaf = secret.hash(u64::from(x.swap_bytes()) << 32, &value(opening));
            let root = node.fold(leaf, x, HEIGHT, opening.wrapping_add(3));
            // SAFETY: `leaves` has `K` entries.
            unsafe { values.push_unchecked(&root) };
            opening = opening.wrapping_add(3 * (1 + HEIGHT));
        }
        values.finish()
    }

    /// The first 20 bytes of `Th(P, a, signed ‖ BE32(counter))` for the address type `typ`, in three words.
    #[inline(always)]
    pub fn encoding(&self, key: &Key, a: Adrs, typ: u8, signed: &Value, counter: u32) -> Value {
        let p = Prefix::new(&key.0, a, typ, a.keypair).lanes(0);
        let counter = u64::from(counter);
        let mut encoding = MaybeUninit::uninit();
        let encoding = permute_block(
            &mut encoding,
            [
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                p[5] | signed[0] << 16,
                signed[0] >> 48 | signed[1] << 16,
                signed[1] >> 48 | signed[2] << 16 | counter << 48,
                counter >> 16 | PAD << 16,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                PAD_LAST,
            ],
        );
        cut([encoding[0], encoding[1], encoding[2]])
    }
}
