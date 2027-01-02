//! The SHAKE family's `F` and `H` on `KeccakF` alone, for builds without the proposed epoch 2 calls: a chain or a
//! tree path loads its block buffer's fixed lanes once, and each hash then writes the whole state from registers and
//! permutes it in place.

use core::mem::MaybeUninit;

use crate::buf::Buf;
use crate::keccak::{PAD_LAST, RATE_LANES, SHAKE_PAD, State, in_x10, permute};
use crate::slh::verify::{Digits, each_digit};

/// The first two lanes of Keccak-f of `lanes`, SHAKE256's padding after them, and zero capacity, through the scratch
/// state `s`.
#[inline(always)]
fn hash<const L: usize>(s: *mut u64, lanes: [u64; L]) -> [u64; 2] {
    const { assert!(L < RATE_LANES - 1) };
    macro_rules! lanes {
        ($($k:literal)*) => {$(
            let lane = if $k < L {
                lanes[$k % L]
            } else if $k == L {
                u64::from(SHAKE_PAD)
            } else if $k == RATE_LANES - 1 {
                PAD_LAST
            } else {
                0
            };
            // SAFETY: `$k < 25`, inside the scratch state.
            unsafe { s.add($k).write_volatile(lane) };
        )*};
    }
    lanes!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
    // SAFETY: every lane was just written.
    let state = unsafe { &mut *s.cast::<State>() };
    permute(state);
    [state[0], state[1]]
}

#[inline(always)]
fn lane(block: *const u64, k: usize) -> u64 {
    // SAFETY: the callers read lanes of a block buffer.
    unsafe { block.add(k).read() }
}

#[inline(always)]
fn put(d: *mut u64, value: [u64; 2]) {
    // SAFETY: the callers pass a destination of one value.
    unsafe {
        d.write(value[0]);
        d.add(1).write(value[1]);
    }
}

/// `F` of the `F` buffer `block` into `d`.
#[inline(always)]
pub(super) fn f(block: *const u64, d: *mut u64) {
    let mut scratch = MaybeUninit::<State>::uninit();
    let s = scratch.as_mut_ptr().cast::<u64>();
    put(
        d,
        hash(s, core::array::from_fn::<_, 8, _>(|k| lane(block, k))),
    );
}

/// [`Hashes::chains`](crate::slh::verify::Hashes::chains) on the `F` buffer `block`, whose fixed lanes and each
/// chain's value stay in registers. Lane 5 holds the chain and hash words, which only the low bytes fill.
#[inline(always)]
pub(super) fn chains(block: Buf, sig: *const u64, ends: *mut u64, len: usize, digits: &Digits) {
    let [l0, l1, l2, l3, l4] = core::array::from_fn(|k| block.word(k));
    let mut scratch = MaybeUninit::<State>::uninit();
    let s = core::hint::black_box(scratch.as_mut_ptr().cast::<u64>());
    let (mut start, mut end, mut chain) = (sig, ends, 0);
    each_digit(digits, len, |_, digit| {
        let mut value = [lane(start, 0), lane(start, 1)];
        let (mut words, last) = (chain | u64::from(digit) << 56, chain | 15 << 56);
        chain += 1 << 24;
        let s = in_x10(s);
        while words != last {
            value = hash(s, [l0, l1, l2, l3, l4, words, value[0], value[1]]);
            words += 1 << 56;
        }
        put(end, value);
        (start, end) = (start.wrapping_add(2), end.wrapping_add(2));
    });
}

/// The root over `height` levels from the node in the `H` buffer `block`'s slot for bit 0 of `x`, with the siblings
/// from `auth`, into `out`. Lane 5 holds the address's last two words as [`crate::path::fold`] builds them.
#[inline(always)]
pub(super) fn fold(block: *const u64, x: u64, height: u64, auth: *const u64, out: *mut u64) {
    let [l0, l1, l2, l3, l4] = core::array::from_fn(|k| lane(block, k));
    let slot = 6 + 2 * (x & 1) as usize;
    let mut scratch = MaybeUninit::<State>::uninit();
    let s = core::hint::black_box(scratch.as_mut_ptr().cast::<u64>());
    let root = crate::path::fold(
        [lane(block, slot), lane(block, slot + 1)],
        x as u32,
        height as usize,
        |z| [lane(auth, 2 * z), lane(auth, 2 * z + 1)],
        |words, l, r| hash(s, [l0, l1, l2, l3, l4, words, l[0], l[1], r[0], r[1]]),
    );
    put(out, root);
}
