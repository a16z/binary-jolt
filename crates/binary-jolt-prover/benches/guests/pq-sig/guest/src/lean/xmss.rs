//! leanXMSS verification, the same function as `lean_xmss::verify`.
//!
//! A signature is `e (BE32) | R | v chain values | 32 path nodes`. The message digest is
//! `Keccak-256(R | P | root | FRAME | M | BE32(e))`; its first 20 bytes are `v` two-bit digits, most significant
//! first in a byte, which must sum to `T`. Each chain walks from its digit to `w - 1`, the ends hash to the leaf, and
//! the path folds the leaf to the root.

use lean_xmss::internals::{
    ADRS_CHAIN, ADRS_TREE, ADRS_WOTS_PK, CHAIN_LEN, FRAME, N, RANDOMIZER_LEN, TARGET_SUM, V,
};
use lean_xmss::{LOG_LIFETIME, MESSAGE_LEN, PUB_KEY_SIZE, SIG_SIZE};

use core::mem::MaybeUninit;

#[cfg(not(target_os = "none"))]
use super::Field;
use super::layer::{Buffers as LayerBuffers, Key, Th};
use super::{Adrs, Types, const_lane, const_u32, pack_three, read, same, t_words, value};
use crate::keccak::{Input, KECCAK_PAD, PAD_LAST, State, permute_block};
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

pub const PK: usize = PUB_KEY_SIZE;
pub const MESSAGE: usize = MESSAGE_LEN;

/// The lane form's words: `e`, `R`, the chain values, the path.
pub const SIGNATURE_WORDS: usize = 1 + 3 + 3 * V + 3 * LOG_LIFETIME;
const R: usize = 1;
const CHAINS: usize = 4;
const PATH: usize = CHAINS + 3 * V;
const _: () = assert!(
    N == 20
        && CHAIN_LEN == 4
        && V == 80
        && FRAME.len() == 20
        && MESSAGE_LEN == 40
        && 4 + RANDOMIZER_LEN + (V + LOG_LIFETIME) * N == SIG_SIZE
);

const FRAME_HEAD: u64 = const_u32(&FRAME, 0) << 32;
const FRAME_L8: u64 = const_lane(&FRAME, 4);
const FRAME_L9: u64 = const_lane(&FRAME, 12);

/// The lane form of a signature's bytes.
#[cfg(not(target_os = "none"))]
pub fn lane_form(signature: &[u8]) -> Vec<u64> {
    let fields = [Field::Lanes(4), Field::Lanes(RANDOMIZER_LEN)]
        .into_iter()
        .chain(core::iter::repeat_n(Field::Lanes(N), V))
        .chain(core::iter::repeat_n(Field::Node, LOG_LIFETIME));
    super::lane_form(signature, fields)
}

const TYPES: Types = Types {
    chain: ADRS_CHAIN,
    pk: ADRS_WOTS_PK,
    tree: ADRS_TREE,
};

pub type Buffers = LayerBuffers<{ t_words(V) }, 0>;

/// The hashing of a batch.
pub struct Work<'a> {
    th: Th<'a>,
}

impl<'a> Work<'a> {
    pub fn new(buffers: &'a mut MaybeUninit<Buffers>) -> Self {
        Self {
            th: Th::new(buffers, V, 0),
        }
    }

    /// Whether `sig` signs the message at byte `msg` under the public key `P | root` at byte `pk`.
    pub fn verify(
        &self,
        input: &Input<'_>,
        pk: usize,
        msg: usize,
        sig: &[u64; SIGNATURE_WORDS],
    ) -> bool {
        if !(input.holds(pk, PK) && input.holds(msg, MESSAGE_LEN)) {
            return false;
        }
        let (p, root) = (read(input, pk), read(input, pk + N));
        let e = (sig[0] as u32).swap_bytes();
        // The lane holds BE32(e) exactly as signed, the bytes that the message digest absorbs.
        let e_be = u64::from(sig[0] as u32);
        let head = pack_three(&value(sig, R), &p, &root);
        let m = input.lanes::<5>(msg);

        let mut digest = MaybeUninit::uninit();
        let digest = permute_block(
            &mut digest,
            [
                head[0],
                head[1],
                head[2],
                head[3],
                head[4],
                head[5],
                head[6],
                head[7] | FRAME_HEAD,
                FRAME_L8,
                FRAME_L9,
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                e_be | u64::from(KECCAK_PAD) << 32,
                PAD_LAST,
            ],
        );
        if digit_sum(digest) != TARGET_SUM as u32 {
            return false;
        }
        let digits = [digest[0], digest[1], digest[2]];
        let top = self.th.wots::<2, V, 4>(
            &Key::new(&p),
            Adrs {
                layer: 0,
                tree: 0,
                keypair: e,
            },
            TYPES,
            &digits,
            sig[CHAINS..].as_ptr(),
            LOG_LIFETIME,
            sig[PATH..].as_ptr(),
        );
        same(&top, &root)
    }
}

/// Whether `sig` signs the message at byte `msg` under the public key `P | root` at byte `pk`.
pub fn verify(input: &Input<'_>, pk: usize, msg: usize, sig: &[u64; SIGNATURE_WORDS]) -> bool {
    let mut buffers = MaybeUninit::uninit();
    Work::new(&mut buffers).verify(input, pk, msg, sig)
}

/// The sum of the first 20 bytes' two-bit digits, via SWAR 8-bit lane accumulation and one byte-sum multiply.
#[inline(always)]
fn digit_sum(digest: &State) -> u32 {
    const M2: u64 = 0x3333_3333_3333_3333;
    const M4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const BYTES: u64 = 0x0101_0101_0101_0101;
    let byte_sums = |w: u64| {
        let s = (w & M2) + ((w >> 2) & M2);
        (s & M4) + ((s >> 4) & M4)
    };
    let acc = byte_sums(digest[0]) + byte_sums(digest[1]) + byte_sums(digest[2] & 0xFFFF_FFFF);
    (acc.wrapping_mul(BYTES) >> 56) as u32
}
