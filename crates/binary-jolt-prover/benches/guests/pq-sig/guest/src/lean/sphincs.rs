//! leanSPHINCS verification, the same function as `lean_sphincs::verify`.
//!
//! A signature is `R`, seventeen FORS openings (secret, ten path nodes), then for each layer from the bottom a
//! big-endian counter, 40 chain values and the path. The digest `Keccak-256(R | P | root | FRAME | M)` names the
//! bottom leaf and the FORS leaves; FORS recovers a key, which each layer signs in turn up to the root.

#[cfg(not(target_os = "none"))]
use lean_sphincs::SIG_SIZE;
use lean_sphincs::internals::{
    ADRS_CHAIN, ADRS_ENCODING, ADRS_FORS_ROOTS, ADRS_FORS_TREE, ADRS_TREE, ADRS_WOTS_PK, CHAIN_LEN,
    COUNTER_LEN, FORS_HEIGHT, FORS_TREES, FRAME, H, LAYER_HEIGHTS, MD_BYTES, N, TARGET_SUM, V,
};
use lean_sphincs::{MESSAGE_LEN, PUB_KEY_SIZE};

use core::mem::MaybeUninit;

#[cfg(not(target_os = "none"))]
use super::Field;
use super::layer::{Buffers as LayerBuffers, Key, Th};
use super::{Adrs, Types, Value, const_lane, const_u32, pack_three, read, same, t_words, value};
use crate::keccak::{Input, KECCAK_PAD, PAD_LAST, State, out_byte, permute_block};
#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;

pub const PK: usize = PUB_KEY_SIZE;
pub const MESSAGE: usize = MESSAGE_LEN;

const FORS: usize = 3;
const OPENING: usize = 3 * (1 + FORS_HEIGHT);
const LAYERS: usize = FORS + FORS_TREES * OPENING;
const LAYER_WORDS: [usize; 3] = [
    layer_words(LAYER_HEIGHTS[0]),
    layer_words(LAYER_HEIGHTS[1]),
    layer_words(LAYER_HEIGHTS[2]),
];
/// The lane form's words: `R`, the FORS openings, the layers.
pub const SIGNATURE_WORDS: usize = LAYERS + LAYER_WORDS[0] + LAYER_WORDS[1] + LAYER_WORDS[2];
const _: () = assert!(
    N == 20
        && CHAIN_LEN == 16
        && V == 40
        && FORS_HEIGHT == 10
        && MD_BYTES == 22
        && COUNTER_LEN == 4
        && FRAME.len() == 20
        && MESSAGE_LEN == 40
        && LAYER_HEIGHTS.len() == 3
        && LAYER_HEIGHTS[0] == 5
        && LAYER_HEIGHTS[1] == 5
        && LAYER_HEIGHTS[2] == 20
        && H - LAYER_HEIGHTS[0] <= 32
        && FORS_TREES << FORS_HEIGHT <= 1 << 16
);

const FRAME_HEAD: u64 = const_u32(&FRAME, 0) << 32;
const FRAME_L8: u64 = const_lane(&FRAME, 4);
const FRAME_L9: u64 = const_lane(&FRAME, 12);

/// A layer's words in lane form: the counter, the chain values, the path.
const fn layer_words(height: usize) -> usize {
    1 + 3 * V + 3 * height
}

/// The lane form of a signature's bytes.
#[cfg(not(target_os = "none"))]
pub fn lane_form(signature: &[u8]) -> Vec<u64> {
    let opening =
        core::iter::once(Field::Lanes(N)).chain(core::iter::repeat_n(Field::Node, FORS_HEIGHT));
    let fors = core::iter::repeat_n(opening, FORS_TREES).flatten();
    let layers = LAYER_HEIGHTS.iter().flat_map(|&height| {
        core::iter::once(Field::Lanes(COUNTER_LEN))
            .chain(core::iter::repeat_n(Field::Lanes(N), V))
            .chain(core::iter::repeat_n(Field::Node, height))
    });
    let words = super::lane_form(
        signature,
        core::iter::once(Field::Lanes(N)).chain(fors).chain(layers),
    );
    assert_eq!((signature.len(), words.len()), (SIG_SIZE, SIGNATURE_WORDS));
    words
}

const TYPES: Types = Types {
    chain: ADRS_CHAIN,
    pk: ADRS_WOTS_PK,
    tree: ADRS_TREE,
};

pub type Buffers = LayerBuffers<{ t_words(V) }, { t_words(FORS_TREES) }>;

/// The hashing of a batch.
pub struct Work<'a> {
    th: Th<'a>,
}

impl<'a> Work<'a> {
    pub fn new(buffers: &'a mut MaybeUninit<Buffers>) -> Self {
        Self {
            th: Th::new(buffers, V, FORS_TREES),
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
        let head = pack_three(&value(sig, 0), &p, &root);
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
                u64::from(KECCAK_PAD),
                PAD_LAST,
            ],
        );
        let tree = u32::from_be_bytes(core::array::from_fn(|k| out_byte(digest, MD_BYTES + k)));
        let tree = u64::from(tree) & ((1 << (H - LAYER_HEIGHTS[0])) - 1);
        let leaf = u64::from(out_byte(digest, MD_BYTES + 4)) & ((1 << LAYER_HEIGHTS[0]) - 1);
        let idx = tree << LAYER_HEIGHTS[0] | leaf;
        let key = Key::new(&p);
        let mut signed = self.fors(&key, sig, digest, idx);
        let mut at = LAYERS;
        let mut below = 0;
        for (layer, &height) in LAYER_HEIGHTS.iter().enumerate() {
            let Some(root) = self.layer(&key, sig, at, layer, idx >> below, &signed) else {
                return false;
            };
            signed = root;
            at += LAYER_WORDS[layer];
            below += height;
        }
        same(&signed, &root)
    }

    /// The FORS key that the openings reach under the bottom key of `idx`. Tree `c`'s leaf is the `FORS_HEIGHT`
    /// digest bits from bit `FORS_HEIGHT * c`, most significant first; they lie within three bytes.
    #[inline(never)]
    fn fors(&self, key: &Key, sig: &[u64; SIGNATURE_WORDS], digest: &State, idx: u64) -> Value {
        const _: () = assert!(FORS_HEIGHT + 7 <= 24);
        let leaves: [u32; FORS_TREES] = core::array::from_fn(|c| {
            let bit = FORS_HEIGHT * c;
            let window = (0..3).fold(0, |w, k| w << 8 | u32::from(out_byte(digest, bit / 8 + k)));
            (c as u32) << FORS_HEIGHT
                | window >> (24 - FORS_HEIGHT - bit % 8) & ((1 << FORS_HEIGHT) - 1)
        });
        let a = Adrs {
            layer: 0,
            tree: idx >> LAYER_HEIGHTS[0],
            keypair: (idx & ((1 << LAYER_HEIGHTS[0]) - 1)) as u32,
        };
        self.th.fors::<FORS_TREES, FORS_HEIGHT, 2>(
            key,
            a,
            [ADRS_FORS_TREE, ADRS_FORS_ROOTS],
            &leaves,
            sig[FORS..].as_ptr(),
        )
    }

    /// The root that the signature of layer `layer` at word `at`, by the key of index `e` in that layer, reaches
    /// from `signed`, or `None` if its counter is not admissible.
    #[inline(never)]
    fn layer(
        &self,
        key: &Key,
        sig: &[u64; SIGNATURE_WORDS],
        at: usize,
        layer: usize,
        e: u64,
        signed: &Value,
    ) -> Option<Value> {
        let height = LAYER_HEIGHTS[layer];
        let a = Adrs {
            layer: layer as u8,
            tree: e >> height,
            keypair: (e & ((1 << height) - 1)) as u32,
        };
        let digits = self
            .th
            .encoding(key, a, ADRS_ENCODING, signed, sig[at] as u32);
        if encoding_sum(&digits) != TARGET_SUM as u32 {
            return None;
        }
        let (chains, auth) = (sig[at + 1..].as_ptr(), sig[at + 1 + 3 * V..].as_ptr());
        Some(if height > 9 {
            self.th
                .wots::<4, V, 3>(key, a, TYPES, &digits, chains, height, auth)
        } else {
            self.th
                .wots::<4, V, 1>(key, a, TYPES, &digits, chains, height, auth)
        })
    }
}

/// Whether `sig` signs the message at byte `msg` under the public key `P | root` at byte `pk`.
pub fn verify(input: &Input<'_>, pk: usize, msg: usize, sig: &[u64; SIGNATURE_WORDS]) -> bool {
    let mut buffers = MaybeUninit::uninit();
    Work::new(&mut buffers).verify(input, pk, msg, sig)
}

/// The sum of the first 20 bytes' nibbles, via SWAR 16-bit lane accumulation (sum reaches up to 600 > 255).
#[inline(always)]
fn encoding_sum(encoding: &[u64; 3]) -> u32 {
    const LOW4: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const LOW8: u64 = 0x00FF_00FF_00FF_00FF;
    const U16S: u64 = 0x0001_0001_0001_0001;
    let pair = |w: u64| (w & LOW4) + ((w >> 4) & LOW4);
    let acc = pair(encoding[0]) + pair(encoding[1]) + pair(encoding[2] & 0xFFFF_FFFF);
    let wide = (acc & LOW8) + ((acc >> 8) & LOW8);
    (wide.wrapping_mul(U16S) >> 48) as u32
}
