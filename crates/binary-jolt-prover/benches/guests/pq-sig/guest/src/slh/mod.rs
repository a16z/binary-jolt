//! Batch SLH-DSA verification (FIPS 205, pure, empty context).
//!
//! Public input holds a little-endian `u64` count `c`, `c` claims `vk | message` with 32-byte messages, and
//! [`crate::END`]. Untrusted advice holds `c` signatures in claim order, padded to 8 bytes if needed, and
//! [`crate::END`]. A batch verifier returns Keccak-256 of the count and claims if every signature verifies.

pub mod sha2;
pub mod shake;
mod verify;

use self::sha2::{Sha2_128f, Sha2_128s, Sha2_192f, Sha2_192s, Sha2_256f, Sha2_256s};
use self::shake::Shake128s;
use crate::keccak::{Input, keccak256_prefix};

pub const MESSAGE_LEN: usize = 32;

/// The claim digest if `verify(claims, vk, message, advice, sig)`, given byte offsets, holds for every claim.
fn batch(
    claims: &Input<'_>,
    advice: &Input<'_>,
    vk_len: usize,
    sig_len: usize,
    mut verify: impl FnMut(&Input<'_>, usize, usize, &Input<'_>, usize) -> bool,
) -> Option<[u8; 32]> {
    if claims.len() < 8 {
        return None;
    }
    let count = usize::try_from(claims.lane(0)).ok()?;
    let claim = vk_len + MESSAGE_LEN;
    let claims_end = count.checked_mul(claim)?.checked_add(8)?;
    crate::check_end(claims, claims_end.div_ceil(8))?;
    let advice_end = count.checked_mul(sig_len)?;
    crate::check_end(advice, advice_end.div_ceil(8))?;
    for k in 0..count {
        let vk = 8 + claim * k;
        if !verify(claims, vk, vk + vk_len, advice, sig_len * k) {
            return None;
        }
    }
    Some(keccak256_prefix(claims, claims_end))
}

macro_rules! batch_fns {
    ($($name:ident $set:path),* $(,)?) => {$(
        #[doc = concat!("[`", stringify!($set), "`] with [`verify::verify_batch`].")]
        pub fn $name(claims: &Input<'_>, advice: &Input<'_>) -> Option<[u8; 32]> {
            verify::verify_batch::<$set>(claims, advice)
        }
    )*};
}

batch_fns!(
    verify_batch_shake_128s Shake128s,
    verify_batch_sha2_128s Sha2_128s,
    verify_batch_sha2_128f Sha2_128f,
    verify_batch_sha2_192s Sha2_192s,
    verify_batch_sha2_192f Sha2_192f,
    verify_batch_sha2_256s Sha2_256s,
    verify_batch_sha2_256f Sha2_256f,
);
