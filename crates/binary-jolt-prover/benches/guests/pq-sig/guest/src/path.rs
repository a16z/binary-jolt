//! The authentication-path fold every scheme here shares (`keccak256::path_fold`, FIPS 205 Algorithms 11 and 17).

/// Folds `node`, at index `x` of its tree, with the `height` siblings `sibling(z)` from the bottom: the node at level
/// `z + 1` is `hash(words, left, right)`, the sibling on the left where bit `z` of `x` is set.
///
/// `words` is the address's last two words, big endian, as one lane: the level, then `x >> (z + 1)`. Both schemes'
/// node addresses take this form, a FORS tree's index base above bit `height` of `x`. The index stays byte-swapped
/// in the high half of the lane: a right shift leaves each byte's low bit 16 bits below where it belongs, at the top
/// of the next byte.
#[inline(always)]
pub fn fold<V>(
    mut node: V,
    x: u32,
    height: usize,
    mut sibling: impl FnMut(usize) -> V,
    mut hash: impl FnMut(u64, &V, &V) -> V,
) -> V {
    const CARRY: u64 = 0x0080_8080_8000_0000;
    let mut index = u64::from(x.swap_bytes()) << 32;
    let mut level = 1u64 << 24;
    for z in 0..height {
        let right = index >> 56 & 1 == 1;
        let shifted = index >> 1;
        let carry = shifted & CARRY;
        index = shifted ^ carry | carry << 16;
        let words = level | index;
        level += 1u64 << 24;
        let other = sibling(z);
        node = if right {
            hash(words, &other, &node)
        } else {
            hash(words, &node, &other)
        };
    }
    node
}
