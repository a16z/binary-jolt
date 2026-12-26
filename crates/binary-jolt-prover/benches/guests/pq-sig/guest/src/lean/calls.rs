//! The tweakable hash on the proposed epoch 2 calls (`projected-calls`).
//!
//! A block buffer holds the 42 bytes of `P | A` from byte 6, so that its first value starts at byte 48, a word
//! boundary, where a block hash `[6, 3]` of the buffer writes its digest. The digest's three words run four bytes past
//! a value: a chain step rewrites the padding after the value before each call, and a chain end with an odd index,
//! which starts four bytes into a word of the `T` buffer, moves in five 4-byte loads and stores.
//!
//! A Merkle node takes two buffers. In the first `P | A` starts at byte 6 and the left child at byte 48; in the
//! second it starts at byte 2 and the right child at byte 64, which a block hash `[2, 3]` reads. Each level hashes
//! the buffer whose aligned slot holds the node and writes the parent to the aligned slot of the buffer that the
//! next index bit selects; the sibling goes to the other slot, four bytes into a word. A path node in node form
//! moves into a sibling slot with four-byte and eight-byte stores.

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use super::{Adrs, Types, Value, cut, t_blocks, t_words};
use crate::buf::{Buf, ZERO, move20};
use crate::calls::{call_a_b, call_a_d};

/// Words of a one-block buffer.
const BLOCK_WORDS: usize = 18;
/// The first value byte of a buffer with `P | A` from byte 6, and its padding byte for one value.
const X: usize = 48;
const PAD_ONE: usize = X + 20;
/// The low bytes of the address's last two words in such a buffer, big endian: the chain index or tree height, and
/// the hash address or tree index.
const WORD2: usize = 43;
const WORD3: usize = 47;
/// The last byte of a block read at byte offset 6.
const LAST: usize = 6 + 135;

/// The node buffers: the first at word 0, the second (`P | A` from byte 2) at word [`SECOND`], so that the second's
/// right slot is 256 bytes after the first's left slot.
const SECOND: usize = 30;
const NODE_WORDS: usize = SECOND + BLOCK_WORDS;
const RIGHT: usize = 64;
const _: () = assert!(8 * SECOND + RIGHT == X + 256);

/// An address's fields, each in the byte order it has in a buffer: the layer, the tree and the keypair.
#[derive(Clone, Copy)]
struct Fields {
    layer: u64,
    tree: u64,
    keypair: u64,
}

impl Fields {
    #[inline(always)]
    fn new(a: Adrs) -> Self {
        Self {
            layer: a.layer.into(),
            tree: a.tree.swap_bytes(),
            keypair: a.keypair.swap_bytes().into(),
        }
    }
}

/// `P` as the first words of a buffer with `P | A` from byte 6, and from byte 2; the last word of each holds the
/// bytes of `P` only.
#[derive(Clone, Copy)]
pub struct Key {
    six: [u64; 4],
    two: [u64; 3],
}

impl Key {
    #[inline(always)]
    pub fn new(p: &Value) -> Self {
        Self {
            six: [
                p[0] << 48,
                p[0] >> 16 | p[1] << 48,
                p[1] >> 16 | p[2] << 48,
                p[2] >> 16,
            ],
            two: [p[0] << 16, p[0] >> 48 | p[1] << 16, p[1] >> 48 | p[2] << 16],
        }
    }

    /// Writes `P | A` from byte 6: `layer (1) | tree (8) | type (1) | keypair (4) | 0 (4) | 0 (4)`, big endian.
    #[inline(always)]
    fn six(&self, buf: Buf, a: Fields, typ: u8) {
        buf.put(0, self.six[0]);
        buf.put(1, self.six[1]);
        buf.put(2, self.six[2]);
        buf.put(3, self.six[3] | a.layer << 16 | a.tree << 24);
        buf.put(4, a.tree >> 40 | u64::from(typ) << 24 | a.keypair << 32);
        buf.put(5, 0);
    }

    /// Writes `P | A` from byte 2, and zero to the four bytes after it.
    #[inline(always)]
    fn two(&self, buf: Buf, a: Fields, typ: u8) {
        buf.put(0, self.two[0]);
        buf.put(1, self.two[1]);
        buf.put(2, self.two[2] | a.layer << 48 | a.tree << 56);
        buf.put(3, a.tree >> 8 | u64::from(typ) << 56);
        buf.put(4, a.keypair);
        buf.put(5, 0);
    }

    /// Writes both node buffers' `P | A` for the address `a` of type `typ`.
    #[inline(always)]
    fn nodes(&self, nodes: Buf, a: Fields, typ: u8) {
        self.six(nodes, a, typ);
        self.two(second(nodes), a, typ);
    }
}

/// The second node buffer.
#[inline(always)]
fn second(nodes: Buf) -> Buf {
    Buf::of(nodes.at(SECOND).cast::<[u64; BLOCK_WORDS]>())
}

/// The slot that a node with index bit `bit` takes: the first buffer's left slot or the second's right slot.
#[inline(always)]
fn slot(nodes: Buf, bit: u64) -> *mut u64 {
    nodes.at(X / 8 + (bit & 1) as usize * 32)
}

/// Writes the padding of a buffer whose message ends at byte `end` and whose last block ends at byte `last`, and
/// zero between them.
fn pad(buf: Buf, end: usize, last: usize, words: usize) {
    for k in end / 8..words {
        buf.put(k, 0);
    }
    buf.put_byte(end, 0x01);
    buf.put_byte(last, 0x80);
}

/// Writes the fixed bytes of a one-value buffer and of the node buffers.
fn prepare(one: Buf, nodes: Buf) {
    pad(one, PAD_ONE, LAST, BLOCK_WORDS);
    pad(nodes, X + 40, LAST, BLOCK_WORDS);
    pad(second(nodes), RIGHT + 20, LAST - 4, BLOCK_WORDS);
}

/// Writes the fixed bytes of the `T` buffer of `count` values.
fn prepare_t(t: Buf, count: usize) {
    pad(
        t,
        X + 20 * count,
        6 + 136 * t_blocks(count) - 1,
        t_words(count),
    );
}

/// `T` of the `count` values of `t` into `out`, through the state buffer `state`. A value with an even index writes
/// four bytes past its end, so the padding byte after the last is written again.
#[inline(never)]
fn t_hash(t: Buf, count: usize, state: Buf, out: *mut u64) {
    t.put_u32(X + 20 * count, 0x01);
    // SAFETY: `t` is the initialized `T` buffer of `count` values, `state` holds 25 words, and `out` takes three.
    unsafe {
        call_a_d!(copy_25, ZERO.as_ptr(), state.at(0));
        for k in 0..t_blocks(count) {
            call_a_b!(keccak_absorb_6, state.at(0), t.at(17 * k));
        }
        call_a_d!(copy_3, state.at(0), out);
    }
}

/// Chain steps `from..=last` on the one-value buffer `one`: each writes its step to the address and the padding, and
/// hashes the value in place; the last writes the chain end to `end`.
#[inline(always)]
fn steps(one: Buf, from: u32, last: u32, end: *mut u64) {
    debug_assert!(from <= last && last < 256);
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: each call reads and writes only its ports and changes no register but `ra`, and the loop writes only
    // the step byte and the padding word of `one`.
    unsafe {
        core::arch::asm!(
            "beq {j}, {last}, 2f",
            "1:",
            "sb {j}, {word3}(a0)",
            "sw {pad}, {pad_one}(a0)",
            "jal ra, {f}",
            "addi {j}, {j}, 1",
            "bne {j}, {last}, 1b",
            "2:",
            "sb {last}, {word3}(a0)",
            "sw {pad}, {pad_one}(a0)",
            "mv a2, {end}",
            "jal ra, {f}",
            f = sym crate::calls::keccak_block_6_3,
            word3 = const WORD3,
            pad_one = const PAD_ONE,
            j = inout(reg) u64::from(from) => _,
            last = in(reg) u64::from(last),
            pad = in(reg) 1u64,
            end = in(reg) end,
            in("a0") one.at(0),
            inout("a2") one.at(X / 8) => _,
            out("ra") _,
        );
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    for j in from..=last {
        one.put_byte(WORD3, j as u8);
        one.put_u32(PAD_ONE, 0x01);
        // SAFETY: `one` is the initialized one-value buffer, and `end` takes three words.
        unsafe {
            call_a_d!(
                keccak_block_6_3,
                one.at(0),
                if j == last { end } else { one.at(X / 8) }
            );
        }
    }
}

/// The ends of `V` chains of `2^BITS` values into the `T` buffer `ends`: chain `i` starts at the value at word `3 i`
/// of `sig` and walks from its digit, the `i`-th `BITS`-bit digit of `digits` (little endian, most significant first
/// within a byte), to the last value. `one` holds the chain address with chain index zero.
#[inline(never)]
fn chains<const BITS: u32, const V: usize>(one: Buf, ends: Buf, digits: Value, sig: *const u64) {
    const NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    const PAIRS: u64 = 0x3333_3333_3333_3333;
    let () = const {
        assert!((BITS == 2 || BITS == 4) && V * BITS as usize <= 160 && V.is_multiple_of(2))
    };
    let per_lane = 64 / BITS as usize;
    let last = (1 << BITS) - 2;
    let x = one.at(X / 8);
    let (mut word, mut start) = (0, sig);
    for i in 0..V {
        if i % per_lane == 0 {
            let lane = digits[i / per_lane];
            let lane = (lane >> 4) & NIBBLES | (lane & NIBBLES) << 4;
            word = if BITS == 2 {
                (lane >> 2) & PAIRS | (lane & PAIRS) << 2
            } else {
                lane
            };
        }
        let digit = (word & ((1 << BITS) - 1)) as u32;
        word >>= BITS;
        let end = ends.byte_at(X + 20 * i);
        let even = i % 2 == 0;
        if digit > last {
            if even {
                // SAFETY: the chain's value at `start` has three words, and an even end is aligned with room for
                // three.
                unsafe { call_a_d!(copy_3, start, end.cast()) };
            } else {
                move20(start.cast(), end);
            }
        } else {
            // SAFETY: the chain's value at `start` has three words, and `x` is the value field of `one`.
            unsafe { call_a_d!(copy_3, start, x) };
            one.put_byte(WORD2, i as u8);
            if even {
                steps(one, digit, last, end.cast());
            } else {
                steps(one, digit, last, x);
                move20(x.cast(), end);
            }
        }
        start = start.wrapping_add(3);
    }
}

/// The root over `height` levels (at least 2) from the node in the slot ([`slot`]) of bit 0 of `x`, with the
/// siblings from `auth` in node form, written to `out`. The tree index takes `IB` bytes from level 1 up; above them
/// both buffers' index words are zero.
#[inline(always)]
fn fold<const IB: usize>(nodes: Buf, x: u64, height: u64, auth: *const u64, out: *mut u64) {
    debug_assert!(height >= 2 && (1..=4).contains(&IB));
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: each call reads and writes only its ports and changes no register but `ra`; the loop writes the
    // sibling slots, the second buffer's padding word and the height and index bytes, all inside the node buffers.
    // Offsets are from the first buffer's left slot: its right slot at 20, height byte at -5 and index bytes at -4 to
    // -1; the second buffer at 192, its left slot at 236, padding at 276, height byte at 231 and index bytes at 232 to
    // 235, its right slot at 256.
    unsafe {
        core::arch::asm!(
            "andi {t}, {x}, 1",
            "bnez {t}, 20f",
            "addi a0, {l}, -48",
            "10:",
            "lw {t}, 0({auth})",
            "sw {t}, 20({l})",
            "ld {t}, 8({auth})",
            "sd {t}, 24({l})",
            "ld {t}, 16({auth})",
            "sd {t}, 32({l})",
            "addi {auth}, {auth}, 24",
            "srli {x}, {x}, 1",
            "sb {level}, -5({l})",
            "sb {x}, -1({l})",
            ".if {ib} > 1",
            "srli {t}, {x}, 8",
            "sb {t}, -2({l})",
            ".endif",
            ".if {ib} > 2",
            "srli {t}, {x}, 16",
            "sb {t}, -3({l})",
            ".endif",
            ".if {ib} > 3",
            "srli {t}, {x}, 24",
            "sb {t}, -4({l})",
            ".endif",
            "beq {level}, {height}, 11f",
            "addi {level}, {level}, 1",
            "andi {t}, {x}, 1",
            "bnez {t}, 12f",
            "mv a2, {l}",
            "jal ra, {f6}",
            "j 10b",
            "12:",
            "addi a2, {l}, 256",
            "jal ra, {f6}",
            "addi a0, {l}, 192",
            "j 21f",
            "11:",
            "mv a2, {out}",
            "jal ra, {f6}",
            "j 30f",
            "20:",
            "addi a0, {l}, 192",
            "21:",
            "lw {t}, 0({auth})",
            "sw {t}, 236({l})",
            "ld {t}, 8({auth})",
            "sd {t}, 240({l})",
            "ld {t}, 16({auth})",
            "sd {t}, 248({l})",
            "sw {pad}, 276({l})",
            "addi {auth}, {auth}, 24",
            "srli {x}, {x}, 1",
            "sb {level}, 231({l})",
            "sb {x}, 235({l})",
            ".if {ib} > 1",
            "srli {t}, {x}, 8",
            "sb {t}, 234({l})",
            ".endif",
            ".if {ib} > 2",
            "srli {t}, {x}, 16",
            "sb {t}, 233({l})",
            ".endif",
            ".if {ib} > 3",
            "srli {t}, {x}, 24",
            "sb {t}, 232({l})",
            ".endif",
            "beq {level}, {height}, 22f",
            "addi {level}, {level}, 1",
            "andi {t}, {x}, 1",
            "bnez {t}, 23f",
            "mv a2, {l}",
            "jal ra, {f2}",
            "addi a0, {l}, -48",
            "j 10b",
            "23:",
            "addi a2, {l}, 256",
            "jal ra, {f2}",
            "j 21b",
            "22:",
            "mv a2, {out}",
            "jal ra, {f2}",
            "30:",
            f6 = sym crate::calls::keccak_block_6_3,
            f2 = sym crate::calls::keccak_block_2_3,
            ib = const IB,
            l = in(reg) nodes.at(X / 8),
            height = in(reg) height,
            out = in(reg) out,
            pad = in(reg) 1u64,
            auth = inout(reg) auth => _,
            x = inout(reg) x => _,
            level = inout(reg) 1u64 => _,
            t = out(reg) _,
            out("a0") _,
            out("a2") _,
            out("ra") _,
        );
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        let r = second(nodes);
        let (mut x, mut auth) = (x, auth);
        for level in 1..=height {
            let right = x & 1 == 1;
            x >>= 1;
            let (buf, sibling, at) = if right {
                (r, 44, WORD2 - 4)
            } else {
                (nodes, X + 20, WORD2)
            };
            // SAFETY: `auth` holds this level's node in three words.
            let words = unsafe { [auth.read(), auth.add(1).read(), auth.add(2).read()] };
            buf.put_u32(sibling, words[0] as u32);
            buf.put((sibling + 4) / 8, words[1]);
            buf.put((sibling + 12) / 8, words[2]);
            buf.put_byte(at, level as u8);
            for k in 0..IB {
                buf.put_byte(at + 4 - k, (x >> (8 * k)) as u8);
            }
            let d = if level == height { out } else { slot(nodes, x) };
            // SAFETY: the call reads the 18 words of the selected buffer and writes three words at `d`, which is `out`
            // or a slot of `nodes`. Each byte it reads has been written. First buffer: `Key::nodes` wrote bytes 0 to
            // 47 (`P | A`) and this level wrote the height and index bytes; the caller (a leaf) or the previous call
            // (a digest, through byte 71) wrote the current node at 48 to 67; this level wrote the sibling at 68 to
            // 87; `prepare` wrote the padding at 88 to 143. Second buffer: `Key::nodes` wrote bytes 0 to 43 and this
            // level the height and index bytes; this level wrote the sibling at 44 to 63; the caller or the previous
            // call wrote the current node at 64 to 83 and, with its third word, over the padding word at 84 to 87,
            // which `put_u32` restores; `prepare` wrote the padding at 88 to 143. The unselected buffer may hold
            // unwritten words, and the call does not read it.
            unsafe {
                if right {
                    r.put_u32(RIGHT + 20, 0x01);
                    call_a_d!(keccak_block_2_3, r.at(0), d);
                } else {
                    call_a_d!(keccak_block_6_3, nodes.at(0), d);
                }
            }
            auth = auth.wrapping_add(3);
        }
    }
}

/// The encoding buffer's counter and padding bytes, after the signed value at byte 48.
const COUNTER: usize = X + 20;
const ENCODING_END: usize = COUNTER + 4;

/// The buffers of a batch: `ENDS` words for the chain ends' `T`, `ROOTS` for the FORS roots' ([`t_words`]).
pub struct Buffers<const ENDS: usize, const ROOTS: usize> {
    one: [u64; BLOCK_WORDS],
    encoding: [u64; BLOCK_WORDS],
    nodes: [u64; NODE_WORDS],
    ends: [u64; ENDS],
    roots: [u64; ROOTS],
    state: [u64; 25],
    out: [u64; 3],
}

/// The tweakable hash of a batch, over its buffers with the bytes that stay fixed written.
pub struct Th<'a> {
    one: Buf,
    encoding: Buf,
    nodes: Buf,
    ends: Buf,
    roots: Buf,
    state: Buf,
    out: Buf,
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
        let th = unsafe {
            Self {
                one: Buf::of(&raw mut (*base).one),
                encoding: Buf::of(&raw mut (*base).encoding),
                nodes: Buf::of(&raw mut (*base).nodes),
                ends: Buf::of(&raw mut (*base).ends),
                roots: Buf::of(&raw mut (*base).roots),
                state: Buf::of(&raw mut (*base).state),
                out: Buf::of(&raw mut (*base).out),
                storage: PhantomData,
            }
        };
        prepare(th.one, th.nodes);
        pad(th.encoding, ENCODING_END, LAST, BLOCK_WORDS);
        prepare_t(th.ends, values);
        if roots > 0 {
            prepare_t(th.roots, roots);
        }
        th
    }

    #[inline(always)]
    fn out(&self) -> Value {
        cut([self.out.word(0), self.out.word(1), self.out.word(2)])
    }

    /// The root that a one-time signature reaches: the `V` chains of `2^BITS` values whose starts are the words at `starts`
    /// walk from the digits of `digits` to their ends under the address `a` (the leaf `a.keypair` of its tree), the
    /// ends hash to the leaf, and the leaf folds over `height` levels with the path at `auth`, whose tree index takes
    /// `IB` bytes from level 1 up.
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
        let fields = Fields::new(a);
        key.six(self.one, fields, t.chain);
        key.six(self.ends, fields, t.pk);
        key.nodes(self.nodes, Fields::new(Adrs { keypair: 0, ..a }), t.tree);
        chains::<BITS, V>(self.one, self.ends, *digits, starts);
        let x = u64::from(a.keypair);
        t_hash(self.ends, V, self.state, slot(self.nodes, x));
        fold::<IB>(self.nodes, x, height as u64, auth, self.out.at(0));
        self.out()
    }

    /// The FORS key that `K` openings at `openings` (a secret and `HEIGHT` path nodes each) reach for the leaves
    /// `leaves` (tree `c`'s leaf index in its low `HEIGHT` bits, `c` above), under the address `a` with the tree and
    /// roots types `tree` and `roots`. A tree index takes `IB` bytes from level 1 up.
    #[inline(always)]
    pub fn fors<const K: usize, const HEIGHT: usize, const IB: usize>(
        &self,
        key: &Key,
        a: Adrs,
        [tree, roots]: [u8; 2],
        leaves: &[u32; K],
        openings: *const u64,
    ) -> Value {
        let fields = Fields::new(a);
        key.six(self.one, fields, tree);
        key.nodes(self.nodes, fields, tree);
        key.six(self.roots, fields, roots);
        let secret = self.one.at(X / 8);
        let mut opening = openings;
        for (c, &x) in leaves.iter().enumerate() {
            self.one.put_byte(WORD3, x as u8);
            self.one.put_byte(WORD3 - 1, (x >> 8) as u8);
            // SAFETY: the opening's secret has three words, `secret` is the value field of `one`, and the slot of
            // `nodes` takes three words.
            unsafe {
                call_a_d!(copy_3, opening, secret);
                self.one.put_u32(X + 20, 0x01);
                call_a_d!(keccak_block_6_3, self.one.at(0), slot(self.nodes, x.into()));
            }
            let root = self.roots.byte_at(X + 20 * c);
            let auth = opening.wrapping_add(3);
            if c % 2 == 0 {
                fold::<IB>(self.nodes, x.into(), HEIGHT as u64, auth, root.cast());
            } else {
                fold::<IB>(self.nodes, x.into(), HEIGHT as u64, auth, self.out.at(0));
                move20(self.out.at(0).cast(), root);
            }
            opening = opening.wrapping_add(3 * (1 + HEIGHT));
        }
        t_hash(self.roots, K, self.state, self.out.at(0));
        self.out()
    }

    /// The first 20 bytes of `Th(P, a, signed ‖ BE32(counter))` for the address type `typ`, in three words.
    #[inline(always)]
    pub fn encoding(&self, key: &Key, a: Adrs, typ: u8, signed: &Value, counter: u32) -> Value {
        key.six(self.encoding, Fields::new(a), typ);
        self.encoding.put(X / 8, signed[0]);
        self.encoding.put(X / 8 + 1, signed[1]);
        self.encoding.put_u32(X + 16, signed[2] as u32);
        self.encoding.put_u32(COUNTER, counter);
        // SAFETY: the encoding buffer is initialized, and `out` takes three words.
        unsafe { call_a_d!(keccak_block_6_3, self.encoding.at(0), self.out.at(0)) };
        self.out()
    }
}
