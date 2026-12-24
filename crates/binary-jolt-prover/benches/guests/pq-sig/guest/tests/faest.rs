#![expect(
    clippy::duplicate_mod,
    reason = "each parameter set compiles its own copy against module-level constants"
)]

#[path = "../src/faest/calls.rs"]
mod calls;
#[path = "../src/faest/p128.rs"]
mod p128;
#[path = "../src/faest/p128f.rs"]
mod p128f;
#[path = "../src/faest/p192.rs"]
mod p192;
#[path = "../src/faest/p192f.rs"]
mod p192f;
#[path = "../src/faest/p256.rs"]
mod p256;
#[path = "../src/faest/p256f.rs"]
mod p256f;
#[path = "../src/faest/pem128f.rs"]
mod pem128f;
#[path = "../src/faest/pem128s.rs"]
mod pem128s;
#[path = "../src/faest/pem192f.rs"]
mod pem192f;
#[path = "../src/faest/pem192s.rs"]
mod pem192s;
#[path = "../src/faest/pem256f.rs"]
mod pem256f;
#[path = "../src/faest/pem256s.rs"]
mod pem256s;

use p128::{PK as PK_128S, SIGNATURE as SIGNATURE_128S};
use p128f::{PK as PK_128F, SIGNATURE as SIGNATURE_128F};
use p192::{PK as PK_192S, SIGNATURE as SIGNATURE_192S};
use p192f::{PK as PK_192F, SIGNATURE as SIGNATURE_192F};
use p256::{PK as PK_256S, SIGNATURE as SIGNATURE_256S};
use p256f::{PK as PK_256F, SIGNATURE as SIGNATURE_256F};
use pem128f::{PK as PK_EM128F, SIGNATURE as SIGNATURE_EM128F};
use pem128s::{PK as PK_EM128S, SIGNATURE as SIGNATURE_EM128S};
use pem192f::{PK as PK_EM192F, SIGNATURE as SIGNATURE_EM192F};
use pem192s::{PK as PK_EM192S, SIGNATURE as SIGNATURE_EM192S};
use pem256f::{PK as PK_EM256F, SIGNATURE as SIGNATURE_EM256F};
use pem256s::{PK as PK_EM256S, SIGNATURE as SIGNATURE_EM256S};
use pq_sig_guest::{
    END,
    keccak::{Input, padded_words},
};

fn known_answer(
    fixture: &[u8],
    original: &[u8],
    pk: usize,
    size: usize,
    verify: fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>,
) {
    let (claim, sig) = fixture.split_at(pk + 76);
    assert_eq!(sig.len(), size);
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(claim);
    let digest = keccak256::hash(&input);
    let encode = |data: &[u8]| {
        let mut words = padded_words(data);
        words.insert(words.len() - 2, END);
        words
    };
    fn view(words: &[u64]) -> Input<'_> {
        Input::new(words, 8 * (words.len() - 2)).unwrap()
    }
    let claims = encode(&input);
    let mut advice = encode(sig);
    assert_eq!(verify(&view(&claims), &view(&advice)), Some(digest));
    advice[0] ^= 1;
    assert_eq!(verify(&view(&claims), &view(&advice)), None);

    let (second, signature) = original.split_at(pk + 76);
    assert_eq!(signature.len(), size);
    input[..8].copy_from_slice(&2u64.to_le_bytes());
    input.extend(second);
    let claims = encode(&input);
    let mut advice = encode(&[sig, signature].concat());
    assert_eq!(
        verify(&view(&claims), &view(&advice)),
        Some(keccak256::hash(&input))
    );
    advice[size / 8] ^= 1 << (8 * (size % 8));
    assert_eq!(verify(&view(&claims), &view(&advice)), None);
}

// keep: (d) faest-ref v3.1.1 and v3.0.0, including a corrupt second signature.
#[test]
fn faest_128s() {
    known_answer(
        include_bytes!("fixtures/faest/128s"),
        include_bytes!("fixtures/faest/128s-v3.0.0"),
        PK_128S,
        SIGNATURE_128S,
        p128::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-128s.
#[test]
fn faest_em128s() {
    known_answer(
        include_bytes!("fixtures/faest/em128s"),
        include_bytes!("fixtures/faest/em128s-v3.0.0"),
        PK_EM128S,
        SIGNATURE_EM128S,
        pem128s::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-128f.
#[test]
fn faest_128f() {
    known_answer(
        include_bytes!("fixtures/faest/128f"),
        include_bytes!("fixtures/faest/128f-v3.0.0"),
        PK_128F,
        SIGNATURE_128F,
        p128f::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-128f.
#[test]
fn faest_em128f() {
    known_answer(
        include_bytes!("fixtures/faest/em128f"),
        include_bytes!("fixtures/faest/em128f-v3.0.0"),
        PK_EM128F,
        SIGNATURE_EM128F,
        pem128f::verify_batch,
    );
}

// keep: (d) faest-ref v3.1.1 and v3.0.0, including a corrupt second signature.
#[test]
fn faest_192s() {
    known_answer(
        include_bytes!("fixtures/faest/192s"),
        include_bytes!("fixtures/faest/192s-v3.0.0"),
        PK_192S,
        SIGNATURE_192S,
        p192::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-192s.
#[test]
fn faest_em192s() {
    known_answer(
        include_bytes!("fixtures/faest/em192s"),
        include_bytes!("fixtures/faest/em192s-v3.0.0"),
        PK_EM192S,
        SIGNATURE_EM192S,
        pem192s::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-192f.
#[test]
fn faest_192f() {
    known_answer(
        include_bytes!("fixtures/faest/192f"),
        include_bytes!("fixtures/faest/192f-v3.0.0"),
        PK_192F,
        SIGNATURE_192F,
        p192f::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-192f.
#[test]
fn faest_em192f() {
    known_answer(
        include_bytes!("fixtures/faest/em192f"),
        include_bytes!("fixtures/faest/em192f-v3.0.0"),
        PK_EM192F,
        SIGNATURE_EM192F,
        pem192f::verify_batch,
    );
}

// keep: (d) faest-ref v3.1.1 and v3.0.0, including a corrupt second signature.
#[test]
fn faest_256s() {
    known_answer(
        include_bytes!("fixtures/faest/256s"),
        include_bytes!("fixtures/faest/256s-v3.0.0"),
        PK_256S,
        SIGNATURE_256S,
        p256::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-256s.
#[test]
fn faest_em256s() {
    known_answer(
        include_bytes!("fixtures/faest/em256s"),
        include_bytes!("fixtures/faest/em256s-v3.0.0"),
        PK_EM256S,
        SIGNATURE_EM256S,
        pem256s::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-256f.
#[test]
fn faest_256f() {
    known_answer(
        include_bytes!("fixtures/faest/256f"),
        include_bytes!("fixtures/faest/256f-v3.0.0"),
        PK_256F,
        SIGNATURE_256F,
        p256f::verify_batch,
    );
}

// keep: (c) faest-ref v3.1.1 and v3.0.0 known-answer accept and reject vectors for FAEST-EM-256f.
#[test]
fn faest_em256f() {
    known_answer(
        include_bytes!("fixtures/faest/em256f"),
        include_bytes!("fixtures/faest/em256f-v3.0.0"),
        PK_EM256F,
        SIGNATURE_EM256F,
        pem256f::verify_batch,
    );
}

fn words<const N: usize>(s: &str) -> [u64; N] {
    assert_eq!(s.len(), 16 * N);
    core::array::from_fn(|i| {
        u64::from_str_radix(&s[i * 16..i * 16 + 16], 16)
            .unwrap()
            .swap_bytes()
    })
}

type Port = unsafe extern "C" fn(*const u64, *const u64, *mut u64);

fn ref_xtime(x: u8) -> u8 {
    (x << 1) ^ if (x & 0x80) != 0 { 0x1b } else { 0 }
}

fn ref_gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut out = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            out ^= a;
        }
        a = ref_xtime(a);
        b >>= 1;
    }
    out
}

fn ref_sbox(x: u8) -> u8 {
    let mut inv = if x == 0 { 0u8 } else { 1u8 };
    if x != 0 {
        let mut base = x;
        let mut exp = 254u8;
        while exp != 0 {
            if (exp & 1) != 0 {
                inv = ref_gf_mul(inv, base);
            }
            base = ref_gf_mul(base, base);
            exp >>= 1;
        }
    }
    inv ^ inv.rotate_left(1) ^ inv.rotate_left(2) ^ inv.rotate_left(3) ^ inv.rotate_left(4) ^ 0x63
}

fn ref_aes_block(key: &[u8], block: [u8; 16]) -> [u8; 16] {
    let nk = key.len() / 4;
    let nr = nk + 6;
    let mut w = vec![[0u8; 4]; 4 * (nr + 1)];
    for i in 0..nk {
        w[i].copy_from_slice(&key[4 * i..4 * i + 4]);
    }
    let mut rcon = 1u8;
    for i in nk..4 * (nr + 1) {
        let mut tmp = w[i - 1];
        if i % nk == 0 {
            tmp = [
                ref_sbox(tmp[1]) ^ rcon,
                ref_sbox(tmp[2]),
                ref_sbox(tmp[3]),
                ref_sbox(tmp[0]),
            ];
            rcon = ref_xtime(rcon);
        } else if nk > 6 && i % nk == 4 {
            tmp = tmp.map(ref_sbox);
        }
        for b in 0..4 {
            w[i][b] = w[i - nk][b] ^ tmp[b];
        }
    }
    let add_rk = |st: &mut [u8; 16], round: usize| {
        for c in 0..4 {
            for r in 0..4 {
                st[4 * c + r] ^= w[4 * round + c][r];
            }
        }
    };
    let mut st = block;
    add_rk(&mut st, 0);
    for round in 1..=nr {
        for b in &mut st {
            *b = ref_sbox(*b);
        }
        let prev = st;
        for c in 0..4 {
            for r in 0..4 {
                st[4 * c + r] = prev[4 * ((c + r) % 4) + r];
            }
        }
        if round < nr {
            for c in 0..4 {
                let [a0, a1, a2, a3] = [st[4 * c], st[4 * c + 1], st[4 * c + 2], st[4 * c + 3]];
                st[4 * c] = ref_xtime(a0) ^ ref_xtime(a1) ^ a1 ^ a2 ^ a3;
                st[4 * c + 1] = a0 ^ ref_xtime(a1) ^ ref_xtime(a2) ^ a2 ^ a3;
                st[4 * c + 2] = a0 ^ a1 ^ ref_xtime(a2) ^ ref_xtime(a3) ^ a3;
                st[4 * c + 3] = ref_xtime(a0) ^ a0 ^ a1 ^ a2 ^ ref_xtime(a3);
            }
        }
        add_rk(&mut st, round);
    }
    st
}

fn ref_clmul(a: &[u64], b: &[u64], p: u64) -> Vec<u64> {
    let n = a.len();
    let m = b.len();
    let mut prod = vec![0u64; n + m];
    for ai in 0..64 * n {
        if (a[ai / 64] >> (ai % 64)) & 1 == 0 {
            continue;
        }
        for bi in 0..64 * m {
            if (b[bi / 64] >> (bi % 64)) & 1 != 0 {
                let k = ai + bi;
                prod[k / 64] ^= 1u64 << (k % 64);
            }
        }
    }
    for bit in (64 * n..64 * (n + m)).rev() {
        if (prod[bit / 64] >> (bit % 64)) & 1 == 0 {
            continue;
        }
        let shift = bit - 64 * n;
        for pb in 0..64 {
            if (p >> pb) & 1 != 0 {
                let k = shift + pb;
                prod[k / 64] ^= 1u64 << (k % 64);
            }
        }
    }
    prod.truncate(n);
    prod
}

fn prng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

// keep: (c) AES grid against FIPS 197 Appendix C and independent block-by-block AES, including LE32 wraps and overlaps.
#[test]
fn faest_call_aes_grid() {
    let pt: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let pt_w = words::<2>("00112233445566778899aabbccddeeff");
    let fips_cases: &[(Port, usize, &str)] = &[
        (calls::aes128_g1_2_1, 2, "69c4e0d86a7b0430d8cdb78070b4c55a"),
        (calls::aes192_g1_3_1, 3, "dda97ca4864cdfe06eaf70a0ec0d7191"),
        (calls::aes256_g1_4_1, 4, "8ea2b7ca516745bfeafc49904b496089"),
    ];
    for &(op, nw, fips_hex) in fips_cases {
        let key_bytes: Vec<u8> = (0..nw * 8).map(|i| i as u8).collect();
        let key_w: Vec<u64> = key_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect();
        let fips_w = words::<2>(fips_hex);
        let ref_out = ref_aes_block(&key_bytes, pt);
        let ref_w = [
            u64::from_le_bytes(ref_out[..8].try_into().unwrap()),
            u64::from_le_bytes(ref_out[8..].try_into().unwrap()),
        ];
        assert_eq!(ref_w, fips_w);
        let mut out = [0u64; 8];
        // SAFETY: buffers match the single-key grid shape.
        unsafe { op(key_w.as_ptr(), pt_w.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(out[..2], fips_w);
    }

    let mut s = 0x1234_5678_9abc_def1u64;
    let cases: &[(Port, usize, usize, usize, u32)] = &[
        (calls::aes128_g4_2_1, 2, 4, 2, 1),
        (calls::aes192_g4_3_1, 3, 4, 3, 1),
        (calls::aes256_g4_4_1, 4, 4, 4, 1),
        (calls::aes128_g8_9_0, 2, 8, 9, 0),
    ];
    for &(grid_op, nw, k, j, delta) in cases {
        let keys: Vec<u64> = (0..k * nw).map(|_| prng(&mut s)).collect();
        // Force both low-counter (bytes 0..3) and high-tweak (bytes 12..15) LE32 wraps across the grid.
        let ctr_u32 = [0xffff_fffeu32, 0x1122_3344, 0x5566_7788, 0xffff_fffe];
        let ctr = [
            u64::from(ctr_u32[0]) | (u64::from(ctr_u32[1]) << 32),
            u64::from(ctr_u32[2]) | (u64::from(ctr_u32[3]) << 32),
        ];
        let mut expected = vec![0u64; 2 * k * j];
        for i in 0..k {
            let mut key_bytes = Vec::with_capacity(nw * 8);
            for w in &keys[i * nw..(i + 1) * nw] {
                key_bytes.extend_from_slice(&w.to_le_bytes());
            }
            let mut c_i = ctr_u32;
            c_i[3] = c_i[3].wrapping_add(delta.wrapping_mul(i as u32));
            for t in 0..j {
                let mut blk_in = [0u8; 16];
                for lane in 0..4 {
                    blk_in[4 * lane..4 * lane + 4].copy_from_slice(&c_i[lane].to_le_bytes());
                }
                let blk_out = ref_aes_block(&key_bytes, blk_in);
                expected[2 * (i * j + t)] = u64::from_le_bytes(blk_out[..8].try_into().unwrap());
                expected[2 * (i * j + t) + 1] =
                    u64::from_le_bytes(blk_out[8..].try_into().unwrap());
                c_i[0] = c_i[0].wrapping_add(1);
            }
        }
        let mut out = vec![0x5a5a_5a5a_5a5a_5a5au64; 2 * k * j + 2];
        // SAFETY: buffers match the grid shape.
        unsafe { grid_op(keys.as_ptr(), ctr.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(&out[..2 * k * j], expected.as_slice());
        assert_eq!(&out[2 * k * j..], &[0x5a5a_5a5a_5a5a_5a5a; 2]);

        // Overlapping A == D and B inside D.
        let mut buf = vec![0u64; 2 * k * j + 2];
        buf[..k * nw].copy_from_slice(&keys);
        buf[k * nw..k * nw + 2].copy_from_slice(&ctr);
        let p = buf.as_mut_ptr();
        // SAFETY: inputs are snapshotted before D is written.
        unsafe { grid_op(p, p.add(k * nw), p) };
        assert_eq!(&buf[..2 * k * j], expected.as_slice());
    }
}

// keep: (c) pitched gather, broadcast, and bulk copy/XOR against direct slice reference, including overlaps.
#[test]
fn faest_call_gather() {
    let mut s = 0xfeed_face_cafe_beefu64;
    let cases: &[(Port, usize, usize, usize, usize, bool)] = &[
        (calls::gather_2_1_11_8, 2, 1, 11, 8, false),
        (calls::gather_2_3_4_32, 2, 3, 4, 32, false),
        (calls::gather_2_1_0_16, 2, 1, 0, 16, false),
        (calls::gather_2_1_0_16_xor, 2, 1, 0, 16, true),
        (calls::gather_1_1_1_15_xor, 1, 1, 1, 15, true),
        (calls::gather_1_1_1_64, 1, 1, 1, 64, false),
        (calls::gather_1_1_1_64_xor, 1, 1, 1, 64, true),
    ];
    for &(op, w, c, stride, l, is_xor) in cases {
        let a_span = ((l - 1) * stride + c) * w;
        let d_span = l * c * w;
        let a: Vec<u64> = (0..a_span).map(|_| prng(&mut s)).collect();
        let init: Vec<u64> = (0..d_span).map(|_| prng(&mut s)).collect();
        let mut expected = vec![0u64; d_span];
        for i in 0..l {
            for k in 0..c * w {
                let v = a[i * stride * w + k];
                expected[i * c * w + k] = if is_xor { init[i * c * w + k] ^ v } else { v };
            }
        }
        let mut dst = vec![0x3c3c_3c3c_3c3c_3c3cu64; d_span + 2];
        dst[..d_span].copy_from_slice(&init);
        // SAFETY: buffers match the declared gather shape.
        unsafe { op(a.as_ptr(), core::ptr::null(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..d_span], expected.as_slice());
        assert_eq!(&dst[d_span..], &[0x3c3c_3c3c_3c3c_3c3c; 2]);

        // Overlapping D shifted by +1 over A.
        let total = a_span.max(d_span) + 2;
        let mut buf: Vec<u64> = (0..total).map(|_| prng(&mut s)).collect();
        let snap = buf.clone();
        let mut exp_ov = snap.clone();
        for i in 0..l {
            for k in 0..c * w {
                let v = snap[i * stride * w + k];
                let d_idx = 1 + i * c * w + k;
                exp_ov[d_idx] = if is_xor { snap[d_idx] ^ v } else { v };
            }
        }
        // SAFETY: D overlaps A shifted by 1 word; all reads precede writes.
        unsafe { op(buf.as_ptr(), core::ptr::null(), buf.as_mut_ptr().add(1)) };
        assert_eq!(buf, exp_ov);
    }
}

// keep: (c) bit-matrix transpose against bit-by-bit reference, checking padding bits and overlap.
#[test]
fn faest_call_transpose() {
    let mut s = 0xa1b2_c3d4_e5f6_0719u64;
    let cases: &[(Port, usize, usize, bool)] = &[
        (calls::trans_57_192, 57, 192, false),
        (calls::trans_57_192_xor, 57, 192, true),
        (calls::trans_312_10, 312, 10, false),
        (calls::trans_1_32, 1, 32, false),
        (calls::trans_1_32_xor, 1, 32, true),
    ];
    for &(op, m, k, is_xor) in cases {
        let wa = k.div_ceil(64);
        let wd = m.div_ceil(64);
        let a: Vec<u64> = (0..m * wa).map(|_| prng(&mut s)).collect();
        // Set all padding bits in initial D to verify overwrite zeroes them and XOR preserves them.
        let init: Vec<u64> = (0..k * wd)
            .map(|_| prng(&mut s) | !0u64.wrapping_shr(1))
            .collect();
        let mut expected = if is_xor {
            init.clone()
        } else {
            vec![0u64; k * wd]
        };
        for i in 0..m {
            for j in 0..k {
                let bit = (a[i * wa + j / 64] >> (j % 64)) & 1;
                if bit != 0 {
                    expected[j * wd + i / 64] ^= 1u64 << (i % 64);
                }
            }
        }
        let mut dst = vec![0x7e7e_7e7e_7e7e_7e7eu64; k * wd + 2];
        dst[..k * wd].copy_from_slice(&init);
        // SAFETY: buffers match the declared transpose shape.
        unsafe { op(a.as_ptr(), core::ptr::null(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..k * wd], expected.as_slice());
        assert_eq!(&dst[k * wd..], &[0x7e7e_7e7e_7e7e_7e7e; 2]);

        // In-place A == D overlap.
        let mut buf: Vec<u64> = (0..(m * wa).max(k * wd)).map(|_| prng(&mut s)).collect();
        let snap = buf.clone();
        let mut exp_ip = if is_xor {
            snap[..k * wd].to_vec()
        } else {
            vec![0u64; k * wd]
        };
        for i in 0..m {
            for j in 0..k {
                let bit = (snap[i * wa + j / 64] >> (j % 64)) & 1;
                if bit != 0 {
                    exp_ip[j * wd + i / 64] ^= 1u64 << (i % 64);
                }
            }
        }
        // SAFETY: D == A overlap; reads precede writes.
        unsafe { op(buf.as_ptr(), core::ptr::null(), buf.as_mut_ptr()) };
        assert_eq!(&buf[..k * wd], exp_ip.as_slice());
    }
}

// keep: (c) GF(2) matrix multiply against bit-by-bit reference, checking dirty padding bits and overlaps.
#[test]
fn faest_call_matmul() {
    let mut s = 0x55aa_33cc_0f0f_f0f1u64;
    let cases: &[(Port, usize, usize, usize, bool)] = &[
        (calls::matmul_1_121_128, 1, 121, 128, false),
        (calls::matmul_10_21_128, 10, 21, 128, false),
        (calls::matmul_10_21_128_xor, 10, 21, 128, true),
        (calls::matmul_1_64_320, 1, 64, 320, false),
        (calls::matmul_1_57_320_xor, 1, 57, 320, true),
        (calls::matmul_4_5_13, 4, 5, 13, false),
        (calls::matmul_4_5_13_xor, 4, 5, 13, true),
        (calls::matmul_12_8_1152, 12, 8, 1152, false),
        (calls::matmul_12_8_1152_xor, 12, 8, 1152, true),
    ];
    for &(op, m, k, p, is_xor) in cases {
        let wa = k.div_ceil(64);
        let wb = p.div_ceil(64);
        let mut a: Vec<u64> = (0..m * wa).map(|_| prng(&mut s)).collect();
        let mut b: Vec<u64> = (0..k * wb).map(|_| prng(&mut s)).collect();
        // Force nonzero padding bits in A (>= k) and B (>= p) to verify they are ignored.
        if k % 64 != 0 {
            let dirty = !((1u64 << (k % 64)) - 1);
            for i in 0..m {
                a[i * wa + wa - 1] |= dirty;
            }
        }
        if p % 64 != 0 {
            let dirty = !((1u64 << (p % 64)) - 1);
            for r in 0..k {
                b[r * wb + wb - 1] |= dirty;
            }
        }
        let init: Vec<u64> = (0..m * wb).map(|_| prng(&mut s)).collect();
        let mut expected = if is_xor {
            init.clone()
        } else {
            vec![0u64; m * wb]
        };
        for i in 0..m {
            for c in 0..p {
                let mut bit = 0u64;
                for r in 0..k {
                    let ab = (a[i * wa + r / 64] >> (r % 64)) & 1;
                    let bb = (b[r * wb + c / 64] >> (c % 64)) & 1;
                    bit ^= ab & bb;
                }
                expected[i * wb + c / 64] ^= bit << (c % 64);
            }
        }
        let mut dst = vec![0x9999_9999_9999_9999u64; m * wb + 2];
        dst[..m * wb].copy_from_slice(&init);
        // SAFETY: buffers match the declared matmul shape.
        unsafe { op(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..m * wb], expected.as_slice());
        assert_eq!(&dst[m * wb..], &[0x9999_9999_9999_9999; 2]);

        // Overlapping D == A.
        let mut buf = vec![0u64; (m * wa).max(m * wb)];
        buf[..m * wa].copy_from_slice(&a);
        let mut exp_ov = if is_xor {
            buf[..m * wb].to_vec()
        } else {
            vec![0u64; m * wb]
        };
        for i in 0..m {
            for c in 0..p {
                let mut bit = 0u64;
                for r in 0..k {
                    let ab = (a[i * wa + r / 64] >> (r % 64)) & 1;
                    let bb = (b[r * wb + c / 64] >> (c % 64)) & 1;
                    bit ^= ab & bb;
                }
                exp_ov[i * wb + c / 64] ^= bit << (c % 64);
            }
        }
        // SAFETY: D == A overlap; inputs snapshotted before write.
        unsafe { op(buf.as_ptr(), b.as_ptr(), buf.as_mut_ptr()) };
        assert_eq!(&buf[..m * wb], exp_ov.as_slice());
    }
}

// keep: (c) binary-field vector calls (scale, scale_wide, mul, dot) against bit-by-bit ref_clmul.
#[test]
fn faest_call_field() {
    let mut s = 0x7777_8888_9999_aaa1u64;
    // scale & scale_xor
    for &(op, n, l, is_xor, poly) in &[
        (calls::scale_2_4 as Port, 2usize, 4usize, false, 0x87u64),
        (calls::scale_2_4_xor, 2, 4, true, 0),
        (calls::scale_3_4_xor, 3, 4, true, u64::MAX),
    ] {
        let mut a: Vec<u64> = (0..n).map(|_| prng(&mut s)).collect();
        a.push(poly);
        let b: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let init: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let mut expected = Vec::with_capacity(l * n);
        for i in 0..l {
            let r = ref_clmul(&a[..n], &b[i * n..(i + 1) * n], poly);
            for k in 0..n {
                expected.push(if is_xor { init[i * n + k] ^ r[k] } else { r[k] });
            }
        }
        let mut dst = init.clone();
        // SAFETY: buffers match scale(n, l).
        unsafe { op(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(dst, expected);
        // Overlap B == D.
        let mut bd = b.clone();
        let mut exp_bd = Vec::with_capacity(l * n);
        for i in 0..l {
            let r = ref_clmul(&a[..n], &b[i * n..(i + 1) * n], poly);
            for k in 0..n {
                exp_bd.push(if is_xor { b[i * n + k] ^ r[k] } else { r[k] });
            }
        }
        // SAFETY: B == D overlap.
        unsafe { op(a.as_ptr(), bd.as_ptr(), bd.as_mut_ptr()) };
        assert_eq!(bd, exp_bd);
    }
    // scale_wide
    for &(op, n, l, is_xor, poly) in &[
        (calls::scalew_2_4 as Port, 2usize, 4usize, false, 0x100du64),
        (calls::scalew_2_32_xor, 2, 32, true, 0x100d),
        (calls::scalew_3_32_xor, 3, 32, true, 0x2019),
    ] {
        let mut a: Vec<u64> = (0..3 * n).map(|_| prng(&mut s)).collect();
        a.push(poly);
        let b: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let init: Vec<u64> = (0..l * 3 * n).map(|_| prng(&mut s)).collect();
        let mut expected = Vec::with_capacity(l * 3 * n);
        for i in 0..l {
            let r = ref_clmul(&a[..3 * n], &b[i * n..(i + 1) * n], poly);
            for k in 0..3 * n {
                expected.push(if is_xor {
                    init[i * 3 * n + k] ^ r[k]
                } else {
                    r[k]
                });
            }
        }
        let mut dst = init.clone();
        // SAFETY: buffers match scale_wide(n, l).
        unsafe { op(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(dst, expected);
    }
    // mul
    for &(op, n, l, is_xor, poly) in &[
        (calls::fmul_2_4 as Port, 2usize, 4usize, false, 0x87u64),
        (calls::fmul_3_1_xor, 3, 1, true, 0x87),
        (calls::fmul_4_4, 4, 4, false, 0x425),
    ] {
        let mut a: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        a.push(poly);
        let b: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let init: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let mut expected = Vec::with_capacity(l * n);
        for i in 0..l {
            let r = ref_clmul(&a[i * n..(i + 1) * n], &b[i * n..(i + 1) * n], poly);
            for k in 0..n {
                expected.push(if is_xor { init[i * n + k] ^ r[k] } else { r[k] });
            }
        }
        let mut dst = init.clone();
        // SAFETY: buffers match mul(n, l).
        unsafe { op(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(dst, expected);
    }
    // dot
    for &(op, n, l, is_xor, poly) in &[
        (calls::fdot_2_8 as Port, 2usize, 8usize, false, 0x87u64),
        (calls::fdot_3_2_xor, 3, 2, true, 0x87),
        (calls::fdot_4_9, 4, 9, false, 0x425),
    ] {
        let mut a: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        a.push(poly);
        let b: Vec<u64> = (0..l * n).map(|_| prng(&mut s)).collect();
        let init: Vec<u64> = (0..n).map(|_| prng(&mut s)).collect();
        let mut expected = if is_xor { init.clone() } else { vec![0u64; n] };
        for i in 0..l {
            let r = ref_clmul(&a[i * n..(i + 1) * n], &b[i * n..(i + 1) * n], poly);
            for k in 0..n {
                expected[k] ^= r[k];
            }
        }
        let mut dst = init.clone();
        // SAFETY: buffers match dot(n, l).
        unsafe { op(a.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(dst, expected);
    }
}

// keep: (c) absorb168 against independent Keccak-f[1600] after XORing 21 lanes, including overlap.
#[test]
fn faest_call_absorb168() {
    let mut s = 0x3141_5926_5358_9793u64;
    let init_state: [u64; 25] = core::array::from_fn(|_| prng(&mut s));
    let block: [u64; 21] = core::array::from_fn(|_| prng(&mut s));
    let mut expected = init_state;
    for i in 0..21 {
        expected[i] ^= block[i];
    }
    keccak256::keccak_f(&mut expected);

    let mut st = init_state;
    // SAFETY: state holds 25 words, block holds 21 words.
    unsafe { calls::absorb168(st.as_mut_ptr(), block.as_ptr(), core::ptr::null_mut()) };
    assert_eq!(st, expected);

    // Overlapping B == A + 4 inside the state buffer.
    let mut ov = init_state;
    let mut exp_ov = init_state;
    for i in 0..21 {
        exp_ov[i] ^= init_state[4 + i];
    }
    keccak256::keccak_f(&mut exp_ov);
    let ov_ptr = ov.as_mut_ptr();
    // SAFETY: B overlaps A[4..25]; absorb168 snapshots both before writing.
    unsafe { calls::absorb168(ov_ptr, ov_ptr.add(4), core::ptr::null_mut()) };
    assert_eq!(ov, exp_ov);
}
