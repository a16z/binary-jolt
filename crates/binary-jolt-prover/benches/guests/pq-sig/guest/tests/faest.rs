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
#[cfg(not(faest_w256))]
#[path = "../src/faest/p192.rs"]
mod p192;
#[cfg(not(faest_w256))]
#[path = "../src/faest/p192f.rs"]
mod p192f;
#[cfg(not(faest_w256))]
#[path = "../src/faest/p256.rs"]
mod p256;
#[cfg(not(faest_w256))]
#[path = "../src/faest/p256f.rs"]
mod p256f;
#[path = "../src/faest/pem128f.rs"]
mod pem128f;
#[path = "../src/faest/pem128s.rs"]
mod pem128s;
#[cfg(not(faest_w256))]
#[path = "../src/faest/pem192f.rs"]
mod pem192f;
#[cfg(not(faest_w256))]
#[path = "../src/faest/pem192s.rs"]
mod pem192s;
#[cfg(not(faest_w256))]
#[path = "../src/faest/pem256f.rs"]
mod pem256f;
#[cfg(not(faest_w256))]
#[path = "../src/faest/pem256s.rs"]
mod pem256s;

use p128::{PK as PK_128S, SIGNATURE as SIGNATURE_128S};
use p128f::{PK as PK_128F, SIGNATURE as SIGNATURE_128F};
#[cfg(not(faest_w256))]
use p192::{PK as PK_192S, SIGNATURE as SIGNATURE_192S};
#[cfg(not(faest_w256))]
use p192f::{PK as PK_192F, SIGNATURE as SIGNATURE_192F};
#[cfg(not(faest_w256))]
use p256::{PK as PK_256S, SIGNATURE as SIGNATURE_256S};
#[cfg(not(faest_w256))]
use p256f::{PK as PK_256F, SIGNATURE as SIGNATURE_256F};
use pem128f::{PK as PK_EM128F, SIGNATURE as SIGNATURE_EM128F};
use pem128s::{PK as PK_EM128S, SIGNATURE as SIGNATURE_EM128S};
#[cfg(not(faest_w256))]
use pem192f::{PK as PK_EM192F, SIGNATURE as SIGNATURE_EM192F};
#[cfg(not(faest_w256))]
use pem192s::{PK as PK_EM192S, SIGNATURE as SIGNATURE_EM192S};
#[cfg(not(faest_w256))]
use pem256f::{PK as PK_EM256F, SIGNATURE as SIGNATURE_EM256F};
#[cfg(not(faest_w256))]
use pem256s::{PK as PK_EM256S, SIGNATURE as SIGNATURE_EM256S};
use pq_sig_guest::{
    END,
    keccak::{Input, padded_words},
};

fn encode_stream(data: &[u8]) -> Vec<u64> {
    let mut words = padded_words(data);
    words.insert(words.len() - 2, END);
    words
}

fn stream_view(words: &[u64]) -> Input<'_> {
    Input::new(words, 8 * (words.len() - 2)).unwrap()
}

fn flip_byte_bit(words: &mut [u64], byte_off: usize) {
    words[byte_off / 8] ^= 1u64 << (8 * (byte_off % 8));
}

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
    let claims = encode_stream(&input);
    let mut advice = encode_stream(sig);
    assert_eq!(
        verify(&stream_view(&claims), &stream_view(&advice)),
        Some(digest)
    );
    // Flip bit 0 of the first correction byte.
    flip_byte_bit(&mut advice, 0);
    assert_eq!(verify(&stream_view(&claims), &stream_view(&advice)), None);
    flip_byte_bit(&mut advice, 0);
    // Mutate the 4-byte grinding counter at the end of the signature.
    flip_byte_bit(&mut advice, size - 1);
    assert_eq!(verify(&stream_view(&claims), &stream_view(&advice)), None);

    let (second, signature) = original.split_at(pk + 76);
    assert_eq!(signature.len(), size);
    input[..8].copy_from_slice(&2u64.to_le_bytes());
    input.extend(second);
    let claims = encode_stream(&input);
    let mut advice = encode_stream(&[sig, signature].concat());
    assert_eq!(
        verify(&stream_view(&claims), &stream_view(&advice)),
        Some(keccak256::hash(&input))
    );
    flip_byte_bit(&mut advice, size);
    assert_eq!(verify(&stream_view(&claims), &stream_view(&advice)), None);
}

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (d) faest-ref v3.1.1 and v3.0.0 compatibility fixtures with local corruption checks.
#[cfg(not(faest_w256))]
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

// keep: (e) rejection checks for unused opening seed padding, grinding boundary, and stream framing.
#[test]
fn faest_rejections() {
    // 1. Grinding predicate boundary across all active sets (independent of final challenge check).
    macro_rules! grind_case {
        ($m:ident) => {{
            use $m::{CHALLENGE_BYTES, GRIND_BITS, check_grinding};
            (
                check_grinding as fn(&[u8]) -> bool,
                CHALLENGE_BYTES,
                GRIND_BITS,
            )
        }};
    }
    type GrindCase = (fn(&[u8]) -> bool, usize, usize);
    let grind_sets: &[GrindCase] = &[
        grind_case!(p128),
        grind_case!(p128f),
        grind_case!(pem128s),
        grind_case!(pem128f),
        #[cfg(not(faest_w256))]
        grind_case!(p192),
        #[cfg(not(faest_w256))]
        grind_case!(p192f),
        #[cfg(not(faest_w256))]
        grind_case!(pem192s),
        #[cfg(not(faest_w256))]
        grind_case!(pem192f),
        #[cfg(not(faest_w256))]
        grind_case!(p256),
        #[cfg(not(faest_w256))]
        grind_case!(p256f),
        #[cfg(not(faest_w256))]
        grind_case!(pem256s),
        #[cfg(not(faest_w256))]
        grind_case!(pem256f),
    ];
    for &(check, chal_bytes, grind) in grind_sets {
        let mut c = vec![0u8; chal_bytes];
        assert!(check(&c));
        let ok_bit = 8 * chal_bytes - grind - 1;
        c[ok_bit / 8] |= 1 << (ok_bit % 8);
        assert!(check(&c));
        let bad_bit = 8 * chal_bytes - grind;
        c[bad_bit / 8] |= 1 << (bad_bit % 8);
        assert!(!check(&c));
        c.fill(0);
        c[chal_bytes - 1] = 0x80;
        assert!(!check(&c));
    }

    // 2. Targeted unused opening-seed slot and framing rejections on 128s v3.1.1.
    let (claim, sig) = include_bytes!("fixtures/faest/128s").split_at(PK_128S + 76);
    let mut input = 1u64.to_le_bytes().to_vec();
    input.extend(claim);
    let claims = encode_stream(&input);
    let advice = encode_stream(sig);

    // 128s v3.1.1 consumes 101 of OPEN = 102 seeds; the unused 16-byte slot sits right before the
    // trailing 16-byte challenge + 16-byte pre-IV + 4-byte counter (36 bytes).
    let unused_off = SIGNATURE_128S - 36 - 16;
    assert_eq!(&sig[unused_off..unused_off + 16], &[0u8; 16]);
    let mut bad_pad_seed = advice.clone();
    flip_byte_bit(&mut bad_pad_seed, unused_off);
    assert_eq!(
        p128::verify_batch(&stream_view(&claims), &stream_view(&bad_pad_seed)),
        None
    );

    // Truncated input and truncated advice.
    let short_claims = encode_stream(&input[..input.len() - 8]);
    assert_eq!(
        p128::verify_batch(&stream_view(&short_claims), &stream_view(&advice)),
        None
    );
    let short_advice = encode_stream(&sig[..sig.len() - 8]);
    assert_eq!(
        p128::verify_batch(&stream_view(&claims), &stream_view(&short_advice)),
        None
    );

    // Nonzero alignment padding bytes before END (input len 116 -> pad at 116..120; sig len 4066 -> pad at 4066..4072).
    let mut bad_in_pad = claims.clone();
    flip_byte_bit(&mut bad_in_pad, input.len());
    assert_eq!(
        p128::verify_batch(&stream_view(&bad_in_pad), &stream_view(&advice)),
        None
    );
    let mut bad_adv_pad = advice.clone();
    flip_byte_bit(&mut bad_adv_pad, sig.len());
    assert_eq!(
        p128::verify_batch(&stream_view(&claims), &stream_view(&bad_adv_pad)),
        None
    );

    // Missing END marker in input and in advice.
    let mut no_in_end = claims.clone();
    let in_end_idx = no_in_end.len() - 3;
    no_in_end[in_end_idx] ^= 1;
    assert_eq!(
        p128::verify_batch(&stream_view(&no_in_end), &stream_view(&advice)),
        None
    );
    let mut no_adv_end = advice.clone();
    let adv_end_idx = no_adv_end.len() - 3;
    no_adv_end[adv_end_idx] ^= 1;
    assert_eq!(
        p128::verify_batch(&stream_view(&claims), &stream_view(&no_adv_end)),
        None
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

fn prng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

// keep: (c) AES grid against FIPS 197 Appendix C and fixed OpenSSL wrap vectors, with guard and overlap checks.
#[test]
fn faest_call_aes_grid() {
    let pt_w = words::<2>("00112233445566778899aabbccddeeff");
    let fips_cases: &[(Port, usize, &str)] = &[
        (calls::aes128_g1_2_1, 2, "69c4e0d86a7b0430d8cdb78070b4c55a"),
        (calls::aes192_g1_3_1, 3, "dda97ca4864cdfe06eaf70a0ec0d7191"),
        (calls::aes256_g1_4_1, 4, "8ea2b7ca516745bfeafc49904b496089"),
    ];
    for &(op, nw, fips_hex) in fips_cases {
        let key_w: Vec<u64> = (0..nw * 8)
            .map(|i| i as u8)
            .collect::<Vec<_>>()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c))
            .collect();
        let mut out = [0u64; 8];
        // SAFETY: buffers match the single-key grid shape.
        unsafe { op(key_w.as_ptr(), pt_w.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(out[..2], words::<2>(fips_hex));
    }

    // Force both low-counter (bytes 0..3) and high-tweak (bytes 12..15) LE32 wraps across the grid;
    // reference blocks at (0,0), (0,1), (2,1), and (k-1,j-1) were computed independently via OpenSSL.
    let ctr = [0x1122_3344_ffff_fffeu64, 0xffff_fffe_5566_7788u64];
    type WrapCase<'a> = (Port, usize, usize, usize, u64, &'a [(usize, [u64; 2])]);
    let wrap_cases: &[WrapCase<'_>] = &[
        (
            calls::aes128_g4_2_1,
            2,
            4,
            2,
            0x1234_5678_9abc_def1,
            &[
                (0, [0x39ff_ff57_7aaf_7839, 0x7f02_7179_e8e6_476b]),
                (2, [0x9390_3c6c_069a_c836, 0x393a_1a38_08b6_7dc6]),
                (10, [0xeeb0_7a04_4e40_49f5, 0x4154_a1fa_dc4b_bbaf]),
                (14, [0x5310_833a_ca96_3104, 0x5f8a_bce0_f575_fd4e]),
            ],
        ),
        (
            calls::aes192_g4_3_1,
            3,
            4,
            3,
            0x2234_5678_9abc_def1,
            &[
                (0, [0xf04f_05e8_1e4d_4c49, 0x4ae8_3e54_94bc_03ba]),
                (2, [0xa078_6780_c349_0b7c, 0xb6f3_72f0_77d9_3dbe]),
                (14, [0x56d3_9906_c32e_af2b, 0x57af_ad5b_cb4e_3d23]),
                (22, [0xe1e3_2ab0_61e8_3665, 0x3b15_d2e0_e249_2528]),
            ],
        ),
        (
            calls::aes256_g4_4_1,
            4,
            4,
            4,
            0x3234_5678_9abc_def1,
            &[
                (0, [0x3a13_75cd_666a_5650, 0x3bde_252a_b659_4565]),
                (2, [0x81eb_069c_85d3_4a75, 0xb1fd_b434_d6a2_ffd0]),
                (18, [0xa7c7_c8cc_bfb4_2734, 0x5eca_1db5_7979_49b5]),
                (30, [0x5757_1a09_77dc_098e, 0x0b8d_1ef9_491f_c576]),
            ],
        ),
        (
            calls::aes128_g8_9_0,
            2,
            8,
            9,
            0x4234_5678_9abc_def1,
            &[
                (0, [0x6f5b_7ba8_5c57_94a3, 0x125a_b1ba_e9df_1cec]),
                (2, [0x9737_9042_fc4c_5c3b, 0xd1d2_ce45_3ae5_57c1]),
                (38, [0x19ec_19f3_8e4d_00c3, 0x22f0_3e3f_6f34_d4b2]),
                (142, [0xbe45_318a_feb8_6394, 0x2cfc_a11f_be15_b687]),
            ],
        ),
    ];
    for &(grid_op, nw, k, j, seed, checks) in wrap_cases {
        let mut s = seed;
        let keys: Vec<u64> = (0..k * nw).map(|_| prng(&mut s)).collect();
        let mut out = vec![0x5a5a_5a5a_5a5a_5a5au64; 2 * k * j + 2];
        // SAFETY: buffers match the grid shape.
        unsafe { grid_op(keys.as_ptr(), ctr.as_ptr(), out.as_mut_ptr()) };
        for &(idx, blk) in checks {
            assert_eq!(&out[idx..idx + 2], &blk);
        }
        assert_eq!(&out[2 * k * j..], &[0x5a5a_5a5a_5a5a_5a5a; 2]);

        // Overlapping A == D and B inside D must match the disjoint output word for word.
        let mut buf = vec![0u64; 2 * k * j + 2];
        buf[..k * nw].copy_from_slice(&keys);
        buf[k * nw..k * nw + 2].copy_from_slice(&ctr);
        let p = buf.as_mut_ptr();
        // SAFETY: inputs are snapshotted before D is written.
        unsafe { grid_op(p, p.add(k * nw), p) };
        assert_eq!(&buf[..2 * k * j], &out[..2 * k * j]);
    }
}

// keep: (c) pitched gather, broadcast, and bulk copy/XOR against direct slice spec, including shifted overlap.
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
        let total = a_span.max(d_span) + 2;
        let buf_init: Vec<u64> = (0..total).map(|_| prng(&mut s)).collect();
        let mut expected = vec![0u64; d_span];
        for i in 0..l {
            for k in 0..c * w {
                let v = buf_init[i * stride * w + k];
                expected[i * c * w + k] = if is_xor {
                    buf_init[1 + i * c * w + k] ^ v
                } else {
                    v
                };
            }
        }
        let mut dst = vec![0x3c3c_3c3c_3c3c_3c3cu64; d_span + 2];
        dst[..d_span].copy_from_slice(&buf_init[1..1 + d_span]);
        // SAFETY: buffers match the declared gather shape.
        unsafe { op(buf_init.as_ptr(), core::ptr::null(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..d_span], expected.as_slice());
        assert_eq!(&dst[d_span..], &[0x3c3c_3c3c_3c3c_3c3c; 2]);

        // Shifted overlap D = A + 1 reuses the same expected output.
        let mut ov = buf_init.clone();
        // SAFETY: D overlaps A shifted by 1 word; all reads precede writes.
        unsafe { op(ov.as_ptr(), core::ptr::null(), ov.as_mut_ptr().add(1)) };
        assert_eq!(&ov[1..1 + d_span], expected.as_slice());
        assert_eq!(ov[0], buf_init[0]);
        assert_eq!(&ov[1 + d_span..], &buf_init[1 + d_span..]);
    }
}

// keep: (c) bit-matrix transpose against bit-level spec, checking padding bits, guard words, and A == D overlap.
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
        let transpose_ref = |a: &[u64], d_init: &[u64]| {
            let mut out = if is_xor {
                d_init.to_vec()
            } else {
                vec![0u64; k * wd]
            };
            for i in 0..m {
                for j in 0..k {
                    if ((a[i * wa + j / 64] >> (j % 64)) & 1) != 0 {
                        out[j * wd + i / 64] ^= 1u64 << (i % 64);
                    }
                }
            }
            out
        };
        let src: Vec<u64> = (0..(m * wa).max(k * wd)).map(|_| prng(&mut s)).collect();
        let mut dst = vec![0x7e7e_7e7e_7e7e_7e7eu64; k * wd + 2];
        for w in &mut dst[..k * wd] {
            *w = prng(&mut s);
        }
        // Set destination padding bits (>= m) so overwrite must clear them and XOR preserves them.
        if !m.is_multiple_of(64) {
            let pad = u64::MAX << (m % 64);
            for j in 0..k {
                dst[j * wd + wd - 1] |= pad;
            }
        }
        let expected = transpose_ref(&src, &dst[..k * wd]);
        // SAFETY: buffers match the declared transpose shape.
        unsafe { op(src.as_ptr(), core::ptr::null(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..k * wd], expected.as_slice());
        assert_eq!(&dst[k * wd..], &[0x7e7e_7e7e_7e7e_7e7e; 2]);

        let mut ov = src;
        let expected_ov = transpose_ref(&ov, &ov[..k * wd]);
        // SAFETY: D == A overlap; reads precede writes.
        unsafe { op(ov.as_ptr(), core::ptr::null(), ov.as_mut_ptr()) };
        assert_eq!(&ov[..k * wd], expected_ov.as_slice());
    }
}

// keep: (c) GF(2) matrix multiply against bit-level spec, checking dirty padding bits, guard words, and D == A overlap.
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
        let mut buf_init: Vec<u64> = (0..(m * wa).max(m * wb)).map(|_| prng(&mut s)).collect();
        let mut b: Vec<u64> = (0..k * wb).map(|_| prng(&mut s)).collect();
        // Force nonzero padding bits in A (>= k) and B (>= p) to verify they are ignored.
        if k % 64 != 0 {
            let dirty = !((1u64 << (k % 64)) - 1);
            for i in 0..m {
                buf_init[i * wa + wa - 1] |= dirty;
            }
        }
        if p % 64 != 0 {
            let dirty = !((1u64 << (p % 64)) - 1);
            for r in 0..k {
                b[r * wb + wb - 1] |= dirty;
            }
        }
        let mut expected = if is_xor {
            buf_init[..m * wb].to_vec()
        } else {
            vec![0u64; m * wb]
        };
        for i in 0..m {
            for c in 0..p {
                let mut bit = 0u64;
                for r in 0..k {
                    let ab = (buf_init[i * wa + r / 64] >> (r % 64)) & 1;
                    let bb = (b[r * wb + c / 64] >> (c % 64)) & 1;
                    bit ^= ab & bb;
                }
                expected[i * wb + c / 64] ^= bit << (c % 64);
            }
        }
        let mut dst = vec![0x9999_9999_9999_9999u64; m * wb + 2];
        dst[..m * wb].copy_from_slice(&buf_init[..m * wb]);
        // SAFETY: buffers match the declared matmul shape.
        unsafe { op(buf_init.as_ptr(), b.as_ptr(), dst.as_mut_ptr()) };
        assert_eq!(&dst[..m * wb], expected.as_slice());
        assert_eq!(&dst[m * wb..], &[0x9999_9999_9999_9999; 2]);

        let mut ov = buf_init;
        // SAFETY: D == A overlap; inputs snapshotted before write.
        unsafe { op(ov.as_ptr(), b.as_ptr(), ov.as_mut_ptr()) };
        assert_eq!(&ov[..m * wb], expected.as_slice());
    }
}

// keep: (c) binary-field vector calls against fixed GF(2)[y] vectors, algebraic identities, and shifted overlaps.
#[test]
fn faest_call_field() {
    // 1. Fixed independently computed GF(2)[y] reduction vectors (including p = 0 truncation).
    let a2 = [0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210, 0x87];
    let b2 = [0x1111_2222_3333_4444u64, 0x8000_0000_0000_0001];
    let mut out2 = [0u64; 2];
    // SAFETY: buffers match fmul_2_1.
    unsafe { calls::fmul_2_1(a2.as_ptr(), b2.as_ptr(), out2.as_mut_ptr()) };
    assert_eq!(out2, [0x7e25_21b7_a2a8_87d3, 0x4509_4fa0_ac60_1ab1]);

    let a2_zero = [a2[0], a2[1], 0];
    // SAFETY: buffers match fmul_2_1 with p = 0 truncation.
    unsafe { calls::fmul_2_1(a2_zero.as_ptr(), b2.as_ptr(), out2.as_mut_ptr()) };
    assert_eq!(out2, [0x0013_2402_0431_307c, 0x8e2c_7b59_98ba_d1f3]);

    let a3 = [
        0x0123_4567_89ab_cdefu64,
        0xfedc_ba98_7654_3210,
        0xdead_beef_cafe_babe,
        0x87,
    ];
    let b3 = [
        0x1111_2222_3333_4444u64,
        0x5555_6666_7777_8888,
        0x9999_aaaa_bbbb_cccc,
    ];
    let mut out3 = [0u64; 3];
    // SAFETY: buffers match fmul_3_1.
    unsafe { calls::fmul_3_1(a3.as_ptr(), b3.as_ptr(), out3.as_mut_ptr()) };
    assert_eq!(
        out3,
        [
            0x7975_7692_7a21_fe7c,
            0x28e2_5a07_5bd2_4850,
            0x3998_ca93_c9e0_4be2
        ]
    );

    let a4 = [
        0x0123_4567_89ab_cdefu64,
        0xfedc_ba98_7654_3210,
        0xdead_beef_cafe_babe,
        0x0f0e_0d0c_0b0a_0908,
        0x425,
    ];
    let b4 = [
        0x1111_2222_3333_4444u64,
        0x5555_6666_7777_8888,
        0x9999_aaaa_bbbb_cccc,
        0x8000_0000_0000_0001,
    ];
    let mut out4 = [0u64; 4];
    // SAFETY: buffers match fmul_4_1.
    unsafe { calls::fmul_4_1(a4.as_ptr(), b4.as_ptr(), out4.as_mut_ptr()) };
    assert_eq!(
        out4,
        [
            0xf94b_2d84_7fa3_31b0,
            0xd0f4_d441_5a61_dc6f,
            0x1229_c1bd_32ab_2d2c,
            0xf295_0492_940c_5e78
        ]
    );

    let aw2 = [
        0x0123_4567_89ab_cdefu64,
        0xfedc_ba98_7654_3210,
        0xdead_beef_cafe_babe,
        0x0f0e_0d0c_0b0a_0908,
        0x1357_9bdf_2468_ace0,
        0x8000_0000_0000_0003,
        0x100d,
    ];
    let bw2: [u64; 8] = [b2[0], b2[1], 1, 0, 0, 0, 2, 0];
    let mut dw2 = [0u64; 24];
    // SAFETY: buffers match scalew_2_4.
    unsafe { calls::scalew_2_4(aw2.as_ptr(), bw2.as_ptr(), dw2.as_mut_ptr()) };
    assert_eq!(
        &dw2[..6],
        &[
            0x3968_0448_2301_a7e1,
            0xce2c_7b59_98ba_c1ec,
            0x9304_017e_b652_c1fc,
            0xe841_ee6e_57f1_e1f1,
            0xdeb6_6bc9_5947_5ca3,
            0x26c4_f179_6c8e_ee33,
        ]
    );
    // Multiplying by 1 yields aw2[..6], multiplying by 0 yields 0.
    assert_eq!(&dw2[6..12], &aw2[..6]);
    assert_eq!(&dw2[12..18], &[0u64; 6]);

    // 2. Algebraic identities: reduction y^{64n - 1} * y == p (including p = u64::MAX and p = 0),
    // distributivity, commutativity, cross-family consistency (scale / fmul / fdot), and XOR-write.
    for &(poly, op_xor) in &[
        (0u64, calls::scale_3_4_xor as Port),
        (u64::MAX, calls::scale_3_4_xor),
    ] {
        let a_top = [0u64, 0, 1u64 << 63, poly];
        let b_y = [2u64, 0, 0, 1, 0, 0, 0, 0, 0, 3, 0, 0];
        let mut dst = [0x1111_2222_3333_4444u64; 12];
        let init = dst;
        // SAFETY: buffers match scale_3_4_xor.
        unsafe { op_xor(a_top.as_ptr(), b_y.as_ptr(), dst.as_mut_ptr()) };
        // Lane 0: y^191 * y == poly; lane 1: y^191 * 1 == y^191; lane 2: 0; lane 3: y^191 * (y+1).
        let expect_lanes = [poly, 0, 0, 0, 0, 1u64 << 63, 0, 0, 0, poly, 0, 1u64 << 63];
        for i in 0..12 {
            assert_eq!(dst[i], init[i] ^ expect_lanes[i]);
        }
    }

    let mut s = 0x7777_8888_9999_aaa1u64;
    let a_sc = [prng(&mut s), prng(&mut s), 0x87];
    let b0: [u64; 8] = core::array::from_fn(|_| prng(&mut s));
    let b1: [u64; 8] = core::array::from_fn(|_| prng(&mut s));
    let b_xor: [u64; 8] = core::array::from_fn(|i| b0[i] ^ b1[i]);
    let (mut d0, mut d1, mut dx) = ([0u64; 8], [0u64; 8], [0u64; 8]);
    // SAFETY: buffers match scale_2_4 and scale_2_4_xor.
    unsafe {
        calls::scale_2_4(a_sc.as_ptr(), b0.as_ptr(), d0.as_mut_ptr());
        calls::scale_2_4(a_sc.as_ptr(), b1.as_ptr(), d1.as_mut_ptr());
        calls::scale_2_4(a_sc.as_ptr(), b_xor.as_ptr(), dx.as_mut_ptr());
    }
    for i in 0..8 {
        assert_eq!(dx[i], d0[i] ^ d1[i]);
    }
    // XOR-write matches init ^ overwrite.
    let mut d_acc = d0;
    // SAFETY: buffers match scale_2_4_xor.
    unsafe { calls::scale_2_4_xor(a_sc.as_ptr(), b1.as_ptr(), d_acc.as_mut_ptr()) };
    assert_eq!(d_acc, dx);

    // Commutativity of fmul_2_4 and consistency with fdot_2_8 (pad to 8 lanes with zeros).
    let mut fa = [0u64; 9];
    fa[..8].copy_from_slice(&b0);
    fa[8] = 0x87;
    let mut fb = [0u64; 9];
    fb[..8].copy_from_slice(&b1);
    fb[8] = 0x87;
    let (mut mab, mut mba) = ([0u64; 8], [0u64; 8]);
    // SAFETY: buffers match fmul_2_4.
    unsafe {
        calls::fmul_2_4(fa.as_ptr(), b1.as_ptr(), mab.as_mut_ptr());
        calls::fmul_2_4(fb.as_ptr(), b0.as_ptr(), mba.as_mut_ptr());
    }
    assert_eq!(mab, mba);

    let mut da = [0u64; 17];
    da[..8].copy_from_slice(&b0);
    da[16] = 0x87;
    let mut db = [0u64; 16];
    db[..8].copy_from_slice(&b1);
    let mut dot = [0u64; 2];
    // SAFETY: buffers match fdot_2_8.
    unsafe { calls::fdot_2_8(da.as_ptr(), db.as_ptr(), dot.as_mut_ptr()) };
    let mut fold = [0u64; 2];
    for i in 0..4 {
        fold[0] ^= mab[2 * i];
        fold[1] ^= mab[2 * i + 1];
    }
    assert_eq!(dot, fold);

    // 3. Shifted overlaps: D = B + 1 for scale_2_4 and D = A + 1 for fmul_2_4 (overlaps later
    // lanes and the modulus word if stores ran before all reads finished).
    let mut ov_scale = [0u64; 9];
    ov_scale[..8].copy_from_slice(&b0);
    // SAFETY: D = B + 1; scale_2_4 snapshots inputs before writing D.
    unsafe {
        calls::scale_2_4(
            a_sc.as_ptr(),
            ov_scale.as_ptr(),
            ov_scale.as_mut_ptr().add(1),
        );
    }
    assert_eq!(&ov_scale[1..9], &d0);

    let mut ov_mul = fa;
    // SAFETY: D = A + 1 overlaps A[1..9] including the modulus word; inputs are snapshotted first.
    unsafe { calls::fmul_2_4(ov_mul.as_ptr(), b1.as_ptr(), ov_mul.as_mut_ptr().add(1)) };
    assert_eq!(&ov_mul[1..9], &mab);

    let mut ov_bd = b0;
    // SAFETY: B == D overlap.
    unsafe { calls::scale_2_4(a_sc.as_ptr(), ov_bd.as_ptr(), ov_bd.as_mut_ptr()) };
    assert_eq!(ov_bd, d0);
}

// keep: (c) absorb168 against independent FIPS 202 SHAKE128 vectors and shifted in-state overlap.
#[test]
fn faest_call_absorb168() {
    // 1. Single-block SHAKE128("") (FIPS 202 / Python hashlib.shake_128).
    let mut st = [0u64; 25];
    let mut blk = [0u64; 21];
    blk[0] = 0x1f;
    blk[20] = 1u64 << 63;
    // SAFETY: state holds 25 words, block holds 21 words.
    unsafe { calls::absorb168(st.as_mut_ptr(), blk.as_ptr(), core::ptr::null_mut()) };
    assert_eq!(
        st[..4],
        words::<4>("7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26")
    );

    // 2. Two-block SHAKE128(0..200) (independently computed via Python hashlib.shake_128).
    let mut padded = [0u8; 336];
    for (i, b) in padded[..200].iter_mut().enumerate() {
        *b = i as u8;
    }
    padded[200] = 0x1f;
    padded[335] = 0x80;
    let blks: Vec<u64> = padded
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| u64::from_le_bytes(c))
        .collect();
    let mut st2 = [0u64; 25];
    // SAFETY: state holds 25 words and each block holds 21 words.
    unsafe {
        calls::absorb168(st2.as_mut_ptr(), blks[..21].as_ptr(), core::ptr::null_mut());
        calls::absorb168(
            st2.as_mut_ptr(),
            blks[21..42].as_ptr(),
            core::ptr::null_mut(),
        );
    }
    assert_eq!(
        st2[..4],
        words::<4>("0c4234ca1e31801ae606f8b8d8e0665c66f42a21d601c2681858a92c79ad5d69")
    );

    // 3. Overlapping B == A + 4 inside the state buffer must match a disjoint call.
    let mut s = 0x3141_5926_5358_9793u64;
    let init: [u64; 25] = core::array::from_fn(|_| prng(&mut s));
    let mut disjoint = init;
    let mut ov = init;
    // SAFETY: disjoint and overlapped calls operate on 25-word states and 21-word blocks.
    unsafe {
        calls::absorb168(
            disjoint.as_mut_ptr(),
            init[4..25].as_ptr(),
            core::ptr::null_mut(),
        );
        calls::absorb168(ov.as_mut_ptr(), ov.as_ptr().add(4), core::ptr::null_mut());
    }
    assert_eq!(ov, disjoint);
}
