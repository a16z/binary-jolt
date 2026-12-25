//! The software calls against RustCrypto: SHA-2 compression (`sha2::block_api`), Keccak-f (`keccak`), SHAKE256
//! (`sha3`) and BLAKE2 digests (`blake2`). Ports sit in one arena of RAM words, apart and overlapping, and each check
//! compares the whole arena after the call with the snapshot before it, changed only at D.

use pq_sig_guest::calls;
use rand::{Rng, SeedableRng, rngs::StdRng};

type Call = unsafe extern "C-unwind" fn(*const u64, *const u64, *mut u64);

const ARENA: usize = 96;

/// Runs `call` with ports at word offsets `a`, `b`, `d` of a random arena, and checks that the arena afterwards is
/// the snapshot with `expected(snapshot)` written from word `out`.
fn check(
    rng: &mut StdRng,
    call: Call,
    (a, b, d): (usize, usize, usize),
    out: usize,
    expected: impl Fn(&[u64]) -> Vec<u64>,
) {
    let mut arena: Vec<u64> = (0..ARENA).map(|_| rng.random()).collect();
    let mut want = arena.clone();
    let written = expected(&arena);
    want[out..out + written.len()].copy_from_slice(&written);
    let base = arena.as_mut_ptr();
    // SAFETY: every port lies inside the arena.
    unsafe { call(base.add(a), base.add(b), base.add(d)) };
    assert_eq!(arena, want, "ports {a} {b} {d}");
}

/// The bytes that start `o` bytes into word `at` of `words`.
fn bytes_at(words: &[u64], at: usize, o: usize, len: usize) -> Vec<u8> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    bytes[8 * at + o..8 * at + o + len].to_vec()
}

fn words_of(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// SHA-256 of the state at word `a` and the block `o` bytes into word `b`, as RAM words of digest bytes.
fn sha256_ref(words: &[u64], a: usize, b: usize, o: usize) -> Vec<u64> {
    let state = bytes_at(words, a, 0, 32);
    let mut state: [u32; 8] =
        core::array::from_fn(|k| u32::from_be_bytes(state[4 * k..4 * k + 4].try_into().unwrap()));
    let block: [u8; 64] = bytes_at(words, b, o, 64).try_into().unwrap();
    sha2::block_api::compress256(&mut state, &[block]);
    words_of(
        &state
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .collect::<Vec<_>>(),
    )
}

fn sha512_ref(words: &[u64], a: usize, b: usize, o: usize) -> Vec<u64> {
    let state = bytes_at(words, a, 0, 64);
    let mut state: [u64; 8] =
        core::array::from_fn(|k| u64::from_be_bytes(state[8 * k..8 * k + 8].try_into().unwrap()));
    let block: [u8; 128] = bytes_at(words, b, o, 128).try_into().unwrap();
    sha2::block_api::compress512(&mut state, &[block]);
    words_of(
        &state
            .iter()
            .flat_map(|w| w.to_be_bytes())
            .collect::<Vec<_>>(),
    )
}

/// Port placements: apart, D on A, D inside B, and A inside B, each as `(a, b, d)` for a call writing `w` words.
fn placements(block_words: usize) -> Vec<(usize, usize, usize)> {
    vec![
        (0, 20, 50),
        (0, 20, 0),
        (0, 20, 23),
        (40, 20, 40),
        (22, 20, 70),
        (20 + block_words - 2, 20, 21),
    ]
}

// keep: (c) SHA-256 update and every derive `[o, w]` that a guest uses are the FIPS 180-4 compression
#[test]
fn sha256_calls_match_rustcrypto() {
    let mut rng = StdRng::seed_from_u64(1);
    let derives: [(Call, usize, usize); 6] = [
        (calls::sha256_derive_0_4, 0, 4),
        (calls::sha256_derive_2_2, 2, 2),
        (calls::sha256_derive_2_3, 2, 3),
        (calls::sha256_derive_2_4, 2, 4),
        (calls::sha256_derive_5_4, 5, 4),
        (calls::sha256_derive_6_2, 6, 2),
    ];
    for (call, o, w) in derives {
        for ports in placements(9) {
            let (a, b, d) = ports;
            check(&mut rng, call, ports, d, |s| {
                sha256_ref(s, a, b, o)[..w].to_vec()
            });
        }
    }
    for (a, b, _) in placements(8) {
        check(&mut rng, calls::sha256_update, (a, b, 90), a, |s| {
            sha256_ref(s, a, b, 0)
        });
    }
}

// keep: (c) SHA-512 update and every derive `[o, w]` that a guest uses are the FIPS 180-4 compression
#[test]
fn sha512_calls_match_rustcrypto() {
    let mut rng = StdRng::seed_from_u64(2);
    let derives: [(Call, usize, usize); 4] = [
        (calls::sha512_derive_0_8, 0, 8),
        (calls::sha512_derive_2_3, 2, 3),
        (calls::sha512_derive_2_4, 2, 4),
        (calls::sha512_derive_2_8, 2, 8),
    ];
    for (call, o, w) in derives {
        for ports in [
            (0, 20, 50),
            (0, 20, 0),
            (0, 20, 23),
            (30, 20, 30),
            (24, 20, 70),
            (34, 20, 21),
        ] {
            let (a, b, d) = ports;
            check(&mut rng, call, ports, d, |s| {
                sha512_ref(s, a, b, o)[..w].to_vec()
            });
        }
    }
    for (a, b) in [(0, 20), (24, 20), (30, 20)] {
        check(&mut rng, calls::sha512_update, (a, b, 90), a, |s| {
            sha512_ref(s, a, b, 0)
        });
    }
}

/// BLAKE2 of `message` through the update call, with the default parameter block for an `out`-byte digest.
fn blake2_by_calls<const S: usize, const BLOCK: usize>(
    update: Call,
    iv: [u64; S],
    message: &[u8],
    out: usize,
) -> Vec<u8> {
    let mut state = iv;
    let word = BLOCK / 16;
    // The parameter block's first word: digest length, key length 0, fanout 1, depth 1.
    state[0] ^= 0x0101_0000 ^ out as u64;
    let blocks = message.len().div_ceil(BLOCK).max(1);
    for k in 0..blocks {
        let end = message.len().min(BLOCK * (k + 1));
        let mut input = vec![0u8; BLOCK];
        input[..end - BLOCK * k].copy_from_slice(&message[BLOCK * k..end]);
        let mut words = words_of(&input);
        let counter = end as u128;
        if word == 4 {
            words.push(counter as u64);
        } else {
            words.extend([counter as u64, (counter >> 64) as u64]);
        }
        words.push(u64::from(k + 1 == blocks));
        // SAFETY: A[S] and the block, counter and flag words.
        unsafe { update(state.as_mut_ptr(), words.as_ptr(), core::ptr::null_mut()) };
    }
    state
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .take(out)
        .collect()
}

fn blake2s_iv() -> [u64; 4] {
    core::array::from_fn(|k| {
        u64::from(calls::BLAKE2S_IV[2 * k]) | u64::from(calls::BLAKE2S_IV[2 * k + 1]) << 32
    })
}

// keep: (c) BLAKE2s and BLAKE2b update, chained over messages of every block boundary, give RFC 7693's digests
#[test]
fn blake2_calls_match_rustcrypto() {
    use blake2::Digest;
    let iv_s = blake2s_iv();
    let mut rng = StdRng::seed_from_u64(3);
    for len in [0, 1, 63, 64, 65, 106, 128, 129, 200, 256, 510, 1210] {
        let message: Vec<u8> = (0..len).map(|_| rng.random()).collect();
        let s = blake2_by_calls::<4, 64>(calls::blake2s_update, iv_s, &message, 32);
        assert_eq!(
            s,
            blake2::Blake2s256::digest(&message).to_vec(),
            "BLAKE2s {len}"
        );
        let b = blake2_by_calls::<8, 128>(calls::blake2b_update, calls::BLAKE2B_IV, &message, 64);
        assert_eq!(
            b,
            blake2::Blake2b512::digest(&message).to_vec(),
            "BLAKE2b {len}"
        );
    }
}

// keep: (c) a BLAKE2 update with nonzero upper counter words, final or not, matches the compression function of the
// RFC 7693 reference code (appendices C and D) on the unkeyed initial state and the block 0, 1, 2, ...
#[test]
fn blake2_updates_take_the_whole_counter() {
    fn once<const S: usize>(update: Call, iv: [u64; S], counter: &[u64], last: bool) -> Vec<u64> {
        let mut state = iv;
        state[0] ^= 0x0101_0000 ^ (8 * S) as u64;
        let mut words = words_of(&(0..16 * S as u8).collect::<Vec<_>>());
        words.extend(counter);
        words.push(u64::from(last));
        // SAFETY: A[S] and the block, counter and flag words.
        unsafe { update(state.as_mut_ptr(), words.as_ptr(), core::ptr::null_mut()) };
        state.to_vec()
    }
    let words = |hex: &str| {
        let bytes: Vec<u8> = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        words_of(&bytes)
    };
    for (last, s, b) in [
        (
            false,
            "b4b098ae605887889c9dc2809fbe733162a3fb51ab6ef251fb8a954df59f3ab8",
            "a77715fed64a315eec2785e8f721b54d8f61e27a9e6c60c3947c3d6ab26f8950\
             22e825006aa1dc7dd7f140d0ac32b5d9cfd3523c624169860454d3cc778f257a",
        ),
        (
            true,
            "9fa4edf28806540819547c435c683b4e8664bfe833edb6c5ed4f346a6308449b",
            "0f2ff51737a1c643f58de38d1ce4dd5b5b3a637bda0b65558319375905e3316c\
             f413ddb6870ecc9414ede5a03cc49489f9df4dc887871f45c92a87840a005ce5",
        ),
    ] {
        let counter = [0x0123_4567_89AB_CDEF];
        let got = once(calls::blake2s_update, blake2s_iv(), &counter, last);
        assert_eq!(got, words(s));
        let counter = [0xFEDC_BA98_7654_3210, 0x0123_4567_89AB_CDEF];
        let got = once(calls::blake2b_update, calls::BLAKE2B_IV, &counter, last);
        assert_eq!(got, words(b));
    }
}

// keep: (c) a BLAKE2 update reads A and B before it writes A, also when they overlap
#[test]
fn blake2_updates_read_before_writing() {
    let mut rng = StdRng::seed_from_u64(4);
    for (call, state, input) in [
        (calls::blake2s_update as Call, 4, 10),
        (calls::blake2b_update, 8, 19),
    ] {
        for a in [20, 25, 20 + input - 2] {
            let mut arena: Vec<u64> = (0..ARENA).map(|_| rng.random()).collect();
            arena[20 + input - 1] = u64::from(rng.random::<bool>());
            let (mut copy_a, copy_b) =
                (arena[a..a + state].to_vec(), arena[20..20 + input].to_vec());
            // SAFETY: apart copies of the same ports.
            unsafe { call(copy_a.as_mut_ptr(), copy_b.as_ptr(), core::ptr::null_mut()) };
            let mut want = arena.clone();
            want[a..a + state].copy_from_slice(&copy_a);
            let base = arena.as_mut_ptr();
            // SAFETY: both ports lie inside the arena.
            unsafe { call(base.add(a), base.add(20), core::ptr::null_mut()) };
            assert_eq!(arena, want, "A at {a}");
        }
    }
}

// keep: (e) both BLAKE2 updates fail on a flag word with any bit above bit 0
#[test]
fn blake2_update_rejects_high_flag_bits() {
    for (update, state, input) in [
        (calls::blake2s_update as Call, 4, 10),
        (calls::blake2b_update, 8, 19),
    ] {
        for flag in [2u64, 1 << 63, 3] {
            let result = std::panic::catch_unwind(|| {
                let (mut a, mut b) = (vec![0u64; state], vec![0u64; input]);
                b[input - 1] = flag;
                // SAFETY: A and B of the call's widths.
                unsafe { update(a.as_mut_ptr(), b.as_ptr(), core::ptr::null_mut()) };
            });
            assert!(result.is_err(), "flag {flag:#x} on B[{input}]");
        }
    }
}

fn keccak_ref(lanes: [u64; 25]) -> [u64; 25] {
    let mut state = lanes;
    keccak::Keccak::new().with_f1600(|f| f(&mut state));
    state
}

// keep: (c) the Keccak block hash `[o, w]` of every guest shape is Keccak-f of the block and 64 zero bytes
#[test]
fn keccak_block_hash_matches_rustcrypto() {
    let mut rng = StdRng::seed_from_u64(5);
    let shapes: [(Call, usize, usize); 4] = [
        (calls::keccak_block_0_2, 0, 2),
        (calls::keccak_block_0_4, 0, 4),
        (calls::keccak_block_2_3, 2, 3),
        (calls::keccak_block_6_3, 6, 3),
    ];
    for (call, o, w) in shapes {
        for d in [60, 6, 10, 16, 3] {
            check(&mut rng, call, (3, 0, d), d, |s| {
                let block = words_of(&bytes_at(s, 3, o, 136));
                let mut lanes = [0; 25];
                lanes[..17].copy_from_slice(&block);
                keccak_ref(lanes)[..w].to_vec()
            });
        }
    }
}

// keep: (c) a block hash of a padded message is SHAKE256 of the message, the shape of SLH-DSA-SHAKE's `F`
#[test]
fn keccak_block_hash_is_shake256() {
    use sha3::digest::{ExtendableOutput, Update, XofReader};
    let message: Vec<u8> = (0..64u8).map(|k| k.wrapping_mul(7)).collect();
    let mut block = vec![0u8; 136];
    block[..64].copy_from_slice(&message);
    block[64] = 0x1F;
    block[135] |= 0x80;
    let block = words_of(&block);
    let mut out = [0u64; 2];
    // SAFETY: A[17] and D[2].
    unsafe { calls::keccak_block_0_2(block.as_ptr(), core::ptr::null(), out.as_mut_ptr()) };
    let mut want = [0u8; 16];
    let mut shake = sha3::Shake256::default();
    shake.update(&message);
    shake.finalize_xof().read(&mut want);
    assert_eq!(words_of(&want), out);
}

// keep: (c) the absorb with offset XORs the block `o` bytes after B into A and permutes, also when the ports overlap
#[test]
fn keccak_absorb_matches_rustcrypto() {
    let mut rng = StdRng::seed_from_u64(6);
    for b in [40, 0, 10, 24] {
        check(&mut rng, calls::keccak_absorb_6, (10, b, 90), 10, |s| {
            let block = words_of(&bytes_at(s, b, 6, 136));
            let mut lanes: [u64; 25] = s[10..35].try_into().unwrap();
            for (lane, word) in lanes.iter_mut().zip(block) {
                *lane ^= word;
            }
            keccak_ref(lanes).to_vec()
        });
    }
}

// keep: (c) bulk copy is `memmove` and bulk XOR is `D ^= A` on the pre-call words, for every overlap
#[test]
fn bulk_calls_snapshot_their_source() {
    let mut rng = StdRng::seed_from_u64(7);
    let sizes: [(Call, Call, usize); 6] = [
        (calls::copy_2, calls::xor_2, 2),
        (calls::copy_3, calls::xor_3, 3),
        (calls::copy_4, calls::xor_4, 4),
        (calls::copy_8, calls::xor_8, 8),
        (calls::copy_16, calls::xor_16, 16),
        (calls::copy_25, calls::xor_25, 25),
    ];
    for (copy, xor, n) in sizes {
        for (a, d) in [
            (10, 50),
            (10, 10),
            (10, 11),
            (11, 10),
            (10, 10 + n - 1),
            (10 + n - 1, 10),
        ] {
            check(&mut rng, copy, (a, 0, d), d, |s| s[a..a + n].to_vec());
            check(&mut rng, xor, (a, 0, d), d, |s| {
                (0..n).map(|k| s[a + k] ^ s[d + k]).collect()
            });
        }
    }
}
