//! Writes a `lean-agg` or SLH-DSA (and, with `--features faest`, FAEST) public input, untrusted
//! advice, and expected digest.
//!
//! `pq-sig-inputs XMSS SPHINCS OUT_DIR` writes `OUT_DIR/input.bin` (public claims + `END`),
//! `OUT_DIR/advice.bin` (untrusted signatures + `END`), and `OUT_DIR/expected.bin` (32-byte digest).
//! The signers are leanVM's (`crates/aggregation/src/signers_cache.rs` at the pinned commit): leanXMSS signer `k`
//! has its own key, pruned to the leaf indices `0..2^PRUNING`, and signs one shared message at leaf index
//! `k % 2^PRUNING`; leanSPHINCS signer `k` has its own key and message. The claims are sorted as leanVM's
//! `aggregate` sorts them.

use claims::AggregateClaims;
use lean_sphincs::{
    LeanSphincsPublicKey, LeanSphincsSignature, MESSAGE_LEN as SPHINCS_MESSAGE_LEN,
    Message as SphincsMessage, SecretKey,
};
use lean_xmss::{
    LeanXmssExpandedSecretKey, LeanXmssPublicKey, LeanXmssSignature, Message as XmssMessage,
    SECRET_KEY_LEN,
};
use pq_sig_guest::keccak::{Input, padded_words};
use pq_sig_guest::slh::MESSAGE_LEN;
use pq_sig_guest::{END, aggregate_inputs};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use slh_dsa::signature::{Keypair, Signer};
use slh_dsa::{ParameterSet, Sha2_128s, Shake128s, SigningKey, VerifyingKeyLen};
use std::{
    error::Error,
    path::{Path, PathBuf},
};
use typenum::Unsigned;

#[cfg(feature = "faest")]
use faest::calls;

#[cfg(feature = "faest")]
#[expect(
    clippy::duplicate_mod,
    reason = "each parameter set compiles its own copy against module-level constants"
)]
#[cfg_attr(
    test,
    expect(
        dead_code,
        unused_imports,
        reason = "test-only FAEST helpers are exercised by guest/tests/faest.rs"
    )
)]
#[path = "../../guest/src/faest"]
mod faest {
    pub(super) mod calls;
    mod p128;
    mod p128f;
    #[cfg(not(faest_w256))]
    mod p192;
    #[cfg(not(faest_w256))]
    mod p192f;
    #[cfg(not(faest_w256))]
    mod p256;
    #[cfg(not(faest_w256))]
    mod p256f;
    mod pem128f;
    mod pem128s;
    #[cfg(not(faest_w256))]
    mod pem192f;
    #[cfg(not(faest_w256))]
    mod pem192s;
    #[cfg(not(faest_w256))]
    mod pem256f;
    #[cfg(not(faest_w256))]
    mod pem256s;

    use crate::{view, write};
    use pq_sig_guest::{END, keccak::Input};
    use std::{error::Error, path::PathBuf};

    pub(super) fn dispatch(
        scheme: &str,
        count: &str,
        out: &str,
    ) -> Option<Result<(), Box<dyn Error>>> {
        type GuestFn = fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>;
        macro_rules! faest_case {
            ($m:ident, $file:literal) => {{
                use $m::{PK, SIGNATURE, verify_batch};
                (
                    include_bytes!(concat!("../../guest/tests/fixtures/faest/", $file)),
                    PK,
                    SIGNATURE,
                    verify_batch as GuestFn,
                )
            }};
        }
        let (fixture, pk, size, guest): (&[u8], usize, usize, GuestFn) = match scheme {
            "faest-128s" => faest_case!(p128, "128s"),
            "faest-em128s" => faest_case!(pem128s, "em128s"),
            "faest-128f" => faest_case!(p128f, "128f"),
            "faest-em128f" => faest_case!(pem128f, "em128f"),
            #[cfg(not(faest_w256))]
            "faest-192s" => faest_case!(p192, "192s"),
            #[cfg(not(faest_w256))]
            "faest-em192s" => faest_case!(pem192s, "em192s"),
            #[cfg(not(faest_w256))]
            "faest-192f" => faest_case!(p192f, "192f"),
            #[cfg(not(faest_w256))]
            "faest-em192f" => faest_case!(pem192f, "em192f"),
            #[cfg(not(faest_w256))]
            "faest-256s" => faest_case!(p256, "256s"),
            #[cfg(not(faest_w256))]
            "faest-em256s" => faest_case!(pem256s, "em256s"),
            #[cfg(not(faest_w256))]
            "faest-256f" => faest_case!(p256f, "256f"),
            #[cfg(not(faest_w256))]
            "faest-em256f" => faest_case!(pem256f, "em256f"),
            _ => return None,
        };
        Some(match count.parse() {
            Ok(n) => faest_batch(n, out.into(), fixture, pk, size, guest),
            Err(e) => Err(e.into()),
        })
    }

    /// Repeat the public reference vector to measure arbitrary batch sizes.
    fn faest_batch(
        count: usize,
        out: PathBuf,
        fixture: &[u8],
        pk: usize,
        size: usize,
        guest: fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>,
    ) -> Result<(), Box<dyn Error>> {
        let (claim, sig) = fixture.split_at(pk + 76);
        assert_eq!(sig.len(), size);
        let mut input = (count as u64).to_le_bytes().to_vec();
        input.extend(claim.repeat(count));
        let expected = keccak256::hash(&input);
        let mut advice = sig.repeat(count);
        for data in [&mut input, &mut advice] {
            data.resize(data.len().next_multiple_of(8), 0);
            data.extend(END.to_le_bytes());
        }
        write(
            &out,
            &input,
            &advice,
            expected,
            guest(&view(&input), &view(&advice)),
        )
    }
}

const PRUNING: u32 = 4;

fn xmss_signer(k: usize) -> (LeanXmssPublicKey, XmssMessage, LeanXmssSignature) {
    let mut seed = [10; SECRET_KEY_LEN];
    seed[..8].copy_from_slice(&(k as u64).to_le_bytes());
    let key = LeanXmssExpandedSecretKey::pruned(&seed, PRUNING).expect("a pruning up to 32");
    let message = core::array::from_fn(|i| (i * 5 + 1) as u8);
    let leaf = k as u32 % (1 << PRUNING);
    (
        key.public_key(),
        message,
        lean_xmss::sign(&key, &message, leaf),
    )
}

fn sphincs_signer(k: usize) -> (LeanSphincsPublicKey, SphincsMessage, LeanSphincsSignature) {
    let secret: SecretKey = StdRng::seed_from_u64(0x5F1A_C500 ^ k as u64).random();
    let mut message = [0xC5; SPHINCS_MESSAGE_LEN];
    message[..8].copy_from_slice(&(k as u64).to_le_bytes());
    (
        lean_sphincs::key_gen(&secret),
        message,
        lean_sphincs::sign(&secret, &message),
    )
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(feature = "faest")]
    if let [scheme, count, out] = args.as_slice()
        && let Some(result) = faest::dispatch(scheme, count, out)
    {
        return result;
    }
    match args.as_slice() {
        [scheme, count, out] if scheme == "slh-dsa-shake-128s" => slh_dsa_batch::<Shake128s>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_shake_128s,
        ),
        [scheme, count, out] if scheme == "slh-dsa-sha2-128s" => slh_dsa_batch::<Sha2_128s>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_128s,
        ),
        [xmss, sphincs, out] => lean_agg(xmss.parse()?, sphincs.parse()?, out.into()),
        _ => {
            #[cfg(all(feature = "faest", not(faest_w256)))]
            let usage = "usage: pq-sig-inputs (XMSS SPHINCS | faest-{,em}{128,192,256}{s,f} COUNT | slh-dsa-shake-128s COUNT | slh-dsa-sha2-128s COUNT) OUT_DIR";
            #[cfg(all(feature = "faest", faest_w256))]
            let usage = "usage: pq-sig-inputs (XMSS SPHINCS | faest-{,em}128{s,f} COUNT | slh-dsa-shake-128s COUNT | slh-dsa-sha2-128s COUNT) OUT_DIR";
            #[cfg(not(feature = "faest"))]
            let usage = "usage: pq-sig-inputs (XMSS SPHINCS | slh-dsa-shake-128s COUNT | slh-dsa-sha2-128s COUNT) OUT_DIR";
            Err(usage.into())
        }
    }
}

/// `count` SLH-DSA signers, signer `k` with its own key from seed `k` and its own 32-byte message, each signing
/// deterministically (FIPS 205 pure, empty context). `guest` is the guest's batch verifier.
fn slh_dsa_batch<P: ParameterSet>(
    count: usize,
    out: PathBuf,
    guest: fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>,
) -> Result<(), Box<dyn Error>> {
    let signers: Vec<_> = (0..count)
        .into_par_iter()
        .map(|k| {
            let seeds: [u8; 48] = StdRng::seed_from_u64(0x51D5_A000 ^ k as u64).random();
            let n = <P as VerifyingKeyLen>::VkLen::USIZE / 2;
            let key = SigningKey::<P>::slh_keygen_internal(
                &seeds[..n],
                &seeds[16..16 + n],
                &seeds[32..32 + n],
            );
            let mut message = [0x5A; MESSAGE_LEN];
            message[..8].copy_from_slice(&(k as u64).to_le_bytes());
            let signature = key.sign(&message).to_vec();
            (key.verifying_key().to_bytes().to_vec(), message, signature)
        })
        .collect();
    let mut input = (count as u64).to_le_bytes().to_vec();
    for (vk, message, _) in &signers {
        input.extend(vk);
        input.extend(message);
    }
    let expected = keccak256::hash(&input);
    input.resize(input.len().next_multiple_of(8), 0);
    input.extend(END.to_le_bytes());
    let mut advice: Vec<u8> = signers
        .iter()
        .flat_map(|(_, _, signature)| signature.iter().copied())
        .collect();
    advice.resize(advice.len().next_multiple_of(8), 0);
    advice.extend(END.to_le_bytes());
    let verdict = guest(&view(&input), &view(&advice));
    write(&out, &input, &advice, expected, verdict)
}

fn lean_agg(xmss: usize, sphincs: usize, out: PathBuf) -> Result<(), Box<dyn Error>> {
    let mut xmss: Vec<_> = (0..xmss).into_par_iter().map(xmss_signer).collect();
    let mut sphincs: Vec<_> = (0..sphincs).into_par_iter().map(sphincs_signer).collect();
    xmss.sort_by_key(|(pk, message, _)| (*pk, *message));
    sphincs.sort_by_key(|(pk, message, _)| (*pk, *message));
    let claims = AggregateClaims {
        lean_xmss: xmss
            .iter()
            .map(|(pk, message, _)| (*pk, *message))
            .collect(),
        lean_sphincs: sphincs
            .iter()
            .map(|(pk, message, _)| (*pk, *message))
            .collect(),
        da_commitment: None,
    };
    let claims = claims.to_bytes();
    let expected = keccak256::hash(&claims);
    let xmss: Vec<_> = xmss
        .iter()
        .map(|(_, _, signature)| signature.to_bytes())
        .collect();
    let sphincs: Vec<_> = sphincs
        .iter()
        .map(|(_, _, signature)| signature.to_bytes())
        .collect();
    let (input, advice) = aggregate_inputs(
        &claims,
        &xmss.iter().map(|s| &s[..]).collect::<Vec<_>>(),
        &sphincs.iter().map(|s| &s[..]).collect::<Vec<_>>(),
    );
    let verdict = pq_sig_guest::aggregate(&view(&input), &view(&advice));
    write(&out, &input, &advice, expected, verdict)
}

/// `input` as the guest reads it.
fn view(input: &[u8]) -> Input<'static> {
    let words = Vec::leak(padded_words(input));
    Input::new(words, input.len()).expect("padded")
}

fn write(
    out: &Path,
    input: &[u8],
    advice: &[u8],
    expected: [u8; 32],
    verdict: Option<[u8; 32]>,
) -> Result<(), Box<dyn Error>> {
    if verdict != Some(expected) {
        return Err("the guest's verifier disagrees with the claims on the host".into());
    }
    std::fs::create_dir_all(out)?;
    std::fs::write(out.join("input.bin"), input)?;
    std::fs::write(out.join("advice.bin"), advice)?;
    std::fs::write(out.join("expected.bin"), expected)?;
    eprintln!(
        "{} public input bytes, {} advice bytes, digest {}",
        input.len(),
        advice.len(),
        expected
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    Ok(())
}
