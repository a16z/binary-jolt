//! Writes a `lean-agg`, FAEST or SLH-DSA public input, untrusted advice, and expected digest.
//!
//! `pq-sig-inputs XMSS SPHINCS OUT_DIR` writes `OUT_DIR/input.bin` (public claims + `END`),
//! `OUT_DIR/advice.bin` (untrusted signatures + `END`), and `OUT_DIR/expected.bin` (32-byte digest).
//! The signers are leanVM's (`crates/aggregation/src/signers_cache.rs` at the pinned commit): leanXMSS signer `k`
//! has its own key, pruned to the leaf indices `0..2^PRUNING`, and signs one shared message at leaf index
//! `k % 2^PRUNING`; leanSPHINCS signer `k` has its own key and message. The claims are sorted as leanVM's
//! `aggregate` sorts them.

#![expect(
    clippy::duplicate_mod,
    reason = "each parameter set compiles its own copy against module-level constants"
)]

#[path = "../../guest/src/faest/calls.rs"]
mod calls;
#[path = "../../guest/src/faest/p128.rs"]
mod p128;
#[path = "../../guest/src/faest/p128f.rs"]
mod p128f;
#[path = "../../guest/src/faest/p192.rs"]
mod p192;
#[path = "../../guest/src/faest/p192f.rs"]
mod p192f;
#[path = "../../guest/src/faest/p256.rs"]
mod p256;
#[path = "../../guest/src/faest/p256f.rs"]
mod p256f;
#[path = "../../guest/src/faest/pem128f.rs"]
mod pem128f;
#[path = "../../guest/src/faest/pem128s.rs"]
mod pem128s;
#[path = "../../guest/src/faest/pem192f.rs"]
mod pem192f;
#[path = "../../guest/src/faest/pem192s.rs"]
mod pem192s;
#[path = "../../guest/src/faest/pem256f.rs"]
mod pem256f;
#[path = "../../guest/src/faest/pem256s.rs"]
mod pem256s;

use claims::AggregateClaims;
use lean_sphincs::{
    LeanSphincsPublicKey, LeanSphincsSignature, MESSAGE_LEN as SPHINCS_MESSAGE_LEN,
    Message as SphincsMessage, SecretKey,
};
use lean_xmss::{
    LeanXmssExpandedSecretKey, LeanXmssPublicKey, LeanXmssSignature, Message as XmssMessage,
    SECRET_KEY_LEN,
};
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
        [scheme, count, out] if scheme == "faest-128s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/128s"),
            PK_128S, SIGNATURE_128S, p128::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em128s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em128s"),
            PK_EM128S, SIGNATURE_EM128S, pem128s::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-128f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/128f"),
            PK_128F, SIGNATURE_128F, p128f::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em128f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em128f"),
            PK_EM128F, SIGNATURE_EM128F, pem128f::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-192s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/192s"),
            PK_192S, SIGNATURE_192S, p192::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em192s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em192s"),
            PK_EM192S, SIGNATURE_EM192S, pem192s::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-192f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/192f"),
            PK_192F, SIGNATURE_192F, p192f::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em192f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em192f"),
            PK_EM192F, SIGNATURE_EM192F, pem192f::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-256s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/256s"),
            PK_256S, SIGNATURE_256S, p256::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em256s" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em256s"),
            PK_EM256S, SIGNATURE_EM256S, pem256s::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-256f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/256f"),
            PK_256F, SIGNATURE_256F, p256f::verify_batch,
        ),
        [scheme, count, out] if scheme == "faest-em256f" => faest_batch(
            count.parse()?, out.into(), include_bytes!("../../guest/tests/fixtures/faest/em256f"),
            PK_EM256F, SIGNATURE_EM256F, pem256f::verify_batch,
        ),
        [xmss, sphincs, out] => lean_agg(xmss.parse()?, sphincs.parse()?, out.into()),
        _ => Err("usage: pq-sig-inputs (XMSS SPHINCS | faest-{,em}{128,192,256}{s,f} COUNT | slh-dsa-shake-128s COUNT | slh-dsa-sha2-128s COUNT) OUT_DIR".into()),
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
