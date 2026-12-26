//! Writes a `lean-agg`, SLH-DSA, SHRINCS or Bonsai public input, untrusted advice, and expected digest.
//!
//! `pq-sig-inputs XMSS SPHINCS OUT_DIR` writes `OUT_DIR/input.bin` (public claims + `END`),
//! `OUT_DIR/advice.bin` (untrusted signatures + `END`), and `OUT_DIR/expected.bin` (32-byte digest).
//! The signers are leanVM's (`crates/aggregation/src/signers_cache.rs` at the pinned commit): leanXMSS signer `k`
//! has its own key, pruned to the leaf indices `0..2^PRUNING`, and signs one shared message at leaf index
//! `k % 2^PRUNING`; leanSPHINCS signer `k` has its own key and message. The claims are sorted as leanVM's
//! `aggregate` sorts them. `shrincs-NAME COUNT` and `bonsai-NAME COUNT` repeat the known-answer signature `NAME` of
//! the guest's test fixtures `COUNT` times.

use claims::AggregateClaims;
use lean_sphincs::{
    LeanSphincsPublicKey, LeanSphincsSignature, MESSAGE_LEN as SPHINCS_MESSAGE_LEN,
    Message as SphincsMessage, SecretKey,
};
use lean_xmss::{
    LeanXmssExpandedSecretKey, LeanXmssPublicKey, LeanXmssSignature, Message as XmssMessage,
    SECRET_KEY_LEN,
};
use pq_sig_guest::bonsai;
use pq_sig_guest::keccak::{Input, padded_words};
use pq_sig_guest::slh::MESSAGE_LEN;
use pq_sig_guest::slh::sha2::shrincs;
use pq_sig_guest::{END, aggregate_inputs};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use slh_dsa::signature::{Keypair, Signer};
use slh_dsa::{
    ParameterSet, Sha2_128f, Sha2_128s, Sha2_192f, Sha2_192s, Sha2_256f, Sha2_256s, Shake128s,
    SigningKey, VerifyingKeyLen,
};
use std::{
    error::Error,
    num::ParseIntError,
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
    if let [scheme, count, out] = args.as_slice() {
        if let Some(name) = scheme.strip_prefix("shrincs-") {
            return shrincs_batch(name, count.parse()?, out.into());
        }
        if let Some(name) = scheme.strip_prefix("bonsai-") {
            return bonsai_batch(name, count.parse()?, out.into());
        }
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
        [scheme, count, out] if scheme == "slh-dsa-sha2-128f" => slh_dsa_batch::<Sha2_128f>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_128f,
        ),
        [scheme, count, out] if scheme == "slh-dsa-sha2-192s" => slh_dsa_batch::<Sha2_192s>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_192s,
        ),
        [scheme, count, out] if scheme == "slh-dsa-sha2-192f" => slh_dsa_batch::<Sha2_192f>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_192f,
        ),
        [scheme, count, out] if scheme == "slh-dsa-sha2-256s" => slh_dsa_batch::<Sha2_256s>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_256s,
        ),
        [scheme, count, out] if scheme == "slh-dsa-sha2-256f" => slh_dsa_batch::<Sha2_256f>(
            count.parse()?,
            out.into(),
            pq_sig_guest::slh::verify_batch_sha2_256f,
        ),
        [scheme, count, out] if scheme == "lean-xmss" => lean_agg(count.parse()?, 0, out.into()),
        [scheme, count, out] if scheme == "lean-sphincs" => lean_agg(0, count.parse()?, out.into()),
        [xmss, sphincs, out] => lean_agg(xmss.parse()?, sphincs.parse()?, out.into()),
        _ => Err("usage: pq-sig-inputs (XMSS SPHINCS | lean-xmss COUNT | lean-sphincs COUNT | slh-dsa-shake-128s COUNT \
                  | slh-dsa-sha2-{128,192,256}{s,f} COUNT | shrincs-NAME COUNT | bonsai-NAME COUNT) OUT_DIR".into()),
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
            let seeds: [u8; 96] = StdRng::seed_from_u64(0x51D5_A000 ^ k as u64).random();
            let n = <P as VerifyingKeyLen>::VkLen::USIZE / 2;
            let key = SigningKey::<P>::slh_keygen_internal(
                &seeds[..n],
                &seeds[n..2 * n],
                &seeds[2 * n..3 * n],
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

fn unhex(hex: &str) -> Result<Vec<u8>, ParseIntError> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
        .collect()
}

/// The fields of the line of `fixture` that starts with the fields `start`.
fn fixture_line<'a>(fixture: &'a str, start: &[&str]) -> Result<Vec<&'a str>, Box<dyn Error>> {
    fixture
        .lines()
        .map(|line| line.split(' ').collect::<Vec<_>>())
        .find(|fields| fields.starts_with(start))
        .ok_or_else(|| format!("no line {} in the fixture", start.join(" ")).into())
}

/// `count` copies of the SHRINCS known-answer signature `name` with its claim, from the guest's fixture of the
/// BIP-363 reference's answers.
fn shrincs_batch(name: &str, count: usize, out: PathBuf) -> Result<(), Box<dyn Error>> {
    const FIXTURE: &str = include_str!("../../guest/tests/fixtures/shrincs.hex");
    let sig = fixture_line(FIXTURE, &["sig", name])?;
    let pk = unhex(fixture_line(FIXTURE, &["key", sig[2]])?[3])?;
    let words = shrincs::word_form(&unhex(sig[4])?)
        .ok_or("a signature length that its indicator rejects")?;
    word_form_batch(
        &pk,
        &unhex(sig[3])?,
        &words,
        count,
        out,
        shrincs::verify_batch,
    )
}

/// `count` copies of the Bonsai known-answer signature `name` with its claim, from the guest's fixture of the
/// scheme's answers. The case must be valid, with a 32-byte message and no context.
fn bonsai_batch(name: &str, count: usize, out: PathBuf) -> Result<(), Box<dyn Error>> {
    let case = fixture_line(
        include_str!("../../guest/tests/fixtures/bonsai_kat.hex"),
        &[name],
    )?;
    if case[1] != "1" || case[4] != "-" {
        return Err(format!("Bonsai case {name} is invalid or has a context").into());
    }
    let words = bonsai::word_form(&unhex(case[5])?).ok_or("a signature of the wrong length")?;
    word_form_batch(
        &unhex(case[2])?,
        &unhex(case[3])?,
        &words,
        count,
        out,
        bonsai::verify_batch,
    )
}

/// `count` copies of the claim `pk ‖ message` and the signature `words` in the advice's word form, checked by the
/// guest's batch verifier `guest`.
fn word_form_batch(
    pk: &[u8],
    message: &[u8],
    words: &[u64],
    count: usize,
    out: PathBuf,
    guest: fn(&Input<'_>, &Input<'_>) -> Option<[u8; 32]>,
) -> Result<(), Box<dyn Error>> {
    let mut input = (count as u64).to_le_bytes().to_vec();
    let mut advice = Vec::new();
    for _ in 0..count {
        input.extend(pk);
        input.extend(message);
        advice.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    }
    let expected = keccak256::hash(&input);
    input.extend(END.to_le_bytes());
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
