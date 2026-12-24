//! The SHRINCS verifier against known answers of the BIP-363 reference.

use std::collections::HashMap;

use pq_sig_guest::END;
use pq_sig_guest::keccak::{Input, padded_words};
use pq_sig_guest::slh::sha2::shrincs::{verify_batch, word_form};

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// The guest's digest of a batch of `(PK, message, signature)` claims, or `None` if it rejects the batch or a
/// signature's length does not match its indicator byte.
fn run(batch: &[(&[u8], &[u8], &[u8])]) -> Option<[u8; 32]> {
    let mut claims = (batch.len() as u64).to_le_bytes().to_vec();
    let mut advice = Vec::new();
    for (pk, message, sig) in batch {
        claims.extend(*pk);
        claims.extend(*message);
        advice.extend(word_form(sig)?);
    }
    let digest = keccak256::hash(&claims);
    claims.extend(END.to_le_bytes());
    advice.extend([END, 0, 0]);
    let claim_words = padded_words(&claims);
    let verdict = verify_batch(
        &Input::new(&claim_words, claims.len()).unwrap(),
        &Input::new(&advice, 8 * (advice.len() - 2)).unwrap(),
    );
    assert!(verdict.is_none_or(|d| d == digest));
    verdict
}

/// Signed claims `(PK, message, signature)` by name, and mutations `(name, part, byte, bit, verdict)`.
type Signed = HashMap<&'static str, (Vec<u8>, Vec<u8>, Vec<u8>)>;
type Mutation = (&'static str, &'static str, usize, u32, bool);

fn fixture() -> (Signed, Vec<Mutation>) {
    let (mut keys, mut signed, mut mutations) = (HashMap::new(), HashMap::new(), Vec::new());
    for line in include_str!("fixtures/shrincs.hex").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "key" => {
                keys.insert(f[1], unhex(f[3]));
            }
            "sig" => {
                signed.insert(f[1], (keys[f[2]].clone(), unhex(f[3]), unhex(f[4])));
            }
            "mut" => mutations.push((
                f[1],
                f[2],
                f[3].parse().unwrap(),
                f[4].parse().unwrap(),
                f[5] == "1",
            )),
            _ => assert!(line.starts_with('#'), "{line}"),
        }
    }
    (signed, mutations)
}

// keep: (c) the verifier gives the BIP-363 reference's verdict on both paths, the least and greatest stateful depths,
// a balanced key, and one-bit flips of the signature, message and key
#[test]
fn shrincs_matches_reference() {
    let (signed, mutations) = fixture();
    assert_eq!((signed.len(), mutations.len()), (7, 378));
    for (name, (pk, message, sig)) in &signed {
        assert!(run(&[(pk, message, sig)]).is_some(), "{name}");
    }
    for (name, part, byte, bit, verdict) in mutations {
        let (mut pk, mut message, mut sig) = signed[name].clone();
        let bytes = match part {
            "pk" => &mut pk,
            "msg" => &mut message,
            _ => &mut sig,
        };
        bytes[byte] ^= 1 << bit;
        assert_eq!(
            run(&[(&pk, &message, &sig)]).is_some(),
            verdict,
            "{name} {part} {byte} {bit}"
        );
    }
}

// keep: (a) a batch of stateful and stateless signatures of every length binds every claim, in order
#[test]
fn shrincs_batch_of_both_paths() {
    let (signed, _) = fixture();
    let mut names: Vec<_> = signed.keys().copied().collect();
    names.sort_unstable();
    let batch: Vec<_> = names
        .iter()
        .map(|name| {
            let (pk, message, sig) = &signed[name];
            (&pk[..], &message[..], &sig[..])
        })
        .collect();
    assert!(run(&batch).is_some());
    let mut swapped = batch.clone();
    (swapped[0].2, swapped[1].2) = (batch[1].2, batch[0].2);
    assert!(run(&swapped).is_none());
}
