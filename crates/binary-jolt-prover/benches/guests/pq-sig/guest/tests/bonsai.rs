//! The Bonsai (ZPQ-B2SB-160) verifier against the scheme's known answers.

use std::collections::HashMap;

use pq_sig_guest::END;
use pq_sig_guest::bonsai::{verify, verify_batch, word_form};
use pq_sig_guest::keccak::{Input, padded_words};

struct Case {
    name: &'static str,
    valid: bool,
    pk: Vec<u8>,
    message: Vec<u8>,
    context: Vec<u8>,
    sig: Vec<u8>,
}

fn unhex(hex: &str) -> Vec<u8> {
    if hex == "-" {
        return Vec::new();
    }
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// The 36 cases of `vectors/kat.json` in github.com/valargroup/bonsai at commit
/// 15e00388f4c093cc961616adfd9c44ca57561138 (Apache License 2.0), which `fixtures/bonsai_kat.hex` holds one per line
/// as `name valid pk message context signature` in hex, `-` for no bytes. A signature equal to an earlier case's up
/// to one byte XOR, a truncation or appended bytes is written `@name` and then `^byte:mask`, `#length` or `+hex`.
fn cases() -> Vec<Case> {
    let mut signatures: HashMap<&str, Vec<u8>> = HashMap::new();
    let mut cases = Vec::new();
    for line in include_str!("fixtures/bonsai_kat.hex").lines() {
        let f: Vec<&str> = line.split(' ').collect();
        let sig = match f[5].strip_prefix('@') {
            None => unhex(f[5]),
            Some(reference) => {
                let split = reference.find(['^', '#', '+']).unwrap_or(reference.len());
                let (name, edit) = reference.split_at(split);
                let mut sig = signatures[name].clone();
                if let Some(flip) = edit.strip_prefix('^') {
                    let (byte, mask) = flip.split_once(':').unwrap();
                    sig[byte.parse::<usize>().unwrap()] ^= u8::from_str_radix(mask, 16).unwrap();
                } else if let Some(len) = edit.strip_prefix('#') {
                    sig.truncate(len.parse().unwrap());
                } else if let Some(tail) = edit.strip_prefix('+') {
                    sig.extend(unhex(tail));
                }
                sig
            }
        };
        signatures.insert(f[0], sig.clone());
        cases.push(Case {
            name: f[0],
            valid: f[1] == "1",
            pk: unhex(f[2]),
            message: unhex(f[3]),
            context: unhex(f[4]),
            sig,
        });
    }
    cases
}

fn claim(c: &Case) -> (&[u8], &[u8], &[u8]) {
    (&c.pk, &c.message, &c.sig)
}

/// The guest's digest of a batch of `(PK, message, signature)` claims, or `None` if it rejects the batch.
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

// keep: (c) the verifier gives the scheme's verdict on every known-answer case, for any message and context
#[test]
fn bonsai_matches_known_answers() {
    let cases = cases();
    assert_eq!(cases.len(), 36);
    for c in &cases {
        assert_eq!(
            verify(&c.pk, &c.message, &c.context, &c.sig),
            c.valid,
            "{}",
            c.name
        );
    }
}

// keep: (a) the guest's batch gives the scheme's verdict on the cases it frames (a 40-byte key, a 32-byte message
// and no context), and an invalid signature after valid ones rejects the batch
#[test]
fn bonsai_batch() {
    let cases: Vec<Case> = cases()
        .into_iter()
        .filter(|c| c.pk.len() == 40 && c.message.len() == 32 && c.context.is_empty())
        .collect();
    assert_eq!(cases.len(), 24);
    let valid: Vec<_> = cases.iter().filter(|c| c.valid).map(claim).collect();
    assert_eq!(valid.len(), 3);
    assert!(run(&valid).is_some());
    for c in &cases {
        assert_eq!(run(&[claim(c)]).is_some(), c.valid, "{}", c.name);
        if !c.valid {
            assert!(
                run(&[&valid[..], &[claim(c)]].concat()).is_none(),
                "{}",
                c.name
            );
        }
    }
}
