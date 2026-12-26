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
    let (mut claims, mut advice) = (Vec::new(), Vec::new());
    for &(pk, message, sig) in batch {
        claims.push([pk, message].concat());
        advice.extend(word_form(sig)?);
    }
    run_words(batch.len() as u64, &claims, advice)
}

/// The guest's digest of `count` and `claims` with the advice words `advice`, or `None` if it rejects them.
fn run_words(count: u64, claims: &[Vec<u8>], mut advice: Vec<u64>) -> Option<[u8; 32]> {
    let mut claims = [&count.to_le_bytes()[..], &claims.concat()].concat();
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

/// Signed claims `(PK, message, signature)` by name, mutations `(name, part, byte, bit, verdict)`, and crafted
/// claims with their verdicts by name.
type Signed = HashMap<&'static str, (Vec<u8>, Vec<u8>, Vec<u8>)>;
type Mutation = (&'static str, &'static str, usize, u32, bool);
type Crafted = HashMap<&'static str, (Vec<u8>, Vec<u8>, Vec<u8>, bool)>;

fn fixture() -> (Signed, Vec<Mutation>, Crafted) {
    let (mut keys, mut signed, mut mutations, mut crafted) =
        (HashMap::new(), HashMap::new(), Vec::new(), HashMap::new());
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
            "case" => {
                crafted.insert(f[1], (unhex(f[5]), unhex(f[6]), unhex(f[7]), f[8] == "1"));
            }
            _ => assert!(line.starts_with('#'), "{line}"),
        }
    }
    (signed, mutations, crafted)
}

// keep: (c) the verifier gives the BIP-363 reference's verdict on both paths, the least and greatest stateful depths,
// a balanced key, and one-bit flips of the signature, message and key
#[test]
fn shrincs_matches_reference() {
    let (signed, mutations, _) = fixture();
    assert_eq!((signed.len(), mutations.len()), (7, 364));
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

// keep: (e) the leaf-index bound and the constant-sum check each reject a signature whose chains and path reach
// sf_root, at the three- and four-byte index widths and the 31/32-bit boundary, as the reference does
#[test]
fn shrincs_index_and_sum_checks() {
    let (_, _, crafted) = fixture();
    assert_eq!(crafted.len(), 8);
    for (name, (pk, message, sig, verdict)) in &crafted {
        assert_eq!(run(&[(pk, message, sig)]).is_some(), *verdict, "{name}");
    }
}

// keep: (e) advice words that the word form never produces, a wrong indicator, a high index byte, a missing or extra
// word, or a missing signature, reach the batch verifier and fail
#[test]
fn shrincs_rejects_malformed_word_forms() {
    let (signed, _, crafted) = fixture();
    let (pk, message, sig) = &signed["sf_depth38"];
    let words = word_form(sig).unwrap();
    let claim = [[&pk[..], message].concat()];
    assert!(run_words(1, &claim, words.clone()).is_some());
    for head in [words[0] + 1, words[0] - 1, words[0] | 0xFF] {
        let mut wrong = words.clone();
        wrong[0] = head;
        assert!(run_words(1, &claim, wrong).is_none(), "{head:x}");
    }
    assert!(run_words(1, &claim, words[..words.len() - 1].to_vec()).is_none());
    assert!(run_words(1, &claim, [&words[..], &[0]].concat()).is_none());
    assert!(run_words(2, &[claim[0].clone(), claim[0].clone()], words).is_none());
    let (pk, message, sig, _) = &crafted["sf_depth20"];
    let mut words = word_form(sig).unwrap();
    let claim = [[&pk[..], message].concat()];
    assert!(run_words(1, &claim, words.clone()).is_some());
    words[0] |= 1 << 32;
    assert!(run_words(1, &claim, words).is_none());
}

// keep: (d) the word form rejects a signature one byte short or long on either path, and one whose indicator names
// the other path, lengths that the specification rejects
#[test]
fn shrincs_word_form_checks_length_against_indicator() {
    let (signed, _, _) = fixture();
    let (stateful, stateless) = (&signed["sf_depth38"].2, &signed["sl_deterministic"].2);
    for sig in [stateful, stateless] {
        assert!(word_form(sig).is_some());
        assert!(word_form(&sig[..sig.len() - 1]).is_none());
        assert!(word_form(&[&sig[..], &[0]].concat()).is_none());
    }
    assert!(word_form(&[&[255], &stateful[1..]].concat()).is_none());
    assert!(word_form(&[&stateful[..1], &stateless[1..]].concat()).is_none());
}

// keep: (a) a batch of the seven reference signatures, stateful at four depths and stateless, binds every claim, in
// order
#[test]
fn shrincs_batch_of_both_paths() {
    let (signed, _, _) = fixture();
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
