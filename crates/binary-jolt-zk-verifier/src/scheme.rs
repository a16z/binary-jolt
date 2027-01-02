//! The tree tags of the private trees of a session, and the binding of a
//! private trace commitment, whose schedule depends on the row and the trace
//! exponent.

use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
use binary_jolt_verifier::transcript::{tag, SessionTranscript};
use binary_jolt_verifier::whir::error::WhirError;
use binary_jolt_verifier::whir::merkle::TreeTag;
use binary_jolt_verifier::whir::params::{ParameterSet, Schedule};
use binary_jolt_verifier::whir::verify::PrivateTrace;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use binary_jolt_verifier::whir::WhirVerifierState;
use binary_jolt_zk_common::{Object, Role, F128};

/// The leaf tag `Tag(leaf) || nonce || W(role, side, object, c, level)` of a
/// tree that the session with `nonce` creates as its commitment `c`.
pub fn tree_tag(nonce: &[u8; 16], [role, side, object, c, level]: [u64; 5]) -> TreeTag {
    let bytes = [&tag("leaf")[..], nonce].concat();
    let (lanes, _) = bytes.as_chunks::<8>();
    let lanes = lanes.iter().map(|lane| u64::from_le_bytes(*lane));
    let mut out = [0; 11];
    let words = lanes.chain([role, side, object, c, level]);
    out.iter_mut()
        .zip(words)
        .for_each(|(out, word)| *out = word);
    TreeTag(out)
}

/// The tags of a join's `levels` tail trees in the Single session with `nonce`:
/// they follow the session's `roots` standalone roots, the trace's and any
/// auxiliary root, so tail level `i` is level `i + 1` and the session's
/// commitment `roots + i`.
pub(crate) fn join_tags(nonce: &[u8; 16], roots: u64, levels: usize) -> Vec<TreeTag> {
    let (role, object) = (Role::Single.code(), Object::Join.code());
    let levels = 1..=levels as u64;
    levels
        .map(|l| tree_tag(nonce, [role, 0, object, roots - 1 + l, l]))
        .collect()
}

/// Binds the private commitment `root || answers` of `row` on its private
/// `schedule`: `W(set)` in place of the wire prefix, then the root, the sample
/// draws and the answers (`specs/zk-formats.md`, "Standalone commitment C").
/// The caller tags the state's trees with [`source_tags`].
pub(crate) fn bind_trace<T: SessionTranscript>(
    row: &RegistrationDescriptor,
    schedule: Schedule,
    (root, samples): ([u8; 32], Vec<F128>),
    transcript: &mut T,
) -> Result<WhirVerifierState, WhirError> {
    transcript.append(&u64::from(row.fields().parameter_set));
    let commitment = WhirCommitment {
        parameters: ParameterSet::UNPREFIXED,
        root,
        samples,
    };
    PrivateTrace::bind(row.hash_suite(), schedule, &commitment, transcript)
}

/// The tags of the `levels` trees of a source of `object` whose root is the commitment
/// `root` of the session of `role` with `nonce`: level `ℓ` is its commitment `root + ℓ`.
/// A join's tail trees follow the trace's ([`join_tags`]).
pub(crate) fn source_tags(
    (nonce, role, object): (&[u8; 16], Role, Object),
    root: u64,
    levels: usize,
) -> Vec<TreeTag> {
    let (role, object) = (role.code(), object.code());
    let levels = 0..levels as u64;
    levels
        .map(|l| tree_tag(nonce, [role, 0, object, root + l, l]))
        .collect()
}
