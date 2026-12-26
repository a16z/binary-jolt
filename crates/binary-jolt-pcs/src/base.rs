//! The prover's base case and close at the last private level
//! (`specs/zk-whir.md`, "Affine base case and closing").

use crate::commit::ProverState;
use crate::entry::grind;
use crate::rounds::RoundState;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::whir::base::{bind_scalars, bind_vector, draw_pair, project, BaseClose};
use binary_jolt_verifier::whir::challenge::draw_element;
use binary_jolt_verifier::whir::code::Domain;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::{FoldChallenges, RoundRecord};
use jolt_field::{One, F128};
use jolt_transcript::{FieldTranscript, ProverTranscript};

/// Binds the base case from the folded message `m_f` and weight `w_f` in
/// `dense`, the last level's overflow and fold pairs, and the base mask
/// `m_star` that `state` kept from the commit. It binds the overflow with
/// `μ_star = ⟨m_star, w_f⟩` and `e_star = ⟨N_D(m_star), w_f⟩`, grinds the
/// base site at difficulty `bits` and draws the restricted pair. It then
/// binds `m* = (1+a_star)m_f + (a_star I + b_star N_D)m_star` and
/// `h_star = C_tz(D)·m_star[D−1]`, and `dense` holds `m*`.
pub(crate) fn bind_base<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    state: &ProverState,
    dense: &mut RoundState,
    (overflow, rounds): (Vec<F128>, &[FoldChallenges]),
    (domain, d, bits): (Domain, usize, Option<GrindBits>),
) -> Result<BaseClose, WhirError> {
    let mask = state.base_mask.as_deref();
    let mask = mask.ok_or(WhirError::UnsupportedExtras { level: 0 })?;
    if mask.len() != dense.message.len() {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: dense.message.len(),
            actual: mask.len(),
        });
    }
    let (projected, h) = project(mask)?;
    let inner = |v: &[F128]| v.iter().zip(&dense.weight).map(|(&v, &w)| v * w).sum();
    let scalars = [inner(mask), inner(&projected)];
    bind_scalars(transcript, &overflow, scalars)?;
    let nonce = grind(transcript, bits)?;
    let [a, b] = draw_pair(transcript, mask.len(), (domain, d), rounds)?;
    for ((m, &r), &n) in dense.message.iter_mut().zip(mask).zip(&projected) {
        *m = (F128::one() + a) * *m + a * r + b * n;
    }
    bind_vector(transcript, &dense.message, h)?;
    Ok(BaseClose {
        overflow,
        scalars,
        nonce,
        masked: dense.message.clone(),
        h,
    })
}

/// Runs a closing round over the first `rows` coefficients of `m*` and `w_f`
/// in `dense` for each difficulty in `bits`: binds `[u_0, u_2]`, grinds and
/// folds by the drawn challenge. Returns the records and their nonces.
#[expect(clippy::type_complexity, reason = "the records and their nonces")]
pub(crate) fn close_main<T: FieldTranscript<F128> + ProverTranscript>(
    transcript: &mut T,
    dense: &mut RoundState,
    rows: usize,
    bits: &[Option<GrindBits>],
) -> Result<(Vec<[F128; 2]>, Vec<Option<u32>>), WhirError> {
    dense.message.truncate(rows);
    dense.weight.truncate(rows);
    let (mut records, mut nonces) = (Vec::new(), Vec::new());
    for &bits in bits {
        let record = dense.coefficients()?;
        RoundRecord::Scalar(record).append(transcript);
        nonces.push(grind(transcript, bits)?);
        dense.fold(draw_element(transcript)?, false)?;
        records.push(record);
    }
    Ok((records, nonces))
}
