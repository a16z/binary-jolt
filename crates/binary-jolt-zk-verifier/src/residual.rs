//! The affine batch and the residual zero-check: from the intermediate block
//! to the ordered equations on the private coordinates that the opening must
//! prove. Each equation is an affine row `b + ⟨a, p⟩ = 0`, and the residual
//! cells follow the stage sends and intermediate slots (`Cells`).

use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::sumcheck::round;
use binary_jolt_verifier::transcript::SessionTranscript;
use binary_jolt_verifier::{ClearDomain, WireFormat};
use binary_jolt_zk_common::residual::{eq_table, mask_term, row_variables, Tables, DEGREE};
use binary_jolt_zk_common::rows::{affine_batch, combine, ObligationId, RowError};
use binary_jolt_zk_common::{AffineRow, PadIndex, ResidualVar, F128};
use thiserror::Error;

use crate::rows::{Recorded, Resolved};
use crate::tag::{absorb_send, absorb_tag};

/// Draws of each covered coordinate before the sampler gives up.
pub const COVER_ATTEMPTS: usize = 4;

const ONE: F128 = F128::from_raw(1);

/// The transmitted fields, from the intermediate block to the endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidualProof {
    pub intermediates: Vec<F128>,
    pub mask_sum: F128,
    /// Each round's constant term, then its coefficients of degree two to `d`.
    pub rounds: Vec<[F128; DEGREE]>,
    /// `(a, b, c)`.
    pub endpoint: [F128; 3],
    /// One nonce for each positive grinding site, in event order.
    pub nonces: Vec<u64>,
}

/// An equation of the residual suffix of the opening list, in list order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Equation {
    AffineBatch,
    MaskSum,
    /// `A(α) + ξ_A (α_1² − α_1) = a`.
    CoverA,
    /// `B(α) + ξ_B (α_2² − α_2) = b`.
    CoverB,
    /// `C(α) + π_C = c`.
    Target,
    /// `U(α) + q π_C = v − q (a b − c)`.
    Combined,
}

/// The stage obligations, then the residual suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Opening {
    pub obligations: Vec<(ObligationId, AffineRow<F128>)>,
    pub equations: [(Equation, AffineRow<F128>); 6],
}

#[derive(Debug, Error)]
pub enum ResidualError {
    #[error(transparent)]
    Rows(#[from] RowError),
    #[error("the residual sends {got} rounds where its layout has {expected}")]
    Rounds { expected: usize, got: usize },
    #[error("the send sink returns {got} fields for an event of width {expected}")]
    Width { expected: usize, got: usize },
    #[error("no draw of covered coordinate {0} fell outside {{0, 1}}")]
    Exhausted(usize),
    #[error("the grind before the {0:?} draw fails")]
    Grind(Site),
    #[error("the residual carries {got} nonces where its sites need {expected}")]
    Nonces { expected: usize, got: usize },
    #[error(transparent)]
    Transcript(#[from] BinaryJoltVerifierError),
}

/// The challenge of residual round `round`, outside `{0, 1}` for the two
/// covered coordinates.
pub fn round_challenge<T: SessionTranscript>(
    transcript: &mut T,
    round: usize,
) -> Result<F128, ResidualError> {
    match round {
        0 | 1 => outside_boolean(round, || draw(transcript)),
        _ => draw(transcript),
    }
}

/// The first of [`COVER_ATTEMPTS`] draws that is neither zero nor one.
pub fn outside_boolean(
    coordinate: usize,
    mut draw: impl FnMut() -> Result<F128, ResidualError>,
) -> Result<F128, ResidualError> {
    for _ in 0..COVER_ATTEMPTS {
        let value = draw()?;
        if value != F128::default() && value != ONE {
            return Ok(value);
        }
    }
    Err(ResidualError::Exhausted(coordinate))
}

pub fn draw<T: SessionTranscript>(transcript: &mut T) -> Result<F128, ResidualError> {
    let value = transcript
        .challenge()
        .map_err(BinaryJoltVerifierError::from)?;
    Ok(value)
}

/// `X² − X` at a covered coordinate.
pub fn cover(x: F128) -> F128 {
    x * x + x
}

/// A grinding site of the residual, in event order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    Rho,
    Tau,
    Epsilon,
    Round(usize),
}

/// The residual's difficulties, which the admitted zero-knowledge schedule
/// supplies. Every round message has degree `d`, so one difficulty serves
/// every round.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Grinds {
    pub rho: Option<GrindBits>,
    pub tau: Option<GrindBits>,
    pub epsilon: Option<GrindBits>,
    pub round: Option<GrindBits>,
}

impl Grinds {
    /// The difficulty at `site`: `None` where the site is free or the recorded
    /// shape has no such draw (`τ` over at most one row, a round past `k`).
    pub fn at(&self, site: Site, recorded: &Recorded) -> Option<GrindBits> {
        match site {
            Site::Rho => self.rho,
            Site::Tau => self.tau.filter(|_| tau_len(recorded) > 0),
            Site::Epsilon => self.epsilon,
            Site::Round(round) => self.round.filter(|_| round < recorded.cells().k),
        }
    }

    /// The number of nonces a residual proof of this shape carries.
    pub fn nonces(&self, recorded: &Recorded) -> usize {
        let rounds = (0..recorded.cells().k).map(Site::Round);
        [Site::Rho, Site::Tau, Site::Epsilon]
            .into_iter()
            .chain(rounds)
            .filter(|&site| self.at(site, recorded).is_some())
            .count()
    }
}

fn tau_len(recorded: &Recorded) -> usize {
    row_variables(recorded.relation().products.len())
}

/// One side of the residual: the prover computes and sends each vector, and
/// the verifier reads it from the proof. [`bind`] frames and absorbs what the
/// side returns.
pub trait Side<T> {
    fn intermediates(&mut self) -> Result<Vec<F128>, ResidualError>;
    fn mask_sum(&mut self, resolved: &Resolved, tau: &[F128]) -> Result<F128, ResidualError>;
    fn round(
        &mut self,
        round: usize,
        epsilon: F128,
        alpha: &[F128],
    ) -> Result<[F128; DEGREE], ResidualError>;
    fn challenge(&mut self, round: usize, challenge: F128);
    fn endpoint(&mut self) -> Result<[F128; 3], ResidualError>;
    /// The nonce of a positive site, at the transcript state before it.
    fn nonce(&mut self, transcript: &T, bits: GrindBits) -> Result<Option<u64>, ResidualError>;
}

/// The bound residual: its proof, the resolved relation and every draw.
pub struct Bound {
    pub proof: ResidualProof,
    pub resolved: Resolved,
    pub rho: F128,
    pub tau: Vec<F128>,
    pub epsilon: F128,
    pub alpha: Vec<F128>,
}

/// The one event order of the residual, for the prover and the verifier.
/// A block tag comes before the sends at its site, and a grind before the
/// draw that follows it.
pub fn bind<T: SessionTranscript, S: Side<T>>(
    recorded: &Recorded,
    grinds: &Grinds,
    side: &mut S,
    transcript: &mut T,
) -> Result<Bound, ResidualError> {
    let mut nonces = Vec::new();
    let mut grind = |site, side: &mut S, transcript: &mut T| {
        let Some(bits) = grinds.at(site, recorded) else {
            return Ok(());
        };
        let nonce = side.nonce(transcript, bits)?;
        transcript
            .check_public_grind(bits.get().into(), nonce)
            .map_err(|_| ResidualError::Grind(site))?;
        nonces.extend(nonce);
        Ok::<_, ResidualError>(())
    };
    absorb_tag(transcript, "intermediates");
    let intermediates = side.intermediates()?;
    absorb_send(transcript, &intermediates);
    let resolved = recorded.resolve(&intermediates)?;
    grind(Site::Rho, side, transcript)?;
    let rho = draw(transcript)?;
    grind(Site::Tau, side, transcript)?;
    let tau = (0..tau_len(recorded))
        .map(|_| draw(transcript))
        .collect::<Result<Vec<_>, _>>()?;
    absorb_tag(transcript, "binary-residual");
    let mask_sum = side.mask_sum(&resolved, &tau)?;
    absorb_send(transcript, &[mask_sum]);
    grind(Site::Epsilon, side, transcript)?;
    let epsilon = draw(transcript)?;
    let k = recorded.cells().k;
    let (mut alpha, mut rounds) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for round in 0..k {
        let message = side.round(round, epsilon, &alpha)?;
        absorb_send(transcript, &message);
        grind(Site::Round(round), side, transcript)?;
        let challenge = round_challenge(transcript, round)?;
        side.challenge(round, challenge);
        alpha.push(challenge);
        rounds.push(message);
    }
    let endpoint = side.endpoint()?;
    absorb_send(transcript, &endpoint);
    Ok(Bound {
        proof: ResidualProof {
            intermediates,
            mask_sum,
            rounds,
            endpoint,
            nonces,
        },
        resolved,
        rho,
        tau,
        epsilon,
        alpha,
    })
}

struct Reader<'a> {
    proof: &'a ResidualProof,
    nonces: usize,
}

impl<T> Side<T> for Reader<'_> {
    fn intermediates(&mut self) -> Result<Vec<F128>, ResidualError> {
        Ok(self.proof.intermediates.clone())
    }
    fn mask_sum(&mut self, _: &Resolved, _: &[F128]) -> Result<F128, ResidualError> {
        Ok(self.proof.mask_sum)
    }
    fn round(
        &mut self,
        round: usize,
        _: F128,
        _: &[F128],
    ) -> Result<[F128; DEGREE], ResidualError> {
        let got = self.proof.rounds.len();
        let expected = round + 1;
        self.proof
            .rounds
            .get(round)
            .copied()
            .ok_or(ResidualError::Rounds { expected, got })
    }
    fn challenge(&mut self, _: usize, _: F128) {}
    fn endpoint(&mut self) -> Result<[F128; 3], ResidualError> {
        Ok(self.proof.endpoint)
    }
    fn nonce(&mut self, _: &T, _: GrindBits) -> Result<Option<u64>, ResidualError> {
        self.nonces += 1;
        Ok(self.proof.nonces.get(self.nonces - 1).copied())
    }
}

/// Binds the residual's sends and returns the equations that the opening
/// must prove. It accepts nothing by itself, and it checks the slot, round
/// and nonce counts before it binds anything.
pub fn verify<T: SessionTranscript>(
    recorded: &Recorded,
    proof: &ResidualProof,
    grinds: &Grinds,
    transcript: &mut T,
) -> Result<Opening, ResidualError> {
    recorded.check_slots(&proof.intermediates)?;
    let cells = recorded.cells();
    if proof.rounds.len() != cells.k {
        return Err(ResidualError::Rounds {
            expected: cells.k,
            got: proof.rounds.len(),
        });
    }
    let expected = grinds.nonces(recorded);
    if proof.nonces.len() != expected {
        let got = proof.nonces.len();
        return Err(ResidualError::Nonces { expected, got });
    }
    let mut reader = Reader { proof, nonces: 0 };
    let bound = bind(recorded, grinds, &mut reader, transcript)?;
    let Bound {
        resolved,
        rho,
        tau,
        epsilon,
        alpha,
        ..
    } = bound;
    let relation = &resolved.relation;
    let zero = AffineRow::constant(F128::default());
    let tables = Tables::new(&relation.products, &tau, zero, |row| {
        Ok::<_, RowError>(row.clone())
    })?;
    let mut claim = proof.mask_sum;
    for (message, &challenge) in proof.rounds.iter().zip(&alpha) {
        let format = WireFormat::Compressed;
        claim = round::evaluate(&ClearDomain, format, message, &claim, challenge)
            .ok_or(RowError::Overflow)?;
    }

    let [a, b, c] = proof.endpoint;
    let at = eq_table(&alpha);
    let q = epsilon * at.iter().zip(&tables.w).map(|(x, w)| *x * *w).sum::<F128>();
    let pad = |index| ResidualVar::Pad(PadIndex(index));
    let masks = |constant, weight: &dyn Fn(usize, usize) -> F128| {
        let mut form = AffineRow::constant(constant);
        for i in 0..=cells.k {
            let terms = (0..DEGREE).map(|e| (pad(cells.mask(i, e)), weight(i, e)));
            form.terms.extend(terms);
        }
        form
    };
    let factor = |table: &[AffineRow<F128>], cell, coefficient, sent| {
        let mut form = combine(at.iter().copied().zip(table));
        form.terms.push((pad(cell), coefficient));
        form.constant += sent;
        form
    };
    let [first, second] = [0, 1].map(|j| alpha.get(j).map_or(ONE, |&x| cover(x)));
    let mut combined = masks(claim + q * (a * b + c), &|i, e| {
        mask_term(i, e, cells.k, &alpha)[0]
    });
    combined.terms.push((pad(cells.target()), q));
    let mask_sum = |i, e| mask_term(i, e, cells.k, &[]).iter().skip(1).copied().sum();
    Ok(Opening {
        equations: [
            (Equation::AffineBatch, affine_batch(&relation.affine, rho)),
            (Equation::MaskSum, masks(proof.mask_sum, &mask_sum)),
            (
                Equation::CoverA,
                factor(&tables.a, cells.cover_a(), first, a),
            ),
            (
                Equation::CoverB,
                factor(&tables.b, cells.cover_b(), second, b),
            ),
            (Equation::Target, factor(&tables.c, cells.target(), ONE, c)),
            (Equation::Combined, combined),
        ],
        obligations: resolved.obligations,
    })
}
