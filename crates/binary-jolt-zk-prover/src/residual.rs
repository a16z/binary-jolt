//! The prover of the residual zero-check: the intermediate block, the mask
//! sum, the rounds of the sum-check on `U + εG` and the endpoint, in the
//! order that `binary_jolt_zk_verifier::residual::verify` binds them.

use binary_jolt_verifier::transcript::SessionTranscript;
use binary_jolt_zk_common::residual::{mask_term, Cells, Tables, DEGREE};
use binary_jolt_zk_common::rows::{Counter, RowError};
use binary_jolt_zk_common::{AffineRow, Encoding, EventId, Message, PadIndex, Sends, F128};
use binary_jolt_zk_verifier::residual::{batch_draws, cover, draw, round_challenge};
use binary_jolt_zk_verifier::rows::{Plan, Recorded};
use binary_jolt_zk_verifier::{ResidualError, ResidualProof};

use crate::seed::{Session, StreamError};

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic is how a test fails"
)]
mod tests;

const ZERO: F128 = F128::from_raw(0);

/// The residual cells in [`Cells`] order from the session's residual streams,
/// sized by the counting plan so that they are committed before the first
/// challenge. Each of the four streams starts at slot zero.
pub fn cells(plan: &Plan, session: &Session<'_>) -> Result<Vec<F128>, StreamError> {
    let masks = Cells {
        base: 0,
        k: plan.rounds(),
    }
    .masks() as u64;
    let mut cells = session.binary_mask(0..masks)?;
    cells.extend(session.cover_a(0..1)?);
    cells.extend(session.cover_b(0..1)?);
    cells.extend(session.target_pad(0..1)?);
    Ok(cells)
}

/// The intermediate block `u_j = L_j R_j + p_{G+j}` in slot order, where
/// `pads` holds the private coordinates of the stage sends and the slots.
pub fn intermediates(recorded: &Recorded, pads: &[F128]) -> Result<Vec<F128>, ResidualError> {
    let relation = recorded.relation();
    let layout = &relation.layout;
    if pads.len() != layout.num_pads {
        return Err(cell_count(layout.num_pads, pads.len()));
    }
    let mut block = Vec::with_capacity(relation.num_witness);
    for (slot, &row) in recorded.definitions().iter().enumerate() {
        let row = relation.products.get(row).ok_or(RowError::Overflow)?;
        let pad = AffineRow::masked(ZERO, PadIndex(layout.auxiliary.start + slot));
        let mut sum = value(&pad, pads, &[])?;
        for pair in row.pairs() {
            sum += value(&pair.x.form(), pads, &block)? * value(&pair.y, pads, &block)?;
        }
        block.push(sum);
    }
    Ok(block)
}

/// Sends, binds and returns the residual's fields. `cells` comes from
/// [`cells`]. The fields are already hidden, so `sends` adds no pad, and the
/// proof carries what it returns. An empty intermediate block sends nothing.
pub fn prove<T: SessionTranscript, S: Sends<F128>>(
    recorded: &Recorded,
    pads: &[F128],
    cells: &[F128],
    transcript: &mut T,
    sends: &mut S,
) -> Result<ResidualProof, ResidualError> {
    let k = recorded.cells().k;
    let planned = recorded.cells().count();
    let Some((masks, &[xi_a, xi_b, pi_c])) = cells.split_last_chunk::<3>() else {
        return Err(cell_count(planned, cells.len()));
    };
    if cells.len() != planned {
        return Err(cell_count(planned, cells.len()));
    }
    let mut send = Sender { sends, transcript };
    let intermediates = match intermediates(recorded, pads)? {
        block if block.is_empty() => block,
        block => send.fields("intermediates", Message::Input, 0, &block),
    };
    let resolved = recorded.resolve(&intermediates)?;
    let products = &resolved.relation.products;
    let (_, tau) = batch_draws(send.transcript, products.len())?;
    let mut tables = Tables::new(products, &tau, ZERO, |row| value(row, pads, &[]))?;
    let mask = |prefix: &[F128]| {
        let mut sum = [ZERO; DEGREE + 1];
        for (index, &sigma) in masks.iter().enumerate() {
            let term = mask_term(index / DEGREE, index % DEGREE, k, prefix);
            for (slot, coefficient) in sum.iter_mut().zip(term) {
                *slot += sigma * coefficient;
            }
        }
        sum
    };
    let [mask_sum] = send.array(Message::Input, 0, [mask(&[]).iter().skip(1).copied().sum()])?;
    let epsilon = draw(send.transcript)?;
    let (mut alpha, mut rounds) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for round in 0..k {
        let mut poly = mask(&alpha);
        let residual = round_poly(&tables, round, [xi_a, xi_b]);
        for (slot, coefficient) in poly.iter_mut().zip(residual) {
            *slot += epsilon * coefficient;
        }
        let [c0, _, c2, c3, c4] = poly;
        rounds.push(send.array(Message::Round, round, [c0, c2, c3, c4])?);
        let challenge = round_challenge(send.transcript, round)?;
        for table in [&mut tables.w, &mut tables.a, &mut tables.b, &mut tables.c] {
            fold(table, challenge);
        }
        let covered = match round {
            0 => Some((&mut tables.a, xi_a)),
            1 => Some((&mut tables.b, xi_b)),
            _ => None,
        };
        if let Some((table, xi)) = covered {
            for entry in table.iter_mut() {
                *entry += xi * cover(challenge);
            }
        }
        alpha.push(challenge);
    }
    let first = |table: &[F128]| table.first().copied().unwrap_or_default();
    let endpoint = [first(&tables.a), first(&tables.b), first(&tables.c) + pi_c];
    Ok(ResidualProof {
        intermediates,
        mask_sum,
        rounds,
        endpoint: send.array(Message::Output, 0, endpoint)?,
    })
}

struct Sender<'a, T, S> {
    sends: &'a mut S,
    transcript: &'a mut T,
}

impl<T: SessionTranscript, S: Sends<F128>> Sender<'_, T, S> {
    /// Writes and binds the sink's copy of `fields` and returns that copy.
    fn fields(
        &mut self,
        stage: &str,
        message: Message,
        occurrence: usize,
        fields: &[F128],
    ) -> Vec<F128> {
        let event = EventId {
            stage,
            message,
            member: 0,
            occurrence,
            encoding: Encoding::Vector,
            width: fields.len(),
        };
        let sent = self.sends.send(&event, fields).into_owned();
        self.transcript.append_values(&sent);
        sent
    }

    fn array<const N: usize>(
        &mut self,
        message: Message,
        occurrence: usize,
        fields: [F128; N],
    ) -> Result<[F128; N], ResidualError> {
        let sent = self.fields("binary-residual", message, occurrence, &fields);
        let got = sent.len();
        sent.try_into()
            .map_err(|_| ResidualError::Width { expected: N, got })
    }
}

fn cell_count(planned: usize, recorded: usize) -> ResidualError {
    RowError::Count {
        counter: Counter::Cells,
        planned,
        recorded,
    }
    .into()
}

fn value(form: &AffineRow<F128>, pads: &[F128], block: &[F128]) -> Result<F128, RowError> {
    form.terms
        .iter()
        .try_fold(form.constant, |sum, &(variable, coefficient)| {
            let value = variable.value(pads, block);
            Ok(sum + coefficient * value.map_err(|_| RowError::Dependency(variable))?)
        })
}

/// `Σ_x W(X, x) (A'(X, x) B'(X, x) − C(X, x))` over the tables bound so far,
/// with `covers` the multipliers of the cover on coordinates zero and one.
fn round_poly(tables: &Tables<F128>, round: usize, covers: [F128; 2]) -> [F128; DEGREE + 1] {
    let lines = |table: &[F128]| {
        let (pairs, _) = table.as_chunks::<2>();
        pairs
            .iter()
            .map(|&[lo, hi]| [lo, lo + hi])
            .collect::<Vec<_>>()
    };
    let [w, a, b, c] = [&tables.w, &tables.a, &tables.b, &tables.c].map(|t| lines(t));
    let covered = |[lo, linear]: [F128; 2], xi: F128, at: usize| {
        let xi = if round == at { xi } else { ZERO };
        [lo, linear + xi, xi]
    };
    let mut sum = [ZERO; DEGREE + 1];
    for (((w, a), b), c) in w.into_iter().zip(a).zip(b).zip(c) {
        let mut product = mul(&covered(a, covers[0], 0), &covered(b, covers[1], 1));
        for (slot, c) in product.iter_mut().zip(c) {
            *slot += c;
        }
        for (slot, term) in sum.iter_mut().zip(mul(&w, &product)) {
            *slot += term;
        }
    }
    sum
}

fn mul(x: &[F128], y: &[F128]) -> [F128; DEGREE + 1] {
    let mut out = [ZERO; DEGREE + 1];
    for (shift, &coefficient) in x.iter().enumerate() {
        for (slot, &term) in out.iter_mut().skip(shift).zip(y) {
            *slot += coefficient * term;
        }
    }
    out
}

fn fold(table: &mut Vec<F128>, challenge: F128) {
    let (pairs, _) = table.as_chunks::<2>();
    *table = pairs
        .iter()
        .map(|&[lo, hi]| lo + challenge * (lo + hi))
        .collect();
}
