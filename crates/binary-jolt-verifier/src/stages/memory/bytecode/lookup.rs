//! The endpoint lookup of a zero-knowledge row (`specs/zk-hidden-shape.md`,
//! "Private halt and advice"), after the last column reduction:
//! `Σ_k E(h,k) [λV(k) + μW(k) + νH(k)] = λ + μ pack(f) + ν`.

use super::verify::HaltEndpoint;
use crate::commitment::BitsCommitmentScheme;
use crate::domain::{Factor, StageDomain, Sum};
use crate::error::BinaryJoltVerifierError;
use crate::proof::stream::{Channel, Source};
use crate::public::bytecode::{endpoint_target, HaltTables};
use crate::statement::CheckedInputs;
use crate::transcript::absorb_send;
use binary_jolt_arith::{BitsRow, Grid};
use binary_jolt_transcript::event::{Encoding, EventId, Message};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::DegreeSchedule;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

type Read<T> = Result<T, BinaryJoltVerifierError>;

pub const STAGE: &str = "memory.lookup";
pub const DEGREE: usize = 2;

/// The lookup tables of `checked`, with `H` from the public rows or else from
/// `rows`, and whether the program is committed.
pub fn tables<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    rows: Option<&[BitsRow]>,
) -> Read<(HaltTables, bool)> {
    let view = checked.bytecode_view()?;
    let grid = Grid::for_configuration(view.pc_base(), view.extent(), view.configuration());
    let claim = (view.configuration(), checked.statement().device.panic);
    let tables = HaltTables::new(&grid, view.log_K(), claim, view.rows().or(rows));
    Ok((tables.map_err(failure)?, view.rows().is_none()))
}

fn failure(reason: impl ToString) -> BinaryJoltVerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
    .into()
}

/// Draws `λ, μ, ν` in that order.
pub fn draw(transcript: &mut impl FieldTranscript<F128>) -> Read<[F128; 3]> {
    let mut draw = || transcript.challenge();
    Ok([draw()?, draw()?, draw()?])
}

/// A send of the lookup: round `occurrence` of width [`DEGREE`], or a
/// committed program's exit `H(r)` of width one.
pub fn event(message: Message, occurrence: usize, width: usize) -> EventId<'static> {
    EventId {
        stage: STAGE,
        message,
        member: 0,
        occurrence,
        encoding: Encoding::Vector,
        width,
    }
}

/// Runs the lookup on `endpoint`, which only a zero-knowledge row has.
pub(crate) fn verify_stream<'a, S: BitsCommitmentScheme, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    endpoint: Option<HaltEndpoint<D::Value>>,
    channel: &mut Channel<'a, impl Source<'a>, impl FieldTranscript<F128>>,
    domain: &mut D,
) -> Read<()> {
    let Some(HaltEndpoint { f, h }) = endpoint else {
        return Ok(());
    };
    let (tables, _) = tables(checked, None)?;
    let coefficients = draw(&mut channel.transcript)?;
    let target = endpoint_target(domain, &f, coefficients);
    let schedule = DegreeSchedule::binary_uniform(h.len(), DEGREE);
    let (r, claim) =
        channel.reduce_framed_in(STAGE, Encoding::Vector, &schedule, target, domain)?;
    let (public, halt) = tables.at(&r).map_err(failure)?;
    let halt = if let Some(halt) = halt {
        Factor::Public(halt)
    } else {
        let [sent] = channel.stream.values()?;
        absorb_send(&mut channel.transcript, &[sent]);
        domain.receive(&event(Message::Output, 0, 1));
        Factor::Private(domain.private(sent)?)
    };
    check(domain, (&h, &r), coefficients, (public, halt), &claim)
}

/// Checks `claim = E(h,r) [λV(r) + μW(r) + νH(r)]`. The factors of `E` fold
/// from the left in increasing bit order, and a private `H(r)` makes the
/// bracket the last factor.
fn check<D: StageDomain>(
    domain: &mut D,
    (h, r): (&[D::Value], &[F128]),
    [lambda, mu, nu]: [F128; 3],
    ([v, w], halt): ([F128; 2], Factor<D::Value>),
    claim: &D::Value,
) -> Read<()> {
    let mut factors: Vec<_> = (h.iter().zip(r))
        .map(|(h, r)| domain.add(h, &domain.constant(*r + F128::one())))
        .collect();
    let public = lambda * v + mu * w;
    let weight = match halt {
        Factor::Public(halt) => public + nu * halt,
        Factor::Private(halt) => {
            factors.push(domain.add_scaled(&domain.constant(public), &halt, nu));
            F128::one()
        }
    };
    let mut sum = Sum::new(domain.constant(F128::zero()));
    sum.add_chain(domain, factors.into_iter(), weight)?;
    (sum.check(domain, claim))
        .map_err(|error| D::error(error, || failure("the lookup's final claim disagrees")))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixtures fail by assertion")]
mod tests {
    use super::*;
    use crate::points::eq_index;
    use jolt_transcript::{ClaimDomain, ClearDomain};

    type Mismatch = <ClearDomain as ClaimDomain<F128>>::Error;

    /// Clear arithmetic that counts intermediate products and final pairs.
    #[derive(Default)]
    struct Counted(usize, usize);

    impl ClaimDomain<F128> for Counted {
        type Value = F128;
        type Error = Mismatch;
        fn constant(&self, value: F128) -> F128 {
            value
        }
        fn add(&self, x: &F128, y: &F128) -> F128 {
            *x + *y
        }
        fn scale(&self, x: &F128, weight: F128) -> F128 {
            *x * weight
        }
        fn define_auxiliary(&mut self, value: F128) -> Result<F128, Mismatch> {
            Ok(value)
        }
        fn product(&mut self, x: F128, y: F128) -> Result<F128, Mismatch> {
            self.0 += 1;
            Ok(x * y)
        }
        fn products_into(
            &mut self,
            first: (F128, F128),
            rest: Vec<(F128, F128)>,
            target: F128,
        ) -> Result<(), Mismatch> {
            self.1 += 1 + rest.len();
            ClearDomain.products_into(first, rest, target)
        }
        fn check_zero(&mut self, value: F128) -> Result<(), Mismatch> {
            ClearDomain.check_zero(value)
        }
    }

    impl StageDomain for Counted {
        fn private(&mut self, wire: F128) -> Read<F128> {
            Ok(wire)
        }
        fn error(
            _: Mismatch,
            mismatch: impl FnOnce() -> BinaryJoltVerifierError,
        ) -> BinaryJoltVerifierError {
            mismatch()
        }
    }

    // keep: (c) the final check folds `n − 2` intermediate products and one pair with a
    // public bracket (none and an affine check at `n = 1`) and `n − 1` and one pair with a
    // private one, and accepts exactly `eq(h,r)` times the bracket
    #[test]
    fn the_final_check_counts_its_products_and_accepts_the_reduced_claim() {
        let [lambda, mu, nu, v, w, halt] = [3, 5, 7, 2, 13, 11].map(F128::from_raw);
        let bracket = lambda * v + mu * w + nu * halt;
        for n in 1..5 {
            let r: Vec<_> = (9..).take(n).map(F128::from_raw).collect();
            let h: Vec<_> = (0..n)
                .map(|l| F128::from_raw(u128::from(l % 2 == 1)))
                .collect();
            let claim = eq_index(&r, 0b1010 & ((1 << n) - 1)).unwrap() * bracket;
            for (private, counts) in [
                (false, (n.saturating_sub(2), usize::from(n > 1))),
                (true, (n - 1, 1)),
            ] {
                let run = |claim: F128| {
                    let factor = if private {
                        Factor::Private(halt)
                    } else {
                        Factor::Public(halt)
                    };
                    let mut domain = Counted::default();
                    let result = check(
                        &mut domain,
                        (&h, &r),
                        [lambda, mu, nu],
                        ([v, w], factor),
                        &claim,
                    );
                    (result.is_ok(), (domain.0, domain.1))
                };
                assert_eq!(run(claim), (true, counts), "{n} {private}");
                assert!(!run(claim + F128::one()).0);
            }
        }
    }
}
