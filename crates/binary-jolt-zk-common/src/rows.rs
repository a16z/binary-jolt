//! The rows that one recording pass writes, the identities of its opening
//! obligations, and the typed errors of recording them.
//!
//! Private coordinates are relative to the start of the binary pad range:
//! the `G` stage sends in event and lane order, then the `I` intermediate
//! slots, then the residual cells. Before the intermediate block arrives, a
//! row names the received value `u_j` of slot `j` as `ResidualVar::Witness(j)`.

use binary_jolt_transcript::event::{Encoding, EventId, Message};
use jolt_field::F128;
use jolt_zk::masking::{
    AffineRow, ProductOperand, ProductPair, ProductRow, ResidualRelation, ResidualVar,
};
use thiserror::Error;

/// An owned [`EventId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub stage: Box<str>,
    pub message: Message,
    pub member: usize,
    pub occurrence: usize,
    pub encoding: Encoding,
    pub width: usize,
}

impl From<&EventId<'_>> for Event {
    fn from(id: &EventId<'_>) -> Self {
        Self {
            stage: id.stage.into(),
            message: id.message,
            member: id.member,
            occurrence: id.occurrence,
            encoding: id.encoding,
            width: id.width,
        }
    }
}

/// A deferred opening claim: the event on the tape that produced it and its
/// ordinal among that producer's obligations in registration order. Only the
/// builder derives one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObligationId {
    producer: Event,
    ordinal: usize,
}

impl ObligationId {
    /// The next obligation of `producer` after `earlier`.
    pub fn next(producer: Event, earlier: &[ObligationId]) -> Self {
        let ordinal = earlier.iter().filter(|id| id.producer == producer).count();
        Self { producer, ordinal }
    }

    pub fn producer(&self) -> &Event {
        &self.producer
    }

    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
}

/// The counter that a [`RowError::Count`] compares with its plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counter {
    /// Reads of the open event against its width.
    Reads,
    Events,
    Slots,
    Affine,
    Products,
    /// Pairs of one product row.
    Pairs,
    Obligations,
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RowError {
    #[error("a read names pad {pad} where the open event's next pad is {expected:?}")]
    Range { pad: usize, expected: Option<usize> },
    #[error("{counter:?}: the shape plans {planned} and the record reaches {recorded}")]
    Count {
        counter: Counter,
        planned: usize,
        recorded: usize,
    },
    #[error("tape event {ordinal} repeats an earlier event")]
    Duplicate { ordinal: usize },
    #[error("tape event {ordinal} is not the planned event")]
    Order { ordinal: usize },
    #[error("an operand reads {0:?} before its definition")]
    Dependency(ResidualVar),
    #[error("product row {row} defines a slot in one pass and not in the other")]
    Definition { row: usize },
    #[error("obligation {0:?} is not recorded where the plan registers it")]
    Missing(ObligationId),
    #[error("an obligation names {0:?}, which is not on the tape")]
    Unproduced(Event),
    #[error("a slot request outside a product, which the affine operand rule never needs")]
    Auxiliary,
    #[error("the planned pads overflow an index")]
    Overflow,
}

/// The rows of one recording pass. `relation.num_witness` is the slot count,
/// and `definitions[j]` is the product row that defines slot `j`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Recorded {
    pub relation: ResidualRelation<F128>,
    pub definitions: Vec<usize>,
    pub obligations: Vec<(ObligationId, AffineRow<F128>)>,
}

impl Recorded {
    /// The relation over pads alone, with the received block in place of
    /// each slot's value.
    pub fn resolve(&self, block: &[F128]) -> Result<Resolved, RowError> {
        let relation = &self.relation;
        if block.len() != relation.num_witness {
            return Err(RowError::Count {
                counter: Counter::Slots,
                planned: relation.num_witness,
                recorded: block.len(),
            });
        }
        let form = |row: &AffineRow<F128>| substitute(row, block);
        let pair = |pair: &ProductPair<F128>| {
            Ok(ProductPair {
                x: operand(form(&pair.x.form())?),
                y: form(&pair.y)?,
            })
        };
        let products = relation
            .products
            .iter()
            .map(|row| {
                Ok(ProductRow {
                    first: pair(&row.first)?,
                    rest: row.rest.iter().map(pair).collect::<Result<_, RowError>>()?,
                    z: form(&row.z)?,
                })
            })
            .collect::<Result<_, RowError>>()?;
        Ok(Resolved {
            relation: ResidualRelation {
                affine: relation.affine.iter().map(form).collect::<Result<_, _>>()?,
                products,
                layout: relation.layout.clone(),
                num_witness: 0,
            },
            obligations: self
                .obligations
                .iter()
                .map(|(id, value)| Ok((id.clone(), form(value)?)))
                .collect::<Result<_, RowError>>()?,
        })
    }
}

/// A [`Recorded`] after the intermediate block: every row reads pads only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub relation: ResidualRelation<F128>,
    pub obligations: Vec<(ObligationId, AffineRow<F128>)>,
}

/// `Σ_x weights(x)·form(x)` as one affine form.
pub fn combine<'f>(
    terms: impl IntoIterator<Item = (F128, &'f AffineRow<F128>)>,
) -> AffineRow<F128> {
    let mut sum = AffineRow::constant(F128::default());
    for (weight, form) in terms {
        sum.constant += weight * form.constant;
        sum.terms
            .extend(form.terms.iter().map(|&(v, c)| (v, weight * c)));
    }
    sum.scale(F128::from_raw(1))
}

/// The affine batch `Σ_i ρ^i row_i`, one equation for the opening.
pub fn affine_batch(rows: &[AffineRow<F128>], rho: F128) -> AffineRow<F128> {
    let powers = std::iter::successors(Some(F128::from_raw(1)), |power| Some(*power * rho));
    combine(powers.zip(rows))
}

/// `form` as a product operand under the affine operand rule.
pub fn operand(form: AffineRow<F128>) -> ProductOperand<F128> {
    form.as_masked_operand()
        .map_or(ProductOperand::Affine(form), ProductOperand::Masked)
}

fn substitute(row: &AffineRow<F128>, block: &[F128]) -> Result<AffineRow<F128>, RowError> {
    let mut resolved = AffineRow::constant(row.constant);
    for &(variable, coefficient) in &row.terms {
        match variable {
            ResidualVar::Pad(_) => resolved.terms.push((variable, coefficient)),
            ResidualVar::Witness(slot) => {
                let value = block.get(slot).ok_or(RowError::Dependency(variable))?;
                resolved.constant += coefficient * *value;
            }
        }
    }
    Ok(resolved)
}
