//! Linear equations on the one commitment of an ordinary opening. After the
//! bridge and entry draws the verifier binds every target in list order and
//! draws one batching coefficient per equation. The claim gains the batched
//! targets and the closing weight the batched equation weights. The empty
//! list binds and draws nothing.

use super::*;
use binary_jolt_arith::linear::{CheckedEquations, Domain, LinearEquations};

pub(super) struct Equations<'a> {
    checked: CheckedEquations<'a>,
    root: Digest,
    coefficients: Vec<OpeningElement>,
}

impl Schedule {
    /// Checks a linear request against the one commitment `root` that this
    /// schedule opens, before any draw or allocation. The work bound is the
    /// commitment's coefficient count `2^μ`, which the admitted row exponent
    /// fixes. `None` is the empty list.
    pub fn check_equations<'a>(
        &self,
        list: LinearEquations<'a>,
        root: Digest,
    ) -> Result<Option<CheckedEquations<'a>>, WhirError> {
        if list.is_empty() {
            return Ok(None);
        }
        let bound = u32::try_from(self.mu())
            .ok()
            .and_then(|mu| 1usize.checked_shl(mu))
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Equations,
            })?;
        let checked = list.check(bound)?;
        checked.single(root, Domain::clear(self.mu()))?;
        Ok(Some(checked))
    }
}

impl<'a> Equations<'a> {
    pub(super) fn bind<T: FieldTranscript<F128>>(
        checked: CheckedEquations<'a>,
        root: Digest,
        transcript: &mut T,
    ) -> Result<Self, WhirError> {
        let count = checked.list().equations.len();
        let mut targets = try_vec(WhirPart::Equations, count)?;
        targets.extend(checked.targets());
        append_elements(transcript, &targets)?;
        let mut coefficients = try_vec(WhirPart::Equations, count)?;
        for _ in 0..count {
            coefficients.push(draw_element(transcript)?);
        }
        Ok(Self {
            checked,
            root,
            coefficients,
        })
    }

    pub(super) fn target(&self) -> Result<OpeningElement, WhirError> {
        Ok(self.checked.target(&self.coefficients)?)
    }

    pub(super) fn weight(&self, point: &[OpeningElement]) -> Result<OpeningElement, WhirError> {
        Ok(self.checked.weight(self.root, &self.coefficients, point)?)
    }
}
