//! `LinkCycle_P` and `LinkCycle_{B,c}` as hosted members of `router.cycles`.

use super::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw, PortLinkDraws, PortLinkValues, PortLinks,
};
use crate::claims::router_cycle::ports::{link_pairs, ClassLinkClaims, FlagLinkClaims, PortCells};
use crate::domain::{Pairs, StageDomain};
use crate::proof::RouterCycleValues;
use crate::stages::hosted::HostedMember;
use jolt_field::F128;
use jolt_verifier::VerifierError;

fn error(reason: String) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "router.cycles:ports".to_owned(),
        reason,
    }
}

/// One port link over the `log_T` cycle rounds, hosted after the native links.
/// Its endpoint is `r_3`, where its terminal value reads only its outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortLinkMember {
    degrees: Vec<usize>,
    z_link: F128,
    outputs: Vec<F128>,
    final_claim: F128,
}

impl PortLinkMember {
    /// A flag family's member; `r_bit` is the six-coordinate word point.
    pub fn flag(
        link: &FlagLink,
        draw: &FlagLinkDraw,
        z_link: F128,
        claims: &FlagLinkClaims,
        log_T: usize,
        r_bit: &[F128],
    ) -> Result<Self, VerifierError> {
        let codes = link
            .codes(r_bit)
            .map_err(|source| error(source.to_string()))?;
        Ok(Self {
            degrees: vec![2; log_T],
            z_link,
            outputs: claims.outputs(link)?,
            final_claim: claims.final_claim(link, draw, &codes)?,
        })
    }

    pub fn class(
        link: &ClassLink,
        draw: &ClassLinkDraw,
        z_link: F128,
        claims: &ClassLinkClaims,
        log_T: usize,
    ) -> Result<Self, VerifierError> {
        Ok(Self {
            degrees: vec![2; log_T],
            z_link,
            outputs: claims.outputs(link)?,
            final_claim: claims.final_claim(link, draw)?,
        })
    }
}

impl PortLinks {
    /// The members in hosting order, flag families then classes, from the wire
    /// values and the router's cells.
    pub fn members(
        &self,
        draws: &PortLinkDraws,
        values: &PortLinkValues,
        router: &RouterCycleValues,
        log_T: usize,
        r_bit: &[F128],
    ) -> Result<Vec<PortLinkMember>, VerifierError> {
        let Some(cells) = self.cells(draws, values, router)? else {
            return Ok(Vec::new());
        };
        let mut members = Vec::with_capacity(self.flags.len() + self.classes.len());
        for ((link, draw), value) in self.flags.iter().zip(&draws.flags).zip(&values.flags) {
            let claims = FlagLinkClaims {
                weights: value.weights.clone(),
                cells,
                count: value.count,
            };
            members.push(PortLinkMember::flag(
                link,
                draw,
                value.z_link,
                &claims,
                log_T,
                r_bit,
            )?);
        }
        for ((link, draw), value) in self.classes.iter().zip(&draws.classes).zip(&values.classes) {
            let claims = ClassLinkClaims {
                weight: value.weight,
                cells,
            };
            members.push(PortLinkMember::class(
                link,
                draw,
                value.z_link,
                &claims,
                log_T,
            )?);
        }
        Ok(members)
    }

    /// Each link's terminal pairs over the domain, in [`Self::members`] order.
    pub fn pairs<D: StageDomain>(
        &self,
        domain: &D,
        draws: &PortLinkDraws,
        values: &PortLinkValues<D::Value>,
        router: &RouterCycleValues<D::Value>,
        r_bit: &[F128],
    ) -> Result<Vec<Pairs<D::Value>>, VerifierError> {
        let Some(cells) = self.cells(draws, values, router)? else {
            return Ok(Vec::new());
        };
        let source = |source| cells.source(source);
        let mut pairs = Vec::with_capacity(self.flags.len() + self.classes.len());
        for ((link, draw), value) in self.flags.iter().zip(&draws.flags).zip(&values.flags) {
            let codes = link.codes(r_bit).map_err(|e| error(e.to_string()))?;
            let terms = link.terms(draw, &codes)?;
            pairs.push(link_pairs(domain, &terms, &value.weights, source)?);
        }
        for ((link, draw), value) in self.classes.iter().zip(&draws.classes).zip(&values.classes) {
            let weights = std::slice::from_ref(&value.weight);
            pairs.push(link_pairs(domain, &link.terms(draw)?, weights, source)?);
        }
        Ok(pairs)
    }

    /// The router cells every link reads, `None` without links. `Advice(r_3)`
    /// must be sent and the `inc_link` cell present whenever a link is.
    fn cells<V: Clone>(
        &self,
        draws: &PortLinkDraws,
        values: &PortLinkValues<V>,
        router: &RouterCycleValues<V>,
    ) -> Result<Option<PortCells<V>>, VerifierError> {
        if draws.flags.len() != self.flags.len()
            || values.flags.len() != self.flags.len()
            || draws.classes.len() != self.classes.len()
            || values.classes.len() != self.classes.len()
        {
            return Err(error("port link values do not match the links".to_owned()));
        }
        if self.is_empty() {
            return Ok(None);
        }
        let inc_link = router.inc.as_ref().or(values.inc_link.as_ref());
        let (Some(inc_link), Some(advice)) = (inc_link, &router.advice) else {
            return Err(error(
                "a port link needs inc_link and Advice(r_3)".to_owned(),
            ));
        };
        Ok(Some(PortCells {
            inc_link: inc_link.clone(),
            rs1_value: router.rs1_value.clone(),
            rs2_value: router.rs2_value.clone(),
            rd_pre_value: router.rd_pre_value.clone(),
            advice: advice.clone(),
            imm: router.imm.clone(),
        }))
    }
}

impl HostedMember for PortLinkMember {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.z_link
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        if point.len() != self.degrees.len() {
            return Err(error(format!(
                "endpoint has {} coordinates, not {}",
                point.len(),
                self.degrees.len()
            )));
        }
        Ok(self.final_claim)
    }
}
