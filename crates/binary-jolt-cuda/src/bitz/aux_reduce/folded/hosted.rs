//! A hosted auxiliary member over the immutable WHIR row lease.

#[cfg(feature = "cuda")]
use std::ffi::c_void;

use binary_jolt_prover::stages::hosted::{device::HostedDeviceSpec, HostedProver};
use binary_jolt_verifier::bitz::{
    auxiliary::{reduce::DEGREE, AuxSource},
    leaves::AuxiliaryEndpoint,
};
use binary_jolt_verifier::verifier::OuterMember;
use jolt_field::F128;
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};

use super::{
    FoldedReduction, FoldedReductionError, Plan, ProjectionTables, Weights, FIELD_WORDS, SYMBOL_LOG,
};
use crate::bitz::aux_reduce::{
    launch::{AuxArgs, AuxOp},
    Reduction,
};
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
use crate::device::DeviceTable;

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "same launch ABI as the auxiliary projection backend"
)]
unsafe extern "C" {
    fn binary_jolt_launch_bitz_aux_reduce(stream: *mut c_void, args: *const AuxArgs) -> i32;
}

pub(crate) struct Member {
    plan: Plan,
    tables: [DeviceTable<F128>; 7],
    input: F128,
    degrees: Vec<usize>,
    point: Vec<F128>,
    next: Option<usize>,
}

enum Scales<'a> {
    Host(&'a [F128]),
    Resident(&'a DeviceTable<F128>, usize),
}

impl FoldedReduction {
    pub(crate) fn member(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        gammas: &[F128],
        input: F128,
    ) -> Result<Box<dyn HostedProver>, FoldedReductionError> {
        if claims.len() != gammas.len() {
            return Err(FoldedReductionError::Geometry);
        }
        Ok(Box::new(self.assemble(
            rows,
            source,
            claims,
            Scales::Host(gammas),
            input,
        )?))
    }

    pub(crate) fn joint_member(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        (draws, start): (&DeviceTable<F128>, usize),
        input: F128,
    ) -> Result<Member, FoldedReductionError> {
        if !draws.is_read_only()
            || !rows.ctx.same_context(&draws.ctx)
            || start
                .checked_add(claims.len())
                .is_none_or(|end| end > draws.len())
        {
            return Err(FoldedReductionError::Geometry);
        }
        self.assemble(rows, source, claims, Scales::Resident(draws, start), input)
    }

    fn assemble(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        scales: Scales<'_>,
        input: F128,
    ) -> Result<Member, FoldedReductionError> {
        let ctx = &rows.ctx;
        let original = self.rows(ctx, rows, source)?;
        let terms = claims
            .iter()
            .flat_map(|claim| &claim.terms)
            .collect::<Vec<_>>();
        let ProjectionTables {
            plan,
            descriptors,
            coefficients,
        } = self.prepare(ctx, &terms)?;
        let [_, _, lift, bank, _, replies] = plan.lengths.map(|len| len.div_ceil(FIELD_WORDS));
        let tables = [
            original,
            descriptors,
            coefficients,
            ctx.reserve(self.lift, lift)?,
            ctx.reserve(self.bank, bank)?,
            ctx.reserve(self.scratch, plan.joint_scratch())?,
            ctx.reserve(self.replies, replies)?,
        ];
        let member = Member {
            plan,
            tables,
            input,
            degrees: vec![DEGREE; source.variables()],
            point: Vec::with_capacity(source.variables()),
            next: Some(0),
        };
        let claims = claims
            .iter()
            .enumerate()
            .flat_map(|(index, claim)| std::iter::repeat_n(index, claim.terms.len()));
        for (&projection, index) in member.plan.terms.iter().zip(claims) {
            let gamma = match scales {
                Scales::Host(values) => values[index],
                Scales::Resident(draws, start) => {
                    crate::bitz::aux_reduce::emit_projection(
                        &member.plan,
                        projection,
                        false,
                        F128::from_raw(1),
                        |mut args| {
                            if matches!(args.operation, AuxOp::Assemble) {
                                args.challenge_device =
                                    super::weights::window(draws, start + index, 1)?;
                            }
                            Member::submit(&member.tables, args, false, Some(draws))
                        },
                    )?;
                    continue;
                }
            };
            member.project(projection, false, gamma)?;
        }
        Ok(member)
    }
}

impl Reduction for Member {
    type Error = FoldedReductionError;

    fn plan(&self) -> &Plan {
        &self.plan
    }
    fn point(&self) -> &[F128] {
        &self.point
    }
    fn point_mut(&mut self) -> &mut Vec<F128> {
        &mut self.point
    }

    fn prepare_lift(&self) -> Result<(), Self::Error> {
        Weights::lift(&self.tables[3], self.point())
    }

    fn prepare_endpoint(&self) -> Result<(), Self::Error> {
        Weights::endpoint(
            &self.tables[3],
            &self.point()[SYMBOL_LOG..],
            self.plan.endpoint,
        )
    }

    fn read<const N: usize>(&self) -> Result<[F128; N], Self::Error> {
        let reply = &self.tables[6];
        if N > reply.len() {
            return Err(FoldedReductionError::Geometry);
        }
        let view = DeviceTable::<F128>::new(reply.ctx.clone(), reply.lease.clone(), N);
        view.to_host()?
            .try_into()
            .map_err(|_| FoldedReductionError::Geometry)
    }

    fn launch(&self, args: AuxArgs, endpoint: bool) -> Result<(), Self::Error> {
        Self::submit(&self.tables, args, endpoint, None)
    }
}

impl Member {
    #[cfg(not(feature = "cuda"))]
    fn submit(
        _: &[DeviceTable<F128>; 7],
        _: AuxArgs,
        _: bool,
        _: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        Err(FoldedReductionError::Geometry)
    }

    #[cfg(feature = "cuda")]
    #[expect(unsafe_code, reason = "the projection plan bounds every table range")]
    fn submit(
        inputs: &[DeviceTable<F128>; 7],
        mut args: AuxArgs,
        endpoint: bool,
        draws: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        let mut tables = inputs.each_ref();
        if endpoint {
            tables.swap(2, 3);
        }
        args.p = tables.map(|table| table.device().addr() as u64);
        inputs[0].ctx.launch(
            "BitZ hosted auxiliary",
            tables.into_iter().chain(draws),
            |stream| {
                // SAFETY: the plan sizes all seven tables, and launch holds their leases.
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_reduce", || unsafe {
                    binary_jolt_launch_bitz_aux_reduce(stream, &raw const args)
                })
            },
        )?;
        Ok(())
    }
}

impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.next.take() != Some(round)
            || round >= self.num_rounds()
            || bind.is_some() != (round != 0)
        {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        let stored = self.advance(round, bind).map_err(SumcheckError::backend)?;
        self.next = Some(round + 1);
        Ok(CompressedPoly::new(stored.to_vec()).decompress(previous_claim))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.next.take() != Some(self.num_rounds()) {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        self.point.push(bind);
        Ok(())
    }
}

impl HostedProver for Member {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::ResidentAuxiliary)
    }
    fn outer_member(&self) -> Option<OuterMember> {
        Some(OuterMember::Auxiliary(self.degrees.clone()))
    }
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        if self.point.len() != self.num_rounds() {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        self.endpoint()
            .map(Vec::from)
            .map_err(SumcheckError::backend)
    }
}
