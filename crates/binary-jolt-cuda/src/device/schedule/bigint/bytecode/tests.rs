use super::*;
use crate::device::ffi::SUCCESS;

impl BigintRecordProjectionPlan {
    pub(in crate::device::schedule::bigint) fn prepare_for_test<'a>(
        &'a self,
        ctx: &'a ProofContext,
        expected_proof: Option<ProofScope>,
        committed: &'a DeviceTable<F128>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<PreparedBigintRecord<'a>, BinaryJoltProverError> {
        self.prepare_inner(ctx, expected_proof, committed, members)
    }
}

impl PreparedBigintRecord<'_> {
    fn dispatch_test_step(
        &self,
        ctx: &ProofContext,
        name: &'static str,
        tables: &[DeviceTable<F128>],
        challenges: Option<&DeviceTable<F128>>,
        run: impl FnOnce(
            [*const c_void; 2],
            &dyn Fn(usize) -> Result<*const c_void, Failure>,
            *mut c_void,
        ) -> Result<i32, Failure>,
    ) -> Result<(), BigintScheduleError> {
        let mut inner_err = None;
        let challenge_ptr = |b| {
            let ch = challenges.ok_or(Failure::UnsetValue)?;
            checked_device_ptr::<F128>(ch, b, 1)
                .map(|p| p.cast())
                .map_err(|_| Failure::UnsetValue)
        };
        let banks = [self.banks[0].device(), self.banks[1].device()];
        dispatch_kernel(ctx, name, tables.iter(), |stream| {
            match run(banks, &challenge_ptr, stream) {
                Ok(status) => status,
                Err(fail) => {
                    inner_err = Some(fail);
                    SUCCESS
                }
            }
        })?;
        inner_err.map_or(Ok(()), |fail| Err(ScheduleError::at(0, fail).into()))
    }

    pub(in crate::device::schedule::bigint) fn run_round_for_test(
        &self,
        ctx: &ProofContext,
        round: usize,
        degree: u8,
        challenges: Option<&DeviceTable<F128>>,
        coeff: &DeviceTable<F128>,
        out_id: TableId<F128>,
    ) -> Result<Vec<F128>, BigintScheduleError> {
        if coeff.len() != 1
            || !ctx.same_context(&coeff.ctx)
            || challenges.is_some_and(|c| !ctx.same_context(&c.ctx))
        {
            return Err(BigintScheduleError::Shape(
                "invalid device round test table context or length",
            ));
        }
        let out = ctx.reserve(out_id, usize::from(degree) + 1)?;
        let mut tables = vec![
            self.meta.clone(),
            self.banks[0].clone(),
            self.banks[1].clone(),
            coeff.clone(),
            out.clone(),
        ];
        tables.extend(challenges.cloned());
        self.dispatch_test_step(
            ctx,
            "bjg_bigint_sumcheck_round",
            &tables,
            challenges,
            |banks, ch, stream| {
                self.exec_round(
                    banks,
                    self.meta.device(),
                    round,
                    degree,
                    ch,
                    coeff.device(),
                    ctx.scratch(),
                    out.device_mut(),
                    stream,
                )
            },
        )?;
        Ok(out.to_host()?)
    }

    pub(in crate::device::schedule::bigint) fn run_outputs_for_test(
        &self,
        ctx: &ProofContext,
        challenges: Option<&DeviceTable<F128>>,
        out_id: TableId<F128>,
    ) -> Result<Vec<F128>, BigintScheduleError> {
        let expected_len = self.plan.log_records;
        if (expected_len == 0 && challenges.is_some_and(|c| !c.is_empty()))
            || (expected_len != 0 && challenges.is_none_or(|c| c.len() != expected_len))
            || challenges.is_some_and(|c| !ctx.same_context(&c.ctx))
        {
            return Err(BigintScheduleError::Shape(
                "invalid device output challenge table length or context",
            ));
        }
        let out = ctx.reserve(out_id, self.plan.fields.max(1))?;
        let mut tables = vec![
            self.banks[0].clone(),
            self.banks[1].clone(),
            self.meta.clone(),
            out.clone(),
        ];
        tables.extend(challenges.cloned());
        self.dispatch_test_step(
            ctx,
            "bjg_bigint_sumcheck_outputs",
            &tables,
            challenges,
            |banks, ch, stream| {
                self.exec_outputs(
                    banks,
                    self.meta.device(),
                    self.plan.fields,
                    ch,
                    out.device_mut(),
                    stream,
                )
            },
        )?;
        let mut vals = out.to_host()?;
        vals.truncate(self.plan.fields);
        Ok(vals)
    }
}
