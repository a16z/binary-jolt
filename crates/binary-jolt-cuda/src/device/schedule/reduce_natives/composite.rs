#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::mem::size_of;
use std::ops::RangeInclusive;
#[cfg(feature = "cuda")]
use std::ptr;
#[cfg(feature = "cuda")]
use std::sync::Mutex;

use binary_jolt_arith::{Layout, SHEET_COLUMNS};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::schedule::{
    run_host_segment, Op, OpSink, ProducerInputs, Reduction, RoundMessage, RunRecords,
};
use binary_jolt_transcript::schedule::{EndState, Failure, Run, Schedule, Values};
#[cfg(feature = "cuda")]
use binary_jolt_transcript::LaneKeccak;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{One, F128};
#[cfg(feature = "cuda")]
use jolt_transcript::{protocol_tag, ProverState};

#[cfg(feature = "cuda")]
use super::super::hosted_records::{Cuda as HostedCuda, RecordStep};
use super::super::hosted_records::{
    RecordBuffers, RecordCore, RecordIds, RecordImage, RecordRegions,
};
#[cfg(feature = "cuda")]
use super::super::outer::Slots;
use super::super::outer::{Region, Table};
#[cfg(feature = "cuda")]
use super::super::reduce_family::Cuda as FamilyCuda;
use super::super::reduce_family::{FamilyCore, PreparedFamily, DEGREE as FAMILY_DEGREE};
use super::super::{coalesce_outputs, ScheduleError};
#[cfg(feature = "cuda")]
use super::SCRATCH_COLUMNS;
use super::{
    constants, NativesBufferIds, NativesBuffers, NativesCore, NativesInputs, NativesLayout,
    NativesPlan, NativesRegions, COEFFICIENTS, MEMBERS,
};
#[cfg(feature = "cuda")]
use super::{Cuda, NativesStep};
use crate::device::budget::REDUCE_CYCLES;
#[cfg(feature = "cuda")]
use crate::device::context::lock;
#[cfg(feature = "cuda")]
use crate::device::engine::{
    BatchSession, ChunkTranscript, DirectRoundSpec, ExternalLaunch, MemberHooks, PolyInput,
    RoundStep, TableAccess,
};
use crate::device::engine::{ChunkStorage, CoreStorage, LoweredSchedule, MemberSpec};
use crate::device::ffi::ERROR_NO_DEVICE;
#[cfg(feature = "cuda")]
use crate::device::ffi::{Handle, SUCCESS};
use crate::device::whir::ResidentTraceRows;
use crate::device::{DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId};

// Native round polynomials reuse `scratch[SCRATCH_COLUMNS..]` for the four
// prelaunch batching coefficients and staged round polynomial before `point_kernel`.
const _: () = assert!(MEMBERS + COEFFICIENTS <= SHEET_COLUMNS);

/// Member indices relative to the input and coefficient ranges of the batch
/// claim. The schedule records those ranges and the draw order. The caller
/// supplies the correspondence between the claims and the relation kernels.
#[derive(Clone, Debug)]
pub struct CompositeMembers {
    /// Bytecode, RAM, Bits and mirror, in the order the native kernel expects.
    pub natives: [usize; MEMBERS],
    pub family: Option<CompositeFamily>,
    /// Claim indices for the record images, in recorder output order.
    pub hosted: Vec<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct CompositeFamily {
    pub claim: usize,
    pub rounds: usize,
}

#[derive(Debug)]
struct CompositePlan {
    schedule: Schedule,
    members: Vec<Member>,
    native_members: [usize; MEMBERS],
    last_native: usize,
    native_degree: usize,
    round_out_fields: usize,
    has_delayed_extra: bool,
}

#[derive(Clone, Copy, Debug)]
enum Relation {
    Family,
    Record(usize),
}

#[derive(Debug)]
struct Member {
    relation: Relation,
    claim: usize,
    offset: usize,
    degrees: Vec<usize>,
    outputs: usize,
}

impl CompositePlan {
    fn new(
        schedule: Schedule,
        layout: &NativesLayout,
        members: CompositeMembers,
        hosted: &[RecordImage],
    ) -> Result<(Self, LoweredSchedule), ScheduleError> {
        let shape = |index| ScheduleError::at(index, Failure::TableShape);
        let log_t = layout.log_t();
        if members.hosted.len() != hosted.len()
            || members
                .family
                .is_some_and(|family| !(1..=log_t).contains(&family.rounds))
            || hosted
                .iter()
                .any(|image| image.rounds() > log_t || image.degrees().contains(&0))
        {
            return Err(shape(0));
        }
        let claim = schedule
            .batch_claim()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let mut indices: Vec<_> = members
            .natives
            .into_iter()
            .chain(members.family.map(|family| family.claim))
            .chain(members.hosted.iter().copied())
            .collect();
        indices.sort_unstable();
        let member_count = claim.inputs.len as usize;
        if indices.len() != member_count || indices.into_iter().ne(0..member_count) {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }

        let schedule = coalesce_outputs(schedule)?;
        let native_degree = layout.degree();
        let native_degree_u8 = u8::try_from(native_degree).map_err(|_| shape(0))?;
        let mut specs: Vec<Option<MemberSpec>> = vec![None; member_count];
        for &index in &members.natives {
            specs[index] =
                Some(MemberSpec::plain(0, log_t).with_degrees(vec![native_degree_u8; log_t]));
        }

        let mut extra = Vec::new();
        if let Some(family) = members.family {
            let offset = log_t - family.rounds;
            let family_degree_u8 = u8::try_from(FAMILY_DEGREE).map_err(|_| shape(0))?;
            specs[family.claim] = Some(
                MemberSpec::plain(offset, family.rounds)
                    .with_degrees(vec![family_degree_u8; family.rounds]),
            );
            extra.push(Member {
                relation: Relation::Family,
                claim: family.claim,
                offset,
                degrees: vec![FAMILY_DEGREE; family.rounds],
                outputs: 0,
            });
        }
        for (i, (&index, image)) in members.hosted.iter().zip(hosted).enumerate() {
            let offset = log_t - image.rounds();
            let spec = if image.rounds() == 0 {
                MemberSpec::plain(log_t, 0)
            } else {
                let degrees = image
                    .degrees()
                    .iter()
                    .map(|&d| u8::try_from(d).map_err(|_| shape(0)))
                    .collect::<Result<Vec<_>, _>>()?;
                MemberSpec::plain(offset, image.rounds()).with_degrees(degrees)
            };
            specs[index] = Some(spec);
            extra.push(Member {
                relation: Relation::Record(i),
                claim: index,
                offset,
                degrees: image.degrees().to_vec(),
                outputs: image.outputs().len(),
            });
        }
        let specs = specs
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;

        let lowered = LoweredSchedule::lower(&schedule, &specs)?;
        let output_count = SHEET_COLUMNS + extra.iter().map(|member| member.outputs).sum::<usize>();
        if lowered.total_rounds() != log_t
            || !lowered.exits().is_empty()
            || lowered.output_count() != output_count
            || lowered
                .rounds()
                .iter()
                .any(|round| round.scheduled_width != u32::from(round.native_degree))
        {
            return Err(shape(0));
        }
        let _ = lowered.contiguous_output_slot(0, SHEET_COLUMNS)?;
        let mut output_start = SHEET_COLUMNS;
        for member in &extra {
            if member.outputs != 0 {
                let _ = lowered.contiguous_output_slot(output_start, member.outputs)?;
                output_start += member.outputs;
            }
        }

        let max_extra_degree = extra
            .iter()
            .flat_map(|member| member.degrees.iter().copied())
            .max()
            .unwrap_or(0);
        let round_out_fields = if max_extra_degree == 0 {
            0
        } else {
            max_extra_degree + 2
        };
        let has_delayed_extra = extra
            .iter()
            .any(|member| member.offset > 0 && !member.degrees.is_empty());
        let last_native = members.natives.into_iter().max().unwrap_or(0);
        Ok((
            Self {
                schedule,
                members: extra,
                native_members: members.natives,
                last_native,
                native_degree,
                round_out_fields,
                has_delayed_extra,
            },
            lowered,
        ))
    }

    fn family(&self) -> Option<&Member> {
        self.members
            .first()
            .filter(|member| matches!(member.relation, Relation::Family))
    }
}

/// Arena declarations for one shared reduction schedule. Family jobs and work
/// are declared by their caller. The committed rows must already be resident.
#[derive(Debug)]
pub struct CompositeDeclaration {
    plan: CompositePlan,
    lowered: LoweredSchedule,
    core: CoreStorage,
    chunk: ChunkStorage,
    natives: NativesPlan,
    native_ids: NativesBufferIds,
    hosted: Vec<(RecordImage, RecordIds)>,
    round_out: Option<TableId<F128>>,
    live_at_reduce: bool,
}

impl CompositeDeclaration {
    /// Compiles the batch over the native cycle variables. Shorter windows
    /// align to its final round. Computed fields are native columns followed
    /// by hosted record outputs in recorder order.
    pub fn new(
        shape: &mut Shape,
        schedule: Schedule,
        layout: &Layout,
        members: CompositeMembers,
        hosted: Vec<RecordImage>,
        live: RangeInclusive<u32>,
    ) -> Result<Self, ScheduleError> {
        if live.is_empty() {
            return Err(PlanError::Lifetime {
                first: *live.start(),
                last: *live.end(),
            }
            .into());
        }
        let layout = NativesLayout::for_arena(layout, shape.log_t() as usize)?;
        let (plan, lowered) = CompositePlan::new(schedule, &layout, members, &hosted)?;
        let core = CoreStorage::declare(shape, &lowered, live.clone())?;
        let chunk = ChunkStorage::declare(shape, lowered.data_len() + 1)?;
        let native_ids = NativesBufferIds::declare(shape, &layout, live.clone())?;
        let natives = NativesPlan::for_layout(layout)?;
        let hosted = hosted
            .into_iter()
            .map(|image| {
                let ids = RecordIds::declare(shape, &image, live.clone())?;
                Ok::<_, ScheduleError>((image, ids))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let live_at_reduce = live.contains(&REDUCE_CYCLES);
        let round_out = (plan.round_out_fields != 0)
            .then(|| shape.table(plan.round_out_fields, live))
            .transpose()?;
        Ok(Self {
            plan,
            lowered,
            core,
            chunk,
            natives,
            native_ids,
            hosted,
            round_out,
            live_at_reduce,
        })
    }

    /// Declares another schedule for the same native kernels and live stage.
    /// Only one variant runs, so both can lease the same native banks.
    pub(crate) fn with_family_schedule(
        &self,
        shape: &mut Shape,
        schedule: Schedule,
        members: CompositeMembers,
    ) -> Result<Self, ScheduleError> {
        let (plan, lowered) = CompositePlan::new(schedule, self.natives.layout(), members, &[])?;
        let live = REDUCE_CYCLES..=REDUCE_CYCLES;
        let core = CoreStorage::declare(shape, &lowered, live.clone())?;
        let chunk = ChunkStorage::declare(shape, lowered.data_len() + 1)?;
        let round_out = (plan.round_out_fields != 0)
            .then(|| shape.table(plan.round_out_fields, live))
            .transpose()?;
        let native_ids = &self.native_ids;
        Ok(Self {
            plan,
            lowered,
            core,
            chunk,
            natives: self.natives.clone(),
            native_ids: NativesBufferIds {
                consts: native_ids.consts,
                a: native_ids.a,
                b: native_ids.b,
                scratch: native_ids.scratch,
            },
            hosted: Vec::new(),
            round_out,
            live_at_reduce: self.live_at_reduce,
        })
    }

    /// The coalesced schedule. Its computed fields and transcript are
    /// identical to those of the supplied schedule.
    pub fn lowered(&self) -> &Schedule {
        &self.plan.schedule
    }

    pub(crate) fn admits_inputs(&self, inputs: &NativesInputs<'_>) -> bool {
        inputs.checked_points(self.natives.layout()).is_some() && inputs.column_weights().is_some()
    }
}

#[cfg(feature = "cuda")]
struct PrologueSink;

#[cfg(feature = "cuda")]
impl OpSink for PrologueSink {
    fn round_message(&mut self, _: u32, _: ProducerInputs<'_>) -> Result<RoundMessage, Failure> {
        Err(Failure::Sink)
    }
}

#[cfg(feature = "cuda")]
struct PrelaunchSlots {
    index: usize,
    op: Op,
    scratch: *const c_void,
    out: *mut c_void,
    stream: Handle,
}

#[cfg(feature = "cuda")]
impl Slots<CompositeTable<'_>> for PrelaunchSlots {
    fn index(&self) -> usize {
        self.index
    }

    fn op(&self) -> Op {
        self.op
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        (index < MEMBERS)
            .then(|| {
                self.scratch
                    .wrapping_byte_add((SCRATCH_COLUMNS + index) * size_of::<F128>())
            })
            .ok_or(Failure::UnsetValue)
    }

    fn input(&self, table: CompositeTable<'_>) -> Result<*const c_void, Failure> {
        Ok(table.device())
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.stream)
    }
}

/// Device buffers carrying an asynchronously pre-launched native round 0.
///
/// Dropping without handing ownership into a [`PreparedComposite`] synchronizes
/// the compute stream before releasing the underlying arena leases.
#[cfg(feature = "cuda")]
pub(crate) struct PrelaunchedRound0 {
    buffers: Option<NativesBuffers>,
    declaration: usize,
    rows_address: usize,
    rows_fields: usize,
    start: EndState,
    values: Values,
}

#[cfg(feature = "cuda")]
impl PrelaunchedRound0 {
    /// Synchronizes the compute stream before releasing the pre-launched
    /// leases and reports any device fault observed on that stream.
    pub(crate) fn discard(mut self) -> Result<(), ScheduleError> {
        if let Some(buffers) = self.buffers.take() {
            let result = buffers.scratch.ctx.sync();
            drop(buffers);
            result?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Drop for PrelaunchedRound0 {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            let _ = buffers.scratch.ctx.sync();
            drop(buffers);
        }
    }
}

#[cfg(feature = "cuda")]
struct PrelaunchedMatch {
    start: EndState,
    values: Values,
    rows_address: usize,
}

#[cfg(feature = "cuda")]
struct SyncOnDrop<'a>(&'a ProofContext, bool);

#[cfg(feature = "cuda")]
impl Drop for SyncOnDrop<'_> {
    fn drop(&mut self) {
        if self.1 {
            let _ = self.0.sync();
        }
    }
}

enum NativesSource<'a> {
    Upload(&'a NativesInputs<'a>),
    #[cfg(feature = "cuda")]
    Prelaunched(Box<PrelaunchedRound0>),
}

impl CompositeDeclaration {
    /// Borrows the committed rows and family tables for the prepared run.
    pub fn prepare<'a>(
        &'a self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &'a DeviceTable<F128>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        self.prepare_rows(
            ctx,
            NativesSource::Upload(inputs),
            CompositeTable::Arena(rows),
            family,
        )
    }

    /// Runs on the rows still leased by the trace commitment.
    pub(crate) fn prepare_resident<'a>(
        &'a self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &'a ResidentTraceRows<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        // The planner keeps the WHIR rows disjoint from all tables live at reduction.
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prepare_rows(
            ctx,
            NativesSource::Upload(inputs),
            CompositeTable::Resident(rows),
            family,
        )
    }

    /// Queues native round 0 (`Setup`, `Equality`, `Round(0)`) asynchronously on
    /// the compute stream using resident rows before family planning finishes.
    #[cfg(feature = "cuda")]
    pub(crate) fn prelaunch_round0(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &ResidentTraceRows<'_>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prelaunch_round0_rows(
            ctx,
            inputs,
            CompositeTable::Resident(rows),
            transcript,
            values,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    fn prelaunch_round0_table(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: &DeviceTable<F128>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        self.prelaunch_round0_rows(ctx, inputs, CompositeTable::Arena(rows), transcript, values)
    }

    #[cfg(feature = "cuda")]
    fn prelaunch_round0_rows(
        &self,
        ctx: &ProofContext,
        inputs: &NativesInputs<'_>,
        rows: CompositeTable<'_>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
    ) -> Result<PrelaunchedRound0, ScheduleError> {
        let layout = self.natives.layout();
        if !rows.belongs_to(ctx) || !layout.rows_fit(rows.region().fields) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let round0_op = self
            .lowered
            .rounds()
            .first()
            .map(|round| round.op_begin as usize)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        if self.plan.schedule.ops()[..round0_op]
            .iter()
            .any(|op| matches!(op, Op::Grind { .. } | Op::AbsorbRound { .. }))
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let claim = self
            .plan
            .schedule
            .batch_claim()
            .ok_or(ScheduleError::at(0, Failure::ClaimShape))?;
        let start = EndState::capture(transcript).map_err(|kind| ScheduleError::at(0, kind))?;
        let mut trial = ProverState::<LaneKeccak>::new_with_seed(
            &protocol_tag(b"reduce.cycles prelaunch").into(),
            &0_u64,
            [0; 32],
        );
        trial.duplex_sponge_state = transcript.duplex_sponge_state.clone();
        let mut trial_values = values.clone();
        let mut reduction = Reduction::default();
        let mut records = RunRecords::default();
        run_host_segment(
            &self.plan.schedule,
            0..round0_op,
            &mut trial,
            &mut trial_values,
            &mut PrologueSink,
            (&mut reduction, &mut records),
            &mut (),
        )
        .map_err(|error| ScheduleError::at(error.op_index, error.kind))?;
        let mut betas = [F128::from_raw(0); MEMBERS];
        for (beta, &member) in betas.iter_mut().zip(&self.plan.native_members) {
            *beta = trial_values
                .read_field(claim.coefficients.start + member as u32)
                .map_err(|kind| ScheduleError::at(0, kind))?;
        }
        let buffers = self
            .native_ids
            .upload_constants(ctx, layout, &constants(layout, inputs)?)?;
        ctx.write_host_at(&buffers.scratch, SCRATCH_COLUMNS, &betas)?;
        let prelaunched = PrelaunchedRound0 {
            buffers: Some(buffers),
            declaration: ptr::from_ref(self).addr(),
            rows_address: rows.region().address,
            rows_fields: rows.region().fields,
            start,
            values: values.clone(),
        };
        {
            let buffers = prelaunched
                .buffers
                .as_ref()
                .ok_or(ScheduleError::at(0, Failure::TableShape))?;
            let native_tables = NativesRegions {
                rows,
                consts: CompositeTable::Arena(&buffers.consts),
                a: CompositeTable::Arena(&buffers.a),
                b: CompositeTable::Arena(&buffers.b),
                scratch: CompositeTable::Arena(&buffers.scratch),
            };
            let natives = NativesCore::new(&self.natives, native_tables)?;
            let tables = native_tables
                .all()
                .into_iter()
                .filter_map(CompositeTable::arena)
                .collect::<Vec<_>>();
            let scratch = buffers.scratch.device();
            let out = buffers
                .scratch
                .device_mut()
                .wrapping_byte_add((SCRATCH_COLUMNS + MEMBERS) * size_of::<F128>());
            let mut outcome = Ok(SUCCESS);
            ctx.launch(
                "bjg_natives_round0_prelaunch",
                tables.iter().copied(),
                |stream| {
                    let slots = PrelaunchSlots {
                        index: round0_op,
                        op: self.plan.schedule.ops()[round0_op],
                        scratch,
                        out,
                        stream,
                    };
                    outcome = natives
                        .emit(
                            &slots,
                            &Cuda,
                            NativesStep::Round {
                                round: 0,
                                degree: self.plan.native_degree,
                            },
                        )
                        .map(|(status, _)| status);
                    outcome.unwrap_or(SUCCESS)
                },
            )?;
            let _ = outcome.map_err(|kind| ScheduleError::at(0, kind))?;
        }
        Ok(prelaunched)
    }

    /// Consumes a pre-launched native round 0 on resident rows.
    #[cfg(feature = "cuda")]
    pub(crate) fn prepare_resident_prelaunched<'a>(
        &'a self,
        ctx: &ProofContext,
        rows: &'a ResidentTraceRows<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
        prelaunched: PrelaunchedRound0,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        if !self.live_at_reduce {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        self.prepare_rows(
            ctx,
            NativesSource::Prelaunched(Box::new(prelaunched)),
            CompositeTable::Resident(rows),
            family,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    fn prepare_with_prelaunched<'a>(
        &'a self,
        ctx: &ProofContext,
        rows: &'a DeviceTable<F128>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
        prelaunched: PrelaunchedRound0,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        self.prepare_rows(
            ctx,
            NativesSource::Prelaunched(Box::new(prelaunched)),
            CompositeTable::Arena(rows),
            family,
        )
    }

    fn prepare_rows<'a>(
        &'a self,
        ctx: &ProofContext,
        source: NativesSource<'_>,
        rows: CompositeTable<'a>,
        family: Option<(&'a PreparedFamily<'a>, &'a DeviceTable<F128>)>,
    ) -> Result<PreparedComposite<'a>, ScheduleError> {
        let family_rounds = self.plan.family().map(|member| member.degrees.len());
        if family_rounds != family.map(|(prepared, _)| prepared.program().log_t()) {
            return Err(ScheduleError::at(0, Failure::ClaimShape));
        }
        let layout = self.natives.layout();
        if !rows.belongs_to(ctx) || !layout.rows_fit(rows.region().fields) {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        #[cfg(feature = "cuda")]
        if let NativesSource::Prelaunched(pre) = &source {
            let same_ctx = pre
                .buffers
                .as_ref()
                .is_some_and(|buffers| ctx.same_context(&buffers.scratch.ctx));
            if pre.declaration != ptr::from_ref(self).addr()
                || pre.rows_address != rows.region().address
                || pre.rows_fields != rows.region().fields
                || !same_ctx
            {
                return Err(ScheduleError::at(0, Failure::TableShape));
            }
        }
        let family = family
            .map(|(prepared, work)| {
                FamilyCore::for_batch(
                    prepared.program().log_t(),
                    prepared.uploaded().map(CompositeTable::Arena),
                    rows,
                    CompositeTable::Arena(work),
                )
            })
            .transpose()?;
        if family
            .iter()
            .flat_map(FamilyCore::inputs)
            .any(|table| !table.belongs_to(ctx))
        {
            return Err(ScheduleError::at(0, Failure::TableShape));
        }
        let hosted = self
            .hosted
            .iter()
            .map(|(image, ids)| RecordBuffers::upload(ctx, image, ids))
            .collect::<Result<Vec<_>, _>>()?;
        let round_out = self
            .round_out
            .map(|id| {
                let table = ctx.reserve(id, self.plan.round_out_fields)?;
                if self.plan.has_delayed_extra {
                    ctx.write_host_at(&table, 0, &[F128::one()])?;
                }
                Ok::<_, ScheduleError>(table)
            })
            .transpose()?;
        #[cfg(feature = "cuda")]
        let mut prelaunched = None;
        let natives = match source {
            NativesSource::Upload(inputs) => {
                self.native_ids
                    .upload_constants(ctx, layout, &constants(layout, inputs)?)?
            }
            #[cfg(feature = "cuda")]
            NativesSource::Prelaunched(mut pre) => {
                let buffers = pre
                    .buffers
                    .take()
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?;
                prelaunched = Some(PrelaunchedMatch {
                    start: pre.start.clone(),
                    values: pre.values.clone(),
                    rows_address: pre.rows_address,
                });
                buffers
            }
        };
        let native_tables = NativesRegions {
            rows,
            consts: CompositeTable::Arena(&natives.consts),
            a: CompositeTable::Arena(&natives.a),
            b: CompositeTable::Arena(&natives.b),
            scratch: CompositeTable::Arena(&natives.scratch),
        };
        let _ = NativesCore::new(&self.natives, native_tables)?;
        for ((image, _), buffers) in self.hosted.iter().zip(&hosted) {
            let regions = buffers.regions();
            let tables = RecordRegions {
                inputs: CompositeTable::Arena(regions.inputs),
                meta: CompositeTable::Arena(regions.meta),
                levels: CompositeTable::Arena(regions.levels),
                scratch: CompositeTable::Arena(regions.scratch),
            };
            let _ = RecordCore::for_batch(image, tables)?;
        }
        Ok(PreparedComposite {
            declaration: self,
            rows,
            natives,
            family,
            hosted,
            round_out,
            #[cfg(feature = "cuda")]
            prelaunched: Mutex::new(prelaunched),
        })
    }
}

#[derive(Clone, Copy)]
enum CompositeTable<'a> {
    Arena(&'a DeviceTable<F128>),
    Resident(&'a ResidentTraceRows<'a>),
}

impl CompositeTable<'_> {
    fn belongs_to(self, ctx: &ProofContext) -> bool {
        match self {
            Self::Arena(table) => ctx.same_context(&table.ctx),
            Self::Resident(rows) => rows.belongs_to(ctx),
        }
    }

    #[cfg(feature = "cuda")]
    fn device(self) -> *const c_void {
        match self {
            Self::Arena(table) => table.device(),
            Self::Resident(rows) => rows.device(),
        }
    }
}

#[cfg(feature = "cuda")]
impl<'a> CompositeTable<'a> {
    fn arena(self) -> Option<&'a DeviceTable<F128>> {
        match self {
            Self::Arena(table) => Some(table),
            Self::Resident(_) => None,
        }
    }
}

impl Table for CompositeTable<'_> {
    fn region(self) -> Region {
        match self {
            Self::Arena(table) => table.region(),
            Self::Resident(rows) => Region {
                address: rows.device().addr(),
                fields: rows.len(),
                read_only: true,
            },
        }
    }
}

/// The device leases for a prepared composite reduction.
pub struct PreparedComposite<'a> {
    declaration: &'a CompositeDeclaration,
    rows: CompositeTable<'a>,
    natives: NativesBuffers,
    family: Option<FamilyCore<'a, CompositeTable<'a>>>,
    hosted: Vec<RecordBuffers>,
    round_out: Option<DeviceTable<F128>>,
    #[cfg(feature = "cuda")]
    prelaunched: Mutex<Option<PrelaunchedMatch>>,
}

#[cfg(feature = "cuda")]
impl Drop for PreparedComposite<'_> {
    fn drop(&mut self) {
        if lock(&self.prelaunched).take().is_some() {
            let _ = self.natives.scratch.ctx.sync();
        }
    }
}

impl PreparedComposite<'_> {
    /// Runs the composite reduction on the device engine, reading back once at batch end.
    pub fn run(&self, start: &EndState, values: &Values) -> Result<Run, ScheduleError> {
        let _span = tracing::info_span!("cuda.reduce_cycles.composite").entered();
        #[cfg(feature = "cuda")]
        if cfg!(feature = "cuda") {
            return self.run_cuda(start, values);
        }
        let _ = (
            start,
            values,
            self.declaration.core,
            self.declaration.chunk,
            self.declaration.lowered.member_count(),
            self.declaration.plan.native_members,
            self.declaration.plan.last_native,
            self.declaration.plan.native_degree,
            self.declaration.plan.members.iter().map(|m| {
                let rec = match m.relation {
                    Relation::Family => 0,
                    Relation::Record(idx) => idx,
                };
                (rec, m.claim, m.offset, m.outputs)
            }),
            self.rows.region(),
            &self.natives,
            &self.family,
            &self.hosted,
            &self.round_out,
        );
        Err(GpuError::from_status("cuda_reduce_composite", ERROR_NO_DEVICE).into())
    }

    #[cfg(feature = "cuda")]
    fn run_cuda(&self, start: &EndState, values: &Values) -> Result<Run, ScheduleError> {
        let prelaunched = lock(&self.prelaunched).take();
        let mut guard = SyncOnDrop(&self.natives.scratch.ctx, prelaunched.is_some());
        let use_prelaunched = match prelaunched {
            Some(pre)
                if pre.start == *start
                    && pre.values == *values
                    && pre.rows_address == self.rows.region().address =>
            {
                true
            }
            Some(_) => {
                self.natives.scratch.ctx.sync()?;
                guard.1 = false;
                false
            }
            None => false,
        };
        let declaration = self.declaration;
        let native_tables = NativesRegions {
            rows: self.rows,
            consts: CompositeTable::Arena(&self.natives.consts),
            a: CompositeTable::Arena(&self.natives.a),
            b: CompositeTable::Arena(&self.natives.b),
            scratch: CompositeTable::Arena(&self.natives.scratch),
        };
        let natives_core = NativesCore::new(&declaration.natives, native_tables)?;
        let hosted_cores = declaration
            .hosted
            .iter()
            .zip(&self.hosted)
            .map(|((image, _), buffers)| {
                let regions = buffers.regions();
                let tables = RecordRegions {
                    inputs: CompositeTable::Arena(regions.inputs),
                    meta: CompositeTable::Arena(regions.meta),
                    levels: CompositeTable::Arena(regions.levels),
                    scratch: CompositeTable::Arena(regions.scratch),
                };
                RecordCore::for_batch(image, tables)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let ctx = &self.natives.scratch.ctx;
        let mut chunk = ChunkTranscript::begin(ctx, declaration.chunk)?;
        let session =
            BatchSession::start(ctx, declaration.core, &declaration.lowered, start, values)?;
        let mut hooks = ReduceHooks {
            plan: &declaration.plan,
            rows: self.rows,
            natives: &self.natives,
            natives_core,
            family: self.family.as_ref(),
            hosted: hosted_cores,
            hosted_buffers: &self.hosted,
            round_out: self.round_out.as_ref(),
            prelaunched_round0: use_prelaunched,
            pending_reset: false,
        };
        chunk.execute_batch(session, &mut hooks, None, true)?;
        let mut receipt = chunk.flush()?;
        guard.1 = false;
        receipt
            .runs
            .pop()
            .ok_or_else(|| ScheduleError::at(0, Failure::Sink))
    }
}

#[cfg(feature = "cuda")]
struct NativeSlots<'a> {
    ext: &'a ExternalLaunch<'a>,
    native_members: [usize; MEMBERS],
    out: *mut c_void,
}

#[cfg(feature = "cuda")]
impl Slots<CompositeTable<'_>> for NativeSlots<'_> {
    fn index(&self) -> usize {
        0
    }

    fn op(&self) -> Op {
        Op::Label(&[0; 32])
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        if index < MEMBERS {
            self.ext
                .coeff_ptr(self.native_members[index])
                .map_err(|_| Failure::UnsetValue)
        } else {
            self.ext
                .challenge_ptr(index - MEMBERS)
                .map_err(|_| Failure::UnsetValue)
        }
    }

    fn input(&self, table: CompositeTable<'_>) -> Result<*const c_void, Failure> {
        match table {
            CompositeTable::Arena(tbl) => self.ext.input(tbl).map_err(|_| Failure::TableShape),
            CompositeTable::Resident(rows) => Ok(rows.device()),
        }
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.ext.stream())
    }
}

#[cfg(feature = "cuda")]
struct ExtraSlots<'a> {
    ext: &'a ExternalLaunch<'a>,
    claim: usize,
    offset: usize,
    unit: *const c_void,
    out: *mut c_void,
}

#[cfg(feature = "cuda")]
impl Slots<CompositeTable<'_>> for ExtraSlots<'_> {
    fn index(&self) -> usize {
        0
    }

    fn op(&self) -> Op {
        Op::Label(&[0; 32])
    }

    fn draw(&self, index: usize) -> Result<*const c_void, Failure> {
        if index == 0 {
            if self.offset == 0 {
                self.ext
                    .coeff_ptr(self.claim)
                    .map_err(|_| Failure::UnsetValue)
            } else {
                Ok(self.unit)
            }
        } else {
            self.ext
                .challenge_ptr(self.offset + index - 1)
                .map_err(|_| Failure::UnsetValue)
        }
    }

    fn input(&self, table: CompositeTable<'_>) -> Result<*const c_void, Failure> {
        match table {
            CompositeTable::Arena(tbl) => self.ext.input(tbl).map_err(|_| Failure::TableShape),
            CompositeTable::Resident(rows) => Ok(rows.device()),
        }
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        (self.out, self.ext.stream())
    }
}

#[cfg(feature = "cuda")]
struct ReduceHooks<'a> {
    plan: &'a CompositePlan,
    rows: CompositeTable<'a>,
    natives: &'a NativesBuffers,
    natives_core: NativesCore<'a, CompositeTable<'a>>,
    family: Option<&'a FamilyCore<'a, CompositeTable<'a>>>,
    hosted: Vec<RecordCore<'a, CompositeTable<'a>>>,
    hosted_buffers: &'a [RecordBuffers],
    round_out: Option<&'a DeviceTable<F128>>,
    prelaunched_round0: bool,
    pending_reset: bool,
}

#[cfg(feature = "cuda")]
impl MemberHooks for ReduceHooks<'_> {
    type Error = ScheduleError;

    fn run_round(
        &mut self,
        session: &mut BatchSession<'_>,
        step: RoundStep,
    ) -> Result<(), ScheduleError> {
        if self.plan.native_members.contains(&step.member_idx) {
            if step.member_idx != self.plan.last_native {
                if step.reset_wire {
                    self.pending_reset = true;
                }
                return Ok(());
            }
            let reset_wire = step.reset_wire || std::mem::take(&mut self.pending_reset);
            if !(step.batch_round == 0 && self.prelaunched_round0) {
                let mut accesses = Vec::with_capacity(5);
                if let Some(rows) = self.rows.arena() {
                    accesses.push(TableAccess::read(rows));
                }
                accesses.extend([
                    TableAccess::read(&self.natives.consts),
                    TableAccess::write(&self.natives.a),
                    TableAccess::write(&self.natives.b),
                    TableAccess::write(&self.natives.scratch),
                ]);
                // SAFETY: all native tables are registered in `accesses` (or verified resident
                // rows disjoint from the arena), and `NativesCore` writes `degree + 1` fields
                // into `scratch[SCRATCH_COLUMNS + MEMBERS..]`.
                unsafe {
                    session.launch_external("reduce_natives_round", None, &accesses, |ext| {
                        let out = ext
                            .output(&self.natives.scratch)?
                            .wrapping_byte_add((SCRATCH_COLUMNS + MEMBERS) * size_of::<F128>());
                        let slots = NativeSlots {
                            ext,
                            native_members: self.plan.native_members,
                            out,
                        };
                        let (status, _) = self
                            .natives_core
                            .emit(
                                &slots,
                                &Cuda,
                                NativesStep::Round {
                                    round: step.batch_round,
                                    degree: self.plan.native_degree,
                                },
                            )
                            .map_err(|kind| ScheduleError::at(0, kind))?;
                        Ok(status)
                    })?;
                }
            }
            return session.run_direct_round(&DirectRoundSpec {
                member_idx: step.member_idx,
                batch_round: step.batch_round,
                poly: PolyInput::OmittedLinear {
                    coeffs: &self.natives.scratch,
                    offset: SCRATCH_COLUMNS + MEMBERS,
                    degree: self.plan.native_degree as u8,
                },
                preweighted: true,
                reset_wire,
                finish_round: step.finish_round,
            });
        }

        let reset_wire = step.reset_wire || std::mem::take(&mut self.pending_reset);
        let member = self
            .plan
            .members
            .iter()
            .find(|member| member.claim == step.member_idx)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let round_out = self
            .round_out
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;
        let degree = *member
            .degrees
            .get(step.local_round)
            .ok_or(ScheduleError::at(0, Failure::TableShape))?;

        match member.relation {
            Relation::Family => {
                let family = self
                    .family
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?;
                let [rows, jobs, consts, work] = family.inputs();
                let mut accesses = Vec::with_capacity(5);
                if let Some(tbl) = rows.arena() {
                    accesses.push(TableAccess::read(tbl));
                }
                if let Some(tbl) = jobs.arena() {
                    accesses.push(TableAccess::read(tbl));
                }
                if let Some(tbl) = consts.arena() {
                    accesses.push(TableAccess::read(tbl));
                }
                if let Some(tbl) = work.arena() {
                    accesses.push(TableAccess::write(tbl));
                }
                accesses.push(TableAccess::write(round_out));
                // SAFETY: family tables and `round_out` are verified and registered; `round_out[0]`
                // holds `1` for delayed members and `FamilyCore::emit` writes `round_out[1..1+degree+1]`.
                unsafe {
                    session.launch_external("reduce_family_round", None, &accesses, |ext| {
                        let base = ext.output(round_out)?;
                        let out = base.wrapping_byte_add(size_of::<F128>());
                        let slots = ExtraSlots {
                            ext,
                            claim: member.claim,
                            offset: member.offset,
                            unit: base.cast_const(),
                            out,
                        };
                        let (status, _) = family
                            .emit(&slots, &FamilyCuda, step.local_round)
                            .map_err(|kind| ScheduleError::at(0, kind))?;
                        Ok(status)
                    })?;
                }
            }
            Relation::Record(rec_idx) => {
                let record = self
                    .hosted
                    .get(rec_idx)
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?;
                let regions = self
                    .hosted_buffers
                    .get(rec_idx)
                    .ok_or(ScheduleError::at(0, Failure::TableShape))?
                    .regions();
                let accesses = [
                    TableAccess::read(regions.inputs),
                    TableAccess::read(regions.meta),
                    TableAccess::write(regions.levels),
                    TableAccess::write(regions.scratch),
                    TableAccess::write(round_out),
                ];
                // SAFETY: hosted record tables and `round_out` are verified and registered;
                // `RecordCore::emit` writes `degree + 1` fields into `round_out[1..]`.
                unsafe {
                    session.launch_external("reduce_hosted_round", None, &accesses, |ext| {
                        let base = ext.output(round_out)?;
                        let out = base.wrapping_byte_add(size_of::<F128>());
                        let slots = ExtraSlots {
                            ext,
                            claim: member.claim,
                            offset: member.offset,
                            unit: base.cast_const(),
                            out,
                        };
                        let (status, _) = record
                            .emit(
                                &slots,
                                &HostedCuda,
                                RecordStep::Round {
                                    round: step.local_round,
                                    degree,
                                },
                            )
                            .map_err(|kind| ScheduleError::at(0, kind))?;
                        Ok(status)
                    })?;
                }
            }
        }

        session.run_direct_round(&DirectRoundSpec {
            member_idx: step.member_idx,
            batch_round: step.batch_round,
            poly: PolyInput::OmittedLinear {
                coeffs: round_out,
                offset: 1,
                degree: degree as u8,
            },
            preweighted: member.offset == 0,
            reset_wire,
            finish_round: step.finish_round,
        })
    }

    fn on_terminal(&mut self, session: &mut BatchSession<'_>) -> Result<(), ScheduleError> {
        let mut accesses = Vec::with_capacity(3);
        if let Some(rows) = self.rows.arena() {
            accesses.push(TableAccess::read(rows));
        }
        accesses.extend([
            TableAccess::read(&self.natives.consts),
            TableAccess::write(&self.natives.scratch),
        ]);
        // SAFETY: native terminal reads `rows`/`consts`, uses `scratch`, and writes
        // `SHEET_COLUMNS` fields into the checked computed output slots starting at 0.
        unsafe {
            session.launch_external("reduce_natives_terminal", None, &accesses, |ext| {
                let out = ext.output_slot_ptr(0, SHEET_COLUMNS)?;
                let slots = NativeSlots {
                    ext,
                    native_members: self.plan.native_members,
                    out,
                };
                let (status, _) = self
                    .natives_core
                    .emit(
                        &slots,
                        &Cuda,
                        NativesStep::Terminal {
                            first: 0,
                            len: SHEET_COLUMNS,
                            slot: 0,
                        },
                    )
                    .map_err(|kind| ScheduleError::at(0, kind))?;
                Ok(status)
            })?;
        }

        let mut start = SHEET_COLUMNS;
        for member in &self.plan.members {
            let Relation::Record(rec_idx) = member.relation else {
                continue;
            };
            if member.outputs == 0 {
                continue;
            }
            let record = self
                .hosted
                .get(rec_idx)
                .ok_or(ScheduleError::at(0, Failure::TableShape))?;
            let regions = self
                .hosted_buffers
                .get(rec_idx)
                .ok_or(ScheduleError::at(0, Failure::TableShape))?
                .regions();
            let accesses = [
                TableAccess::read(regions.inputs),
                TableAccess::read(regions.meta),
                TableAccess::write(regions.levels),
                TableAccess::write(regions.scratch),
            ];
            let len = member.outputs;
            // SAFETY: hosted record tables are registered and `output_slot_ptr` validates
            // the contiguous `len`-field computed output slice starting at `start`.
            unsafe {
                session.launch_external("reduce_hosted_terminal", None, &accesses, |ext| {
                    let out = ext.output_slot_ptr(start, len)?;
                    let slots = ExtraSlots {
                        ext,
                        claim: member.claim,
                        offset: member.offset,
                        unit: ptr::null(),
                        out,
                    };
                    let (status, _) = record
                        .emit(&slots, &HostedCuda, RecordStep::Terminal { first: 0, len })
                        .map_err(|kind| ScheduleError::at(0, kind))?;
                    Ok(status)
                })?;
            }
            start += len;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
