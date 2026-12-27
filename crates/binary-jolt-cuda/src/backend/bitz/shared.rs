//! One device reduction inside the shared BitZ envelope.

use super::BitzError;
use crate::backend::{device, CudaSession};
use crate::keccak_gkr::KeccakGkrBackend;
#[cfg(feature = "cuda")]
use crate::keccak_gkr::{
    DeviceTickTable, SharedTickPlan, SharedTickReceipt, SHARED_MAX_BITZ, SHARED_MAX_ROUNDS,
    SHARED_MAX_Y_VARS,
};
use binary_jolt_keccak::{LayerChallenge, ProveError, ProverBackend, RoundEvaluations, Shape};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::bigint::SharedKeccakDriver;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::F128;
use std::cell::RefCell;
#[cfg(test)]
use std::error::Error;
use std::rc::Rc;

pub(in crate::backend) struct Shared<'a, 'k> {
    pub(super) session: &'a CudaSession<'a>,
    pub(super) driver: &'a mut (dyn SharedKeccakDriver + 'k),
    pub(super) receipt: &'a mut Option<Completed>,
}

pub(in crate::backend) struct Completed(usize);

impl Completed {
    pub(in crate::backend) fn layers(self) -> usize {
        self.0
    }
}

#[cfg(feature = "cuda")]
struct ReplayedKeccakTick {
    round_evals: Vec<[F128; 3]>,
    challenges: Vec<F128>,
    endpoint: Option<Vec<F128>>,
    round_cursor: usize,
    bind_cursor: usize,
}

struct SharedKeccakState {
    device: KeccakGkrBackend,
    #[cfg(feature = "cuda")]
    replay: Option<ReplayedKeccakTick>,
}

/// Handle to the resident Keccak GKR backend shared with [`Kernels`] on one stream.
pub(super) struct SharedTickHandle {
    #[cfg(feature = "cuda")]
    state: Rc<RefCell<SharedKeccakState>>,
}

#[cfg(feature = "cuda")]
impl SharedTickHandle {
    pub(super) fn is_layer_device_ticked(&self) -> bool {
        self.state.borrow().device.is_layer_device_ticked()
    }

    pub(super) fn state_addr(&self) -> u64 {
        self.state.borrow().device.shared_tick_state_addr()
    }

    pub(super) fn y_vars(&self) -> usize {
        self.state.borrow().device.shared_tick_y_vars()
    }

    pub(super) fn start_device_tick(
        &self,
        plan: &mut SharedTickPlan,
    ) -> Result<DeviceTickTable, BitzError> {
        self.state
            .borrow_mut()
            .device
            .start_device_tick(plan)
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn enqueue_round_work(
        &self,
        round: usize,
        table: &mut DeviceTickTable,
        rho_prev_dev: u64,
    ) -> Result<(), BitzError> {
        self.state
            .borrow_mut()
            .device
            .enqueue_device_tick_round_work(round, table, rho_prev_dev)
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn enqueue_step(&self, round: usize) -> Result<(), BitzError> {
        self.state
            .borrow_mut()
            .device
            .enqueue_device_tick_step(round)
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn enqueue_finish(&self) -> Result<(), BitzError> {
        self.state
            .borrow_mut()
            .device
            .enqueue_device_tick_finish()
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn download_receipt(&self) -> Result<SharedTickReceipt, BitzError> {
        self.state
            .borrow_mut()
            .device
            .download_shared_tick_receipt()
            .map_err(|_| BitzError::ScheduleReceipt)
    }

    pub(super) fn install_replay(
        &self,
        round_evals: Vec<[F128; 3]>,
        challenges: Vec<F128>,
        endpoint: Vec<F128>,
    ) -> Result<(), BitzError> {
        let mut state = self.state.borrow_mut();
        if state.replay.is_some() {
            return Err(BitzError::ScheduleReceipt);
        }
        state.replay = Some(ReplayedKeccakTick {
            round_evals,
            challenges,
            endpoint: Some(endpoint),
            round_cursor: 0,
            bind_cursor: 0,
        });
        Ok(())
    }

    pub(super) fn finish_replay(&self) -> Result<(), BitzError> {
        let mut state = self.state.borrow_mut();
        let Some(replay) = state.replay.take() else {
            return Err(BitzError::ScheduleReceipt);
        };
        if replay.round_cursor != replay.round_evals.len()
            || replay.bind_cursor != replay.challenges.len()
            || replay.endpoint.is_some()
        {
            return Err(BitzError::ScheduleReceipt);
        }
        Ok(())
    }
}

impl Shared<'_, '_> {
    pub(super) fn prove(
        self,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
        wire: &mut Output,
        mut body: impl FnMut(
            &mut BinaryJoltTranscript,
            &mut dyn SharedKeccakDriver,
            &SharedTickHandle,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<(), BinaryJoltProverError> {
        #[cfg(feature = "cuda")]
        let device_ticked_mask = {
            let mut mask = 0u32;
            for tick in self.driver.plan().ticks() {
                if let (Some(bitz), Some(keccak_layer)) = (tick.bitz, tick.keccak) {
                    let b = bitz.parent_vars();
                    let k = tick.keccak_rounds();
                    let y = k.saturating_sub(11);
                    if keccak_layer < 32
                        && (1..=SHARED_MAX_BITZ).contains(&b)
                        && (5..=SHARED_MAX_Y_VARS).contains(&y)
                        && k == y + 11
                        && b.max(k) <= SHARED_MAX_ROUNDS
                    {
                        mask |= 1u32 << keccak_layer;
                    }
                }
            }
            mask
        };
        #[cfg(not(feature = "cuda"))]
        let device_ticked_mask = 0u32;
        let shared_slot: Rc<RefCell<Option<SharedTickHandle>>> = Rc::new(RefCell::new(None));
        let seed_slot = Rc::clone(&shared_slot);
        let run_slot = Rc::clone(&shared_slot);
        self.driver.with_deferred_chain(&mut |chain, sends| {
            chain.prove_ticked_device(
                (transcript, vectors),
                (&mut *wire, sends),
                |shape, inputs, point| {
                    let (kernels, lanes) = Kernels::seed_with_mask(
                        self.session,
                        shape,
                        inputs,
                        point,
                        self.receipt,
                        device_ticked_mask,
                    )?;
                    #[cfg(feature = "cuda")]
                    let handle = kernels.handle();
                    #[cfg(not(feature = "cuda"))]
                    let handle = SharedTickHandle {};
                    *seed_slot.borrow_mut() = Some(handle);
                    Ok((kernels, lanes))
                },
                &mut |transcript: &mut BinaryJoltTranscript,
                      driver: &mut dyn SharedKeccakDriver| {
                    let handle_ref = run_slot.borrow();
                    let handle = handle_ref
                        .as_ref()
                        .ok_or_else(|| device(BitzError::ScheduleReceipt))?;
                    body(transcript, driver, handle)
                },
            )
        })?;
        if self.driver.layer() != self.driver.depth() {
            return Err(device(BitzError::ScheduleReceipt));
        }
        Ok(())
    }
}

// The ticked wrapper uses ProveError. Count only completed endpoint downloads
// and issue the receipt after the final input fold has synchronized.
pub(in crate::backend) struct Kernels<'a> {
    state: Rc<RefCell<SharedKeccakState>>,
    layers: usize,
    completion: &'a mut Option<Completed>,
}

impl<'a> Kernels<'a> {
    #[cfg(feature = "cuda")]
    fn handle(&self) -> SharedTickHandle {
        SharedTickHandle {
            state: Rc::clone(&self.state),
        }
    }

    pub(in crate::backend) fn seed(
        session: &CudaSession<'_>,
        shape: Shape,
        inputs: &[&[[u64; 25]]],
        point: &[F128],
        completion: &'a mut Option<Completed>,
    ) -> Result<(Self, Vec<[F128; 25]>), BinaryJoltProverError> {
        Self::seed_with_mask(session, shape, inputs, point, completion, 0)
    }

    fn seed_with_mask(
        session: &CudaSession<'_>,
        shape: Shape,
        inputs: &[&[[u64; 25]]],
        point: &[F128],
        completion: &'a mut Option<Completed>,
        #[cfg_attr(
            not(feature = "cuda"),
            expect(
                unused_variables,
                reason = "host emulation runs ticks without device shared-tick scheduling"
            )
        )]
        ticked_mask: u32,
    ) -> Result<(Self, Vec<[F128; 25]>), BinaryJoltProverError> {
        let ctx = &session.context;
        let arena = session
            .shape
            .keccak
            .map(|(id, bytes)| ctx.reserve(id, bytes))
            .transpose()
            .map_err(device)?;
        if arena.is_some() {
            // Earlier users of the same range may have queued copies.
            ctx.sync().map_err(device)?;
        }
        #[cfg_attr(
            not(feature = "cuda"),
            expect(
                unused_mut,
                reason = "device ticked mask is set only under the cuda feature"
            )
        )]
        let (mut device, lanes) =
            KeccakGkrBackend::shared(ctx.device().ordinal, shape, inputs, point, arena)
                .map_err(device)?;
        #[cfg(feature = "cuda")]
        device.set_ticked_layers(ticked_mask);
        Ok((
            Self {
                state: Rc::new(RefCell::new(SharedKeccakState {
                    device,
                    #[cfg(feature = "cuda")]
                    replay: None,
                })),
                layers: 0,
                completion,
            },
            lanes,
        ))
    }
}

impl ProverBackend for Kernels<'_> {
    type Error = ProveError;

    fn shape(&self) -> Shape {
        self.state.borrow().device.shape()
    }

    fn middle_words(&mut self, instance: &[F128]) -> Result<Vec<F128>, ProveError> {
        self.state
            .borrow_mut()
            .device
            .middle_words(instance)
            .map_err(|_| ProveError::Device)
    }

    fn products(
        &mut self,
        step: usize,
        point: &[F128],
        weights: &[F128],
    ) -> Result<[F128; 47], ProveError> {
        if step != self.layers {
            return Err(ProveError::Device);
        }
        self.state
            .borrow_mut()
            .device
            .products(step, point, weights)
            .map_err(|_| ProveError::Device)
    }

    fn prepare_layer(&mut self, step: usize, challenge: LayerChallenge) -> Result<(), ProveError> {
        self.state
            .borrow_mut()
            .device
            .prepare_layer(step, challenge)
            .map_err(|_| ProveError::Device)
    }

    fn round(&mut self, later: &[F128]) -> Result<RoundEvaluations, ProveError> {
        let mut state = self.state.borrow_mut();
        #[cfg(feature = "cuda")]
        if let Some(replay) = state.replay.as_mut() {
            let expected_later = replay
                .round_evals
                .len()
                .checked_sub(replay.round_cursor + 1)
                .ok_or(ProveError::Device)?;
            if later.len() != expected_later {
                return Err(ProveError::Device);
            }
            let evals = *replay
                .round_evals
                .get(replay.round_cursor)
                .ok_or(ProveError::Device)?;
            replay.round_cursor += 1;
            return Ok(RoundEvaluations::Full(evals));
        }
        state.device.round(later).map_err(|_| ProveError::Device)
    }

    fn bind(&mut self, rho: F128) -> Result<(), ProveError> {
        let mut state = self.state.borrow_mut();
        #[cfg(feature = "cuda")]
        if let Some(replay) = state.replay.as_mut() {
            let expected = *replay
                .challenges
                .get(replay.bind_cursor)
                .ok_or(ProveError::Device)?;
            if expected != rho {
                return Err(ProveError::Device);
            }
            replay.bind_cursor += 1;
            return Ok(());
        }
        state.device.bind(rho).map_err(|_| ProveError::Device)
    }

    fn finish_layer(&mut self) -> Result<Vec<F128>, ProveError> {
        let mut state = self.state.borrow_mut();
        #[cfg(feature = "cuda")]
        if let Some(replay) = state.replay.as_mut() {
            if replay.round_cursor != replay.round_evals.len()
                || replay.bind_cursor != replay.challenges.len()
            {
                return Err(ProveError::Device);
            }
            let endpoint = replay.endpoint.take().ok_or(ProveError::Device)?;
            state
                .device
                .finish_device_tick_layer()
                .map_err(|_| ProveError::Device)?;
            self.layers += 1;
            return Ok(endpoint);
        }
        let endpoint = state
            .device
            .finish_layer()
            .map_err(|_| ProveError::Device)?;
        self.layers += 1;
        Ok(endpoint)
    }

    fn fold_inputs(&mut self, pack: &[F128]) -> Result<Vec<F128>, ProveError> {
        if self.layers != self.shape().depth() || self.completion.is_some() {
            return Err(ProveError::Device);
        }
        let inputs = self
            .state
            .borrow_mut()
            .device
            .fold_inputs(pack)
            .map_err(|_| ProveError::Device)?;
        *self.completion = Some(Completed(self.layers));
        Ok(inputs)
    }
}

// keep: (e) An input fold without the device layer endpoints cannot certify shared ticks.
#[cfg(test)]
#[cfg_attr(feature = "cuda", ignore = "requires CUDA")]
#[test]
fn strict_keccak_rejects_premature_fold() -> Result<(), Box<dyn Error>> {
    use crate::{CudaBackend, Shape as ArenaShape};

    let shape = Shape::new(9, 12)?;
    let mut receipt = None;
    let plan = ArenaShape::new(9, 1, vec![]);
    #[cfg(not(feature = "cuda"))]
    let backend = CudaBackend::emulated(&plan)?;
    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &plan)?;
    let session = backend.session(&plan)?;
    let (mut kernels, _) =
        Kernels::seed(&session, shape, &[&[]], &[F128::default(); 9], &mut receipt)?;
    assert_eq!(
        kernels.fold_inputs(&[F128::default(); 5]),
        Err(ProveError::Device)
    );
    assert!(receipt.is_none());
    Ok(())
}
