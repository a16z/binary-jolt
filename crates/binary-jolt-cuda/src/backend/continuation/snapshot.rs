use std::{
    error::Error,
    fmt::{Debug, Formatter, Result as FmtResult},
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak,
    },
};

use binary_jolt_arith::{LOG_ROW_WORDS, ROW_WORDS, SHEET_COLUMNS};
use binary_jolt_pcs::{backend::CheckedCommitShape, snapshot::Snapshot};
use binary_jolt_prover::{
    continuation::{ChunkingError, ContinuationSnapshots, ResidentSnapshot, SnapshotSlotSide},
    error::BinaryJoltProverError,
};
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    continuation::Role,
    snapshot::{SnapshotCertificate, SnapshotContext, SnapshotIdentity, SnapshotRequest},
};
use jolt_field::F128;

use crate::backend::CudaSession;
use crate::continuation_plan::SNAPSHOT_SLOTS;
use crate::device::whir::{
    snapshot::{
        resident::{worker_authorization_digest, C2Error},
        ContinuationRows, FoldedSnapshot,
    },
    FoldedWhirError,
};
use crate::device::{fits, Device, DeviceTable, GpuError, ProofContext, Refusal, Shape};

/// Role of a live snapshot slot lease inside the three-slot continuation pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SnapshotSide {
    Incoming = 0,
    Outgoing = 1,
}

impl SnapshotSide {
    fn from_raw(raw: u8) -> Self {
        if raw == Self::Incoming as u8 {
            Self::Incoming
        } else {
            Self::Outgoing
        }
    }
}

/// Exclusive generation-bound identity of one resident continuation snapshot slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotSlotKey {
    pub execution_id: [u8; 32],
    pub cut: u32,
    pub generation: u64,
    pub physical_slot: usize,
    pub identity: SnapshotIdentity,
}

pub(crate) struct SnapshotRegistry {
    state: Mutex<RegistryState>,
    released: Condvar,
}

impl Default for SnapshotRegistry {
    fn default() -> Self {
        Self {
            state: Mutex::new(RegistryState {
                next_generation: 1,
                live: Vec::new(),
                stream: None,
                retiring: 0,
                cancelled_through: 0,
                next_advice_generation: 1,
                active_advice_generation: 0,
                cancelled_advice_through: 0,
            }),
            released: Condvar::new(),
        }
    }
}

struct LiveLease {
    key: SnapshotSlotKey,
    side: SnapshotSide,
    lease: Weak<SnapshotLease>,
}

struct StreamSlot<C = ProofContext> {
    words: u8,
    shape: Box<Shape>,
    slot_bytes: u64,
    context: C,
}

impl<C> StreamSlot<C> {
    fn new(
        words: u8,
        slot: usize,
        allocate: &mut impl FnMut(&Shape) -> Result<C, GpuError>,
    ) -> Result<Self, GpuError> {
        let shape = Box::new(Shape::release_snapshot_slot(words)?);
        let slot_bytes = fits(&shape)?.bytes();
        let _span = tracing::info_span!("continuation.snapshot.allocate", slot, words).entered();
        let context = allocate(&shape)?;
        Ok(Self {
            words,
            shape,
            slot_bytes,
            context,
        })
    }
}

enum StreamSlots<C = ProofContext> {
    Single,
    Rotating {
        max_words: u8,
        slots: [Option<StreamSlot<C>>; SNAPSHOT_SLOTS],
    },
}

impl<C> StreamSlots<C> {
    fn allocated_bytes(&self) -> Result<u64, Refusal> {
        match self {
            Self::Single => Ok(0),
            Self::Rotating { slots, .. } => {
                let mut total = 0_u64;
                for slot in slots.iter().flatten() {
                    total = total
                        .checked_add(slot.slot_bytes)
                        .ok_or(Refusal::Overflow)?;
                }
                Ok(total)
            }
        }
    }

    fn needs_upgrade(
        stream: Option<&Self>,
        role: Role,
        needed_slots: usize,
        target_words: u8,
    ) -> bool {
        match stream {
            Some(Self::Rotating { max_words, slots }) => {
                role.has_output()
                    && (target_words > *max_words
                        || slots
                            .iter()
                            .take(needed_slots)
                            .flatten()
                            .any(|slot| slot.words < target_words.max(*max_words)))
            }
            None | Some(Self::Single) => false,
        }
    }

    fn ensure(
        stream: &mut Option<Self>,
        role: Role,
        needed_slots: usize,
        target_words: Option<u8>,
        live_slot: [bool; SNAPSHOT_SLOTS],
        allocate: &mut impl FnMut(&Shape) -> Result<C, GpuError>,
        finish: &mut impl FnMut(C) -> Result<(), GpuError>,
    ) -> Result<u64, GpuError> {
        if role == Role::Single {
            if needed_slots != 0 || target_words.is_some() {
                return Err(Refusal::ContinuationSnapshotShape.into());
            }
            match stream {
                None => *stream = Some(Self::Single),
                Some(Self::Single) => {}
                Some(Self::Rotating { .. }) => {
                    return Err(Refusal::ContinuationSnapshotShape.into());
                }
            }
            return Ok(0);
        }
        let target_words = target_words.ok_or(Refusal::ContinuationSnapshotShape)?;
        if needed_slots == 0 || needed_slots > SNAPSHOT_SLOTS {
            return Err(Refusal::ContinuationSnapshotShape.into());
        }
        let rotating = stream.get_or_insert_with(|| Self::Rotating {
            max_words: target_words,
            slots: [None, None, None],
        });
        let Self::Rotating { max_words, slots } = rotating else {
            return Err(Refusal::ContinuationSnapshotShape.into());
        };
        let next_max = (*max_words).max(target_words);
        *max_words = next_max;
        for (index, slot) in slots.iter_mut().enumerate().take(needed_slots) {
            let replace = match slot.as_ref() {
                None => true,
                Some(existing) => {
                    role.has_output()
                        && !live_slot.get(index).copied().unwrap_or(false)
                        && existing.words < next_max
                }
            };
            if !replace {
                continue;
            }
            if let Some(old) = slot.take() {
                finish(old.context)?;
            }
            *slot = Some(StreamSlot::new(next_max, index, allocate)?);
        }
        rotating.allocated_bytes().map_err(Into::into)
    }

    fn finish_all(
        self,
        finish: &mut impl FnMut(C) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let Self::Rotating { slots, .. } = self else {
            return Ok(());
        };
        let mut first_error = None;
        for slot in slots.into_iter().flatten() {
            if let Err(error) = finish(slot.context) {
                let _ = first_error.get_or_insert(error);
            }
        }
        match first_error {
            None => Ok(()),
            Some(error) => Err(error),
        }
    }
}

impl StreamSlots<ProofContext> {
    fn reserve(&self, commit: CheckedCommitShape) -> Result<ContinuationRows, FoldedWhirError> {
        let Self::Rotating { slots, .. } = self else {
            return Err(FoldedWhirError::Geometry);
        };
        let commit_words = u8::try_from(
            commit
                .plan()
                .geometry()
                .log_rows
                .checked_add(LOG_ROW_WORDS)
                .ok_or(FoldedWhirError::Geometry)?,
        )
        .map_err(|_| FoldedWhirError::Geometry)?;
        let mut matched_capacity = false;
        for (index, slot) in slots.iter().enumerate() {
            let Some(slot) = slot else {
                continue;
            };
            if slot.words < commit_words {
                continue;
            }
            matched_capacity = true;
            let layout = slot
                .shape
                .continuation_snapshot_slots()
                .ok_or(FoldedWhirError::Geometry)?;
            match layout.reserve(&slot.context, commit.clone()) {
                Ok(rows) => return Ok(rows.in_physical_slot(index)),
                Err(FoldedWhirError::Claimed) => {}
                Err(error) => return Err(error),
            }
        }
        if matched_capacity {
            Err(FoldedWhirError::Claimed)
        } else {
            Err(FoldedWhirError::Geometry)
        }
    }
}

struct RegistryState {
    stream: Option<StreamSlots>,
    next_generation: u64,
    live: Vec<LiveLease>,
    retiring: usize,
    cancelled_through: u64,
    next_advice_generation: u64,
    active_advice_generation: u64,
    cancelled_advice_through: u64,
}

impl Debug for SnapshotRegistry {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SnapshotRegistry").finish_non_exhaustive()
    }
}

impl SnapshotRegistry {
    pub(crate) fn allocated_stream_snapshot_bytes(&self) -> u64 {
        match &lock(&self.state).stream {
            Some(stream) => stream.allocated_bytes().unwrap_or(0),
            None => 0,
        }
    }

    pub(crate) fn finish_checked(&self) -> Result<(), GpuError> {
        let Some(stream) = lock(&self.state).stream.take() else {
            return Ok(());
        };
        stream.finish_all(&mut ProofContext::finish_owned_device)
    }

    pub(super) fn allocate_advice_generation(&self) -> u64 {
        let mut state = lock(&self.state);
        let generation = state.next_advice_generation;
        state.next_advice_generation = generation.saturating_add(1);
        state.active_advice_generation = generation;
        generation
    }

    pub(super) fn is_advice_generation_active(&self, generation: u64) -> bool {
        let state = lock(&self.state);
        generation != 0
            && generation > state.cancelled_advice_through
            && generation == state.active_advice_generation
    }

    fn is_cancelled(&self, generation: u64) -> bool {
        generation == 0 || generation <= lock(&self.state).cancelled_through
    }

    fn resolve_unique(
        &self,
        filter: Option<(u32, SnapshotSide)>,
        snapshot: SnapshotIdentity,
    ) -> Result<Arc<SnapshotLease>, MissingSnapshotLease> {
        // Collect upgraded leases under the registry lock and filter/drop
        // outside it so destructor re-entry cannot deadlock, resolving by
        // `(cut, side)` when supplied so equal-root chunks succeed.
        let candidates = {
            let mut state = lock(&self.state);
            state.live.retain(|entry| entry.lease.strong_count() != 0);
            let cancelled_through = state.cancelled_through;
            state
                .live
                .iter()
                .filter(|entry| {
                    entry.key.identity == snapshot
                        && entry.key.generation > cancelled_through
                        && filter.is_none_or(|(_, side)| entry.side == side)
                })
                .filter_map(|entry| entry.lease.upgrade())
                .collect::<Vec<_>>()
        };
        let mut active = candidates.into_iter().filter(|lease| {
            let cut_matches = match (filter, lease.binding.cut()) {
                (None, _) => true,
                (Some((cut, SnapshotSide::Outgoing)), Some(bound_cut)) => bound_cut == cut,
                (Some((cut, SnapshotSide::Incoming)), Some(bound_cut)) => {
                    bound_cut.checked_add(1) == Some(cut)
                }
                (Some(_), None) => false,
            };
            cut_matches
                && !lease.cancelled.load(Ordering::Acquire)
                && !lease.retiring.load(Ordering::Acquire)
        });
        let Some(lease) = active.next() else {
            return Err(MissingSnapshotLease);
        };
        if active.next().is_some() {
            drop(active);
            drop(lease);
            return Err(MissingSnapshotLease);
        }
        Ok(lease)
    }

    /// Transitions an outgoing slot lease to incoming after commit for cut `key.cut + 1`.
    fn promote_to_incoming(&self, key: SnapshotSlotKey) -> Result<(), MissingSnapshotLease> {
        let upgraded: Option<Arc<SnapshotLease>>;
        let promoted = {
            let mut state = lock(&self.state);
            state.live.retain(|entry| entry.lease.strong_count() != 0);
            if key.generation == 0 || key.generation <= state.cancelled_through {
                upgraded = None;
                false
            } else if let Some(entry) = state
                .live
                .iter_mut()
                .find(|entry| entry.key == key && entry.side == SnapshotSide::Outgoing)
            {
                upgraded = entry.lease.upgrade();
                if let Some(lease) = &upgraded {
                    if !lease.cancelled.load(Ordering::Acquire) {
                        entry.side = SnapshotSide::Incoming;
                        lease.set_side(SnapshotSide::Incoming);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                upgraded = None;
                false
            }
        };
        drop(upgraded);
        if promoted {
            Ok(())
        } else {
            Err(MissingSnapshotLease)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SnapshotBinding {
    Unbound,
    Cut(u32),
}

impl SnapshotBinding {
    fn cut(self) -> Option<u32> {
        match self {
            Self::Unbound => None,
            Self::Cut(cut) => Some(cut),
        }
    }
}

struct SnapshotLease {
    key: SnapshotSlotKey,
    binding: SnapshotBinding,
    side: AtomicU8,
    oracle: Mutex<Option<FoldedSnapshot>>,
    worker_cancel: Option<Arc<dyn Fn() + Send + Sync>>,
    registry: Arc<SnapshotRegistry>,
    retiring: AtomicBool,
    cancelled: AtomicBool,
}

impl SnapshotLease {
    fn side(&self) -> SnapshotSide {
        SnapshotSide::from_raw(self.side.load(Ordering::Acquire))
    }

    fn set_side(&self, side: SnapshotSide) {
        self.side.store(side as u8, Ordering::Release);
    }

    fn cancel_inner(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(cancel) = &self.worker_cancel {
            cancel();
        }
        if let Some(oracle) = lock(&self.oracle).take() {
            oracle.cancel();
            drop(oracle);
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("CUDA snapshot column evaluation requires a live, uncancelled snapshot lease")]
struct MissingSnapshotLease;

impl Drop for SnapshotLease {
    fn drop(&mut self) {
        // Drop the oracle before taking the registry lock so waiters never
        // contend on the registry mutex during device cleanup, then update
        // `retiring` and notify under the lock so no waiter misses retirement.
        drop(
            self.oracle
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .take(),
        );
        let mut registry = lock(&self.registry.state);
        registry.live.retain(|entry| entry.key != self.key);
        if *self.retiring.get_mut() {
            registry.retiring = registry.retiring.saturating_sub(1);
        }
        self.registry.released.notify_all();
    }
}

struct CudaSnapshot {
    key: SnapshotSlotKey,
    lease: Arc<SnapshotLease>,
}

impl ResidentSnapshot for CudaSnapshot {
    fn identity(&self) -> SnapshotIdentity {
        self.key.identity
    }

    fn generation(&self) -> u64 {
        self.key.generation
    }

    fn promote_to_incoming(&self) {
        let _ = self.lease.registry.promote_to_incoming(self.key);
    }

    fn begin_retirement(&self) {
        let mut registry = lock(&self.lease.registry.state);
        if !self.lease.retiring.swap(true, Ordering::AcqRel) {
            registry.retiring += 1;
        }
    }

    fn cancel(&self) {
        self.lease.cancel_inner();
        self.lease.registry.released.notify_all();
    }

    fn cancel_handle(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let lease = Arc::clone(&self.lease);
        Some(Arc::new(move || {
            lease.cancel_inner();
            lease.registry.released.notify_all();
        }))
    }

    fn prove_certificate(
        self: Box<Self>,
        context: &SnapshotContext,
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        let generation = self.key.generation;
        let auth =
            worker_authorization_digest(context, generation, out, input, seals).map_err(device)?;
        self.prove_certificate_authorized(context, generation, auth, out, input, seals)
    }

    fn prove_certificate_authorized(
        self: Box<Self>,
        context: &SnapshotContext,
        generation: u64,
        authorization: [u8; 32],
        out: &SnapshotRequest,
        input: &SnapshotRequest,
        seals: &[[u8; 32]; 2],
    ) -> Result<SnapshotCertificate, ChunkingError> {
        if generation != self.key.generation
            || self.lease.cancelled.load(Ordering::Acquire)
            || self.lease.registry.is_cancelled(generation)
            || out.snapshot != self.key.identity
            || input.snapshot != self.key.identity
        {
            return Err(device(C2Error::Authorization).into());
        }
        if let Some(bound_cut) = self.lease.binding.cut() {
            if Some(context.cut) != bound_cut.checked_add(1)
                || out.chunk != bound_cut
                || input.chunk != context.cut
                || self.lease.side() != SnapshotSide::Incoming
            {
                return Err(device(C2Error::Authorization).into());
            }
        }
        // Take the oracle outside the registry lock so worker execution and
        // completion never block registry operations.
        let oracle = lock(&self.lease.oracle)
            .take()
            .ok_or_else(|| device(MissingSnapshotLease))?;
        let (_wire, certificate) = oracle
            .prove_certificate_authorized(context, generation, authorization, out, input, seals)
            .map_err(device)?;
        if self.lease.cancelled.load(Ordering::Acquire)
            || self.lease.registry.is_cancelled(generation)
        {
            return Err(device(C2Error::Authorization).into());
        }
        Ok(certificate)
    }
}

impl CudaSession<'_> {
    pub(crate) fn stream_snapshot_slot_bytes(words: u8) -> Result<u64, Refusal> {
        Ok(fits(&Shape::release_snapshot_slot(words)?)?.bytes())
    }

    /// Ensures the stream owns `needed_slots` snapshot arenas sized for
    /// `target_words`, freeing any non-live smaller slot before allocating its
    /// replacement while leaving live incoming leases untouched.
    pub(crate) fn ensure_stream_snapshots(
        &self,
        role: Role,
        needed_slots: usize,
        target_words: Option<u8>,
    ) -> Result<u64, GpuError> {
        self.snapshots
            .ensure_stream_snapshots(role, needed_slots, target_words)
    }

    /// Reserves one physical snapshot slot, waiting outside any device work
    /// while a retiring certificate worker frees its slot.
    fn reserve_snapshot_slot(
        &self,
        shape: CheckedCommitShape,
    ) -> Result<ContinuationRows, ChunkingError> {
        let mut registry = lock(&self.snapshots.state);
        loop {
            let reserved = match registry.stream.as_ref() {
                Some(stream) => stream.reserve(shape.clone()),
                None => self
                    .shape
                    .continuation_snapshot_slots()
                    .ok_or(ChunkingError::Dimension)?
                    .reserve(&self.context, shape.clone()),
            };
            match reserved {
                Ok(rows) => return Ok(rows),
                Err(FoldedWhirError::Claimed) if registry.retiring != 0 => {
                    registry = tracing::info_span!("continuation.snapshot.wait").in_scope(|| {
                        self.snapshots
                            .released
                            .wait(registry)
                            .unwrap_or_else(PoisonError::into_inner)
                    });
                }
                Err(error) => return Err(device(error).into()),
            }
        }
    }

    fn register_snapshot(
        &self,
        binding: SnapshotBinding,
        side: SnapshotSide,
        oracle: FoldedSnapshot,
    ) -> (Box<dyn ResidentSnapshot>, SnapshotSlotKey) {
        let worker_cancel = oracle.cancel_hook();
        let slot_index = oracle.slot_index();
        let identity = oracle.identity();
        let mut registry = lock(&self.snapshots.state);
        let generation = registry.next_generation;
        registry.next_generation = generation.saturating_add(1);
        let key = SnapshotSlotKey {
            execution_id: [0; 32],
            cut: binding.cut().unwrap_or(0),
            generation,
            physical_slot: slot_index,
            identity,
        };
        let lease = Arc::new(SnapshotLease {
            key,
            binding,
            side: AtomicU8::new(side as u8),
            oracle: Mutex::new(Some(oracle)),
            worker_cancel,
            registry: Arc::clone(&self.snapshots),
            retiring: AtomicBool::default(),
            cancelled: AtomicBool::default(),
        });
        registry
            .live
            .retain(|entry| entry.lease.strong_count() != 0);
        registry.live.push(LiveLease {
            key,
            side,
            lease: Arc::downgrade(&lease),
        });
        drop(registry);
        (Box::new(CudaSnapshot { key, lease }), key)
    }
}

impl ContinuationSnapshots for CudaSession<'_> {
    fn commit(
        &self,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        self.commit_image(SnapshotBinding::Unbound, image, used_words)
    }

    fn commit_for_cut(
        &self,
        cut: u32,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        self.commit_image(SnapshotBinding::Cut(cut), image, used_words)
    }

    fn columns(
        &self,
        snapshot: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        self.evaluate_unique_columns(None, snapshot, row)
    }

    fn columns_for_cut(
        &self,
        cut: u32,
        side: SnapshotSlotSide,
        snapshot: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        let expected_side = match side {
            SnapshotSlotSide::Incoming => SnapshotSide::Incoming,
            SnapshotSlotSide::Outgoing => SnapshotSide::Outgoing,
        };
        self.evaluate_unique_columns(Some((cut, expected_side)), snapshot, row)
    }
}

impl CudaSession<'_> {
    fn commit_image(
        &self,
        binding: SnapshotBinding,
        image: &[u64],
        used_words: usize,
    ) -> Result<Box<dyn ResidentSnapshot>, ChunkingError> {
        let exponent = Snapshot::word_exponent_for_extent(used_words)?;
        let word_count = 1_usize
            .checked_shl(exponent.into())
            .ok_or(ChunkingError::Dimension)?;
        if used_words > image.len() {
            return Err(ChunkingError::Dimension);
        }
        let padded;
        let words = if let Some(words) = image.get(..word_count) {
            words
        } else {
            padded = image
                .iter()
                .copied()
                .chain(std::iter::repeat(0))
                .take(word_count)
                .collect::<Vec<_>>();
            &padded
        };
        let geometry = BitsGeometry {
            log_rows: usize::from(exponent) - LOG_ROW_WORDS,
        };
        let shape = CheckedCommitShape::snapshot(geometry).map_err(device)?;
        let rows = self.reserve_snapshot_slot(shape)?;
        let packed = words.as_chunks::<ROW_WORDS>().0;
        let populated = tracing::info_span!("continuation.snapshot.image")
            .in_scope(|| rows.upload(packed))
            .map_err(device)?;
        let oracle = populated.commit_snapshot().map_err(device)?;
        let (handle, _key) = self.register_snapshot(binding, SnapshotSide::Outgoing, oracle);
        Ok(handle)
    }

    pub(crate) fn incoming_snapshot_rows(
        &self,
        cut: u32,
        snapshot: SnapshotIdentity,
    ) -> Option<DeviceTable<[u64; 4]>> {
        let owner = self.oracles.unwrap_or(self);
        let lease = owner
            .snapshots
            .resolve_unique(Some((cut, SnapshotSide::Incoming)), snapshot)
            .or_else(|_| owner.snapshots.resolve_unique(None, snapshot))
            .ok()?;
        let oracle = lock(&lease.oracle);
        oracle.as_ref().map(FoldedSnapshot::rows_table)
    }

    fn evaluate_unique_columns(
        &self,
        filter: Option<(u32, SnapshotSide)>,
        snapshot: SnapshotIdentity,
        row: &[F128],
    ) -> Result<Option<Box<[F128; SHEET_COLUMNS]>>, BinaryJoltProverError> {
        let lease = self
            .snapshots
            .resolve_unique(filter, snapshot)
            .map_err(device)?;
        let oracle = lock(&lease.oracle);
        oracle
            .as_ref()
            .ok_or_else(|| device(MissingSnapshotLease))?
            .evaluate_columns(row)
            .map(Some)
            .map_err(device)
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn device(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

impl SnapshotRegistry {
    fn ensure_stream_snapshots(
        &self,
        role: Role,
        needed_slots: usize,
        target_words: Option<u8>,
    ) -> Result<u64, GpuError> {
        let mut registry = lock(&self.state);
        if role != Role::Single {
            let target = target_words.ok_or(Refusal::ContinuationSnapshotShape)?;
            if StreamSlots::needs_upgrade(registry.stream.as_ref(), role, needed_slots, target) {
                while registry.retiring != 0 {
                    registry = tracing::info_span!("continuation.snapshot.wait").in_scope(|| {
                        self.released
                            .wait(registry)
                            .unwrap_or_else(PoisonError::into_inner)
                    });
                }
            }
        }
        registry
            .live
            .retain(|entry| entry.lease.strong_count() != 0);
        let mut live_slot = [false; SNAPSHOT_SLOTS];
        for entry in &registry.live {
            if let Some(flag) = live_slot.get_mut(entry.key.physical_slot) {
                *flag = true;
            }
        }
        StreamSlots::ensure(
            &mut registry.stream,
            role,
            needed_slots,
            target_words,
            live_slot,
            &mut |slot| Device::new(0, slot)?.begin(),
            &mut ProofContext::finish_owned_device,
        )
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "unit tests unwrap fixed stream slot shapes and budgets"
    )]

    use std::cell::RefCell;

    use super::{fits, CudaSession, GpuError, Refusal, Role, Shape, StreamSlots, SNAPSHOT_SLOTS};
    use crate::device::DEVICE_BYTES;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum SlotEvent {
        Alloc(u64),
        Free(u64),
    }

    fn slot_bytes(words: u8) -> u64 {
        CudaSession::stream_snapshot_slot_bytes(words).unwrap()
    }

    // keep: (a) stream snapshot slots start at cut 0's actual exponent, grow across a power of two without disturbing live incoming slots, free smaller slots before allocating replacements, and admit exponent 26 through fits
    #[test]
    fn stream_snapshot_slots_grow_across_power_of_two_and_admit_exponent_26() {
        let events: RefCell<Vec<SlotEvent>> = RefCell::new(Vec::new());
        let mut alloc = |shape: &Shape| -> Result<u64, GpuError> {
            let bytes = fits(shape)?.bytes();
            events.borrow_mut().push(SlotEvent::Alloc(bytes));
            Ok(bytes)
        };
        let mut finish = |bytes: u64| -> Result<(), GpuError> {
            events.borrow_mut().push(SlotEvent::Free(bytes));
            Ok(())
        };

        let (s5, s6) = (slot_bytes(5), slot_bytes(6));
        let mut slots: Option<StreamSlots<u64>> = None;
        let bytes0 = StreamSlots::ensure(
            &mut slots,
            Role::First,
            1,
            Some(5),
            [false; SNAPSHOT_SLOTS],
            &mut alloc,
            &mut finish,
        )
        .unwrap();
        assert_eq!(bytes0, s5);
        assert_eq!(*events.borrow(), vec![SlotEvent::Alloc(s5)]);

        assert!(StreamSlots::needs_upgrade(
            slots.as_ref(),
            Role::Middle,
            2,
            6
        ));
        let bytes1 = StreamSlots::ensure(
            &mut slots,
            Role::Middle,
            2,
            Some(6),
            [true, false, false],
            &mut alloc,
            &mut finish,
        )
        .unwrap();
        assert_eq!(bytes1, s5 + s6);
        assert_eq!(
            *events.borrow(),
            vec![SlotEvent::Alloc(s5), SlotEvent::Alloc(s6)]
        );

        assert!(StreamSlots::needs_upgrade(
            slots.as_ref(),
            Role::Middle,
            3,
            6
        ));
        let bytes2 = StreamSlots::ensure(
            &mut slots,
            Role::Middle,
            3,
            Some(6),
            [false, true, false],
            &mut alloc,
            &mut finish,
        )
        .unwrap();
        assert_eq!(bytes2, 3 * s6);
        assert_eq!(
            *events.borrow(),
            vec![
                SlotEvent::Alloc(s5),
                SlotEvent::Alloc(s6),
                SlotEvent::Free(s5),
                SlotEvent::Alloc(s6),
                SlotEvent::Alloc(s6),
            ]
        );

        assert!(!StreamSlots::needs_upgrade(
            slots.as_ref(),
            Role::Last,
            3,
            6
        ));
        let bytes3 = StreamSlots::ensure(
            &mut slots,
            Role::Last,
            3,
            Some(6),
            [false, false, true],
            &mut alloc,
            &mut finish,
        )
        .unwrap();
        assert_eq!(bytes3, 3 * s6);
        assert_eq!(events.borrow().len(), 5);

        slots.take().unwrap().finish_all(&mut finish).unwrap();
        assert_eq!(
            *events.borrow(),
            vec![
                SlotEvent::Alloc(s5),
                SlotEvent::Alloc(s6),
                SlotEvent::Free(s5),
                SlotEvent::Alloc(s6),
                SlotEvent::Alloc(s6),
                SlotEvent::Free(s6),
                SlotEvent::Free(s6),
                SlotEvent::Free(s6),
            ]
        );

        let mut busy_slots: Option<StreamSlots<u64>> = None;
        assert_eq!(
            StreamSlots::ensure(
                &mut busy_slots,
                Role::First,
                1,
                Some(5),
                [false; SNAPSHOT_SLOTS],
                &mut alloc,
                &mut finish,
            )
            .unwrap(),
            s5
        );
        let events_before_busy = events.borrow().len();
        let mut fail_busy = |_: u64| -> Result<(), GpuError> { Err(GpuError::Busy { ordinal: 0 }) };
        assert!(matches!(
            StreamSlots::ensure(
                &mut busy_slots,
                Role::Middle,
                2,
                Some(6),
                [false; SNAPSHOT_SLOTS],
                &mut alloc,
                &mut fail_busy,
            ),
            Err(GpuError::Busy { ordinal: 0 })
        ));
        assert_eq!(events.borrow().len(), events_before_busy);
        busy_slots.take().unwrap().finish_all(&mut finish).unwrap();

        let slot26 = slot_bytes(26);
        let mut small_cut = Shape::new(12, 2, Vec::new());
        small_cut.external_oracles(slot26 * SNAPSHOT_SLOTS as u64);
        assert!(fits(&small_cut).is_ok());

        let mut oversized_cut = Shape::new(12, 2, Vec::new());
        oversized_cut.external_oracles(DEVICE_BYTES);
        assert!(matches!(fits(&oversized_cut), Err(Refusal::Exceeds { .. })));
    }
}
