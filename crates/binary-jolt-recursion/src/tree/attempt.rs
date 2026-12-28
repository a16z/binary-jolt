use std::{
    panic::resume_unwind,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
        Arc, Condvar, Mutex,
    },
    thread::{self, Builder as ThreadBuilder, Scope, ScopedJoinHandle},
};

use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_verifier::{
    admission::{descriptor::MAX_DESCRIPTOR_BYTES, Admission, ContinuationPolicy},
    certified_advice::record_verifier_advice,
    join::union::{ChildKind, NodeChildren},
    snapshot::SnapshotCertificateBytes,
    verifier::check_packed_child_with_header,
};
use sha2::{Digest, Sha256};
use tracing::{dispatcher, Dispatch, Span};

use super::{
    node_input_send, over_budget,
    retry::{DagJob, NodeId, TreeDag},
    AdviceChild, ChunkRequest, Error, Instant, NodeInput, NodeProof, NodeProver, NodeRowsError,
    NodeScopes, Nodes, Output, PackError, PipelineResult, PlanError, ProofEvent, Range,
    RegistrationDescriptor,
};
use crate::{
    aggregator::{encode_checked, NodeRoute, MAX_GROUP_SIZE},
    continuation::{KeyRoute, Request},
    memory::NODE_ADVICE_BYTES,
    node::{LeafPreparation, NodeResult},
    node_rows::{estimate_node_rows_lower_bound, host_row_cap, ChildRowShape},
    recursion_union::{blob, Child, ADMISSION, FRAME},
};

/// Cap queued pre-packed base inputs (at most 16 * NODE_ADVICE_BYTES = 128 MiB worst case).
const MAX_PREPACK_AHEAD: usize = 16;
const BASE_TAG: u64 = 1;
const RECURSIVE_TAG: u64 = 2;
const ITEM_HEADER_BYTES: usize = 3 * size_of::<u64>();
const BLOB_ALIGNMENT: usize = 8;

/// Verified child metadata and prime certificates cached off the critical path.
pub(super) struct CachedChildAdvice {
    pub(super) descriptor: Option<Vec<u8>>,
    pub(super) verifier_advice: Vec<u8>,
    pub(super) native_key: [u8; 32],
    pub(super) plan_key: [u8; 32],
    pub(super) row_shape: ChildRowShape,
}

pub(super) enum ChildAdvice {
    Pending(Receiver<Option<Arc<CachedChildAdvice>>>),
    Resolved(Option<Arc<CachedChildAdvice>>),
}

impl ChildAdvice {
    pub(super) fn resolve(&mut self) -> Option<Arc<CachedChildAdvice>> {
        if let Self::Pending(rx) = self {
            let resolved = rx.recv().ok().flatten();
            *self = Self::Resolved(resolved);
        }
        match self {
            Self::Resolved(entry) => entry.as_ref().map(Arc::clone),
            Self::Pending(_) => None,
        }
    }
}

pub(super) fn compute_base_child_advice(
    request_bytes: &[u8],
    base_admission: &Admission,
) -> Result<CachedChildAdvice, u64> {
    if base_admission.policy().continuation == ContinuationPolicy::RequireCertified {
        return Err(ADMISSION);
    }
    let request = Request::parse_embedded(request_bytes, |_| Ok(()))?;
    let row = base_admission
        .continuation_advice_row(request.configuration)
        .ok_or(ADMISSION)?;
    let descriptor = row.encode();
    let proof_bytes = request.proof.len();
    let certificate_bytes = request
        .incoming
        .as_ref()
        .map_or(0, |port| port.certificate.len());
    let mut observed = None;
    let ((), verifier_advice) = record_verifier_advice(ChildKind::Base, FRAME, || {
        request.with_admission(KeyRoute::Framed(base_admission), |preprocessing, common| {
            check_packed_child_with_header(
                request.proof,
                &preprocessing,
                &request.statement,
                Some(common),
                true,
                |header, admitted_row| {
                    let native = native_key(
                        admitted_row,
                        header.log_T().get(),
                        header.log_K_ram(),
                        header.records(),
                    );
                    let plan = plan_key(native, header.records());
                    let shape = ChildRowShape::from_records(
                        header.log_T().get(),
                        header.records(),
                        proof_bytes,
                        certificate_bytes,
                    );
                    observed = Some((native, plan, shape));
                },
            )
            .map_err(|_| FRAME)
        })?
    })?;
    if let Some(port) = request.incoming.as_ref() {
        let _ = SnapshotCertificateBytes::from_bytes(port.request.snapshot.n(), port.certificate)
            .map_err(|_| FRAME)?;
    }
    let (native_key, plan_key, row_shape) = observed.ok_or(FRAME)?;
    Ok(CachedChildAdvice {
        descriptor: Some(descriptor),
        verifier_advice,
        native_key,
        plan_key,
        row_shape,
    })
}

fn compute_recursive_child_advice(
    frame_bytes: &[u8],
    node_admission: &Admission,
) -> Result<CachedChildAdvice, u64> {
    let child = Child::parse(frame_bytes)?;
    let mut observed = None;
    let ((), verifier_advice) = record_verifier_advice(ChildKind::Recursive, FRAME, || {
        child.with_node_using(
            node_admission,
            |preprocessing| preprocessing,
            |node| {
                let proof_bytes = node.proof.len();
                check_packed_child_with_header(
                    node.proof,
                    node.preprocessing,
                    node.statement,
                    None,
                    false,
                    |header, admitted_row| {
                        let native = native_key(
                            admitted_row,
                            header.log_T().get(),
                            header.log_K_ram(),
                            header.records(),
                        );
                        let plan = plan_key(native, header.records());
                        let shape = ChildRowShape::from_records(
                            header.log_T().get(),
                            header.records(),
                            proof_bytes,
                            0,
                        );
                        observed = Some((native, plan, shape));
                    },
                )
                .map_err(|_| FRAME)
            },
        )
    })?;
    let (native_key, plan_key, row_shape) = observed.ok_or(FRAME)?;
    Ok(CachedChildAdvice {
        descriptor: None,
        verifier_advice,
        native_key,
        plan_key,
        row_shape,
    })
}

enum AdviceSlot {
    Pending,
    Ready(Arc<CachedChildAdvice>),
    Unavailable,
}

/// Slot table of base-chunk advice filled asynchronously during the base stream.
pub(super) struct BaseAdviceCache {
    slots: Mutex<Vec<AdviceSlot>>,
    ready: Condvar,
    closed: AtomicBool,
}

impl BaseAdviceCache {
    fn new() -> Self {
        Self {
            slots: Mutex::new(Vec::new()),
            ready: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }

    fn reserve(&self, index: usize) {
        if let Ok(mut slots) = self.slots.lock() {
            if slots.len() <= index {
                slots.resize_with(index + 1, || AdviceSlot::Pending);
            }
        }
    }

    fn complete(&self, index: usize, entry: Option<Arc<CachedChildAdvice>>) {
        if let Ok(mut slots) = self.slots.lock() {
            if slots.len() <= index {
                slots.resize_with(index + 1, || AdviceSlot::Pending);
            }
            if let Some(slot) = slots.get_mut(index) {
                *slot = match entry {
                    Some(entry) => AdviceSlot::Ready(entry),
                    None => AdviceSlot::Unavailable,
                };
            }
            self.ready.notify_all();
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(_guard) = self.slots.lock() {
            self.ready.notify_all();
        }
    }

    pub(super) fn get_or_wait(&self, index: usize) -> Option<Arc<CachedChildAdvice>> {
        let mut slots = self.slots.lock().ok()?;
        loop {
            match slots.get(index) {
                Some(AdviceSlot::Ready(entry)) => return Some(Arc::clone(entry)),
                Some(AdviceSlot::Pending) if !self.closed.load(Ordering::Acquire) => {
                    slots = self.ready.wait(slots).ok()?;
                }
                _ => return None,
            }
        }
    }
}

/// Background worker pre-computing base chunk verifier advice while later chunks prove.
pub(super) struct BaseAdviceWorker {
    cache: Arc<BaseAdviceCache>,
    stop: Arc<AtomicBool>,
    tx: Option<SyncSender<(usize, Vec<u8>)>>,
}

impl BaseAdviceWorker {
    pub(super) fn spawn<'scope, 'env>(
        scope: &'scope Scope<'scope, 'env>,
        base_admission: &'env Admission,
    ) -> Self {
        let cache = Arc::new(BaseAdviceCache::new());
        let stop = Arc::new(AtomicBool::new(false));
        if rayon::current_thread_index().is_some() {
            cache.close();
            return Self {
                cache,
                stop,
                tx: None,
            };
        }
        let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(MAX_PREPACK_AHEAD);
        let worker_cache = Arc::clone(&cache);
        let worker_stop = Arc::clone(&stop);
        let dispatcher = dispatcher::get_default(Clone::clone);
        let spawned = ThreadBuilder::new()
            .name("jolt-chunk-pack".to_owned())
            .spawn_scoped(scope, move || {
                dispatcher::with_default(&dispatcher, || {
                    for (index, bytes) in rx {
                        if worker_stop.load(Ordering::Acquire) {
                            break;
                        }
                        let entry = compute_base_child_advice(&bytes, base_admission)
                            .ok()
                            .map(Arc::new);
                        worker_cache.complete(index, entry);
                    }
                    worker_cache.close();
                });
            });
        if spawned.is_err() {
            cache.close();
            return Self {
                cache,
                stop,
                tx: None,
            };
        }
        Self {
            cache,
            stop,
            tx: Some(tx),
        }
    }

    pub(super) fn submit(&self, index: usize, request_bytes: Vec<u8>) {
        let Some(tx) = &self.tx else {
            return;
        };
        self.cache.reserve(index);
        if tx.try_send((index, request_bytes)).is_err() {
            self.cache.complete(index, None);
        }
    }

    pub(super) fn cache(&self) -> Arc<BaseAdviceCache> {
        Arc::clone(&self.cache)
    }

    pub(super) fn finish_submitting(&mut self) {
        drop(self.tx.take());
    }

    pub(super) fn cancel(&mut self) {
        self.stop.store(true, Ordering::Release);
        drop(self.tx.take());
        self.cache.close();
    }
}

fn frame_cached_advice(
    kind: ChildKind,
    bodies: &[&[u8]],
    cached: &[&CachedChildAdvice],
    attempt: &mut NodeAttempt,
) -> Result<Vec<u8>, PackError> {
    let _ = NodeChildren::new(kind, bodies.len()).map_err(|_| FRAME)?;
    if bodies.len() != cached.len() {
        return Err(FRAME.into());
    }
    let tag = match kind {
        ChildKind::Base => BASE_TAG,
        ChildKind::Recursive => RECURSIVE_TAG,
    };
    let mut item_lens = [0_usize; MAX_GROUP_SIZE];
    let mut bytes = (bodies.len() + 1)
        .checked_mul(size_of::<u64>())
        .ok_or(FRAME)?;
    for (index, (&body, &entry)) in bodies.iter().zip(cached).enumerate() {
        let descriptor = if kind == ChildKind::Base && index == 0 {
            let descriptor = entry.descriptor.as_deref().ok_or(FRAME)?;
            if descriptor.len() > MAX_DESCRIPTOR_BYTES {
                return Err(FRAME.into());
            }
            Some(descriptor)
        } else {
            None
        };
        let descriptor_bytes =
            descriptor.map_or(0, |d| 8 + d.len().next_multiple_of(BLOB_ALIGNMENT));
        let body_padded = body
            .len()
            .checked_next_multiple_of(BLOB_ALIGNMENT)
            .ok_or(FRAME)?;
        let advice_padded = entry
            .verifier_advice
            .len()
            .checked_next_multiple_of(BLOB_ALIGNMENT)
            .ok_or(FRAME)?;
        let item_len = ITEM_HEADER_BYTES
            .checked_add(descriptor_bytes)
            .and_then(|n| n.checked_add(body_padded))
            .and_then(|n| n.checked_add(advice_padded))
            .ok_or(FRAME)?;
        item_lens[index] = item_len;
        bytes = bytes.checked_add(item_len).ok_or(FRAME)?;
        attempt.child_keys[index] = Some(entry.native_key);
        attempt.plan_keys[index] = Some(entry.plan_key);
    }
    if bytes > NODE_ADVICE_BYTES {
        return Err(PackError::AboveCap { bytes });
    }
    let mut frame = Vec::new();
    frame.try_reserve_exact(bytes).map_err(|_| FRAME)?;
    frame.extend_from_slice(&(bodies.len() as u64).to_le_bytes());
    for &item_len in &item_lens[..bodies.len()] {
        frame.extend_from_slice(&(item_len as u64).to_le_bytes());
    }
    for (index, (&body, &entry)) in bodies.iter().zip(cached).enumerate() {
        frame.extend_from_slice(&tag.to_le_bytes());
        if kind == ChildKind::Base && index == 0 {
            if let Some(descriptor) = entry.descriptor.as_deref() {
                blob(&mut frame, descriptor);
            }
        }
        blob(&mut frame, body);
        blob(&mut frame, &entry.verifier_advice);
    }
    Ok(frame)
}

pub(super) fn native_key(
    row: &RegistrationDescriptor,
    log_T: u8,
    log_ram: u8,
    records: &RecordEntries,
) -> [u8; 32] {
    let caps = row.fields().caps;
    let mut hash = Sha256::new();
    hash.update(row.digest().0);
    for cap in [
        caps.tiles,
        caps.expanded_coefficients,
        caps.pointer_read_entries,
    ] {
        hash.update(cap.to_le_bytes());
    }
    hash.update([log_T, log_ram]);
    for entry in records.iter().filter(|entry| !entry.ty().is_integer()) {
        hash.update([entry.ty().id()]);
        hash.update(entry.capacity().to_le_bytes());
    }
    hash.finalize().into()
}

// Live counts affect the rebind only and are absent from both cache keys.
fn plan_key(native: [u8; 32], records: &RecordEntries) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(native);
    for entry in records.iter().rev().filter(|entry| entry.ty().is_integer()) {
        hash.update([entry.ty().id()]);
        hash.update(entry.capacity().to_le_bytes());
    }
    hash.finalize().into()
}

/// Measurements for one attempt, including framing and any failed phase.
#[derive(Default)]
pub struct NodeAttempt {
    pub route: Option<&'static str>,
    pub interval: Range<usize>,
    pub group: Option<NodeChildren>,
    pub retry: bool,
    pub child_intervals: [[usize; 2]; MAX_GROUP_SIZE],
    pub child_keys: [Option<[u8; 32]>; MAX_GROUP_SIZE],
    pub plan_keys: [Option<[u8; 32]>; MAX_GROUP_SIZE],
    pub advice_bytes: Option<usize>,
    pub expanded_rows: Option<usize>,
    pub rows_lower_bound: bool,
    pub proof_bytes: Option<usize>,
    pub frame_bytes: Option<usize>,
    pub prove_seconds: Option<f64>,
    pub verify_seconds: Option<f64>,
    pub elapsed_seconds: f64,
    pub failed_phase: Option<&'static str>,
    pub error: Option<String>,
    pub overflow: bool,
}

impl NodeAttempt {
    pub fn record_failure(&mut self, phase: &'static str, error: &(dyn Error + 'static)) {
        self.failed_phase = Some(phase);
        self.error = Some(error.to_string());
        self.overflow = over_budget(error);
        if let Some(PackError::AboveCap { bytes }) = error.downcast_ref() {
            self.advice_bytes = Some(*bytes);
        }
        if let Some(NodeRowsError::AboveCap { rows, cap }) = error.downcast_ref() {
            if rows.checked_sub(1) == Some(*cap) {
                self.expanded_rows = Some(*rows);
                self.rows_lower_bound = true;
            }
        }
    }
}

struct PrepackedLeaf {
    attempt: NodeAttempt,
    result: NodeResult<NodeInput>,
}

struct PreparedJob<R> {
    id: NodeId,
    attempt: NodeAttempt,
    children: Vec<Output>,
    outcome: PreparedOutcome<R>,
}

enum PreparedOutcome<R> {
    Ready(R),
    NeedsFullPrepare(NodeInput),
    Failed {
        phase: &'static str,
        error: Box<dyn Error + Send + Sync>,
    },
}

struct EarlyPreparedLeaf<R> {
    attempt: NodeAttempt,
    outcome: PreparedOutcome<R>,
}

/// A first base leaf already preparing on a CPU worker before `recursion.nodes` begins.
pub(super) struct EarlyLeafHandle<'scope, R> {
    pub(super) interval: Range<usize>,
    cancel: Arc<AtomicBool>,
    handle: Option<ScopedJoinHandle<'scope, EarlyPreparedLeaf<R>>>,
}

impl<R> EarlyLeafHandle<'_, R> {
    pub(super) fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    fn join(mut self) -> EarlyPreparedLeaf<R> {
        let Some(handle) = self.handle.take() else {
            return EarlyPreparedLeaf {
                attempt: NodeAttempt::default(),
                outcome: PreparedOutcome::Failed {
                    phase: "cancelled",
                    error: "early leaf already joined".into(),
                },
            };
        };
        match handle.join() {
            Ok(prepared) => prepared,
            Err(payload) => resume_unwind(payload),
        }
    }
}

impl<R> Drop for EarlyLeafHandle<'_, R> {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// Spawns CPU packing and preparation for a fixed base leaf while the base stream
/// finishes teardown and composition. Emits no events and touches no GPU state.
#[expect(
    clippy::too_many_arguments,
    reason = "early worker borrows only scope-lifetime inputs without borrowing Run or Driver"
)]
pub(super) fn spawn_early_base_leaf<'scope, 'env, P: NodeProver>(
    scope: &'scope Scope<'scope, 'env>,
    interval: Range<usize>,
    leaf_requests: Vec<Vec<u8>>,
    context: Vec<u8>,
    image: &'env P::Image,
    scopes: &'env NodeScopes<'env>,
    base_advice: Arc<BaseAdviceCache>,
    parent_span: Span,
) -> Option<EarlyLeafHandle<'scope, P::Request>>
where
    P::Request: 'scope,
{
    if rayon::current_thread_index().is_some() {
        return None;
    }
    let prepare_fn = P::prepare_ahead(None)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let dispatcher = dispatcher::get_default(Clone::clone);
    let worker_interval = interval.clone();
    let handle = ThreadBuilder::new()
        .name("jolt-node-early".to_owned())
        .spawn_scoped(scope, move || {
            dispatcher::with_default(&dispatcher, || {
                let mut attempt = NodeAttempt {
                    interval: worker_interval.clone(),
                    ..NodeAttempt::default()
                };
                if worker_cancel.load(Ordering::Acquire) {
                    return EarlyPreparedLeaf {
                        attempt,
                        outcome: PreparedOutcome::Failed {
                            phase: "cancelled",
                            error: "early leaf cancelled".into(),
                        },
                    };
                }
                let packed = tracing::info_span!(
                    parent: &parent_span,
                    "recursion.node.pack",
                    start = worker_interval.start,
                    end = worker_interval.end,
                )
                .in_scope(|| {
                    pack_base_bodies(
                        &leaf_requests,
                        scopes,
                        Some(base_advice.as_ref()),
                        &context,
                        &mut attempt,
                    )
                });
                let input = match packed {
                    Ok(input) => input,
                    Err(error) => {
                        return EarlyPreparedLeaf {
                            attempt,
                            outcome: PreparedOutcome::Failed {
                                phase: "pack",
                                error,
                            },
                        };
                    }
                };
                drop(leaf_requests);
                if worker_cancel.load(Ordering::Acquire) {
                    return EarlyPreparedLeaf {
                        attempt,
                        outcome: PreparedOutcome::Failed {
                            phase: "cancelled",
                            error: "early leaf cancelled".into(),
                        },
                    };
                }
                let outcome = match prepare_with_span::<P>(image, &input, &parent_span, prepare_fn)
                {
                    Ok(request) => PreparedOutcome::Ready(request),
                    Err(error) if is_reduced_cap_overflow(error.as_ref()) => {
                        PreparedOutcome::NeedsFullPrepare(input)
                    }
                    Err(error) => PreparedOutcome::Failed {
                        phase: "prepare",
                        error,
                    },
                };
                EarlyPreparedLeaf { attempt, outcome }
            })
        })
        .ok()?;
    Some(EarlyLeafHandle {
        interval,
        cancel,
        handle: Some(handle),
    })
}

struct SharedInputs<'a, I> {
    chunks: &'a [ChunkRequest],
    scopes: &'a NodeScopes<'a>,
    context: &'a [u8],
    image: &'a I,
    base_advice: Option<&'a BaseAdviceCache>,
}

impl<I> Clone for SharedInputs<'_, I> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<I> Copy for SharedInputs<'_, I> {}

fn is_reduced_cap_overflow(error: &(dyn Error + 'static)) -> bool {
    matches!(
        error.downcast_ref::<NodeRowsError>(),
        Some(NodeRowsError::AboveCap { cap, .. }) if *cap < host_row_cap()
    )
}

fn join_prepare<R>(handle: ScopedJoinHandle<'_, PreparedJob<R>>) -> PreparedJob<R> {
    match handle.join() {
        Ok(prepared) => prepared,
        Err(payload) => resume_unwind(payload),
    }
}

enum PendingAhead<'inner, 'early, R> {
    Early {
        id: NodeId,
        can_split: bool,
        handle: EarlyLeafHandle<'early, R>,
    },
    Scheduled(ScopedJoinHandle<'inner, PreparedJob<R>>),
}

fn join_ahead<R>(pending: PendingAhead<'_, '_, R>) -> PreparedJob<R> {
    match pending {
        PendingAhead::Early { id, handle, .. } => {
            let early = handle.join();
            PreparedJob {
                id,
                attempt: early.attempt,
                children: Vec::new(),
                outcome: early.outcome,
            }
        }
        PendingAhead::Scheduled(handle) => join_prepare(handle),
    }
}

fn restore_ahead<R>(dag: &mut TreeDag, pending: PendingAhead<'_, '_, R>) {
    let prepared = join_ahead(pending);
    drop(prepared.outcome);
    dag.restore_job(prepared.id, prepared.children);
}

fn emit_attempt<F: FnMut(ProofEvent<'_>) -> PipelineResult<()>>(
    observe: &mut F,
    attempt: &NodeAttempt,
) -> PipelineResult<()> {
    // Errors from an observer are never a reason to regroup the tree.
    observe(ProofEvent::NodeAttempt(attempt))
        .map_err(|error| format!("node observer: {error}").into())
}

fn emit_node<F: FnMut(ProofEvent<'_>) -> PipelineResult<()>>(
    observe: &mut F,
    node: &NodeProof,
) -> PipelineResult<()> {
    observe(ProofEvent::Node {
        interval: (node.interval.start, node.interval.end),
        frame: &node.frame,
        expanded_rows: node.expanded_rows,
    })
    .map_err(|error| format!("node observer: {error}").into())
}

fn encode_or_frame(
    kind: ChildKind,
    bodies: &[&[u8]],
    cached: Option<&[Arc<CachedChildAdvice>]>,
    scopes: &NodeScopes<'_>,
    context: &[u8],
    attempt: &mut NodeAttempt,
) -> NodeResult<NodeInput> {
    let advice = if let Some(entries) = cached {
        let refs: Vec<&CachedChildAdvice> = entries.iter().map(Arc::as_ref).collect();
        frame_cached_advice(kind, bodies, &refs, attempt)?
    } else {
        let mut children = [const { AdviceChild::Base(&[] as &[u8]) }; MAX_GROUP_SIZE];
        for (slot, &body) in children.iter_mut().zip(bodies) {
            *slot = match kind {
                ChildKind::Base => AdviceChild::Base(body),
                ChildKind::Recursive => AdviceChild::Recursive(body),
            };
        }
        let mut slots = attempt.child_keys.iter_mut().zip(&mut attempt.plan_keys);
        encode_checked(
            &children[..bodies.len()],
            kind == ChildKind::Base,
            NodeRoute::Admitted(scopes),
            |header, row| {
                if let Some((native, plan)) = slots.next() {
                    let key = native_key(
                        row,
                        header.log_T().get(),
                        header.log_K_ram(),
                        header.records(),
                    );
                    *native = Some(key);
                    *plan = Some(plan_key(key, header.records()));
                }
            },
        )?
    };
    attempt.advice_bytes = Some(advice.len());
    node_input_send(context, attempt.interval.clone(), advice)
}

fn pack_base_bodies(
    requests: &[Vec<u8>],
    scopes: &NodeScopes<'_>,
    base_advice: Option<&BaseAdviceCache>,
    context: &[u8],
    attempt: &mut NodeAttempt,
) -> NodeResult<NodeInput> {
    let interval = attempt.interval.clone();
    let len = interval.len();
    attempt.group = Some(NodeChildren::new(ChildKind::Base, len)?);
    if requests.len() != len {
        return Err(PlanError::Order.into());
    }
    let mut bodies = [&[] as &[u8]; MAX_GROUP_SIZE];
    for (i, bytes) in requests.iter().enumerate() {
        bodies[i] = bytes.as_slice();
        let start = interval.start + i;
        attempt.child_intervals[i] = [start, start + 1];
    }
    let cached = base_advice.and_then(|cache| {
        interval
            .clone()
            .map(|index| cache.get_or_wait(index))
            .collect::<Option<Vec<_>>>()
    });
    encode_or_frame(
        ChildKind::Base,
        &bodies[..len],
        cached.as_deref(),
        scopes,
        context,
        attempt,
    )
}

fn pack_input(
    chunks: &[ChunkRequest],
    scopes: &NodeScopes<'_>,
    base_advice: Option<&BaseAdviceCache>,
    context: &[u8],
    attempt: &mut NodeAttempt,
    nodes: &mut [Output],
) -> NodeResult<NodeInput> {
    let interval = attempt.interval.clone();
    let (kind, len) = if nodes.is_empty() {
        (ChildKind::Base, interval.len())
    } else {
        (ChildKind::Recursive, nodes.len())
    };
    attempt.group = Some(NodeChildren::new(kind, len)?);
    let mut bodies = [&[] as &[u8]; MAX_GROUP_SIZE];
    let cached: Option<Vec<Arc<CachedChildAdvice>>> = if nodes.is_empty() {
        let requests = chunks.get(interval.clone()).ok_or(PlanError::Order)?;
        for (i, chunk) in requests.iter().enumerate() {
            bodies[i] = chunk.request.as_slice();
            let start = interval.start + i;
            attempt.child_intervals[i] = [start, start + 1];
        }
        base_advice.and_then(|cache| {
            interval
                .clone()
                .map(|index| cache.get_or_wait(index))
                .collect::<Option<Vec<_>>>()
        })
    } else {
        let mut entries = Vec::with_capacity(len);
        let mut all_cached = true;
        for (i, child) in nodes.iter_mut().enumerate() {
            if all_cached {
                if let Some(entry) = child.resolve_advice() {
                    entries.push(entry);
                } else {
                    all_cached = false;
                }
            }
            let proof = &child.proof;
            bodies[i] = proof.frame.as_slice();
            attempt.child_intervals[i] = [proof.interval.start, proof.interval.end];
        }
        all_cached.then_some(entries)
    };
    encode_or_frame(
        kind,
        &bodies[..len],
        cached.as_deref(),
        scopes,
        context,
        attempt,
    )
}

fn prepare_with_span<P: NodeProver>(
    image: &P::Image,
    input: &NodeInput,
    parent: &Span,
    prepare: LeafPreparation<P::Image, P::Request>,
) -> NodeResult<P::Request> {
    tracing::info_span!(
        parent: parent,
        "recursion.node.prepare",
        start = input.interval.start,
        end = input.interval.end,
    )
    .in_scope(|| prepare(image, &input.public, &input.advice))
}

fn take_prepacked(
    prepacked: &mut [Option<Receiver<PrepackedLeaf>>],
    id: NodeId,
) -> Option<Receiver<PrepackedLeaf>> {
    prepacked.get_mut(id).and_then(Option::take)
}

fn spawn_base_prepack<'scope, 'env, I: Sync + 'env>(
    scope: &'scope Scope<'scope, 'env>,
    dag: &TreeDag,
    exclude_first: Option<NodeId>,
    shared: SharedInputs<'env, I>,
    tree: &Span,
    dispatcher: &Dispatch,
    stop: &'env AtomicBool,
) -> Vec<Option<Receiver<PrepackedLeaf>>> {
    let mut receivers = Vec::new();
    let mut work: Vec<(Range<usize>, SyncSender<PrepackedLeaf>)> = Vec::new();
    for (id, interval) in dag
        .planned_base_leaves()
        .into_iter()
        .filter(|&(id, _)| Some(id) != exclude_first)
        .take(MAX_PREPACK_AHEAD)
    {
        let (tx, rx) = mpsc::sync_channel(1);
        if receivers.len() <= id {
            receivers.resize_with(id + 1, || None);
        }
        if let Some(slot) = receivers.get_mut(id) {
            *slot = Some(rx);
        }
        work.push((interval, tx));
    }
    if work.is_empty() {
        return Vec::new();
    }
    let tree = tree.clone();
    let dispatcher = dispatcher.clone();
    if ThreadBuilder::new()
        .name("jolt-node-pack".to_owned())
        .spawn_scoped(scope, move || {
            dispatcher::with_default(&dispatcher, || {
                for (interval, tx) in work {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let mut attempt = NodeAttempt {
                        interval: interval.clone(),
                        ..NodeAttempt::default()
                    };
                    let result = tracing::info_span!(
                        parent: &tree,
                        "recursion.node.pack",
                        start = interval.start,
                        end = interval.end,
                    )
                    .in_scope(|| {
                        pack_input(
                            shared.chunks,
                            shared.scopes,
                            shared.base_advice,
                            shared.context,
                            &mut attempt,
                            &mut [],
                        )
                    });
                    let _ = tx.send(PrepackedLeaf { attempt, result });
                }
            });
        })
        .is_err()
    {
        return Vec::new();
    }
    receivers
}

type RecAdviceJob = (Vec<u8>, SyncSender<Option<Arc<CachedChildAdvice>>>);

fn spawn_recursive_advice_worker<'scope, 'env>(
    scope: &'scope Scope<'scope, 'env>,
    node_admission: &'env Admission,
    dispatcher: &Dispatch,
    stop: &'env AtomicBool,
) -> Option<SyncSender<RecAdviceJob>> {
    let (tx, rx) = mpsc::sync_channel::<RecAdviceJob>(MAX_PREPACK_AHEAD);
    let dispatcher = dispatcher.clone();
    let _ = ThreadBuilder::new()
        .name("jolt-rec-pack".to_owned())
        .spawn_scoped(scope, move || {
            dispatcher::with_default(&dispatcher, || {
                for (frame, reply) in rx {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let entry = compute_recursive_child_advice(&frame, node_admission)
                        .ok()
                        .map(Arc::new);
                    let _ = reply.send(entry);
                }
            });
        })
        .ok()?;
    Some(tx)
}

fn take_ready_job(dag: &mut TreeDag) -> PipelineResult<Option<(NodeId, DagJob)>> {
    loop {
        let Some(id) = dag.pick_next_ready() else {
            return Ok(None);
        };
        let mut job = dag.take_job(id)?;
        if job.children.len() > 2 {
            let shapes: Option<Vec<ChildRowShape>> = job
                .children
                .iter_mut()
                .map(|child| child.resolve_advice().map(|entry| entry.row_shape))
                .collect();
            if shapes
                .as_deref()
                .is_some_and(|s| estimate_node_rows_lower_bound(s) > host_row_cap())
            {
                dag.split_wide_join(id, job.children, false)?;
                continue;
            }
        }
        return Ok(Some((id, job)));
    }
}

fn prepare_job<P: NodeProver>(
    id: NodeId,
    mut job: DagJob,
    shared: SharedInputs<'_, P::Image>,
    parent: &Span,
    prepare_fn: LeafPreparation<P::Image, P::Request>,
    reduced_cap_fallback: bool,
    prepacked: Option<Receiver<PrepackedLeaf>>,
) -> PreparedJob<P::Request> {
    let (attempt, packed) = if let Some(leaf) = prepacked.and_then(|rx| rx.recv().ok()) {
        (leaf.attempt, leaf.result)
    } else {
        let mut attempt = NodeAttempt {
            interval: job.interval.clone(),
            retry: job.retry,
            ..NodeAttempt::default()
        };
        let packed = tracing::info_span!(
            parent: parent,
            "recursion.node.pack",
            start = job.interval.start,
            end = job.interval.end,
        )
        .in_scope(|| {
            pack_input(
                shared.chunks,
                shared.scopes,
                shared.base_advice,
                shared.context,
                &mut attempt,
                &mut job.children,
            )
        });
        (attempt, packed)
    };
    let input = match packed {
        Ok(input) => input,
        Err(error) => {
            return PreparedJob {
                id,
                attempt,
                children: job.children,
                outcome: PreparedOutcome::Failed {
                    phase: "pack",
                    error,
                },
            };
        }
    };
    let outcome = match prepare_with_span::<P>(shared.image, &input, parent, prepare_fn) {
        Ok(request) => PreparedOutcome::Ready(request),
        Err(error) if reduced_cap_fallback && is_reduced_cap_overflow(error.as_ref()) => {
            PreparedOutcome::NeedsFullPrepare(input)
        }
        Err(error) => PreparedOutcome::Failed {
            phase: "prepare",
            error,
        },
    };
    PreparedJob {
        id,
        attempt,
        children: job.children,
        outcome,
    }
}

fn spawn_next_ahead<'scope, 'env, P: NodeProver>(
    scope: &'scope Scope<'scope, 'env>,
    dag: &mut TreeDag,
    prepacked: &mut [Option<Receiver<PrepackedLeaf>>],
    shared: SharedInputs<'env, P::Image>,
    tree: &Span,
    dispatcher: &Dispatch,
    active: Option<&P::Request>,
) -> PipelineResult<Option<ScopedJoinHandle<'scope, PreparedJob<P::Request>>>>
where
    P::Request: 'scope,
{
    let Some(prepare_fn) = P::prepare_ahead(active) else {
        return Ok(None);
    };
    let Some((next_id, next_job)) = take_ready_job(dag)? else {
        return Ok(None);
    };
    let next_prepacked = take_prepacked(prepacked, next_id);
    let tree = tree.clone();
    let dispatcher = dispatcher.clone();
    let handle = ThreadBuilder::new()
        .name("jolt-node-prepare".to_owned())
        .spawn_scoped(scope, move || {
            dispatcher::with_default(&dispatcher, || {
                prepare_job::<P>(
                    next_id,
                    next_job,
                    shared,
                    &tree,
                    prepare_fn,
                    true,
                    next_prepacked,
                )
            })
        })?;
    Ok(Some(handle))
}

impl<P: NodeProver, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>> Nodes<'_, '_, P, F> {
    #[cfg(test)]
    pub(super) fn join(&mut self, children: Vec<Output>, retry: bool) -> PipelineResult<Output> {
        self.run_dag(TreeDag::from_join(children, retry)?)
    }

    #[cfg(test)]
    pub(super) fn run_dag(&mut self, dag: TreeDag) -> PipelineResult<Output> {
        self.run_dag_with_early(dag, None)
    }

    pub(super) fn run_dag_with_early(
        &mut self,
        mut dag: TreeDag,
        mut early: Option<EarlyLeafHandle<'_, P::Request>>,
    ) -> PipelineResult<Output> {
        let shared = SharedInputs {
            chunks: self.driver.chunks.as_slice(),
            scopes: &self.driver.scopes,
            context: self.context,
            image: self.image,
            base_advice: self.base_advice,
        };
        let node_admission = self.node_admission;
        let prover = &mut self.driver.prover;
        let observe = &mut self.driver.observe;

        let allow_background = rayon::current_thread_index().is_none();
        let tree = Span::current();
        let dispatcher = dispatcher::get_default(Clone::clone);
        let stop_prepack = AtomicBool::new(false);

        thread::scope(|scope| {
            let mut ahead: Option<PendingAhead<'_, '_, P::Request>> = None;
            if let Some(handle) = early.take() {
                if let Some(id) = dag.find_ready_base_leaf(&handle.interval) {
                    let job = dag.take_job(id)?;
                    ahead = Some(PendingAhead::Early {
                        id,
                        can_split: job.can_split,
                        handle,
                    });
                } else {
                    handle.cancel();
                    let _ = handle.join();
                }
            }
            let exclude_first = ahead.is_none().then(|| dag.pick_next_ready()).flatten();
            let mut prepacked = if allow_background {
                spawn_base_prepack(
                    scope,
                    &dag,
                    exclude_first,
                    shared,
                    &tree,
                    &dispatcher,
                    &stop_prepack,
                )
            } else {
                Vec::new()
            };
            let rec_pack = if allow_background {
                node_admission.and_then(|admission| {
                    spawn_recursive_advice_worker(scope, admission, &dispatcher, &stop_prepack)
                })
            } else {
                None
            };

            let result = (|| -> PipelineResult<Output> {
                while !dag.is_complete() {
                    let started = Instant::now();
                    let (node_span, prepared) = if let Some(pending) = ahead.take() {
                        if let PendingAhead::Early {
                            can_split: false, ..
                        } = &pending
                        {
                            if allow_background {
                                ahead = spawn_next_ahead::<P>(
                                    scope,
                                    &mut dag,
                                    &mut prepacked,
                                    shared,
                                    &tree,
                                    &dispatcher,
                                    None,
                                )?
                                .map(PendingAhead::Scheduled);
                            }
                        }
                        let prepared = join_ahead(pending);
                        let node_span = tracing::info_span!(
                            "recursion.node",
                            start = prepared.attempt.interval.start,
                            end = prepared.attempt.interval.end,
                            retry = prepared.attempt.retry,
                        );
                        (node_span, prepared)
                    } else {
                        let (id, job) = take_ready_job(&mut dag)?.ok_or(PlanError::Order)?;
                        if allow_background && !job.can_split {
                            ahead = spawn_next_ahead::<P>(
                                scope,
                                &mut dag,
                                &mut prepacked,
                                shared,
                                &tree,
                                &dispatcher,
                                None,
                            )?
                            .map(PendingAhead::Scheduled);
                        }
                        let node_span = tracing::info_span!(
                            "recursion.node",
                            start = job.interval.start,
                            end = job.interval.end,
                            retry = job.retry,
                        );
                        let leaf_prepacked = take_prepacked(&mut prepacked, id);
                        let prepared = node_span.in_scope(|| {
                            prepare_job::<P>(
                                id,
                                job,
                                shared,
                                &node_span,
                                P::prepare,
                                false,
                                leaf_prepacked,
                            )
                        });
                        (node_span, prepared)
                    };

                    let _entered = node_span.enter();
                    let PreparedJob {
                        id,
                        mut attempt,
                        children,
                        outcome,
                    } = prepared;

                    let prepared_request = match outcome {
                        PreparedOutcome::Ready(request) => Ok(request),
                        PreparedOutcome::NeedsFullPrepare(input) => {
                            prepare_with_span::<P>(shared.image, &input, &node_span, P::prepare)
                                .map_err(|error| ("prepare", error))
                        }
                        PreparedOutcome::Failed { phase, error } => Err((phase, error)),
                    };
                    let request = match prepared_request {
                        Ok(request) => request,
                        Err((phase, error)) => {
                            attempt.elapsed_seconds = started.elapsed().as_secs_f64();
                            attempt.record_failure(phase, error.as_ref());
                            emit_attempt(observe, &attempt)?;
                            if let Some(pending) = ahead.take() {
                                restore_ahead(&mut dag, pending);
                            }
                            dag.fail_and_retry(id, children, error as Box<dyn Error>)?;
                            continue;
                        }
                    };

                    attempt.expanded_rows = P::expanded_rows(&request);

                    if allow_background && ahead.is_none() {
                        ahead = spawn_next_ahead::<P>(
                            scope,
                            &mut dag,
                            &mut prepacked,
                            shared,
                            &tree,
                            &dispatcher,
                            Some(&request),
                        )?
                        .map(PendingAhead::Scheduled);
                    }

                    let mut phase = "prove";
                    let prove_result: PipelineResult<NodeProof> = (|| {
                        attempt.route = Some(prover.route());
                        let prove_start = Instant::now();
                        let proof = prover
                            .dispatch(shared.image, request)
                            .map_err(|error| -> Box<dyn Error> { error })?;
                        attempt.prove_seconds = Some(prove_start.elapsed().as_secs_f64());
                        attempt.proof_bytes = P::proof_bytes(&proof);
                        phase = "verify";
                        let verify_start = Instant::now();
                        let verified = tracing::info_span!("recursion.node.verify")
                            .in_scope(|| P::verify(shared.image, proof));
                        attempt.verify_seconds = Some(verify_start.elapsed().as_secs_f64());
                        let node = verified.map_err(|error| -> Box<dyn Error> { error })?;
                        attempt.frame_bytes = Some(node.frame.len());
                        attempt.expanded_rows = Some(node.expanded_rows);
                        node.check_interval(&attempt.interval)?;
                        Ok(node)
                    })();

                    attempt.elapsed_seconds = started.elapsed().as_secs_f64();
                    if let Err(error) = &prove_result {
                        attempt.record_failure(phase, error.as_ref());
                    }
                    emit_attempt(observe, &attempt)?;
                    match prove_result {
                        Ok(node) => {
                            emit_node(observe, &node)?;
                            let child_advice = if !dag.is_root_candidate(id) {
                                rec_pack.as_ref().and_then(|tx| {
                                    let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                                    tx.send((node.frame.clone(), reply_tx))
                                        .ok()
                                        .map(|()| ChildAdvice::Pending(reply_rx))
                                })
                            } else {
                                None
                            };
                            dag.complete(id, node, children, child_advice)?;
                        }
                        Err(error) => {
                            if let Some(pending) = ahead.take() {
                                restore_ahead(&mut dag, pending);
                            }
                            dag.fail_and_retry(id, children, error as Box<dyn Error>)?;
                        }
                    }
                }
                dag.root()
            })();

            stop_prepack.store(true, Ordering::Relaxed);
            drop(rec_pack);
            drop(prepacked);
            if let Some(pending) = ahead.take() {
                let _ = join_ahead(pending);
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{atomic::AtomicUsize, Arc, Barrier, Mutex};

    use binary_jolt_arith_test_support::asm;
    use binary_jolt_verifier::{
        admission::{
            descriptor::rows::{self, RV64IM_ALL_XBIGINT},
            Admission, DescriptorPolicy,
        },
        continuation::Role,
        join::group::{InteriorPort, NodeKind, Port, PredecessorPort},
        proof::stream::list::List,
    };
    use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    use super::{
        super::{
            plan::{ChunkBudget, GroupBudget, Plan},
            retry::ValidChildFrame,
            Driver,
        },
        *,
    };
    use crate::{
        aggregator::node_children,
        block_stream::{ProgramRequest, RamPlan, StreamEvent, StreamPurpose, CHUNK_CAP},
        envelope::Reader,
        guest::GuestImage,
        memory::NODE_ADVICE_BYTES,
        node::NodeImage,
        recursion_union::{padded_blob, Child},
    };

    // keep: (b) a worker panic must reach the caller with its original payload.
    #[test]
    #[should_panic(expected = "speculative packing failed")]
    #[expect(clippy::panic, reason = "simulate a panic in the preparation worker")]
    fn prefetch_propagates_worker_panic() {
        thread::scope(|scope| {
            let worker = scope.spawn(|| panic!("speculative packing failed"));
            let _ = join_prepare::<()>(worker);
        });
    }

    type DispatchRecord = (Range<usize>, ChildKind, Vec<Range<usize>>);

    struct LiveRequest {
        record: DispatchRecord,
        live: Arc<AtomicUsize>,
    }

    impl Drop for LiveRequest {
        fn drop(&mut self) {
            let _ = self.live.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct PackedImage {
        chunk_requests: Vec<Vec<u8>>,
        left_ports: Vec<Port>,
        frames: ValidChildFrame,
        live: Arc<AtomicUsize>,
        max_live: AtomicUsize,
        rendezvous: Barrier,
        dispatched: Mutex<Vec<DispatchRecord>>,
        reduced_cap_once: AtomicBool,
        full_prepare_calls: AtomicUsize,
    }

    impl PackedImage {
        fn make_request(&self, record: DispatchRecord) -> LiveRequest {
            let now = self.live.fetch_add(1, Ordering::AcqRel) + 1;
            let _ = self.max_live.fetch_max(now, Ordering::AcqRel);
            LiveRequest {
                record,
                live: Arc::clone(&self.live),
            }
        }

        fn decode_advice(&self, advice: &[u8]) -> NodeResult<DispatchRecord> {
            let header = node_children(advice).map_err(|code| format!("bad advice ({code})"))?;
            let kind = header.kind();
            let mut items = List::read(advice, 0, MAX_GROUP_SIZE, NODE_ADVICE_BYTES)
                .map_err(|_| "invalid packed advice list")?;
            let mut children = Vec::with_capacity(header.get());
            for index in 0..header.get() {
                let (_, item) = items.item().map_err(|_| "truncated packed child")?;
                let mut reader = Reader::new(item);
                let tag = reader.word().map_err(|_| "missing child tag")?;
                let expected_tag = if kind == ChildKind::Base { 1 } else { 2 };
                if tag != expected_tag {
                    return Err("child tag disagrees with advice kind".into());
                }
                if kind == ChildKind::Base && index == 0 {
                    let _ = padded_blob(&mut reader).map_err(|_| "missing base descriptor")?;
                }
                let body = padded_blob(&mut reader).map_err(|_| "missing child body")?;
                let _ = padded_blob(&mut reader).map_err(|_| "missing verifier advice")?;
                if !reader.empty() {
                    return Err("trailing child bytes".into());
                }
                let range = match kind {
                    ChildKind::Base => {
                        let chunk = self
                            .chunk_requests
                            .iter()
                            .position(|request| request.as_slice() == body)
                            .ok_or("packed base body does not match any chunk request")?;
                        chunk..chunk + 1
                    }
                    ChildKind::Recursive => {
                        let receipt = Child::public_receipt(body)
                            .map_err(|_| "invalid recursive child frame")?;
                        receipt.start as usize..receipt.end as usize
                    }
                };
                children.push(range);
            }
            items.finish().map_err(|_| "trailing packed advice bytes")?;
            if children.windows(2).any(|pair| pair[0].end != pair[1].start) {
                return Err("non-contiguous packed children".into());
            }
            let start = children.first().ok_or("missing first child")?.start;
            let end = children.last().ok_or("missing last child")?.end;
            Ok((start..end, kind, children))
        }
    }

    struct PackedDagProver;

    impl NodeProver for PackedDagProver {
        type Image = PackedImage;
        type Request = LiveRequest;
        type Proof = Range<usize>;

        fn load(
            &mut self,
            _image: GuestImage,
            _kind: NodeKind,
            _descriptor: RegistrationDescriptor,
            _key: Option<&[u8]>,
        ) -> PipelineResult<NodeImage<Self::Image>> {
            Err("unused in pipeline test".into())
        }

        fn prepare(
            image: &Self::Image,
            _public: &[u8],
            advice: &[u8],
        ) -> NodeResult<Self::Request> {
            let record = image.decode_advice(advice)?;
            // Simulate block 26437503: initial base [0, 3] overflows before dispatch.
            if record.0 == (0..3) && record.1 == ChildKind::Base {
                return Err(NodeRowsError::AboveCap {
                    rows: host_row_cap() + 1,
                    cap: host_row_cap(),
                }
                .into());
            }
            let _ = image.full_prepare_calls.fetch_add(1, Ordering::AcqRel);
            Ok(image.make_request(record))
        }

        fn prepare_ahead(
            _active: Option<&Self::Request>,
        ) -> Option<LeafPreparation<Self::Image, Self::Request>> {
            Some(|image, _public, advice| {
                let record = image.decode_advice(advice)?;
                if record.0 == (3..4) {
                    let _ = image.rendezvous.wait();
                }
                if record.0 == (1..3) && image.reduced_cap_once.swap(false, Ordering::AcqRel) {
                    return Err(NodeRowsError::AboveCap {
                        rows: 101,
                        cap: 100,
                    }
                    .into());
                }
                Ok(image.make_request(record))
            })
        }

        fn dispatch(
            &mut self,
            image: &Self::Image,
            request: Self::Request,
        ) -> NodeResult<Self::Proof> {
            if request.record.0 == (1..3) {
                let _ = image.rendezvous.wait();
            }
            let interval = request.record.0.clone();
            image
                .dispatched
                .lock()
                .map_err(|_| "poisoned dispatch log")?
                .push(request.record.clone());
            Ok(interval)
        }

        fn verify(image: &Self::Image, interval: Self::Proof) -> NodeResult<NodeProof> {
            let left = image
                .left_ports
                .get(interval.start)
                .ok_or("missing left port")?
                .clone();
            let frame = image.frames.frame(interval.clone(), left)?;
            Ok(NodeProof {
                interval,
                frame,
                context: Vec::new(),
                expanded_rows: 1,
            })
        }
    }

    fn four_base_chunks(
        base_row: &RegistrationDescriptor,
        admission: &Admission,
    ) -> PipelineResult<Vec<ChunkRequest>> {
        const LOG_T: u8 = 6;
        let mut words = vec![asm::addi(0, 0, 0); (3 << LOG_T) + 2];
        words.push(asm::jolt_success());
        let request = ProgramRequest {
            program: build_elf64(&words, &[], StrtabOrder::GnuLd),
            public_input: Vec::new(),
            advice: b"advised",
            chunk_cap: CHUNK_CAP,
            expected_output: Vec::new(),
            memory: MemoryConfig {
                max_input_size: 0,
                max_output_size: 32,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 256,
                stack_size: 256,
                heap_size: 0x20000,
                program_size: Some(0),
            },
            configuration: base_row.fields().configuration,
            log_T: LOG_T,
            ram: RamPlan::Automatic,
            replay_cuts: None,
            native_scout: None,
        };
        let mut chunks = Vec::new();
        request.run_admitted(admission, StreamPurpose::Recursive, |event| {
            if let StreamEvent::Chunk(publication) = event {
                if publication.last {
                    let count = u32::try_from(publication.chunks.len())?;
                    for index in 0..publication.chunks.len() {
                        chunks.push(publication.encode_in_scope(index, count, base_row)?);
                    }
                }
            }
            Ok(())
        })?;
        assert_eq!(chunks.len(), 4);
        Ok(chunks)
    }

    fn base_left_ports(chunks: &[ChunkRequest]) -> PipelineResult<Vec<Port>> {
        chunks
            .iter()
            .enumerate()
            .map(|(index, chunk)| {
                if index == 0 {
                    return Ok(Port::Genesis {
                        entry_pc: RAM_START_ADDRESS,
                    });
                }
                let parsed = chunk
                    .parse()
                    .map_err(|code| format!("chunk {index} parse failed ({code})"))?;
                let incoming = parsed.incoming.ok_or("missing incoming seam port")?;
                let prev = u32::try_from(index - 1)?;
                Ok(Port::Interior(Box::new(InteriorPort {
                    pc: incoming.exit_pc,
                    registers: incoming.registers,
                    predecessor: PredecessorPort {
                        index: prev,
                        role: if prev == 0 { Role::First } else { Role::Middle },
                        log_ram: incoming.log_ram,
                        request: incoming.request,
                        seal: incoming.seal,
                    },
                })))
            })
            .collect()
    }

    // keep: (a) pipelined DAG packs real children, overlaps prepare with dispatch, bounds live
    // prepared requests, and falls back to full prepare on reduced-cap overflow without splitting
    #[test]
    fn pipelined_dag_overlaps_bounds_memory_and_falls_back_on_reduced_cap() -> PipelineResult<()> {
        let base_row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT)?;
        let base_admission = Admission::admit(
            DescriptorPolicy::with_continuations(CHUNK_CAP),
            &base_row.encode(),
        )?;
        let node_row = rows::node()?;
        let node_admission = Admission::admit(DescriptorPolicy::release(), &node_row.encode())?;
        let scopes = NodeScopes::new(&base_admission, &node_row)
            .map_err(|code| format!("NodeScopes::new failed ({code})"))?;
        let chunks = four_base_chunks(&base_row, &base_admission)?;
        let left_ports = base_left_ports(&chunks)?;
        let chunk_requests = chunks.iter().map(|chunk| chunk.request.clone()).collect();
        let frames = ValidChildFrame::new(&node_row, &node_admission)?;

        let plan = Plan::grouped(
            &[ChunkBudget {
                advice_bytes: 1_000,
                estimated_rows: 10,
            }; 4],
            GroupBudget {
                advice_cap: 100_000,
                row_cap: 30,
                fixed_advice: 0,
                per_child_advice: 0,
                fixed_rows: 0,
            },
        )?;
        assert_eq!(plan.leaf_count(), 2);

        let image = PackedImage {
            chunk_requests,
            left_ports,
            frames,
            live: Arc::new(AtomicUsize::new(0)),
            max_live: AtomicUsize::new(0),
            rendezvous: Barrier::new(2),
            dispatched: Mutex::new(Vec::new()),
            reduced_cap_once: AtomicBool::new(true),
            full_prepare_calls: AtomicUsize::new(0),
        };
        let mut driver = Driver {
            prover: PackedDagProver,
            observe: |_: ProofEvent<'_>| Ok(()),
            chunks,
            scopes,
        };
        let mut nodes = Nodes {
            driver: &mut driver,
            image: &image,
            context: b"ctx",
            base_advice: None,
            node_admission: Some(&node_admission),
        };
        let root = nodes.run_dag(TreeDag::from_plan(plan))?;
        assert_eq!(root.proof.interval, 0..4);
        let receipt = Child::public_receipt(&root.proof.frame)
            .map_err(|code| format!("root receipt failed ({code})"))?;
        assert_eq!((receipt.start, receipt.end), (0, 4));
        assert_eq!(image.live.load(Ordering::Acquire), 0);
        assert!(image.max_live.load(Ordering::Acquire) <= 2);
        // [0, 1], [1, 3] (reduced-cap fallback), [0, 4] used full prepare; [3, 4] and [0, 3]
        // ran via prepare_ahead without splitting [1, 3].
        assert_eq!(image.full_prepare_calls.load(Ordering::Acquire), 3);
        let dispatched = image
            .dispatched
            .lock()
            .map_err(|_| "poisoned dispatch log")?;
        assert_eq!(
            *dispatched,
            [
                (0..1, ChildKind::Base, std::iter::once(0..1).collect()),
                (1..3, ChildKind::Base, vec![1..2, 2..3]),
                (3..4, ChildKind::Base, std::iter::once(3..4).collect()),
                (0..3, ChildKind::Recursive, vec![0..1, 1..3]),
                (0..4, ChildKind::Recursive, vec![0..3, 3..4]),
            ]
        );
        Ok(())
    }

    // keep: (d) cached advice framing matches encode_checked byte-for-byte for base and recursive children
    #[test]
    fn cached_advice_framing_matches_encode_checked_byte_for_byte() -> PipelineResult<()> {
        let base_row = rows::scoped_eth_block(RV64IM_ALL_XBIGINT)?;
        let base_admission = Admission::admit(
            DescriptorPolicy::with_continuations(CHUNK_CAP),
            &base_row.encode(),
        )?;
        let node_row = rows::node()?;
        let node_admission = Admission::admit(DescriptorPolicy::release(), &node_row.encode())?;
        let scopes = NodeScopes::new(&base_admission, &node_row)
            .map_err(|code| format!("NodeScopes::new failed ({code})"))?;
        let chunks = four_base_chunks(&base_row, &base_admission)?;
        let base_entries: Vec<_> = chunks
            .iter()
            .map(|chunk| {
                compute_base_child_advice(&chunk.request, &base_admission)
                    .map_err(|code| format!("base advice failed ({code})"))
            })
            .collect::<Result<_, _>>()?;
        let base_bodies: Vec<&[u8]> = chunks.iter().map(|c| c.request.as_slice()).collect();
        let base_refs: Vec<&CachedChildAdvice> = base_entries.iter().collect();
        let mut cached_attempt = NodeAttempt {
            interval: 0..4,
            ..NodeAttempt::default()
        };
        let cached_bytes = frame_cached_advice(
            ChildKind::Base,
            &base_bodies,
            &base_refs,
            &mut cached_attempt,
        )?;
        let mut direct_attempt = NodeAttempt {
            interval: 0..4,
            ..NodeAttempt::default()
        };
        let direct_input = pack_input(&chunks, &scopes, None, b"ctx", &mut direct_attempt, &mut [])
            .map_err(|error| -> Box<dyn Error> { error })?;
        assert_eq!(cached_bytes, direct_input.advice);
        assert_eq!(cached_attempt.child_keys, direct_attempt.child_keys);
        assert_eq!(cached_attempt.plan_keys, direct_attempt.plan_keys);

        let frames = ValidChildFrame::new(&node_row, &node_admission)?;
        let frame_0 = frames
            .frame(
                0..2,
                Port::Genesis {
                    entry_pc: RAM_START_ADDRESS,
                },
            )
            .map_err(|error| -> Box<dyn Error> { error })?;
        let rec_entry = compute_recursive_child_advice(&frame_0, &node_admission)
            .map_err(|code| format!("rec advice failed ({code})"))?;
        let mut rec_cached_attempt = NodeAttempt {
            interval: 0..4,
            ..NodeAttempt::default()
        };
        let rec_cached = frame_cached_advice(
            ChildKind::Recursive,
            &[frame_0.as_slice(), frame_0.as_slice()],
            &[&rec_entry, &rec_entry],
            &mut rec_cached_attempt,
        )?;
        let rec_direct = encode_checked(
            &[
                AdviceChild::Recursive(frame_0.as_slice()),
                AdviceChild::Recursive(frame_0.as_slice()),
            ],
            false,
            NodeRoute::Admitted(&scopes),
            |_, _| {},
        )?;
        assert_eq!(rec_cached, rec_direct);

        // Verify early base-leaf adoption reuses prepared work and cancellation releases cleanly.
        let left_ports = base_left_ports(&chunks)?;
        let chunk_requests: Vec<Vec<u8>> = chunks.iter().map(|c| c.request.clone()).collect();
        let image = PackedImage {
            chunk_requests: chunk_requests.clone(),
            left_ports,
            frames,
            live: Arc::new(AtomicUsize::new(0)),
            max_live: AtomicUsize::new(0),
            rendezvous: Barrier::new(1),
            dispatched: Mutex::new(Vec::new()),
            reduced_cap_once: AtomicBool::new(false),
            full_prepare_calls: AtomicUsize::new(0),
        };
        let plan = Plan::grouped(
            &[ChunkBudget {
                advice_bytes: 1_000,
                estimated_rows: 10,
            }; 4],
            GroupBudget {
                advice_cap: 100_000,
                row_cap: 20,
                fixed_advice: 0,
                per_child_advice: 0,
                fixed_rows: 0,
            },
        )?;
        let early_scopes = NodeScopes::new(&base_admission, &node_row)
            .map_err(|code| format!("NodeScopes::new failed ({code})"))?;
        let mut observed_events = 0_usize;
        thread::scope(|scope| -> PipelineResult<()> {
            let mut worker = BaseAdviceWorker::spawn(scope, &base_admission);
            for (index, bytes) in chunk_requests.iter().enumerate() {
                worker.submit(index, bytes.clone());
            }
            worker.finish_submitting();
            let cancelled = spawn_early_base_leaf::<PackedDagProver>(
                scope,
                0..2,
                chunk_requests[0..2].to_vec(),
                b"ctx".to_vec(),
                &image,
                &early_scopes,
                worker.cache(),
                Span::none(),
            )
            .ok_or("expected cancelled early leaf")?;
            cancelled.cancel();
            drop(cancelled);
            assert_eq!(image.live.load(Ordering::Acquire), 0);

            let early = spawn_early_base_leaf::<PackedDagProver>(
                scope,
                0..2,
                chunk_requests[0..2].to_vec(),
                b"ctx".to_vec(),
                &image,
                &early_scopes,
                worker.cache(),
                Span::none(),
            );
            let mut driver = Driver {
                prover: PackedDagProver,
                observe: |_: ProofEvent<'_>| {
                    observed_events += 1;
                    Ok(())
                },
                chunks,
                scopes,
            };
            let cache = worker.cache();
            let mut nodes = Nodes {
                driver: &mut driver,
                image: &image,
                context: b"ctx",
                base_advice: Some(cache.as_ref()),
                node_admission: Some(&node_admission),
            };
            let root = nodes.run_dag_with_early(TreeDag::from_plan(plan), early)?;
            assert_eq!(root.proof.interval, 0..4);
            Ok(())
        })?;
        // [0, 2] adopted from early and [2, 4] prepared ahead; only root [0, 4] used full prepare.
        assert_eq!(image.full_prepare_calls.load(Ordering::Acquire), 1);
        assert_eq!(image.live.load(Ordering::Acquire), 0);
        assert_eq!(observed_events, 6);
        Ok(())
    }
}
