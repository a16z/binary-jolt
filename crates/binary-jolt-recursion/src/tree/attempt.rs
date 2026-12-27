use std::{
    collections::HashMap,
    panic::resume_unwind,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, Builder as ThreadBuilder, Scope, ScopedJoinHandle},
};

use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_verifier::join::union::{ChildKind, NodeChildren};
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
    node::{LeafPreparation, NodeResult},
    node_rows::host_row_cap,
};

/// Cap queued pre-packed base inputs so each ~1 MiB buffer stays negligible in memory.
const MAX_PREPACK_AHEAD: usize = 16;

type PackFn = fn(
    &[ChunkRequest],
    &NodeScopes<'_>,
    &[u8],
    &mut NodeAttempt,
    &[Output],
) -> NodeResult<NodeInput>;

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

struct SharedInputs<'a, I> {
    chunks: &'a [ChunkRequest],
    scopes: &'a NodeScopes<'a>,
    context: &'a [u8],
    image: &'a I,
    pack: PackFn,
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

fn restore_ahead<R>(dag: &mut TreeDag, handle: ScopedJoinHandle<'_, PreparedJob<R>>) {
    let prepared = join_prepare(handle);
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

fn pack_input(
    chunks: &[ChunkRequest],
    scopes: &NodeScopes<'_>,
    context: &[u8],
    attempt: &mut NodeAttempt,
    nodes: &[Output],
) -> NodeResult<NodeInput> {
    let interval = attempt.interval.clone();
    let (kind, len) = if nodes.is_empty() {
        (ChildKind::Base, interval.len())
    } else {
        (ChildKind::Recursive, nodes.len())
    };
    attempt.group = Some(NodeChildren::new(kind, len)?);
    let mut children = [const { AdviceChild::Base(&[] as &[u8]) }; MAX_GROUP_SIZE];
    if nodes.is_empty() {
        let requests = chunks.get(interval.clone()).ok_or(PlanError::Order)?;
        for (i, chunk) in requests.iter().enumerate() {
            children[i] = AdviceChild::Base(chunk.request.as_slice());
            let start = interval.start + i;
            attempt.child_intervals[i] = [start, start + 1];
        }
    } else {
        for (i, child) in nodes.iter().enumerate() {
            let child = &child.proof;
            children[i] = AdviceChild::Recursive(child.frame.as_slice());
            attempt.child_intervals[i] = [child.interval.start, child.interval.end];
        }
    }
    let mut slots = attempt.child_keys.iter_mut().zip(&mut attempt.plan_keys);
    let advice = encode_checked(
        &children[..len],
        nodes.is_empty(),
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
    )?;
    attempt.advice_bytes = Some(advice.len());
    node_input_send(context, interval, advice)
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

fn spawn_base_prepack<'scope, 'env, I: Sync + 'env>(
    scope: &'scope Scope<'scope, 'env>,
    dag: &TreeDag,
    shared: SharedInputs<'env, I>,
    tree: &Span,
    dispatcher: &Dispatch,
    stop: &'env AtomicBool,
) -> HashMap<NodeId, Receiver<PrepackedLeaf>> {
    let planned: Vec<_> = dag
        .planned_base_leaves()
        .into_iter()
        .skip(1)
        .take(MAX_PREPACK_AHEAD)
        .collect();
    if planned.is_empty() {
        return HashMap::new();
    }
    let mut receivers = HashMap::with_capacity(planned.len());
    let mut work: Vec<(Range<usize>, SyncSender<PrepackedLeaf>)> =
        Vec::with_capacity(planned.len());
    for (id, interval) in planned {
        let (tx, rx) = mpsc::sync_channel(1);
        receivers.insert(id, rx);
        work.push((interval, tx));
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
                        (shared.pack)(
                            shared.chunks,
                            shared.scopes,
                            shared.context,
                            &mut attempt,
                            &[],
                        )
                    });
                    let _ = tx.send(PrepackedLeaf { attempt, result });
                }
            });
        })
        .is_err()
    {
        return HashMap::new();
    }
    receivers
}

fn prepare_job<P: NodeProver>(
    id: NodeId,
    job: DagJob,
    shared: SharedInputs<'_, P::Image>,
    parent: &Span,
    prepare_fn: LeafPreparation<P::Image, P::Request>,
    reduced_cap_fallback: bool,
    prepacked: Option<Receiver<PrepackedLeaf>>,
) -> PreparedJob<P::Request> {
    let (attempt, packed) = match prepacked.and_then(|rx| rx.recv().ok()) {
        Some(leaf) => (leaf.attempt, leaf.result),
        None => {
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
                (shared.pack)(
                    shared.chunks,
                    shared.scopes,
                    shared.context,
                    &mut attempt,
                    &job.children,
                )
            });
            (attempt, packed)
        }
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
    prepacked: &mut HashMap<NodeId, Receiver<PrepackedLeaf>>,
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
    let Some(next_id) = dag.pick_next_ready() else {
        return Ok(None);
    };
    let next_job = dag.take_job(next_id)?;
    let next_prepacked = prepacked.remove(&next_id);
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
    pub(super) fn run_dag(&mut self, dag: TreeDag) -> PipelineResult<Output> {
        self.run_dag_with(dag, pack_input)
    }

    #[cfg(test)]
    pub(super) fn join(&mut self, children: Vec<Output>, retry: bool) -> PipelineResult<Output> {
        self.run_dag(TreeDag::from_join(children, retry)?)
    }

    fn run_dag_with(&mut self, mut dag: TreeDag, pack: PackFn) -> PipelineResult<Output> {
        let shared = SharedInputs {
            chunks: self.driver.chunks.as_slice(),
            scopes: &self.driver.scopes,
            context: self.context,
            image: self.image,
            pack,
        };
        let prover = &mut self.driver.prover;
        let observe = &mut self.driver.observe;

        let allow_background = rayon::current_thread_index().is_none();
        let tree = Span::current();
        let dispatcher = dispatcher::get_default(Clone::clone);
        let stop_prepack = AtomicBool::new(false);

        thread::scope(|scope| {
            let mut prepacked = if allow_background {
                spawn_base_prepack(scope, &dag, shared, &tree, &dispatcher, &stop_prepack)
            } else {
                HashMap::new()
            };
            let mut ahead: Option<ScopedJoinHandle<'_, PreparedJob<P::Request>>> = None;

            let result = (|| -> PipelineResult<Output> {
                while !dag.is_complete() {
                    let started = Instant::now();
                    let (node_span, prepared) = if let Some(handle) = ahead.take() {
                        let prepared = join_prepare(handle);
                        let node_span = tracing::info_span!(
                            "recursion.node",
                            start = prepared.attempt.interval.start,
                            end = prepared.attempt.interval.end,
                            retry = prepared.attempt.retry,
                        );
                        (node_span, prepared)
                    } else {
                        let id = dag.pick_next_ready().ok_or(PlanError::Order)?;
                        let job = dag.take_job(id)?;
                        if allow_background && !job.can_split {
                            ahead = spawn_next_ahead::<P>(
                                scope,
                                &mut dag,
                                &mut prepacked,
                                shared,
                                &tree,
                                &dispatcher,
                                None,
                            )?;
                        }
                        let node_span = tracing::info_span!(
                            "recursion.node",
                            start = job.interval.start,
                            end = job.interval.end,
                            retry = job.retry,
                        );
                        let leaf_prepacked = prepacked.remove(&id);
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
                            if let Some(handle) = ahead.take() {
                                restore_ahead(&mut dag, handle);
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
                        )?;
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
                            dag.complete(id, node, children)?;
                        }
                        Err(error) => {
                            if let Some(handle) = ahead.take() {
                                restore_ahead(&mut dag, handle);
                            }
                            dag.fail_and_retry(id, children, error as Box<dyn Error>)?;
                        }
                    }
                }
                dag.root()
            })();

            stop_prepack.store(true, Ordering::Relaxed);
            drop(prepacked);
            if let Some(handle) = ahead.take() {
                let _ = join_prepare(handle);
            }
            result
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{atomic::AtomicUsize, Arc, Barrier, Mutex};

    use binary_jolt_verifier::{
        admission::{descriptor::rows, Admission, DescriptorPolicy},
        join::group::NodeKind,
    };

    use super::{
        super::{
            plan::{ChunkBudget, GroupBudget, Plan},
            Driver,
        },
        *,
    };
    use crate::{guest::GuestImage, node::NodeImage};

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

    struct LiveRequest {
        interval: Range<usize>,
        live: Arc<AtomicUsize>,
    }

    impl Drop for LiveRequest {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct PipelineHarness {
        live: Arc<AtomicUsize>,
        max_live: Arc<AtomicUsize>,
        rendezvous: Arc<Barrier>,
        dispatched: Arc<Mutex<Vec<Range<usize>>>>,
        reduced_cap_once: Arc<AtomicBool>,
        full_prepare_calls: Arc<AtomicUsize>,
    }

    impl PipelineHarness {
        fn record_live(&self) {
            let now = self.live.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_live.fetch_max(now, Ordering::AcqRel);
        }

        fn parse_interval(advice: &[u8]) -> NodeResult<Range<usize>> {
            let start = usize::from_le_bytes(
                advice
                    .get(..8)
                    .ok_or("missing start")?
                    .try_into()
                    .map_err(|_| "start bytes")?,
            );
            let end = usize::from_le_bytes(
                advice
                    .get(8..16)
                    .ok_or("missing end")?
                    .try_into()
                    .map_err(|_| "end bytes")?,
            );
            Ok(start..end)
        }
    }

    struct MockPipelineProver;

    impl NodeProver for MockPipelineProver {
        type Image = PipelineHarness;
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
            let interval = PipelineHarness::parse_interval(advice)?;
            // Simulate block 26437503: initial [0, 3] overflows before dispatch, while the
            // split children and merge succeed.
            if interval == (0..3) && advice.get(16) == Some(&0) {
                return Err(NodeRowsError::AboveCap {
                    rows: host_row_cap() + 1,
                    cap: host_row_cap(),
                }
                .into());
            }
            image.full_prepare_calls.fetch_add(1, Ordering::AcqRel);
            image.record_live();
            Ok(LiveRequest {
                interval,
                live: Arc::clone(&image.live),
            })
        }

        fn prepare_ahead(
            _active: Option<&Self::Request>,
        ) -> Option<LeafPreparation<Self::Image, Self::Request>> {
            Some(|image, _public, advice| {
                let interval = PipelineHarness::parse_interval(advice)?;
                if interval == (3..4) {
                    // Rendezvous proves [3, 4] prepares concurrently with [1, 3] dispatch.
                    let _ = image.rendezvous.wait();
                }
                if interval == (1..3) && image.reduced_cap_once.swap(false, Ordering::AcqRel) {
                    return Err(NodeRowsError::AboveCap {
                        rows: 101,
                        cap: 100,
                    }
                    .into());
                }
                image.record_live();
                Ok(LiveRequest {
                    interval,
                    live: Arc::clone(&image.live),
                })
            })
        }

        fn dispatch(
            &mut self,
            image: &Self::Image,
            request: Self::Request,
        ) -> NodeResult<Self::Proof> {
            if request.interval == (1..3) {
                let _ = image.rendezvous.wait();
            }
            image
                .dispatched
                .lock()
                .map_err(|_| "poisoned dispatch log")?
                .push(request.interval.clone());
            Ok(request.interval.clone())
        }

        fn verify(_image: &Self::Image, interval: Self::Proof) -> NodeResult<NodeProof> {
            Ok(NodeProof {
                interval,
                frame: Vec::new(),
                context: Vec::new(),
                expanded_rows: 1,
            })
        }
    }

    fn mock_pack(
        _chunks: &[ChunkRequest],
        _scopes: &NodeScopes<'_>,
        context: &[u8],
        attempt: &mut NodeAttempt,
        nodes: &[Output],
    ) -> NodeResult<NodeInput> {
        let mut advice = Vec::with_capacity(17);
        advice.extend_from_slice(&attempt.interval.start.to_le_bytes());
        advice.extend_from_slice(&attempt.interval.end.to_le_bytes());
        advice.push(u8::from(!nodes.is_empty()));
        node_input_send(context, attempt.interval.clone(), advice)
    }

    // keep: (a) pipelined DAG overlaps prepare with dispatch, bounds ahead to one node,
    // and falls back to full prepare on reduced-cap overflow without splitting
    #[test]
    fn pipelined_dag_overlaps_bounds_memory_and_falls_back_on_reduced_cap() -> PipelineResult<()> {
        let node_row = rows::node()?;
        let admission = Admission::admit(DescriptorPolicy::release(), &node_row.encode())?;
        let scopes = NodeScopes::new(&admission, &node_row)
            .map_err(|code| format!("NodeScopes::new failed ({code})"))?;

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

        let image = PipelineHarness {
            live: Arc::new(AtomicUsize::new(0)),
            max_live: Arc::new(AtomicUsize::new(0)),
            rendezvous: Arc::new(Barrier::new(2)),
            dispatched: Arc::new(Mutex::new(Vec::new())),
            reduced_cap_once: Arc::new(AtomicBool::new(true)),
            full_prepare_calls: Arc::new(AtomicUsize::new(0)),
        };
        let mut driver = Driver {
            prover: MockPipelineProver,
            observe: |_: ProofEvent<'_>| Ok(()),
            chunks: Vec::new(),
            scopes,
        };
        let mut nodes = Nodes {
            driver: &mut driver,
            image: &image,
            context: b"ctx",
        };
        let root = nodes.run_dag_with(TreeDag::from_plan(plan), mock_pack)?;
        assert_eq!(root.proof.interval, 0..4);
        assert_eq!(image.live.load(Ordering::Acquire), 0);
        assert!(image.max_live.load(Ordering::Acquire) <= 2);
        // [0, 1], [1, 3] (reduced-cap fallback), [0, 4] used full prepare; [3, 4] and [0, 3]
        // ran via prepare_ahead without splitting [1, 3].
        assert_eq!(image.full_prepare_calls.load(Ordering::Acquire), 3);
        let dispatched = image
            .dispatched
            .lock()
            .map_err(|_| "poisoned dispatch log")?;
        assert_eq!(*dispatched, [0..1, 1..3, 3..4, 0..3, 0..4]);
        Ok(())
    }
}
