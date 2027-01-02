//! A block owns one set of resource queues. A producer submits a ready closure
//! with its inputs by value or borrow. Its return value is the completion edge.
//! CUDA jobs run on the session owner, even when another thread makes them ready.

use super::scout::Spare;
use binary_jolt_tracer::segment::SegmentData;
use std::{
    cell::RefCell,
    cmp::Reverse,
    collections::BTreeSet,
    io::{Error as IoError, Result as IoResult},
    marker::PhantomData,
    panic::{catch_unwind, AssertUnwindSafe},
    rc::Rc,
    sync::{
        mpsc::{channel, Receiver, Sender},
        Arc, Condvar, Mutex, OnceLock, PoisonError,
    },
    thread::{self, Builder, JoinHandle, Scope, ScopedJoinHandle},
    time::Instant,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Task {
    Coordinate,
    Context,
    Layout,
    Decode,
    NativeLoad,
    Genesis,
    BaseKey,
    NodeKey,
    Scout,
    Prefault,
    Probe,
    CutPlan,
    WitnessPack,
    Seal,
    SnapshotInit,
    Certificate,
    ChildVerify,
    ChildAdvice,
    NodePrepare,
    NodePack,
    NodeProof,
    Root,
    Retire,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Resource {
    Scout,
    Cpu,
    Gpu,
    Copy,
    Coordinator,
}

impl Task {
    fn resource(self) -> Resource {
        match self {
            Self::Coordinate => Resource::Coordinator,
            Self::Scout => Resource::Scout,
            Self::Context | Self::Seal | Self::NodeProof => Resource::Gpu,
            Self::Certificate | Self::SnapshotInit => Resource::Copy,
            _ => Resource::Cpu,
        }
    }

    // The successor is the longest remaining chain in one cut and one
    // tree level. A repeated cut or parent adds the same suffix to its inputs.
    fn edge(self) -> (&'static str, &'static str, Option<Self>) {
        match self {
            Self::Coordinate => ("events", "completion", None),
            Self::Context => ("device", "handles", Some(Self::CutPlan)),
            Self::Layout => ("elf", "layout", Some(Self::Genesis)),
            Self::Decode => ("elf", "program", Some(Self::NativeLoad)),
            Self::NativeLoad => ("program,domains", "executable", Some(Self::Scout)),
            Self::Genesis => ("layout,program", "initial_ram", Some(Self::Scout)),
            Self::BaseKey => ("program", "preprocessing", Some(Self::CutPlan)),
            Self::NodeKey => ("node_elf", "node_image", Some(Self::NodePrepare)),
            Self::Prefault => ("capacity", "slab", Some(Self::Scout)),
            Self::Scout => ("executable,initial_ram", "segments", Some(Self::Probe)),
            Self::Probe => ("segments", "cut", Some(Self::CutPlan)),
            Self::SnapshotInit => ("cut", "snapshot_slots", Some(Self::Seal)),
            Self::CutPlan => ("cut,preprocessing,handles", "plan", Some(Self::Seal)),
            Self::WitnessPack => ("cut,ram", "witness", Some(Self::Seal)),
            Self::Seal => ("plan,witness,predecessor", "proof", Some(Self::Certificate)),
            Self::Certificate => ("snapshot,request", "certificate", Some(Self::ChildVerify)),
            Self::ChildVerify => ("proof,statement", "receipt", Some(Self::ChildAdvice)),
            Self::ChildAdvice => ("child,admission", "advice", Some(Self::NodePrepare)),
            Self::NodePrepare => ("advice,node_image", "request", Some(Self::NodeProof)),
            Self::NodePack => ("segments,layout", "exec_input", Some(Self::NodeProof)),
            Self::NodeProof => ("request,arena", "node_frame", Some(Self::Root)),
            Self::Root => ("root_frame,statement", "verified_root", None),
            Self::Retire => ("released", "recycled", None),
        }
    }

    fn priority(self) -> usize {
        usize::from(self != Self::Retire) + self.edge().2.map_or(0, Self::priority)
    }
}

type Order = (Reverse<usize>, u64);

#[derive(Default)]
struct Queue {
    active: usize,
    ready: BTreeSet<Order>,
}

#[derive(Default)]
struct State {
    next: u64,
    queues: [Queue; 5],
}

struct Schedule {
    cpu_slots: usize,
    node_slab: OnceLock<Arc<Spare<SegmentData>>>,
    state: Mutex<State>,
    changed: Condvar,
}

thread_local! {
    static CURRENT: RefCell<Arc<Schedule>> = RefCell::default();
}

impl Default for Schedule {
    fn default() -> Self {
        Self {
            node_slab: OnceLock::new(),
            cpu_slots: thread::available_parallelism()
                .map_or(2, usize::from)
                .max(2),
            state: Mutex::default(),
            changed: Condvar::new(),
        }
    }
}

struct Block(Arc<Schedule>, PhantomData<Rc<()>>);

impl Drop for Block {
    fn drop(&mut self) {
        let _ = CURRENT.replace(Arc::clone(&self.0));
    }
}

#[must_use]
pub fn block() -> impl Drop {
    Block(CURRENT.replace(Arc::default()), PhantomData)
}

/// Keep the base packer's empty storage available until the first node scout.
pub fn share_node_slab() {
    CURRENT.with_borrow(|schedule| {
        let _ = schedule.node_slab.get_or_init(Arc::default);
    });
}

pub(super) fn scout_storage() -> Arc<Spare<SegmentData>> {
    CURRENT.with_borrow(|schedule| schedule.node_slab.get().cloned().unwrap_or_default())
}

pub fn take_node_slab() -> Option<SegmentData> {
    CURRENT.with_borrow(|schedule| schedule.node_slab.get()?.take())
}

#[cfg(feature = "test-utils")]
#[must_use]
pub fn single_worker() -> impl Drop {
    let schedule = Schedule {
        cpu_slots: 1,
        ..Schedule::default()
    };
    Block(CURRENT.replace(Arc::new(schedule)), PhantomData)
}

/// Live storage, independent of how many tasks are ready to use it.
pub struct Capacity {
    limit: u64,
    used: Mutex<u64>,
    returned: Condvar,
}

pub struct Lease(Arc<Capacity>, u64);

impl Capacity {
    pub fn new(limit: u64) -> Arc<Self> {
        Arc::new(Self {
            limit,
            used: Mutex::default(),
            returned: Condvar::new(),
        })
    }

    /// A single item can use the entire allowance. The caller checks
    /// individual allocations against its existing admission limit.
    pub fn reserve(self: &Arc<Self>, amount: u64) -> Lease {
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        let amount = amount.min(self.limit);
        if *used > self.limit - amount {
            let _wait = tracing::info_span!("block.storage", amount, limit = self.limit).entered();
            used = self
                .returned
                .wait_while(used, |used| *used > self.limit - amount)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *used += amount;
        Lease(Arc::clone(self), amount)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        *self.0.used.lock().unwrap_or_else(PoisonError::into_inner) -= self.1;
        self.0.returned.notify_all();
    }
}

struct Ticket {
    schedule: Arc<Schedule>,
    task: Task,
    order: Order,
    ready: Instant,
}

impl Ticket {
    fn new(task: Task) -> Self {
        Self::with_tail(task, 0)
    }

    fn with_tail(task: Task, tail: usize) -> Self {
        let schedule = CURRENT.with_borrow(Arc::clone);
        let mut state = schedule
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let order = (Reverse(task.priority().saturating_add(tail)), state.next);
        state.next += 1;
        let _ = state.queues[task.resource() as usize].ready.insert(order);
        drop(state);
        Self {
            schedule,
            task,
            order,
            ready: Instant::now(),
        }
    }

    fn admit(&self, wait: bool) -> bool {
        let resource = self.task.resource();
        let slots = match resource {
            Resource::Cpu => self.schedule.cpu_slots,
            Resource::Coordinator => usize::MAX,
            _ => 1,
        };
        let mut state = self
            .schedule
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        loop {
            let queue = &mut state.queues[resource as usize];
            if queue.active < slots && queue.ready.first() == Some(&self.order) {
                let _ = queue.ready.pop_first();
                queue.active += 1;
                break;
            }
            if !wait {
                return false;
            }
            state = self
                .schedule
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(state);
        if slots > 1 {
            self.schedule.changed.notify_all();
        }
        true
    }

    fn execute<T>(self, work: impl FnOnce() -> T) -> T {
        let _ = self.admit(true);
        self.perform(work)
    }

    fn perform<T>(self, work: impl FnOnce() -> T) -> T {
        let resource = self.task.resource();
        let (inputs, output, _) = self.task.edge();
        let _span = tracing::info_span!("block.task", task = ?self.task, ?resource, inputs, output,
            id = self.order.1, remaining = self.order.0.0, queued_us = self.ready.elapsed().as_micros() as u64).entered();
        work()
    }

    fn worker<T>(self, work: impl FnOnce() -> T + Send) -> impl FnOnce() -> T + Send {
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        move || {
            let _ = CURRENT.replace(Arc::clone(&self.schedule));
            tracing::dispatcher::with_default(&dispatch, || self.execute(work))
        }
    }
}

// On spawn failure the closure is dropped before it starts. In that case
// remove the reservation instead of releasing an active resource.
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self
            .schedule
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let queue = &mut state.queues[self.task.resource() as usize];
        if !queue.ready.remove(&self.order) {
            queue.active -= 1;
        }
        drop(state);
        self.schedule.changed.notify_all();
    }
}

pub fn run<T>(task: Task, work: impl FnOnce() -> T) -> T {
    Ticket::new(task).execute(work)
}

/// Each outstanding ancestor must record child advice, prepare and prove.
pub fn run_node<T>(task: Task, ancestors: usize, work: impl FnOnce() -> T) -> T {
    let parent = Task::ChildAdvice.priority() - Task::Root.priority();
    Ticket::with_tail(task, ancestors.saturating_mul(parent)).execute(work)
}

fn builder(task: Task) -> Builder {
    Builder::new()
        .name(format!("block-{task:?}"))
        .stack_size(16 << 20)
}

pub fn spawn<'scope, 'env, T: Send + 'scope>(
    scope: &'scope Scope<'scope, 'env>,
    task: Task,
    work: impl FnOnce() -> T + Send + 'scope,
) -> IoResult<ScopedJoinHandle<'scope, T>> {
    builder(task).spawn_scoped(scope, Ticket::new(task).worker(work))
}

/// Shape construction already holds a CPU slot. Claim a second one only
/// when immediately available, so nested prepares never wait on each other.
pub fn with_node_pack<S, P: Send, E: From<IoError> + From<&'static str> + Send>(
    shape: impl FnOnce() -> Result<S, E>,
    pack: impl FnOnce() -> Result<P, E> + Send,
) -> Result<(S, P), E> {
    let ticket = Ticket::new(Task::NodePack);
    if rayon::current_thread_index().is_some() || !ticket.admit(false) {
        drop(ticket);
        return Ok((shape()?, pack()?));
    }
    let schedule = Arc::clone(&ticket.schedule);
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    thread::scope(|scope| {
        let worker = builder(Task::NodePack).spawn_scoped(scope, move || {
            let _ = CURRENT.replace(schedule);
            tracing::dispatcher::with_default(&dispatch, || ticket.perform(pack))
        })?;
        let shape = shape();
        let packed = worker.join();
        Ok((shape?, packed.map_err(|_| "node pack worker panicked")??))
    })
}

pub fn submit<T: Send + 'static>(
    task: Task,
    work: impl FnOnce() -> T + Send + 'static,
) -> IoResult<JoinHandle<T>> {
    builder(task).spawn(Ticket::new(task).worker(work))
}

/// Jobs sharing mutable state become ready in submission order. A consumer
/// owns its completion, so no other queue has to match results by index.
pub struct Series<'scope, I, O> {
    jobs: Sender<(I, Sender<O>)>,
    scope: PhantomData<&'scope ()>,
}

impl<'scope, I: Send + 'scope, O: Send + 'scope, E: Send + 'scope> Series<'scope, I, Result<O, E>> {
    pub fn start<'env>(
        scope: &'scope Scope<'scope, 'env>,
        task: Task,
        mut work: impl FnMut(I) -> Result<O, E> + Send + 'scope,
    ) -> IoResult<Self> {
        let (send, jobs) = channel::<(I, Sender<Result<O, E>>)>();
        let _ = spawn(scope, Task::Coordinate, move || {
            for (input, output) in jobs {
                let Ok(value) = catch_unwind(AssertUnwindSafe(|| run(task, || work(input)))) else {
                    break;
                };
                let failed = value.is_err();
                if output.send(value).is_err() || failed {
                    break;
                }
            }
        })?;
        Ok(Self {
            jobs: send,
            scope: PhantomData,
        })
    }

    pub fn schedule(&self, input: I) -> IoResult<Receiver<Result<O, E>>> {
        let (send, receive) = channel();
        self.jobs
            .send((input, send))
            .map_err(|_| IoError::other("block task worker stopped"))?;
        Ok(receive)
    }
}

pub fn join<A: Send, B, E>(
    left: (Task, &'static str, impl FnOnce() -> Result<A, E> + Send),
    right: (Task, &'static str, impl FnOnce() -> Result<B, E>),
) -> Result<(A, B), E>
where
    E: From<IoError> + From<&'static str> + Send,
{
    thread::scope(|scope| {
        let job = spawn(scope, left.0, left.2)?;
        let b = catch_unwind(AssertUnwindSafe(|| run(right.0, right.2)))
            .unwrap_or_else(|_| Err(right.1.into()));
        let a = job.join().unwrap_or_else(|_| Err(left.1.into()));
        Ok((a?, b?))
    })
}

/// Transfer completed work to the session owner in order. Drop the receiver
/// before joining the producer, including on callback failure and unwind.
pub fn stream<T: Send, R: Send, E: From<&'static str> + Send>(
    produce: impl FnOnce(&mut dyn FnMut(T) -> Result<(), E>) -> Result<R, E> + Send,
    mut consume: impl FnMut(T) -> Result<(), E>,
) -> Result<R, E> {
    thread::scope(|scope| {
        let (send, receive) = channel();
        let producer = spawn(scope, Task::Coordinate, move || {
            produce(&mut |item| {
                send.send(item)
                    .map_err(|_| E::from("proof consumer stopped"))
            })
        })
        .map_err(|_| E::from("could not start block production"))?;
        let consumed = (move || {
            for chunk in 0_usize.. {
                let item = tracing::info_span!("continuation.block.witness_wait", chunk)
                    .in_scope(|| receive.recv());
                let Ok(item) = item else { break };
                consume(item)?;
            }
            Ok::<(), E>(())
        })();
        let produced = producer.join();
        consumed?;
        produced.map_err(|_| "trace producer panicked")?
    })
}

#[cfg(test)]
mod tests {
    use super::{block, run, spawn, stream, Capacity, IoError, IoResult, Series, Task};
    use std::{
        error::Error,
        sync::{mpsc::channel, Arc},
        thread,
    };

    // keep: (c) only tasks in the same recursive block can exchange scout buffers.
    #[test]
    fn scout_storage_is_block_local() -> IoResult<()> {
        let _block = block();
        super::share_node_slab();
        let storage = super::scout_storage();
        thread::scope(|scope| {
            let worker = spawn(scope, Task::Scout, super::scout_storage)?;
            let returned = worker
                .join()
                .map_err(|_| IoError::other("scout panicked"))?;
            assert!(Arc::ptr_eq(&storage, &returned));
            Ok::<_, IoError>(())
        })?;
        let _other = block();
        super::share_node_slab();
        assert!(!Arc::ptr_eq(&storage, &super::scout_storage()));
        Ok(())
    }

    // keep: (b) a nested pack cannot wait for the slot held by its own preparation.
    #[cfg(feature = "test-utils")]
    #[test]
    fn nested_pack_reuses_single_slot() -> Result<(), Box<dyn Error + Send + Sync>> {
        let _block = super::single_worker();
        let caller = thread::current().id();
        run(Task::NodePrepare, || {
            super::with_node_pack(
                || Ok(()),
                || {
                    assert_eq!(thread::current().id(), caller);
                    Ok(())
                },
            )
            .map(|_| ())
        })
    }

    // keep: (c) shape failure has precedence even if packing fails first.
    #[test]
    fn node_pack_joins_on_shape_failure() {
        let _block = block();
        let result: Result<((), ()), Box<dyn Error + Send + Sync>> =
            super::with_node_pack(|| Err("shape".into()), || Err("pack".into()));
        assert_eq!(
            result.err().map(|e| e.to_string()).as_deref(),
            Some("shape")
        );
    }

    // keep: (c) the plan cache advances in order even when no seal has claimed a result.
    #[test]
    fn queued_plans_have_independent_completions() -> IoResult<()> {
        let _block = block();
        let mut cache = Vec::new();
        let (release, ready) = channel();
        thread::scope(|scope| {
            let cache = &mut cache;
            let plans = Series::start(scope, Task::CutPlan, move |index| {
                cache.push(index);
                if index == 1 {
                    ready.recv().map_err(IoError::other)?;
                    return Err(IoError::other("invalid cut"));
                }
                Ok(cache.clone())
            })?;
            let first = plans.schedule(0)?;
            let second = plans.schedule(1)?;
            let cancelled = plans.schedule(2)?;
            release.send(()).map_err(IoError::other)?;
            assert!(second.recv().map_err(IoError::other)?.is_err());
            assert!(cancelled.recv().is_err());
            assert_eq!(first.recv().map_err(IoError::other)??, [0]);
            Ok::<_, IoError>(())
        })?;
        assert_eq!(cache, [0, 1]);
        Ok(())
    }

    // keep: (c) outgoing snapshots remain live until the successor has sealed.
    #[test]
    fn slow_sealer_rotates_storage_and_releases_on_failure() {
        for fail in [false, true] {
            let capacity = Capacity::new(3);
            let mut incoming = None;
            let mut sealed = Vec::new();
            let (filled, wait) = channel();
            let result = stream::<_, _, &'static str>(
                |publish| {
                    for index in 0..6 {
                        let outgoing = (index < 5).then(|| capacity.reserve(1));
                        publish((index, outgoing))?;
                        if index == 2 {
                            filled.send(()).map_err(|_| "receiver stopped")?;
                        }
                    }
                    Ok(())
                },
                |(index, outgoing)| {
                    if index == 0 {
                        wait.recv().map_err(|_| "no producer")?;
                    }
                    if fail && index == 1 {
                        return Err("seal failed");
                    }
                    incoming = outgoing;
                    sealed.push(index);
                    Ok(())
                },
            );
            drop(incoming);
            if fail {
                assert_eq!(result, Err("seal failed"));
                assert_eq!(sealed, [0]);
            } else {
                assert_eq!(result, Ok(()));
                assert_eq!(sealed, [0, 1, 2, 3, 4, 5]);
            }
            drop(capacity.reserve(3));
        }
    }

    // keep: (c) the longest ready chain runs first and equal priorities preserve submission order.
    #[test]
    fn copy_queue_orders_ready_work() -> IoResult<()> {
        let _block = block();
        let (tx, rx) = channel();
        thread::scope(|scope| {
            run(Task::Certificate, || {
                for (task, id) in [
                    (Task::Certificate, 1),
                    (Task::Certificate, 2),
                    (Task::SnapshotInit, 3),
                ] {
                    let tx = tx.clone();
                    let _ = spawn(scope, task, move || {
                        let _ = tx.send(id);
                    })?;
                }
                Ok::<_, IoError>(())
            })
        })?;
        drop(tx);
        assert_eq!(rx.into_iter().collect::<Vec<_>>(), [3, 1, 2]);
        Ok(())
    }
}
