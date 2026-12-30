use binary_jolt_arith::{BytecodeRow, Layout};
use binary_jolt_prover::plane::InitialRam;
use binary_jolt_verifier::{HashSuite, SuiteHasher};
use jolt_field::F128;
use rayon::prelude::*;
use std::any::Any;
use std::mem::{self, size_of};
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use super::TraceOrigin;
use crate::device::schedule::ram::{InputError, RamInitial};
use crate::device::table::{bytes_of, DeviceCopy};
use crate::device::{DeviceTable, GpuError, OpError, ProofContext, TableId};

const MAX_SCRATCH_READ_RECORDS: usize = (128 << 20) / size_of::<[u64; 6]>();
const MAX_SCRATCH_READ_DELTAS: usize = (64 << 20) / size_of::<u64>();

/// Reusable host buffers for `cuda.memory.read.precompute` across cuts of one block.
#[derive(Debug, Default)]
pub(crate) struct ReadPortScratch {
    pub records: Vec<[u64; 6]>,
    pub deltas: Vec<u64>,
}

/// Request-scoped host buffer pool shared across cuts of one block stream.
/// Dropped when the block session ends so no block state persists.
#[derive(Debug, Default)]
pub(crate) struct HostScratch {
    read_ports: Mutex<ReadPortScratch>,
}

fn retain_vec<T>(slot: &mut Vec<T>, mut candidate: Vec<T>, max_cap: usize) {
    candidate.clear();
    if candidate.capacity() <= max_cap && candidate.capacity() > slot.capacity() {
        *slot = candidate;
    }
}

impl HostScratch {
    pub(crate) fn take_read_ports(&self) -> ReadPortScratch {
        mem::take(
            &mut *self
                .read_ports
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    pub(crate) fn return_read_ports(&self, scratch: ReadPortScratch) {
        let mut slot = self
            .read_ports
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        retain_vec(&mut slot.records, scratch.records, MAX_SCRATCH_READ_RECORDS);
        retain_vec(&mut slot.deltas, scratch.deltas, MAX_SCRATCH_READ_DELTAS);
    }
}

/// These inputs occupy disjoint tables for the lifetime of one arena session.
#[derive(Debug, Default)]
pub(crate) struct StreamInputs {
    pub(crate) exec_program: StaticTable<u64>,
    fields: Mutex<Vec<StaticFields>>,
    ram_initial: Mutex<Option<CachedRamInitial>>,
    source: Arc<[BytecodeRow]>,
    bytecode: [u8; 32],
    scratch: Arc<HostScratch>,
    prepared: Mutex<Vec<Prepared>>,
    single_cut: bool,
}

#[derive(Debug)]
pub(crate) struct RamDigest {
    source: Weak<Vec<(u64, u64)>>,
    digest: [u8; 32],
}

impl RamDigest {
    pub(crate) fn prepare(initial: InitialRam<'_>) -> Option<Self> {
        let InitialRam::Shared(words) = initial else {
            return None;
        };
        Some(Self {
            source: Arc::downgrade(words),
            digest: hash_initial_ram(words),
        })
    }

    fn for_input(self, initial: InitialRam<'_>) -> Option<[u8; 32]> {
        let InitialRam::Shared(words) = initial else {
            return None;
        };
        Arc::ptr_eq(&self.source.upgrade()?, words).then_some(self.digest)
    }
}

#[derive(Debug)]
struct CachedRamInitial {
    id: TableId<F128>,
    address_bits: usize,
    len: usize,
    shared: Option<Weak<Vec<(u64, u64)>>>,
    digest: [u8; 32],
    table: DeviceTable<F128>,
}

#[derive(Debug)]
struct Prepared {
    origin: TraceOrigin,
    input: Arc<dyn Any + Send + Sync>,
}

#[derive(Debug)]
enum StaticKey {
    Bytes(Vec<u8>),
    Source,
}

impl StaticKey {
    fn matches_bytes(&self, bytes: &[u8]) -> bool {
        matches!(self, Self::Bytes(p) if p.as_slice() == bytes)
    }
}

#[derive(Debug)]
struct StaticFields {
    id: TableId<F128>,
    key: StaticKey,
    table: DeviceTable<F128>,
}

fn lookup_source(
    fields: &[StaticFields],
    ctx: &ProofContext,
    id: TableId<F128>,
    len: usize,
) -> Result<Option<DeviceTable<F128>>, GpuError> {
    let Some(item) = fields.iter().find(|item| item.id == id) else {
        return Ok(None);
    };
    let same_key = matches!(item.key, StaticKey::Source);
    if !item.table.ctx.same_context(ctx) || !same_key || item.table.len() != len {
        return Err(OpError::ForeignTable.into());
    }
    Ok(Some(item.table.clone()))
}

impl StreamInputs {
    pub(crate) fn new(source: Arc<[BytecodeRow]>, origin: &TraceOrigin) -> Self {
        Self {
            source,
            bytecode: origin.bytecode,
            ..Self::default()
        }
    }

    pub(crate) fn set_single_cut(&mut self) {
        self.single_cut = true;
    }

    #[expect(
        clippy::unused_self,
        reason = "no-op compatibility hook for backend session quiet mode"
    )]
    pub(crate) fn set_host_quiet(&self, _: bool) {}

    fn same_source(&self, rows: &[BytecodeRow]) -> bool {
        let src = self.source.as_ref();
        let same_ptr = ptr::eq(src.as_ptr(), rows.as_ptr()) && src.len() == rows.len();
        same_ptr || src == rows
    }

    pub(crate) fn origin(
        &self,
        layout: &Layout,
        rows: &[BytecodeRow],
    ) -> Result<TraceOrigin, GpuError> {
        if !self.same_source(rows) {
            return Err(OpError::ForeignTable.into());
        }
        Ok(TraceOrigin {
            layout: layout.clone(),
            bytecode: self.bytecode,
        })
    }

    pub(crate) fn share_scratch(&mut self, scratch: &Arc<HostScratch>) {
        self.scratch.clone_from(scratch);
    }

    pub(crate) fn shared_scratch(&self) -> Arc<HostScratch> {
        Arc::clone(&self.scratch)
    }

    pub(crate) fn prepared<T: Send + Sync + 'static>(
        &self,
        origin: &TraceOrigin,
        build: impl FnOnce() -> Option<T>,
    ) -> Option<Arc<T>> {
        let mut prepared = self.prepared.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(entry) = prepared
            .iter()
            .find(|v| &v.origin == origin && v.input.is::<T>())
        {
            return Arc::clone(&entry.input).downcast().ok();
        }
        let input = Arc::new(build()?);
        prepared.push(Prepared {
            origin: origin.clone(),
            input: input.clone(),
        });
        Some(input)
    }

    pub(crate) fn fetched(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        rows: &[BytecodeRow],
        pack: impl Fn(&BytecodeRow) -> F128,
    ) -> Result<DeviceTable<F128>, GpuError> {
        let pack = || rows.iter().map(pack).collect();
        self.source_fields(ctx, id, rows.len(), rows, pack)
    }

    pub(crate) fn source_fields(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        len: usize,
        rows: &[BytecodeRow],
        pack: impl FnOnce() -> Vec<F128>,
    ) -> Result<DeviceTable<F128>, GpuError> {
        if !self.same_source(rows) {
            return Err(OpError::ForeignTable.into());
        }
        {
            let fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(table) = lookup_source(&fields, ctx, id, len)? {
                return Ok(table);
            }
        }
        let packed = pack();
        if packed.len() != len {
            return Err(GpuError::Op(OpError::LengthMismatch {
                left: packed.len(),
                right: len,
            }));
        }
        let mut fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(table) = lookup_source(&fields, ctx, id, len)? {
            return Ok(table);
        }
        let table = ctx.reserve(id, len)?;
        ctx.stage_table(&table, &packed)?;
        let table = table.into_read_only();
        fields.push(StaticFields {
            id,
            key: StaticKey::Source,
            table: table.clone(),
        });
        Ok(table)
    }

    pub(crate) fn fields<T: DeviceCopy>(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        len: usize,
        source: &[T],
    ) -> Result<DeviceTable<F128>, GpuError> {
        if self.single_cut {
            let table = ctx.reserve(id, len)?;
            ctx.stage_table(&table, source)?;
            return Ok(table.into_read_only());
        }
        let mut fields = self.fields.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes = bytes_of(source);
        if let Some(index) = fields.iter().position(|item| item.id == id) {
            let cached = &fields[index];
            if !cached.table.ctx.same_context(ctx) {
                return Err(OpError::ForeignTable.into());
            }
            if cached.key.matches_bytes(bytes) && cached.table.len() == len {
                return Ok(cached.table.clone());
            }
            // A changed RAM layout can change the router's packed lookup tables.
            drop(fields.swap_remove(index));
        }
        let table = ctx.reserve(id, len)?;
        ctx.stage_table(&table, source)?;
        let table = table.into_read_only();
        fields.push(StaticFields {
            id,
            key: StaticKey::Bytes(bytes.to_vec()),
            table: table.clone(),
        });
        Ok(table)
    }

    pub(crate) fn can_cache_initial(ctx: &ProofContext, id: TableId<F128>) -> bool {
        id.plan == ctx.device().plan.id
            && ctx
                .device()
                .plan
                .tables
                .get(id.index)
                .is_some_and(|placement| placement.shares.is_empty())
    }

    /// Reuses a non-aliased initial RAM table when its content matches, avoiding
    /// redundant host sorting, packing and H2D staging on warm invocations.
    pub(crate) fn ram_initial(
        &self,
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        initial: InitialRam<'_>,
        prepared: Option<RamDigest>,
    ) -> Result<RamInitial, InputError> {
        let can_cache = Self::can_cache_initial(ctx, id);
        let mut slot = self
            .ram_initial
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = slot.as_ref() {
            if !cached.table.ctx.same_context(ctx) {
                return Err(InputError::Gpu(OpError::ForeignTable.into()));
            }
            if let InitialRam::Shared(words) = initial {
                if cached.id == id
                    && cached.address_bits == address_bits
                    && cached.len == words.len()
                    && cached
                        .shared
                        .as_ref()
                        .and_then(Weak::upgrade)
                        .is_some_and(|prior| Arc::ptr_eq(&prior, words))
                {
                    return Ok(RamInitial::from_cached(cached.table.clone(), address_bits));
                }
            }
        }
        let mut sorted = Vec::new();
        let words = sorted_initial_ram(initial, &mut sorted);
        if !can_cache {
            return RamInitial::stage(ctx, id, words, address_bits);
        }
        let digest = prepared
            .and_then(|digest| digest.for_input(initial))
            .unwrap_or_else(|| hash_initial_ram(words));
        if let Some(cached) = slot.as_mut() {
            if cached.id == id
                && cached.address_bits == address_bits
                && cached.len == words.len()
                && cached.digest == digest
            {
                if let InitialRam::Shared(shared) = initial {
                    cached.shared = Some(Arc::downgrade(shared));
                }
                return Ok(RamInitial::from_cached(cached.table.clone(), address_bits));
            }
            *slot = None;
        }
        let staged = RamInitial::stage(ctx, id, words, address_bits)?;
        *slot = Some(CachedRamInitial {
            id,
            address_bits,
            len: words.len(),
            shared: match initial {
                InitialRam::Shared(shared) => Some(Arc::downgrade(shared)),
                InitialRam::Host(_) | InitialRam::Split { .. } => None,
            },
            digest,
            table: staged.table().clone(),
        });
        Ok(staged)
    }

    /// Stages `initial` directly without caching when no session stream cache is active.
    pub(crate) fn stage_ram_initial(
        ctx: &ProofContext,
        id: TableId<F128>,
        address_bits: usize,
        initial: InitialRam<'_>,
    ) -> Result<RamInitial, InputError> {
        let mut sorted = Vec::new();
        let words = sorted_initial_ram(initial, &mut sorted);
        RamInitial::stage(ctx, id, words, address_bits)
    }
}

fn sorted_initial_ram<'a>(
    initial: InitialRam<'a>,
    sorted: &'a mut Vec<(u64, u64)>,
) -> &'a [(u64, u64)] {
    match initial {
        InitialRam::Shared(words) => words.as_slice(),
        InitialRam::Host(_) | InitialRam::Split { .. } => {
            *sorted = initial.iter().copied().collect();
            sorted.sort_unstable_by_key(|&(address, _)| address);
            sorted.as_slice()
        }
    }
}

fn hash_initial_ram(words: &[(u64, u64)]) -> [u8; 32] {
    const CHUNK: usize = 8192;
    let hash_slice = |slice: &[(u64, u64)]| {
        let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
        for &(address, value) in slice {
            hash.update(address.to_le_bytes());
            hash.update(value.to_le_bytes());
        }
        hash.finalize()
    };
    if words.len() <= CHUNK {
        return hash_slice(words);
    }
    let digests: Vec<[u8; 32]> = words.par_chunks(CHUNK).map(hash_slice).collect();
    let mut hash = SuiteHasher::new(HashSuite::Sha3_256);
    hash.update(digests.as_flattened());
    hash.finalize()
}

#[derive(Debug, Default)]
pub(crate) struct StaticTable<T>(Mutex<Option<(Vec<u64>, DeviceTable<T>)>>);

impl<T: Clone> StaticTable<T> {
    pub(crate) fn get(
        &self,
        ctx: &ProofContext,
        id: TableId<T>,
        words: &[u64],
        upload: impl FnOnce(TableId<T>) -> Result<DeviceTable<T>, GpuError>,
    ) -> Result<DeviceTable<T>, GpuError> {
        let mut slot = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((prior, table)) = slot.as_ref() {
            if !table.ctx.same_context(ctx) || prior != words {
                return Err(OpError::ForeignTable.into());
            }
            return Ok(table.clone());
        }
        let table = upload(id)?.into_read_only();
        *slot = Some((words.to_vec(), table.clone()));
        Ok(table)
    }
}
