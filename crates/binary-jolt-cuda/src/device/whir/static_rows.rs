//! The image batch and the static opening read the same immutable table.

use std::sync::{Arc, Mutex};

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::commit::StaticProverState;
use binary_jolt_verifier::commitment::{Face, StaticGeometry};
use binary_jolt_verifier::whir::merkle::Digest;

use super::{
    lock, ArenaStream, FoldedWhirError, Span, StaticKey, WhirStream, WhirWorkspace, DIGEST_BYTES,
    STATIC_CODEWORD, STATIC_ROWS, STATIC_TREE,
};
use crate::device::{telemetry, ArenaPlan, ProofContext};

const MAX_DEVICE_STATIC_ENTRIES: usize = 8;

static DEVICE_STATIC_CACHE: Mutex<DeviceStaticStore> = Mutex::new(DeviceStaticStore::new());

/// Arena spans of the three immutable static WHIR regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StaticSpans {
    pub(super) rows: Span,
    pub(super) codeword: Span,
    pub(super) tree: Span,
}

/// Identifies one live device arena without holding an `Arc` or `Weak` to
/// `DeviceInner` (which would block `Device::replan`'s `Arc::get_mut`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DeviceArenaKey {
    device_ptr: usize,
    ordinal: i32,
    compute: usize,
    copy: usize,
    before_copy: usize,
    uploads: [usize; 2],
    arena_addr: usize,
    arena_capacity: u64,
    arena_generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StaticSentinel {
    pub(super) codeword_head: [u64; 2],
    pub(super) codeword_tail: [u64; 2],
}

#[derive(Clone, Debug)]
struct DeviceStaticEntry {
    device: DeviceArenaKey,
    spans: StaticSpans,
    key: StaticKey,
    sentinel: StaticSentinel,
}

#[derive(Debug)]
pub(super) struct DeviceStaticStore {
    entries: Vec<DeviceStaticEntry>,
}

impl DeviceStaticStore {
    const fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub(super) fn reconcile(&mut self, device: DeviceArenaKey, plan: &ArenaPlan) {
        self.entries.retain(|entry| {
            let same_slot = entry.device.device_ptr == device.device_ptr
                || entry.device.arena_addr == device.arena_addr;
            !same_slot || (entry.device == device && plan_preserves_spans(plan, entry.spans))
        });
    }

    pub(super) fn record(
        &mut self,
        device: DeviceArenaKey,
        spans: StaticSpans,
        key: StaticKey,
        sentinel: StaticSentinel,
    ) {
        self.evict(device);
        if self.entries.len() >= MAX_DEVICE_STATIC_ENTRIES {
            let _ = self.entries.remove(0);
        }
        self.entries.push(DeviceStaticEntry {
            device,
            spans,
            key,
            sentinel,
        });
    }

    pub(super) fn lookup(
        &mut self,
        device: DeviceArenaKey,
        plan: &ArenaPlan,
        key: &StaticKey,
        rows_offset: u64,
        rows_bytes: u64,
        exact_spans: Option<StaticSpans>,
    ) -> Option<(StaticSpans, StaticSentinel)> {
        self.reconcile(device, plan);
        let index = self
            .entries
            .iter()
            .position(|entry| entry.device == device)?;
        let matches = {
            let entry = &self.entries[index];
            entry.key == *key
                && entry.spans.rows.offset == rows_offset
                && entry.spans.rows.bytes == rows_bytes
                && exact_spans.is_none_or(|spans| entry.spans == spans)
        };
        if !matches {
            let _ = self.entries.remove(index);
            return None;
        }
        let entry = &self.entries[index];
        Some((entry.spans, entry.sentinel))
    }

    pub(super) fn evict(&mut self, device: DeviceArenaKey) {
        self.entries.retain(|entry| {
            entry.device.device_ptr != device.device_ptr
                && entry.device.arena_addr != device.arena_addr
        });
    }
}

fn plan_preserves_spans(plan: &ArenaPlan, spans: StaticSpans) -> bool {
    let preserves = |name: &str, expected: Span| {
        plan.regions().iter().any(|&(region, offset)| {
            region.name == name
                && region.first == 0
                && region.last == u32::MAX
                && offset == expected.offset
                && region.bytes >= expected.bytes
        })
    };
    preserves(STATIC_ROWS, spans.rows)
        && preserves(STATIC_CODEWORD, spans.codeword)
        && preserves(STATIC_TREE, spans.tree)
}

fn arena_generation(ctx: &ProofContext) -> u64 {
    if cfg!(feature = "cuda") {
        #[cfg(feature = "cuda")]
        return ctx.device().arena_generation();
    }
    let _ = ctx;
    0
}

fn context_device_key(ctx: Option<&ProofContext>) -> Option<DeviceArenaKey> {
    let ctx = ctx?;
    let device = ctx.device();
    let arena_addr = device.arena.addr();
    (arena_addr != 0).then(|| DeviceArenaKey {
        device_ptr: std::ptr::from_ref(device) as usize,
        ordinal: device.ordinal,
        compute: device.compute.addr(),
        copy: device.copy.addr(),
        before_copy: device.before_copy.addr(),
        uploads: [device.uploads[0].host.addr(), device.uploads[1].host.addr()],
        arena_addr,
        arena_capacity: ctx.arena_capacity(),
        arena_generation: arena_generation(ctx),
    })
}

fn verify_device_static(
    stream: &dyn WhirStream,
    spans: StaticSpans,
    key: &StaticKey,
    sentinel: StaticSentinel,
    rows: &[BitsRow],
) -> Result<bool, FoldedWhirError> {
    let (Some(first_row), Some(last_row)) = (rows.first(), rows.last()) else {
        return Ok(false);
    };
    if spans.rows.bytes != size_of_val(rows) as u64
        || spans.codeword.bytes < 16
        || spans.tree.bytes < DIGEST_BYTES
    {
        return Ok(false);
    }
    let mut root = [0_u64; 4];
    let mut codeword_head = [0_u64; 2];
    let mut codeword_tail = [0_u64; 2];
    let mut row_head = [0_u64; 4];
    let mut row_tail = [0_u64; 4];
    stream.download_many(&mut [
        (spans.tree.end() - DIGEST_BYTES, &mut root),
        (spans.codeword.offset, &mut codeword_head),
        (spans.codeword.end() - 16, &mut codeword_tail),
        (spans.rows.offset, &mut row_head),
        (spans.rows.end() - 32, &mut row_tail),
    ])?;
    Ok(root.map(u64::to_le_bytes).as_flattened() == key.root
        && codeword_head == sentinel.codeword_head
        && codeword_tail == sentinel.codeword_tail
        && row_head == *first_row
        && row_tail == *last_row)
}

#[derive(Debug)]
pub(super) enum StaticCache {
    Staged(StaticKey),
    Authenticated(StaticKey),
}

impl StaticCache {
    /// Evicts any cross-context entry for `ctx`'s device whose spans are not
    /// preserved across this plan, so an intervening chunk cannot leave stale
    /// offsets eligible for later reuse.
    pub(super) fn reconcile_plan(ctx: &ProofContext) {
        if let Some(device) = context_device_key(Some(ctx)) {
            lock(&DEVICE_STATIC_CACHE).reconcile(device, &ctx.device().plan);
        }
    }

    pub(super) fn evict_context(ctx: Option<&ProofContext>) {
        if let Some(device) = context_device_key(ctx) {
            lock(&DEVICE_STATIC_CACHE).evict(device);
        }
    }

    pub(super) fn try_reuse(
        cache: &mut Option<Self>,
        stream: &dyn WhirStream,
        plan: &ArenaPlan,
        key: &StaticKey,
        rows: &[BitsRow],
        rows_offset: u64,
        exact_spans: Option<StaticSpans>,
    ) -> Result<bool, FoldedWhirError> {
        if cache.is_some() {
            return Ok(false);
        }
        let Some(device) = context_device_key(stream.context()) else {
            return Ok(false);
        };
        let rows_bytes = size_of_val(rows) as u64;
        let found = lock(&DEVICE_STATIC_CACHE).lookup(
            device,
            plan,
            key,
            rows_offset,
            rows_bytes,
            exact_spans,
        );
        let Some((spans, sentinel)) = found else {
            return Ok(false);
        };
        if verify_device_static(stream, spans, key, sentinel, rows)? {
            *cache = Some(Self::Authenticated(key.clone()));
            Ok(true)
        } else {
            lock(&DEVICE_STATIC_CACHE).evict(device);
            Ok(false)
        }
    }

    pub(super) fn record_authenticated(
        stream: &dyn WhirStream,
        spans: StaticSpans,
        key: &StaticKey,
    ) -> Result<(), FoldedWhirError> {
        let Some(ctx) = stream.context() else {
            return Ok(());
        };
        let Some(device) = context_device_key(Some(ctx)) else {
            return Ok(());
        };
        if !plan_preserves_spans(&ctx.device().plan, spans) || spans.codeword.bytes < 16 {
            lock(&DEVICE_STATIC_CACHE).evict(device);
            return Ok(());
        }
        let mut codeword_head = [0_u64; 2];
        let mut codeword_tail = [0_u64; 2];
        stream.download_many(&mut [
            (spans.codeword.offset, &mut codeword_head),
            (spans.codeword.end() - 16, &mut codeword_tail),
        ])?;
        lock(&DEVICE_STATIC_CACHE).record(
            device,
            spans,
            key.clone(),
            StaticSentinel {
                codeword_head,
                codeword_tail,
            },
        );
        Ok(())
    }

    pub(super) fn stage(
        cache: &mut Option<Self>,
        stream: &dyn WhirStream,
        offset: u64,
        key: &StaticKey,
        rows: &[BitsRow],
    ) -> Result<(), FoldedWhirError> {
        match cache {
            Some(Self::Staged(held) | Self::Authenticated(held)) if held != key => {
                Err(FoldedWhirError::Binding)
            }
            Some(_) => Ok(()),
            None => {
                stream.upload(offset, rows.as_flattened())?;
                if stream.context().is_some() {
                    telemetry::static_rows_h2d(size_of_val(rows) as u64);
                }
                *cache = Some(Self::Staged(key.clone()));
                Ok(())
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct StaticRows {
    key: StaticKey,
    rows: Arc<Vec<BitsRow>>,
}

/// A read-only image span. The static row region is reserved for the full
/// lifetime of this context and only its compute stream reads the span.
pub(crate) struct ImageFace<'a> {
    ctx: &'a ProofContext,
    address: u64,
    words: usize,
}

impl ImageFace<'_> {
    pub(crate) fn address(&self, ctx: &ProofContext, words: usize) -> Option<u64> {
        (ctx.same_context(self.ctx) && words == self.words).then_some(self.address)
    }
}

impl StaticRows {
    pub(crate) fn new(
        geometry: StaticGeometry,
        rows: &Arc<Vec<BitsRow>>,
        state: &StaticProverState,
    ) -> Option<Self> {
        if geometry != state.geometry() || !std::ptr::eq(rows.as_slice(), state.rows()) {
            return None;
        }
        Some(Self {
            key: StaticKey {
                geometry,
                suite: state.hash_suite(),
                root: state.root(),
            },
            rows: Arc::clone(rows),
        })
    }

    pub(crate) fn image(&self) -> &[u64] {
        let start = self.key.geometry.face_offset(Face::Image);
        let words = 1 << self.key.geometry.log_image_words();
        &self.rows[start..].as_flattened()[..words]
    }

    pub(crate) fn borrow_image<'a>(
        &self,
        ctx: &'a ProofContext,
        digest: Digest,
    ) -> Result<Option<ImageFace<'a>>, FoldedWhirError> {
        let Some(start) = self.stage_image(
            &ArenaStream(ctx.clone()),
            &ctx.device().plan,
            ctx.whir_workspace(),
            digest,
        )?
        else {
            return Ok(None);
        };
        let image = self.image();
        let address = ctx.arena_address(start, size_of_val(image))?.addr() as u64;
        Ok(Some(ImageFace {
            ctx,
            address,
            words: image.len(),
        }))
    }

    pub(super) fn stage_image(
        &self,
        stream: &dyn WhirStream,
        plan: &ArenaPlan,
        workspace: &WhirWorkspace,
        digest: Digest,
    ) -> Result<Option<u64>, FoldedWhirError> {
        let Some(&(region, offset)) = plan
            .regions()
            .iter()
            .find(|(region, _)| region.name == STATIC_ROWS)
        else {
            if let Some(ctx) = stream.context() {
                StaticCache::reconcile_plan(ctx);
            }
            return Ok(None);
        };
        if workspace
            .program
            .get()
            .is_some_and(|(bound, key)| *bound != digest || *key != self.key)
            || region.bytes < size_of_val(self.rows.as_slice()) as u64
        {
            return Err(FoldedWhirError::Binding);
        }
        let mut cache = lock(&workspace.static_cache);
        let _ = StaticCache::try_reuse(
            &mut cache, stream, plan, &self.key, &self.rows, offset, None,
        )?;
        StaticCache::stage(&mut cache, stream, offset, &self.key, &self.rows)?;
        let face = self.key.geometry.face_offset(Face::Image);
        Ok(Some(offset + (face * size_of::<BitsRow>()) as u64))
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        reason = "static cache tests construct valid plans and in-memory streams"
    )]

    use super::super::ArenaLaunch;
    use super::*;
    use crate::device::plan::{PlanBuilder, Region, ALIGN};
    use crate::device::GpuError;
    use binary_jolt_verifier::HashSuite;

    struct MemoryStream(Vec<u64>);

    impl WhirStream for MemoryStream {
        fn upload(&self, _: u64, _: &[u64]) -> Result<(), GpuError> {
            Ok(())
        }
        fn download(&self, offset: u64, words: &mut [u64]) -> Result<(), GpuError> {
            let start = offset as usize / 8;
            words.copy_from_slice(&self.0[start..start + words.len()]);
            Ok(())
        }
        fn zero(&self, _: u64, _: u64) -> Result<(), GpuError> {
            Ok(())
        }
        fn launch(&self, _: &ArenaLaunch) -> Result<(), GpuError> {
            Ok(())
        }
    }

    fn static_plan(with_statics: bool, extra_rows: u64) -> (ArenaPlan, Option<StaticSpans>) {
        let builder = PlanBuilder::new();
        let regions = if with_statics {
            vec![
                Region {
                    name: STATIC_ROWS,
                    bytes: 4 * ALIGN + extra_rows,
                    first: 0,
                    last: u32::MAX,
                    estimated: false,
                },
                Region {
                    name: STATIC_CODEWORD,
                    bytes: 8 * ALIGN,
                    first: 0,
                    last: u32::MAX,
                    estimated: false,
                },
                Region {
                    name: STATIC_TREE,
                    bytes: 2 * ALIGN,
                    first: 0,
                    last: u32::MAX,
                    estimated: false,
                },
            ]
        } else {
            Vec::new()
        };
        let plan = builder.finish(regions, 0, [0; 3]).unwrap();
        let spans = with_statics.then(|| {
            let span = |name: &str| {
                let &(r, offset) = plan.regions().iter().find(|(r, _)| r.name == name).unwrap();
                Span {
                    offset,
                    bytes: r.bytes,
                }
            };
            StaticSpans {
                rows: span(STATIC_ROWS),
                codeword: span(STATIC_CODEWORD),
                tree: span(STATIC_TREE),
            }
        });
        (plan, spans)
    }

    // keep: (b) static WHIR cache reuses intact spans across chunks and evicts on replan, generation, or sentinel drift
    #[test]
    fn device_static_store_reuses_and_evicts_on_replan_generation_and_drift() {
        let (plan, spans) = static_plan(true, 0);
        let spans = spans.unwrap();
        let device = DeviceArenaKey {
            device_ptr: 0x1000,
            ordinal: 0,
            compute: 0x2000,
            copy: 0x3000,
            before_copy: 0x4000,
            uploads: [0x5000, 0x6000],
            arena_addr: 0x1_0000,
            arena_capacity: plan.bytes(),
            arena_generation: 1,
        };
        let key = StaticKey {
            geometry: StaticGeometry::new(2, 2).unwrap(),
            suite: HashSuite::Sha3_256,
            root: [0x5a; 32],
        };
        let sentinel = StaticSentinel {
            codeword_head: [11, 22],
            codeword_tail: [33, 44],
        };

        let mut store = DeviceStaticStore::new();
        store.record(device, spans, key.clone(), sentinel);
        assert_eq!(
            store.lookup(
                device,
                &plan,
                &key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            ),
            Some((spans, sentinel))
        );

        let mut bumped = device;
        bumped.arena_generation = 2;
        assert!(store
            .lookup(
                bumped,
                &plan,
                &key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            )
            .is_none());
        assert!(store
            .lookup(
                device,
                &plan,
                &key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            )
            .is_none());

        store.record(device, spans, key.clone(), sentinel);
        let (no_static, _) = static_plan(false, 0);
        store.reconcile(device, &no_static);
        assert!(store
            .lookup(
                device,
                &plan,
                &key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            )
            .is_none());

        store.record(device, spans, key.clone(), sentinel);
        let (shifted, _) = static_plan(true, ALIGN);
        assert!(store
            .lookup(
                device,
                &shifted,
                &key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            )
            .is_none());

        store.record(device, spans, key.clone(), sentinel);
        let mut other_key = key.clone();
        other_key.root[0] ^= 1;
        assert!(store
            .lookup(
                device,
                &plan,
                &other_key,
                spans.rows.offset,
                spans.rows.bytes,
                Some(spans)
            )
            .is_none());

        let mut mem = vec![0_u64; plan.bytes() as usize / 8];
        let rows: Vec<BitsRow> = (0..(spans.rows.bytes as usize / 32))
            .map(|i| [i as u64 + 1, 2, 3, 4])
            .collect();
        let write = |buf: &mut [u64], offset: u64, src: &[u64]| {
            let start = offset as usize / 8;
            buf[start..start + src.len()].copy_from_slice(src);
        };
        let root_words = [u64::from_le_bytes([0x5a; 8]); 4];
        write(&mut mem, spans.tree.end() - DIGEST_BYTES, &root_words);
        write(&mut mem, spans.codeword.offset, &sentinel.codeword_head);
        write(&mut mem, spans.codeword.end() - 16, &sentinel.codeword_tail);
        write(&mut mem, spans.rows.offset, &rows[0]);
        write(&mut mem, spans.rows.end() - 32, rows.last().unwrap());

        assert!(
            verify_device_static(&MemoryStream(mem.clone()), spans, &key, sentinel, &rows).unwrap()
        );
        mem[(spans.codeword.end() - 16) as usize / 8] ^= 1;
        assert!(!verify_device_static(&MemoryStream(mem), spans, &key, sentinel, &rows).unwrap());
    }
}
