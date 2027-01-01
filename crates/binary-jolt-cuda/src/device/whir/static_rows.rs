//! The image batch and the static opening read the same immutable table.

use std::sync::{Arc, Weak};

use binary_jolt_arith::BitsRow;
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_pcs::commit::StaticProverState;
use binary_jolt_verifier::commitment::{Face, StaticGeometry};
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::whir::merkle::Digest;
use jolt_field::F128;

use super::layout::OracleLayout;
use super::levels::{encode_launches, EncodeAt};
use super::{
    lock, Bank, FoldedWhirError, Span, StaticKey, Stream, WhirArena, WhirWorkspace, DIGEST_BYTES,
    STATIC_CODEWORD, STATIC_ROWS, STATIC_TREE,
};
use crate::device::plan::SCRATCH_PARTIALS;
use crate::device::{telemetry, ArenaPlan, Device, DeviceTable, GpuError, ProofContext, Shape};

/// Arena spans of the three immutable static WHIR regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::device) struct StaticSpans {
    pub(super) rows: Span,
    pub(super) codeword: Span,
    pub(super) tree: Span,
}

impl StaticSpans {
    pub(super) fn commit(
        self,
        stream: &Stream,
        layout: &OracleLayout,
        scratch: Span,
        bases: &[u64],
    ) -> Result<Digest, FoldedWhirError> {
        let (message_log, _, lanes_log) = layout.logs();
        let at = EncodeAt {
            message: self.rows.offset,
            codeword: self.codeword.offset,
            tree: self.tree.offset,
            bases: scratch.offset,
            leaf_words: 2 << lanes_log,
        };
        let launches = encode_launches(layout, &at, layout.forward_passes())?;
        WhirArena::admit_launches(&launches, message_log, |bank| match bank {
            Bank::Rows => Some(self.rows),
            Bank::Codeword => Some(self.codeword),
            Bank::Tree => Some(self.tree),
            Bank::Scratch => Some(scratch),
            _ => None,
        })?;
        stream.upload(scratch.offset, bases)?;
        stream.launch_all(&launches)?;
        let mut root = [0; 4];
        stream.download(self.tree.end() - DIGEST_BYTES, &mut root)?;
        let mut digest = [0; 32];
        digest.copy_from_slice(root.map(u64::to_le_bytes).as_flattened());
        Ok(digest)
    }
}

/// Derives a program root when no prebuilt key was supplied. The proof arena
/// independently authenticates the rows against this root on first use.
pub fn static_program_root(
    ordinal: usize,
    geometry: StaticGeometry,
    suite: HashSuite,
    rows: &[BitsRow],
) -> Result<Digest, FoldedWhirError> {
    let _span =
        tracing::info_span!("cuda.whir.static_program_root", bytes = size_of_val(rows)).entered();
    let commit = CheckedCommitShape::static_oracle(geometry, 0)
        .map_err(|_| FoldedWhirError::Geometry)?
        .with_hash_suite(suite);
    let expected = WhirArena::row_count(&commit)?;
    if rows.len() != expected {
        return Err(FoldedWhirError::Rows {
            rows: rows.len(),
            expected,
        });
    }
    let layout = OracleLayout::new(commit.plan(), commit.codeword_len(), commit.node_count())
        .map_err(|_| FoldedWhirError::Geometry)?;
    let bases = layout
        .base_limbs(
            &commit
                .layer_bases()
                .map_err(|_| FoldedWhirError::Geometry)?,
        )
        .map_err(|_| FoldedWhirError::Geometry)?;
    let mut shape = Shape::tables_only(geometry.log_rows() as u32);
    let message = shape
        .table::<BitsRow>(expected, 0..=u32::MAX)
        .map_err(|_| FoldedWhirError::Geometry)?;
    let codeword = shape
        .table::<F128>(commit.codeword_len(), 0..=u32::MAX)
        .map_err(|_| FoldedWhirError::Geometry)?;
    let tree = shape
        .table::<[u64; 4]>(commit.node_count(), 0..=u32::MAX)
        .map_err(|_| FoldedWhirError::Geometry)?;
    let device = Device::new(ordinal, &shape)?;
    let stream = Stream::Arena(device.begin()?);
    let ctx = stream.context();
    let message = ctx.reserve(message, expected)?;
    let codeword = ctx.reserve(codeword, commit.codeword_len())?;
    let tree = ctx.reserve(tree, commit.node_count())?;
    let spans = StaticSpans {
        rows: table_span(&message),
        codeword: table_span(&codeword),
        tree: table_span(&tree),
    };
    ctx.stage_with(&message, expected, |first, slot: &mut [BitsRow]| {
        slot.copy_from_slice(&rows[first..first + slot.len()]);
        Ok::<_, GpuError>(())
    })?;
    let scratch = Span {
        offset: 0,
        bytes: SCRATCH_PARTIALS * 16,
    };
    let root = spans.commit(&stream, &layout, scratch, &bases)?;
    drop((message, codeword, tree, stream));
    device.finish_idle()?;
    Ok(root)
}

fn table_span<T>(table: &DeviceTable<T>) -> Span {
    Span {
        offset: (table.lease.address() - table.ctx.device().arena.addr()) as u64,
        bytes: (table.len() * size_of::<T>()) as u64,
    }
}

/// Authenticated static WHIR table resident on a parked [`DeviceInner`](crate::device::DeviceInner).
#[derive(Clone, Debug)]
pub(in crate::device) struct AuthenticatedStatic {
    rows: Weak<Vec<BitsRow>>,
    pub(in crate::device) spans: StaticSpans,
    pub(super) key: StaticKey,
}

pub(in crate::device) fn plan_preserves_spans(plan: &ArenaPlan, spans: StaticSpans) -> bool {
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

#[derive(Debug)]
pub(super) enum StaticCache {
    Staged(StaticKey, Weak<Vec<BitsRow>>),
    Authenticated(StaticKey, Weak<Vec<BitsRow>>),
}

impl StaticCache {
    /// Clears any cached static table on `ctx`'s parked device whose spans are
    /// not preserved across the active plan.
    pub(super) fn reconcile_plan(ctx: &ProofContext) {
        ctx.device().reconcile_static_whir(&ctx.device().plan);
    }

    pub(super) fn invalidate_context(ctx: &ProofContext) {
        ctx.device().invalidate_static_whir();
    }

    pub(super) fn try_reuse(
        cache: &mut Option<Self>,
        stream: &Stream,
        plan: &ArenaPlan,
        key: &StaticKey,
        rows: &Arc<Vec<BitsRow>>,
        rows_offset: u64,
        exact_spans: Option<StaticSpans>,
    ) -> bool {
        if cache.is_some() {
            return false;
        }
        let device = stream.context().device();
        if device.arena.is_null() {
            return false;
        }
        let rows_bytes = size_of_val(rows.as_slice()) as u64;
        let mut slot = lock(&device.static_whir);
        let Some(entry) = slot.as_ref() else {
            return false;
        };
        let matches = plan_preserves_spans(plan, entry.spans)
            && entry.key == *key
            && entry.rows.ptr_eq(&Arc::downgrade(rows))
            && entry.spans.rows.offset == rows_offset
            && entry.spans.rows.bytes == rows_bytes
            && exact_spans.is_none_or(|spans| entry.spans == spans);
        if matches {
            *cache = Some(Self::Authenticated(key.clone(), entry.rows.clone()));
            true
        } else {
            *slot = None;
            false
        }
    }

    pub(super) fn record_authenticated(
        stream: &Stream,
        spans: StaticSpans,
        key: &StaticKey,
        rows: Weak<Vec<BitsRow>>,
    ) {
        let device = stream.context().device();
        if device.arena.is_null() || !plan_preserves_spans(&device.plan, spans) {
            device.invalidate_static_whir();
            return;
        }
        *lock(&device.static_whir) = Some(AuthenticatedStatic {
            spans,
            rows,
            key: key.clone(),
        });
    }

    pub(super) fn stage(
        cache: &mut Option<Self>,
        stream: &Stream,
        offset: u64,
        key: &StaticKey,
        rows: &Arc<Vec<BitsRow>>,
    ) -> Result<(), FoldedWhirError> {
        match cache {
            Some(Self::Staged(held, bound) | Self::Authenticated(held, bound))
                if held != key || !bound.ptr_eq(&Arc::downgrade(rows)) =>
            {
                Err(FoldedWhirError::Binding)
            }
            Some(_) => Ok(()),
            None => {
                Self::invalidate_context(stream.context());
                stream.upload(offset, rows.as_flattened())?;
                telemetry::static_rows_h2d(size_of_val(rows.as_slice()) as u64);
                *cache = Some(Self::Staged(key.clone(), Arc::downgrade(rows)));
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
            &Stream::Arena(ctx.clone()),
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
        stream: &Stream,
        plan: &ArenaPlan,
        workspace: &WhirWorkspace,
        digest: Digest,
    ) -> Result<Option<u64>, FoldedWhirError> {
        let Some(&(region, offset)) = plan
            .regions()
            .iter()
            .find(|(region, _)| region.name == STATIC_ROWS)
        else {
            StaticCache::reconcile_plan(stream.context());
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
        );
        StaticCache::stage(&mut cache, stream, offset, &self.key, &self.rows)?;
        let face = self.key.geometry.face_offset(Face::Image);
        Ok(Some(offset + (face * size_of::<BitsRow>()) as u64))
    }
}
