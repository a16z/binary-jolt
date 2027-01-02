//! The finalizer and the packing reduction of a private trace opening
//! (`specs/zk-whir.md`, "Checked equations and packing" and "Opening event
//! order", steps 1 and 2), the one program of the prover and the verifier.
//!
//! [`submit`] turns the residual's [`Opening`], whose stage obligations each
//! name their trace read, and the physical padding of level 0 into one ordered
//! list of equations `⟨R, bits⟩ + ⟨N, cells⟩ = target`, binds the targets and
//! draws one weight per equation. [`Joint::pack`] binds the packing messages
//! and draws `δ`, [`Packing::bind`] binds the square response, and
//! [`Packed::claim`] gives the weight vector on level 0 and the target `σ`
//! that the private opening proves from `η`. Each positive finalizer site
//! takes its nonce from the caller just before its draw.

#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]

use crate::residual::{Equation, Opening};
use binary_jolt_verifier::advice::MIN_LOG_WORDS;
use binary_jolt_verifier::domain::{ActivityRange, TraceRead};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::points::{
    add_row_entry, eq_index, reach, row_zeros, shifted_rows, shifted_sum, PointsError,
};
use binary_jolt_verifier::statement::PointerCells;
use binary_jolt_verifier::transcript::{absorb_new, absorb_tag, SessionTranscript};
use binary_jolt_verifier::whir::lanes::{
    advice_padding_runs, classes_start, padding_runs, single_shape_bits, source_padding_runs,
    FinalizerSites, PaddingRun,
};
use binary_jolt_verifier::whir::params::Schedule;
use binary_jolt_verifier::whir::verify::SourceWeight;
use binary_jolt_zk_common::residual::eq_table;
use binary_jolt_zk_common::rows::ObligationId;
use binary_jolt_zk_common::{AffineRow, PadIndex, ResidualVar, F128};
use std::ops::Range;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "a panic fails the test"
)]
mod tests;

const BITS: usize = 128;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// The bridge cells `t_1, …, t_127, r_b, b_b = r_b²` of a packing source.
pub const BRIDGE_CELLS: usize = BITS + 1;

#[derive(Debug, Error)]
pub enum OpeningError {
    #[error("the opening's equations differ from the plan's obligations and the residual suffix")]
    Order,
    #[error("a read has {0} column coordinates or weights, not 8 or 256")]
    Column(usize),
    #[error("a read has a {0}-variable row point, off the clear span or its static face")]
    Row(usize),
    #[error("a finalizer nonce misses its site's difficulty")]
    Grind,
    #[error("an equation names {0:?}, which is not a pad or a residual cell")]
    Coordinate(ResidualVar),
    #[error("a committed key's static table has {0} variables, below a join's 5")]
    StaticWidth(usize),
    #[error("the trace's level 0 folds {0} variables, not the static table's 3")]
    TraceWidth(usize),
    #[error("the private coordinates overrun the trace schedule")]
    Layout,
    #[error("level 0 carries {needed} fields, and the trace schedule carries {carry}")]
    Carry { needed: usize, carry: usize },
    #[error("packing message {0} has nonzero trace")]
    Trace(usize),
    #[error(transparent)]
    Transcript(#[from] BinaryJoltVerifierError),
}

/// The bits of the shape stream of a Single at `log_T` whose bytecode has
/// exponent `n_bc` and whose genesis has advice capacity `A` bytes: the
/// [`single_shape_bits`], then on an advised genesis the prefix column `z` of
/// `A` bits after the Classes range.
fn shape_bits(log_T: u32, n_bc: usize, A: u64) -> Option<u64> {
    single_shape_bits(log_T, n_bc)?.checked_add(A)
}

/// The cells of the shape stream of [`shape_bits`] followed by `integer` pad
/// bits and `m_activity` M activity bits (`specs/zk-whir.md`, "Public layout and one offset
/// function").
pub fn shape_cells(
    log_T: u32,
    n_bc: usize,
    A: u64,
    (integer, m_activity): (u64, u64),
) -> Option<usize> {
    let bits = shape_bits(log_T, n_bc, A)?
        .checked_add(integer)?
        .checked_add(m_activity)?;
    usize::try_from(bits.div_ceil(BITS as u64)).ok()
}

/// Where level 0 of a private trace holds what the opening weighs: `main`
/// cells, of which the clear trace of `2^t` cycles on each of its `2^sheets`
/// sheets fills the first `2^(t + sheets + 1)`, then the carried fields, which
/// are the shape cells of `shape_bits` bits whose Classes range starts at bit
/// `classes`, the `integer` pad bits after them and the `m_activity` bits after those, the
/// `private` pads and residual cells from `pads` on, and the bridge, all below
/// `prefix`; the `statics` cells of a joined static table after `prefix`; the
/// cells of an advised genesis's advice source of `advice` bytes after those;
/// the `2^mu` cells of a hiding BitZ auxiliary source of `bits` live bits after
/// those; and the finalizer's sites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coordinates {
    t: u32,
    sheets: u32,
    main: usize,
    shape_bits: u64,
    classes: u64,
    integer: u64,
    m_activity: u64,
    pads: usize,
    private: usize,
    prefix: usize,
    statics: usize,
    advice: u64,
    auxiliary: Option<(u32, u64)>,
    sites: FinalizerSites,
}

impl Coordinates {
    /// The coordinates of a Single at `log_T` on `2^sheets` committed sheets,
    /// with bytecode exponent `n_bc` and advice capacity `A` bytes on
    /// `schedule`, followed by `integer` pad bits and `m_activity` M activity bits, whose
    /// stages and residual take `private` pads and cells.
    pub fn new(
        schedule: &Schedule,
        (log_T, sheets, n_bc, A, integer, m_activity): (u32, u32, usize, u64, u64, u64),
        private: usize,
    ) -> Result<Self, OpeningError> {
        let lanes = schedule.private_level(0).ok().flatten();
        let lanes = lanes.ok_or(OpeningError::Layout)?;
        let sites = schedule.finalizer_sites().ok_or(OpeningError::Layout)?;
        let bits = |n: u32| 1usize.checked_shl(n);
        let main = lanes.main();
        let shape = shape_cells(log_T, n_bc, A, (integer, m_activity));
        let shape = shape.ok_or(OpeningError::Layout)?;
        let needed = (shape.checked_add(private))
            .and_then(|cells| cells.checked_add(BRIDGE_CELLS))
            .ok_or(OpeningError::Layout)?;
        let carry = lanes.carry();
        if needed > carry {
            return Err(OpeningError::Carry { needed, carry });
        }
        let at = (|| {
            let at = Self {
                t: log_T,
                sheets,
                main,
                shape_bits: shape_bits(log_T, n_bc, A)?,
                classes: classes_start(log_T, n_bc)?,
                integer,
                m_activity,
                pads: main.checked_add(shape)?,
                private,
                prefix: usize::try_from(lanes.prefix().get()).ok()?,
                statics: 0,
                advice: A,
                auxiliary: None,
                sites,
            };
            let clear = bits(log_T.checked_add(sheets)?.checked_add(1)?)?;
            let fits = A.div_ceil(16) <= at.advice_cells() as u64;
            (clear <= main && fits).then_some(at)
        })();
        at.ok_or(OpeningError::Layout)
    }

    /// The same coordinates with a static table of `cells` cells joined after
    /// the trace's weighed coefficients.
    pub fn with_statics(self, cells: usize) -> Self {
        Self {
            statics: cells,
            ..self
        }
    }

    /// The same coordinates with a hiding auxiliary source of `2^mu` cells, whose first
    /// `bits` bits are live, joined after the advice source.
    pub(crate) fn with_auxiliary(self, mu: u32, bits: u64) -> Self {
        Self {
            auxiliary: Some((mu, bits)),
            ..self
        }
    }

    /// The cells of the auxiliary source and where they start in the joint weights.
    fn auxiliary(&self) -> (usize, usize) {
        let start = self.prefix + self.statics + self.advice_cells();
        (start, self.auxiliary.map_or(0, |(mu, _)| 1 << mu))
    }

    /// The trace's weighed coefficients `N`, after which a joined static
    /// table's cells start.
    pub fn prefix(&self) -> usize {
        self.prefix
    }

    fn bridge(&self) -> usize {
        self.pads + self.private
    }

    /// The cells of the advice source, which a joined claim weighs after the static table's.
    fn advice_cells(&self) -> usize {
        if self.advice == 0 {
            0
        } else {
            1 << Schedule::ADVICE_MU
        }
    }

    /// The padding runs of level 0, then of an advice source, then of an auxiliary source,
    /// each with the cell at which its source starts in the joint weights and its site's
    /// difficulty. A joined source's runs take the advice sites.
    fn padding(&self) -> Result<Vec<(usize, PaddingRun, Option<GrindBits>)>, OpeningError> {
        let mu = self.main.trailing_zeros();
        let bits = (self.shape_bits.checked_add(self.integer))
            .and_then(|bits| bits.checked_add(self.m_activity));
        let trace = bits.and_then(|bits| padding_runs(self.t + self.sheets, mu, bits));
        let trace = trace.ok_or(OpeningError::Layout)?;
        let advice = match self.advice {
            0 => Some(Vec::new()),
            A => advice_padding_runs(A),
        };
        let advice = advice.ok_or(OpeningError::Layout)?;
        let trace = trace
            .into_iter()
            .map(|run| (0, run, self.sites.padding(&run, false)));
        let start = self.prefix + self.statics;
        let auxiliary = self
            .auxiliary
            .map(|(mu, bits)| source_padding_runs(bits, mu));
        let auxiliary = auxiliary.unwrap_or(Some(Vec::new()));
        let auxiliary = auxiliary.ok_or(OpeningError::Layout)?;
        let joined = |start| move |run| (start, run, self.sites.padding(&run, true));
        let advice = advice.into_iter().map(joined(start));
        let auxiliary = auxiliary.into_iter().map(joined(self.auxiliary().0));
        Ok(trace.chain(advice).chain(auxiliary).collect())
    }

    /// The square response `A = r_b + Σ_k δ_k t_k` of the bridge in level
    /// 0's `values`.
    pub fn response(&self, values: &[F128], delta: &[F128; BITS]) -> F128 {
        let (t, r_b) = bridge(values.get(self.bridge()..).unwrap_or_default());
        r_b + t.iter().zip(delta).map(|(t, d)| *t * *d).sum::<F128>()
    }

    /// The native terms and target of `row`, an affine row `b + ⟨a, p⟩ = 0`
    /// on the pads and residual cells.
    fn native(&self, row: &AffineRow<F128>) -> Result<Form, OpeningError> {
        let native = row
            .terms
            .iter()
            .map(|&(variable, coefficient)| match variable {
                ResidualVar::Pad(PadIndex(pad)) if pad < self.private => {
                    Ok((self.pads + pad, coefficient))
                }
                ResidualVar::Pad(_) | ResidualVar::Witness(_) => {
                    Err(OpeningError::Coordinate(variable))
                }
            });
        Ok(Form {
            native: native.collect::<Result<_, _>>()?,
            target: row.constant,
            ..Form::default()
        })
    }

    /// The shape-stream bit where the stall column `p` of `2^t` bits starts, after the
    /// Endpoint range and before the Classes range.
    fn stall(&self) -> Option<u64> {
        self.classes.checked_sub(1u64.checked_shl(self.t)?)
    }

    /// The level-0 bit of bit `start` of the Classes range, whose `len` bits
    /// from there lie in the shape stream before the advice.
    /// The first bit in the level of `len` bits of the M activity range from rank `start`.
    fn m_activity_bit(&self, start: u64, len: u64) -> Option<u64> {
        if start.checked_add(len)? > self.m_activity {
            return None;
        }
        let first = self
            .shape_bits
            .checked_add(self.integer)?
            .checked_add(start)?;
        first.checked_add((self.main as u64).checked_mul(BITS as u64)?)
    }

    fn classes_bit(&self, start: u64, len: u64) -> Option<u64> {
        let first = self.classes.checked_add(start)?;
        if first.checked_add(len)? > self.shape_bits.checked_sub(self.advice)? {
            return None;
        }
        first.checked_add((self.main as u64).checked_mul(BITS as u64)?)
    }

    /// The terms of `read` on the clear span, the shape stream or a static face, and
    /// the public constant that its substitutions move to the target.
    fn read(&self, read: &TraceRead) -> Result<Form, OpeningError> {
        let mut form = Form::default();
        let fits = |point: &[F128], len: u64| {
            let size = u32::try_from(point.len())
                .ok()
                .and_then(|n| 1u64.checked_shl(n));
            size.is_some_and(|size| len <= size)
        };
        match read {
            TraceRead::Columns {
                row_point,
                column_point,
            } => {
                let rows = Self::span(row_point, self.t + self.sheets)?;
                form.bits.push(tensor(0, rows, column_point)?);
            }
            TraceRead::Increment { point } => {
                let mut weights = [ZERO; BITS];
                let low = weights.iter_mut().take(64).enumerate();
                low.for_each(|(b, bit)| *bit = F128::from_raw(1 << b));
                let point = [&[ZERO][..], Self::span(point, self.t)?].concat();
                form.bits.push(term(0, point, weights)?);
            }
            // The Endpoint range opens the shape stream, before `p`.
            TraceRead::Endpoint { bit } => {
                let first = (self.main as u64).checked_mul(BITS as u64);
                let first = first.and_then(|main| main.checked_add(*bit));
                let first = first.filter(|_| self.stall().is_some_and(|end| *bit < end));
                form.bit(first.ok_or(OpeningError::Layout)?, ONE);
            }
            // Single's coordinates hold the one cycle column `p`.
            TraceRead::Cycle {
                column: 0,
                point,
                shift,
            } => {
                let point = Self::span(point, self.t)?;
                form.target = self.run(point, self.stall(), *shift, ONE, &mut form)?;
            }
            TraceRead::Prefix { point, shift } => {
                if 1u64.checked_shl(point.len() as u32) != Some(self.advice) {
                    return Err(OpeningError::Row(point.len()));
                }
                let first = self.shape_bits.checked_sub(self.advice);
                form.target = self.run(point, first, *shift, ZERO, &mut form)?;
            }
            TraceRead::Advice {
                row_point,
                column_point,
            } => {
                // A row holds 32 advice bytes, and the reduction's rows span at least
                // `2^MIN_LOG_WORDS` words.
                let bytes = 1u64.checked_shl(row_point.len() as u32 + 5);
                if bytes != Some(self.advice.max(8 << MIN_LOG_WORDS)) {
                    return Err(OpeningError::Row(row_point.len()));
                }
                let start = self.prefix + self.statics;
                form.bits.push(tensor(start, row_point, column_point)?);
            }
            TraceRead::Auxiliary {
                row_point,
                column_point,
            } => {
                // Two cells hold a row; the source holds the reduction's rows.
                let (start, cells) = self.auxiliary();
                let rows = 1usize.checked_shl(row_point.len() as u32);
                if rows.is_none_or(|rows| rows > cells / 2) {
                    return Err(OpeningError::Row(row_point.len()));
                }
                form.bits.push(tensor(start, row_point, column_point)?);
            }
            TraceRead::AdviceBytes { point } => {
                if 1u64.checked_shl(point.len() as u32) != Some(self.advice) {
                    return Err(OpeningError::Row(point.len()));
                }
                // Byte `16·cell + q` holds bits `8q..8q + 8` of its cell on the raw basis; a
                // capacity below 16 bytes fills part of one cell.
                let (low, high) = point.split_at(point.len().min(4));
                let mut low = low.to_vec();
                low.resize(4, ZERO);
                let mut weights = [ZERO; BITS];
                for (q, weight) in eq_table(&low).into_iter().enumerate() {
                    let byte = weights.iter_mut().skip(8 * q).take(8).enumerate();
                    byte.for_each(|(b, bit)| *bit = weight * F128::from_raw(1 << b));
                }
                let start = self.prefix + self.statics;
                form.bits.push(term(start, high.to_vec(), weights)?);
            }
            TraceRead::Cycle { .. } => return Err(OpeningError::Layout),
            TraceRead::Activity { range, runs } => {
                for (start, point, scale) in runs {
                    let len = u32::try_from(point.len())
                        .ok()
                        .and_then(|n| 1u64.checked_shl(n));
                    let first = len.and_then(|len| match range {
                        ActivityRange::Classes => self.classes_bit(*start, len),
                        ActivityRange::IntegerM => self.m_activity_bit(*start, len),
                    });
                    let (first, len) = first.zip(len).ok_or(OpeningError::Layout)?;
                    form.stream(first, len, point, *scale)?;
                }
            }
            TraceRead::Classes {
                start,
                len,
                point,
                shift,
                breaks,
            } => {
                let Some(first) = self.classes_bit(*start, *len) else {
                    return Err(OpeningError::Layout);
                };
                if !fits(point, *len) {
                    return Err(OpeningError::Layout);
                }
                let after = first + u64::from(*shift);
                form.stream(after, len.saturating_sub(u64::from(*shift)), point, ONE)?;
                // A shifted read drops the bit at each break by adding it again.
                for &at in breaks.iter().filter(|_| *shift) {
                    let before = at.checked_sub(1).filter(|_| at < *len);
                    let before = before.and_then(|before| usize::try_from(before).ok());
                    let before = before.ok_or(OpeningError::Layout)?;
                    let scale = eq_index(point, before).map_err(|_| OpeningError::Layout)?;
                    form.bit(first + at, scale);
                }
            }
            TraceRead::Pointer {
                cells,
                len,
                point,
                bit,
                shift,
            } => {
                let rows = 1u64.checked_shl(self.t + self.sheets);
                let rows = rows.ok_or(OpeningError::Layout)?;
                if *bit >= 64 || !fits(point, *len) || !cells.covers(*len, (2 * BITS, rows)) {
                    return Err(OpeningError::Layout);
                }
                let mut scales = vec![ZERO; *bit + 1];
                scales.iter_mut().skip(*bit).for_each(|scale| *scale = ONE);
                form.pointers.push(Pointer {
                    cells: Arc::clone(cells),
                    ranks: len.saturating_sub(u64::from(*shift)),
                    point: point.clone(),
                    shift: *shift,
                    scales,
                });
            }
            TraceRead::Integer { weights } => {
                if weights.len() as u64 != self.integer {
                    return Err(OpeningError::Layout);
                }
                let first = (self.main as u64).checked_mul(BITS as u64);
                let first = first.and_then(|main| main.checked_add(self.shape_bits));
                let first = first.ok_or(OpeningError::Layout)?;
                for (bit, &weight) in (first..).zip(weights) {
                    form.bit(bit, weight);
                }
            }
            TraceRead::Face {
                start,
                row_point,
                weights,
            } => {
                let cells = u32::try_from(row_point.len() + 1).ok();
                let cells = cells.and_then(|n| 1usize.checked_shl(n));
                let first = start
                    .checked_mul(2)
                    .and_then(|c| c.checked_add(self.prefix));
                let end = first
                    .zip(cells)
                    .and_then(|(first, cells)| first.checked_add(cells));
                let inside = end.is_some_and(|end| end <= self.prefix + self.statics);
                let first = first.filter(|_| inside);
                let first = first.ok_or(OpeningError::Row(row_point.len()))?;
                // Half `h` of a row holds columns `128h..128h + 128` in cell `2i + h`.
                let half = |h: usize, c: F128| {
                    let bits = weights.get(h * BITS..)?.first_chunk().copied()?;
                    term(first, [&[c][..], row_point].concat(), bits).ok()
                };
                let halves = half(0, ZERO).zip(half(1, ONE));
                let halves = halves.filter(|_| weights.len() == 2 * BITS);
                let (low, high) = halves.ok_or(OpeningError::Column(weights.len()))?;
                form.bits.extend([low, high]);
            }
        }
        Ok(form)
    }

    fn span(point: &[F128], log_rows: u32) -> Result<&[F128], OpeningError> {
        let rows = point.len();
        if u32::try_from(rows).ok() != Some(log_rows) {
            return Err(OpeningError::Row(rows));
        }
        Ok(point)
    }

    /// Adds the read `Σ_i eq(r, i) c_(i + shift)` of a shape stream column `c` of
    /// `2^|r|` bits from bit `first` to `form`, with `c` past its end equal to `past`:
    /// the stall column `p`, past which `p_T = 1`, or the prefix column `z`, past which
    /// `z_A = 0`. A shifted read weighs the bits after `first` and returns
    /// `eq(r, last)·past`, which moves to the target.
    fn run(
        &self,
        point: &[F128],
        first: Option<u64>,
        shift: bool,
        past: F128,
        form: &mut Form,
    ) -> Result<F128, OpeningError> {
        let rows = 1u64.checked_shl(point.len() as u32);
        let main = (self.main as u64).checked_mul(BITS as u64);
        let first = first
            .zip(main)
            .and_then(|(first, main)| first.checked_add(main));
        let (first, rows) = first.zip(rows).ok_or(OpeningError::Layout)?;
        let shift = u64::from(shift);
        form.stream(first + shift, rows - shift, point, ONE)?;
        let last: F128 = point.iter().product();
        Ok(if shift == 1 { last * past } else { ZERO })
    }
}

/// Weight `eq(point, x)·weight` on cell `start + x` for `x < len ≤ 2^|point|`: a bit
/// term weighs bit `j` of the cell by `weight[j]`, a native term the cell itself.
#[derive(Clone)]
struct Term<W> {
    start: usize,
    point: Vec<F128>,
    len: usize,
    weight: W,
}

/// The term on the `2^|point|` cells from `start`.
fn term<W>(start: usize, point: Vec<F128>, weight: W) -> Result<Term<W>, OpeningError> {
    let len = u32::try_from(point.len()).ok();
    let len = len.and_then(|n| 1usize.checked_shl(n));
    Ok(Term {
        start,
        len: len.ok_or(OpeningError::Layout)?,
        point,
        weight,
    })
}

#[derive(Default)]
struct Form {
    bits: Vec<Term<[F128; BITS]>>,
    /// Weights `(cell, j, weight)` on single bits.
    entries: Vec<(usize, usize, F128)>,
    native: Vec<(usize, F128)>,
    runs: Vec<Term<F128>>,
    pointers: Vec<Pointer>,
    target: F128,
}

/// The indicators of ranks `shift..shift + ranks` of `cells`: those of rank `shift + i`
/// weigh `eq(point, i)` times the sum of `scales[h]` over the pointer bits `h` they set.
/// Reads of one layout at one point share it, so its indicators are visited once
/// whatever the number of bits read.
#[derive(Clone)]
struct Pointer {
    cells: Arc<PointerCells>,
    ranks: u64,
    point: Vec<F128>,
    shift: bool,
    scales: Vec<F128>,
}

impl Pointer {
    /// Calls `f` with the level-0 cell, the bit in it and the weight of each indicator
    /// of the ranks `shift + i` for `i` in `ranks`.
    fn visit(&self, ranks: Range<usize>, mut f: impl FnMut(usize, usize, F128)) {
        let eq = Eq::new(&self.point);
        for (i, eq) in ranks.clone().zip(eq.values(ranks)) {
            let rank = i as u64 + u64::from(self.shift);
            let _ = self.cells.indicators(rank, |mask, (column, row)| {
                let mut weight = ZERO;
                for_bits(F128::from_raw(mask.into()), |h| {
                    weight += self.scales.get(h).copied().unwrap_or(ZERO);
                });
                let bit = 2 * BITS as u64 * row + column as u64;
                if let (Ok(cell), true) = (usize::try_from(bit / BITS as u64), weight != ZERO) {
                    f(cell, (bit % BITS as u64) as usize, eq * weight);
                }
            });
        }
    }

    /// `f` on the contributions of every rank, in parallel off the guest.
    fn fold<A: Send>(
        &self,
        f: impl Fn(&mut A, usize, usize, F128) + Sync + Send,
        add: impl Fn(A, A) -> A + Sync + Send,
        zero: impl Fn() -> A + Sync + Send,
    ) -> A {
        let ranks = usize::try_from(self.ranks).unwrap_or(0);
        let chunk = |range| {
            let mut a = zero();
            self.visit(range, |x, j, w| f(&mut a, x, j, w));
            a
        };
        chunked(ranks, chunk, add, &zero)
    }

    fn reads_as(&self, other: &Self) -> bool {
        let (a, b) = (self, other);
        Arc::ptr_eq(&a.cells, &b.cells)
            && (a.ranks, a.shift, &a.point) == (b.ranks, b.shift, &b.point)
    }
}

impl Form {
    /// Adds `weight` on level-0 bit `bit`.
    fn bit(&mut self, bit: u64, weight: F128) {
        if let (Ok(cell), true) = (usize::try_from(bit / BITS as u64), weight != ZERO) {
            let j = (bit % BITS as u64) as usize;
            self.entries.push((cell, j, weight));
        }
    }

    /// Adds `scale·eq(point, i)` on level-0 bit `first + i` for `i < len ≤ 2^|point|`:
    /// the whole rows of the low seven coordinates as two terms over the high ones, and
    /// the bits of a last partial row one by one.
    fn stream(
        &mut self,
        first: u64,
        len: u64,
        point: &[F128],
        scale: F128,
    ) -> Result<(), OpeningError> {
        let (low, high) = point.split_at(point.len().min(7));
        let low = eq_table(low);
        let n = low.len().trailing_zeros();
        let rows = len >> n;
        let cell = usize::try_from(first / BITS as u64).map_err(|_| OpeningError::Layout)?;
        let u = (first % BITS as u64) as usize;
        let (mut a, mut b) = ([ZERO; BITS], [ZERO; BITS]);
        for (j, &weight) in (u..).zip(&low) {
            let bit = if j < BITS {
                a.get_mut(j)
            } else {
                b.get_mut(j - BITS)
            };
            if let Some(bit) = bit {
                *bit = scale * weight;
            }
        }
        if rows > 0 {
            let len = usize::try_from(rows).map_err(|_| OpeningError::Layout)?;
            let point = high.to_vec();
            if b.iter().any(|&weight| weight != ZERO) {
                let (start, point, weight) = (cell + 1, point.clone(), b);
                self.bits.push(Term {
                    start,
                    point,
                    len,
                    weight,
                });
            }
            self.bits.push(Term {
                start: cell,
                point,
                len,
                weight: a,
            });
        }
        let done = rows << n;
        if len > done {
            let row = usize::try_from(rows).ok().map(|row| eq_index(high, row));
            let row = row.and_then(Result::ok).ok_or(OpeningError::Layout)?;
            for (bit, &weight) in (first + done..first + len).zip(&low) {
                self.bit(bit, scale * row * weight);
            }
        }
        Ok(())
    }
}

/// The equations after the joint draw: their terms scaled by the draws, and the
/// combined target `Ŷ`.
pub struct Joint {
    at: Coordinates,
    /// The bit terms, each with its weight's Frobenius sums
    /// `B_i = Σ_j α_j bits[j]^(2^i)`.
    bits: Vec<Term<Box<[F128; BITS]>>>,
    entries: Vec<(usize, usize, F128)>,
    native: Vec<(usize, F128)>,
    runs: Vec<Term<F128>>,
    pointers: Vec<Pointer>,
    target: F128,
}

/// The finalizer (`specs/zk-whir.md`, "Opening event order", step 1). Before
/// any draw it checks that the residual's `opening` lists the `planned`
/// obligations and then the residual suffix, each obligation's read against
/// the clear span and every native term against the private coordinates. It then draws each padding run's point, binds every target
/// under `Tag(opening)` and draws one joint weight per equation, in list
/// order. `nonce` gives the nonce of each positive site.
pub fn submit<T: SessionTranscript, E: From<OpeningError>>(
    opening: Opening,
    planned: &[ObligationId],
    at: Coordinates,
    transcript: &mut T,
    mut nonce: impl FnMut(&T, GrindBits) -> Result<Option<u64>, E>,
) -> Result<Joint, E> {
    let Opening {
        obligations,
        equations,
    } = opening;
    let suffix = equations.iter().map(|(equation, _)| *equation);
    if !obligations.iter().map(|(id, ..)| id).eq(planned) || !suffix.eq(Equation::SUFFIX) {
        return Err(OpeningError::Order.into());
    }
    let mut list = Vec::new();
    for (_, row, read) in &obligations {
        let native = at.native(row)?;
        let form = at.read(read)?;
        list.push(Form {
            native: native.native,
            target: native.target + form.target,
            ..form
        });
    }
    for (_, row) in &equations {
        list.push(at.native(row)?);
    }
    for (offset, run, site) in at.padding()? {
        let h = run.draws();
        grind(transcript, site.filter(|_| h > 0), &mut nonce)?;
        let point = draws(transcript, h as usize)?;
        let len = usize::try_from(run.len).map_err(|_| OpeningError::Layout)?;
        let start = usize::try_from(run.start).map_err(|_| OpeningError::Layout)?;
        let mut form = Form::default();
        if run.bits {
            let first = (offset as u64) * BITS as u64 + run.start;
            for (bit, weight) in (first..).zip(eq_table(&point).into_iter().take(len)) {
                form.bit(bit, weight);
            }
        } else {
            let (start, weight) = (offset + start, ONE);
            form.runs.push(Term {
                start,
                point,
                len,
                weight,
            });
        }
        list.push(form);
    }
    absorb_tag(transcript, "opening");
    let targets: Vec<F128> = list.iter().map(|e| e.target).collect();
    transcript.append_values(&targets);
    grind(transcript, at.sites.joint, &mut nonce)?;
    let lambda = draws(transcript, list.len())?;
    Ok(Joint::new(at, list, &lambda))
}

/// Checks the nonce that `nonce` gives at a positive `site` on `transcript`.
fn grind<T: SessionTranscript, E: From<OpeningError>>(
    transcript: &mut T,
    site: Option<GrindBits>,
    nonce: &mut impl FnMut(&T, GrindBits) -> Result<Option<u64>, E>,
) -> Result<(), E> {
    let Some(bits) = site else {
        return Ok(());
    };
    let nonce = nonce(transcript, bits)?;
    let checked = transcript.check_public_grind(bits.get().into(), nonce);
    Ok(checked.map_err(|_| OpeningError::Grind)?)
}

/// The bit weight of the columns read at `row_point` and `column` from cell `start`
/// (`specs/zk-whir.md`, "Bit weights"): `eq(v, i) eq(c[0:7], j)` times `1 + c_7` on
/// cell `2i` and `c_7` on cell `2i + 1`, which is `eq(c_7 ‖ v, x) eq(c[0:7], j)` on
/// cell `x`.
fn tensor(
    start: usize,
    row_point: &[F128],
    column: &[F128],
) -> Result<Term<[F128; BITS]>, OpeningError> {
    let (Some((&high, low)), 8) = (column.split_last(), column.len()) else {
        return Err(OpeningError::Column(column.len()));
    };
    let mut bits = [ZERO; BITS];
    bits.iter_mut()
        .zip(eq_table(low))
        .for_each(|(bit, weight)| *bit = weight);
    term(start, [&[high][..], row_point].concat(), bits)
}

impl Joint {
    fn new(at: Coordinates, equations: Vec<Form>, lambda: &[F128]) -> Self {
        let basis = basis();
        let mut joint = Self {
            at,
            bits: Vec::new(),
            entries: Vec::new(),
            native: Vec::new(),
            runs: Vec::new(),
            pointers: Vec::new(),
            target: ZERO,
        };
        for (equation, &lambda) in equations.into_iter().zip(lambda) {
            joint.target += lambda * equation.target;
            let native = equation.native.into_iter();
            joint.native.extend(native.map(|(x, c)| (x, lambda * c)));
            let entries = equation.entries.into_iter();
            joint
                .entries
                .extend(entries.map(|(x, j, w)| (x, j, lambda * w)));
            let runs = equation.runs.into_iter();
            joint.runs.extend(runs.map(|run| Term {
                weight: lambda * run.weight,
                ..run
            }));
            for pointer in equation.pointers {
                let scales: Vec<F128> = pointer.scales.iter().map(|&s| lambda * s).collect();
                match joint.pointers.iter_mut().find(|p| p.reads_as(&pointer)) {
                    Some(p) => {
                        p.scales.resize(p.scales.len().max(scales.len()), ZERO);
                        p.scales.iter_mut().zip(scales).for_each(|(p, s)| *p += s);
                    }
                    None => joint.pointers.push(Pointer { scales, ..pointer }),
                }
            }
            for term in equation.bits {
                let bits = term.weight.map(|bit| lambda * bit);
                if term.point.is_empty() {
                    let set = bits.into_iter().enumerate().filter(|(_, w)| *w != ZERO);
                    joint.entries.extend(set.map(|(j, w)| (term.start, j, w)));
                    continue;
                }
                joint.bits.push(Term {
                    weight: basis.frobenius(&bits),
                    start: term.start,
                    point: term.point,
                    len: term.len,
                });
            }
        }
        joint
    }

    /// The prover's packing messages `U_k = Σ_i Q[i,k] X_i + α_k p_Y + ρ c_k
    /// + t_k² + t_k` on level 0's `values`. A bit term with cells `a(x)` and
    /// Frobenius sums `B_i` adds `Σ_i α_k^(2^i) B_i Σ_x a(x)^(2^i) values[x]`, which
    /// sums each raw bit of `a(x)` once.
    pub fn messages(&self, values: &[F128]) -> [F128; BITS] {
        let basis = basis();
        let mut p = [ZERO; BITS];
        for term in &self.bits {
            let sums = bit_sums(term, values);
            for ((p, row), b) in p.iter_mut().zip(&basis.beta).zip(term.weight.iter()) {
                *p += *b * dot(&sums, row);
            }
        }
        let mut u = [ZERO; BITS];
        for (row, p) in basis.alpha.iter().zip(p) {
            u.iter_mut()
                .zip(row)
                .for_each(|(u, alpha)| *u += *alpha * p);
        }
        let entry = |sums: &mut Vec<[F128; BITS]>, cell: usize, j: usize, weight| {
            let x = values.get(cell).copied().unwrap_or(ZERO);
            if let Some(row) = sums.get_mut(j) {
                for_bits(weight, |k| row.get_mut(k).into_iter().for_each(|s| *s += x));
            }
        };
        let zero = || vec![[ZERO; BITS]; BITS];
        let mut sums = zero();
        for &(cell, j, weight) in &self.entries {
            entry(&mut sums, cell, j, weight);
        }
        let add = |mut a: Vec<[F128; BITS]>, b: Vec<[F128; BITS]>| {
            for (a, b) in a.iter_mut().zip(b) {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            }
            a
        };
        for pointer in &self.pointers {
            sums = add(sums, pointer.fold(entry, add, zero));
        }
        for (row, alpha) in sums.iter().zip(&basis.dual) {
            u.iter_mut().zip(row).for_each(|(u, s)| *u += *alpha * *s);
        }
        let native = self.native.iter();
        let mut p_Y: F128 = native
            .map(|&(x, n)| n * values.get(x).copied().unwrap_or(ZERO))
            .sum();
        for run in &self.runs {
            let values = values.get(run.start..).unwrap_or_default();
            let eq = Eq::new(&run.point);
            let dot = |range: Range<usize>| {
                let values = values.get(range.clone()).unwrap_or_default();
                eq.values(range).zip(values).map(|(e, v)| e * *v).sum()
            };
            p_Y += run.weight * chunked(run.len.min(values.len()), dot, |a, b| a + b, || ZERO);
        }
        let (t, _) = bridge(values.get(self.at.bridge()..).unwrap_or_default());
        let rho = basis.dual[0];
        for (k, ((u, alpha), t)) in u.iter_mut().zip(&basis.dual).zip(t).enumerate() {
            *u += *alpha * p_Y + square(t) + t;
            if self.target.to_raw() >> k & 1 == 1 {
                *u += rho;
            }
        }
        u
    }

    /// Binds `u`, checks that every message has zero trace, then draws `δ`
    /// after the nonce that `nonce` gives at a positive `δ` site.
    pub fn pack<T: SessionTranscript, E: From<OpeningError>>(
        self,
        u: [F128; BITS],
        transcript: &mut T,
        mut nonce: impl FnMut(&T, GrindBits) -> Result<Option<u64>, E>,
    ) -> Result<Packing, E> {
        absorb_new(transcript, "pack-u", u);
        if let Some(k) = u.iter().position(|&u| basis().trace(u)) {
            return Err(OpeningError::Trace(k).into());
        }
        grind(transcript, self.at.sites.delta, &mut nonce)?;
        let delta: [F128; BITS] = draws(transcript, BITS)?
            .try_into()
            .map_err(|_| OpeningError::Layout)?;
        Ok(Packing {
            joint: self,
            u,
            delta,
        })
    }
}

/// `Σ_x [bit m of a(x)] values[start + x]` for every `m`, over the cells `a(x)` of
/// `term`, by one table entry per byte of each cell.
fn bit_sums<W>(term: &Term<W>, values: &[F128]) -> [F128; BITS] {
    let values = values.get(term.start..).unwrap_or_default();
    let eq = Eq::new(&term.point);
    let bucket = |range: Range<usize>| {
        let mut table = Table::zero();
        let values = values.get(range.clone()).unwrap_or_default();
        for (e, &v) in eq.values(range).zip(values) {
            let raw = e.to_raw();
            for (q, row) in table.0.iter_mut().enumerate() {
                if let Some(slot) = row.get_mut((raw >> (8 * q)) as u8 as usize) {
                    *slot += v;
                }
            }
        }
        table
    };
    let len = term.len.min(values.len());
    let table = chunked(len, bucket, Table::add, Table::zero);
    let mut sums = [ZERO; BITS];
    for (q, row) in table.0.iter().enumerate() {
        for (byte, &sum) in (0u128..).zip(row) {
            for_bits(F128::from_raw(byte), |b| {
                sums.get_mut(8 * q + b).into_iter().for_each(|s| *s += sum);
            });
        }
    }
    sums
}

/// The bound packing messages and `δ`.
pub struct Packing {
    joint: Joint,
    u: [F128; BITS],
    delta: [F128; BITS],
}

impl Packing {
    pub fn delta(&self) -> &[F128; BITS] {
        &self.delta
    }

    /// Binds the square response `a`.
    pub fn bind<T: SessionTranscript>(self, a: F128, transcript: &mut T) -> Packed {
        absorb_new(transcript, "pack-a", [a]);
        Packed { packing: self, a }
    }
}

/// The bound packing messages, `δ` and the square response `A`.
pub struct Packed {
    packing: Packing,
    a: F128,
}

impl Packed {
    /// The target `σ` and the weights of `Σ_k γ_k (U_k + ρ c_k) + A² + η A`,
    /// the second packing equation plus `η` times the first: on level 0, then
    /// on a joined static table, on an advice source, then on an auxiliary source. A bit term with cells
    /// `a(x)` weighs cell `x` by `Σ_k γ_k Σ_j d_k(a(x) bits[j]) α_j
    /// = Σ_i g_i B_i a(x)^(2^i)`, where `g_i = Σ_k γ_k α_k^(2^i)`.
    pub fn claim(&self, eta: F128) -> (F128, Vec<Weight>) {
        let Packing { joint, u, delta } = &self.packing;
        let (at, basis) = (&joint.at, basis());
        let gamma = delta.map(square);
        let g: Vec<F128> = basis.alpha.iter().map(|row| dot(&gamma, row)).collect();
        let g_0 = g.first().copied().unwrap_or(ZERO);
        let mut start = 0;
        let lens = [at.prefix, at.statics, at.advice_cells(), at.auxiliary().1];
        let mut weights: Vec<Weight> = (lens.into_iter())
            .map(|len| {
                start += len;
                Weight {
                    start: start - len,
                    len,
                    pieces: Vec::new(),
                    cells: Vec::new(),
                    pointers: None,
                }
            })
            .collect();
        let bits = joint.bits.iter().map(|term| {
            let c = term.weight.iter().zip(&g).map(|(b, g)| *b * *g);
            (term.start, &term.point, term.len, c.collect())
        });
        let runs =
            (joint.runs.iter()).map(|run| (run.start, &run.point, run.len, vec![g_0 * run.weight]));
        for (start, point, len, weight) in bits.chain(runs) {
            let Some(source) = weights.iter_mut().rfind(|w| w.start <= start) else {
                continue;
            };
            let start = start - source.start;
            let len = len.min(source.len.saturating_sub(start));
            let term = Term {
                start,
                point: point.clone(),
                len,
                weight,
            };
            let table = OnceLock::new();
            source.pieces.push(Piece { term, table });
        }
        let gamma_map = Table::new(&gamma);
        let entries = joint.entries.iter();
        let mut cells: Vec<(usize, F128)> = entries
            .map(|&(x, j, w)| {
                (
                    x,
                    basis.dual.get(j).copied().unwrap_or(ZERO) * gamma_map.apply(w),
                )
            })
            .collect();
        cells.extend(joint.native.iter().map(|&(x, n)| (x, g_0 * n)));
        let (gamma_0, delta_0) = (gamma[0], delta[0]);
        let pairs = gamma.iter().zip(delta).enumerate().skip(1);
        let terms = pairs.map(|(k, (&g, &d))| {
            let beta = F128::from_raw(1 << k);
            g + gamma_0 * beta + eta * (d + delta_0 * beta)
        });
        cells.extend((at.bridge()..).zip(terms.chain([eta, ONE])));
        cells.sort_unstable_by_key(|&(x, _)| x);
        for (x, w) in cells {
            let source = weights.iter_mut().rfind(|s| s.start <= x);
            let Some(source) = source.filter(|s| x < s.start + s.len) else {
                continue;
            };
            match source.cells.last_mut() {
                Some((last, sum)) if *last == x - source.start => *sum += w,
                Some(_) | None => source.cells.push((x - source.start, w)),
            }
        }
        let clear = 1usize
            .checked_shl(at.t + at.sheets + 1)
            .unwrap_or(usize::MAX);
        if let (Some(trace), false) = (weights.first_mut(), joint.pointers.is_empty()) {
            trace.pointers = Some((joint.pointers.clone(), gamma_map, clear));
        }
        let (rho, c) = (basis.dual[0], joint.target.to_raw());
        let sums = u
            .iter()
            .enumerate()
            .map(|(k, &u)| u + if c >> k & 1 == 1 { rho } else { ZERO });
        let sigma = gamma.iter().zip(sums).map(|(g, s)| *g * s).sum::<F128>();
        let mut weights = weights.into_iter().enumerate();
        let trace = weights.next().map(|(_, w)| w);
        let joined = weights.filter(|(_, w)| w.len > 0).map(|(_, w)| w);
        let weights = trace.into_iter().chain(joined).collect();
        (sigma + square(self.a) + eta * self.a, weights)
    }
}

/// A source's packing weight on its cells: pieces that weigh cell `start + x` by
/// `L(eq(point, x)) = Σ_i c_i eq(point, x)^(2^i)`, or by `c_0 eq(point, x)` for one
/// coefficient, single cells, and on the trace the pointer indicators below cell
/// `clear`, whose bit `j` of weight `w` weighs its cell by `α_j γ(w)` for the map
/// `γ(w) = Σ_k γ_k d_k(w)`.
pub struct Weight {
    start: usize,
    len: usize,
    pieces: Vec<Piece>,
    cells: Vec<(usize, F128)>,
    pointers: Option<(Vec<Pointer>, Table, usize)>,
}

struct Piece {
    term: Term<Vec<F128>>,
    /// The byte tables of `L`, which the dense weights build once.
    table: OnceLock<Table>,
}

impl Piece {
    fn map(&self) -> impl Fn(F128) -> F128 + '_ {
        let table = match self.term.weight.as_slice() {
            [_] => None,
            c => Some(self.table.get_or_init(|| {
                let mut phi = [ZERO; BITS];
                for (row, &c) in basis().beta.iter().zip(c) {
                    phi.iter_mut()
                        .zip(row)
                        .for_each(|(phi, beta)| *phi += c * *beta);
                }
                Table::new(&phi)
            })),
        };
        let c_0 = self.term.weight.first().copied().unwrap_or(ZERO);
        move |y| table.map_or(c_0 * y, |table| table.apply(y))
    }
}

impl Weight {
    /// The weight on every cell, in parallel off the guest.
    pub fn dense(&self) -> Vec<F128> {
        let mut out = vec![ZERO; self.len];
        #[cfg(not(target_os = "zkvm"))]
        {
            use rayon::prelude::*;
            let chunks = out.par_chunks_mut(CHUNK).enumerate();
            chunks.for_each(|(i, chunk)| self.add(i * CHUNK, chunk));
        }
        #[cfg(target_os = "zkvm")]
        self.add(0, &mut out);
        let Some((pointers, gamma, clear)) = &self.pointers else {
            return out;
        };
        let dual = &basis().dual;
        for pointer in pointers {
            let ranks = usize::try_from(pointer.ranks).unwrap_or(0);
            pointer.visit(0..ranks, |x, j, w| {
                let slot = out.get_mut(x).filter(|_| x < *clear);
                if let (Some(slot), Some(alpha)) = (slot, dual.get(j)) {
                    *slot += *alpha * gamma.apply(w);
                }
            });
        }
        out
    }

    fn add(&self, from: usize, out: &mut [F128]) {
        let end = from + out.len();
        for piece in &self.pieces {
            let Term {
                start, point, len, ..
            } = &piece.term;
            let (lo, hi) = ((*start).max(from), (start + len).min(end));
            let slots = out.get_mut(lo.saturating_sub(from)..hi.saturating_sub(from));
            let Some(slots) = slots.filter(|_| lo < hi) else {
                continue;
            };
            let (map, eq) = (piece.map(), Eq::new(point));
            for (slot, e) in slots.iter_mut().zip(eq.values(lo - start..hi - start)) {
                *slot += map(e);
            }
        }
        for &(x, w) in self.singles(from..end) {
            if let Some(slot) = out.get_mut(x - from) {
                *slot += w;
            }
        }
    }

    /// Adds `Σ_i c_i (eval(start, f_i, hi) − eval(start, f_i, lo))` over the pieces to `sums`,
    /// at `lo..hi` the part of `cells` a piece covers from its `start`, with `f_i` the product
    /// form of its Frobenius term `i`, and `eval` returning a value per entry of `sums`. The
    /// pieces run serially: their work is too small to repay a parallel split.
    fn piece_sums<E>(
        &self,
        cells: &Range<usize>,
        sums: &mut [F128],
        eval: E,
    ) -> Result<(), PointsError>
    where
        E: Fn(u64, &[[F128; 2]], u64) -> Result<Vec<F128>, PointsError>,
    {
        for piece in &self.pieces {
            let Term {
                start,
                point: p,
                len,
                weight,
            } = &piece.term;
            let bound = |t: usize| t.saturating_sub(*start).min(*len) as u64;
            let (lo, hi) = (bound(cells.start), bound(cells.end));
            let mut p = p.clone();
            for &c in weight.iter().filter(|_| lo < hi) {
                if c != ZERO {
                    let f: Vec<_> = p.iter().map(|&p| [ONE + p, p]).collect();
                    let low = if lo > 0 {
                        eval(*start as u64, &f, lo)?
                    } else {
                        Vec::new()
                    };
                    let high = eval(*start as u64, &f, hi)?;
                    for (i, (sum, high)) in sums.iter_mut().zip(high).enumerate() {
                        *sum += c * (high - low.get(i).copied().unwrap_or(ZERO));
                    }
                }
                for p in &mut p {
                    *p = square(*p);
                }
            }
        }
        Ok(())
    }

    /// The single cells in `cells`.
    fn singles(&self, cells: Range<usize>) -> impl Iterator<Item = &(usize, F128)> {
        let first = self.cells.partition_point(|&(x, _)| x < cells.start);
        let singles = self.cells.get(first..).unwrap_or_default().iter();
        singles.take_while(move |&&(x, _)| x < cells.end)
    }
}

impl SourceWeight for Weight {
    fn weighed(&self) -> usize {
        self.len
    }

    /// Every coordinate it weighs lies below `offset + main`, which [`reach`] bounds.
    fn main(&self, main: usize, point: &[F128], offset: u64) -> Result<F128, PointsError> {
        reach(offset, main as u64)?;
        let eval = |start, f: &[_], len| Ok(vec![shifted_sum(point, offset + start, f, len)]);
        let mut sum = [ZERO];
        self.piece_sums(&(0..main), &mut sum, eval)?;
        let [mut sum] = sum;
        for &(x, w) in self.singles(0..main) {
            let t = usize::try_from(offset + x as u64).ok();
            sum += w * t.and_then(|t| eq_index(point, t).ok()).unwrap_or(ZERO);
        }
        let Some((pointers, gamma, clear)) = &self.pointers else {
            return Ok(sum);
        };
        let (low, high) = point.split_at(point.len() / 2);
        let (low, high, dual) = (eq_table(low), eq_table(high), &basis().dual);
        let (n, mask) = (low.len().trailing_zeros(), low.len() - 1);
        let eq = |t: usize| {
            let e = low.get(t & mask).copied().unwrap_or(ZERO);
            e * high.get(t >> n).copied().unwrap_or(ZERO)
        };
        let end = main.min(*clear);
        let at = |s: &mut F128, x: usize, j: usize, w| {
            let t = (x < end).then(|| usize::try_from(offset + x as u64).ok());
            if let (Some(Some(t)), Some(alpha)) = (t, dual.get(j)) {
                *s += *alpha * gamma.apply(w) * eq(t);
            }
        };
        for pointer in pointers {
            sum += pointer.fold(at, |a, b| a + b, || ZERO);
        }
        Ok(sum)
    }

    /// The pointer indicators lie below `clear`, which is at most `main`, and every
    /// coordinate below `offset + self.len`, which [`reach`] bounds.
    fn rest(
        &self,
        main: usize,
        fold: &[F128],
        rows: Range<u64>,
        offset: u64,
    ) -> Result<Vec<F128>, PointsError> {
        reach(offset, self.len as u64)?;
        let mut sums = row_zeros(&rows, offset)?;
        let eval = |start, f: &[_], len| shifted_rows(fold, rows.clone(), offset + start, f, len);
        self.piece_sums(&(main..self.len), &mut sums, eval)?;
        for &(x, w) in self.singles(main..self.len) {
            add_row_entry(&mut sums, rows.start, fold, offset + x as u64, w);
        }
        Ok(sums)
    }
}

/// The cells of one parallel task.
const CHUNK: usize = 1 << 16;

/// `f` on the chunks of `0..len`, in parallel off the guest, combined by `add`.
fn chunked<A: Send>(
    len: usize,
    f: impl Fn(Range<usize>) -> A + Sync + Send,
    add: impl Fn(A, A) -> A + Sync + Send,
    zero: impl Fn() -> A + Sync + Send,
) -> A {
    let chunk = |c: usize| f(c * CHUNK..len.min((c + 1) * CHUNK));
    #[cfg(not(target_os = "zkvm"))]
    {
        use rayon::prelude::*;
        (0..len.div_ceil(CHUNK))
            .into_par_iter()
            .map(chunk)
            .reduce(zero, add)
    }
    #[cfg(target_os = "zkvm")]
    (0..len.div_ceil(CHUNK)).map(chunk).fold(zero(), add)
}

/// `eq(point, x)` by one product per `x` after a table of the low ten coordinates.
struct Eq<'a> {
    low: Vec<F128>,
    high: &'a [F128],
}

impl<'a> Eq<'a> {
    fn new(point: &'a [F128]) -> Self {
        let (low, high) = point.split_at(point.len().min(10));
        Self {
            low: eq_table(low),
            high,
        }
    }

    fn values(&self, range: Range<usize>) -> impl Iterator<Item = F128> + '_ {
        let n = self.low.len().trailing_zeros();
        let mask = self.low.len() - 1;
        let mut block = (usize::MAX, ZERO);
        range.map(move |x| {
            let h = x >> n;
            if h != block.0 {
                let factor = |(l, &p): (u32, &F128)| match h.checked_shr(l).unwrap_or(0) & 1 {
                    1 => p,
                    _ => ONE + p,
                };
                let factors = (0..).zip(self.high).map(factor);
                block = (h, factors.fold(ONE, |e, f| e * f));
            }
            block.1 * self.low.get(x & mask).copied().unwrap_or(ZERO)
        })
    }
}

/// The byte tables of an `F_2`-linear map `f` on F128: entry `[q][byte]` holds the
/// image of the raw word `byte << 8q`.
struct Table(Box<[[F128; 256]]>);

impl Table {
    fn zero() -> Self {
        Self(vec![[ZERO; 256]; BITS / 8].into_boxed_slice())
    }

    /// The tables of the map with `f(β_m) = images[m]`.
    fn new(images: &[F128; BITS]) -> Self {
        let mut table = Self::zero();
        for (row, images) in table.0.iter_mut().zip(images.chunks(8)) {
            for byte in 1..256usize {
                let rest = row.get(byte & (byte - 1)).copied().unwrap_or(ZERO);
                let image = images.get(byte.trailing_zeros() as usize);
                if let Some(slot) = row.get_mut(byte) {
                    *slot = rest + image.copied().unwrap_or(ZERO);
                }
            }
        }
        table
    }

    fn add(mut self, other: Self) -> Self {
        for (row, other) in self.0.iter_mut().zip(other.0.iter()) {
            row.iter_mut().zip(other).for_each(|(s, o)| *s += *o);
        }
        self
    }

    fn apply(&self, y: F128) -> F128 {
        let raw = y.to_raw();
        let bytes = self.0.iter().enumerate();
        bytes
            .map(|(q, row)| {
                row.get((raw >> (8 * q)) as u8 as usize)
                    .copied()
                    .unwrap_or(ZERO)
            })
            .sum()
    }
}

/// `t_0 = Σ_(j>0) β_j t_j, t_1, …, t_127` and `r_b` from the bridge cells
/// `t_1, …, t_127, r_b, b_b`.
fn bridge(cells: &[F128]) -> ([F128; BITS], F128) {
    let mut t = [ZERO; BITS];
    let mut cells = cells.iter().copied();
    for slot in t.iter_mut().skip(1) {
        *slot = cells.next().unwrap_or(ZERO);
    }
    let raw = |j: usize| F128::from_raw(1 << j);
    let t_0 = t.iter().enumerate().skip(1).map(|(j, t)| raw(j) * *t).sum();
    t[0] = t_0;
    (t, cells.next().unwrap_or(ZERO))
}

fn draws<T: SessionTranscript>(transcript: &mut T, n: usize) -> Result<Vec<F128>, OpeningError> {
    let draw = |_| {
        transcript
            .challenge()
            .map_err(BinaryJoltVerifierError::from)
    };
    (0..n)
        .map(draw)
        .collect::<Result<_, _>>()
        .map_err(OpeningError::from)
}

fn square(x: F128) -> F128 {
    x * x
}

fn dot(x: &[F128], y: &[F128]) -> F128 {
    x.iter().zip(y).map(|(x, y)| *x * *y).sum()
}

/// Calls `f` with each set bit of `x`'s raw word.
fn for_bits(x: F128, mut f: impl FnMut(usize)) {
    let mut raw = x.to_raw();
    while raw != 0 {
        f(raw.trailing_zeros() as usize);
        raw &= raw - 1;
    }
}

fn basis() -> &'static Basis {
    static BASIS: OnceLock<Basis> = OnceLock::new();
    BASIS.get_or_init(Basis::new)
}

/// The absolute trace `Tr` on the raw basis `β_j = from_raw(1 << j)`, as the
/// mask of the `j` with `Tr(β_j) = 1`, and the dual basis `α_j` with
/// `Tr(α_j β_h) = [j = h]`. `d_j` is bit `j` of the raw word, and `ρ = α_0`.
/// `beta[i][m] = β_m^(2^i)` and `alpha[i][k] = α_k^(2^i)`.
struct Basis {
    trace: u128,
    dual: [F128; BITS],
    beta: Vec<[F128; BITS]>,
    alpha: Vec<[F128; BITS]>,
}

impl Basis {
    fn new() -> Self {
        let beta = |j: usize| F128::from_raw(1 << j);
        let absolute = |x: F128| {
            (1..BITS)
                .fold((x, x), |(y, s), _| (square(y), s + square(y)))
                .1
        };
        let trace = (0..BITS).fold(0, |mask, j| {
            mask | u128::from(absolute(beta(j)) == ONE) << j
        });
        let parity = |x: F128| u128::from((x.to_raw() & trace).count_ones() & 1);
        let mut rows: [(u128, u128); BITS] = std::array::from_fn(|j| {
            let row = (0..BITS).fold(0, |row, h| row | parity(beta(j) * beta(h)) << h);
            (row, 1 << j)
        });
        for column in 0..BITS {
            let bit = 1 << column;
            let pivot = (column..BITS).find(|&r| rows.get(r).is_some_and(|row| row.0 & bit != 0));
            if let Some(pivot) = pivot {
                rows.swap(column, pivot);
            }
            let Some(&(pivot, inverse)) = rows.get(column) else {
                continue;
            };
            for (r, row) in rows.iter_mut().enumerate() {
                if r != column && row.0 & bit != 0 {
                    *row = (row.0 ^ pivot, row.1 ^ inverse);
                }
            }
        }
        let dual = rows.map(|(_, inverse)| F128::from_raw(inverse));
        let powers = |first: [F128; BITS]| {
            let rows = std::iter::successors(Some(first), |row| Some(row.map(square)));
            rows.take(BITS).collect()
        };
        Self {
            trace,
            dual,
            beta: powers(std::array::from_fn(beta)),
            alpha: powers(dual),
        }
    }

    fn trace(&self, x: F128) -> bool {
        (x.to_raw() & self.trace).count_ones() & 1 == 1
    }

    /// The Frobenius sums `B_i = Σ_j α_j bits[j]^(2^i)`. The bits square side by side,
    /// so that no chain of squarings waits on its previous result.
    fn frobenius(&self, bits: &[F128; BITS]) -> Box<[F128; BITS]> {
        let set = bits.iter().zip(&self.dual).filter(|(&bit, _)| bit != ZERO);
        let (mut powers, dual): (Vec<F128>, Vec<F128>) = set.unzip();
        let mut sums = Box::new([ZERO; BITS]);
        for sum in &mut *sums {
            *sum = dot(&powers, &dual);
            for power in &mut powers {
                *power = square(*power);
            }
        }
        sums
    }
}
