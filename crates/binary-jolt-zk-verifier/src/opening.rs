//! The finalizer and the packing reduction of a private trace opening
//! (`specs/zk-whir.md`, "Checked equations and packing" and "Opening event
//! order", steps 1 and 2), the one program of the prover and the verifier.
//!
//! [`submit`] turns the residual's [`Opening`], with the trace read of each
//! stage obligation, and the physical padding of level 0 into one ordered
//! list of equations `⟨R, bits⟩ + ⟨N, cells⟩ = target`, binds the targets and
//! draws one weight per equation. [`Joint::pack`] binds the packing messages
//! and the square response, and [`Packing::claim`] gives the weight vector on
//! level 0 and the target `σ` that the private opening proves from `η`.

#![expect(
    non_snake_case,
    reason = "protocol dimensions retain their mathematical names"
)]

use crate::residual::Opening;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::transcript::{absorb_new, absorb_tag, SessionTranscript};
use binary_jolt_verifier::whir::lanes::single_shape_bits;
use binary_jolt_verifier::whir::params::Schedule;
use binary_jolt_zk_common::residual::eq_table;
use binary_jolt_zk_common::{AffineRow, PadIndex, ResidualVar, F128};
use thiserror::Error;

#[cfg(test)]
mod tests;

const BITS: usize = 128;
const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);

/// The packing messages `U_0, …, U_127` and the square response `A`.
pub const PACKING_FIELDS: usize = BITS + 1;

/// The bridge cells `t_1, …, t_127, r_b, b_b = r_b²` of a packing source.
pub const BRIDGE_CELLS: usize = BITS + 1;

#[derive(Debug, Error)]
pub enum OpeningError {
    #[error("the stages oblige {obligations} claims and the opening has {reads} trace reads")]
    Reads { obligations: usize, reads: usize },
    #[error("a trace read has a {0}-variable column point")]
    Column(usize),
    #[error("an equation names {0:?}, which is not a pad or a residual cell")]
    Coordinate(ResidualVar),
    #[error("the private coordinates overrun the trace schedule")]
    Layout,
    #[error("packing message {0} has nonzero trace")]
    Trace(usize),
    #[error(transparent)]
    Transcript(#[from] BinaryJoltVerifierError),
}

/// The cells of the shape stream of a Single at `log_T` whose bytecode has
/// exponent `n_bc`.
pub fn shape_cells(log_T: u32, n_bc: usize) -> Option<usize> {
    let bits = single_shape_bits(log_T, n_bc)?;
    usize::try_from(bits.div_ceil(BITS as u64)).ok()
}

/// Where level 0 of a private trace holds what the opening weighs: `main`
/// cells, of which the clear trace fills the first `clear`, then the carried
/// fields, which are the shape cells of `shape_bits` bits, the `private` pads
/// and residual cells from `pads` on, and the bridge, all below `prefix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coordinates {
    main: usize,
    clear: usize,
    shape_bits: usize,
    pads: usize,
    private: usize,
    prefix: usize,
}

impl Coordinates {
    /// The coordinates of a Single at `log_T` with bytecode exponent `n_bc`
    /// on `schedule`, whose clear trace has `2^log_rows` rows and whose
    /// stages and residual take `private` pads and cells.
    pub fn new(
        schedule: &Schedule,
        (log_T, n_bc): (u32, usize),
        log_rows: usize,
        private: usize,
    ) -> Result<Self, OpeningError> {
        let level = schedule.levels().first().ok_or(OpeningError::Layout)?;
        let lanes = schedule.private_level(0).ok().flatten();
        let lanes = lanes.ok_or(OpeningError::Layout)?;
        let bits = |n: usize| u32::try_from(n).ok().and_then(|n| 1usize.checked_shl(n));
        let shape_bits = single_shape_bits(log_T, n_bc).and_then(|s| usize::try_from(s).ok());
        let at = (|| {
            let main = bits(level.k.checked_add(level.c)?)?;
            let shape_bits = shape_bits?;
            let pads = main.checked_add(shape_bits.div_ceil(BITS))?;
            let end = pads.checked_add(private)?.checked_add(BRIDGE_CELLS)?;
            let at = Self {
                main,
                clear: bits(log_rows.checked_add(1)?)?,
                shape_bits,
                pads,
                private,
                prefix: usize::try_from(lanes.prefix().get()).ok()?,
            };
            (at.clear <= main && end <= main.checked_add(lanes.carry())?).then_some(at)
        })();
        at.ok_or(OpeningError::Layout)
    }

    /// The main cells, which the opening weighs by their multilinear extension.
    pub fn main(&self) -> usize {
        self.main
    }

    fn bridge(&self) -> usize {
        self.pads + self.private
    }

    /// The trace's padding runs in increasing bit address: the unoccupied
    /// main cells, then the high bits of the last shape cell.
    fn padding(&self) -> Vec<Padding> {
        let cells = Padding {
            unit: Unit::Cell,
            start: self.clear,
            len: self.main - self.clear,
        };
        let used = self.shape_bits % BITS;
        let bits = Padding {
            unit: Unit::Bit,
            start: (self.main + self.shape_bits / BITS) * BITS + used,
            len: BITS - used,
        };
        let runs = [(cells, cells.len > 0), (bits, used > 0)];
        runs.into_iter()
            .filter_map(|(run, live)| live.then_some(run))
            .collect()
    }

    /// The square response `A = r_b + Σ_k δ_k t_k` of the bridge in level
    /// 0's `values`.
    pub fn response(&self, values: &[F128], delta: &[F128; BITS]) -> F128 {
        let (t, r_b) = bridge(values.get(self.bridge()..).unwrap_or_default());
        r_b + t.iter().zip(delta).map(|(t, d)| *t * *d).sum::<F128>()
    }

    /// The native terms and target of `row`, an affine row `b + ⟨a, p⟩ = 0`
    /// on the pads and residual cells.
    fn native(&self, row: &AffineRow<F128>) -> Result<Equation, OpeningError> {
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
        Ok(Equation {
            bits: None,
            native: native.collect::<Result<_, _>>()?,
            target: row.constant,
        })
    }
}

/// The unit of a padding run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    Cell,
    Bit,
}

/// The run `Padding(0, unit, start, len)` of the trace: `len` cells or bits
/// from the absolute index `start` in `unit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Padding {
    unit: Unit,
    start: usize,
    len: usize,
}

impl Padding {
    /// `h = ceil(log2 len)`, the draws of the run's point.
    fn draws(&self) -> usize {
        self.len.saturating_sub(1).bit_width() as usize
    }
}

/// The trace read of a stage obligation: the trace's tensor evaluation at
/// `row_point` and `column_point`.
#[derive(Clone, Copy, Debug)]
pub struct TraceRead<'a> {
    pub row_point: &'a [F128],
    pub column_point: &'a [F128],
}

/// A bit term of rank one: weight `cells[x]·bits[j]` on bit `j` of cell
/// `start + x`, with the term `Ψ[m][k] = Σ_j d_k(β_m bits[j]) α_j` of the
/// packing messages.
struct Packed {
    start: usize,
    cells: Vec<F128>,
    psi: Vec<[F128; BITS]>,
}

struct Equation {
    bits: Option<(usize, Vec<F128>, [F128; BITS])>,
    native: Vec<(usize, F128)>,
    target: F128,
}

/// The equations after the joint draw: the packed terms, the dense native
/// weights on level 0 and the combined target `Ŷ`.
pub struct Joint {
    at: Coordinates,
    basis: Basis,
    packed: Vec<Packed>,
    native: Vec<F128>,
    target: F128,
}

/// The finalizer: checks each stage obligation against its read and every
/// native term against the private coordinates, then draws each padding
/// run's point, binds every target under `Tag(opening)` and draws one joint
/// weight per equation, in list order.
pub fn submit<T: SessionTranscript>(
    opening: &Opening,
    reads: &[TraceRead<'_>],
    at: Coordinates,
    transcript: &mut T,
) -> Result<Joint, OpeningError> {
    let (obligations, reads_len) = (opening.obligations.len(), reads.len());
    if obligations != reads_len {
        return Err(OpeningError::Reads {
            obligations,
            reads: reads_len,
        });
    }
    let mut equations = Vec::new();
    for ((_, row), read) in opening.obligations.iter().zip(reads) {
        let mut equation = at.native(row)?;
        equation.bits = Some(tensor(read)?);
        equations.push(equation);
    }
    for (_, row) in &opening.equations {
        equations.push(at.native(row)?);
    }
    for run in at.padding() {
        let point = draws(transcript, run.draws())?;
        let weights = eq_table(&point).into_iter().take(run.len);
        let mut equation = Equation {
            bits: None,
            native: Vec::new(),
            target: ZERO,
        };
        match run.unit {
            Unit::Cell => equation.native = (run.start..).zip(weights).collect(),
            Unit::Bit => {
                let (cell, first) = (run.start / BITS, run.start % BITS);
                let mut bits = [ZERO; BITS];
                let high = bits.iter_mut().skip(first);
                high.zip(weights).for_each(|(bit, weight)| *bit = weight);
                equation.bits = Some((cell, vec![ONE], bits));
            }
        }
        equations.push(equation);
    }
    absorb_tag(transcript, "opening");
    let targets: Vec<F128> = equations.iter().map(|e| e.target).collect();
    transcript.append_values(&targets);
    let lambda = draws(transcript, equations.len())?;
    Ok(Joint::new(at, equations, &lambda))
}

/// The bit weight of `read` (`specs/zk-whir.md`, "Bit weights"):
/// `eq(v, i) eq(c[0:7], j)` times `1 + c_7` on cell `2i` and `c_7` on
/// cell `2i + 1`. The clear cells are those of `read`'s row point.
fn tensor(read: &TraceRead<'_>) -> Result<(usize, Vec<F128>, [F128; BITS]), OpeningError> {
    let column = read.column_point;
    let (Some((&high, low)), 8) = (column.split_last(), column.len()) else {
        return Err(OpeningError::Column(column.len()));
    };
    let mut bits = [ZERO; BITS];
    bits.iter_mut()
        .zip(eq_table(low))
        .for_each(|(bit, weight)| *bit = weight);
    let halves = eq_table(read.row_point).into_iter();
    let cells = halves.flat_map(|w| [w * (ONE + high), w * high]).collect();
    Ok((0, cells, bits))
}

impl Joint {
    fn new(at: Coordinates, equations: Vec<Equation>, lambda: &[F128]) -> Self {
        let basis = Basis::new();
        let mut native = vec![ZERO; at.prefix];
        let (mut packed, mut target) = (Vec::new(), ZERO);
        for (equation, &lambda) in equations.into_iter().zip(lambda) {
            target += lambda * equation.target;
            for (x, coefficient) in equation.native {
                if let Some(weight) = native.get_mut(x) {
                    *weight += lambda * coefficient;
                }
            }
            if let Some((start, cells, bits)) = equation.bits {
                packed.push(Packed {
                    start,
                    cells: cells.into_iter().map(|a| lambda * a).collect(),
                    psi: basis.psi(&bits),
                });
            }
        }
        Self {
            at,
            basis,
            packed,
            native,
            target,
        }
    }

    /// The prover's packing messages `U_k = Σ_i Q[i,k] X_i + α_k p_Y + ρ c_k
    /// + t_k² + t_k` on level 0's `values`.
    pub fn messages(&self, values: &[F128]) -> [F128; BITS] {
        let mut u = [ZERO; BITS];
        for term in &self.packed {
            let mut sums = [ZERO; BITS];
            let cells = term.cells.iter().zip(values.iter().skip(term.start));
            for (&a, &x) in cells {
                for_bits(a, |m| sums.get_mut(m).into_iter().for_each(|s| *s += x));
            }
            for (row, sum) in term.psi.iter().zip(sums) {
                u.iter_mut().zip(row).for_each(|(u, psi)| *u += *psi * sum);
            }
        }
        let p_Y: F128 = self.native.iter().zip(values).map(|(n, x)| *n * *x).sum();
        let (t, _) = bridge(values.get(self.at.bridge()..).unwrap_or_default());
        let rho = self.basis.dual[0];
        for (k, ((u, alpha), t)) in u.iter_mut().zip(&self.basis.dual).zip(t).enumerate() {
            *u += *alpha * p_Y + square(t) + t;
            if self.target.to_raw() >> k & 1 == 1 {
                *u += rho;
            }
        }
        u
    }

    /// Binds `u`, checks that every message has zero trace, draws `δ`, then
    /// binds the square response that `response` gives for `δ`.
    pub fn pack<T: SessionTranscript>(
        self,
        u: [F128; BITS],
        response: impl FnOnce(&[F128; BITS]) -> F128,
        transcript: &mut T,
    ) -> Result<Packing, OpeningError> {
        absorb_new(transcript, "pack-u", u);
        if let Some(k) = u.iter().position(|&u| self.basis.trace(u)) {
            return Err(OpeningError::Trace(k));
        }
        let delta: [F128; BITS] = draws(transcript, BITS)?
            .try_into()
            .map_err(|_| OpeningError::Layout)?;
        let a = response(&delta);
        absorb_new(transcript, "pack-a", [a]);
        Ok(Packing {
            joint: self,
            u,
            delta,
            a,
        })
    }
}

/// The bound packing messages, `δ` and the square response `A`.
pub struct Packing {
    joint: Joint,
    u: [F128; BITS],
    delta: [F128; BITS],
    a: F128,
}

impl Packing {
    /// The target `σ` and the weights on level 0 of `Σ_k γ_k (U_k + ρ c_k) +
    /// A² + η A`, the second packing equation plus `η` times the first.
    pub fn claim(&self, eta: F128) -> (F128, Vec<F128>) {
        let Joint {
            at, basis, packed, ..
        } = &self.joint;
        let gamma = self.delta.map(square);
        let mut w = vec![ZERO; at.prefix];
        for term in packed {
            let phi = term
                .psi
                .iter()
                .map(|row| dot(row, &gamma))
                .collect::<Vec<_>>();
            for (&a, w) in term.cells.iter().zip(w.iter_mut().skip(term.start)) {
                for_bits(a, |m| *w += phi.get(m).copied().unwrap_or(ZERO));
            }
        }
        let g = dot(&gamma, &basis.dual);
        let native = self.joint.native.iter();
        w.iter_mut().zip(native).for_each(|(w, n)| *w += g * *n);
        let (gamma_0, delta_0) = (gamma[0], self.delta[0]);
        let bridge = w.iter_mut().skip(at.bridge());
        let pairs = gamma.iter().zip(&self.delta).enumerate().skip(1);
        let terms = pairs.map(|(k, (&g, &d))| {
            let beta = F128::from_raw(1 << k);
            g + gamma_0 * beta + eta * (d + delta_0 * beta)
        });
        for (w, term) in bridge.zip(terms.chain([eta, ONE])) {
            *w += term;
        }
        let (rho, c) = (basis.dual[0], self.joint.target.to_raw());
        let sums = self
            .u
            .iter()
            .enumerate()
            .map(|(k, &u)| u + if c >> k & 1 == 1 { rho } else { ZERO });
        let sigma = gamma.iter().zip(sums).map(|(g, s)| *g * s).sum::<F128>();
        (sigma + square(self.a) + eta * self.a, w)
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

/// The absolute trace `Tr` on the raw basis `β_j = from_raw(1 << j)`, as the
/// mask of the `j` with `Tr(β_j) = 1`, and the dual basis `α_j` with
/// `Tr(α_j β_h) = [j = h]`. `d_j` is bit `j` of the raw word, and `ρ = α_0`.
struct Basis {
    trace: u128,
    dual: [F128; BITS],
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
        Self {
            trace,
            dual: rows.map(|(_, inverse)| F128::from_raw(inverse)),
        }
    }

    fn trace(&self, x: F128) -> bool {
        (x.to_raw() & self.trace).count_ones() & 1 == 1
    }

    /// `Ψ[m][k] = Σ_j d_k(β_m bits[j]) α_j` for every `m` and `k`.
    fn psi(&self, bits: &[F128; BITS]) -> Vec<[F128; BITS]> {
        let row = |m: usize| {
            let mut row = [ZERO; BITS];
            for (&bit, &alpha) in bits.iter().zip(&self.dual) {
                let product = F128::from_raw(1 << m) * bit;
                for_bits(product, |k| {
                    row.get_mut(k).into_iter().for_each(|r| *r += alpha);
                });
            }
            row
        };
        (0..BITS).map(row).collect()
    }
}
