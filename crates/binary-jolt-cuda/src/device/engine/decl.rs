//! Declarative sumcheck batch model (`BatchDecl`, `MemberDecl`, `PhaseDecl`, `Expr`).
//!
//! Each batch declares its members, phase schedule, per-round algebraic expression,
//! bind order (`RowsFirst` vs `BitsLate`), evaluation strategy, and terminal openings.
//! The planner validates and lowers these declarations into a single device launch
//! sequence without per-family schedule state machines.

use jolt_field::{One, Zero, F128};

use super::error::EngineError;

/// Maximum members handled by one device `BatchState`.
pub const MAX_MEMBERS: usize = 3;

/// Identifies an input or intermediate column table in an [`Expr`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TableRef {
    pub id: u16,
    pub name: &'static str,
}

/// Identifies a verifier equality point (`tau`, `r_cycle`, `a_ram`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PointRef {
    pub id: u16,
    pub name: &'static str,
}

/// Identifies a runtime scalar (batching coefficient, challenge, or constant).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScalarRef {
    pub id: u16,
    pub name: &'static str,
}

/// Order in which a multi-dimensional member binds its variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindOrder {
    /// Bind inner/row variables first, then cycle variables (default `spartan.outer`).
    RowsFirst,
    /// Bind cycle variables first, then the 6 row/bit variables last.
    BitsLate,
}

/// Physical execution strategy selected for a phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Packed 64-row lookup kernel for `spartan.outer` row rounds (`0..6`), followed by
    /// 2 decoded cycle rounds and fused ping-pong bank rounds.
    OuterPackedRows,
    /// Streaming cycle-first kernel for `spartan.outer` under [`BindOrder::BitsLate`],
    /// ending with `[3][64]` in the universal tail kernel.
    OuterBitsLate,
    /// Dual telescoping 2-bit packed register address scan (`BITS` in `{5, 6}`).
    RegistersAddressScan,
    /// Coalesced register cycle decode (`0..2`) feeding fused ping-pong banks.
    RegistersCycleDecode,
    /// Zero-atomic stable radix-sorted segmented RAM address scan (2-bit packed).
    RamAddressScan,
    /// Coalesced RAM cycle decode (`0..2`) feeding fused ping-pong banks.
    RamCycleDecode,
    /// Coalesced RAM output check decode (`0..2`) feeding fused ping-pong banks.
    RamOutputDecode,
    /// Generic fused bind-and-evaluate kernel (`bje_round_fused`).
    FusedBank,
}

/// Codegen summand family matching `cuda/engine/round.cu::SummandKind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum SummandKind {
    /// `A * B + C` (degree 2 inner product -> degree 3 with Gruen `eq`).
    SpartanOuter = 0,
    /// `X * Y` (degree 2 inner product -> degree 3 with Gruen `eq`).
    PairQuad = 1,
    /// `(lo + hi * p) * val` (degree 3 inner product -> degree 4 with Gruen `eq`).
    PairedReg = 2,
}

impl SummandKind {
    /// Number of dense columns stored in each bank for this summand.
    pub const fn cols(self) -> usize {
        match self {
            Self::SpartanOuter => 3,
            Self::PairQuad => 2,
            Self::PairedReg => 4,
        }
    }

    /// Gruen round polynomial degree (`inner_degree + 1`).
    pub const fn gruen_degree(self) -> u8 {
        match self {
            Self::SpartanOuter | Self::PairQuad => 3,
            Self::PairedReg => 4,
        }
    }
}

/// Algebraic expression tree for a phase's per-entry summand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    /// Multilinear table value at the current index.
    Table(TableRef),
    /// Equality weight `eq(point, index)`.
    Eq(PointRef),
    /// Runtime scalar factor.
    Scalar(ScalarRef),
    /// Compile-time field constant (`0` or `1` or arbitrary `F128`).
    Const(F128),
    /// Characteristic-2 sum (`a ^ b`).
    Add(Box<Expr>, Box<Expr>),
    /// Field product (`a * b`).
    Mul(Box<Expr>, Box<Expr>),
    /// Sparse address-then-cycle read-checking summand `eq(r_cycle) * Sel(addr, j) * Val(addr, j)`.
    ReadChecking {
        selector: TableRef,
        value: TableRef,
        cycle_point: PointRef,
        has_protection: bool,
    },
}

impl Expr {
    pub fn table(id: u16, name: &'static str) -> Self {
        Self::Table(TableRef { id, name })
    }

    pub fn eq_point(id: u16, name: &'static str) -> Self {
        Self::Eq(PointRef { id, name })
    }

    pub fn scalar(id: u16, name: &'static str) -> Self {
        Self::Scalar(ScalarRef { id, name })
    }

    #[expect(
        clippy::should_implement_trait,
        reason = "AST builder constructors paired with Expr::Add and Expr::Mul"
    )]
    pub fn add(lhs: Self, rhs: Self) -> Self {
        Self::Add(Box::new(lhs), Box::new(rhs))
    }

    #[expect(
        clippy::should_implement_trait,
        reason = "AST builder constructors paired with Expr::Add and Expr::Mul"
    )]
    pub fn mul(lhs: Self, rhs: Self) -> Self {
        Self::Mul(Box::new(lhs), Box::new(rhs))
    }

    /// Maximum univariate degree in a single bound sumcheck variable.
    pub fn univariate_degree(&self) -> u8 {
        match self {
            Self::Table(_) | Self::Eq(_) => 1,
            Self::Scalar(_) | Self::Const(_) => 0,
            Self::Add(a, b) => a.univariate_degree().max(b.univariate_degree()),
            Self::Mul(a, b) => a.univariate_degree().saturating_add(b.univariate_degree()),
            Self::ReadChecking { .. } => 2,
        }
    }

    /// Evaluates the expression on concrete field assignments (CPU reference).
    pub fn eval(
        &self,
        tables: &[F128],
        points: &[F128],
        scalars: &[F128],
    ) -> Result<F128, EngineError> {
        match self {
            Self::Table(t) => tables
                .get(usize::from(t.id))
                .copied()
                .ok_or(EngineError::InvalidDecl("table index out of bounds")),
            Self::Eq(p) => points
                .get(usize::from(p.id))
                .copied()
                .ok_or(EngineError::InvalidDecl("point index out of bounds")),
            Self::Scalar(s) => scalars
                .get(usize::from(s.id))
                .copied()
                .ok_or(EngineError::InvalidDecl("scalar index out of bounds")),
            Self::Const(c) => Ok(*c),
            Self::Add(a, b) => {
                Ok(a.eval(tables, points, scalars)? + b.eval(tables, points, scalars)?)
            }
            Self::Mul(a, b) => {
                Ok(a.eval(tables, points, scalars)? * b.eval(tables, points, scalars)?)
            }
            Self::ReadChecking {
                selector,
                value,
                cycle_point,
                ..
            } => {
                let s = tables
                    .get(usize::from(selector.id))
                    .copied()
                    .ok_or(EngineError::InvalidDecl("selector index out of bounds"))?;
                let v = tables
                    .get(usize::from(value.id))
                    .copied()
                    .ok_or(EngineError::InvalidDecl("value index out of bounds"))?;
                let eq = points
                    .get(usize::from(cycle_point.id))
                    .copied()
                    .ok_or(EngineError::InvalidDecl("cycle point index out of bounds"))?;
                Ok(eq * s * v)
            }
        }
    }

    /// Infers the generated CUDA summand recipe when this expression is a Gruen cycle
    /// phase `eq(tau) * inner`.
    pub fn gruen_summand(&self) -> Option<SummandKind> {
        let Self::Mul(lhs, rhs) = self else {
            return None;
        };
        let inner = match (lhs.as_ref(), rhs.as_ref()) {
            (Self::Eq(_), inner) | (inner, Self::Eq(_)) => inner,
            _ => return None,
        };
        match inner {
            // A * B + C
            Self::Add(a, b) => match (a.as_ref(), b.as_ref()) {
                (Self::Mul(x, y), Self::Table(_)) | (Self::Table(_), Self::Mul(x, y))
                    if matches!((x.as_ref(), y.as_ref()), (Self::Table(_), Self::Table(_))) =>
                {
                    Some(SummandKind::SpartanOuter)
                }
                _ => None,
            },
            // X * Y or (lo + hi * p) * val
            Self::Mul(x, y) => match (x.as_ref(), y.as_ref()) {
                (Self::Table(_), Self::Table(_)) => Some(SummandKind::PairQuad),
                (Self::Add(a, b), Self::Table(_)) | (Self::Table(_), Self::Add(a, b)) => {
                    match (a.as_ref(), b.as_ref()) {
                        (Self::Table(_), Self::Mul(u, v)) | (Self::Mul(u, v), Self::Table(_))
                            if matches!(
                                (u.as_ref(), v.as_ref()),
                                (Self::Table(_), Self::Table(_))
                            ) =>
                        {
                            Some(SummandKind::PairedReg)
                        }
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }
}

/// Kind of phase within a [`MemberDecl`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhaseKind {
    /// Degree-2 address rounds with 2-bit packed scan and cached odd rounds.
    AddressScan,
    /// Gruen-factored equality rounds (`eq(tau, X) * q(X)`) with running-claim recovery.
    Gruen {
        summand: SummandKind,
        decoded_rounds: usize,
    },
}

/// One contiguous phase of a sumcheck member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhaseDecl {
    pub name: &'static str,
    pub rounds: usize,
    pub degree: u8,
    pub kind: PhaseKind,
    pub strategy: Strategy,
    pub expr: Expr,
}

/// Terminal evaluation emitted by a member after its final round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvalDecl {
    pub name: &'static str,
    pub count: usize,
    pub requires_operand_claims: bool,
    pub adds_io_extra: bool,
}

/// Declaration of one sumcheck member inside a batch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberDecl {
    pub name: &'static str,
    /// Batch round at which this member starts (`0` for the longest member).
    pub offset: usize,
    /// Bind order for multi-dimensional members.
    pub bind_order: BindOrder,
    /// Ordered phases (e.g. `[AddressScan, Gruen]` for memory read checks).
    pub phases: Vec<PhaseDecl>,
    /// Terminal opening specification.
    pub eval: EvalDecl,
    /// Whether the honest initial claim is known to the device at round 0
    /// (allows dropping `at_one` even on the member's very first Gruen round).
    pub initial_claim_known: bool,
}

impl MemberDecl {
    /// Total active rounds across all phases.
    pub fn total_rounds(&self) -> usize {
        self.phases.iter().map(|p| p.rounds).sum()
    }

    /// Batch round at which this member finishes (exclusive).
    pub fn end(&self) -> usize {
        self.offset + self.total_rounds()
    }

    /// Per-round polynomial degree vector in local round order.
    pub fn degrees(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.total_rounds());
        for phase in &self.phases {
            out.extend(std::iter::repeat_n(phase.degree, phase.rounds));
        }
        out
    }

    /// First local round index at which Gruen factoring begins (or `total_rounds()` if none).
    pub fn gruen_start(&self) -> usize {
        let mut idx = 0;
        for phase in &self.phases {
            if matches!(phase.kind, PhaseKind::Gruen { .. }) {
                return idx;
            }
            idx += phase.rounds;
        }
        idx
    }

    /// Returns the Gruen summand kind if this member has a Gruen phase.
    pub fn gruen_summand(&self) -> Option<SummandKind> {
        self.phases.iter().find_map(|p| match p.kind {
            PhaseKind::Gruen { summand, .. } => Some(summand),
            PhaseKind::AddressScan => None,
        })
    }
}

/// Declaration of a full sumcheck batch (e.g. `spartan.outer` or `memory.read`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchDecl {
    pub name: &'static str,
    pub members: Vec<MemberDecl>,
}

impl BatchDecl {
    /// Total rounds across the batch.
    pub fn total_rounds(&self) -> usize {
        self.members.iter().map(MemberDecl::end).max().unwrap_or(0)
    }

    /// Total terminal outputs emitted across all members in order.
    pub fn total_outputs(&self) -> usize {
        self.members.iter().map(|m| m.eval.count).sum()
    }

    /// Joint degree of batch round `round`.
    pub fn joint_degree(&self, round: usize) -> u8 {
        self.members
            .iter()
            .filter_map(|m| {
                let local = round.checked_sub(m.offset)?;
                let mut rem = local;
                for phase in &m.phases {
                    if rem < phase.rounds {
                        return Some(phase.degree);
                    }
                    rem -= phase.rounds;
                }
                None
            })
            .max()
            .unwrap_or(1)
    }

    /// Validates structural and algebraic invariants of the batch declaration.
    pub fn validate(&self) -> Result<(), EngineError> {
        if self.members.is_empty() || self.members.len() > MAX_MEMBERS {
            return Err(EngineError::InvalidDecl(
                "batch must contain between 1 and 3 members",
            ));
        }
        let total = self.total_rounds();
        if total == 0 {
            return Err(EngineError::InvalidDecl(
                "batch must contain at least one round",
            ));
        }
        for member in &self.members {
            if member.phases.is_empty() {
                return Err(EngineError::InvalidDecl(
                    "member must declare at least one phase",
                ));
            }
            let mut saw_gruen = false;
            for phase in &member.phases {
                if phase.rounds == 0 {
                    return Err(EngineError::InvalidDecl(
                        "phase must declare at least one round",
                    ));
                }
                if phase.degree == 0 {
                    return Err(EngineError::InvalidDecl("phase degree must be positive"));
                }
                let expr_deg = phase.expr.univariate_degree();
                if expr_deg > phase.degree {
                    return Err(EngineError::InvalidDecl(
                        "expression univariate degree exceeds declared phase degree",
                    ));
                }
                match phase.kind {
                    PhaseKind::AddressScan => {
                        if saw_gruen {
                            return Err(EngineError::InvalidDecl(
                                "address phase cannot follow a Gruen phase",
                            ));
                        }
                        if phase.degree != 2 {
                            return Err(EngineError::InvalidDecl(
                                "address scan phase must have degree 2",
                            ));
                        }
                    }
                    PhaseKind::Gruen { summand, .. } => {
                        saw_gruen = true;
                        if phase.degree != summand.gruen_degree() {
                            return Err(EngineError::InvalidDecl(
                                "Gruen phase degree does not match summand recipe",
                            ));
                        }
                        if phase.expr.gruen_summand() != Some(summand) {
                            return Err(EngineError::InvalidDecl(
                                "Gruen phase expression does not match summand recipe",
                            ));
                        }
                    }
                }
            }
            if member.eval.count == 0 {
                return Err(EngineError::InvalidDecl(
                    "member must emit at least one terminal evaluation",
                ));
            }
            if member.end() > total {
                return Err(EngineError::InvalidDecl(
                    "member end exceeds batch round count",
                ));
            }
        }
        Ok(())
    }
}

/// Evaluates `spartan.outer` expression `eq(tau) * (a * b + c)` directly on field scalars.
pub fn eval_spartan_outer_expr(eq_w: F128, a: F128, b: F128, c: F128) -> Result<F128, EngineError> {
    let expr = Expr::mul(
        Expr::eq_point(0, "tau"),
        Expr::add(
            Expr::mul(Expr::table(0, "az"), Expr::table(1, "bz")),
            Expr::table(2, "cz"),
        ),
    );
    expr.eval(&[a, b, c], &[eq_w], &[F128::zero(), F128::one()])
}
