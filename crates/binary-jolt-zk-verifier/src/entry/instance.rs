//! The execution instance of an unadvised Single: `proof_nonce || W(8,role) || S || W(c) ||
//! Q || cuts || native_R || V || integer_R || B || Ablock` with `c = 0` and empty `Q`, `cuts`
//! and `Ablock`.

use binary_jolt_arith::family::capacity::{RecordType, Reservation, Reservations};
use binary_jolt_arith::family::planner::PLACEMENT_RULE_VERSION;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::bitz::plan::BitzVersion;
use binary_jolt_verifier::format::ProofKind;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::{Digest256, Integers128, PayloadBuffer, PayloadError, Word};
use binary_jolt_zk_common::Role;

use super::{Context, Header, NONCE_BYTES};

/// The provisional work cap of the Xbigint model (`specs/zk-bitz.md`, "Planner and admission").
const XBIGINT_CAP: u64 = 160_000;

/// The public inputs of one execution instance.
pub(crate) struct Inputs<'a> {
    pub nonce: &'a [u8; NONCE_BYTES],
    /// `log_T, log_K_bytecode, log_K_ram, lowest_address, entry_pc`.
    pub dimensions: [u64; 5],
    pub statement: &'a Statement,
    pub program: &'a [u8; 32],
    pub registration: [u8; 32],
    pub configuration: Configuration,
    pub suite: HashSuite,
    pub reservations: &'a Reservations,
}

impl<'a> Inputs<'a> {
    /// The inputs of the unadvised Single that `header` declares under `context`.
    pub(crate) fn single(context: &Context<'a>, header: &'a Header<'_>) -> Self {
        let metadata = context.metadata;
        Self {
            nonce: header.nonce,
            dimensions: [
                u64::from(header.log_T.get()),
                metadata.geometry.log_K_bytecode() as u64,
                u64::from(header.log_K_ram),
                metadata.lowest_address,
                metadata.entry_pc,
            ],
            statement: context.statement,
            program: context.program,
            registration: context.row.digest().0,
            configuration: context.row.fields().configuration,
            suite: context.row.hash_suite(),
            reservations: &header.reservations,
        }
    }

    pub(crate) fn instance(&self) -> Result<PayloadBuffer, PayloadError> {
        let mut out = PayloadBuffer::new();
        out.push(&Integers128::new(&[u128::from_le_bytes(*self.nonce)], 1)?);
        push_words(
            &mut out,
            &[ProofKind::ZkExecution as u64, Role::Single.code()],
        )?;
        out.push_statement(self.dimensions, &self.statement.device, self.program)?;
        push_words(&mut out, &[0])?;
        let integer = self.configuration.m() || self.configuration.xbigint();
        let r = Digest256(self.registration);
        if !integer {
            out.push(&r);
        }
        out.push_records(self.reservations)?;
        if integer {
            out.push(&r);
        }
        self.push_model(&mut out)?;
        Ok(out)
    }

    /// `B`: nothing without a BitZ model, else `Tag(p7) || placement || Tag(bitz/model) ||
    /// W(1, cap, t)`, where the tag code `t` adds 1 for reserved M classes
    /// and 2 for reserved Xbigint classes, and `U` lists those classes.
    #[expect(
        clippy::expect_used,
        reason = "a subsequence of ordered reservations is ordered"
    )]
    fn push_model(&self, out: &mut PayloadBuffer) -> Result<(), PayloadError> {
        let (model, cap) = if self.configuration.xbigint() {
            ("bitz/xbigint", XBIGINT_CAP)
        } else if self.configuration.m() {
            ("bitz/m", BitzVersion::DEFAULT.work_budget)
        } else {
            return Ok(());
        };
        let integer = self.reservations.iter().filter(|e| e.ty().is_integer());
        let u = Reservations::new(integer.copied()).expect("a subsequence keeps the order");
        let bigint = |e: &Reservation| matches!(e.ty(), RecordType::Bigint(_));
        let t = u
            .iter()
            .fold(0u64, |t, e| t | if bigint(e) { 2 } else { 1 });
        let [log_T, _, log_ram, ..] = self.dimensions;
        let mut placement = PayloadBuffer::new();
        placement.push_tag("placement");
        placement.push(&Digest256(self.registration));
        push_words(
            &mut placement,
            &[PLACEMENT_RULE_VERSION.into(), log_T, log_ram, t],
        )?;
        placement.push_records(self.reservations)?;
        placement.push_records(&u)?;
        out.push_tag("p7");
        out.push(&Digest256(self.suite.digest(&placement.into_bytes())));
        out.push_tag(model);
        push_words(out, &[1, cap, t])
    }
}

fn push_words(out: &mut PayloadBuffer, values: &[u64]) -> Result<(), PayloadError> {
    for &value in values {
        out.push(&Word::new(value, u64::MAX)?);
    }
    Ok(())
}
