use super::{memory::Memory, CycleSession, RouterSession};
use crate::commitment::BitsCommitmentScheme;
use crate::domain::{clear, StageDomain};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::stages::{
    link::keccak::{framework::KeccakChain, RoutedClaims},
    reduce::{
        cycles::{
            family::{FamilyClaims, TensorClaim},
            verify::{self as reduce_cycles, Reduced},
        },
        ports::{PortClaims, PortEndpoint},
    },
};
use crate::statement::CheckedInputs;
use crate::transcript::SessionTranscript;
use jolt_verifier::VerifierError;

pub(super) fn verify_stream<S: BitsCommitmentScheme, T: SessionTranscript, D: StageDomain>(
    checked: &CheckedInputs<'_, S>,
    router: &mut RouterSession<'_, '_, T, S::VerifierState, D::Value>,
    cycles: CycleSession<D::Value>,
    memory: &mut Memory<D::Value>,
    integer_claims: Option<Vec<TensorClaim>>,
    domain: &mut D,
) -> Result<Reduced<D::Value>, BinaryJoltVerifierError> {
    let binary = memory.binary.take();
    let mut ports = memory.ports.take();
    let mut ports_ran = false;
    let reduction = reduce_cycles::verify_stream(
        checked,
        &mut router.channel,
        &router.slots,
        &cycles.output,
        &memory.read,
        &memory.value,
        &memory.bytecode,
        cycles.columns,
        |_| {
            ports_ran = ports.is_some();
            family_claims(
                checked,
                integer_claims,
                router.arithmetic_claims.take(),
                binary,
                router.keccak.take(),
                router.bigint_claims.take(),
                ports.take().map(|p| (p, router.straddles.claims())),
            )
        },
        domain,
    )
    .map_err(|error| in_batch(error, "reduce.cycles"))?;
    if checked.ports_present() != ports_ran {
        return Err(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape,
        ));
    }
    Ok(reduction)
}

pub(super) fn in_batch(
    error: BinaryJoltVerifierError,
    batch: &'static str,
) -> BinaryJoltVerifierError {
    if matches!(error, BinaryJoltVerifierError::Wire { .. }) {
        error
    } else {
        error.in_batch(batch)
    }
}

/// The family claims in kind order. The binary families' claims are domain
/// values; the M, Keccak, Xbigint and port claims are field elements, which
/// only a clear domain reaches.
#[expect(
    clippy::type_complexity,
    reason = "each family's claims as its stage hands them over"
)]
fn family_claims<S: BitsCommitmentScheme, V: 'static>(
    checked: &CheckedInputs<'_, S>,
    integer_claims: Option<Vec<TensorClaim>>,
    arithmetic_claims: Option<Vec<TensorClaim>>,
    binary_claims: Option<Vec<TensorClaim<V>>>,
    keccak_chain: Option<KeccakChain<'_, V>>,
    bigint: Option<Vec<TensorClaim>>,
    port_endpoints: Option<(Vec<PortEndpoint<V>>, Vec<TensorClaim<V>>)>,
) -> Result<Option<FamilyClaims<V>>, BinaryJoltVerifierError> {
    const M: &str = "M record reduction";
    let mut claims = None::<FamilyClaims<V>>;
    if let Some(integer_claims) = integer_claims.filter(|claims| !claims.is_empty()) {
        claims.get_or_insert_default().extend_integer(
            checked
                .families()
                .integer_placement()
                .ok_or(ProofDecodeError::ProofShape)?,
            clear(integer_claims, M)?,
        )?;
    }
    if let Some(extra) = arithmetic_claims.filter(|claims| !claims.is_empty()) {
        claims
            .get_or_insert_default()
            .extend_integer_advice(clear(extra, M)?)?;
    }
    if let Some(extra) = binary_claims {
        claims
            .get_or_insert_default()
            .extend_binary(checked.families(), extra)?;
    }
    if keccak_chain.is_none() && bigint.is_none() && port_endpoints.is_none() {
        return Ok(claims);
    }
    const PORTS: &str = "Keccak, Xbigint and port claims";
    let mut claims: Option<FamilyClaims> = clear(claims, PORTS)?;
    let keccak = (keccak_chain.map(KeccakChain::finish).transpose()?)
        .map(|keccak| clear::<_, RoutedClaims>(keccak, PORTS))
        .transpose()?;
    let ports = port_endpoints
        .map(|(endpoints, delta)| {
            let delta: Vec<TensorClaim> = clear(delta, PORTS)?;
            let endpoints: Vec<PortEndpoint> = clear(endpoints, PORTS)?;
            let ports = PortClaims::new_fused(checked.port_families().families(), endpoints)
                .map_err(VerifierError::from)?;
            Ok::<_, BinaryJoltVerifierError>((ports, delta))
        })
        .transpose()?;
    let (keccak, bigint) = match ports {
        Some((mut ports, delta)) => {
            claims
                .get_or_insert_default()
                .extend_straddles(ports.take_straddles(delta));
            ports.join(keccak, bigint)?
        }
        None => (keccak, bigint),
    };
    if let Some(extra) = keccak {
        claims.get_or_insert_default().extend_keccak(extra)?;
    }
    if let Some(bigint) = bigint {
        claims.get_or_insert_default().extend_bigint(bigint)?;
    }
    clear(claims, PORTS)
}
