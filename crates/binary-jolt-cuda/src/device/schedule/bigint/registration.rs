//! Bind Xbigint registration to the observed transcript and device generation.

use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::bitz::bigint::BigintPlacement;
use binary_jolt_verifier::bitz::bridge::bigint::{
    class_draws, log_class_records, membership_points, registration_phase, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::leaves::BigintNativeEndpoint;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_transcript::ClearDomain;

use super::BigintScheduleError;
use crate::device::DeviceTable;

static NEXT_TOKEN_ID: AtomicU64 = AtomicU64::new(1);

/// Pre-bound execution route established before issuing any `CursorToken`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationRoute {
    /// Shared BitZ/Keccak ticks: the split precedes Xbigint registration.
    SharedKeccak { has_bigint: bool },
    /// Standalone Keccak follows the Xbigint front.
    StandaloneKeccak { has_bigint: bool },
    /// No Keccak present.
    BigintOnly { has_bigint: bool },
}

impl RegistrationRoute {
    pub fn has_bigint(self) -> bool {
        match self {
            Self::SharedKeccak { has_bigint }
            | Self::StandaloneKeccak { has_bigint }
            | Self::BigintOnly { has_bigint } => has_bigint,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationPhase {
    AfterArithmeticNormalize,
    AfterKeccakSplit,
    AfterBigintRegistration,
}

/// Cursor advance observed at the shared Keccak split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeccakCursorAdvance {
    pub vector_draws: usize,
    pub proof_fields: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakSplitReceipt {
    pub proof: ProofScope,
    pub cut: u64,
    pub generation: u64,
    pub proof_range: Range<usize>,
    pub poisoned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClassDrawRange {
    pub ordinal: usize,
    pub start: usize,
    pub len: usize,
}

pub struct BigintRegistrationReceipt {
    pub proof: ProofScope,
    pub registered: RegisteredBigint,
    pub vector_start: usize,
    pub draw_ranges: Vec<ClassDrawRange>,
    pub proof_range: Range<usize>,
    pub generation: u64,
}

/// Single-owner derivation of per-class registration vector ranges and
/// membership field count for an admitted `BigintPlacement`, delegating
/// class draw lengths and field counts directly to verifier-owned helpers.
pub(crate) fn expected_draw_ranges(
    placement: &BigintPlacement,
    start: usize,
) -> Result<(Vec<ClassDrawRange>, usize, usize), BigintScheduleError> {
    let mut cursor = start;
    let mut draw_ranges = Vec::with_capacity(placement.classes().len());
    let mut membership_fields = 0usize;
    for class in placement.classes() {
        let len = log_class_records(class);
        draw_ranges.push(ClassDrawRange {
            ordinal: class.ordinal(),
            start: cursor,
            len,
        });
        cursor = cursor
            .checked_add(len)
            .ok_or(BigintScheduleError::Shape("bigint draw cursor overflow"))?;
        let (fields, _) = class_draws(class.ordinal(), class.ports().is_some())
            .map_err(|_| BigintScheduleError::Shape("unknown bigint class ordinal"))?;
        membership_fields =
            membership_fields
                .checked_add(fields)
                .ok_or(BigintScheduleError::Shape(
                    "bigint membership field count overflow",
                ))?;
    }
    if cursor.saturating_sub(start) != registration_phase(placement).elements() {
        return Err(BigintScheduleError::Shape(
            "bigint registration phase mismatch",
        ));
    }
    Ok((draw_ranges, cursor, membership_fields))
}

/// Single-use cursor at the start or end of Xbigint registration.
#[derive(Debug)]
pub struct CursorToken {
    token_id: u64,
    proof: ProofScope,
    cut: u64,
    generation: u64,
    route: RegistrationRoute,
    phase: RegistrationPhase,
    duplex: EndState,
    vector_cursor: usize,
    proof_offset: usize,
    fault: Option<DeviceTable<u32>>,
}

impl CursorToken {
    fn check_fault(&self) -> Result<(), BigintScheduleError> {
        check_fault_table(self.fault.as_ref())
    }
}

fn check_fault_table(fault: Option<&DeviceTable<u32>>) -> Result<(), BigintScheduleError> {
    let Some(fault) = fault else {
        return Ok(());
    };
    let words = fault.to_host()?;
    if words.first().copied().unwrap_or(0) != 0 {
        return Err(BigintScheduleError::DeviceFault);
    }
    Ok(())
}

/// Per-generation gate enforcing single consumption, pre-bound route, pre-bound placement
/// and complete endpoint inventory (including `Omega` weights), exact scope/generation match,
/// duplex continuity, and the required entry phase.
#[derive(Debug)]
pub struct RegistrationGate {
    proof: ProofScope,
    cut: u64,
    generation: u64,
    route: RegistrationRoute,
    expected_placement: Option<BigintPlacement>,
    expected_endpoints: Vec<BigintNativeEndpoint>,
    consumed: BTreeSet<u64>,
    active_token: Option<u64>,
}

impl RegistrationGate {
    /// Binds the expected route, bigint placement, and native endpoint inventory upfront
    /// before any `CursorToken` can be issued.
    pub fn new(
        proof: ProofScope,
        cut: u64,
        generation: u64,
        route: RegistrationRoute,
        expected_placement: Option<&BigintPlacement>,
        expected_endpoints: &[BigintNativeEndpoint],
    ) -> Result<Self, BigintScheduleError> {
        let non_empty = expected_placement.is_some_and(|p| !p.classes().is_empty());
        if route.has_bigint() != non_empty {
            return Err(BigintScheduleError::Shape(
                "registration route disagrees with bigint placement occupancy",
            ));
        }
        if let Some(placement) = expected_placement.filter(|p| !p.classes().is_empty()) {
            validate_endpoints(placement, expected_endpoints)?;
        } else if !expected_endpoints.is_empty() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "endpoints supplied for configured-empty bigint placement",
            });
        }
        Ok(Self {
            proof,
            cut,
            generation,
            route,
            expected_placement: expected_placement.cloned(),
            expected_endpoints: expected_endpoints.to_vec(),
            consumed: BTreeSet::new(),
            active_token: None,
        })
    }

    pub fn issue_after_normalize(
        &mut self,
        transcript: &BinaryJoltTranscript,
        vector_cursor: usize,
        proof_offset: usize,
        fault: Option<DeviceTable<u32>>,
    ) -> Result<CursorToken, BigintScheduleError> {
        if self.active_token.is_some() || !self.consumed.is_empty() {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: self.active_token.unwrap_or(0),
            });
        }
        check_fault_table(fault.as_ref())?;
        let duplex = capture_duplex(transcript, "after_arithmetic_normalize")?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        Ok(CursorToken {
            token_id,
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            route: self.route,
            phase: RegistrationPhase::AfterArithmeticNormalize,
            duplex,
            vector_cursor,
            proof_offset,
            fault,
        })
    }

    /// Mints a single-use `AfterKeccakSplit` token on a `SharedKeccak` route once
    /// the K6 split proof fields and vector draws have been observed and absorbed
    /// by the shared Keccak chain before X registration.
    pub fn issue_after_observed_keccak_split(
        &mut self,
        transcript: &BinaryJoltTranscript,
        vector_cursor: usize,
        split: KeccakSplitReceipt,
        fault: Option<DeviceTable<u32>>,
    ) -> Result<CursorToken, BigintScheduleError> {
        if !matches!(self.route, RegistrationRoute::SharedKeccak { .. }) {
            return Err(BigintScheduleError::InvalidTransition {
                from: RegistrationPhase::AfterArithmeticNormalize,
                to: RegistrationPhase::AfterKeccakSplit,
            });
        }
        if self.active_token.is_some() || !self.consumed.is_empty() {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: self.active_token.unwrap_or(0),
            });
        }
        if split.poisoned {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "keccak split receipt is poisoned",
            });
        }
        if split.proof != self.proof || split.cut != self.cut || split.generation != self.generation
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        check_fault_table(fault.as_ref())?;
        let duplex = capture_duplex(transcript, "issue_after_observed_keccak_split")?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        let proof_offset = split.proof_range.end;
        Ok(CursorToken {
            token_id,
            proof: self.proof,
            cut: self.cut,
            generation: self.generation,
            route: self.route,
            phase: RegistrationPhase::AfterKeccakSplit,
            duplex,
            vector_cursor,
            proof_offset,
            fault,
        })
    }

    fn consume_and_check(
        &mut self,
        token: &CursorToken,
        transcript: &BinaryJoltTranscript,
        site: &'static str,
    ) -> Result<(), BigintScheduleError> {
        if token.proof != self.proof
            || token.cut != self.cut
            || token.generation != self.generation
            || token.route != self.route
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        if self.consumed.contains(&token.token_id) || self.active_token != Some(token.token_id) {
            return Err(BigintScheduleError::DuplicateToken {
                token_id: token.token_id,
            });
        }
        token.check_fault()?;
        let current = capture_duplex(transcript, site)?;
        if current != token.duplex {
            return Err(BigintScheduleError::StaleCursor { site });
        }
        let _ = self.consumed.insert(token.token_id);
        self.active_token = None;
        Ok(())
    }

    fn mint(
        &mut self,
        mut next: CursorToken,
        phase: RegistrationPhase,
        transcript: &BinaryJoltTranscript,
        site: &'static str,
    ) -> Result<CursorToken, BigintScheduleError> {
        let duplex = capture_duplex(transcript, site)?;
        let token_id = NEXT_TOKEN_ID.fetch_add(1, Ordering::Relaxed);
        self.active_token = Some(token_id);
        next.token_id = token_id;
        next.phase = phase;
        next.duplex = duplex;
        Ok(next)
    }

    /// X `BigintRegistration` node: requires `AfterKeccakSplit` on `SharedKeccak` routes
    /// and `AfterArithmeticNormalize` on non-shared routes. Verifies placement and endpoints
    /// match the pre-bound inventory before drawing.
    pub fn register_bigint(
        &mut self,
        mut token: CursorToken,
        placement: &BigintPlacement,
        endpoints: &[BigintNativeEndpoint],
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut impl VectorChallenges<BinaryJoltTranscript>,
    ) -> Result<(CursorToken, BigintRegistrationReceipt), BigintScheduleError> {
        let expected_phase = match self.route {
            RegistrationRoute::SharedKeccak { .. } => RegistrationPhase::AfterKeccakSplit,
            RegistrationRoute::StandaloneKeccak { .. } | RegistrationRoute::BigintOnly { .. } => {
                RegistrationPhase::AfterArithmeticNormalize
            }
        };
        if token.phase != expected_phase {
            return Err(BigintScheduleError::InvalidTransition {
                from: token.phase,
                to: RegistrationPhase::AfterBigintRegistration,
            });
        }
        if placement.classes().is_empty() || !self.route.has_bigint() {
            return Err(BigintScheduleError::EmptyPlacementRegistration);
        }
        if self.expected_placement.as_ref() != Some(placement) {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "bigint placement disagrees with pre-bound registration gate",
            });
        }
        validate_endpoints(placement, endpoints)?;
        if endpoints != self.expected_endpoints.as_slice() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "bigint endpoints disagree with pre-bound inventory",
            });
        }
        let vector_start = token.vector_cursor;
        let (draw_ranges, cursor, membership_fields) =
            expected_draw_ranges(placement, vector_start)?;
        let proof_start = token.proof_offset;
        let proof_end = proof_start
            .checked_add(membership_fields)
            .ok_or(BigintScheduleError::Shape("bigint proof offset overflow"))?;
        self.consume_and_check(&token, transcript, "register_bigint")?;

        let taus = membership_points(placement, (&mut *transcript, &mut *vectors))?;
        let registered = RegisteredBigint::with_masses(
            &ClearDomain,
            placement,
            endpoints,
            (taus, None),
            transcript,
        )?;
        let proof = token.proof;
        let generation = token.generation;
        token.vector_cursor = cursor;
        token.proof_offset = proof_end;
        let next = self.mint(
            token,
            RegistrationPhase::AfterBigintRegistration,
            transcript,
            "register_bigint",
        )?;
        Ok((
            next,
            BigintRegistrationReceipt {
                proof,
                registered,
                vector_start,
                draw_ranges,
                proof_range: proof_start..proof_end,
                generation,
            },
        ))
    }
}

fn capture_duplex(
    transcript: &BinaryJoltTranscript,
    site: &'static str,
) -> Result<EndState, BigintScheduleError> {
    EndState::capture(transcript).map_err(|_| BigintScheduleError::StaleCursor { site })
}

fn validate_endpoints(
    placement: &BigintPlacement,
    endpoints: &[BigintNativeEndpoint],
) -> Result<(), BigintScheduleError> {
    if endpoints.is_empty() {
        return Err(BigintScheduleError::PoisonedEndpoint {
            reason: "nonempty bigint placement requires native arithmetic endpoints",
        });
    }
    let valid_ordinals: BTreeSet<usize> = placement
        .classes()
        .iter()
        .map(|class| class.ordinal())
        .collect();
    let mut covered_pre = BTreeSet::new();
    let mut covered_post = BTreeSet::new();
    for endpoint in endpoints {
        if !valid_ordinals.contains(&endpoint.ordinal) {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "endpoint ordinal not present in placement",
            });
        }
        if endpoint.weights.is_empty() {
            return Err(BigintScheduleError::PoisonedEndpoint {
                reason: "native bigint endpoint carries empty weights",
            });
        }
        match endpoint.source {
            SourceId::RamPre => {
                let _ = covered_pre.insert(endpoint.ordinal);
            }
            SourceId::RamPost => {
                let _ = covered_post.insert(endpoint.ordinal);
            }
            _ => {
                return Err(BigintScheduleError::PoisonedEndpoint {
                    reason: "native bigint endpoint must target RAM source",
                });
            }
        }
    }
    if covered_pre != valid_ordinals || covered_post != valid_ordinals {
        return Err(BigintScheduleError::PoisonedEndpoint {
            reason: "every placed bigint class must supply RamPre and RamPost endpoints",
        });
    }
    Ok(())
}
