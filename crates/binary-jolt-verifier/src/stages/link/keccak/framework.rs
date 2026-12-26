//! Record hosting and the complete native Keccak obligation bundle.

use super::{Proof, RoutedClaims, Routing};
use crate::bitz::bridge::ports::OffsetGather;
use crate::domain::{clear, StageDomain};
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{StreamPhases, VectorChallenges};
use crate::proof::stream::{Source, Stream};
use crate::stages::engine::Endpoint;
use crate::stages::link::keccak_port::link::{
    self as port, keccak_address_event, EarlyLink, KeccakPortLinkDraw, KeccakPortProof,
    LinkGeometry, LinkMember, LinkOutput,
};
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::memory::bytecode::verify as bytecode;
use crate::stages::reduce::cycles::family::TensorClaim;
use crate::statement::KeccakPortFamily;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::any::Any;

pub(crate) const RECORD_LINK: &str = "Keccak record link";

pub fn error(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.families:Keccak".to_owned(),
        reason: reason.to_string(),
    }
}

struct PartitionHost<'a> {
    shape: &'a KeccakPortShape,
    geometry: &'a LinkGeometry,
    prepared: Option<(KeccakPortLinkDraw, usize)>,
    endpoint: Option<Vec<TensorClaim>>,
}

pub struct EarlyMembers {
    pub addresses: Vec<F128>,
    partitions: Vec<Partition>,
}

/// One partition's sent output order and its early members with their degrees and inputs.
type Partition = (Vec<LinkOutput>, Vec<(LinkMember, Vec<usize>, F128)>);

impl EarlyMembers {
    /// Each partition's sent outputs and early members, as batch
    /// `memory.bytecode` hosts them.
    pub fn senders(&self) -> Vec<bytecode::Partition<'_>> {
        (self.partitions.iter())
            .map(|(wire, members)| {
                let members = members.iter().map(|(m, d, c)| (m, &d[..], *c));
                (&wire[..], members.collect())
            })
            .collect()
    }

    /// Builds the partition's early members and marks it prepared, after
    /// checking a typed record's `outputs` count against the partition.
    fn push(
        &mut self,
        partition: &mut PartitionHost<'_>,
        link: &EarlyLink<'_>,
        (address, outputs): (F128, Option<usize>),
        draw: KeccakPortLinkDraw,
    ) -> Result<(), BinaryJoltVerifierError> {
        let early = partition.shape.early_members(link, address, &draw)?;
        if outputs.is_some_and(|count| count != partition.shape.link_output_iter().count()) {
            return Err(port::error("Keccak early link dimensions").into());
        }
        partition.prepared = Some((draw, early.len()));
        let members = early.into_iter().map(|(m, c)| {
            let degrees = m.check().degrees();
            (m, degrees, c)
        });
        self.addresses.push(address);
        (self.partitions).push((partition.shape.link_outputs(), members.collect()));
        Ok(())
    }
}

pub struct KeccakChain<'a, V = F128> {
    partitions: Vec<PartitionHost<'a>>,
    native: Option<RoutedClaims<V>>,
    component: Option<&'a KeccakPortProof>,
}

impl<'a> KeccakChain<'a> {
    pub fn port<T: FieldTranscript<F128>>(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
        proof: &'a KeccakPortProof,
        channels: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        let mut chain = Self::new(tables, geometries, proof)?;
        chain.verify_native(channels)?;
        Ok(chain)
    }

    /// `memory.bytecode` hosts each occupied partition's early members.
    pub(crate) fn new(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
        proof: &'a KeccakPortProof,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if tables.len() != proof.records.len() {
            return Err(error("Keccak record proof inventory mismatch").into());
        }
        let mut chain = Self::from_layout(tables, geometries)?;
        chain.component = Some(proof);
        Ok(chain)
    }

    pub(crate) fn verify_native<T: FieldTranscript<F128>>(
        &mut self,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.native.is_none() {
            self.native = Some(
                self.routing((transcript, vectors))?
                    .verify(self.input()?.0, (transcript, vectors))?,
            );
        }
        Ok(())
    }
}

impl<'a, V: Any> KeccakChain<'a, V> {
    /// The layout alone determines routing and the number of record hosts.
    pub fn from_layout(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
    ) -> Result<Self, BinaryJoltVerifierError> {
        if tables.len() != geometries.len() {
            return Err(error("Keccak record proof inventory mismatch").into());
        }
        let partitions = tables
            .iter()
            .zip(geometries)
            .map(|(table, geometry)| PartitionHost {
                shape: &table.shape,
                geometry,
                prepared: None,
                endpoint: None,
            })
            .collect();
        Ok(Self {
            partitions,
            native: None,
            component: None,
        })
    }

    pub(crate) fn routing<T: FieldTranscript<F128>>(
        &self,
        channels: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Routing, BinaryJoltVerifierError> {
        let geometry = self
            .partitions
            .iter()
            .map(|partition| partition.geometry.routing(partition.shape))
            .collect::<Result<Vec<_>, _>>()?;
        Routing::joint(geometry, channels)
    }

    pub(crate) fn input(&self) -> Result<(&'a Proof, &'a [u8]), VerifierError> {
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        Ok((&proof.native, &proof.ticks))
    }

    pub(crate) fn set_native(&mut self, native: RoutedClaims<V>) {
        self.native = Some(native);
    }

    pub fn verify_native_stream<
        'wire,
        S: Source<'wire>,
        T: FieldTranscript<F128>,
        D: StageDomain<Value = V>,
    >(
        &mut self,
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'wire, S>,
        domain: &mut D,
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.native.is_none() {
            let routing =
                phases.with(stream, transcript, |t, vectors| self.routing((t, vectors)))?;
            self.native = Some(routing.verify_stream(transcript, phases, stream, domain)?);
        }
        Ok(())
    }

    pub(crate) fn register_ram<D: StageDomain<Value = V>>(
        &mut self,
        domain: &D,
        transcript: &mut impl FieldTranscript<F128>,
    ) -> Result<[OffsetGather<V>; 2], BinaryJoltVerifierError> {
        self.native
            .as_mut()
            .ok_or_else(|| error("Keccak GKR was not completed"))?
            .register_ram(domain, transcript)
    }

    /// Protects each record draw and binds the address shares before the
    /// host inputs, and returns each partition's early members.
    pub fn prepare_host<T: FieldTranscript<F128>>(
        &mut self,
        links: &[EarlyLink<'_>],
        r_bit: &[F128],
        r_3: &[F128],
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<EarlyMembers, BinaryJoltVerifierError> {
        if self.partitions.len() != links.len() {
            return Err(error("Keccak early link inventory").into());
        }
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        let mut early = EarlyMembers {
            addresses: Vec::new(),
            partitions: Vec::new(),
        };
        for ((partition, link), record) in self.partitions.iter_mut().zip(links).zip(&proof.records)
        {
            if partition.prepared.is_some() {
                return Err(error("Keccak record host prepared twice").into());
            }
            if link.r_bit != r_bit || link.r_3 != r_3 {
                return Err(error("Keccak early link at other points").into());
            }
            let draw = (partition.shape).open_link(record.address, transcript, vectors)?;
            let outputs = Some(record.outputs.len());
            early.push(partition, link, (record.address, outputs), draw)?;
        }
        Ok(early)
    }

    pub(crate) fn draw_records<T: FieldTranscript<F128>, D: StageDomain>(
        &mut self,
        links: &[EarlyLink<'_>],
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'_>,
        domain: &mut D,
    ) -> Result<EarlyMembers, BinaryJoltVerifierError> {
        if self.partitions.len() != links.len() {
            return Err(error("Keccak early link inventory").into());
        }
        let mut early = EarlyMembers {
            addresses: Vec::new(),
            partitions: Vec::new(),
        };
        for (partition, link) in self.partitions.iter_mut().zip(links) {
            let draw = phases.with(stream, transcript, |t, v| partition.shape.draw_link(t, v))?;
            let [sent] = stream.values()?;
            domain.receive(&keccak_address_event(partition.shape.partition()));
            let address = clear(domain.private(sent)?, "Keccak early link")?;
            transcript.append(&sent);
            early.push(partition, link, (address, None), draw)?;
        }
        Ok(early)
    }

    pub fn finish_host<E>(
        &mut self,
        r_3: &[F128],
        endpoints: &[Endpoint<E>],
    ) -> Result<(), VerifierError> {
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        self.finish_records(
            r_3,
            endpoints,
            proof.records.iter().map(|record| record.outputs.as_slice()),
        )
    }

    pub(crate) fn finish_records<'v, E>(
        &mut self,
        r_3: &[F128],
        mut endpoints: &[Endpoint<E>],
        outputs: impl ExactSizeIterator<Item = &'v [F128]>,
    ) -> Result<(), VerifierError> {
        if outputs.len() != self.partitions.len() {
            return Err(error("Keccak record output inventory"));
        }
        for (partition, record) in self.partitions.iter_mut().zip(outputs) {
            let (draw, members) = partition
                .prepared
                .as_ref()
                .ok_or_else(|| error("Keccak record host not prepared"))?;
            let records = endpoints
                .split_off(..*members)
                .ok_or_else(|| error("Keccak record host endpoint inventory"))?;
            partition.endpoint = Some(partition.shape.finish_link(
                partition.geometry,
                r_3,
                draw,
                records,
                record,
            )?);
        }
        if !endpoints.is_empty() {
            return Err(error("Keccak record host endpoint inventory"));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<RoutedClaims<V>, BinaryJoltVerifierError> {
        let mut claims = Vec::new();
        for partition in self.partitions {
            let endpoint = partition
                .endpoint
                .ok_or_else(|| error("Keccak record endpoint not completed"))?;
            claims.extend(endpoint);
        }
        let mut native = self
            .native
            .ok_or_else(|| error("Keccak GKR was not completed"))?;
        native.prepend_record_claims(clear(claims, RECORD_LINK)?);
        Ok(native)
    }
}
