use super::{failure, DevicePortCall, FamilyWitness, KeccakHeader, KeccakTable, TraceCalls};
use crate::error::BinaryJoltProverError;
use crate::stages::link::binary::BinaryRecordTable;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::records::ExecutionRecords;
use binary_jolt_arith::{FamilyKind, Layout, WORD_BYTES};
use binary_jolt_isa::PortCall;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::stages::link::binary as binary_records;
use binary_jolt_verifier::stages::link::keccak_port::{
    KeccakPortError, KeccakPortRecord, KeccakPortShape,
};
use binary_jolt_verifier::statement::FamilyDescriptor;
use rayon::prelude::*;
use std::borrow::Cow;
#[cfg(all(test, feature = "test-utils"))]
use std::cell::Cell;
use std::sync::{Mutex, PoisonError};

#[cfg(all(test, feature = "test-utils"))]
std::thread_local! {
    pub(crate) static TABLE_BUILDS: Cell<usize> = const { Cell::new(0) };
}

impl FamilyWitness {
    /// Prepare the declared binary and Keccak records for committed placement.
    pub fn new(
        calls: &TraceCalls,
        descriptor: &FamilyDescriptor,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        Self::place(calls, descriptor, None)
    }

    pub(super) fn place(
        calls: &TraceCalls,
        descriptor: &FamilyDescriptor,
        resident: Option<([u32; 2], &[DevicePortCall])>,
    ) -> Result<Option<Self>, BinaryJoltProverError> {
        if descriptor.first_present().is_none() && !descriptor.has_integer_records() {
            return Ok(None);
        }
        #[cfg(all(test, feature = "test-utils"))]
        TABLE_BUILDS.set(TABLE_BUILDS.get() + 1);
        let binary = binary_tables(&calls.records, descriptor)?;
        let mut keccak_port = [None, None];
        for family in descriptor.keccak_ports() {
            let shape = &family.shape;
            let partition = shape.partition();
            let table = if let Some((counts, ports)) = resident {
                shape.check_layout(descriptor.layout()).map_err(failure)?;
                let n = counts[partition.index()] as usize;
                if n as u64 > shape.capacity() {
                    return Err(failure("Keccak live count exceeds capacity"));
                }
                let mut headers = Vec::with_capacity(n);
                if ports.len() != calls.keccak_calls.len() {
                    return Err(failure("Keccak port census mismatch"));
                }
                let layout = descriptor.layout();
                for (&(cycle, flavour), header) in calls.keccak_calls.iter().zip(ports) {
                    if KeccakPartition::of(flavour) == partition {
                        shape.cycle_pointer().check(cycle as u64).map_err(failure)?;
                        let mut bases = [0; 3];
                        for (i, abi) in PortCall::Keccak(flavour).ports().enumerate() {
                            let base = header.first_addr[i]
                                .checked_sub(layout.lowest_address())
                                .filter(|n| n.is_multiple_of(WORD_BYTES))
                                .and_then(|n| usize::try_from(n / WORD_BYTES).ok())
                                .filter(|&n| {
                                    n.checked_add(abi.words)
                                        .is_some_and(|end| end <= (1usize << layout.log_K_ram()))
                                })
                                .ok_or_else(|| failure("Keccak port exceeds RAM"))?;
                            bases[i] = base;
                        }
                        headers.push(KeccakHeader {
                            bases,
                            cycle,
                            flags: partition.flavours().map(|f| f == flavour),
                        });
                    }
                }
                if headers.len() != n {
                    return Err(failure("Keccak header count mismatch"));
                }
                KeccakTable::Resident(headers.into())
            } else {
                KeccakTable::Host(
                    calls
                        .place_keccak(shape, descriptor.layout())
                        .map_err(failure)?
                        .into(),
                )
            };
            keccak_port[partition.index()] = Some(table);
        }
        for &(_, flavour) in &calls.keccak_calls {
            if keccak_port[KeccakPartition::of(flavour).index()].is_none() {
                return Err(failure("Keccak records declared absent"));
            }
        }
        Ok(Some(Self {
            integer: None,
            bigint: None,
            binary,
            keccak_port,
            straddles: Default::default(),
            straddle_witness: None,
            ..Self::default()
        }))
    }
}

/// The descriptor's binary record tables over `records`, in shape order.
pub(crate) fn binary_tables(
    records: &ExecutionRecords,
    descriptor: &FamilyDescriptor,
) -> Result<Vec<BinaryRecordTable>, BinaryJoltProverError> {
    let shapes = binary_records::shapes(descriptor).map_err(BinaryJoltVerifierError::from)?;
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    let entries = descriptor.records().map_err(failure)?;
    shapes
        .iter()
        .map(|shape| {
            let gf = shape.is_gf();
            let kind = if gf {
                FamilyKind::GfMultiply
            } else {
                FamilyKind::CarrylessMultiply
            };
            Ok(match &entries {
                Cow::Borrowed(entries) => {
                    let tiles = entries.class_tiles(kind).map_err(failure)?;
                    if gf {
                        BinaryRecordTable::gf_tiled(&records.gf, shape, &tiles)?
                    } else {
                        BinaryRecordTable::carryless_tiled(&records.carryless, shape, &tiles)?
                    }
                }
                Cow::Owned(_) if gf => BinaryRecordTable::gf(&records.gf, shape)?,
                Cow::Owned(_) => BinaryRecordTable::carryless(&records.carryless, shape)?,
            })
        })
        .collect()
}

impl TraceCalls {
    fn place_keccak(
        &self,
        shape: &KeccakPortShape,
        layout: &Layout,
    ) -> Result<Vec<KeccakPortRecord>, KeccakPortError> {
        let capacity =
            usize::try_from(shape.capacity()).map_err(|_| KeccakPortError::RecordAllocation {
                records: shape.record_bits(),
            })?;
        let matched: Vec<_> = self
            .records
            .keccak
            .iter()
            .filter(|record| record.flavour().map(KeccakPartition::of) == Some(shape.partition()))
            .collect();
        if matched.len() > capacity {
            return Err(KeccakPortError::Excess {
                calls: matched.len(),
                records: capacity,
            });
        }
        shape.check_layout(layout)?;
        let mut placed = shape.allocate_records()?;
        if matched.len() < 1024 {
            for record in matched {
                placed.push(KeccakPortRecord::place(record, shape, layout)?);
            }
            placed.resize(capacity, shape.dead().clone());
        } else {
            let dead = shape.dead();
            let first_error: Mutex<Option<(usize, KeccakPortError)>> = Mutex::new(None);
            placed.par_extend((0..capacity).into_par_iter().map(|index| {
                let Some(&record) = matched.get(index) else {
                    return dead.clone();
                };
                KeccakPortRecord::place(record, shape, layout).unwrap_or_else(|error| {
                    let mut slot = first_error.lock().unwrap_or_else(PoisonError::into_inner);
                    if slot.as_ref().is_none_or(|(prev, _)| index < *prev) {
                        *slot = Some((index, error));
                    }
                    dead.clone()
                })
            }));
            if let Some((_, error)) = first_error
                .into_inner()
                .unwrap_or_else(PoisonError::into_inner)
            {
                return Err(error);
            }
        }
        Ok(placed)
    }
}
