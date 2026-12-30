//! Checked compact port ranges shared by admission and the memory members.
use std::sync::{Arc, OnceLock};

use binary_jolt_isa::{PortCall, PortCycle, PortWords};
use rayon::prelude::*;

use super::{failure, DeviceSidecars};
use crate::error::BinaryJoltProverError;

#[derive(Debug)]
pub(crate) struct PortEntry {
    pub cycle: usize,
    pub call: PortCall,
    pub index: usize,
}

#[derive(Debug)]
pub(crate) struct DeviceRecords {
    pub sidecars: Arc<DeviceSidecars>,
    pub calls: Vec<PortEntry>,
    pub resident_bigint: usize,
    pub(crate) post: Arc<Vec<u64>>,
    decoded: OnceLock<Vec<PortCycle>>,
}

impl PartialEq for DeviceRecords {
    fn eq(&self, other: &Self) -> bool {
        self.sidecars == other.sidecars && self.post == other.post
    }
}

impl DeviceRecords {
    pub(crate) fn new(
        sidecars: DeviceSidecars,
        post: Vec<u64>,
        cycles: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let headers = &sidecars.port_calls;
        let resident_bigint = sidecars
            .resident_bigint_counts
            .iter()
            .try_fold(0_usize, |n, &count| n.checked_add(count as usize))
            .filter(|&n| n <= cycles.saturating_sub(headers.len()))
            .ok_or_else(|| failure("too many resident Xbigint calls"))?;
        if headers
            .last()
            .is_some_and(|entry| entry.cycle as usize >= cycles)
            || headers.par_windows(2).any(|w| w[0].cycle >= w[1].cycle)
        {
            return Err(failure("device port call cycle out of order or range"));
        }
        let calls = headers
            .par_iter()
            .enumerate()
            .map(|(index, entry)| {
                let call = PortCall::from_advice_code(u32::from(entry.advice_code))
                    .ok_or_else(|| failure("unknown device port advice_code"))?;
                if resident_bigint != 0 && matches!(call, PortCall::Bigint(_)) {
                    return Err(failure("mixed Xbigint port ownership"));
                }
                let (mut count, mut reads, mut writes) = (0usize, 0usize, 0usize);
                for abi in call.ports() {
                    count += 1;
                    reads += abi.words;
                    if abi.access.writes() {
                        writes += abi.words;
                    }
                }
                if count != usize::from(entry.port_count)
                    || reads != usize::from(entry.pre_len)
                    || writes != usize::from(entry.post_len)
                    || (entry.pre_off as usize)
                        .checked_add(reads)
                        .is_none_or(|end| end > sidecars.port_pre_words.len())
                    || (entry.post_start as usize)
                        .checked_add(writes)
                        .is_none_or(|end| end > post.len())
                    || entry
                        .first_addr
                        .get(count..)
                        .is_none_or(|unused| unused.iter().any(|&v| v != 0))
                    || entry.pad != [0; 5]
                {
                    return Err(failure("device port counts or word ranges disagree"));
                }
                Ok(PortEntry {
                    cycle: entry.cycle as usize,
                    call,
                    index,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            sidecars: Arc::new(sidecars),
            calls,
            resident_bigint,
            post: Arc::new(post),
            decoded: OnceLock::new(),
        })
    }

    pub(crate) fn ports<'a>(
        &'a self,
        entry: &'a PortEntry,
    ) -> impl Iterator<Item = (u64, &'a [u64], Option<&'a [u64]>)> {
        let header = &self.sidecars.port_calls[entry.index];
        let mut before = header.pre_off as usize;
        let mut after = header.post_start as usize;
        entry.call.ports().enumerate().map(move |(i, abi)| {
            let old = &self.sidecars.port_pre_words[before..before + abi.words];
            before += abi.words;
            let new = abi.access.writes().then(|| {
                let words = &self.post[after..after + abi.words];
                after += abi.words;
                words
            });
            (header.first_addr[i], old, new)
        })
    }

    pub(super) fn decode(&self, entry: &PortEntry, mut ports: Vec<PortWords>) -> PortCycle {
        ports.resize_with(entry.call.ports().count(), || PortWords {
            first_address: 0,
            pre_words: Vec::new(),
            xor_deltas: None,
        });
        for (port, (address, old, new)) in ports.iter_mut().zip(self.ports(entry)) {
            port.first_address = address;
            port.pre_words.clear();
            port.pre_words.extend_from_slice(old);
            if let Some(new) = new {
                let deltas = port.xor_deltas.get_or_insert_with(Vec::new);
                deltas.clear();
                deltas.extend(old.iter().zip(new).map(|(&a, &b)| a ^ b));
            } else {
                port.xor_deltas = None;
            }
        }
        PortCycle {
            cycle: entry.cycle,
            call: entry.call,
            ports,
        }
    }

    pub(crate) fn decoded(&self) -> &[PortCycle] {
        self.decoded.get_or_init(|| {
            self.calls
                .par_iter()
                .map(|call| self.decode(call, Vec::new()))
                .collect()
        })
    }
}
