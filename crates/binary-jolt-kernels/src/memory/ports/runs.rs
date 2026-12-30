//! Contiguous ports on a shared pre/post tape. A crossing keeps its two lanes inline.
use std::sync::{Arc, OnceLock};

use super::{Occupied, RamPortAccess, RamPortError, RamPortEvents, RamPortId, RamPortWord};

#[derive(Clone, Copy, Debug)]
pub enum RunValues {
    Call {
        pre: usize,
        post: Option<usize>,
        len: usize,
    },
    Crossing {
        old: [u64; 2],
        delta: Option<[u64; 2]>,
    },
}

impl RunValues {
    pub fn width(self) -> usize {
        match self {
            Self::Call { len, .. } => len,
            Self::Crossing { .. } => 2,
        }
    }

    pub fn writes(self) -> bool {
        match self {
            Self::Call { post, .. } => post.is_some(),
            Self::Crossing { delta, .. } => delta.is_some(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RamPortRun {
    pub cycle: usize,
    pub id: RamPortId,
    pub address: usize,
    pub values: RunValues,
}

#[derive(Debug)]
pub(super) struct Runs {
    pre: Arc<Vec<u64>>,
    post: Arc<Vec<u64>>,
    ports: Vec<RamPortRun>,
    offsets: Vec<usize>,
    pub(super) count: usize,
    expanded: OnceLock<Vec<RamPortWord>>,
}

impl Runs {
    fn word(&self, run: &RamPortRun, lane: usize) -> RamPortWord {
        let (old, delta) = match run.values {
            RunValues::Call { pre, post, .. } => {
                let old = self.pre[pre + lane];
                (old, post.map(|p| old ^ self.post[p + lane]))
            }
            RunValues::Crossing { old, delta } => (old[lane], delta.map(|d| d[lane])),
        };
        let old = Some(old);
        RamPortWord {
            id: RamPortId { lane, ..run.id },
            address: run.address + lane,
            access: match delta {
                Some(delta) => RamPortAccess::Write { old, delta },
                None => RamPortAccess::Read { old },
            },
        }
    }

    fn words<'a>(
        &'a self,
        ports: &'a [RamPortRun],
    ) -> impl Iterator<Item = RamPortWord> + Clone + 'a {
        ports
            .iter()
            .flat_map(move |run| (0..run.values.width()).map(move |lane| self.word(run, lane)))
    }
}

impl Occupied {
    // Slice consumers require a contiguous allocation. Resident consumers borrow groups below.
    pub(super) fn all_words(&self) -> &[RamPortWord] {
        match &self.runs {
            None => &self.words,
            Some(runs) => runs.expanded.get_or_init(|| {
                let mut words = Vec::with_capacity(runs.count);
                words.extend(runs.words(&runs.ports));
                words
            }),
        }
    }

    fn compact_group(&self, index: usize) -> RamPortGroup<'_> {
        match &self.runs {
            Some(runs) => RamPortGroup {
                packed: Some((
                    runs,
                    &runs.ports[runs.offsets[index]..runs.offsets[index + 1]],
                )),
                words: &[],
            },
            None => RamPortGroup {
                packed: None,
                words: self.group(index),
            },
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct RamPortGroup<'a> {
    packed: Option<(&'a Runs, &'a [RamPortRun])>,
    words: &'a [RamPortWord],
}

impl<'a> RamPortGroup<'a> {
    pub fn words(self) -> impl Iterator<Item = RamPortWord> + Clone + 'a {
        self.words.iter().copied().chain(
            self.packed
                .into_iter()
                .flat_map(|(runs, ports)| runs.words(ports)),
        )
    }

    pub fn runs(self) -> Option<&'a [RamPortRun]> {
        self.packed.map(|(_, ports)| ports)
    }

    pub fn call_deltas(self) -> impl Iterator<Item = u64> + 'a {
        self.packed.into_iter().flat_map(|(runs, ports)| {
            ports
                .iter()
                .filter_map(move |r| match r.values {
                    RunValues::Call {
                        pre,
                        post: Some(post),
                        len,
                    } => Some(
                        runs.pre[pre..pre + len]
                            .iter()
                            .zip(&runs.post[post..post + len])
                            .map(|(old, new)| old ^ new),
                    ),
                    _ => None,
                })
                .flatten()
        })
    }

    pub fn port_ids(self) -> impl Iterator<Item = RamPortId> + 'a {
        self.words
            .iter()
            .filter(|w| w.id.lane == 0)
            .map(|w| w.id)
            .chain(
                self.packed
                    .into_iter()
                    .flat_map(|(_, ports)| ports.iter().map(|r| r.id)),
            )
    }
}

impl RamPortEvents {
    /// Each run starts at lane zero. Rank and writer checks belong to the ordered
    /// fragment join, before publishing the immutable tape and run index.
    pub fn from_runs(
        cycles: usize,
        ram_words: usize,
        ports: Vec<RamPortRun>,
        pre: Arc<Vec<u64>>,
        post: Arc<Vec<u64>>,
    ) -> Result<Self, RamPortError> {
        if ports.is_empty() {
            return Ok(Self::EMPTY);
        }
        let mut data = Occupied::new(cycles, ram_words);
        let mut offsets = Vec::with_capacity(ports.len() + 1);
        data.starts.reserve(ports.len());
        let mut count = 0usize;
        for (i, run) in ports.iter().enumerate() {
            let cycle = run.cycle;
            if cycle >= cycles || data.starts.last().is_some_and(|&(prev, _)| prev > cycle) {
                return Err(RamPortError::Cycle { cycle, cycles });
            }
            if run.id.lane != 0 || run.values.width() == 0 {
                return Err(RamPortError::Shape);
            }
            if data.starts.last().is_none_or(|&(prev, _)| prev != cycle) {
                data.starts.push((cycle, count));
                offsets.push(i);
            }
            let last = run
                .address
                .checked_add(run.values.width() - 1)
                .ok_or(RamPortError::Capacity)?;
            if last >= ram_words {
                return Err(RamPortError::Address {
                    address: last,
                    words: ram_words,
                });
            }
            count = count
                .checked_add(run.values.width())
                .ok_or(RamPortError::Capacity)?;
            if count > u32::MAX as usize || last > u32::MAX as usize || cycle > u32::MAX as usize {
                return Err(RamPortError::Capacity);
            }
            if let RunValues::Call {
                pre: start,
                post: after,
                len,
            } = run.values
            {
                if start.checked_add(len).is_none_or(|n| n > pre.len())
                    || after.is_some_and(|p| p.checked_add(len).is_none_or(|n| n > post.len()))
                {
                    return Err(RamPortError::Shape);
                }
            }
        }
        offsets.push(ports.len());
        data.runs = Some(Runs {
            pre,
            post,
            ports,
            offsets,
            count,
            expanded: OnceLock::new(),
        });
        Ok(Self(Some(Arc::new(data))))
    }

    pub fn groups(&self) -> impl Iterator<Item = (usize, RamPortGroup<'_>)> {
        self.0.iter().flat_map(|data| {
            data.starts
                .iter()
                .enumerate()
                .map(|(i, &(cycle, _))| (cycle, data.compact_group(i)))
        })
    }

    pub fn group_at(&self, cycle: usize) -> RamPortGroup<'_> {
        self.0
            .as_ref()
            .and_then(|data| {
                data.starts
                    .binary_search_by_key(&cycle, |&(row, _)| row)
                    .ok()
                    .map(|i| data.compact_group(i))
            })
            .unwrap_or_default()
    }

    pub fn group_cursor<'a>(&'a self, start: usize) -> impl FnMut(usize) -> RamPortGroup<'a> + 'a {
        let data = self.0.as_deref();
        let mut next = data.map_or(0, |d| d.starts.partition_point(|&(cycle, _)| cycle < start));
        move |cycle| {
            if let Some(data) = data {
                while let Some(&(row, _)) = data.starts.get(next) {
                    if row > cycle {
                        break;
                    }
                    next += 1;
                    if row == cycle {
                        return data.compact_group(next - 1);
                    }
                }
            }
            RamPortGroup::default()
        }
    }
}
