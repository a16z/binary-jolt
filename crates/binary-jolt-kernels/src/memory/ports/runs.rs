//! Borrow only the requested cycle from the executor's immutable tape.
use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

use super::{Occupied, RamPortAccess, RamPortError, RamPortEvents, RamPortId, RamPortWord};

#[derive(Clone, Copy, Debug)]
pub enum RunValues<'a> {
    Call {
        pre: &'a [u64],
        post: Option<&'a [u64]>,
    },
    Crossing {
        old: [u64; 2],
        delta: Option<[u64; 2]>,
    },
}

impl RunValues<'_> {
    pub fn width(self) -> usize {
        match self {
            Self::Call { pre, .. } => pre.len(),
            Self::Crossing { .. } => 2,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RamPortRun<'a> {
    pub id: RamPortId,
    pub address: usize,
    pub values: RunValues<'a>,
}

impl RamPortRun<'_> {
    fn word(self, lane: usize) -> RamPortWord {
        let (old, delta) = match self.values {
            RunValues::Call { pre, post } => (pre[lane], post.map(|p| pre[lane] ^ p[lane])),
            RunValues::Crossing { old, delta } => (old[lane], delta.map(|d| d[lane])),
        };
        let old = Some(old);
        RamPortWord {
            id: RamPortId { lane, ..self.id },
            address: self.address + lane,
            access: match delta {
                Some(delta) => RamPortAccess::Write { old, delta },
                None => RamPortAccess::Read { old },
            },
        }
    }
}

/// One crossing followed by at most three call ports. Implementations retain
/// the checked immutable records for the lifetime of any borrowed group.
pub trait RamPortSource: Debug + Send + Sync {
    fn group(&self, index: usize) -> [Option<RamPortRun<'_>>; 4];
}

#[derive(Debug)]
pub(super) struct Runs {
    source: Box<dyn RamPortSource>,
    pub(super) count: usize,
    expanded: OnceLock<Vec<RamPortWord>>,
}

impl Occupied {
    pub(super) fn all_words(&self) -> &[RamPortWord] {
        match &self.runs {
            None => &self.words,
            Some(runs) => runs.expanded.get_or_init(|| {
                let mut words = Vec::with_capacity(runs.count);
                for i in 0..self.starts.len() {
                    words.extend(self.compact_group(i).words());
                }
                words
            }),
        }
    }

    fn compact_group(&self, index: usize) -> RamPortGroup<'_> {
        match &self.runs {
            Some(runs) => RamPortGroup {
                packed: Some((&*runs.source, index)),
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
    packed: Option<(&'a dyn RamPortSource, usize)>,
    words: &'a [RamPortWord],
}

impl<'a> RamPortGroup<'a> {
    fn ports(self) -> impl Iterator<Item = RamPortRun<'a>> + Clone + 'a {
        self.packed
            .into_iter()
            .flat_map(|(source, i)| source.group(i))
            .flatten()
    }

    pub fn words(self) -> impl Iterator<Item = RamPortWord> + Clone + 'a {
        self.words.iter().copied().chain(
            self.ports()
                .flat_map(|run| (0..run.values.width()).map(move |lane| run.word(lane))),
        )
    }

    pub fn runs(self) -> Option<Vec<RamPortRun<'a>>> {
        self.packed.map(|_| self.ports().collect())
    }

    pub fn call_deltas(self) -> impl Iterator<Item = u64> + 'a {
        self.ports()
            .filter_map(|run| match run.values {
                RunValues::Call {
                    pre,
                    post: Some(post),
                } => Some(pre.iter().zip(post).map(|(old, new)| old ^ new)),
                _ => None,
            })
            .flatten()
    }

    pub fn port_ids(self) -> impl Iterator<Item = RamPortId> + 'a {
        self.words
            .iter()
            .filter(|w| w.id.lane == 0)
            .map(|w| w.id)
            .chain(self.ports().map(|run| run.id))
    }
}

impl RamPortEvents {
    /// The caller checks the source ABI, ranks, writer disjointness and addresses
    /// while producing the ordered (cycle, width) index.
    pub fn from_index(
        cycles: usize,
        ram_words: usize,
        mut starts: Vec<(usize, usize)>,
        source: impl RamPortSource + 'static,
    ) -> Result<Self, RamPortError> {
        if starts.is_empty() {
            return Ok(Self::EMPTY);
        }
        let mut count = 0usize;
        let mut previous = None;
        for (cycle, width) in &mut starts {
            if *cycle >= cycles || previous.is_some_and(|prev| prev >= *cycle) {
                return Err(RamPortError::Cycle {
                    cycle: *cycle,
                    cycles,
                });
            }
            if *width == 0 {
                return Err(RamPortError::Shape);
            }
            previous = Some(*cycle);
            let n = std::mem::replace(width, count);
            count = count.checked_add(n).ok_or(RamPortError::Capacity)?;
            if count > u32::MAX as usize || *cycle > u32::MAX as usize {
                return Err(RamPortError::Capacity);
            }
        }
        let mut data = Occupied::new(cycles, ram_words);
        data.starts = starts;
        data.runs = Some(Runs {
            source: Box::new(source),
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
