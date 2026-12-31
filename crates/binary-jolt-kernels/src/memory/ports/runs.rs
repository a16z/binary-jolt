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
    fn group(&self, cycle: usize) -> [Option<RamPortRun<'_>>; 4];
    fn visit(&self, emit: &mut dyn FnMut(usize, usize));
}

#[derive(Debug)]
pub(super) struct Runs {
    source: Box<dyn RamPortSource>,
    pub(super) count: usize,
    pub(super) records: usize,
    index: OnceLock<Vec<(usize, usize)>>,
    expanded: OnceLock<Vec<RamPortWord>>,
}

impl Occupied {
    pub(super) fn locations(&self) -> &[(usize, usize)] {
        let Some(runs) = &self.runs else {
            return &self.starts;
        };
        runs.index.get_or_init(|| {
            let mut index = Vec::with_capacity(runs.records);
            let mut offset = 0;
            runs.source.visit(&mut |cycle, width| {
                index.push((cycle, offset));
                offset += width;
            });
            index
        })
    }

    pub(super) fn all_words(&self) -> &[RamPortWord] {
        match &self.runs {
            None => &self.words,
            Some(runs) => runs.expanded.get_or_init(|| {
                let mut words = Vec::with_capacity(runs.count);
                for i in 0..runs.records {
                    words.extend(self.compact_group(i).words());
                }
                words
            }),
        }
    }

    fn compact_group(&self, index: usize) -> RamPortGroup<'_> {
        match &self.runs {
            Some(runs) => RamPortGroup {
                packed: Some((&*runs.source, self.locations()[index].0)),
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
        self.packed
            .map(|_| self.ports().collect::<Vec<_>>())
            .filter(|ports| !ports.is_empty())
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
    /// The producer validates both sorted streams, their intersections, and all
    /// word ranges. Only consumers of contiguous host slices need a merged index.
    pub fn from_source(
        cycles: usize,
        ram_words: usize,
        records: usize,
        count: usize,
        source: impl RamPortSource + 'static,
    ) -> Result<Self, RamPortError> {
        if records > cycles || count < records || (count == 0) != (records == 0) {
            return Err(RamPortError::Shape);
        }
        if count > u32::MAX as usize {
            return Err(RamPortError::Capacity);
        }
        if records == 0 {
            return Ok(Self::EMPTY);
        }
        let mut data = Occupied::new(cycles, ram_words);
        data.runs = Some(Runs {
            source: Box::new(source),
            records,
            count,
            index: OnceLock::new(),
            expanded: OnceLock::new(),
        });
        Ok(Self(Some(Arc::new(data))))
    }

    pub fn groups(&self) -> impl Iterator<Item = (usize, RamPortGroup<'_>)> {
        self.0.iter().flat_map(|data| {
            data.locations()
                .iter()
                .enumerate()
                .map(|(i, &(cycle, _))| (cycle, data.compact_group(i)))
        })
    }

    pub fn group_at(&self, cycle: usize) -> RamPortGroup<'_> {
        if let Some(runs) = self.0.as_ref().and_then(|data| data.runs.as_ref()) {
            RamPortGroup {
                packed: Some((&*runs.source, cycle)),
                words: &[],
            }
        } else {
            RamPortGroup {
                packed: None,
                words: self.at(cycle),
            }
        }
    }

    pub fn group_cursor<'a>(&'a self, start: usize) -> impl FnMut(usize) -> RamPortGroup<'a> + 'a {
        let mut cursor = self
            .0
            .as_ref()
            .filter(|data| data.runs.is_none())
            .map(|_| self.cursor(start));
        let mut first = Some(start);
        move |cycle| {
            if first.is_none_or(|next| cycle < next) {
                return RamPortGroup::default();
            }
            first = cycle.checked_add(1);
            match cursor.as_mut() {
                Some(read) => RamPortGroup {
                    words: read(cycle),
                    packed: None,
                },
                None => self.group_at(cycle),
            }
        }
    }
}
