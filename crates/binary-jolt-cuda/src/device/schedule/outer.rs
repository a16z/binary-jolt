//! Shared equality-table, device-region, and producer-slot helpers used by
//! device schedule modules.

use std::ffi::c_void;

use binary_jolt_transcript::schedule::{Failure, Op};
use jolt_field::{One, Zero, F128};

use super::ProducerStep;
use crate::device::ffi::Handle;
use crate::device::DeviceTable;

/// Appends `eq(point, x)` for every `x` into `out`, using one multiplication
/// per entry in characteristic 2 (`v * (1 + c) = v + v * c`).
fn extend_equality(out: &mut Vec<F128>, point: &[F128]) {
    let start = out.len();
    let len = 1usize << point.len();
    out.resize(start + len, F128::zero());
    out[start] = F128::one();
    for (k, &coordinate) in point.iter().enumerate() {
        let half = 1usize << k;
        for i in 0..half {
            let value = out[start + i];
            let high = value * coordinate;
            out[start + i] = value + high;
            out[start + half + i] = high;
        }
    }
}

/// `eq(point, x)` for every `x`, coordinate `k` paired with bit `k` of `x`.
pub fn equality(point: &[F128]) -> Vec<F128> {
    let mut table = Vec::with_capacity(1usize << point.len());
    extend_equality(&mut table, point);
    table
}

/// A device range: its address, its length in fields and whether it may only be
/// read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) address: usize,
    pub(crate) fields: usize,
    pub(crate) read_only: bool,
}

/// Checks the byte ranges of tables that must be disjoint, including read-only inputs.
pub(super) fn disjoint(regions: impl IntoIterator<Item = Region>) -> bool {
    compatible(regions.into_iter().map(|region| Region {
        read_only: false,
        ..region
    }))
}

pub(super) fn compatible(regions: impl Iterator<Item = Region>) -> bool {
    let ranges: Option<Vec<_>> = regions
        .filter(|region| region.fields != 0)
        .map(|region| {
            let bytes = region.fields.checked_mul(size_of::<F128>())?;
            Some((
                region.address,
                region.address.checked_add(bytes)?,
                region.read_only,
            ))
        })
        .collect();
    let Some(mut ranges) = ranges else {
        return false;
    };
    ranges.sort_unstable();
    // A short nested reader must not hide a longer reader from a later writer.
    let (mut all, mut writable) = (0, 0);
    for (start, end, read_only) in ranges {
        if start < if read_only { writable } else { all } {
            return false;
        }
        all = all.max(end);
        if !read_only {
            writable = writable.max(end);
        }
    }
    true
}

/// A table a folded core launches: a [`DeviceTable`] on the device. The core
/// checks its [`Region`] when it is built and takes the address each step
/// launches from [`Slots::input`].
pub(crate) trait Table: Copy {
    fn region(self) -> Region;
}

impl Table for &DeviceTable<F128> {
    fn region(self) -> Region {
        Region {
            address: self.device().addr(),
            fields: self.len(),
            read_only: self.is_read_only(),
        }
    }
}

#[cfg(test)]
impl Table for Region {
    fn region(self) -> Region {
        self
    }
}

/// The schedule step a folded launch reads: its op, the device slots of its
/// draws, its leased tables and its destination.
pub(crate) trait Slots<T> {
    fn index(&self) -> usize;
    fn op(&self) -> Op;
    /// The device address of draw `draw`, which this step must already have.
    fn draw(&self, draw: usize) -> Result<*const c_void, Failure>;
    /// The device address of `table`, which this step must lease.
    fn input(&self, table: T) -> Result<*const c_void, Failure>;
    /// The output address and the stream.
    fn destination(&self) -> (*mut c_void, Handle);
}

impl Slots<&DeviceTable<F128>> for ProducerStep<'_> {
    fn index(&self) -> usize {
        ProducerStep::index(self)
    }

    fn op(&self) -> Op {
        ProducerStep::op(self)
    }

    fn draw(&self, draw: usize) -> Result<*const c_void, Failure> {
        let scalar = self.challenge(draw).ok_or(Failure::UnsetValue)?;
        self.scalar(scalar).map(|(pointer, _, _)| pointer)
    }

    fn input(&self, table: &DeviceTable<F128>) -> Result<*const c_void, Failure> {
        ProducerStep::input(self, table)
    }

    fn destination(&self) -> (*mut c_void, Handle) {
        ProducerStep::destination(self)
    }
}
