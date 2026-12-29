//! Paired arena-shape and `cuda`-gated live device-table declarations ([`define_tables!`]).

use std::mem::size_of;
use std::ops::RangeInclusive;

use crate::device::schedule::ScheduleError;
use crate::device::{DeviceCopy, PlanError, Shape, TableId};
#[cfg(feature = "cuda")]
use crate::device::{DeviceTable, ProofContext};

/// Checked byte size for `count` tables of `len` elements of type `T`.
pub fn table_bytes<T>(len: usize, count: usize) -> Result<u64, ScheduleError> {
    let bytes = len
        .checked_mul(count)
        .and_then(|n| n.checked_mul(size_of::<T>()))
        .ok_or(PlanError::Overflow)?;
    u64::try_from(bytes).map_err(|_| PlanError::Overflow.into())
}

/// Declares `N` equal-length tables of type `T` over `live`.
pub fn declare_array<T: DeviceCopy, const N: usize>(
    shape: &mut Shape,
    len: usize,
    live: RangeInclusive<u32>,
) -> Result<[TableId<T>; N], ScheduleError> {
    let mut ids = Vec::with_capacity(N);
    for _ in 0..N {
        ids.push(shape.table::<T>(len, live.clone())?);
    }
    ids.try_into()
        .map_err(|_| ScheduleError::Plan(PlanError::Overflow))
}

/// Reserves `N` equal-length live device tables from `ids`.
#[cfg(feature = "cuda")]
pub fn reserve_array<T: DeviceCopy, const N: usize>(
    ctx: &ProofContext,
    ids: [TableId<T>; N],
    len: usize,
) -> Result<[DeviceTable<T>; N], ScheduleError> {
    let mut out = Vec::with_capacity(N);
    for id in ids {
        out.push(ctx.reserve(id, len)?);
    }
    out.try_into()
        .map_err(|_| ScheduleError::Plan(PlanError::Overflow))
}

/// Declares paired `<Shape>`, `#[cfg(feature = "cuda")] <Live>`, and `<Lens>` structs with
/// automatic checked `bytes()` accounting and `reserve(&self, ctx, adjust)`.
///
/// Entries: optional leading `core: CoreStorage,`, `name: T`, `name: [T; N]`,
/// `static(StaticInput::...) name: F128`, or any of those prefixed with `id_only` (kept in
/// `<Shape>` and `bytes()`, omitted from `<Live>`).
/// Consumer lanes: `p2-migrate-outer-v2`, `p2-migrate-router-slots-v2`.
#[macro_export]
macro_rules! define_tables {
    ($vis:vis struct $shape:ident / $live:ident / $lens:ident { core: CoreStorage, $($rest:tt)* }) => {
        $crate::device::engine::define_tables!(@p [$vis] $shape $live $lens [(core lowered)] [] [] [$($rest)*]);
    };
    ($vis:vis struct $shape:ident / $live:ident / $lens:ident { $($rest:tt)* }) => {
        $crate::device::engine::define_tables!(@p [$vis] $shape $live $lens [] [] [] [$($rest)*]);
    };

    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*] []) => {
        $crate::device::engine::define_tables!(@emit [$vis] $s $l $n [$($c)*] [$($a)*] [$($v)*]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [id_only static($st:expr) $f:ident : $ty:ty $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (st $f, $ty, $st)] [$($v)*] [$($($r)*)?]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [id_only $f:ident : [$ty:ty; $k:expr] $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (arr $f, $ty; $k)] [$($v)*] [$($($r)*)?]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [id_only $f:ident : $ty:ty $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (sc $f, $ty)] [$($v)*] [$($($r)*)?]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [static($st:expr) $f:ident : $ty:ty $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (st $f, $ty, $st)] [$($v)* (sc $f, $ty)] [$($($r)*)?]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [$f:ident : [$ty:ty; $k:expr] $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (arr $f, $ty; $k)] [$($v)* (arr $f, $ty; $k)] [$($($r)*)?]);
    };
    (@p [$vis:vis] $s:ident $l:ident $n:ident [$($c:tt)*] [$($a:tt)*] [$($v:tt)*]
        [$f:ident : $ty:ty $(, $($r:tt)*)?]) => {
        $crate::device::engine::define_tables!(@p [$vis] $s $l $n [$($c)*]
            [$($a)* (sc $f, $ty)] [$($v)* (sc $f, $ty)] [$($($r)*)?]);
    };

    (@id (sc $f:ident, $ty:ty)) => { $crate::device::TableId<$ty> };
    (@id (st $f:ident, $ty:ty, $st:expr)) => { $crate::device::TableId<$ty> };
    (@id (arr $f:ident, $ty:ty; $k:expr)) => { [$crate::device::TableId<$ty>; $k] };
    (@lv (sc $f:ident, $ty:ty)) => { $crate::device::DeviceTable<$ty> };
    (@lv (arr $f:ident, $ty:ty; $k:expr)) => { [$crate::device::DeviceTable<$ty>; $k] };

    (@decl $sh:ident $rg:ident $ln:ident (sc $f:ident, $ty:ty)) => { $sh.table::<$ty>($ln.$f, $rg())? };
    (@decl $sh:ident $rg:ident $ln:ident (st $f:ident, $ty:ty, $st:expr)) => { $sh.static_input($st, $ln.$f, $rg())? };
    (@decl $sh:ident $rg:ident $ln:ident (arr $f:ident, $ty:ty; $k:expr)) => { $crate::device::engine::declare_array::<$ty, $k>($sh, $ln.$f, $rg())? };

    (@sz $ln:ident (sc $f:ident, $ty:ty)) => { $crate::device::engine::table_bytes::<$ty>($ln.$f, 1)? };
    (@sz $ln:ident (st $f:ident, $ty:ty, $st:expr)) => { $crate::device::engine::table_bytes::<$ty>($ln.$f, 1)? };
    (@sz $ln:ident (arr $f:ident, $ty:ty; $k:expr)) => { $crate::device::engine::table_bytes::<$ty>($ln.$f, $k)? };

    (@res $me:ident $cx:ident $ln:ident (sc $f:ident, $ty:ty)) => { $cx.reserve($me.$f, $ln.$f)? };
    (@res $me:ident $cx:ident $ln:ident (arr $f:ident, $ty:ty; $k:expr)) => { $crate::device::engine::reserve_array($cx, $me.$f, $ln.$f)? };

    (@emit [$vis:vis] $shape:ident $live:ident $lens:ident
        [$(($core:ident $lowered:ident))?]
        [$(($ak:ident $af:ident, $($ar:tt)*))*]
        [$(($lk:ident $lf:ident, $($lr:tt)*))*]
    ) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        $vis struct $lens { $($vis $af: usize,)* }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $vis struct $shape {
            $($vis $core: $crate::device::engine::CoreStorage,)?
            $($vis $af: $crate::device::engine::define_tables!(@id ($ak $af, $($ar)*)),)*
            $vis lens: $lens,
            bytes: u64,
        }

        impl $shape {
            $vis fn declare(
                shape: &mut $crate::device::Shape,
                $($lowered: &$crate::device::engine::LoweredSchedule,)?
                live: ::std::ops::RangeInclusive<u32>,
                lens: $lens,
            ) -> Result<Self, $crate::device::schedule::ScheduleError> {
                let range = || live.clone();
                let mut bytes = 0u64;
                $(
                    let $core = $crate::device::engine::CoreStorage::declare(shape, $lowered, range())?;
                    bytes = bytes
                        .checked_add($crate::device::engine::CoreStorage::bytes($lowered))
                        .ok_or($crate::device::PlanError::Overflow)?;
                )?
                $(
                    let $af = $crate::device::engine::define_tables!(@decl shape range lens ($ak $af, $($ar)*));
                    bytes = bytes
                        .checked_add($crate::device::engine::define_tables!(@sz lens ($ak $af, $($ar)*)))
                        .ok_or($crate::device::PlanError::Overflow)?;
                )*
                Ok(Self { $($core,)? $($af,)* lens, bytes })
            }

            $vis const fn bytes(&self) -> u64 {
                self.bytes
            }
        }

        #[cfg(feature = "cuda")]
        $vis struct $live {
            $($vis $lf: $crate::device::engine::define_tables!(@lv ($lk $lf, $($lr)*)),)*
        }

        #[cfg(feature = "cuda")]
        impl $shape {
            $vis fn reserve(
                &self,
                ctx: &$crate::device::ProofContext,
                adjust: impl FnOnce(&mut $lens),
            ) -> Result<$live, $crate::device::schedule::ScheduleError> {
                let mut lens = self.lens;
                adjust(&mut lens);
                let _ = &lens;
                Ok($live {
                    $($lf: $crate::device::engine::define_tables!(@res self ctx lens ($lk $lf, $($lr)*)),)*
                })
            }
        }
    };
}
