//! The component map of the one scheduled zero-knowledge source, the public single RV64I
//! trace: its rows and the component ID and schedule record of each commitment site, all
//! generated from the certified manifest. The static key entrance attaches with the
//! committed program, advice records with the advised routes, BitZ records with the integer
//! auxiliary commitments and join records with the first multi-source row.

use crate::whir::params::LevelKind;

include!("zk_schedule_generated.rs");

/// A Theorem 4.10 witness `(m, D, B)`.
type Witness = (u64, u64, u64);

/// One private trace row: the opening's variable count `mu`, the fields carried after the
/// trace, its level count and the grinding bits of its closing rounds.
struct ZkTraceRow {
    log_T: u32,
    mu: u32,
    carry: u64,
    levels: u32,
    closing_g: &'static [u32],
}

/// One commitment site of a row and the component that schedules it.
struct ZkSite {
    log_T: u32,
    level: u32,
    component: u8,
    record: ZkLevel,
}

/// A site's level: fold rounds `k`, row bits `c`, domain bits `d`, the starting agreement
/// of a Johnson level, the grinding bits of its entry phases in event order (level 0's
/// padding runs among them), query grinding and count, whether it opens every leaf, the
/// fold grinding bits and witnesses, and the lanes of a private level.
struct ZkLevel {
    kind: LevelKind,
    k: u32,
    c: u32,
    d: u32,
    a0: Option<u64>,
    ge: &'static [u32],
    gq: u32,
    q: u64,
    all: bool,
    gf: &'static [u32],
    mca: &'static [Witness],
    lanes: Option<ZkLanes>,
}

/// The lane layout of a private level; the last level also draws the affine base pair.
struct ZkLanes {
    carry: u64,
    a_used: u64,
    m: u64,
    p: u64,
    b: u64,
    r: u64,
    len: u64,
    last: bool,
    base: Option<(u32, Witness)>,
}
