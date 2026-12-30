//! Contract lane-invariant dictionary factors before the sample loop.
//! Record rounds still bind the individual digits, including carry columns.

use jolt_field::{Zero, F128};

use super::super::compact::{
    CompactColDesc, CompactFactorClass, CompactOp, CompactOpcode, COMPACT_MAX_CHUNKS, COMPACT_NONE,
};
use super::schedule::ScheduledMemberDag;
use super::{offset, HostedRecordError, Meta};

const MUL: u8 = CompactOpcode::MulCol as u8;
const LOAD: u8 = CompactOpcode::LoadCol as u8;
const ADD: u8 = CompactOpcode::Add as u8;
const SKIP: u8 = CompactOpcode::SkipIfColZero as u8;

#[derive(Default)]
pub(super) struct Products {
    entries: Vec<(Vec<[u32; 4]>, u32)>,
}

impl Products {
    fn intern(
        &mut self,
        digits: Vec<[u32; 4]>,
        carry: bool,
        ptr: u8,
        cols: &mut Vec<CompactColDesc>,
        meta: &mut Meta,
    ) -> Result<u32, HostedRecordError> {
        let lane_window =
            CompactColDesc::pack_lane_window(0, 0, u16::from(ptr) | ((digits.len() as u16) << 8));
        if let Some((_, id)) = self.entries.iter().find(|(d, id)| {
            let c = cols[*id as usize];
            c.lane_window == lane_window && c.aux1 == u32::from(carry) && *d == digits
        }) {
            return Ok(*id);
        }
        let id = offset(cols.len())?;
        cols.push(CompactColDesc {
            kind: CompactFactorClass::LaneProduct as u32,
            lane_window,
            bank_col: COMPACT_NONE,
            data_offset: meta.at()?,
            aux1: u32::from(carry),
            aux2: 0,
            aux3: 0,
            reserved: 0,
        });
        meta.extend(digits.iter().flatten().copied());
        self.entries.push((digits, id));
        Ok(id)
    }

    pub(super) fn contract(
        &mut self,
        prog: ScheduledMemberDag,
        cols: &mut Vec<CompactColDesc>,
        public: &[F128],
        meta: &mut Meta,
    ) -> Result<ScheduledMemberDag, HostedRecordError> {
        let start = prog.ops_at as usize;
        let ops: Vec<_> = meta.words[start..start + 2 * prog.num_ops as usize]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|w| CompactOp {
                word0: w[0],
                word1: w[1],
            })
            .collect();
        let mut out = Vec::with_capacity(ops.len());
        let mut targets = vec![false; ops.len() + 1];
        let live = live_slots(&ops, prog.result_slot);
        for (i, op) in ops.iter().enumerate() {
            if op.word0 as u8 == SKIP {
                targets[i + 1 + (op.word0 >> 16) as usize] = true;
            }
        }
        let mut positions = vec![0; ops.len() + 1];
        let mut pc = 0;
        while pc < ops.len() {
            positions[pc] = out.len();
            let mut op = ops[pc];
            let [_, dst, _, _] = op.word0.to_le_bytes();
            let Some((ptr, first)) = digit(cols, op) else {
                out.push(op);
                pc += 1;
                continue;
            };
            if let Some((end, digits)) = carry_suffix(&ops, pc, cols, public, &live, &targets) {
                let x = digits
                    .iter()
                    .map(|&[sm, x, _, _]| [sm & 0xffff, x, 0, 0])
                    .collect();
                let mut tail = [ops[end - 3], ops[end - 2], ops[end - 1]];
                tail[0].word1 = self.intern(x, false, ptr, cols, meta)?;
                tail[1].word1 = self.intern(digits, true, ptr, cols, meta)?;
                out.extend(tail);
                pc = end;
                continue;
            }
            let mut digits = vec![first];
            let mut end = pc + 1;
            while end < ops.len()
                && !targets[end]
                && digits.len() < COMPACT_MAX_CHUNKS
                && ops[end].word0.to_le_bytes() == [MUL, dst, dst, 0]
            {
                let Some((p, d)) = digit(cols, ops[end]) else {
                    break;
                };
                if p != ptr {
                    break;
                }
                digits.push(d);
                end += 1;
            }
            if digits.len() >= 2 {
                op.word1 = self.intern(digits, false, ptr, cols, meta)?;
            }
            out.push(op);
            pc = end;
        }
        if out.len() == ops.len() {
            return Ok(prog);
        }
        positions[ops.len()] = out.len();
        for (pc, op) in ops.iter().enumerate() {
            if op.word0 as u8 == SKIP {
                let target = pc + 1 + (op.word0 >> 16) as usize;
                let skip = positions[target] - positions[pc] - 1;
                out[positions[pc]] = CompactOp::skip_if_col_zero(skip as u16, op.word1);
            }
        }
        let ops_at = meta.at()?;
        let num_ops = offset(out.len())?;
        meta.extend(out.into_iter().flat_map(CompactOp::to_words));
        Ok(ScheduledMemberDag {
            ops_at,
            num_ops,
            ..prog
        })
    }
}

fn digit(cols: &[CompactColDesc], op: CompactOp) -> Option<(u8, [u32; 4])> {
    if !matches!(op.word0 as u8, LOAD | MUL) {
        return None;
    }
    let col = cols.get(op.word1 as usize)?;
    let [ls, le, ptr, shift] = col.lane_window.to_le_bytes();
    if col.kind != CompactFactorClass::DictPtr as u32 || ls != le || shift >= 32 {
        return None;
    }
    Some((
        ptr,
        [u32::from(shift) | (col.aux1 << 8), col.data_offset, 0, 0],
    ))
}

// The suffix maps (a,b) to ax+by, bz. On a fixed record at most one
// of y and z can be nonzero. Each incoming state therefore has one path.
fn carry_suffix(
    ops: &[CompactOp],
    pc: usize,
    cols: &[CompactColDesc],
    public: &[F128],
    live: &[u32],
    targets: &[bool],
) -> Option<(usize, Vec<[u32; 4]>)> {
    let [MUL, a, aa, 0] = ops[pc].word0.to_le_bytes() else {
        return None;
    };
    let [MUL, t, b, 0] = ops.get(pc + 1)?.word0.to_le_bytes() else {
        return None;
    };
    if a != aa || a == b || t == b || t == a {
        return None;
    }
    let ptr = digit(cols, ops[pc])?.0;
    let mut i = pc;
    let mut digits = Vec::new();
    while digits.len() < COMPACT_MAX_CHUNKS {
        let [x, y, sum] = ops.get(i..i + 3)? else {
            return None;
        };
        let [MUL, d, bb, 0] = y.word0.to_le_bytes() else {
            return None;
        };
        if x.word0.to_le_bytes() != [MUL, a, a, 0]
            || bb != b
            || sum.word0.to_le_bytes() != [ADD, a, a, d]
        {
            return None;
        }
        let (p, [sm, x, _, _]) = digit(cols, *x)?;
        let (q, [sy, y, _, _]) = digit(cols, *y)?;
        if p != ptr || q != ptr || sm != sy || sm >> 8 >= 16 {
            return None;
        }
        if d == b {
            let end = i + 3;
            if targets[pc + 1..end].contains(&true) || live[end] & ((1 << b) | (1 << t)) != 0 {
                return None;
            }
            digits.push([sm, x, y, 0]);
            return Some((end, digits));
        }
        let z = *ops.get(i + 3)?;
        if d != t || z.word0.to_le_bytes() != [MUL, b, b, 0] {
            return None;
        }
        let (r, [sz, z, _, _]) = digit(cols, z)?;
        if r != ptr || sz != sm {
            return None;
        }
        let mut choose = 0;
        for j in 0..=(sm >> 8) {
            if !public[(z + j) as usize].is_zero() {
                if !public[(y + j) as usize].is_zero() {
                    return None;
                }
                choose |= 1 << (16 + j);
            }
        }
        digits.push([sm | choose, x, y, z]);
        i += 4;
    }
    None
}

// Both edges of a zero gate can reach a later read. A write on only one
// edge does not release the incoming slot.
fn live_slots(ops: &[CompactOp], result: u8) -> Vec<u32> {
    let mut live = vec![0; ops.len() + 1];
    live[ops.len()] = 1 << result;
    for (i, op) in ops.iter().enumerate().rev() {
        let [code, dst, a, b] = op.word0.to_le_bytes();
        let next = live[i + 1];
        if code == SKIP {
            live[i] = next | live[i + 1 + (op.word0 >> 16) as usize];
            continue;
        }
        let mut inputs = 0;
        if code == ADD || code == CompactOpcode::Mul as u8 {
            inputs |= 1 << b;
        }
        if code == CompactOpcode::FmaConst as u8 {
            inputs |= 1 << dst;
        }
        if code != LOAD
            && code != CompactOpcode::LoadConst as u8
            && code != CompactOpcode::LoadOne as u8
            && code != CompactOpcode::GroupFlagsPrefix as u8
        {
            inputs |= 1 << a;
        }
        live[i] = inputs | (next & !(1 << dst));
    }
    live
}

// Identical strings of cycle digits occur in more than one member at the
// same point. The upper byte is unused by LoadCol and MulCol. It names the
// string and gives its length, leaving every operand visible to validation.
pub(super) fn mark_cycle_products(
    programs: impl Iterator<Item = ScheduledMemberDag>,
    cols: &[CompactColDesc],
    meta: &mut Meta,
) {
    let mut runs: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
    for p in programs {
        let start = p.ops_at as usize;
        let ops = &meta.words[start..start + 2 * p.num_ops as usize];
        let mut pc = 0;
        let mut targets = vec![false; p.num_ops as usize + 1];
        for (i, op) in ops.as_chunks::<2>().0.iter().enumerate() {
            if op[0] as u8 == SKIP {
                targets[i + 1 + (op[0] >> 16) as usize] = true;
            }
        }
        while pc < ops.len() {
            let [code, dst, _, _] = ops[pc].to_le_bytes();
            let cycle = |i: usize| {
                let c = cols[ops[i + 1] as usize];
                c.kind == CompactFactorClass::DictPtr as u32 && c.lane_window.trailing_zeros() >= 24
            };
            let mut end = pc + 2;
            if matches!(code, LOAD | MUL) && cycle(pc) {
                while end < ops.len()
                    && !targets[end / 2]
                    && end - pc < 30
                    && ops[end].to_le_bytes() == [MUL, dst, dst, 0]
                    && cycle(end)
                {
                    end += 2;
                }
                if end - pc >= 8 {
                    let ids = ops[pc + 1..end].iter().step_by(2).copied();
                    if let Some((_, sites)) = runs
                        .iter_mut()
                        .find(|(key, _)| key.iter().copied().eq(ids.clone()))
                    {
                        sites.push(start + pc);
                    } else {
                        runs.push((ids.collect(), vec![start + pc]));
                    }
                }
            }
            pc = end;
        }
    }
    for (id, (digits, sites)) in runs
        .into_iter()
        .filter(|(_, v)| v.len() > 1)
        .take(15)
        .enumerate()
    {
        let tag = ((id + 1) << 4) | digits.len();
        for site in sites {
            meta.words[site] |= (tag as u32) << 24;
        }
    }
}
