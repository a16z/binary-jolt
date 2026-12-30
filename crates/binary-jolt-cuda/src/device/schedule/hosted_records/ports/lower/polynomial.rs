//! Put lane-independent carry factors together and cap every intermediate at its
//! own degree. An intermediate with n knots uses 0..n, or the requested output
//! nodes directly once n reaches the output count.

use super::super::compact::{CompactOp, CompactOpcode, COMPACT_HOT_SLOTS, COMPACT_MAX_SLOTS};

fn dead_after(ops: &[CompactOp], slot: u8, result: usize) -> bool {
    for op in ops {
        let [code, dst, a, b] = op.word0.to_le_bytes();
        if (code >= CompactOpcode::Add as u8 && code <= CompactOpcode::FmaConst as u8 && a == slot)
            || ((code == CompactOpcode::Add as u8 || code == CompactOpcode::Mul as u8) && b == slot)
            || (code == CompactOpcode::FmaConst as u8 && dst == slot)
        {
            return false;
        }
        if dst == slot && code != CompactOpcode::SkipIfColZero as u8 {
            return true;
        }
    }
    result != usize::from(slot)
}

// (a,b) -> (ax+by,bz). With only the final first component live, apply the
// transposed matrices to the final column in reverse, then dot with (a,b).
fn carry(
    ops: &[CompactOp],
    n: usize,
    result: usize,
    scratch: u8,
    out: &mut Vec<CompactOp>,
) -> bool {
    let end = n * 4;
    let Some(last) = ops.get(end..end + 3) else {
        return false;
    };
    let a = ops[0].word0.to_le_bytes()[1];
    let [_, tmp, b, _] = ops[1].word0.to_le_bytes();
    let encode = CompactOp::encode;
    if last[0].word0 != encode(CompactOpcode::MulCol, a, a, 0, 0).word0
        || last[1].word0 != encode(CompactOpcode::MulCol, b, b, 0, 0).word0
        || last[2].word0 != encode(CompactOpcode::Add, a, a, b, 0).word0
        || !dead_after(&ops[end + 3..], b, result)
        || !dead_after(&ops[end + 3..], tmp, result)
    {
        return false;
    }
    let x = scratch;
    let y = tmp;
    let z = scratch + 1;
    out.push(encode(CompactOpcode::LoadCol, x, 0, 0, last[0].word1));
    out.push(encode(CompactOpcode::LoadCol, y, 0, 0, last[1].word1));
    for row in ops[..end].as_chunks::<4>().0.iter().rev() {
        out.push(encode(CompactOpcode::MulCol, z, x, 0, row[1].word1));
        out.push(encode(CompactOpcode::MulCol, y, y, 0, row[3].word1));
        out.push(encode(CompactOpcode::Add, y, y, z, 0));
        out.push(encode(CompactOpcode::MulCol, x, x, 0, row[0].word1));
    }
    out.push(encode(CompactOpcode::Mul, a, a, x, 0));
    out.push(encode(CompactOpcode::Mul, b, b, y, 0));
    out.push(encode(CompactOpcode::Add, a, a, b, 0));
    true
}

fn tree(ops: &[CompactOp], dst: u8, next: u8, peak: &mut usize, out: &mut Vec<CompactOp>) {
    let encode = CompactOp::encode;
    if ops.len() <= 2 || usize::from(next) >= COMPACT_HOT_SLOTS {
        out.push(encode(CompactOpcode::LoadCol, dst, 0, 0, ops[0].word1));
        for op in &ops[1..] {
            out.push(encode(CompactOpcode::MulCol, dst, dst, 0, op.word1));
        }
    } else {
        let (left, right) = ops.split_at(ops.len().div_ceil(2));
        *peak = (*peak).max(usize::from(next) + 1);
        tree(left, dst, next, peak, out);
        tree(right, next, next + 1, peak, out);
        out.push(encode(CompactOpcode::Mul, dst, dst, next, 0));
    }
}

pub(super) fn contract(ops: &[CompactOp], result: usize, peak: &mut usize) -> Vec<CompactOp> {
    let scratch = *peak as u8;
    let mut out = Vec::with_capacity(ops.len());
    let mut pc = 0;
    while pc < ops.len() {
        let op = ops[pc];
        let [code, dst, src, tag] = op.word0.to_le_bytes();
        let n = usize::from(tag & 63);
        let kind = tag >> 6;
        // Guards skip a whole algebraically zero contribution. A knot may
        // need its neighbours for interpolation, even when its own gate is zero.
        if code == CompactOpcode::SkipIfColZero as u8 {
            pc += 1;
            continue;
        }
        if code == CompactOpcode::MulCol as u8
            && kind == 3
            && usize::from(scratch) + 2 <= COMPACT_HOT_SLOTS
            && carry(&ops[pc..], n, result, scratch, &mut out)
        {
            *peak = (*peak).max(usize::from(scratch) + 2);
            pc += 4 * n + 3;
            continue;
        }
        let load = code == CompactOpcode::LoadCol as u8;
        if (load || code == CompactOpcode::MulCol as u8)
            && kind == 0
            && n >= 2
            && usize::from(scratch) < COMPACT_HOT_SLOTS
        {
            let terms = &ops[pc..=pc + n];
            if load {
                tree(terms, dst, scratch, peak, &mut out);
            } else {
                *peak = (*peak).max(usize::from(scratch) + 1);
                tree(terms, scratch, scratch + 1, peak, &mut out);
                out.push(CompactOp::encode(CompactOpcode::Mul, dst, src, scratch, 0));
            }
            pc += n + 1;
            continue;
        }
        let mut plain = op;
        if load || code == CompactOpcode::MulCol as u8 || code == CompactOpcode::AddCol as u8 {
            plain.word0 &= 0x00ff_ffff;
        }
        out.push(plain);
        pc += 1;
    }
    out
}

pub(super) fn knots(words: &[u32], varies: &[u64], round: usize, out: &mut Vec<u32>) {
    let mut degrees = [0u32; COMPACT_MAX_SLOTS];
    for &[header, arg] in words.as_chunks::<2>().0 {
        let [op, dst, a, b] = header.to_le_bytes();
        let dst = usize::from(dst);
        let l = degrees[usize::from(a)];
        let mut r = 0;
        let code = u32::from(op);
        let d = if code == CompactOpcode::GroupFlagsPrefix as u32 {
            31
        } else if code == CompactOpcode::LoadCol as u32
            || code == CompactOpcode::MulCol as u32
            || code == CompactOpcode::AddCol as u32
        {
            let col = ((varies[arg as usize] >> round) & 1) as u32;
            if code == CompactOpcode::LoadCol as u32 {
                col
            } else if code == CompactOpcode::AddCol as u32 {
                l.max(col)
            } else {
                l + col
            }
        } else if code == CompactOpcode::Add as u32 || code == CompactOpcode::Mul as u32 {
            r = degrees[usize::from(b)];
            if code == CompactOpcode::Add as u32 {
                l.max(r)
            } else {
                l + r
            }
        } else if code == CompactOpcode::MulConst as u32 {
            l
        } else if code == CompactOpcode::FmaConst as u32 {
            r = degrees[dst];
            l.max(r)
        } else {
            0
        };
        degrees[dst] = d.min(31);
        out.push(l | (r << 5) | (degrees[dst] << 10));
    }
}
