use std::ptr::null;

use binary_jolt_kernels::link::RecordProductNode as Node;
use binary_jolt_prover::stages::hosted::device::{SymbolicPortFactor, SymbolicPortTable};
use jolt_field::{One, Zero, F128};

use super::super::lower::{schedule_member_dag, Meta, ScheduledMemberDag};
#[cfg(feature = "cuda")]
use super::{
    launch_compact_port_sender_endpoint, CompactBankLayout, CompactEndpointField,
    CompactMaterializeFold2Args, CompactMemberProg, CompactOp, CompactOpcode,
    CompactPushedPrebankArgs, CompactSenderEndpointArgs, COMPACT_PORT_STRIDE,
    COMPACT_STATE_EQ_LANE_OFFSET, COMPACT_STATE_SPLIT_EQ_OFFSET, COMPACT_STATE_TILE_B_OFFSET,
    COMPACT_STATE_TILE_META_OFFSET,
};
use super::{
    compact_partials_fields, CompactColDesc, CompactFactorClass, CompactFamilyRoundArgs,
    PortHeaderKind, PortSourceDesc, COMPACT_NONE,
};
#[cfg(feature = "cuda")]
use crate::device::{Device, DeviceTable, GpuError, Shape};

fn f(seed: u64) -> F128 {
    let lo = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0xbf58_476d_1ce4_e5b9);
    let hi = (seed ^ 0x517c_c1b7_2722_0a95)
        .wrapping_mul(0x94d0_49bb_1331_11eb)
        .wrapping_add(1);
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

#[cfg(feature = "cuda")]
fn pair_field(lo: usize, hi: usize) -> F128 {
    F128::from_raw(u128::from(lo as u64) | (u128::from(hi as u64) << 64))
}

/// Builds a genuine `ReadLayout` `Prefix` table for 1 family at `slot` with `ports` ports,
/// `lanes = 1 << lane_bits`, and `record_bits = m`, returning `(prefix_fields, eval_closure)`
/// where `eval_closure(port, is_output, lane, record)` is the exact direct-sum ground truth.
#[cfg(feature = "cuda")]
struct MockPrefix {
    fields: Vec<F128>,
    ports: usize,
    lanes: usize,
    records: usize,
    dense: Vec<F128>, // indexed by ((is_output * ports + port) * lanes + lane) * records + g
}

#[cfg(feature = "cuda")]
impl MockPrefix {
    fn build(slot: u32, ports: usize, lane_bits: usize, record_bits: usize, seed: u64) -> Self {
        let lanes = 1usize << lane_bits;
        let records = 1usize << record_bits;
        let slot_count = slot as usize + 1;
        let mut fields = vec![F128::zero(); slot_count];
        let dir_base = fields.len();
        fields[slot as usize] = pair_field(dir_base, lanes | (ports << 16) | (record_bits << 32));
        fields.resize(dir_base + ports * lanes, F128::zero());
        let mut dense = vec![F128::zero(); 2 * ports * lanes * records];

        for port in 0..ports {
            for lane in 0..lanes {
                let first = fields.len();
                for is_output in [false, true] {
                    let post = usize::from(is_output);
                    let low = record_bits.min(1);
                    let high = record_bits - low;
                    let rows = 1usize << low;
                    let low_vals: Vec<F128> = (0..rows)
                        .map(|r| {
                            f(seed
                                + (port as u64) * 1009
                                + (lane as u64) * 37
                                + (post as u64) * 503
                                + r as u64)
                        })
                        .collect();
                    let hi_pts: Vec<F128> = (0..high)
                        .map(|b| {
                            f(seed + 7777 + (port as u64) * 53 + (lane as u64) * 11 + b as u64)
                        })
                        .collect();
                    let tag = low | (high << 8) | (post << 16);
                    fields.push(pair_field(0, tag));
                    fields.extend_from_slice(&low_vals);
                    fields.extend_from_slice(&hi_pts);

                    for g in 0..records {
                        let mut w = low_vals[g & (rows - 1)];
                        for (b, &pt) in hi_pts.iter().enumerate() {
                            let bit = (g >> (low + b)) & 1;
                            w *= pt + if bit == 0 { F128::one() } else { F128::zero() };
                        }
                        let in_idx = (port * lanes + lane) * records + g;
                        dense[in_idx] += w;
                        if is_output {
                            let out_idx = ((ports + port) * lanes + lane) * records + g;
                            dense[out_idx] += w;
                        }
                    }
                }
                fields[dir_base + port * lanes + lane] = pair_field(first, fields.len());
            }
        }
        Self {
            fields,
            ports,
            lanes,
            records,
            dense,
        }
    }

    fn eval(&self, port: usize, is_output: bool, lane: usize, g: usize) -> F128 {
        let idx =
            ((usize::from(is_output) * self.ports + port) * self.lanes + lane) * self.records + g;
        self.dense[idx]
    }
}

/// Direct-sum §1.1 member: `P_u(x) = sum_t coeff_t * prod_{c in factors_t} T_c(x)`.
#[cfg(feature = "cuda")]
#[derive(Clone)]
struct DirectMember {
    offset: usize,
    width: usize,
    terms: Vec<(F128, Vec<usize>)>,
}

/// Direct-sum §1.1 oracle over full `(nu + m)`-variable dense tables `T_c(l + 2^nu * g)`.
#[cfg(feature = "cuda")]
struct DirectOracle {
    lane_bits: usize,
    record_bits: usize,
    tables: Vec<Vec<F128>>,
    members: Vec<DirectMember>,
}

#[cfg(feature = "cuda")]
impl DirectOracle {
    fn new(
        lane_bits: usize,
        record_bits: usize,
        tables: Vec<Vec<F128>>,
        members: Vec<DirectMember>,
    ) -> Self {
        let dom = 1usize << (lane_bits + record_bits);
        for t in &tables {
            assert_eq!(t.len(), dom);
        }
        Self {
            lane_bits,
            record_bits,
            tables,
            members,
        }
    }

    fn round_samples(&self, round: usize) -> Vec<(usize, Vec<F128>)> {
        let total = self.lane_bits + self.record_bits;
        let pairs = 1usize << (total - 1 - round);
        let mut out = Vec::new();
        for (mi, member) in self.members.iter().enumerate() {
            if round < member.offset {
                continue;
            }
            let mut sums = vec![F128::zero(); member.width];
            for pair in 0..pairs {
                for (s, sum) in sums.iter_mut().enumerate() {
                    let s_f = F128::from_raw(s as u128);
                    let mut poly_val = F128::zero();
                    for (coeff, factors) in &member.terms {
                        let mut prod = *coeff;
                        for &col in factors {
                            let lo = self.tables[col][2 * pair];
                            let hi = self.tables[col][2 * pair + 1];
                            prod *= lo + s_f * (lo + hi);
                        }
                        poly_val += prod;
                    }
                    *sum += poly_val;
                }
            }
            out.push((mi, sums));
        }
        out
    }

    fn bind(&mut self, challenge: F128) {
        for table in &mut self.tables {
            let next_len = table.len() / 2;
            let mut next = Vec::with_capacity(next_len);
            for j in 0..next_len {
                let lo = table[2 * j];
                let hi = table[2 * j + 1];
                next.push(lo + challenge * (lo + hi));
            }
            *table = next;
        }
    }
}

#[cfg(feature = "cuda")]
fn init_fold_state(live: u32, num_split_eq: usize) -> Vec<F128> {
    let mut state = vec![F128::zero(); COMPACT_STATE_SPLIT_EQ_OFFSET as usize + num_split_eq];
    state[COMPACT_STATE_EQ_LANE_OFFSET as usize] = F128::one();
    state[COMPACT_STATE_TILE_B_OFFSET as usize] = if live > 0 { F128::one() } else { F128::zero() };
    state[COMPACT_STATE_TILE_META_OFFSET as usize] = F128::from_raw(u128::from(live));
    for id in 0..num_split_eq {
        state[COMPACT_STATE_SPLIT_EQ_OFFSET as usize + id] = F128::one();
    }
    state
}

fn const_one_column() -> CompactColDesc {
    CompactColDesc {
        kind: CompactFactorClass::ConstOne as u32,
        lane_window: 0,
        bank_col: COMPACT_NONE,
        data_offset: COMPACT_NONE,
        aux1: 0,
        aux2: 0,
        aux3: 0,
        reserved: 0,
    }
}

// keep: (b) a bad field in warp one must reach the sender latch in warp zero.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn sender_rejects_bad_field_in_second_warp() -> Result<(), GpuError> {
    const FIELDS: usize = 33;
    let mut meta = const_one_column().to_words().to_vec();
    let fields_at = meta.len() as u32;
    let field = CompactEndpointField {
        col_idx: 0,
        const_offset: COMPACT_NONE,
    };
    meta.extend(field.to_words().repeat(FIELDS - 1));
    let last = meta.len();
    meta.extend(field.to_words());
    let state = init_fold_state(1, 0);
    let mut shape = Shape::new(16, 1, Vec::new());
    let meta_id = shape.table(meta.len(), 0..=0).expect("metadata");
    let state_id = shape.table(state.len(), 0..=0).expect("fold state");
    let out_id = shape.table(FIELDS, 0..=0).expect("sender output");
    let fault_id = shape.table(1, 0..=0).expect("fault latch");
    let ctx = Device::new(0, &shape)?.begin()?;
    let state = DeviceTable::from_host(&ctx, state_id, &state)?;
    for (last_col, latch, expected) in [(0, 0, F128::one()), (1, 1, F128::zero())] {
        meta[last] = last_col;
        let metadata = DeviceTable::from_host(&ctx, meta_id, &meta)?;
        let out = DeviceTable::from_host(&ctx, out_id, &[f(1); FIELDS])?;
        let fault = DeviceTable::from_host(&ctx, fault_id, &[0u32])?;
        let args = CompactSenderEndpointArgs {
            pub_tables: null(),
            meta: metadata.device(),
            fold_state: state.device(),
            final_bank: null(),
            out: out.device_mut(),
            fault: fault.device_mut().cast(),
            bank_witness_stride: 0,
            bank_pushed_base: 0,
            bank_pushed_stride: 0,
            lane_bits: 0,
            live: 1,
            cols_at: 0,
            num_cols: 1,
            fields_at,
            num_fields: FIELDS as u32,
        };
        let leases = [&metadata.lease, &state.lease, &out.lease, &fault.lease];
        ctx.launch_leases("compact sender", leases.into_iter(), |stream| {
            // SAFETY: all buffers stay leased through readback. ConstOne needs no bank or tables.
            unsafe { launch_compact_port_sender_endpoint(&args, stream) }
        })?;
        assert_eq!(fault.to_host()?, [latch]);
        assert_eq!(out.to_host()?, [expected; FIELDS]);
    }
    Ok(())
}

fn call_source(headers: &[u32], live: u32, cap: u32, record_bits: u32) -> PortSourceDesc {
    PortSourceDesc {
        headers_or_keys: headers.as_ptr().cast(),
        words: null(),
        prefix: null(),
        prefix_fields: 0,
        header_kind: PortHeaderKind::Call4 as u32,
        live,
        capacity: cap,
        lane_bits: 0,
        record_bits,
        log_t: 4,
        address_bits: 6,
        ports: 2,
        flavour_base: 2,
        flavour_count: 2,
        prefix_slot: 0,
        word_stride: 0,
        word_offset: 0,
        word_count: 0,
        port_words: [4, 4, 0],
        reserved: 0,
    }
}

fn test_round(meta: &[u32], state: &[F128], members_at: u32) -> CompactFamilyRoundArgs {
    CompactFamilyRoundArgs {
        source: call_source(&[], 0, 2, 1),
        pub_tables: null(),
        meta: meta.as_ptr().cast(),
        fold_state: state.as_ptr().cast(),
        active_bank: null(),
        record_c0: null(),
        partials: std::ptr::null_mut(),
        fault: std::ptr::null_mut(),
        pairs: 1,
        bank_witness_stride: 0,
        bank_pushed_base: 0,
        bank_pushed_stride: 0,
        round: 0,
        cols_at: 0,
        num_cols: 1,
        members_at,
        num_members: 1,
        max_width: 2,
        blocks: 1,
        word_lut_offset: COMPACT_NONE,
        max_slots: 0,
        max_active_cols: 0,
    }
}

// keep: (c) split groups share the full family's grid and backing rows.
#[test]
fn port_round_grid_respects_domain_scratch_and_device_limits() {
    use super::super::launch::round_blocks;
    use super::COMPACT_MAX_BLOCKS;

    let cap = compact_partials_fields(4, COMPACT_MAX_BLOCKS);
    assert_eq!(round_blocks(5, 4, cap, 0), Some(3));
    assert_eq!(round_blocks(4096, 4, cap, 0), Some(COMPACT_MAX_BLOCKS));
    assert_eq!(round_blocks(4096, 4, cap, 3), Some(12));
    let short = compact_partials_fields(4, 3) - 1;
    assert_eq!(round_blocks(4096, 4, short, 3), Some(2));
    assert_eq!(round_blocks(4096, 4, 0, 3), None);
}

// keep: (c) split launches skip inactive slots and stop on the first failure.
#[test]
fn mixed_record_widths_stop_on_error() {
    use super::super::projection::launch_record_groups;

    let args = CompactFamilyRoundArgs {
        num_members: 3,
        max_width: 20,
        ..test_round(&[], &[], 17)
    };
    let slots = [Some((0, 4)), None, Some((1, 20)), Some((2, 16))];
    let mut calls = Vec::new();
    let status = launch_record_groups(&args, &slots, |a| {
        calls.push((a.members_at, a.max_width));
        if calls.len() == 2 {
            7
        } else {
            0
        }
    })
    .expect("valid groups");
    assert_eq!((status, calls), (7, vec![(17, 4), (21, 20)]));
}

fn folded_program(
    tables: &[SymbolicPortTable],
    nodes: &[Node],
    terms: &[(F128, usize)],
    nonzero: bool,
) -> ScheduledMemberDag {
    let mut meta = Meta::default();
    for i in 0..tables.len() {
        let col = CompactColDesc {
            kind: CompactFactorClass::ConstLane as u32,
            data_offset: i as u32,
            ..const_one_column()
        };
        meta.extend(col.to_words());
    }
    let mut constants = vec![f(999)];
    let code = schedule_member_dag(nodes, terms, tables, &mut meta, &mut constants).expect("DAG");
    if nonzero {
        let state: Vec<_> = tables
            .iter()
            .enumerate()
            .map(|(i, table)| match table.factor {
                SymbolicPortFactor::ConstOne => F128::one(),
                _ => f(71 + i as u64),
            })
            .collect();
        let mut values: Vec<F128> = Vec::new();
        for node in nodes {
            let v = match node {
                Node::Column(i) => state[*i],
                Node::Product2(i, j) => values[*i] * values[*j],
                Node::Product(cols) => cols.iter().map(|&i| values[i]).product(),
                Node::Sum(cols) => cols.iter().map(|&i| values[i]).sum(),
            };
            values.push(v);
        }
        let expected: F128 = terms.iter().map(|&(c, i)| c * values[i]).sum();
        assert!(!expected.is_zero());
    }
    code
}

// keep: (c) folded flag sums preserve the original products and share one selector across paths.
#[test]
fn folded_flag_products_match_original_terms() {
    let tables: Vec<_> = (0..49)
        .map(|i| SymbolicPortTable {
            column: None,
            slots: 0,
            lane_start: 0,
            lane_end: 0,
            records: i < 26,
            factor: if i < 26 {
                SymbolicPortFactor::Flag { flavour: i }
            } else {
                SymbolicPortFactor::ConstLane { values: vec![f(1)] }
            },
        })
        .collect();
    let mut nodes: Vec<_> = (0..tables.len()).map(Node::Column).collect();
    let mut access = Vec::new();
    // Each head path shares the mask, seven cycle digits and six head digits.
    for path in 40..47 {
        let common = nodes.len();
        nodes.push(Node::Product((26..40).chain([path]).collect()));
        for flag in 0..26 {
            access.push((f(3), nodes.len()));
            nodes.push(Node::Product2(flag, common));
        }
    }
    let code = folded_program(&tables, &nodes, &access, true);
    assert_eq!((code.product_count, code.num_ops), (16, 49));
    assert!(code.peak_slots <= 3);

    let start = nodes.len();
    nodes.push(Node::Product(vec![0, 26, 26]));
    nodes.push(Node::Product(vec![26, 1, 26]));
    nodes.push(Node::Sum(vec![0, 1]));
    nodes.push(Node::Product2(0, 1));
    let mut overflow = Vec::new();
    for i in 1..=23 {
        for flag in [0, i] {
            overflow.push((F128::one(), nodes.len()));
            nodes.push(Node::Product2(flag, 25 + i));
        }
    }
    let check = |terms: &[(F128, usize)], nz| folded_program(&tables, &nodes, terms, nz);
    assert_eq!(check(&overflow, true).product_count, 46);
    let a = (f(2), start);
    let b = (f(2), start + 1);
    let zero = (F128::zero(), start);
    let one = F128::one();
    let mixed = check(&[a, a, b, (f(3), start), zero], true);
    assert_eq!((mixed.product_count, mixed.num_ops), (6, 10));
    assert_eq!(mixed.peak_slots, 2);
    assert_eq!(check(&[zero], false).num_ops, 0);
    let cancel = check(&[a, a], false);
    assert_eq!((cancel.product_count, cancel.num_ops), (3, 5));
    assert_eq!(check(&[(one, 0), (one, 1)], true).num_ops, 2);
    assert_eq!(check(&[a, (f(3), start + 1)], true).product_count, 6);
    assert_eq!(check(&[a, b, (one, 26)], true).product_count, 6);
    assert_eq!(check(&[a, b, (one, start + 2)], true).product_count, 6);
    assert_eq!(check(&[(f(2), start + 3)], true).num_ops, 1);
}

// keep: (c) distributive factoring collapses carry heads and link-address recurrences.
#[test]
fn distributive_factoring_collapses_carry_heads_and_link_addr() {
    let tables: Vec<_> = (0..24)
        .map(|_| SymbolicPortTable {
            column: None,
            slots: 0,
            lane_start: 0,
            lane_end: 0,
            records: false,
            factor: SymbolicPortFactor::ConstLane { values: vec![f(1)] },
        })
        .collect();
    let mut nodes: Vec<_> = (0..tables.len()).map(Node::Column).collect();
    let mut write_terms = Vec::new();
    for top in [None, Some(19usize)] {
        for p in 0..7usize {
            let mut cols = vec![0usize, 3 + p];
            if let Some(t) = top {
                cols.push(t);
            }
            cols.extend(11..11 + p);
            let head = nodes.len();
            nodes.push(Node::Product(cols));
            let r5 = nodes.len();
            nodes.push(Node::Product2(1, head));
            write_terms.push((f(5), r5));
            let r4 = nodes.len();
            nodes.push(Node::Product2(2, head));
            write_terms.push((f(5) * f(7), r4));
        }
    }
    let write_code = folded_program(&tables, &nodes, &write_terms, true);
    assert!(write_code.product_count <= 20);
    assert!(write_code.peak_slots <= 4);

    let mut link_terms = Vec::new();
    for j in 0..8usize {
        for base in [j, 8 + j] {
            let mut cols = vec![base];
            cols.extend(16..16 + j);
            link_terms.push((F128::one(), nodes.len()));
            nodes.push(Node::Product(cols));
        }
    }
    let link_code = folded_program(&tables, &nodes, &link_terms, true);
    assert!(link_code.product_count <= 12);
    assert!(link_code.peak_slots <= 4);
}

// keep: (c) both CUDA tiles must reduce to the direct samples, including tails and faults.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn compact_round_tiles_match_direct_samples() -> Result<(), GpuError> {
    use super::launch_compact_port_family_round;

    const BANK_START: usize = 1 + 32 * 2;
    const KEYS: [(u8, u8); 6] = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)];
    const COLS: usize = KEYS.len();
    let mut meta = const_one_column().to_words().repeat(123);
    for (col, &(ptr_kind, shift)) in KEYS.iter().enumerate() {
        let aux0 = u16::from(ptr_kind) | (u16::from(shift) << 8);
        let desc = CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, 1, aux0),
            data_offset: 1,
            bank_col: col as u32,
            aux1: 31,
            ..const_one_column()
        };
        meta.extend(desc.to_words());
    }
    let op0 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadOne, 8, 0, 0, 0).to_words());
    let op1 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 123).to_words());
    let op2 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 124).to_words());
    meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, 125).to_words());
    let op3 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, 126).to_words());
    for i in [127, 128, 123] {
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, i).to_words());
    }
    let members_at = meta.len();
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 5 * 4, 0..=0).expect("programs");
    let hd = shape.table(32 * 4, 0..=0).expect("headers");
    let sd = shape
        .table(BANK_START + 48 + 24, 0..=0)
        .expect("state and banks");
    let capacity = compact_partials_fields(5, 3);
    let pd = shape.table(capacity, 0..=0).expect("rows");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    for widths in [&[1, 2, 3, 4][..], &[1, 2, 3, 5], &[1, 2, 3, 4, 2]] {
        meta.truncate(members_at);
        let mut members = Vec::new();
        for &width in widths {
            let (ops_at, num_ops, factors): (u32, u32, &[usize]) = match width {
                1 => (op0, 1, &[]),
                2 => (op1, 1, &[0]),
                3 => (op2, 2, &[1, 2]),
                4 => (op3, 3, &[3, 4, 5]),
                _ => (op3, 4, &[3, 4, 5, 0]),
            };
            let prog = CompactMemberProg {
                ops_at,
                num_ops,
                result_slot: 8,
                width,
            };
            meta.extend(prog.to_words());
            members.push(DirectMember {
                width: width as usize,
                offset: 0,
                terms: vec![(F128::one(), factors.to_vec())],
            });
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let len = compact_partials_fields(widths.len(), 3);
        for (m, live, bad) in (0..=5)
            .flat_map(|m| [(m, 0, false), (m, ((1usize << m) - 1).max(1), false)])
            .chain([(5, 31, true)])
        {
            let rows = 1usize << m;
            let mut headers = vec![0u32; 4 * rows];
            let bank_a = CompactBankLayout::bank_a(m, rows, COLS, 0).expect("A");
            let bank_b = CompactBankLayout::bank_b(m, rows, COLS, 0).expect("B");
            let mut state: Vec<_> = (0..BANK_START as u64).map(f).collect();
            state[0] = f(71);
            state.resize(BANK_START + bank_a.fields + bank_b.fields, f(999));
            let mut dense = vec![vec![F128::zero(); rows * 2]; COLS];
            for g in 0..rows {
                let cycle = g as u32;
                let base0 = (cycle * 7 + 1) & 31;
                let base1 = (cycle * 11 + 3) & 31;
                headers[4 * g] = (2 << 26) | cycle;
                headers[4 * g + 1] = base0;
                headers[4 * g + 2] = base1;
                let ptrs = [cycle, base0, base1];
                for (&(ptr_kind, shift), table) in KEYS.iter().zip(&mut dense) {
                    let digit = ((ptrs[usize::from(ptr_kind)] >> shift) & 31) as usize;
                    let at = if g < live { 1 + 2 * digit } else { 1 };
                    table[2 * g..2 * g + 2].copy_from_slice(&state[at..at + 2]);
                }
            }
            if bad {
                headers[4 * 29] |= 32;
            }
            let mut source = call_source(&headers, live as u32, rows as u32, m as u32);
            source.log_t = 5;
            source.lane_bits = 1;
            let records = DeviceTable::from_host(&ctx, hd, &headers)?;
            let mut oracle = DirectOracle::new(1, m, dense, members.clone());
            for round in 0..=m {
                let (bank, stride) = if round.is_multiple_of(2) {
                    (BANK_START + bank_a.fields, bank_b.witness_stride)
                } else {
                    (BANK_START, bank_a.witness_stride)
                };
                if round >= 3 {
                    for (i, table) in oracle.tables.iter().enumerate() {
                        let at = bank + i * stride;
                        state[at..at + table.len()].copy_from_slice(table);
                    }
                }
                let data = DeviceTable::from_host(&ctx, sd, &state)?;
                let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
                let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
                let mut dev_source = source;
                dev_source.headers_or_keys = records.device();
                let args = CompactFamilyRoundArgs {
                    source: dev_source,
                    meta: metadata.device(),
                    fold_state: data.device(),
                    record_c0: data.device(),
                    active_bank: data.device().cast::<F128>().wrapping_add(bank).cast(),
                    partials: out.device_mut(),
                    fault: latch.device_mut().cast(),
                    round: round as u32,
                    pairs: (rows >> round) as u64,
                    blocks: 3,
                    num_cols: 129,
                    num_members: widths.len() as u32,
                    max_width: *widths.iter().max().expect("members"),
                    bank_witness_stride: stride as u64,
                    ..test_round(&meta, &state, members_at as u32)
                };
                let leases = [
                    &records.lease,
                    &metadata.lease,
                    &data.lease,
                    &out.lease,
                    &latch.lease,
                ];
                ctx.launch_leases("compact round", leases.into_iter(), |stream| {
                    // SAFETY: all input and output pointers refer to leased device tables.
                    unsafe { launch_compact_port_family_round(&args, stream) }
                })?;
                assert_eq!(latch.to_host()?, [u32::from(bad)]);
                let gpu = out.to_host()?;
                for (mi, expected) in oracle.round_samples(round) {
                    let blocks = gpu.as_chunks::<COMPACT_PORT_STRIDE>().0;
                    let rows = &blocks[3 * mi..3 * mi + 3];
                    if bad {
                        assert!(rows[2].iter().all(Zero::is_zero));
                        continue;
                    }
                    for row in rows {
                        assert!(row[expected.len()..].iter().all(Zero::is_zero));
                    }
                    for (s, &value) in expected.iter().enumerate() {
                        assert_eq!(rows[0][s] + rows[1][s] + rows[2][s], value);
                    }
                }
                if bad {
                    break;
                }
                let challenge = f(70 + round as u64);
                oracle.bind(challenge);
                if round == 0 {
                    for pair in state[1..BANK_START].as_chunks_mut::<2>().0 {
                        let delta = pair[0] + pair[1];
                        pair[0] += challenge * delta;
                    }
                }
            }
        }
    }
    Ok(())
}

// keep: (c) sixteen-pair lane passes must preserve the original block stripes and sample order.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn compact_lane_round_preserves_block_partials() -> Result<(), GpuError> {
    use super::{
        launch_compact_port_family_round, meta_words, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_LANE_DEP_COLS_SHIFT, COMPACT_STAGE_OPS, COMPACT_STAGE_PAIRS,
        COMPACT_VARY_COLS_SHIFT,
    };

    const LIVE: usize = 193;
    let mut headers = vec![0u32; LIVE * 4];
    for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        row[0] = (2 << 26) | g as u32;
    }
    let state: Vec<_> = (0..LIVE as u64 * 32).map(f).collect();
    let widths = [5, 4, 3];
    let len = compact_partials_fields(widths.len(), 3);
    // Exceed the base staging budget by 20 ops so LaneHot16Pairs4W stages all three
    // members via its extra room while smaller tiles keep the third program global.
    let long_ops = COMPACT_STAGE_OPS + 20;
    let mut shape = Shape::new(16, 1, Vec::new());
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("dictionary");
    let words = 48 * meta_words::<CompactColDesc>()
        + (3 + long_ops) * meta_words::<CompactOp>()
        + widths.len() * meta_words::<CompactMemberProg>();
    let md = shape.table(words, 0..=0).expect("meta");
    let pd = shape.table(len, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    // Without packed bounds the full column layout fits only two wide warps.
    let tight = 0x2u32 | (2 << COMPACT_VARY_COLS_SHIFT) | (2 << COMPACT_LANE_DEP_COLS_SHIFT);
    let mut flag = const_one_column();
    flag.kind = CompactFactorClass::Flag as u32;
    for (bits, slot, cols, stripe) in [
        (5u8, 7, tight, 64),
        (4, 7, tight, 32),
        (3, 7, 0, 32),
        (2, 23, 0, 16),
        (5, 23, 0, 32),
        (5, 7, 0, 64), // Two wide warps cannot preserve this stripe.
        (2, 7, 1, 32), // One cached column forces checked evaluation.
    ] {
        let rows = COMPACT_STAGE_PAIRS >> (bits - 1);
        let mut source = call_source(&headers, LIVE as u32, rows as u32, rows.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = u32::from(bits);
        let mut meta = flag.to_words().repeat(47);
        let dict = CompactColDesc {
            kind: CompactFactorClass::DictPtr as u32,
            lane_window: CompactColDesc::pack_lane_window(0, bits, 0),
            data_offset: 0,
            aux1: 255,
            ..const_one_column()
        };
        meta.extend(dict.to_words());
        let short_ops_at = meta.len() as u32;
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, slot, 0, 0, 0).to_words());
        meta.extend(CompactOp::skip_if_col_zero(1, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, slot, slot, 0, 47).to_words());
        let long_ops_at = meta.len() as u32;
        let one = CompactOp::encode(CompactOpcode::LoadOne, slot, 0, 0, 0);
        meta.extend(one.to_words().repeat(long_ops - 2));
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, slot, 0, 0, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, slot, slot, 0, 47).to_words());
        let members_at = meta.len() as u32;
        let mut expected = vec![F128::zero(); len];
        for (mi, width) in widths.into_iter().enumerate() {
            let (ops_at, num_ops) = if mi == 2 {
                (long_ops_at, long_ops as u32)
            } else {
                (short_ops_at, 3)
            };
            let prog = CompactMemberProg {
                ops_at,
                num_ops,
                result_slot: u32::from(slot),
                width,
            };
            meta.extend(prog.to_words());
            let live = &state[..(LIVE << bits)];
            let samples = &[0u128, 2, 3, 4][..width as usize - 1];
            for (pair, &[lo, hi]) in live.as_chunks::<2>().0.iter().enumerate() {
                let row = (3 * mi + (pair / stripe) % 3) * COMPACT_PORT_STRIDE;
                for (s, &x) in samples.iter().enumerate() {
                    expected[row + s] += lo + F128::from_raw(x) * (lo + hi);
                }
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let args = CompactFamilyRoundArgs {
            source,
            pairs: COMPACT_STAGE_PAIRS as u64,
            blocks: 3,
            num_cols: 48,
            num_members: widths.len() as u32,
            max_width: 5,
            max_slots: u32::from(slot) + 1,
            max_active_cols: COMPACT_FLAG_SKIP_SAMPLE_ONE | cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("compact lane round", leases.into_iter(), |stream| {
            // SAFETY: the dictionary, headers, programs and outputs stay leased through readback.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(out.to_host()?, expected, "{bits}/{slot}/{cols}");
    }
    Ok(())
}

// keep: (c) complete and oversized programs must preserve every block partial and padding slot.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn staged_port_round_preserves_block_partials() -> Result<(), GpuError> {
    use super::{
        compact_eval_width, launch_compact_port_family_round, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_STAGE_OPS, COMPACT_STAGE_PAIRS,
    };

    const ROWS: usize = 2 * COMPACT_STAGE_PAIRS;
    const LIVE: usize = 193;
    const COLS: usize = 192;
    let mut headers = vec![0u32; LIVE * 4];
    let state = init_fold_state(LIVE as u32, 0);
    let flag = CompactColDesc {
        kind: CompactFactorClass::Flag as u32,
        ..const_one_column()
    }
    .to_words();
    let mut meta = flag.repeat(2);
    meta.extend(const_one_column().to_words().repeat(COLS - 3));
    meta.extend(flag);
    let wide_at = meta.len();
    let last = (COLS - 1) as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, last).to_words());
    for col in 2..last {
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, col).to_words());
    }
    let one = CompactOp::encode(CompactOpcode::LoadOne, 8, 0, 0, 0);
    meta.extend(one.to_words().repeat(COMPACT_STAGE_OPS - 1));
    for col in [0, 1] {
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, col).to_words());
    }
    let members_at = meta.len();
    // The second program stays global. The first, third and fourth fill the staged buffer.
    let lengths = [1, COMPACT_STAGE_OPS + 1, COMPACT_STAGE_OPS - 2, 1];
    let programs = lengths.map(|n| (members_at - 2 * n, n));
    let capacity = compact_partials_fields(lengths.len() + 1, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape
        .table(members_at + 4 * (lengths.len() + 1), 0..=0)
        .expect("meta");
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let pd = shape.table(capacity, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    // Only the marked odd record contributes. Its record-round polynomial is x.
    for (round, width, max_slots, max_active_cols, stripe, marker, members) in [
        (0, 4, 9, 2, 16, 39usize, 4),
        (1, 17, 24, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4, 39, 4),
        (1, 16, 9, 1, 4, 39, 4), // Only one of the two referenced columns fits.
        // Pairs 3, 19 and 27 fall in successive stripes. The third spans both passes.
        (1, 20, 16, 191, 4, 7, 4),
        (1, 18, 16, 192, 2, 39, 4),
        (1, 21, 16, COMPACT_FLAG_SKIP_SAMPLE_ONE | 0xbf, 4, 55, 4),
        (1, 20, 16, 192, 2, 55, 4),
        (1, 17, 9, 1, 4, 55, 4),
        // The partial assignment changes at the full-width shared-memory boundary.
        (1, 32, 16, 192, 2, 39, 4),
        (1, 32, 16, 191, 4, 39, 4),
        // The fifth member fills the short record cache or misses its final column.
        (1, 20, 24, 192, 2, 39, 5),
        (1, 32, 24, COMPACT_FLAG_SKIP_SAMPLE_ONE | 0xbf, 2, 55, 5),
    ] {
        for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            row[0] = (2 + u32::from(g != marker)) << 26;
        }
        let records = DeviceTable::from_host(&ctx, hd, &headers)?;
        let mut source = call_source(&headers, LIVE as u32, ROWS as u32, ROWS.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = 1;
        meta.truncate(members_at);
        let skip = max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE != 0;
        let len = compact_partials_fields(members, 3);
        let mut expected = vec![F128::zero(); len];
        let block = ((marker >> round) / stripe) % 3;
        let all = programs.into_iter().chain([(wide_at, COLS - 2)]);
        for (mi, (start, n)) in all.take(members).enumerate() {
            let prog = CompactMemberProg {
                ops_at: start as u32,
                num_ops: n as u32,
                result_slot: 8,
                width: if mi == 0 { width } else { 3 },
            };
            meta.extend(prog.to_words());
            for s in 0..compact_eval_width(prog.width, skip) {
                let x = s + u32::from(skip && s != 0);
                let value = if round == 0 {
                    F128::one()
                } else {
                    F128::from_raw(u128::from(x))
                };
                expected[(3 * mi + block) * COMPACT_PORT_STRIDE + s as usize] = value;
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let args = CompactFamilyRoundArgs {
            source,
            round,
            pairs: (ROWS >> round) as u64,
            blocks: 3,
            num_cols: COLS as u32,
            num_members: members as u32,
            max_width: width,
            max_slots,
            max_active_cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at as u32)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("staged port round", leases.into_iter(), |stream| {
            // SAFETY: the inputs, latch and partial rows are leased for this launch.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(
            out.to_host()?,
            expected,
            "{width}/{max_active_cols}/{marker}"
        );
    }
    Ok(())
}

// keep: (c) mixed-width record tiles must preserve per-block partials across exchange and fallback.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn mixed_widths_record_tiles_preserve_block_partials() -> Result<(), GpuError> {
    use super::{
        compact_eval_width, launch_compact_port_family_round, COMPACT_FLAG_SKIP_SAMPLE_ONE,
        COMPACT_STAGE_PAIRS,
    };

    const ROWS: usize = 2 * COMPACT_STAGE_PAIRS;
    const LIVE: usize = 193;
    const COLS: usize = 5;
    let mut headers = vec![0u32; LIVE * 4];
    for (g, row) in headers.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let active = !g.is_multiple_of(5) && g % 7 != 3;
        row[0] = ((2 + u32::from(!active)) << 26) | g as u32;
    }
    let mut state = init_fold_state(LIVE as u32, 0);
    let scale_off = state.len() as u32;
    let scales = [f(101), f(202), f(303), f(404)];
    state.extend_from_slice(&scales);

    let mut meta = CompactColDesc {
        kind: CompactFactorClass::Flag as u32,
        ..const_one_column()
    }
    .to_words()
    .to_vec();
    for mi in 0..4u32 {
        meta.extend(
            CompactColDesc {
                kind: CompactFactorClass::ConstLane as u32,
                lane_window: CompactColDesc::pack_lane_window(0, 1, 0),
                data_offset: scale_off + mi,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let mut prog_ops = [0u32; 4];
    for (mi, dst) in prog_ops.iter_mut().enumerate() {
        *dst = meta.len() as u32;
        meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 0, 0, 0, 0).to_words());
        meta.extend(CompactOp::skip_if_col_zero(1, 0).to_words());
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 0, 0, 0, 1 + mi as u32).to_words());
    }
    let members_at = meta.len();

    let cap = compact_partials_fields(4, 3);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 16, 0..=0).expect("meta");
    let hd = shape.table(headers.len(), 0..=0).expect("headers");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let pd = shape.table(cap, 0..=0).expect("partials");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;

    let cases: [(&[u32], u32, u32, u32, usize); 11] = [
        (&[12, 4, 3, 14], 14, 16, 0, 4),
        (&[17, 5, 4, 16], 17, 16, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4),
        (&[12, 6, 3, 14], 14, 16, 0, 4),
        (&[12, 4, 3, 14], 14, 16, 1, 4),
        (&[12, 4, 3, 14], 14, 8, 0, 8),
        (&[17, 5, 4, 16], 17, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 8),
        (&[20, 4, 3, 14], 20, 8, 0, 4),
        (&[21, 5, 4, 16], 21, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 4),
        (&[7, 6, 5, 4], 7, 8, 0, 8),
        (&[9, 7, 6, 5], 9, 8, COMPACT_FLAG_SKIP_SAMPLE_ONE, 8),
        (&[4, 3], 6, 8, 0, 8),
    ];
    for (widths, max_width, max_slots, max_active_cols, stripe) in cases {
        meta.truncate(members_at);
        let skip = (max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE) != 0;
        let len = compact_partials_fields(widths.len(), 3);
        let mut expected = vec![F128::zero(); len];
        for (mi, &width) in widths.iter().enumerate() {
            let prog = CompactMemberProg {
                ops_at: prog_ops[mi],
                num_ops: 3,
                result_slot: 0,
                width,
            };
            meta.extend(prog.to_words());
            let eval_w = compact_eval_width(width, skip);
            for pair in 0..LIVE.div_ceil(2) {
                let g0 = 2 * pair;
                let b0 = u64::from((headers[4 * g0] >> 26) == 2);
                let b1 = u64::from(g0 + 1 < LIVE && (headers[4 * (g0 + 1)] >> 26) == 2);
                let lo = F128::from_raw(u128::from(b0));
                let delta = F128::from_raw(u128::from(b0 ^ b1));
                let row = (3 * mi + (pair / stripe) % 3) * COMPACT_PORT_STRIDE;
                for s in 0..eval_w {
                    let x = s + u32::from(skip && s != 0);
                    let v = (lo + F128::from_raw(u128::from(x)) * delta) * scales[mi];
                    expected[row + s as usize] += v;
                }
            }
        }
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
        let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let mut source = call_source(&headers, LIVE as u32, ROWS as u32, ROWS.ilog2());
        source.headers_or_keys = records.device();
        source.log_t = 8;
        source.lane_bits = 1;
        let args = CompactFamilyRoundArgs {
            source,
            round: 1,
            pairs: COMPACT_STAGE_PAIRS as u64,
            blocks: 3,
            num_cols: COLS as u32,
            num_members: widths.len() as u32,
            max_width,
            max_slots,
            max_active_cols,
            meta: metadata.device(),
            fold_state: data.device(),
            partials: out.device_mut(),
            fault: latch.device_mut().cast(),
            ..test_round(&meta, &state, members_at as u32)
        };
        let leases = [
            &records.lease,
            &metadata.lease,
            &data.lease,
            &out.lease,
            &latch.lease,
        ];
        ctx.launch_leases("mixed widths round", leases.into_iter(), |stream| {
            // SAFETY: all input and output tables stay leased through readback.
            unsafe { launch_compact_port_family_round(&args, stream) }
        })?;
        assert_eq!(latch.to_host()?, [0]);
        assert_eq!(out.to_host()?, expected, "{max_width}/{max_slots}/{stripe}");
    }
    Ok(())
}

// keep: (b) only pushed columns may read B when fold2 overwrites A with mixed columns.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn pushed_prebank_mixed_fold_matches_direct() -> Result<(), GpuError> {
    check_mixed_fold(2)
}

// keep: (c) check every shuffled pair at the vector threshold and across two warps.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn pushed_prebank_vector_fold_matches_direct() -> Result<(), GpuError> {
    check_mixed_fold(6)?;
    check_mixed_fold(7)
}

#[cfg(feature = "cuda")]
fn check_mixed_fold(record_bits: usize) -> Result<(), GpuError> {
    use super::{launch_compact_port_materialize_fold2, launch_compact_port_pushed_prebank};

    let rows = 1usize << record_bits;
    let prefix = MockPrefix::build(0, 1, 0, record_bits, 777);
    let mut meta = vec![0u32; 4];
    for kind in [CompactFactorClass::Flag, CompactFactorClass::Pushed] {
        meta.extend(
            CompactColDesc {
                kind: kind as u32,
                bank_col: 0,
                ..const_one_column()
            }
            .to_words(),
        );
    }
    let witness_cols_at = meta.len() as u32;
    let pushed_cols_at = witness_cols_at + 1;
    meta.extend([0u32, 1]);
    let mut state = init_fold_state(1, 0);
    let (r, s) = (f(11), f(13));
    state.extend([r, s]);
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(meta.len(), 0..=0).expect("metadata");
    let pd = shape.table(prefix.fields.len(), 0..=0).expect("prefix");
    let sd = shape.table(state.len(), 0..=0).expect("state");
    let ad = shape.table(rows, 0..=0).expect("bank A");
    let bd = shape.table(rows / 2, 0..=0).expect("bank B");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
    let weights = DeviceTable::from_host(&ctx, pd, &prefix.fields)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    let a = DeviceTable::from_host(&ctx, ad, &vec![F128::zero(); rows])?;
    let b = DeviceTable::from_host(&ctx, bd, &vec![F128::zero(); rows / 2])?;
    assert_eq!((a.device().addr() | b.device().addr()) & 15, 0);
    let fault = DeviceTable::from_host(&ctx, fd, &[0u32])?;
    let leases = [
        &metadata.lease,
        &weights.lease,
        &data.lease,
        &a.lease,
        &b.lease,
        &fault.lease,
    ];
    let mut source = call_source(&[], 1, rows as u32, record_bits as u32);
    source.headers_or_keys = metadata.device();
    source.flavour_base = 0;
    source.ports = 1;
    source.prefix = weights.device();
    source.prefix_fields = prefix.fields.len() as u64;
    let c0 = data.device().cast::<F128>().wrapping_add(state.len() - 2);
    let init = CompactPushedPrebankArgs {
        source,
        meta: metadata.device(),
        fold_state: data.device(),
        src_bank: null(),
        dst_bank: a.device_mut(),
        challenge: null(),
        fault: fault.device_mut().cast(),
        src_stride: 0,
        dst_stride: rows as u64,
        cols_at: 4,
        num_cols: 2,
        pushed_cols_at,
        num_pushed_cols: 1,
        round: 0,
        is_fold: 0,
    };
    let fold = CompactPushedPrebankArgs {
        src_bank: a.device(),
        dst_bank: b.device_mut(),
        challenge: c0.cast(),
        src_stride: rows as u64,
        dst_stride: (rows / 2) as u64,
        is_fold: 1,
        ..init
    };
    for args in [init, fold] {
        ctx.launch_leases("pushed prebank", leases.into_iter(), |stream| {
            // SAFETY: all buffers are leased and the banks are disjoint.
            unsafe { launch_compact_port_pushed_prebank(&args, stream) }
        })?;
    }
    let mat = CompactMaterializeFold2Args {
        source,
        pub_tables: null(),
        meta: metadata.device(),
        fold_state: data.device_mut(),
        dst_bank: a.device_mut(),
        c0: c0.cast(),
        c1: c0.wrapping_add(1).cast(),
        src_pushed_bank: b.device(),
        fault: fault.device_mut().cast(),
        dst_witness_stride: 1,
        dst_pushed_base: 1,
        dst_pushed_stride: (rows / 4) as u64,
        src_pushed_stride: (rows / 2) as u64,
        fold_steps: 2,
        cols_at: 4,
        num_cols: 2,
        witness_cols_at,
        num_witness_cols: 1,
        pushed_cols_at,
        num_pushed_cols: 1,
        split_eq_at: 0,
        split_eq_count: 0,
        has_tile: 0,
        word_lut_offset: COMPACT_NONE,
        src_pushed_steps: 1,
    };
    ctx.launch_leases("mixed fold", leases.into_iter(), |stream| {
        // SAFETY: the last two leased state fields hold the immutable challenges.
        unsafe { launch_compact_port_materialize_fold2(&mat, stream) }
    })?;
    assert_eq!(fault.to_host()?, [0]);
    let bind = |x: F128, y: F128, c: F128| x + c * (x + y);
    let v = |g| prefix.eval(0, false, 0, g);
    let folded = |j: usize| bind(v(2 * j), v(2 * j + 1), r);
    for (j, value) in b.to_host()?.into_iter().enumerate() {
        assert_eq!(value, folded(j), "prebank row {j} of {}", rows / 2);
    }
    let result = a.to_host()?;
    assert_eq!(result[0], (F128::one() + r) * (F128::one() + s));
    for j in 0..rows / 4 {
        assert_eq!(result[1 + j], bind(folded(2 * j), folded(2 * j + 1), s));
    }
    Ok(())
}

