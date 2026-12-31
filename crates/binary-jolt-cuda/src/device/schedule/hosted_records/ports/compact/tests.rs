use std::ffi::c_void;
use std::ptr::{null, null_mut};

use jolt_field::{One, Zero, F128};

use super::super::launch::{launch_port_reply, PortReplyArgs};
use super::{
    compact_partials_fields, launch_compact_port_family_round,
    launch_compact_port_materialize_fold2, launch_compact_port_sender_endpoint, CompactBankLayout,
    CompactColDesc, CompactEndpointField, CompactFactorClass, CompactFamilyRoundArgs,
    CompactMaterializeFold2Args, CompactMemberProg, CompactOp, CompactOpcode,
    CompactSenderEndpointArgs, PortHeaderKind, PortSourceDesc, COMPACT_NONE, COMPACT_PORT_STRIDE,
    COMPACT_STATE_EQ_LANE_OFFSET, COMPACT_STATE_SPLIT_EQ_OFFSET, COMPACT_STATE_TILE_B_OFFSET,
    COMPACT_STATE_TILE_META_OFFSET,
};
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
pub(in crate::device::schedule::hosted_records) fn sender_rejects_bad_field_in_second_warp(
) -> Result<(), GpuError> {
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

fn call_source(headers_or_keys: *const c_void, live: u32, record_bits: u32) -> PortSourceDesc {
    PortSourceDesc {
        headers_or_keys,
        words: null(),
        prefix: null(),
        prefix_fields: 0,
        windows: null_mut(),
        window_fields: 0,
        header_kind: PortHeaderKind::Call4 as u32,
        live,
        capacity: 1 << record_bits,
        lane_bits: 1,
        record_bits,
        log_t: 5,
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

// keep: (c) short families materialize their only bank at the sender, including a padded pair.
pub(in crate::device::schedule::hosted_records) fn short_record_senders() -> Result<(), GpuError> {
    let mut meta = CompactColDesc {
        kind: CompactFactorClass::DictPtr as u32,
        data_offset: 0,
        bank_col: 0,
        aux1: 3,
        ..const_one_column()
    }
    .to_words()
    .to_vec();
    let fields_at = meta.len() as u32;
    meta.extend(
        CompactEndpointField {
            col_idx: 0,
            const_offset: COMPACT_NONE,
        }
        .to_words(),
    );
    let headers = [(2u32 << 26) | 1, 0, 0, 0, (2 << 26) | 2, 0, 0, 0];
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(meta.len(), 0..=0).expect("metadata");
    let hd = shape.table(headers.len(), 0..=0).expect("records");
    let sd = shape
        .table(init_fold_state(0, 0).len(), 0..=0)
        .expect("state");
    let td = shape.table(4, 0..=0).expect("dictionary");
    let bd = shape.table(1, 0..=0).expect("bank");
    let od = shape.table(1, 0..=0).expect("sender");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let [tail, left, right, challenge] = [0, 1, 2, 3].map(f);
    let table = DeviceTable::from_host(&ctx, td, &[tail, left, right, challenge])?;
    for (bits, live, expected) in [
        (0, 0, tail),
        (0, 1, left),
        (1, 1, left + challenge * (left + tail)),
        (1, 2, left + challenge * (left + right)),
    ] {
        let state = init_fold_state(live, 0);
        let data = DeviceTable::from_host(&ctx, sd, &state)?;
        let bank = DeviceTable::from_host(&ctx, bd, &[f(7)])?;
        let out = DeviceTable::from_host(&ctx, od, &[f(8)])?;
        let fault = DeviceTable::from_host(&ctx, fd, &[0u32])?;
        let fold = CompactMaterializeFold2Args {
            source: call_source(records.device(), live, bits),
            pub_tables: table.device(),
            meta: metadata.device(),
            fold_state: data.device_mut(),
            dst_bank: bank.device_mut(),
            c0: if bits == 0 {
                null()
            } else {
                table.device().wrapping_byte_add(3 * size_of::<F128>())
            },
            c1: null(),
            src_pushed_bank: null(),
            fault: fault.device_mut().cast(),
            dst_witness_stride: 1,
            dst_pushed_base: 0,
            dst_pushed_stride: 0,
            src_pushed_stride: 0,
            fold_steps: bits,
            cols_at: 0,
            num_cols: 1,
            witness_cols_at: fields_at,
            num_witness_cols: 1,
            pushed_cols_at: 0,
            num_pushed_cols: 0,
            split_eq_at: 0,
            split_eq_count: 0,
            has_tile: 0,
            word_lut_offset: COMPACT_NONE,
            src_pushed_steps: 0,
        };
        let sender = CompactSenderEndpointArgs {
            pub_tables: table.device(),
            meta: metadata.device(),
            fold_state: data.device(),
            final_bank: bank.device(),
            out: out.device_mut(),
            fault: fold.fault,
            bank_witness_stride: 1,
            bank_pushed_base: 0,
            bank_pushed_stride: 0,
            lane_bits: fold.source.lane_bits,
            live,
            cols_at: 0,
            num_cols: 1,
            fields_at,
            num_fields: 1,
        };
        let leases = [
            &metadata.lease,
            &records.lease,
            &table.lease,
            &data.lease,
            &bank.lease,
            &out.lease,
            &fault.lease,
        ];
        ctx.launch_leases("short record sender", leases.into_iter(), |stream| {
            // SAFETY: both launches share a stream and all tables stay leased through readback.
            unsafe {
                let status = launch_compact_port_materialize_fold2(&fold, stream);
                if status != 0 {
                    return status;
                }
                launch_compact_port_sender_endpoint(&sender, stream)
            }
        })?;
        assert_eq!(fault.to_host()?, [0]);
        assert_eq!(out.to_host()?, [expected], "bits={bits} live={live}");
    }
    Ok(())
}

// keep: (e) an out-of-range header cycle latches the device fault across all round tiles and zeros the faulted block.
pub(in crate::device::schedule::hosted_records) fn compact_round_tiles_latch_header_fault(
) -> Result<(), GpuError> {
    for first in [0, 123, 256] {
        check_round_header(first)?;
    }
    Ok(())
}

fn check_round_header(first: u32) -> Result<(), GpuError> {
    const BANK_START: usize = 1 + 32 * 2;
    const KEYS: [(u8, u8); 6] = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)];
    const COLS: usize = KEYS.len();
    const M: usize = 5;
    const ROWS: usize = 1 << M;
    const LIVE: usize = ROWS - 1;
    let mut meta = const_one_column().to_words().repeat(first as usize);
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
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, first).to_words());
    let op2 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, first + 1).to_words());
    meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, first + 2).to_words());
    let op3 = meta.len() as u32;
    meta.extend(CompactOp::encode(CompactOpcode::LoadCol, 8, 0, 0, first + 3).to_words());
    for i in [first + 4, first + 5, first] {
        meta.extend(CompactOp::encode(CompactOpcode::MulCol, 8, 8, 0, i).to_words());
    }
    let members_at = meta.len();
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(members_at + 5 * 4, 0..=0).expect("programs");
    let hd = shape.table(ROWS * 4, 0..=0).expect("headers");
    let sd = shape
        .table(BANK_START + 48 + 24, 0..=0)
        .expect("state and banks");
    let capacity = compact_partials_fields(5, 3);
    let pd = shape.table(capacity, 0..=0).expect("rows");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let bank_a = CompactBankLayout::bank_a(M, ROWS, COLS, 0).expect("A");
    let bank_b = CompactBankLayout::bank_b(M, ROWS, COLS, 0).expect("B");
    let mut state: Vec<_> = (0..BANK_START as u64).map(f).collect();
    state[0] = f(71);
    state.resize(BANK_START + bank_a.fields + bank_b.fields, f(999));
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    for widths in [
        &[1, 2, 3, 4][..],
        &[1, 2, 3, 5],
        &[1, 2, 3, 6],
        &[1, 2, 3, 4, 2],
    ] {
        meta.truncate(members_at);
        for &width in widths {
            let (ops_at, num_ops): (u32, u32) = match width {
                1 => (op0, 1),
                2 => (op1, 1),
                3 => (op2, 2),
                4 => (op3, 3),
                _ => (op3, 4),
            };
            let prog = CompactMemberProg {
                ops_at,
                num_ops,
                result_slot: 8,
                width,
            };
            meta.extend(prog.to_words());
        }
        let len = compact_partials_fields(widths.len(), 3);
        // Beyond the remap the single-warp tile must also visit pair 1.
        let mut cases = vec![None, Some((29usize, 2usize))];
        if first == 256 {
            cases.push(Some((1, 1)));
        }
        // keep: (e) even an otherwise valid AddCol cannot replace a tagged product tail.
        let tails = (first == 0 && widths.last() == Some(&6))
            .then_some([CompactOpcode::MulCol, CompactOpcode::AddCol])
            .into_iter()
            .flatten()
            .map(|op| (None, Some(op)));
        for (fault, tail) in cases.into_iter().map(|f| (f, None)).chain(tails) {
            let mut program = meta.clone();
            if let Some(op) = tail {
                program[op3 as usize] |= 0x14 << 24;
                program[op3 as usize + 6] = CompactOp::encode(op, 8, 8, 0, first).to_words()[0];
            }
            let metadata = DeviceTable::from_host(&ctx, md, &program)?;
            let mut headers = vec![0u32; 4 * ROWS];
            for g in 0..ROWS {
                let cycle = g as u32;
                headers[4 * g] = (2 << 26) | cycle;
                headers[4 * g + 1] = (cycle * 7 + 1) & 31;
                headers[4 * g + 2] = (cycle * 11 + 3) & 31;
            }
            if let Some((row, _)) = fault {
                headers[4 * row] |= 32;
            }
            let records = DeviceTable::from_host(&ctx, hd, &headers)?;
            let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
            let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
            let args = CompactFamilyRoundArgs {
                source: call_source(records.device(), LIVE as u32, M as u32),
                pub_tables: null(),
                meta: metadata.device(),
                fold_state: data.device(),
                active_bank: data
                    .device()
                    .cast::<F128>()
                    .wrapping_add(BANK_START + bank_a.fields)
                    .cast(),
                record_c0: data.device(),
                partials: out.device_mut(),
                fault: latch.device_mut().cast(),
                pairs: ROWS as u64,
                bank_witness_stride: bank_b.witness_stride as u64,
                bank_pushed_base: 0,
                bank_pushed_stride: 0,
                round: 0,
                cols_at: 0,
                num_cols: first + COLS as u32,
                members_at: members_at as u32,
                num_members: widths.len() as u32,
                max_width: *widths.iter().max().expect("members"),
                blocks: 3,
                word_lut_offset: COMPACT_NONE,
                max_slots: 0,
                max_active_cols: first + COLS as u32,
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
            let reject = fault.is_some() || matches!(tail, Some(CompactOpcode::AddCol));
            assert_eq!(latch.to_host()?, [u32::from(reject)]);
            if let Some((row, block)) = fault {
                let gpu = out.to_host()?;
                let blocks = gpu.as_chunks::<COMPACT_PORT_STRIDE>().0;
                for mi in 0..widths.len() {
                    assert!(
                        blocks[3 * mi + block].iter().all(Zero::is_zero),
                        "header {row}, block {block}, member {mi}, first {first}, widths {widths:?}"
                    );
                }
            }
        }
    }
    Ok(())
}

// keep: (c) a zero target followed by a constant round must carry the unscaled constant forward.
pub(in crate::device::schedule::hosted_records) fn zero_claim_port_replies() -> Result<(), GpuError>
{
    let mut shape = Shape::new(16, 1, Vec::new());
    let samples_id = shape.table(COMPACT_PORT_STRIDE, 0..=0).expect("samples");
    let poly_id = shape.table(COMPACT_PORT_STRIDE, 0..=0).expect("polynomial");
    let out_id = shape.table(3, 0..=0).expect("wire");
    let constants_id = shape.table(2, 0..=0).expect("constants");
    let ctx = Device::new(0, &shape)?.begin()?;
    let [a, b, c, d, r, scale] = [1, 2, 3, 4, 5, 6].map(f);
    let constants = DeviceTable::from_host(&ctx, constants_id, &[scale, r])?;
    let poly = DeviceTable::from_host(&ctx, poly_id, &[F128::zero(); COMPACT_PORT_STRIDE])?;
    let out = DeviceTable::from_host(&ctx, out_id, &[F128::zero(); 3])?;
    let x = F128::from_raw(2);
    let quadratic = d + b + r * a;
    let mut prev_width = 0;
    for (width, first, third, wire) in [
        (1, a, F128::zero(), [a, F128::zero(), F128::zero()]),
        (2, b, F128::zero(), [b, F128::zero(), a]),
        (3, c, c + x * (d + x * quadratic), [c, quadratic, d]),
    ] {
        let mut samples = [f(8); COMPACT_PORT_STRIDE];
        samples[0] = first;
        samples[1] = third;
        let partials = DeviceTable::from_host(&ctx, samples_id, &samples)?;
        let args = PortReplyArgs {
            partials: partials.device(),
            coefficient: constants.device(),
            out: out.device_mut(),
            claim_poly: poly.device_mut(),
            prev_challenge: if prev_width == 0 {
                null()
            } else {
                constants.device().wrapping_byte_add(size_of::<F128>())
            },
            blocks: 1,
            width,
            degree: 2,
            prev_width,
        };
        let leases = [&partials.lease, &constants.lease, &out.lease, &poly.lease];
        ctx.launch_leases("zero claim reply", leases.into_iter(), |stream| {
            // SAFETY: all inputs, the polynomial and the three output fields remain leased.
            unsafe { launch_port_reply(&[args], stream) }
        })?;
        assert_eq!(out.to_host()?, wire.map(|coefficient| coefficient * scale));
        prev_width = width;
    }
    Ok(())
}
