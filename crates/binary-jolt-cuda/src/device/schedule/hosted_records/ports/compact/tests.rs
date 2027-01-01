use std::ffi::c_void;
use std::ptr::{null, null_mut};

use jolt_field::{One, Zero, F128};

use super::super::launch::{launch_port_reply, PortReplyArgs};
use super::{
    compact_partials_fields, launch_compact_port_family_round,
    launch_compact_port_materialize_fold2, launch_compact_port_sender_endpoint, prepare_groups,
    CompactBankLayout, CompactColDesc, CompactEndpointField, CompactFactorClass,
    CompactFamilyRoundArgs, CompactMaterializeFold2Args, CompactMemberProg, CompactOp,
    CompactOpcode, CompactSenderEndpointArgs, PortHeaderKind, PortSourceDesc, RoundGroup,
    COMPACT_MAX_FUSED_MEMBERS, COMPACT_MAX_LANE_BITS, COMPACT_MAX_RECORD_BITS, COMPACT_NONE,
    COMPACT_PORT_STRIDE, COMPACT_STATE_EQ_LANE_OFFSET, COMPACT_STATE_SPLIT_EQ_OFFSET,
    COMPACT_STATE_TILE_B_OFFSET, COMPACT_STATE_TILE_META_OFFSET, PLAN_FIELDS,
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

const STATE_FIELDS: usize = COMPACT_STATE_SPLIT_EQ_OFFSET as usize;

fn init_fold_state(live: u32) -> [F128; STATE_FIELDS] {
    let mut state = [F128::zero(); STATE_FIELDS];
    state[COMPACT_STATE_EQ_LANE_OFFSET as usize] = F128::one();
    state[COMPACT_STATE_TILE_B_OFFSET as usize] = if live > 0 { F128::one() } else { F128::zero() };
    state[COMPACT_STATE_TILE_META_OFFSET as usize] = F128::from_raw(u128::from(live));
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
    check_senders::<33>(
        const_one_column(),
        &[(0, 1, 0, F128::one()), (0, 1, 1, F128::zero())],
    )
}

fn call_header(flavour: u32, cycle: u32) -> u32 {
    (flavour << 26) | cycle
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
    let column = CompactColDesc {
        kind: CompactFactorClass::DictPtr as u32,
        data_offset: 0,
        bank_col: 0,
        aux1: 3,
        ..const_one_column()
    };
    let [tail, left, right, challenge] = [0, 1, 2, 3].map(f);
    check_senders::<1>(
        column,
        &[
            (0, 0, 0, tail),
            (0, 1, 0, left),
            (1, 1, 0, left + challenge * (left + tail)),
            (1, 2, 0, left + challenge * (left + right)),
        ],
    )
}

fn check_senders<const N: usize>(
    column: CompactColDesc,
    cases: &[(u32, u32, u32, F128)],
) -> Result<(), GpuError> {
    let materialize = column.kind == CompactFactorClass::DictPtr as u32;
    let mut meta = column.to_words().to_vec();
    let fields_at = meta.len() as u32;
    let field = CompactEndpointField {
        col_idx: 0,
        const_offset: COMPACT_NONE,
    }
    .to_words();
    meta.extend(field.repeat(N));
    let last = meta.len() - field.len();
    let headers = [call_header(2, 1), 0, 0, 0, call_header(2, 2), 0, 0, 0];
    let mut shape = Shape::new(16, 1, Vec::new());
    let md = shape.table(meta.len(), 0..=0).expect("metadata");
    let hd = shape.table(headers.len(), 0..=0).expect("records");
    let sd = shape.table(STATE_FIELDS, 0..=0).expect("state");
    let td = shape.table(4, 0..=0).expect("dictionary");
    let bd = shape.table(1, 0..=0).expect("bank");
    let od = shape.table(N, 0..=0).expect("sender");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let records = DeviceTable::from_host(&ctx, hd, &headers)?;
    let table = DeviceTable::from_host(&ctx, td, &[0, 1, 2, 3].map(f))?;
    for &(bits, live, last_col, expected) in cases {
        meta[last] = last_col;
        let metadata = DeviceTable::from_host(&ctx, md, &meta)?;
        let data = DeviceTable::from_host(&ctx, sd, &init_fold_state(live))?;
        let bank = DeviceTable::from_host(&ctx, bd, &[f(7)])?;
        let out = DeviceTable::from_host(&ctx, od, &[f(8); N])?;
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
            pub_tables: if materialize { table.device() } else { null() },
            meta: metadata.device(),
            fold_state: data.device(),
            final_bank: if materialize { bank.device() } else { null() },
            out: out.device_mut(),
            fault: fold.fault,
            bank_witness_stride: u64::from(materialize),
            bank_pushed_base: 0,
            bank_pushed_stride: 0,
            lane_bits: if materialize {
                fold.source.lane_bits
            } else {
                0
            },
            live,
            cols_at: 0,
            num_cols: 1,
            fields_at,
            num_fields: N as u32,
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
        ctx.launch_leases("compact sender", leases.into_iter(), |stream| {
            // SAFETY: both launches share a stream and all tables stay leased through readback.
            unsafe {
                if materialize {
                    let status = launch_compact_port_materialize_fold2(&fold, stream);
                    if status != 0 {
                        return status;
                    }
                }
                launch_compact_port_sender_endpoint(&sender, stream)
            }
        })?;
        assert_eq!(fault.to_host()?, [u32::from(last_col != 0)]);
        assert_eq!(
            out.to_host()?,
            [expected; N],
            "bits={bits} live={live} last={last_col}"
        );
    }
    Ok(())
}

// keep: (e) an invalid header latches the device fault across all round tiles and zeros the faulted block.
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
    const LARGE: usize = 14;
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
    let duplicate = meta.len();
    meta.extend_from_within(op3 as usize..);
    let members_at = meta.len();
    let mut shape = Shape::new(16, 1, Vec::new());
    const GROUPS: usize = 3 * (COMPACT_MAX_LANE_BITS + COMPACT_MAX_RECORD_BITS);
    let md = shape
        .table(members_at + (6 + COMPACT_MAX_FUSED_MEMBERS) * 4, 0..=0)
        .expect("programs");
    let hd = shape.table((1 << LARGE) * 4, 0..=0).expect("headers");
    let sd = shape
        .table(BANK_START + 48 + 24, 0..=0)
        .expect("state and banks");
    let capacity = compact_partials_fields(5, 3);
    let pd = shape.table(capacity, 0..=0).expect("rows");
    let plan = shape.table(GROUPS * PLAN_FIELDS, 0..=0).expect("plan");
    let fd = shape.table(1, 0..=0).expect("fault");
    let ctx = Device::new(0, &shape)?.begin()?;
    let bank_a = CompactBankLayout::bank_a(M, ROWS, COLS, 0).expect("A");
    let bank_b = CompactBankLayout::bank_b(M, ROWS, COLS, 0).expect("B");
    let mut state: Vec<_> = (0..BANK_START as u64).map(f).collect();
    state[0] = f(71);
    let bank_start = BANK_START + bank_a.fields;
    state.extend((BANK_START..bank_start + bank_b.fields).map(|i| f(i as u64)));
    let plan = ctx.reserve::<F128>(plan, GROUPS * PLAN_FIELDS)?;
    let data = DeviceTable::from_host(&ctx, sd, &state)?;
    for widths in [
        &[2][..],
        &[1, 2, 3, 4],
        &[1, 2, 3, 5],
        &[1, 2, 3, 6],
        &[1, 2, 3, 4, 2],
        &[1, 2, 3, 6, 19],
        &[1, 2, 17],
        &[1, 2, 21],
    ] {
        let resident = widths.len() == 3;
        if resident && first != 0 {
            continue;
        }
        let banked = widths.last() == Some(&19);
        meta.truncate(members_at);
        for &width in widths {
            let (ops_at, num_ops): (u32, u32) = match width {
                1 => (op0, 1),
                2 | 17 | 21 => (op1, 1),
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
        let small = widths.len() == 1;
        let mut cases = vec![None];
        if !small && !banked && !resident {
            cases.extend([
                Some((29usize, 2usize, 0, call_header(2, 61))),
                Some((29, 2, 0, call_header(4, 29))),
                Some((29, 2, 1, 61)), // 61 + 4 exceeds the six-bit address space.
            ]);
            if first == 256 {
                cases.push(Some((1, 1, 0, call_header(2, 33))));
            }
        }
        // keep: (e) even an otherwise valid AddCol cannot replace a tagged product tail.
        let tails = (first == 0 && widths.contains(&6))
            .then_some([
                (CompactOpcode::MulCol, false),
                (CompactOpcode::AddCol, false),
                (CompactOpcode::MulCol, true),
            ])
            .into_iter()
            .flatten()
            .map(|op| (None, Some(op)));
        for (fault, tail) in cases.into_iter().map(|f| (f, None)).chain(tails) {
            let mut program = meta.clone();
            if let Some((op, mismatch)) = tail {
                program[duplicate] |= 0x14 << 24;
                program[duplicate + 7] += u32::from(mismatch);
                program[members_at + 8..members_at + 12].copy_from_slice(
                    &CompactMemberProg {
                        ops_at: duplicate as u32,
                        num_ops: 4,
                        result_slot: 8,
                        width: 5,
                    }
                    .to_words(),
                );

                program[op3 as usize] |= 0x14 << 24;
                program[op3 as usize + 6] = CompactOp::encode(op, 8, 8, 0, first).to_words()[0];
            }
            let extra_at = program.len() as u32;
            if banked {
                let one = CompactMemberProg {
                    ops_at: op0,
                    num_ops: 1,
                    result_slot: 8,
                    width: 1,
                };
                program.extend(one.to_words().repeat(COMPACT_MAX_FUSED_MEMBERS));
                program.extend(CompactMemberProg { width: 0, ..one }.to_words());
            }
            let metadata = DeviceTable::from_host(&ctx, md, &program)?;
            let rows = if resident { 1 << LARGE } else { ROWS };
            let mut headers = vec![0u32; 4 * rows];
            for g in 0..rows {
                let cycle = (g % ROWS) as u32;
                headers[4 * g] = call_header(2, cycle);
                headers[4 * g + 1] = (cycle * 7 + 1) & 31;
                headers[4 * g + 2] = (cycle * 11 + 3) & 31;
            }
            if let Some((row, _, word, value)) = fault {
                headers[4 * row + word] = value;
            }
            let records = DeviceTable::from_host(&ctx, hd, &headers)?;
            let out = DeviceTable::from_host(&ctx, pd, &vec![f(1); len])?;
            let latch = DeviceTable::from_host(&ctx, fd, &[0u32])?;
            let (live, bits) = if resident {
                (rows - 3, LARGE)
            } else if small {
                (1, 0)
            } else {
                (LIVE, M)
            };
            let args = CompactFamilyRoundArgs {
                source: call_source(records.device(), live as u32, bits as u32),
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
                pairs: if banked {
                    2
                } else {
                    1 << (bits - usize::from(resident))
                },
                bank_witness_stride: bank_b.witness_stride as u64,
                bank_pushed_base: 0,
                bank_pushed_stride: 0,
                round: if banked { 4 } else { u32::from(resident) },
                cols_at: 0,
                num_cols: first + COLS as u32,
                members_at: members_at as u32,
                num_members: widths.len() as u32,
                max_width: *widths.iter().max().expect("members"),
                blocks: 3,
                word_lut_offset: COMPACT_NONE,
                max_slots: 0,
                max_active_cols: first + COLS as u32,
                plan: plan.device_mut(),
            };
            let group = RoundGroup {
                round: args.round,
                members_at: args.members_at,
                count: args.num_members,
                width: args.max_width,
                slots: args.max_slots,
                columns: args.max_active_cols,
            };
            let leases = [
                &plan.lease,
                &records.lease,
                &metadata.lease,
                &data.lease,
                &out.lease,
                &latch.lease,
            ];
            ctx.launch_leases("compact round", leases.into_iter(), |stream| {
                // SAFETY: all input and output pointers refer to leased device tables.
                unsafe {
                    let status = prepare_groups(&args, &[group], stream);
                    if status != 0 {
                        return status;
                    }
                    launch_compact_port_family_round(&args, stream)
                }
            })?;
            let reject =
                fault.is_some() || matches!(tail, Some((CompactOpcode::AddCol, _) | (_, true)));
            assert_eq!(latch.to_host()?, [u32::from(reject)]);
            // keep: (c) the width-two program samples the low lane of the cycle
            // dictionary, with digit zero on padding, even beyond the remap.
            if !reject {
                let partials = out.to_host()?;
                // keep: (c) both sample stripes include the final partially live record pair.
                if resident {
                    let at = |g: usize| state[1 + 2 * if g < live { g % ROWS } else { 0 }];
                    let lo = (0..rows).step_by(2).map(at).sum::<F128>();
                    let hi = (1..rows).step_by(2).map(at).sum::<F128>();
                    for k in 0..args.max_width as usize - 1 {
                        let x = F128::from_raw(if k == 0 { 0 } else { k as u128 + 1 });
                        let sum = partials.as_chunks::<COMPACT_PORT_STRIDE>().0[6..9]
                            .iter()
                            .map(|block| block[k])
                            .sum::<F128>();
                        assert_eq!(sum, lo + (lo + hi) * x);
                    }
                    continue;
                }
                let member = usize::from(!small);
                let sum = partials.as_chunks::<COMPACT_PORT_STRIDE>().0[3 * member..3 * member + 3]
                    .iter()
                    .map(|block| block[0])
                    .sum::<F128>();
                let expected = if banked {
                    state[bank_start] + state[bank_start + 2]
                } else {
                    (0..1usize << bits)
                        .map(|g| state[1 + 2 * if g < live { g } else { 0 }])
                        .sum::<F128>()
                };
                assert_eq!(sum, expected, "first {first}, widths {widths:?}");
            }
            // keep: (e) a malformed final member must poison even the first split round.
            if banked && !reject {
                let mut groups = [RoundGroup {
                    round: M as u32,
                    members_at: extra_at,
                    count: COMPACT_MAX_FUSED_MEMBERS as u32,
                    width: 1,
                    ..group
                }; GROUPS];
                groups[0] = group;
                for corrupt in [false, true] {
                    groups[GROUPS - 1].members_at = extra_at + 4 * u32::from(corrupt);
                    ctx.launch_leases("late group", leases.into_iter(), |stream| {
                        // SAFETY: plan covers every group and both member ranges are in metadata.
                        unsafe {
                            let status = prepare_groups(&args, &groups, stream);
                            if status != 0 {
                                return status;
                            }
                            launch_compact_port_family_round(&args, stream)
                        }
                    })?;
                    assert_eq!(latch.to_host()?, [u32::from(corrupt)]);
                }
                assert!(out.to_host()?.iter().all(Zero::is_zero));
            }
            if let Some((row, block, ..)) = fault {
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
        (1, a, F128::zero(), [a, F128::zero(), F128::zero()]),
        (3, c, c + x * (d + x * (d + a)), [c, d + a, d]),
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
