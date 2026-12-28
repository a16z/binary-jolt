{
    use crate::device::schedule::hosted_records::ports::compact::COMPACT_FLAG_SKIP_SAMPLE_ONE;

    // Unified compact PortProjectionPlan for multi-record MULMOD (m = 1, live = 2) and singleton
    // INVMOD (m = 0, live = 1) over Z2 ResidentBigintPortView + Prefix packet.
    let mut port_shape = Shape::new(log_t, 12, Vec::new());
    let id_pm_h = port_shape.table::<u32>(8, 0..=10).expect("h");
    let id_pm_o = port_shape.table::<u64>(24, 0..=10).expect("o");
    let id_pm_d = port_shape.table::<u64>(8, 0..=10).expect("d");
    let id_pm_f = port_shape.table::<u32>(2, 0..=10).expect("f");
    let lane_bits = mul_geom.family.lane_bits();
    let total_port_vars = lane_bits + mul_geom.family.records;

    // 5-bit port RAM address domain matches `mul_geom.family.bases[0].bits()`.
    let port_addr_bits = mul_geom.family.bases[0].bits();
    let port_id = identity(log_t, port_addr_bits as u32);
    let port_mul_headers = [
        5u32, 0, 8, 0, // record 0: base0 == base2 == 0 (within 5-bit RAM domain, words=4)
        19u32, 4, 12, 16, // record 1: disjoint bases within 5-bit RAM domain
    ];
    let mul_points = PortPoints {
        a_ram: a_ram[..port_addr_bits].to_vec(),
        r_4: r_4.to_vec(),
        r_5: r_5.to_vec(),
        r_bit: r_bit.to_vec(),
        r_3: Some(r_3.to_vec()),
        straddle: None,
    };
    let mul_mirror: Vec<Vec<MirrorCoefficients>> = mul_geom
        .family
        .bases
        .iter()
        .map(|layout| {
            let n = MirrorCoefficients::draws(layout);
            MirrorCoefficients::split(layout, &vec![F128::one(); n]).expect("mc")
        })
        .collect();
    let mul_reads0 = PortReads::compile(
        &mul_geom.family,
        &mul_points,
        &vec![F128::zero(); lane_bits],
        Some(&mul_mirror),
    )
    .expect("mul reads0");
    let mul_draws = FamilyDraws {
        tau: vec![f(211); mul_geom.family.records],
        eta: vec![f(223); mul_geom.family.lowering.ports()],
        mu: Some(mu),
        mu_prime: Some(mu_prime),
        mirror: mul_mirror.clone(),
        group: Vec::new(),
    };
    let mul_port_fields = RamPortFields {
        virtual_readers: 1,
        read_writers: 1,
        value_writers: 1,
    };
    let mul_port_members = family_members(
        &mul_geom.family,
        &mul_reads0,
        &mul_draws,
        vfold,
        mul_port_fields,
    )
    .expect("mul port members");
    let mul_group_degrees: Vec<Vec<usize>> = mul_port_members
        .iter()
        .map(|m| m.check().degrees())
        .collect();
    let mul_port_rels: Vec<RecordRelation> = mul_port_members
        .iter()
        .map(|m| m.check().relation())
        .collect();
    let id = mul_geom.id;
    let port_group = Group {
        relations: mul_port_rels.iter().copied().map(Some).collect(),
        ..Group::sending(Family::Port { id }, mul_group_degrees.clone(), pf.schedule().fields[0])
    };
    let port_plan = PortProjectionPlan::declare(&mut port_shape, mul_geom, &port_group, 0, 0)
        .expect("port plan");
    let port_ctx = test_context(&port_shape);
    let port_fault = DeviceTable::from_host(&port_ctx, id_pm_f, &[0u32, 0]).expect("pf");
    let port_view = ResidentBigintPortView::from_history(
        port_id,
        invocation,
        mul_class,
        FamilyHistory::Bigint {
            headers: DeviceTable::from_host(&port_ctx, id_pm_h, &port_mul_headers).expect("h"),
            old: DeviceTable::from_host(&port_ctx, id_pm_o, &mul_old).expect("o"),
            deltas: DeviceTable::from_host(&port_ctx, id_pm_d, &mul_deltas).expect("d"),
        },
        port_fault,
    )
    .expect("pv");
    port_plan
        .bind_source(PortSourceBinding::Bigint {
            view: Box::new(port_view),
            expected_identity: port_id,
            expected_invocation: invocation,
            prefix: None,
        })
        .expect("bind bigint source");
    assert!(port_plan.check_bound_proof(port_id.proof).is_ok());
    assert!(port_plan.check_bound_proof(foreign_proof).is_err());

    let mul_writer = mul_class.ports().expect("mul ports").writer();
    let mul_records: Vec<PortRecord> = (0..2usize)
        .map(|g| PortRecord {
            flavour: Some(0),
            cycle: (port_mul_headers[g * 4] & 0x03ff_ffff) as usize,
            bases: (0..3usize)
                .map(|p| port_mul_headers[g * 4 + 1 + p] as usize)
                .collect(),
            words: vec![(
                WordSource::Increment(mul_writer),
                Lanes::from(&mul_deltas[g * 4..(g + 1) * 4]),
            )],
        })
        .collect();
    let mul_pushed_fn = |port: usize, view: PortView, row: usize| {
        let pt: Vec<F128> = (0..total_port_vars)
            .map(|b| f(((row >> b) & 1) as u128))
            .collect();
        mul_weights.evaluate(port, view, &pt).expect("mul pushed")
    };
    let mul_witness = PortWitness {
        family: &mul_geom.family,
        points: &mul_points,
        records: &mul_records,
        mirror: Some(&mul_mirror),
        pushed: &mul_pushed_fn,
    };
    let mul_member_refs: Vec<_> = mul_port_members.iter().collect();
    let mul_sym_tables = mul_witness
        .family_symbolic(&mul_member_refs, mul_records.len())
        .expect("mul symbolic");
    let build_mul_carriers = |relations: &[RecordRelation],
                              family_for_send: &PortFamily,
                              opened_map: &BTreeMap<Functional, usize>|
     -> Vec<Box<dyn HostedProver>> {
        relations
            .iter()
            .copied()
            .enumerate()
            .map(|(i, relation)| {
                Box::new(SymbolicPortCarrier {
                    relation,
                    family: Arc::clone(&mul_sym_tables.family),
                    member: i,
                    input: F128::zero(),
                    send: (i == 0).then(|| SyntheticPortSend {
                        family: family_for_send.clone(),
                        points: mul_points.clone(),
                        mirror: mul_mirror.clone(),
                        opened: opened_map.clone(),
                        tables: mul_sym_tables.tables.clone(),
                    }),
                }) as Box<dyn HostedProver>
            })
            .collect()
    };

    // Valid order passes; swapped relation order, wrong family identity, and out-of-bounds
    // `send.opened` are rejected by `CompactPortFamilyImage::lower`.
    let mul_sym_carriers =
        build_mul_carriers(&mul_port_rels, &mul_geom.family, &mul_sym_tables.opened);
    let mul_img = CompactPortFamilyImage::lower(
        &mul_sym_carriers,
        &port_group,
        &mul_geom.family,
        mul_records.len(),
    )
    .expect("mul compact image");
    assert_eq!(mul_img.num_fields as usize, port_group.fields);
    // All-zero carriers require direct evaluation at x = 1 in every lane and record round.
    assert_eq!(mul_img.round_members.len(), total_port_vars);
    for round in &mul_img.round_members {
        assert_eq!(round.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE, 0);
    }

    let mut swapped_rels = mul_port_rels.clone();
    swapped_rels.swap(0, 1);
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&swapped_rels, &mul_geom.family, &mul_sym_tables.opened),
        &port_group,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&mul_port_rels, &inv_geom.family, &mul_sym_tables.opened),
        &port_group,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());
    let bad_opened: BTreeMap<Functional, usize> = mul_sym_tables
        .opened
        .keys()
        .map(|&k| (k, mul_sym_tables.tables.len() + 5))
        .collect();
    assert!(CompactPortFamilyImage::lower(
        &build_mul_carriers(&mul_port_rels, &mul_geom.family, &bad_opened),
        &port_group,
        &mul_geom.family,
        mul_records.len(),
    )
    .is_err());

    // Singleton port family (`inv_geom`, `records == 0`, `live == 1`, `prefix_slot == 1`).
    {
        let inv_lane_bits = inv_geom.family.lane_bits();
        assert_eq!(inv_geom.family.records, 0);
        let inv_port_addr_bits = inv_geom.family.bases[0].bits();
        let inv_port_id = identity(log_t, inv_port_addr_bits as u32);
        let inv_points = PortPoints {
            a_ram: a_ram[..inv_port_addr_bits].to_vec(),
            r_4: r_4.to_vec(),
            r_5: r_5.to_vec(),
            r_bit: r_bit.to_vec(),
            r_3: Some(r_3.to_vec()),
            straddle: None,
        };
        let inv_mirror: Vec<Vec<MirrorCoefficients>> = inv_geom
            .family
            .bases
            .iter()
            .map(|layout| {
                let n = MirrorCoefficients::draws(layout);
                MirrorCoefficients::split(layout, &vec![F128::one(); n]).expect("inv mc")
            })
            .collect();
        let inv_reads0 = PortReads::compile(
            &inv_geom.family,
            &inv_points,
            &vec![F128::zero(); inv_lane_bits],
            Some(&inv_mirror),
        )
        .expect("inv reads0");
        let inv_draws = FamilyDraws {
            tau: Vec::new(),
            eta: vec![f(227); inv_geom.family.lowering.ports()],
            mu: Some(mu),
            mu_prime: Some(mu_prime),
            mirror: inv_mirror.clone(),
            group: Vec::new(),
        };
        let inv_members = family_members(
            &inv_geom.family,
            &inv_reads0,
            &inv_draws,
            vfold,
            mul_port_fields,
        )
        .expect("inv members");
        let inv_degrees: Vec<Vec<usize>> =
            inv_members.iter().map(|m| m.check().degrees()).collect();
        let inv_rels: Vec<RecordRelation> =
            inv_members.iter().map(|m| m.check().relation()).collect();
        let id = inv_geom.id;
        let inv_group = Group {
            relations: inv_rels.iter().copied().map(Some).collect(),
            ..Group::sending(Family::Port { id }, inv_degrees.clone(), pf.schedule().fields[1])
        };
        let mut inv_shape = Shape::new(log_t, 12, Vec::new());
        let id_ih = inv_shape.table::<u32>(4, 0..=10).expect("ih");
        let id_io = inv_shape.table::<u64>(8, 0..=10).expect("io");
        let id_id = inv_shape.table::<u64>(4, 0..=10).expect("id");
        let id_if = inv_shape.table::<u32>(2, 0..=10).expect("if");
        let inv_port_plan = PortProjectionPlan::declare(&mut inv_shape, inv_geom, &inv_group, 0, 1)
            .expect("inv port plan");
        let inv_ctx = test_context(&inv_shape);
        let inv_port_headers = [7u32 | (1u32 << 26), 0, 8, 0];
        let inv_port_fault = DeviceTable::from_host(&inv_ctx, id_if, &[0u32, 0]).expect("ipf");
        let inv_port_view = ResidentBigintPortView::from_history(
            inv_port_id,
            invocation,
            inv_class,
            FamilyHistory::Bigint {
                headers: DeviceTable::from_host(&inv_ctx, id_ih, &inv_port_headers).expect("ih"),
                old: DeviceTable::from_host(&inv_ctx, id_io, &inv_old).expect("io"),
                deltas: DeviceTable::from_host(&inv_ctx, id_id, &inv_deltas).expect("id"),
            },
            inv_port_fault,
        )
        .expect("ipv");
        inv_port_plan
            .bind_source(PortSourceBinding::Bigint {
                view: Box::new(inv_port_view),
                expected_identity: inv_port_id,
                expected_invocation: invocation,
                prefix: None,
            })
            .expect("bind inv source");

        let inv_writer = inv_class.ports().expect("inv ports").writer();
        let inv_records = vec![PortRecord {
            flavour: Some(0),
            cycle: (inv_port_headers[0] & 0x03ff_ffff) as usize,
            bases: vec![inv_port_headers[1] as usize, inv_port_headers[2] as usize],
            words: vec![(
                WordSource::Increment(inv_writer),
                Lanes::from(inv_deltas.as_slice()),
            )],
        }];
        let inv_weights = port_prefix.weights(inv_view.family_id()).expect("inv w");
        let inv_pushed_fn = |port: usize, view: PortView, row: usize| {
            let pt: Vec<F128> = (0..inv_lane_bits)
                .map(|b| f(((row >> b) & 1) as u128))
                .collect();
            inv_weights.evaluate(port, view, &pt).expect("inv pushed")
        };
        let inv_witness = PortWitness {
            family: &inv_geom.family,
            points: &inv_points,
            records: &inv_records,
            mirror: Some(&inv_mirror),
            pushed: &inv_pushed_fn,
        };
        let inv_member_refs: Vec<_> = inv_members.iter().collect();
        let inv_sym_tables = inv_witness
            .family_symbolic(&inv_member_refs, inv_records.len())
            .expect("inv symbolic");
        let inv_sym_carriers: Vec<Box<dyn HostedProver>> = inv_rels
            .iter()
            .copied()
            .enumerate()
            .map(|(i, relation)| {
                Box::new(SymbolicPortCarrier {
                    relation,
                    family: Arc::clone(&inv_sym_tables.family),
                    member: i,
                    input: F128::zero(),
                    send: (i == 0).then(|| SyntheticPortSend {
                        family: inv_geom.family.clone(),
                        points: inv_points.clone(),
                        mirror: inv_mirror.clone(),
                        opened: inv_sym_tables.opened.clone(),
                        tables: inv_sym_tables.tables.clone(),
                    }),
                }) as Box<dyn HostedProver>
            })
            .collect();
        let inv_img = CompactPortFamilyImage::lower(
            &inv_sym_carriers,
            &inv_group,
            &inv_geom.family,
            inv_records.len(),
        )
        .expect("inv compact image");
        assert_eq!(inv_img.num_fields as usize, inv_group.fields);
        assert_eq!(inv_img.round_members.len(), inv_lane_bits);
        for round in &inv_img.round_members {
            assert_eq!(round.max_active_cols & COMPACT_FLAG_SKIP_SAMPLE_ONE, 0);
        }
    }
}
