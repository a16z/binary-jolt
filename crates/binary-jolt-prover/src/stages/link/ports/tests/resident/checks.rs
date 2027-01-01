use super::*;

// keep: (d) shared and ungrouped port relations must agree through the common transcript and the ordered tensor claims
#[test]
fn mixed_port_rounds() {
    for (suite, digest) in [
        (
            HashSuite::Sha3_256,
            "66cbc765709d80f6950f2c398c67237e86bf2ba942c78d9c8003662ef752d86e",
        ),
        (
            HashSuite::Keccak256,
            "41044801a6e8579b1a9b24fa0c0016cd94200da6f4911fae8642b56c7f9d2cf8",
        ),
    ] {
        let mut fixtures = vec![sponge(8)];
        fixtures.extend((0..10).map(|i| class(i, 8, 3)));
        fixtures.extend([
            crossing(Family::StraddleLoad, 26),
            crossing(Family::StraddleStore, 11),
        ]);
        let batch = cases(fixtures, true, suite);
        assert_eq!(check_batch(&batch, suite), digest);
    }
}

// keep: (d) occupancy and protection control the presence of record rounds, virtual read targets and each separate parameter draw
#[test]
fn optional_port_families() {
    for (fixtures, protected, digest) in [
        (
            vec![sponge(6)],
            true,
            "80d9275acbf8df91f82e46a508dc9d6914f2c2ee3e62113818851950221617a3",
        ),
        (
            vec![sponge(7), class(0, 7, 3), class(1, 7, 3)],
            false,
            "596ca3aaecbd9925c3e787ea8d0f76c51c0320526c70d4a7d138c3fde901b8bf",
        ),
        (
            vec![crossing(Family::StraddleLoad, 1)],
            false,
            "9ea6e4522d6cfa6fc6665642b4ff0f641b033d89d4dad8bfe3dd1969f9bc8028",
        ),
        (
            vec![crossing(Family::StraddleStore, 1)],
            true,
            "ade133082327929f0bf4f24b624816e56672547bc9ad42135e43245de888f44b",
        ),
        (
            crossings(),
            false,
            "581e2c1168731b5f9a6d338458cc44e86bf91b467c73f1fae096cd01dce6b8d7",
        ),
    ] {
        let batch = cases(fixtures, protected, HashSuite::Sha3_256);
        assert_eq!(check_batch(&batch, HashSuite::Sha3_256), digest);
    }
}

// keep: (c) the ten X classes select precisely their live prefixes and retain distinct weight and byte-address links
#[test]
fn class_counts_and_link_targets() {
    let fixtures = (0..10)
        .map(|index| class(index, 8, 1 + u32::from(index % 3)))
        .collect();
    let cases = cases(fixtures, true, HashSuite::Keccak256);
    assert_eq!(cases.len(), 10);
    for (index, case) in cases.iter().enumerate() {
        let family = &case.fixture.family;
        let Selector::Tiles(tiles) = &family.selector else {
            panic!("missing class")
        };
        let live = 1 + index % 3;
        assert_eq!(tiles.class() as usize, index);
        assert_eq!(tiles.live(), live as u64);
        let point = &case.draws.tau;
        let expected: F128 = (0..live).map(|g| at(point, g)).sum();
        assert_eq!(tiles.mass(tiles.class(), point).unwrap(), expected);
        assert_eq!(
            tiles.mass((index as u8 + 1) % 10, point).unwrap(),
            F128::zero()
        );
        for g in 0..4 {
            assert_eq!(tiles.selects(tiles.class(), g), g < live);
        }
        assert_eq!(
            sums(&case.bank(&case.fixture.records).provers),
            case.targets
        );
    }
}

// keep: (c) a maximal affine addend aliases Generate and Propagate after their different public constants are removed
#[test]
fn shared_carry_field() {
    use binary_jolt_verifier::stages::reduce::ports::CarryKind;

    let mut fixture = class(0, 8, 3);
    // Chunk 6 can generate a carry into chunk 7, whose addend is 7.
    fixture.family.ram = ram_at(8, 0x7e40_0000);
    let suite = HashSuite::Sha3_256;
    let batch = cases(vec![fixture], true, suite);
    let case = &batch[0];
    let family = &case.fixture.family;
    let ends = prove(&batch, false);
    let mut hash = Sha3_256::new();
    let end = replay(case, &ends, &mut hash);
    let carry = |kind| Functional::Carry {
        port: 0,
        chunk: 7,
        kind,
        addend: 7,
    };
    let keys = [
        (CarryKind::Generate, F128::zero()),
        (CarryKind::Propagate, F128::one()),
    ];
    let (_, &linear) = end
        .fields
        .iter()
        .zip(&end.values)
        .find(|(field, _)| {
            keys.iter()
                .all(|&(kind, c)| field.functionals.contains(&(carry(kind), c)))
        })
        .unwrap();
    assert_ne!(linear, F128::zero());
    assert_ne!(linear, F128::one());
    let reads = case.draws.reads(family);
    for (kind, constant) in keys {
        let read = reads.read(family, carry(kind)).unwrap().unwrap();
        let mut expected = F128::zero();
        for g in 0..4 {
            let base = case.fixture.records.get(g).map_or(0, |row| row.bases[0]);
            let digit = base >> 22;
            let selected = match kind {
                CarryKind::Generate => digit + 7 >= 8,
                CarryKind::Propagate => digit + 7 == 7,
            };
            let bit = F128::from_raw(u128::from(selected));
            assert_eq!(
                read.evaluate(&family.bases[0].encode(base).unwrap())
                    .unwrap(),
                bit
            );
            expected += at(&end.record, g) * bit;
        }
        assert_eq!(expected, linear + constant);
    }
    tensors(&batch, vec![end], &mut hash, suite);
}
