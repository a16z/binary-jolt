use binary_jolt_verifier::bitz::plan::{plan, BitzVersion, IntegerClass, IntegerShape};
use sha3::{Digest, Sha3_256};

// keep: (d) pin the Epoch 5 BitZ plans for the retired MUL and MULHU fixture shapes
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the retired fixtures all have an admitted plan"
)]
fn online_schedule_matches_the_retired_pinned_schedule() {
    let hashes = [
        (20, 62_965, 60_000),
        (24, 965_171, 920_000),
        (26, 3_860_709, 3_680_000),
    ]
    .map(|(log_T, mul, mulhu)| {
        let counts = IntegerClass::ALL.map(|class| match class {
            IntegerClass::Mul => mul,
            IntegerClass::Mulhu => mulhu,
            _ => 0,
        });
        let shape = IntegerShape { counts, log_T };
        let plan = plan(&shape, &BitzVersion::DEFAULT).unwrap().unwrap();
        hex::encode(Sha3_256::digest(serde_json::to_vec(&plan).unwrap()))
    });
    assert_eq!(
        hashes,
        [
            "3e24807ee7c363a393fd6615e176288d154fc0a59e1e3c32605d901fa57fd1f2",
            "d32770805d3a6dff01c9558f25c854f49f330f3a7c03cf450082663a52edd54f",
            "5104447f32e6483753086e0d8fa71467892c693d53a4803c0a74b5a4bb74396e",
        ],
    );
}
