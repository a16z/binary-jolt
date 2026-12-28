#![expect(clippy::unwrap_used, reason = "bounded split and receipt fixtures")]

use super::{padding, Operation, Receipt, Split};
use crate::keccak_gkr::{
    field_bytes,
    resident::{
        tests::{native, split_fixture, sponge},
        CURSOR, STATE,
    },
    CudaDriver, Driver,
};
use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_transcript::{schedule::EndState, LaneKeccak};
use binary_jolt_verifier::{
    points::{equality_table, WordLift},
    stages::link::binary::descriptor::KeccakRecordShape,
};
use jolt_field::{One, Zero, F128};
use jolt_transcript::{ProverState, Transcript};
use std::slice;

fn duplex(cpu: &ProverState<LaneKeccak>) -> Vec<u8> {
    sponge(&EndState::capture(cpu).unwrap())
}

fn read(driver: &mut dyn Driver, ptr: u64, len: usize) -> Vec<u8> {
    let mut data = vec![0; len];
    if len != 0 {
        driver.download(ptr, &mut data).unwrap();
    }
    data
}

fn wire_case(counts: [Option<usize>; 2]) -> ([u8; 2], [usize; 2]) {
    (
        counts.map(|n| {
            n.map_or(0, |c| {
                1 + (c.saturating_sub(1).bit_width() as u8)
                    .max(KeccakRecordShape::MIN_RECORDS as u8)
            })
        }),
        counts.map(Option::unwrap_or_default),
    )
}

fn read_receipt(d: &mut dyn Driver, address: u64) -> Receipt {
    // SAFETY: Receipt consists solely of integers and has a checked C layout.
    let mut r: Receipt = unsafe { std::mem::zeroed() };
    // SAFETY: the exclusive byte view is used only for this synchronous download.
    let bytes = unsafe { slice::from_raw_parts_mut((&raw mut r).cast(), size_of::<Receipt>()) };
    d.download(address, bytes).unwrap();
    r
}

fn assert_unused_zero(r: &Receipt) {
    assert!(r.proof[r.fields as usize..].iter().all(|&x| x == [0, 0]));
    assert!(r.value[r.endpoints as usize..].iter().all(|&x| x == [0, 0]));
    for (p, row) in r.point.iter().enumerate() {
        let len = r.n as usize + if p == 2 { 11 } else { 12 };
        assert!(row[len..].iter().all(|&x| x == [0, 0]));
    }
    assert!(r.weight[r.weights as usize..]
        .iter()
        .all(|w| [w.provider, w.offset, w.endpoint, w.point] == [0; 4] && w.factor == [0, 0]));
    assert!(r.tensor[r.tensors as usize..]
        .iter()
        .all(|t| [t.provider, t.kind, t.point, t.bits] == [0; 4] && t.value == [0, 0]));
    assert!(r.coefficient[r.endpoints as usize..]
        .iter()
        .all(|&x| x == [0, 0]));
    assert!(r.scaled[r.weights as usize..].iter().all(|&x| x == [0, 0]));
}

// The records oracle checks the wire and registration. Also admit arbitrary
// 25-lane states here, independent of port encoding and RAM initialization.
fn check(driver: Box<dyn Driver>, stream: u64, counts: [Option<usize>; 2]) {
    let (slots, live) = wire_case(counts);
    let bits = slots.map(|s| u32::from(s.saturating_sub(1)));
    let n = usize::from(KeccakNative::from_slots(slots).unwrap().n());
    let (mut d, b, claims, witness) = split_fixture(driver, n, counts);
    let live = live.map(|c| c as u32);
    let job = Split {
        bits,
        live,
        headers: d.alloc(16 * (live[0] + live[1]).max(1) as usize).unwrap(),
        s12: b.rows[0],
        evaluations: d.alloc(54 * 16).unwrap(),
        receipt: b.control + (6 << 20),
        vector: 0,
        nonce: 0,
        expected: padding().unwrap().counts(bits),
    };
    let words = witness.committed().collect::<Vec<_>>();
    let mut cpu = native();
    let mut proof = Vec::new();
    let mut state = [F128::zero(); 134];
    for (i, o) in [claims.middle.unwrap(), claims.inputs, claims.output]
        .iter()
        .enumerate()
    {
        state[44 * i..44 * i + o.point.len()].copy_from_slice(&o.point);
        state[131 + i] = o.value;
        if i == 2 {
            continue;
        }
        let q = &o.point;
        let lift = WordLift::new(&q[n + 6..]).unwrap();
        let lanes = equality_table(&q[n..n + 5]).unwrap();
        let evaluate = |slot: usize, start: usize, k: usize| {
            equality_table(&q[..k])
                .unwrap()
                .into_iter()
                .enumerate()
                .map(|(r, w)| {
                    lanes
                        .iter()
                        .enumerate()
                        .map(|(lane, &a)| {
                            w * a * lift.evaluate(words[((slot + lane) << n) + start + r])
                        })
                        .sum::<F128>()
                })
                .sum::<F128>()
        };
        proof.push(evaluate(0, 0, n));
        for (corner, k) in bits.into_iter().filter(|&k| k != 0).enumerate() {
            proof.push(evaluate(32, corner << (bits[0].max(bits[1])), k as usize));
        }
    }
    if bits[0] != 0 {
        proof.extend([F128::zero(); 2]);
    }
    for v in &proof {
        cpu.append(v);
    }
    d.zero(job.headers, 16 * (live[0] + live[1]).max(1) as usize)
        .unwrap();
    d.zero(job.evaluations, 54 * 16).unwrap();
    d.upload(job.receipt, &vec![0x5a; size_of::<Receipt>()])
        .unwrap();
    d.zero(b.control + CURSOR, 4).unwrap();
    d.upload(b.control + STATE, &field_bytes(&state)).unwrap();
    let run = |d: &mut dyn Driver, op| {
        // SAFETY: the witness, control and split allocations remain live through download.
        unsafe { job.dispatch(&b, stream, op) }.unwrap();
        let mut status = [0; 4];
        d.download(b.control + CURSOR, &mut status).unwrap();
        u32::from_le_bytes(status)
    };
    assert_eq!(run(&mut *d, Operation::Split), 0);
    let wire = job.receipt + std::mem::offset_of!(Receipt, proof) as u64;
    assert_eq!(read(&mut *d, wire, proof.len() * 16), field_bytes(&proof));
    assert_eq!(read(&mut *d, b.duplex, 208), duplex(&cpu));
    assert_eq!(run(&mut *d, Operation::Register), 0);
    let receipt = read_receipt(&mut *d, job.receipt);
    assert_unused_zero(&receipt);
    assert_eq!(receipt.stamp, [0; 6]);
    assert_eq!(run(&mut *d, Operation::Register), 0x4b00_0031);
    for index in [131, 132] {
        d.zero(b.control + CURSOR, 4).unwrap();
        state[index] += F128::one();
        d.upload(b.control + STATE, &field_bytes(&state)).unwrap();
        assert_eq!(run(&mut *d, Operation::Split), 0x4b00_0001);
        state[index] += F128::one();
    }
}
const CASES: [[Option<usize>; 2]; 6] = [
    [Some(0), None],
    [None, Some(1)],
    [Some(1), Some(1)],
    [Some(511), Some(1)],
    [Some(1), Some(513)],
    [Some(513), Some(1)],
];

// keep: (d) Check native split openings, registration and corrupt terminals.
#[test]
#[ignore = "native CUDA suite"]
fn split_bounded() {
    for counts in CASES {
        let d = CudaDriver::open(0).unwrap();
        let stream = d.stream();
        check(Box::new(d), stream, counts);
    }
}
