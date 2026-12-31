use super::super::continuation_gf::field_program;
use super::{collect_pad_chunks, prove, traced_fixture, zicclsm};
use crate::wire;
use binary_jolt_arith::{Addon, TraceExponent};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_verifier::{continuation::Continuation, program::ProgramMode, whir::WhirBits};

// keep: (d) pins bytecode round messages and the address opening at the partial PAD cut.
#[test]
fn field_pair_pad_bytecode_known_answer() {
    let configuration = zicclsm().with(Addon::Xgf128);
    let traced = field_program(configuration, 8);
    let statement = traced.statement.clone();
    let trace = TraceExponent::literal::<6>();
    let last = traced
        .execution
        .facts
        .iter()
        .position(|fact| fact.next_pc == traced.execution.final_pc())
        .unwrap();
    let facts = traced.execution.facts.get(..=last).unwrap();
    let cases = [
        (
            ProgramMode::Public,
            [
                &[
                    0x0c03_4814_0465_a36f_e39c_7a36_cee7_0c87,
                    0x8e3a_c6d0_1fc9_8058_5ad7_555e_828e_db7d,
                ][..],
                &[
                    0xc879_280a_ad32_4ec3_cbaa_7e17_7522_0fde,
                    0x424c_be7b_826c_8be5_d834_9295_e927_2a5b,
                    0xc9d2_dbbf_dc1e_42ed_3e2a_6b68_efbd_6293,
                ][..],
            ],
            0x9492_d1df_1428_0e13_f398_bb40_2116_81cb,
        ),
        (
            ProgramMode::Committed,
            [
                &[
                    0x5bf6_acc8_1b50_c718_1a1c_ef70_2031_7051,
                    0x00ab_6e50_78e7_8f66_95e3_4a95_3199_1ad9,
                ][..],
                &[
                    0xb263_6840_8fc9_ec04_cbcf_476a_6af4_0385,
                    0x5f2b_4ce3_98ad_a845_76b6_5079_eca3_576e,
                    0x9475_92d4_5fd2_eb9e_5990_cf6f_ea02_cff2,
                ][..],
            ],
            0x5c99_cc99_ec03_0800_c069_7f9d_1768_320a,
        ),
    ];
    let backend = BinaryJoltBackend::optimized();
    let mut observed = Vec::new();
    let mut expected = Vec::new();
    for (mode, [first, last], address) in cases {
        let (preprocessing, _) = traced_fixture::<WhirBits>(&traced, mode);
        let prepared = collect_pad_chunks(&preprocessing, &statement, trace, facts);
        let chunk = prepared.chunks.into_iter().next().unwrap();
        assert!(chunk
            .statement
            .continuation
            .as_ref()
            .and_then(Continuation::t_c)
            .is_some_and(|rows| rows < trace.cycles() as u64));
        assert_eq!(chunk.witness.final_pc(), traced.bytecode.pad_pc().unwrap());
        let (proof, items) = wire::capture(|| {
            prove(&preprocessing, &chunk.statement, &chunk.witness, &backend).unwrap()
        });
        let rounds: Vec<_> = wire::ranges(&items, "memory.bytecode", "fields").collect();
        assert_eq!(rounds.len(), 8);
        let coefficients = |index: usize| {
            wire::values(&proof, rounds.get(index).unwrap().clone())
                .into_iter()
                .map(|v| v.to_raw())
                .collect::<Vec<_>>()
        };
        let address_claim = wire::outputs(&proof, &items, "memory.bytecode")
            .first()
            .unwrap()
            .to_raw();
        observed.push((mode, [coefficients(0), coefficients(7)], address_claim));
        expected.push((mode, [first.to_vec(), last.to_vec()], address));
    }
    assert_eq!(observed, expected, "field-pair PAD bytecode messages");
}
