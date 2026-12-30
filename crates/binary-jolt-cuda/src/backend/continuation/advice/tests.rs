use std::{error::Error, sync::Arc};

use binary_jolt_arith::ROW_WORDS;
use binary_jolt_prover::prover::backend::{AdviceOp, AdviceReductionRequest, ClearSends};
use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::F128;

use crate::device::Shape;
use crate::CudaBackend;

// keep: (d) scalar advice folds stay resident and preserve CPU bytes for partial and full words.
#[test]
#[ignore = "bounded device test: requires CUDA"]
fn device_resident_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 5..=9 {
        check_advice(log_words)?;
    }
    Ok(())
}

// keep: (d) Johnson advice openings preserve CPU bytes.
#[test]
#[ignore = "requires CUDA for Johnson query grinds"]
fn device_resident_affine_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 10..=13 {
        check_advice(log_words)?;
    }
    Ok(())
}

fn check_advice(log_words: u8) -> Result<(), Box<dyn Error>> {
    let capacity = 8_u64 << log_words;
    let layout = MemoryLayout::new(&MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: capacity,
        max_output_size: 8,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(32),
    });
    let mut shape = Shape::new(10, 1, Vec::new());
    shape.continuation_advice(AdviceRegion::new(&layout, capacity)?)?;
    let backend = CudaBackend::new(0, &shape)?;
    let session = backend.session(&shape)?;
    let lengths: &[u64] = if log_words == 5 {
        &[101, 104]
    } else {
        &[capacity]
    };
    for &byte_length in lengths {
        let region = AdviceRegion::new(&layout, byte_length)?;
        let mut rows = vec![[0; ROW_WORDS]; 1 << region.geometry().log_rows];
        for (index, word) in rows
            .as_flattened_mut()
            .iter_mut()
            .take(byte_length.div_ceil(8) as usize)
            .enumerate()
        {
            let bytes = (byte_length - index as u64 * 8).min(8);
            *word = 0x2d7f_b8a4_ceb7_e3d1_u64.rotate_left(index as u32) >> (64 - 8 * bytes);
        }
        let rows = Arc::from(rows);
        assert_eq!(
            prove_advice(&CpuBackend, region, &rows)?,
            prove_advice(&session, region, &rows)?
        );
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
struct AdviceProof {
    commitment: WhirCommitment,
    evaluation: F128,
    claim: ColumnsClaim,
    reduction: Vec<u8>,
    opening: Vec<u8>,
}

fn prove_advice(
    backend: &impl ProvingBackend<Sink = ClearSends>,
    region: AdviceRegion,
    rows: &Arc<[[u64; ROW_WORDS]]>,
) -> Result<AdviceProof, Box<dyn Error>> {
    let address_bits = (region.start_word() + region.capacity_bytes() / 8 - 1).ilog2() + 1;
    let address: Vec<_> = (0..address_bits)
        .map(|i| F128::from_raw(u128::from(i + 2) * 0x729c_bf06_4499_a531))
        .collect();
    let bit: Vec<_> = (0..6)
        .map(|i| F128::from_raw((i + 17) * 0x6717_f8b9_6f6a_77b1))
        .collect();
    let mut transcript: BinaryJoltTranscript = region.commit_session()?;
    let (commitment, state) = backend
        .advice(AdviceOp::Commit {
            region,
            rows,
            transcript: &mut transcript,
        })?
        .into_committed()?;
    let mut reduction = Output::default();
    let (evaluation, claim) = backend
        .advice(AdviceOp::Reduce {
            state: &state,
            expected_generation: None,
            request: AdviceReductionRequest {
                region,
                rows,
                address: &address,
                bit: &bit,
            },
            transcript: &mut transcript,
            wire: &mut reduction,
            sends: &mut ClearSends,
        })?
        .into_reduced()?;
    let mut opening = Output::default();
    backend
        .advice(AdviceOp::Open {
            state,
            expected_generation: None,
            opening: &claim.opening(),
            transcript: &mut transcript,
            wire: &mut opening,
            sends: &mut ClearSends,
        })?
        .into_opened()?;
    Ok(AdviceProof {
        commitment,
        evaluation,
        claim,
        reduction: reduction.into_bytes(),
        opening: opening.into_bytes(),
    })
}
