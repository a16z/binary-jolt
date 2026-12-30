use std::{error::Error, sync::Arc};

use binary_jolt_arith::ROW_WORDS;
use binary_jolt_verifier::advice::AdviceRegion;
use binary_jolt_verifier::whir::fold::FoldForm;
use common::jolt_device::{MemoryConfig, MemoryLayout};

use crate::device::Shape;
use crate::{CudaBackend, CudaSession};

// keep: (d) scalar advice folds stay resident and preserve CPU bytes for partial and full words.
#[test]
#[ignore = "bounded device test: requires CUDA"]
fn device_resident_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 5..=9 {
        check_advice(log_words, FoldForm::Scalar)?;
    }
    Ok(())
}

// keep: (d) Johnson advice openings submit the affine fold batch and preserve CPU bytes.
#[test]
#[ignore = "requires CUDA for Johnson query grinds"]
fn device_resident_affine_advice_matches_cpu() -> Result<(), Box<dyn Error>> {
    for log_words in 10..=13 {
        check_advice(log_words, FoldForm::Affine)?;
    }
    Ok(())
}

fn check_advice(log_words: u8, form: FoldForm) -> Result<(), Box<dyn Error>> {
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
        assert_eq!(region.log_words(), log_words);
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
        check_native(&session, region, form, &rows)?;
    }
    Ok(())
}

fn check_native(
    session: &CudaSession<'_>,
    region: AdviceRegion,
    form: FoldForm,
    rows: &Arc<[[u64; ROW_WORDS]]>,
) -> Result<(), Box<dyn Error>> {
    use crate::device::whir::snapshot::tests::check_resident_opening;
    use binary_jolt_prover::prover::backend::{AdviceOp, AdviceReductionRequest, ClearSends};
    use binary_jolt_prover::prover::{CpuBackend, ProvingBackend};
    use binary_jolt_transcript::schedule::Output as WireOutput;
    use binary_jolt_verifier::transcript::BinaryJoltTranscript;
    use jolt_field::F128;

    let address_bits = (region.start_word() + region.capacity_bytes() / 8 - 1).ilog2() + 1;
    let address: Vec<_> = (0..address_bits)
        .map(|i| F128::from_raw(u128::from(i + 2) * 0x729c_bf06_4499_a531))
        .collect();
    let bit: Vec<_> = (0..6)
        .map(|i| F128::from_raw((i + 17) * 0x6717_f8b9_6f6a_77b1))
        .collect();
    let request = || AdviceReductionRequest {
        region,
        rows,
        address: &address,
        bit: &bit,
    };
    let mut cpu: BinaryJoltTranscript = region.commit_session()?;
    let mut gpu: BinaryJoltTranscript = region.commit_session()?;
    let (host_commitment, host) = CpuBackend
        .advice(AdviceOp::Commit {
            region,
            rows,
            transcript: &mut cpu,
        })?
        .into_committed()?;
    let (gpu_commitment, resident) = session
        .advice(AdviceOp::Commit {
            region,
            rows,
            transcript: &mut gpu,
        })?
        .into_committed()?;
    assert_eq!(host_commitment, gpu_commitment);
    let (mut host_reduce_wire, mut gpu_reduce_wire) =
        (WireOutput::default(), WireOutput::default());
    let (host_eval, host_claim) = CpuBackend
        .advice(AdviceOp::Reduce {
            state: &host,
            expected_generation: None,
            request: request(),
            transcript: &mut cpu,
            wire: &mut host_reduce_wire,
            sends: &mut ClearSends,
        })?
        .into_reduced()?;
    let (gpu_eval, gpu_claim) = session
        .advice(AdviceOp::Reduce {
            state: &resident,
            expected_generation: None,
            request: request(),
            transcript: &mut gpu,
            wire: &mut gpu_reduce_wire,
            sends: &mut ClearSends,
        })?
        .into_reduced()?;
    assert_eq!(host_eval, gpu_eval);
    assert_eq!(host_claim, gpu_claim);
    assert_eq!(host_reduce_wire.into_bytes(), gpu_reduce_wire.into_bytes());
    let (mut host_open_wire, mut gpu_open_wire) = (WireOutput::default(), WireOutput::default());
    CpuBackend
        .advice(AdviceOp::Open {
            state: host,
            expected_generation: None,
            opening: &host_claim.opening(),
            transcript: &mut cpu,
            wire: &mut host_open_wire,
            sends: &mut ClearSends,
        })?
        .into_opened()?;
    check_resident_opening(&region.schedule()?, form, || {
        session
            .advice(AdviceOp::Open {
                state: resident,
                expected_generation: None,
                opening: &gpu_claim.opening(),
                transcript: &mut gpu,
                wire: &mut gpu_open_wire,
                sends: &mut ClearSends,
            })?
            .into_opened()
    })?;
    assert_eq!(host_open_wire.into_bytes(), gpu_open_wire.into_bytes());
    Ok(())
}
