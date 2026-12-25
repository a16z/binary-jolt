//! The stage verifier over a domain whose values are not field elements.
use super::fixture::{self, Prepared};
use super::sends::{prove, request};
use crate::witness_fixtures::asm;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_transcript::event::ClearSends;
use binary_jolt_verifier::domain::StageDomain;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::transcript::RecordedTranscript;
use binary_jolt_verifier::verifier::replay_stages_in;
use jolt_field::F128;
use jolt_transcript::{ClaimDomain, ClearDomain};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[derive(Clone)]
struct Hidden;

/// Counts the wire values it reads and the products it takes.
#[derive(Default)]
struct Opaque {
    reads: usize,
    products: usize,
}

impl ClaimDomain<F128> for Opaque {
    type Value = Hidden;
    type Error = ();
    fn constant(&self, _: F128) -> Hidden {
        Hidden
    }
    fn add(&self, _: &Hidden, _: &Hidden) -> Hidden {
        Hidden
    }
    fn scale(&self, _: &Hidden, _: F128) -> Hidden {
        Hidden
    }
    fn define_auxiliary(&mut self, value: Hidden) -> Result<Hidden, ()> {
        Ok(value)
    }
    fn product(&mut self, x: Hidden, _: Hidden) -> Result<Hidden, ()> {
        self.products += 1;
        Ok(x)
    }
    fn products_into(
        &mut self,
        _: (Hidden, Hidden),
        rest: Vec<(Hidden, Hidden)>,
        _: Hidden,
    ) -> Result<(), ()> {
        self.products += 1 + rest.len();
        Ok(())
    }
    fn check_zero(&mut self, _: Hidden) -> Result<(), ()> {
        Ok(())
    }
}

impl StageDomain for Opaque {
    fn private(&mut self, _: F128) -> Result<Hidden, BinaryJoltVerifierError> {
        self.reads += 1;
        Ok(Hidden)
    }
    fn error(
        (): (),
        mismatch: impl FnOnce() -> BinaryJoltVerifierError,
    ) -> BinaryJoltVerifierError {
        mismatch()
    }
}

fn program(configuration: Configuration, body: &[u32]) -> Prepared {
    let elf = build_elf64(
        &[body, &[asm::jolt_success()]].concat(),
        &[],
        StrtabOrder::GnuLd,
    );
    fixture::prepare_elf(&elf, configuration, ProgramMode::Public, &[])
}

// keep: (c) an honest public proof with no clear-only family reaches the
// openings over an opaque domain on the clear run's transcript, and a Keccak
// port, whose front is clear-only, stops it with `HiddenValue` alone
#[test]
fn stages_run_over_an_opaque_domain() {
    let prepared = program(Configuration::RV64I, &[asm::addi(5, 0, 1)]);
    let (proof, _) = prove(&prepared, &mut ClearSends);
    let mut opaque = Opaque::default();
    let hidden =
        replay_stages_in::<RecordedTranscript, _, _>(request(&prepared, &proof), &mut opaque)
            .unwrap();
    let clear =
        replay_stages_in::<RecordedTranscript, _, _>(request(&prepared, &proof), &mut ClearDomain)
            .unwrap();
    assert_eq!(hidden.events(), clear.events());
    assert!(opaque.reads > 0 && opaque.products > 0);

    let body = [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        0xc200_000b,
    ];
    let keccak = program(Configuration::RV64I.with(Addon::Xkeccak), &body);
    let (proof, _) = prove(&keccak, &mut ClearSends);
    let error = replay_stages_in::<RecordedTranscript, _, _>(
        request(&keccak, &proof),
        &mut Opaque::default(),
    )
    .err();
    assert!(
        matches!(error, Some(BinaryJoltVerifierError::HiddenValue { .. })),
        "{error:?}"
    );
}
