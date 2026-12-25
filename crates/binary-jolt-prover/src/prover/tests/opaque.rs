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
use binary_jolt_verifier::verifier::{replay_bytes_in, replay_stages_in};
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

fn program(configuration: Configuration, mode: ProgramMode, body: &[u32]) -> Prepared {
    let elf = build_elf64(
        &[body, &[asm::jolt_success()]].concat(),
        &[],
        StrtabOrder::GnuLd,
    );
    fixture::prepare_elf(&elf, configuration, mode, &[])
}

/// Replays the stages of an honest proof of `prepared` over an opaque domain
/// and checks that they end at the full clear verifier's column-point draw.
fn reaches_the_openings(prepared: &Prepared) {
    let (proof, _) = prove(prepared, &mut ClearSends);
    let mut opaque = Opaque::default();
    let hidden =
        replay_stages_in::<RecordedTranscript, _, _>(request(prepared, &proof), &mut opaque)
            .unwrap();
    let full =
        replay_bytes_in::<RecordedTranscript, _, _>(request(prepared, &proof), &mut ClearDomain)
            .unwrap();
    let end = hidden.events().len();
    let column_point = (full.draws().iter())
        .rfind(|draw| draw.caller.file().ends_with("verifier/openings.rs"))
        .map(|draw| draw.event + 1);
    assert_eq!(column_point, Some(end));
    assert_eq!(hidden.events(), &full.events()[..end]);
    assert!(opaque.reads > 0 && opaque.products > 0);
}

// keep: (c) honest public and committed proofs with no clear-only family,
// and a proof with Zbc and Xgf128 product records, reach the openings over an
// opaque domain, and a Keccak port, whose links are clear-only, stops the
// replay with `HiddenValue` at those links
#[test]
fn stages_run_over_an_opaque_domain() {
    let body = [asm::addi(5, 0, 1), asm::addi(6, 5, 1)];
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        reaches_the_openings(&program(Configuration::RV64I, mode, &body));
    }
    let body = [
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, 3),
        asm::addi(4, 0, 5),
        fixture::binary_word(0x33, 5, 1, 12, 2, 4),
        fixture::binary_word(0xb, 0x60, 0, 8, 2, 4),
    ];
    let configuration = Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128);
    reaches_the_openings(&program(configuration, ProgramMode::Public, &body));

    let body = [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        0xc200_000b,
    ];
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let keccak = program(configuration, ProgramMode::Public, &body);
    let (proof, _) = prove(&keccak, &mut ClearSends);
    let error = replay_stages_in::<RecordedTranscript, _, _>(
        request(&keccak, &proof),
        &mut Opaque::default(),
    )
    .err();
    assert!(
        matches!(
            error,
            Some(BinaryJoltVerifierError::HiddenValue {
                check: "Keccak links"
            })
        ),
        "{error:?}"
    );
}
