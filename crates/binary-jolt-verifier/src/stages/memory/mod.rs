//! The `memory` stage.
#[rustfmt::skip]
pub mod read;
#[rustfmt::skip]
pub mod image;
#[rustfmt::skip]
pub mod value;
#[rustfmt::skip]
pub mod bytecode;

// keep: (c) the converted `memory.read` and `memory.value` entries compile over
// a domain whose values have no extraction, arithmetic or equality
#[cfg(test)]
#[expect(dead_code, reason = "a compile-time check")]
mod opaque {
    use crate::commitment::BitsCommitmentScheme;
    use crate::domain::StageDomain;
    use crate::error::BinaryJoltVerifierError;
    use crate::proof::stream::Source;
    use jolt_field::F128;
    use jolt_transcript::{ClaimDomain, FieldTranscript};

    #[derive(Clone)]
    struct Hidden;

    struct Opaque;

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
            Ok(x)
        }
        fn products_into(
            &mut self,
            _: (Hidden, Hidden),
            _: Vec<(Hidden, Hidden)>,
            _: Hidden,
        ) -> Result<(), ()> {
            Ok(())
        }
        fn check_zero(&mut self, _: Hidden) -> Result<(), ()> {
            Ok(())
        }
    }

    impl StageDomain for Opaque {
        fn private(&mut self, _: F128) -> Result<Hidden, BinaryJoltVerifierError> {
            Ok(Hidden)
        }
        fn error(
            (): (),
            mismatch: impl FnOnce() -> BinaryJoltVerifierError,
        ) -> BinaryJoltVerifierError {
            mismatch()
        }
    }

    fn entries<'a, B: BitsCommitmentScheme, S: Source<'a>, T: FieldTranscript<F128>>() {
        type Cached = fn(&[F128], &[F128]) -> Option<F128>;
        let _ = super::read::verify::verify_stream::<B, S, T, Opaque>;
        let _ = super::value::verify::verify_stream::<B, S, T, Opaque, Cached>;
    }
}
