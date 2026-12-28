//! K's portion of the enclosing proof receipt. Only fixed-width integers
//! cross the ABI. The final consumer compares the drained image to the
//! current submission, never to the proof used to capture the graph.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Invocation {
    proof: u64,
    cut: u64,
    generation: u64,
    history_token: u64,
    live: [u32; 2],
    revision: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct Progress {
    pub(super) id: Invocation,
    source: u64,
    phase: u32,
    placed: u32,
    native: u32,
    split: u32,
    gathers: [u32; 2],
    products: [u32; 12],
    binds: [u32; 12],
    triples: [u32; 12],
    rounds: [u32; 2],
    early: [u32; 2],
    vector: u32,
    nonce: u32,
}
const _: () = assert!(size_of::<Progress>() == 248);

#[cfg(feature = "cuda")]
pub(super) mod device {
    use super::super::{Identity, KeccakGkrError, Plan};
    use super::{Invocation, Progress};

    pub(in crate::keccak_gkr::records) const OFFSET: u64 = 65536;

    impl Identity {
        pub(in crate::keccak_gkr::records) fn invocation(
            &self,
            live: [u32; 2],
            revision: u64,
        ) -> Invocation {
            Invocation {
                proof: self.proof,
                cut: self.cut,
                generation: self.generation,
                history_token: self.history_token,
                live,
                revision,
            }
        }
    }

    impl Invocation {
        pub fn bytes(&self) -> [u8; 48] {
            // SAFETY: all fields are initialized little-endian integers, without padding.
            unsafe { std::mem::transmute(*self) }
        }
    }

    impl Plan {
        pub const fn completion_bytes() -> usize {
            size_of::<Progress>()
        }

        pub(in crate::keccak_gkr::records) fn expected(
            &self,
            id: Invocation,
            source: u64,
            vector: u32,
            nonce: u32,
        ) -> Progress {
            Progress {
                id,
                source,
                phase: 5,
                placed: 1,
                native: 1,
                split: 1,
                products: [1; 12],
                binds: [self.native.geometry.shape.layer_rounds() as u32; 12],
                triples: [1; 12],
                gathers: [2, self.bits.iter().filter(|&&k| k != 0).count() as u32],
                rounds: self.bits,
                early: self.bits.map(|k| u32::from(k != 0)),
                vector,
                nonce,
            }
        }
    }

    impl Progress {
        fn decode(drained: &[u8]) -> Result<Self, KeccakGkrError> {
            if drained.len() != size_of::<Self>() {
                return Err(KeccakGkrError::Length {
                    what: "completion receipt",
                    expected: size_of::<Self>(),
                    actual: drained.len(),
                });
            }
            // SAFETY: the full length was checked, every bit pattern is valid for
            // these integer fields and the proof drain need not align this slice.
            Ok(unsafe { drained.as_ptr().cast::<Self>().read_unaligned() })
        }

        fn check_invocation(&self, actual: &Self) -> Result<(), KeccakGkrError> {
            if actual.id != self.id || actual.source != self.source {
                return Err(KeccakGkrError::Order("stale Keccak completion"));
            }
            if actual.vector != self.vector || actual.nonce != self.nonce {
                return Err(KeccakGkrError::Order("Keccak proof writer position"));
            }
            Ok(())
        }

        fn check_native(&self, actual: &Self) -> Result<(), KeccakGkrError> {
            check_counts("product", self.products, actual.products)?;
            check_counts("bind", self.binds, actual.binds)?;
            check_counts("terminal triple", self.triples, actual.triples)?;
            check_counts("native proof", [self.native], [actual.native])?;
            check_counts("split", [self.split], [actual.split])?;
            check_counts("RAM endpoint", self.gathers, actual.gathers)
        }

        pub(in crate::keccak_gkr::records) fn check(
            &self,
            (status, drained): (u32, &[u8]),
        ) -> Result<u32, KeccakGkrError> {
            if status != 0 {
                return Err(KeccakGkrError::Driver {
                    operation: "Keccak record completion",
                    status: status as i32,
                });
            }
            let actual = Self::decode(drained)?;
            self.check_invocation(&actual)?;
            check_counts("placement", [self.placed], [actual.placed])?;
            self.check_native(&actual)?;
            check_counts("hosted round", self.rounds, actual.rounds)?;
            check_counts("hosted batch", self.early, actual.early)?;
            if actual.phase != self.phase {
                return Err(KeccakGkrError::Order("incomplete Keccak execution"));
            }
            Ok(status)
        }
    }

    fn check_counts<const N: usize>(
        operation: &'static str,
        expected: [u32; N],
        actual: [u32; N],
    ) -> Result<(), KeccakGkrError> {
        for (index, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
            if actual != expected {
                return Err(KeccakGkrError::Completion {
                    operation,
                    index,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }
}
