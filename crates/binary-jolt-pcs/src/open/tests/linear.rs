use super::*;
use crate::ntt::Encoder;
use crate::open::open_linear;
use binary_jolt_verifier::commitment::linear::{
    Coefficients, Declared, Domain, EquationError, LinearEquation, LinearEquations, Term,
    Unsupported,
};
use binary_jolt_verifier::commitment::{LinearOpeningRequest, OpeningInput, OpeningRequest};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::whir::merkle::MerkleScratch;

fn f(value: u128) -> F128 {
    F128::from_raw(value.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

impl Fixture {
    fn open_linear(&self, equations: LinearEquations<'_>) -> Result<WhirOpeningProof, WhirError> {
        let mut transcript = self.opening.fork();
        let (_, state) = commit(self.geometry, &self.rows, &mut self.initial.fork()).unwrap();
        open_linear(state, &self.request(), equations, &mut transcript)
    }

    fn verify_linear(
        &self,
        proof: &WhirOpeningProof,
        equations: LinearEquations<'_>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let mut transcript = self.initial.fork();
        let state = WhirBits::verify_commit_with_schedule(
            self.geometry,
            self.schedule.clone(),
            &self.commitment,
            &mut transcript,
        )
        .unwrap();
        replay_calls(&mut transcript, self.claim_calls());
        let request = OpeningRequest {
            trace: self.request(),
            statics: None,
        };
        WhirBits::verify_linear_trace_opening_in(
            &(),
            state,
            None,
            &LinearOpeningRequest {
                request: &request,
                equations,
            },
            OpeningInput::Public(proof),
            (&mut transcript, &mut MerkleScratch::default()),
        )
    }
}

// keep: (a) one commitment proves a non-empty list and the empty list keeps today's proof
#[test]
fn linear_equations_open_and_verify_on_one_commitment() {
    let t = 12;
    let fixture = Fixture::new(t);
    let mu = t + 1;
    let cell = |index| Encoder::packed_symbol(&fixture.rows, index);
    let root = fixture.commitment.root;
    let declared = [Declared {
        root,
        domain: Domain::clear(mu),
    }];
    let (dense, sparse, point) = ([f(3), f(5)], [(0, f(7)), (3, f(11))], [f(13)]);
    let term = |coefficients| Term {
        root,
        domain: Domain::clear(mu),
        coefficients,
    };
    let terms = [
        term(Coefficients::Dense {
            start: 1,
            weights: &dense,
        }),
        term(Coefficients::Sparse { entries: &sparse }),
        term(Coefficients::Tensor {
            start: 2,
            point: &point,
            scale: f(17),
        }),
    ];
    let tensor = f(17) * ((F128::one() + point[0]) * cell(2) + point[0] * cell(3));
    let first = f(3) * cell(1) + f(5) * cell(2) + f(7) * cell(0) + f(11) * cell(3) + tensor;
    let mut equations = [
        LinearEquation {
            target: first,
            terms: &terms,
        },
        LinearEquation {
            target: F128::zero(),
            terms: &[],
        },
    ];
    let list = |equations| LinearEquations {
        declared: &declared,
        equations,
    };
    let proof = fixture.open_linear(list(&equations)).unwrap();
    fixture.verify_linear(&proof, list(&equations)).unwrap();
    assert!(fixture
        .verify_linear(&fixture.proof, list(&equations))
        .is_err());
    equations[0].target += F128::one();
    let list = LinearEquations {
        declared: &declared,
        equations: &equations,
    };
    assert!(fixture.verify_linear(&proof, list).is_err());
    let clear = fixture.open_linear(LinearEquations::empty()).unwrap();
    assert_eq!(clear, fixture.proof);
    let joint = [
        declared[0],
        Declared {
            root: [0; 32],
            ..declared[0]
        },
    ];
    let joint = LinearEquations {
        declared: &joint,
        equations: &[],
    };
    let unsupported = WhirError::from(EquationError::Unsupported(Unsupported::JointOpening));
    assert_eq!(fixture.open_linear(joint).err(), Some(unsupported.clone()));
    let Err(BinaryJoltVerifierError::Opening(error)) = fixture.verify_linear(&proof, joint) else {
        panic!("a joint list verified");
    };
    assert_eq!(error.downcast_ref(), Some(&unsupported));
}
