#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests build valid lists over literal dimensions"
)]
use super::*;

const ROOT: Root = [7; 32];
const LOG: usize = 4;

fn f(value: u128) -> F128 {
    F128::from_raw(value.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
}

fn term(coefficients: Coefficients<'_>) -> Term<'_> {
    Term {
        root: ROOT,
        domain: Domain::clear(LOG),
        coefficients,
    }
}

fn declared() -> [Declared; 1] {
    [Declared {
        root: ROOT,
        domain: Domain::clear(LOG),
    }]
}

fn check<'a>(
    declared: &'a [Declared],
    equations: &'a [LinearEquation<'a>],
) -> CheckedEquations<'a> {
    LinearEquations {
        declared,
        equations,
    }
    .check(1 << 8)
    .unwrap()
}

// keep: (c) the structured weight evaluator equals the dense multilinear extension
#[test]
fn weights_match_direct_dense_evaluation() {
    let dense = [f(1), f(2), f(3)];
    let sparse = [(0, f(4)), (9, f(5)), (15, f(6))];
    let block = [f(7), f(8)];
    let layouts = [
        Coefficients::Dense {
            start: 5,
            weights: &dense,
        },
        Coefficients::Sparse { entries: &sparse },
        Coefficients::Tensor {
            start: 8,
            point: &block,
            scale: f(9),
        },
    ];
    let point: Vec<F128> = (10..10 + LOG as u128).map(f).collect();
    let rho = [f(11), f(12)];
    let declared = declared();
    let mut cases: Vec<Vec<Term<'_>>> = vec![Vec::new()];
    cases.extend(layouts.iter().map(|&layout| vec![term(layout)]));
    cases.push(layouts.iter().map(|&layout| term(layout)).collect());
    for terms in &cases {
        let equations = [
            LinearEquation {
                target: f(13),
                terms,
            },
            LinearEquation {
                target: f(14),
                terms: &terms[terms.len().min(1)..],
            },
        ];
        let checked = check(&declared, &equations);
        let mut weights = vec![F128::zero(); 1 << LOG];
        checked.add_weights(ROOT, &rho, &mut weights).unwrap();
        let direct: F128 = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| w * eq_index(&point, i))
            .sum();
        assert_eq!(checked.weight(ROOT, &rho, &point).unwrap(), direct);
        assert_eq!(
            checked.target(&rho).unwrap(),
            rho[0] * f(13) + rho[1] * f(14)
        );
    }
    let mut weights = vec![F128::zero(); 1 << LOG];
    let one = [term(layouts[2])];
    let equations = [LinearEquation {
        target: F128::zero(),
        terms: &one,
    }];
    check(&declared, &equations)
        .add_weights(ROOT, &[F128::one()], &mut weights)
        .unwrap();
    let eq = |i| eq_index(&block, i);
    assert_eq!(&weights[8..12], &[0, 1, 2, 3].map(|i| f(9) * eq(i)));
}

// keep: (e) each malformed request is rejected with its typed error before use
#[test]
fn validation_rejects_each_malformed_request() {
    let weights = [f(1); 2];
    let at = TermAt {
        equation: 0,
        term: 0,
    };
    let declared = declared();
    let other = Declared {
        root: [8; 32],
        ..declared[0]
    };
    let run = |declared: &[Declared], read: Term<'_>, bound: usize| {
        let terms = [read];
        LinearEquations {
            declared,
            equations: &[LinearEquation {
                target: F128::zero(),
                terms: &terms,
            }],
        }
        .check(bound)
        .map(|_| ())
    };
    let dense = |start| {
        term(Coefficients::Dense {
            start,
            weights: &weights,
        })
    };
    let huge = Declared {
        domain: Domain::clear(usize::BITS as usize),
        ..declared[0]
    };
    let cases = [
        (
            run(&[huge], dense(0), 99),
            EquationError::DomainTooLarge { declared: 0 },
        ),
        (
            run(&[declared[0], declared[0]], dense(0), 99),
            EquationError::DuplicateRoot { declared: 1 },
        ),
        (run(&[other], dense(0), 99), EquationError::UnknownRoot(at)),
        (
            run(
                &declared,
                Term {
                    domain: Domain::clear(LOG + 1),
                    ..dense(0)
                },
                99,
            ),
            EquationError::DomainMismatch(at),
        ),
        (
            run(
                &declared,
                term(Coefficients::Tensor {
                    start: 0,
                    point: &[f(1); LOG + 1],
                    scale: f(1),
                }),
                99,
            ),
            EquationError::Dimension(at),
        ),
        (
            run(&declared, dense(15), 99),
            EquationError::OutsideLayout(at),
        ),
        (
            run(&declared, dense(usize::MAX), 99),
            EquationError::OutsideLayout(at),
        ),
        (
            run(
                &declared,
                term(Coefficients::Sparse {
                    entries: &[(3, f(1)), (3, f(1))],
                }),
                99,
            ),
            EquationError::OutsideLayout(at),
        ),
        (
            run(
                &declared,
                term(Coefficients::Tensor {
                    start: 2,
                    point: &[f(1); 2],
                    scale: f(1),
                }),
                99,
            ),
            EquationError::OutsideLayout(at),
        ),
        (
            run(&declared, dense(0), 4),
            EquationError::WorkExceeded { bound: 4 },
        ),
    ];
    for (actual, expected) in cases {
        assert_eq!(actual, Err(expected));
    }
    assert_eq!(run(&declared, dense(0), 5), Ok(()));
    let checked = check(&declared, &[]);
    assert_eq!(checked.single(ROOT, Domain::clear(LOG)), Ok(()));
    for (root, domain, error) in [
        (
            [8; 32],
            Domain::clear(LOG),
            EquationError::ForeignRoot { declared: 0 },
        ),
        (
            ROOT,
            Domain::clear(LOG + 1),
            EquationError::CommitmentDomain { declared: 0 },
        ),
        (
            ROOT,
            Domain {
                log_len: LOG,
                offset: f(1),
            },
            EquationError::Unsupported(Unsupported::Domain),
        ),
    ] {
        assert_eq!(checked.single(root, domain), Err(error));
    }
    assert_eq!(
        check(&[declared[0], other], &[]).single(ROOT, Domain::clear(LOG)),
        Err(EquationError::Unsupported(Unsupported::JointOpening))
    );
}
