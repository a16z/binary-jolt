//! SLH-DSA-SHA2-256f (FIPS 205, Table 2).

use super::{N32, Params};

pub struct Sha2_256f;

impl Params for Sha2_256f {
    type Hashes = N32;
    const H: usize = 68;
    const D: usize = 17;
    const A: usize = 9;
    const K: usize = 35;
}

const _: () = assert!(<Sha2_256f as Params>::SIGNATURE == 49856);
