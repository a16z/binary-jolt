//! SLH-DSA-SHA2-192f (FIPS 205, Table 2).

use super::{N24, Params};

pub struct Sha2_192f;

impl Params for Sha2_192f {
    type Hashes = N24;
    const H: usize = 66;
    const D: usize = 22;
    const A: usize = 8;
    const K: usize = 33;
}

const _: () = assert!(<Sha2_192f as Params>::SIGNATURE == 35664);
