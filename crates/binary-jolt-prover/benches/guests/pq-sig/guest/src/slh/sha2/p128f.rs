//! SLH-DSA-SHA2-128f (FIPS 205, Table 2).

use super::{N16, Params};

pub struct Sha2_128f;

impl Params for Sha2_128f {
    type Hashes = N16;
    const H: usize = 66;
    const D: usize = 22;
    const A: usize = 6;
    const K: usize = 33;
}

const _: () = assert!(<Sha2_128f as Params>::SIGNATURE == 17088);
