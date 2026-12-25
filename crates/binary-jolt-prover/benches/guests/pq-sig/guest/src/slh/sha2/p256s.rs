//! SLH-DSA-SHA2-256s (FIPS 205, Table 2).

use super::{N32, Params};

pub struct Sha2_256s;

impl Params for Sha2_256s {
    type Hashes = N32;
    const H: usize = 64;
    const D: usize = 8;
    const A: usize = 14;
    const K: usize = 22;
}

const _: () = assert!(<Sha2_256s as Params>::SIGNATURE == 29792);
