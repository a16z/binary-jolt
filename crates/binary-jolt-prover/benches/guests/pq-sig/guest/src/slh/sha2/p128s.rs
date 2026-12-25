//! SLH-DSA-SHA2-128s (FIPS 205, Table 2).

use super::{N16, Params};

pub struct Sha2_128s;

impl Params for Sha2_128s {
    type Hashes = N16;
    const H: usize = 63;
    const D: usize = 7;
    const A: usize = 12;
    const K: usize = 14;
}

const _: () = assert!(<Sha2_128s as Params>::SIGNATURE == 7856);
