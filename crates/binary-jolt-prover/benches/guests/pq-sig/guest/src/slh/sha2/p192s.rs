//! SLH-DSA-SHA2-192s (FIPS 205, Table 2).

use super::{N24, Params};

pub struct Sha2_192s;

impl Params for Sha2_192s {
    type Hashes = N24;
    const H: usize = 63;
    const D: usize = 7;
    const A: usize = 14;
    const K: usize = 17;
}

const _: () = assert!(<Sha2_192s as Params>::SIGNATURE == 16224);
