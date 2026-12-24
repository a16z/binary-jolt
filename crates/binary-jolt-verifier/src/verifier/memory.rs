pub(super) mod stream;
use crate::advice;
use crate::continuation::{self, Requests};
use crate::stages::{
    memory::{
        bytecode as memory_bytecode, image as memory_image,
        read::{self as memory_read, verify::VerifiedRead},
        value::{self as memory_value, verify::AdvisedRam},
    },
    reduce::cycles::{columns::ColumnsClaim, family::TensorClaim},
    reduce::ports::{LateInputs, PortEndpoint},
};
use jolt_field::F128;

pub(super) struct Memory {
    pub(super) read: memory_read::Output,
    pub(super) image: Option<memory_image::Output>,
    pub(super) value: memory_value::Output,
    pub(super) bytecode: memory_bytecode::Output,
    pub(super) requests: Requests,
    pub(super) binary: Option<Vec<TensorClaim>>,
    pub(super) ports: Option<Vec<PortEndpoint>>,
    pub(super) advice_eval: Option<(F128, ColumnsClaim)>,
}
