//! Verifier-ordered memory member tags.

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    Ram = 1,
    Registers,
    Output,
}
