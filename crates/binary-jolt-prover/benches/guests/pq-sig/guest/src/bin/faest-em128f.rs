//! Verify FAEST-EM-128f claims and return their Keccak-256 digest.
#![cfg_attr(target_os = "none", no_std, no_main)]
#[cfg(target_os = "none")]
#[path = "../faest/calls.rs"]
mod calls;
#[cfg(target_os = "none")]
#[path = "../faest/pem128f.rs"]
mod faest;
#[cfg(target_os = "none")]
#[path = "../runtime.rs"]
mod runtime;
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
extern "C" fn guest_main() -> ! {
    runtime::run::<{ 8 << 20 }>(faest::verify_batch)
}
#[cfg(not(target_os = "none"))]
fn main() {}
