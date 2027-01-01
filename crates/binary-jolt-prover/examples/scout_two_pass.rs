//! Linux x86-64 screen for a counting scout and parallel native recording.
//! Run with the ELF, blocks directory and repetition count. Reject the entire
//! measurement if even one cut needs an unsupported interior split.
#[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
fn main() -> Result<(), &'static str> {
    Err("requires Linux x86-64")
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[path = "scout_two_pass/run.rs"]
mod run;
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
use std::error::Error;

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn main() -> Result<(), Box<dyn Error>> {
    run::measure()
}
