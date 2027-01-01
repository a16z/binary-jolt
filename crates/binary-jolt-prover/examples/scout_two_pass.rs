//! Linux x86-64 screen for a counting scout and parallel native recording.
//! Build both objects with `ELF KIT_DIR --build`, then run with
//! `ELF KIT_DIR BLOCKS_DIR REPEATS`. An interior split invalidates the run.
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
