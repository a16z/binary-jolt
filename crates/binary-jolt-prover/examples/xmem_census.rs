//! Run a jeth guest with the proposed Xmem calls. No proofs are produced.
//!
//! ```sh
//! cargo run --locked --profile ci -p binary-jolt-prover --example xmem_census -- \
//!     guest.elf input.bin expected.bin
//! ```

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_recursion::ethblock_memory::ETHEREUM_BLOCK_MEMORY;
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::SourceTracerBackend;
use common::jolt_device::MemoryLayout;
use jolt_program::execution::{JoltProgram, TraceInputs};
use std::{
    env,
    error::Error,
    fs,
    io::{self, Write},
};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [elf, input, expected] = args.as_slice() else {
        return Err("usage: xmem_census ELF INPUT.bin EXPECTED.bin".into());
    };
    let elf = fs::read(elf)?;
    let mode = DecodeMode::DataHoles;
    let config = Configuration::ALL_ON.with(Addon::Xbigint);
    let program = preprocess_with_configuration(&elf, ETHEREUM_BLOCK_MEMORY, mode, config)?;
    let protected = program.admit_advice_elf(&elf)?;
    let backend = SourceTracerBackend::for_bytecode(&program.bytecode, mode)
        .with_program_end_limit(MemoryLayout::try_new(&program.memory_config)?.stack_end)
        .with_protected_words(protected);
    let source = JoltProgram::from_elf_bytes_with_profile(elf, config.source_profile().base_isa());
    let inputs = TraceInputs::new(
        Vec::new(),
        postcard::to_stdvec(&fs::read(input)?)?,
        Vec::new(),
        program.memory_config,
    );
    let output = backend.xmem_census(&source, inputs)?;
    let mut expected = fs::read(expected)?;
    if expected.len() != 72 {
        return Err("expected the 72-byte block result".into());
    }
    expected.extend_from_slice(&[0; 8]);
    if output.device.panic || output.device.outputs != expected {
        return Err("guest failed or produced the wrong block result".into());
    }
    writeln!(
        io::stdout().lock(),
        "rows={} copies={} swaps={}",
        output.dimensions.trace_length,
        output.trace.copies,
        output.trace.swaps
    )?;
    Ok(())
}
