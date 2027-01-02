//! A trusted scout kit binds its CPU-derived key to the same ELF as the native
//! object. The checksum detects stale or damaged files. CUDA checks the root.

use binary_jolt_prover::prover::PinnedProgramKey;
use binary_jolt_tracer::{transpile::PrebuiltScoutManifest, BinaryJoltProgram};
use binary_jolt_verifier::{
    admission::{descriptor::DescriptorDigest, Admission},
    key::ProgramKey,
    whir::WhirBits,
};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

use crate::PipelineResult;

fn path(directory: &Path, descriptor: DescriptorDigest) -> PathBuf {
    directory.join(format!("key-{}.bin", hex::encode(descriptor.0)))
}

fn checksum(source: &BinaryJoltProgram, bytes: &[u8]) -> [u8; 32] {
    Sha256::new()
        .chain_update(source.elf_hash().as_bytes())
        .chain_update(bytes)
        .finalize()
        .into()
}

/// Package the canonical CPU key alongside the native scout for its ELF.
pub fn write_scout_key(
    directory: &Path,
    source: &BinaryJoltProgram,
    key: &ProgramKey<WhirBits>,
) -> PipelineResult<u64> {
    let bytes = key.to_bytes();
    let mut file = NamedTempFile::new_in(directory)?;
    file.write_all(&checksum(source, &bytes))?;
    file.write_all(&bytes)?;
    let _ = file.persist(path(directory, key.descriptor_digest()))?;
    Ok((32 + bytes.len()) as u64)
}

/// Read a builder-produced key from the same trusted directory as the native code.
pub fn read_scout_key(
    directory: &Path,
    source: &BinaryJoltProgram,
    admission: &Admission,
    supplied: Option<&[u8]>,
) -> PipelineResult<PinnedProgramKey> {
    let descriptor = admission.selected_row().digest();
    let file = path(directory, descriptor);
    let mut bytes = Vec::new();
    {
        let _read = tracing::info_span!("continuation.block.pre.key_read").entered();
        let _ = File::open(&file)
            .map_err(|error| format!("{}: {error}", file.display()))?
            .take(4097)
            .read_to_end(&mut bytes)?;
    }
    let (expected, payload) = bytes
        .split_first_chunk::<32>()
        .ok_or("truncated scout key")?;
    let actual = tracing::info_span!("continuation.block.pre.key_checksum")
        .in_scope(|| checksum(source, payload));
    if bytes.len() > 4096 || expected != &actual {
        return Err("scout key checksum disagrees with ELF or key".into());
    }
    if supplied.is_some_and(|key| key != payload) {
        return Err("node key disagrees with admitted ELF".into());
    }
    let digest = PrebuiltScoutManifest::trusted_program_digest(
        directory,
        source,
        admission.selected_row().fields().configuration,
    )?;
    let key =
        ProgramKey::from_bytes_descriptor(&(), descriptor, supplied.unwrap_or(payload), admission)?;
    Ok(PinnedProgramKey::new(key, digest)?)
}
