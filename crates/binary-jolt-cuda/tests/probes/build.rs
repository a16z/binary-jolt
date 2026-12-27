//! Compiles `cuda/probes.cu` into a dev-only static library when `cuda-probe` is enabled.

use std::env;
use std::env::VarError;
use std::error::Error;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;

const DEFAULT_GENCODE: &str = "-gencode=arch=compute_120,code=[sm_120,compute_120]";
const KNOWN: [(&str, &str); 3] = [
    ("sm_89", "-gencode=arch=compute_89,code=sm_89"),
    (
        "sm_100",
        "-gencode=arch=compute_100,code=[sm_100,compute_100]",
    ),
    ("sm_120", DEFAULT_GENCODE),
];

fn fail(message: String) -> Box<dyn Error> {
    format!("binary-jolt-cuda-test-probes: {message}").into()
}

fn targets(raw: Option<&str>) -> Result<Vec<&'static str>, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(vec![DEFAULT_GENCODE]);
    };
    let mut seen = Vec::new();
    let mut flags = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err("empty architecture entry in BINARY_JOLT_CUDA_ARCHS".into());
        }
        let Some(&(arch, flag)) = KNOWN.iter().find(|&&(known, _)| known == token) else {
            return Err(format!(
                "unknown CUDA architecture `{token}` in BINARY_JOLT_CUDA_ARCHS"
            ));
        };
        if seen.contains(&arch) {
            return Err(format!(
                "duplicate CUDA architecture `{arch}` in BINARY_JOLT_CUDA_ARCHS"
            ));
        }
        seen.push(arch);
        flags.push(flag);
    }
    Ok(flags)
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda/probes.cu");
    println!("cargo:rerun-if-changed=../../cuda/device/launch.cuh");
    println!("cargo:rerun-if-changed=../../cuda/f128.cuh");
    println!("cargo:rerun-if-env-changed=BINARY_JOLT_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=AR");

    if env::var_os("CARGO_FEATURE_CUDA_PROBE").is_none() {
        return Ok(());
    }
    let os = env::var("CARGO_CFG_TARGET_OS")?;
    if os != "linux" {
        return Err(fail(format!(
            "the `cuda-probe` feature supports Linux targets only, not {os}"
        )));
    }
    let archs_env = match env::var("BINARY_JOLT_CUDA_ARCHS") {
        Ok(value) => Some(value),
        Err(VarError::NotPresent) => None,
        Err(VarError::NotUnicode(_)) => {
            return Err(fail("BINARY_JOLT_CUDA_ARCHS must be valid UTF-8".into()));
        }
    };
    let flags = targets(archs_env.as_deref()).map_err(fail)?;
    let root = PathBuf::from(
        env::var_os("CUDA_HOME")
            .or_else(|| env::var_os("CUDA_PATH"))
            .unwrap_or_else(|| "/usr/local/cuda".into()),
    );
    let nvcc = root.join("bin/nvcc");
    if !nvcc.is_file() {
        return Err(fail(format!("no nvcc at {}", nvcc.display())));
    }
    let out = PathBuf::from(env::var("OUT_DIR")?);
    let object = out.join("device_probes.o");
    let compiled = Command::new(&nvcc)
        .args(["-c", "-O3", "-std=c++17", "-Xcompiler", "-fPIC"])
        .args(&flags)
        .args(["-I", "../../cuda", "-o"])
        .arg(&object)
        .arg("cuda/probes.cu")
        .output()?;
    if !compiled.status.success() {
        return Err(fail(format!(
            "nvcc failed on cuda/probes.cu:\n{}",
            String::from_utf8_lossy(&compiled.stderr)
        )));
    }

    let archive = out.join("libbinary_jolt_cuda_test_probes.a");
    match fs::remove_file(&archive) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let archiver = env::var_os("AR").unwrap_or_else(|| "ar".into());
    let archived = Command::new(&archiver)
        .arg("crs")
        .arg(&archive)
        .arg(&object)
        .output()?;
    if !archived.status.success() {
        return Err(fail(format!(
            "ar failed:\n{}",
            String::from_utf8_lossy(&archived.stderr)
        )));
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=binary_jolt_cuda_test_probes");
    let lib = root.join("lib64");
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    for system in ["stdc++", "dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib=dylib={system}");
    }
    Ok(())
}
