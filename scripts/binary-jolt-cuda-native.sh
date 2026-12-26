#!/usr/bin/env bash
# Build and run the binary-jolt-cuda device test archive.
#
#   build <out-dir>                 Archive device tests and write manifest.json.
#   run <out-dir> [-- <args>...]    Run the archive on a GPU host without compiling.
#
# Environment for `run`:
#   NATIVE_GPU                  GPU index for nvidia-smi (default: 0).
#   NATIVE_RUN_IGNORED          Passed to nextest --run-ignored (default: only).
#   NATIVE_TEST_THREADS         Threads for plain runs (default: 4).
#   NATIVE_SANITIZERS           Space/comma-separated Compute Sanitizer tools
#                               (memcheck, racecheck, initcheck, synccheck).
#                               When unset or empty, runs the plain suite.
#   NATIVE_SANITIZER_THREADS    Threads per sanitizer run (default: 1).
set -euo pipefail

fail() { echo "ERROR: $*" >&2; exit 1; }
usage() { fail "usage: $0 build <out-dir> | $0 run <out-dir> [-- <nextest args>...]"; }

[[ $# -ge 2 && ( $1 == build || $1 == run ) ]] || usage
mode=$1
out_dir=$2
shift 2

[[ $(uname -s) == Linux ]] || fail 'native CUDA runner requires Linux'

if [[ $mode == build ]]; then
    [[ $# == 0 ]] || usage
    checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
    out=$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$out_dir")
    [[ $out != "$checkout" && $out != "$checkout/"* ]] || fail 'archive output must be outside the checkout'
    for file in cuda.tar.zst manifest.json nextest.toml; do
        [[ ! -e $out/$file ]] || fail "output already exists: $out/$file"
    done

    if [[ -n ${CUDA_HOME:-} ]]; then
        nvcc="$CUDA_HOME/bin/nvcc"
    elif [[ -x /usr/local/cuda-13.4/bin/nvcc ]]; then
        export CUDA_HOME=/usr/local/cuda-13.4
        nvcc="$CUDA_HOME/bin/nvcc"
    elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
        export CUDA_HOME=/usr/local/cuda
        nvcc="$CUDA_HOME/bin/nvcc"
    elif nvcc=$(command -v nvcc 2>/dev/null); then
        export CUDA_HOME
        CUDA_HOME=$(cd "$(dirname "$nvcc")/.." && pwd -P)
    else
        fail 'nvcc not found; set CUDA_HOME or add nvcc to PATH'
    fi
    [[ -x $nvcc ]] || fail "nvcc is not executable: $nvcc"
    toolkit=$("$nvcc" --version)
    rustc_version=$(rustc -vV)
    commit=$(git -C "$checkout" rev-parse HEAD)

    mkdir -p "$out"
    (
        cd "$checkout"
        cargo nextest archive \
            --cargo-profile "${NATIVE_CARGO_PROFILE:-ci}" \
            --locked \
            --profile default \
            -p binary-jolt-cuda \
            --features cuda,test-utils \
            --archive-file "$out/cuda.tar.zst"
    )
    cp "$checkout/.config/nextest.toml" "$out/nextest.toml"
    python3 - "$out/manifest.json" "$commit" "$toolkit" "$rustc_version" <<'PY'
import json
from pathlib import Path
import sys

manifest = {
    "archive": "cuda.tar.zst",
    "commit": sys.argv[2],
    "toolkit": sys.argv[3],
    "rustc": sys.argv[4],
}
with Path(sys.argv[1]).open("x") as output:
    json.dump(manifest, output, indent=2)
    output.write("\n")
PY
    printf 'CUDA test archive ready: %s (commit %s)\n' "$out" "$commit"
    exit 0
fi

if [[ ${1:-} == -- ]]; then
    shift
fi

[[ -d $out_dir ]] || fail "archive directory does not exist: $out_dir"
out=$(cd "$out_dir" && pwd -P)
[[ -f $out/cuda.tar.zst ]] || fail "missing archive: $out/cuda.tar.zst"
[[ -f $out/manifest.json ]] || fail "missing manifest: $out/manifest.json"

test_threads=${NATIVE_TEST_THREADS:-4}
[[ $test_threads =~ ^[1-9][0-9]*$ ]] || fail 'NATIVE_TEST_THREADS must be a positive integer'
sanitizer_threads=${NATIVE_SANITIZER_THREADS:-1}
[[ $sanitizer_threads =~ ^[1-9][0-9]*$ ]] || fail 'NATIVE_SANITIZER_THREADS must be a positive integer'
run_ignored=${NATIVE_RUN_IGNORED:-only}

if command -v cargo-nextest >/dev/null 2>&1; then
    nextest=(cargo-nextest nextest)
elif command -v cargo >/dev/null 2>&1; then
    nextest=(cargo nextest)
else
    fail 'cargo-nextest or cargo nextest is required'
fi

sanitizers=()
raw_sanitizers=${NATIVE_SANITIZERS:-}
raw_sanitizers=${raw_sanitizers//,/ }
if [[ -n ${raw_sanitizers//[[:space:]]/} ]]; then
    read -r -a sanitizers <<< "$raw_sanitizers"
    for tool in "${sanitizers[@]}"; do
        case $tool in
            memcheck|racecheck|initcheck|synccheck) ;;
            *) fail "unknown Compute Sanitizer tool: $tool (expected memcheck, racecheck, initcheck, or synccheck)" ;;
        esac
    done
fi

printf 'Archive manifest (%s/manifest.json):\n' "$out"
cat "$out/manifest.json"

device=${NATIVE_GPU:-0}
nvidia-smi -i "$device" --query-gpu=uuid,name,driver_version,compute_cap --format=csv
gpu_uuid=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader | tr -d ' \t\r')
[[ $gpu_uuid == GPU-* && $gpu_uuid != *$'\n'* ]] || fail "expected one GPU UUID from nvidia-smi (got: ${gpu_uuid:-empty})"
export CUDA_VISIBLE_DEVICES=$gpu_uuid

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/workspace"

common=(
    --archive-file "$out/cuda.tar.zst"
    --workspace-remap "$scratch/workspace"
    --profile default
    --run-ignored "$run_ignored"
    --no-tests=fail
    --retries 0
)

if [[ ${#sanitizers[@]} == 0 ]]; then
    unset NATIVE_SANITIZER
    config_args=()
    [[ ! -f $out/nextest.toml ]] || config_args=(--config-file "$out/nextest.toml")
    "${nextest[@]}" run "${common[@]}" ${config_args[@]+"${config_args[@]}"} \
        --test-threads "$test_threads" ${@+"$@"}
    exit 0
fi

if ! command -v compute-sanitizer >/dev/null 2>&1; then
    for candidate in "${CUDA_HOME:-}" /usr/local/cuda-13.4 /usr/local/cuda; do
        if [[ -n $candidate && -x $candidate/bin/compute-sanitizer ]]; then
            export PATH="$candidate/bin:$PATH"
            break
        fi
    done
fi
command -v compute-sanitizer >/dev/null 2>&1 || fail 'compute-sanitizer not found; add it to PATH or set CUDA_HOME'
compute-sanitizer --version

wrapper="$scratch/sanitizer-wrapper.sh"
cat > "$wrapper" <<'WRAPPER'
#!/usr/bin/env bash
set -euo pipefail
args=(--tool "$NATIVE_SANITIZER" --target-processes all --error-exitcode 86)
[[ $NATIVE_SANITIZER != memcheck ]] || args+=(--leak-check full)
exec compute-sanitizer "${args[@]}" "$@"
WRAPPER
chmod +x "$wrapper"

escaped_wrapper=${wrapper//\\/\\\\}
escaped_wrapper=${escaped_wrapper//\"/\\\"}
{
    printf 'experimental = ["wrapper-scripts"]\n'
    [[ ! -f $out/nextest.toml ]] || cat "$out/nextest.toml"
    printf '\n[scripts.wrapper.sanitizer]\ncommand = ["%s"]\ntarget-runner = "ignore"\n' "$escaped_wrapper"
    printf '\n[[profile.default.scripts]]\nfilter = "all()"\nrun-wrapper = "sanitizer"\n'
} > "$scratch/sanitizer.toml"

for tool in "${sanitizers[@]}"; do
    printf '\n=== Compute Sanitizer: %s ===\n' "$tool"
    NATIVE_SANITIZER="$tool" "${nextest[@]}" run "${common[@]}" \
        --config-file "$scratch/sanitizer.toml" \
        --test-threads "$sanitizer_threads" ${@+"$@"}
done
