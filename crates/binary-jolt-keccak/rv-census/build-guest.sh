#!/usr/bin/env bash
set -euo pipefail

# Invoke only through the workspace's serialized build runner. Host-native CPU
# flags and host linkers cannot be inherited by a RISC-V std build.
guest_dir="$(cd -- "$(dirname -- "$0")/guest" && pwd)"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS CARGO_BUILD_RUSTFLAGS
export RUSTUP_TOOLCHAIN=1.99.1
export RUSTC_BOOTSTRAP=1
export CARGO_INCREMENTAL=0
export CARGO_TARGET_RV64IM_CENSUS_LINKER=rust-lld
# The guest returns numeric status and keeps std's panic path for the MMIO
# panic flag. Detailed Rust diagnostics are only needed in the host build.
# Share generic verifier instances so the trap inventory has one layout per owner.
export RUSTFLAGS='--cfg getrandom_backend="custom" -C target-feature=-a,-c,-zca,-zaamo,-zalrsc -Zfmt-debug=none -Zlocation-detail=none -Zshare-generics=yes -Clink-arg=--icf=safe'
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$guest_dir/../../../../target/keccak-rv-guest}"

rust_source="$(rustc --print sysroot)/lib/rustlib/src/rust/library/std/Cargo.toml"
if [[ ! -f "$rust_source" ]]; then
  echo 'Install matching rust-src with: rustup component add rust-src --toolchain 1.99.1' >&2
  exit 1
fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
manifest="$guest_dir/Cargo.toml"
# Cargo takes the subcommand's -Z flags in place of any before the subcommand.
unstable=(-Zjson-target-spec)
# The node builder and the standalone corpus both select this binary.
for arg in "$@"; do
  if [[ "$arg" == node-rv-verifier-guest || "$arg" == --bin=node-rv-verifier-guest ]]; then
    export CARGO_PROFILE_RELEASE_TRIM_PATHS=all
    unstable+=(-Ztrim-paths)
    # Cargo hashes absolute paths for dependencies outside the workspace, before
    # rustc trims paths. Give them relative identities without making them members.
    ln -s "$(cd "$guest_dir/../../../.." && pwd -P)" "$scratch/repo"
    for file in Cargo.lock build.rs build_aggregator.rs link.ld src; do
      ln -s "$guest_dir/$file" "$scratch/$file"
    done
    sed -e '/^\[workspace\]$/a\
exclude = ["repo"]' \
      -e 's|path = "\.\.|path = "repo/crates/binary-jolt-keccak/rv-census|g' \
      "$manifest" > "$scratch/Cargo.toml"
    manifest="$scratch/Cargo.toml"
    export BINARY_JOLT_NODE_MANIFEST="$manifest"
    break
  fi
done
args=(--locked --manifest-path "$manifest" --target "$guest_dir/rv64im-census.json")

case "${1:-}" in
  --tree)
    shift
    cargo "${unstable[@]}" tree "${args[@]}" --color=never --edges normal --prefix none \
      --format '{p}|{f}' "$@"
    ;;
  --clippy)
    shift
    cargo clippy "${unstable[@]}" -Zbuild-std=std,panic_abort --release "${args[@]}" "$@" -- -D warnings
    ;;
  *)
    python3 -B "$guest_dir/../record-build.py" --check -- "$@"
    build=(cargo "${unstable[@]}" -Zbuild-std=std,panic_abort build --release "${args[@]}" "$@")
    messages="$scratch/messages"
    "${build[@]}" --message-format=json-render-diagnostics > "$messages"
    python3 -B "$guest_dir/../record-build.py" --guest "$guest_dir" \
        --target-spec "$guest_dir/rv64im-census.json" -- "$@" < "$messages"
    ;;
esac
