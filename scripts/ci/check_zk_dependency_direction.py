#!/usr/bin/env python3
"""Check that dependencies between the ZK crates and the rest of the workspace point one way.

The check fails when
  (a) a workspace crate outside the ZK crates depends on a ZK crate on a normal, build or dev edge,
  (b) a ZK crate depends directly on a workspace crate or jolt crate outside its allowed list, or
  (c) the normal and build graph of binary-jolt-zk-verifier reaches a prover-side crate,
and prints each edge that breaks a rule. It reads `cargo metadata` from the workspace root.
"""

import json
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[2]
JOLT_SOURCE = "git+https://github.com/a16z/jolt?branch=extension-points#"

# The direct project dependencies each ZK crate may have, on any edge kind.
ALLOWED = {
    "binary-jolt-zk-common": {"binary-jolt-arith", "binary-jolt-transcript", "jolt-field", "jolt-zk"},
    "binary-jolt-zk-verifier": {"binary-jolt-zk-common", "binary-jolt-verifier"},
    "binary-jolt-zk-prover": {
        "binary-jolt-zk-common", "binary-jolt-zk-verifier", "binary-jolt-prover", "binary-jolt-pcs",
    },
}
VERIFIER = "binary-jolt-zk-verifier"
PROVER_SIDE = {"binary-jolt-prover", "binary-jolt-pcs", "binary-jolt-cuda", "binary-jolt-kernels"}


def edge_kinds(dep: dict) -> set[str]:
    return {kind["kind"] or "normal" for kind in dep["dep_kinds"]}


def violations(meta: dict) -> list[str]:
    names = {package["id"]: package["name"] for package in meta["packages"]}
    members = set(meta["workspace_members"])
    project = {
        package["id"] for package in meta["packages"]
        if package["id"] in members or (package["source"] or "").startswith(JOLT_SOURCE)
    }
    nodes = {node["id"]: node["deps"] for node in meta["resolve"]["nodes"]}
    found = []
    for package in sorted(members, key=names.__getitem__):
        name = names[package]
        for dep in nodes[package]:
            target = names[dep["pkg"]]
            kinds = ", ".join(sorted(edge_kinds(dep)))
            if name not in ALLOWED and target in ALLOWED:
                found.append(f"(a) {name} -> {target} [{kinds}]: no existing crate may depend on a ZK crate")
            if name in ALLOWED and dep["pkg"] in project and target not in ALLOWED[name]:
                found.append(f"(b) {name} -> {target} [{kinds}]: not an allowed direct dependency of {name}")
    root = next(package for package in members if names[package] == VERIFIER)
    parent = {root: None}
    pending = [root]
    while pending:
        package = pending.pop()
        for dep in nodes[package]:
            if edge_kinds(dep) <= {"dev"} or dep["pkg"] in parent:
                continue
            parent[dep["pkg"]] = package
            pending.append(dep["pkg"])
            if names[dep["pkg"]] in PROVER_SIDE:
                path = [dep["pkg"]]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                chain = " -> ".join(names[step] for step in reversed(path))
                found.append(f"(c) {chain}: {VERIFIER} must not reach {names[dep['pkg']]}")
    return found


def main() -> int:
    output = subprocess.run(
        ["cargo", "metadata", "--locked", "--all-features", "--format-version", "1"],
        cwd=WORKSPACE, check=True, stdout=subprocess.PIPE,
    ).stdout
    meta = json.loads(output)
    missing = set(ALLOWED) - {package["name"] for package in meta["packages"]}
    if missing:
        print(f"missing ZK crates: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    found = violations(meta)
    for line in found:
        print(line, file=sys.stderr)
    if found:
        return 1
    print("OK: no workspace crate depends on a ZK crate, ZK crates keep their allowed dependencies, "
          f"and {VERIFIER} reaches no prover-side crate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
