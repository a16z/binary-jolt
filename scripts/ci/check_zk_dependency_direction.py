#!/usr/bin/env python3
"""Check that dependencies between the ZK crates and the rest of the workspace point one way.

The check fails when
  (a) a workspace crate outside the ZK crates depends on a ZK crate on a normal, build or dev edge,
      except an optional normal dependency of a crate in OPTIONAL_ZK on one of its named ZK crates
      that the named feature enables and no other feature, default included, enables or reaches,
      checked under each declaration's dependency key; a weak `key?/feature` reference enables nothing,
  (b) a ZK crate depends directly on a project crate outside its allowed list, where project crates
      are the jolt crates and every path package under the workspace root, members or not, or
  (c) the normal and build graph of binary-jolt-zk-verifier reaches a prover-side crate,
and prints each edge that breaks a rule. It reads `cargo metadata` from the workspace root.
"""

from pathlib import Path
import sys

from resolved_workspace import JOLT_SOURCE, metadata

# The direct project dependencies each ZK crate may have, on any edge kind.
ALLOWED = {
    "binary-jolt-zk-common": {
        "binary-jolt-arith", "binary-jolt-transcript", "binary-jolt-verifier", "jolt-field", "jolt-zk",
    },
    "binary-jolt-zk-verifier": {
        "binary-jolt-zk-common", "binary-jolt-verifier", "binary-jolt-arith", "binary-jolt-integer", "common",
    },
    "binary-jolt-zk-prover": {
        "binary-jolt-zk-common", "binary-jolt-zk-verifier", "binary-jolt-prover", "binary-jolt-pcs",
        "binary-jolt-verifier", "binary-jolt-arith", "binary-jolt-integer", "jolt-field",
    },
    "binary-jolt-zk-tests": {
        "binary-jolt-zk-common", "binary-jolt-zk-verifier", "binary-jolt-zk-prover", "binary-jolt-prover",
        "binary-jolt-verifier", "binary-jolt-pcs", "binary-jolt-trace", "binary-jolt-isa", "tracer",
        "jolt-field", "jolt-verifier", "binary-jolt-arith", "common",
    },
}
VERIFIER = "binary-jolt-zk-verifier"
PROVER_SIDE = {"binary-jolt-prover", "binary-jolt-pcs", "binary-jolt-cuda", "binary-jolt-kernels"}
# The benchmark pairs ZK proofs with their clear runs in one executable behind its `zk` feature.
OPTIONAL_ZK = {"binary-jolt-bench-prod": ("zk", {"binary-jolt-zk-prover", "binary-jolt-zk-verifier"})}


def optional_zk(package: dict, target: str) -> bool:
    """Whether `target` is an OPTIONAL_ZK target of `package` on optional normal edges that only its feature enables."""
    feature, targets = OPTIONAL_ZK.get(package["name"], (None, set()))
    if target not in targets:
        return False
    features = package["features"]

    def enables(name: str, key: str) -> bool:
        seen, pending = set(), [name]
        while pending:
            if (item := pending.pop()) not in seen:
                seen.add(item)
                pending.extend(features.get(item, []))
        return any(i in (key, f"dep:{key}") or i.startswith(f"{key}/") for i in seen)

    # Features name a dependency by its key, so each declaration is checked under its own key.
    declared = [dep for dep in package["dependencies"] if dep["name"] == target]
    return bool(declared) and all(
        dep["optional"] and dep["kind"] is None
        and {name for name in features if enables(name, dep.get("rename") or dep["name"])} == {feature}
        for dep in declared)


def edge_kinds(dep: dict) -> set[str]:
    return {kind["kind"] or "normal" for kind in dep["dep_kinds"]}


def violations(meta: dict) -> list[str]:
    names = {package["id"]: package["name"] for package in meta["packages"]}
    packages = {package["id"]: package for package in meta["packages"]}
    members = set(meta["workspace_members"])
    root = Path(meta["workspace_root"])
    project = {
        package["id"] for package in meta["packages"]
        if (package["source"] or "").startswith(JOLT_SOURCE)
        or (package["source"] is None and Path(package["manifest_path"]).is_relative_to(root))
    }
    nodes = {node["id"]: node["deps"] for node in meta["resolve"]["nodes"]}
    found = []
    for package in sorted(members, key=names.__getitem__):
        name = names[package]
        for dep in nodes[package]:
            target = names[dep["pkg"]]
            kinds = ", ".join(sorted(edge_kinds(dep)))
            if name not in ALLOWED and target in ALLOWED and not optional_zk(packages[package], target):
                found.append(f"(a) {name} -> {target} [{kinds}]: no existing crate may depend on a ZK crate")
            if name in ALLOWED and dep["pkg"] in project and target not in ALLOWED[name]:
                found.append(f"(b) {name} -> {target} [{kinds}]: not an allowed direct dependency of {name}")
    start = next(package for package in members if names[package] == VERIFIER)
    parent = {start: None}
    pending = [start]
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
    meta = metadata()
    missing = set(ALLOWED) - {package["name"] for package in meta["packages"]}
    if missing:
        print(f"missing ZK crates: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    found = violations(meta)
    for line in found:
        print(line, file=sys.stderr)
    if found:
        return 1
    print("OK: no workspace crate depends on a ZK crate outside OPTIONAL_ZK, ZK crates keep their allowed dependencies, "
          f"and {VERIFIER} reaches no prover-side crate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
