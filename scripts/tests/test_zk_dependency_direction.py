from pathlib import Path
import sys
import unittest

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "scripts/ci"))

import check_zk_dependency_direction as direction  # noqa: E402

GUEST = "keccak-rv-verifier-guest"
BENCH = "binary-jolt-bench-prod"
ZK = ["binary-jolt-zk-prover", "binary-jolt-zk-verifier"]


def metadata(edges: dict[str, list[tuple[str, str | None]]], features: dict[str, list[str]] | None = None) -> dict:
    members = [*direction.ALLOWED, "binary-jolt-verifier", BENCH]
    packages = [{"id": name, "name": name, "source": None, "features": features or {},
                 "dependencies": [{"name": target, "optional": True, "kind": kind} for target, kind in edges.get(name, [])],
                 "manifest_path": f"/repo/crates/{name}/Cargo.toml"} for name in members]
    packages.append({"id": GUEST, "name": GUEST, "source": None,
                     "manifest_path": "/repo/crates/binary-jolt-keccak/rv-census/guest/Cargo.toml"})
    nodes = [{"id": package["id"], "deps": [{"pkg": target, "dep_kinds": [{"kind": kind}]}
                                            for target, kind in edges.get(package["id"], [])]}
             for package in packages]
    return {"workspace_root": "/repo", "workspace_members": members, "packages": packages,
            "resolve": {"nodes": nodes}}


class ZkDependencyDirectionTests(unittest.TestCase):
    # keep: (b) a local package outside the workspace members escaped the allowed-dependency rule.
    def test_excluded_local_package_is_a_project_crate(self) -> None:
        self.assertEqual(direction.violations(metadata({})), [])
        for crate, kind, label in (("binary-jolt-zk-prover", None, "normal"),
                                   ("binary-jolt-zk-verifier", "dev", "dev")):
            with self.subTest(crate=crate, kind=label):
                self.assertEqual(direction.violations(metadata({crate: [(GUEST, kind)]})), [
                    f"(b) {crate} -> {GUEST} [{label}]: not an allowed direct dependency of {crate}",
                ])

    # keep: (b) the benchmark exception accepted any ZK target and features that reach `zk`.
    def test_benchmark_exception_covers_only_its_feature_and_targets(self) -> None:
        zk = ["test-utils", *(f"dep:{crate}" for crate in ZK)]
        self.assertEqual(direction.violations(metadata({BENCH: [(c, None) for c in ZK]}, {"zk": zk, "test-utils": [f"{ZK[1]}?/test-utils"]})), [])
        common = "binary-jolt-zk-common"
        self.assertEqual(direction.violations(metadata(
            {BENCH: [(c, None) for c in [*ZK, common]]}, {"zk": [*zk, f"dep:{common}"], "test-utils": []})), [
            f"(a) {BENCH} -> {common} [normal]: no existing crate may depend on a ZK crate"])
        self.assertEqual(direction.violations(metadata(
            {BENCH: [(c, None) for c in ZK]}, {"zk": zk, "test-utils": [], "trace-timing": ["zk"]})), [
            f"(a) {BENCH} -> {crate} [normal]: no existing crate may depend on a ZK crate" for crate in ZK])
        renamed = metadata({BENCH: [(c, None) for c in ZK]}, {"zk": zk, "test-utils": [], "default": ["dep:current"]})
        bench = next(package for package in renamed["packages"] if package["name"] == BENCH)
        bench["dependencies"].append({"name": ZK[1], "rename": "current", "optional": True, "kind": None})
        self.assertEqual(direction.violations(renamed), [
            f"(a) {BENCH} -> {ZK[1]} [normal]: no existing crate may depend on a ZK crate"])


if __name__ == "__main__":
    unittest.main()
