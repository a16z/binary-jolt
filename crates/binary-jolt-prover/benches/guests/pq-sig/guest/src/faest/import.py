"""Import published FAEST v3 tables, field constants, and known-answer fixtures from faest-ref.

Run with a local checkout of https://github.com/faest-sign/faest-ref as argv[1].
Upstream revisions:
- v3.1.1 (33f1f7c8c106cddc7a495e7bb49f0ea118b18061)
- v3.0.0 (ebefcbd8adda5faf447ef3dba5103794d17b4281)

Outputs:
- ../../tests/fixtures/faest/<set> (128s, 128f, 192s, 192f, 256s, 256f, em128s, em128f, em192s,
  em192f, em256s, em256f): `pk`, `message`, and `signature` from `tests/faest_tvs.hpp` at v3.1.1.
- ../../tests/fixtures/faest/<set>-v3.0.0: same fields from `tests/faest_tvs.hpp` at v3.0.0.
- <name>.bin (128s, 128f, 192s, 192f, em192s, em192f, 256s, 256f):
  - `W_CRT`, `W_TREE`, `W_GATE`, `G`, and `TREE_MODULI` from
    `tables/pregenerated/tables_<ref_name>.h` at v3.0.0 (em128s, em128f, em256s, and em256f share
    the 128s, 128f, 256s, and 256f tables).
  - `bf{128,192,256}_alpha` from `fields_constants.c` at v3.1.1.
  - `bf_c_bytes` (`ZETA`) from `faest_aes.c.in` at v3.1.1.
"""
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent


def read(tag, path):
    return subprocess.check_output(
        ["git", "-C", sys.argv[1], "show", f"{tag}:{path}"], text=True
    )


def values(text, name):
    body = re.search(r"\b" + name + r"\b[^;{]*\{(.*?)\};", text, re.S)[1]
    return [int(x, 16) for x in re.findall(r"0x[\da-fA-F]+", body)]


def export_fixtures(name, ref_name):
    for tag, suffix in [("v3.1.1", ""), ("v3.0.0", "-v3.0.0")]:
        kat = read(tag, "tests/faest_tvs.hpp")
        section = kat.split(f"namespace faest_{ref_name} {{")[1].split("} // namespace")[0]
        fixture = values(section, "pk") + values(kat, "message") + values(section, "signature")
        (here.parent.parent / "tests/fixtures/faest" / (name + suffix)).write_bytes(bytes(fixture))


def export_tables(name, ref_name, bits):
    tables = read("v3.0.0", f"tables/pregenerated/tables_{ref_name}.h")
    prefix = f"FAEST_{ref_name.upper()}"
    get = lambda key: values(tables, f"{prefix}_{key}")
    words = bits // 64
    gates = len(get("G")) // words
    live = int(re.search(r"NDELTA_BITS (\d+)", tables)[1])
    output = bytearray()
    for key, width in [("W_CRT", live), ("W_TREE", live), ("W_GATE", gates)]:
        rows = get(key)
        stride = (width + 63) // 64
        assert len(rows) == bits * stride
        for i in range(width):
            col = sum(((rows[j * stride + i // 64] >> (i % 64)) & 1) << j for j in range(bits))
            output.extend(col.to_bytes(bits // 8, "little"))
    for x in get("G") + get("TREE_MODULI"):
        output.extend(x.to_bytes(8, "little"))
    output.extend(values(read("v3.1.1", "fields_constants.c"), f"bf{bits}_alpha"))
    constants = read("v3.1.1", "faest_aes.c.in").split(f"bf_c_bytes[9][BF{bits}_NUM_BYTES]")[1]
    output.extend(values("zeta" + constants, "zeta"))
    (here / f"{name}.bin").write_bytes(output)


for name, ref_name in [
    ("128s", "128s"),
    ("128f", "128f"),
    ("192s", "192s"),
    ("192f", "192f"),
    ("256s", "256s"),
    ("256f", "256f"),
    ("em128s", "em_128s"),
    ("em128f", "em_128f"),
    ("em192s", "em_192s"),
    ("em192f", "em_192f"),
    ("em256s", "em_256s"),
    ("em256f", "em_256f"),
]:
    export_fixtures(name, ref_name)

for name, ref_name, bits in [
    ("128s", "128s", 128),
    ("128f", "128f", 128),
    ("192s", "192s", 192),
    ("192f", "192f", 192),
    ("em192s", "em_192s", 192),
    ("em192f", "em_192f", 192),
    ("256s", "256s", 256),
    ("256f", "256f", 256),
]:
    export_tables(name, ref_name, bits)
