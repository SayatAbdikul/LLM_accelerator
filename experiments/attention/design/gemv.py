"""Verify the proposed 16-lane pipeline under a one-cycle, conflict-free memory contract."""

import argparse
import hashlib
import itertools
import json
import struct
import subprocess
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import model

HERE = Path(__file__).resolve().parent


def words(out, data):
    if len(data) % 16:
        raise ValueError("partial beat")
    for index in range(0, len(data), 16):
        print(data[index : index + 16][::-1].hex(), file=out)


def write_case(out, d, n, pattern):
    rng = Random(d * 100003 + n)
    if pattern == "random":
        q = [rng.randrange(-128, 128) for _ in range(d)]
        keys = [[rng.randrange(-128, 128) for _ in range(d)] for _ in range(n)]
    else:
        q = [-128] * d
        keys = [[(-128, 127, 0, -1)[j % 4]] * d for j in range(n)]
    print(d, n, file=out)
    words(out, bytes(x % 256 for x in q))
    words(out, bytes(x % 256 for row in keys for x in row))
    scores = b"".join(
        struct.pack("<i", sum(x * y for x, y in zip(q, row))) for row in keys
    )
    words(out, scores)
    c = model.resident("gemv", 1, n, d, 1)
    return {
        "width": d,
        "keys": n,
        "pattern": pattern,
        "expected": c["cycles"],
        "reads": c["w_reads"],
        "writes": c["writes"],
        "score_hash": hashlib.sha256(scores).hexdigest(),
    }


def measure():
    files = [HERE / "gemv_probe.sv", HERE / "gemv_tb.sv"]
    result = []
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with (folder / "cases.txt").open("w") as out:
            for d, n, pattern in itertools.product(
                [16, 32, 64],
                [16, 32, 80, 128, 240, 256, 512, 528, 768, 960],
                ["random", "extremes"],
            ):
                result.append(write_case(out, d, n, pattern))
        subprocess.run(
            ["iverilog", "-g2012", "-s", "gemv_tb", "-o", "probe", *files],
            check=True,
            cwd=folder,
            timeout=60,
        )
        raw = subprocess.check_output(
            ["vvp", "probe"], text=True, cwd=folder, timeout=120
        )
    records = [
        list(map(int, line.split()[1:]))
        for line in raw.splitlines()
        if line.startswith("MEASURE")
    ]
    if len(records) != len(result):
        raise ValueError("incomplete HDL run")
    for (d, n, cycles, reads, writes), r in zip(records, result):
        if (d, n, reads, writes) != (r["width"], r["keys"], r["reads"], r["writes"]):
            raise ValueError("inconsistent memory counts")
        r.update(actual=cycles, error=cycles - r["expected"])
    return {
        "cases": result,
        "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "scores": sum(row["keys"] for row in result),
        "max_error": max(abs(r["error"]) for r in result),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    res = measure()
    args.output.write_text(json.dumps(res, indent=2) + "\n")
    print(
        len(res["cases"]),
        "cases,",
        res["scores"],
        "INT32 scores, max absolute error",
        res["max_error"],
        "cycles",
    )
    if res["max_error"]:
        raise SystemExit("cycle-model mismatch")
