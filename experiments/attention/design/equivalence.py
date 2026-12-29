"""Replay a subset of the standalone test vectors through the chained array."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import gemv
import probe


def replay(runner, case, active):
    d, n = case["width"], case["keys"]
    text = io.StringIO()
    rebuilt = gemv.write_case(text, d, n, case["pattern"])
    if rebuilt["score_hash"] != case["score_hash"] or case["error"]:
        raise ValueError("Unverified reference")
    payload = b"".join(
        bytes.fromhex(row)[::-1] for row in text.getvalue().splitlines()[1:]
    )
    query, keys, ref = payload[:d], payload[d : d + n * d], payload[d + n * d :]
    if len(ref) != 4 * n or hashlib.sha256(ref).hexdigest() != case["score_hash"]:
        raise ValueError("Readback reference changed")
    rows = 1 if active else 16
    base = probe.BASE
    addr = base + rows * d + n * d
    ops = probe.transfer(base, rows * d // 16, 0)
    ops += probe.transfer(base + rows * d, n * d // 16, 1, transpose=d)
    ops.extend(
        [
            probe.ConfigTileInsn(M=0, N=n // 16 - 1, K=d // 16 - 1),
            probe.MatmulInsn(src1_buf=0, src2_buf=1, dst_buf=2, sreg=int(active)),
            probe.SyncInsn(resource_mask=2),
        ]
    )
    ops += probe.transfer(addr, n // 4, 2, store=True)
    # Padding is poison even for a full-row dispatch. Only row zero is consumed.
    data = query + b"\x53" * ((rows - 1) * d) + keys + bytes(4 * n)
    return probe.launch(runner, ops, data, 1, (addr, ref))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Requires assertions")
    isolated = json.loads((args.out / "gemv.json").read_text())
    for file, digest in isolated["files"].items():
        if hashlib.sha256((gemv.HERE / file).read_bytes()).hexdigest() != digest:
            raise ValueError("Re-run gemv.py with the current sources")
    checks = []
    for c in isolated["cases"]:
        if c["keys"] not in (16, 80, 512):
            continue
        full = replay(args.runner.resolve(), c, False)
        active = replay(args.runner.resolve(), c, True)
        checks.append(
            {
                "keys": c["keys"],
                "width": c["width"],
                "pattern": c["pattern"],
                "score_hash": c["score_hash"],
                "full_cycles": full["busy"],
                "active_cycles": active["busy"],
                "gemv_cycles": c["actual"],
            }
        )
    if len(checks) != 18:
        raise ValueError("Incomplete comparisons")
    report = {
        "cases": checks,
        "scores": sum(x["keys"] for x in checks),
        "runner_sha256": hashlib.sha256(args.runner.read_bytes()).hexdigest(),
    }
    (args.out / "equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        len(checks),
        "three-way cases,",
        report["scores"],
        "scores in each execution mode",
    )


if __name__ == "__main__":
    main()
