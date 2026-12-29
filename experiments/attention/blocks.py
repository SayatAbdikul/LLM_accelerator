"""Simulate small prepared programs one at a time. Commit only complete continuations."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

d = Path(__file__).resolve().parent
out = d / "results"
base = d / "scratch" / "prepared"
rtl = d / "scratch/src/rtl/verilator/build/run_program_synth/Vtaccel_top"


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(r):
    p = out / "tiny.partial"
    p.write_text(json.dumps(r, indent=2) + "\n")
    p.replace(out / "tiny.json")


sw = json.loads((out / "software.json").read_text())
assert __debug__ and sw["passed"] and sw["negative_control_changed_logits"]
digest = sha(rtl.read_bytes())
prior = out / "tiny.json"

r = (
    json.loads(prior.read_text())
    if prior.exists()
    else {**sw, "variants": {}, "job": "tiny", "runner_sha256": digest, "passed": False}
)
assert r["runner_sha256"] == digest and r["vocab_size"] == sw["vocab_size"]
r["passed"] = False


def run(name, row, prev):
    pos = row["position"]
    p = base / name / str(pos)
    raw = bytearray(p.with_suffix(".bin").read_bytes())
    lay = row["layout"]
    i = row["kv_start"]
    size = lay["kv_bytes"]
    if prev is not None:
        assert len(prev) == size and sha(prev) == row["input_kv"]
        assert raw[i : i + size] == prev
        raw[i : i + size] = prev  # The source is the previous hardware dump.
    elif pos == 0:
        assert row["input_kv"] == "empty" and not any(raw[i : i + size])
    else:
        assert pos == 62 and sha(raw[i : i + size]) == row["input_kv"]
    assert sha(raw) == row["program_sha256"] and len(raw) < 1500000
    assert shutil.disk_usage(d).free > 16_000_000
    with tempfile.TemporaryDirectory(dir=d / "scratch") as tmp:
        work = Path(tmp)
        (work / "program.bin").write_bytes(raw)
        cmd = [
            str(rtl),
            "--program",
            "program.bin",
            "--json-out",
            "runner.json",
            "--fast-beats",
            "--beat-interval",
            "1",
            "--max-cycles",
            "6000000",
            "--dram-dump-offset",
            str(lay["data_base"]),
            "--dram-dump-size",
            str(lay["data_bytes"]),
            "--dram-dump-out",
            "hw.bin",
        ]
        start = time.monotonic()
        cp = subprocess.run(
            cmd, cwd=work, capture_output=True, text=True, timeout=215, check=False
        )
        dt = time.monotonic() - start
        assert not cp.returncode, (cp.stdout[-1500:], cp.stderr[-500:])
        assert sha((work / "program.bin").read_bytes()) == row["program_sha256"]
        marks = list(map(int, re.findall(r"PILOT_ROWS (\d+)", cp.stdout)))
        assert marks == ([row["live"]] * row["calls"] if row["live"] else [])
        raw = (work / "hw.bin").read_bytes()
        s = json.loads((work / "runner.json").read_text())
    assert s["status"] == "halted" and not any(
        s.get(k)
        for k in [
            "timeout",
            "parse_error",
            "violations",
            "fault",
            "forbidden_overlap_violation",
        ]
    )
    assert not s["port_a"]["sys_lost"] and s["cycles"] > 0
    assert s["configuration"] == {
        "sfu_synth_mode": 1,
        "helper_synth_mode": 1,
        "fetch_buffer_enabled": True,
    }
    assert (
        len(raw) == lay["data_bytes"]
        and sha(raw[: lay["weights_bytes"]]) == row["weights_sha256"]
    )
    k = lay["kv_offset"]
    kv = raw[k : k + size]
    assert kv == p.with_suffix(".kv").read_bytes() and sha(kv) == row["kv"], (
        name,
        pos,
        "KV",
    )
    i = lay["logits_offset"]
    stride = lay["logits_row_bytes"]
    vals = b"".join(
        raw[i + j * stride : i + j * stride + lay["vocab_size"] * 2]
        for j in range(lay["rows"])
    )
    assert (
        vals == p.with_suffix(".logits").read_bytes() and sha(vals) == row["logits"]
    ), (name, pos, "logits")
    res = {
        k: row[k] for k in ("program_sha256", "input_kv", "logits", "kv", "position")
    }
    res.update(
        {
            k: s[k]
            for k in (
                "cycles",
                "dma",
                "busy_cycles",
                "systolic_phases",
                "configuration",
                "fetch_ar_stall_cycles",
                "sync_wait_cycles",
                "retired_instructions",
            )
        }
    )
    res.update(
        wall_time_s=dt,
        dram_sha256=sha(raw),
        marked_qk=len(marks),
        stored_rows=lay["rows"],
        tokens=lay["tokens"],
    )
    print(name, pos, res["cycles"], "exact", flush=True)
    return res, kv


def campaign(pairs_only=False):
    v = sw["variants"]
    primary = ["separate_full", "separate_live", "packed_full", "packed_live"]
    assert all(k in v for k in primary)

    def parts(name):
        rows = v[name]
        return [rows] if name.startswith("b1") else [rows[3:], rows[:3]]

    order = [
        (name, parts(name)[0])
        for name in primary
        + ["separate_skip_zero_live", "separate_skip_zero_full", "stock_full"]
    ]
    order += [(name, parts(name)[0]) for name in ["b1_full", "b1_prompt16"]]
    order += [
        (name, parts(name)[1])
        for name in primary
        + ["separate_skip_zero_live", "separate_skip_zero_full", "stock_full"]
    ]
    if pairs_only:
        order = order[:5]
    for name, block in order:
        rows = {x["position"]: x for x in r["variants"].get(name, [])}
        if all(s["position"] in rows for s in block):
            for s in block:
                was = rows[s["position"]]
                for field in ["input_kv", "program_sha256", "logits", "kv"]:
                    assert s[field] == was[field]
            continue
        prev = None
        for s in block:
            rows[s["position"]], prev = run(name, s, prev)
        r["variants"][name] = [rows[k] for k in sorted(rows)]
        save(r)
    r["passed"] = sum(map(len, r["variants"].values())) == 41
    assert pairs_only or r["passed"]
    save(r)


def short_clear():
    pair = json.loads((out / "trim-software.json").read_text())
    prev = None
    results = []
    for rec in pair:
        row, prev = run("packed_trim", rec, prev)
        match = next(
            v for v in r["variants"]["packed_live"] if v["position"] == row["position"]
        )
        assert row["busy_cycles"] == match["busy_cycles"]
        assert row["logits"] == match["logits"] and row["kv"] == match["kv"]
        assert match["dma"]["accepted_bytes"] - row["dma"]["accepted_bytes"] == 24576
        results.append(row)
    (out / "trim-hardware.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    assert sys.argv[1:] in (["pairs"], ["all"])
    campaign(sys.argv[1] == "pairs")
    short_clear()
