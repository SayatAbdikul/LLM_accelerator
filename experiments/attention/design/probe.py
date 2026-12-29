"""Small transfer, prompt and query-key measurements using the isolated Verilator build."""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software"))
from taccel.assembler.assembler import ProgramBinary
from taccel.isa.encoding import encode
from taccel.isa.instructions import (
    ConfigTileInsn,
    HaltInsn,
    LoadInsn,
    MatmulInsn,
    SetAddrHiInsn,
    SetAddrLoInsn,
    StoreInsn,
    SyncInsn,
)

BASE = 4096


def transfer(address, beats, buf, *, dst=0, transpose=0, store=False):
    extra = (
        {}
        if store
        else {
            "transpose": int(bool(transpose)),
            "cols_log2": {0: 0, 16: 0, 32: 1, 64: 2}[transpose],
        }
    )
    op = StoreInsn if store else LoadInsn
    return [
        SetAddrLoInsn(addr_reg=3, imm28=address),
        SetAddrHiInsn(addr_reg=3),
        op(buf_id=buf, sram_off=dst, addr_reg=3, xfer_len=beats, **extra),
        SyncInsn(resource_mask=1),
    ]


def launch(runner, ops, data, interval, output=None):
    ops = [*ops, HaltInsn()]
    program = ProgramBinary(
        instructions=b"".join(map(encode, ops)),
        data=bytes(data),
        data_base=BASE,
        insn_count=len(ops),
    )
    with TemporaryDirectory() as folder:
        d = Path(folder)
        cmd = [
            str(runner),
            "--program",
            "p",
            "--max-cycles",
            "500000",
            "--fast-beats",
            "--beat-interval",
            str(interval),
            "--json-out",
            "report.json",
        ]
        if output:
            addr, ref = output
            cmd += [
                "--dram-dump-offset",
                str(addr),
                "--dram-dump-size",
                str(len(ref)),
                "--dram-dump-out",
                "out",
            ]
        (d / "p").write_bytes(program.to_bytes())
        cp = subprocess.run(
            cmd, cwd=d, capture_output=True, text=True, timeout=75, check=False
        )
        if cp.returncode:
            raise RuntimeError((cp.stdout[-500:], cp.stderr[-500:]))
        s = json.loads((d / "report.json").read_text())
        if output and (d / "out").read_bytes() != ref:
            raise ValueError("score readback mismatch")
    assert s["status"] == "halted" and not any(
        s.get(k)
        for k in [
            "fault",
            "timeout",
            "parse_error",
            "violations",
            "forbidden_overlap_violation",
        ]
    )
    assert s["configuration"] == {
        "sfu_synth_mode": 1,
        "helper_synth_mode": 1,
        "fetch_buffer_enabled": True,
    }
    assert not s["port_a"]["sys_lost"]
    dma = s["dma"]
    return {
        "cycles": s["cycles"],
        "interval": interval,
        "wait_dma": s["sync_wait_cycles"]["dma"],
        "read_beats": dma["read_beat_count"],
        "bursts": dma["read_burst_count"],
        "write_beats": dma["write_beat_count"],
        "wait_array": s["sync_wait_cycles"]["systolic"],
        "busy": s["busy_cycles"]["systolic"],
        "phases": s["systolic_phases"],
        "fetch_stall": s["fetch_ar_stall_cycles"],
        "markers": cp.stdout.count("PILOT_ROWS "),
    }


def load_case(runner, n, width, interval, offset=0):
    result = launch(
        runner,
        transfer(BASE + offset, n, 1, transpose=width),
        bytes(n * 16 + offset),
        interval,
    )
    return dict(kind="load", beats=n, transpose=width, offset=offset, **result)


def kernel(runner, g, n, d, active, interval, *, prompt=False):
    # Measure one serialized, padded microprogram including input staging and score readback.
    assert 1 <= g <= 16 and n % 16 == 0 and d in (16, 32, 64) and g * n * d <= 262144
    assert not prompt or (g == 1 and not active)
    rng = Random(n * 1000 + g * 10 + d)
    live = 16 if prompt else g
    rows = live if active else 16
    q = [[rng.randint(-64, 63) for _ in range(d)] for _ in range(live)]
    k = [[[rng.randint(-64, 63) for _ in range(d)] for _ in range(n)] for _ in range(g)]
    data = bytearray(rows * g * d)
    for r, row in enumerate(q):
        h = 0 if prompt else r
        pos = (r * g + h) * d
        data[pos : pos + d] = bytes(x % 256 for x in row)
    ops = transfer(BASE, len(data) // 16, 0)
    for h, keys in enumerate(k):
        ops += transfer(
            BASE + len(data), n * d // 16, 1, dst=h * n * d // 16, transpose=d
        )
        data.extend(x % 256 for key in keys for x in key)
    ops.extend(
        [
            ConfigTileInsn(M=0, N=n // 16 - 1, K=g * d // 16 - 1),
            MatmulInsn(src1_buf=0, src2_buf=1, dst_buf=2, sreg=rows % 16),
            SyncInsn(resource_mask=2),
        ]
    )
    ref = b"".join(
        struct.pack("<i", sum(x * y for x, y in zip(row, key)))
        for r, row in enumerate(q)
        for key in k[0 if prompt else r]
    )
    addr = BASE + len(data)
    ops += transfer(addr, len(ref) // 16, 2, store=True)
    data.extend(bytes(len(ref)))
    s = launch(runner, ops, data, interval, (addr, ref))
    assert s["markers"] == int(active and rows < 16)
    return dict(
        kind="prompt" if prompt else "query",
        group=g,
        keys=n,
        width=d,
        active=active,
        scores=live * n,
        score_hash=hashlib.sha256(ref).hexdigest(),
        **s,
    )


def campaign(runner, path):
    if not __debug__:
        raise ValueError("Requires assertions.")
    runner = runner.resolve()
    report = {
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "cases": [],
    }
    if path.exists():
        raise FileExistsError(path)

    def add(row):
        report["cases"].append(row)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(path)

    for interval in (1, 2, 3, 4):
        for b, w, off in (
            (16, 0, 0),
            (64, 0, 0),
            (64, 64, 0),
            (512, 0, 0),
            (48, 0, 3968),
            (240, 16, 0),
            (96, 32, 0),
            (192, 64, 0),
            (320, 0, 2048),
            (512, 64, 0),
        ):
            add(load_case(runner, b, w, interval, off))
    print("40 transfer cases completed", flush=True)
    for g, n, d, interval in [
        (1, 16, 16, 1),
        (2, 32, 32, 1),
        (4, 64, 16, 1),
        (3, 80, 32, 2),
        (5, 96, 64, 1),
        (1, 112, 64, 3),
        (4, 128, 64, 4),
        (7, 144, 16, 1),
        (8, 256, 64, 1),
        (4, 512, 64, 1),
        (8, 512, 64, 1),
    ]:
        for active in (False, True):
            add(kernel(runner, g, n, d, active, interval))
        print("Verified full and active", g, n, d, interval, flush=True)
    for n, d, i in [(16, 16, 1), (64, 32, 2), (128, 64, 1), (256, 64, 4)]:
        add(kernel(runner, 1, n, d, False, i, prompt=True))
    report["passed"] = True
    path.write_text(json.dumps(report, indent=2) + "\n")
    print("All", len(report["cases"]), "cases passed")


def holdout(runner, path):
    """Write predictions to disk before launching any held-out program."""
    import model

    if not __debug__:
        raise ValueError("Requires assertions.")
    if path.exists():
        raise FileExistsError(path)
    runner = runner.resolve()
    designs = [
        {"kind": "load", "beats": b, "transpose": t, "offset": o, "interval": i}
        for i in (1, 2, 3, 4)
        for b, t, o in [
            (7, 0, 0),
            (257, 0, 0),
            (513, 0, 4080),
            (192, 16, 4000),
            (352, 32, 96),
            (640, 64, 128),
        ]
    ]
    for g, n, d, i in [
        (1, 48, 16, 2),
        (3, 48, 16, 4),
        (6, 160, 32, 1),
        (9, 208, 16, 3),
        (11, 240, 64, 1),
        (6, 272, 64, 2),
        (7, 528, 64, 1),
        (3, 752, 32, 1),
    ]:
        for active in (False, True):
            designs.append(
                {
                    "kind": "query",
                    "group": g,
                    "keys": n,
                    "width": d,
                    "active": active,
                    "interval": i,
                }
            )
    designs.extend(
        {
            "kind": "prompt",
            "group": 1,
            "keys": n,
            "width": d,
            "active": False,
            "interval": i,
        }
        for n, d, i in [(32, 16, 4), (80, 64, 2), (240, 32, 1), (528, 64, 1)]
    )
    frozen = [{"case": c, "expected": model.predict_probe(c)} for c in designs]
    report = {
        "model_sha256": hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
        "predictions": frozen,
        "cases": [],
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    for c in designs:
        if c["kind"] == "load":
            row = load_case(
                runner, c["beats"], c["transpose"], c["interval"], c["offset"]
            )
        else:
            row = kernel(
                runner,
                c["group"],
                c["keys"],
                c["width"],
                c["active"],
                c["interval"],
                prompt=c["kind"] == "prompt",
            )
        report["cases"].append(row)
        if len(report["cases"]) % 4 == 0:
            path.write_text(json.dumps(report, indent=2) + "\n")
            print("Cases", len(report["cases"]), flush=True)
    report["passed"] = True
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--holdout", action="store_true")
    a = p.parse_args()
    (holdout if a.holdout else campaign)(a.runner, a.report)
