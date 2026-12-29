"""Small end-to-end attention experiment. Must run in a fresh isolated pilot tree."""

import gc
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from numpy_weights import make
from taccel.golden_model import simulator as gs
from taccel.isa.encoding import decode
from taccel.isa.opcodes import Opcode
from taccel.runtime.tiny_fixture import (
    build_stage3_tiny_decoder_bundle as compile_bundle,
)
from tools.optimization_matrix import Step, build_program, inspect_output

here = Path(__file__).resolve().parent
out = here / "results"
job = sys.argv[1]
assert __debug__ and job in ("software", "stock")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def program_hashes(t):
    b = t.build.bundle
    return list(map(sha, [b.prefill_instrs, b.decode_instrs, b.shared_data]))


def save(obj):
    tmp = out / (job + ".partial")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(out / (job + ".json"))


def build(mapping, active=False, batch=16, nozero=False):
    os.environ.update(
        PILOT_MAP=mapping,
        PILOT_ACTIVE=str(int(active)),
        PILOT_NO_SINGLE_ZERO=str(int(nozero)),
    )
    return compile_bundle(
        weights, smoke_decode_steps=63, batch=batch, calibration_scales={}
    )


weights = make()

if job == "stock":
    assert Path(gs.__file__).is_relative_to(Path.cwd())
    save({str(b): program_hashes(build("stock", batch=b)) for b in (1, 16)})
    print("Reference program hashes recorded.")
    sys.exit()
assert Path(gs.__file__).is_relative_to(here / "scratch/src")
stock = json.loads((out / "stock.json").read_text())
for b in (1, 16):
    assert program_hashes(build("stock", batch=b)) == stock[str(b)]
print("Unmodified batch 1 and 16 program and data hashes reproduced.", flush=True)


def step(b, p):
    return Step(f"s{p}", "prefill" if p == 0 else "decode", p, b, True)


def read(raw, lay, t):
    _, kv = inspect_output(raw, lay, t.build.bundle.shared_data)
    i = lay["logits_offset"]
    log = np.frombuffer(
        raw, dtype="<f2", offset=i, count=lay["rows"] * lay["logits_row_bytes"] // 2
    )
    log = log.reshape(lay["rows"], -1)[:, : lay["vocab_size"]]
    assert np.isfinite(log).all() and np.any(log) and any(kv)
    if lay["rows"] > 1:
        assert len({row.tobytes() for row in log}) == lay["rows"]
    return log.tobytes(), kv


def golden(t, st, prev, poison=False):
    pb, layout = build_program(t, st, prev)
    assert len(pb.to_bytes()) < 1_500_000
    sim = gs.Simulator()
    sim.load_program(pb)
    old = gs.execute_matmul
    counts = []

    def marked(state, ins):
        old(state, ins)
        if ins.sreg:
            m, n, _ = state.tile_config[:3]
            assert m == 0 and not ins.flags and ins.dst_off == 0
            rows = ins.sreg
            scores = state.accum[: rows * (n + 1) * 16].reshape(rows, -1)
            counts.append((rows, int(np.count_nonzero(scores))))
            state.accum[rows * (n + 1) * 16 : 16 * (n + 1) * 16] = 0x5A3344CC

    if poison:
        sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
        sim.state.accum[:] = 0x36375533
        gs.execute_matmul = marked
    try:
        sim.run()
    finally:
        gs.execute_matmul = old
    assert sim.state.halted
    if poison:
        assert sum(i[0] for i in counts) == 128 and sum(i[1] for i in counts) > 0
    off = layout["data_base"]
    return read(bytes(sim.state.dram[off : off + layout["data_bytes"]]), layout, t)


def check_program(t, mapper, live, full):
    b = t.build.bundle
    for stream in ("decode_instrs", "prefill_instrs"):
        seq = getattr(b, stream)
        masked = bytearray(seq)
        matrows = []
        trans = 0
        for pc in range(0, len(seq), 8):
            inst = decode(seq[pc : pc + 8])
            if inst.opcode == Opcode.MATMUL and inst.sreg:
                assert inst.flags == 0 and inst.dst_off == 0
                matrows.append(inst.sreg)
                masked[pc + 7] &= 0xE1
            if inst.opcode == Opcode.LOAD and inst.transpose:
                trans += 1
        if mapper != "b1":
            assert trans == 128, trans
        expected = 128 if mapper.startswith("separate") else 32
        assert matrows == ([live] * expected if live else [])
        if full is not None:
            assert masked == getattr(full.build.bundle, stream)
            assert b.shared_data == full.build.bundle.shared_data
    return expected


def stage(t, st, prev, target, name, live, calls):
    pb, lay = build_program(t, st, prev)
    raw = pb.to_bytes()
    assert raw.endswith(pb.data) and len(raw) < 1500000
    offset = len(raw) - len(pb.data) + lay["kv_offset"]
    if prev is not None:
        assert raw[offset : offset + len(prev)] == prev
    prefix = here / "scratch" / "prepared" / name
    prefix.mkdir(parents=True, exist_ok=True)
    b = prefix / str(st.position)
    b.with_suffix(".bin").write_bytes(raw)
    b.with_suffix(".kv").write_bytes(target[1])
    b.with_suffix(".logits").write_bytes(target[0])
    return {
        "layout": lay,
        "live": live,
        "calls": calls,
        "program_sha256": sha(raw),
        "kv_start": offset,
        "logits": sha(target[0]),
        "kv": sha(target[1]),
        "input_kv": sha(prev) if prev else "empty",
        "weights_sha256": sha(t.build.bundle.shared_data),
    }


report = {
    "shape": "synthetic d64 H4 L2, window 64, character vocabulary",
    "job": job,
    "variants": {},
    "software_checkpoint_positions": [],
}
# Build a stock, nonzero 16-stream reference independently from the pilot mappings.
ref = build("stock")
report["vocab_size"] = ref.config.vocab_size
start = None
keep = {0: None}
gold = {}
for p in range(64):
    prev = start
    pair = golden(ref, step(16, p), prev)
    start = pair[1]
    if p in (0, 1, 2, 62, 63):
        gold[p] = pair
    if p == 61:
        keep[62] = start
    if p % 16 == 15:
        print("Reference through", p, flush=True)
report["software_checkpoint_positions"] = [61]
assert len(keep[62]) and keep[62] != gold[2][1]
# Clearing prior history must change the answer. These outputs are never used as real history.
bad = golden(ref, step(16, 62), None)
assert bad[0] != gold[62][0]
report["negative_control_changed_logits"] = True
save(report)
variants = [
    ("separate", False),
    ("separate", True),
    ("packed", False),
    ("packed", True),
    ("separate_skip_zero", False),
    ("separate_skip_zero", True),
    ("stock", False),
    ("b1", False),
]
b1_ref = build("stock", batch=1)
b1g = {}
cache = None
for p in (0, 1, 2):
    b1g[p] = golden(b1_ref, step(1, p), cache)
    cache = b1g[p][1]
for mapper, active in variants:
    batch = 1 if mapper == "b1" else 16
    nozero = mapper == "separate_skip_zero"
    kind = "stock" if batch == 1 else mapper.split("_")[0]
    name = mapper + ("_live" if active else "_full")
    live = (1 if kind == "separate" else 4) if active else 0
    full = build(kind, False, batch, nozero) if active else None
    t = build(kind, active, batch, nozero)
    calls = check_program(t, mapper, live, full)
    records = report["variants"][name] = []
    blocks = [(0, 1, 2), (62, 63)] if batch == 16 else [(0, 1, 2)]
    for positions in blocks:
        prev = keep[positions[0]]
        for p in positions:
            st = step(batch, p)
            target = (gold if batch == 16 else b1g)[p]
            got = golden(t, st, prev, poison=active)
            assert got == target, (
                name,
                p,
                "software mismatch",
                got[0] == target[0],
                got[1] == target[1],
            )
            r = stage(t, st, prev, target, name, live, calls)
            r["position"] = p
            records.append(r)
            prev = got[1]
            save(report)
    print(name, "exact", len(records), "steps", flush=True)
    del t, full
    gc.collect()
# A single-stream prompt is independent of the 16-stream initializer.
os.environ.update(PILOT_MAP="stock", PILOT_ACTIVE="0", PILOT_NO_SINGLE_ZERO="0")
t = compile_bundle(
    weights, smoke_decode_steps=63, batch=1, calibration_scales={}, prefill_tokens=16
)
records = report["variants"]["b1_prompt16"] = []
prev = None
for st in (step(16, 0), step(1, 16), step(1, 17)):
    target = golden(t, st, prev)
    r = stage(t, st, prev, target, "b1_prompt16", 0, 0)
    prev = target[1]
    r["position"] = st.position
    records.append(r)
    save(report)
print("b1_prompt16 exact", len(records), "steps", flush=True)
report["passed"] = True
save(report)
print("All requested checks passed.")
