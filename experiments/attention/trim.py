"""Clear only live rows for a packed group. Preserve off-diagonal zeros in every live row."""

import dataclasses
import difflib
import hashlib
import json
import os
import sys
from pathlib import Path

d = Path(__file__).resolve().parent
base = d / "scratch" / "prepared"
out = d / "results"


def sha(x):
    return hashlib.sha256(x).hexdigest()


relative = "software/taccel/compiler/w8a16_emit/packed_attn.py"
src = d / "scratch" / "src" / relative
original = src.read_text()
old = "cg._emit_dma_load(BUF_ABUF, qpack.offset_units, M_pad * d_model, 3, zero_dram)"
new = "cg._emit_dma_load(BUF_ABUF, qpack.offset_units, (n_head if active else M_pad) * d_model, 3, zero_dram)"
assert original.count(old) == 1
changed = original.replace(old, new)
(out / "trim.patch").write_text(
    "".join(
        difflib.unified_diff(
            original.splitlines(True),
            changed.splitlines(True),
            fromfile="a/" + relative,
            tofile="b/" + relative,
        )
    )
)
# No source is overwritten. Load only the private candidate emitter from a second copy.
from taccel.compiler.w8a16_emit import packed_attn

assert Path(packed_attn.__file__) == src
import importlib.util

candidate = d / "scratch/trim_emitter.py"
candidate.write_text(changed)
spec = importlib.util.spec_from_file_location(
    "taccel.compiler.w8a16_emit.trim_emitter", candidate
)
trial = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = trial
spec.loader.exec_module(trial)
import taccel.compiler.w8a16_emit as emitters

emitters.emit_packed_qkt_matmul = trial.emit_packed_qkt_matmul
from numpy_weights import make
from taccel.assembler.assembler import ProgramBinary
from taccel.golden_model import simulator as gs
from taccel.isa.encoding import decode
from taccel.isa.opcodes import Opcode
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.optimization_matrix import Step, build_program

os.environ.update(PILOT_MAP="packed", PILOT_ACTIVE="1", PILOT_NO_SINGLE_ZERO="0")
model = build_stage3_tiny_decoder_bundle(
    make(), smoke_decode_steps=63, batch=16, calibration_scales={}
)

meta = json.loads((out / "software.json").read_text())["variants"]["packed_live"]
rows = []
for r in meta[3:]:
    p = r["position"]
    a = base / "packed_live" / str(p)
    b = base / "packed_trim" / str(p)
    b.parent.mkdir(exist_ok=True)
    orig = a.with_suffix(".bin").read_bytes()
    assert sha(orig) == r["program_sha256"]
    raw = ProgramBinary.from_bytes(orig)
    i = r["kv_start"]
    cache = orig[i : i + r["layout"]["kv_bytes"]]
    assert sha(cache) == r["input_kv"]
    pb, layout = build_program(model, Step("pos", "decode", p, 16, True), cache)
    assert (
        pb.data == raw.data
        and layout == r["layout"]
        and len(pb.instructions) == len(raw.instructions)
    )
    replacements = 0
    for pc in range(0, len(pb.instructions), 8):
        before, after = raw.instructions[pc : pc + 8], pb.instructions[pc : pc + 8]
        if before != after:
            x, y = decode(before), decode(after)
            assert (
                x.opcode == Opcode.LOAD
                and x.buf_id == 0
                and not x.transpose
                and x.xfer_len == 64
            )
            assert dataclasses.replace(x, xfer_len=16) == y
            replacements += 1
    assert replacements == 32, replacements
    sim = gs.Simulator()
    sim.load_program(pb)
    sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
    sim.state.accum[:] = 0x36375533
    sim.run()
    assert sim.state.halted
    off = layout["data_base"]
    data = bytes(sim.state.dram[off : off + layout["data_bytes"]])
    k = layout["kv_offset"]
    kv = data[k : k + layout["kv_bytes"]]
    z = layout["logits_offset"]
    w = layout["logits_row_bytes"]
    log = b"".join(
        data[z + j * w : z + j * w + 2 * layout["vocab_size"]] for j in range(16)
    )
    assert (
        kv == a.with_suffix(".kv").read_bytes()
        and log == a.with_suffix(".logits").read_bytes()
    )
    b.with_suffix(".kv").write_bytes(kv)
    b.with_suffix(".logits").write_bytes(log)
    b.with_suffix(".bin").write_bytes(pb.to_bytes())
    rows.append({**r, "program_sha256": sha(pb.to_bytes())})
    print("position", p, "exact, loads shortened", replacements)
(out / "trim-software.json").write_text(json.dumps(rows, indent=2) + "\n")
