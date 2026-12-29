"""Test a local copy of the real-input adapter without loading a real model."""

import difflib
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

from numpy_weights import make
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.optimization_matrix import Step, build_program

here = Path(__file__).resolve().parent
manifest = json.loads((here / "results/streams.json").read_text())
s = manifest["token_id_by_stream"]
assert (
    hashlib.sha256(json.dumps(s, separators=(",", ":")).encode()).hexdigest()
    == manifest["token_sha256"]
)
assert len(s) == 16 and all(len(stream) == 512 for stream in s)
relative = "software/tools/optimization_matrix.py"
ref = Path(relative).read_text()
new = ref.replace(
    "def build_program(tiny, step, kv_image=None):",
    "def build_program(tiny, step, kv_image=None, *, stream_ids=None):",
)
line = "    tokens = [(step.position + 7 * row) % tiny.config.vocab_size for row in range(step.rows)]"
assert new.count(line) == 1
new = new.replace(
    line,
    """    if stream_ids is None:
        tokens = [(step.position + 7 * row) % tiny.config.vocab_size for row in range(step.rows)]
    else:
        if len(stream_ids) != tiny.n_streams or step.position < 0:
            raise ValueError("invalid stream count or negative position")
        if step.rows < 1 or (batched and step.rows != tiny.n_streams):
            raise ValueError("invalid input row count")
        if not batched and step.stream == "decode" and step.rows != 1:
            raise ValueError("single-stream decode requires one token")
        if step.position and kv_image is None:
            raise ValueError("continuation requires cache history")
        try:
            tokens = [stream_ids[i if batched else 0][p] for i, p in enumerate(positions)]
        except IndexError as exc:
            raise ValueError("insufficient token history") from exc
        if any(type(tok) is not int or not 0 <= tok < tiny.config.vocab_size for tok in tokens):
            raise ValueError("invalid token ID")""",
)
(here / "results/token-input.patch").write_text(
    "".join(
        difflib.unified_diff(
            ref.splitlines(True),
            new.splitlines(True),
            fromfile="a/" + relative,
            tofile="b/" + relative,
        )
    )
)
candidate = here / "scratch/real_inputs.py"
candidate.write_text(new)
spec = importlib.util.spec_from_file_location("local_candidate", candidate)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
os.environ.update(PILOT_MAP="stock", PILOT_ACTIVE="0", PILOT_NO_SINGLE_ZERO="0")
for b in [1, 16]:
    size = 16 if b == 1 else 1
    t = build_stage3_tiny_decoder_bundle(
        make(),
        smoke_decode_steps=63,
        batch=b,
        prefill_tokens=size,
        calibration_scales={},
    )
    ids = [[v % 33 for v in line] for line in s[:b]]
    cache = bytes([29]) * t.build.bundle.kv_cache_size_bytes
    for pos in (0, 62, 63):
        rows = size if b == 1 and pos == 0 else b
        st = Step("step", "decode" if pos else "prefill", pos, rows, True)
        prev = cache if pos else None
        base, layout = build_program(t, st, prev)
        same, check = m.build_program(t, st, prev)
        assert base.to_bytes() == same.to_bytes() and layout == check
        pb, lay = m.build_program(t, st, prev, stream_ids=ids)
        assert lay["tokens"] == (
            [a[pos] for a in ids] if b == 16 else ids[0][pos : pos + rows]
        )
        assert pb.to_bytes() != same.to_bytes()
        if pos:
            assert pb.data[lay["kv_offset"] : lay["kv_offset"] + len(cache)] == cache
            for bad, hist in [
                (ids, None),
                (ids[:-1], prev),
                ([a[:pos] for a in ids], prev),
                ([[33] * 64 for a in ids], prev),
                (ids, prev[:-1]),
            ]:
                try:
                    m.build_program(t, st, hist, stream_ids=bad)
                except ValueError:
                    pass
                else:
                    raise AssertionError("bad input accepted")
print(
    "6 exact default image comparisons, 6 input substitutions, 20 invalid cases rejected."
)
