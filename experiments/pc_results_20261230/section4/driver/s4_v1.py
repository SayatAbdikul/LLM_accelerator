#!/usr/bin/env python3
"""Local section-4 driver: attention schedules on trained GPT-2 124M, or on the small synthetic model as a self-test.

Nothing in the repository is modified.  The driver reuses the repository's compiler, golden simulator, runtime
patcher (BundlePatcher/HostRunner), runner wrapper (tools.optimization_matrix.run_preserved) and summary checks.
Its method follows experiments/attention/{tiny,blocks,trim,check_inputs}.py and experiments/evaluation/gpt.py.
What is new here: real token streams, the quality gate's rotated and calibrated weights, a 512-key window, one
HostRunner reference chain per batch size, and expectations computed from the model shape instead of constants.

Run with   PYTHONPATH=<tree>/software:<repo>/experiments/attention  python -B s4.py <command> ...
where <tree> is the unpatched worktree ("stock") or the copy made by experiments/attention/run.py prepare
("pilot": <work>/scratch/src).  One variant per process: the pilot switches are process-wide.

Commands
  setup      (stock tree, gpt2)  rotate + calibrate exactly as software/tools/w8a16_quality_gate.py does; cache it
  check-setup (stock tree, gpt2) compile batch 1 at the quality gate's window and compare digests with its report
  compile    compile one variant; record program hashes, marked products, transposed loads, selection events
  reference  (stock tree)        software history at the actual batch size: checkpoints and targets
  run        one variant, one block of consecutive positions: per-program software run, then the RTL run
  summary    collect step records into one CSV/JSON and run the cross-schedule checks
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import resource
import shutil
import sys
import tempfile
import time
import zlib
from dataclasses import replace
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# Variants.  "tree" says which source tree must be on PYTHONPATH, "runner" which simulator build executes it.
#   map/active/nozero are the pilot patch's PILOT_MAP / PILOT_ACTIVE / PILOT_NO_SINGLE_ZERO switches.
#   Any PILOT_MAP other than "stock" disables value prefetch; "stock" keeps it (experiments/attention/pilot.patch).
VARIANTS = {
    "array":                    dict(tree="stock", runner="off"),
    "vector":                   dict(tree="stock", runner="on", qkt_vector=True),
    "stock_full":               dict(tree="pilot", runner="pilot", map="stock"),
    "separate_full":            dict(tree="pilot", runner="pilot", map="separate"),
    "separate_live":            dict(tree="pilot", runner="pilot", map="separate", active=True),
    "packed_full":              dict(tree="pilot", runner="pilot", map="packed"),
    "packed_live":              dict(tree="pilot", runner="pilot", map="packed", active=True),
    "separate_skip_zero_full":  dict(tree="pilot", runner="pilot", map="separate", nozero=True),
    "separate_skip_zero_live":  dict(tree="pilot", runner="pilot", map="separate", active=True, nozero=True),
    "packed_trim":              dict(tree="pilot", runner="pilot", map="packed", active=True, trim=True),
}
FULL_OF = {"separate_live": "separate_full", "packed_live": "packed_full",
           "separate_skip_zero_live": "separate_skip_zero_full", "packed_trim": "packed_full"}
MODELS = {
    "tiny": dict(window=64, blocks=[(0, 1, 2), (62, 63)], memory=16 * 1024 ** 2),
    "gpt2": dict(window=512, blocks=[(0, 1, 2), (62, 63), (254, 255), (510, 511)], memory=1024 ** 3),
}
STREAM_SHA256 = "2ef4a877d868a30507da0288dd26d95f731c026a1f1b141d8f414f25c6a2411c"
PRESET = "weight_only_int8_quarot"

# Verbatim from experiments/attention/check_inputs.py (the explicit-token adapter); checked against that file.
ADAPTER_OLD_DEF = "def build_program(tiny, step, kv_image=None):"
ADAPTER_NEW_DEF = "def build_program(tiny, step, kv_image=None, *, stream_ids=None):"
ADAPTER_OLD_LINE = "    tokens = [(step.position + 7 * row) % tiny.config.vocab_size for row in range(step.rows)]"
ADAPTER_NEW_BLOCK = """    if stream_ids is None:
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
            raise ValueError("invalid token ID")"""


def sha(data) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def save_json(path: Path, value, *, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x") as f:
            f.write(text)
        return
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text)
    tmp.replace(path)


def write_once(path: Path, text: str):
    """Atomic create, safe when several driver processes start at the same time."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    tmp.write_text(text)
    tmp.replace(path)


def peak_rss_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def need(condition, message):
    """A check that must hold.  Never optimised away (unlike assert) and always says what failed."""
    if not condition:
        raise RuntimeError("CHECK FAILED: " + str(message))


# ---------------------------------------------------------------------------------------------------------------
# Source trees
def tree_root() -> Path:
    import taccel
    return Path(taccel.__file__).resolve().parents[2]


def require_tree(args, kind):
    root = tree_root()
    want = Path(args.pilot_src if kind == "pilot" else args.stock_src).resolve()
    need(root == want, f"this command needs the {kind} tree {want}, but taccel was imported from {root}")
    from taccel.golden_model import simulator as gs
    need(Path(gs.__file__).resolve().is_relative_to(want), "golden simulator comes from another tree")
    return root


def frozen_identity(args):
    """The golden simulator and ISA files of the pilot copy must be byte-identical to the unpatched tree's."""
    out = {}
    for rel in ("software/taccel/golden_model", "software/taccel/isa", "software/taccel/assembler",
                "software/taccel/runtime", "software/tools/optimization_matrix.py",
                "software/tools/benchmark_support.py"):
        a, b = Path(args.stock_src) / rel, Path(args.pilot_src) / rel
        files = [a] if a.is_file() else sorted(p for p in a.rglob("*.py"))
        digest = hashlib.sha256()
        for f in files:
            other = b if a.is_file() else b / f.relative_to(a)
            need(other.is_file() and other.read_bytes() == f.read_bytes(), f"pilot copy differs from stock: {other}")
            digest.update(f.read_bytes())
        out[rel] = {"files": len(files), "sha256": digest.hexdigest()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Model setup
def gpt2_setup(args):
    """Rotation and calibration in the order used by software/tools/w8a16_quality_gate.py:run_three_rails."""
    require_tree(args, "stock")
    import torch
    import tools.w8a16_quality_gate as gate
    from taccel.runtime.calibration import (apply_quarot_rotation_from_token_ids,
                                            build_calibration_scales_from_token_ids,
                                            build_calibration_seqs_from_token_ids)
    from taccel.runtime.stage5_ptq import apply_stage5_ptq_scale_policy, resolve_stage5_ptq_preset
    out = Path(args.work) / "model"
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    fx = Path(args.fixtures)
    with tempfile.TemporaryDirectory(dir=args.work) as tmp:
        ns = gate.parser().parse_args([
            "--checkpoint", str(fx / "gpt2_converted_nanogpt.pt"), "--tokenizer-dir", str(fx / "hf_gpt2"),
            "--calibration-text", str(fx / "wikitext2_stage5_calibration.txt"),
            "--eval-text", str(fx / "wikitext2_stage5_eval.txt"), "--ptq-preset", PRESET,
            "--max-fp32-ppl-increase-percent", "5", "--max-eval-tokens", "257", "--out", tmp])
        state = {}
        payload, calibration_ids, eval_ids = gate.prepare_inputs(ns, state)   # verifies the checkpoint pin
    preset = resolve_stage5_ptq_preset(ns.ptq_preset)
    need(preset.quarot_enabled and preset.weight_only_int8_calibrate, "unexpected preset contents")
    keys, diagnostics = apply_quarot_rotation_from_token_ids(
        payload, calibration_ids, seed=preset.quarot_seed, kind=preset.quarot_kind)
    windows = build_calibration_seqs_from_token_ids(
        calibration_ids, n_seqs=ns.calibration_n_seqs, seq_len=ns.calibration_seq_len)
    overlap = gate.calibration_overlap_report(calibration_ids, eval_ids, windows)
    streams = load_streams(args)
    flat = [t for s in streams for t in s]
    stream_overlap = gate.calibration_overlap_report(calibration_ids, flat, windows)
    scales = build_calibration_scales_from_token_ids(
        payload, calibration_ids, n_seqs=ns.calibration_n_seqs, seq_len=ns.calibration_seq_len,
        percentile=ns.calibration_percentile,
        activation_percentile_overrides=preset.activation_percentile_nodes or None)
    scales = apply_stage5_ptq_scale_policy(scales, payload["model_args"], preset)
    scales = {str(k): float(v) for k, v in scales.items()}
    gate._validate_scales(scales, payload["model_args"])
    torch.save(payload, out / "payload_ptq.pt")
    save_json(out / "scales.json", scales, exclusive=True)
    record = {
        "preset": PRESET, "quarot_seed": preset.quarot_seed, "quarot_kind": preset.quarot_kind,
        "quarot_modified_keys": len(keys), "quarot_diagnostics": json.loads(json.dumps(diagnostics, default=str)),
        "calibration": {"n_seqs": ns.calibration_n_seqs, "seq_len": ns.calibration_seq_len,
                        "percentile": ns.calibration_percentile, "token_count": len(calibration_ids),
                        "token_ids_sha256": gate.canonical_hash(calibration_ids),
                        "windows_sha256": gate.canonical_hash(windows),
                        "overlap_with_gate_eval_window": overlap, "overlap_with_16_streams": stream_overlap},
        "scales_sha256": gate.canonical_hash(scales), "scale_count": len(scales),
        "model_args": dict(payload["model_args"]), "checkpoint": state["checkpoint"],
        "payload_ptq_file_sha256": sha_file(out / "payload_ptq.pt"),
        "payload_ptq_bytes": (out / "payload_ptq.pt").stat().st_size,
        "seconds": time.monotonic() - started, "peak_rss_bytes": peak_rss_bytes(),
        "torch": torch.__version__, "numpy": np.__version__, "source": state["sources"],
    }
    need(overlap["passed"], "calibration windows overlap the gate's evaluation window")
    save_json(out / "setup.json", record, exclusive=True)
    print(json.dumps({k: record[k] for k in ("scales_sha256", "scale_count", "seconds", "peak_rss_bytes")}))
    print("calibration windows overlap the 16 evaluation streams:", not stream_overlap["passed"])


def load_streams(args):
    manifest = json.loads(Path(args.streams).read_text())
    streams = manifest["token_id_by_stream"]
    need(sha(json.dumps(streams, separators=(",", ":")).encode("ascii")) == STREAM_SHA256 ==
         manifest["token_sha256"], "token stream digest")
    need(len(streams) == 16 and all(len(s) == 512 for s in streams), "stream shape")
    return streams


class Model:
    """Weights, scales and inputs shared by every schedule of one model."""

    def __init__(self, args):
        self.kind = args.model
        self.spec = MODELS[self.kind]
        self.window = self.spec["window"]
        self.memory = self.spec["memory"]
        if self.kind == "tiny":
            from numpy_weights import make
            self.payload, self.scales, self.preset, self.streams = make(), {}, None, None
            self.identity = {"weights": "experiments/attention/numpy_weights.make()", "scales": "defaults"}
        else:
            import torch
            from taccel.runtime.stage5_ptq import resolve_stage5_ptq_preset
            model = Path(args.work) / "model"
            setup = json.loads((model / "setup.json").read_text())
            need(sha_file(model / "payload_ptq.pt") == setup["payload_ptq_file_sha256"], "cached payload digest")
            self.payload = torch.load(model / "payload_ptq.pt", map_location="cpu", weights_only=False)
            self.scales = {str(k): float(v) for k, v in json.loads((model / "scales.json").read_text()).items()}
            need(canonical(self.scales) == setup["scales_sha256"], "cached scales digest")
            self.preset = resolve_stage5_ptq_preset(PRESET)
            self.streams = load_streams(args)
            self.identity = {"payload_ptq_file_sha256": setup["payload_ptq_file_sha256"],
                             "scales_sha256": setup["scales_sha256"], "preset": PRESET,
                             "token_sha256": STREAM_SHA256}

    def ids(self, batch):
        return None if self.streams is None else self.streams[:batch]

    def tokens(self, batch, position, vocab):
        if self.streams is None:                       # tools.optimization_matrix.build_program default
            return [(position + 7 * row) % vocab for row in range(batch)]
        return [self.streams[i][position] for i in range(batch)]

    def compile(self, batch, *, window=None, options=None):
        from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
        steps = (window or self.window) - 1
        if self.kind == "tiny":
            extra = {} if options is None else {"compiler_options": options}
            return build_stage3_tiny_decoder_bundle(self.payload, smoke_decode_steps=steps, batch=batch,
                                                    calibration_scales={}, **extra)
        from taccel.compiler.options import CompilerOptions
        return build_stage3_tiny_decoder_bundle(
            self.payload, smoke_decode_steps=steps, calibration_scales=self.scales, ptq_preset=self.preset,
            batch=batch, prefill_tokens=1, target="rtl-gen2", compiler_options=options or CompilerOptions())


# ---------------------------------------------------------------------------------------------------------------
# Compiling one schedule
def set_pilot_env(v):
    os.environ.update(PILOT_MAP=v.get("map", "stock"), PILOT_ACTIVE=str(int(bool(v.get("active")))),
                      PILOT_NO_SINGLE_ZERO=str(int(bool(v.get("nozero")))))


def install_trim_emitter(args):
    """experiments/attention/trim.py: clear only the live query rows of a packed group (private copy of the emitter)."""
    relative = "software/taccel/compiler/w8a16_emit/packed_attn.py"
    src = Path(args.pilot_src) / relative
    original = src.read_text()
    old = "cg._emit_dma_load(BUF_ABUF, qpack.offset_units, M_pad * d_model, 3, zero_dram)"
    new = "cg._emit_dma_load(BUF_ABUF, qpack.offset_units, (n_head if active else M_pad) * d_model, 3, zero_dram)"
    need(original.count(old) == 1, "trim: clear statement not found exactly once")
    from taccel.compiler.w8a16_emit import packed_attn
    need(Path(packed_attn.__file__).resolve() == src.resolve(), "trim: emitter is not the pilot copy")
    candidate = Path(args.work) / "adapter" / "trim_emitter.py"
    candidate.parent.mkdir(parents=True, exist_ok=True)
    changed = original.replace(old, new)
    if candidate.exists():
        need(candidate.read_text() == changed, "trim: stale private emitter")
    else:
        write_once(candidate, changed)
    spec = importlib.util.spec_from_file_location("taccel.compiler.w8a16_emit.trim_emitter", candidate)
    trial = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trial
    spec.loader.exec_module(trial)
    import taccel.compiler.w8a16_emit as emitters
    emitters.emit_packed_qkt_matmul = trial.emit_packed_qkt_matmul
    return {"old": old, "new": new, "source_sha256": sha(original.encode()), "candidate_sha256": sha(changed.encode())}


def build_variant(args, model, name, batch):
    v = VARIANTS[name]
    require_tree(args, v["tree"])
    from taccel.compiler.options import CompilerOptions
    set_pilot_env(v)
    options = CompilerOptions(qkt_vector=True) if v.get("qkt_vector") else None
    started = time.monotonic()
    tiny = model.compile(batch, options=options)
    return tiny, time.monotonic() - started


def program_hashes(tiny):
    b = tiny.build.bundle
    return {"prefill_instrs": sha(b.prefill_instrs), "decode_instrs": sha(b.decode_instrs),
            "shared_data": sha(b.shared_data)}


def scan(seq):
    """Marked array products, vector products and transposed loads of one instruction stream."""
    from taccel.isa.encoding import decode
    from taccel.isa.opcodes import Opcode
    a = np.frombuffer(seq, dtype=np.uint8).reshape(-1, 8)
    op = a[:, 0] >> 3                                    # opcode = bits 63..59 of the big-endian word
    rows, positions, vectors, transposed, matmuls = [], [], 0, 0, 0
    for i in np.flatnonzero(op == int(Opcode.MATMUL)):
        ins = decode(seq[8 * i:8 * i + 8])
        matmuls += 1
        if ins.vector:
            vectors += 1
        elif ins.sreg:
            need(ins.flags == 0 and ins.dst_off == 0, "marked product with accumulate or a destination offset")
            rows.append(int(ins.sreg))
            positions.append(int(i))
    for i in np.flatnonzero(op == int(Opcode.LOAD)):
        if decode(seq[8 * i:8 * i + 8]).transpose:
            transposed += 1
    return {"instructions": len(a), "matmul": matmuls, "vector_matmul": vectors, "transposed_loads": transposed,
            "marked_rows": rows, "marked_pc": positions}


def expected_shape(model, tiny, name, batch):
    """Counts implied by the model shape (see nanogpt_adapter batched decode: one packed product per group and stream)."""
    from taccel.compiler.tiler import pad_dim
    from taccel.isa.opcodes import WBUF_SIZE
    c = tiny.config
    v = VARIANTS[name]
    heads, layers, d_head = int(c.n_head), int(c.n_layer), int(c.d_head)
    group = max(1, min(heads, WBUF_SIZE // (d_head * pad_dim(model.window))))
    mapping = v.get("map", "stock")
    if mapping == "separate":
        group = 1
    sizes = [min(group, heads - g) for g in range(0, heads, group)]
    out = {"heads": heads, "layers": layers, "d_head": d_head, "group_sizes": sizes,
           "head_products": layers * heads * batch}
    if batch > 1:
        out["transposed_loads"] = layers * heads * batch if (group >= 2 or mapping != "stock") else 0
        out["packed_products"] = layers * batch * len(sizes)
        out["marked_rows"] = (sizes * batch) * layers if v.get("active") else []
    return out


def run_length(values):
    out = []
    for x in values:
        if out and out[-1][0] == x:
            out[-1][1] += 1
        else:
            out.append([x, 1])
    return out


def compile_record(args, model, name, batch, tiny, seconds):
    b = tiny.build.bundle
    scans = {s: scan(getattr(b, s + "_instrs")) for s in ("prefill", "decode")}
    exp = expected_shape(model, tiny, name, batch)
    v = VARIANTS[name]
    metrics = {s: getattr(tiny.build, s + "_codegen").compilation_metrics() for s in ("prefill", "decode")}
    selection = {}
    for s, m in metrics.items():
        events = [e for e in m.get("optimization_events", []) if e.get("kind") == "qkt_selection"]
        table = {}
        for e in events:
            key = f'{e.get("mode")}|{e.get("reason")}|heads={e.get("heads")}|keys={e.get("keys")}|width={e.get("width")}'
            table[key] = table.get(key, 0) + 1
        selection[s] = table
    resolved = getattr(tiny.build.decode_codegen, "calibration_scales", None)
    resolved = {str(k): float(x) for k, x in dict(resolved or {}).items()}
    per_stream = [k for k in resolved if re.fullmatch(r"block\d+_head\d+_s\d+_(q|kload|vload|softmax)", k)]
    record = {
        "variant": name, "batch": batch, "model": model.kind, "window": model.window, "switches": v,
        "tree": str(tree_root()), "hashes": program_hashes(tiny), "data_base": int(b.data_base),
        "prefill_bytes": len(b.prefill_instrs), "decode_bytes": len(b.decode_instrs),
        "shared_data_bytes": len(b.shared_data), "kv_cache_bytes": int(b.kv_cache_size_bytes),
        "logits_row_bytes": int(b.logits_row_bytes), "prefill_store_rows": int(b.prefill_store_rows),
        "image_bytes": int(b.data_base) + len(b.materialize(reset_runtime=False)[b.data_base:]),
        "scan": {s: {**{k: x for k, x in r.items() if k not in ("marked_rows", "marked_pc")},
                     "marked_products": len(r["marked_rows"]), "marked_rows_rle": run_length(r["marked_rows"]),
                     "marked_rows_total": int(sum(r["marked_rows"]))} for s, r in scans.items()},
        "expected": {k: (run_length(x) if k == "marked_rows" else x) for k, x in exp.items()},
        "qkt_selection": selection,
        "resolved_scales_sha256": canonical(resolved), "resolved_scale_count": len(resolved),
        "per_stream_attention_scale_keys_present": len(per_stream),
        "compile_seconds": seconds, "peak_rss_bytes": peak_rss_bytes(), "model_identity": model.identity,
    }
    for s, r in scans.items():
        if batch > 1:
            # A vector product reads token-major keys directly, so a decode stream whose scores all went to the
            # vector unit holds no transposed key load.  Its prefill stream keeps the array schedule.
            vector_decode = bool(v.get("qkt_vector")) and s == "decode" and r["vector_matmul"] == exp["head_products"]
            want = 0 if vector_decode else exp["transposed_loads"]
            need(r["transposed_loads"] == want,
                 f"{name} {s}: {r['transposed_loads']} transposed key loads, expected {want}")
            need(r["marked_rows"] == exp["marked_rows"], f"{name} {s}: marked products differ from the model shape")
        else:
            need(not r["marked_rows"], f"{name} {s}: unexpected marked products at batch 1")
        if not v.get("qkt_vector"):
            need(r["vector_matmul"] == 0, f"{name} {s}: unexpected vector products")
    need(scans["prefill"]["vector_matmul"] == 0, "vector products in a prefill stream")
    if v.get("qkt_vector"):
        got = scans["decode"]["vector_matmul"]
        record["vector_products_expected"] = exp["head_products"]
        record["vector_products_in_decode"] = got
        # Not a vector measurement unless every head product of the decode stream went to the vector unit.
        record["vector_fallback"] = got != exp["head_products"]
        if record["vector_fallback"]:
            record["unsupported"] = (f"qkt_vector requested, but the compiler chose the vector unit for {got} of "
                                     f"{exp['head_products']} head products: {json.dumps(selection['decode'])}")
    return record, scans


def masked(seq, pcs):
    out = bytearray(seq)
    for pc in pcs:
        out[8 * pc + 7] &= 0xE1                           # clear the four scalar-register bits (the row limit)
    return bytes(out)


def cmd_compile(args):
    from taccel.isa.encoding import decode
    from taccel.isa.opcodes import BUF_ABUF, Opcode
    model = Model(args)
    name, batch = args.variant, args.batch
    v = VARIANTS[name]
    out = Path(args.work) / "plan" / f"b{batch}_{name}.json"
    need(not out.exists(), f"{out} exists")
    extra = {}
    full = None
    if name in FULL_OF and batch > 1:
        full, _ = build_variant(args, model, FULL_OF[name], batch)
        if v.get("trim"):
            live, _ = build_variant(args, model, "packed_live", batch)
    if v.get("trim"):
        extra["trim"] = install_trim_emitter(args)
    tiny, seconds = build_variant(args, model, name, batch)
    record, scans = compile_record(args, model, name, batch, tiny, seconds)
    b = tiny.build.bundle
    if full is not None:
        fb = full.build.bundle
        need(b.shared_data == fb.shared_data, "active variant changed the data image")
        checks = {}
        for s in ("prefill", "decode"):
            seq, ref = getattr(b, s + "_instrs"), getattr(fb, s + "_instrs")
            if v.get("trim"):
                # Against packed_live only clears may differ; against packed_full also the row marks.
                lseq = getattr(live.build.bundle, s + "_instrs")
                need(len(seq) == len(lseq), "trim changed the instruction count")
                x = np.frombuffer(seq, np.uint8).reshape(-1, 8)
                y = np.frombuffer(lseq, np.uint8).reshape(-1, 8)
                changed = np.flatnonzero((x != y).any(axis=1))
                sizes = record["expected"]["group_sizes"]
                seen = []
                for pc in changed:
                    before, after = decode(lseq[8 * pc:8 * pc + 8]), decode(seq[8 * pc:8 * pc + 8])
                    need(before.opcode == Opcode.LOAD and before.buf_id == BUF_ABUF and not before.transpose,
                         "trim changed something other than an ABUF clear")
                    need(replace(before, xfer_len=after.xfer_len) == after, "trim changed more than the length")
                    seen.append((int(before.xfer_len), int(after.xfer_len)))
                # Full clear: 16 padded rows of g*d bytes = g*d transfer units of 16 bytes.  Trimmed: g live rows.
                d = record["expected"]["d_head"]
                want = [(g * d, (g * g * d) // 16) for g in sizes] * (batch * record["expected"]["layers"])
                need(seen == want, f"{s}: shortened clears {run_length(seen)[:4]} differ from expected {run_length(want)[:4]}")
                checks[s] = {"shortened_clears": len(seen), "units_before_after_rle": run_length([list(p) for p in seen])}
                refm = masked(seq, scans[s]["marked_pc"])
                x = np.frombuffer(refm, np.uint8).reshape(-1, 8)
                y = np.frombuffer(ref, np.uint8).reshape(-1, 8)
                need(len(refm) == len(ref) and set(np.flatnonzero((x != y).any(axis=1)).tolist()) == set(changed.tolist()),
                     "trim differs from the full-row program outside the clears and row marks")
            else:
                need(masked(seq, scans[s]["marked_pc"]) == ref,
                     f"{s}: active variant differs from its full-row variant beyond the row marks")
                checks[s] = {"equal_to_full_after_masking_rows": True}
        extra["against_full"] = {"full_variant": FULL_OF[name], "full_hashes": program_hashes(full), **checks}
    record.update(extra)
    save_json(out, record, exclusive=True)
    print(json.dumps({k: record[k] for k in ("variant", "batch", "hashes", "data_base", "decode_bytes",
                                             "image_bytes", "compile_seconds", "peak_rss_bytes")}))
    print("scan:", json.dumps(record["scan"]))
    print("qkt_selection:", json.dumps(record["qkt_selection"]))
    if record.get("unsupported"):
        print("UNSUPPORTED:", record["unsupported"])
    print("per-stream attention scale keys present:", record["per_stream_attention_scale_keys_present"])


# ---------------------------------------------------------------------------------------------------------------
# Programs, software runs, outputs
def make_step(batch, position):
    from tools.optimization_matrix import Step
    return Step(f"s{position}", "prefill" if position == 0 else "decode", position, batch, True)


def token_builder(args):
    """experiments/attention/check_inputs.py's adapter: build_program(..., stream_ids=...) from a private copy."""
    import tools.optimization_matrix as om
    source = Path(om.__file__).read_text()
    reference = (Path(args.stock_src) / "experiments/attention/check_inputs.py").read_text()
    need(ADAPTER_NEW_BLOCK in reference and ADAPTER_OLD_LINE in reference and ADAPTER_NEW_DEF in reference,
         "adapter text is not the repository's")
    need(source.count(ADAPTER_OLD_DEF) == 1 and source.count(ADAPTER_OLD_LINE) == 1, "adapter anchor")
    new = source.replace(ADAPTER_OLD_DEF, ADAPTER_NEW_DEF).replace(ADAPTER_OLD_LINE, ADAPTER_NEW_BLOCK)
    path = Path(args.work) / "adapter" / f"real_inputs_{sha(source.encode())[:16]}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_text() == new, "stale adapter copy")
    else:
        write_once(path, new)
    spec = importlib.util.spec_from_file_location("s4_real_inputs", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build_program


def build_step_program(model, tiny, builder, position, kv, *, base=None):
    """One runnable image.  With base set, move the data to that address as experiments/evaluation/gpt.py does."""
    from taccel.assembler.assembler import relocate_set_addr_pairs
    batch = tiny.n_streams
    step = make_step(batch, position)
    ids = model.ids(batch)
    pb, layout = builder(tiny, step, kv) if ids is None else builder(tiny, step, kv, stream_ids=ids)
    need(layout["tokens"] == model.tokens(batch, position, tiny.config.vocab_size), "token inputs")
    original = int(pb.data_base)
    if base is not None and base != original:
        need(base > original and (base - original) % 16 == 0, "relocation target")
        code = bytes(relocate_set_addr_pairs(pb.instructions, base - original))
        pb = replace(pb, instructions=code, data_base=base)
        layout = dict(layout, data_base=base)
    need(pb.data_base >= len(pb.instructions) and pb.data_base + len(pb.data) <= model.memory,
         "program exceeds the simulated memory")
    if kv is not None:
        need(pb.data[layout["kv_offset"]:layout["kv_offset"] + len(kv)] == kv, "checkpoint was not installed")
    else:
        need(not np.any(np.frombuffer(pb.data, np.uint8, layout["kv_bytes"], layout["kv_offset"])),
             "nonempty initial cache")
    return pb, layout, original


def logical(tiny, layout, raw):
    """experiments/attention/vector.py outputs(): every logical logit bit and the complete cache."""
    from tools.optimization_matrix import inspect_output
    _, kv = inspect_output(raw, layout, tiny.build.bundle.shared_data)   # weights intact, logits finite
    start, stride = layout["logits_offset"], layout["logits_row_bytes"]
    logits = b"".join(raw[start + r * stride:start + r * stride + 2 * layout["vocab_size"]]
                      for r in range(layout["rows"]))
    need(np.any(np.frombuffer(kv, np.uint8)) and np.any(np.frombuffer(logits, "<f2")), "all-zero cache or logits")
    return logits, bytes(kv)


def golden_run(pb, layout, *, poison=False):
    """Software run of exactly this image on a fresh golden simulator.

    With poison (experiments/attention/tiny.py): ABUF and ACCUM start with junk, and after every marked product
    the ACCUM rows the pilot hardware leaves unwritten are overwritten with a marker.  The outputs must not change.
    """
    from taccel.golden_model import simulator as gs
    sim = gs.Simulator()
    sim.load_program(pb)
    counts = []
    old = gs.execute_matmul

    def marked(state, ins):
        old(state, ins)
        if ins.sreg and not getattr(ins, "vector", False):
            m, n, _ = state.tile_config[:3]
            need(m == 0 and not ins.flags and ins.dst_off == 0, "marked product is not a single-tile overwrite")
            rows = ins.sreg
            scores = state.accum[: rows * (n + 1) * 16].reshape(rows, -1)
            counts.append((int(rows), int(np.count_nonzero(scores))))
            state.accum[rows * (n + 1) * 16: 16 * (n + 1) * 16] = 0x5A3344CC

    if poison:
        sim.state.abuf[:] = b"\x35" * len(sim.state.abuf)
        sim.state.accum[:] = 0x36375533
        gs.execute_matmul = marked
    started = time.monotonic()
    try:
        executed = sim.run(max_instructions=max(10_000_000, 4 * (len(pb.instructions) // 8)))
    finally:
        gs.execute_matmul = old
    need(sim.state.halted, "golden simulator did not halt")
    start = layout["data_base"]
    raw = bytes(sim.state.dram[start:start + layout["data_bytes"]])
    info = {"instructions_executed": int(executed), "seconds": time.monotonic() - started, "poison": poison}
    if poison:
        info["marked_products"] = len(counts)
        info["marked_rows_total"] = int(sum(c[0] for c in counts))
        info["marked_nonzero_scores"] = int(sum(c[1] for c in counts))
    del sim
    return raw, info


# ---------------------------------------------------------------------------------------------------------------
# Reference history
def pack(data: bytes) -> bytes:
    return zlib.compress(data, 1)


def cmd_reference(args):
    """Stock schedule on the golden simulator at the actual batch size, one continuous history."""
    require_tree(args, "stock")
    from taccel.runtime.host_runner import HostRunner
    model = Model(args)
    batch = args.batch
    out = Path(args.work) / f"ref_b{batch}"
    out.mkdir(parents=True, exist_ok=args.resume)
    blocks = model.spec["blocks"]
    targets = sorted(p for blk in blocks for p in blk)
    checkpoints = sorted(blk[0] for blk in blocks if blk[0])          # tokens preceding each later block
    last = args.last if args.last is not None else max(targets)
    need(last <= max(targets), "--last beyond the final target")
    tiny, seconds = build_variant(args, model, "array", batch)
    b = tiny.build.bundle
    vocab = int(tiny.config.vocab_size)
    record_path = out / "reference.json"
    record = (json.loads(record_path.read_text()) if record_path.exists() else
              {"batch": batch, "model": model.kind, "window": model.window, "hashes": program_hashes(tiny),
               "model_identity": model.identity, "kv_cache_bytes": int(b.kv_cache_size_bytes),
               "targets": {}, "checkpoints": {}, "step_seconds": {}, "compile_seconds": seconds,
               "source_tree": str(tree_root()), "complete_through": -1})
    need(record["hashes"] == program_hashes(tiny) and record["model_identity"] == model.identity,
         "reference directory belongs to another build")
    runner = HostRunner(b, logits_dtype=np.float16, vocab_size=vocab)
    dram = runner.simulator.state.dram
    lo, hi = int(b.kv_cache_base), int(b.kv_cache_base) + int(b.kv_cache_size_bytes)
    limit = max(10_000_000, 4 * (len(b.decode_instrs) // 8))
    start = 0
    resume = out / "resume.kv.z"
    if record["complete_through"] >= 0:
        need(resume.exists(), "no resume snapshot")
        kv = zlib.decompress(resume.read_bytes())
        need(sha(kv) == record["resume_kv_sha256"], "resume snapshot digest")
        dram[lo:hi] = kv
        start = record["complete_through"] + 1
        print("resuming after position", start - 1, flush=True)
    for p in range(start, last + 1):
        tokens = model.tokens(batch, p, vocab)
        t0 = time.monotonic()
        if p == 0:
            flat = runner.run_prefill(tokens, max_instructions=limit)
            rows = int(b.prefill_store_rows)
        elif batch == 1:
            flat = runner.run_decode_step(tokens[0], p, max_instructions=limit)
            rows = 1
        else:
            flat = runner.run_decode_step_batch(tokens, p, max_instructions=limit)
            rows = batch
        dt = time.monotonic() - t0
        need(runner.simulator.state.halted is True, f"reference position {p} did not halt")
        logits = np.asarray(flat).reshape(rows, -1)[:, :vocab]
        need(np.isfinite(logits).all(), f"nonfinite reference logits at position {p}")
        if p in (0, 1, 2) or p in targets or p % 64 == 63:
            record["step_seconds"][str(p)] = dt
        if p in targets:
            kv = bytes(dram[lo:hi])
            raw = logits.astype("<f2").tobytes()
            (out / f"logits_{p}.bin").write_bytes(raw)
            entry = {"logits_sha256": sha(raw), "kv_sha256": sha(kv), "rows": rows, "tokens": tokens,
                     "argmax": [int(x) for x in logits.argmax(axis=1)]}
            if model.streams is not None and p + 1 < len(model.streams[0]) and rows == batch:
                nxt = [model.streams[i][p + 1] for i in range(batch)]
                entry["next_tokens"] = nxt
                entry["top1_equals_next_token"] = int(sum(a == n for a, n in zip(entry["argmax"], nxt)))
            record["targets"][str(p)] = entry
        if p + 1 in checkpoints:
            kv = bytes(dram[lo:hi])
            (out / f"kv_before_{p + 1}.z").write_bytes(pack(kv))
            record["checkpoints"][str(p + 1)] = {"kv_sha256": sha(kv), "preceding_tokens": p + 1,
                                                 "nonzero_bytes": int(np.count_nonzero(np.frombuffer(kv, np.uint8)))}
        if p in targets or p + 1 in checkpoints or p % 32 == 31 or p == last:
            kv = bytes(dram[lo:hi])
            tmp = out / "resume.partial"
            tmp.write_bytes(pack(kv))
            tmp.replace(resume)
            record.update(complete_through=p, resume_kv_sha256=sha(kv), peak_rss_bytes=peak_rss_bytes())
            save_json(record_path, record)
            print(f"reference b{batch}: position {p} done, last step {dt:.1f} s", flush=True)
    if last == max(targets):
        # Negative control (tiny.py): clearing the history must change the logits of the first later block.
        builder = token_builder(args)
        p = checkpoints[0]
        zero = bytes(int(b.kv_cache_size_bytes))
        pb, layout, _ = build_step_program(model, tiny, builder, p, zero)
        raw, _ = golden_run(pb, layout)
        start, stride = layout["logits_offset"], layout["logits_row_bytes"]
        cleared = b"".join(raw[start + r * stride:start + r * stride + 2 * vocab] for r in range(layout["rows"]))
        need(sha(cleared) != record["targets"][str(p)]["logits_sha256"], "clearing the history did not change the logits")
        record["negative_control_changed_logits"] = True
        record["complete"] = True
        resume.unlink()
        save_json(record_path, record)
        print("reference complete; negative control changed the logits at position", p)


def load_reference(args, batch, tiny, model, through=None):
    """The software history.  A hardware block may start once the history covers its positions (`through`);
    the summary requires the complete history, including its negative control."""
    ref = json.loads((Path(args.work) / f"ref_b{batch}" / "reference.json").read_text())
    covered = ref.get("complete") or (through is not None and ref.get("complete_through", -1) >= through)
    need(covered and ref["model_identity"] == model.identity, "reference history incomplete or foreign")
    need(ref["hashes"]["shared_data"] == program_hashes(tiny)["shared_data"],
         "this schedule's weights and constants differ from the reference build")
    return ref


def checkpoint(args, batch, position, ref):
    if position == 0:
        return None
    kv = zlib.decompress((Path(args.work) / f"ref_b{batch}" / f"kv_before_{position}.z").read_bytes())
    need(sha(kv) == ref["checkpoints"][str(position)]["kv_sha256"], "checkpoint digest")
    return kv


# ---------------------------------------------------------------------------------------------------------------
# Hardware runs
def runner_identity(path: Path, gemv):
    """Explicit Verilator parameters next to the executable (experiments/cost/pacing.py hardware_parameters)."""
    meta = path.with_name("Vtaccel_top__verFiles.dat")
    command, = [line for line in meta.read_text().splitlines() if line.startswith('C "')]
    flags = [t for t in command[3:-1].split() if t.startswith("-G")]
    need(len(flags) == len({x.split("=")[0] for x in flags}), "repeated Verilator parameter")
    params = dict(t[2:].split("=", 1) for t in flags)
    need(params.get("GEMV_ENABLE") == f"1'b{gemv}", f"runner GEMV_ENABLE is {params.get('GEMV_ENABLE')}, expected {gemv}")
    return {"path": str(path), "sha256": sha_file(path), "parameters": params,
            "verfiles_sha256": sha_file(meta)}


def counters(stats):
    """experiments/evaluation/modern.py counters() without its head-width-16 constants."""
    busy = stats["busy_cycles"]
    vector = stats["vector_busy_cycles"]
    port = stats["port_a"]
    need(port["sys_lost"] == 0 and port["sys_lost_write"] == 0 and vector <= busy["systolic"],
         "lost SRAM access or busy counters")
    row = {k: stats.get(k) for k in (
        "cycles", "retired_instructions", "instruction_read_count", "vector_dispatches", "vector_busy_cycles",
        "fetch_ar_stall_cycles", "sync_wait_cycles", "dma", "port_a", "systolic_phases", "configuration",
        "array_steps", "sram_accesses")}
    row["busy_cycles"] = {"array": busy["systolic"] - vector, "vector": vector,
                          "helper": busy["helper"], "sfu": busy["sfu"]}
    return row


def diff_report(a: bytes, b: bytes, layout):
    x, y = np.frombuffer(a, np.uint8), np.frombuffer(b, np.uint8)
    idx = np.flatnonzero(x != y)
    regions = {"weights": (0, layout["weights_bytes"]),
               "scratch": (layout["weights_bytes"], layout["logits_offset"]),
               "logits": (layout["logits_offset"], layout["kv_offset"]),
               "kv": (layout["kv_offset"], layout["kv_offset"] + layout["kv_bytes"]),
               "tail": (layout["kv_offset"] + layout["kv_bytes"], len(a))}
    out = {"differing_bytes": int(idx.size),
           "by_region": {k: int(((idx >= lo) & (idx < hi)).sum()) for k, (lo, hi) in regions.items()}}
    if idx.size:
        out.update(first=int(idx[0]), last=int(idx[-1]),
                   sample=[[int(i), int(x[i]), int(y[i])] for i in idx[:64]])
    return out


def cmd_run(args):
    from tools.benchmark_support import check_runner_freshness
    from tools.optimization_matrix import run_preserved
    name, batch = args.variant, args.batch
    v = VARIANTS[name]
    model = Model(args)
    block = tuple(model.spec["blocks"][args.block])
    work = Path(args.work)
    tag = f"b{batch}_{name}" + (f"@{args.runner_role}" if args.runner_role else "")
    done = work / "steps" / tag / f"block_{block[0]}.json"
    need(not done.exists(), f"{done} exists: this block is already complete")
    role = args.runner_role or v["runner"]
    runner = Path(args.runner).resolve()
    hw = runner_identity(runner, 0 if role == "off" else 1)
    source_root = Path(args.pilot_src if role == "pilot" else args.stock_src)
    check_runner_freshness(source_root, runner)
    plan = json.loads((work / "plan" / f"b{batch}_{name}.json").read_text())
    need(not plan.get("unsupported"), f"{tag} is recorded as unsupported in the plan: {plan.get('unsupported')}")
    if v.get("trim"):
        install_trim_emitter(args)
    tiny, seconds = build_variant(args, model, name, batch)
    need(program_hashes(tiny) == plan["hashes"], "this compile differs from the recorded plan")
    scans = {s: scan(getattr(tiny.build.bundle, s + "_instrs")) for s in ("prefill", "decode")}
    ref = load_reference(args, batch, tiny, model, through=block[-1])
    builder = token_builder(args)
    base = None
    if not args.no_relocate:
        bases = json.loads((work / "plan" / "bases.json").read_text())
        base = int(bases[f"b{batch}"])
    active = bool(v.get("active"))
    prev = checkpoint(args, batch, block[0], ref)
    source = "empty" if prev is None else f"software checkpoint after {block[0]} tokens"
    attempt = work / "attempts" / f"{tag}_block{block[0]}_{time.strftime('%Y%m%dT%H%M%S')}"
    attempt.mkdir(parents=True, exist_ok=False)
    rows = []
    for position in block:
        stream = "prefill" if position == 0 else "decode"
        pb, layout, default_base = build_step_program(model, tiny, builder, position, prev, base=base)
        need(default_base == plan["data_base"], "data base differs from the plan")
        image_sha = sha(pb.to_bytes())
        target = ref["targets"][str(position)]
        need(layout["rows"] == target["rows"] and layout["tokens"] == target["tokens"], "reference rows or tokens")
        row = {"variant": name, "batch": batch, "position": position, "stream": stream, "runner_role": role,
               "tokens": layout["tokens"], "stored_rows": layout["rows"], "window": model.window,
               "program_sha256": image_sha, "data_base": int(pb.data_base), "default_data_base": default_base,
               "data_bytes": len(pb.data), "instruction_bytes": len(pb.instructions),
               "input_kv_sha256": sha(prev) if prev is not None else "empty", "input_kv_source": source,
               "weights_sha256": plan["hashes"]["shared_data"], "runner": hw, "compile_seconds": seconds}
        # 1. Software run of exactly this image.
        expected, info = golden_run(pb, layout)
        want = logical(tiny, layout, expected)
        row["software"] = {**info, "data_sha256": sha(expected), "logits_sha256": sha(want[0]), "kv_sha256": sha(want[1])}
        need(sha(want[0]) == target["logits_sha256"] and sha(want[1]) == target["kv_sha256"],
             f"{tag} position {position}: software run of this schedule differs from the stock reference history "
             f"(logits equal: {sha(want[0]) == target['logits_sha256']}, cache equal: {sha(want[1]) == target['kv_sha256']})")
        marks = scans[stream]["marked_rows"]
        if active:
            # 2. Readers of rows the pilot leaves unwritten: the poisoned run must give the same logits and cache.
            poisoned, pinfo = golden_run(pb, layout, poison=True)
            got = logical(tiny, layout, poisoned)
            need(got == want, f"{tag} position {position}: poisoned unwritten rows changed the logits or cache")
            need(pinfo["marked_products"] == len(marks) and pinfo["marked_rows_total"] == sum(marks)
                 and pinfo["marked_nonzero_scores"] > 0, "poisoned run saw other marked products than the program holds")
            row["software_poisoned"] = {**pinfo, "data_sha256": sha(poisoned),
                                        "data_differs_from_plain": diff_report(poisoned, expected, layout)}
            del poisoned
        # 3. Hardware run of the same image.
        with tempfile.TemporaryDirectory(dir=work / "tmp") as tmp:
            folder = Path(tmp) / "run"
            try:
                stats, raw = run_preserved(runner, pb, layout, folder, max_cycles=args.max_cycles, beat_interval=1,
                                           expected_fetch=True, min_free_gib=args.min_free_gib)
            except BaseException:
                # Keep the evidence of a fault, timeout or invalid summary; the program and dump are reproducible.
                for item in ("stdout.log", "stderr.log", "runner.json", "command.json", "storage.json", "layout.json"):
                    if (folder / item).is_file():
                        shutil.copyfile(folder / item, attempt / f"failed_p{position}_{item}")
                save_json(attempt / f"failed_p{position}_step.json", row)
                raise
            log = (folder / "stdout.log").read_text()
            seen = [int(x) for x in re.findall(r"^PILOT_ROWS (\d+)$", log, flags=re.M)]
            save_json(attempt / f"runner_p{position}.json", stats)
            shutil.copyfile(folder / "command.json", attempt / f"command_p{position}.json")
            shutil.copyfile(folder / "storage.json", attempt / f"storage_p{position}.json")
        need(stats["program_sha256"] == image_sha, "program file digest")
        need(seen == marks, f"{tag} position {position}: the controller reported {len(seen)} row-limited products "
                            f"({run_length(seen)[:4]}), the program holds {len(marks)}")
        need(stats["configuration"] == {"sfu_synth_mode": 1, "helper_synth_mode": 1, "fetch_buffer_enabled": True},
             "runner configuration")
        hw_logits, hw_kv = logical(tiny, layout, raw)
        full_equal = raw == expected
        row["hardware"] = {**counters(stats), "wall_time_s": stats["wall_time_s"], "data_sha256": sha(raw),
                           "logits_sha256": sha(hw_logits), "kv_sha256": sha(hw_kv),
                           "equals_software_data": full_equal, "pilot_rows_reported": len(seen),
                           "pilot_rows_rle": run_length(seen)}
        vec = scans[stream]["vector_matmul"]
        need(stats["vector_dispatches"] == vec, f"vector dispatches {stats['vector_dispatches']} != program's {vec}")
        if not full_equal:
            report = diff_report(raw, expected, layout)
            report.update(logits_equal=hw_logits == want[0], kv_equal=hw_kv == want[1], program_sha256=image_sha)
            save_json(attempt / f"mismatch_p{position}.json", report)
            (attempt / f"hardware_logits_p{position}.bin").write_bytes(hw_logits)
            (attempt / f"hardware_kv_p{position}.z").write_bytes(pack(hw_kv))
            raise RuntimeError(f"CHECK FAILED: {tag} position {position}: hardware data differs from the software run "
                               f"of the same program: {json.dumps({k: report[k] for k in ('differing_bytes', 'by_region', 'logits_equal', 'kv_equal')})}")
        need((hw_logits, hw_kv) == want, "hardware logits or cache differ")
        before = prev if prev is not None else bytes(len(hw_kv))
        row["kv_bytes_changed"] = int(np.count_nonzero(np.frombuffer(before, np.uint8) != np.frombuffer(hw_kv, np.uint8)))
        row["passed"] = True
        rows.append(row)
        save_json(attempt / f"step_p{position}.json", row)
        print(f"{tag} p{position} {stats['cycles']} cycles, exact; software {info['seconds']:.0f} s, "
              f"hardware {stats['wall_time_s']:.0f} s, {stats['cycles'] / max(stats['wall_time_s'], 1e-9):.0f} cycles/s",
              flush=True)
        prev = hw_kv
        source = f"this schedule's own hardware output of position {position}"
        del expected, raw, pb
        gc.collect()
    save_json(done, {"variant": name, "batch": batch, "block": list(block), "attempt": attempt.name,
                     "reference_history_complete_when_run": bool(ref.get("complete")),
                     "steps": rows, "passed": True, "peak_rss_bytes": peak_rss_bytes()}, exclusive=True)
    print(f"{tag} block {list(block)} complete")


# ---------------------------------------------------------------------------------------------------------------
class RecordingScales(dict):
    """The scale map handed to the code generators, with every .get() lookup recorded.  Values are unchanged."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.hits, self.misses = {}, {}

    def get(self, key, default=None):
        if key in self:
            self.hits[key] = self.hits.get(key, 0) + 1
            return dict.__getitem__(self, key)
        self.misses.setdefault(key, set()).add(repr(default))
        return default


def cmd_scale_lookups(args):
    """Diagnostic: which scale names does this schedule's compile look up, and which fall back to a default?

    Only the lookups made through the code generators' map are seen (taccel/compiler/codegen.py); the program this
    compile produces must equal the planned program, so the recording changes nothing.
    """
    import taccel.runtime.tiny_fixture as tf
    model = Model(args)
    name, batch = args.variant, args.batch
    plan = json.loads((Path(args.work) / "plan" / f"b{batch}_{name}.json").read_text())
    real = tf.build_decoder_program_bundle
    seen = []

    def wrapped(*a, **k):
        need("calibration_scales" in k, "scale map is not passed by keyword")
        k["calibration_scales"] = RecordingScales(k["calibration_scales"])
        seen.append(k["calibration_scales"])
        return real(*a, **k)

    tf.build_decoder_program_bundle = wrapped
    try:
        tiny, _ = build_variant(args, model, name, batch)
    finally:
        tf.build_decoder_program_bundle = real
    need(program_hashes(tiny) == plan["hashes"], "recording changed the compiled program")
    need(len(seen) == 1, "expected one bundle build")
    rec = seen[0]

    def pattern(key):
        return re.sub(r"\d+", "N", str(key))

    groups = {}
    for key, defaults in rec.misses.items():
        g = groups.setdefault(pattern(key), {"keys": 0, "defaults": set(), "example": str(key)})
        g["keys"] += 1
        g["defaults"] |= defaults
    hit_groups = {}
    for key in rec.hits:
        hit_groups[pattern(key)] = hit_groups.get(pattern(key), 0) + 1
    unused = {}
    for key in rec:
        if key not in rec.hits:
            unused[pattern(key)] = unused.get(pattern(key), 0) + 1
    out = {"variant": name, "batch": batch, "hashes_equal_plan": True, "scale_map_entries": len(rec),
           "distinct_names_found": len(rec.hits), "distinct_names_missing": len(rec.misses),
           "missing_by_pattern": {k: {"names": v["keys"], "default_used": sorted(v["defaults"]), "example": v["example"]}
                                  for k, v in sorted(groups.items())},
           "found_by_pattern": dict(sorted(hit_groups.items())),
           "map_entries_never_looked_up_by_pattern": dict(sorted(unused.items())),
           "scope": "lookups through the map given to build_decoder_program_bundle via dict.get only"}
    save_json(Path(args.work) / "plan" / f"scales_b{batch}_{name}.json", out, exclusive=True)
    print(json.dumps(out, indent=1)[:6000])


def cmd_bases(args):
    """One common data address per batch size: the largest default over all planned variants (gpt.py programs_for)."""
    plan = Path(args.work) / "plan"
    out = {}
    detail = {}
    for f in sorted(plan.glob("b[0-9]*_*.json")):
        if f.name == "bases.json" or f.name.startswith("scales_"):
            continue
        r = json.loads(f.read_text())
        key = f"b{r['batch']}"
        out[key] = max(out.get(key, 0), int(r["data_base"]))
        detail.setdefault(key, {})[r["variant"]] = int(r["data_base"])
    save_json(plan / "bases.json", {**out, "defaults": detail}, exclusive=True)
    print(json.dumps({**out, "defaults": detail}))


def cmd_check_setup(args):
    """The cached model must be the one the quality gate compiled: same scales digest, same three program digests."""
    require_tree(args, "stock")
    model = Model(args)
    report = json.loads(Path(args.quality_report).read_text())
    want_scales = report["scales_sha256"]
    want = report["compiled"]["program_sha256"]
    window = int(report["compiled"]["attention_window"])
    import tools.w8a16_quality_gate as gate
    got_scales = gate.canonical_hash(model.scales)
    tiny = model.compile(1, window=window)
    b = tiny.build.bundle
    got = {n: sha(getattr(b, n)) for n in ("prefill_instrs", "decode_instrs", "shared_data")}
    need(report.get("passed") is True and report.get("status") == "passed", "the quality gate did not pass")
    retained = json.loads(Path(args.quality_report).with_name("scales.json").read_text())
    retained = {str(k): float(x) for k, x in retained.items()}
    result = {"quality_report": str(args.quality_report), "window": window, "scales_expected": want_scales,
              "scales_got": got_scales, "programs_expected": want, "programs_got": got,
              "scale_map_entries": len(model.scales), "scale_map_equals_retained_scales_json": retained == model.scales,
              "passed": got_scales == want_scales and got == want and retained == model.scales}
    save_json(Path(args.work) / "model" / "check_setup.json", result, exclusive=True)
    print(json.dumps(result, indent=1))
    need(result["passed"], "cached model differs from the quality gate's compiled model")


def cmd_summary(args):
    work = Path(args.work)
    rows = []
    for f in sorted((work / "steps").glob("*/block_*.json")):
        blk = json.loads(f.read_text())
        for s in blk["steps"]:
            rows.append({"tag": f.parent.name, **s})
    by_key = {}
    for r in rows:
        by_key.setdefault((r["batch"], r["position"]), []).append(r)
    checks = []
    for (batch, position), group in sorted(by_key.items()):
        logits = {r["hardware"]["logits_sha256"] for r in group}
        kv = {r["hardware"]["kv_sha256"] for r in group}
        weights = {r["weights_sha256"] for r in group}
        checks.append({"batch": batch, "position": position, "schedules": sorted(r["tag"] for r in group),
                       "logits_identical": len(logits) == 1, "kv_identical": len(kv) == 1,
                       "weights_identical": len(weights) == 1})
    fields = ["tag", "batch", "position", "stream", "runner_role", "cycles", "array_busy", "vector_busy",
              "helper_busy", "sfu_busy", "array_steps", "vector_dispatches", "retired_instructions",
              "dma_read_bytes", "dma_write_bytes", "dma_accepted_bytes", "dma_beats", "dma_bursts",
              "service_bytes_per_cycle", "service_fraction_of_16_bytes_per_cycle",
              "tokens_per_s_at_30ns", "tokens_per_s_at_40ns",
              "fetch_ar_stall_cycles", "sync_wait_cycles", "kv_bytes_changed", "marked_products",
              "software_seconds", "hardware_seconds", "program_sha256", "logits_sha256", "kv_sha256",
              "input_kv_source"]
    lines = [",".join(fields)]
    for r in rows:
        h = r["hardware"]
        dma = h["dma"]
        rec = {"tag": r["tag"], "batch": r["batch"], "position": r["position"], "stream": r["stream"],
               "runner_role": r["runner_role"], "cycles": h["cycles"], "array_busy": h["busy_cycles"]["array"],
               "vector_busy": h["busy_cycles"]["vector"], "helper_busy": h["busy_cycles"]["helper"],
               "sfu_busy": h["busy_cycles"]["sfu"], "array_steps": h.get("array_steps"),
               "vector_dispatches": h["vector_dispatches"], "retired_instructions": h["retired_instructions"],
               "dma_read_bytes": dma.get("read_bytes"), "dma_write_bytes": dma.get("write_bytes"),
               "dma_accepted_bytes": dma.get("accepted_bytes"),
               "dma_beats": dma.get("beat_count"), "dma_bursts": dma.get("burst_count"),
               # Realized memory service: bytes the memory interface actually moved per elapsed cycle.  The memory
               # model was run at one 16-byte beat per cycle (--fast-beats --beat-interval 1), so 16 is the ceiling.
               "service_bytes_per_cycle": round(dma["accepted_bytes"] / h["cycles"], 6),
               "service_fraction_of_16_bytes_per_cycle": round(dma["accepted_bytes"] / h["cycles"] / 16, 6),
               # Assumed clocks only (experiments/cost/README.md block-level STA periods); not measured silicon.
               "tokens_per_s_at_30ns": round(r["batch"] / (h["cycles"] * 30e-9), 4),
               "tokens_per_s_at_40ns": round(r["batch"] / (h["cycles"] * 40e-9), 4),
               "fetch_ar_stall_cycles": h["fetch_ar_stall_cycles"], "sync_wait_cycles": h["sync_wait_cycles"],
               "kv_bytes_changed": r["kv_bytes_changed"], "marked_products": h["pilot_rows_reported"],
               "software_seconds": round(r["software"]["seconds"], 1), "hardware_seconds": round(h["wall_time_s"], 1),
               "program_sha256": r["program_sha256"], "logits_sha256": h["logits_sha256"],
               "kv_sha256": h["kv_sha256"], "input_kv_source": '"' + r["input_kv_source"] + '"'}
        lines.append(",".join(str(rec[k]) for k in fields))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "steps.csv").write_text("\n".join(lines) + "\n")
    totals = {}
    for r in rows:
        t = totals.setdefault(r["tag"], {"tag": r["tag"], "batch": r["batch"], "steps": 0, "positions": [],
                                         "cycles": 0, "tokens": 0, "hardware_seconds": 0.0})
        t["steps"] += 1
        t["positions"].append(r["position"])
        t["cycles"] += r["hardware"]["cycles"]
        t["tokens"] += r["batch"]
        t["hardware_seconds"] += r["hardware"]["wall_time_s"]
    for t in totals.values():
        t["mean_cycles_per_step"] = t["cycles"] / t["steps"]
        t["tokens_per_s_at_30ns"] = t["tokens"] / (t["cycles"] * 30e-9)
        t["tokens_per_s_at_40ns"] = t["tokens"] / (t["cycles"] * 40e-9)
        t["simulated_cycles_per_wall_second"] = t["cycles"] / max(t["hardware_seconds"], 1e-9)
    save_json(out / "totals_by_schedule.json", sorted(totals.values(), key=lambda t: (t["batch"], t["tag"])))
    save_json(out / "cross_schedule_checks.json", checks)
    bad = [c for c in checks if not (c["logits_identical"] and c["kv_identical"] and c["weights_identical"])]
    print(len(rows), "step records;", len(checks), "positions compared;", len(bad), "with differing logits or cache")
    need(not bad, f"schedules disagree: {bad[:3]}")
    history = {}
    for batch in sorted({r["batch"] for r in rows}):
        ref = json.loads((work / f"ref_b{batch}" / "reference.json").read_text())
        history[f"b{batch}"] = {"complete": bool(ref.get("complete")), "complete_through": ref.get("complete_through"),
                                "negative_control_changed_logits": bool(ref.get("negative_control_changed_logits"))}
    save_json(out / "reference_history_status.json", history)
    print("software history:", json.dumps(history))
    need(all(h["complete"] and h["negative_control_changed_logits"] for h in history.values()),
         "a software history is incomplete; the step records stand, the summary is not final")


def main():
    need(__debug__ and not os.environ.get("PYTHONOPTIMIZE"), "run without -O")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("setup", "check-setup", "compile", "bases", "reference", "run", "summary",
                                       "frozen", "scale-lookups"))
    p.add_argument("--work", required=True)
    p.add_argument("--model", choices=tuple(MODELS), default="gpt2")
    p.add_argument("--stock-src", required=True, help="unpatched worktree root")
    p.add_argument("--pilot-src", required=True, help="<pilot work>/scratch/src")
    p.add_argument("--fixtures"), p.add_argument("--streams"), p.add_argument("--quality-report")
    p.add_argument("--variant", choices=tuple(VARIANTS)), p.add_argument("--batch", type=int, choices=(1, 16))
    p.add_argument("--block", type=int), p.add_argument("--runner"), p.add_argument("--runner-role", choices=("off", "on", "pilot"))
    p.add_argument("--max-cycles", type=int, default=400_000_000)
    p.add_argument("--min-free-gib", type=float, default=8)
    p.add_argument("--no-relocate", action="store_true")
    p.add_argument("--resume", action="store_true"), p.add_argument("--last", type=int)
    p.add_argument("--out")
    args = p.parse_args()
    Path(args.work, "tmp").mkdir(parents=True, exist_ok=True)
    if args.command == "frozen":
        print(json.dumps(frozen_identity(args), indent=1))
        return
    {"setup": gpt2_setup, "check-setup": cmd_check_setup, "compile": cmd_compile, "bases": cmd_bases,
     "reference": cmd_reference, "run": cmd_run, "summary": cmd_summary,
     "scale-lookups": cmd_scale_lookups}[args.command](args)


if __name__ == "__main__":
    main()
