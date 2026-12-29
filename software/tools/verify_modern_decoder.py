"""Check self-contained Llama and Qwen2 programs on the integrated hardware simulator."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from taccel.compiler.frontend.modern import tiny_modern_model
from taccel.compiler.modern_decoder import ModernDecoder, ModernProgram
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.runtime.modern_reference import reference_logits
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import run_preserved


ROOT = Path(__file__).resolve().parents[2]


def golden(p: ModernProgram) -> bytes:
    sim = Simulator()
    sim.load_program(p.binary)
    sim.run()
    if not sim.state.halted:
        raise ValueError("Reference program did not halt")
    begin = p.binary.data_base
    return bytes(sim.state.dram[begin:begin + len(p.binary.data)])


def _hardware(p, runner, directory, expected, keep):
    b = p.binary
    layout = {"data_base": b.data_base, "data_bytes": len(b.data),
              "logits_offset": p.logits_offset, "kv_offset": p.cache_offset,
              "kv_bytes": p.layout.kv_cache_size, "start": p.start,
              "batch": p.layout.n_streams, "steps": p.steps, "vocab_size": p.vocab_size}
    limit = max(4_000_000, 150_000 * p.layout.n_streams * p.steps)
    summary, raw = run_preserved(runner, b, layout, directory, max_cycles=limit,
                                 beat_interval=1, expected_fetch=True)
    output, history = p.outputs(raw)
    if raw != expected:
        diff = np.flatnonzero(np.frombuffer(raw, np.uint8) != np.frombuffer(expected, np.uint8))
        raise ValueError(f"{len(diff)} different bytes at position {p.start}. "
                         f"First data offset {diff[0]}, logits {p.logits_offset}, cache {p.cache_offset}")
    if summary["vector_dispatches"] != p.vector_ops:
        raise ValueError("Missing or unexpected vector execution")
    if keep:
        (directory / "expected.logits").write_bytes(output.tobytes())
        (directory / "expected.kv").write_bytes(history.data)
    return history, {key: summary[key] for key in (
        "program_sha256", "cycles", "retired_instructions", "vector_dispatches",
        "vector_busy_cycles", "dma", "busy_cycles", "sync_wait_cycles",
    )}


def verify(runner: Path, out: Path, family: str, *, batch=1, prompt=3, checkpoint=False,
           keep=False):
    """Run the prompt once and continue each schedule with its own hardware cache."""
    check_runner_freshness(ROOT, runner)
    if not 1 <= prompt <= 62 or batch not in (1, 2):
        raise ValueError("Use a 1..62 token prompt and batch 1 or 2")
    out.mkdir(parents=True, exist_ok=False)
    model = tiny_modern_model(family)
    decoder = ModernDecoder(model, capacity=prompt + 2)
    c = model.config
    tokens = np.random.default_rng(41).integers(0, c.vocab_size, (batch, prompt + 2))
    reference = reference_logits(model, tokens)
    report = {
        "source": source_identity(ROOT), "runner_sha256": sha256_file(runner),
        "model": asdict(c), "model_id": decoder.packed.model_id, "tokens": tokens.tolist(),
        "prompt": prompt, "batch": batch, "software_checkpoint": checkpoint,
        "steps": [], "passed": False,
    }
    inputs = {"array": None, "vector": None}
    for start, length in ((0, prompt), (prompt, 1), (prompt + 1, 1)):
        ids = tokens[:, start:start + length]
        array = decoder.compile(ids, cache=inputs["array"])
        vector = decoder.compile(ids, cache=inputs["vector"], options=CompilerOptions(qkt_vector=True))
        if (array.binary.data != vector.binary.data or
                (start == 0 and array.binary.instructions != vector.binary.instructions)):
            raise ValueError("Different input memory or prefill schedule")
        if array.vector_ops or vector.vector_ops != (batch*c.n_layer*c.n_head if start else 0):
            raise ValueError("Unexpected query-key schedule")
        expected = golden(array)
        if start and golden(vector) != expected:
            raise ValueError("The two software schedules disagree")
        output, history = array.outputs(expected)
        dense = reference[:, start:start + length]
        logits = output.astype(np.float32)
        cosine = np.sum(logits*dense, axis=-1) / (
            np.linalg.norm(logits, axis=-1) * np.linalg.norm(dense, axis=-1))
        if not np.all(cosine > 0.99) or not any(history.data):
            raise ValueError("Unexpected deviation from the dense fixture or empty history")
        row = {
            "start": start, "steps": length,
            "kv_sha256": sha256(history.data).hexdigest(), "kv_bytes": len(history.data),
            "logits_sha256": sha256(output.tobytes()).hexdigest(),
            "min_cosine_fp32": float(cosine.min()),
            "max_abs_error_fp32": float(np.max(np.abs(logits-dense))),
            "top1_matches": int(np.sum(logits.argmax(-1) == dense.argmax(-1))),
        }
        if start == 0 and checkpoint:
            inputs = dict.fromkeys(inputs, history)
        else:
            cases = {"array": array, "vector": vector} if start else {"prefill": array}
            for name, program in cases.items():
                save = keep and name == "vector" and start == prompt + 1
                with TemporaryDirectory(dir=out) as tmp:
                    folder = out / "replay" if save else Path(tmp) / "run"
                    cache, stats = _hardware(program, runner, folder, expected, save)
                if name == "prefill":
                    inputs = dict.fromkeys(inputs, cache)
                else:
                    inputs[name] = cache
                row[name] = stats
                print(f"{family} B{batch} {name} start={start} cycles={stats['cycles']} exact",
                      flush=True)
        report["steps"].append(row)
    report["passed"] = True
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("family", choices=("llama", "qwen2"))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--prompt", type=int, default=3)
    parser.add_argument("--checkpoint", action="store_true", help="Build prompt cache in software")
    parser.add_argument("--keep", action="store_true", help="Retain the final hardware replay")
    verify(**vars(parser.parse_args()))
