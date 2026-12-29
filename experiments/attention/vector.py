"""Compare two consecutive decode steps with identical history on the integrated RTL."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from numpy_weights import make
from taccel.compiler.options import CompilerOptions
from taccel.golden_model.simulator import Simulator
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import Step, build_program, inspect_output, run_preserved


ROOT = Path(__file__).resolve().parents[2]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def outputs(tiny, layout, dump):
    _, kv = inspect_output(dump, layout, tiny.build.bundle.shared_data)
    # Compare every logical vocabulary element bit for bit, excluding row padding.
    start, stride = layout["logits_offset"], layout["logits_row_bytes"]
    logits = b"".join(dump[start + row * stride:start + row * stride + 2 * layout["vocab_size"]]
                      for row in range(layout["rows"]))
    if not any(kv) or not np.any(np.frombuffer(logits, "<f2")):
        raise ValueError("Expected nonzero weights to exercise the decoder")
    return logits, kv


def golden(tiny, step, previous):
    program, layout = build_program(tiny, step, previous)
    sim = Simulator()
    sim.load_program(program)
    sim.run()
    if not sim.state.halted:
        raise RuntimeError("Golden decoder did not halt")
    start = layout["data_base"]
    data = bytes(sim.state.dram[start:start + layout["data_bytes"]])
    return outputs(tiny, layout, data)


def compare(runner, out, *, batch, start, interval, keep):
    check_runner_freshness(ROOT, runner)
    prompt = 16 if batch == 1 else 1
    if not prompt <= start <= 62:
        raise ValueError("Start after the prompt and leave room for a second token")
    out.mkdir(parents=True, exist_ok=False)
    weights = make()
    builds = {
        name: build_stage3_tiny_decoder_bundle(
            weights, calibration_scales={}, batch=batch, smoke_decode_steps=63,
            prefill_tokens=prompt, compiler_options=CompilerOptions(qkt_vector=enabled),
        )
        for name, enabled in (("array", False), ("vector", True))
    }
    reference = builds["array"]
    baseline, candidate = (t.build.bundle for t in builds.values())
    if baseline.shared_data != candidate.shared_data or baseline.prefill_instrs != candidate.prefill_instrs:
        raise ValueError("The optimization changed shared data or the prefill stream")
    report = {
        "source": source_identity(ROOT), "runner_sha256": sha256_file(runner),
        "batch": batch, "window": 64, "prompt": prompt, "interval": interval,
        "prefill_sha256": sha(baseline.prefill_instrs), "weights_sha256": sha(baseline.shared_data),
        "steps": [], "passed": False,
    }
    # One software history. Each runner must then use its own complete output
    # cache, including the unmodified tail, as input to the next step.
    def step(position):
        rows = prompt if position == 0 and batch == 1 else batch
        return Step(f"p{position}", "prefill" if position == 0 else "decode", position, rows, True)

    previous = None
    for pos in [0, *range(prompt, start)]:
        _, previous = golden(reference, step(pos), previous)
    report["checkpoint_sha256"] = sha(previous)
    history = dict.fromkeys(builds, previous)
    for pos in (start, start + 1):
        st = step(pos)
        target = golden(reference, st, previous)
        if pos == start and golden(reference, st, None)[0] == target[0]:
            raise ValueError("Clearing the cache did not change the logical logits")
        row = {"position": pos, "input_kv": sha(previous), "logits": sha(target[0]),
               "output_kv": sha(target[1])}
        for name, tiny in builds.items():
            if history[name] != previous:
                raise ValueError(f"Invalid cache continuation at {name} position {pos}")
            if name == "vector" and golden(tiny, st, previous) != target:
                raise ValueError(f"Vector software mismatch at position {pos}")
            pb, layout = build_program(tiny, st, history[name])
            begin = layout["kv_offset"]
            if pb.data[begin:begin + len(previous)] != previous:
                raise ValueError("Program lacks the complete checkpoint")
            with TemporaryDirectory(dir=out) as work:
                save = keep and name == "vector" and pos == start + 1
                folder = out / "replay" if save else Path(work) / "rtl"
                summary, data = run_preserved(
                    runner, pb, layout, folder, max_cycles=6000000,
                    beat_interval=interval, expected_fetch=True,
                )
                got = outputs(tiny, layout, data)
                if got != target:
                    raise ValueError(f"RTL mismatch at {name} position {pos}")
                if save:
                    (folder / "expected.logits").write_bytes(target[0])
                    (folder / "expected.kv").write_bytes(target[1])
            history[name] = got[1]
            calls = 2 * 4 * batch if name == "vector" else 0
            if (summary["vector_dispatches"] != calls
                    or summary["vector_busy_cycles"] != calls * 4 * (16 + 13)):
                raise ValueError(f"Incorrect vector coverage for {name}")
            row[name] = {key: summary[key] for key in (
                "program_sha256", "cycles", "retired_instructions", "dma", "port_a",
                "vector_dispatches", "vector_busy_cycles", "busy_cycles", "sync_wait_cycles",
            )}
            print(batch, pos, name, summary["cycles"], "cycles, exact", flush=True)
        previous = target[1]
        report["steps"].append(row)
    report["passed"] = True
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 16, 32), required=True)
    parser.add_argument("--start", type=int, default=62)
    parser.add_argument("--interval", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--keep", action="store_true", help="Keep the last vector replay")
    args = parser.parse_args()
    compare(**vars(args))
