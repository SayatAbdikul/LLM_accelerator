"""Matched tiny GPT-2 decoder checks with a shared, software-generated prefix.

Run with PYTHONPATH=software:experiments/attention:experiments/cost and
--array RUNNER0 --vector RUNNER1 --out NEW_DIR. Add --active PILOT for
experimental row skipping. A small run uses --keys 128 --batches 1.

The compiler builds each window separately for the generated two-layer model.
Decode consumes the final token in each stream. Prefill is a 16-token control
at position zero for each window. Width 64 and head width 16 describe a tiny
synthetic fixture. It has no trained checkpoint. The stock builder cannot
use batches 2, 4 or 8. A 1024-key window exceeds instruction field limits.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
import time

import numpy as np

from modern import counters
from numpy_weights import make
from pacing import hardware_parameters, simulate
from taccel.assembler.assembler import relocate_set_addr_pairs
from taccel.compiler.kv_cache import build_kv_cache_layout
from taccel.compiler.options import CompilerOptions
from taccel.runtime.tiny_fixture import build_stage3_tiny_decoder_bundle
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import Step, build_program, run_preserved
from vector import golden, outputs

ROOT = Path(__file__).resolve().parents[2]
KEYS = (128, 256, 512)
BATCHES = (1, 16, 32)
MEMORY = 16 * 1024**2


def digest(value):
    return sha256(value).hexdigest()


def weights(n):
    """Extend only learned positional rows, keeping every earlier row identical."""
    if n not in KEYS:
        raise ValueError("Unsupported GPT-2 window")
    payload = make()
    payload["model_args"]["block_size"] = n
    tensors = payload["state_dict"]
    old = tensors["transformer.wpe.weight"]
    rng = np.random.default_rng(65535)
    extra = rng.standard_normal((n - len(old), old.shape[1]), dtype=np.float32)
    tensors["transformer.wpe.weight"] = np.vstack([old, extra * np.float32(.01)])
    return payload


def build(n, batch, vector, *, variable_attention=False, key_prefetch=False):
    return build_stage3_tiny_decoder_bundle(
        weights(n), calibration_scales={}, batch=batch, smoke_decode_steps=n-1,
        prefill_tokens=16 if batch == 1 else 1,
        compiler_options=CompilerOptions(qkt_vector=vector, variable_attention=variable_attention,
                                         key_prefetch=key_prefetch))


def prefix(tiny, n):
    """Advance in 16-token chunks, then use ordinary decode up to n-2."""
    if tiny.n_streams != 1 or not 2 <= n <= tiny.config.max_seq_len:
        raise ValueError("Invalid prefix model")
    if n == 2:
        return bytes(tiny.build.kv_layout.kv_cache_size)
    cache, pos = None, 0
    while pos < n - 2:
        chunk = pos + 16 <= n - 2
        step = Step("history", "prefill" if chunk else "decode", pos, 16 if chunk else 1, True)
        _, cache = golden(tiny, step, cache)
        pos += step.rows
    if not any(cache):
        raise ValueError("Empty history")
    return cache


def expand(cache, config, batch):
    """Copy each single-stream cache entry into the corresponding bank and stream."""
    src = build_kv_cache_layout(config, config.max_seq_len)
    dst = build_kv_cache_layout(config, config.max_seq_len, n_streams=batch)
    if len(cache) != src.kv_cache_size:
        raise ValueError("Wrong prefix size")
    result = bytearray(dst.kv_cache_size)
    for entry in dst.entries:
        original = src.entry(entry.layer, entry.kind, entry.head)
        offset, width = original.byte_offset, entry.span_bytes
        if original.span_bytes != width or any(cache[offset + width - 2 * config.d_head:offset + width]):
            raise ValueError("History extends into the final two token slots")
        result[entry.byte_offset:entry.byte_offset+width] = cache[offset:offset+width]
    return bytes(result)


def branch(tiny, cache, n):
    """The penultimate token differs by stream. Hardware consumes the resulting KV."""
    batch = tiny.n_streams
    shared = expand(cache, tiny.config, batch)
    _, kv = golden(tiny, Step("branch", "decode", n-2, batch, True), shared)
    if kv == shared:
        raise ValueError("The branch did not update the history")
    return kv


def programs_for(builds, step, cache):
    pairs = [build_program(t, step, cache) for t in builds]
    base = max(p.data_base for p, _ in pairs)
    programs = []
    for p, layout in pairs:
        # A different instruction count changes the default data address.
        # Each measured binary has one entry point and no other absolute
        # header pointers, including when its decode stream has multiple rows.
        if base != p.data_base:
            code = bytes(relocate_set_addr_pairs(p.instructions, base - p.data_base))
            p = replace(p, instructions=code, data_base=base)
        if base < len(p.instructions) or base + len(p.data) > MEMORY:
            raise ValueError("Program exceeds the address window")
        if cache is not None and p.data[layout["kv_offset"]:] != cache:
            raise ValueError("Checkpoint was not installed")
        programs.append(p)
    layout = dict(pairs[0][1], data_base=base)
    if (layout != dict(pairs[1][1], data_base=base) or
            programs[0].data != programs[1].data):
        raise ValueError("Mismatched decoder data or layout")
    if step.stream == "prefill" and programs[0].to_bytes() != programs[1].to_bytes():
        raise ValueError("Prefill changed")
    refs = [simulate(p) for p in programs]
    logical = [outputs(t, layout, r) for t, r in zip(builds, refs)]
    if logical[0] != logical[1]:
        raise ValueError("Software schedules disagree on logits or KV")
    return programs, layout, refs, logical[0]


def pilot_reference(program, layout, baseline):
    """Check changed DMA clears on the stock simulator, then check all hardware bytes.

    The simulator computes even the discarded array rows. Their omission must
    leave the same DRAM image for this program. A shorter ABUF clear can change
    later spills to the temporary region between weights and logits.
    """
    transformed = simulate(program)
    begin, end = layout["weights_bytes"], layout["logits_offset"]
    if (transformed[:begin] != baseline[:begin] or transformed[end:] != baseline[end:]):
        raise ValueError("Pilot changed software data outside scratch")
    a = np.frombuffer(transformed, dtype=np.uint8)
    b = np.frombuffer(baseline, dtype=np.uint8)
    return transformed, int(np.count_nonzero(a != b))


def execute(runner, pb, layout, expected, logical, tiny, n, mode, interval, out, prefill,
            *, scheduled_keys=None):
    active = mode in ("active", "combined")
    marks = count = scratch_delta = 0
    if active:
        from gpt_active import mark
        pb, marks, count = mark(pb, n, tiny.n_streams)
        expected, scratch_delta = pilot_reference(pb, layout, expected)
    with TemporaryDirectory(dir=out) as tmp:
        run = Path(tmp) / "run"
        stats, raw = run_preserved(runner, pb, layout, run, max_cycles=60_000_000,
                                   beat_interval=interval, expected_fetch=True, min_free_gib=2)
        if active:
            seen = [s for s in (run / "stdout.log").read_text().splitlines() if s.startswith("PILOT_ROWS")]
            if seen != [f"PILOT_ROWS {count}"] * marks:
                raise ValueError("The active-row controller did not see the expected operations")
    logits, cache = outputs(tiny, layout, raw)
    if raw != expected:
        delta = np.flatnonzero(np.frombuffer(raw, dtype=np.uint8) != np.frombuffer(expected, dtype=np.uint8))
        diagnostic = dict(batch=tiny.n_streams, keys=n, mode=mode, offsets=layout,
                          differing_bytes=len(delta), first=int(delta[0]), last=int(delta[-1]),
                          logits_equal=logits == logical[0], kv_equal=cache == logical[1],
                          hardware_sha256=digest(raw), software_sha256=digest(expected),
                          program_sha256=stats["program_sha256"])
        (out / "mismatch.json").write_text(json.dumps(diagnostic, indent=2) + "\n")
        raise ValueError(f"Hardware data mismatch for {mode}, {n} keys, batch {tiny.n_streams}")
    if (logits, cache) != logical:
        raise ValueError("Hardware logits or KV mismatch")
    calls = tiny.n_streams * 8 if mode in ("vector", "combined") and not prefill else 0
    row = counters(stats, n if scheduled_keys is None else scheduled_keys, calls)
    if "vector_dma_overlap_cycles" in stats:
        row["vector_dma_overlap_cycles"] = stats["vector_dma_overlap_cycles"]
    row.update(family="gpt2", phase="prefill" if prefill else "decode", mode=mode,
               live_keys=n, batch=tiny.n_streams, interval=interval,
               capacity=tiny.config.max_seq_len, tokens=layout["token_rows"],
               active_products=marks, pilot_scratch_bytes_changed=scratch_delta,
               model_id=digest(tiny.build.bundle.shared_data),
               input_kv_sha256=digest(pb.data[layout["kv_offset"]:]),
               output_data_sha256=digest(raw), input_data_sha256=digest(pb.data),
               logits_sha256=digest(logits), kv_sha256=digest(cache),
               data_base=pb.data_base, data_bytes=len(pb.data), wall_seconds=stats["wall_time_s"])
    return row


def run(args):
    runners = {"array": args.array, "vector": args.vector}
    params = hardware_parameters(args.array, 0)
    if params != hardware_parameters(args.vector, 1) or params["DRAM_SIZE"] != str(MEMORY):
        raise ValueError("Incompatible simulator builds")
    if args.active:
        if params != hardware_parameters(args.active, 1):
            raise ValueError("Incompatible active-row simulator build")
        runners["active"] = args.active
        if 1 in args.batches:
            runners["combined"] = args.active
    if args.only_active:
        if not args.active:
            raise ValueError("Missing active-row runner")
        runners = {k:v for k,v in runners.items() if k in ("active", "combined")}
    for runner in set(runners.values()):
        check_runner_freshness(ROOT, runner)
    hashes = {name: sha256_file(path) for name, path in runners.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, source=source_identity(ROOT), common_parameters=params, runners=hashes,
                  history="Shared software prompt to n-2, then distinct per-stream software token.",
                  verification="Full data matches each software program. Logits and KV match across modes.",
                  interval="Requested beat interval, without a measured spacing guarantee.",
                  rows=[])
    start = time.monotonic()
    for n in args.keys:
        initial = build(n, 1, False)
        cache = prefix(initial, n)
        for batch in args.batches:
            builds = [initial if batch == 1 else build(n, batch, False), build(n, batch, True)]
            steps = []
            if batch == 1 and not args.no_prefill and not args.only_active:
                steps.append((Step("prompt", "prefill", 0, 16, True), None))
            steps.append((Step("last", "decode", n-1, batch, True), branch(builds[0], cache, n)))
            for step, history in steps:
                prefill = history is None
                programs, layout, refs, logical = programs_for(builds, step, history)
                for interval in args.intervals:
                    for name, runner in runners.items():
                        if (prefill and name in ("active", "combined")) or (name == "combined" and batch > 1):
                            continue
                        v = int(name in ("vector", "combined"))
                        row = execute(runner, programs[v], layout, refs[v], logical, builds[v],
                                      16 if prefill else n, name, interval, args.out, prefill)
                        report["rows"].append(row)
                        (args.out / "partial.json").write_text(json.dumps(report) + "\n")
                        print("gpt2", n, batch, step.stream, interval, name, row["cycles"],
                              "cycles, exact", round(row["wall_seconds"], 2), "seconds", flush=True)
    if hashes != {name: sha256_file(path) for name, path in runners.items()}:
        raise ValueError("Runner changed during sweep")
    report.update(passed=True, wall_seconds=time.monotonic()-start,
                  host_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  child_peak_rss_native=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "partial.json").unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("array", "vector", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--active", type=Path)
    cli.add_argument("--only-active", action="store_true")
    cli.add_argument("--no-prefill", action="store_true")
    cli.add_argument("--keys", type=int, nargs="+", choices=KEYS, default=KEYS)
    cli.add_argument("--batches", type=int, nargs="+", choices=BATCHES, default=BATCHES)
    cli.add_argument("--intervals", type=int, nargs="+", choices=(1, 2, 4), default=[1])
    run(cli.parse_args())
