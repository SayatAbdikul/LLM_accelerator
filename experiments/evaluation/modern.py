"""Check small grouped-query decoder schedules at long contexts, one job at a time."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import tempfile
import time

from history import CAPACITY, FAMILIES, branch, decoder_for, hash_bytes, prefix_tokens
from pacing import hardware_parameters, validate_instrumentation
from row_reference import differences, evaluate
from taccel.compiler.options import CompilerOptions
from taccel.isa.opcodes import MATMUL_VECTOR_MAX_KEYS
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import run_preserved
from tools.verify_modern_decoder import golden

ROOT = Path(__file__).resolve().parents[2]
BATCHES = (1, 2, 4, 8, 16, 32)
MEMORY_BYTES = 16 * 1024**2


def workloads(decoder, history, n, batch, prefill, *, compare_row=False):
    if prefill:
        if batch != 1 or not 1 <= n <= 128:
            raise ValueError("Use one prompt of at most 128 tokens")
        cache, ids = None, prefix_tokens()[:, :n]
    else:
        cache, ids = branch(decoder, history, n, batch)
    programs = [decoder.compile(ids, cache=cache, options=CompilerOptions(qkt_vector=v))
                for v in (False, True)]
    a, v = programs
    expected = 0 if prefill or n > MATMUL_VECTOR_MAX_KEYS else batch * 8
    if a.vector_ops or v.vector_ops != expected:
        raise ValueError("Unexpected compiler decision")
    if a.binary.data != v.binary.data or a.binary.data_base != v.binary.data_base:
        raise ValueError("Schedules have different memory inputs")
    if not expected and a.binary.to_bytes() != v.binary.to_bytes():
        raise ValueError("Control should use the identical program")
    if any(p.binary.data_base + len(p.binary.data) > MEMORY_BYTES for p in programs):
        raise ValueError("Program exceeds the test memory")
    if cache and a.binary.data[a.cache_offset:] != cache.data:
        raise ValueError("Checkpoint was not installed")
    references = [golden(a)]
    references.append(golden(v) if expected else references[0])
    outputs = [p.outputs(ref) for p, ref in zip(programs, references)]
    if (outputs[0][0].tobytes() != outputs[1][0].tobytes() or
            outputs[0][1] != outputs[1][1]):
        raise ValueError("Logical outputs disagree across software schedules")
    if not compare_row:
        return programs, references
    physical = [evaluate(a)]
    physical.append(evaluate(v) if expected else physical[0])
    if physical[0] != physical[1]:
        raise ValueError("Row references disagree across schedules")
    comparisons = [differences(p, x, y) | {"stock_data_sha256": hash_bytes(x)}
                   for p, x, y in zip(programs, references, physical)]
    return programs, physical, comparisons


def counters(stats, n, calls):
    vector = stats["vector_busy_cycles"]
    if stats["vector_dispatches"] != calls or vector != calls * 29 * ((n + 15) // 16):
        raise ValueError("Unexpected vector dispatches or cycles")
    busy = stats["busy_cycles"]
    row = {k: stats[k] for k in (
        "program_sha256", "cycles", "retired_instructions", "instruction_read_count",
        "vector_dispatches", "fetch_ar_stall_cycles", "dma", "sync_wait_cycles",
        "port_a", "systolic_phases", "configuration", "array_steps", "sram_accesses")}
    row["busy_cycles"] = {"array": busy["systolic"] - vector, "vector": vector,
                          "helper": busy["helper"], "sfu": busy["sfu"]}
    validate_instrumentation(row)
    return row


def execute(runner, program, reference, *, n, active, interval, out):
    binary = program.binary
    marks = 0
    if active:
        from active import mark_rows
        binary, marks = mark_rows(binary)
        if not marks:
            raise ValueError("Expected marked single-row array work")
    layout = {"data_base": binary.data_base, "data_bytes": len(binary.data)}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        run = Path(tmp) / "run"
        stats, raw = run_preserved(runner, binary, layout, run, max_cycles=60_000_000,
                                   beat_interval=interval, expected_fetch=True, min_free_gib=2)
        if active:
            seen = (run / "stdout.log").read_text().splitlines().count("PILOT_ROWS 1")
            if marks != seen:
                raise ValueError(f"Expected {marks} active products, observed {seen}")
    if raw != reference:
        raise ValueError(f"Hardware mismatch for {n} keys, active={active}, "
                         f"vector_ops={program.vector_ops}, interval={interval}")
    logits, cache = program.outputs(raw)
    row = counters(stats, n, program.vector_ops)
    row.update(active_products=marks, input_data_sha256=hash_bytes(binary.data),
               input_kv_sha256=hash_bytes(binary.data[program.cache_offset:]),
               output_data_sha256=hash_bytes(raw), kv_sha256=hash_bytes(cache.data),
               logits_sha256=hash_bytes(logits.tobytes()), data_base=binary.data_base,
               data_bytes=len(binary.data), wall_seconds=stats["wall_time_s"])
    return row


def run(args):
    check_runner_freshness(ROOT, args.array)
    check_runner_freshness(ROOT, args.vector)
    params = hardware_parameters(args.array, 0)
    if (params != hardware_parameters(args.vector, 1) or
            params["DRAM_SIZE"] != str(MEMORY_BYTES)):
        raise ValueError("Mismatch between runner configurations")
    runners = {"array": args.array, "vector": args.vector}
    if args.active:
        check_runner_freshness(ROOT, args.active)
        if hardware_parameters(args.active, 1) != params:
            raise ValueError("Pilot parameters do not match the regular runners")
        runners.update(active=args.active, combined=args.active)
    if args.only_active:
        if not args.active:
            raise ValueError("Active-row runner required")
        runners = {name: runners[name] for name in ("active", "combined")}
    hashes = {name: sha256_file(path) for name, path in runners.items()}
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, common_parameters=params, source=source_identity(ROOT),
                  reference="serial_softmax" if args.row_reference else "stock",
                  runners=hashes, capacity=CAPACITY, rows=[])
    start = time.monotonic()
    for family in args.families:
        decoder = decoder_for(family)
        for n in args.keys:
            for batch in args.batches:
                programs, refs, *audit = workloads(decoder, args.history / family, n, batch,
                                                   args.prefill, compare_row=args.row_reference)
                for interval in args.intervals:
                    for name, runner in runners.items():
                        v = int(name in ("vector", "combined"))
                        row = execute(runner, programs[v], refs[v], active=name in ("active", "combined"),
                                      n=n, interval=interval, out=args.out)
                        if audit:
                            row.update(audit[0][v])
                        row.update(family=family, mode=name, phase="prefill" if args.prefill else "decode",
                                   live_keys=n, batch=batch, interval=interval, capacity=CAPACITY,
                                   tokens=batch * programs[v].steps, model_id=programs[v].model_id)
                        report["rows"].append(row)
                        print(family, n, batch, interval, name, row["cycles"], "cycles",
                              round(row["wall_seconds"], 2), "seconds", flush=True)
                    (args.out / "partial.json").write_text(json.dumps(report) + "\n")
    if hashes != {name: sha256_file(path) for name, path in runners.items()}:
        raise ValueError("Runner changed during sweep")
    report.update(passed=True, wall_seconds=time.monotonic()-start,
                  host_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  child_peak_rss_native=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "partial.json").unlink()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("array", "vector", "history", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--active", type=Path, help="optional isolated active-row pilot")
    cli.add_argument("--only-active", action="store_true")
    cli.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    cli.add_argument("--keys", type=int, nargs="+", default=[128, 256, 512])
    cli.add_argument("--batches", type=int, nargs="+", choices=BATCHES, default=BATCHES)
    cli.add_argument("--intervals", type=int, nargs="+", choices=(1, 2, 4), default=[1])
    cli.add_argument("--prefill", action="store_true")
    cli.add_argument("--row-reference", action="store_true",
                     help="require exact serial-softmax results and record all stock differences")
    run(cli.parse_args())
