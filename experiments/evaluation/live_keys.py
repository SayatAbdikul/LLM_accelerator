"""Compare attention lengths or key prefetch on one compiled GPT-2 window."""
import argparse
import json
from pathlib import Path

import gpt
from pacing import hardware_parameters
from taccel.compiler.variable_attention import VariableAttentionBundle
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import Step


def run(runner, out, capacity, batch, lengths, interval, *, compare_prefetch=False):
    if compare_prefetch and batch == 1:
        raise ValueError("Key prefetch requires packed heads at batch 16 or 32")
    if any(n < 1 or n > capacity for n in lengths):
        raise ValueError("Live keys must fit the compiled window")
    check_runner_freshness(gpt.ROOT, runner)
    params = hardware_parameters(runner, 1)
    if params["DRAM_SIZE"] != str(gpt.MEMORY):
        raise ValueError("Use the 16 MiB vector runner")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(source=source_identity(gpt.ROOT), runner_sha256=sha256_file(runner),
                  parameters=params, rows=[], passed=False)
    builds = [gpt.build(capacity, batch, True, variable_attention=compare_prefetch or candidate,
                        key_prefetch=compare_prefetch and candidate) for candidate in (False, True)]
    if any(not isinstance(t.build.bundle, VariableAttentionBundle)
           for t in (builds if compare_prefetch else builds[1:])):
        raise ValueError("Variable attention fell back to fixed execution")
    single = builds[0] if batch == 1 else gpt.build(capacity, 1, True)
    for live in lengths:
        # Generate the same history for either schedule, independently of sweep order.
        history = None if live == 1 else gpt.branch(builds[0], gpt.prefix(single, live), live)
        step = Step("decode", "decode", live - 1, batch, True)
        programs, layout, refs, logical = gpt.programs_for(builds, step, history)
        if not compare_prefetch and live == capacity and programs[0].instructions != programs[1].instructions:
            raise ValueError("Full-window instructions changed")
        for i, scheduled in enumerate((live if compare_prefetch else capacity, live)):
            row = gpt.execute(runner, programs[i], layout, refs[i], logical, builds[i],
                              live, "vector", interval, out, False, scheduled_keys=scheduled)
            row.update(variable_attention=compare_prefetch or bool(i), key_tiles=(scheduled + 15) // 16)
            if compare_prefetch:
                row.update(key_prefetch=bool(i), vector_dma_overlap_cycles=row.get("vector_dma_overlap_cycles", 0))
            report["rows"].append(row)
        base, candidate = report["rows"][-2:]
        if compare_prefetch:
            if base["vector_dma_overlap_cycles"] or not candidate["vector_dma_overlap_cycles"]:
                raise ValueError("Expected actual vector/DMA overlap only with prefetch enabled")
            for field in ("dma", "sram_accesses", "retired_instructions", "busy_cycles", "vector_dispatches"):
                if base[field] != candidate[field]:
                    raise ValueError(f"Key prefetch changed {field}")
        labels = ("serial", "prefetch") if compare_prefetch else ("fixed", "variable")
        print(live, "keys,", labels[0], base["cycles"], labels[1], candidate["cycles"],
              "cycles, exact", flush=True)
    if sha256_file(runner) != report["runner_sha256"]:
        raise ValueError("Runner changed during sweep")
    report["passed"] = True
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--vector", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--capacity", type=int, choices=gpt.KEYS, default=512)
    cli.add_argument("--batch", type=int, choices=gpt.BATCHES, default=1)
    cli.add_argument("--keys", type=int, nargs="+", required=True)
    cli.add_argument("--interval", type=int, choices=(1, 2, 4), default=1)
    cli.add_argument("--compare-prefetch", action="store_true",
                     help="Compare key prefetch off/on with variable attention in both runs")
    args = cli.parse_args()
    run(args.vector, args.out, args.capacity, args.batch, args.keys, args.interval,
        compare_prefetch=args.compare_prefetch)
