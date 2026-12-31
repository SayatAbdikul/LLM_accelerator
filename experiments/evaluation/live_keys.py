"""Compare fixed and variable vector decode on one compiled GPT-2 window."""
import argparse
import json
from pathlib import Path

import gpt
from pacing import hardware_parameters
from taccel.compiler.variable_attention import VariableAttentionBundle
from tools.benchmark_support import check_runner_freshness, sha256_file, source_identity
from tools.optimization_matrix import Step


def run(runner, out, capacity, batch, lengths, interval):
    if any(n < 1 or n > capacity for n in lengths):
        raise ValueError("Live keys must fit the compiled window")
    check_runner_freshness(gpt.ROOT, runner)
    params = hardware_parameters(runner, 1)
    if params["DRAM_SIZE"] != str(gpt.MEMORY):
        raise ValueError("Use the 16 MiB vector runner")
    out.mkdir(parents=True, exist_ok=False)
    report = dict(source=source_identity(gpt.ROOT), runner_sha256=sha256_file(runner),
                  parameters=params, rows=[], passed=False)
    builds = [gpt.build(capacity, batch, True, variable_attention=v) for v in (False, True)]
    if not isinstance(builds[1].build.bundle, VariableAttentionBundle):
        raise ValueError("Variable attention fell back to fixed execution")
    single = builds[0] if batch == 1 else gpt.build(capacity, 1, True)
    for live in lengths:
        # Generate the same history for either schedule, independently of sweep order.
        history = None if live == 1 else gpt.branch(builds[0], gpt.prefix(single, live), live)
        step = Step("decode", "decode", live - 1, batch, True)
        programs, layout, refs, logical = gpt.programs_for(builds, step, history)
        if live == capacity and programs[0].instructions != programs[1].instructions:
            raise ValueError("Full-window instructions changed")
        for i, scheduled in enumerate((capacity, live)):
            row = gpt.execute(runner, programs[i], layout, refs[i], logical, builds[i],
                              live, "vector", interval, out, False, scheduled_keys=scheduled)
            row.update(variable_attention=bool(i), key_tiles=(scheduled + 15) // 16)
            report["rows"].append(row)
        fixed, variable = report["rows"][-2:]
        print(live, "keys, fixed", fixed["cycles"], "variable", variable["cycles"],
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
    args = cli.parse_args()
    run(args.vector, args.out, args.capacity, args.batch, args.keys, args.interval)
