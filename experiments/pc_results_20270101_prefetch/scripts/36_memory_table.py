#!/usr/bin/env python3
"""Simulator peak memory per step, for the verifier's table.

Per step where the outside sampler saw the run (scripts/35_simulator_memory.py: the kernel's VmHWM of the
simulator process, matched to the step by the program path in the driver's command record).  For the steps that
ran before the sampler was started, the supervisor's figure for the whole job is used: the largest resident size
it sampled for the simulator while that block ran (one value for the block's steps).

usage: 36_memory_table.py WORK SAMPLES_JSONL RUNS_DIR OUT_JSON
"""
import json
import re
import sys
from pathlib import Path

work, samples, runs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
seen = {}
for line in (samples.read_text().splitlines() if samples.is_file() else []):
    e = json.loads(line)
    seen[e["program"]] = e
jobs = {}                                   # (variant[@role], block start) -> supervisor record of that block's job
for f in sorted(f for f in runs.glob("*.json") if re.match(r"\d+_block\d", f.name)):
    r = json.loads(f.read_text())
    a = r["argv"]
    key = a[a.index("--variant") + 1] + ("@" + a[a.index("--runner-role") + 1] if "--runner-role" in a else "")
    jobs[(key, int(a[a.index("--block") + 1]))] = r
table, spec = {}, {}
for f in sorted(work.glob("steps/*/block_*.json")):
    blk = json.loads(f.read_text())
    tag = f.parent.name
    variant = tag.split("_", 1)[1]
    for s in blk["steps"]:
        command = json.loads((work / "attempts" / blk["attempt"] / f"command_p{s['position']}.json").read_text())
        program = command[command.index("--program") + 1]
        e = seen.get(program)
        if e and not e.get("still_running_at_stop"):
            row = {"bytes": e["vm_hwm_bytes"], "source": "per run: VmHWM of the simulator process, sampled twice a second",
                   "samples": e["samples"]}
        else:
            job = next((r for (v, b), r in jobs.items() if v == variant and blk["block"] ==
                        [list(x) for x in ((0, 1, 2), (62, 63), (254, 255), (510, 511))][b]), None)
            if job is None:
                row = {"bytes": "", "source": "not measured"}
            else:
                row = {"bytes": job["peak_rss_by_name"]["Vtaccel_top"],
                       "source": f"per job: largest sampled resident size of the simulator in job {job['name']} "
                                 "(covers both steps of the block)"}
        table.setdefault(tag, {})[str(s["position"])] = row
out.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
n = sum(len(v) for v in table.values())
print(f"{n} steps: {sum(1 for v in table.values() for r in v.values() if r['source'].startswith('per run'))} per run, "
      f"{sum(1 for v in table.values() for r in v.values() if r['source'].startswith('per job'))} per job")
