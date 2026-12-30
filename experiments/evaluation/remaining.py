"""List missing RTL jobs for the small decoders from a validated comparison."""
import argparse
from itertools import product
import json
from pathlib import Path
import shlex

from history import FAMILIES
from matrix_check import KEYS
from modern import BATCHES


def missing(summary):
    completed = set()
    for x in summary["rows"]:
        if x["phase"] != "decode" or x["interval"] != 1:
            continue
        gpt = x["family"] == "gpt2"
        expected = x["live_keys"] if gpt else 1024
        if expected != x["capacity"]:
            continue
        names = ["array", "vector", "active"]
        if not gpt or x["batch"] == 1:
            names.append("combined")
        if all(x.get(m + "_cycles", 0) > 0 for m in names):
            completed.add((x["family"], x["batch"], x["live_keys"]))
    supported = list(product(FAMILIES, BATCHES, KEYS)) + list(product(
        ["gpt2"], (1, 16, 32), (128, 256, 512)))
    jobs = []
    for family, b, n in supported:
        if (family, b, n) in completed:
            continue
        name = f"{family}-b{b}-n{n}"
        if family == "gpt2":
            driver = ["gpt.py", "--no-prefill"]
        else:
            driver = ["modern.py", "--families", family, "--row-reference"]
        jobs.append((name, driver + ["--keys", str(n), "--batches", str(b)]))
    return jobs


def command(name, driver):
    history = '' if driver[0] == 'gpt.py' else ' --history "$HISTORY"'
    return (f'"$PYTHON" "experiments/evaluation/{driver[0]}" '
            '--array "$OFF" --vector "$ON" --active "$ACTIVE"'
            f'{history} {shlex.join(driver[1:])} --out "$OUT/{name}"')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    jobs = missing(json.loads(args.report.read_text()))
    print("#!/bin/sh\nset -eu")
    print(f"# {len(jobs)} remaining small-model jobs. Use fresh output directories.")
    for name, driver in jobs:
        print(command(name, driver))
