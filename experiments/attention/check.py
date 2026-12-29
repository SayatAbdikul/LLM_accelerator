"""Check the cycle model, output writes and complete sweep against the simulation."""

import sys
from pathlib import Path

p = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent / "results" / "controller.txt"
)


def check(value, message):
    if not value:
        raise RuntimeError(message)


data = {}
for line in p.read_text().splitlines():
    if not line.startswith("seed="):
        continue
    row = {k: int(v) for k, v in [s.split("=") for s in line.split()]}
    seed, n, exact, g = (row[k] for k in ("seed", "N", "live_only", "group_limit"))
    key = (seed, n, exact, g)
    check(key not in data, f"duplicate case {key}")
    data[key] = row
    groups = (12 + g - 1) // g
    strips = n // 16
    live = 12 if exact else 16 * groups
    ktiles = 12 * 4
    model = {
        "prime": (live + 3 * groups) * strips,
        "feed": 16 * ktiles * strips,
        "pause": (ktiles - groups) * strips,
        "flush": (live + 14 * groups) * strips,
        "drain": (4 * live + groups) * strips,
    }
    model.update(
        busy=sum(model.values()),
        launches=groups,
        write_bytes=live * n * 4,
        exact_scores=n * 12,
    )
    check(
        all(row[k] == v for k, v in model.items()),
        f"cycle or result count mismatch {key}: {row} expected {model}",
    )
check(len(data) == 48, "expected 48 runs")
print(
    "N     separate   packed   separate_live  packed_live    saving_full   saving_live"
)
for n in (256, 512, 528, 768):
    runs = [
        [
            data[seed, n, e, g]["busy"]
            for e in (0, 1)
            for g in (1, min(12, 262144 // (64 * n)))
        ]
        for seed in (103, 508, 47)
    ]
    check(runs[0] == runs[1] == runs[2], "cycles vary across synthetic seeds")
    a, b, c, d = runs[0]
    print(
        f"{n}   {a:9d} {b:8d}  {c:13d} {d:12d}    {1 - b / a:11.2%}   {1 - d / c:11.2%}"
    )
print("All 48 cases match the cycle model.")
