"""Compare choices using measured components. This does not simulate an integrated decoder."""

import argparse
import json
from functools import cache
from pathlib import Path

import model
import probe


def rank(runner, controller, standalone):
    arr = {}
    for line in controller.read_text().splitlines():
        if not line.startswith("seed="):
            continue
        r = {k: int(v) for k, v in (token.split("=") for token in line.split())}
        key = ("active" if r["live_only"] else "full", r["N"], r["group_limit"])
        assert arr.setdefault(key, r["busy"]) == r["busy"]
    for case in standalone["cases"]:
        if case["width"] == 64:
            key = ("gemv", case["keys"], 1)
            assert arr.setdefault(key, 12 * case["actual"]) == 12 * case["actual"]

    @cache
    def wait(beats, width, interval, buf):
        row = probe.launch(
            runner,
            probe.transfer(probe.BASE, beats, buf, transpose=width),
            bytes(beats * 16),
            interval,
        )
        assert row["read_beats"] == beats and not row["write_beats"]
        return row["wait_dma"]

    comparisons = []
    for n in (256, 512, 528, 768):
        for i in (1, 2, 4):
            for layout in ("raw", "prepared"):
                w = model.Work(12, 64, n, interval=i, layout=layout)
                results = {}
                for mode, span, group in sorted(arr):
                    if span != n:
                        continue
                    clear = 0
                    for left in range(12, 0, -group):
                        g = min(left, group)
                        if g > 1:
                            clear += wait(
                                4 * g * (16 if mode == "full" else g), 0, i, 0
                            )
                    t = 64 if layout == "raw" and mode != "gemv" else 0
                    keywait = 12 * wait(4 * n, t, i, 1)
                    busy = arr[mode, n, group]
                    est = model.estimate(w, mode, group)
                    results[f"{mode}-{group}"] = {
                        "array": busy,
                        "clear_wait": clear,
                        "key_wait": keywait,
                        "observed_sum": busy + clear + keywait,
                        "prediction": est["score_cycles"],
                    }
                pick = min(results, key=lambda name: results[name]["prediction"])
                oracle = min(results, key=lambda name: results[name]["observed_sum"])
                regret = results[pick]["observed_sum"] - results[oracle]["observed_sum"]
                comparisons.append(
                    {
                        "keys": n,
                        "interval": i,
                        "layout": layout,
                        "choices": results,
                        "predicted": pick,
                        "best": oracle,
                        "regret": regret,
                    }
                )
    return {"measured_transfers": wait.cache_info().misses, "decisions": comparisons}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runner", type=Path)
    p.add_argument("controller", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise ValueError("Requires assertions")
    result = rank(
        args.runner.resolve(),
        args.controller,
        json.loads((args.out / "gemv.json").read_text()),
    )
    decisions = result["decisions"]
    assert len(decisions) == 24
    (args.out / "ranking.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        result["measured_transfers"],
        "isolated loads,",
        len(decisions),
        "rankings, worst regret",
        max(r["regret"] for r in decisions),
        "cycles",
    )


if __name__ == "__main__":
    main()
