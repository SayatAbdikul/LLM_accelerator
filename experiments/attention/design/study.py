"""Reproduce the analytical sweep, checks and compact summaries without a model checkpoint."""

import argparse
import csv
import hashlib
import itertools
import json
import resource
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import mode_sim as sim
import model as m


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics_of(errors):
    if not errors:
        raise ValueError("empty comparison")
    abs_err = [abs(a - b) for a, b in errors]
    pct = [100 * e / actual for e, (_, actual) in zip(abs_err, errors)]
    return {
        "count": len(errors),
        "exact": abs_err.count(0),
        "mean_abs_cycles": statistics.mean(abs_err),
        "max_abs_cycles": max(abs_err),
        "mape_percent": statistics.mean(pct),
        "max_percent": max(pct),
    }


def check_probes(path, held_out):
    obj = read(path)
    cases = obj["cases"]
    assert obj["passed"] and len(cases) == (44 if held_out else 66)
    if held_out:
        assert obj["model_sha256"] == digest(Path(m.__file__))
        assert len(obj["predictions"]) == len(cases)
    comparisons = defaultdict(list)
    pairs = defaultdict(list)
    scores = 0
    mismatches = []
    for i, r in enumerate(cases):
        if held_out:
            frozen = obj["predictions"][i]
            assert all(r[k] == v for k, v in frozen["case"].items())
            pred = frozen["expected"]
            assert pred == m.predict_probe(frozen["case"])
        else:
            pred = m.predict_probe(r)
        if r["kind"] != "load":
            scores += r["scores"]
            if r["kind"] == "query":
                pairs[r["group"], r["keys"], r["width"], r["interval"]].append(
                    (r["score_hash"], r["active"], pred["cycles"], r["cycles"])
                )
        comparisons[r["kind"]].append((pred["cycles"], r["cycles"]))
        comparisons["total"].append((pred["cycles"], r["cycles"]))
        mismatch = {k: (v, r[k]) for k, v in pred.items() if v != r[k]}
        if mismatch:
            mismatches.append((i, mismatch))
    for pair in pairs.values():
        a, b = pair
        assert a[0] == b[0] and not a[1] and b[1]
        assert (a[2] > b[2]) == (a[3] > b[3])
    return {
        "metrics": {k: statistics_of(v) for k, v in comparisons.items()},
        "scores": scores,
        "paired_choices": len(pairs),
        "mismatches": mismatches,
    }


def controller(path):
    errors = []
    for line in path.read_text().splitlines():
        if not line.startswith("seed="):
            continue
        row = {k: int(v) for k, v in (item.split("=") for item in line.split())}
        mode = "active" if row["live_only"] else "full"
        kw = {"heads": 12, "keys": row["N"], "width": 64, "group": row["group_limit"]}
        expected = m.resident(mode, **kw)
        alternative = sim.simulate(mode, **kw)
        assert expected == alternative
        assert all(row[p] == expected[p] for p in m.PHASES)
        assert expected["writes"] * 16 == row["write_bytes"]
        errors.append((expected["cycles"], row["busy"]))
    assert len(errors) == 48
    return statistics_of(errors)


def numerical():
    # Include single and odd head counts, a partial last group and a WBUF-filling group.
    checks = []
    for h, n, d, g, seed in [
        (1, 16, 16, 1, 3),
        (3, 48, 32, 2, 7),
        (5, 64, 16, 4, 11),
        (12, 512, 64, 8, 103),
        (13, 80, 64, 8, 19),
        (16, 32, 32, 16, 41),
        (17, 48, 16, 16, 211),
    ]:
        hashes = set()
        for mode in m.MODES:
            group = 1 if mode == "gemv" else min(h, 2) if mode == "paired" else g
            result = sim.simulate(
                mode, heads=h, keys=n, width=d, group=group, seed=seed
            )
            hashes.add(result.pop("score_sha256"))
            assert result.pop("checked_scores") == h * n
            assert result == m.resident(mode, h, n, d, group)
        assert len(hashes) == 1
        checks.append(
            {
                "heads": h,
                "width": d,
                "keys": n,
                "seed": seed,
                "group": g,
                "sha256": hashes.pop(),
            }
        )
    return checks


def decoder(path):
    # The added tiny trim pair is optional. Do not fabricate its measurements.
    data = read(path / "tiny.json")["variants"]
    if (path / "trim-hardware.json").exists():
        data["packed_trim"] = read(path / "trim-hardware.json")

    # Existing full-width clear is 16 rows for every group. The two optimized cases differ.
    def cost(mode, group, clear_rows):
        r = m.resident(mode, 4, 64, 16, group)
        clearing = (
            (4 // group) * m.load(clear_rows * group, 0, 1)[0] if clear_rows else 0
        )
        return (r["cycles"] + clearing) * 2 * 16

    configs = {
        "separate_full": ("full", 1, 16),
        "packed_full": ("full", 4, 16),
        "separate_live": ("active", 1, 16),
        "packed_live": ("active", 4, 16),
        "separate_skip_zero_live": ("active", 1, 0),
        "packed_trim": ("active", 4, 4),
    }
    contrast = []
    for p in (62, 63):

        def at(name, p=p):
            return next(r for r in data[name] if r["position"] == p)

        for left, right in [
            ("separate_full", "packed_full"),
            ("separate_live", "packed_live"),
            ("separate_full", "separate_live"),
            ("packed_full", "packed_live"),
            ("separate_skip_zero_live", "packed_trim"),
            ("packed_live", "packed_trim"),
        ]:
            if right not in data:
                continue
            a, b = at(left), at(right)
            assert (
                a["logits"] == b["logits"]
                and a["kv"] == b["kv"]
                and a["input_kv"] == b["input_kv"]
            )
            delta = cost(*configs[left]) - cost(*configs[right])
            measured = a["cycles"] - b["cycles"]
            contrast.append(
                {
                    "position": p,
                    "left": left,
                    "right": right,
                    "predicted_saving": delta,
                    "actual_saving": measured,
                    "error_cycles": delta - measured,
                    "correct_direction": (delta > 0) == (measured > 0),
                }
            )
    return {
        "changes": contrast,
        "errors": statistics_of(
            [(r["predicted_saving"], r["actual_saving"]) for r in contrast]
        ),
    }


def configs():
    for heads, width, span, q in itertools.product(
        (1, 3, 4, 8, 12, 16, 32),
        (16, 32, 64),
        (16, 64, 128, 256, 512, 528, 768, 960),
        (1, 2, 4, 8, 16),
    ):
        yield m.Work(heads, width, span, q, layout="resident")
        for interval, layout, overlap in itertools.product(
            (1, 2, 4), ("raw", "prepared"), (False, True)
        ):
            yield m.Work(heads, width, span, q, interval, layout, overlap=overlap)


def grid(out):
    histogram = defaultdict(Counter)
    examples = []
    count = 0
    errors = 0
    ties = 0
    selections = 0
    max_regret = 0
    fields = [
        "heads",
        "width",
        "keys",
        "queries",
        "interval",
        "layout",
        "overlap",
        "winner",
        "group",
        "cycles",
        "runner_up",
        "margin",
        "ties",
        "baseline",
        "max_wbuf",
        "read_bytes",
        "write_bytes",
        "live_macs",
        "padded_macs",
        "array",
        "dma_wait",
        "overlapped",
    ]
    fields += [v for mode in m.MODES for v in (mode, mode + "_group")]
    with (out / "sweep.csv").open("w", newline="") as stream:
        rows = csv.DictWriter(stream, fieldnames=fields)
        rows.writeheader()
        for w in configs():
            best = {}
            measured = {}
            for c in m.choices(w):
                mode, g = c["mode"], c["group"]
                t = sim.schedule(w, mode, g)
                count += 1
                errors += int(
                    any(t[k] != c[k] for k in t if k != "max_live_wbuf_bytes")
                )
                assert t["max_live_wbuf_bytes"] <= m.WBUF and c["padded_macs"] >= 0
                measured[mode, g] = t["score_cycles"]
                c["max_wbuf"] = t["max_live_wbuf_bytes"]
                if mode not in best or c["score_cycles"] < best[mode]["score_cycles"]:
                    best[mode] = c
            rank = sorted(best.values(), key=lambda b: b["score_cycles"])
            a, b = rank[:2]
            selections += 1
            winner = a["mode"]
            oracle = min(measured.values())
            regret = measured[winner, a["group"]] - oracle
            max_regret = max(regret, regret)
            tied = [r["mode"] for r in rank if r["score_cycles"] == a["score_cycles"]]
            if len(tied) > 1:
                ties += 1
            label = f"{w.layout}-{'overlap' if w.overlap else 'serial'}-q{w.queries}"
            histogram[label][winner if len(tied) == 1 else "tie"] += 1
            r = {k: getattr(w, k) for k in fields[:7]}
            r.update(
                winner=winner,
                group=a["group"],
                cycles=a["score_cycles"],
                runner_up=b["mode"],
                margin=b["score_cycles"] - a["score_cycles"],
                ties="+".join(tied),
                baseline=min(best[mn]["score_cycles"] for mn in ("full", "active")),
                max_wbuf=a["max_wbuf"],
                read_bytes=a["bytes_in"],
                write_bytes=a["output_bytes"],
                live_macs=a["live_macs"],
                padded_macs=a["padded_macs"],
                array=a["cycles"],
                dma_wait=a["operand_wait"] + a["clear_wait"],
                overlapped=a["overlapped"],
            )
            for mode, c in best.items():
                r[mode] = c["score_cycles"]
                r[mode + "_group"] = c["group"]
            rows.writerow(r)
            if (w.heads, w.keys, w.width) == (12, 512, 64) and w.interval == 1:
                examples.append(r)
    return {
        "decisions": selections,
        "candidates": count,
        "disagreements": errors,
        "ties": ties,
        "max_regret_cycles": max_regret,
        "wins": histogram,
        "examples": examples,
    }


def main():
    if not __debug__:
        raise ValueError("Requires Python assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Directory with probes.json and holdout.json")
    p.add_argument(
        "pilot",
        type=Path,
        help="Results directory produced by the attention experiment",
    )
    args = p.parse_args()
    out = args.out
    t = time.monotonic()
    r = {
        "sources": {
            name: digest(Path(__file__).with_name(name))
            for name in ["model.py", "mode_sim.py", "probe.py", "study.py"]
        }
    }
    for name in ("probes", "holdout"):
        r[name] = check_probes(out / (name + ".json"), name == "holdout")
    assert (
        read(out / "holdout.json")["runner_sha256"]
        == read(out / "probes.json")["runner_sha256"]
    )
    r["controller"] = controller(args.pilot / "controller.txt")
    r["decoder"] = decoder(args.pilot)
    r["numerical"] = numerical()
    isolated = read(out / "gemv.json")
    for name, sha in isolated["files"].items():
        assert digest(Path(__file__).with_name(name)) == sha
    r["gemv_rtl"] = statistics_of(
        [(x["expected"], x["actual"]) for x in isolated["cases"]]
    )
    assert r["gemv_rtl"]["count"] == 60 and r["gemv_rtl"]["max_abs_cycles"] == 0
    ranked = read(out / "ranking.json")
    decisions = ranked["decisions"]
    r["components"] = {
        "decisions": len(decisions),
        "measured_loads": ranked["measured_transfers"],
        "max_regret_cycles": max(d["regret"] for d in decisions),
        "errors": statistics_of(
            [
                (c["prediction"], c["observed_sum"])
                for d in decisions
                for c in d["choices"].values()
            ]
        ),
    }
    assert len(decisions) == 24 and r["components"]["max_regret_cycles"] == 0
    for name in ["gemv.py", "gemv_probe.sv", "gemv_tb.sv", "rank.py"]:
        r["sources"][name] = digest(Path(__file__).with_name(name))
    r["artifacts"] = {
        name: digest(out / name)
        for name in ["holdout.json", "probes.json", "gemv.json", "ranking.json"]
    }
    r["pilot_records"] = {
        name: digest(args.pilot / name)
        for name in ["tiny.json", "controller.txt", "trim-hardware.json"]
        if (args.pilot / name).exists()
    }
    print("Verified saved hardware records and numerical cases", flush=True)
    r["grid"] = grid(out)
    r["artifacts"]["sweep.csv"] = digest(out / "sweep.csv")
    r["seconds"] = time.monotonic() - t
    r["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    (out / "report.json").write_text(json.dumps(r, indent=2) + "\n")
    print(
        r["grid"]["decisions"],
        "decisions,",
        r["grid"]["candidates"],
        "candidates.",
        r["seconds"],
        "seconds.",
        r["peak_rss_bytes"],
        "bytes",
    )
    assert not r["grid"]["disagreements"] and not r["grid"]["max_regret_cycles"]
    assert not r["probes"]["mismatches"] and not r["holdout"]["mismatches"]


if __name__ == "__main__":
    main()
