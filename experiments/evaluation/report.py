"""Match complete RTL reports and derive cycle ratios and conditional estimates."""
import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import energy

KEY = ("family", "phase", "batch", "live_keys", "capacity", "interval")
MATCH = ("tokens", "model_id", "configuration", "input_data_sha256", "input_kv_sha256",
         "logits_sha256", "kv_sha256")
MODES = ("array", "vector", "active", "combined")
PERIOD_NS = 40


def group(reports):
    by_key = defaultdict(dict)
    builds = {}
    params = base = None
    for r in reports:
        if r.get("passed") is not True or not r["rows"]:
            raise ValueError("Report incomplete")
        if base is None:
            base, params = r["source"]["commit"], r["common_parameters"]
        if r["common_parameters"] != params or r["source"]["commit"] != base:
            raise ValueError("Incompatible build parameters or revision")
        for x in r["rows"]:
            k, m = tuple(x[f] for f in KEY), x["mode"]
            if m not in MODES or m in by_key[k] or x["cycles"] <= 0 or x["tokens"] <= 0:
                raise ValueError(f"Duplicate or invalid result for {k} {m}")
            digest = r["runners"][m]
            if not digest or digest != builds.setdefault(m, digest):
                raise ValueError(f"Runner changed for {m}")
            by_key[k][m] = x
    if not by_key or builds.get("array") == builds.get("vector"):
        raise ValueError("Expected distinct array and vector runners")
    if "combined" in builds and builds["combined"] != builds.get("active"):
        raise ValueError("Need one pilot runner")
    if "active" in builds and builds["active"] in (builds.get("array"), builds.get("vector")):
        raise ValueError("Pilot requires a separate build")
    for k, modes in by_key.items():
        if not {"array", "vector"} <= modes.keys() or ("combined" in modes and "active" not in modes):
            raise ValueError(f"Missing baseline for {k}")
        a, v = modes["array"], modes["vector"]
        for m, x in modes.items():
            for f in MATCH:
                if x[f] != a[f] or x[f] is None:
                    raise ValueError(f"Unmatched {f} for {k} {m}")
            if (m in ("active", "combined")) != bool(x["active_products"]):
                raise ValueError("Incorrect pilot mode")
            if x["vector_dispatches"] != (v["vector_dispatches"] if m in ("vector", "combined") else 0):
                raise ValueError("Incorrect vector count")
            if x["family"] != "gpt2" and a["output_data_sha256"] != x["output_data_sha256"]:
                raise ValueError("Modern data dumps disagree")
        if not v["vector_dispatches"]:
            if a["program_sha256"] != v["program_sha256"] or a["cycles"] != v["cycles"]:
                raise ValueError("Fallback or prompt changed")
        elif a["phase"] != "decode" or a["program_sha256"] == v["program_sha256"]:
            raise ValueError("Invalid vector program")
    return by_key, builds, params, base


def metrics(modes):
    a = modes["array"]
    cycles = {name: x["cycles"] for name, x in modes.items()}
    y = {f: a[f] for f in KEY}
    y.update(tokens=a["tokens"], vector_dispatches=modes["vector"]["vector_dispatches"],
             stock_delta_bytes=a.get("reference_bytes_different", 0),
             stock_kv_delta_bytes=a.get("reference_kv_bytes_different", 0))
    for m in MODES:
        if m in modes:
            c = cycles[m]
            y[m + "_cycles"] = c
            y[m + "_step_us_at_25mhz"] = c * PERIOD_NS / 1000
            y[m + "_tokens_per_s_at_25mhz"] = a["tokens"] * 1e9 / (c * PERIOD_NS)
            y[m + "_dma_bytes"] = modes[m]["dma"]["accepted_bytes"]
    y["array_over_vector"] = cycles["array"] / cycles["vector"]
    if "active" in modes:
        y["active_over_vector"] = cycles["active"] / cycles["vector"]
        y["array_over_active"] = cycles["array"] / cycles["active"]
    if "combined" in modes:
        y["active_over_combined"] = cycles["active"] / cycles["combined"]
        y["overlap_cycles"] = cycles["array"] - cycles["vector"] - cycles["active"] + cycles["combined"]
    return y


def predict(rows):
    """Infer two coefficients from Llama at 128/256, then check other lengths."""
    points = {x["live_keys"]: x for x in rows if x["family"] == "llama" and
              x["phase"] == "decode" and x["batch"] == x["interval"] == 1 and
              x["vector_dispatches"] and "combined_cycles" in x}
    if not {128, 256} <= points.keys():
        return []
    results = []
    for left, right in [("array", "vector"), ("active", "combined"), ("active", "vector")]:
        def delta(x):
            return x[left+"_cycles"] - x[right+"_cycles"]
        slope = (delta(points[256]) - delta(points[128])) / 8
        intercept = delta(points[128]) - slope * 8
        test = []
        for n, x in sorted(points.items()):
            if n in (128, 256):
                continue
            estimate = slope * ((n+15)//16) + intercept
            test.append(dict(live_keys=n, predicted=estimate, observed=delta(x),
                             error_cycles=estimate-delta(x)))
        results.append(dict(left=left, right=right, slope=slope, intercept=intercept, checks=test))
    return results


def load(p):
    return json.loads(p.read_text())


def check_matrix(by_key, matrix):
    """Check common points against separately saved software program and output digests."""
    fields = ("family", "batch", "live_keys", "capacity")
    index = {tuple(row[k] for k in fields): row for row in matrix["rows"]}
    if matrix.get("passed") is not True or not index or len(index) != len(matrix["rows"]):
        raise ValueError("Invalid software matrix")
    checked = set()
    count = 0
    for modes in by_key.values():
        a = modes["array"]
        key = tuple(a[k] for k in fields)
        if key not in index or a["phase"] != "decode":
            continue
        row = index[key]
        if row["programs"] != [modes[m]["program_sha256"] for m in ("array", "vector")]:
            raise ValueError(f"Software programs differ at {key}")
        for x in modes.values():
            for k in ("input_data_sha256", "output_data_sha256", "logits_sha256", "kv_sha256"):
                if x[k] != row[k]:
                    raise ValueError(f"Software {k} differs at {key}")
            if x.get("stock_data_sha256", x["output_data_sha256"]) != row["stock_data_sha256"]:
                raise ValueError(f"Stock reference differs at {key}")
            count += 1
        checked.add(key)
    return dict(software_points=len(index), matching_points=len(checked), checked_runs=count)


def write(out, results):
    with out.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main(args):
    by_key, builds, params, base = group([load(p) for p in args.reports])
    rows = [metrics(m) for _, m in sorted(by_key.items())]
    records = {"revision": base, "runners": builds, "common_parameters": params,
               "rtl_runs": sum(map(len, by_key.values())), "groups": len(rows),
               "input_sha256": [sha256(p.read_bytes()).hexdigest() for p in args.reports],
               "period_ns_assumed": PERIOD_NS, "predictions": predict(rows), "rows": rows}
    if args.software:
        records["audit"] = check_matrix(by_key, load(args.software))
        records["audit"]["matrix_sha256"] = sha256(args.software.read_bytes()).hexdigest()
    if args.maps:
        maps = {b: load(args.maps / f"{b}.json") for b in energy.BLOCKS}
        sram = load(args.sram)
        energy.validate_maps(maps, params)
        pe = maps["systolic_pe"]
        if pe["period_ns"] != PERIOD_NS or any(
                pe[k] != sram[k] for k in ("corner", "library_sha256", "abc_delay_ps")):
            raise ValueError("Mismatched timing or SRAM views")
        scenarios = [energy.Scenario(*s) for s in product(
            (.05, .1, .2), (10, 100), (10, 100), (1, 10, 100))]
        records["energy"] = dict(
            scope="Array and vector builds only. Partial model. No active-row timing or power.",
            input_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in
                          [args.maps / f"{b}.json" for b in energy.BLOCKS] + [args.sram]},
            scenarios=[asdict(s) for s in scenarios], pairs=[])
        for key, m in sorted(by_key.items()):
            cost = energy.compare(m["array"], m["vector"], maps, sram["totals"], scenarios)
            cost["capacity"] = m["array"]["capacity"]
            records["energy"]["pairs"].append(cost)
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "report.json", records)
    with (args.out / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(records["rtl_runs"], "runs,", len(rows), "matched groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--maps", type=Path)
    parser.add_argument("--software", type=Path, help="separate matrix_check.py results")
    parser.add_argument("--sram", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if bool(args.maps) != bool(args.sram):
        parser.error("Supply both --maps and --sram, or omit both")
    main(args)
