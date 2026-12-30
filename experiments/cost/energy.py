"""Compare matched hardware configurations under explicit power assumptions."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

BLOCKS = ("systolic_pe", "gemv_controller", "sfu_decoder_row", "shell_0", "shell_1")
PE_COUNT = 16 * 16


@dataclass(frozen=True)
class Scenario:
    activity: float
    read_pj: float
    write_pj: float
    external_pj_byte: float
    other_mw: float = 0.0
    helper_active_mw: float = 0.0

    def __post_init__(self):
        if not all(math.isfinite(x) and x >= 0 for x in asdict(self).values()):
            raise ValueError("power and energies must be finite and nonnegative")


def pair_rows(report):
    if (not report["passed"] or not report.get("array_runner_sha256") or
            report["runner_sha256"] == report["array_runner_sha256"]):
        raise ValueError("need a successful paired hardware sweep")
    groups = defaultdict(dict)
    for row in report["rows"]:
        key = tuple(row[x] for x in ("family", "phase", "batch", "live_keys", "capacity", "interval"))
        if row["mode"] in groups[key] or row["cycles"] <= 0 or row["tokens"] <= 0:
            raise ValueError("duplicate or invalid result")
        groups[key][row["mode"]] = row
    if not groups:
        raise ValueError("empty sweep")
    for key, modes in groups.items():
        if set(modes) != {"array", "vector"}:
            raise ValueError(f"unpaired workload {key}")
        a, v = modes["array"], modes["vector"]
        for field in ("tokens", "configuration", "input_data_sha256", "input_kv_sha256",
                      "logits_sha256", "kv_sha256"):
            if a[field] != v[field]:
                raise ValueError(f"unmatched {field} for {key}")
        if a["busy_cycles"]["vector"] or (a["phase"] == "decode") != bool(v["busy_cycles"]["vector"]):
            raise ValueError("incorrect vector dispatch")
        if a["phase"] == "prefill" and a["program_sha256"] != v["program_sha256"]:
            raise ValueError("prefill instructions changed")
        yield a, v


def validate_maps(maps, params):
    base = maps["systolic_pe"]
    for name in BLOCKS:
        block = maps[name]
        if (block["block"] != name or block["area_um2"] <= 0 or
                any(block[k] != base[k] for k in ("pdk", "corner", "abc_delay_ps",
                                                   "library_sha256", "tool", "period_ns", "scope"))):
            raise ValueError(f"unmatched mapping {name}")
        if block["worst_slack_ns"] < 0:
            raise ValueError(f"negative setup slack for {name} at this period")
    off, on = (maps[f"shell_{i}"]["params"] for i in (0, 1))
    if off["GEMV_ENABLE"] != 0 or on != (off | {"GEMV_ENABLE": 1}):
        raise ValueError("mismatched shell options")
    if (set(params) != set(off) - {"GEMV_ENABLE", "SYS_DMA_OVERLAP"} or off["SYS_DMA_OVERLAP"] != 1
            or any(str(off[k]) != value.replace("1'b", "") for k, value in params.items())):
        raise ValueError("shell and simulation differ")


def areas(maps, memory):
    common = (maps["systolic_pe"]["area_um2"] * PE_COUNT +
              maps["sfu_decoder_row"]["area_um2"] + memory["periphery_um2"])
    off = common + maps["shell_0"]["area_um2"]
    on = common + maps["shell_1"]["area_um2"] + maps["gemv_controller"]["area_um2"]
    macro = memory["macro_um2"]
    return {"array_logic_um2": off, "vector_logic_um2": on,
            "shell_delta_um2": maps["shell_1"]["area_um2"] - maps["shell_0"]["area_um2"],
            "logic_growth": on / off - 1, "macro_um2": macro,
            "subtotal_growth_with_macros": (on - off) / (off + macro)}


def traffic(row):
    banks = row["sram_accesses"]
    if not banks or set(banks) != {"abuf", "wbuf", "accum"}:
        raise ValueError("all three instrumented banks are required")
    reads = sum(bank["reads"] for bank in banks.values())
    writes = sum(bank["writes"] for bank in banks.values())
    return dict(reads=reads, writes=writes, external_bytes=(
        row["dma"]["accepted_bytes"] + 16 * row["instruction_read_count"]))


def energy_nj(row, maps, memory, scenario):
    """Return a breakdown per output token. mW × ns = pJ, W × ns = nJ."""
    cycles, busy = row["cycles"], row["busy_cycles"]
    period = maps["systolic_pe"]["period_ns"]
    enabled = row["mode"] == "vector"

    def block(name, active):
        if type(active) is not int or not 0 <= active <= cycles:
            raise ValueError(f"invalid active cycles for {name}")
        power = maps[name]["power_w"]
        return period * (power["0"]["total"] * (cycles - active) +
                         power[str(scenario.activity)]["total"] * active)

    counts = traffic(row)
    # The array does not step during vector feed/flush. The SFU busy counter
    # overstates row use for modern models. GPT-2 does not issue row operations.
    parts = {
        "control": block(f"shell_{int(enabled)}", cycles),
        "mesh_pe": PE_COUNT * block("systolic_pe", row["array_steps"]),
        "gemv": block("gemv_controller", busy["vector"]) if enabled else 0.0,
        "row": block("sfu_decoder_row", 0 if row["family"] == "gpt2" else busy["sfu"]),
        "sram_static_clock": cycles * (period * memory["leakage_mw"] +
                                       memory["clock_pin_pj_per_cycle"]) / 1000,
        "sram_access": (counts["reads"] * scenario.read_pj +
                        counts["writes"] * scenario.write_pj) / 1000,
        "external": counts["external_bytes"] * scenario.external_pj_byte / 1000,
        "other": (cycles * scenario.other_mw + busy["helper"] * scenario.helper_active_mw)
                 * period / 1000,
    }
    parts["total"] = sum(parts.values())
    return {k: v / row["tokens"] for k, v in parts.items()}


def compare(a, v, maps, memory, scenarios):
    result = {k: a[k] for k in ("family", "phase", "live_keys", "batch", "tokens", "interval")}
    speedup = a["cycles"] / v["cycles"]
    # Counterfactual ceiling within this model. Only remove the internal
    # component attributed to clocking an idle vector block. Keep leakage.
    gemv = maps["gemv_controller"]
    idle = (v["cycles"] - v["busy_cycles"]["vector"]) * gemv["period_ns"]
    idle_nj = idle * gemv["power_w"]["0"]["internal"] / v["tokens"]
    result.update(speedup=speedup, max_frequency_loss=1 - 1 / speedup,
                  break_even_power_ratio=speedup, power_ratio_for_30pct_saving=0.7 * speedup,
                  array_cycles=a["cycles"], vector_cycles=v["cycles"],
                  array_traffic=traffic(a), vector_traffic=traffic(v),
                  array_steps_saved=a["array_steps"] - v["array_steps"],
                  vector_idle_internal_nj=idle_nj, estimates=[])
    for i, scenario in enumerate(scenarios):
        base, new = (energy_nj(row, maps, memory, scenario) for row in (a, v))
        result["estimates"].append(dict(
            scenario=i, array_nj=base, vector_nj=new, saving=1 - new["total"] / base["total"],
            ideal_idle_gating_saving=1 - (new["total"] - idle_nj) / base["total"]))
    return result


def analyze(report, maps, sram, scenarios):
    validate_maps(maps, report["common_parameters"])
    for key in ("library_sha256", "corner", "abc_delay_ps"):
        if maps["systolic_pe"][key] != sram[key]:
            raise ValueError("unmatched SRAM periphery map")
    memory = sram["totals"]
    return {
        "scope": "Partial area and vectorless energy sensitivity. Per-token values are conditional, "
                 "excluding routes, unmodeled logic, clock trees, and unassigned macro power.",
        "period_ns": maps["systolic_pe"]["period_ns"],
        "area": areas(maps, memory),
        "scenarios": [asdict(s) for s in scenarios],
        "pairs": [compare(a, v, maps, memory, scenarios) for a, v in pair_rows(report)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True, type=Path)
    parser.add_argument("--logic", required=True, type=Path)
    parser.add_argument("--sram", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--read-pj", type=float, nargs="+", required=True, help="per 128-bit read")
    parser.add_argument("--write-pj", type=float, nargs="+", required=True, help="per 128-bit write")
    parser.add_argument("--external-pj-byte", type=float, nargs="+", required=True)
    parser.add_argument("--other-mw", type=float, default=0, help="shared power per cycle")
    parser.add_argument("--helper-active-mw", type=float, default=0)
    args = parser.parse_args()
    inputs = {name: args.logic / (name + ".json") for name in BLOCKS}
    maps = {name: json.loads(path.read_text()) for name, path in inputs.items()}
    scenarios = [Scenario(*values, args.other_mw, args.helper_active_mw) for values in
                 itertools.product((0.05, 0.1, 0.2), args.read_pj, args.write_pj, args.external_pj_byte)]
    result = analyze(json.loads(args.sweep.read_text()), maps, json.loads(args.sram.read_text()), scenarios)
    inputs.update(sweep=args.sweep, sram=args.sram)
    result["sha256"] = {name: sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
