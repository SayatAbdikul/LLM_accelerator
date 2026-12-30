"""Audit matched, archived attention experiments without rerunning the simulator.

Inputs are two export directories with SHA256SUMS manifests. The pilot export
contains the software and hardware reports from experiments/attention. The
vector export contains b16/comparison.json, an active-check.json replay of the
same stock programs and a separate shape-512.json score kernel experiment.
Only the completed two-step continuations at positions 62 and 63 are compared.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re


POSITIONS = (62, 63)
PILOT_FILES = ("software.json", "tiny.json", "trim-software.json", "trim-hardware.json")
VECTOR_FILES = ("b16/comparison.json", "active-check.json", "shape-512.json")
# Number of score operations and number of explicitly selected live rows.
SCHEDULES = {
    "separate_full": (128, 0), "separate_live": (128, 1),
    "packed_full": (32, 0), "packed_live": (32, 4),
    "separate_skip_zero_live": (128, 1), "packed_trim": (32, 4),
}
COMPARISONS = {
    "packing_full": ("separate_full", "packed_full"),
    "packing_live": ("separate_live", "packed_live"),
    "active_separate": ("separate_full", "separate_live"),
    "active_packed": ("packed_full", "packed_live"),
    "skip_separate_clear": ("separate_live", "separate_skip_zero_live"),
    "shorten_packed_clear": ("packed_live", "packed_trim"),
    "packing_with_optimized_clears": ("separate_skip_zero_live", "packed_trim"),
    "prefetch_full": ("packed_full", "stock_full"),
    "prefetch_active_trim": ("packed_trim", "stock_active_trim"),
    "vector_vs_stock": ("stock_full", "vector"),
    "vector_vs_active_trim": ("stock_active_trim", "vector"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_reports(directory, names):
    """Verify source bytes and keep relative names so reports can be moved."""
    manifest = (directory / "SHA256SUMS").read_text().splitlines()
    reports, provenance = {}, {}
    for name in names:
        data = (directory / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        # The pilot manifest uses paths relative to its parent directory.
        matches = [line.split(maxsplit=1)[0] for line in manifest
                   if line.endswith(("  " + name, "  results/" + name))]
        require(matches == [digest], f"missing or mismatched checksum for {name}")
        reports[name] = json.loads(data)
        provenance[name] = digest
    return reports, provenance


def pair(rows, label):
    selected = [r for r in rows if r["position"] in POSITIONS]
    require(tuple(r["position"] for r in selected) == POSITIONS,
            f"{label} needs exactly two ordered steps at 62 and 63")
    return selected


def delta(before, after):
    require(all(type(c) is int and c > 0 for c in (before, after)), "invalid cycle count")
    return {"cycles_saved": before - after, "reduction": (before - after) / before,
            "speedup": before / after}


def counters(row, program="program_sha256"):
    dma = row["dma"]
    require(all(type(dma[k]) is int and dma[k] >= 0 for k in
                ("beat_count", "accepted_bytes", "read_bytes", "write_bytes")), "invalid DMA counters")
    require(dma["accepted_bytes"] == 16 * dma["beat_count"] == dma["read_bytes"] + dma["write_bytes"],
            "inconsistent transfer counts")
    require(re.fullmatch("[0-9a-f]{64}", row[program]), "invalid program hash")
    return {"cycles": row["cycles"], "dma_bytes": dma["accepted_bytes"], "program_sha256": row[program]}


def effects(variants):
    changes = {}
    for name, (base, candidate) in COMPARISONS.items():
        before, after = variants[base], variants[candidate]
        changes[name] = dict(base=base, candidate=candidate, **delta(before["cycles"], after["cycles"]),
                             dma_bytes_saved=before["dma_bytes"] - after["dma_bytes"])
    # Difference in differences on additive cycles, never on ratios.
    overlap = changes["packing_full"]["cycles_saved"] - changes["packing_live"]["cycles_saved"]
    return {"effects": changes, "overlap_cycles": overlap}


def check_pilot(sw, hw, reference, name):
    calls, live = SCHEDULES[name]
    for key in ("input_kv", "kv", "logits", "weights_sha256"):
        require(sw[key] == reference[key], f"{name} software mismatch on {key}")
    for key in ("input_kv", "kv", "logits", "program_sha256"):
        require(hw[key] == sw[key], f"{name} hardware mismatch on {key}")
    require(hw["tokens"] == sw["layout"]["tokens"] == reference["layout"]["tokens"]
            and len(hw["tokens"]) == hw["stored_rows"] == sw["layout"]["rows"] == 16,
            f"{name} stream mismatch")
    require((sw["calls"], sw["live"]) == (calls, live)
            and hw["marked_qk"] == (calls if live else 0), f"{name} incorrect row selection")
    require(hw["configuration"] == {"sfu_synth_mode": 1, "helper_synth_mode": 1,
                                    "fetch_buffer_enabled": True}, f"{name} hardware options differ")


def check_bridge(reference, step, pilot_stock, pilot_active):
    """Compare both runners on the same stock binary before crossing builds."""
    require(reference["input_kv"] == step["input_kv"], "input cache mismatch")
    require(reference["logits"] == step["logits"] and reference["kv"] == step["output_kv"],
            "integrated outputs differ")
    for row in (pilot_stock, pilot_active):
        require(row["logits"] == step["logits"] and row["kv"] == step["output_kv"]
                and row["vector_cycles"] == step["vector"]["cycles"], "pilot replay mismatch")
    require(reference["program_sha256"] == pilot_stock["program"] == step["array"]["program_sha256"]
            and counters(pilot_stock, "program") == counters(step["array"]), "stock replay mismatch")
    require(pilot_active["program"] != pilot_stock["program"], "unchanged active program")
    require(step["array"]["vector_dispatches"] == step["array"]["vector_busy_cycles"] == 0
            and step["vector"]["vector_dispatches"] == 128
            and step["vector"]["vector_busy_cycles"] == 128 * 4 * 29,
            "unexpected vector dispatch count")


def decoder(pilot, vector, allow_partial=False):
    sw, hw = pilot["software.json"], pilot["tiny.json"]
    integrated, replay = vector["b16/comparison.json"], vector["active-check.json"]
    require(sw["passed"] and sw["negative_control_changed_logits"] and integrated["passed"],
            "incomplete software or vector reference")
    require(hw["passed"] is True or (allow_partial and hw["passed"] is False),
            "incomplete pilot campaign, explicitly select --completed-pairs-only")
    require(sw["shape"] == hw["shape"] and sw["vocab_size"] == hw["vocab_size"] == 33
            and (integrated["batch"], integrated["window"], integrated["interval"]) == (16, 64, 1),
            "wrong shape or pacing")
    require(hw["runner_sha256"] == replay["pilot_sha256"], "different pilot runners")
    require(len(replay["steps"]) == 4, "need stock and active replays of both steps")
    software = sw["variants"] | {"packed_trim": pilot["trim-software.json"]}
    hardware = hw["variants"] | {"packed_trim": pilot["trim-hardware.json"]}
    refs = {k: pair(software[k], k) for k in (*SCHEDULES, "stock_full")}
    rows = {k: pair(hardware[k], k) for k in SCHEDULES}
    steps = pair(integrated["steps"], "integrated")
    stock, active = (pair([r for r in replay["steps"] if r["active"] is state], "replay")
                     for state in (False, True))
    previous = integrated["checkpoint_sha256"]
    require(re.fullmatch("[0-9a-f]{64}", previous), "missing nonempty checkpoint")
    results = []
    for i, step in enumerate(steps):
        ref = refs["stock_full"][i]
        require(ref["weights_sha256"] == integrated["weights_sha256"]
                and ref["input_kv"] == previous, "weights or history mismatch")
        check_bridge(ref, step, stock[i], active[i])
        variants = {}
        for name in SCHEDULES:
            record = rows[name][i]
            check_pilot(refs[name][i], record, ref, name)
            variants[name] = counters(record)
        variants["stock_full"] = counters(step["array"])
        variants["stock_active_trim"] = counters(active[i], "program")
        variants["vector"] = counters(step["vector"])
        require(len({variants[k]["dma_bytes"] for k in
                     ("separate_full", "packed_full", "separate_live", "packed_live")}) == 1,
                "the four factorial cells have different DMA traffic")
        results.append(dict(keys=step["position"] + 1, input_kv=previous, output_kv=step["output_kv"],
                            logits=step["logits"], variants=variants, **effects(variants)))
        previous = step["output_kv"]
    return {"pilot_campaign_complete": hw["passed"], "batch": 16, "steps": results,
            "runner_sha256": {"pilot": hw["runner_sha256"], "integrated": integrated["runner_sha256"]},
            "weights_sha256": integrated["weights_sha256"]}


def score_kernel(data, runners):
    """The 512-key kernel includes setup and stores, but omits most decoder work."""
    require(data["passed"] and data["scores"] == 6144 and data["runner"] == runners["integrated"]
            and data["pilot"] == runners["pilot"], "unmatched score kernel measurements")
    rows = {}
    for r in data["rows"]:
        key = r["runner"], r["mode"], tuple(r["groups"])
        require(key not in rows and r["scores_equal"] and r["interval"] == 1, "invalid kernel row")
        rows[key] = r
    stock = rows["integrated", "array", (8, 4)]
    require(rows["pilot", "array", (8, 4)] == stock | {"runner": "pilot"}, "kernel replay mismatch")
    unbalanced = rows["pilot", "active", (8, 4)]
    balanced = rows["pilot", "active", (6, 6)]
    vector = rows["integrated", "vector", (8, 4)]
    return {"scores_sha256": data["scores_sha256"],
            "balance_groups": delta(unbalanced["cycles"], balanced["cycles"]),
            "vector_vs_balanced": delta(balanced["cycles"], vector["cycles"]),
            "matrix_busy_cycles_saved": balanced["systolic"] - vector["systolic"],
            "dma_wait_cycles_saved": balanced["dma_wait"] - vector["dma_wait"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-results", required=True, type=Path)
    parser.add_argument("--vector-results", required=True, type=Path)
    parser.add_argument("--completed-pairs-only", action="store_true",
                        help="accept a partial pilot only if every required pair passes all checks")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot, p_hashes = read_reports(args.pilot_results, PILOT_FILES)
    vector, v_hashes = read_reports(args.vector_results, VECTOR_FILES)
    report = decoder(pilot, vector, args.completed_pairs_only)
    output = {"decoder": report, "score_kernel": score_kernel(vector["shape-512.json"], report["runner_sha256"]),
              "source_sha256": {"pilot": p_hashes, "integrated": v_hashes}}
    with args.out.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
