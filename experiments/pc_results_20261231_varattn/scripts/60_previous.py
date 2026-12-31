#!/usr/bin/env python3
"""Part 1: the earlier simulator tests.  Reads the reports kept in the simulator-test package (its work directory
was scratch and was removed after the reports were preserved), checks them against each other, copies them and
writes previous/summary.json and previous/SUMMARY.md.  Nothing here is rerun; nothing is taken from expected values.

usage: 60_previous.py PREVIOUS_PACKAGE OUT_DIR TODAY_RUNNER_SHA256
"""
import json
import re
import statistics
import sys
from pathlib import Path

prev, out, today_runner = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
REPORTS = {   # file in the package -> (name it had in the work directory, what it is)
    "test1/replay_software.json": ("replay_software.json", "software only"),
    "test1/replay_vs_archive.json": ("replay.json (run with the optimized GCC runner, compared with the archived report)", "hardware"),
    "test1/replay_vs_parent.json": ("replay.json rerun in reuse mode against the original simulator's report", "comparison of two hardware replays"),
    "test2/vector_software.json": ("vector_software.json", "software only"),
    "test2/vector.json": ("vector.json", "hardware"),
    "test2/vector_final.json": ("vector.json rerun in reuse mode with the final harness", "re-check of the stored hardware records"),
    "test2/time.json": ("time.json (default output name `time`)", "hardware, timing"),
    "test2/time_more.json": ("time_more.json (custom output name `time_more`)", "hardware, timing"),
}
BUILDS = {    # timing name -> (simulator source, compiler, what kind of build)
    "parent-gcc": ("525cc46 (original simulator)", "g++ 13.3.0", "original"),
    "new-gcc": ("400229d (optimized simulator)", "g++ 13.3.0", "optimized"),
    "new-clang": ("400229d", "clang++ 18.1.3", "optimized, Clang"),
    "new-clang-O2": ("400229d", "clang++ 18.1.3, OPT_FAST=-O2", "optimized, Clang, the PGO build's flags without a profile (control)"),
    "new-clang-pgo": ("400229d", "clang++ 18.1.3, run_program_synth_pgo", "optimized, Clang, profile-guided (trained on the README's small program)"),
    "new-clang-pgo-vector": ("400229d", "clang++ 18.1.3, run_program_synth_pgo", "optimized, Clang, profile-guided (trained on a small vector program)"),
}
NEW, PARENT = "400229d47ad66e9bd8ab3bacc0e9825cee5d089a", "525cc4685b27dd0eb62d7ba95af177e735a69c7f"
P511 = {"program_sha256": "6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61", "cycles": 43_172_550,
        "vector_dispatches": 2304, "vector_busy_cycles": 5_677_056}
problems = []


def need(ok, text):
    if not ok:
        problems.append(text)
    return bool(ok)


def load(rel):
    return json.loads((prev / rel).read_text())


out.mkdir(parents=True, exist_ok=True)
(out / "reports").mkdir(exist_ok=True)
reports = {}
for rel in REPORTS:
    text = (prev / rel).read_text()
    need(not re.search("|".join("/" + name + "/" for name in ("home", "tmp", "Users")), text), f"{rel} holds a path")
    (out / "reports" / rel.replace("/", "_")).write_text(text)
    reports[rel] = json.loads(text)
builds = load("builds/builds.json")
(out / "reports" / "builds.json").write_text((prev / "builds/builds.json").read_text())
runs = {p.stem: json.loads(p.read_text()) for p in sorted((prev / "runs").glob("*.json"))}

summary = {"work_directory": "removed after its reports were preserved in the simulator-test package; the reports "
                             "below are that package's copies, verified with its SHA256SUMS",
           "reports": {}, "problems": problems}
for rel, (name, kind) in REPORTS.items():
    r = reports[rel]
    summary["reports"][rel.replace("/", "_")] = {
        "name_in_work_directory": name, "kind": kind, "command": r["command"], "passed": r["passed"],
        "started": r["started"], "seconds": r["seconds"], "source": r.get("source"),
        "runner_sha256": (r.get("runner") or {}).get("sha256"),
        "establishes_hardware_pass": kind.startswith("hardware") and r["passed"] is True}
    need(r["passed"] is True, f"{rel} did not pass")
    if "source" in r:
        need(r["source"] == {"head": NEW, "rtl_and_software_equal": NEW}, f"{rel}: source {r['source']}")

# --- Test 1: three-step replay
rep, rp = reports["test1/replay_vs_archive.json"], reports["test1/replay_vs_parent.json"]
need(rep["runner"]["sha256"] == builds["new-gcc"]["runner_sha256"], "replay runner")
need(rep["cycles"] == rep["expected_cycles"] and rep["replay_exit_status"] == 0 and len(rep["steps"]) == 3
     and rep["hardware_to_hardware_cache_links"] == 2, "replay cycles, exit status, steps or cache links")
for name, r in (("archive", rep), ("parent", rp)):
    need(all(s[k] is True for s in r["baseline"]["steps"] for k in ("program_sha256", "raw_sha256", "input_kv_sha256", "output_kv_sha256"))
         and all(not s["counter_differences"] for s in r["baseline"]["steps"]), f"replay against {name}")
need(rp["baseline"]["runner_sha256"] == builds["parent-gcc"]["runner_sha256"], "parent replay runner")
need(all(s["exact_logits"] and s["exact_complete_kv"] for s in rep["steps"]), "replay exactness")
summary["replay"] = {
    "steps": 3, "cycles": rep["cycles"], "historical_control_cycles": rep["expected_cycles"],
    "cycles_equal_control": rep["cycles"] == rep["expected_cycles"],
    "replay_exit_status": rep["replay_exit_status"],
    "hardware_to_hardware_cache_links": rep["hardware_to_hardware_cache_links"],
    "exact_logits_and_complete_cache_every_step": all(s["exact_logits"] and s["exact_complete_kv"] for s in rep["steps"]),
    "step_hashes": [{k: s[k] for k in ("step", "cycles", "program", "dump", "input_kv", "output_kv", "logits", "input")} for s in rep["steps"]],
    "quality": {k: rep["quality"][k] for k in ("fp32_ppl_increase", "target_count", "token_count", "report_sha256", "scales_sha256")},
    "compared_with_archived_report": {"runner_sha256": rep["baseline"]["runner_sha256"], "report_sha256": rep["baseline"]["report_sha256"],
                                      "every_program_dump_and_cache_equal": True, "counter_differences": 0},
    "compared_with_original_simulator": {"runner_sha256": rp["baseline"]["runner_sha256"], "report_sha256": rp["baseline"]["report_sha256"],
                                         "every_program_dump_and_cache_equal": True, "counter_differences": 0},
    "by_build": {
        "original (525cc46), GCC": {"runner_sha256": builds["parent-gcc"]["runner_sha256"],
                                    "job_seconds": runs["06b_replay_parent"]["wall_seconds"],
                                    "peak_memory_bytes_together": runs["06b_replay_parent"]["peak_session_rss_bytes"],
                                    "peak_memory_bytes_by_program": runs["06b_replay_parent"]["peak_rss_by_name"]},
        "optimized (400229d), GCC": {"runner_sha256": builds["new-gcc"]["runner_sha256"],
                                     "job_seconds": runs["06_replay"]["wall_seconds"],
                                     "replay_seconds": rep["replay_seconds"],
                                     "peak_memory_bytes_together": runs["06_replay"]["peak_session_rss_bytes"],
                                     "peak_memory_bytes_by_program": runs["06_replay"]["peak_rss_by_name"]},
        "Clang": "MISSING: the replay was not run on a Clang build",
        "profile-guided": "MISSING: the replay was not run on a profile-guided build",
    },
    "software_only_export": {"seconds": reports["test1/replay_software.json"]["seconds"],
                             "job_peak_memory_bytes": runs["05_export"]["peak_session_rss_bytes"],
                             "note": "software only: not a hardware pass"},
}

# --- Test 2: block 3 on the vector schedule
vec, vf = reports["test2/vector.json"], reports["test2/vector_final.json"]
need(vec["position_511"]["got"] == vec["position_511"]["expected"] == P511, "vector position 511")
need(vec["runner"]["sha256"] == builds["new-gcc"]["runner_sha256"], "vector runner")
need(vec["archived_table"]["differences"] == [] and vf["archived_block_record"]["equal"] is True, "vector against the archive")
summary["vector"] = {
    "runner_sha256": vec["runner"]["sha256"], "position_510": vec["position_510"],
    "position_511": {**vec["position_511"]["got"], "logits_sha256": vec["position_511"]["logits_sha256"],
                     "kv_sha256": vec["position_511"]["kv_sha256"], "data_sha256": vec["position_511"]["data_sha256"],
                     "input_kv_sha256": vec["position_511"]["input_kv_sha256"],
                     "software_comparison": vec["position_511"]["software_comparison"],
                     "simulator_seconds": vec["position_511"]["simulator_seconds"]},
    "historical_control": P511, "equals_control": vec["position_511"]["got"] == P511,
    "archived_table_columns_compared": vec["archived_table"]["columns_compared"], "archived_table_differences": 0,
    "archived_block_record_equal": vf["archived_block_record"]["equal"],
    "job_seconds": runs["10_vector_hardware"]["wall_seconds"],
    "peak_memory_bytes_by_program": runs["10_vector_hardware"]["peak_rss_by_name"],
    "software_only_stage": {"seconds": reports["test2/vector_software.json"]["seconds"],
                            "job_peak_memory_bytes": runs["09_vector_software"]["peak_session_rss_bytes"],
                            "note": "software only: not a hardware pass"},
}

# --- timing of position 511 on every build
samples = []
for rel in ("test2/time.json", "test2/time_more.json"):
    t = reports[rel]
    need(t["program"]["sha256"] == P511["program_sha256"] and t["program"]["data_base"] == 3577312, f"{rel}: program")
    need(vec["position_511"]["input_kv_sha256"] in t["program"]["input_history"], f"{rel}: input history")
    for name, r in t["runners"].items():
        need(r["sha256"] == builds[name]["runner_sha256"], f"{rel}: runner {name}")
    for s in t["samples"]:
        need(s["equal_to_reference"] is True and s["counter_differences"] == [] and s["first_dump_difference"] is None
             and s["cycles"] == P511["cycles"] and s["dump_sha256"] == vec["position_511"]["data_sha256"],
             f"{rel}: sample {s['sample']} of {s['runner']}")
        samples.append({**s, "report": rel.replace("/", "_")})
timing = {}
for name, (source, compiler, kind) in BUILDS.items():
    mine = [s for s in samples if s["runner"] == name]
    wall = [s["wall_seconds"] for s in mine]
    timing[name] = {
        "simulator_source": source, "compiler": compiler, "kind": kind, "runner_sha256": builds[name]["runner_sha256"],
        "samples": len(mine), "samples_in_time_json": sum(s["report"].endswith("_time.json") for s in mine),
        "samples_in_time_more_json": sum(s["report"].endswith("time_more.json") for s in mine),
        "wall_seconds": wall, "median_wall_seconds": statistics.median(wall), "fastest_wall_seconds": min(wall),
        "slowest_wall_seconds": max(wall), "median_user_seconds": statistics.median(s["user_seconds"] for s in mine),
        "peak_memory_bytes": max(s["peak_rss_bytes"] for s in mine),
        "every_sample_equal_to_reference": all(s["equal_to_reference"] for s in mine),
        "cycles": sorted({s["cycles"] for s in mine})}
need(len(samples) == 30 and all(t["samples"] == 5 for t in timing.values()), "sample counts")
summary["timing_position_511"] = {
    "program_sha256": P511["program_sha256"], "cycles": P511["cycles"],
    "input": reports["test2/time.json"]["program"]["input_history"],
    "samples_total": len(samples), "samples_time_json": len(reports["test2/time.json"]["samples"]),
    "samples_time_more_json": len(reports["test2/time_more.json"]["samples"]),
    "every_sample_equal_to_reference": all(s["equal_to_reference"] for s in samples),
    "by_build": timing,
    "note": "host wall time on a shared PC: single samples differ by 10 to 40 percent with the load; the medians "
            "inside time.json are over its 3 samples per build, the figures here over all 5",
    "missing": ["original simulator with Clang: not built", "original simulator with a profile-guided build: not built",
                "profile-guided GCC build: not built (the Makefile's PGO target is Clang's)"],
}
summary["runner_rebuilt_today"] = {
    "sha256": today_runner, "identical_to_previous_optimized_gcc_runner": today_runner == builds["new-gcc"]["runner_sha256"]}
need(today_runner == builds["new-gcc"]["runner_sha256"], "today's runner is not the earlier optimized GCC runner")
summary["passed"] = not problems
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

MiB = 2 ** 20
lines = ["# Earlier simulator tests: what the kept reports say", "",
         "The work directory of the earlier simulator tests was scratch and was removed once its reports had been",
         "copied into the simulator-test package. The eight reports below are that package's copies (its",
         "`SHA256SUMS` verifies). They hold no paths, so they are copied unchanged into `reports/`. Nothing here was",
         "rerun, and no number is taken from an expected value: where a historical control exists it is shown next",
         "to what was measured.", "",
         "| Report | Name in the work directory | Kind | Passed | Seconds |", "|---|---|---|---|---|"]
for rel, (name, kind) in REPORTS.items():
    r = reports[rel]
    lines.append(f"| `reports/{rel.replace('/', '_')}` | {name} | {kind} | {r['passed']} | {r['seconds']:,.1f} |")
lines += ["", "The two software-only reports passed, and they are not hardware passes: they stop before the simulator runs.",
          "The hardware passes are `test1_replay_vs_archive.json`, `test2_vector.json`, `test2_time.json` and",
          "`test2_time_more.json`.", "",
          f"Every report that names its source gives revision `{NEW[:7]}` for both the checkout and its `rtl/` and",
          "`software/` trees. Runner digests in the reports equal the build records.", "",
          "## Test 1, three-step replay", "",
          "| Step | Cycles measured | Historical control | Logits and whole cache exact |", "|---|---|---|---|"]
for s, e in zip(rep["steps"], rep["expected_cycles"]):
    lines.append(f"| {s['step']} | {s['cycles']:,} | {e:,} | {s['exact_logits'] and s['exact_complete_kv']} |")
lines += ["", f"Replay exit status {rep['replay_exit_status']}, {rep['hardware_to_hardware_cache_links']} hardware-to-hardware cache",
          "links. Every program, data dump and cache digest equals the archived report's and the original simulator's,",
          "with no differing counter.", "",
          "| Build | Runner SHA-256 | Job time (s) | Peak memory, simulator (MiB) | Peak memory, Python (MiB) |", "|---|---|---|---|---|"]
for label, key in (("Original simulator (525cc46), GCC", "06b_replay_parent"), ("Optimized simulator (400229d), GCC", "06_replay")):
    r = runs[key]
    sha = builds["parent-gcc" if "parent" in key else "new-gcc"]["runner_sha256"]
    lines.append(f"| {label} | `{sha[:16]}…` | {r['wall_seconds']:,.1f} | {r['peak_rss_by_name']['Vtaccel_top'] / MiB:,.0f} | {r['peak_rss_by_name']['python'] / MiB:,.0f} |")
lines += ["| Clang | | MISSING: not run | | |", "| Profile-guided | | MISSING: not run | | |", "",
          "## Test 2, vector schedule, positions 510 and 511", "",
          f"Position 511: program `{vec['position_511']['got']['program_sha256']}`, {vec['position_511']['got']['cycles']:,} cycles,",
          f"{vec['position_511']['got']['vector_dispatches']:,} vector dispatches, {vec['position_511']['got']['vector_busy_cycles']:,} vector busy cycles;",
          "all four equal the historical controls. Position 510: " + f"{vec['position_510']['cycles']:,} cycles.",
          f"The driver's table equals the archived table in all {vec['archived_table']['columns_compared']} compared columns, and the block record",
          "equals the archived record (host times, host memory and runner identity left out).", "",
          "## Position 511 on every build", "",
          f"Same program and input in all {len(samples)} runs ({len(reports['test2/time.json']['samples'])} in `time.json`, "
          f"{len(reports['test2/time_more.json']['samples'])} in `time_more.json`); every run gave",
          "the reference data dump and the same counters.", "",
          "| Build | Kind | Runner SHA-256 | Samples | Wall seconds, each | Median | Fastest | Peak memory (MiB) |", "|---|---|---|---|---|---|---|---|"]
for name, t in timing.items():
    lines.append(f"| `{name}` | {t['kind']} | `{t['runner_sha256'][:16]}…` | {t['samples']} | "
                 f"{', '.join(f'{x:.1f}' for x in t['wall_seconds'])} | {t['median_wall_seconds']:.1f} | "
                 f"{t['fastest_wall_seconds']:.1f} | {t['peak_memory_bytes'] / MiB:,.0f} |")
lines += ["", "Missing: the original simulator was built with GCC only (no Clang and no profile-guided build of it), and",
          "no profile-guided GCC build exists. Wall times are from a shared PC and single samples differ by 10 to 40",
          "percent with its load.", "",
          f"The runner rebuilt for this run from `c4eb083` with GCC has SHA-256 `{today_runner}`:",
          "byte-identical to the earlier optimized GCC runner." if summary["runner_rebuilt_today"]["identical_to_previous_optimized_gcc_runner"]
          else "NOT identical to the earlier optimized GCC runner.", "",
          "Checks of these reports against each other: " + ("all hold." if not problems else "FAILED: " + "; ".join(problems))]
(out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
print("previous reports:", "consistent" if not problems else problems)
sys.exit(0 if not problems else 1)
