#!/usr/bin/env python3
"""Opt-in simulator tests on trained GPT-2 124M.  Nothing here is collected by CI or runs unless called.

  replay  Test 1.  Three-step quality replay on the regular runner with the default memory model.
  vector  Test 2.  Batch-16 vector decode, block 3 of the archived section 4 driver: position 510 from the
          software checkpoint, then position 511 from the hardware's own cache (--fast-beats --beat-interval 1).
  time    Test 2, across simulator builds: run the position-511 program saved by `vector` on each runner,
          compare the whole data dump and every counter with the reference run, and time each sample.

README.md next to this file lists the inputs and commands.  Exit status: 0 pass, 1 a check failed.
The existing tools do the work and keep their own checks: software/tools/w8a16_quality_gate.py,
software/tools/w8a16_rtl_quality_gate.py and experiments/pc_results_20261230/section4/driver/s4.py (unchanged).
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SECTION4 = REPO / "experiments/pc_results_20261230/section4"
DRIVER = SECTION4 / "driver/s4.py"
DRIVER_SHA256 = "09d3f7bcb743109fb6f5cff23ad2e68af12a85dfef99a24a88b8c2631b3f2ae6"      # version 3
SIMULATOR_REV = "400229d47ad66e9bd8ab3bacc0e9825cee5d089a"
FIXTURES = "software/tests/fixtures/generated"
CHECKPOINT_SHA256 = "e30b0d787e3fa85669b8594801f61a03291455cade9899aa89131c24e6fc5fb8"
# scripts/02a_quality.sh of the archived run; the 5% perplexity limit is the original one.
QUALITY_FLAGS = ["--checkpoint", f"{FIXTURES}/gpt2_converted_nanogpt.pt", "--tokenizer-dir", f"{FIXTURES}/hf_gpt2",
                 "--calibration-text", f"{FIXTURES}/wikitext2_stage5_calibration.txt",
                 "--eval-text", f"{FIXTURES}/wikitext2_stage5_eval.txt",
                 "--ptq-preset", "weight_only_int8_quarot", "--max-fp32-ppl-increase-percent", "5",
                 "--max-eval-tokens", "257", "--rtl-export-steps", "3"]
REPLAY_CYCLES = [32_378_793, 34_166_338, 34_166_625]
P511 = {"program_sha256": "6ec644e9fba8a85f9bfff762e749d3e58d3653b4abdcfb4c58a9b17fc6bc3e61",
        "cycles": 43_172_550, "vector_dispatches": 2_304, "vector_busy_cycles": 5_677_056}
RUNNER_PARAMETERS = {"SFU_SYNTH_MODE": "1", "HELPER_SYNTH_MODE": "1", "FETCH_BUFFER_ENABLE": "1'b1",
                     "DRAM_SIZE": "1073741824"}
HOST_TIME_COLUMNS = ("software_seconds", "hardware_seconds")       # the only columns of steps.csv not compared
BLOCK_RECORD = "steps/b16_vector/block_510.json"                   # the driver's record of positions 510 and 511
HOST_FIELDS = {"attempt", "peak_rss_bytes", "compile_seconds", "seconds", "wall_time_s", "companion_seconds", "runner"}
MAX_CYCLES = 400_000_000                                           # the driver's limit for one step


class Failed(Exception):
    pass


def need(condition, message):
    if not condition:
        raise Failed(message)


def sha_file(path, start=0, size=None):
    digest, left = hashlib.sha256(), size
    with open(path, "rb") as stream:
        stream.seek(start)
        while left is None or left > 0:
            block = stream.read(1 << 20 if left is None else min(1 << 20, left))
            if not block:
                break
            digest.update(block)
            left = None if left is None else left - len(block)
    need(not left, f"{path} is shorter than expected")
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=1) + "\n")


def differences(a, b, path=""):
    """Every leaf that differs between two JSON values, as [path, a, b]; a key on one side only is a difference."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b))
                for d in (differences(a[k], b[k], f"{path}/{k}") if k in a and k in b else
                          [[f"{path}/{k}", a.get(k, "<absent>"), b.get(k, "<absent>")]])]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, f"{path}/{i}")]
    return [] if a == b and type(a) is type(b) else [[path, a, b]]


def source_tree(args):
    """The tree the tools run from: its tracked rtl/ and software/ must be the pinned simulator revision's."""
    src = Path(args.src).resolve()
    git = ["git", "-C", str(src)]
    need(subprocess.run([*git, "diff", "--quiet", SIMULATOR_REV, "--", "rtl", "software"]).returncode == 0
         and not subprocess.run([*git, "status", "--porcelain", "--", "rtl", "software"], capture_output=True,
                                text=True, check=True).stdout.strip(),
         f"rtl/ or software/ in {src} differ from revision {SIMULATOR_REV}")
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return src, {"head": head, "rtl_and_software_equal": SIMULATOR_REV}


def runner_identity(path, *, explicit_vector=False):
    """Build settings recorded by Verilator next to the executable: 1 GiB DRAM, assertions, fetch buffer,
    synthesizable helper and SFU; for the vector test the vector unit has to be requested explicitly."""
    path = Path(path).resolve()
    meta = path.with_name("Vtaccel_top__verFiles.dat")
    need(path.is_file() and meta.is_file(), f"{path}: runner or its Vtaccel_top__verFiles.dat is missing")
    command, = [line for line in meta.read_text().splitlines() if line.startswith('C "')]
    tokens = command[3:-1].split()
    flags = [t for t in tokens if t.startswith("-G")]
    params = dict(t[2:].split("=", 1) for t in flags)
    need(len(flags) == len(params), f"{path}: repeated Verilator parameter")
    wrong = {k: params.get(k) for k, v in RUNNER_PARAMETERS.items() if params.get(k) != v}
    need(not wrong and "--assert" in tokens, f"{path}: not a 1 GiB run_program_synth build with assertions: {wrong}")
    vector = params.get("GEMV_ENABLE") if explicit_vector else params.get("GEMV_ENABLE", "1'b1")
    need(vector == "1'b1", f"{path}: GEMV_ENABLE is {params.get('GEMV_ENABLE')}")
    return path, {"sha256": sha_file(path), "parameters": params, "assertions": True,
                  "verfiles_sha256": sha_file(meta)}


def tool(src, argv, *, driver_path=False):
    """Run a repository tool from the source tree, as the archived scripts did.  Returns its exit status."""
    paths = [str(src / "software")] + ([str(src / "experiments/attention")] if driver_path else [])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1")
    print("+", " ".join(str(a) for a in argv), flush=True)
    return subprocess.run([sys.executable, "-B", *map(str, argv)], cwd=src, env=env).returncode


def program_header(path):
    """(file offset of the data, data bytes, data base) of a program file (taccel.assembler.assembler HEADER_FMT)."""
    fmt = ">IHH" + "I" * 14
    with open(path, "rb") as stream:
        head = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))
    need(head[0] == 0x54414343 and head[1] == 3, f"{path} is not a version 3 program file")
    need(head[4] + head[5] <= Path(path).stat().st_size, f"{path} is truncated")
    return head[4], head[5], head[7]


def listing(folder):
    folder = Path(folder)
    return {str(p.relative_to(folder)): {"bytes": p.stat().st_size, "sha256": sha_file(p)}
            for p in sorted(folder.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------------------------------------------
# Test 1
def cmd_replay(args, result):
    src, result["source"] = source_tree(args)
    runner, result["runner"] = runner_identity(args.runner)
    work = Path(args.work).resolve()
    quality, out = work / "quality", work / "rtl-replay"
    if not (quality / "report.json").exists():
        need(not quality.exists(), f"{quality} has no report: move it aside to rebuild the export")
        need(sha_file(src / FIXTURES / "gpt2_converted_nanogpt.pt") == CHECKPOINT_SHA256, "not the pinned checkpoint")
        status = tool(src, ["software/tools/w8a16_quality_gate.py", *QUALITY_FLAGS, "--out", quality])
        need(status == 0, f"the software quality gate exited {status}; see {quality / 'report.json'}")
        result["quality_export"] = "built by this run"
    else:
        result["quality_export"] = "reused"            # its sources and files are checked by the replay tool below
    report, manifest = load(quality / "report.json"), load(quality / "rtl_export/manifest.json")
    a = report["arguments"]
    need(report["passed"] is True and report["status"] == "passed" and report["exit_code"] == 0
         and report["checkpoint"]["sha256"] == CHECKPOINT_SHA256 and a["ptq_preset"] == "weight_only_int8_quarot"
         and a["max_eval_tokens"] == 257 and a["max_fp32_ppl_increase_percent"] == 5 and a["rtl_export_steps"] == 3
         and report["quality"]["target_count"] == 256, "the quality export is not a passed run with the pinned inputs")
    result["quality"] = {k: report["quality"][k] for k in ("fp32_ppl_increase", "target_count", "token_count")}
    result["quality"].update(report_sha256=sha_file(quality / "report.json"), scales_sha256=report["scales_sha256"],
                             program_sha256=report["compiled"]["program_sha256"])
    size = manifest["required_dram_bytes"] - manifest["data_base"]
    if args.software_only:
        result["files"] = {"quality": listing(quality)}
        return
    if not (out / "report.json").exists():
        need(not out.exists(), f"{out} has no report: move it aside")
        # scripts/02b_replay.sh: each step keeps its program (instructions + the data image) and the full dump.
        estimate = 3 * 2 * size + 64 * 1024 ** 2
        free = shutil.disk_usage(work).free
        need(free - estimate >= args.min_free_gib * 1024 ** 3,
             f"the replay keeps about {estimate:,} bytes; {free:,} free would drop under {args.min_free_gib} GiB")
        result["storage"] = {"estimate_bytes": estimate, "free_before_bytes": free}
        status = tool(src, ["software/tools/w8a16_rtl_quality_gate.py", "--quality", quality, "--runner", runner,
                            "--out", out])
        result["replay_exit_status"] = status
    rep = load(out / "report.json")
    need(rep["passed"] is True and rep["status"] == "passed" and rep["exit_code"] == 0 and rep["completed_steps"] == 3
         and rep["identities_unchanged"] is True and rep["runner_sha256"] == result["runner"]["sha256"]
         and rep["initial_zero_kv_steps"] == 1 and rep["whole_kv_carry_links"] == 2
         and rep["golden_kv_is_history"] is False and rep["thresholds"]["max_fp32_ppl_increase"] == 0.05,
         f"the replay report is not a pass: status {rep['status']}, {rep.get('error', {}).get('message', '')}")
    # The same statements again from the retained files: cache links, exact logits and cache, file digests.
    kv_at, kv_bytes, width = (manifest[k] for k in ("kv_offset_in_static_data", "kv_cache_size", "logits_row_bytes"))
    empty = hashlib.sha256(bytes(kv_bytes)).hexdigest()
    previous, steps = None, []
    for k, step in enumerate(rep["steps"]):
        stem = f"step_{k:03d}"
        program, dump = out / f"{stem}.program.bin", out / f"{stem}.data.raw"
        command, golden = load(out / f"{stem}.command.json"), manifest["golden_steps"][k]
        argv = command["argv"]
        need(Path(argv[0]) == runner and not {"--fast-beats", "--beat-interval", "--latency"} & set(argv)
             and command["native_step_timeout_s"] == 1200, f"step {k}: runner options or time limit changed")
        data_at, data_bytes, _ = program_header(program)
        need(data_bytes == size == dump.stat().st_size, f"step {k}: data image or dump size")
        digests = {"program": sha_file(program), "dump": sha_file(dump),
                   "input_kv": sha_file(program, data_at + kv_at, kv_bytes),
                   "output_kv": sha_file(dump, kv_at, kv_bytes),
                   "logits": sha_file(dump, manifest["steps"][k]["logits_offset"] - manifest["data_base"], width)}
        need(digests["program"] == step["program_sha256"] == command["actual_program_sha256"]
             and digests["dump"] == step["raw_sha256"], f"step {k}: a retained file is not the one the report names")
        need(digests["input_kv"] == (previous or empty) == step["input_kv_sha256"],
             f"step {k}: the input cache is not " + ("the hardware output of the step before" if k else "empty"))
        need(digests["output_kv"] == step["output_kv_sha256"] == golden["kv"]["sha256"]
             and step["golden_kv_exact"] is True and step["golden_kv_differing_bytes"] == 0,
             f"step {k}: the complete KV cache is not the golden model's")
        need(digests["logits"] == golden["logits"]["sha256"] and step["golden_logits_exact"] is True,
             f"step {k}: the logits are not the golden model's")
        previous = digests["output_kv"]
        steps.append({"step": k, "cycles": step["summary"]["cycles"], **digests, "exact_logits": True,
                      "exact_complete_kv": True,
                      "input": "empty cache" if k == 0 else f"hardware cache of step {k - 1}"})
    result.update(steps=steps, cycles=[s["cycles"] for s in steps], expected_cycles=REPLAY_CYCLES,
                  hardware_to_hardware_cache_links=2, replay_seconds=rep["elapsed_s"],
                  replay_quality={k: rep["quality"][k] for k in ("passed", "fp32_ppl_increase", "min_reference_cosine",
                                                                  "min_reference_top5_overlap", "target_count")})
    need(result["cycles"] == REPLAY_CYCLES, f"cycle counts {result['cycles']}, expected {REPLAY_CYCLES}")
    if args.baseline_report:
        # An earlier replay of the same export (the archived one, or the parent simulator's): same programs in,
        # same dumps and counters out.
        base = load(args.baseline_report)
        need(base["passed"] is True and len(base["steps"]) == 3, "the baseline replay did not pass")
        fields = ("program_sha256", "raw_sha256", "input_kv_sha256", "output_kv_sha256")
        rows = [{"step": k, **{f: a[f] == b[f] for f in fields},
                 "counter_differences": differences(b["summary"], a["summary"])}
                for k, (a, b) in enumerate(zip(rep["steps"], base["steps"]))]
        result["baseline"] = {"report_sha256": sha_file(args.baseline_report), "runner_sha256": base["runner_sha256"],
                              "steps": rows}
        bad = [r for r in rows if r["counter_differences"] or not all(v for k, v in r.items() if k.endswith("sha256"))]
        need(not bad, f"differs from the baseline replay, first at step {bad[0]['step']}: {bad[0]}" if bad else "")
    else:
        result["baseline"] = "not compared: no --baseline-report"
    result["files"] = {"quality": listing(quality), "rtl-replay": listing(out)}


# ---------------------------------------------------------------------------------------------------------------
# Test 2
def driver(src, work, command, *extra, keep=None):
    need(sha_file(DRIVER) == DRIVER_SHA256, "the section 4 driver is not version 3")
    argv = [command, "--work", work / "s4", "--model", "gpt2", "--stock-src", src, "--pilot-src", src,
            "--fixtures", src / FIXTURES, "--streams", SECTION4 / "streams.json", *extra]
    head = [DRIVER] if keep is None else [Path(__file__).resolve(), "driver-run", keep]
    status = tool(src, [*head, *argv], driver_path=True)
    need(status == 0, f"driver command '{command}' exited {status}; its records stay under {work / 's4'}")


def driver_run(keep, arguments):
    """`s4.py run`, unchanged, except that the program file, data dump and runner summary of the last position
    are hard-linked into `keep` before the driver deletes its temporary folder."""
    spec = importlib.util.spec_from_file_location("s4", DRIVER)
    s4 = importlib.util.module_from_spec(spec)
    sys.modules["s4"] = s4
    spec.loader.exec_module(s4)
    import tools.optimization_matrix as matrix
    plain, last = matrix.run_preserved, s4.MODELS["gpt2"]["blocks"][-1][-1]

    def run_preserved(rtl, pb, layout, out, **options):
        value = plain(rtl, pb, layout, out, **options)
        if layout["positions"][0] == last:
            keep.mkdir(parents=True)
            for name in ("program.bin", "dram.raw", "runner.json", "layout.json", "command.json"):
                os.link(out / name, keep / name)
        return value

    matrix.run_preserved = run_preserved
    sys.argv = [str(DRIVER), *arguments]
    s4.main()


def cmd_vector(args, result):
    src, result["source"] = source_tree(args)
    runner, result["runner"] = runner_identity(args.runner, explicit_vector=True)
    work = Path(args.work).resolve()
    w, keep = work / "s4", work / "vector/p511"
    # scripts/04d: rotate and calibrate as the quality gate does, then prove it is the model Test 1 compiled.
    if not (w / "model/setup.json").exists():
        driver(src, work, "setup")
    if not (w / "model/check_setup.json").exists():
        driver(src, work, "check-setup", "--quality-report",
               Path(args.quality_report or work / "quality/report.json").resolve())
    check = load(w / "model/check_setup.json")
    need(check["passed"] is True, "the cached model is not the one the quality gate compiled")
    result["model"] = {"equals_quality_gate_model": True, "scales_sha256": check["scales_got"],
                       "programs_at_quality_gate_window": check["programs_got"],
                       "quality_gate_window": check["window"],
                       "payload_ptq_file_sha256": load(w / "model/setup.json")["payload_ptq_file_sha256"]}
    # scripts/04e: this schedule's plan.  The batch-16 data address is the largest over all the original batch-16
    # plans, so it is taken from the original record and never derived from the vector plan alone.
    if not (w / "plan/b16_vector.json").exists():
        driver(src, work, "compile", "--batch", "16", "--variant", "vector")
    records = Path(args.records)
    need((records / "plan/bases.json").is_file(), f"missing input: {records / 'plan/bases.json'} (see README.md)")
    plan, bases = load(w / "plan/b16_vector.json"), load(records / "plan/bases.json")
    defaults = bases.get("defaults", {}).get("b16", {})
    need(len(defaults) > 1 and bases["b16"] == max(defaults.values()) and defaults.get("vector") == plan["data_base"],
         "bases.json is not the original batch-16 record or does not fit this plan")
    if not (w / "plan/bases.json").exists():
        shutil.copyfile(records / "plan/bases.json", w / "plan/bases.json")
    need(load(w / "plan/bases.json") == bases, "another bases.json is already in the work folder")
    need(plan["window"] == 512 and plan["batch"] == 16 and plan["variant"] == "vector"
         and plan["vector_fallback"] is False,
         "not the 512-key batch-16 plan with every head product on the vector unit")
    result["plan"] = {"hashes": plan["hashes"], "default_data_base": plan["data_base"], "data_base": bases["b16"],
                      "window": plan["window"], "vector_products_in_decode": plan["vector_products_in_decode"]}
    result["not_compared"] = [f for f in ("plan/b16_vector.json", "ref_b16/reference.json", BLOCK_RECORD)
                              if not (records / f).is_file()]
    if (records / "plan/b16_vector.json").is_file():
        old = load(records / "plan/b16_vector.json")
        d = [x for k in ("hashes", "data_base", "decode_bytes", "image_bytes", "scan", "resolved_scales_sha256",
                         "vector_products_in_decode", "window") for x in differences(old[k], plan[k], k)]
        result["plan"]["equals_archived_record"] = not d
        need(not d, f"the plan differs from the archived record, first at {d[:1]}")
    # scripts/04f: the batch-16 software history, with the complete cache after 510 tokens.
    record = w / "ref_b16/reference.json"
    if not (record.exists() and load(record).get("complete")):
        driver(src, work, "reference", "--batch", "16", *(["--resume"] if record.exists() else []))
    ref = load(record)
    need(ref.get("complete") is True and ref["hashes"]["shared_data"] == plan["hashes"]["shared_data"],
         "software history")
    result["software_history"] = {"checkpoint_510_kv_sha256": ref["checkpoints"]["510"]["kv_sha256"],
                                  "targets": {p: {k: ref["targets"][p][k] for k in ("logits_sha256", "kv_sha256")}
                                              for p in ("510", "511")}}
    if (records / "ref_b16/reference.json").is_file():
        old = load(records / "ref_b16/reference.json")
        d = [x for k in ("hashes", "checkpoints", "kv_cache_bytes", "window") for x in differences(old[k], ref[k], k)]
        d += [x for p in old["targets"] for k in ("logits_sha256", "kv_sha256", "tokens", "argmax")
              for x in differences(old["targets"][p][k], ref["targets"][p][k], f"targets/{p}/{k}")]
        result["software_history"]["equals_archived_record"] = not d
        need(not d, f"the software history differs from the archived record, first at {d[:1]}")
    if args.software_only:
        return
    # scripts/04g: block 3 on the hardware.
    done = w / BLOCK_RECORD
    if not done.exists():
        need(not keep.exists(), f"{keep} is left from an incomplete run: move it aside")
        driver(src, work, "run", "--batch", "16", "--variant", "vector", "--block", "3", "--runner", runner, keep=keep)
    block = load(done)
    p510, p511 = block["steps"]
    need(block["passed"] is True and [p510["position"], p511["position"]] == [510, 511]
         and p511["runner"]["sha256"] == result["runner"]["sha256"], "block record")
    need(p510["input_kv_sha256"] == ref["checkpoints"]["510"]["kv_sha256"]
         and p510["input_kv_source"] == "software checkpoint after 510 tokens", "position 510 input")
    need(p511["input_kv_sha256"] == p510["hardware"]["kv_sha256"]
         and p511["input_kv_source"] == "this schedule's own hardware output of position 510",
         "position 511 did not start from the hardware cache of position 510")
    h = p511["hardware"]
    got = {"program_sha256": p511["program_sha256"], "cycles": h["cycles"], "vector_dispatches": h["vector_dispatches"],
           "vector_busy_cycles": h["busy_cycles"]["vector"]}
    result["position_511"] = {"got": got, "expected": P511, "logits_sha256": h["logits_sha256"],
                              "kv_sha256": h["kv_sha256"], "data_sha256": h["data_sha256"],
                              "input_kv_sha256": p511["input_kv_sha256"],
                              "software_comparison": h["reference_comparison"],
                              "gelu_diagnostic": h.get("difference_from_software", {}).get("gelu"),
                              "simulator_seconds": h["wall_time_s"]}
    result["position_510"] = {"cycles": p510["hardware"]["cycles"], "program_sha256": p510["program_sha256"],
                              "simulator_seconds": p510["hardware"]["wall_time_s"]}
    need(got == P511, f"position 511: {got}, expected {P511}")
    need(sha_file(keep / "program.bin") == P511["program_sha256"] and sha_file(keep / "dram.raw") == h["data_sha256"],
         "the kept position-511 program or dump is not the one the driver ran")
    # The driver's own table for these two steps against the archived table, every column but the host times.
    table = work / "vector/summary"
    driver(src, work, "summary", "--out", table)
    with open(SECTION4 / "summary/steps.csv", newline="") as old, open(table / "steps.csv", newline="") as new:
        rows = {name: {r["position"]: r for r in csv.DictReader(handle) if r["tag"] == "b16_vector"
                       and r["position"] in ("510", "511")} for name, handle in (("old", old), ("new", new))}
    need(len(rows["old"]) == len(rows["new"]) == 2, "steps.csv rows")
    d = [[f"p{p}/{c}", v, rows["new"][p].get(c, "0")] for p in ("510", "511") for c, v in rows["old"][p].items()
         if c not in HOST_TIME_COLUMNS and v != rows["new"][p].get(c, "0")]
    # A SYNC wait column exists only if some schedule in the table waited on that unit; the driver writes 0 otherwise.
    only_old = sorted(set(rows["old"]["511"]) - set(rows["new"]["511"]))
    result["archived_table"] = {"columns_compared": len(rows["old"]["511"]) - len(HOST_TIME_COLUMNS), "differences": d,
                                "columns_only_in_archived_table": only_old}
    need(not d, f"differs from the archived steps.csv, first at {d[:1]}")
    # The driver's full record of both steps against the archived one: the digest of the whole data image and
    # every counter, leaving out only host times, host memory and the identity of the runner.
    if (records / BLOCK_RECORD).is_file():
        def results_only(value):
            if isinstance(value, dict):
                return {k: results_only(v) for k, v in value.items() if k not in HOST_FIELDS}
            return [results_only(v) for v in value] if isinstance(value, list) else value
        d = differences(results_only(load(records / BLOCK_RECORD)), results_only(block))
        result["archived_block_record"] = {"equal": not d, "fields_left_out": sorted(HOST_FIELDS)}
        need(not d, f"the block record differs from the archived record, first at {d[:1]}")
    result["kept"] = listing(keep)


def first_difference(a, b, layout):
    """None, or the first differing byte of two dumps with the region of the data image it lies in."""
    need(Path(a).stat().st_size == Path(b).stat().st_size, f"{a} and {b} differ in size")
    with open(a, "rb") as x, open(b, "rb") as y:
        at = 0
        while True:
            p, q = x.read(1 << 20), y.read(1 << 20)
            if not p:
                return None
            if p != q:
                i = next(i for i in range(len(p)) if p[i] != q[i])
                found = {"offset": at + i, "reference_byte": p[i], "byte": q[i]}
                break
            at += len(p)
    if layout:
        edges = [("weights", layout["weights_bytes"]), ("scratch", layout["logits_offset"]),
                 ("logits", layout["kv_offset"]), ("kv", layout["kv_offset"] + layout["kv_bytes"])]
        found["region"] = next((name for name, end in edges if found["offset"] < end), "tail")
    return found


def cmd_time(args, result):
    work = Path(args.work).resolve()
    keep, out = work / "vector/p511", work / args.out
    pinned = args.program is None
    program = Path(args.program or keep / "program.bin").resolve()
    data_at, data_bytes, base = program_header(program)
    result["program"] = {"sha256": sha_file(program), "bytes": program.stat().st_size, "data_base": base}
    layout = None
    if pinned:
        # A saved position-511 program is reused only as the pinned file holding position 510's hardware cache.
        layout = load(keep / "layout.json")
        p510 = load(work / "s4/steps/b16_vector/block_510.json")["steps"][0]
        need(result["program"]["sha256"] == P511["program_sha256"], "not the pinned position-511 program")
        need(sha_file(program, data_at + layout["kv_offset"], layout["kv_bytes"]) == p510["hardware"]["kv_sha256"],
             "the saved program does not hold the hardware cache of position 510")
        result["program"]["input_history"] = "hardware cache of position 510, " + p510["hardware"]["kv_sha256"]
    runners = [(name, *runner_identity(path, explicit_vector=True))
               for name, _, path in (spec.partition("=") for spec in args.runner)]
    need(len({n for n, _, _ in runners}) == len(runners) and all(n and "/" not in n for n, _, _ in runners),
         "runner names")
    result["runners"] = {name: identity for name, _, identity in runners}
    ref_dump = args.reference_dump or (keep / "dram.raw" if pinned else None)
    ref_summary = args.reference_summary or (keep / "runner.json" if pinned else None)
    need((ref_dump is None) == (ref_summary is None), "give --reference-dump and --reference-summary together")
    if ref_dump is not None:
        ref_dump, ref_summary = Path(ref_dump).resolve(), load(ref_summary)
    result.update(samples=[],
                  reference="given" if args.reference_dump else "the run kept by `vector`" if pinned else None)
    out.mkdir(parents=True)
    for sample in range(args.samples):
        for name, path, _ in (runners if sample % 2 == 0 else runners[::-1]):          # alternating order
            folder = out / f"sample{sample}_{name}"
            folder.mkdir()
            dump = folder / "dram.raw"
            command = [str(path), "--program", str(program), "--json-out", str(folder / "runner.json"), "--fast-beats",
                       "--beat-interval", "1", "--max-cycles", str(MAX_CYCLES), "--dram-dump-offset", str(base),
                       "--dram-dump-size", str(data_bytes), "--dram-dump-out", str(dump)]
            with open(folder / "log.txt", "w") as log:
                started = time.monotonic()
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                _, status, usage = os.wait4(process.pid, 0)
                wall = time.monotonic() - started
            process.returncode = os.waitstatus_to_exitcode(status)
            need(process.returncode == 0, f"{name} exited {process.returncode}; see {folder / 'log.txt'}")
            summary = load(folder / "runner.json")
            if ref_dump is None:                      # no reference given: the first run becomes it and is kept
                ref_dump, ref_summary = dump, summary
                result["reference"] = f"first run ({name}, sample {sample})"
            row = {"sample": sample, "runner": name, "wall_seconds": round(wall, 3),
                   "user_seconds": round(usage.ru_utime, 3), "system_seconds": round(usage.ru_stime, 3),
                   "peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
                   "cycles": summary["cycles"], "cycles_per_second": round(summary["cycles"] / wall),
                   "dump_sha256": sha_file(dump), "first_dump_difference": first_difference(ref_dump, dump, layout),
                   "counter_differences": differences(ref_summary, summary)}
            row["equal_to_reference"] = row["first_dump_difference"] is None and not row["counter_differences"]
            if row["equal_to_reference"] and dump != ref_dump:
                dump.unlink()                         # byte-identical to the reference; a differing dump stays
            result["samples"].append(row)
            save(out / "samples.json", result["samples"])
            print(json.dumps({k: row[k] for k in ("sample", "runner", "wall_seconds", "peak_rss_bytes", "cycles",
                                                  "equal_to_reference")}), flush=True)
    result["median_wall_seconds"] = {
        name: statistics.median(r["wall_seconds"] for r in result["samples"] if r["runner"] == name)
        for name, _, _ in runners}
    result["peak_rss_bytes"] = {name: max(r["peak_rss_bytes"] for r in result["samples"] if r["runner"] == name)
                                for name, _, _ in runners}
    result["counters"] = {k: v for k, v in ref_summary.items() if k != "logits"}
    bad = [r for r in result["samples"] if not r["equal_to_reference"]]
    need(not bad, f"{len(bad)} run(s) differ from the reference, first: sample {bad[0]['sample']} {bad[0]['runner']}: "
                  f"dump {bad[0]['first_dump_difference']}, counters {bad[0]['counter_differences'][:3]}"
         if bad else "")
    if pinned:
        got = {"cycles": ref_summary["cycles"], "vector_dispatches": ref_summary["vector_dispatches"],
               "vector_busy_cycles": ref_summary["vector_busy_cycles"]}
        need(got == {k: P511[k] for k in got}, f"reference counters {got}")


def main():
    if len(sys.argv) > 3 and sys.argv[1] == "driver-run":          # internal: see driver_run()
        return driver_run(Path(sys.argv[2]), sys.argv[3:])
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("replay", "vector", "time"):
        s = sub.add_parser(name)
        s.add_argument("--work", required=True, help="folder for everything this harness writes")
        if name != "time":
            s.add_argument("--src", default=REPO, help="tree to run the tools from (default: this checkout)")
            s.add_argument("--runner", required=True, help="run_program_synth/Vtaccel_top of that tree")
            s.add_argument("--software-only", action="store_true", help="stop before the hardware stage")
    r, v, t = (sub.choices[n] for n in ("replay", "vector", "time"))
    r.add_argument("--baseline-report", help="report.json of an earlier replay of the same export, to compare with")
    r.add_argument("--min-free-gib", type=float, default=8)
    v.add_argument("--records", required=True, help="section4/records of the full archived package: plan/bases.json "
                   "is required; the plan, reference and block records are compared when present")
    v.add_argument("--quality-report", help="Test 1 software report (default: WORK/quality/report.json)")
    t.add_argument("--runner", action="append", required=True, metavar="NAME=PATH", help="repeat for each build")
    t.add_argument("--samples", type=int, default=3)
    t.add_argument("--out", default="time", help="new folder under WORK for this set of runs")
    t.add_argument("--program", help="another program file (default: the position-511 program kept by `vector`)")
    t.add_argument("--reference-dump"), t.add_argument("--reference-summary")
    args = p.parse_args()
    result = {"command": args.command, "passed": False, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    started = time.monotonic()
    name = args.out if args.command == "time" else args.command + "_software" * args.software_only
    try:
        {"replay": cmd_replay, "vector": cmd_vector, "time": cmd_time}[args.command](args, result)
        result["passed"] = True
    except Failed as failure:
        result["failure"] = str(failure)
    except BaseException as error:
        result["failure"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["seconds"] = round(time.monotonic() - started, 1)
        Path(args.work).mkdir(parents=True, exist_ok=True)
        save(Path(args.work) / f"{name}.json", result)
    print(f"{args.command}: {'PASS' if result['passed'] else 'FAIL: ' + result['failure']}", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
