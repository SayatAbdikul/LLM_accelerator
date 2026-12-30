#!/usr/bin/env python3
"""Portable, serial leaf/bank mapping and optional zero-wire leaf STA.

This is not full-chip PNR or a power estimate. Libraries are supplied by the
caller and hashed. No PDK/tool download, whole-SFU flattening, or hidden fallback
is performed. The isolated bank experiment separately accounts for its pinned
macro LEF footprint and standard-cell periphery; it does not offer STA. Run
from any directory; all outputs go to the requested run dir.
"""
from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
import platform
import re
import signal
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "rtl/common/src"
BLOCKS = {
    "systolic_pe": ["systolic/systolic_pe.sv"],
    "gemv_controller": ["gemv_controller.svh"],
    # The row sequencer shares its parent's exp, sqrt and divide pipelines.
    # Their ports terminate at this boundary. Do not charge them a second time.
    "sfu_decoder_row": ["include/taccel_pkg.sv", "fp32/fp32_add.sv",
                        "fp32/fp32_mul.sv", "fp32/fp16_to_fp32.sv",
                        "fp32/fp32_to_fp16.sv", "fp32/i32_to_fp32.sv",
                        "sfu_decoder_row.svh"],
    "dma_engine": ["include/taccel_pkg.sv", "dma_engine.sv"],
    "fetch_unit": ["include/taccel_pkg.sv", "fetch_unit.sv"],
    "fp32_div_p6": ["fp32/fp32_div_p6.sv"],
    "fp32_sqrt_p6": ["fp32/fp32_sqrt_p6.sv"],
    "sram_dp_sky130_banked": [],
}


def liberty_areas(contents: str) -> dict:
    return {name: float(area) for name, area in re.findall(
        r'cell\s*\(\s*"?([^\s\)\"]+)"?\s*\)\s*\{.*?\barea\s*:\s*([0-9.]+)', contents, re.S)}


def lef_areas(contents: str) -> dict:
    return {name: float(x) * float(y) for name, x, y in re.findall(
        r'MACRO\s+(\S+)\s+.*?SIZE\s+([0-9.]+)\s+BY\s+([0-9.]+)', contents, re.S)}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quoted(path: Path) -> str:
    # Yosys and Tcl accept double-quoted POSIX paths. Reject language metacharacters.
    value = str(path)
    if any(c in value for c in ('"', '\n', '\r', '$', '[', ']', '\\')):
        raise ValueError(f"unsupported path characters: {value}")
    return f'"{value}"'


def version(command: list[str]) -> str:
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=30, check=False)
    return result.stdout.strip()


def process_snapshot() -> dict:
    """Fail closed if ps is unavailable/denied; RSS is KiB on Linux/macOS.

    Start identity prevents a formerly owned PID from matching a reused PID.
    This samples resident memory, not instantaneous/OS-enforced peak memory.
    """
    result = subprocess.run(["ps", "-axo", "pid=,ppid=,pgid=,rss=,lstart="],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=10, check=True)
    rows = {}
    for line in result.stdout.splitlines():
        fields = line.strip().split(None, 4)
        if len(fields) != 5:
            raise RuntimeError("malformed ps output; cannot enforce sampled RSS guard")
        pid, ppid, pgid, rss = map(int, fields[:4])
        if pid <= 0 or min(ppid, pgid, rss) < 0 or pid in rows:
            raise RuntimeError("invalid ps process identity/RSS")
        rows[pid] = {"ppid": ppid, "pgid": pgid, "rss_bytes": rss * 1024,
                     "start": fields[4]}
    if not rows or os.getpid() not in rows:
        raise RuntimeError("ps did not include this process; cannot enforce sampled RSS guard")
    return rows


def owned_processes(snapshot: dict, leader: int, observed: dict) -> dict:
    """Own the new process group and observed descendants, even after reparenting."""
    owned = {pid: row for pid, row in snapshot.items()
             if row["pgid"] == leader or (pid in observed and row["start"] == observed[pid])}
    while True:
        added = {pid: row for pid, row in snapshot.items()
                 if row["ppid"] in owned and pid not in owned}
        if not added:
            break
        owned.update(added)
    if os.getpid() in owned or leader <= 1 or leader == os.getpgrp():
        raise RuntimeError("unsafe process-group ownership")
    observed.update({pid: row["start"] for pid, row in owned.items()})
    return owned


def terminate_job(process, observed: dict, stream, container_id_file=None) -> list:
    """Always finish group cleanup, including when the group leader exited first."""
    errors = []
    leader = process.pid
    if leader <= 1 or leader == os.getpgrp():
        return ["refused unsafe process-group cleanup"]

    def send(sig):
        try:
            os.killpg(leader, sig)
        except ProcessLookupError:
            pass
        except OSError as exc:
            errors.append(f"group {sig.name}: {exc}")
        try:
            live = owned_processes(process_snapshot(), leader, observed)
            for pid, row in live.items():
                if row["pgid"] != leader:
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        pass
        except Exception as exc:
            errors.append(f"descendant {sig.name}: {type(exc).__name__}: {exc}")

    send(signal.SIGTERM)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            if not owned_processes(process_snapshot(), leader, observed):
                break
        except Exception:
            break
        time.sleep(.05)
    # Do not condition this on process.wait(): /usr/bin/time may exit before ABC.
    send(signal.SIGKILL)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        errors.append("leader did not exit after SIGKILL")
    if container_id_file is not None and container_id_file.exists():
        # A CID written by this invocation proves ownership; a reused name does not.
        cid = container_id_file.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{64}", cid):
            errors.append("invalid owned Docker container ID")
        else:
            try:
                result = subprocess.run(["docker", "rm", "-f", cid], stdout=stream,
                                        stderr=subprocess.STDOUT, check=False, timeout=30)
                if result.returncode:
                    errors.append(f"Docker cleanup returned {result.returncode}")
            except Exception as exc:
                errors.append(f"Docker cleanup: {type(exc).__name__}: {exc}")
    return errors


def run(command: list[str], output: Path, timeout: int, *, max_rss_bytes=8 * 2**30,
        min_free_bytes=20 * 2**30, poll_seconds=.25) -> dict:
    """Serial, sampled aggregate-RSS/disk/time gate with durable stage evidence."""
    limits = (timeout, max_rss_bytes, min_free_bytes, poll_seconds)
    if (any(isinstance(value, bool) or not math.isfinite(value) for value in limits)
            or timeout <= 0 or max_rss_bytes <= 0 or min_free_bytes < 0 or poll_seconds <= 0):
        raise ValueError("invalid resource limits")
    command = list(command)
    started, process, observed, lock = time.monotonic(), None, {}, None
    lock_acquired = False
    container_id_file = None
    metrics = {"command": command, "exit_code": None, "status": "error",
               "peak_rss_bytes": None, "peak_sampled_aggregate_rss_bytes": 0,
               "minimum_sampled_free_disk_bytes": None, "samples": 0,
               "limits": {"max_aggregate_rss_bytes": max_rss_bytes, "min_free_disk_bytes": min_free_bytes,
                          "timeout_seconds": timeout, "poll_seconds": poll_seconds},
               "scope": "sampled native process group plus observed descendants; not an instantaneous OS memory cap; Docker daemon/container memory excluded",
               "output_filesystem_path": str(output.parent.resolve())}
    timed = (["/usr/bin/time", "-l"] if platform.system() == "Darwin" else ["/usr/bin/time", "-v"])
    # Opening in append mode does not truncate another invocation's active log
    # before the shared lock has been acquired.
    with output.open("a") as stream:
        try:
            lock_path = ROOT / "rtl/asic/build/.block-flow.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            lock = lock_path.open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_acquired = True
            stream.seek(0)
            stream.truncate()
            process_snapshot()  # Verify monitoring permissions BEFORE launching tools.
            free = shutil.disk_usage(output.parent).free
            metrics["minimum_sampled_free_disk_bytes"] = free
            if free < min_free_bytes:
                raise RuntimeError("free disk below configured guardrail before launch")
            if command[:2] == ["docker", "run"]:
                if "--cidfile" in command:
                    raise ValueError("run owns --cidfile for safe Docker cleanup")
                container_id_file = output.parent / f"{output.stem}-{time.time_ns()}.cid"
                if container_id_file.exists():
                    raise RuntimeError("Docker CID file already exists")
                command[2:2] = ["--cidfile", str(container_id_file)]
                metrics["container_id_file"] = str(container_id_file)
            process = subprocess.Popen(timed + command, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, cwd=ROOT)
            while True:
                live = owned_processes(process_snapshot(), process.pid, observed)
                rss = sum(row["rss_bytes"] for row in live.values())
                free = shutil.disk_usage(output.parent).free
                metrics["samples"] += 1
                metrics["peak_sampled_aggregate_rss_bytes"] = max(metrics["peak_sampled_aggregate_rss_bytes"], rss)
                metrics["minimum_sampled_free_disk_bytes"] = min(metrics["minimum_sampled_free_disk_bytes"], free)
                if rss > max_rss_bytes:
                    raise RuntimeError("aggregate native RSS exceeded configured guardrail")
                if free < min_free_bytes:
                    raise RuntimeError("free disk dropped below configured guardrail")
                if time.monotonic() - started > timeout:
                    raise RuntimeError(f"command timed out after {timeout}s")
                code = process.poll()
                if code is not None:
                    metrics["exit_code"] = code
                    if code:
                        raise RuntimeError(f"command failed ({code})")
                    # poll() reaps the leader; the preceding ps may include its
                    # zero-RSS zombie. Refresh before checking for survivors.
                    remaining = owned_processes(process_snapshot(), process.pid, observed)
                    remaining.pop(process.pid, None)
                    if remaining:
                        raise RuntimeError("command leader exited while owned descendants remain")
                    break
                time.sleep(poll_seconds)
            metrics["status"] = "passed"
        except BaseException as exc:
            metrics["error"] = {"type": type(exc).__name__, "message": str(exc)}
            if process is not None:
                metrics["cleanup_errors"] = terminate_job(process, observed, stream, container_id_file)
                metrics["exit_code"] = process.poll()
            raise
        finally:
            stream.flush()
            # Only the resource footer is needed; avoid copying large Yosys logs.
            with output.open("rb") as captured:
                captured.seek(max(0, output.stat().st_size - 65536))
                log = captured.read().decode(errors="replace")
            expression = (r"(\d+)\s+maximum resident set size" if platform.system() == "Darwin"
                          else r"Maximum resident set size \(kbytes\): (\d+)")
            match = re.search(expression, log)
            if match:
                metrics["peak_rss_bytes"] = int(match[1]) * (1 if platform.system() == "Darwin" else 1024)
            metrics["wall_seconds"] = time.monotonic() - started
            resource_path = (output.with_suffix(".resources.json") if lock_acquired else
                             output.with_name(f"{output.stem}.rejected-{time.time_ns()}.resources.json"))
            metrics["resource_report"] = str(resource_path)
            try:
                with resource_path.open("w") as record:
                    json.dump(metrics, record, indent=2, allow_nan=False)
                    record.write("\n")
                    record.flush()
                    os.fsync(record.fileno())
            finally:
                if lock is not None:
                    lock.close()
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--block", choices=BLOCKS, required=True)
    ap.add_argument("--liberty", type=Path, required=True)
    ap.add_argument("--pdk", required=True, help="library/process label; no automatic assumptions")
    ap.add_argument("--corner", required=True)
    ap.add_argument("--cell-lef", type=Path, help="verify mapped-cell Liberty areas against physical LEF sizes")
    ap.add_argument("--macro-liberty", type=Path, help="pinned SKY130 bank experiment only")
    ap.add_argument("--macro-lef", type=Path, help="pinned SKY130 bank experiment only")
    ap.add_argument("--sram-depth", type=int, default=1024, help="logical 128-bit rows for the bank experiment")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rerun", action="store_true", help="invalidate an earlier generated report in this run directory")
    ap.add_argument("--clock-period-ns", type=float, default=30.0)
    ap.add_argument("--abc-delay-ps", type=int, default=5000)
    ap.add_argument("--io-delay-fraction", type=float, default=0.3)
    ap.add_argument("--output-load-pf", type=float, default=0.05)
    ap.add_argument("--fetch-buffer", type=int, choices=(0, 1), default=1)
    ap.add_argument("--timeout-seconds", type=int, default=1800)
    ap.add_argument("--min-free-gib", type=float, default=20)
    ap.add_argument("--max-rss-gib", type=float, default=8,
                    help="sampled aggregate native RSS limit; not an OS-enforced instantaneous cap")
    ap.add_argument("--sta", action="store_true")
    ap.add_argument("--docker-image", help="existing pinned image containing OpenSTA; never pulls")
    ap.add_argument("--docker-sta-path", default="/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta")
    args = ap.parse_args()
    bank = args.block == "sram_dp_sky130_banked"
    if not bank and (args.macro_liberty or args.macro_lef or args.sram_depth != 1024):
        ap.error("macro inputs/depth apply only to sram_dp_sky130_banked")
    if bank and (not args.macro_liberty or not args.macro_lef or not args.cell_lef):
        ap.error("bank mapping requires --macro-liberty, --macro-lef and --cell-lef")
    if bank and args.pdk != "sky130hd":
        ap.error("pinned SKY130 macro banks require --pdk sky130hd; mixed-process totals are not realizable")
    if bank and (args.sram_depth < 512 or args.sram_depth > 16384 or
                 args.sram_depth & (args.sram_depth - 1)):
        ap.error("bank depth must be a power of two from 512 through 16384")
    if bank and args.sta:
        ap.error("bank experiment is mapping-only; macro timing collateral is not validated")
    lib = args.liberty.resolve(strict=True)
    lib_text = lib.read_text()
    if bank and not re.search(r'library\s*\(\s*"?sky130_fd_sc_hd__', lib_text):
        ap.error("bank periphery requires a SKY130HD standard-cell Liberty library")
    if not re.search(r'time_unit\s*:\s*"1ns"', lib_text) or not re.search(
            r'capacitive_load_unit\s*\(\s*1(?:\.0+)?\s*,\s*(?:"pf"|pf)\s*\)', lib_text):
        ap.error("supported library units are explicitly 1ns and 1pf; convert others before use")
    macro = None
    if bank:
        manifest = json.loads((ROOT / "rtl/asic/macro_views.json").read_text())
        macro_lib = args.macro_liberty.resolve(strict=True)
        macro_lef = args.macro_lef.resolve(strict=True)
        for path, suffix in ((macro_lib, ".lib"), (macro_lef, ".lef")):
            expected = [sha for name, sha in manifest["views"].items() if name.endswith(suffix)]
            if len(expected) != 1 or digest(path) != expected[0]:
                ap.error(f"macro {suffix} does not match the pinned manifest")
        name = manifest["macro"]
        nominal = liberty_areas(macro_lib.read_text()).get(name)
        physical = lef_areas(macro_lef.read_text()).get(name)
        if nominal is None or physical is None or min(nominal, physical) <= 0:
            ap.error("pinned macro is missing a positive Liberty/LEF area")
        macro = {"cell": name, "revision": manifest["revision"],
                 "liberty": {"path": str(macro_lib), "sha256": digest(macro_lib)},
                 "lef": {"path": str(macro_lef), "sha256": digest(macro_lef)},
                 "liberty_area_per_instance": nominal,
                 "lef_area_um2_per_instance": physical,
                 "liberty_minus_lef_area_per_instance": nominal - physical,
                 "liberty_area_matches_lef": abs(nominal - physical) <= max(1e-4, physical * 1e-5),
                 "area_basis": "physical LEF footprint; Liberty discrepancy is retained, not silently corrected",
                 "timing": "unvalidated macro input max_transition/characterization; no timing-closure claim"}
    out = args.out.resolve()
    if not all(math.isfinite(value) for value in (
            args.clock_period_ns, args.io_delay_fraction, args.output_load_pf, args.min_free_gib, args.max_rss_gib)):
        ap.error("timing and resource constraints must be finite")
    if args.min_free_gib < 0 or args.max_rss_gib <= 0 or args.timeout_seconds <= 0:
        ap.error("disk guardrail must be nonnegative; RSS limit and timeout must be positive")
    if args.clock_period_ns <= 0 or args.abc_delay_ps <= 0 or args.output_load_pf < 0:
        ap.error("timing constraints must be positive (load may be zero)")
    if not 0 <= args.io_delay_fraction < 0.5:
        ap.error("IO-delay fraction must be in [0, 0.5)")
    disk_parent = out
    while not disk_parent.exists():
        disk_parent = disk_parent.parent
    if shutil.disk_usage(disk_parent).free < args.min_free_gib * 2**30:
        ap.error("free disk is below the configured guardrail")
    out.mkdir(parents=True, exist_ok=True)
    previous_report = out / "report.json"
    if previous_report.exists():
        if not args.rerun:
            ap.error("report already exists in --out; choose a new directory or explicitly --rerun")
        previous_report.rename(out / f"report.previous-{time.time_ns()}.json")
    sources = ([ROOT / "rtl/asic/src/sram_dp_sky130_banked.sv"] if bank else
               [SRC / item for item in BLOCKS[args.block]])
    report = {"schema_version": 1, "stage": "mapped", "block": args.block,
              "pdk": args.pdk, "corner": args.corner,
              "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sources},
              "liberty": {"path": str(lib), "sha256": digest(lib)},
              "constraints": {"clock_period_ns": args.clock_period_ns,
                              "abc_delay_ps": args.abc_delay_ps,
                              "io_delay_fraction": args.io_delay_fraction,
                              "output_load_pf": args.output_load_pf,
                              "input_slew": "ideal (no driving cell constraint)"},
              "parameters": ({"FETCH_BUFFER_ENABLE": args.fetch_buffer} if args.block == "fetch_unit" else
                             {"DATA_W": 128, "DEPTH": args.sram_depth} if bank else {}),
              "tools": {"sv2v": version(["sv2v", "--version"]),
                        "yosys": version(["yosys", "-V"])},
              "unavailable": ["routed parasitics", "DRC/LVS", "power/activity",
                              "full-chip memory coverage", "post-layout achieved frequency"]}
    resource_limits = {"max_rss_bytes": int(args.max_rss_gib * 2**30),
                       "min_free_bytes": int(args.min_free_gib * 2**30)}
    report["resource_limits"] = resource_limits
    if args.docker_image:
        identity = json.loads(subprocess.check_output(
            ["docker", "image", "inspect", args.docker_image], timeout=30))[0]
        report["tools"]["sta_container_resolved_id"] = identity["Id"]
    converted = out / "source.v"
    report["sv2v"] = run(["sv2v", "-DSFU_SYNTH_NO_DPI", *(["-DSYNTHESIS"] if bank else []), f"--top={args.block}",
                          "-I", str(SRC / "include"), *map(str, sources),
                          "-w", str(converted)], out / "sv2v.log", args.timeout_seconds, **resource_limits)
    params = (f"chparam -set FETCH_BUFFER_ENABLE {args.fetch_buffer} {args.block};"
              if args.block == "fetch_unit" else
              f"chparam -set DATA_W 128 -set DEPTH {args.sram_depth} {args.block};" if bank else "")
    script = out / "map.ys"
    # Hierarchical arithmetic leaves otherwise retain $scopeinfo pseudo-cells,
    # which have no physical LEF footprint. Keep the cell inventory strict.
    synthesis = (f"proc\nflatten -noscopeinfo\nsynth -top {args.block} -noabc"
                 if args.block == "sfu_decoder_row" else
                 f"synth -top {args.block} -flatten -noabc")
    macro_read = f"read_liberty -lib {quoted(macro_lib)}\n" if bank else ""
    macro_stat = f" -liberty {quoted(macro_lib)}" if bank else ""
    script.write_text(f"""{macro_read}read_verilog {quoted(converted)}
{params}
hierarchy -check -top {args.block}
{synthesis}
dfflibmap -liberty {quoted(lib)}
abc -liberty {quoted(lib)} -D {args.abc_delay_ps}
clean
# Teach structural checks the mapped standard cells' port directions.
read_liberty -lib {quoted(lib)}
check -assert
select -assert-none t:$_*
stat -liberty {quoted(lib)}{macro_stat}
write_verilog -noattr -noexpr {quoted(out / 'mapped.v')}
write_json {quoted(out / 'mapped.json')}
""")
    report["mapping"] = run(["yosys", "-s", str(script)], out / "map.log", args.timeout_seconds, **resource_limits)
    log = (out / "map.log").read_text()
    areas = re.findall(r"Chip area[^:]*:\s*([0-9.]+)", log)
    if not areas:
        raise RuntimeError("mapped cell area unavailable; inspect map.log")
    mapped = json.loads((out / "mapped.json").read_text())
    counts = Counter(cell["type"] for cell in mapped["modules"][args.block]["cells"].values())
    used = set(counts)
    report["mapped_instance_counts"] = dict(sorted(counts.items()))
    report["standard_cell_area_liberty_units"] = float(areas[-1])
    if bank:
        macro_count = counts.pop(macro["cell"], 0)
        expected_count = args.sram_depth // 512 * 4
        if macro_count != expected_count:
            raise RuntimeError(f"bank structure mismatch: {macro_count} macros, expected {expected_count}")
        used = set(counts)
        std_areas = liberty_areas(lib_text)
        if used - std_areas.keys():
            raise RuntimeError("unmapped/unknown bank peripheral cells")
        if any(not name.startswith("sky130_fd_sc_hd__") for name in used):
            raise RuntimeError("bank contains non-SKY130HD peripheral cells")
        std_area = sum(count * std_areas[name] for name, count in counts.items())
        nominal_total = std_area + macro_count * macro["liberty_area_per_instance"]
        if abs(float(areas[-1]) - nominal_total) > max(1e-3, nominal_total * 1e-6):
            raise RuntimeError("mapped area statistic does not match the cell/macro inventory")
        report["standard_cell_area_liberty_units"] = std_area
        report["mapped_cell_and_macro_area_liberty_units"] = float(areas[-1])
        macro.update(instances=macro_count, logical_capacity_bytes=args.sram_depth * 16)
        report["macro"] = macro
        report["macro_area_um2"] = macro_count * macro["lef_area_um2_per_instance"]
    report["area_units_verified"] = False
    if args.cell_lef:
        lef = args.cell_lef.resolve(strict=True)
        lef_sizes = lef_areas(lef.read_text())
        lib_areas = liberty_areas(lib_text)
        if not used:
            raise RuntimeError("no mapped library instances found for LEF area verification")
        for cell in used:
            if cell not in lef_sizes or cell not in lib_areas or abs(lef_sizes[cell] - lib_areas[cell]) > max(1e-4, lib_areas[cell] * 1e-5):
                raise RuntimeError(f"missing/mismatched physical LEF area for mapped cell {cell}")
        report["cell_lef"] = {"path": str(lef), "sha256": digest(lef), "verified_cell_types": len(used)}
        report["area_units_verified"] = True
        report["standard_cell_area_um2"] = report["standard_cell_area_liberty_units"]
        if bank:
            report["total_cell_and_macro_area_um2"] = (report["standard_cell_area_um2"] +
                                                       report["macro_area_um2"])
            report["area_note"] = "standard-cell instance area + macro LEF footprint; not floorplan or die area"
    report["netlist_sha256"] = digest(out / "mapped.v")
    if args.sta:
        if args.docker_image:
            # Bind only this project. Refuse silently inaccessible external libs/output.
            def container(p: Path) -> Path:
                return Path("/work") / p.relative_to(ROOT)
            slib, netlist = container(lib), container(out / "mapped.v")
        else:
            slib, netlist = lib, out / "mapped.v"
        sta = out / "sta.tcl"
        sta.write_text(f"""read_liberty {quoted(slib)}
read_verilog {quoted(netlist)}
link_design {args.block}
create_clock -period {args.clock_period_ns} -name clk [get_ports clk]
set_input_delay -clock clk {args.io_delay_fraction * args.clock_period_ns} [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_output_delay -clock clk {args.io_delay_fraction * args.clock_period_ns} [all_outputs]
set_load {args.output_load_pf} [all_outputs]
report_clock_min_period
report_wns
report_tns
report_checks -path_delay max -format full_clock_expanded -group_path_count 3
report_checks -unconstrained
puts "REGISTER_TO_REGISTER_PATHS"
report_checks -from [all_registers -clock clk -output_pins] -to [all_registers -clock clk -data_pins] -path_delay max -group_path_count 1 -digits 6
report_clock_min_period
exit
""")
        if args.docker_image:
            command = ["docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64",
                       "--name", "taccel-block-sta-" + hashlib.sha256(str(out).encode()).hexdigest()[:12],
                       "--memory", "8g", "--memory-swap", "8g", "--cpus", "2",
                       "--mount", f"type=bind,source={ROOT},target=/work",
                       "--entrypoint", "/usr/bin/time", args.docker_image,
                       "-v", args.docker_sta_path, "-no_splash", "-exit", str(container(sta))]
            report["tools"]["sta_container_image"] = args.docker_image
        else:
            command = ["sta", "-no_splash", "-exit", str(sta)]
            report["tools"]["sta"] = version(["sta", "-version"])
        report["sta"] = run(command, out / "sta.log", args.timeout_seconds, **resource_limits)
        sta_log = (out / "sta.log").read_text()
        if re.search(r"(^|\n)Error:", sta_log):
            raise RuntimeError("OpenSTA reported errors; see sta.log")
        periods = re.findall(r"period_min\s*=\s*([0-9.]+)", sta_log)
        reported_period = float(periods[-1]) if periods else None
        report["tool_reported_clock_min_period_ns"] = reported_period
        reg_paths = (sta_log.split("REGISTER_TO_REGISTER_PATHS", 1)[1]
                     if "REGISTER_TO_REGISTER_PATHS" in sta_log else "")
        slacks = re.findall(r"([-+0-9.]+)\s+slack \((?:MET|VIOLATED)\)", reg_paths)
        report["register_to_register_setup_bound_ns_zero_wire"] = (
            args.clock_period_ns - min(map(float, slacks)) if slacks else None)
        report["setup_bound_method"] = "single-clock period minus worst register-to-register setup slack; no IO/extracted-wire bound"
        if not slacks:
            report["unavailable"].append("register-to-register setup path")
        if args.docker_image:
            inner_rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", sta_log)
            report["sta"]["container_peak_rss_bytes"] = int(inner_rss[1]) * 1024 if inner_rss else None
            report["sta"]["launcher_peak_rss_bytes"] = report["sta"].pop("peak_rss_bytes")
        report["stage"] = "mapped_zero_wire_sta"
    report["disk_bytes"] = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
