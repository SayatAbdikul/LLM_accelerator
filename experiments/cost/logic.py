"""Check mapped leaves and the control shell with OpenSTA. No routing or VCD."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

ACTIVITIES = (0, 0.05, 0.1, 0.2)
LEAVES = ("systolic_pe", "gemv_controller", "sfu_decoder_row")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stubs(boundaries):
    """Give OpenSTA exact port directions. No load, timing arc or power in a stub."""
    declarations = {}
    for item in boundaries:
        name, ports = item["module"], item["ports"]
        if not re.fullmatch(r"[a-zA-Z0-9_.$'=\\]+", name):
            raise ValueError(f"unexpected module name {name}")
        fields = []
        for pin, spec in ports.items():
            if (not re.fullmatch(r"\w+", pin) or spec["direction"] not in ("input", "output")
                    or spec["width"] <= 0 or spec["offset"] or spec["upto"]):
                raise ValueError(f"unsupported port {pin}")
            width = f"[{spec['width'] - 1}:0] " if spec["width"] > 1 else ""
            fields.append(f"  {spec['direction']} {width}{pin};")
        declarations[name] = (f"module \\{name} ({', '.join(ports)});\n"
                              + "\n".join(fields) + "\nendmodule\n")
    return "".join(declarations.values())


def script(top, period, folder):
    root = folder.as_posix()
    if any(x in root for x in "{}\\\r\n"):
        raise ValueError("unsupported path characters")
    delay = 0.3 * period
    commands = f"""read_liberty {{{root}/cells.lib}}
read_verilog {{{root}/mapped.v}}
link_design {top}
create_clock -period {period} -name clk [get_ports clk]
set_input_delay -clock clk {delay} [lsearch -inline -all -not -exact [all_inputs] [get_ports clk]]
set_output_delay -clock clk {delay} [all_outputs]
set_load 0.05 [all_outputs]
puts ALL_PATHS
report_checks -path_delay max -group_path_count 1 -digits 6
puts REGISTER_PATHS
report_checks -from [all_registers -clock clk -output_pins] -to [all_registers -clock clk -data_pins] -path_delay max -group_path_count 1 -digits 6
"""
    for activity in ACTIVITIES:
        commands += f"""puts ACTIVITY_{activity}
set_power_activity -global -activity {activity} -duty 0.5 -clock clk
report_power -digits 8
"""
    return commands + "exit\n"


def parse(log, period):
    if re.search(r"^(Error|Warning):", log, re.M):
        raise ValueError("OpenSTA diagnostic. Inspect the log before using this result.")
    paths, *sections = log.split("ACTIVITY_")
    if len(sections) != len(ACTIVITIES):
        raise ValueError("incomplete activity sweep")
    all_paths, reg = paths.split("REGISTER_PATHS")

    def slack(section):
        return min(float(x) for x in re.findall(r"([-+0-9.]+)\s+slack \((?:MET|VIOLATED)\)", section))

    power = {}
    for activity, section in zip(ACTIVITIES, sections):
        if section.splitlines()[0] != str(activity):
            raise ValueError("wrong activity")
        total, = re.findall(r"^Total\s+(.+)$", section, re.M)
        values = [float(x) for x in total.split()[:4]]
        if (len(values) != 4 or not all(math.isfinite(x) and x >= 0 for x in values)
                or values[3] <= 0 or not math.isclose(sum(values[:3]), values[3], rel_tol=1e-6)):
            raise ValueError("invalid power totals")
        power[str(activity)] = dict(zip(("internal", "switching", "leakage", "total"), values))
    return {"reg_setup_ns": period - slack(reg), "worst_slack_ns": slack(all_paths),
            "power_w": power}


def characterize(path, liberty, out, period_ns=30.0, docker_image=None,
                 sta_path="/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta"):
    if not math.isfinite(period_ns) or period_ns <= 0:
        raise ValueError("period must be finite and positive")
    record = json.loads((path / "report.json").read_text())
    netlist = path / "mapped.v"
    lib_hash = digest(liberty)
    if record["stage"] == "partial_shell_mapping":
        if (record["status"] != "passed_partial_mapping_only" or
                not record["input_identity_verified_after_run"] or
                lib_hash not in record["input_sha256"].values()):
            raise ValueError("invalid shell mapping or library")
        params = record["requested_parameters"]
        top = "taccel_top"
        block = "shell_" + str(params["GEMV_ENABLE"])
        area = record["mapped_shell_standard_cell_area_um2"]
        expected = record["artifact_sha256"]["mapped.v"]
        prefix = stubs(record["hierarchy_contract"]["boundaries"])
    else:
        top = block = record["block"]
        if top not in LEAVES or not record["area_units_verified"] or lib_hash != record["liberty"]["sha256"]:
            raise ValueError("unsupported leaf or library")
        area = record["standard_cell_area_um2"]
        params = {}
        expected = record["netlist_sha256"]
        prefix = ""
    if digest(netlist) != expected:
        raise ValueError("mapped netlist changed")
    out.mkdir(parents=True, exist_ok=True)
    target = out / (block + ".json")
    if target.exists():
        raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=out.resolve()) as tmp:
        work = Path(tmp)
        (work / "cells.lib").write_bytes(liberty.read_bytes())
        (work / "mapped.v").write_text(prefix + netlist.read_text())
        root = work
        command = ["sta"]
        tool = subprocess.check_output(["sta", "-version"], text=True).strip() if not docker_image else None
        if docker_image:
            tool = subprocess.check_output(
                ["docker", "image", "inspect", "--format", "{{.Id}}", docker_image], text=True).strip()
            root = Path("/work")
            command = ["docker", "run", "--rm", "--pull=never", "--network=none",
                       "--platform", "linux/amd64", "--memory=1g", "--memory-swap=1g", "--cpus=1",
                       "--mount", f"type=bind,source={work},target={root},readonly",
                       "--entrypoint", sta_path, tool]
        tcl = script(top, period_ns, root)
        (work / "run.tcl").write_text(tcl)
        with (out / (block + ".log")).open("w") as stream:
            subprocess.run([*command, "-no_splash", "-exit", str(root / "run.tcl")],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=240)
    results = parse((out / (block + ".log")).read_text(), period_ns)
    results.update(block=block, area_um2=area, params=params, period_ns=period_ns,
                   tool=tool, library_sha256=lib_hash, netlist_sha256=expected,
                   pdk=record["pdk"], corner=record["corner"], abc_delay_ps=record["constraints"]["abc_delay_ps"],
                   scope="zero wire, 30% I/O delays, 50 fF output loads, ideal clock, global activity per cycle",
                   report_sha256=digest(path / "report.json"))
    target.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(block, area, "um^2", results["reg_setup_ns"], "ns", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="directories with mapped.v and report.json")
    parser.add_argument("--liberty", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--period-ns", type=float, default=30)
    parser.add_argument("--docker-image", help="existing linux/amd64 ORFS image, otherwise use native sta")
    args = vars(parser.parse_args())
    for path in args.pop("paths"):
        characterize(path, **args)
